"""Independent joystick-like command segments for Casbot02.

Inputs are sampled independently of expert clips. The command and phase-aligned
latent share the same gait weights, as in the 50 Hz scheme C controller.
"""

import torch

from ufo.training.command_gaits import GAIT_LENGTHS, GAIT_SPEEDS


def sample_sticks(n, device):
    """Post-deadzone sticks: six signed axes, standing, and two mixed cases."""
    mode = torch.randint(9, (n, 1), device=device)
    axes = torch.arange(3, device=device)
    magnitude = torch.rand(n, 3, device=device)
    single = (mode // 2 == axes) * (1 - 2 * (mode % 2)) * magnitude
    return torch.where(mode >= 7, 2 * magnitude - 1, single)


def gait_weights(sticks, speeds):
    """Map forward, left and CCW sticks into the eight AMP cycle weights."""
    x, y, w = (sticks / sticks.abs().sum(-1, keepdim=True).clamp_min(1)).unbind(-1)
    budget = torch.maximum(x, 1 - y.abs() - w.abs()).clamp_min(0)
    forward = x.relu() * speeds[2]
    # Interpolate between standing, slow, medium and fast, using only the
    # portion of the stick budget left after strafing and turning.
    slow = torch.minimum(forward / speeds[0], (budget * speeds[1] - forward) / (speeds[1] - speeds[0]))
    medium = torch.minimum((forward - budget * speeds[0]) / (speeds[1] - speeds[0]),
                           (budget * speeds[2] - forward) / (speeds[2] - speeds[1]))
    fast = (forward - budget * speeds[1]) / (speeds[2] - speeds[1])
    return torch.stack((slow, medium, fast, -x, y, -y, w, -w), dim=-1).relu()


class CommandSegments:
    """Materialize a segment once so replay's successor matches the next actor tick."""

    def __init__(self, model, ids, cfg, observations, dt):
        self.model = model
        self.ids = ids
        self.length = cfg.resample_steps
        self.dt = dt
        self.observations = observations
        self.device = ids.device
        self.rows = torch.arange(len(ids), device=self.device)
        self.lengths = torch.tensor(GAIT_LENGTHS, device=self.device)
        self.speeds = torch.tensor(GAIT_SPEEDS, device=self.device, dtype=torch.float32)
        self.starts = self.lengths.cumsum(0) - self.lengths + 1
        # Average B(t+1)..B(t+seq_length) with wrap *within* each stride.
        frames = torch.arange(sum(GAIT_LENGTHS), device=self.device)
        cycle = torch.bucketize(frames + 1, self.starts, right=True) - 1
        ahead = torch.arange(1, model.cfg.seq_length + 1, device=self.device)
        start = self.starts[cycle, None]
        self.windows = start + (frames[:, None] + 1 - start + ahead) % self.lengths[cycle, None]
        decay = 0.7 ** torch.arange(1, self.length + 1, device=self.device, dtype=torch.float32)
        self.decay = torch.where(decay < 1e-4, 0.0, decay)[None, :, None]
        shape = (len(ids), self.length)
        self.velocity = self.speeds.new_zeros(*shape, 3)
        self.heading = self.speeds.new_zeros(*shape, 2)
        self.z = self.speeds.new_zeros(*shape, model.cfg.archi.z_dim)
        self.last_weights = self.speeds.new_zeros(len(ids), len(GAIT_LENGTHS))
        self.last_phase = self.speeds.new_zeros(len(ids), 1)
        self.last_yaw = self.speeds.new_zeros(len(ids), 1)
        self.indices = None
        self.cache_age = self.length
        self.totals = self.speeds.new_zeros(4)

    def record(self, planar_error, heading_error, valid):
        angle = torch.atan2(heading_error[:, 1], 1 - heading_error[:, 0]).abs()
        mask = valid.flatten()
        self.totals[:3] += torch.stack((planar_error.flatten().masked_fill(~mask, 0).sum(),
                                       angle.masked_fill(~mask, 0).sum(), mask.sum()))
        self.totals[3] += mask.numel()

    def take_metrics(self):
        speed, heading, active, total = self.totals.clone().unbind()
        self.totals.zero_()
        return {"command/planar_error_mps": speed / active.clamp_min(1),
                "command/heading_error_rad": heading / active.clamp_min(1),
                "command/valid_fraction": active / total.clamp_min(1)}

    def _encode(self):
        raw = self.model.backward_map(self.observations).float()
        stand = self.model.project_z(raw[:1])
        cycles = self.model.project_z(raw[self.windows].mean(dim=1))
        return torch.cat((stand, cycles))

    def _refresh(self, rows, reset, root):
        target = gait_weights(sample_sticks(len(rows), self.device), self.speeds)
        prev = torch.where(reset, 0., self.last_weights[rows])
        weights = target[:, None] + (prev - target)[:, None] * self.decay
        self.last_weights[rows] = weights[:, -1]
        signed = weights * self.speeds
        self.velocity[rows, :, 0] = signed[:, :, :4].sum(-1)
        self.velocity[rows, :, 1] = signed[:, :, 4:6].sum(-1)
        initial_yaw = torch.atan2(root[:, 1:2], root[:, :1])
        yaw = torch.where(reset, initial_yaw, self.last_yaw[rows]) + signed[:, :, 6:].sum(-1).cumsum(1) * self.dt
        self.heading[rows] = torch.stack((yaw.cos(), yaw.sin()), dim=-1)
        self.last_yaw[rows] = yaw[:, -1:]

        total = weights.sum(-1)
        advance = (weights / self.lengths).sum(-1) / total.clamp_min(1e-7)
        phase = torch.where(reset, 0., self.last_phase[rows]) + advance.cumsum(1)
        self.last_phase[rows] = torch.where(total[:, -1:] > 1e-7, phase[:, -1:] % 1, 0.)
        frame = ((phase - advance) % 1)[:, :, None] * self.lengths
        index = frame.long()
        a = self.starts + index % self.lengths
        b = self.starts + (index + 1) % self.lengths
        values = torch.lerp(self.library[a], self.library[b], (frame - index).unsqueeze(-1))
        z = self.library[0] * (1 - total[..., None]) + (values * weights[..., None]).sum(-2)
        self.z[rows] = self.model.project_z(z)

    def advance(self, counts, headings):
        if self.cache_age >= self.length:
            # B changes throughout training. Refresh only the small gait table,
            # leaving active segments intact until their own next boundary.
            self.library = self._encode()
            self.cache_age = 0
        self.cache_age += 1
        counts = counts[self.ids]
        indices = counts % self.length
        first = self.indices is None
        refresh = self.rows if first else (indices == 0).nonzero().flatten()
        for rows in refresh.split(8):
            if rows.numel():
                reset = (counts[rows, None] == 0) | first
                self._refresh(rows, reset, headings[self.ids[rows]])
        self.indices = indices

    def targets(self, *, following):
        indices = (self.indices + 1).clamp_max(self.length - 1) if following else self.indices
        return (self.z[self.rows, indices], self.heading[self.rows, indices], self.velocity[self.rows, indices])
