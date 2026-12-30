# UFO Setup, Training, and Inference

Detailed training and inference options. For installation and the main commands,
see the [README](../README.md).

## Install

```bash
uv sync --locked
```

For W&B logging, authenticate before launching multi-process training:

```bash
uv run wandb login
# or
export WANDB_API_KEY=your_wandb_api_key
```

## Defaults

| FB default | G1 | RP1 | RPO |
|---|---|---|---|
| Robot configuration | `configs/robots/g1_29dof.yaml` | `configs/robots/rp1_3.yaml` | `configs/robots/rpo.yaml` |
| Controlled joints | 29 | 24 | 23 |
| Actor / Forward / critic width | 1024 | 1024 | 1024 |
| Critic structure | Shared trunk | Shared trunk | Shared trunk |
| Update precision | FP32 with TF32 allowed | BF16 mixed precision; FP32 parameters and losses | BF16 mixed precision; FP32 parameters and losses |
| Global training steps | 192,000,000 | 384,000,000 | 768,000,000 |
| Seed | 4728 | 52 | 52 |
| Model save interval, global steps | 3,200,000 | 16,384,000 | 16,384,000 |

The RP1 FB baseline follows the original IsaacLab `model_45989` configuration;
migration between simulators does not guarantee matching results. Each robot
retains its control parameters, auxiliary rewards and domain randomization.
Both flat-ground slip penalties use horizontal foot velocity, with different
contact gates; both angular-velocity observation scales are `1.0`.

The CLI defaults below describe G1. RP1 and RPO override the training budget,
seed, model-save interval and FB precision in their robot YAML files. RPO TeCH
has not been validated.

The entrypoint builds defaults from `ufo/train.py`, `ufo/training/config.py` and the selected algorithm config:

- `--num-envs`: `1024` environments per GPU.
- `--num-env-steps`: `192000000` global environment steps.
- `--data-path`: `ufo/data/lafan_29dof_10s-clipped.pkl`.
- `--work-dir`: `runs/<robot>_<agent>` (for example, `runs/g1_fb`).
- `--checkpoint-every-steps`: model checkpoints every `3200000` global environment steps.
- `--buffer-every-steps`: complete rank-0 replay snapshots every `16000000` global environment steps.
- `--buffer-size`: `5120000` transitions per GPU.
- `--update-z-every-step`: defaults to `100` for FB and `10` for TeCH.

All of these can be overridden from the command line; both save intervals must be positive.

Normal completion saves a final model and rank-0 replay. To request a planned
stop with replay from every rank, run `touch RUN/SAVE_AND_STOP`, replacing `RUN`
with the work directory. All ranks save and stop at the next model/replay save
boundary. Resuming requires the original GPU count/world size. With that
requirement satisfied, training restores replay only when every rank snapshot
matches the model save ID and world size; otherwise all ranks warm up fresh replay.
Environment/RNG state is not saved. See [save and restore behavior](ARCHITECTURE.md#completion-planned-stopping-and-replay-restore).

Checkpoint saves are staged before replacing `checkpoint`; `checkpoint.previous`
retains the preceding complete snapshot. Training and inference fall back to it
if replacement was interrupted. Unchanged replay files share disk storage; a new
replay snapshot may temporarily require space for both versions.

Training-time tracking evaluation disables observation noise while retaining the
training physics and domain randomization. Its temporary episode limit covers
the entire reference motion, and unexpected resets fail evaluation rather than
entering the metrics. This changes evaluation conditions relative to older runs;
re-evaluate checkpoints under the same conditions before comparing EMD.

`domain_rand.randomize_ctrl_delay` sets a per-episode delay in policy frames.
`domain_rand.randomize_torque_rfi` adds random joint torques at each physics step
using the fixed fraction `rfi_lim`. RP1 configures its physics-step motor delay
through `training.actuator`. Sampling a new RFI amplitude with
`randomize_rfi_lim` is unsupported.

During multi-GPU training, tracking evaluation runs on every rank. Motion IDs
are partitioned as `rank, rank + world_size, ...`; with 8 GPUs each rank evaluates
approximately one eighth of the motions. Each rank reuses its training
environment and processes its assigned motions in batches. Rank 0 gathers the
per-motion results, checks coverage, and computes the global mean/std before
writing CSV/W&B output. It then broadcasts sampling priorities to every rank.
Training resumes once all ranks finish evaluation; it does not overlap with
evaluation. Single-GPU evaluation still covers the full motion set.

`--smoke` and `--disable-eval-prioritization` disable evaluation and priority
updates. To test the distributed evaluation collectives without a simulator:

```bash
uv run --with pytest python -m pytest tests/test_distributed_tracking_eval.py
# Optional: exercise NCCL on 8 available GPUs instead of CPU/Gloo.
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 UFO_TEST_DISTRIBUTED_BACKEND=nccl \
  uv run --with pytest python -m pytest tests/test_distributed_tracking_eval.py
```

## Casbot02 comparison tasks

From the repository root, start the eight-GPU launcher with the desired profile.

```bash
./scripts/train_casbot02_profile.sh g1    # 30% lie-down resets, runs/casbot02_fb_g1_lie30
./scripts/train_casbot02_profile.sh rp1   #  0%, BF16, runs/casbot02_fb_rp1_lie0_384m_seed52
./scripts/train_casbot02_profile.sh rp1_velocity  # runs/casbot02_fb_rp1_velocity_kinora_384m_seed52
./scripts/train_casbot02_profile.sh rp1_velocity_amp  # runs/casbot02_fb_rp1_velocity_amp_384m_seed52
./scripts/train_casbot02_profile.sh rp1_velocity_amp_command  # runs/casbot02_fb_rp1_velocity_amp_command_384m_seed52
./scripts/train_casbot02_profile.sh rp1_ff  # Kinora Z10, runs/casbot02_fb_rp1_ff05_z10_384m_seed52
./scripts/train_casbot02_profile.sh rp1_half_penalty  # Kinora Z10, runs/casbot02_fb_rp1_half_penalty_z10_384m_seed52
./scripts/train_casbot02_profile.sh rp1_half_action_rate  # Kinora Z10, runs/casbot02_fb_rp1_half_action_rate_z10_384m_seed52
./scripts/train_casbot02_profile.sh rp1_half_action_rate_half_mass  # Kinora Z10, runs/casbot02_fb_rp1_half_action_rate_half_mass_z10_384m_seed52
./scripts/train_casbot02_profile.sh g1_release  # 30%, BF16, runs/casbot02_fb_g1_release_lie30
./scripts/train_casbot02_profile.sh rpo   #  0% lie-down resets, runs/casbot02_fb_rpo_lie0
```

The launcher passes `--robot casbot02 --training-profile <profile>`.
All profiles use Casbot02 motions and CPU8 nominal joint gains.
The G1 and G1 release comparison launchers use seed 4728 and 192M global steps.
The G1, G1 release and all RP1 launchers use 2,560,000 replay transitions per GPU.
The published Unitree G1 run used 5,120,000 transitions per GPU.
The Casbot02 RP1 profile inherits the official RP1.3 FB settings and schedule, including
BF16 updates, a discriminator learning rate of 2e-6, seed 52 and 384M global steps.
Tracking evaluation starts after 3,276,800 steps and repeats at that interval. Its EMD
priorities use a scale of 1.5. Model checkpoints are due every 16,384,000 steps.
The profile applies RP1.3 rewards, domain randomization and a 0–2 physics-step command delay.
It multiplies the Actor output by 8, clips it to ±8 and applies a fixed 0.4 rad per unit
to all 27 joints. At full Actor output the target offset from the default pose is ±3.2 rad.
All Casbot02 collision geoms use RP1.3's solref of (0.01, 1) in this training scene.
The solver uses a tolerance of 1e-6.
The RP1 profile uses `RoboPartyActuator` for all 27 joints with Casbot02's original
PD gains, peak torques and reflected inertias. Dry friction is 0.1 N·m per joint,
scaled by 0.8–1.2 at startup to give 0.08–0.12 N·m. Passive viscous damping is
0.02 N·m·s/rad at the hips, knees and waist and 0.01 at the ankles and arms.
The [ENCOS motor settings](../configs/robots/casbot02_rated_motors.yaml) keep the
reward thresholds separate from the estimated torque roll-off speeds.

The `rp1_velocity` profile extends the original `rp1-kinora-384m` training
configuration with [RP1-UFO motion controls](https://github.com/zerojuhao/roboparty_train/blob/7831daa03c90ce1d5d7e298c770a6aff13ac7802/rsl_rl/rsl_rl/algorithms/pufo.py).
It starts a new FB run using `ufo/data/lafan_casbot02_50hz_10s.pkl`, seed 52,
384M global steps and 2,560,000 replay transitions per GPU. It keeps the
100-step random latent interval, `penalty_action_rate=-0.2`, soft joint
limits of 0.90, limb mass factors of 0.8–1.2 and ±2 kg on `waist_yaw_link`.
The original actuator settings use zero velocity feedforward.

- Half the rollout environments use 250-step expert segments. Heading,
  velocity and the latent share one reference segment. Each segment starts
  aligned to the simulated robot's yaw. Random latent rollouts have no
  commands. There is no independent velocity or joystick sampling. Use
  at least two environments per rank to include expert rollouts.
- A supervised 512/256 ELU network estimates three-axis root velocity in
  the current yaw frame. The policy uses its detached prediction. Only
  training supervision and privileged networks receive true velocity.
- Separate heading and velocity Q heads share a critic backbone. Their
  actor coefficients are both 0.002. Heading reward is cos(error) − 1.
  Velocity reward compares the post-action velocity with the command just
  issued. Divide the planar error by 0.5 m/s before applying the negative
  Huber loss. Resets and clip boundaries end context bootstrapping.
- Tracking keeps EMD-based priorities and adds planar velocity error,
  absolute heading error and velocity estimation errors to the CSV.
  These metrics use the pre-action state and the same-frame reference.
- Use the dedicated work directory for training and resume. The exported
  Actor takes 435 proprioceptive features, heading [1 − cos(error), sin(error)],
  yaw-frame velocity [vx, vy, vz, valid] and 256 latent values, in that order.
  The 697-input Actor requires an updated deployment client. The existing
  691-input Kinora policy and its gamepad client remain unchanged.

The `rp1_velocity_amp` profile keeps the `rp1_velocity` model, rewards, randomization,
seed, replay size and schedule. It loads two separate training files in this order.

| Motion source | Training file | Clips | Sampling probability |
| --- | --- | ---: | ---: |
| Kinora | `ufo/data/lafan_casbot02_50hz_10s.pkl` | 1,599 | 90% |
| AMP8 | `ufo/data/casbot02_amp8_50hz_train.pkl` | 15 | 10% |

Keep both PKLs on the training machine. The AMP clips cover the extended low-speed
walk, forward gaits 1 and 2, backward walking, left and right strafing, and both
in-place turns. Each clip has 276–500 frames at 50 Hz. To use other file locations,
pass `--data-path /path/to/kinora.pkl /path/to/amp8.pkl` to `run_train.sh`.

The probabilities apply to reference resets, 250-step expert rollouts and
8-step expert samples. Individual batches fluctuate. Tracking evaluates all
1,614 clips and updates EMD priorities within each source, preserving its total
probability. Half of the environments still use expert rollouts. The replay
buffer contains the resulting policy transitions without a source quota.
Check `training.env.motion_data_path` and `training.env.data_mix_weights` in
`effective_config.json` and the `Motion source mix` startup log. Compare against
the original run on the 1,599 shared Kinora clips for a like-for-like metric.

### Independent speed commands for Casbot02

`rp1_velocity_amp_command` uses the same two PKLs, 697-input Actor, velocity
estimator, reward weights, randomization and 384M schedule as `rp1_velocity_amp`.
It assigns a fixed role to each environment on each rank. Rounding at the
default 1,024 environments per GPU gives the following counts.

| Rollout role | Target | Per GPU | Eight GPUs |
| --- | ---: | ---: | ---: |
| Kinora reference | 45% | 461 | 3,688 |
| AMP8 reference | 5% | 51 | 408 |
| Uncommanded z exploration | 45% | 461 | 3,688 |
| Independent velocity and heading | 5% | 51 | 408 |

The first two groups still draw 250-step segments with EMD priorities within
their own source. Reference resets and FB expert batches retain the 90/10 mix.
Exploration retains UFO's mixed z buffer and has no velocity labels. These
percentages describe collection, not replay minibatch quotas.

Each command environment samples every 100 policy ticks (2 s at 50 Hz) and
on its own reset. Six equally likely single-axis directions account for 6/9
of draws, mixed sticks for 2/9 and standing for 1/9. Each active single axis
has uniform magnitude in [0, 1]. Mixed axes share a unit budget. Limits from
the AMP8 strides are +0.807/−0.487 m/s forward/back, ±0.225 m/s lateral and
±0.743 rad/s yaw. The gait mixer interpolates between three forward speeds.
It smooths weights with a gain of 0.30 and uses the same weights for the
phase-aligned latent, yaw-frame velocity and integrated heading target.
The yaw target starts at the current pelvis heading on reset.

The training process reconstructs the standing pose and eight cyclic strides
from the training XML and the AMP8 clip metadata. The current Backward Encoder
refreshes the table every 100 ticks, using an eight-successor window within
each stride. No separately exported model, sim2sim directory or Reward Bank
is required. A reset or command change ends the context critic's bootstrap.
The new command lanes use the existing heading and planar velocity rewards.

Check `rollout_envs_per_rank` and `agent.train.command_rollout` in
`effective_config.json`. The training log reports `command/planar_error_mps`,
`command/heading_error_rad` and `command/valid_fraction` for this group only.
The valid fraction excludes reset transitions. Tracking continues to evaluate
the original 1,614 motion clips separately.

The `rp1_half_penalty`, `rp1_half_action_rate`, `rp1_half_action_rate_half_mass` and `rp1_ff` launchers use the Kinora dataset
`ufo/data/lafan_casbot02_50hz_10s.pkl` and the same 384M-step RP1 schedule
with a latent update interval of 10.

The `rp1_half_penalty` profile keeps the original Kinora Z10 position controller
with zero target velocity. In both the task and the FB auxiliary reward it halves
`penalty_action_rate` from −0.2 to −0.1, `action_jerk_l2` from −0.02 to −0.01
and `joint_acc_l2` from −5e-7 to −2.5e-7.
All other rewards, domain randomization and observation noise match the Z10 baseline.

The `rp1_half_action_rate` profile halves only `penalty_action_rate` to −0.1 in
both the task and the FB auxiliary reward. It keeps the original Z10 weights of
−0.02 for `action_jerk_l2` and −5e-7 for `joint_acc_l2`. Velocity feedforward stays off.
This profile sets `soft_dof_pos_limit` to 0.95 for all 27 joints. The XML joint
limits and the `limits_dof_pos` penalty weight of −10 stay unchanged.

The `rp1_half_action_rate_half_mass` experiment uses the original
`lcx_casbot02_kinora_updatez10_half_action_384` settings, including the 0.90
soft position limit and −0.1 action-rate weight. At startup it scales limb
masses by 0.9–1.1 (previously 0.8–1.2) and adds −1 to +1 kg to
`waist_yaw_link` (previously −2 to +2 kg). Body inertia still scales with
mass. The torso COM offset stays at ±0.04 m per axis.

The `rp1_ff` profile adds [scaled velocity feedforward](https://arxiv.org/pdf/2602.11321#page=6)
to the PD controller. Every 20 ms the controller computes
`dq_des = 0.5 * (q_des[t] - q_des[t-1]) / 0.02` from the Actor's scaled
position targets for hips, knees and arms (22 joints). Both ankles
(`leg_l5_joint`, `leg_l6_joint`, `leg_r5_joint`, `leg_r6_joint`) and
`waist_yaw_joint` keep zero target velocity and their usual damping.
The first command after each reset uses zero target velocity. Position and
velocity targets are held for four physics steps and share the same motor delay.

Use a separate run directory and export with the saved environment configuration.
The Actor's `.deploy.yaml` and both networks' `.meta.json` files carry
`joint_velocity_feedforward` and `velocity_feedforward_dt` for this profile.
The deployment controller must implement this command calculation outside ONNX.
Older profiles omit both fields and continue to use zero target velocity.

| Motor | Peak torque (N·m) | Roll-off starts (rad/s) | Zero drive torque (rad/s) |
| --- | ---: | ---: | ---: |
| 10020-12 | 150 | 10.577 | 14 |
| 6416 | 120 | 8.482 | 12.566 |
| 4315 | 75 | 9.739 | 12.2 |
| 4310 | 36 | 4.922 | 9.3 |

Use a fresh `--work-dir` for a new run if the previous RP1 directory contains
a checkpoint trained with `builtin_position`.

The G1, RP1 and G1 release profiles use the same Casbot02 observation history. The existing
`scripts/train_casbot02_no_lie_down.sh` selects G1 rewards with 0% lie-down resets.

The [g1_release profile](../configs/profiles/casbot02_g1_release.yaml) is based on the
[hardware checkpoint's original training configuration](https://huggingface.co/xuewang/ufo-g1-policy/blob/da3727034a058eae588a16af142764ee34bdada4/g1_policy/training_config.json).
Its FB auxiliary weights include body impact −1, foot slip −4 and foot stumble
−2. The binary undesired-contact weight is zero. For body impact, Casbot02 uses
its own pelvis, hip and shoulder body-name patterns. The joint gains are sampled
at reset in [0.85, 1.15] times nominal. Each link's mass and inertia are scaled
at startup in [0.9, 1.1], and robot sliding friction is sampled in [0.3, 1.6].
The actuator uses RP1's 0–2 physics-step command delay
(0, 5 or 10 ms at 200 Hz). Policy-frame delay and random joint torque injection
are disabled. FB updates use BF16 autocast with FP32 parameters. The reward
formulas and other randomization timing follow [RoboParty's public P-BFM implementation](https://github.com/Roboparty/P-BFM/tree/6bbee90e3b03cee8d8b5be9548b6eaa311464b3d/pbfm/envs/mjlab).

The Casbot02 RPO profile follows the [official RPO FB configuration](../configs/robots/rpo.yaml).
It uses 768,000,000 global steps, seed 52, BF16 updates and 5,120,000 replay
transitions per GPU. The training schedule saves the model every 16,384,000
steps and evaluates tracking every 3,276,800 steps. Its auxiliary rewards include
slip, joint power, rated joint speed and effort, and angular momentum. The motor
delay is sampled at reset from 0–4 physics steps (0–20 ms). Its RoboParty
actuator uses Casbot02's 27 joints and motor ratings. Like RPO, it multiplies
the policy action by 8, clips it to ±8, and applies a fixed scale of 0.4.
This allows joint targets up to ±3.2 rad from the default pose.
The torque–speed curve uses each ENCOS motor's rated output speed as the end
of its constant-torque region. Nominal joint dry friction is 0.05 N·m on the
four ankle axes and 0.01 N·m elsewhere. Startup randomization scales each by
0.8–1.2. The torso mass and COM randomizations target `waist_yaw_link`.
The Casbot02 collision shapes use RPO's four-dimensional contacts and contact
material for this profile. Robot sliding friction is sampled in [0.3, 1.6]
and takes priority over the floor friction.

Tracking evaluation during training supports the RoboParty actuator. The
Casbot02 native sim2sim launcher currently supports only `builtin_position`
actuators.

For the 2,560,000-transition replay used in earlier Casbot02 experiments, run
the same profile with an explicit buffer size and a separate output directory.

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 ./run_train.sh \
  --robot casbot02 --training-profile rpo --agent fb --gpu-ids all \
  --buffer-size 2560000 --work-dir runs/casbot02_fb_rpo_lie0_b2560000
```

## FB Training

FB defaults to width 1024 and six hidden layers with a shared critic trunk,
including for custom robots. G1, RP1 and RPO inherit these algorithm defaults. Use
`--network-width 2048` to override actor, Forward and critic width, or
`--no-shared-critic` for independent critics. See [critic topology](ARCHITECTURE.md#fb-critic-topology)
for the training implications. Use a separate `--work-dir` for each experiment.

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
./run_train.sh \
  --agent fb \
  --gpu-ids all \
  --use-wandb \
  --wandb-run-name ufo_fb_8gpu
```

## TeCH Training

TeCH has its own network preset and does not accept FB width/shared-critic options.

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
./run_train.sh \
  --agent tech \
  --gpu-ids all \
  --use-wandb \
  --wandb-run-name ufo_tech_8gpu
```


## Tracking Inference

Tracking, goal and reward videos render rollout qpos through the same MuJoCo
renderer and robot XML. Video frames are owned HWC uint8 RGB arrays; simulator
native rendering is not used by these exporters.

```bash
CUDA_VISIBLE_DEVICES=0 \
uv run python -m ufo.inference.tracking_inference \
  --model-folder runs/g1_fb \
  --device cuda:0 \
  --disable-dr \
  --disable-obs-noise \
  --save-mp4 \
  --motion-list 20
```

Motion IDs index the dataset actually loaded. The [full-sequence LaFAN index](#lafan-full-sequence-index)
below applies to `lafan_29dof.pkl`, not the default 862-clip training file.

When `--export-onnx` is enabled, `tracking_inference` exports a
robot-config-aware policy ONNX next to the checkpoint. The policy input split is
derived from the checkpoint model's `obs_space` and actor `input_filter`, and a
metadata JSON records the robot name, robot config path, XML path, controlled
joints, actor input dimensions, z dimension, actor observation dimension, and
output action dimension.

Current exports also write `<Model>.deploy.yaml` with the saved training
observation order/scales, history lengths, joint defaults, motor gains and action
scales. Keep the `.onnx`, `.meta.json` and `.deploy.yaml` together: metadata binds
the configuration to the ONNX hash. Tracking additionally writes
`backward_encoder.meta.json` for reference observation preprocessing. Reward z
files store NumPy arrays so deployment does not require PyTorch.

`history_oldest_first` in the metadata preserves the checkpoint's history order:
G1 uses newest-first and RP1 uses oldest-first. Export does not reorder policy
inputs. A deployment runtime must support and validate this order; the current
G1 deploy runtime rejects RP1's order.

The exported ONNX is tied to the checkpoint's robot, action, and observation
dimensions. One checkpoint cannot be reused across different robots. The deploy
branch remains G1-only unless a robot-specific deploy configuration is created.

Both policy and backward-encoder exporters live in `ufo/tools/export_onnx.py`.
The standalone backward-encoder command remains
`python -m ufo.tools.export_onnx`; use its `--help` for checkpoint,
output and verification options.

## Goal Inference

```bash
CUDA_VISIBLE_DEVICES=0 \
uv run python -m ufo.inference.goal_inference \
  --model-folder runs/g1_fb \
  --data-path ufo/data/lafan_29dof.pkl \
  --device cuda:0 \
  --disable-dr \
  --disable-obs-noise \
  --save-mp4 \
  --export-onnx
```

`goal_inference` accepts `--robot-config`, `--data-manifest`, `--dataset`, and
`--rebuild-motion-cache` with the same manifest behavior as tracking inference.
If no robot config is provided, inference reads it from the saved run, preserving training-time control and observation settings.
For G1, omitting `--goal-json` uses
`ufo/data/robots/g1/goal_frames_lafan29dof.json`. For non-G1 robots, pass a goal JSON
generated for the selected robot; the G1 goal JSON is not shared across robot
morphologies.

The bundled G1 JSON indexes the **full** `lafan_29dof.pkl`, not the training
clips saved in the run configuration. Always pass the matching `--data-path`.

For RP1, list the full dataset to choose a motion ID and name:

```bash
./run_inference.sh tracking --model-folder runs/rp1_fb \
  --data-path ufo/data/rp1_24dof_lafan_v7.pkl --list-motions
```

In the original RP1 LaFAN v7 data, ID 0 is `dance1_subject1`. Create a small
goal file (adjust the ID, exact name and frame indices if your data differs):

```bash
cat > /tmp/rp1_goals.json <<'JSON'
[{"motion_id": 0, "motion_name": "dance1_subject1", "frames": [0, 10, 20]}]
JSON
./run_inference.sh goal --model-folder runs/rp1_fb \
  --data-path ufo/data/rp1_24dof_lafan_v7.pkl \
  --goal-json /tmp/rp1_goals.json --save-mp4
```

Frames are zero-based indices in that motion. For TeCH, replace the run folder
with `runs/rp1_tech` (or `runs/g1_tech` for G1). RP1 tracking and FB reward use
the same commands as G1 with `--model-folder runs/rp1_fb`.

RPO FB uses the same commands with `runs/rpo_fb` and
`ufo/data/rpo_23dof_lafan_grounded.pkl`; use `--list-motions` before creating an
RPO-specific goal JSON.

## Short training check

`--smoke` runs at most 2048 steps, below the 10240-step warmup, so it checks
environment sampling and checkpoint saving but does not update weights.
To also check optimization and two-GPU synchronization:

```bash
CUDA_VISIBLE_DEVICES=0,1 ./run_train.sh --robot g1 --agent fb --gpu-ids all \
  --num-envs 16 --num-env-steps 24576 --buffer-size 32768 \
  --num-agent-updates 1 --disable-eval-prioritization \
  --work-dir runs/g1_fb_check
```

Replace `g1` with `rp1` or `rpo`, or `fb` with `tech` for the validated G1/RP1
combinations, and use a fresh run folder for each experiment. This validation command skips tracking evaluation/prioritization
and produces short-test weights. Check `checkpoint/train_status.json` for
`optimizer_steps > 0` and `checkpoint/distributed_sync.json` for synchronized
model state; it is not a training-quality or FPS benchmark.

## Reward Inference

Reward inference requires FB. TeCH supports tracking and goal inference only.
Use `./run_inference.sh reward --model-folder RUN --list-tasks` to inspect supported tasks.

```bash
CUDA_VISIBLE_DEVICES=0 \
uv run python -m ufo.inference.reward_inference \
  --model-folder runs/g1_fb \
  --device cuda:0 \
  --disable-dr \
  --disable-obs-noise \
  --num-samples 150000 \
  --n-inferences 1 \
  --save-mp4 \
  --export-onnx
```

Reward inference reads the saved rank-0 replay; additional rank buffers are not required.
It reads the current nested `next` transition fields and calls
`model.reward_wr_inference`; flat `next_*` fields and cached `B` vectors are unsupported.

`reward_inference` also accepts `--robot-config`, `--data-manifest`,
`--dataset`, and `--rebuild-motion-cache`. G1 keeps the full default reward task
set. For non-G1 robots, the first robot-config-aware path is limited to
robot-config-aware rollout/relabel setup and root/locomotion tasks such as
`move-ego-*` and `rotate-z-*`; arm, crouch, sit-on-ground, and other
G1-semantics tasks require robot-specific reward semantics and are rejected
early. The exported ONNX and reward/goal outputs remain tied to the checkpoint's
robot, action, and observation dimensions. The deploy branch remains G1-only
unless a robot-specific deploy config is created.


## Fixed training execution

GPU training uses FP32 parameters/data with TF32 permitted, compiled network
forwards, fused Adam, manual 128 MiB gradient buckets and trajectory replay.
RP1 FB additionally enables BF16 mixed-precision update forwards through
`train.use_bf16_amp`; G1 FB leaves that flag disabled. For runtime ownership, see [execution and ownership](ARCHITECTURE.md#runtime-and-state-boundaries)
for details and [validation](ARCHITECTURE.md#validation-and-evidence) for checks
and their limits.

## LaFAN full-sequence index

The following 40 IDs apply only to `ufo/data/lafan_29dof.pkl`, with the original
full-sequence ordering. The default training dataset,
`ufo/data/lafan_29dof_10s-clipped.pkl`, contains 862 clips with a different index.
Custom imports or reordered datasets also have their own motion IDs; do not use
this table to interpret their evaluation rows or `--motion-list` values.

| id | name |
|---:|:-----|
| 0 | `fallAndGetUp1_subject4` |
| 1 | `dance1_subject3` |
| 2 | `dance2_subject4` |
| 3 | `fightAndSports1_subject1` |
| 4 | `jumps1_subject1` |
| 5 | `fight1_subject3` |
| 6 | `run1_subject5` |
| 7 | `dance1_subject2` |
| 8 | `walk1_subject5` |
| 9 | `run2_subject1` |
| 10 | `sprint1_subject4` |
| 11 | `jumps1_subject5` |
| 12 | `sprint1_subject2` |
| 13 | `walk2_subject1` |
| 14 | `walk3_subject4` |
| 15 | `walk3_subject2` |
| 16 | `fallAndGetUp2_subject3` |
| 17 | `dance1_subject1` |
| 18 | `fight1_subject5` |
| 19 | `fallAndGetUp1_subject5` |
| 20 | `fallAndGetUp2_subject2` |
| 21 | `walk3_subject3` |
| 22 | `jumps1_subject2` |
| 23 | `walk2_subject4` |
| 24 | `run1_subject2` |
| 25 | `walk1_subject1` |
| 26 | `run2_subject4` |
| 27 | `walk3_subject1` |
| 28 | `dance2_subject5` |
| 29 | `dance2_subject1` |
| 30 | `walk4_subject1` |
| 31 | `dance2_subject2` |
| 32 | `walk2_subject3` |
| 33 | `fallAndGetUp1_subject1` |
| 34 | `walk1_subject2` |
| 35 | `fallAndGetUp3_subject1` |
| 36 | `dance2_subject3` |
| 37 | `fight1_subject2` |
| 38 | `walk3_subject5` |
| 39 | `fightAndSports1_subject4` |


## Unified entrypoints and goal identity

Use `./run_train.sh --robot g1|rp1|rpo --agent fb|tech` and
`./run_inference.sh tracking|reward|goal --model-folder RUN`.
Robot YAML remains available through `--robot-config` for custom robots.
Tracking accepts `--list-motions`, `--motion-name NAME ...` and `--motion-list ID ...`.
Names must be exact dataset keys or unambiguous filename stems.

Goal files select frames from the loaded dataset. Inference checks motion ID/name
agreement. To also bind a file to a robot and joint order, use this envelope:

```json
{
  "robot_name": "rp1_24dof",
  "control_joint_names": ["replace_with_all_control_joints_in_order"],
  "goals": [{"motion_id": 1, "motion_name": "dance1_subject2", "frames": [100]}]
}
```

Replace joint names and motion selectors with the actual robot/dataset values.
The previous list-of-goals format is still accepted, but carries no robot identity.
Do not use the G1 default goal list with clipped training data or RP1 data.

### Joint-position MAE tools

`python -m ufo.tools.evaluate_mae tracking --model-folder RUN --data-path MOTIONS`
uses the same latent calculation as tracking inference for FB and TeCH. Evaluation
always runs headless with domain randomization and observation noise disabled;
the redundant `--agent`, `--headless`, `--disable-dr` and `--disable-obs-noise` flags
have been removed from this tool. The JSON report records `model_type`.

`python -m ufo.tools.evaluate_mae goal --model-folder RUN --goal-json GOALS`
validates robot metadata when present, motion IDs and motion names. Negative or
out-of-range goal frames are skipped, as in goal inference.

All inference rollouts run offscreen. Use `--save-mp4` for videos; the unused
`--headless` option has been removed from inference and goal MAE commands.
Inference loads omit training target networks while strictly checking the remaining
weights. ONNX export copies only its actor/encoder and observation normalizer.
Reward inference accepts the current trajectory replay format, including rank-zero
snapshots; older flat replay buffers are no longer supported.

The standalone helpers are `ufo.tools.motion_data` (formerly `ufo.tools.data`)
and `ufo.tools.evaluate_mae` (formerly `ufo.tools.evaluate`). Use the new module
names; the training and inference shell entrypoints are unchanged.
