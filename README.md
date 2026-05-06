# Dropbear walking — Isaac Lab RL environment

Two training tiers modeled on [`unitree_rl_lab`](https://github.com/unitreerobotics/unitree_rl_lab/)'s H1
velocity task:

| Task ID                              | Envs | Terrain    | Iters  | Target hardware            |
|--------------------------------------|------|------------|--------|----------------------------|
| `Isaac-Dropbear-Velocity-Local-v0`   | 256  | flat       | 2,000  | workstation GPU (smoke)    |
| `Isaac-Dropbear-Velocity-v0`         | 4096 | cobblestone curriculum | 50,000 | NVIDIA Brev cloud GPU |
| `Isaac-Dropbear-Velocity-Play-v0`    | 32   | (play)     | —      | anywhere — load a ckpt     |
| `Isaac-Dropbear-Walk-Direct-v0`      | 1024 | flat (legacy) | —   | LEGACY / SKRL (kept for bc)|

The ManagerBased + RSL-RL path (`Isaac-Dropbear-Velocity-*`) is the actively
maintained one. The `-Direct-v0` SKRL task is kept only for backwards
compatibility.

---

## 0a. Install the extension as an editable package (one-time)

`dropbear_walk` is not pip-installed by default. The official Isaac Lab
training scripts only do `import isaaclab_tasks` — for `Isaac-Dropbear-*`
tasks to register, the package must be importable. Run once:

```shell
# Windows
P:\IsaacLab\IsaacLab\isaaclab.bat -p -m pip install -e source\extensions\dropbear_walk

# Linux / Brev
./isaaclab.sh -p -m pip install -e source/extensions/dropbear_walk
```

Editable install — edits to any `.py` file take effect on the next Python
launch without reinstalling.

> **Warp CUDA warning on startup?**
> If you see `Warp CUDA error 36: API call is not supported in the installed
> CUDA driver`, your NVIDIA driver is older than what Warp was built against.
> Warp falls back to CPU kernels and Isaac Lab itself uses PyTorch CUDA
> (unaffected), so this is non-fatal — but for full GPU acceleration
> upgrade to NVIDIA driver ≥ 550 (Game Ready / Studio).

---

## 0b. First-run verification (mandatory)

Before training, confirm the body-name regexes in
`isaaclab_asset/dropbear.py` match the actual prim names in the articulation:

```shell
# Windows
P:\IsaacLab\IsaacLab\isaaclab.bat -p source\extensions\dropbear_walk\scripts\inspect_bodies.py

# Linux / Brev
./isaaclab.sh -p source/extensions/dropbear_walk/scripts/inspect_bodies.py
```

You should see a non-empty match list for both:

- `TORSO_BODY = 'world'`
- `FOOT_BODIES_REGEX = r'(LL|RL)_skateboard_bearing_.*'`

If either prints `[!!] NO MATCH`, copy a body name from the candidate list into
`isaaclab_asset/dropbear.py` (`TORSO_BODY` or `FOOT_BODIES_REGEX`) and re-run.
The contact-sensor / termination logic depends on these matching.

---

## 1. Local smoke test (workstation GPU)

Confirms reward signals are moving before committing hours of cloud compute.
256 flat-ground envs, 2,000 iters, checkpoint every 25 iters.

```shell
# Windows
P:\IsaacLab\IsaacLab\isaaclab.bat -p scripts\reinforcement_learning\rsl_rl\train.py ^
    --task Isaac-Dropbear-Velocity-Local-v0 --headless

# Linux / Brev
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py \
    --task Isaac-Dropbear-Velocity-Local-v0 --headless
```

Watch for:
- `Mean reward / rew_track_lin_vel_xy` climbing off the noise floor in the
  first ~200 iters.
- `rew_alive` staying near +0.15 (means episodes aren't terminating on torso
  contact every step).
- `rew_flat_orientation_l2` trending toward 0.

Checkpoints land in `logs/rsl_rl/dropbear_velocity_local/<run>/`.

---

## 2. Full training on NVIDIA Brev

4096 envs with the cobblestone terrain curriculum.

```shell
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py \
    --task Isaac-Dropbear-Velocity-v0 --headless
```

Logs land in `logs/rsl_rl/dropbear_velocity/<run>/`. Save intervals are every
100 iters (vs 25 locally) to cut IO overhead.

### Syncing checkpoints back from Brev

```shell
# From a local shell, after an `ssh` session exits, pull the whole run:
rsync -avz brev:IsaacLab/logs/rsl_rl/dropbear_velocity/ \
            P:/IsaacLab/IsaacLab/logs/rsl_rl/dropbear_velocity/
```

---

## 3. Play / visualize a trained policy

```shell
# Windows — latest checkpoint from dropbear_velocity
P:\IsaacLab\IsaacLab\isaaclab.bat -p scripts\reinforcement_learning\rsl_rl\play.py ^
    --task Isaac-Dropbear-Velocity-Play-v0

# Linux
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/play.py \
    --task Isaac-Dropbear-Velocity-Play-v0
```

The `Play-v0` env uses only 32 envs and clamps the command range to
`limit_ranges` (the curriculum's final band) for a clean demo.

To point at a specific checkpoint:

```shell
... play.py --task Isaac-Dropbear-Velocity-Play-v0 \
    --checkpoint logs/rsl_rl/dropbear_velocity/2026-04-23_12-34-56/model_20000.pt
```

---

## Architecture (high level)

Mirrors `unitree_rl_lab.tasks.locomotion.robots.h1.velocity_env_cfg`:

- **Actions**: 22-DOF joint-position target offsets (head excluded), scale 0.25,
  use_default_offset=True. 50 Hz policy over 200 Hz physics.
- **Observations**:
  - _Policy (actor)_: base ang vel, projected gravity, velocity cmd,
    joint_pos_rel (22), joint_vel_rel (22), last_action (22),
    gait_phase (sin/cos at 0.6s period). All noised.
  - _Critic_: same + base_lin_vel + joint_effort (22), no noise. Asymmetric.
- **Commands**: `UniformLevelVelocityCommandCfg` with curriculum expansion
  toward `limit_ranges` (`lin_x∈[-0.3, 1.0]`, `lin_y∈±0.3`, `yaw∈±0.5`).
- **Rewards** (17 terms): see `velocity_env_cfg.py::RewardsCfg`. Key shapers:
  `feet_gait` (phase contract, period=0.6s, offset=[0,0.5]),
  `feet_clearance` (+2 when swinging high at non-trivial horizontal velocity),
  `joint_deviation_*` per body region, `base_height` (target=1.0m).
- **Domain randomization**: friction 0.3–1.0 (64 buckets),
  torso mass add ±(-1, +3) kg, periodic ±0.5 m/s push every 5 s.
- **Terminations**: time_out + root below 0.4 m + illegal contact on torso.

Full details in:
- `velocity_env_cfg.py` — scene, actions, obs, rewards, events, terminations, curriculum.
- `agents/rsl_rl_ppo_cfg.py` — PPO hyperparameters (3 variants).
- `isaaclab_asset/dropbear.py` — articulation config, 5-group actuators, exported joint-name lists.
- `mdp/` — custom reward / observation / command / curriculum functions.

---

## Prerequisites

- Isaac Lab (this extension lives at
  `P:/IsaacLab/IsaacLab/source/extensions/dropbear_walk` on the user's machine).
- RSL-RL — already vendored with Isaac Lab; no separate pip install needed.
- For legacy `Isaac-Dropbear-Walk-Direct-v0` only: `pip install skrl[torch]`.
