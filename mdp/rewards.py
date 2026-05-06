# Copyright (c) 2025, Hyperspawn Robotics.
# All rights reserved.
#
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
"""Custom reward terms for Dropbear walking, ported from `unitree_rl_lab`.

These layer on top of Isaac Lab's stock velocity-env rewards. In particular:
  - `feet_gait` — phase contract: rewards matching a commanded gait clock.
  - `foot_clearance_reward` — rewards swinging feet for lifting off the ground,
    gated by tanh(foot_xy_velocity) so standing feet don't get penalized.
  - `energy` — dimensionally meaningful Σ|τ|·|q̇| in lieu of separate torque +
    velocity penalties.
  - `joint_mirror` — bilateral-symmetry shaping for humanoid gaits.
  - `stand_still` — default-pose penalty when commanded velocity ≈ 0.
  - `feet_too_near` — discourage feet colliding with each other.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg


def _t(x: torch.Tensor) -> torch.Tensor:
    """Return x as a torch tensor — converts Warp GPU arrays (zero-copy) if needed."""
    if isinstance(x, torch.Tensor):
        return x
    import warp as wp
    return wp.to_torch(x)


if TYPE_CHECKING:
    from isaaclab.assets import Articulation, RigidObject
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.sensors import ContactSensor


# -----------------------------------------------------------------------------
# Joint penalties
# -----------------------------------------------------------------------------


def energy(
    env: "ManagerBasedRLEnv",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize Σ|τ|·|q̇| over the selected joints — dimensionally `power`."""
    asset: Articulation = env.scene[asset_cfg.name]
    qvel = _t(asset.data.joint_vel)[:, asset_cfg.joint_ids]
    qfrc = _t(asset.data.applied_torque)[:, asset_cfg.joint_ids]
    return torch.sum(torch.abs(qvel) * torch.abs(qfrc), dim=-1)


def stand_still(
    env: "ManagerBasedRLEnv",
    command_name: str = "base_velocity",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """L1 pose deviation from default, gated to only fire when commanded vel ≈ 0."""
    asset: Articulation = env.scene[asset_cfg.name]
    reward = torch.sum(
        torch.abs(_t(asset.data.joint_pos) - _t(asset.data.default_joint_pos)), dim=1
    )
    cmd_norm = torch.norm(env.command_manager.get_command(command_name), dim=1)
    return reward * (cmd_norm < 0.1).float()


# -----------------------------------------------------------------------------
# Feet rewards
# -----------------------------------------------------------------------------


def feet_slide(
    env: "ManagerBasedRLEnv",
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize feet sliding while in contact. Dropbear-aware multi-body variant.

    Isaac Lab's upstream ``feet_slide`` multiplies ``contacts`` (shape
    ``[N_envs, N_sensor_bodies]``) element-wise with ``body_vel`` (shape
    ``[N_envs, N_asset_bodies]``), which requires both counts to match.
    Dropbear's skateboard-bearing regex resolves to different counts in the
    articulation body list vs. the contact-sensor prim list (extra collision
    sub-prims counted by the sensor).

    Here we aggregate independently:
      - ``contact``: ``True`` if ANY sensor body has net force > 1 N.
      - ``slide_vel``: sum of |lateral velocity| over ALL asset foot bodies.

    The product penalises sliding whenever any bearing is on the ground.
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    contacts = (
        _t(contact_sensor.data.net_forces_w_history)[:, :, sensor_cfg.body_ids, :]
        .norm(dim=-1).max(dim=1)[0] > 1.0
    )  # (num_envs, num_sensor_bodies)
    any_contact = contacts.any(dim=-1).float()  # (num_envs,)

    asset = env.scene[asset_cfg.name]
    body_vel = _t(asset.data.body_lin_vel_w)[:, asset_cfg.body_ids, :2]
    total_slide = body_vel.norm(dim=-1).sum(dim=-1)  # (num_envs,)

    return total_slide * any_contact


def foot_clearance_reward(
    env: "ManagerBasedRLEnv",
    asset_cfg: SceneEntityCfg,
    target_height: float,
    std: float,
    tanh_mult: float,
) -> torch.Tensor:
    """Exp-kernel reward on how close each foot's height is to `target_height`.

    Gated by tanh(|foot_xy_vel| · tanh_mult) so feet that are standing still
    (stance) aren't penalized for being on the ground.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    foot_z_target_error = torch.square(
        _t(asset.data.body_pos_w)[:, asset_cfg.body_ids, 2] - target_height
    )
    foot_velocity_tanh = torch.tanh(
        tanh_mult
        * torch.norm(
            _t(asset.data.body_lin_vel_w)[:, asset_cfg.body_ids, :2], dim=2
        )
    )
    reward = foot_z_target_error * foot_velocity_tanh
    return torch.exp(-torch.sum(reward, dim=1) / std)


def feet_too_near(
    env: "ManagerBasedRLEnv",
    threshold: float = 0.2,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Clip(threshold − ‖foot0 − foot1‖, min=0) — nonzero only when feet too close."""
    asset: Articulation = env.scene[asset_cfg.name]
    feet_pos = _t(asset.data.body_pos_w)[:, asset_cfg.body_ids, :]
    distance = torch.norm(feet_pos[:, 0] - feet_pos[:, 1], dim=-1)
    return (threshold - distance).clamp(min=0)


# -----------------------------------------------------------------------------
# Feet gait rewards
# -----------------------------------------------------------------------------


def feet_gait(
    env: "ManagerBasedRLEnv",
    period: float,
    offset: list[float],
    sensor_cfg: SceneEntityCfg,
    threshold: float = 0.5,
    command_name: str | None = None,
) -> torch.Tensor:
    """Phase-contract gait reward.

    A global clock cycles with `period` seconds. Leg `i` is expected in STANCE
    when ``(phase + offset[i]) mod 1 < threshold``. We reward environments whose
    actual foot-contact state matches the expected stance/swing binary for every
    leg. Typical bipedal use: ``offset = [0.0, 0.5]``, ``threshold = 0.55``.

    Masked to zero when the commanded velocity is below 0.1 m/s (so the policy
    isn't forced to march in place).

    **Multi-body feet**: Unlike H1 which has one contact body per foot, Dropbear
    has several skateboard-bearing prims per foot. ``sensor_cfg.body_ids`` will
    therefore contain more entries than ``len(offset)``. The bodies are assumed
    to be ordered by leg (e.g., all LL_* bodies before all RL_* bodies, which is
    the ordering the USD and Isaac Lab's resolver produce). We split body_ids
    into ``len(offset)`` equal-sized groups and use ``any()`` to determine
    whether the leg is in contact.
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    is_contact = (
        _t(contact_sensor.data.current_contact_time)[:, sensor_cfg.body_ids] > 0
    )  # (num_envs, num_foot_bodies)

    global_phase = (
        (env.episode_length_buf * env.step_dt) % period / period
    ).unsqueeze(1)

    num_legs = len(offset)
    phases = [(global_phase + off) % 1.0 for off in offset]
    leg_phase = torch.cat(phases, dim=-1)  # (num_envs, num_legs)

    # Group contact bodies by leg. Bodies are ordered by leg in the contact
    # sensor (LL first, RL second), so we split evenly and any() per group.
    num_bodies = is_contact.shape[1]
    grp = num_bodies // num_legs  # bodies per leg (floor; last group gets remainder)

    reward = torch.zeros(env.num_envs, dtype=torch.float, device=env.device)
    for i in range(num_legs):
        start = i * grp
        end = start + grp if i < num_legs - 1 else num_bodies
        is_contact_leg = is_contact[:, start:end].any(dim=-1)  # (num_envs,)
        is_stance = leg_phase[:, i] < threshold
        reward = reward + (~(is_stance ^ is_contact_leg)).float()

    if command_name is not None:
        cmd_norm = torch.norm(
            env.command_manager.get_command(command_name), dim=1
        )
        reward = reward * (cmd_norm > 0.1).float()
    return reward


# -----------------------------------------------------------------------------
# Bilateral symmetry shaping
# -----------------------------------------------------------------------------


def joint_mirror(
    env: "ManagerBasedRLEnv",
    asset_cfg: SceneEntityCfg,
    mirror_joints: list[list[str]],
) -> torch.Tensor:
    """Penalize L2(q_left − q_right) for each specified (left_name, right_name) pair.

    Useful for encouraging symmetric gaits. `mirror_joints` is e.g.:
        [["LH_yaw", "RH_yaw"], ["LH_pitch", "RH_pitch"], ...]
    """
    asset: Articulation = env.scene[asset_cfg.name]
    if not hasattr(env, "joint_mirror_joints_cache") or env.joint_mirror_joints_cache is None:
        env.joint_mirror_joints_cache = [
            [asset.find_joints(joint_name) for joint_name in joint_pair]
            for joint_pair in mirror_joints
        ]
    joint_pos = _t(asset.data.joint_pos)
    reward = torch.zeros(env.num_envs, device=env.device)
    for joint_pair in env.joint_mirror_joints_cache:
        reward = reward + torch.sum(
            torch.square(
                joint_pos[:, joint_pair[0][0]]
                - joint_pos[:, joint_pair[1][0]]
            ),
            dim=-1,
        )
    reward = reward * (1.0 / len(mirror_joints) if len(mirror_joints) > 0 else 0.0)
    return reward
