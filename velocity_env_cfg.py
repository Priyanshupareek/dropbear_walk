# Copyright (c) 2025, Hyperspawn Robotics.
# All rights reserved.
#
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
"""Dropbear velocity-tracking walking environment (ManagerBasedRL).

Mirrors `unitree_rl_lab/tasks/locomotion/robots/h1/velocity_env_cfg.py`, with
Dropbear-specific asset, joint-name regexes, and body references. Produces the
standard Isaac Lab managers:

  - Scene: terrain generator (flat + cobblestones), robot, contact forces on
    every link (air-time tracked), height scanner on torso.
  - Actions: 22-dim JointPositionAction on body joints (head stays at default
    PD target — Stewart-platform head is not driven by the walking policy).
  - Observations: asymmetric actor/critic — PolicyCfg is noised, CriticCfg
    gets privileged base_lin_vel + joint_effort.
  - Commands: UniformLevelVelocityCommand with a curriculum that widens the
    commanded range once tracking reward > 0.8 * weight.
  - Rewards: task tracking (heading-frame exp) + 13 regularization and gait
    shaping terms (feet_gait, foot_clearance, energy, joint_deviation by body
    region, undesired_contacts, etc.).
  - Terminations: time_out + root_height + base_contact.
  - Events: startup DR (friction buckets, torso mass add), reset state
    randomization, interval push.
  - Curriculum: terrain_levels_vel + lin_vel_cmd_levels.

Two concrete env classes:
  - `DropbearVelocityEnvCfg` — the training env (4096 envs by default).
  - `DropbearVelocityPlayEnvCfg` — inference/eval (32 envs, command range
    pinned to limit_ranges so the visualizer shows aggressive maneuvers).

A third `DropbearVelocityLocalEnvCfg` subclass with num_envs=256 + flat terrain
only is registered for fast local smoke tests on a workstation GPU.
"""
from __future__ import annotations

import math

import isaaclab.sim as sim_utils
import isaaclab.terrains as terrain_gen
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, RayCasterCfg, patterns
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR, ISAACLAB_NUCLEUS_DIR
from isaaclab.utils.noise import UniformNoiseCfg as Unoise

from .isaaclab_asset.dropbear import (
    ALL_JOINTS,
    ARM_JOINTS,
    BODY_POLICY_JOINTS,
    DROPBEAR_CFG,
    FOOT_BODIES_REGEX,
    HIP_JOINTS,
    PG_JOINTS,
    TORSO_BODY,
    WALK_POLICY_JOINTS,
)
from .mdp import (  # noqa: F401 — all referenced by string in configclass fields
    UniformLevelVelocityCommandCfg,
)
from . import mdp


# -----------------------------------------------------------------------------
# Terrain
# -----------------------------------------------------------------------------

COBBLESTONE_ROAD_CFG = terrain_gen.TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=9,
    num_cols=21,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    difficulty_range=(0.0, 1.0),
    use_cache=False,
    sub_terrains={
        # Start 100 % flat. Add rough/stairs patches below once the flat-ground
        # policy is landing rewards > 0.6 on track_lin_vel_xy.
        "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=1.0),
    },
)


# -----------------------------------------------------------------------------
# Scene
# -----------------------------------------------------------------------------


@configclass
class DropbearSceneCfg(InteractiveSceneCfg):
    """Scene: terrain + robot + contact sensors + height scanner + sky light."""

    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=COBBLESTONE_ROAD_CFG,
        max_init_terrain_level=COBBLESTONE_ROAD_CFG.num_rows - 1,
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
        debug_vis=False,
    )

    robot: ArticulationCfg = DROPBEAR_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

    # Height scanner on the torso — wired up for eventual rough-terrain obs.
    # Currently commented out of the observations (see ObservationsCfg below).
    height_scanner = RayCasterCfg(
        prim_path=f"{{ENV_REGEX_NS}}/Robot/{TORSO_BODY}",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=(1.6, 1.0)),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
    )

    # Contact sensor on every link — air-time tracking is required by
    # `feet_gait` and `feet_slide`. `history_length=3` lets termination terms
    # inspect recent contact history.
    contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*",
        history_length=3,
        track_air_time=True,
    )

    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(intensity=750.0),
    )


# -----------------------------------------------------------------------------
# Events (domain randomization)
# -----------------------------------------------------------------------------


@configclass
class EventCfg:
    """Startup + reset + interval events. Modest DR — matches Unitree's baseline.

    Not included here (on purpose, until we know the gait works): motor-strength
    randomization, joint-friction randomization, PD-gain randomization. Layer
    these in from GR00T-WholeBodyControl once the policy walks reliably.
    """

    # ---- startup ----
    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.3, 1.0),
            "dynamic_friction_range": (0.3, 1.0),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 64,
        },
    )

    add_base_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=TORSO_BODY),
            "mass_distribution_params": (-1.0, 3.0),
            "operation": "add",
        },
    )

    # ---- reset ----
    base_external_force_torque = EventTerm(
        func=mdp.apply_external_force_torque,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=TORSO_BODY),
            "force_range": (0.0, 0.0),
            "torque_range": (-0.0, 0.0),
        },
    )

    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {
                "x": (-0.5, 0.5),
                "y": (-0.5, 0.5),
                "yaw": (-math.pi, math.pi),
            },
            "velocity_range": {
                "x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.0, 0.0),
                "roll": (0.0, 0.0), "pitch": (0.0, 0.0), "yaw": (0.0, 0.0),
            },
        },
    )

    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_scale,
        mode="reset",
        params={
            # Position + velocity randomization restored 2026-04-24 d after the
            # smoke test got stuck at 100 % base_height termination / 18-step
            # episodes across 600+ iters. Diagnosis: with position_range=(1,1)
            # and velocity_range=(-0.1,0.1), every env reset to the same near-
            # deterministic pose and fell the same way, so action noise was the
            # only exploration source — insufficient to escape the "do nothing,
            # fall" local minimum. Restoring modest reset diversity so different
            # envs experience different fall modes, giving the policy a gradient
            # to learn against.
            "position_range": (0.5, 1.5),
            # Velocity range tightened 2026-04-24: Dropbear has 91 articulated
            # joints (63 of them parasitic-parallel-mechanism joints held by
            # stiff PD k=2000). Starting all of them with ±1 rad/s excited
            # high-frequency ringing through the coupled articulation and
            # produced occasional NaN observations that crashed PPO's first
            # learning update. The actual NaN root cause turned out to be the
            # k=2000 stiff PD on all 63 parasitics, not the reset velocity.
            # With the velocity caps (20 m/s, 50 rad/s) and obs clips now in
            # place, ±0.5 rad/s is safe and provides exploration diversity.
            "velocity_range": (-0.5, 0.5),
        },
    )

    # ---- interval ----
    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(5.0, 5.0),
        params={"velocity_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5)}},
    )


# -----------------------------------------------------------------------------
# Commands
# -----------------------------------------------------------------------------


@configclass
class CommandsCfg:
    """Velocity commands with level-based auto-widening range."""

    base_velocity = UniformLevelVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(10.0, 10.0),
        rel_standing_envs=0.02,
        rel_heading_envs=1.0,
        heading_command=False,
        debug_vis=True,
        ranges=UniformLevelVelocityCommandCfg.Ranges(
            lin_vel_x=(-0.1, 0.1),
            lin_vel_y=(-0.1, 0.1),
            ang_vel_z=(-0.1, 0.1),
        ),
        limit_ranges=UniformLevelVelocityCommandCfg.Ranges(
            lin_vel_x=(-0.3, 1.0),
            lin_vel_y=(-0.3, 0.3),
            ang_vel_z=(-0.5, 0.5),
        ),
    )


# -----------------------------------------------------------------------------
# Actions
# -----------------------------------------------------------------------------


@configclass
class ActionsCfg:
    """22-dim joint-position action. Head's 6 lead-screws are NOT in the policy
    output (they stay at default PD target via the implicit actuator).
    """

    joint_pos = mdp.JointPositionActionCfg(
        asset_name="robot",
        # 14-joint walking policy: legs + pelvis + shoulder yaw.
        # Reduced from 22 (BODY_POLICY_JOINTS) — full arms add noise during
        # the balance-learning phase. Switch back to BODY_POLICY_JOINTS once
        # the policy walks stably.
        joint_names=WALK_POLICY_JOINTS,
        scale=0.5,  # raised from 0.25 — hips need ~30° (0.52 rad) ROM for walking
        use_default_offset=True,
    )


# -----------------------------------------------------------------------------
# Observations (asymmetric actor/critic)
# -----------------------------------------------------------------------------


@configclass
class ObservationsCfg:
    """Asymmetric obs: policy gets noisy low-level obs + history, critic gets
    privileged `base_lin_vel` + `joint_effort` (and no noise).
    """

    @configclass
    class PolicyCfg(ObsGroup):
        """Actor observation group.

        Clips added 2026-04-24 after iter-121 NaN crash: some rare physics
        edge case was producing a NaN in one env/step out of ~744k; the clip
        ensures finite numbers reach the network. Clip bounds are set
        generously (3–5× typical observed range) so they don't mask signal
        in healthy rollouts.
        """

        base_ang_vel = ObsTerm(
            func=mdp.base_ang_vel,
            scale=0.2,
            noise=Unoise(n_min=-0.2, n_max=0.2),
            clip=(-10.0, 10.0),  # pre-scale so effective policy clip is ±2
        )
        projected_gravity = ObsTerm(
            func=mdp.projected_gravity,
            noise=Unoise(n_min=-0.05, n_max=0.05),
            clip=(-1.0, 1.0),  # it's a unit vector; anything outside is bad
        )
        velocity_commands = ObsTerm(
            func=mdp.generated_commands, params={"command_name": "base_velocity"}
        )
        joint_pos_rel = ObsTerm(
            func=mdp.joint_pos_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=WALK_POLICY_JOINTS)},
            noise=Unoise(n_min=-0.01, n_max=0.01),
            clip=(-10.0, 10.0),
        )
        joint_vel_rel = ObsTerm(
            func=mdp.joint_vel_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=WALK_POLICY_JOINTS)},
            scale=0.05,
            noise=Unoise(n_min=-1.5, n_max=1.5),
            clip=(-100.0, 100.0),
        )
        last_action = ObsTerm(func=mdp.last_action, clip=(-10.0, 10.0))
        gait_phase = ObsTerm(func=mdp.gait_phase, params={"period": 0.6})

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()

    @configclass
    class CriticCfg(ObsGroup):
        """Critic observation group — includes privileged state."""

        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, scale=0.2)
        projected_gravity = ObsTerm(func=mdp.projected_gravity)
        velocity_commands = ObsTerm(
            func=mdp.generated_commands, params={"command_name": "base_velocity"}
        )
        joint_pos_rel = ObsTerm(
            func=mdp.joint_pos_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=WALK_POLICY_JOINTS)},
        )
        joint_vel_rel = ObsTerm(
            func=mdp.joint_vel_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=WALK_POLICY_JOINTS)},
            scale=0.05,
        )
        joint_effort = ObsTerm(
            func=mdp.joint_effort,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=WALK_POLICY_JOINTS)},
            scale=0.01,
        )
        last_action = ObsTerm(func=mdp.last_action)
        gait_phase = ObsTerm(func=mdp.gait_phase, params={"period": 0.6})

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    critic: CriticCfg = CriticCfg()


# -----------------------------------------------------------------------------
# Rewards
# -----------------------------------------------------------------------------


@configclass
class RewardsCfg:
    """17-term reward bundle matching Unitree H1's locomotion config."""

    # -- task tracking (positive) --
    track_lin_vel_xy = RewTerm(
        func=mdp.track_lin_vel_xy_yaw_frame_exp,
        weight=1.0,
        params={"command_name": "base_velocity", "std": math.sqrt(0.25)},
    )
    track_ang_vel_z = RewTerm(
        func=mdp.track_ang_vel_z_exp,
        weight=0.5,
        params={"command_name": "base_velocity", "std": math.sqrt(0.25)},
    )
    # Increased from 0.15: with foot-level root (z≈0.02) all negative rewards
    # dominate. Policy needs a strong signal to prefer staying upright over
    # doing nothing and falling.
    alive = RewTerm(func=mdp.is_alive, weight=0.5)

    # -- base regularization (negative) --
    # Reduced from -2.0: Dropbear's articulation root is at foot level, so
    # lin_vel_z_l2 penalises foot lift — directly fighting the gait reward.
    # Normal walking has 2-5 cm of vertical CoM oscillation; -0.5 still
    # discourages bouncing without suppressing the stepping motion.
    base_linear_velocity = RewTerm(func=mdp.lin_vel_z_l2, weight=-0.5)
    base_angular_velocity = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.5)
    joint_acc = RewTerm(
        func=mdp.joint_acc_l2,
        weight=-2.5e-7,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=WALK_POLICY_JOINTS)},
    )
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.05)
    dof_pos_limits = RewTerm(
        func=mdp.joint_pos_limits,
        weight=-5.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=WALK_POLICY_JOINTS)},
    )
    energy = RewTerm(
        func=mdp.energy,
        weight=-2.0e-5,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=WALK_POLICY_JOINTS)},
    )

    # -- posture deviation (keep chassis square, arms relaxed) --
    joint_deviation_arms = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.5,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=ARM_JOINTS)},
    )
    joint_deviation_pelvis = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-1.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=PG_JOINTS)},
    )
    joint_deviation_hips = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-1.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=HIP_JOINTS)},
    )

    # -- robot pose --
    flat_orientation_l2 = RewTerm(func=mdp.flat_orientation_l2, weight=-1.0)
    # base_height_l2 disabled: Dropbear's articulation root "world" is at foot
    # level (z ≈ 0.02). With target_height=1.0 this term gives a constant
    # -9.6 penalty per step regardless of robot behaviour, burying the task
    # reward signal. flat_orientation_l2 already penalises tilting/falling.
    # base_height = RewTerm(
    #     func=mdp.base_height_l2,
    #     weight=-10.0,
    #     params={"target_height": 1.0},
    # )

    # -- feet / gait --
    gait = RewTerm(
        func=mdp.feet_gait,
        weight=0.5,
        params={
            "period": 0.6,
            "offset": [0.0, 0.5],  # left leg 0, right leg 0.5 — opposite phase
            "threshold": 0.55,
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FOOT_BODIES_REGEX),
        },
    )
    feet_slide = RewTerm(
        func=mdp.feet_slide,
        weight=-0.2,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=FOOT_BODIES_REGEX),
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FOOT_BODIES_REGEX),
        },
    )
    feet_clearance = RewTerm(
        func=mdp.foot_clearance_reward,
        weight=2.0,
        params={
            "std": 0.05,
            "tanh_mult": 2.0,
            "target_height": 0.15,
            "asset_cfg": SceneEntityCfg("robot", body_names=FOOT_BODIES_REGEX),
        },
    )
    feet_contact_forces = RewTerm(
        func=mdp.contact_forces,
        weight=-0.0002,
        params={
            "threshold": 500.0,
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FOOT_BODIES_REGEX),
        },
    )

    # -- undesired contacts anywhere that isn't a foot --
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=-1.0,
        params={
            "threshold": 1.0,
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                # Negative lookahead: anything that is NOT a skateboard bearing.
                body_names=["(?!.*skateboard.*).*"],
            ),
        },
    )


# -----------------------------------------------------------------------------
# Terminations
# -----------------------------------------------------------------------------


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    # bad_orientation replaces the old root_height_below_minimum termination.
    # root_height_below_minimum was checking root_pos_w[:, 2] < 0.4, but
    # Dropbear's articulation root "world" is at foot level (z ≈ 0.02 at
    # spawn) — not pelvis level. Every episode terminated on step 1 because
    # 0.02 < 0.4. bad_orientation detects actual falls (robot tilting past
    # 70° from upright) regardless of which body is the articulation root.
    bad_orientation = DoneTerm(
        func=mdp.bad_orientation,
        params={"limit_angle": math.radians(70)},
    )
    # base_contact = DoneTerm(
    #     func=mdp.illegal_contact,
    #     params={
    #         "sensor_cfg": SceneEntityCfg("contact_forces", body_names=[TORSO_BODY]),
    #         "threshold": 1.0,
    #     },
    # )


# -----------------------------------------------------------------------------
# Curriculum
# -----------------------------------------------------------------------------


@configclass
class CurriculumCfg:
    terrain_levels = CurrTerm(func=mdp.terrain_levels_vel)
    lin_vel_cmd_levels = CurrTerm(mdp.lin_vel_cmd_levels)


# -----------------------------------------------------------------------------
# Env (training)
# -----------------------------------------------------------------------------


@configclass
class DropbearVelocityEnvCfg(ManagerBasedRLEnvCfg):
    """Full training config. 4096 envs, cobblestone terrain, 20s episodes.

    Used for the `Dropbear-Velocity-v0` task. For local smoke tests use
    `DropbearVelocityLocalEnvCfg` (256 envs, flat terrain).
    """

    scene: DropbearSceneCfg = DropbearSceneCfg(num_envs=4096, env_spacing=2.5)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        self.decimation = 4
        self.episode_length_s = 20.0
        # dt=0.005 → 200 Hz physics; decimation=4 → 50 Hz policy.
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material

        # Contact sensor at physics rate; height scanner at policy rate.
        self.scene.contact_forces.update_period = self.sim.dt
        self.scene.height_scanner.update_period = self.decimation * self.sim.dt

        # Terrain curriculum on if we have one.
        if getattr(self.curriculum, "terrain_levels", None) is not None:
            if self.scene.terrain.terrain_generator is not None:
                self.scene.terrain.terrain_generator.curriculum = True
        else:
            if self.scene.terrain.terrain_generator is not None:
                self.scene.terrain.terrain_generator.curriculum = False


# -----------------------------------------------------------------------------
# Env (play / evaluation)
# -----------------------------------------------------------------------------


@configclass
class DropbearVelocityPlayEnvCfg(DropbearVelocityEnvCfg):
    """For interactive play/eval: 32 envs, small terrain, command range pinned
    to `limit_ranges` so the policy is challenged at max commanded velocity.
    """

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 32
        if self.scene.terrain.terrain_generator is not None:
            self.scene.terrain.terrain_generator.num_rows = 2
            self.scene.terrain.terrain_generator.num_cols = 10
        self.commands.base_velocity.ranges = self.commands.base_velocity.limit_ranges


# -----------------------------------------------------------------------------
# Env (local smoke test on workstation GPU)
# -----------------------------------------------------------------------------


@configclass
class DropbearVelocityLocalEnvCfg(DropbearVelocityEnvCfg):
    """Small-scale variant for fast local iteration on a single workstation GPU.

    256 envs on flat terrain only. A few-hundred-iter smoke test should show
    `track_lin_vel_xy` reward moving off the noise floor within 10 min of wall
    time on an RTX 40-series. Once that's confirmed, switch to `v0` for the
    Brev/cloud run.
    """

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 256
        # Switch to an infinite flat plane.
        #
        # "generator" terrain derives env-origins from tile centres — with only
        # N_tiles terrain tiles and num_envs > N_tiles, multiple environments
        # share the same origin and stack on top of each other visually.
        # terrain_type="plane" places envs purely on the env_spacing grid so
        # all 256 robots are spread correctly without any tile-count constraint.
        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None
        self.scene.terrain.max_init_terrain_level = 0
        # Humanoid needs more clearance than 2.5 m (its own width + neighbour).
        # 4 m gives ~2 m clearance each side which is enough to not visually
        # collide with neighbours and avoids edge-case physics interactions.
        self.scene.env_spacing = 4.0
        # Turn off terrain_levels curriculum (flat plane, no difficulty levels).
        self.curriculum.terrain_levels = None
