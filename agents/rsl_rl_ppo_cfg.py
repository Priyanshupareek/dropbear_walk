# Copyright (c) 2025, Hyperspawn Robotics.
# All rights reserved.
#
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
"""RSL-RL PPO hyperparameters for the Dropbear velocity walking task.

Mirrors `unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg.BasePPORunnerCfg`
so the training curve should be directly comparable to Unitree's H1/G1.

Three runner variants:
  - `DropbearVelocityPPORunnerCfg` — full 50k-iter training config for cloud/Brev.
  - `DropbearVelocityPlayPPORunnerCfg` — identical; used when playing back.
  - `DropbearVelocityLocalPPORunnerCfg` — 2000 iters + `save_interval=25`, for
    fast workstation smoke tests.
"""
from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import (
    RslRlOnPolicyRunnerCfg,
    RslRlPpoActorCriticCfg,
    RslRlPpoAlgorithmCfg,
)


@configclass
class DropbearVelocityPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """Full training run — default target for cloud."""

    num_steps_per_env = 24
    max_iterations = 50000
    save_interval = 25
    experiment_name = "dropbear_velocity"
    # Enabled 2026-04-24 after a PPO-update NaN crash on iter 0: an
    # un-normalized rollout observation ended up with an extreme magnitude
    # that produced NaN logits on the first minibatch forward pass. Running
    # mean/std normalization wraps every obs dim to ~N(0,1) statistics and
    # prevents a single out-of-distribution obs (from the 91-joint
    # articulation's reset transient) from poisoning the whole batch.
    # Unitree H1's config also uses empirical normalization — this is the
    # safer default for locomotion RL.
    empirical_normalization = True
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        # Reduced from 0.01: with 22 action dims the entropy is ~38 nats,
        # giving an entropy gradient contribution of 0.01*38=0.38 — 36×
        # larger than the surrogate loss (~0.011). The policy was increasing
        # action std every iteration (1.0→1.38 over 900 iters) while reward
        # stagnated, because entropy dominated the task gradient. Humanoid
        # walking doesn't need explicit entropy regularisation — exploration
        # comes from the init_noise_std and reset diversity. Setting to 0.001
        # reduces the entropy contribution to ~0.038, letting the surrogate
        # signal guide the policy instead.
        entropy_coef=0.001,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class DropbearVelocityPlayPPORunnerCfg(DropbearVelocityPPORunnerCfg):
    """Inherits everything from the training config; the `play.py` script uses
    the same network + algorithm settings and just loads the checkpoint."""

    experiment_name = "dropbear_velocity"


@configclass
class DropbearVelocityLocalPPORunnerCfg(DropbearVelocityPPORunnerCfg):
    """Workstation smoke test: 2000 iterations, save every 25."""

    max_iterations = 2000
    save_interval = 25
    experiment_name = "dropbear_velocity_local"
