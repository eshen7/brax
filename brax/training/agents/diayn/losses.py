# Copyright 2026 The Brax Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""DIAYN losses.

See: https://arxiv.org/abs/1802.06070
"""

from typing import Any

from brax.training import types
from brax.training.agents.diayn import networks as diayn_networks
from brax.training.types import Params
from brax.training.types import PRNGKey
import jax
import jax.numpy as jnp

Transition = types.Transition


def make_losses(
    diayn_network: diayn_networks.DIAYNNetworks,
    reward_scaling: float,
    discounting: float,
    action_size: int,
    num_skills: int,
):
  """Creates the DIAYN losses."""

  target_entropy = -0.5 * action_size
  policy_network = diayn_network.policy_network
  q_network = diayn_network.q_network
  discriminator_network = diayn_network.discriminator_network
  parametric_action_distribution = diayn_network.parametric_action_distribution
  log_p_z = -jnp.log(jnp.float32(num_skills))

  def _extract_skill(transitions: Transition) -> jnp.ndarray:
    """Extract skill index from the observation's one-hot suffix.

    Using the observation rather than extras avoids a mismatch at episode
    boundaries where SkillWrapper has already resampled a new skill into
    nstate.info but the observation still carries the old (correct) skill.
    """
    skill_onehot = transitions.observation[..., -num_skills:]
    return jnp.argmax(skill_onehot, axis=-1)

  def discriminator_loss(
      discriminator_params: Params,
      normalizer_params: Any,
      transitions: Transition,
  ) -> jnp.ndarray:
    """Cross-entropy loss for the skill discriminator."""
    raw_obs = transitions.extras['state_extras']['raw_obs']
    skill_int = _extract_skill(transitions)
    logits = discriminator_network.apply(
        normalizer_params, discriminator_params, raw_obs
    )
    loss = -jnp.mean(
        jax.nn.log_softmax(logits)[jnp.arange(logits.shape[0]), skill_int]
    )
    return loss

  def compute_intrinsic_reward(
      discriminator_params: Params,
      normalizer_params: Any,
      transitions: Transition,
  ) -> jnp.ndarray:
    """Compute DIAYN intrinsic reward: log q(z|s') - log p(z)."""
    raw_next_obs = transitions.extras['state_extras']['raw_next_obs']
    skill_int = _extract_skill(transitions)
    logits = discriminator_network.apply(
        normalizer_params,
        jax.lax.stop_gradient(discriminator_params),
        raw_next_obs,
    )
    log_q_z_s = jax.nn.log_softmax(logits)[
        jnp.arange(logits.shape[0]), skill_int
    ]
    return log_q_z_s - log_p_z

  def alpha_loss(
      log_alpha: jnp.ndarray,
      policy_params: Params,
      normalizer_params: Any,
      transitions: Transition,
      key: PRNGKey,
  ) -> jnp.ndarray:
    """Eq 18 from https://arxiv.org/pdf/1812.05905.pdf."""
    dist_params = policy_network.apply(
        normalizer_params, policy_params, transitions.observation
    )
    action = parametric_action_distribution.sample_no_postprocessing(
        dist_params, key
    )
    log_prob = parametric_action_distribution.log_prob(dist_params, action)
    alpha = jnp.exp(log_alpha)
    alpha_loss = alpha * jax.lax.stop_gradient(-log_prob - target_entropy)
    return jnp.mean(alpha_loss)

  def critic_loss(
      q_params: Params,
      policy_params: Params,
      normalizer_params: Any,
      target_q_params: Params,
      alpha: jnp.ndarray,
      discriminator_params: Params,
      transitions: Transition,
      key: PRNGKey,
  ) -> jnp.ndarray:
    q_old_action = q_network.apply(
        normalizer_params, q_params, transitions.observation, transitions.action
    )
    next_dist_params = policy_network.apply(
        normalizer_params, policy_params, transitions.next_observation
    )
    next_action = parametric_action_distribution.sample_no_postprocessing(
        next_dist_params, key
    )
    next_log_prob = parametric_action_distribution.log_prob(
        next_dist_params, next_action
    )
    next_action = parametric_action_distribution.postprocess(next_action)
    next_q = q_network.apply(
        normalizer_params,
        target_q_params,
        transitions.next_observation,
        next_action,
    )
    next_v = jnp.min(next_q, axis=-1) - alpha * next_log_prob

    intrinsic_reward = compute_intrinsic_reward(
        discriminator_params, normalizer_params, transitions
    )

    target_q = jax.lax.stop_gradient(
        intrinsic_reward * reward_scaling
        + transitions.discount * discounting * next_v
    )
    q_error = q_old_action - jnp.expand_dims(target_q, -1)

    truncation = transitions.extras['state_extras']['truncation']
    q_error *= jnp.expand_dims(1 - truncation, -1)

    q_loss = 0.5 * jnp.mean(jnp.square(q_error))
    return q_loss

  def actor_loss(
      policy_params: Params,
      normalizer_params: Any,
      q_params: Params,
      alpha: jnp.ndarray,
      transitions: Transition,
      key: PRNGKey,
  ) -> jnp.ndarray:
    dist_params = policy_network.apply(
        normalizer_params, policy_params, transitions.observation
    )
    action = parametric_action_distribution.sample_no_postprocessing(
        dist_params, key
    )
    log_prob = parametric_action_distribution.log_prob(dist_params, action)
    action = parametric_action_distribution.postprocess(action)
    q_action = q_network.apply(
        normalizer_params, q_params, transitions.observation, action
    )
    min_q = jnp.min(q_action, axis=-1)
    actor_loss = alpha * log_prob - min_q
    return jnp.mean(actor_loss)

  return alpha_loss, critic_loss, actor_loss, discriminator_loss
