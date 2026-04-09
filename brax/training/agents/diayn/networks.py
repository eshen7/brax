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

"""DIAYN networks."""

from typing import Any, Literal, Mapping, Sequence, Tuple

from brax.training import distribution
from brax.training import networks
from brax.training import types
from brax.training.types import PRNGKey
import flax
from flax import linen
import jax
import jax.numpy as jnp


@flax.struct.dataclass
class DIAYNNetworks:
  policy_network: networks.FeedForwardNetwork
  q_network: networks.FeedForwardNetwork
  discriminator_network: networks.FeedForwardNetwork
  parametric_action_distribution: distribution.ParametricDistribution


def make_inference_fn(diayn_networks: DIAYNNetworks, num_skills: int):
  """Creates params and inference function for the DIAYN agent."""

  def make_policy(
      params: types.PolicyParams,
      deterministic: bool = False,
  ) -> types.Policy:

    def policy(
        observations: types.Observation, key_sample: PRNGKey
    ) -> Tuple[types.Action, types.Extra]:
      logits = diayn_networks.policy_network.apply( # obs one hot added by wrapper
          *params, observations
      )
      if deterministic:
        return (
            diayn_networks.parametric_action_distribution.mode(logits),
            {},
        )
      return (
          diayn_networks.parametric_action_distribution.sample(
              logits, key_sample
          ),
          {},
      )

    return policy

  return make_policy


def make_discriminator_network(
    obs_size: int,
    num_skills: int,
    preprocess_observations_fn: types.PreprocessObservationFn = types.identity_observation_preprocessor,
    hidden_layer_sizes: Sequence[int] = (256, 256),
    activation: networks.ActivationFn = linen.relu,
    kernel_init: networks.Initializer = jax.nn.initializers.lecun_uniform(),
) -> networks.FeedForwardNetwork:
  """Creates a discriminator network: raw_obs -> skill logits."""
  discriminator_module = networks.MLP(
      layer_sizes=list(hidden_layer_sizes) + [num_skills],
      activation=activation,
      kernel_init=kernel_init,
  )

  def apply(processor_params, discriminator_params, obs):
    obs = preprocess_observations_fn(obs, processor_params)
    return discriminator_module.apply(discriminator_params, obs)

  dummy_obs = jnp.zeros((1, obs_size))
  return networks.FeedForwardNetwork(
      init=lambda key: discriminator_module.init(key, dummy_obs),
      apply=apply,
  )


def make_diayn_networks(
    observation_size: int,
    action_size: int,
    num_skills: int,
    preprocess_observations_fn: types.PreprocessObservationFn = types.identity_observation_preprocessor,
    hidden_layer_sizes: Sequence[int] = (256, 256),
    activation: networks.ActivationFn = linen.relu,
    policy_network_layer_norm: bool = False,
    q_network_layer_norm: bool = False,
    distribution_type: Literal['normal', 'tanh_normal'] = 'tanh_normal',
    noise_std_type: Literal['scalar', 'log'] = 'scalar',
    init_noise_std: float = 1.0,
    state_dependent_std: bool = False,
    policy_network_kernel_init_fn: networks.Initializer = jax.nn.initializers.lecun_uniform,
    policy_network_kernel_init_kwargs: Mapping[str, Any] | None = None,
    q_network_kernel_init_fn: networks.Initializer = jax.nn.initializers.lecun_uniform,
    q_network_kernel_init_kwargs: Mapping[str, Any] | None = None,
) -> DIAYNNetworks:
  """Make DIAYN networks.

  Args:
    observation_size: Size of the raw observation (before skill concatenation).
    action_size: Size of the action space.
    num_skills: Number of discrete skills.
    preprocess_observations_fn: Observation preprocessor (normalizer). Operates
      on raw obs of size observation_size.
    hidden_layer_sizes: Sizes of hidden layers for all networks.
    activation: Activation function.
    policy_network_layer_norm: Whether to use layer norm in policy network.
    q_network_layer_norm: Whether to use layer norm in Q network.
    distribution_type: Type of action distribution.
    noise_std_type: Type of noise std parameterization.
    init_noise_std: Initial noise std.
    state_dependent_std: Whether std depends on state.
    policy_network_kernel_init_fn: Kernel initializer for policy network.
    policy_network_kernel_init_kwargs: Kwargs for policy kernel initializer.
    q_network_kernel_init_fn: Kernel initializer for Q network.
    q_network_kernel_init_kwargs: Kwargs for Q kernel initializer.

  Returns:
    DIAYNNetworks with policy, Q, and discriminator networks.
  """
  policy_kernel_init_kwargs = policy_network_kernel_init_kwargs or {}
  q_kernel_init_kwargs = q_network_kernel_init_kwargs or {}

  augmented_obs_size = observation_size + num_skills

  def augmented_preprocess_fn(obs, processor_params): # for normalizing only raw obs
    raw_obs = obs[..., :observation_size]
    skill_onehot = obs[..., observation_size:]
    normalized_raw = preprocess_observations_fn(raw_obs, processor_params)
    return jnp.concatenate([normalized_raw, skill_onehot], axis=-1)

  parametric_action_distribution: distribution.ParametricDistribution
  if distribution_type == 'normal':
    parametric_action_distribution = distribution.NormalDistribution(
        event_size=action_size
    )
  elif distribution_type == 'tanh_normal':
    parametric_action_distribution = distribution.NormalTanhDistribution(
        event_size=action_size
    )
  else:
    raise ValueError(
        f'Unsupported distribution type: {distribution_type}. Must be one'
        ' of "normal" or "tanh_normal".'
    )
  policy_network = networks.make_policy_network(
      parametric_action_distribution.param_size,
      augmented_obs_size,
      preprocess_observations_fn=augmented_preprocess_fn,
      hidden_layer_sizes=hidden_layer_sizes,
      activation=activation,
      layer_norm=policy_network_layer_norm,
      distribution_type=distribution_type,
      noise_std_type=noise_std_type,
      init_noise_std=init_noise_std,
      state_dependent_std=state_dependent_std,
      kernel_init=policy_network_kernel_init_fn(policy_kernel_init_kwargs),
  )
  q_network = networks.make_q_network(
      augmented_obs_size,
      action_size,
      preprocess_observations_fn=augmented_preprocess_fn,
      hidden_layer_sizes=hidden_layer_sizes,
      activation=activation,
      layer_norm=q_network_layer_norm,
      kernel_init=q_network_kernel_init_fn(**q_kernel_init_kwargs),
  )
  discriminator_network = make_discriminator_network(
      obs_size=observation_size,
      num_skills=num_skills,
      preprocess_observations_fn=preprocess_observations_fn,
      hidden_layer_sizes=hidden_layer_sizes,
      activation=activation,
  )
  return DIAYNNetworks(
      policy_network=policy_network,
      q_network=q_network,
      discriminator_network=discriminator_network,
      parametric_action_distribution=parametric_action_distribution,
  )
