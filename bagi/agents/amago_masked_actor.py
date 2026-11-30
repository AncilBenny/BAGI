"""Optional adapter for AMAGO 54c25ab; requires actual upstream integration tests."""

import torch
from amago.agent import Agent
from amago.nets.actor_critic import Actor
from amago.nets.policy_dists import Discrete, _Categorical

from bagi.agents.amago_mask_contract import buffer_probs, masked_probs, validate_batch


class ExactReplayDiscrete(Discrete):
    """Avoid smoothing executed one-hot actions into illegal critic inputs."""

    def action_from_buffer(self, action: torch.Tensor) -> torch.Tensor:
        return buffer_probs(action)


class MaskedActor(Actor):
    """Reuse upstream MLP; restrict all gamma heads to the public action mask."""

    def __init__(self, state_dim, action_dim, discrete, gammas, **kwargs):
        if not discrete:
            raise ValueError("discrete actions required")
        super().__init__(state_dim, action_dim, discrete, gammas,
                         discrete_dist_type=ExactReplayDiscrete, **kwargs)

    def forward(self, state, log_dict=None, straight_from_obs=None):
        if straight_from_obs is None or "action_mask" not in straight_from_obs:
            raise ValueError("public action_mask required")
        logits = self.actor_network_forward(state, log_dict, straight_from_obs)
        return _Categorical(probs=masked_probs(logits, straight_from_obs["action_mask"]))


class MaskedAgent(Agent):
    """Apply validation at the upstream replay and rollout entry points."""

    def __init__(self, *args, **kwargs):
        if "actor_type" in kwargs or "pass_obs_keys_to_actor" in kwargs:
            raise ValueError("masked actor and observation key are fixed")
        super().__init__(*args, actor_type=MaskedActor,
                         pass_obs_keys_to_actor=["action_mask"], **kwargs)

    def forward(self, batch, log_step):
        validate_batch(batch)
        return super().forward(batch, log_step)

    def get_values(self, batch):
        if any(module.training for module in self.modules()):
            raise ValueError("call eval() before read-only value diagnostics")
        validate_batch(batch)
        return super().get_values(batch)

    @torch.no_grad()
    def get_actions(self, obs, rl2s, time_idxs, hidden_state=None, sample=True):
        if any(module.training for module in self.modules()):
            raise ValueError("call eval() before rollout; no input-statistic updates")
        mask = obs["action_mask"]
        if not (((mask == 0) | (mask == 1)).all() and (mask == 1).any(-1).all()):
            raise ValueError("rollout cannot contain padded or empty masks")
        actions, hidden = super().get_actions(obs, rl2s, time_idxs, hidden_state, sample)
        if not (mask.gather(-1, actions) == 1).all():
            raise ValueError("upstream actor selected an illegal action")
        return actions, hidden
