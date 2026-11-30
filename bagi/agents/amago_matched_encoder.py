"""Use the same public policy information as BAGI's recurrent DQN."""

import torch
from amago.nets.tstep_encoders import FFTstepEncoder


class MatchedTstepEncoder(FFTstepEncoder):
    """Remove extra reward/action input at the encoder, not from actual replay.

    The native 994-vector already includes previous executed action, but not
    reward. Keep AMAGO's numeric 4 sentinel so InputNorm excludes padding.
    """

    def __init__(self, obs_space, rl2_space, **kwargs):
        if {"specify_obs_keys", "hide_rewards", "hide_rl2s"} & kwargs.keys():
            raise ValueError("public feature selection is fixed")
        super().__init__(obs_space, rl2_space, specify_obs_keys=["observation"], **kwargs)

    def forward(self, obs, rl2s, log_dict=None):
        pad = (rl2s == 4).all(-1, keepdim=True)
        mask_pad = (obs["action_mask"] == 4).all(-1, keepdim=True)
        if not torch.equal(pad, mask_pad):
            raise ValueError("padding mismatch at encoder")
        matched = torch.where(pad, rl2s, torch.zeros_like(rl2s))
        return super().forward(obs, matched, log_dict=log_dict)
