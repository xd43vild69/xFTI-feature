"""Torch-free pieces of LTX 2.3's timestep schedule.

Mirrors Lightricks' ltx-trainer `ShiftedLogitNormalTimestepSampler`: the logit-normal's *mean*
moves with the video token count (more tokens, noisier), rather than a flow-matching shift
applied to sigma afterwards. Kept free of torch so the constants and the formula are covered
by tests in the hub environment.
"""
from __future__ import annotations

MIN_TOKENS = 1024
MAX_TOKENS = 4096
MIN_MU = 0.95
MAX_MU = 2.05

# Percentile offsets (in std units) of the standard normal used to stretch the sigmoid's
# range to [0, 1]: 0.5th and 99.9th percentile.
NORMAL_005_PERCENTILE = -2.5758293035489004
NORMAL_999_PERCENTILE = 3.090232306167813

UNIFORM_PROB = 0.1
EPS = 1e-3


def shifted_logit_normal_mu(seq_len: int) -> float:
    """Mean of the logit-normal for a video of `seq_len` tokens (linear, unclamped)."""
    slope = (MAX_MU - MIN_MU) / (MAX_TOKENS - MIN_TOKENS)
    intercept = MIN_MU - slope * MIN_TOKENS
    return slope * float(seq_len) + intercept
