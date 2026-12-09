"""Engine entry point alias; implementation lives in :mod:`expertrelay.backward.core`."""

from expertrelay.backward.core import *  # noqa: F401,F403
from expertrelay.backward.core import (  # noqa: F401
    BackwardResult, ExpertGradients, TokenInputGradient, backward, backward_plan,
    expert_backward,
)
