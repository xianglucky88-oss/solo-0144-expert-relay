"""Expert Relay: deterministic sparse MoE forward execution and backward relay."""

from expertrelay.backward import *  # noqa: F401,F403
from expertrelay.backward import __all__ as _backward_all
from expertrelay.backward import (  # noqa: F401
    BackwardResult,
    BackwardSession,
    ExpertGradients,
    GradientCoordinator,
    GradientReceipt,
    TokenInputGradient,
    backward,
)
from expertrelay.diagnostics.sweep import capacity_sweep
from expertrelay.dispatch.worker import execute
from expertrelay.errors import ContractError, IncompleteBatch
from expertrelay.forward import ForwardResult, forward
from expertrelay.model.affine import Affine
from expertrelay.model.batch import Batch
from expertrelay.model.expert import Expert
from expertrelay.model.token import Token
from expertrelay.model.topology import Topology
from expertrelay.routing.policy import Policy
from expertrelay.session import Session

__all__ = [
    "Affine", "Batch", "ContractError", "Expert", "ForwardResult", "IncompleteBatch",
    "Policy", "Session", "Token", "Topology", "capacity_sweep", "execute", "forward",
    *(_backward_all),
]
