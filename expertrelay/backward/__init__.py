"""Backward relay: per-token upstream gradients to input and expert parameters.

Public entry points::

    from expertrelay.backward import backward, BackwardResult
    result = backward(topology, batch, policy, upstream_gradients)

For interleaved multi-batch collection use :class:`GradientCoordinator` with
:class:`GradientReceipt` messages (JSON codec in :mod:`expertrelay.backward.wire`).
"""

from expertrelay.backward.book import GradientBook, GradientState
from expertrelay.backward.coordinator import (
    BackwardCoordinator,
    BackwardRegistry,
    GradientCollector,
    GradientCoordinator,
    GradientRegistry,
)
from expertrelay.backward.core import (
    BackpropResult,
    BackwardResult,
    ExpertGradient,
    ExpertGradients,
    ExpertJobGradients,
    GradientResult,
    TokenGradient,
    TokenInputGradient,
    backward,
    backward_plan,
    backward_pass,
    backprop,
    backpropagate,
    coerce_upstream,
    compute_backward,
    compute_gradients,
    expert_backward,
    gradients,
    run_backward,
    relu_mask,
)
from expertrelay.backward.receipt import (
    GradientBatch,
    GradientReceipt,
    GradientReply,
    GradientSubmission,
    TokenGradientReceipt,
    TokenUpstream,
    UpstreamGradient,
    UpstreamGradients,
    UpstreamReceipt,
    UpstreamSubmission,
)
from expertrelay.backward.session import (
    BackpropSession,
    BackwardSession,
    GradientSession,
)
from expertrelay.backward.wire import (
    pack_gradient,
    pack_gradient_receipt,
    pack_gradients,
    pack_upstream,
    unpack_gradient,
    unpack_gradient_receipt,
    unpack_gradients,
    unpack_upstream,
)

__all__ = [
    "BackpropResult", "BackpropSession", "BackwardCoordinator", "BackwardRegistry",
    "BackwardResult", "BackwardSession", "ExpertGradient", "ExpertGradients",
    "ExpertJobGradients", "GradientBatch", "GradientBook", "GradientCollector",
    "GradientCoordinator", "GradientReceipt", "GradientRegistry", "GradientReply",
    "GradientResult", "GradientSession", "GradientState", "GradientSubmission",
    "TokenGradient", "TokenGradientReceipt", "TokenInputGradient", "TokenUpstream",
    "UpstreamGradient", "UpstreamGradients", "UpstreamReceipt", "UpstreamSubmission",
    "backward", "backward_plan", "backward_pass", "backprop", "backpropagate",
    "coerce_upstream", "compute_backward", "compute_gradients", "expert_backward",
    "gradients", "pack_gradient",
    "pack_gradient_receipt", "pack_gradients", "pack_upstream", "relu_mask",
    "run_backward", "unpack_gradient", "unpack_gradient_receipt", "unpack_gradients",
    "unpack_upstream",
]
