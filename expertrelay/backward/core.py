"""Analytic backward pass for a frozen Expert Relay mixture batch.

The forward computation for one routed token is::

    y = sum_k w_k * E_{e_k}(x)

where ``E_e(x) = project_e(ReLU(expand_e(x)))``.  During backpropagation the
admitted seats (the frozen ``Plan``) and the renormalized mixture weights
(``admitted_weights``) are constants -- gradients do not flow through routing
or softmax.  The ReLU convention is ``ReLU'(0) = 0`` (strictly positive
pre-activations pass gradient).

Tokens with no admitted seat are pure residual fallbacks: their output is the
original input vector, so the upstream gradient is passed through unchanged
and the token contributes nothing to any expert parameter gradient.

Gradients for the same expert are summed over every job of the batch, so an
expert selected several times returns its batch-total gradient.
"""

from dataclasses import dataclass
from math import fsum
from typing import Mapping, Sequence

from expertrelay.errors import ContractError
from expertrelay.model.batch import Batch
from expertrelay.model.expert import Expert
from expertrelay.model.topology import Topology
from expertrelay.model.vectors import Vector, vector
from expertrelay.routing.plan import Plan, RouteState
from expertrelay.routing.planner import make_plan
from expertrelay.routing.policy import Policy
from expertrelay.reduction.weights import admitted_weights

# A token upstream gradient may arrive as a vector aligned with batch order, a
# mapping keyed by token name, or a sequence of (token name, vector) rows.
UpstreamInput = (
    Sequence[Vector]
    | Mapping[str, Vector]
    | Sequence[tuple[str, Vector]]
)


@dataclass(frozen=True, slots=True)
class ExpertJobGradients:
    """Gradients produced by backpropagating one expert job (one token seat)."""

    input_gradient: Vector
    expand_weights: tuple[Vector, ...]
    expand_bias: Vector
    project_weights: tuple[Vector, ...]
    project_bias: Vector

    @property
    def grad_input(self) -> Vector:
        return self.input_gradient

    @property
    def d_expand_weights(self) -> tuple[Vector, ...]:
        return self.expand_weights

    @property
    def d_expand_bias(self) -> Vector:
        return self.expand_bias

    @property
    def d_project_weights(self) -> tuple[Vector, ...]:
        return self.project_weights

    @property
    def d_project_bias(self) -> Vector:
        return self.project_bias

    def __iter__(self):
        yield self.input_gradient
        yield self.expand_weights
        yield self.expand_bias
        yield self.project_weights
        yield self.project_bias


@dataclass(frozen=True, slots=True)
class TokenInputGradient:
    """Per-token backward result: gradient of the loss wrt the token input."""

    token: str
    input_gradient: Vector
    upstream: Vector
    state: RouteState

    @property
    def gradient(self) -> Vector:
        return self.input_gradient

    @property
    def grad(self) -> Vector:
        return self.input_gradient

    @property
    def input(self) -> Vector:
        return self.input_gradient

    @property
    def grad_input(self) -> Vector:
        return self.input_gradient

    @property
    def input_grad(self) -> Vector:
        return self.input_gradient

    @property
    def hidden_grad(self) -> Vector:
        return self.input_gradient

    @property
    def hidden(self) -> Vector:
        """Alias matching :class:`expertrelay.reduction.output.TokenResult`."""
        return self.input_gradient

    def __iter__(self):
        yield self.token
        yield self.input_gradient


# Backwards-compatible short name for the per-token row.
TokenGradient = TokenInputGradient


@dataclass(frozen=True, slots=True)
class ExpertGradients:
    """Batch-total parameter gradients for one admitted expert."""

    expert: str
    rank: int
    selections: int
    expand_weights: tuple[Vector, ...]
    expand_bias: Vector
    project_weights: tuple[Vector, ...]
    project_bias: Vector

    @property
    def name(self) -> str:
        return self.expert

    @property
    def weight_gradient(self) -> tuple[Vector, ...]:
        return self.expand_weights

    @property
    def bias_gradient(self) -> Vector:
        return self.expand_bias

    @property
    def grad_expand_weights(self) -> tuple[Vector, ...]:
        return self.expand_weights

    @property
    def grad_expand_bias(self) -> Vector:
        return self.expand_bias

    @property
    def grad_project_weights(self) -> tuple[Vector, ...]:
        return self.project_weights

    @property
    def grad_project_bias(self) -> Vector:
        return self.project_bias

    @property
    def w1(self) -> tuple[Vector, ...]:
        return self.expand_weights

    @property
    def b1(self) -> Vector:
        return self.expand_bias

    @property
    def w2(self) -> tuple[Vector, ...]:
        return self.project_weights

    @property
    def b2(self) -> Vector:
        return self.project_bias

    @property
    def expand_weight_gradient(self) -> tuple[Vector, ...]:
        return self.expand_weights

    @property
    def expand_bias_gradient(self) -> Vector:
        return self.expand_bias

    @property
    def project_weight_gradient(self) -> tuple[Vector, ...]:
        return self.project_weights

    @property
    def project_bias_gradient(self) -> Vector:
        return self.project_bias

    @property
    def dW1(self) -> tuple[Vector, ...]:
        return self.expand_weights

    @property
    def db1(self) -> Vector:
        return self.expand_bias

    @property
    def dW2(self) -> tuple[Vector, ...]:
        return self.project_weights

    @property
    def db2(self) -> Vector:
        return self.project_bias

    def __iter__(self):
        yield self.expand_weights
        yield self.expand_bias
        yield self.project_weights
        yield self.project_bias


ExpertGradient = ExpertGradients


@dataclass(frozen=True, slots=True)
class BackwardResult:
    """All gradients for one delivered batch under its frozen plan."""

    plan: Plan
    token_gradients: tuple[TokenInputGradient, ...]
    expert_gradients: tuple[ExpertGradients, ...]

    @property
    def tokens(self) -> tuple[TokenInputGradient, ...]:
        return self.token_gradients

    @property
    def token_grads(self) -> tuple[TokenInputGradient, ...]:
        return self.token_gradients

    @property
    def experts(self) -> tuple[ExpertGradients, ...]:
        return self.expert_gradients

    @property
    def expert_grads(self) -> tuple[ExpertGradients, ...]:
        return self.expert_gradients

    @property
    def plan_signature(self) -> str:
        return self.plan.signature

    @property
    def topology_signature(self) -> str:
        return self.plan.topology_signature

    @property
    def batch(self) -> Batch:
        return self.plan.batch

    def input_gradients(self) -> tuple[Vector, ...]:
        """Token input gradients in stable batch order."""
        return tuple(row.input_gradient for row in self.token_gradients)

    def upstream_gradients(self) -> tuple[Vector, ...]:
        """The submitted upstream gradients in stable batch order."""
        return tuple(row.upstream for row in self.token_gradients)

    @property
    def expert_map(self) -> Mapping[str, ExpertGradients]:
        return {item.expert: item for item in self.expert_gradients}

    def expert(self, name: str) -> ExpertGradients | None:
        return self.expert_map.get(name)

    def token(self, name: str) -> TokenInputGradient | None:
        for row in self.token_gradients:
            if row.token == name:
                return row
        return None

    def __iter__(self):
        # Allow ``token_rows, expert_rows = backward(...)`` style unpacking.
        yield self.token_gradients
        yield self.expert_gradients


BackpropResult = BackwardResult
GradientResult = BackwardResult


def relu_mask(preactivation: Vector) -> Vector:
    """Derivative mask of ReLU with the contract's zero convention (0 at 0)."""
    return tuple(1.0 if value > 0.0 else 0.0 for value in preactivation)


def _transpose_matvec(weights: tuple[Vector, ...], gradient: Vector) -> Vector:
    """Return ``W^T g`` where ``W`` has one row per output component."""
    width = len(weights[0])
    return tuple(fsum(weights[row][column] * gradient[row]
                     for row in range(len(weights)))
                 for column in range(width))


def expert_backward(expert: Expert, values: Vector,
                    grad_output: Vector) -> ExpertJobGradients:
    """Backpropagate one expert job.

    Parameters
    ----------
    expert:
        The expert (and its two affine layers) that executed the job under the
        original model version.
    values:
        The job input vector ``x`` (the token hidden state at forward time).
    grad_output:
        Upstream gradient wrt this expert's contribution output, already
        multiplied by the fixed mixture weight.

    Returns
    -------
    ExpertJobGradients
        Gradient wrt the job input and wrt every weight/bias of both layers.
    """
    x = vector(values, expert.expand.input_width)
    gy = vector(grad_output, expert.project.output_width)

    # Forward caches recomputed with the same affine/ReLU numerics as run().
    pre = expert.expand.apply(x)
    activated = tuple(max(0.0, value) for value in pre)
    mask = relu_mask(pre)

    # Project layer: y = W2 a + b2.
    d_project_bias: Vector = tuple(gy)
    d_project_weights = tuple(
        tuple(gy[output] * activated[hidden] for hidden in range(len(activated)))
        for output in range(len(gy)))
    d_activated = _transpose_matvec(expert.project.weights, gy)

    # ReLU backward with derivative zero exactly at the kink.
    d_pre = tuple(d_activated[unit] * mask[unit] for unit in range(len(pre)))

    # Expand layer: z = W1 x + b1.
    d_expand_bias: Vector = d_pre
    d_expand_weights = tuple(
        tuple(d_pre[unit] * x[component] for component in range(len(x)))
        for unit in range(len(d_pre)))
    d_input = _transpose_matvec(expert.expand.weights, d_pre)

    return ExpertJobGradients(d_input, d_expand_weights, d_expand_bias,
                              d_project_weights, d_project_bias)


def coerce_upstream(batch: Batch, upstream: UpstreamInput) -> tuple[Vector, ...]:
    """Normalize an upstream-gradient payload to batch-ordered finite vectors."""
    token_names = tuple(token.name for token in batch.tokens)

    if isinstance(upstream, Mapping):
        missing = [name for name in token_names if name not in upstream]
        extra = [name for name in upstream if name not in set(token_names)]
        if missing or extra:
            raise ContractError(
                f"upstream gradients must cover exactly the batch tokens "
                f"(missing={missing}, unknown={extra})")
        return tuple(vector(upstream[name], len(batch.tokens[0].hidden)
                            if batch.tokens else None)
                     for name in token_names)

    if isinstance(upstream, (list, tuple)) and upstream and isinstance(upstream[0], tuple) \
            and len(upstream[0]) == 2 and isinstance(upstream[0][0], str):
        rows = tuple((name, vector(gradient)) for name, gradient in upstream)
        names = tuple(name for name, _ in rows)
        if len(set(names)) != len(names):
            raise ContractError("duplicate token in upstream gradient rows")
        if set(names) != set(token_names) or len(names) != len(token_names):
            raise ContractError("upstream gradient rows must match the batch tokens")
        by_name = dict(rows)
        width = len(batch.tokens[0].hidden) if batch.tokens else None
        return tuple(vector(by_name[name], width) for name in token_names)

    rows = tuple(vector(row) for row in upstream)
    if len(rows) != len(token_names):
        raise ContractError(
            f"expected {len(token_names)} per-token upstream gradients, got {len(rows)}")
    if batch.tokens:
        width = len(batch.tokens[0].hidden)
        rows = tuple(vector(row, width) for row in rows)
    return rows


class _ExpertAccumulator:
    __slots__ = ("expert", "selections", "d_expand_weights", "d_expand_bias",
                 "d_project_weights", "d_project_bias")

    def __init__(self, expert: Expert) -> None:
        self.expert = expert
        self.selections = 0
        self.d_expand_weights = [[0.0 for _ in row] for row in expert.expand.weights]
        self.d_expand_bias = [0.0] * len(expert.expand.bias)
        self.d_project_weights = [[0.0 for _ in row] for row in expert.project.weights]
        self.d_project_bias = [0.0] * len(expert.project.bias)

    def add(self, job: ExpertJobGradients) -> None:
        self.selections += 1
        for unit, row in enumerate(job.expand_weights):
            target = self.d_expand_weights[unit]
            for component, value in enumerate(row):
                target[component] += value
        for unit, value in enumerate(job.expand_bias):
            self.d_expand_bias[unit] += value
        for output, row in enumerate(job.project_weights):
            target = self.d_project_weights[output]
            for hidden, value in enumerate(row):
                target[hidden] += value
        for output, value in enumerate(job.project_bias):
            self.d_project_bias[output] += value

    def finish(self) -> ExpertGradients:
        return ExpertGradients(
            self.expert.name, self.expert.rank, self.selections,
            tuple(tuple(row) for row in self.d_expand_weights),
            tuple(self.d_expand_bias),
            tuple(tuple(row) for row in self.d_project_weights),
            tuple(self.d_project_bias))


def backward_plan(topology: Topology, plan: Plan,
                  upstream: UpstreamInput) -> BackwardResult:
    """Differentiate a frozen :class:`~expertrelay.routing.plan.Plan`.

    The topology signature must match the plan's frozen topology signature;
    the original model version therefore has to be supplied.  Seats and
    mixture weights recorded in the plan are treated as fixed.
    """
    if not isinstance(topology, Topology):
        raise ContractError("backward requires the original Topology")
    if topology.signature != plan.topology_signature:
        raise ContractError(
            "plan is bound to a different topology version; backpropagate the "
            "delivered batch with its original model topology")

    batch = plan.batch
    upstream_rows = coerce_upstream(batch, upstream)
    width = topology.width

    token_rows: list[TokenInputGradient] = []
    accumulators: dict[str, _ExpertAccumulator] = {}

    for token, route, grad_output in zip(batch.tokens, plan.routes, upstream_rows):
        choices = route.admitted
        upstream_vec = vector(grad_output, width)
        if not choices:
            # Fully fallback token: output == input, so dL/dx == dL/dy and no
            # expert parameter receives any contribution from this token.
            token_rows.append(TokenInputGradient(
                token.name, upstream_vec, upstream_vec, route.state))
            continue

        weights = admitted_weights(choices)
        grad_input = [0.0] * width
        for choice, (_, mixture_weight) in zip(choices, weights):
            expert = topology.expert(choice.expert)
            # Fixed mixture weight: gradient reaching this expert contribution.
            expert_upstream = tuple(mixture_weight * value for value in upstream_vec)
            job = expert_backward(expert, token.hidden, expert_upstream)
            for component, value in enumerate(job.input_gradient):
                grad_input[component] += value
            accumulator = accumulators.get(expert.name)
            if accumulator is None:
                accumulator = _ExpertAccumulator(expert)
                accumulators[expert.name] = accumulator
            accumulator.add(job)

        token_rows.append(TokenInputGradient(
            token.name, tuple(grad_input), upstream_vec, route.state))

    expert_rows = tuple(accumulators[expert.name].finish()
                        for expert in topology.experts
                        if expert.name in accumulators)
    return BackwardResult(plan, tuple(token_rows), expert_rows)


def _plan_from_target(target: object) -> Plan:
    if isinstance(target, Plan):
        return target
    plan = getattr(target, "plan", None)
    if isinstance(plan, Plan):
        return plan
    raise ContractError(
        "backward expects (topology, batch, policy, upstream) or "
        "(topology, plan_or_session_or_result, upstream)")


def backward(topology: Topology, target: object, policy: object = None,
             upstream: UpstreamInput | None = None) -> BackwardResult:
    """Run the deterministic backward pass for one delivered batch.

    Supported call forms:

    * ``backward(topology, batch, policy, upstream)`` -- builds the same frozen
      plan as the forward pass (the usual entry point, parallel to
      :func:`expertrelay.forward.forward`).
    * ``backward(topology, plan, upstream)`` -- differentiate a frozen
      :class:`~expertrelay.routing.plan.Plan` (e.g. from a ``ForwardResult`` or
      ``BackwardSession``).
    * ``backward(topology, session_or_forward_result, upstream)`` -- use the
      plan carried by a session/result object.

    The routing seats and mixture weights recorded by the plan are treated as
    fixed; ReLU at zero has derivative zero.  Returns per-token input
    gradients and batch-total gradients for every admitted expert's two
    affine layers.
    """
    if isinstance(target, Batch):
        if not isinstance(policy, Policy):
            raise ContractError("backward requires the same Policy used for the forward")
        if upstream is None:
            raise ContractError("backward requires per-token upstream gradients")
        plan = make_plan(topology, target, policy)
        return backward_plan(topology, plan, upstream)

    plan = _plan_from_target(target)
    payload = policy if upstream is None else upstream
    if payload is None:
        raise ContractError("backward requires per-token upstream gradients")
    return backward_plan(topology, plan, payload)


# Descriptive aliases for the main entry point.
backpropagate = backward
backward_pass = backward
run_backward = backward
compute_backward = backward
compute_gradients = backward
backward_batch = backward
gradients = backward
backprop = backward
