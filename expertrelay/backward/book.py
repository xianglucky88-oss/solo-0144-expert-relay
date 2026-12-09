"""Atomic collection of per-token upstream gradients for one batch.

The book is the backward analogue of
:class:`expertrelay.reduction.collection.ReceiptBook`: receipts may arrive in
any order and from concurrent threads, every receipt is bound to the frozen
plan/topology signatures and the exact expected token set, duplicates and
foreign tokens are rejected, and the aligned upstream vector tuple is only
readable once every token of the batch has contributed.
"""

from threading import Lock

from expertrelay.backward.receipt import GradientReceipt
from expertrelay.errors import ContractError, IncompleteBatch
from expertrelay.model.vectors import Vector
from expertrelay.reduction.collection import ReplyState
from expertrelay.routing.plan import Plan


# Backward collection uses the same waiting/complete vocabulary as the forward
# rank receipt book; the name is exported for the backward namespace.
GradientState = ReplyState
BackwardState = ReplyState


class GradientBook:
    def __init__(self, plan: Plan, width: int) -> None:
        self._plan = plan
        self._width = width
        self._expected = {token.name: token for token in plan.batch.tokens}
        self._pending = set(self._expected)
        self._upstream: dict[str, Vector] = {}
        self._lock = Lock()

    @property
    def plan(self) -> Plan:
        return self._plan

    @property
    def pending(self) -> tuple[str, ...]:
        """Token names whose upstream gradient has not arrived, stable order."""
        with self._lock:
            return tuple(name for name in self._expected
                          if name in self._pending)

    @property
    def received(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(name for name in self._expected
                          if name in self._upstream)

    @property
    def state(self) -> GradientState:
        return GradientState.COMPLETE if not self.pending else GradientState.WAITING

    def accept(self, receipt: GradientReceipt) -> None:
        with self._lock:
            if receipt.plan != self._plan.signature \
                    or receipt.topology != self._plan.topology_signature:
                raise ContractError(
                    "gradient receipt belongs to a different frozen plan or topology")
            if receipt.token not in self._expected:
                raise ContractError(
                    f"gradient receipt for unknown token {receipt.token!r} in this batch")
            if receipt.token in self._upstream:
                raise ContractError(
                    f"duplicate gradient receipt for token {receipt.token!r}")
            if len(receipt.gradient) != self._width:
                raise ContractError(
                    f"gradient width {len(receipt.gradient)} disagrees with residual "
                    f"width {self._width} for token {receipt.token!r}")
            self._upstream[receipt.token] = receipt.gradient
            self._pending.discard(receipt.token)

    def snapshot(self) -> tuple[Vector, ...]:
        """Aligned upstream gradients in stable batch token order."""
        with self._lock:
            if self._pending:
                raise IncompleteBatch(
                    f"still waiting for upstream gradients of tokens {sorted(self._pending)}")
            return tuple(self._upstream[token.name] for token in self._plan.batch.tokens)
