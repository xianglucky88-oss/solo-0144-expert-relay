"""One delivered batch's backward session.

Mirrors :class:`expertrelay.session.Session` for the reverse pass: build the
same frozen plan as the forward, collect per-token upstream gradient receipts
(any order, thread-safe), and run the analytic backward once all token
contributions are present.
"""

from expertrelay.backward.book import GradientBook, GradientState
from expertrelay.backward.core import (
    BackwardResult,
    UpstreamInput,
    backward_plan,
    coerce_upstream,
)
from expertrelay.backward.receipt import GradientReceipt
from expertrelay.errors import ContractError
from expertrelay.forward import ForwardResult
from expertrelay.model.batch import Batch
from expertrelay.model.topology import Topology
from expertrelay.model.vectors import Vector
from expertrelay.routing.plan import Plan
from expertrelay.routing.planner import make_plan
from expertrelay.routing.policy import Policy


class BackwardSession:
    """Collect upstream gradients for one batch and produce its gradients."""

    def __init__(self, topology: Topology, batch: Batch, policy: Policy,
                 *, key: str | None = None) -> None:
        self._topology = topology
        self._plan = make_plan(topology, batch, policy)
        self._key = key if key is not None else self._plan.signature
        self._book = GradientBook(self._plan, topology.width)

    @classmethod
    def from_plan(cls, topology: Topology, plan: Plan,
                  *, key: str | None = None) -> "BackwardSession":
        session = cls.__new__(cls)
        session._topology = topology
        session._plan = plan
        session._key = key if key is not None else plan.signature
        session._book = GradientBook(plan, topology.width)
        return session

    @classmethod
    def from_forward_result(cls, topology: Topology, result: ForwardResult,
                            *, key: str | None = None) -> "BackwardSession":
        return cls.from_plan(topology, result.plan, key=key)

    @property
    def topology(self) -> Topology:
        return self._topology

    @property
    def plan(self) -> Plan:
        return self._plan

    @property
    def key(self) -> str:
        """Coordinator identity of this batch (defaults to the plan signature)."""
        return self._key

    @property
    def batch(self) -> Batch:
        return self._plan.batch

    @property
    def pending_tokens(self) -> tuple[str, ...]:
        return self._book.pending

    @property
    def received_tokens(self) -> tuple[str, ...]:
        return self._book.received

    @property
    def state(self) -> GradientState:
        return self._book.state

    @property
    def book(self) -> GradientBook:
        return self._book

    def make_receipt(self, token: str, gradient: Vector) -> GradientReceipt:
        return GradientReceipt(self._key, self._plan.signature,
                               self._plan.topology_signature, token, gradient)

    def accept(self, receipt: GradientReceipt) -> None:
        """Validate and store one token gradient receipt."""
        if receipt.batch != self._key:
            raise ContractError(
                f"receipt batch {receipt.batch!r} is routed to session key {self._key!r}")
        self._book.accept(receipt)

    def submit(self, token: str, gradient: Vector) -> GradientReceipt:
        """Convenience: build and accept a receipt for one token."""
        receipt = self.make_receipt(token, gradient)
        self._book.accept(receipt)
        return receipt

    def submit_many(self, rows: UpstreamInput) -> tuple[GradientReceipt, ...]:
        """Submit a mapping/pairs/aligned sequence of token gradients."""
        aligned = coerce_upstream(self._plan.batch, rows)
        receipts = []
        for token, gradient in zip(self._plan.batch.tokens, aligned):
            receipts.append(self.submit(token.name, gradient))
        return tuple(receipts)

    def finish(self) -> BackwardResult:
        """Compute and return the batch gradients once every token has reported.

        Raises :class:`expertrelay.errors.IncompleteBatch` while contributions
        are missing.
        """
        upstream = self._book.snapshot()
        return backward_plan(self._topology, self._plan, upstream)

    def backward(self, upstream: UpstreamInput) -> BackwardResult:
        """Run the backward directly with an explicit aligned upstream payload."""
        return backward_plan(self._topology, self._plan, upstream)


GradientSession = BackwardSession
BackpropSession = BackwardSession
