"""Coordinator for several concurrently delivered backward batches.

The trainer may run backpropagation for an old model version and a new one at
the same time; batches can reuse token names (``alpha``) and expert node names
(``amber``).  Every batch is registered under an explicit coordinator key
(defaulting to its content-and-version-bound plan signature) and owns an
independent :class:`~expertrelay.backward.session.BackwardSession`.

Gradient receipts are routed by their ``batch`` key and then validated
against that batch's frozen plan/topology signatures and token set.  Hence
interleaved, out-of-order or re-sent receipts can neither cross batches nor
be double counted: duplicates are rejected by the receiving book, incomplete
batches stay ``WAITING``, and any complete batch can be delivered while others
remain pending.
"""

from threading import Lock

from expertrelay.backward.book import GradientState
from expertrelay.backward.core import BackwardResult, UpstreamInput
from expertrelay.backward.receipt import GradientReceipt
from expertrelay.backward.session import BackwardSession
from expertrelay.errors import ContractError
from expertrelay.model.batch import Batch
from expertrelay.model.topology import Topology
from expertrelay.model.vectors import Vector
from expertrelay.routing.policy import Policy


class GradientCoordinator:
    def __init__(self) -> None:
        self._sessions: dict[str, BackwardSession] = {}
        self._lock = Lock()

    def register(self, topology: Topology, batch: Batch, policy: Policy,
                *, key: str | None = None) -> BackwardSession:
        """Register a delivered batch and return its backward session."""
        session = BackwardSession(topology, batch, policy, key=key)
        with self._lock:
            if session.key in self._sessions:
                raise ContractError(f"gradient batch key {session.key!r} already registered")
            self._sessions[session.key] = session
        return session

    def add(self, session: BackwardSession) -> str:
        """Register an existing :class:`BackwardSession`."""
        with self._lock:
            if session.key in self._sessions:
                raise ContractError(f"gradient batch key {session.key!r} already registered")
            self._sessions[session.key] = session
        return session.key

    def keys(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(sorted(self._sessions))

    def __contains__(self, key: object) -> bool:
        with self._lock:
            return key in self._sessions

    def get(self, key: str) -> BackwardSession:
        with self._lock:
            try:
                return self._sessions[key]
            except KeyError as error:
                raise ContractError(f"unknown gradient batch {key!r}") from error

    def accept(self, receipt: GradientReceipt) -> None:
        """Route one gradient receipt to its batch and collect it."""
        session = self.get(receipt.batch)
        session.accept(receipt)

    def submit(self, key: str, token: str, gradient: Vector) -> GradientReceipt:
        """Build and accept a per-token gradient for the named batch."""
        return self.get(key).submit(token, gradient)

    def submit_many(self, key: str, rows: UpstreamInput) -> tuple[GradientReceipt, ...]:
        """Submit all token gradients of a batch at once."""
        return self.get(key).submit_many(rows)

    def pending(self, key: str) -> tuple[str, ...]:
        return self.get(key).pending_tokens

    def state(self, key: str) -> GradientState:
        return self.get(key).state

    def finish(self, key: str) -> BackwardResult:
        """Deliver a complete batch's gradients; raise ``IncompleteBatch`` otherwise."""
        return self.get(key).finish()

    def deliver(self, key: str) -> BackwardResult:
        """Alias of :meth:`finish` emphasizing delivery of a ready batch."""
        return self.finish(key)

    def is_complete(self, key: str) -> bool:
        return self.state(key) is GradientState.COMPLETE

    def discard(self, key: str) -> None:
        """Drop a finished batch's book from the coordinator."""
        with self._lock:
            self._sessions.pop(key, None)


BackwardCoordinator = GradientCoordinator
GradientRegistry = GradientCoordinator
GradientCollector = GradientCoordinator
BackwardRegistry = GradientCoordinator
