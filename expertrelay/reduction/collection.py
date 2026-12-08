from enum import Enum
from threading import Lock

from expertrelay.dispatch.packet import Packet
from expertrelay.dispatch.reply import Reply
from expertrelay.errors import ContractError, IncompleteBatch
from expertrelay.model.vectors import Vector
from expertrelay.reduction.validation import validated_reply
from expertrelay.routing.choice import WorkKey


class ReplyState(str, Enum):
    WAITING = "waiting"
    COMPLETE = "complete"


class ReceiptBook:
    def __init__(self, packets: tuple[Packet, ...], width: int) -> None:
        self._packets = {packet.destination: packet for packet in packets}
        self._pending = set(self._packets)
        self._replies: dict[WorkKey, Vector] = {}
        self._width = width
        self._lock = Lock()

    @property
    def pending(self) -> tuple[int, ...]:
        with self._lock:
            return tuple(sorted(self._pending))

    @property
    def state(self) -> ReplyState:
        return ReplyState.WAITING if self.pending else ReplyState.COMPLETE

    def accept(self, reply: Reply) -> None:
        with self._lock:
            if reply.rank not in self._pending:
                raise ContractError(f"unexpected or duplicate reply from rank {reply.rank}")
            values = validated_reply(self._packets[reply.rank], reply, self._width)
            self._replies.update(values)
            self._pending.remove(reply.rank)

    def snapshot(self) -> dict[WorkKey, Vector]:
        with self._lock:
            if self._pending:
                raise IncompleteBatch(f"still waiting for ranks {sorted(self._pending)}")
            return self._replies.copy()
