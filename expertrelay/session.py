from expertrelay.dispatch.packing import make_packets
from expertrelay.dispatch.packet import Packet
from expertrelay.dispatch.reply import Reply
from expertrelay.model.batch import Batch
from expertrelay.model.topology import Topology
from expertrelay.reduction.collection import ReceiptBook, ReplyState
from expertrelay.reduction.output import TokenResult, consume
from expertrelay.routing.plan import Plan
from expertrelay.routing.planner import make_plan
from expertrelay.routing.policy import Policy


class Session:
    """Plan one batch and collect exact, independently executable rank replies."""

    def __init__(self, topology: Topology, batch: Batch, policy: Policy) -> None:
        self._plan = make_plan(topology, batch, policy)
        self._packets = make_packets(topology, self._plan)
        self._book = ReceiptBook(self._packets, topology.width)

    @property
    def plan(self) -> Plan:
        return self._plan

    @property
    def packets(self) -> tuple[Packet, ...]:
        return self._packets

    @property
    def pending_ranks(self) -> tuple[int, ...]:
        return self._book.pending

    @property
    def state(self) -> ReplyState:
        return self._book.state

    def accept(self, reply: Reply) -> None:
        self._book.accept(reply)

    def finish(self) -> tuple[TokenResult, ...]:
        return consume(self._plan, self._book.snapshot())
