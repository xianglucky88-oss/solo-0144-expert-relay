from enum import Enum
from threading import Lock

from expertrelay.errors import ContractError, IncompleteBatch
from expertrelay.model.topology import Topology
from expertrelay.shard.manifest import Deployment
from expertrelay.shard.messages import EXPAND, ShardReply, ShardRequest
from expertrelay.shard.slice import Slice


class ShardState(str, Enum):
    EXPAND_WAITING = "expand_waiting"
    PROJECT_WAITING = "project_waiting"
    COMPLETE = "complete"


def _expected_jobs(requests: tuple[ShardRequest, ...]):
    expected = {}
    for request in requests:
        for job in request.jobs:
            expected[(request.destination, job.token, job.position, job.span.start)] = job
    return expected


class StageBook:
    """Atomic, order-independent collection of one shard stage's rank replies."""

    def __init__(self, stage: str, requests: tuple[ShardRequest, ...],
                 topology: Topology, deployment: Deployment) -> None:
        self._stage = stage
        self._topology = topology
        self._deployment = deployment
        self._requests = {request.destination: request for request in requests}
        self._pending = set(self._requests)
        self._expected = _expected_jobs(requests)
        self._contributions: dict[tuple[str, int, Slice], object] = {}
        self._lock = Lock()

    @property
    def pending(self) -> tuple[int, ...]:
        with self._lock:
            return tuple(sorted(self._pending))

    def accept(self, reply: ShardReply) -> None:
        with self._lock:
            if reply.stage != self._stage:
                raise ContractError(f"reply belongs to stage {reply.stage!r}, expected {self._stage!r}")
            if reply.rank not in self._pending:
                raise ContractError(
                    f"unexpected, stale or duplicate {self._stage} reply from rank {reply.rank}")
            request = self._requests[reply.rank]
            self._validate_envelope(request, reply)
            self._validate_contents(request, reply)
            for item in reply.contributions:
                self._contributions[(item.token, item.position, item.span)] = item.payload
            self._pending.remove(reply.rank)

    def _validate_envelope(self, request: ShardRequest, reply: ShardReply) -> None:
        if (reply.plan, reply.topology, reply.deployment, reply.rank) != (
                request.plan, request.topology, request.deployment, request.destination):
            raise ContractError("shard reply does not belong to the expected plan, model and deployment")
        if reply.request_signature != request.signature:
            raise ContractError("shard reply belongs to a different request payload")

    def _validate_contents(self, request: ShardRequest, reply: ShardReply) -> None:
        expected_keys = {(job.token, job.position, job.span) for job in request.jobs}
        returned_keys = {(item.token, item.position, item.span) for item in reply.contributions}
        if returned_keys != expected_keys:
            raise ContractError("shard reply does not cover the exact expected coordinate jobs")
        for item in reply.contributions:
            job = self._expected[(request.destination, item.token,
                                  item.position, item.span.start)]
            if item.expert != job.expert or item.origin != job.origin:
                raise ContractError("shard reply altered job identity")
            if item.span != job.span:
                raise ContractError("shard reply altered coordinate ownership")
            self._validate_shape(job.expert, item)

    def _validate_shape(self, expert_name: str, item) -> None:
        expert = self._topology.expert(expert_name)
        if self._stage == EXPAND:
            # One product row per hidden unit, each spanning the owned input columns.
            rows, width = expert.expand.output_width, item.span.length
        else:
            # One scalar row per owned output coordinate; the row holds that scalar.
            rows, width = item.span.length, 1
        if len(item.payload) != rows or any(len(row) != width for row in item.payload):
            raise ContractError(
                f"{self._stage} shard payload for expert {expert_name!r} "
                f"slice {item.span.start}:{item.span.end} has the wrong numerical shape")

    def snapshot(self) -> dict[tuple[str, int, Slice], object]:
        with self._lock:
            if self._pending:
                raise IncompleteBatch(
                    f"stage {self._stage!r} still waiting for ranks {sorted(self._pending)}")
            return self._contributions.copy()
