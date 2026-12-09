from expertrelay.diagnostics.load import expert_load
from expertrelay.errors import ContractError, IncompleteBatch
from expertrelay.model.batch import Batch
from expertrelay.model.topology import Topology
from expertrelay.reduction.output import TokenResult, consume
from expertrelay.routing.plan import Plan
from expertrelay.routing.planner import make_plan
from expertrelay.routing.policy import Policy
from expertrelay.shard.collection import ShardState, StageBook
from expertrelay.shard.manifest import Deployment, validate_deployment
from expertrelay.shard.messages import EXPAND, PROJECT, ShardReply, ShardRequest
from expertrelay.shard.nodes import NodeDirectory, build_directory
from expertrelay.shard.packing import expand_requests, project_requests
from expertrelay.shard.reduce import assemble_project, reduce_expand
from expertrelay.shard.traffic import ShardLinkTraffic, shard_traffic


class ShardSession:
    """Run one batch over a sharded deployment with order-independent receipt collection.

    Stage 1 (expand) shards are partitioned on input coordinates; once every expected
    stage-1 reply is accepted the origin reduces the raw products and applies ReLU.
    Stage 2 (project) shards are partitioned on output coordinates; their replies are
    concatenated in coordinate order. No batch result is delivered until every required
    shard of both stages has answered with a matching identity.
    """

    def __init__(self, topology: Topology, batch: Batch, policy: Policy,
                 deployment: Deployment) -> None:
        validate_deployment(deployment, topology)
        self._topology = topology
        self._deployment = deployment
        self._plan: Plan = make_plan(topology, batch, policy)
        self._directory: NodeDirectory = build_directory(topology, deployment)
        self._expand_requests = expand_requests(topology, deployment, self._plan)
        self._expand_book = StageBook(EXPAND, self._expand_requests, topology, deployment)
        self._expand_replies: list[ShardReply] = []
        self._project_requests: tuple[ShardRequest, ...] = ()
        self._project_book: StageBook | None = None
        self._project_replies: list[ShardReply] = []
        self._state = ShardState.EXPAND_WAITING
        self._activated = None
        self._outputs = None
        if not self._expand_requests:
            # Empty batch or no admitted seats: there are no shards to wait for.
            self._advance_to_project()

    @property
    def plan(self) -> Plan:
        return self._plan

    @property
    def nodes(self) -> NodeDirectory:
        return self._directory

    @property
    def state(self) -> ShardState:
        return self._state

    @property
    def expand_packets(self) -> tuple[ShardRequest, ...]:
        return self._expand_requests

    @property
    def project_packets(self) -> tuple[ShardRequest, ...]:
        return self._project_requests

    @property
    def pending_ranks(self) -> tuple[int, ...]:
        if self._state is ShardState.EXPAND_WAITING:
            return self._expand_book.pending
        if self._state is ShardState.PROJECT_WAITING and self._project_book is not None:
            return self._project_book.pending
        return ()

    def accept(self, reply: ShardReply) -> None:
        """Accept one stage reply. Reply arrival order never affects attribution."""
        if self._state is ShardState.EXPAND_WAITING:
            self._require_stage(reply, EXPAND)
            self._expand_book.accept(reply)
            self._expand_replies.append(reply)
            if not self._expand_book.pending:
                self._advance_to_project()
        elif self._state is ShardState.PROJECT_WAITING:
            self._require_stage(reply, PROJECT)
            assert self._project_book is not None
            self._project_book.accept(reply)
            self._project_replies.append(reply)
            if not self._project_book.pending:
                self._complete()
        else:
            raise ContractError("all shard replies for this batch have already been received")

    @staticmethod
    def _require_stage(reply: ShardReply, expected: str) -> None:
        if reply.stage != expected:
            raise ContractError(
                f"reply belongs to stage {reply.stage!r}, expected {expected!r}")

    def _advance_to_project(self) -> None:
        contributions = self._expand_book.snapshot()
        self._activated = reduce_expand(self._topology, self._deployment,
                                        self._plan, contributions)
        self._project_requests = project_requests(
            self._topology, self._deployment, self._plan, self._activated)
        if self._project_requests:
            self._project_book = StageBook(PROJECT, self._project_requests,
                                           self._topology, self._deployment)
            self._state = ShardState.PROJECT_WAITING
        else:
            # Empty batch or no admitted seats: there is nothing left to execute.
            self._outputs = {}
            self._state = ShardState.COMPLETE

    def _complete(self) -> None:
        assert self._project_book is not None
        self._outputs = assemble_project(self._project_book.snapshot())
        self._state = ShardState.COMPLETE

    def finish(self) -> tuple[TokenResult, ...]:
        if self._state is not ShardState.COMPLETE:
            raise IncompleteBatch(f"sharded batch is not complete: {self._state.value}")
        return consume(self._plan, self._outputs or {})

    def traffic(self) -> tuple[ShardLinkTraffic, ...]:
        return shard_traffic(self._expand_requests, tuple(self._expand_replies),
                             self._project_requests, tuple(self._project_replies))

    def expert_load(self):
        return expert_load(self._plan)
