from dataclasses import dataclass, field

from expertrelay.canonical import fingerprint
from expertrelay.errors import ContractError
from expertrelay.model.identity import identifier, rank_number
from expertrelay.model.vectors import Vector, vector
from expertrelay.routing.choice import WorkKey
from expertrelay.shard.slice import Slice

EXPAND = "expand"
PROJECT = "project"
STAGES = (EXPAND, PROJECT)


@dataclass(frozen=True, slots=True)
class ShardJob:
    """One unit of work routed to a shard node for one logical expert seat."""

    token: str
    position: int
    expert: str
    origin: int
    span: Slice
    values: Vector
    revision: str

    def __post_init__(self) -> None:
        identifier(self.token)
        rank_number(self.position)
        identifier(self.expert)
        rank_number(self.origin)
        if not isinstance(self.span, Slice):
            raise ContractError("shard job requires a coordinate slice")
        identifier(self.revision)
        object.__setattr__(self, "values", vector(self.values))

    @property
    def key(self) -> WorkKey:
        return self.token, self.position


@dataclass(frozen=True, slots=True)
class ShardContribution:
    """The numerical payload a shard returns for one job."""

    token: str
    position: int
    expert: str
    origin: int
    span: Slice
    payload: tuple

    def __post_init__(self) -> None:
        identifier(self.token)
        rank_number(self.position)
        identifier(self.expert)
        rank_number(self.origin)
        if not isinstance(self.span, Slice):
            raise ContractError("shard contribution requires a coordinate slice")
        payload = tuple(self.payload)
        if not payload or any(not isinstance(row, tuple) or not row for row in payload):
            raise ContractError("shard contribution requires a nonempty numerical matrix")
        if any(any(not isinstance(value, float) for value in row) for row in payload):
            raise ContractError("shard contribution payload must contain floats")
        object.__setattr__(self, "payload", payload)

    @property
    def key(self) -> WorkKey:
        return self.token, self.position


@dataclass(frozen=True, slots=True)
class ShardRequest:
    stage: str
    plan: str
    topology: str
    deployment: str
    destination: int
    jobs: tuple[ShardJob, ...]
    signature: str = field(init=False)

    def __post_init__(self) -> None:
        if self.stage not in STAGES:
            raise ContractError("unknown shard stage")
        identifier(self.plan)
        identifier(self.topology)
        identifier(self.deployment)
        rank_number(self.destination)
        jobs = tuple(self.jobs)
        if not jobs or any(not isinstance(job, ShardJob) for job in jobs):
            raise ContractError("shard request requires at least one job")
        if len({(job.token, job.position, job.span.start) for job in jobs}) != len(jobs):
            raise ContractError("duplicate shard job")
        object.__setattr__(self, "jobs", jobs)
        rows = [(job.token, job.position, job.expert, job.origin,
                 (job.span.start, job.span.end), job.values, job.revision) for job in jobs]
        object.__setattr__(self, "signature", fingerprint(
            ("expert-relay/shard-request/1", self.stage, self.plan, self.topology,
             self.deployment, self.destination, rows)))


@dataclass(frozen=True, slots=True)
class ShardReply:
    stage: str
    plan: str
    topology: str
    deployment: str
    rank: int
    request_signature: str
    contributions: tuple[ShardContribution, ...]

    def __post_init__(self) -> None:
        if self.stage not in STAGES:
            raise ContractError("unknown shard stage")
        identifier(self.plan)
        identifier(self.topology)
        identifier(self.deployment)
        rank_number(self.rank)
        identifier(self.request_signature)
        contributions = tuple(self.contributions)
        if not contributions or any(not isinstance(item, ShardContribution) for item in contributions):
            raise ContractError("shard reply requires at least one contribution")
        if len({(item.token, item.position, item.span.start) for item in contributions}) != len(contributions):
            raise ContractError("duplicate shard contribution")
        object.__setattr__(self, "contributions", contributions)
