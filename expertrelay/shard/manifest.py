from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Mapping

from expertrelay.errors import ContractError
from expertrelay.model.identity import identifier, rank_number
from expertrelay.model.topology import Topology
from expertrelay.shard.slice import Slice, ensure_partition


@dataclass(frozen=True, slots=True)
class WeightShard:
    """One node's ownership of a contiguous layer coordinate range."""

    rank: int
    span: Slice
    revision: str

    def __post_init__(self) -> None:
        rank_number(self.rank)
        identifier(self.revision)
        if not isinstance(self.span, Slice):
            raise ContractError("weight shard requires a coordinate slice")


@dataclass(frozen=True, slots=True)
class ExpertShards:
    """The expand (input-coordinate) and project (output-coordinate) ownership of one expert."""

    expert: str
    expand: tuple[WeightShard, ...]
    project: tuple[WeightShard, ...]

    def __post_init__(self) -> None:
        identifier(self.expert)
        expand = tuple(self.expand)
        project = tuple(self.project)
        if not expand or not project or any(not isinstance(item, WeightShard) for item in expand + project):
            raise ContractError("expert sharding requires nonempty expand and project shards")
        object.__setattr__(self, "expand", expand)
        object.__setattr__(self, "project", project)

    @property
    def revisions(self) -> tuple[str, ...]:
        return tuple(item.revision for item in self.expand + self.project)

    @property
    def ranks(self) -> tuple[int, ...]:
        return tuple(item.rank for item in self.expand + self.project)


@dataclass(frozen=True, slots=True)
class Deployment:
    """A validated shard deployment manifest: nodes, coordinate ranges and model version."""

    revision: str
    experts: tuple[ExpertShards, ...]
    ranks: tuple[int, ...] = field(init=False)
    by_expert: Mapping[str, ExpertShards] = field(init=False, repr=False, compare=False)
    signature: str = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        identifier(self.revision)
        experts = tuple(self.experts)
        if not experts or any(not isinstance(item, ExpertShards) for item in experts):
            raise ContractError("deployment requires expert shard entries")
        names = [entry.expert for entry in experts]
        if len(set(names)) != len(names):
            raise ContractError("duplicate expert shard entry")
        ranks = sorted({shard.rank for entry in experts for shard in entry.expand + entry.project})
        object.__setattr__(self, "experts", experts)
        object.__setattr__(self, "ranks", tuple(ranks))
        object.__setattr__(self, "by_expert", MappingProxyType(dict(zip(names, experts))))
        body = [
            (entry.expert,
             [(shard.rank, (shard.span.start, shard.span.end), shard.revision)
              for shard in entry.expand],
             [(shard.rank, (shard.span.start, shard.span.end), shard.revision)
              for shard in entry.project])
            for entry in experts
        ]
        from expertrelay.canonical import fingerprint
        object.__setattr__(self, "signature",
                           fingerprint(("expert-relay/deployment/1", self.revision, body)))

    def entry(self, expert: str) -> ExpertShards:
        try:
            return self.by_expert[expert]
        except KeyError as error:
            raise ContractError(f"expert {expert!r} has no shard deployment") from error


def validate_deployment(deployment: Deployment, topology: Topology) -> None:
    """Reject a deployment that cannot serve inference before any batch is accepted."""
    if not isinstance(deployment, Deployment):
        raise ContractError("expected a shard deployment manifest")
    if deployment.revision != topology.revision:
        raise ContractError(
            f"deployment revision {deployment.revision!r} does not match model {topology.revision!r}")
    known = set(topology.ranks)
    if any(rank not in known for rank in deployment.ranks):
        raise ContractError("deployment assigns shards to unknown ranks")
    for entry in deployment.experts:
        expert = topology.expert(entry.expert)
        if any(shard.revision != topology.revision for shard in entry.expand + entry.project):
            raise ContractError(f"expert {entry.expert!r} mixes shards from other model versions")
        for shard in entry.expand:
            shard.span.covers(expert.expand.input_width)
        for shard in entry.project:
            shard.span.covers(expert.project.output_width)
        ensure_partition(tuple(shard.span for shard in entry.expand),
                         expert.expand.input_width,
                         f"expert {entry.expert!r} expand")
        ensure_partition(tuple(shard.span for shard in entry.project),
                         expert.project.output_width,
                         f"expert {entry.expert!r} project")
    missing = [expert.name for expert in topology.experts
               if expert.enabled and expert.name not in deployment.by_expert]
    if missing:
        raise ContractError(f"deployment does not cover enabled experts: {', '.join(missing)}")


def full_deployment(topology: Topology) -> Deployment:
    """Reference manifest: every enabled expert keeps one full-span shard on its home rank."""
    entries = []
    for expert in topology.experts:
        if not expert.enabled:
            continue
        width = expert.expand.input_width
        out_width = expert.project.output_width
        full_input = WeightShard(expert.rank, Slice(0, width), topology.revision)
        full_output = WeightShard(expert.rank, Slice(0, out_width), topology.revision)
        entries.append(ExpertShards(expert.name, (full_input,), (full_output,)))
    return Deployment(topology.revision, tuple(entries))
