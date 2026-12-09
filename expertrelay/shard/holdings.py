from dataclasses import dataclass

from expertrelay.errors import ContractError
from expertrelay.model.affine import Affine
from expertrelay.model.topology import Topology
from expertrelay.shard.manifest import Deployment, WeightShard
from expertrelay.shard.slice import Slice


@dataclass(frozen=True, slots=True)
class ExpandHolding:
    """Expand-layer columns owned by one node for one expert, with the layer bias."""

    expert: str
    span: Slice
    weights: tuple[tuple[float, ...], ...]
    bias: tuple[float, ...]
    revision: str

    def products(self, values: tuple[float, ...]) -> tuple[tuple[float, ...], ...]:
        """Raw x*w products, one row per hidden unit, in local column order."""
        if len(values) != self.span.length:
            raise ContractError("expand shard received the wrong input coordinate width")
        return tuple(tuple(value * weight for value, weight in zip(values, row))
                     for row in self.weights)


@dataclass(frozen=True, slots=True)
class ProjectHolding:
    """Project-layer output rows owned by one node for one expert."""

    expert: str
    span: Slice
    affine: Affine
    revision: str


@dataclass(frozen=True, slots=True)
class ShardNode:
    """The materialized, sliced weights held by one physical node."""

    rank: int
    expand: tuple[ExpandHolding, ...]
    project: tuple[ProjectHolding, ...]


def _expand_holding(expert, shard: WeightShard) -> ExpandHolding:
    start, end = shard.span.start, shard.span.end
    weights = tuple(row[start:end] for row in expert.expand.weights)
    return ExpandHolding(expert.name, shard.span, weights, expert.expand.bias, shard.revision)


def build_nodes(topology: Topology, deployment: Deployment) -> dict[int, ShardNode]:
    """Materialize the exact weight slices each node owns from the full model."""
    nodes: dict[int, list[ShardNode]] = {}
    expand_by_rank: dict[int, list[ExpandHolding]] = {}
    project_by_rank: dict[int, list[ProjectHolding]] = {}
    for entry in deployment.experts:
        expert = topology.expert(entry.expert)
        for shard in entry.expand:
            expand_by_rank.setdefault(shard.rank, []).append(_expand_holding(expert, shard))
        for shard in entry.project:
            start, end = shard.span.start, shard.span.end
            rows = expert.project.weights[start:end]
            bias = expert.project.bias[start:end]
            affine = Affine(rows, bias)
            project_by_rank.setdefault(shard.rank, []).append(
                ProjectHolding(expert.name, shard.span, affine, shard.revision))
    for rank in sorted(set(expand_by_rank) | set(project_by_rank)):
        nodes[rank] = ShardNode(rank, tuple(expand_by_rank.get(rank, ())),
                                tuple(project_by_rank.get(rank, ())))
    return nodes
