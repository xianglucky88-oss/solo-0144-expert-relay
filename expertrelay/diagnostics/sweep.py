from dataclasses import dataclass, replace
from typing import Iterable

from expertrelay.diagnostics.difference import OutputDelta, compare_outputs
from expertrelay.forward import forward
from expertrelay.model.batch import Batch
from expertrelay.model.topology import Topology
from expertrelay.routing.policy import Policy


@dataclass(frozen=True, slots=True)
class CapacityPoint:
    capacity_permille: int
    admitted: int
    remote_activation_bytes: int
    delta: tuple[OutputDelta, ...]


def capacity_sweep(topology: Topology, batch: Batch, reference: Policy,
                   budgets: Iterable[int]) -> tuple[CapacityPoint, ...]:
    baseline = forward(topology, batch, reference)
    points = []
    for budget in budgets:
        current = forward(topology, batch, replace(reference, capacity_permille=budget))
        points.append(CapacityPoint(budget, sum(expert.admitted for expert in current.experts),
                                    sum(link.activation_bytes for link in current.traffic if link.remote),
                                    compare_outputs(baseline.tokens, current.tokens)))
    return tuple(points)
