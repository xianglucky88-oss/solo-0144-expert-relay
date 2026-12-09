from math import fsum

from expertrelay.errors import ContractError
from expertrelay.model.topology import Topology
from expertrelay.routing.choice import WorkKey
from expertrelay.routing.plan import Plan
from expertrelay.shard.manifest import Deployment
from expertrelay.shard.slice import Slice


def _expert_of(plan: Plan, key: WorkKey) -> str:
    token, position = key
    for route in plan.routes:
        if route.token != token:
            continue
        for decision in route.decisions:
            if decision.choice.position == position and decision.admitted:
                return decision.choice.expert
    raise ContractError(f"no admitted routing record for job {key}")


def reduce_expand(topology: Topology, deployment: Deployment, plan: Plan,
                  contributions: dict[tuple[str, int, Slice], tuple[tuple[float, ...], ...]]
                  ) -> dict[WorkKey, tuple[float, ...]]:
    """Sum raw shard products in canonical input-coordinate order, then apply ReLU.

    Every expand shard returns the unrounded x*w products for its own input columns.
    The origin performs one ``fsum`` over all columns in coordinate order, which is
    exactly the reduction a full-weight node would run, independent of the partition.
    """
    by_job: dict[WorkKey, dict[Slice, tuple[tuple[float, ...], ...]]] = {}
    for (token, position, span), payload in contributions.items():
        by_job.setdefault((token, position), {})[span] = payload
    activated: dict[WorkKey, tuple[float, ...]] = {}
    for key, pieces in by_job.items():
        expert_name = _expert_of(plan, key)
        entry = deployment.entry(expert_name)
        expert = topology.expert(expert_name)
        ordered = sorted(pieces, key=lambda span: span.start)
        if tuple(span.start for span in ordered) != tuple(shard.span.start for shard in entry.expand):
            raise ContractError(f"incomplete expand shards for job {key}")
        for span in ordered:
            if any(span.length != len(row) for row in pieces[span]):
                raise ContractError(f"expand shard {span.start}:{span.end} returned the wrong width")
        if sum(span.length for span in ordered) != expert.expand.input_width:
            raise ContractError(f"expand shards do not reconstruct input width for job {key}")
        try:
            preactivation = []
            for row_index in range(expert.expand.output_width):
                terms = []
                for span in ordered:
                    terms.extend(pieces[span][row_index])
                bias = expert.expand.bias[row_index]
                preactivation.append(fsum([bias, *terms]))
        except (OverflowError, ValueError) as error:
            raise ContractError("sharded expansion exceeds the supported numerical range") from error
        activated[key] = tuple(max(0.0, value) for value in preactivation)
    return activated


def assemble_project(contributions: dict[tuple[str, int, Slice], tuple[tuple[float, ...], ...]]
                     ) -> dict[WorkKey, tuple[float, ...]]:
    """Concatenate project shard output rows in output-coordinate order."""
    by_job: dict[WorkKey, list] = {}
    for (token, position, span), payload in contributions.items():
        by_job.setdefault((token, position), []).append((span, payload))
    outputs: dict[WorkKey, tuple[float, ...]] = {}
    for key, pieces in by_job.items():
        ordered = sorted(pieces, key=lambda item: item[0].start)
        values = []
        for span, payload in ordered:
            if any(len(row) != 1 for row in payload):
                raise ContractError("project shard must return one scalar per owned output row")
            values.extend(row[0] for row in payload)
        outputs[key] = tuple(values)
    return outputs
