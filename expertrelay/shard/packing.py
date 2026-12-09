from collections import defaultdict

from expertrelay.errors import ContractError
from expertrelay.model.topology import Topology
from expertrelay.routing.plan import Plan
from expertrelay.shard.manifest import Deployment
from expertrelay.shard.messages import EXPAND, PROJECT, ShardJob, ShardRequest


def _request(stage: str, topology: Topology, deployment: Deployment, plan: Plan,
             destination: int, jobs: list[ShardJob]) -> ShardRequest:
    ordered = tuple(sorted(jobs, key=lambda job: (job.expert, job.token, job.position,
                                                  job.span.start)))
    return ShardRequest(stage, plan.signature, topology.signature, deployment.signature,
                        destination, ordered)


def expand_requests(topology: Topology, deployment: Deployment, plan: Plan
                    ) -> tuple[ShardRequest, ...]:
    """Stage 1: each expand shard node receives only its input-coordinate slice."""
    if topology.signature != plan.topology_signature:
        raise ContractError("plan belongs to a different topology")
    destinations: dict[int, list[ShardJob]] = defaultdict(list)
    for token, route in zip(plan.batch.tokens, plan.routes):
        for choice in route.admitted:
            entry = deployment.entry(choice.expert)
            for shard in entry.expand:
                start, end = shard.span.start, shard.span.end
                job = ShardJob(token.name, choice.position, choice.expert, token.rank,
                               shard.span, token.hidden[start:end], shard.revision)
                destinations[shard.rank].append(job)
    return tuple(_request(EXPAND, topology, deployment, plan, rank, jobs)
                 for rank, jobs in sorted(destinations.items()))


def project_requests(topology: Topology, deployment: Deployment, plan: Plan,
                     activated: dict[tuple[str, int], tuple[float, ...]]
                     ) -> tuple[ShardRequest, ...]:
    """Stage 2: each project shard node receives the full activation and owns output rows."""
    destinations: dict[int, list[ShardJob]] = defaultdict(list)
    for token, route in zip(plan.batch.tokens, plan.routes):
        for choice in route.admitted:
            key = choice.key
            if key not in activated:
                raise ContractError(f"missing stage-1 activation for job {key}")
            entry = deployment.entry(choice.expert)
            for shard in entry.project:
                job = ShardJob(token.name, choice.position, choice.expert, token.rank,
                               shard.span, activated[key], shard.revision)
                destinations[shard.rank].append(job)
    return tuple(_request(PROJECT, topology, deployment, plan, rank, jobs)
                 for rank, jobs in sorted(destinations.items()))
