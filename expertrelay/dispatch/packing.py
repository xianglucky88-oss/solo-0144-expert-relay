from collections import defaultdict

from expertrelay.dispatch.job import Job
from expertrelay.dispatch.packet import Packet
from expertrelay.errors import ContractError
from expertrelay.model.topology import Topology
from expertrelay.routing.plan import Plan


def make_packets(topology: Topology, plan: Plan) -> tuple[Packet, ...]:
    if topology.signature != plan.topology_signature:
        raise ContractError("plan belongs to a different topology")
    destinations: dict[int, list[Job]] = defaultdict(list)
    for token, route in zip(plan.batch.tokens, plan.routes):
        for choice in route.admitted:
            expert = topology.expert(choice.expert)
            destinations[expert.rank].append(Job(token.name, choice.position, choice.expert,
                                                 token.rank, token.hidden))
    return tuple(Packet(plan.signature, topology.signature, destination,
                        tuple(sorted(jobs, key=lambda job: (job.expert, job.token, job.position))))
                 for destination, jobs in sorted(destinations.items()))
