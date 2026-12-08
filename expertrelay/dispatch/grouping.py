from collections import defaultdict

from expertrelay.dispatch.job import Job
from expertrelay.dispatch.packet import Packet
from expertrelay.errors import ContractError
from expertrelay.model.topology import Topology


def verified_groups(topology: Topology, packet: Packet) -> dict[str, list[Job]]:
    if packet.topology != topology.signature or packet.destination not in topology.ranks:
        raise ContractError("packet belongs to a different topology or rank")
    groups: dict[str, list[Job]] = defaultdict(list)
    for job in packet.jobs:
        expert = topology.expert(job.expert)
        if not expert.enabled or expert.rank != packet.destination:
            raise ContractError(f"expert {expert.name!r} is unavailable on rank {packet.destination}")
        if job.origin not in topology.ranks or len(job.hidden) != topology.width:
            raise ContractError(f"invalid source rank or hidden width for job {job.key!r}")
        groups[expert.name].append(job)
    return groups
