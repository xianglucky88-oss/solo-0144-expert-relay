from expertrelay.dispatch.grouping import verified_groups
from expertrelay.dispatch.packet import Packet
from expertrelay.dispatch.reply import Contribution, Reply
from expertrelay.model.topology import Topology


def execute(topology: Topology, packet: Packet) -> Reply:
    groups = verified_groups(topology, packet)
    contributions = []
    for name, jobs in groups.items():
        expert = topology.expert(name)
        for job in jobs:
            contributions.append(Contribution(job.token, job.position, name, expert.run(job.hidden)))
    return Reply(packet.plan, packet.topology, packet.destination, packet.signature, tuple(contributions))
