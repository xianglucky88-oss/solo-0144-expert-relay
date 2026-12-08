from expertrelay.dispatch.packet import Packet
from expertrelay.dispatch.reply import Reply
from expertrelay.errors import ContractError
from expertrelay.model.vectors import Vector
from expertrelay.routing.choice import WorkKey


def validated_reply(packet: Packet, reply: Reply, width: int) -> dict[WorkKey, Vector]:
    if (reply.plan, reply.topology, reply.rank) != (packet.plan, packet.topology, packet.destination):
        raise ContractError("reply does not belong to the expected plan and rank")
    if reply.request_signature != packet.signature:
        raise ContractError("reply belongs to a different request payload")
    expected = {job.key: job.expert for job in packet.jobs}
    returned = {item.key: item.expert for item in reply.contributions}
    if returned != expected:
        raise ContractError("reply does not cover the exact expected expert jobs")
    if any(len(item.hidden) != width for item in reply.contributions):
        raise ContractError("reply uses the wrong residual width")
    return {item.key: item.hidden for item in reply.contributions}
