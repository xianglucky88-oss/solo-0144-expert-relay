from expertrelay.dispatch.packet import Packet
from expertrelay.dispatch.reply import Reply
from expertrelay.dispatch.wire import pack_reply, pack_request, unpack_reply, unpack_request
from expertrelay.dispatch.worker import execute
from expertrelay.model.topology import Topology


def exchange(topology: Topology, packet: Packet) -> Reply:
    """Exercise the rank protocol with a synchronous, in-process transport."""
    received = unpack_request(pack_request(packet))
    return unpack_reply(pack_reply(execute(topology, received)))
