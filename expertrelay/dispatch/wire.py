import json

from expertrelay.canonical import encode
from expertrelay.dispatch.job import Job
from expertrelay.dispatch.packet import Packet
from expertrelay.dispatch.reply import Contribution, Reply
from expertrelay.errors import ContractError

VERSION = "expert-relay/1"


def pack_request(packet: Packet) -> bytes:
    rows = [(job.token, job.position, job.expert, job.origin, job.hidden) for job in packet.jobs]
    return encode((VERSION, "jobs", packet.plan, packet.topology, packet.destination, rows))


def pack_reply(reply: Reply) -> bytes:
    rows = [(item.token, item.position, item.expert, item.hidden) for item in reply.contributions]
    return encode((VERSION, "result", reply.plan, reply.topology, reply.rank,
                   (reply.request_signature, rows)))


def _message(data: bytes, kind: str) -> tuple[str, str, int, object]:
    if not isinstance(data, bytes):
        raise ContractError("wire message must be bytes")
    try:
        value = json.loads(data.decode("utf-8"))
    except (ValueError, RecursionError) as error:
        raise ContractError("invalid UTF-8 JSON message") from error
    if not isinstance(value, list) or len(value) != 6 or value[:2] != [VERSION, kind]:
        raise ContractError(f"expected {kind!r} message in {VERSION}")
    _, _, plan, topology, rank, body = value
    return plan, topology, rank, body


def _rows(rows: object, fields: int) -> list:
    if not isinstance(rows, list) or any(not isinstance(row, list) or len(row) != fields
                                        or not isinstance(row[-1], list) for row in rows):
        raise ContractError("invalid wire row layout")
    return rows


def unpack_request(data: bytes) -> Packet:
    plan, topology, rank, body = _message(data, "jobs")
    return Packet(plan, topology, rank, tuple(Job(*row) for row in _rows(body, 5)))


def unpack_reply(data: bytes) -> Reply:
    plan, topology, rank, body = _message(data, "result")
    if not isinstance(body, list) or len(body) != 2:
        raise ContractError("invalid reply envelope")
    signature, rows = body
    return Reply(plan, topology, rank, signature,
                 tuple(Contribution(*row) for row in _rows(rows, 4)))
