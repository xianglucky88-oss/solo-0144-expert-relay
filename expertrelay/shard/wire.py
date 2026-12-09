import json

from expertrelay.canonical import encode
from expertrelay.errors import ContractError
from expertrelay.shard.messages import (EXPAND, PROJECT, ShardContribution, ShardJob,
                                        ShardReply, ShardRequest)
from expertrelay.shard.slice import Slice

SHARD_VERSION = "expert-relay/shard/1"


def _job_rows(request: ShardRequest):
    return [(job.token, job.position, job.expert, job.origin,
             (job.span.start, job.span.end), job.values, job.revision) for job in request.jobs]


def _contribution_rows(reply: ShardReply):
    return [(item.token, item.position, item.expert, item.origin,
             (item.span.start, item.span.end), item.payload) for item in reply.contributions]


def pack_shard_request(request: ShardRequest) -> bytes:
    return encode((SHARD_VERSION, request.stage, "jobs", request.plan, request.topology,
                   request.deployment, request.destination, _job_rows(request)))


def pack_shard_reply(reply: ShardReply) -> bytes:
    return encode((SHARD_VERSION, reply.stage, "result", reply.plan, reply.topology,
                   reply.deployment, reply.rank, (reply.request_signature,
                                                  _contribution_rows(reply))))


def _envelope(data: bytes, kind: str) -> tuple[str, str, str, str, int, object]:
    if not isinstance(data, bytes):
        raise ContractError("wire message must be bytes")
    try:
        value = json.loads(data.decode("utf-8"))
    except (ValueError, RecursionError) as error:
        raise ContractError("invalid UTF-8 JSON shard message") from error
    if not isinstance(value, list) or len(value) != 8 or value[0] != SHARD_VERSION \
            or value[1] not in (EXPAND, PROJECT) or value[2] != kind:
        raise ContractError(f"expected shard {kind!r} message in {SHARD_VERSION}")
    _, stage, _, plan, topology, deployment, rank, body = value
    return stage, plan, topology, deployment, rank, body


def _slice(pair: object) -> Slice:
    if not isinstance(pair, list) or len(pair) != 2:
        raise ContractError("invalid coordinate slice on the wire")
    return Slice(pair[0], pair[1])


def _rows(rows: object, fields: int, list_fields: tuple[int, ...] = ()):
    if not isinstance(rows, list):
        raise ContractError("invalid shard wire row layout")
    for row in rows:
        if not isinstance(row, list) or len(row) != fields:
            raise ContractError("invalid shard wire row layout")
        if any(not isinstance(row[index], list) for index in list_fields):
            raise ContractError("invalid shard wire row layout")
    return rows


def unpack_shard_request(data: bytes) -> ShardRequest:
    stage, plan, topology, deployment, rank, body = _envelope(data, "jobs")
    jobs = []
    for row in _rows(body, 7, (5,)):
        token, position, expert, origin, span, values, revision = row
        jobs.append(ShardJob(token, position, expert, origin, _slice(span),
                             tuple(values), revision))
    return ShardRequest(stage, plan, topology, deployment, rank, tuple(jobs))


def unpack_shard_reply(data: bytes) -> ShardReply:
    stage, plan, topology, deployment, rank, body = _envelope(data, "result")
    if not isinstance(body, list) or len(body) != 2:
        raise ContractError("invalid shard reply envelope")
    signature, rows = body
    items = []
    for row in _rows(rows, 6, (5,)):
        token, position, expert, origin, span, payload = row
        if any(not isinstance(part, list) for part in payload):
            raise ContractError("invalid shard payload matrix")
        items.append(ShardContribution(token, position, expert, origin, _slice(span),
                                       tuple(tuple(part) for part in payload)))
    return ShardReply(stage, plan, topology, deployment, rank, signature, tuple(items))
