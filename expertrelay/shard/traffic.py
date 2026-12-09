from dataclasses import dataclass

from expertrelay.shard.messages import EXPAND, PROJECT, ShardReply, ShardRequest

REQUEST = "request"
REPLY = "reply"


@dataclass(frozen=True, slots=True)
class ShardLinkTraffic:
    stage: str
    direction: str
    origin: int
    destination: int
    jobs: int
    payload_bytes: int

    @property
    def remote(self) -> bool:
        return self.origin != self.destination


def _request_traffic(stage: str, requests: tuple[ShardRequest, ...]) -> list[ShardLinkTraffic]:
    links: dict[tuple[str, str, int, int], list[int]] = {}
    for request in requests:
        for job in request.jobs:
            key = (stage, REQUEST, job.origin, request.destination)
            entry = links.setdefault(key, [0, 0])
            entry[0] += 1
            entry[1] += 8 * len(job.values)
    return [ShardLinkTraffic(stage, direction, origin, destination, jobs, size)
            for (stage, direction, origin, destination), (jobs, size) in sorted(links.items())]


def _reply_traffic(stage: str, replies: tuple[ShardReply, ...]) -> list[ShardLinkTraffic]:
    links: dict[tuple[str, str, int, int], list[int]] = {}
    for reply in replies:
        for item in reply.contributions:
            key = (stage, REPLY, reply.rank, item.origin)
            entry = links.setdefault(key, [0, 0])
            entry[0] += 1
            entry[1] += 8 * sum(len(row) for row in item.payload)
    return [ShardLinkTraffic(stage, direction, origin, destination, jobs, size)
            for (stage, direction, origin, destination), (jobs, size) in sorted(links.items())]


def shard_traffic(expand_requests: tuple[ShardRequest, ...],
                  expand_replies: tuple[ShardReply, ...],
                  project_requests: tuple[ShardRequest, ...],
                  project_replies: tuple[ShardReply, ...]) -> tuple[ShardLinkTraffic, ...]:
    """Byte counts of the actual inference numeric payload on every node-to-node link.

    Requests and replies are reported separately so both directions of every link are
    visible. Only the float payload is counted (8 bytes per value); JSON headers, keys
    and envelope overhead are excluded, matching the full-weight traffic convention.
    """
    rows = (_request_traffic(EXPAND, expand_requests)
            + _reply_traffic(EXPAND, expand_replies)
            + _request_traffic(PROJECT, project_requests)
            + _reply_traffic(PROJECT, project_replies))
    merged: dict[tuple[str, str, int, int], list[int]] = {}
    for row in rows:
        entry = merged.setdefault((row.stage, row.direction, row.origin, row.destination), [0, 0])
        entry[0] += row.jobs
        entry[1] += row.payload_bytes
    return tuple(ShardLinkTraffic(stage, direction, origin, destination, jobs, size)
                 for (stage, direction, origin, destination), (jobs, size) in sorted(merged.items()))
