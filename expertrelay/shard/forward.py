from dataclasses import dataclass

from expertrelay.diagnostics.load import ExpertLoad
from expertrelay.model.batch import Batch
from expertrelay.model.topology import Topology
from expertrelay.reduction.output import TokenResult
from expertrelay.routing.plan import Plan
from expertrelay.routing.policy import Policy
from expertrelay.shard.manifest import Deployment
from expertrelay.shard.session import ShardSession
from expertrelay.shard.traffic import ShardLinkTraffic
from expertrelay.shard.worker import shard_execute
from expertrelay.shard.wire import (pack_shard_reply, pack_shard_request,
                                    unpack_shard_reply, unpack_shard_request)


@dataclass(frozen=True, slots=True)
class ShardForwardResult:
    plan: Plan
    tokens: tuple[TokenResult, ...]
    experts: tuple[ExpertLoad, ...]
    traffic: tuple[ShardLinkTraffic, ...]


def shard_exchange(nodes, request):
    """Synchronous in-process shard transport, including a JSON wire round trip."""
    received = unpack_shard_request(pack_shard_request(request))
    return unpack_shard_reply(pack_shard_reply(shard_execute(nodes, received)))


def sharded_forward(topology: Topology, batch: Batch, policy: Policy,
                    deployment: Deployment) -> ShardForwardResult:
    """Deliver a batch over sharded nodes and return results identical to full weights."""
    session = ShardSession(topology, batch, policy, deployment)
    for request in session.expand_packets:
        session.accept(shard_exchange(session.nodes, request))
    for request in session.project_packets:
        session.accept(shard_exchange(session.nodes, request))
    return ShardForwardResult(session.plan, session.finish(), session.expert_load(),
                              session.traffic())
