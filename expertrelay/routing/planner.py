from dataclasses import asdict

from expertrelay.canonical import fingerprint
from expertrelay.model.batch import Batch
from expertrelay.model.topology import Topology
from expertrelay.routing.admission import allocate
from expertrelay.routing.capacity import seat_limits
from expertrelay.routing.plan import Plan, TokenRoute
from expertrelay.routing.policy import Policy
from expertrelay.routing.ranking import choose


def make_plan(topology: Topology, batch: Batch, policy: Policy) -> Plan:
    batch.validate_for(topology)
    limits = seat_limits(topology, len(batch.tokens), policy)
    decisions = allocate(tuple(choose(token, topology, policy) for token in batch.tokens), dict(limits))
    routes = tuple(TokenRoute(token.name, row) for token, row in zip(batch.tokens, decisions))
    signature = fingerprint(("expert-relay/plan/1", topology.signature, asdict(batch), asdict(policy)))
    return Plan(signature, topology.signature, batch, limits, routes)
