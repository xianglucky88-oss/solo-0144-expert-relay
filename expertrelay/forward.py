from dataclasses import dataclass

from expertrelay.diagnostics.load import ExpertLoad, expert_load
from expertrelay.diagnostics.traffic import LinkTraffic, link_traffic
from expertrelay.dispatch.exchange import exchange
from expertrelay.model.batch import Batch
from expertrelay.model.topology import Topology
from expertrelay.reduction.output import TokenResult
from expertrelay.routing.plan import Plan
from expertrelay.routing.policy import Policy
from expertrelay.session import Session


@dataclass(frozen=True, slots=True)
class ForwardResult:
    plan: Plan
    tokens: tuple[TokenResult, ...]
    experts: tuple[ExpertLoad, ...]
    traffic: tuple[LinkTraffic, ...]


def forward(topology: Topology, batch: Batch, policy: Policy) -> ForwardResult:
    session = Session(topology, batch, policy)
    for packet in session.packets:
        session.accept(exchange(topology, packet))
    return ForwardResult(session.plan, session.finish(), expert_load(session.plan),
                         link_traffic(session.packets))
