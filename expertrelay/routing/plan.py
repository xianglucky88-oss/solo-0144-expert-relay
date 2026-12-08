from dataclasses import dataclass
from enum import Enum

from expertrelay.model.batch import Batch
from expertrelay.routing.choice import Choice
from expertrelay.routing.decision import Decision


class RouteState(str, Enum):
    ROUTED = "routed"
    NO_ELIGIBLE_EXPERT = "no_eligible_expert"
    NO_SEAT = "no_seat"


@dataclass(frozen=True, slots=True)
class TokenRoute:
    token: str
    decisions: tuple[Decision, ...]

    @property
    def admitted(self) -> tuple[Choice, ...]:
        return tuple(decision.choice for decision in self.decisions if decision.admitted)

    @property
    def state(self) -> RouteState:
        if self.admitted:
            return RouteState.ROUTED
        return RouteState.NO_SEAT if self.decisions else RouteState.NO_ELIGIBLE_EXPERT


@dataclass(frozen=True, slots=True)
class Plan:
    signature: str
    topology_signature: str
    batch: Batch
    limits: tuple[tuple[str, int], ...]
    routes: tuple[TokenRoute, ...]
