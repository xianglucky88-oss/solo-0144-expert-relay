from collections import Counter
from dataclasses import dataclass

from expertrelay.routing.plan import Plan


@dataclass(frozen=True, slots=True)
class ExpertLoad:
    expert: str
    seats: int
    selected: int
    admitted: int

    @property
    def dropped(self) -> int:
        return self.selected - self.admitted


def expert_load(plan: Plan) -> tuple[ExpertLoad, ...]:
    decisions = tuple(decision for route in plan.routes for decision in route.decisions)
    selected = Counter(decision.choice.expert for decision in decisions)
    admitted = Counter(decision.choice.expert for decision in decisions if decision.admitted)
    return tuple(ExpertLoad(name, limit, selected[name], admitted[name]) for name, limit in plan.limits)
