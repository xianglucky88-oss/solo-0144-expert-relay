from dataclasses import dataclass
from typing import Mapping

from expertrelay.model.vectors import Vector
from expertrelay.reduction.mixture import mix
from expertrelay.reduction.weights import admitted_weights
from expertrelay.routing.choice import WorkKey
from expertrelay.routing.plan import Plan, RouteState


@dataclass(frozen=True, slots=True)
class TokenResult:
    token: str
    hidden: Vector
    state: RouteState
    weights: tuple[tuple[str, float], ...]


def consume(plan: Plan, values: Mapping[WorkKey, Vector]) -> tuple[TokenResult, ...]:
    results = []
    for token, route in zip(plan.batch.tokens, plan.routes):
        choices = route.admitted
        weights = admitted_weights(choices)
        hidden = mix(weights, values, len(token.hidden)) if weights else token.hidden
        experts = tuple((choice.expert, weight) for choice, (_, weight) in zip(choices, weights))
        results.append(TokenResult(token.name, hidden, route.state, experts))
    return tuple(results)
