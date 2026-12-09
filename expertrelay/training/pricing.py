"""Linear pricing of token outputs.

The caller prices a token's output linearly.  For token ``i`` and expert ``e``
it supplies a coefficient vector ``w[i, e]``; an accepted draw of expert ``e``
contributes the scalar price ``dot(w[i, e], output_e(x_i))`` to the expected
loss.  A rejected ("dropped") draw is priced at the *input* vector, i.e. the
fallback output the deterministic library returns when no seat is available:
``drop_cost[i] = dot(w[i, drop], x_i)``.  Keeping the drop coefficient separate
from the expert coefficients lets a rejection carry a different price from an
acceptance even though both are linear in a vector.

Because every price is scalar and linear, the expectation over random draws can
be computed exactly from accept probabilities without materializing expert
outputs inside this package.
"""

from dataclasses import dataclass
from math import fsum

from expertrelay.errors import ContractError
from expertrelay.model.vectors import Vector


@dataclass(frozen=True, slots=True)
class Pricing:
    experts: tuple[str, ...]
    expert_prices: tuple[tuple[float, ...], ...]
    drop_costs: tuple[float, ...]

    @property
    def token_count(self) -> int:
        return len(self.drop_costs)


def _dot(left: Vector, right: Vector) -> float:
    return fsum(a * b for a, b in zip(left, right))


def linear_prices(experts: tuple[str, ...],
                  accepted: tuple[tuple[Vector, ...], ...],
                  drop_coefficients: tuple[Vector, ...],
                  inputs: tuple[Vector, ...]) -> Pricing:
    """Build scalar prices from caller-supplied coefficient vectors.

    ``accepted[i][c]`` is the coefficient vector pricing the output of token
    ``i`` when expert column ``c`` accepts it; ``drop_coefficients[i]`` prices
    the fallback input vector ``inputs[i]`` when the draw is rejected.  Passing
    the same width-zero-free vectors for every outcome is allowed.
    """
    token_count = len(inputs)
    if len(accepted) != token_count or len(drop_coefficients) != token_count:
        raise ContractError("one accepted and one drop coefficient row are required per token")
    expert_prices: list[tuple[float, ...]] = []
    drop_costs: list[float] = []
    for row, drop_coef, hidden in zip(accepted, drop_coefficients, inputs):
        if len(row) != len(experts):
            raise ContractError("each accepted row needs one coefficient vector per expert")
        prices: list[float] = []
        for column, coefficient in enumerate(row):
            if len(coefficient) != len(hidden):
                raise ContractError(f"accepted coefficient width mismatch at expert column {column}")
            prices.append(_dot(coefficient, hidden))
        if len(drop_coef) != len(hidden):
            raise ContractError("drop coefficient width must match the input vector")
        drop_costs.append(_dot(drop_coef, hidden))
        expert_prices.append(tuple(prices))
    return Pricing(tuple(experts), tuple(expert_prices), tuple(drop_costs))


def check_pricing(pricing: Pricing, experts: tuple[str, ...], token_count: int) -> None:
    if pricing.experts != experts:
        raise ContractError("pricing expert columns do not match the gate table")
    if len(pricing.expert_prices) != token_count or len(pricing.drop_costs) != token_count:
        raise ContractError("pricing must cover every token")
    for row in pricing.expert_prices:
        if len(row) != len(experts) or any(value != value for value in row):
            raise ContractError("expert prices must be finite and aligned to experts")
    if any(value != value for value in pricing.drop_costs):
        raise ContractError("drop costs must be finite")
