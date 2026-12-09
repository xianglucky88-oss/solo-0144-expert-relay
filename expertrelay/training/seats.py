"""Per-expert seat limits for the stochastic expectation."""

from expertrelay.errors import ContractError
from expertrelay.model.topology import Topology


def physical_capacities(topology: Topology, token_count: int) -> tuple[int, ...]:
    """Seats per expert column from physical expert caps.

    A disabled expert always has zero seats (its gate column is zero as well).
    An enabled expert without a physical cap gets enough seats for the whole
    batch, which makes every draw accepted and removes competition there.
    """
    capacities = []
    for expert in topology.experts:
        if not expert.enabled:
            capacities.append(0)
        elif expert.capacity is None:
            capacities.append(token_count)
        else:
            capacities.append(expert.capacity)
    return tuple(capacities)


def policy_capacities(topology: Topology, token_count: int, policy) -> tuple[int, ...]:
    """Derive seats from a routing :class:`~expertrelay.routing.policy.Policy`.

    Reuses :func:`expertrelay.routing.capacity.seat_limits`, including the
    permille capacity factor, minimum shared seats and per-expert physical caps,
    so stochastic training and deterministic dispatch agree on seat counts.
    """
    from expertrelay.routing.capacity import seat_limits

    limits = dict(seat_limits(topology, token_count, policy))
    capacities = tuple(limits[expert.name] for expert in topology.experts)
    if any(not isinstance(value, int) or value < 0 for value in capacities):
        raise ContractError("seat limits must be nonnegative integers")
    return capacities
