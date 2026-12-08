from expertrelay.model.topology import Topology
from expertrelay.routing.policy import Policy


def seat_limits(topology: Topology, token_count: int, policy: Policy) -> tuple[tuple[str, int], ...]:
    enabled = sum(expert.enabled for expert in topology.experts)
    if not enabled or not token_count:
        return tuple((expert.name, 0) for expert in topology.experts)
    denominator = enabled * 1000
    nominal = token_count * min(policy.top_k, enabled) * policy.capacity_permille
    shared = max(policy.minimum_capacity, (nominal + denominator - 1) // denominator)
    return tuple((expert.name, min(shared, expert.capacity if expert.capacity is not None
                                   else shared) if expert.enabled else 0)
                 for expert in topology.experts)
