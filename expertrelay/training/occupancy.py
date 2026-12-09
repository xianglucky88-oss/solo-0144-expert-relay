"""Occupancy distribution over an expert's seats.

For one expert, each token independently draws that expert with probability
``p``; higher-priority tokens are processed first.  After processing some
prefix of the priority order, ``s[k]`` is the probability that exactly ``k`` of
that expert's seats are occupied, truncated at its capacity ``C``.  The tail
probability (capacity already full) is folded into state ``C``.

One token advances the distribution with a truncated Bernoulli step::

    s'[0]        = (1 - p) * s[0]
    s'[k]        = p * s[k-1] + (1 - p) * s[k]      for 0 < k < C
    s'[C]        = p * s[C-1] + 1.0 * s[C]

so a prefix of the priority order is the repeated application of that step in a
fixed order.  Because the step order is determined solely by the (frozen)
priority list, shards that rebuild the same list produce the same sequence of
floating-point operations and therefore bit-identical results.
"""


def initial(capacity: int) -> tuple[float, ...]:
    distribution = [0.0] * (capacity + 1)
    distribution[0] = 1.0
    return tuple(distribution)


def step(distribution: tuple[float, ...], probability: float) -> tuple[float, ...]:
    """Advance the occupancy distribution by one token's Bernoulli draw."""
    capacity = len(distribution) - 1
    stay = 1.0 - probability
    result = [0.0] * (capacity + 1)
    for state, mass in enumerate(distribution):
        if mass == 0.0:
            continue
        if state < capacity:
            result[state] += mass * stay
            result[state + 1] += mass * probability
        else:
            # A draw when every seat is taken stays in the saturated state.
            result[state] += mass
    return tuple(result)


def prefix_products(capacity: int, probabilities: tuple[float, ...]) -> tuple[tuple[float, ...], ...]:
    """Occupancy distribution after each priority prefix.

    Returns ``(s_0, s_1, ..., s_m)`` where ``s_t`` is the distribution over
    occupied seats after the first ``t`` tokens.  ``s_0`` starts at state zero.
    """
    distribution = initial(capacity)
    history = [distribution]
    for probability in probabilities:
        distribution = step(distribution, probability)
        history.append(distribution)
    return tuple(history)


def acceptance_prefix(prefix_distribution: tuple[float, ...]) -> float:
    """Probability that the next token finds a free seat.

    Given the occupancy distribution of all higher-priority tokens, the next
    drawer is admitted unless every seat is already occupied (state ``C``).
    """
    return 1.0 - prefix_distribution[-1]
