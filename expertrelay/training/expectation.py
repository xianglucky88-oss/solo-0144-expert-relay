"""Exact expected batch loss and its gate-score gradients.

Forward model for one round:

* every token independently draws one eligible expert from its gate row;
* each expert admits drawers in a fixed priority order until its seats fill;
* an admitted draw is priced at the caller's linear price for that
  ``(token, expert)`` pair; a rejected draw is priced at the input vector.

The expected loss is a sum over tokens, so for token ``i`` and expert ``e``::

    L_i = sum_e p[i, e] * (a[i, e] * price[i, e] + (1 - a[i, e]) * drop[i])

where ``a[i, e]`` is the probability the drawer is admitted given the draws of
the higher-priority tokens.  An all-zero gate row never draws and simply adds
its drop cost.

Two channels drive the gradient with respect to a gate probability:

1. own routing -- token ``i`` shifts mass between its own outcomes;
2. crowding out -- token ``i``'s draw probability moves the occupancy
   distribution seen by every lower-priority token at the same expert.

Both are accumulated in a single reverse pass over each expert's priority
order.  Priority order itself is treated as fixed, matching the requirement
that gradients follow the current round's ordering.
"""

from dataclasses import dataclass
from math import fsum

from expertrelay.errors import ContractError
from expertrelay.model.batch import Batch
from expertrelay.model.topology import Topology
from expertrelay.training.gating import check_probabilities, check_scores, gate_table
from expertrelay.training.occupancy import (
    acceptance_prefix,
    prefix_products,
)
from expertrelay.training.pricing import Pricing, check_pricing
from expertrelay.training.priority import check_orders, priority_order
from expertrelay.training.seats import physical_capacities


@dataclass(frozen=True, slots=True)
class ExpectedLoss:
    loss: float
    accept_probabilities: tuple[tuple[float, ...], ...]
    probability_gradients: tuple[tuple[float, ...], ...]
    score_gradients: tuple[tuple[float, ...], ...]
    expected_drops: tuple[float, ...]
    experts: tuple[str, ...]

    @property
    def total_expected_drops(self) -> float:
        return fsum(self.expected_drops)


@dataclass(frozen=True, slots=True)
class Shard:
    """One worker's contiguous slice of the batch, in global token order."""

    token_offset: int
    probabilities: tuple[tuple[float, ...], ...]
    expert_prices: tuple[tuple[float, ...], ...]
    drop_costs: tuple[float, ...]


def expected_loss(topology: Topology,
                  batch: Batch,
                  pricing: Pricing,
                  *,
                  scores: tuple[tuple[float, ...], ...] | None = None,
                  capacities: tuple[int, ...] | None = None,
                  orders: tuple[tuple[int, ...], ...] | None = None) -> ExpectedLoss:
    """Compute the expected batch loss and per-token gate-score gradients.

    ``scores`` are the raw gate logits in the returned expert column order; when
    omitted they are rebuilt from each token's stored scores.  Gradients are
    returned for those logits, alongside gradients with respect to the softmax
    probabilities (useful when a caller supplies probabilities directly).
    """
    batch.validate_for(topology)
    experts, probabilities = gate_table(batch, topology)
    check_probabilities(experts, probabilities)
    token_count = len(batch.tokens)
    check_pricing(pricing, experts, token_count)
    if capacities is None:
        capacities = physical_capacities(topology, token_count)
    if len(capacities) != len(experts) or any(value < 0 for value in capacities):
        raise ContractError("one nonnegative seat capacity is required per expert")
    if orders is None:
        orders = priority_order(batch, probabilities, experts)
    check_orders(orders, experts, token_count)

    logits = _logits(batch, topology, experts) if scores is None else tuple(
        tuple(row) for row in scores)
    check_scores(logits, experts)

    accepts = tuple([0.0] * len(experts) for _ in range(token_count))
    probability_grad = tuple([0.0] * len(experts) for _ in range(token_count))
    expected_drops = [0.0] * token_count
    loss_terms: list[float] = [0.0] * token_count
    for row in range(token_count):
        if not any(probabilities[row]):
            # No eligible expert: no draw happens, the fallback input is always billed.
            loss_terms[row] = pricing.drop_costs[row]
            expected_drops[row] = 1.0

    for column, capacity in enumerate(capacities):
        order = orders[column]
        column_probs = tuple(probabilities[row][column] for row in order)
        if capacity <= 0:
            # No seats: every drawer is rejected and the prefix never admits.
            for row in order:
                probability = probabilities[row][column]
                accepts[row][column] = 0.0
                expected_drops[row] += probability
                loss_terms[row] += probability * pricing.drop_costs[row]
                probability_grad[row][column] += pricing.drop_costs[row]
            continue
        history = prefix_products(capacity, column_probs)
        _expert_backward(
            column, capacity, order, probabilities, pricing, history,
            accepts, probability_grad, expected_drops, loss_terms,
        )

    loss = fsum(loss_terms)
    score_grad = _softmax_backward(logits, probabilities, probability_grad, token_count, experts)
    return ExpectedLoss(
        loss=loss,
        accept_probabilities=tuple(tuple(row) for row in accepts),
        probability_gradients=tuple(tuple(row) for row in probability_grad),
        score_gradients=score_grad,
        expected_drops=tuple(expected_drops),
        experts=experts,
    )


def _expert_backward(column, capacity, order, probabilities, pricing: Pricing,
                     history, accepts, probability_grad, expected_drops, loss_terms) -> None:
    """Forward accept probabilities plus reverse-mode gradients for one expert."""
    # Forward: record each drawer's admission probability and its loss term.
    for position, row in enumerate(order):
        probability = probabilities[row][column]
        accept = acceptance_prefix(history[position])
        accepts[row][column] = accept
        reject = 1.0 - accept
        price = pricing.expert_prices[row][column]
        drop = pricing.drop_costs[row]
        expected_drops[row] += probability * reject
        loss_terms[row] += probability * (accept * price + reject * drop)

    # Reverse pass over the occupancy chain.  ``sensitivity[k]`` holds the
    # sensitivity of the downstream loss terms (positions t+1 and beyond) to
    # occupancy state k of the current prefix s_t, so it never contains the
    # current token's own loss while the crowding term is measured.
    sensitivity = [0.0] * (capacity + 1)
    for position in range(len(order) - 1, -1, -1):
        row = order[position]
        probability = probabilities[row][column]
        prefix = history[position]
        accept = acceptance_prefix(prefix)
        price = pricing.expert_prices[row][column]
        drop = pricing.drop_costs[row]
        own_effect = accept * price + (1.0 - accept) * drop

        # The transition maps s' = (1-p) s + p shifted(s); d s'/d p equals
        # shifted(s) - s, with the saturated state absorbing overflow.
        crowd_effect = 0.0
        for state in range(capacity):
            shifted = prefix[state - 1] if state else 0.0
            crowd_effect += sensitivity[state] * (shifted - prefix[state])
        crowd_effect += sensitivity[capacity] * prefix[capacity - 1]
        probability_grad[row][column] += own_effect + crowd_effect

        # Back-propagate to the previous prefix s_{t-1} = T_t^T sensitivity.
        propagated = [0.0] * (capacity + 1)
        for state in range(capacity + 1):
            value = sensitivity[state]
            if value == 0.0:
                continue
            stay_weight = 1.0 if state == capacity else 1.0 - probability
            propagated[state] += value * stay_weight
            if state > 0:
                propagated[state - 1] += value * probability
        # The current term depends on s_{t-1} through accept = 1 - s_{t-1}[C].
        # Add it to the previous-prefix sensitivity only, where it can affect
        # higher-priority tokens; it must never feed back into this token.
        propagated[capacity] -= probability * (price - drop)
        sensitivity = propagated


def _logits(batch: Batch, topology: Topology, experts: tuple[str, ...]) -> tuple[tuple[float, ...], ...]:
    stored = []
    for token in batch.tokens:
        values = {name: value for name, value in token.scores if topology.expert(name).enabled}
        stored.append(tuple(float(values.get(name, -1e300)) for name in experts))
    return tuple(stored)


def _softmax_backward(logits, probabilities, probability_grad, token_count, experts) -> tuple[tuple[float, ...], ...]:
    """Chain rule from softmax probabilities back to the raw gate scores.

    Ineligible columns carry a hard mask; only eligible logits are differentiated
    and masked columns receive a zero gradient.  Using ``d p_j / d z_k`` on the
    eligible support keeps this valid even when a stored logit underflowed.
    """
    gradients = []
    for row in range(token_count):
        eligible = [column for column, value in enumerate(probabilities[row]) if value > 0.0]
        if not eligible:
            gradients.append(tuple(0.0 for _ in experts))
            continue
        row_grad = [0.0] * len(experts)
        for target in eligible:
            p_target = probabilities[row][target]
            total = fsum(probability_grad[row][column] * probabilities[row][column]
                         for column in eligible)
            row_grad[target] = p_target * (probability_grad[row][target] - total)
        gradients.append(tuple(row_grad))
    return tuple(gradients)


def shard_expectation(topology: Topology,
                      shards: tuple[Shard, ...],
                      pricing_columns: tuple[str, ...],
                      *,
                      logits: tuple[tuple[float, ...], ...],
                      capacities: tuple[int, ...],
                      orders: tuple[tuple[int, ...], ...]) -> ExpectedLoss:
    """Reconstruct one batch from worker shards and evaluate the expectation.

    Shards describe contiguous global token slices.  Every worker can call this
    with the gathered inputs and obtain the identical :class:`ExpectedLoss`; no
    worker-local reordering is performed, so centralized and sharded runs are
    bit-identical.  The expensive expert feed-forward stays on the workers --
    only scalar prices, probabilities and drop costs cross the boundary.
    """
    if not shards:
        raise ContractError("at least one shard is required")
    offsets = [shard.token_offset for shard in shards]
    if offsets != sorted(offsets) or len(set(offsets)) != len(offsets):
        raise ContractError("shards must use unique, ordered token offsets")
    token_count = sum(len(shard.probabilities) for shard in shards)
    if offsets[0] != 0 or any(offset not in range(token_count) for offset in offsets):
        raise ContractError("shards must tile the batch starting at token zero")
    ordered = sorted(shards, key=lambda shard: shard.token_offset)
    cursor = 0
    probabilities: list[tuple[float, ...]] = []
    expert_prices: list[tuple[float, ...]] = []
    drop_costs: list[float] = []
    for shard in ordered:
        if shard.token_offset != cursor:
            raise ContractError("shards must contiguously cover the batch without overlap")
        width = len(shard.probabilities)
        if (len(shard.expert_prices) != width or len(shard.drop_costs) != width
                or any(len(row) != len(pricing_columns) for row in shard.probabilities)
                or any(len(row) != len(pricing_columns) for row in shard.expert_prices)):
            raise ContractError("shard rows must align to the shared expert columns")
        probabilities.extend(shard.probabilities)
        expert_prices.extend(shard.expert_prices)
        drop_costs.extend(shard.drop_costs)
        cursor += width

    experts = tuple(pricing_columns)
    check_probabilities(experts, tuple(probabilities))
    check_scores(logits, experts)
    pricing = Pricing(experts, tuple(expert_prices), tuple(drop_costs))
    check_orders(orders, experts, token_count)
    return _evaluate(experts, tuple(probabilities), pricing, logits, capacities, orders)


def _evaluate(experts, probabilities, pricing: Pricing, logits, capacities, orders) -> ExpectedLoss:
    token_count = len(probabilities)
    accepts = tuple([0.0] * len(experts) for _ in range(token_count))
    probability_grad = tuple([0.0] * len(experts) for _ in range(token_count))
    expected_drops = [0.0] * token_count
    loss_terms: list[float] = [0.0] * token_count
    for row in range(token_count):
        if not any(probabilities[row]):
            loss_terms[row] = pricing.drop_costs[row]
            expected_drops[row] = 1.0
    for column, capacity in enumerate(capacities):
        order = orders[column]
        column_probs = tuple(probabilities[row][column] for row in order)
        if capacity <= 0:
            for row in order:
                probability = probabilities[row][column]
                expected_drops[row] += probability
                loss_terms[row] += probability * pricing.drop_costs[row]
                probability_grad[row][column] += pricing.drop_costs[row]
            continue
        history = prefix_products(capacity, column_probs)
        _expert_backward(
            column, capacity, order, probabilities, pricing, history,
            accepts, probability_grad, expected_drops, loss_terms,
        )
    loss = fsum(loss_terms)
    score_grad = _softmax_backward(logits, probabilities, probability_grad, token_count, experts)
    return ExpectedLoss(
        loss=loss,
        accept_probabilities=tuple(tuple(row) for row in accepts),
        probability_gradients=tuple(tuple(row) for row in probability_grad),
        score_gradients=score_grad,
        expected_drops=tuple(expected_drops),
        experts=experts,
    )
