"""Fixed per-round seat priority order.

When an expert is oversubscribed, seats are handed out in this order and the
rest of that expert's drawers are rejected.  The default order reuses the
deterministic admission key: higher gate probability first, then token name,
then token position, so the stochastic trainer and the deterministic planner
tie-break identically.  The order is an input to the expectation, not a
differentiated quantity; gradients assume it stays fixed for the round.
"""

from collections.abc import Sequence

from expertrelay.errors import ContractError
from expertrelay.model.batch import Batch


def priority_order(batch: Batch, probabilities: Sequence[Sequence[float]],
                   experts: Sequence[str]) -> tuple[tuple[int, ...], ...]:
    """Per-expert token indices ordered by claim priority (highest priority first)."""
    token_names = tuple(token.name for token in batch.tokens)
    if len(probabilities) != len(token_names):
        raise ContractError("priority probabilities must have one row per token")
    orders = []
    for column, expert in enumerate(experts):
        candidates = [row for row in range(len(token_names)) if probabilities[row][column] > 0.0]
        candidates.sort(key=lambda row: (-probabilities[row][column], token_names[row], row))
        orders.append(tuple(candidates))
    return tuple(orders)


def check_orders(orders: tuple[tuple[int, ...], ...], experts: Sequence[str], token_count: int) -> None:
    if len(orders) != len(experts):
        raise ContractError("one priority order is required per expert")
    for column, order in enumerate(orders):
        if len(order) != len(set(order)) or any(not isinstance(row, int) for row in order):
            raise ContractError(f"priority order for expert {column} must be unique token indices")
        if any(row < 0 or row >= token_count for row in order):
            raise ContractError(f"priority order for expert {column} references an unknown token")


def order_mass(order: Sequence[int], probabilities: Sequence[Sequence[float]], column: int) -> float:
    return fsum(probabilities[row][column] for row in order)
