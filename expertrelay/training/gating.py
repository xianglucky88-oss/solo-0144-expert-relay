"""Gate distributions over the eligible experts of every token.

A token draws exactly one expert per round.  Ineligible (disabled or unscored)
experts are hard-masked to probability zero, matching the deterministic routing
eligibility rule, and the remaining logits use the same stable softmax as
:mod:`expertrelay.routing.softmax`.
"""

from math import exp, fsum

from expertrelay.errors import ContractError
from expertrelay.model.batch import Batch
from expertrelay.model.topology import Topology
from expertrelay.model.vectors import scalar


def gate_table(batch: Batch, topology: Topology) -> tuple[tuple[str, ...], tuple[tuple[float, ...], ...]]:
    """Return ``(experts, probabilities)`` aligned to a fixed expert column order.

    ``probabilities[i][c]`` is the probability that token ``i`` draws the expert
    in column ``c``.  Columns for experts the token cannot use are zero.  A token
    with no eligible expert produces an all-zero row: it never enters the draw and
    is always billed at its input vector.
    """
    experts = tuple(expert.name for expert in topology.experts)
    index = {name: column for column, name in enumerate(experts)}
    rows: list[tuple[float, ...]] = []
    for token in batch.tokens:
        logits = [float("-inf")] * len(experts)
        for name, value in token.scores:
            if topology.expert(name).enabled:
                logits[index[name]] = float(value)
        eligible = [(column, value) for column, value in enumerate(logits)
                    if value != float("-inf")]
        row = [0.0] * len(experts)
        if eligible:
            pivot = max(value for _, value in eligible)
            scaled = [(column, exp(value - pivot)) for column, value in eligible]
            total = fsum(weight for _, weight in scaled)
            for column, weight in scaled:
                row[column] = weight / total
        rows.append(tuple(row))
    return experts, tuple(rows)


def check_probabilities(experts: tuple[str, ...], rows: tuple[tuple[float, ...], ...]) -> None:
    width = len(experts)
    if not width:
        raise ContractError("expected loss requires at least one expert")
    for token, row in enumerate(rows):
        if len(row) != width or any(value < 0.0 for value in row):
            raise ContractError(f"gate row {token} must be nonnegative and aligned to experts")
        total = fsum(row)
        if total > 1.0 + 1e-12 or (total and total < 1.0 - 1e-12):
            raise ContractError(f"gate row {token} must normalize to one or be all zero")


def check_scores(scores: tuple[tuple[float, ...], ...], experts: tuple[str, ...]) -> None:
    for token, row in enumerate(scores):
        if len(row) != len(experts) or any(value != value or value in (float("inf"), float("-inf"))
                                           for value in row):
            raise ContractError(f"score row {token} must hold finite values for every expert")
        for value in row:
            scalar(value)
