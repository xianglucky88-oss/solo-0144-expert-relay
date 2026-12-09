"""Exhaustive reference implementation for small batches.

Every joint assignment of experts to tokens is enumerated.  For each joint draw
the fixed priority order decides admission, and the assignment is replayed with
plain Python scalars.  This is intentionally independent of the occupancy DP and
serves as an oracle in the workflow checks.
"""

from itertools import product
from math import exp, fsum

from expertrelay.training.occupancy import acceptance_prefix, step
from expertrelay.training.pricing import Pricing


def brute_expected_loss(probabilities, pricing: Pricing, capacities, orders) -> float:
    token_count = len(probabilities)
    expert_count = len(capacities)
    choices = []
    for row in range(token_count):
        options = tuple(column for column in range(expert_count) if probabilities[row][column] > 0.0)
        choices.append(options if options else (-1,))

    total = 0.0
    for assignment in product(*choices):
        joint_probability = 1.0
        for row, column in enumerate(assignment):
            joint_probability *= 1.0 if column == -1 else probabilities[row][column]
        if joint_probability == 0.0:
            continue
        occupied = [0] * expert_count
        admitted = [[False] * expert_count for _ in range(token_count)]
        for column, order in enumerate(orders):
            for row in order:
                if assignment[row] == column and occupied[column] < capacities[column]:
                    admitted[row][column] = True
                    occupied[column] += 1
        assignment_loss = 0.0
        for row, column in enumerate(assignment):
            if column == -1:
                assignment_loss += pricing.drop_costs[row]
            elif admitted[row][column]:
                assignment_loss += pricing.expert_prices[row][column]
            else:
                assignment_loss += pricing.drop_costs[row]
        total += joint_probability * assignment_loss
    return total


def brute_accept_probabilities(probabilities, capacities, orders):
    """Conditional admission probability for each (token, expert) draw.

    For token ``i`` and expert ``e``, condition on that draw and enumerate the
    other tokens' assignments; the token is admitted when fewer than
    ``capacity[e]`` higher-priority tokens also draw ``e``.  The result is the
    same conditional quantity the occupancy DP computes directly.
    """
    token_count = len(probabilities)
    expert_count = len(capacities)
    accepts = [[0.0] * expert_count for _ in range(token_count)]
    for fixed_row in range(token_count):
        for fixed_column in range(expert_count):
            if probabilities[fixed_row][fixed_column] == 0.0:
                continue
            other_choices = []
            for row in range(token_count):
                if row == fixed_row:
                    other_choices.append((fixed_column,))
                    continue
                options = tuple(column for column in range(expert_count)
                                if probabilities[row][column] > 0.0)
                other_choices.append(options if options else (-1,))
            conditional = 0.0
            for assignment in product(*other_choices):
                weight = 1.0
                for row, column in enumerate(assignment):
                    if row != fixed_row:
                        weight *= 1.0 if column == -1 else probabilities[row][column]
                if weight == 0.0:
                    continue
                higher = sum(1 for row in orders[fixed_column]
                             if row != fixed_row and assignment[row] == fixed_column
                             and orders[fixed_column].index(row) < orders[fixed_column].index(fixed_row))
                if higher < capacities[fixed_column]:
                    conditional += weight
            accepts[fixed_row][fixed_column] = conditional
    return accepts


def score_gradient_finite_difference(logits, probabilities, pricing: Pricing, capacities,
                                     orders, epsilon: float = 1e-6):
    """Central differences of the exact expected loss w.r.t. raw gate scores.

    Each perturbed score row is re-softmaxed over its eligible support, so the
    comparison stays on valid multinomial distributions.  Masked (ineligible)
    columns are never probed and read back as zero.
    """
    from math import exp

    def softmax_row(row_logits):
        pivot = max(row_logits)
        scaled = [exp(value - pivot) for value in row_logits]
        total = fsum(scaled)
        return [value / total for value in scaled]

    def loss_from(probs):
        total = 0.0
        for row in range(len(probs)):
            if not any(probs[row]):
                total += pricing.drop_costs[row]
                continue
            for column, probability in enumerate(probs[row]):
                if probability == 0.0:
                    continue
                order = orders[column]
                prefix_probs = tuple(probs[candidate][column]
                                     for candidate in order[:order.index(row)])
                distribution = (1.0,) + (0.0,) * capacities[column]
                for earlier in prefix_probs:
                    distribution = step(distribution, earlier)
                accept = acceptance_prefix(distribution)
                total += probability * (accept * pricing.expert_prices[row][column]
                                        + (1.0 - accept) * pricing.drop_costs[row])
        return total

    gradients = [[0.0] * len(capacities) for _ in probabilities]
    for row in range(len(probabilities)):
        eligible = [column for column, value in enumerate(probabilities[row]) if value > 0.0]
        for target in eligible:
            up_rows = [list(item) for item in probabilities]
            down_rows = [list(item) for item in probabilities]
            row_logits = [logits[row][column] for column in eligible]
            up_logits = [value + (epsilon if column == target else 0.0)
                         for column, value in enumerate(row_logits)]
            down_logits = [value - (epsilon if column == target else 0.0)
                           for column, value in enumerate(row_logits)]
            for position, column in enumerate(eligible):
                up_rows[row][column] = softmax_row(up_logits)[position]
                down_rows[row][column] = softmax_row(down_logits)[position]
            up = loss_from(tuple(tuple(item) for item in up_rows))
            down = loss_from(tuple(tuple(item) for item in down_rows))
            gradients[row][target] = (up - down) / (2 * epsilon)
    return gradients
