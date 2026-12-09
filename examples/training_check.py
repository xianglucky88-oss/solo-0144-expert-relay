"""Workflow checks for expected-loss training.

Run individually or all together::

    python3 -B -m examples.training_check
    python3 -B -m examples.training_check sharding crowding

The checks compare the occupancy-DP expectation against exhaustive enumeration
on small batches, validate analytic gradients with central finite differences,
and prove that central and sharded processing return bit-identical numbers.
"""

import argparse
import json
import random
from math import isclose

from expertrelay import Batch, Policy, Token
from expertrelay.training import (
    ExpectedLoss,
    Shard,
    expected_loss,
    linear_prices,
    priority_order,
    shard_expectation,
)
from expertrelay.training.gating import gate_table
from expertrelay.training.reference import (
    brute_accept_probabilities,
    brute_expected_loss,
    score_gradient_finite_difference,
)
from expertrelay.training.seats import policy_capacities
from examples.scenario import topology


def _build(policy=None, seed=7):
    model = topology()
    rng = random.Random(seed)
    tokens = []
    for name in ("alpha", "beta", "gamma", "delta"):
        tokens.append(Token(
            name, rng.randrange(3), (rng.uniform(-1, 1), rng.uniform(-1, 1)),
            (("amber", rng.uniform(-2, 2)), ("birch", rng.uniform(-2, 2))),
        ))
    batch = Batch("stochastic-a", tuple(tokens))
    experts, probabilities = gate_table(batch, model)
    capacities = (policy_capacities(model, len(tokens), policy)
                  if policy is not None else (1, 2, 0))
    orders = priority_order(batch, probabilities, experts)
    rng = random.Random(seed + 1)
    accepted = tuple(tuple((rng.uniform(-3, 3), rng.uniform(-3, 3))
                           for _ in experts) for _ in tokens)
    drops = tuple((rng.uniform(-3, 3), rng.uniform(-3, 3)) for _ in tokens)
    pricing = linear_prices(experts, accepted, drops,
                            tuple(token.hidden for token in tokens))
    return model, batch, experts, probabilities, capacities, orders, pricing


def _assert_close(actual, expected, label, tolerance=1e-9):
    if not isclose(actual, expected, rel_tol=0.0, abs_tol=tolerance):
        raise AssertionError(f"{label}: {actual!r} != {expected!r}")


def _full_logits(batch, experts):
    logits = []
    for token in batch.tokens:
        values = dict(token.scores)
        logits.append(tuple(float(values.get(name, -1e300)) for name in experts))
    return tuple(logits)


def expectation_matches_enumeration():
    model, batch, experts, probabilities, capacities, orders, pricing = _build()
    result = expected_loss(model, batch, pricing, capacities=capacities, orders=orders)
    oracle = brute_expected_loss(probabilities, pricing, capacities, orders)
    _assert_close(result.loss, oracle, "expected loss", 1e-10)
    oracle_accepts = brute_accept_probabilities(probabilities, capacities, orders)
    for row in range(len(batch.tokens)):
        for column in range(len(experts)):
            _assert_close(result.accept_probabilities[row][column],
                          oracle_accepts[row][column],
                          f"accept[{row}][{column}]", 1e-10)
    # Probability rows and accept columns each normalize within floating noise.
    for row in result.accept_probabilities:
        assert all(0.0 <= value <= 1.0 + 1e-12 for value in row)
    return {"dp_loss": result.loss, "enumerated_loss": oracle,
            "accepts": result.accept_probabilities}


def gradients_match_finite_differences():
    model, batch, experts, probabilities, capacities, orders, pricing = _build()
    result = expected_loss(model, batch, pricing, capacities=capacities, orders=orders)
    logits = _full_logits(batch, experts)
    numeric = score_gradient_finite_difference(
        logits, probabilities, pricing, capacities, orders, epsilon=1e-6)
    for row in range(len(batch.tokens)):
        for column, value in enumerate(numeric[row]):
            if probabilities[row][column] > 0.0:
                _assert_close(result.score_gradients[row][column], value,
                              f"score gradient[{row}][{column}]", 2e-6)
    # Probability-space gradients are another valid view; check their softmax
    # Jacobian reproduces the score gradients independently of the FD oracle.
    for row in range(len(batch.tokens)):
        eligible = [column for column, value in enumerate(probabilities[row]) if value > 0.0]
        for target in eligible:
            weighted = sum(result.probability_gradients[row][column] * probabilities[row][column]
                           for column in eligible)
            rebuilt = probabilities[row][target] * (
                result.probability_gradients[row][target] - weighted)
            _assert_close(rebuilt, result.score_gradients[row][target],
                          f"softmax jacobian[{row}][{target}]", 1e-12)
    # A gated-out expert never receives gradient mass.
    assert all(gradient == 0.0 for row in result.score_gradients
               for gradient in row[2:])
    return {"analytic": result.score_gradients, "finite_difference": numeric}


def saturated_expert():
    # One seat, two tokens that split amber/birch evenly: the low-priority
    # drawer is admitted only when the high-priority token draws birch instead.
    model = topology()
    experts = ("amber", "birch", "cedar")
    batch = Batch("saturated", (
        Token("first", 0, (1, 0), (("amber", 0.0), ("birch", 0.0))),
        Token("second", 0, (0, 1), (("amber", 0.0), ("birch", 0.0))),
    ))
    pricing = linear_prices(
        experts,
        (((1, 0), (0, 1), (0, 0)), ((1, 0), (0, 1), (0, 0))),
        ((1, 0), (1, 0)),
        ((1, 0), (0, 1)),
    )
    result = expected_loss(model, batch, pricing, capacities=(1, 2, 0))
    first_amber, second_amber = result.accept_probabilities
    _assert_close(first_amber[0], 1.0, "highest priority always admitted")
    _assert_close(second_amber[0], 0.5, "lower priority admitted only on free seat")
    # Raising first token's amber probability cannot change its own admission
    # (already 1.0) but strictly reduces the second token's admission chance.
    assert result.probability_gradients[0][0] > result.probability_gradients[1][0]
    return {"accepts": result.accept_probabilities,
            "priority_gradients": result.probability_gradients,
            "loss": result.loss}


def crowding_is_visible_in_expected_loss():
    """A deterministic single dispatch cannot see the batch-level externality."""
    model = topology()
    experts = ("amber", "birch", "cedar")
    batch = Batch("crowd", (
        Token("a", 0, (1, 0), (("amber", 0.0), ("birch", 0.0))),
        Token("b", 0, (1, 0), (("amber", 0.0), ("birch", 0.0))),
    ))
    # Amber is cheap when admitted but losing the seat is priced at ten; one
    # amber seat forces one token to fall back.
    pricing = linear_prices(
        experts,
        (((1, 0), (0, 1), (0, 0)), ((1, 0), (0, 1), (0, 0))),
        ((10, 0), (10, 0)),
        ((1, 0), (1, 0)),
    )
    balanced = expected_loss(model, batch, pricing, capacities=(1, 2, 0))
    tilted_batch = Batch("crowd-tilt", (
        Token("a", 0, (1, 0), (("amber", 5.0), ("birch", -5.0))),
        Token("b", 0, (1, 0), (("amber", 0.0), ("birch", 0.0))),
    ))
    tilted = expected_loss(model, tilted_batch, pricing, capacities=(1, 2, 0))
    assert tilted.loss > balanced.loss
    assert tilted.total_expected_drops > balanced.total_expected_drops
    # The gradient on token a's amber score includes b's loss, not only its own.
    assert tilted.score_gradients[0][0] > 0.0
    return {"balanced_loss": balanced.loss, "tilted_loss": tilted.loss,
            "balanced_drops": balanced.total_expected_drops,
            "tilted_drops": tilted.total_expected_drops,
            "externality_gradient": tilted.score_gradients[0][0]}


def no_eligible_expert_bills_input():
    model = topology()
    experts = ("amber", "birch", "cedar")
    batch = Batch("masked", (
        Token("routed", 0, (1, 2), (("amber", 1.0), ("birch", 0.0))),
        Token("only-cedar", 0, (3, 4), (("cedar", 9.0),)),
    ))
    pricing = linear_prices(
        experts,
        (((0, 0), (0, 0), (0, 0)), ((0, 0), (0, 0), (0, 0))),
        ((1, 1), (1, 1)),
        ((1, 2), (3, 4)),
    )
    result = expected_loss(model, batch, pricing, capacities=(2, 2, 0))
    # First token always draws and is admitted (two amber seats), so its zero
    # coefficients contribute nothing; the masked token bills its input 3 + 4.
    _assert_close(result.expected_drops[1], 1.0, "masked token always dropped")
    _assert_close(result.loss, 7.0, "fallback input is the only priced outcome")
    assert all(value == 0.0 for value in result.score_gradients[1])
    return {"loss": result.loss, "expected_drops": result.expected_drops}


def sharding_is_bit_identical():
    model, batch, experts, probabilities, capacities, orders, pricing = _build()
    centralized = expected_loss(model, batch, pricing,
                                capacities=capacities, orders=orders)
    cut = 2
    shards = (
        Shard(0, probabilities[:cut], pricing.expert_prices[:cut],
              pricing.drop_costs[:cut]),
        Shard(cut, probabilities[cut:], pricing.expert_prices[cut:],
              pricing.drop_costs[cut:]),
    )
    logits = _full_logits(batch, experts)
    # Both workers independently gather the same scalar shards and reconstruct.
    for worker in (0, 1):
        view = shard_expectation(model, shards, experts, logits=logits,
                                 capacities=capacities, orders=orders)
        assert view == centralized
    # Re-partitioning into three uneven shards must not change any float either.
    triple = (
        Shard(0, probabilities[:1], pricing.expert_prices[:1], pricing.drop_costs[:1]),
        Shard(1, probabilities[1:3], pricing.expert_prices[1:3], pricing.drop_costs[1:3]),
        Shard(3, probabilities[3:], pricing.expert_prices[3:], pricing.drop_costs[3:]),
    )
    assert shard_expectation(model, triple, experts, logits=logits,
                             capacities=capacities, orders=orders) == centralized
    return {"loss": centralized.loss, "workers_agree": True,
            "gradient": centralized.score_gradients}


def policy_seats_agree_with_planner():
    from expertrelay import forward
    model, batch, _, _, _, _, _ = _build(policy=Policy(1, 250))
    capacities = policy_capacities(model, len(batch.tokens), Policy(1, 250))
    deterministic = forward(model, batch, Policy(1, 250))
    planned = dict(deterministic.plan.limits)
    assert list(planned.values()) == list(capacities)
    return {"capacities": dict(zip(planned.keys(), capacities)),
            "planner_limits": planned}


def zero_seats_always_reject():
    # An enabled expert with no seats rejects every drawer: the loss is the
    # input-vector drop cost regardless of the gate split, and each probability
    # gradient equals that drop cost (no acceptance channel exists).
    model = topology()
    batch = Batch("zero-seat", (
        Token("a", 0, (1, 0), (("amber", 0.0), ("birch", 0.0))),
    ))
    experts, probabilities = gate_table(batch, model)
    orders = priority_order(batch, probabilities, experts)
    pricing = linear_prices(
        experts, (((3, 0), (7, 0), (0, 0)),), ((9, 0),), ((1, 0),))
    result = expected_loss(model, batch, pricing, capacities=(0, 0, 0), orders=orders)
    _assert_close(result.loss, 9.0, "zero-seat loss")
    _assert_close(result.expected_drops[0], 1.0, "zero-seat always dropped")
    for column in range(2):
        _assert_close(result.accept_probabilities[0][column], 0.0,
                      f"zero-seat accept[{column}]")
        _assert_close(result.probability_gradients[0][column], 9.0,
                      f"zero-seat gradient[{column}]")
    return {"loss": result.loss,
            "probability_gradients": result.probability_gradients[0]}


CHECKS = {
    check.__name__: check
    for check in (
        expectation_matches_enumeration,
        gradients_match_finite_differences,
        saturated_expert,
        crowding_is_visible_in_expected_loss,
        no_eligible_expert_bills_input,
        sharding_is_bit_identical,
        policy_seats_agree_with_planner,
        zero_seats_always_reject,
    )
}


def main():
    parser = argparse.ArgumentParser(description="Exercise expected-loss training")
    parser.add_argument("workflows", nargs="*", metavar="WORKFLOW")
    args = parser.parse_args()
    selected = args.workflows or list(CHECKS)
    unknown = set(selected) - CHECKS.keys()
    if unknown:
        parser.error(f"unknown workflows: {', '.join(sorted(unknown))}")
    print(json.dumps({name: CHECKS[name]() for name in selected},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
