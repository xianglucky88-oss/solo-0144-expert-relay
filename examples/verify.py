import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
import json
from math import copysign, exp, isclose

from examples.scenario import sample, topology
from expertrelay import (Affine, Batch, ContractError, Expert, IncompleteBatch, Policy,
                         Session, Token, Topology, capacity_sweep, execute, forward)
from expertrelay.backward import (BackwardSession, GradientCoordinator, GradientReceipt,
                                   backward, pack_gradient, unpack_gradient)
from expertrelay.dispatch.wire import pack_reply, pack_request, unpack_reply, unpack_request
from expertrelay.reduction.collection import ReplyState
from expertrelay.routing.plan import RouteState


def rejects(call, exception=ContractError):
    try:
        call()
    except exception as error:
        return str(error)
    raise AssertionError(f"expected {exception.__name__}")


def ranking():
    tied = Token("tie", 0, (1, 2), (("birch", 1), ("amber", 1), ("cedar", 100)))
    result = forward(topology(), Batch("tie", (tied,)), Policy(1))
    choice = result.plan.routes[0].admitted[0]
    assert (choice.expert, choice.confidence, result.tokens[0].hidden) == ("amber", 0.5, (2, 3))
    invalid = Batch("invalid", (replace(tied, scores=(("not-present", 0),)),))
    return {"chosen": choice.expert, "confidence": choice.confidence,
            "rejected": rejects(lambda: forward(topology(), invalid, Policy(1)))}


def capacity():
    result = forward(topology(), sample(), Policy(2, 250))
    assert {expert.expert: (expert.seats, expert.selected, expert.admitted, expert.dropped)
            for expert in result.experts} == {"amber": (1, 3, 1, 2), "birch": (1, 3, 1, 2),
                                              "cedar": (0, 0, 0, 0)}
    assert [row.weights for row in result.tokens] == [(), (("amber", 1.0),), (("birch", 1.0),), ()]
    changed_order = replace(sample(), tokens=tuple(reversed(sample().tokens)))
    reversed_result = forward(topology(), changed_order, Policy(2, 250))
    assert result.tokens == tuple(reversed(reversed_result.tokens))
    capped = forward(topology(), sample(), Policy(2, 4000))
    assert dict(capped.plan.limits)["birch"] == 2
    return {"load": [asdict(item) for item in result.experts], "capped": dict(capped.plan.limits)}


def weights():
    batch = Batch("extremes", (
        Token("a", 0, (1, 1), (("amber", 1e308), ("birch", -1e308))),
        Token("b", 0, (1, 1), (("amber", 1e308), ("birch", -1e308))),
    ))
    result = forward(topology(), batch, Policy(2, 500))
    assert result.tokens[0].weights == (("amber", 1.0), ("birch", 0.0))
    assert result.tokens[1].state is RouteState.NO_SEAT
    # If the saturated leading alternative is dropped, the surviving logit must
    # still receive unit mass even if its pre-admission probability was zero.
    ordered_batch = replace(batch, tokens=(replace(batch.tokens[0], scores=(("amber", 1e308),)),
                                           batch.tokens[1]))
    survived = forward(topology(), ordered_batch, Policy(2, 500)).tokens[1]
    assert survived.weights == (("birch", 1.0),) and survived.hidden == (6, -2)
    baseline = forward(topology(), sample(), Policy(2))
    alpha = baseline.tokens[1]
    probability = 1 / (1 + exp(-2))
    assert alpha.token == "alpha" and len(alpha.weights) == 2
    assert all(isclose(a, b, rel_tol=0, abs_tol=1e-12)
               for a, b in zip(alpha.hidden, (4 * probability, probability)))
    return {"accepted": survived.weights, "output": survived.hidden, "mixed": alpha.hidden}


def packet():
    session = Session(topology(), sample(), Policy(2))
    assert tuple(item.destination for item in session.packets) == (0, 1)
    sends, returns = 0, 0
    for request in session.packets:
        payload = pack_request(request)
        decoded = unpack_request(payload)
        assert decoded == request and pack_request(decoded) == payload
        response = pack_reply(execute(topology(), decoded))
        reply = unpack_reply(response)
        assert pack_reply(reply) == response
        session.accept(reply)
        sends += len(payload)
        returns += len(response)
    assert session.finish() == forward(topology(), sample(), Policy(2)).tokens
    return {"request_bytes": sends, "reply_bytes": returns,
            "truncated": rejects(lambda: unpack_request(payload[:-1]))}


def traffic():
    result = forward(topology(), sample(), Policy(2, 250))
    assert [(link.origin, link.destination, link.jobs, link.activation_bytes, link.remote)
            for link in result.traffic] == [(0, 0, 1, 16, False), (0, 1, 1, 16, True)]
    assert not forward(topology(), sample(), Policy(2, 0)).traffic
    return {"links": [asdict(link) for link in result.traffic], "zero_capacity_links": 0}


def worker():
    session = Session(topology(), sample(), Policy(2, 250))
    vectors = [item.hidden for request in session.packets
               for item in execute(topology(), request).contributions]
    assert vectors == [(4, 1), (12, -4)]
    wrong_rank = replace(session.packets[0], destination=1)
    return {"expert_vectors": vectors, "rejected": rejects(lambda: execute(topology(), wrong_rank))}


def receipts():
    session = Session(topology(), sample(), Policy(2))
    replies = tuple(execute(topology(), request) for request in reversed(session.packets))
    incomplete = rejects(session.finish, IncompleteBatch)
    assert session.state is ReplyState.WAITING and len(replies[0].contributions) == 2
    malformed = replace(replies[0], contributions=(replies[0].contributions[0],))
    invalid = rejects(lambda: session.accept(malformed))
    assert session.pending_ranks == (0, 1)
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(session.accept, replies))
    assert session.state is ReplyState.COMPLETE
    assert session.finish() == forward(topology(), sample(), Policy(2)).tokens
    duplicate = rejects(lambda: session.accept(replies[0]))
    return {"early": incomplete, "partial": invalid, "duplicate": duplicate,
            "ordered_tokens": [row.token for row in session.finish()]}


def fallback():
    result = forward(topology(), sample(), Policy(2, 250))
    first, last = result.tokens[0], result.tokens[-1]
    assert first.state is RouteState.NO_SEAT and first.hidden == (1, 2)
    assert last.state is RouteState.NO_ELIGIBLE_EXPERT and last.hidden == (4, -0.0)
    assert copysign(1, last.hidden[-1]) == -1
    empty = Session(topology(), Batch("empty", ()), Policy(2))
    assert empty.packets == empty.finish() == ()
    return {"fallbacks": [asdict(first), asdict(last)], "empty": empty.finish()}


def binding():
    session = Session(topology(), sample(), Policy(2))
    request = session.packets[0]
    changed = rejects(lambda: execute(topology("demo/2"), request))
    other_batch = Session(topology(), replace(sample(), name="other"), Policy(2))
    foreign = rejects(lambda: session.accept(execute(topology(), other_batch.packets[0])))
    job = replace(request.jobs[0], hidden=(150, -3))
    altered = replace(request, jobs=(job, *request.jobs[1:]))
    mismatch = rejects(lambda: session.accept(execute(topology(), altered)))
    assert session.pending_ranks == (0, 1)
    return {"topology": changed, "batch": foreign, "payload": mismatch}


def sweep():
    points = capacity_sweep(topology(), sample(), Policy(2), (0, 250, 1000))
    assert [point.admitted for point in points] == [0, 2, 5]
    assert [point.remote_activation_bytes for point in points] == [0, 16, 48]
    assert any(row.expert_set_changed and row.max_absolute > 0 for row in points[0].delta)
    assert all(not row.expert_set_changed and row.max_absolute == 0 for row in points[-1].delta)
    return {"points": [asdict(point) for point in points]}


def gradients():
    """Backward relay: per-token upstream grads -> input + expert parameter grads."""
    topo = topology()
    batch = sample()
    policy = Policy(2)
    ones = tuple((1.0, 1.0) for _ in batch.tokens)
    result = backward(topo, batch, policy, ones)
    rows = {row.token: row for row in result.tokens}
    amber = result.expert("amber")
    birch = result.expert("birch")
    # beta keeps only the amber seat with unit renormalized weight; amber maps
    # beta x=(1,2) through identity-expand/ReLU and diag(2,1)+(0,1)-project.
    assert rows["beta"].input_gradient == (2.0, 1.0)
    # The fully fallback token (only disabled cedar score) passes g through.
    assert rows["静默"].state is RouteState.NO_ELIGIBLE_EXPERT
    assert rows["静默"].input_gradient == (1.0, 1.0)
    # amber is selected by beta, alpha and gamma -> batch-total gradients.
    assert amber.selections == 3 and birch.selections == 2
    assert all(isclose(a, b, rel_tol=0, abs_tol=1e-12)
               for a, b in zip(amber.project_bias, (2.0, 2.0)))
    assert tuple(sorted(expert.expert for expert in result.experts)) == ("amber", "birch")

    # ReLU derivative at an exact zero pre-activation is the contracted zero.
    kink = Topology("kink/1", (0,), (
        Expert("zero", 0, Affine(((1, 0), (0, 1)), (0.0, 0.0)),
               Affine(((1, 0), (0, 1)), (0.0, 0.0))),))
    kink_batch = Batch("kink", (Token("t", 0, (0.0, 5.0), (("zero", 1.0),)),))
    kink_result = backward(kink, kink_batch, Policy(1), ((2.0, 3.0),))
    assert kink_result.token("t").input_gradient == (0.0, 3.0)
    assert kink_result.expert("zero").expand_bias == (0.0, 3.0)
    assert kink_result.expert("zero").expand_weights == ((0.0, 0.0), (0.0, 15.0))

    # Session collection: early read, reversed concurrent receipts, duplicates.
    session = BackwardSession(topo, batch, policy)
    receipts = tuple(session.make_receipt(token.name, (1.0, 1.0)) for token in batch.tokens)
    early = rejects(session.finish, IncompleteBatch)
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(session.accept, reversed(receipts)))
    assert session.state is ReplyState.COMPLETE
    assert session.finish().input_gradients() == result.input_gradients()
    duplicate = rejects(lambda: session.accept(receipts[0]))
    payload = pack_gradient(receipts[1])
    assert unpack_gradient(payload) == receipts[1] and pack_gradient(unpack_gradient(payload)) == payload
    truncated = rejects(lambda: unpack_gradient(payload[:-2]))

    # Coordinator keeps an old demo/1 batch and a new demo/2 batch apart even
    # though token and expert names are reused; interleaved receipts route by key.
    coordinator = GradientCoordinator()
    old_session = coordinator.register(topo, batch, policy, key="old")
    new_session = coordinator.register(topology("demo/2"), batch, policy, key="new")
    coordinator.accept(old_session.make_receipt("beta", (1.0, 1.0)))
    assert coordinator.pending("old") == ("alpha", "gamma", "静默")
    coordinator.submit_many("new", {token.name: (1.0, 1.0) for token in batch.tokens})
    assert coordinator.is_complete("new")
    new_delivered = coordinator.finish("new")
    assert new_delivered.input_gradients() == result.input_gradients()
    pending_old = rejects(lambda: coordinator.finish("old"), IncompleteBatch)
    for token in batch.tokens[1:]:
        coordinator.submit("old", token.name, (1.0, 1.0))
    old_delivered = coordinator.finish("old")
    assert old_delivered.input_gradients() == result.input_gradients()
    cross = rejects(lambda: coordinator.accept(GradientReceipt(
        "old", new_session.plan.signature, new_session.plan.topology_signature,
        "alpha", (1.0, 1.0))))
    unknown = rejects(lambda: coordinator.accept(GradientReceipt(
        "ghost", old_session.plan.signature, old_session.plan.topology_signature,
        "alpha", (1.0, 1.0))))
    return {
        "beta_input_grad": list(rows["beta"].input_gradient),
        "fallback_input_grad": list(rows["静默"].input_gradient),
        "amber_selections": amber.selections,
        "amber_project_bias": list(amber.project_bias),
        "birch_selections": birch.selections,
        "kink_expand_weights": [list(row) for row in kink_result.expert("zero").expand_weights],
        "early": early, "duplicate": duplicate, "truncated": truncated,
        "pending_old": pending_old, "cross_batch": cross, "unknown_batch": unknown,
        "coordinator_keys": coordinator.keys(),
    }


CHECKS = {check.__name__: check for check in
          (ranking, capacity, weights, packet, traffic, worker, receipts, fallback, binding,
           sweep, gradients)}


def main():
    parser = argparse.ArgumentParser(description="Exercise the Expert Relay workflows")
    parser.add_argument("workflows", nargs="*", metavar="WORKFLOW")
    args = parser.parse_args()
    selected = args.workflows or list(CHECKS)
    unknown = set(selected) - CHECKS.keys()
    if unknown:
        parser.error(f"unknown workflows: {', '.join(sorted(unknown))}")
    print(json.dumps({name: CHECKS[name]() for name in selected}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
