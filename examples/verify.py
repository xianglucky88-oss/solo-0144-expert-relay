import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
import json
from math import copysign, exp, isclose

from examples.scenario import sample, sharded_deployment, topology
from expertrelay import (Batch, ContractError, IncompleteBatch, Policy, Session,
                         ShardSession, Token, capacity_sweep, execute, forward,
                         full_deployment, shard_exchange, sharded_forward)
from expertrelay.dispatch.wire import pack_reply, pack_request, unpack_reply, unpack_request
from expertrelay.reduction.collection import ReplyState
from expertrelay.routing.plan import RouteState
from expertrelay.shard import (Deployment, ExpertShards, ShardState, Slice, WeightShard,
                               build_directory, shard_execute)
from expertrelay.shard.wire import (pack_shard_reply, pack_shard_request,
                                    unpack_shard_reply, unpack_shard_request)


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


def shard_output():
    """Sharded and full-weight deployments return the identical batch output."""
    reference = forward(topology(), sample(), Policy(2)).tokens
    whole = sharded_forward(topology(), sample(), Policy(2), full_deployment(topology())).tokens
    split = sharded_forward(topology(), sample(), Policy(2), sharded_deployment()).tokens
    assert whole == reference and split == reference
    # Routing semantics are untouched: same frozen plan, ranking, mixture weights and fallback.
    session = ShardSession(topology(), sample(), Policy(2, 250), sharded_deployment())
    for request in session.expand_packets:
        session.accept(shard_exchange(session.nodes, request))
    for request in session.project_packets:
        session.accept(shard_exchange(session.nodes, request))
    limited = session.finish()
    assert limited == forward(topology(), sample(), Policy(2, 250)).tokens
    return {"full_shard": [row.hidden for row in whole],
            "partitioned": [row.hidden for row in split],
            "limited_states": [row.state.value for row in limited]}


def shard_manifest():
    """Incomplete, overlapping or version-mixed manifests are unavailable before inference."""
    good = sharded_deployment()
    build_directory(topology(), good)

    def session_with(entries, revision="demo/1"):
        return ShardSession(topology(), sample(), Policy(2), Deployment(revision, tuple(entries)))

    gap = (WeightShard(2, Slice(1, 2), "demo/1"),)
    overlap = (WeightShard(0, Slice(0, 2), "demo/1"),
               WeightShard(2, Slice(1, 2), "demo/1"))
    wrong_version = (WeightShard(0, Slice(0, 1), "demo/2"),
                     WeightShard(2, Slice(1, 2), "demo/1"))
    unknown_rank = (WeightShard(9, Slice(0, 1), "demo/1"),
                    WeightShard(2, Slice(1, 2), "demo/1"))
    base_project = good.experts[0].project
    failures = {
        "gap": rejects(lambda: session_with(
            [ExpertShards("amber", gap, base_project), good.experts[1]])),
        "overlap": rejects(lambda: session_with(
            [ExpertShards("amber", overlap, base_project), good.experts[1]])),
        "mixed_version": rejects(lambda: session_with(
            [ExpertShards("amber", wrong_version, base_project), good.experts[1]])),
        "unknown_rank": rejects(lambda: session_with(
            [ExpertShards("amber", unknown_rank, base_project), good.experts[1]])),
        "top_level_version": rejects(lambda: session_with(good.experts, "demo/2")),
        "missing_expert": rejects(lambda: session_with([good.experts[0]])),
    }
    return {"accepted_ranks": sorted(good.ranks), "rejections": failures}


def shard_receipts():
    """Out-of-order shard receipts; stale, partial and duplicate ones never finish early."""
    session = ShardSession(topology(), sample(), Policy(2), sharded_deployment())
    early = rejects(session.finish, IncompleteBatch)
    expand_replies = [shard_exchange(session.nodes, request)
                      for request in reversed(session.expand_packets)]
    for reply in expand_replies:
        session.accept(reply)
    assert session.state is ShardState.PROJECT_WAITING
    stale = rejects(lambda: session.accept(expand_replies[0]))
    project_replies = [shard_exchange(session.nodes, request)
                       for request in session.project_packets]
    pending_before = session.pending_ranks
    partial = replace(project_replies[1], contributions=project_replies[1].contributions[:1])
    invalid = rejects(lambda: session.accept(partial))
    assert session.pending_ranks == pending_before
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(session.accept, project_replies))
    assert session.state is ShardState.COMPLETE
    duplicate = rejects(lambda: session.accept(project_replies[0]))
    assert session.finish() == forward(topology(), sample(), Policy(2)).tokens
    other = ShardSession(topology(), replace(sample(), name="other-batch"),
                         Policy(2), sharded_deployment())
    waiting = ShardSession(topology(), sample(), Policy(2), sharded_deployment())
    foreign = rejects(lambda: waiting.accept(
        shard_exchange(other.nodes, other.expand_packets[0])))
    assert waiting.pending_ranks == tuple(sorted(
        request.destination for request in waiting.expand_packets))
    return {"early": early, "stale": stale, "partial": invalid,
            "duplicate": duplicate, "foreign": foreign}


def shard_traffic():
    """The caller sees the actual numeric payload bytes per stage and node pair."""
    result = sharded_forward(topology(), sample(), Policy(2), sharded_deployment())
    links = [(link.stage, link.direction, link.origin, link.destination,
              link.jobs, link.payload_bytes) for link in result.traffic]
    assert all(payload % 8 == 0 for *_, payload in links)
    # Full-span deployment: every expand request ships two input floats (16 bytes).
    whole = sharded_forward(topology(), sample(), Policy(2), full_deployment(topology()))
    expand_requests = [link for link in whole.traffic
                       if link.stage == "expand" and link.direction == "request"]
    expand_jobs = sum(link.jobs for link in expand_requests)
    expand_bytes = sum(link.payload_bytes for link in expand_requests)
    assert expand_jobs == 5 and expand_bytes == 5 * 2 * 8
    assert sharded_forward(topology(), sample(), Policy(2, 0),
                           sharded_deployment()).traffic == ()
    return {"links": links, "full_expand_request_bytes": expand_bytes}


def shard_worker():
    """A node executes only the coordinate slices it holds and rejects foreign shards."""
    deployment = sharded_deployment()
    directory = build_directory(topology(), deployment)
    session = ShardSession(topology(), sample(), Policy(2), deployment)
    request = session.expand_packets[0]
    reply = shard_execute(directory, request)
    assert reply.request_signature == request.signature
    raw = pack_shard_request(request)
    assert unpack_shard_request(raw) == request and pack_shard_request(
        unpack_shard_request(raw)) == raw
    encoded = pack_shard_reply(reply)
    assert unpack_shard_reply(encoded) == reply
    foreign = next(item for item in session.expand_packets
                   if item.destination != request.destination)
    misdirected = replace(foreign, destination=request.destination)
    rejected = rejects(lambda: shard_execute(directory, misdirected))
    tampered_job = replace(request.jobs[0], revision="demo/2")
    tampered = replace(request, jobs=(tampered_job, *request.jobs[1:]))
    wrong_version = rejects(lambda: shard_execute(directory, tampered))
    return {"rank": request.destination,
            "contributions": len(reply.contributions),
            "misdirected": rejected, "wrong_version": wrong_version,
            "request_bytes": len(raw), "reply_bytes": len(encoded)}


CHECKS = {check.__name__: check for check in
          (ranking, capacity, weights, packet, traffic, worker, receipts, fallback,
           binding, sweep, shard_output, shard_manifest, shard_receipts,
           shard_traffic, shard_worker)}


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
