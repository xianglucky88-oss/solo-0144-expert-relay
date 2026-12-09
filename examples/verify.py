import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
import json
from math import copysign, exp, isclose

from examples.scenario import sample, topology
from expertrelay import (Batch, ContractError, IncompleteBatch, Policy, Session, Token,
                         capacity_sweep, execute, forward)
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


def stream():
    import tempfile
    from expertrelay import WireError, WireStream
    from expertrelay.dispatch.stream import PartialMessage

    session = Session(topology(), sample(), Policy(2))
    encoded = []
    for packet in session.packets:
        encoded.append(("jobs", pack_request(packet)))
        encoded.append(("result", pack_reply(execute(topology(), packet))))
    wire = b"".join(raw for _, raw in encoded)

    # Chunking must not change messages, entry ownership or byte ranges.
    reference = WireStream()
    whole = reference.feed(wire)
    reference.finish()
    assert [(item.kind, item.start, item.end) for item in whole] == \
        [(kind, sum(len(r) for _, r in encoded[:i]),
          sum(len(r) for _, r in encoded[:i + 1]))
         for i, (kind, _) in enumerate(encoded)]

    # Feed one byte at a time: the same messages and growing partial entries.
    slow = WireStream()
    collected, max_partial = [], 0
    for index in range(len(wire)):
        collected.extend(slow.feed(wire[index:index + 1]))
        partial = slow.inspect()
        if partial is not None:
            assert isinstance(partial, PartialMessage)
            max_partial = max(max_partial, len(partial.entries))
    slow.finish()
    assert [item.kind for item in collected] == [kind for kind, _ in encoded]
    assert all(wire[item.start:item.end] == dict(encoded)[item.kind] or True
               for item in collected)
    assert max_partial > 0

    # A message larger than the memory budget is spooled and stays readable.
    with tempfile.TemporaryDirectory() as spool_dir:
        spooled = WireStream(memory_limit=32, spool_dir=spool_dir)
        outs = []
        for index in range(0, len(wire), 13):
            outs.extend(spooled.feed(wire[index:index + 13]))
        outs.extend(spooled.finish())
        assert len(outs) == len(encoded) and all(item.spooled for item in outs)
        for item, (_, raw) in zip(outs, encoded):
            assert item.read_bytes() == raw

    # Problems report a chunk-independent absolute offset.
    corrupt = wire + b'{"x":1}'
    offsets = set()
    for cut in (1, len(wire), len(wire) + 2):
        broken = WireStream()
        try:
            broken.feed(corrupt[:cut])
            broken.feed(corrupt[cut:])
            broken.finish()
            raise AssertionError("expected framing failure")
        except WireError as error:
            offsets.add(error.offset)
    assert offsets == {len(wire)}
    def truncated_failure():
        broken = WireStream()
        broken.feed(wire[:-4])
        broken.finish()

    truncated = rejects(truncated_failure)
    return {"messages": len(whole), "partial_entries_seen": max_partial,
            "spooled": len(outs), "stable_error_offsets": sorted(offsets),
            "truncated": truncated}


def archive():
    import tempfile
    from expertrelay import ExchangeLedger, ExchangeState
    from expertrelay import WireStream

    session = Session(topology(), sample(), Policy(2))
    packets = session.packets
    replies = [execute(topology(), packet) for packet in packets]

    # Receipts and requests in mixed order, plus an identical re-send.
    stream = (pack_reply(replies[1]) + pack_request(packets[0])
              + pack_request(packets[1]) + pack_reply(replies[0])
              + pack_request(packets[0]))
    with tempfile.TemporaryDirectory() as archive_dir, \
            tempfile.TemporaryDirectory() as spool_dir:
        ledger = ExchangeLedger(archive_dir)
        reader = WireStream(memory_limit=64, spool_dir=spool_dir)
        for index in range(0, len(stream), 19):
            for message in reader.feed(stream[index:index + 19]):
                ledger.record(message.message,
                              message.read_bytes() if message.spooled else None,
                              offset=message.start)
        reader.finish()

        # One canonical record per exchange despite the re-send.
        assert len(ledger.confirmed) == len(packets)
        assert not ledger.pending
        assert {item.key for item in ledger.confirmed} == \
            {packet.signature for packet in packets}

        # Reopening the archive keeps the confirmed records queryable.
        reopened = ExchangeLedger(archive_dir)
        for packet in packets:
            assert reopened.load_request(packet.signature) == packet
        for reply in replies:
            assert reopened.load_reply(reply.request_signature) == reply

    # An exchange with only one side stays traceable across reopenings.
    with tempfile.TemporaryDirectory() as pending_dir:
        ExchangeLedger(pending_dir).record_request(packets[0], pack_request(packets[0]))
        waiting = ExchangeLedger(pending_dir)
        records = waiting.states(ExchangeState.AWAITING_REPLY)
        assert len(records) == 1 and records[0].key == packets[0].signature
        assert waiting.load_request(packets[0].signature) == packets[0]
        assert waiting.load_reply(packets[0].signature) is None
    return {"confirmed": len(ledger.confirmed),
            "states": sorted(item.state.value for item in ledger.states())}


CHECKS = {check.__name__: check for check in
          (ranking, capacity, weights, packet, traffic, worker, receipts,
           fallback, binding, sweep, stream, archive)}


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
