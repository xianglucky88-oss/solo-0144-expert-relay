"""Deep numerical and protocol checks for the backward relay.

Run from the source root with Python 3.11 (standard library only)::

    python3 -B -m examples.gradient_check

The script proves four things against the shipped scenario:

1. the analytic gradients match an independently written derivative component
   by component (tolerance 1e-12);
2. they match central finite differences well inside the contracted 1e-9
   absolute/relative band (the residual is finite-difference rounding);
3. the ReLU-at-zero convention and fallback passthrough hold by hand;
4. per-batch receipt collection and the multi-batch coordinator stay isolated
   under interleaved, out-of-order and duplicate delivery.
"""

import sys
from concurrent.futures import ThreadPoolExecutor
from math import exp, fsum, isclose

from examples.scenario import sample, topology
from expertrelay import (Affine, Batch, ContractError, Expert, IncompleteBatch,
                         Policy, Token, Topology, backward)
from expertrelay.backward import (BackwardSession, GradientCoordinator,
                                   GradientReceipt, pack_gradient,
                                   unpack_gradient)
from expertrelay.routing.planner import make_plan


def close(a, b, tol=1e-9):
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(close(x, y, tol) for x, y in zip(a, b))
    return isclose(a, b, rel_tol=tol, abs_tol=tol)


def independent_backward(topo, batch, policy, upstream):
    """A separate, straightforward derivative implementation (no package core)."""
    plan = make_plan(topo, batch, policy)
    dx = {token.name: list(g) for token, g in zip(batch.tokens, upstream)}
    grads = {e.name: dict(
        dW1=[[0.0] * e.expand.input_width for _ in e.expand.weights],
        db1=[0.0] * len(e.expand.bias),
        dW2=[[0.0] * len(e.project.weights[0]) for _ in e.project.weights],
        db2=[0.0] * len(e.project.bias), count=0) for e in topo.experts}
    for token, route, g in zip(batch.tokens, plan.routes, upstream):
        choices = route.admitted
        if not choices:
            continue
        logits = [c.logit for c in choices]
        pivot = max(logits)
        scaled = [exp(l - pivot) for l in logits]
        total = fsum(scaled)
        weights = [v / total for v in scaled]
        dx[token.name] = [0.0] * topo.width
        for choice, w in zip(choices, weights):
            expert = topo.expert(choice.expert)
            x = token.hidden
            z = [fsum([b, *(xi * wi for xi, wi in zip(x, row))])
                 for row, b in zip(expert.expand.weights, expert.expand.bias)]
            a = [max(0.0, v) for v in z]
            gy = [w * gc for gc in g]
            acc = grads[expert.name]
            acc["count"] += 1
            for j, gj in enumerate(gy):
                acc["db2"][j] += gj
                for h, ah in enumerate(a):
                    acc["dW2"][j][h] += gj * ah
            da = [fsum(expert.project.weights[j][h] * gy[j]
                       for j in range(len(gy))) for h in range(len(a))]
            dz = [da[h] * (1.0 if z[h] > 0.0 else 0.0) for h in range(len(z))]
            for h, zh in enumerate(dz):
                acc["db1"][h] += zh
                for i, xi in enumerate(x):
                    acc["dW1"][h][i] += zh * xi
            for i in range(len(x)):
                dx[token.name][i] += fsum(
                    expert.expand.weights[h][i] * dz[h] for h in range(len(z)))
    return dx, grads


def finite_difference_max_error(topo, batch, policy, upstream, eps=1e-5):
    from expertrelay.forward import forward as run_forward
    result = backward(topo, batch, policy, upstream)

    def loss(outputs):
        return fsum(gc * yc for g, y in zip(upstream, outputs) for gc, yc in zip(g, y))

    worst = 0.0
    for ti, token in enumerate(batch.tokens):
        for i in range(topo.width):
            def outputs_with(delta):
                tokens = []
                for j, item in enumerate(batch.tokens):
                    hidden = list(item.hidden)
                    if j == ti:
                        hidden[i] += delta
                    tokens.append(Token(item.name, item.rank, tuple(hidden), item.scores))
                return [row.hidden for row in run_forward(
                    topo, Batch(batch.name, tuple(tokens)), policy).tokens]
            fd = (loss(outputs_with(eps)) - loss(outputs_with(-eps))) / (2 * eps)
            worst = max(worst, abs(fd - result.token(token.name).input_gradient[i]))

    for eg in result.expert_gradients:
        expert = topo.expert(eg.expert)

        def loss_with(new_expert):
            experts = tuple(new_expert if e.name == eg.expert else e for e in topo.experts)
            return loss([row.hidden for row in run_forward(
                Topology(topo.revision + "/fd", topo.ranks, experts), batch, policy).tokens])

        for h in range(len(expert.expand.weights)):
            for i in range(len(expert.expand.weights[h])):
                def perturb(delta, layer=expert.expand, h=h, i=i, which="expand"):
                    rows = [list(row) for row in layer.weights]
                    rows[h][i] += delta
                    affine = Affine(tuple(map(tuple, rows)), layer.bias)
                    if which == "expand":
                        return Expert(expert.name, expert.rank, affine, expert.project,
                                      enabled=expert.enabled, capacity=expert.capacity)
                    return Expert(expert.name, expert.rank, expert.expand, affine,
                                 enabled=expert.enabled, capacity=expert.capacity)
                fd = (loss_with(perturb(eps)) - loss_with(perturb(-eps))) / (2 * eps)
                worst = max(worst, abs(fd - eg.expand_weights[h][i]))
        for h in range(len(expert.expand.bias)):
            def perturb_bias(delta, layer=expert.expand, h=h, which="expand"):
                bias = list(layer.bias)
                bias[h] += delta
                affine = Affine(layer.weights, tuple(bias))
                if which == "expand":
                    return Expert(expert.name, expert.rank, affine, expert.project,
                                  enabled=expert.enabled, capacity=expert.capacity)
                return Expert(expert.name, expert.rank, expert.expand, affine,
                              enabled=expert.enabled, capacity=expert.capacity)
            fd = (loss_with(perturb_bias(eps)) - loss_with(perturb_bias(-eps))) / (2 * eps)
            worst = max(worst, abs(fd - eg.expand_bias[h]))
        for j in range(len(expert.project.weights)):
            for h in range(len(expert.project.weights[j])):
                def perturb_p(delta, j=j, h=h):
                    rows = [list(row) for row in expert.project.weights]
                    rows[j][h] += delta
                    return Expert(expert.name, expert.rank, expert.expand,
                                  Affine(tuple(map(tuple, rows)), expert.project.bias),
                                  enabled=expert.enabled, capacity=expert.capacity)
                fd = (loss_with(perturb_p(eps)) - loss_with(perturb_p(-eps))) / (2 * eps)
                worst = max(worst, abs(fd - eg.project_weights[j][h]))
        for j in range(len(expert.project.bias)):
            def perturb_pb(delta, j=j):
                bias = list(expert.project.bias)
                bias[j] += delta
                return Expert(expert.name, expert.rank, expert.expand,
                              Affine(expert.project.weights, tuple(bias)),
                              enabled=expert.enabled, capacity=expert.capacity)
            fd = (loss_with(perturb_pb(eps)) - loss_with(perturb_pb(-eps))) / (2 * eps)
            worst = max(worst, abs(fd - eg.project_bias[j]))
    return worst


def main() -> int:
    failures = []

    def expect(label, condition, detail=""):
        print(f"{'PASS' if condition else 'FAIL'}  {label}" + (f"  {detail}" if detail and not condition else ""))
        if not condition:
            failures.append(label)

    topo, batch, policy = topology(), sample(), Policy(2)
    upstream = tuple(tuple(1.7 * (i + 1) + 0.3 * j for j in range(topo.width))
                     for i, _ in enumerate(batch.tokens))

    result = backward(topo, batch, policy, upstream)
    ref_dx, ref_grads = independent_backward(topo, batch, policy, upstream)
    expect("independent analytic reference: token input gradients",
           all(close(row.input_gradient, ref_dx[row.token], 1e-12)
               for row in result.token_gradients))
    expect("independent analytic reference: expert gradients",
           all(close(eg.expand_weights, ref_grads[eg.expert]["dW1"], 1e-12)
               and close(eg.expand_bias, ref_grads[eg.expert]["db1"], 1e-12)
               and close(eg.project_weights, ref_grads[eg.expert]["dW2"], 1e-12)
               and close(eg.project_bias, ref_grads[eg.expert]["db2"], 1e-12)
               and eg.selections == ref_grads[eg.expert]["count"]
               for eg in result.expert_gradients))

    fd_error = finite_difference_max_error(topo, batch, policy, upstream)
    print(f"INFO  central finite-difference max deviation = {fd_error:.3e}")
    expect("finite differences within 1e-9 contract", fd_error <= 1e-9, f"err={fd_error}")

    # Fixed-convention kink case.
    kink_expert = Expert("zero", 0, Affine(((1, 0), (0, 1)), (0.0, 0.0)),
                         Affine(((1, 0), (0, 1)), (0.0, 0.0)))
    kink = Topology("kink/1", (0,), (kink_expert,))
    kink_batch = Batch("kink", (Token("t", 0, (0.0, 5.0), (("zero", 1.0),)),))
    kink_result = backward(kink, kink_batch, Policy(1), ((2.0, 3.0),))
    ke = kink_result.expert("zero")
    expect("ReLU(0) derivative is zero",
           kink_result.token("t").input_gradient == (0.0, 3.0)
           and ke.expand_bias == (0.0, 3.0)
           and ke.expand_weights == ((0.0, 0.0), (0.0, 15.0))
           and ke.project_weights == ((0.0, 10.0), (0.0, 15.0)))

    # Receipt collection and multi-batch coordination.
    session = BackwardSession(topo, batch, policy)
    receipts = [session.make_receipt(t.name, upstream[i])
                for i, t in enumerate(batch.tokens)]
    try:
        session.finish()
        expect("early finish is incomplete", False)
    except IncompleteBatch:
        expect("early finish is incomplete", True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(session.accept, reversed(receipts)))
    expect("out-of-order concurrent receipts complete the session",
           session.state.value == "complete"
           and session.finish().input_gradients() == result.input_gradients())
    try:
        session.accept(receipts[0])
        expect("duplicate receipt rejected", False)
    except ContractError:
        expect("duplicate receipt rejected", True)
    expect("wire roundtrip preserves receipt",
           unpack_gradient(pack_gradient(receipts[2])) == receipts[2])

    coordinator = GradientCoordinator()
    old = coordinator.register(topo, batch, policy, key="old")
    new = coordinator.register(topology("demo/2"), batch, policy, key="new")
    coordinator.accept(old.make_receipt(batch.tokens[0].name, upstream[0]))
    coordinator.submit_many("new", {t.name: upstream[i]
                                    for i, t in enumerate(batch.tokens)})
    expect("complete new batch deliverable while old pending",
           coordinator.is_complete("new") and not coordinator.is_complete("old")
           and coordinator.finish("new").input_gradients() == result.input_gradients())
    try:
        coordinator.accept(GradientReceipt(
            "old", new.plan.signature, new.plan.topology_signature,
            batch.tokens[1].name, upstream[1]))
        expect("cross-version receipt cannot enter old batch", False)
    except ContractError:
        expect("cross-version receipt cannot enter old batch", True)
    for i, token in enumerate(batch.tokens):
        if i != 0:
            coordinator.submit("old", token.name, upstream[i])
    expect("old batch delivers independently after interleaving",
           coordinator.finish("old").input_gradients() == result.input_gradients())

    print()
    if failures:
        print(f"gradient_check FAILED: {failures}")
        return 1
    print("gradient_check: all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
