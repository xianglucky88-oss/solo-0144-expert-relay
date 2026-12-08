from dataclasses import dataclass

from expertrelay.errors import ContractError
from expertrelay.reduction.output import TokenResult


@dataclass(frozen=True, slots=True)
class OutputDelta:
    token: str
    max_absolute: float
    expert_set_changed: bool


def compare_outputs(reference: tuple[TokenResult, ...], current: tuple[TokenResult, ...]) -> tuple[OutputDelta, ...]:
    indexed = {token.token: token for token in current}
    if (len(indexed) != len(reference) or len(indexed) != len(current)
            or {token.token for token in reference} != set(indexed)):
        raise ContractError("comparisons require the same unique token identities")
    deltas = []
    for expected in reference:
        actual = indexed[expected.token]
        if len(expected.hidden) != len(actual.hidden):
            raise ContractError("comparisons require equal hidden widths")
        difference = max(abs(a - b) for a, b in zip(expected.hidden, actual.hidden))
        changed = {name for name, _ in expected.weights} != {name for name, _ in actual.weights}
        deltas.append(OutputDelta(expected.token, difference, changed))
    return tuple(deltas)
