from typing import Iterable

from expertrelay.errors import ContractError
from expertrelay.model.identity import identifier
from expertrelay.model.vectors import scalar


ScoreRow = tuple[tuple[str, float], ...]


def score_row(scores: Iterable[tuple[str, float]]) -> ScoreRow:
    result = tuple(sorted((identifier(name), scalar(logit)) for name, logit in scores))
    if len({name for name, _ in result}) != len(result):
        raise ContractError("duplicate expert score")
    return result
