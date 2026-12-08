from math import exp, fsum
from typing import Sequence


def normalize(logits: Sequence[float]) -> tuple[float, ...]:
    if not logits:
        return ()
    pivot = max(logits)
    scaled = tuple(exp(logit - pivot) for logit in logits)
    total = fsum(scaled)
    return tuple(value / total for value in scaled)
