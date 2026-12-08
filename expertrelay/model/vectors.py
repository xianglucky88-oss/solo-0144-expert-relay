from math import isfinite
from typing import Iterable, TypeAlias

from expertrelay.errors import ContractError

Vector: TypeAlias = tuple[float, ...]


def scalar(value: float) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ContractError("expected a finite real scalar")
    try:
        result = float(value)
    except OverflowError as error:
        raise ContractError("scalar exceeds float64 range") from error
    if not isfinite(result):
        raise ContractError("expected a finite real scalar")
    return result


def vector(values: Iterable[float], width: int | None = None) -> Vector:
    result = tuple(map(scalar, values))
    if not result or (width is not None and len(result) != width):
        raise ContractError("invalid vector width")
    return result
