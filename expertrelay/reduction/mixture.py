from math import fsum
from typing import Mapping

from expertrelay.errors import ContractError
from expertrelay.model.vectors import Vector, scalar
from expertrelay.routing.choice import WorkKey


def mix(weights: tuple[tuple[WorkKey, float], ...],
        values: Mapping[WorkKey, Vector], width: int) -> Vector:
    try:
        return tuple(scalar(fsum(weight * values[key][column] for key, weight in weights))
                     for column in range(width))
    except OverflowError as error:
        raise ContractError("expert mixture exceeds the supported numerical range") from error
