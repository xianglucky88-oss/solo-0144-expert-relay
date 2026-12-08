from dataclasses import dataclass
from math import fsum

from expertrelay.errors import ContractError
from expertrelay.model.vectors import Vector, scalar, vector


@dataclass(frozen=True, slots=True)
class Affine:
    weights: tuple[Vector, ...]
    bias: Vector

    def __post_init__(self) -> None:
        weights = tuple(vector(row) for row in self.weights)
        if not weights or any(len(row) != len(weights[0]) for row in weights):
            raise ContractError("affine weights must be a nonempty rectangular matrix")
        object.__setattr__(self, "weights", weights)
        object.__setattr__(self, "bias", vector(self.bias, len(weights)))

    @property
    def input_width(self) -> int:
        return len(self.weights[0])

    @property
    def output_width(self) -> int:
        return len(self.weights)

    def apply(self, values: Vector) -> Vector:
        values = vector(values, self.input_width)
        try:
            return tuple(scalar(fsum((bias, *(x * w for x, w in zip(values, row)))))
                         for row, bias in zip(self.weights, self.bias))
        except (OverflowError, ValueError) as error:
            raise ContractError("affine result exceeds the supported numerical range") from error
