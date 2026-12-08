from dataclasses import dataclass

from expertrelay.errors import ContractError


@dataclass(frozen=True, slots=True)
class Policy:
    top_k: int
    capacity_permille: int = 1000
    minimum_capacity: int = 0

    def __post_init__(self) -> None:
        if type(self.top_k) is not int or self.top_k <= 0:
            raise ContractError("top_k must be a positive integer")
        for name in ("capacity_permille", "minimum_capacity"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ContractError(f"{name} must be a nonnegative integer")
