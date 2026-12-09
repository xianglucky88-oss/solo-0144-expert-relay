from dataclasses import dataclass

from expertrelay.errors import ContractError


@dataclass(frozen=True, slots=True)
class Slice:
    """A half-open coordinate range [start, end) inside one layer dimension."""

    start: int
    end: int

    def __post_init__(self) -> None:
        if type(self.start) is not int or type(self.end) is not int:
            raise ContractError("slice bounds must be integers")
        if self.start < 0 or self.end <= self.start:
            raise ContractError("slice must be a nonempty range inside the layer")

    @property
    def length(self) -> int:
        return self.end - self.start

    @property
    def coordinates(self) -> range:
        return range(self.start, self.end)

    def covers(self, width: int) -> None:
        if self.end > width:
            raise ContractError(f"slice {self.start}:{self.end} exceeds layer width {width}")


def is_partition(slices: tuple[Slice, ...], width: int) -> bool:
    """True when slices tile [0, width) exactly once, in coordinate order."""
    cursor = 0
    for piece in sorted(slices, key=lambda item: item.start):
        if piece.start != cursor:
            return False
        piece.covers(width)
        cursor = piece.end
    return cursor == width


def ensure_partition(slices: tuple[Slice, ...], width: int, label: str) -> None:
    if not is_partition(slices, width):
        raise ContractError(
            f"{label} shards must cover coordinates 0:{width} once without gaps or overlaps")
