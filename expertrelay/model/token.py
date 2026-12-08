from dataclasses import dataclass

from expertrelay.model.identity import identifier, rank_number
from expertrelay.model.scores import ScoreRow, score_row
from expertrelay.model.vectors import Vector, vector


@dataclass(frozen=True, slots=True)
class Token:
    name: str
    rank: int
    hidden: Vector
    scores: ScoreRow

    def __post_init__(self) -> None:
        identifier(self.name)
        rank_number(self.rank)
        object.__setattr__(self, "hidden", vector(self.hidden))
        object.__setattr__(self, "scores", score_row(self.scores))
