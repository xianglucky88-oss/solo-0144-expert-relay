from dataclasses import dataclass

from expertrelay.model.identity import identifier, rank_number
from expertrelay.model.vectors import Vector, vector
from expertrelay.routing.choice import WorkKey


@dataclass(frozen=True, slots=True)
class Job:
    token: str
    position: int
    expert: str
    origin: int
    hidden: Vector

    def __post_init__(self) -> None:
        identifier(self.token)
        rank_number(self.position)
        identifier(self.expert)
        rank_number(self.origin)
        object.__setattr__(self, "hidden", vector(self.hidden))

    @property
    def key(self) -> WorkKey:
        return self.token, self.position
