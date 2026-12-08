from dataclasses import dataclass

from expertrelay.errors import ContractError
from expertrelay.model.identity import identifier, rank_number
from expertrelay.model.vectors import Vector, vector
from expertrelay.routing.choice import WorkKey


@dataclass(frozen=True, slots=True)
class Contribution:
    token: str
    position: int
    expert: str
    hidden: Vector

    def __post_init__(self) -> None:
        identifier(self.token)
        rank_number(self.position)
        identifier(self.expert)
        object.__setattr__(self, "hidden", vector(self.hidden))

    @property
    def key(self) -> WorkKey:
        return self.token, self.position


@dataclass(frozen=True, slots=True)
class Reply:
    plan: str
    topology: str
    rank: int
    request_signature: str
    contributions: tuple[Contribution, ...]

    def __post_init__(self) -> None:
        identifier(self.plan)
        identifier(self.topology)
        rank_number(self.rank)
        identifier(self.request_signature)
        contributions = tuple(self.contributions)
        if not contributions or any(not isinstance(item, Contribution) for item in contributions):
            raise ContractError("rank reply requires at least one contribution")
        if len({item.key for item in contributions}) != len(contributions):
            raise ContractError("duplicate job in rank reply")
        object.__setattr__(self, "contributions", contributions)
