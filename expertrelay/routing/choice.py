from dataclasses import dataclass
from typing import TypeAlias

WorkKey: TypeAlias = tuple[str, int]


@dataclass(frozen=True, slots=True)
class Choice:
    token: str
    expert: str
    position: int
    logit: float
    confidence: float

    @property
    def key(self) -> WorkKey:
        return self.token, self.position

    @property
    def admission_order(self) -> tuple[float, str, int]:
        return -self.confidence, self.token, self.position
