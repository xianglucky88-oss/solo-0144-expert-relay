from dataclasses import dataclass
from enum import Enum

from expertrelay.routing.choice import Choice


class Admission(str, Enum):
    ADMITTED = "admitted"
    AT_CAPACITY = "at_capacity"


@dataclass(frozen=True, slots=True)
class Decision:
    choice: Choice
    admission: Admission

    @property
    def admitted(self) -> bool:
        return self.admission is Admission.ADMITTED
