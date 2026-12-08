from collections import defaultdict

from expertrelay.routing.choice import Choice
from expertrelay.routing.decision import Admission, Decision


def allocate(rows: tuple[tuple[Choice, ...], ...], limits: dict[str, int]) -> tuple[tuple[Decision, ...], ...]:
    by_expert: dict[str, list[Choice]] = defaultdict(list)
    for row in rows:
        for choice in row:
            by_expert[choice.expert].append(choice)
    winners = {choice.key for expert, candidates in by_expert.items()
               for choice in sorted(candidates, key=lambda item: item.admission_order)[:limits[expert]]}
    return tuple(tuple(Decision(choice, Admission.ADMITTED if choice.key in winners
                                else Admission.AT_CAPACITY) for choice in row)
                 for row in rows)
