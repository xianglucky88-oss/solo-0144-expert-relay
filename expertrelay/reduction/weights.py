from expertrelay.routing.choice import Choice, WorkKey
from expertrelay.routing.softmax import normalize


def admitted_weights(choices: tuple[Choice, ...]) -> tuple[tuple[WorkKey, float], ...]:
    values = normalize([choice.logit for choice in choices])
    return tuple((choice.key, value) for choice, value in zip(choices, values))
