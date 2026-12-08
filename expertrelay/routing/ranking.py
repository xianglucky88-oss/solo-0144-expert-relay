from expertrelay.model.token import Token
from expertrelay.model.topology import Topology
from expertrelay.routing.choice import Choice
from expertrelay.routing.eligibility import eligible_scores
from expertrelay.routing.policy import Policy
from expertrelay.routing.softmax import normalize


def choose(token: Token, topology: Topology, policy: Policy) -> tuple[Choice, ...]:
    scores = sorted(eligible_scores(token, topology), key=lambda item: (-item[1], item[0]))
    probabilities = normalize([logit for _, logit in scores])
    return tuple(Choice(token.name, name, slot, logit, probabilities[slot])
                 for slot, (name, logit) in enumerate(scores[:policy.top_k]))
