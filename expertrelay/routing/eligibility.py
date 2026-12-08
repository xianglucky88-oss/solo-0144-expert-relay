from expertrelay.model.scores import ScoreRow
from expertrelay.model.token import Token
from expertrelay.model.topology import Topology


def eligible_scores(token: Token, topology: Topology) -> ScoreRow:
    return tuple((name, logit) for name, logit in token.scores if topology.expert(name).enabled)
