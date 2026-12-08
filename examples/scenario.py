from expertrelay import Affine, Batch, Expert, Token, Topology


def topology(revision: str = "demo/1") -> Topology:
    identity = Affine(((1, 0), (0, 1)), (0, 0))
    return Topology(revision, (0, 1, 2), (
        Expert("amber", 0, identity, Affine(((2, 0), (0, 1)), (0, 1))),
        Expert("birch", 1, Affine(((0, 1),), (1,)), Affine(((3,), (-1,)), (0, 0)), capacity=2),
        Expert("cedar", 1, identity, identity, enabled=False),
    ))


def sample() -> Batch:
    return Batch("example-a", (
        Token("beta", 1, (1, 2), (("amber", 2), ("birch", 0))),
        Token("alpha", 0, (2, -2), (("amber", 2), ("birch", 0))),
        Token("gamma", 0, (-1, 3), (("amber", 0), ("birch", 2), ("cedar", 30))),
        Token("静默", 2, (4, -0.0), (("cedar", 41),)),
    ))
