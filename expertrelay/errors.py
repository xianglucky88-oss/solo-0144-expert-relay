class ContractError(ValueError):
    """The model, routing inputs or dispatch protocol violate their contract."""


class IncompleteBatch(ContractError):
    """The coordinator has not received all expected rank replies."""


class WireError(ContractError):
    """A continuous byte stream cannot be framed or decoded as wire messages.

    ``offset`` is the absolute position of the offending byte in the original
    stream, so it is stable no matter how the caller split the chunks.
    """

    def __init__(self, message: str, offset: int) -> None:
        self.offset = offset
        super().__init__(f"{message} at byte {offset}")
