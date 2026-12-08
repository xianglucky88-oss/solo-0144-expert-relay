class ContractError(ValueError):
    """The model, routing inputs or dispatch protocol violate their contract."""


class IncompleteBatch(ContractError):
    """The coordinator has not received all expected rank replies."""
