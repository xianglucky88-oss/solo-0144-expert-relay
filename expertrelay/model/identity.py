from expertrelay.errors import ContractError


def identifier(value: str) -> str:
    if not isinstance(value, str) or not value or not value.strip():
        raise ContractError("identifiers must be nonempty strings")
    return value


def rank_number(value: int) -> int:
    if type(value) is not int or value < 0:
        raise ContractError("rank must be a nonnegative integer")
    return value
