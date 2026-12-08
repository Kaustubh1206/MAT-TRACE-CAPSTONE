"""Shared validation errors for authored datasets."""


def require(condition, source, explanation):
    if not condition:
        raise ValueError(f"{source}: {explanation}")
