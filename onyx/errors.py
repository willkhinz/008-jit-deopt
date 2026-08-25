"""Runtime error signalling for the Onyx VM."""


class LangThrow(Exception):
    """An in-language exception. `.value` is the thrown Onyx value,
    `.tb` the traceback: list of (func_name, line, pc)."""

    def __init__(self, value):
        super().__init__(fmt_short(value))
        self.value = value
        self.tb = []

    def add(self, func_name, line, pc):
        self.tb.append((func_name, line, pc))


class LimitExceeded(Exception):
    pass


class ExcWrap:
    """Hidden marker pushed on a finally handler's stack when an exception is
    delivered to it. Never exposed to user code."""
    __slots__ = ("value",)

    def __init__(self, value):
        self.value = value


class RetWrap:
    """Hidden marker pushed on a finally handler's stack when a `return`
    crosses it."""
    __slots__ = ("value",)

    def __init__(self, value):
        self.value = value


def fmt_short(v):
    from .values import fmt
    return fmt(v)
