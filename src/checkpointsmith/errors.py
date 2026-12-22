"""The failures a command reports, each with the exit code of ADR-0005."""


class Failure(Exception):
    """A check failed or a build refused: retrying with the same inputs cannot help."""

    exit_code = 1


class MalformedInput(Failure):
    """A downloaded or recipe-named input breaks a rule of ADR-0003 or ADR-0005."""


class UsageError(Failure):
    """The command line is wrong: an argument, or a path it names, is missing or of the wrong kind."""

    exit_code = 2


class EnvironmentFailure(Failure):
    """The network, the disk or a permission failed: a retry may succeed."""

    exit_code = 3
