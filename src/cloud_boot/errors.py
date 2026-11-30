# ----------------------------------------------------------------------------------------------------
# errors.py
# ----------------------------------------------------------------------------------------------------

"""Shared error contract for cloud-boot components.

This module holds only the base error, its phases, and the exit-code table, and imports nothing
else from the package. Each component defines its own `CloudBootError` subclasses next to the code
that raises them, so callers can handle every *expected failure* through one stable shape.
"""

# ----------------------------------------------------------------------------------------------------
from __future__ import annotations

from collections.abc import Mapping
from enum import IntEnum, StrEnum

# ----------------------------------------------------------------------------------------------------
__all__ = [
    "CloudBootError",
    "ErrorPhase",
    "ExitCode",
]


# ----------------------------------------------------------------------------------------------------
class ErrorPhase(StrEnum):
    """Where in a run a failure happened.

    `ErrorPhase` tells a reader where to look; it does not choose the exit code. The two are
    independent on purpose: a timeout can happen in any phase but always exits with
    `ExitCode.TIMEOUT`, and a `PROCESS` failure exits with `HOST_UNAVAILABLE` or `TIMEOUT`.

    Values appear in `report.json` and on stderr as `ERROR <phase>: ...`, so renaming one is a
    breaking change to the report schema.

    Attributes:
        VALIDATION: The scenario is invalid. The CLI reports it before any run exists.
        HOST: A required host capability is missing; `cloud-boot doctor` lists which.
        PROCESS: A host command could not start, or ran out of time.
        PREPARATION: The image, run key, seed media, or overlay could not be prepared.
        VM: QEMU failed, or the run ran out of time while the guest was booting.
        SSH: The guest could not be reached or controlled over SSH.
        ASSERTION: The run ran out of time while assertions were checked. A failed assertion
            is an outcome, not an error.
        ARTIFACT: Evidence or the report could not be written on the host.
        INTERRUPT: The user stopped the run.
        INTERNAL: A cloud-boot bug; the default for an unclassified error.
    """

    VALIDATION = "validation"
    HOST = "host"
    PROCESS = "process"
    PREPARATION = "preparation"
    VM = "vm"
    SSH = "ssh"
    ASSERTION = "assertion"
    ARTIFACT = "artifact"
    INTERRUPT = "interrupt"
    INTERNAL = "internal"


# ----------------------------------------------------------------------------------------------------
class ExitCode(IntEnum):
    """Process exit codes; the public contract scripts and CI rely on.

    Codes 3-7 follow the order of a run, so a larger code means the run got further. Codes 8 and
    9 can happen at any stage. Code 1 is left unused so that a Python crash outside cloud-boot's
    own handling stays distinguishable. Code 77 marks a skipped run, following the Automake and
    Meson test convention, so it never reads as success. Signal codes follow the shell
    convention of 128 plus the signal number.

    Attributes:
        SUCCESS: Every required assertion passed.
        VALIDATION: The command line or the scenario is invalid.
        HOST_UNAVAILABLE: A required host capability is missing (`cloud-boot doctor` lists
            which), or a host command cannot start.
        PREPARATION: The image, run key, seed media, or overlay could not be prepared.
        VM: QEMU failed to start.
        SSH: The guest could not be reached or controlled over SSH.
        ASSERTION: A required assertion failed or was blocked.
        TIMEOUT: The run's time limit, or a command's deadline, ran out.
        REPORT: Evidence or the report could not be written.
        INTERNAL: An unexpected cloud-boot bug.
        SKIPPED: The host lacks KVM and `--skip-unavailable-host` was given, so the run did not
            execute. Never a pass.
        SIGHUP: Stopped by SIGHUP. During a run, cleanup and the report still run first.
        SIGINT: Interrupted with Ctrl-C. Once a run has started, cleanup and the report still
            run first.
        SIGTERM: Stopped by SIGTERM. During a run, cleanup and the report still run first.
    """

    SUCCESS = 0
    VALIDATION = 2
    HOST_UNAVAILABLE = 3
    PREPARATION = 4
    VM = 5
    SSH = 6
    ASSERTION = 7
    TIMEOUT = 8
    REPORT = 9
    INTERNAL = 10
    SKIPPED = 77
    SIGHUP = 129
    SIGINT = 130
    SIGTERM = 143


# ----------------------------------------------------------------------------------------------------
class CloudBootError(Exception):
    """Base class for expected failures: anything cloud-boot anticipates and can report.

    Each component subclasses this next to the code that raises it and sets its own `code`,
    `phase`, and `exit_code`. Unexpected exceptions are not subclasses; the coordinator wraps
    them as an internal error instead. The defaults all mean "internal", so an unclassified error
    is reported as a cloud-boot bug.

    Args:
        message: Short user-facing text, printed as `ERROR <phase>: <message>`.
        code: Stable kebab-case identifier that scripts can match instead of parsing `message`.
        phase: Where the failure happened; must be an `ErrorPhase` value. An unknown value is a
            programming error and raises `ValueError`.
        remediation: Optional next step for the user, printed as `HINT <remediation>`.
        context: Structured diagnostics for `report.json`. It is copied on construction and
            typed as a read-only `Mapping`, so type-checked code cannot edit it. Keep it to
            metadata such as paths, URLs, and return codes, plus bounded tails of command output.
            Never put secrets here: it is written to disk unredacted.
        exit_code: Process exit code for this failure.
    """

    message: str
    code: str
    phase: str
    remediation: str | None
    context: Mapping[str, object]
    exit_code: int

    def __init__(
        self,
        message: str,
        *,
        code: str = "internal-error",
        phase: str | ErrorPhase = ErrorPhase.INTERNAL,
        remediation: str | None = None,
        context: Mapping[str, object] | None = None,
        exit_code: int | ExitCode = ExitCode.INTERNAL,
    ) -> None:
        try:
            normalized_phase = ErrorPhase(phase)
        except ValueError as e:
            raise ValueError(f"unknown error phase: {phase!r}") from e
        super().__init__(message)
        self.message = message
        self.code = code
        self.phase = normalized_phase.value
        self.remediation = remediation
        self.context = dict(context or {})
        self.exit_code = int(exit_code)
