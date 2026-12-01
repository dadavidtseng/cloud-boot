# ----------------------------------------------------------------------------------------------------
# assertions.py
# ----------------------------------------------------------------------------------------------------

"""Evaluate guest assertions over the SSH transport.

Each assertion type has one evaluator in an `AssertionRegistry`. An evaluator runs one fixed
script in the guest through `GuestTransport.execute`, passing scenario values only as
positional parameters, and turns the output into an `Evaluation`. `run_assertions` wraps each
one into an `AssertionResult`: `passed`, `failed` when the guest did not match or the check
timed out, or `blocked` when the check could not run because the SSH transport was lost or the
run's time was already used up.
"""

# ----------------------------------------------------------------------------------------------------
from __future__ import annotations

import hashlib
import ipaddress
import json
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal, Protocol, cast

from pydantic import BaseModel, ConfigDict, JsonValue

from .models import (
    AssertionSpec,
    CloudInitStatusAssertion,
    CommandAssertion,
    DatasourceAssertion,
    DirectoryAssertion,
    DnsAssertion,
    FileAssertion,
    NetworkInterfaceAssertion,
    PackageInstalledAssertion,
    RouteAssertion,
    ServiceAssertion,
    StageAssertion,
    UserAssertion,
)
from .process import Clock, ProcessTimeoutError
from .ssh import GuestResult, SshTransportError

# ----------------------------------------------------------------------------------------------------
__all__ = [
    "MAX_FILE_CONTENT_BYTES",
    "AssertionRegistry",
    "AssertionResult",
    "AssertionStatus",
    "CommandReference",
    "Evaluation",
    "GuestTransport",
    "all_required_passed",
    "block_all",
    "default_registry",
    "run_assertions",
]

# ----------------------------------------------------------------------------------------------------
# Content is compared on the host. The limit stays well below the 1 MiB stdout capture so the
# header line plus content can never be truncated.
MAX_FILE_CONTENT_BYTES = 512 * 1024
_STDERR_REASON_BYTES = 512
# A command assertion's output is reported as this many final bytes.
_OUTPUT_TAIL_BYTES = 4096
# The command wrapper's last stderr line: this marker and the script's exit status.
_COMMAND_STATUS_MARKER = "cloud-boot-command-status"

# Scripts exit 3 when a required guest tool is missing, 4 when `sudo -n` is unavailable, and 5
# when the file could not be read. They never exit 255, which the SSH transport reserves.
_TOOL_MISSING = 3
_SUDO_UNAVAILABLE = 4
_READ_FAILED = 5
# Checks run as root, so file permissions never hide what is being checked. The guard reports a
# missing `sudo -n` once, clearly, instead of as each command's own error.
_SUDO_GUARD = "sudo -n true 2>/dev/null || exit 4\n"

CLOUD_INIT_STATUS_SCRIPT = (
    _SUDO_GUARD
    + "command -v cloud-init >/dev/null 2>&1 || exit 3\n"
    + "sudo -n cloud-init status --format=json\n"
)
# $1 path, $2 "content" to send the file body, $3 the content limit in bytes. The first line is
# "missing", "file <size>", "directory", or "other"; for a file within the limit, its bytes follow.
# `test` follows symlinks: a link reports its target, and a dangling link reads as missing.
FILE_SCRIPT = (
    _SUDO_GUARD
    + 'if ! sudo -n test -e "$1"; then printf "missing\\n"; exit 0; fi\n'
    + 'if sudo -n test -f "$1"; then\n'
    + f'  size=$(sudo -n stat -c %s -- "$1") || exit {_READ_FAILED}\n'
    + '  printf "file %s\\n" "$size"\n'
    + '  if [ "$2" = content ] && [ "$size" -le "$3" ]; then\n'
    + f'    sudo -n cat -- "$1" || exit {_READ_FAILED}\n'
    + "  fi\n"
    + 'elif sudo -n test -d "$1"; then printf "directory\\n"\n'
    + 'else printf "other\\n"\n'
    + "fi\n"
)
# `name` cannot hold glob characters (see `PackageInstalledAssertion`), so -W matches only that
# package. Each installed architecture prints one "status<TAB>version" line.
PACKAGE_SCRIPT = (
    _SUDO_GUARD
    + "command -v dpkg-query >/dev/null 2>&1 || exit 3\n"
    + "sudo -n dpkg-query -W -f='${db:Status-Status}\\t${Version}\\n' -- \"$1\"\n"
)
# dpkg-query's own status, not part of the scripts' protocol above: it exits 1 when no package
# matches, and any other failure means it could not answer.
_DPKG_NO_MATCH = 1

# The scripts below need no root: account, unit, network, and stage state is readable by any
# user. They print "missing" for an absent subject and exit 0, so only real failures are errors.
# "present" (or the data itself) follows when the subject exists.
STAGE_SCRIPT = (
    "f=/run/cloud-init/status.json\n"
    'if [ ! -e "$f" ]; then printf "missing\\n"; exit 0; fi\n'
    'printf "present\\n"\n'
    f'cat -- "$f" || exit {_READ_FAILED}\n'
)
# $1 user name. Prints the passwd entry, then the user's groups on one line.
USER_SCRIPT = (
    "command -v getent >/dev/null 2>&1 || exit 3\n"
    'entry=$(getent passwd -- "$1"); status=$?\n'
    'if [ "$status" -eq 2 ]; then printf "missing\\n"; exit 0; fi\n'
    f'[ "$status" -eq 0 ] || exit {_READ_FAILED}\n'
    'printf "%s\\n" "$entry"\n'
    f'id -nG -- "$1" || exit {_READ_FAILED}\n'
)
# $1 unit name. `systemctl show` prints one key=value line per property, and LoadState=not-found
# for a unit systemd does not know.
SERVICE_SCRIPT = (
    "command -v systemctl >/dev/null 2>&1 || exit 3\n"
    "systemctl show --property=LoadState,ActiveState,SubState,UnitFileState"
    f' -- "$1" || exit {_READ_FAILED}\n'
)
# $1 the scenario's script. It runs in its own shell with stdin from /dev/null, since stdin holds
# this wrapper. The wrapper always exits 0 and reports the script's status on stderr's last line,
# so a script may exit 255 without being mistaken for a lost SSH connection.
COMMAND_SCRIPT = (
    'sh -c "$1" cloud-boot-command </dev/null\n'
    f'printf "\\n{_COMMAND_STATUS_MARKER} %s\\n" "$?" >&2\n'
    "exit 0\n"
)
# $1 interface name, which cannot contain "/" (see `NetworkInterfaceAssertion`).
INTERFACE_SCRIPT = (
    "command -v ip >/dev/null 2>&1 || exit 3\n"
    'if [ ! -e "/sys/class/net/$1" ]; then printf "missing\\n"; exit 0; fi\n'
    'printf "present\\n"\n'
    f'ip -j addr show dev "$1" || exit {_READ_FAILED}\n'
)
# $1 host name. getent exits 2 when the name does not resolve, which prints nothing.
DNS_SCRIPT = (
    "command -v getent >/dev/null 2>&1 || exit 3\n"
    'getent ahosts -- "$1"; status=$?\n'
    f'[ "$status" -eq 0 ] || [ "$status" -eq 2 ] || exit {_READ_FAILED}\n'
)
# $1 "-4" or "-6".
ROUTE_SCRIPT = (
    "command -v ip >/dev/null 2>&1 || exit 3\n"
    f'ip -j "$1" route show table main || exit {_READ_FAILED}\n'
)

# Fields every assertion has; the rest of a model is its expectation.
_COMMON_FIELDS = frozenset({"id", "type", "required", "timeout_seconds"})

type AssertionStatus = Literal["passed", "failed", "blocked"]


# ----------------------------------------------------------------------------------------------------
class GuestTransport(Protocol):
    """The part of `SshTransport` that evaluators need.

    The coordinator passes a wrapper that caps each command's timeout at the time left in the run.
    """

    def execute(self, script: str, args: Sequence[str] = (), *, timeout: float = ...) -> GuestResult:
        """Run a fixed script in the guest with positional values."""
        ...


# ----------------------------------------------------------------------------------------------------
class CommandReference(BaseModel):
    """Which fixed guest script ran, and with which positional values, for reproduction.

    Attributes:
        script: The script's name, such as `file`, not its text.
        args: The positional values passed as `$1`, `$2`, ...
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    script: str
    args: tuple[str, ...]


# ----------------------------------------------------------------------------------------------------
class AssertionResult(BaseModel):
    """The uniform outcome of one assertion, as written to the run report.

    `failed` means the check did not confirm the expectation: the guest did not match, the check
    timed out, or the guest lacked a tool or `sudo -n` to observe it; `reason` says which.
    `blocked` means it could not run: the SSH transport was lost, or the run's time was used up
    before it started.

    Attributes:
        id: The assertion's ID from the scenario.
        type: The assertion type, such as `file`.
        boot: The boot plan it ran in.
        required: Whether a non-pass fails the boot.
        status: `passed`, `failed`, or `blocked`.
        expected: What the scenario asked for.
        observed: What the guest showed, or `None` when nothing was observed.
        reason: A one-line explanation of the status.
        duration_seconds: Time spent on this assertion.
        command: The script that ran, or `None` when none finished.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    type: str
    boot: str
    required: bool
    status: AssertionStatus
    expected: JsonValue
    observed: JsonValue
    reason: str
    duration_seconds: float
    command: CommandReference | None


# ----------------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class Evaluation:
    """What one evaluator observed in the guest.

    Attributes:
        passed: Whether the guest matched the expectation.
        observed: What the guest showed, for the report.
        reason: A one-line explanation.
        command: The script that ran.
    """

    passed: bool
    observed: JsonValue
    reason: str
    command: CommandReference


type Evaluator = Callable[[AssertionSpec, GuestTransport], Evaluation]


# ----------------------------------------------------------------------------------------------------
class AssertionRegistry:
    """Map each assertion type to exactly one evaluator."""

    def __init__(self) -> None:
        self._evaluators: dict[str, Evaluator] = {}

    def register(self, type_name: str, evaluator: Evaluator) -> None:
        """Add the evaluator for `type_name`.

        Raises:
            ValueError: If `type_name` already has an evaluator.
        """
        if type_name in self._evaluators:
            raise ValueError(f"an evaluator is already registered for {type_name!r}")
        self._evaluators[type_name] = evaluator

    def evaluate(self, assertion: AssertionSpec, transport: GuestTransport) -> Evaluation:
        """Run the evaluator registered for the assertion's type.

        Raises:
            LookupError: If no evaluator handles the assertion's type.
        """
        evaluator = self._evaluators.get(assertion.type)
        if evaluator is None:
            raise LookupError(f"no evaluator is registered for {assertion.type!r}")
        return evaluator(assertion, transport)


# ----------------------------------------------------------------------------------------------------
def default_registry() -> AssertionRegistry:
    """Return a registry with an evaluator for every assertion type."""
    registry = AssertionRegistry()
    registry.register("cloud-init-status", _evaluate_cloud_init_status)
    registry.register("file", _evaluate_file)
    registry.register("package-installed", _evaluate_package)
    registry.register("datasource", _evaluate_datasource)
    registry.register("stage", _evaluate_stage)
    registry.register("directory", _evaluate_directory)
    registry.register("user", _evaluate_user)
    registry.register("service", _evaluate_service)
    registry.register("command", _evaluate_command)
    registry.register("network-interface", _evaluate_network_interface)
    registry.register("dns", _evaluate_dns)
    registry.register("route", _evaluate_route)
    return registry


# ----------------------------------------------------------------------------------------------------
def run_assertions(
    assertions: Sequence[AssertionSpec],
    transport: GuestTransport,
    *,
    boot: str,
    registry: AssertionRegistry | None = None,
    clock: Clock = time.monotonic,
) -> list[AssertionResult]:
    """Evaluate assertions in declaration order.

    A per-assertion timeout fails only that assertion. Losing the SSH transport blocks the
    assertion in progress and every assertion after it; nothing is reported as passed without
    running.

    Args:
        assertions: The boot plan's assertions, in declaration order.
        transport: Runs fixed scripts in the guest.
        boot: The boot plan name recorded on every result.
        registry: Evaluators by type; defaults to the Milestone 0 evaluators.
        clock: Monotonic clock for durations.

    Returns:
        One result per assertion, in the same order.
    """
    active = registry if registry is not None else default_registry()
    results: list[AssertionResult] = []
    blocked_reason: str | None = None
    for assertion in assertions:
        if blocked_reason is not None:
            results.append(_blocked(assertion, boot, blocked_reason))
            continue
        started = clock()
        try:
            evaluation = active.evaluate(assertion, transport)
        except SshTransportError as e:
            detail = str(e.context.get("stderr") or "").strip()
            blocked_reason = f"SSH transport unavailable: {e.message}" + (
                f" ({detail})" if detail else ""
            )
            results.append(_blocked(assertion, boot, blocked_reason, clock() - started))
            continue
        except ProcessTimeoutError as e:
            if e.result is None:
                # No command ran: the coordinator refused it because the run deadline passed. Every
                # later check would be refused too, so block them all rather than report failures.
                blocked_reason = f"not run: {e.message}"
                results.append(_blocked(assertion, boot, blocked_reason, clock() - started))
                continue
            reason = (
                f"guest check exceeded its {assertion.timeout_seconds}-second timeout, or the time "
                "left in the run if that was shorter"
            )
            results.append(
                _result(
                    assertion,
                    boot,
                    status="failed",
                    observed=None,
                    reason=reason,
                    duration=clock() - started,
                    command=None,
                )
            )
            continue
        results.append(
            _result(
                assertion,
                boot,
                status="passed" if evaluation.passed else "failed",
                observed=evaluation.observed,
                reason=evaluation.reason,
                duration=clock() - started,
                command=evaluation.command,
            )
        )
    return results


# ----------------------------------------------------------------------------------------------------
def block_all(
    assertions: Sequence[AssertionSpec], *, boot: str, reason: str
) -> list[AssertionResult]:
    """Mark every assertion blocked, for example when SSH never became ready."""
    return [_blocked(assertion, boot, reason) for assertion in assertions]


# ----------------------------------------------------------------------------------------------------
def all_required_passed(results: Sequence[AssertionResult]) -> bool:
    """Return whether every required assertion passed; failed or blocked ones fail the boot.

    A boot with no required assertions passes.
    """
    return all(result.status == "passed" for result in results if result.required)


# ----------------------------------------------------------------------------------------------------
def _expected(assertion: AssertionSpec) -> JsonValue:
    """Return the scenario's expectation for `assertion` as report JSON."""
    if isinstance(assertion, CloudInitStatusAssertion):
        return {"extended_status": assertion.expected}
    if isinstance(assertion, FileAssertion):
        return {
            "path": assertion.path,
            "exists": assertion.exists,
            "content_contains": assertion.content_contains,
        }
    if isinstance(assertion, PackageInstalledAssertion):
        return {"name": assertion.name, "status": "installed"}
    # The other types state their expectation in their own fields.
    return cast(JsonValue, assertion.model_dump(mode="json", exclude=set(_COMMON_FIELDS)))


# ----------------------------------------------------------------------------------------------------
def _result(
    assertion: AssertionSpec,
    boot: str,
    *,
    status: AssertionStatus,
    observed: JsonValue,
    reason: str,
    duration: float,
    command: CommandReference | None,
) -> AssertionResult:
    """Build the `AssertionResult` for `assertion`, clamping a clock step back to zero duration."""
    return AssertionResult(
        id=assertion.id,
        type=assertion.type,
        boot=boot,
        required=assertion.required,
        status=status,
        expected=_expected(assertion),
        observed=observed,
        reason=reason,
        duration_seconds=max(0.0, duration),
        command=command,
    )


# ----------------------------------------------------------------------------------------------------
def _blocked(
    assertion: AssertionSpec, boot: str, reason: str, duration: float = 0.0
) -> AssertionResult:
    """Build a `blocked` result: nothing was observed and no command finished."""
    return _result(
        assertion,
        boot,
        status="blocked",
        observed=None,
        reason=reason,
        duration=duration,
        command=None,
    )


# ----------------------------------------------------------------------------------------------------
def _unobservable_reason(result: GuestResult, what: str) -> str | None:
    """Return why the script could not observe `what`, from its reserved exit statuses, or `None`."""
    if result.exit_status == _TOOL_MISSING:
        return f"a guest tool needed to check {what} is missing"
    if result.exit_status == _SUDO_UNAVAILABLE:
        return "sudo -n is not available for the SSH user"
    return None


# ----------------------------------------------------------------------------------------------------
def _stderr_text(result: GuestResult) -> str:
    """Return the end of the guest's stderr, trimmed for a one-line reason."""
    return result.stderr_tail(_STDERR_REASON_BYTES).strip()


# ----------------------------------------------------------------------------------------------------
def _evaluate_cloud_init_status(assertion: AssertionSpec, transport: GuestTransport) -> Evaluation:
    """Check cloud-init's extended status, which reports warnings that `status` alone hides.

    The observation keeps error counts only; the collected cloud-init logs hold the details.
    """
    if not isinstance(assertion, CloudInitStatusAssertion):
        raise TypeError("expected a cloud-init-status assertion")
    command = CommandReference(script="cloud-init-status", args=())
    result = transport.execute(CLOUD_INIT_STATUS_SCRIPT, (), timeout=assertion.timeout_seconds)
    problem = _unobservable_reason(result, "cloud-init status")
    if problem is not None:
        return Evaluation(False, {"exit_status": result.exit_status}, problem, command)
    # cloud-init exits non-zero for error and degraded states but still prints the JSON status.
    try:
        status = json.loads(result.stdout)
        if not isinstance(status, dict):
            raise ValueError("status is not a JSON object")
    except ValueError:
        reason = "could not parse cloud-init status output"
        detail = _stderr_text(result)
        return Evaluation(
            False,
            {"exit_status": result.exit_status},
            f"{reason}: {detail}" if detail else reason,
            command,
        )
    # Older cloud-init has no extended_status, and its plain status cannot show warnings, so a
    # guest that finished with warnings passes there. Noble's cloud-init reports both.
    extended = status.get("extended_status", status.get("status"))
    errors = status.get("errors")
    recoverable = status.get("recoverable_errors")
    observed: JsonValue = {
        "status": status.get("status"),
        "extended_status": extended,
        "datasource": status.get("datasource"),
        "errors": len(errors) if isinstance(errors, list) else None,
        "recoverable_errors": (
            sum(len(entries) for entries in recoverable.values() if isinstance(entries, list))
            if isinstance(recoverable, dict)
            else None
        ),
    }
    if extended == assertion.expected:
        return Evaluation(True, observed, f"cloud-init reached {assertion.expected}", command)
    return Evaluation(
        False,
        observed,
        f"cloud-init extended status is {extended!r}, expected {assertion.expected!r}",
        command,
    )


# ----------------------------------------------------------------------------------------------------
def _evaluate_file(assertion: AssertionSpec, transport: GuestTransport) -> Evaluation:
    """Check that a guest path is a regular file, optionally containing text, or is absent.

    Content is matched on the host as bytes, so the expected text is never parsed by the guest.
    A path that exists but is not a regular file fails either way.
    """
    if not isinstance(assertion, FileAssertion):
        raise TypeError("expected a file assertion")
    wants_content = assertion.content_contains is not None
    args = (assertion.path, "content" if wants_content else "", str(MAX_FILE_CONTENT_BYTES))
    command = CommandReference(script="file", args=args)
    result = transport.execute(FILE_SCRIPT, args, timeout=assertion.timeout_seconds)
    problem = _unobservable_reason(result, "the file")
    if problem is not None or result.exit_status != 0 or result.stdout_dropped_bytes:
        if problem is not None:
            reason = problem
        elif result.exit_status != 0:
            reason = f"file check failed: {_stderr_text(result) or result.exit_status}"
        else:
            # The file grew past the capture limit after `stat` sized it.
            reason = f"{assertion.path} grew past the output limit while it was read"
        return Evaluation(False, {"exit_status": result.exit_status}, reason, command)
    header, _, body = result.stdout.partition(b"\n")
    fields = header.decode("ascii", errors="replace").split()
    kind = fields[0] if fields else ""
    if kind == "missing":
        observed: JsonValue = {"exists": False, "type": None, "size": None, "contains": None}
        if assertion.exists:
            return Evaluation(False, observed, f"{assertion.path} does not exist", command)
        return Evaluation(True, observed, f"{assertion.path} does not exist", command)
    if kind != "file":
        observed = {"exists": True, "type": kind, "size": None, "contains": None}
        if not assertion.exists:
            return Evaluation(False, observed, f"{assertion.path} exists", command)
        return Evaluation(False, observed, f"{assertion.path} is a {kind}, not a file", command)
    size = int(fields[1]) if len(fields) > 1 and fields[1].isdigit() else None
    if not assertion.exists:
        observed = {"exists": True, "type": "file", "size": size, "contains": None}
        return Evaluation(False, observed, f"{assertion.path} exists", command)
    if assertion.content_contains is None:
        observed = {"exists": True, "type": "file", "size": size, "contains": None}
        return Evaluation(True, observed, f"{assertion.path} exists", command)
    if size is None or size > MAX_FILE_CONTENT_BYTES:
        observed = {"exists": True, "type": "file", "size": size, "contains": None}
        reason = f"{assertion.path} is larger than the {MAX_FILE_CONTENT_BYTES}-byte content limit"
        return Evaluation(False, observed, reason, command)
    contains = assertion.content_contains.encode("utf-8") in body
    observed = {"exists": True, "type": "file", "size": size, "contains": contains}
    if contains:
        return Evaluation(True, observed, f"{assertion.path} contains the expected text", command)
    return Evaluation(
        False, observed, f"{assertion.path} does not contain the expected text", command
    )


# ----------------------------------------------------------------------------------------------------
def _evaluate_package(assertion: AssertionSpec, transport: GuestTransport) -> Evaluation:
    """Check that dpkg reports the package as installed for at least one architecture.

    A package dpkg does not know is not installed. A known package in another state, such as
    `config-files` after removal, fails with that state.
    """
    if not isinstance(assertion, PackageInstalledAssertion):
        raise TypeError("expected a package-installed assertion")
    command = CommandReference(script="package-installed", args=(assertion.name,))
    result = transport.execute(PACKAGE_SCRIPT, (assertion.name,), timeout=assertion.timeout_seconds)
    problem = _unobservable_reason(result, "packages")
    if problem is not None:
        return Evaluation(False, {"exit_status": result.exit_status}, problem, command)
    if result.exit_status not in (0, _DPKG_NO_MATCH):
        # dpkg-query exits 2 when it cannot read its database: nothing was observed.
        reason = f"package check failed: {_stderr_text(result) or result.exit_status}"
        return Evaluation(False, {"exit_status": result.exit_status}, reason, command)
    # A multi-arch package can report one line per installed architecture.
    entries = [
        line.split("\t", 1)
        for line in result.stdout.decode("utf-8", errors="replace").splitlines()
        if line.strip()
    ]
    if result.exit_status != 0 or not entries:
        observed: JsonValue = {"status": "not-installed", "version": None}
        detail = _stderr_text(result)
        reason = f"{assertion.name} is not installed" + (f": {detail}" if detail else "")
        return Evaluation(False, observed, reason, command)
    installed = [entry for entry in entries if entry[0] == "installed"]
    chosen = installed[0] if installed else entries[0]
    observed = {"status": chosen[0], "version": chosen[1] if len(chosen) > 1 else None}
    if installed:
        return Evaluation(True, observed, f"{assertion.name} is installed", command)
    return Evaluation(
        False, observed, f"{assertion.name} has dpkg status {chosen[0]!r}, not 'installed'", command
    )


# ----------------------------------------------------------------------------------------------------
def _not_observed(result: GuestResult, what: str, command: CommandReference) -> Evaluation | None:
    """Return a failed evaluation if the script could not observe `what`, else `None`.

    That covers a missing tool, missing `sudo -n`, and any other non-zero exit status.
    """
    reason = _unobservable_reason(result, what)
    if reason is None and result.exit_status != 0:
        reason = f"could not check {what}: {_stderr_text(result) or result.exit_status}"
    if reason is None:
        return None
    return Evaluation(False, {"exit_status": result.exit_status}, reason, command)


# ----------------------------------------------------------------------------------------------------
def _unparsable(result: GuestResult, what: str, command: CommandReference) -> Evaluation:
    """Return the failed evaluation for guest output that could not be parsed."""
    return Evaluation(
        False, {"exit_status": result.exit_status}, f"could not parse the {what} output", command
    )


# ----------------------------------------------------------------------------------------------------
def _json_after_header(result: GuestResult) -> tuple[str, object]:
    """Split output into its first line and the JSON document after it.

    Raises:
        ValueError: If the rest is not JSON.
    """
    header, _, body = result.stdout.partition(b"\n")
    kind = header.decode("ascii", errors="replace").strip()
    return kind, (json.loads(body) if kind != "missing" else None)


# ----------------------------------------------------------------------------------------------------
def _evaluate_datasource(assertion: AssertionSpec, transport: GuestTransport) -> Evaluation:
    """Check the datasource that `cloud-init status` reports, ignoring case."""
    if not isinstance(assertion, DatasourceAssertion):
        raise TypeError("expected a datasource assertion")
    command = CommandReference(script="cloud-init-status", args=())
    result = transport.execute(CLOUD_INIT_STATUS_SCRIPT, (), timeout=assertion.timeout_seconds)
    problem = _unobservable_reason(result, "the datasource")
    if problem is not None:
        return Evaluation(False, {"exit_status": result.exit_status}, problem, command)
    # Like the status check, a non-zero exit still prints the JSON status.
    try:
        status = json.loads(result.stdout)
        if not isinstance(status, dict):
            raise ValueError("status is not a JSON object")
    except ValueError:
        return _unparsable(result, "cloud-init status", command)
    datasource = status.get("datasource")
    observed: JsonValue = {"datasource": datasource if isinstance(datasource, str) else None}
    if isinstance(datasource, str) and datasource.lower() == assertion.expected.lower():
        return Evaluation(True, observed, f"cloud-init used the {datasource} datasource", command)
    found = datasource if isinstance(datasource, str) and datasource else "no datasource"
    return Evaluation(
        False, observed, f"cloud-init used {found}, expected {assertion.expected}", command
    )


# ----------------------------------------------------------------------------------------------------
def _evaluate_stage(assertion: AssertionSpec, transport: GuestTransport) -> Evaluation:
    """Check how one cloud-init stage ended, from `/run/cloud-init/status.json`.

    A missing file means cloud-init never ran, so every stage is `not-run`. A stage that
    started but has not finished is `running`, which no expectation accepts.
    """
    if not isinstance(assertion, StageAssertion):
        raise TypeError("expected a stage assertion")
    command = CommandReference(script="stage", args=())
    result = transport.execute(STAGE_SCRIPT, (), timeout=assertion.timeout_seconds)
    failed = _not_observed(result, "cloud-init stages", command)
    if failed is not None:
        return failed
    try:
        _, document = _json_after_header(result)
        stages = document.get("v1", {}) if isinstance(document, dict) else {}
        entry = stages.get(assertion.stage) if isinstance(stages, dict) else None
        if document is not None and not isinstance(entry, (dict, type(None))):
            raise ValueError("stage entry is not an object")
    except ValueError:
        return _unparsable(result, "cloud-init status.json", command)
    started = isinstance(entry, dict) and entry.get("start") is not None
    finished = isinstance(entry, dict) and entry.get("finished") is not None
    errors = entry.get("errors") if isinstance(entry, dict) else None
    error_count = len(errors) if isinstance(errors, list) else 0
    if not started:
        state = "not-run"
    elif error_count:
        state = "error"
    elif finished:
        state = "done"
    else:
        state = "running"
    observed: JsonValue = {"state": state, "errors": error_count}
    if state == assertion.expected:
        return Evaluation(True, observed, f"stage {assertion.stage} is {state}", command)
    return Evaluation(
        False, observed, f"stage {assertion.stage} is {state}, expected {assertion.expected}", command
    )


# ----------------------------------------------------------------------------------------------------
def _evaluate_directory(assertion: AssertionSpec, transport: GuestTransport) -> Evaluation:
    """Check that a guest path is a directory, or is absent, with the file check's script."""
    if not isinstance(assertion, DirectoryAssertion):
        raise TypeError("expected a directory assertion")
    args = (assertion.path, "", "0")
    command = CommandReference(script="file", args=args)
    result = transport.execute(FILE_SCRIPT, args, timeout=assertion.timeout_seconds)
    failed = _not_observed(result, "the directory", command)
    if failed is not None:
        return failed
    fields = result.stdout.partition(b"\n")[0].decode("ascii", errors="replace").split()
    kind = fields[0] if fields else ""
    if kind not in ("missing", "file", "directory", "other"):
        return _unparsable(result, "directory check", command)
    exists = kind != "missing"
    observed: JsonValue = {"exists": exists, "type": kind if exists else None}
    if not assertion.exists:
        reason = f"{assertion.path} exists" if exists else f"{assertion.path} does not exist"
        return Evaluation(not exists, observed, reason, command)
    if kind == "directory":
        return Evaluation(True, observed, f"{assertion.path} is a directory", command)
    if not exists:
        return Evaluation(False, observed, f"{assertion.path} does not exist", command)
    return Evaluation(False, observed, f"{assertion.path} is a {kind}, not a directory", command)


# ----------------------------------------------------------------------------------------------------
def _evaluate_user(assertion: AssertionSpec, transport: GuestTransport) -> Evaluation:
    """Check a user account through the guest's name service, so cloud-init's users count."""
    if not isinstance(assertion, UserAssertion):
        raise TypeError("expected a user assertion")
    command = CommandReference(script="user", args=(assertion.name,))
    result = transport.execute(USER_SCRIPT, (assertion.name,), timeout=assertion.timeout_seconds)
    failed = _not_observed(result, "the user", command)
    if failed is not None:
        return failed
    lines = result.stdout.decode("utf-8", errors="replace").splitlines()
    if lines[:1] == ["missing"]:
        observed: JsonValue = {"exists": False, "uid": None, "shell": None, "groups": None}
        reason = f"user {assertion.name} does not exist"
        return Evaluation(not assertion.exists, observed, reason, command)
    entry = lines[0].split(":") if lines else []
    if len(entry) != 7 or not entry[2].isdigit():
        return _unparsable(result, "passwd entry", command)
    groups = lines[1].split() if len(lines) > 1 else []
    observed = {
        "exists": True,
        "uid": int(entry[2]),
        "shell": entry[6],
        "groups": cast(list[JsonValue], groups),
    }
    if not assertion.exists:
        return Evaluation(False, observed, f"user {assertion.name} exists", command)
    if assertion.shell is not None and entry[6] != assertion.shell:
        reason = f"user {assertion.name} has shell {entry[6]}, expected {assertion.shell}"
        return Evaluation(False, observed, reason, command)
    missing = [group for group in assertion.groups if group not in groups]
    if missing:
        reason = f"user {assertion.name} is not in group(s) {', '.join(missing)}"
        return Evaluation(False, observed, reason, command)
    return Evaluation(True, observed, f"user {assertion.name} exists as expected", command)


# ----------------------------------------------------------------------------------------------------
def _evaluate_service(assertion: AssertionSpec, transport: GuestTransport) -> Evaluation:
    """Check a systemd unit's active state and, if asked, whether it is enabled.

    A unit counts as enabled when its unit file state starts with `enabled`, as
    `enabled-runtime` does; `static`, `disabled`, `masked`, and the rest count as not enabled.
    """
    if not isinstance(assertion, ServiceAssertion):
        raise TypeError("expected a service assertion")
    command = CommandReference(script="service", args=(assertion.name,))
    result = transport.execute(SERVICE_SCRIPT, (assertion.name,), timeout=assertion.timeout_seconds)
    failed = _not_observed(result, "the service", command)
    if failed is not None:
        return failed
    properties = dict(
        line.split("=", 1)
        for line in result.stdout.decode("utf-8", errors="replace").splitlines()
        if "=" in line
    )
    if "LoadState" not in properties or "ActiveState" not in properties:
        return _unparsable(result, "systemctl show", command)
    unit_file_state = properties.get("UnitFileState", "")
    observed: JsonValue = {
        "load_state": properties["LoadState"],
        "active_state": properties["ActiveState"],
        "sub_state": properties.get("SubState"),
        "unit_file_state": unit_file_state or None,
    }
    if properties["LoadState"] == "not-found":
        return Evaluation(False, observed, f"unit {assertion.name} does not exist", command)
    if properties["ActiveState"] != assertion.active:
        reason = f"unit {assertion.name} is {properties['ActiveState']}, expected {assertion.active}"
        return Evaluation(False, observed, reason, command)
    enabled = unit_file_state.startswith("enabled")
    if assertion.enabled is not None and enabled != assertion.enabled:
        wanted = "enabled" if assertion.enabled else "not enabled"
        reason = f"unit {assertion.name} is {unit_file_state or 'unknown'}, expected {wanted}"
        return Evaluation(False, observed, reason, command)
    return Evaluation(True, observed, f"unit {assertion.name} is {assertion.active}", command)


# ----------------------------------------------------------------------------------------------------
def _evaluate_command(assertion: AssertionSpec, transport: GuestTransport) -> Evaluation:
    """Run the scenario's script and check its exit status and output.

    The command reference names the script by its SHA-256 rather than repeating it; the
    expected value in the report holds the script itself.
    """
    if not isinstance(assertion, CommandAssertion):
        raise TypeError("expected a command assertion")
    digest = hashlib.sha256(assertion.script.encode("utf-8")).hexdigest()
    command = CommandReference(script="command", args=(f"sha256:{digest}",))
    result = transport.execute(COMMAND_SCRIPT, (assertion.script,), timeout=assertion.timeout_seconds)
    stderr, _, status_line = result.stderr.rstrip(b"\n").rpartition(b"\n")
    marker, _, status_text = status_line.decode("ascii", errors="replace").partition(" ")
    if result.exit_status != 0 or marker != _COMMAND_STATUS_MARKER or not status_text.isdigit():
        reason = "could not read the script's exit status"
        return Evaluation(False, {"exit_status": result.exit_status}, reason, command)
    exit_code = int(status_text)
    stdout_contains = _contains(result.stdout, assertion.stdout_contains)
    stderr_contains = _contains(stderr, assertion.stderr_contains)
    observed: JsonValue = {
        "exit_code": exit_code,
        "stdout_tail": _tail_text(result.stdout),
        "stderr_tail": _tail_text(stderr),
        "stdout_contains": stdout_contains,
        "stderr_contains": stderr_contains,
    }
    problems = []
    if exit_code != assertion.exit_code:
        problems.append(f"exited {exit_code}, expected {assertion.exit_code}")
    if stdout_contains is False:
        problems.append("stdout does not contain the expected text")
    if stderr_contains is False:
        problems.append("stderr does not contain the expected text")
    if problems:
        truncated = result.stdout_dropped_bytes or result.stderr_dropped_bytes
        note = " (output was longer than the capture limit; only its end was checked)"
        return Evaluation(False, observed, "; ".join(problems) + (note if truncated else ""), command)
    return Evaluation(True, observed, f"script exited {exit_code} as expected", command)


# ----------------------------------------------------------------------------------------------------
def _contains(output: bytes, expected: str | None) -> bool | None:
    """Whether `output` contains `expected` as UTF-8, or `None` when nothing is expected."""
    return None if expected is None else expected.encode("utf-8") in output


# ----------------------------------------------------------------------------------------------------
def _tail_text(output: bytes) -> str:
    """Return the end of command output as text, at most `_OUTPUT_TAIL_BYTES` long."""
    return output[-_OUTPUT_TAIL_BYTES:].decode("utf-8", errors="replace")


# ----------------------------------------------------------------------------------------------------
def _evaluate_network_interface(assertion: AssertionSpec, transport: GuestTransport) -> Evaluation:
    """Check an interface's link state and addresses with `ip -j addr`.

    An interface is up when its operational state is `UP`, or `UNKNOWN` with both the `UP` and
    `LOWER_UP` flags, as loopback and some virtual devices report.
    """
    if not isinstance(assertion, NetworkInterfaceAssertion):
        raise TypeError("expected a network-interface assertion")
    command = CommandReference(script="network-interface", args=(assertion.interface,))
    result = transport.execute(
        INTERFACE_SCRIPT, (assertion.interface,), timeout=assertion.timeout_seconds
    )
    failed = _not_observed(result, "the interface", command)
    if failed is not None:
        return failed
    try:
        kind, document = _json_after_header(result)
        if kind == "missing":
            observed: JsonValue = {"exists": False, "state": None, "addresses": None}
            reason = f"interface {assertion.interface} does not exist"
            return Evaluation(False, observed, reason, command)
        if not isinstance(document, list) or not document or not isinstance(document[0], dict):
            raise ValueError("expected one interface object")
        link = document[0]
        flags = link.get("flags") or []
        operstate = link.get("operstate")
        addresses = [
            str(ipaddress.ip_interface(f"{entry['local']}/{entry['prefixlen']}"))
            for entry in link.get("addr_info") or []
        ]
    except (ValueError, KeyError, TypeError):
        return _unparsable(result, "ip addr", command)
    up = operstate == "UP" or (operstate == "UNKNOWN" and "UP" in flags and "LOWER_UP" in flags)
    state = "up" if up else "down"
    observed = {
        "exists": True,
        "state": state,
        "operstate": operstate,
        "addresses": cast(list[JsonValue], addresses),
    }
    name = f"interface {assertion.interface}"
    if state != assertion.state:
        return Evaluation(False, observed, f"{name} is {state}, expected {assertion.state}", command)
    if assertion.address is not None and assertion.address not in addresses:
        return Evaluation(False, observed, f"{name} does not have {assertion.address}", command)
    if assertion.network is not None:
        network = ipaddress.ip_network(assertion.network)
        if not any(ipaddress.ip_interface(item).ip in network for item in addresses):
            reason = f"{name} has no address in {assertion.network}"
            return Evaluation(False, observed, reason, command)
    return Evaluation(True, observed, f"{name} is {state} as expected", command)


# ----------------------------------------------------------------------------------------------------
def _evaluate_dns(assertion: AssertionSpec, transport: GuestTransport) -> Evaluation:
    """Resolve a name with the guest's resolver and check the answers."""
    if not isinstance(assertion, DnsAssertion):
        raise TypeError("expected a dns assertion")
    command = CommandReference(script="dns", args=(assertion.name,))
    result = transport.execute(DNS_SCRIPT, (assertion.name,), timeout=assertion.timeout_seconds)
    failed = _not_observed(result, "name resolution", command)
    if failed is not None:
        return failed
    try:
        # `getent ahosts` prints "address socktype [name]" per answer; keep each address once.
        answers = list(
            dict.fromkeys(
                str(ipaddress.ip_address(line.split()[0]))
                for line in result.stdout.decode("utf-8", errors="replace").splitlines()
                if line.strip()
            )
        )
    except ValueError:
        return _unparsable(result, "getent ahosts", command)
    observed: JsonValue = {"resolves": bool(answers), "addresses": cast(list[JsonValue], answers)}
    if not assertion.resolves:
        reason = f"{assertion.name} resolves" if answers else f"{assertion.name} does not resolve"
        return Evaluation(not answers, observed, reason, command)
    if not answers:
        return Evaluation(False, observed, f"{assertion.name} does not resolve", command)
    if assertion.address is not None and assertion.address not in answers:
        reason = f"{assertion.name} does not resolve to {assertion.address}"
        return Evaluation(False, observed, reason, command)
    return Evaluation(True, observed, f"{assertion.name} resolves", command)


# ----------------------------------------------------------------------------------------------------
def _evaluate_route(assertion: AssertionSpec, transport: GuestTransport) -> Evaluation:
    """Look for a matching route in the main table with `ip -j route`."""
    if not isinstance(assertion, RouteAssertion):
        raise TypeError("expected a route assertion")
    family = f"-{assertion.family}"
    command = CommandReference(script="route", args=(family,))
    result = transport.execute(ROUTE_SCRIPT, (family,), timeout=assertion.timeout_seconds)
    failed = _not_observed(result, "routes", command)
    if failed is not None:
        return failed
    try:
        document = json.loads(result.stdout)
        if not isinstance(document, list):
            raise ValueError("routes are not a JSON list")
        routes = [_route_summary(entry) for entry in document]
    except (ValueError, TypeError, AttributeError):
        return _unparsable(result, "ip route", command)
    wanted = "default" if assertion.destination.startswith("default") else assertion.destination
    matches = [
        route
        for route in routes
        if route["destination"] == wanted
        and (assertion.via is None or route["via"] == assertion.via)
        and (assertion.dev is None or route["dev"] == assertion.dev)
    ]
    observed: JsonValue = {"routes": cast(list[JsonValue], routes), "matched": bool(matches)}
    description = " ".join(
        part
        for part in (
            assertion.destination,
            f"via {assertion.via}" if assertion.via else "",
            f"dev {assertion.dev}" if assertion.dev else "",
        )
        if part
    )
    if matches:
        return Evaluation(True, observed, f"route {description} exists", command)
    return Evaluation(False, observed, f"no route {description}", command)


# ----------------------------------------------------------------------------------------------------
def _route_summary(entry: object) -> dict[str, JsonValue]:
    """Reduce one `ip -j route` entry to its destination network, gateway, and device.

    Raises:
        ValueError: If the destination or gateway is not an address.
        AttributeError: If the entry is not an object.
    """
    if not isinstance(entry, dict):
        raise AttributeError("route entry is not an object")
    destination = entry.get("dst")
    if destination != "default":
        # A host route such as "10.0.2.2" has no prefix length.
        destination = str(ipaddress.ip_network(str(destination), strict=False))
    gateway = entry.get("gateway")
    return {
        "destination": destination,
        "via": None if gateway is None else str(ipaddress.ip_address(str(gateway))),
        "dev": entry.get("dev"),
    }
