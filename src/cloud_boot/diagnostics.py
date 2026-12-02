# ----------------------------------------------------------------------------------------------------
# diagnostics.py
# ----------------------------------------------------------------------------------------------------

"""Observe cloud-init's terminal state and collect its diagnostics and timings from the guest.

`wait_terminal` polls `cloud-init status --format=json` with bounded backoff until cloud-init
reaches a terminal state, and keeps that state as it is: `done`, `degraded`, `error`, or
`disabled`, or `timeout`, `transport-unavailable`, or `unavailable` when it could not tell.

`collect` runs before the guest is shut down. It copies the cloud-init logs, saves the final
status, the public instance data (`cloud-init query v1`), the `cloud-init analyze dump` events,
and a journal excerpt, and parses stage and module timings from the analyze events. Every text
artifact goes through the run's redactor. With `include_archive`, it also fetches the archive
`cloud-init collect-logs` builds; that archive is binary, cannot be redacted, and is kept only
as a sensitive artifact.

Nothing here fails the run. A missing command, an older cloud-init, or unparsable output is
recorded as `unavailable` or `failed` evidence with a reason, so the report says what is missing
instead of silently omitting it.
"""

# ----------------------------------------------------------------------------------------------------
from __future__ import annotations

import json
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from .artifacts import ArtifactError, RunWorkspace
from .errors import CloudBootError
from .process import Clock, ProcessTimeoutError
from .report import CloudInitState, CloudInitStatus, DiagnosticEntry, TimingKind, TimingMetric
from .ssh import GuestResult, SshTransportError

# ----------------------------------------------------------------------------------------------------
__all__ = [
    "ANALYZE_SCRIPT",
    "COLLECTED_LOGS",
    "JOURNAL_SCRIPT",
    "LOG_ARCHIVE_FILENAME",
    "LOG_ARCHIVE_SCRIPT",
    "QUERY_SCRIPT",
    "STATUS_POLL_SCRIPT",
    "CloudInitObservation",
    "CollectedDiagnostics",
    "DiagnosticSession",
    "collect",
    "parse_timings",
    "wait_terminal",
]

# ----------------------------------------------------------------------------------------------------
# Polling starts at one second and doubles up to five, so a fast boot is seen quickly and a slow
# one costs few SSH round trips. Each poll may take at most `_POLL_TIMEOUT_SECONDS`.
_FIRST_POLL_DELAY_SECONDS = 1.0
_MAX_POLL_DELAY_SECONDS = 5.0
_POLL_TIMEOUT_SECONDS = 30.0
# Scripts exit 3 when a guest tool is missing and 4 when `sudo -n` is unavailable, like the
# assertion scripts. argparse exits 2 for an unknown subcommand or option, which is how an older
# cloud-init rejects a command it does not have.
_TOOL_MISSING = 3
_SUDO_UNAVAILABLE = 4
_USAGE_ERROR = 2
_SUDO_GUARD = "sudo -n true 2>/dev/null || exit 4\n"
_REASON_BYTES = 512

# Prints the JSON status, or "text" and the plain status for a cloud-init without
# `--format=json`. No root is needed. `status` exits 1 or 2 for error and degraded states while
# still printing the status, so its exit status is ignored.
STATUS_POLL_SCRIPT = (
    "command -v cloud-init >/dev/null 2>&1 || exit 3\n"
    "out=$(cloud-init status --format=json 2>/dev/null)\n"
    'case "$out" in "{"*) printf "%s\\n" "$out"; exit 0 ;; esac\n'
    'printf "text\\n"\n'
    "cloud-init status 2>&1\n"
    "exit 0\n"
)
# The public instance data: datasource, platform, instance ID, and so on. The sensitive variant
# needs root and holds user-data, so it is never collected.
QUERY_SCRIPT = "command -v cloud-init >/dev/null 2>&1 || exit 3\ncloud-init query v1\n"
# Reads /var/log/cloud-init.log, which only root and adm may read.
ANALYZE_SCRIPT = (
    _SUDO_GUARD
    + "command -v cloud-init >/dev/null 2>&1 || exit 3\n"
    + "sudo -n cloud-init analyze dump\n"
)
# This boot's messages from cloud-init's own units, at most 2000 lines, with monotonic times.
JOURNAL_SCRIPT = (
    _SUDO_GUARD
    + "command -v journalctl >/dev/null 2>&1 || exit 3\n"
    + "sudo -n journalctl -b --no-pager -o short-monotonic -n 2000"
    + " -u 'cloud-init*' -u 'cloud-config*' -u 'cloud-final*'\n"
)
# Builds the archive in a new guest directory, hands it to the SSH user, and prints its path.
LOG_ARCHIVE_SCRIPT = (
    _SUDO_GUARD
    + "command -v cloud-init >/dev/null 2>&1 || exit 3\n"
    + "dir=$(mktemp -d) || exit 5\n"
    + 'sudo -n cloud-init collect-logs -t "$dir/logs.tar.gz" >/dev/null 2>&1 || exit 5\n'
    + 'sudo -n chown "$(id -u)" "$dir/logs.tar.gz" || exit 5\n'
    + 'printf "%s\\n" "$dir/logs.tar.gz"\n'
)
_REMOVE_ARCHIVE_SCRIPT = 'rm -rf -- "$(dirname -- "$1")"\n'

# Guest log file, and its name in the boot directory.
COLLECTED_LOGS = (
    ("/var/log/cloud-init.log", "cloud-init.log"),
    ("/var/log/cloud-init-output.log", "cloud-init-output.log"),
)
LOG_ARCHIVE_FILENAME = "cloud-init-logs.tar.gz"

# `status` values after which cloud-init does nothing more in this boot.
_TERMINAL_STATUSES = frozenset({"done", "error", "disabled"})
_TEXT_STATUS = re.compile(r"^\s*status:\s*(\S.*?)\s*$", re.MULTILINE)


# ----------------------------------------------------------------------------------------------------
class DiagnosticSession(Protocol):
    """The guest session operations collection needs: run a script and copy a file."""

    def execute(self, script: str, args: Sequence[str] = (), *, timeout: float = ...) -> GuestResult:
        """Run a fixed script in the guest."""
        ...

    def copy_from(self, remote: str, local: str | Path, *, timeout: float = ...) -> GuestResult:
        """Copy a guest file to the host."""
        ...


# ----------------------------------------------------------------------------------------------------
class _Runner(Protocol):
    """Runs a guest script; `wait_terminal` needs nothing more."""

    def execute(self, script: str, args: Sequence[str] = (), *, timeout: float = ...) -> GuestResult:
        """Run a fixed script in the guest."""
        ...


# ----------------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class CloudInitObservation:
    """What `wait_terminal` saw, and the error that stopped it, if one did.

    Attributes:
        status: The status for the report.
        error: The SSH transport error behind `transport-unavailable`, for the caller to raise;
            `None` otherwise.
    """

    status: CloudInitStatus
    error: CloudBootError | None = None


# ----------------------------------------------------------------------------------------------------
@dataclass(slots=True)
class CollectedDiagnostics:
    """What `collect` saved and learned.

    Attributes:
        entries: One entry per diagnostic, in collection order.
        timings: Stage and module timings from `cloud-init analyze dump`; empty if unavailable.
        warnings: One line per log that could not be copied, for the report's warnings.
    """

    entries: list[DiagnosticEntry] = field(default_factory=list)
    timings: list[TimingMetric] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


# ----------------------------------------------------------------------------------------------------
def wait_terminal(
    transport: _Runner,
    *,
    deadline: float,
    clock: Clock = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> CloudInitObservation:
    """Poll cloud-init's status until it is terminal, the deadline passes, or SSH is lost.

    A poll that times out is retried while time remains. When `transport` refuses a command
    because its own deadline passed (a `ProcessTimeoutError` without a result), the wait ends
    as `timeout`. The last status seen is kept in a `timeout` result.

    Args:
        transport: Runs the poll script; the coordinator caps it at the run deadline.
        deadline: Monotonic time by which cloud-init must be terminal.
        clock: Monotonic clock, the same one `deadline` uses.
        sleep: Waits between polls; the coordinator's stops early on a termination signal.
    """
    polls = 0
    delay = _FIRST_POLL_DELAY_SECONDS
    last: CloudInitStatus | None = None
    while True:
        remaining = deadline - clock()
        if remaining <= 0:
            return CloudInitObservation(_timed_out(last, polls))
        try:
            result = transport.execute(
                STATUS_POLL_SCRIPT, (), timeout=min(_POLL_TIMEOUT_SECONDS, remaining)
            )
        except SshTransportError as e:
            status = CloudInitStatus(
                state="transport-unavailable", polls=polls, reason=f"SSH transport lost: {e.message}"
            )
            return CloudInitObservation(status, e)
        except ProcessTimeoutError as e:
            if e.result is None:
                return CloudInitObservation(_timed_out(last, polls))
            polls += 1
            continue
        polls += 1
        status = parse_status(result, polls)
        if status.state != "running":
            return CloudInitObservation(status)
        last = status
        sleep(min(delay, max(0.0, deadline - clock())))
        delay = min(delay * 2, _MAX_POLL_DELAY_SECONDS)


# ----------------------------------------------------------------------------------------------------
def _timed_out(last: CloudInitStatus | None, polls: int) -> CloudInitStatus:
    """Return the `timeout` status, keeping what the last successful poll showed."""
    reason = "cloud-init did not reach a terminal state before the time limit"
    if last is None:
        return CloudInitStatus(state="timeout", polls=polls, reason=reason)
    return last.model_copy(update={"state": "timeout", "polls": polls, "reason": reason})


# ----------------------------------------------------------------------------------------------------
def parse_status(result: GuestResult, polls: int = 1) -> CloudInitStatus:
    """Turn one poll's output into a status; `running` means poll again.

    JSON output gives every field. The plain text of an older cloud-init gives only `status`,
    and `extended_status` is then unknown, so a degraded boot reads as `done` there.
    """
    if result.exit_status == _TOOL_MISSING:
        return CloudInitStatus(state="unavailable", polls=polls, reason="cloud-init is not installed")
    if result.exit_status != 0:
        reason = f"cloud-init status failed: {_stderr(result) or result.exit_status}"
        return CloudInitStatus(state="unavailable", polls=polls, reason=reason)
    text = result.stdout.decode("utf-8", errors="replace")
    if text.startswith("text\n"):
        match = _TEXT_STATUS.search(text)
        if match is None:
            reason = "could not parse the plain cloud-init status output"
            return CloudInitStatus(state="unavailable", polls=polls, format="text", reason=reason)
        status = match.group(1)
        return _with_state(
            CloudInitStatus(state="running", polls=polls, format="text", status=status, reason="")
        )
    try:
        document = json.loads(text)
        if not isinstance(document, dict):
            raise ValueError("status is not a JSON object")
    except ValueError:
        reason = "could not parse the cloud-init status JSON"
        return CloudInitStatus(state="unavailable", polls=polls, format="json", reason=reason)
    errors = document.get("errors")
    recoverable = document.get("recoverable_errors")
    status = CloudInitStatus(
        state="running",
        polls=polls,
        format="json",
        status=_text(document.get("status")),
        extended_status=_text(document.get("extended_status")),
        datasource=_text(document.get("datasource")),
        boot_status_code=_text(document.get("boot_status_code")),
        errors=len(errors) if isinstance(errors, list) else None,
        recoverable_errors=(
            sum(len(items) for items in recoverable.values() if isinstance(items, list))
            if isinstance(recoverable, dict)
            else None
        ),
        reason="",
    )
    return _with_state(status)


# ----------------------------------------------------------------------------------------------------
def _with_state(status: CloudInitStatus) -> CloudInitStatus:
    """Derive the state and its reason from `status` and `extended_status`."""
    raw = status.status
    if raw not in _TERMINAL_STATUSES:
        return status.model_copy(update={"reason": f"cloud-init is {raw or 'not reporting'}"})
    state: CloudInitState = "done" if raw == "done" else "error" if raw == "error" else "disabled"
    if raw == "done" and (status.extended_status or "").startswith("degraded"):
        state = "degraded"
    detail = status.extended_status or raw
    return status.model_copy(update={"state": state, "reason": f"cloud-init finished: {detail}"})


# ----------------------------------------------------------------------------------------------------
def _text(value: object) -> str | None:
    """Return `value` if it is a string, else `None`."""
    return value if isinstance(value, str) else None


# ----------------------------------------------------------------------------------------------------
def _stderr(result: GuestResult) -> str:
    """Return the end of the guest's stderr, trimmed for a one-line reason."""
    return result.stderr_tail(_REASON_BYTES).strip()


# ----------------------------------------------------------------------------------------------------
def collect(
    session: DiagnosticSession,
    workspace: RunWorkspace,
    boot_dir: str,
    *,
    status: CloudInitStatus | None,
    include_archive: bool = False,
    timeout: float = 30.0,
) -> CollectedDiagnostics:
    """Save the guest's cloud-init evidence into `boot_dir`; nothing here raises.

    Each item is independent: one that fails, including through a lost SSH connection, is
    recorded and the next is still tried.

    Args:
        session: The guest session, still up.
        workspace: The run directory; it redacts every text artifact.
        boot_dir: The boot's directory inside the run, such as `boots/001-boot`.
        status: The status `wait_terminal` reported, saved as `cloud-init-status.json`.
        include_archive: Also fetch the `cloud-init collect-logs` archive, kept as sensitive.
        timeout: Limit for each guest command or copy, in seconds.
    """
    collected = CollectedDiagnostics()
    for remote, name in COLLECTED_LOGS:
        collected.entries.append(
            _copy_log(session, workspace, boot_dir, remote, name, collected, timeout)
        )
    collected.entries.append(_save_status(workspace, boot_dir, status))
    collected.entries.append(
        _save_output(session, workspace, boot_dir, "cloud-init-query", QUERY_SCRIPT, "json", timeout)
    )
    analyze, events = _save_analyze(session, workspace, boot_dir, timeout)
    collected.entries.append(analyze)
    if events is not None:
        collected.timings = parse_timings(events)
    collected.entries.append(
        _save_output(session, workspace, boot_dir, "journal", JOURNAL_SCRIPT, "log", timeout)
    )
    if include_archive:
        collected.entries.append(_fetch_archive(session, workspace, boot_dir, timeout))
    return collected


# ----------------------------------------------------------------------------------------------------
def _copy_log(
    session: DiagnosticSession,
    workspace: RunWorkspace,
    boot_dir: str,
    remote: str,
    name: str,
    collected: CollectedDiagnostics,
    timeout: float,
) -> DiagnosticEntry:
    """Copy one guest log through `transient/`, so only its redacted copy becomes evidence."""
    label = name.removesuffix(".log")
    staged = workspace.transient_dir / f"collected-{name}"
    try:
        result = session.copy_from(remote, staged, timeout=timeout)
        if result.exit_status == 0:
            path = workspace.import_text(f"{boot_dir}/{name}", staged)
            return DiagnosticEntry(name=label, status="collected", path=workspace.relative(path))
        reason = _stderr(result) or f"exit status {result.exit_status}"
    except CloudBootError as e:
        reason = e.message
    collected.warnings.append(f"could not collect {remote}: {reason}")
    return DiagnosticEntry(name=label, status="failed", reason=reason)


# ----------------------------------------------------------------------------------------------------
def _save_status(
    workspace: RunWorkspace, boot_dir: str, status: CloudInitStatus | None
) -> DiagnosticEntry:
    """Save the observed status; it was read while waiting, so no guest command is needed."""
    if status is None:
        return DiagnosticEntry(
            name="cloud-init-status", status="unavailable", reason="cloud-init was not observed"
        )
    try:
        path = workspace.write_json_atomic(
            f"{boot_dir}/cloud-init-status.json", status.model_dump(mode="json")
        )
    except ArtifactError as e:
        return DiagnosticEntry(name="cloud-init-status", status="failed", reason=e.message)
    return DiagnosticEntry(
        name="cloud-init-status", status="collected", path=workspace.relative(path)
    )


# ----------------------------------------------------------------------------------------------------
def _run(
    session: DiagnosticSession, name: str, script: str, timeout: float, args: Sequence[str] = ()
) -> GuestResult | DiagnosticEntry:
    """Run a diagnostic script, or return the entry saying why its output is not usable."""
    try:
        result = session.execute(script, args, timeout=timeout)
    except CloudBootError as e:
        return DiagnosticEntry(name=name, status="failed", reason=e.message)
    if result.exit_status in (_TOOL_MISSING, _USAGE_ERROR):
        reason = "the guest's cloud-init or tools do not provide this command"
        return DiagnosticEntry(name=name, status="unavailable", reason=reason)
    if result.exit_status == _SUDO_UNAVAILABLE:
        reason = "sudo -n is not available for the SSH user"
        return DiagnosticEntry(name=name, status="unavailable", reason=reason)
    if result.exit_status != 0:
        reason = _stderr(result) or f"exit status {result.exit_status}"
        return DiagnosticEntry(name=name, status="failed", reason=reason)
    if result.stdout_dropped_bytes:
        reason = (
            f"output was longer than the capture limit ({result.stdout_dropped_bytes} bytes lost)"
        )
        return DiagnosticEntry(name=name, status="failed", reason=reason)
    return result


# ----------------------------------------------------------------------------------------------------
def _save_output(
    session: DiagnosticSession,
    workspace: RunWorkspace,
    boot_dir: str,
    name: str,
    script: str,
    suffix: str,
    timeout: float,
) -> DiagnosticEntry:
    """Run a script and save its stdout, redacted, as `<name>.<suffix>`."""
    result = _run(session, name, script, timeout)
    if isinstance(result, DiagnosticEntry):
        return result
    try:
        path = workspace.write_bytes(f"{boot_dir}/{name}.{suffix}", result.stdout)
    except ArtifactError as e:
        return DiagnosticEntry(name=name, status="failed", reason=e.message)
    return DiagnosticEntry(name=name, status="collected", path=workspace.relative(path))


# ----------------------------------------------------------------------------------------------------
def _save_analyze(
    session: DiagnosticSession, workspace: RunWorkspace, boot_dir: str, timeout: float
) -> tuple[DiagnosticEntry, object | None]:
    """Save `cloud-init analyze dump` and return its parsed events, or `None` if unusable."""
    name = "cloud-init-analyze"
    result = _run(session, name, ANALYZE_SCRIPT, timeout)
    if isinstance(result, DiagnosticEntry):
        return result, None
    try:
        events = json.loads(result.stdout)
        if not isinstance(events, list):
            raise ValueError("analyze dump is not a JSON list")
    except ValueError:
        return DiagnosticEntry(
            name=name, status="failed", reason="could not parse the analyze dump"
        ), None
    try:
        path = workspace.write_bytes(f"{boot_dir}/{name}.json", result.stdout)
    except ArtifactError as e:
        return DiagnosticEntry(name=name, status="failed", reason=e.message), events
    return DiagnosticEntry(name=name, status="collected", path=workspace.relative(path)), events


# ----------------------------------------------------------------------------------------------------
def _fetch_archive(
    session: DiagnosticSession, workspace: RunWorkspace, boot_dir: str, timeout: float
) -> DiagnosticEntry:
    """Build the `collect-logs` archive in the guest, copy it, and keep it as sensitive.

    The copy lands in `transient/` and moves into the boot directory unchanged; the workspace
    marks it sensitive, so the retention policy removes it unless sensitive artifacts are kept.
    The guest copy is removed afterwards, best effort.
    """
    name = "cloud-init-logs"
    result = _run(session, name, LOG_ARCHIVE_SCRIPT, timeout)
    if isinstance(result, DiagnosticEntry):
        return result
    remote = result.stdout.decode("utf-8", errors="replace").strip()
    if not remote.startswith("/"):
        return DiagnosticEntry(
            name=name, status="failed", reason="the guest did not name the archive"
        )
    staged = workspace.transient_dir / f"collected-{LOG_ARCHIVE_FILENAME}"
    try:
        copied = session.copy_from(remote, staged, timeout=timeout)
        if copied.exit_status != 0:
            reason = _stderr(copied) or f"exit status {copied.exit_status}"
            return DiagnosticEntry(name=name, status="failed", reason=reason)
        path = workspace.write_binary(f"{boot_dir}/{LOG_ARCHIVE_FILENAME}", staged.read_bytes())
        staged.unlink()
    except CloudBootError as e:
        return DiagnosticEntry(name=name, status="failed", reason=e.message)
    except OSError as e:
        return DiagnosticEntry(name=name, status="failed", reason=f"cannot read the archive: {e}")
    finally:
        _run(session, name, _REMOVE_ARCHIVE_SCRIPT, timeout, (remote,))
    return DiagnosticEntry(
        name=name, status="collected", path=workspace.relative(path), retention="sensitive"
    )


# ----------------------------------------------------------------------------------------------------
def parse_timings(events: object) -> list[TimingMetric]:
    """Turn `cloud-init analyze dump` events into stage, module, and total timings.

    The dump covers every boot in the log, so only events from the last `init-local` start on
    are used. Each `start` is paired with the next `finish` of the same name. A name without
    `/` is a stage, such as `init-network`; `<stage>/config-<module>` is a module; anything else,
    such as `init-local/search-NoCloud`, is an event. `cloud-init` is the total from the first
    start to the last finish. Malformed events are skipped, and metrics are ordered by start.
    """
    if not isinstance(events, list):
        return []
    usable = [
        event
        for event in events
        if isinstance(event, dict)
        and isinstance(event.get("name"), str)
        and event.get("event_type") in ("start", "finish")
        and isinstance(event.get("timestamp"), (int, float))
        and not isinstance(event.get("timestamp"), bool)
    ]
    starts = [
        index
        for index, event in enumerate(usable)
        if event["name"] == "init-local" and event["event_type"] == "start"
    ]
    if starts:
        usable = usable[starts[-1] :]
    open_starts: dict[str, list[dict[str, object]]] = {}
    paired: list[tuple[float, TimingMetric]] = []
    for event in usable:
        name = event["name"]
        if event["event_type"] == "start":
            open_starts.setdefault(name, []).append(event)
            continue
        pending = open_starts.get(name)
        if not pending:
            continue
        start = pending.pop()
        began = float(start["timestamp"])  # type: ignore[arg-type]
        seconds = max(0.0, float(event["timestamp"]) - began)
        result = event.get("result")
        paired.append(
            (
                began,
                TimingMetric(
                    name=name,
                    kind=_kind(name),
                    seconds=round(seconds, 6),
                    result=result if isinstance(result, str) else None,
                ),
            )
        )
    if not paired:
        return []
    first = min(float(event["timestamp"]) for event in usable if event["event_type"] == "start")
    last = max(float(event["timestamp"]) for event in usable if event["event_type"] == "finish")
    total = TimingMetric(name="cloud-init", kind="total", seconds=round(max(0.0, last - first), 6))
    return [total, *(metric for _, metric in sorted(paired, key=lambda pair: pair[0]))]


# ----------------------------------------------------------------------------------------------------
def _kind(name: str) -> TimingKind:
    """Classify an analyze event name as a stage, a module, or another event."""
    if "/" not in name:
        return "stage"
    return "module" if name.split("/", 1)[1].startswith("config-") else "event"
