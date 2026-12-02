"""Unit tests for cloud-init terminal-state observation, diagnostics, and timings."""

from __future__ import annotations

import io
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from coordinator_fakes import ANALYZE_EVENTS, Harness

from cloud_boot.artifacts import RunWorkspace
from cloud_boot.coordinator import RunCoordinator
from cloud_boot.diagnostics import (
    ANALYZE_SCRIPT,
    JOURNAL_SCRIPT,
    LOG_ARCHIVE_SCRIPT,
    QUERY_SCRIPT,
    STATUS_POLL_SCRIPT,
    collect,
    parse_timings,
    wait_terminal,
)
from cloud_boot.errors import ExitCode
from cloud_boot.process import CommandResult, ProcessTimeoutError
from cloud_boot.redact import REDACTED, Redactor
from cloud_boot.report import BootResult, CloudInitStatus, TimingMetric
from cloud_boot.scenario import LoadedScenario
from cloud_boot.ssh import GuestResult, SshTransportError

SECRET = "hunter2-very-secret"


def guest(
    exit_status: int = 0, stdout: bytes = b"", stderr: bytes = b"", **extra: Any
) -> GuestResult:
    return GuestResult(exit_status, stdout, stderr, 0.1, **extra)


def status(state: str = "done", extended: str | None = None, **extra: Any) -> GuestResult:
    document = {
        "status": state,
        "extended_status": extended or state,
        "datasource": "nocloud",
        "boot_status_code": "enabled-by-generator",
        "errors": [],
        "recoverable_errors": {},
        **extra,
    }
    return guest(stdout=json.dumps(document).encode())


class Clock:
    """A monotonic clock that sleeping and each poll advance."""

    def __init__(self, poll_seconds: float = 0.5) -> None:
        self.now = 0.0
        self.poll_seconds = poll_seconds
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


class Poller:
    """Replays poll responses, advancing the clock for each poll, and records timeouts."""

    def __init__(self, clock: Clock, responses: Sequence[GuestResult | Exception]) -> None:
        self.clock = clock
        self.responses = list(responses)
        self.timeouts: list[float] = []

    def execute(self, script: str, args: Sequence[str] = (), *, timeout: float = 60.0) -> GuestResult:
        assert (script, tuple(args)) == (STATUS_POLL_SCRIPT, ())
        self.timeouts.append(timeout)
        self.clock.now += self.clock.poll_seconds
        response = self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]
        if isinstance(response, Exception):
            raise response
        return response


def wait(responses: Sequence[GuestResult | Exception], deadline: float = 100.0) -> Any:
    clock = Clock()
    poller = Poller(clock, responses)
    observation = wait_terminal(poller, deadline=deadline, clock=clock, sleep=clock.sleep)
    return observation, poller, clock


# ----------------------------------------------------------------------------------------------------
# wait_terminal


@pytest.mark.parametrize(
    ("response", "state", "reason"),
    [
        (status("done"), "done", "cloud-init finished: done"),
        (status("done", "degraded done"), "degraded", "cloud-init finished: degraded done"),
        (status("error"), "error", "cloud-init finished: error"),
        (status("error", "degraded error"), "error", "cloud-init finished: degraded error"),
        (status("disabled"), "disabled", "cloud-init finished: disabled"),
    ],
)
def test_terminal_states_are_preserved(response: GuestResult, state: str, reason: str) -> None:
    observation, _, clock = wait([response])

    assert observation.error is None
    assert observation.status.model_dump() == {
        "state": state,
        "polls": 1,
        "reason": reason,
        "format": "json",
        "status": json.loads(response.stdout)["status"],
        "extended_status": json.loads(response.stdout)["extended_status"],
        "datasource": "nocloud",
        "boot_status_code": "enabled-by-generator",
        "errors": 0,
        "recoverable_errors": 0,
    }
    assert clock.sleeps == []


def test_polls_with_bounded_backoff_until_terminal() -> None:
    running = status("running")
    observation, poller, clock = wait([running] * 6 + [status("done")])

    assert observation.status.state == "done"
    assert observation.status.polls == 7
    assert clock.sleeps == [1.0, 2.0, 4.0, 5.0, 5.0, 5.0]
    assert poller.timeouts[0] == 30.0


def test_counts_errors_and_recoverable_errors() -> None:
    response = status(
        "done",
        "degraded done",
        errors=["a", "b"],
        recoverable_errors={"WARNING": ["w1", "w2"], "DEPRECATED": ["d"]},
    )
    observation, _, _ = wait([response])

    assert (observation.status.errors, observation.status.recoverable_errors) == (2, 3)


def test_deadline_ends_the_wait_as_timeout_keeping_the_last_status() -> None:
    observation, poller, clock = wait([status("running", "running")], deadline=10.0)

    assert observation.status.state == "timeout"
    assert observation.status.status == "running"
    assert observation.status.reason == (
        "cloud-init did not reach a terminal state before the time limit"
    )
    assert clock.now >= 10.0
    # No poll asks for more time than is left.
    assert all(timeout <= 10.0 for timeout in poller.timeouts)


def test_a_refused_poll_means_the_run_deadline_passed() -> None:
    observation, _, _ = wait([ProcessTimeoutError("the run deadline has passed")])

    assert (observation.status.state, observation.status.polls) == ("timeout", 0)
    assert observation.status.status is None


def test_a_poll_that_times_out_is_retried() -> None:
    stopped = CommandResult(("ssh",), -15, b"", b"", 30.0, timed_out=True)
    observation, _, _ = wait([ProcessTimeoutError(result=stopped), status("done")])

    assert (observation.status.state, observation.status.polls) == ("done", 2)


def test_transport_loss_is_reported_with_its_error() -> None:
    error = SshTransportError("SSH transport failed during guest command")
    observation, _, _ = wait([status("running"), error])

    assert observation.status.state == "transport-unavailable"
    assert observation.status.reason == (
        "SSH transport lost: SSH transport failed during guest command"
    )
    assert observation.error is error


@pytest.mark.parametrize(
    ("response", "reason", "format_"),
    [
        (guest(3), "cloud-init is not installed", None),
        (guest(1, stderr=b"boom\n"), "cloud-init status failed: boom", None),
        (guest(stdout=b"{not json"), "could not parse the cloud-init status JSON", "json"),
        (guest(stdout=b"[1, 2]"), "could not parse the cloud-init status JSON", "json"),
        (
            guest(stdout=b"text\nusage: cloud-init\n"),
            "could not parse the plain cloud-init status output",
            "text",
        ),
    ],
)
def test_missing_or_malformed_status_is_unavailable(
    response: GuestResult, reason: str, format_: str | None
) -> None:
    observation, _, _ = wait([response])

    assert (observation.status.state, observation.status.reason) == ("unavailable", reason)
    assert observation.status.format == format_


def test_older_plain_text_status_is_understood() -> None:
    observation, _, _ = wait([guest(stdout=b"text\n\nstatus: done\n")])

    assert (observation.status.state, observation.status.format) == ("done", "text")
    assert observation.status.extended_status is None


def test_plain_text_running_keeps_polling() -> None:
    observation, _, _ = wait(
        [guest(stdout=b"text\nstatus: running\n"), guest(stdout=b"text\nstatus: error\n")]
    )

    assert (observation.status.state, observation.status.polls) == ("error", 2)


# ----------------------------------------------------------------------------------------------------
# collect


class Session:
    """A guest session with one response per script, recording every call."""

    def __init__(self, overrides: dict[str, GuestResult | Exception] | None = None) -> None:
        self.responses: dict[str, GuestResult | Exception] = {
            QUERY_SCRIPT: guest(stdout=f'{{"platform": "nocloud", "token": "{SECRET}"}}\n'.encode()),
            ANALYZE_SCRIPT: guest(stdout=json.dumps(ANALYZE_EVENTS).encode()),
            JOURNAL_SCRIPT: guest(stdout=f"[ 5.0] cloud-init[1]: TOKEN={SECRET}\n".encode()),
            LOG_ARCHIVE_SCRIPT: guest(stdout=b"/tmp/tmp.abc/logs.tar.gz\n"),
            "copy:/var/log/cloud-init.log": guest(),
            "copy:/var/log/cloud-init-output.log": guest(),
            "copy:/tmp/tmp.abc/logs.tar.gz": guest(),
            **(overrides or {}),
        }
        self.calls: list[tuple[str, tuple[str, ...]]] = []

    def _respond(self, key: str) -> GuestResult:
        response = self.responses.get(key, guest())
        if isinstance(response, Exception):
            raise response
        return response

    def execute(self, script: str, args: Sequence[str] = (), *, timeout: float = 60.0) -> GuestResult:
        self.calls.append((script, tuple(args)))
        return self._respond(script)

    def copy_from(self, remote: str, local: str | Path, *, timeout: float = 60.0) -> GuestResult:
        self.calls.append(("copy", (remote,)))
        result = self._respond(f"copy:{remote}")
        if result.exit_status == 0:
            content = (
                b"\x1f\x8b archive " + SECRET.encode()
                if remote.endswith(".gz")
                else (f"{remote}: TOKEN={SECRET}\n".encode())
            )
            Path(local).write_bytes(content)
        return result


@pytest.fixture
def redactor() -> Redactor:
    redactor = Redactor()
    redactor.register(SECRET)
    return redactor


@pytest.fixture
def workspace(tmp_path: Path, redactor: Redactor) -> RunWorkspace:
    return RunWorkspace.create(tmp_path / "runs", redactor=redactor)


DONE = CloudInitStatus(state="done", polls=1, reason="cloud-init finished: done", status="done")


def run_collect(
    workspace: RunWorkspace, session: Session, *, archive: bool = False, final: Any = DONE
) -> Any:
    return collect(
        session, workspace, "boots/001-boot", status=final, include_archive=archive, timeout=9
    )


def test_collects_every_diagnostic_redacted(workspace: RunWorkspace) -> None:
    collected = run_collect(workspace, Session())

    assert [entry.model_dump(exclude_none=True) for entry in collected.entries] == [
        {
            "name": "cloud-init",
            "status": "collected",
            "path": "boots/001-boot/cloud-init.log",
            "retention": "durable",
        },
        {
            "name": "cloud-init-output",
            "status": "collected",
            "path": "boots/001-boot/cloud-init-output.log",
            "retention": "durable",
        },
        {
            "name": "cloud-init-status",
            "status": "collected",
            "path": "boots/001-boot/cloud-init-status.json",
            "retention": "durable",
        },
        {
            "name": "cloud-init-query",
            "status": "collected",
            "path": "boots/001-boot/cloud-init-query.json",
            "retention": "durable",
        },
        {
            "name": "cloud-init-analyze",
            "status": "collected",
            "path": "boots/001-boot/cloud-init-analyze.json",
            "retention": "durable",
        },
        {
            "name": "journal",
            "status": "collected",
            "path": "boots/001-boot/journal.log",
            "retention": "durable",
        },
    ]
    assert collected.warnings == []
    for path in workspace.path.rglob("*"):
        if path.is_file():
            assert SECRET not in path.read_text(errors="replace")
    query = (workspace.path / "boots/001-boot/cloud-init-query.json").read_text()
    assert json.loads(query) == {"platform": "nocloud", "token": REDACTED}
    saved = json.loads((workspace.path / "boots/001-boot/cloud-init-status.json").read_text())
    assert saved["state"] == "done"
    assert [metric.name for metric in collected.timings] == [
        "cloud-init",
        "init-local",
        "modules-final",
        "modules-final/config-scripts-user",
    ]
    assert list(workspace.transient_dir.iterdir()) == []


@pytest.mark.parametrize(
    ("response", "status_", "reason"),
    [
        (
            guest(2, stderr=b"usage: cloud-init"),
            "unavailable",
            "the guest's cloud-init or tools do not provide this command",
        ),
        (guest(3), "unavailable", "the guest's cloud-init or tools do not provide this command"),
        (guest(4), "unavailable", "sudo -n is not available for the SSH user"),
        (guest(1, stderr=b"permission denied\n"), "failed", "permission denied"),
        (guest(1), "failed", "exit status 1"),
        (
            guest(stdout=b"x", stdout_dropped_bytes=10),
            "failed",
            "output was longer than the capture limit (10 bytes lost)",
        ),
        (SshTransportError("connection reset"), "failed", "connection reset"),
        (ProcessTimeoutError("guest command timed out"), "failed", "guest command timed out"),
    ],
)
@pytest.mark.parametrize(
    ("script", "name"),
    [
        (QUERY_SCRIPT, "cloud-init-query"),
        (ANALYZE_SCRIPT, "cloud-init-analyze"),
        (JOURNAL_SCRIPT, "journal"),
    ],
)
def test_each_unusable_diagnostic_is_recorded_and_the_rest_still_collected(
    workspace: RunWorkspace,
    script: str,
    name: str,
    response: GuestResult | Exception,
    status_: str,
    reason: str,
) -> None:
    collected = run_collect(workspace, Session({script: response}))

    entries = {entry.name: entry for entry in collected.entries}
    assert (entries[name].status, entries[name].reason, entries[name].path) == (status_, reason, None)
    assert [entry.status for entry in collected.entries].count("collected") == 5
    if name == "cloud-init-analyze":
        assert collected.timings == []


def test_malformed_analyze_dump_is_failed_and_gives_no_timings(workspace: RunWorkspace) -> None:
    collected = run_collect(workspace, Session({ANALYZE_SCRIPT: guest(stdout=b"{}")}))

    analyze = next(entry for entry in collected.entries if entry.name == "cloud-init-analyze")
    assert (analyze.status, analyze.reason) == ("failed", "could not parse the analyze dump")
    assert collected.timings == []


def test_log_copy_failures_become_warnings(workspace: RunWorkspace) -> None:
    session = Session(
        {
            "copy:/var/log/cloud-init.log": guest(1, stderr=b"No such file\n"),
            "copy:/var/log/cloud-init-output.log": SshTransportError("connection reset"),
        }
    )

    collected = run_collect(workspace, session)

    assert collected.warnings == [
        "could not collect /var/log/cloud-init.log: No such file",
        "could not collect /var/log/cloud-init-output.log: connection reset",
    ]
    assert [entry.status for entry in collected.entries[:2]] == ["failed", "failed"]


def test_an_unobserved_status_is_unavailable(workspace: RunWorkspace) -> None:
    collected = run_collect(workspace, Session(), final=None)

    entry = next(entry for entry in collected.entries if entry.name == "cloud-init-status")
    assert (entry.status, entry.reason) == ("unavailable", "cloud-init was not observed")


def test_log_archive_is_opt_in(workspace: RunWorkspace) -> None:
    session = Session()

    collected = run_collect(workspace, session)

    assert LOG_ARCHIVE_SCRIPT not in [call[0] for call in session.calls]
    assert "cloud-init-logs" not in [entry.name for entry in collected.entries]


def test_log_archive_is_kept_raw_as_a_sensitive_artifact(workspace: RunWorkspace) -> None:
    session = Session()

    collected = run_collect(workspace, session, archive=True)

    entry = collected.entries[-1]
    assert entry.model_dump(exclude_none=True) == {
        "name": "cloud-init-logs",
        "status": "collected",
        "path": "boots/001-boot/cloud-init-logs.tar.gz",
        "retention": "sensitive",
    }
    archive = workspace.path / "boots/001-boot/cloud-init-logs.tar.gz"
    assert archive.read_bytes() == b"\x1f\x8b archive " + SECRET.encode()  # never scanned
    assert workspace.sensitive_artifacts == ("boots/001-boot/cloud-init-logs.tar.gz",)
    # The guest copy is removed afterwards.
    assert session.calls[-1] == (
        'rm -rf -- "$(dirname -- "$1")"\n',
        ("/tmp/tmp.abc/logs.tar.gz",),
    )
    workspace.apply_retention(keep_sensitive=False)
    assert not archive.exists()


@pytest.mark.parametrize(
    ("override", "reason"),
    [
        ({LOG_ARCHIVE_SCRIPT: guest(5)}, "exit status 5"),
        ({LOG_ARCHIVE_SCRIPT: guest(stdout=b"\n")}, "the guest did not name the archive"),
        ({"copy:/tmp/tmp.abc/logs.tar.gz": guest(1, stderr=b"scp: gone\n")}, "scp: gone"),
        ({"copy:/tmp/tmp.abc/logs.tar.gz": SshTransportError("reset")}, "reset"),
    ],
)
def test_log_archive_failures_are_recorded(
    workspace: RunWorkspace, override: dict[str, Any], reason: str
) -> None:
    collected = run_collect(workspace, Session(override), archive=True)

    assert (collected.entries[-1].status, collected.entries[-1].reason) == ("failed", reason)
    assert workspace.sensitive_artifacts == ()


# ----------------------------------------------------------------------------------------------------
# parse_timings


def event(name: str, kind: str, at: float, **extra: Any) -> dict[str, Any]:
    return {"name": name, "event_type": kind, "timestamp": at, "origin": "cloudinit", **extra}


def test_timings_pair_starts_with_finishes_and_classify_names() -> None:
    events = [
        event("init-local", "start", 100.0),
        event("init-local/search-NoCloud", "start", 100.1),
        event("init-local/search-NoCloud", "finish", 100.4, result="SUCCESS"),
        event("init-local", "finish", 100.5, result="SUCCESS"),
        event("init-network", "start", 101.0),
        event("init-network/config-ssh", "start", 101.2),
        event("init-network/config-ssh", "finish", 101.7, result="SUCCESS"),
        event("init-network", "finish", 102.0, result="FAIL"),
    ]

    assert parse_timings(events) == [
        TimingMetric(name="cloud-init", kind="total", seconds=2.0),
        TimingMetric(name="init-local", kind="stage", seconds=0.5, result="SUCCESS"),
        TimingMetric(name="init-local/search-NoCloud", kind="event", seconds=0.3, result="SUCCESS"),
        TimingMetric(name="init-network", kind="stage", seconds=1.0, result="FAIL"),
        TimingMetric(name="init-network/config-ssh", kind="module", seconds=0.5, result="SUCCESS"),
    ]


def test_timings_use_only_the_last_boot_in_the_log() -> None:
    events = [
        event("init-local", "start", 10.0),
        event("init-local", "finish", 19.0),
        event("init-local", "start", 500.0),
        event("init-local", "finish", 500.25),
    ]

    assert parse_timings(events) == [
        TimingMetric(name="cloud-init", kind="total", seconds=0.25),
        TimingMetric(name="init-local", kind="stage", seconds=0.25),
    ]


@pytest.mark.parametrize(
    "events",
    [
        {"not": "a list"},
        [],
        [event("init-local", "finish", 1.0)],
        [event("init-local", "start", 1.0)],
        ["text", 3, None, {"name": 1}, event("x", "start", True), event("x", "middle", 1.0)],
    ],
)
def test_unusable_events_give_no_timings(events: Any) -> None:
    assert parse_timings(events) == []


# ----------------------------------------------------------------------------------------------------
# Report and coordinator


def test_report_carries_cloud_init_timings_and_diagnostics(
    tmp_path: Path, scenario: LoadedScenario
) -> None:
    harness = Harness(tmp_path)

    harness.run(scenario)

    boot = harness.report()["boots"][0]
    assert (boot["cloud_init"]["state"], boot["cloud_init"]["polls"]) == ("done", 1)
    assert [metric["name"] for metric in boot["timings"]] == [
        "cloud-init",
        "init-local",
        "modules-final",
        "modules-final/config-scripts-user",
    ]
    assert boot["timings"][0] == {
        "name": "cloud-init",
        "kind": "total",
        "seconds": 3.0,
        "result": None,
    }
    assert [entry["status"] for entry in boot["diagnostics"]] == ["collected"] * 6
    BootResult.model_validate(boot)


def test_transport_loss_while_waiting_is_an_ssh_failure_with_its_state(
    tmp_path: Path, scenario: LoadedScenario
) -> None:
    harness = Harness(tmp_path, fail={"cloud-init": SshTransportError("connection reset")})

    result = harness.run(scenario)

    assert result.exit_code == ExitCode.SSH
    assert harness.report()["boots"][0]["cloud_init"]["state"] == "transport-unavailable"


def test_timeout_while_waiting_records_the_timeout_state(
    tmp_path: Path, scenario: LoadedScenario
) -> None:
    harness = Harness(tmp_path, fail={"cloud-init": ProcessTimeoutError()})

    result = harness.run(scenario)

    assert result.exit_code == ExitCode.TIMEOUT
    assert harness.report()["boots"][0]["cloud_init"]["state"] == "timeout"


@pytest.mark.parametrize(("keep", "kept"), [(False, False), (True, True)])
def test_coordinator_fetches_the_archive_only_when_asked_and_retention_decides(
    tmp_path: Path, scenario: LoadedScenario, keep: bool, kept: bool
) -> None:
    from cloud_boot.artifacts import RetentionPolicy

    harness = Harness(tmp_path)
    coordinator = RunCoordinator(
        harness.dependencies(), log_archive=True, retention=RetentionPolicy(retain_sensitive=keep)
    )

    coordinator.run(scenario)

    assert "diag:archive" in harness.events
    assert harness.workspace is not None
    archive = harness.workspace.path / "boots/001-boot/cloud-init-logs.tar.gz"
    assert archive.exists() is kept
    diagnostics = harness.report()["boots"][0]["diagnostics"]
    assert diagnostics[-1]["retention"] == "sensitive"


@pytest.mark.parametrize(("argv", "wanted"), [([], False), (["--collect-log-archive"], True)])
def test_cli_flag_reaches_the_runner(tmp_path: Path, argv: list[str], wanted: bool) -> None:
    from coordinator_fakes import SCENARIO

    from cloud_boot.cli import main
    from cloud_boot.coordinator import RunResult

    source = tmp_path / "s.yaml"
    source.write_text(SCENARIO)
    seen: list[bool] = []

    def factory(_progress: Any, _environ: Any, context: Any) -> Any:
        seen.append(context.log_archive)

        class Runner:
            def run(self, loaded: LoadedScenario) -> RunResult:
                return RunResult(0, "passed", None, None, None)

        return Runner()

    code = main(
        ["run", str(source), *argv],
        stdout=io.StringIO(),
        stderr=io.StringIO(),
        environ={"HOME": "/nonexistent"},
        runner_factory=factory,
    )

    assert (code, seen) == (0, [wanted])
