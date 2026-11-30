"""Unit tests for cancellation and Unix signal behavior.

Coordinator tests inject signals into the cancellation token from the fake host's steps, the
way the real handler records them. Process tests stop real `sh` process groups, and one test
sends a real SIGTERM to a child Python running the CLI.
"""

from __future__ import annotations

import dataclasses
import io
import json
import os
import signal
import subprocess
import sys
import textwrap
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, ClassVar

import pytest
from test_coordinator_cli import SCENARIO, Harness

from cloud_boot.cli import RunContext, _RedactingStream, main
from cloud_boot.coordinator import RunCoordinator, RunResult
from cloud_boot.errors import ErrorPhase, ExitCode
from cloud_boot.image_store import ImageStore
from cloud_boot.process import (
    CancellationToken,
    CancelledError,
    CommandResult,
    CommandRunner,
    CommandSpec,
)
from cloud_boot.redact import Redactor
from cloud_boot.report import RunReportV1, RunState
from cloud_boot.scenario import LoadedScenario, load_scenario
from cloud_boot.vm import DEFAULT_TERMINATION_SECONDS, StopReason, StopResult, VmHandle, VmLaunchSpec

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def scenario(tmp_path: Path) -> LoadedScenario:
    path = tmp_path / "basic-boot.yaml"
    path.write_text(SCENARIO)
    return load_scenario(path)


def later(seconds: float, action: Callable[[], object]) -> threading.Timer:
    timer = threading.Timer(seconds, action)
    timer.start()
    return timer


def gone(pid: int, within: float = 3.0) -> bool:
    """Whether `pid` disappears (or is only a zombie) within `within` seconds."""
    end = time.monotonic() + within
    while time.monotonic() < end:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        stat = Path(f"/proc/{pid}/stat")
        if stat.exists() and stat.read_text().split(")")[-1].split()[0] == "Z":
            return True
        time.sleep(0.02)
    return False


# ----------------------------------------------------------------------------------------------------
# Token and error


def test_first_signal_stops_work_but_not_cleanup_and_a_second_escalates() -> None:
    token = CancellationToken()
    assert (token.requested, token.should_abort, token.signum) == (False, False, None)

    token.request(signal.SIGTERM)
    assert (token.requested, token.escalated, token.should_abort) == (True, False, True)

    token.enter_cleanup()
    assert token.should_abort is False  # Cleanup must be able to finish.

    token.request(signal.SIGINT)
    assert (token.escalated, token.should_abort) == (True, True)
    assert token.signum == signal.SIGTERM  # The first signal decides the exit code.


@pytest.mark.parametrize(
    ("signum", "exit_code", "name"),
    [
        (signal.SIGHUP, ExitCode.SIGHUP, "SIGHUP"),
        (signal.SIGINT, ExitCode.SIGINT, "SIGINT"),
        (signal.SIGTERM, ExitCode.SIGTERM, "SIGTERM"),
    ],
)
def test_cancellation_exits_128_plus_the_signal(signum: int, exit_code: int, name: str) -> None:
    error = CancelledError(signum)

    assert error.exit_code == exit_code
    assert error.phase == ErrorPhase.INTERRUPT
    assert error.message == f"interrupted by {name}"


def test_cancellable_sleep_returns_early() -> None:
    token = CancellationToken()
    later(0.1, lambda: token.request(signal.SIGINT))
    started = time.monotonic()

    token.sleep(10)

    assert time.monotonic() - started < 2


# ----------------------------------------------------------------------------------------------------
# Command runner


def test_waiting_command_stops_its_whole_group_and_raises() -> None:
    token = CancellationToken()
    runner = CommandRunner(cancellation=token)
    # The shell prints a grandchild's PID, then waits on it: both must be stopped.
    spec = CommandSpec(argv=("sh", "-c", "sleep 30 & echo $!; wait"))
    later(0.3, lambda: token.request(signal.SIGTERM))
    started = time.monotonic()

    with pytest.raises(CancelledError) as caught:
        runner.run(spec, timeout=60)

    assert time.monotonic() - started < 10
    assert caught.value.exit_code == ExitCode.SIGTERM
    assert caught.value.result is not None
    grandchild = int(caught.value.result.stdout.split()[0])
    assert gone(grandchild)
    assert gone(int(caught.value.context["pid"]))  # type: ignore[call-overload]


def test_no_command_starts_once_the_run_is_stopping() -> None:
    token = CancellationToken()
    token.request(signal.SIGINT)
    started: list[Any] = []

    def popen(*args: Any, **kwargs: Any) -> Any:
        started.append(args)
        raise AssertionError("must not start")

    with pytest.raises(CancelledError):
        CommandRunner(cancellation=token, popen_factory=popen).run(CommandSpec(("true",)))
    assert started == []


def test_cleanup_commands_run_after_a_first_signal_but_a_second_aborts_them() -> None:
    token = CancellationToken()
    runner = CommandRunner(cancellation=token)
    token.request(signal.SIGINT)
    token.enter_cleanup()

    assert runner.run(CommandSpec(("true",)), timeout=10).returncode == 0

    later(0.3, lambda: token.request(signal.SIGINT))
    with pytest.raises(CancelledError):
        runner.run(CommandSpec(("sleep", "30")), timeout=60)


def test_stopping_a_process_is_never_cancelled() -> None:
    token = CancellationToken()
    process = CommandRunner(cancellation=token).start(CommandSpec(("sleep", "30")))
    token.request(signal.SIGINT)
    token.request(signal.SIGINT)

    result = process.stop(timeout=5)

    assert result.returncode == -signal.SIGTERM


# ----------------------------------------------------------------------------------------------------
# Image download


class EndlessResponse(io.RawIOBase):
    """A slow body that never ends, as a stalled mirror would send."""

    status = 200
    headers: ClassVar[dict[str, str]] = {}

    def read(self, size: int = -1) -> bytes:
        time.sleep(0.02)
        return b"0" * 64


def test_a_signal_stops_an_image_download(tmp_path: Path) -> None:
    keyring = tmp_path / "trusted.gpg"
    keyring.touch()
    token = CancellationToken()
    store = ImageStore(
        tmp_path / "cache",
        downloader=lambda _url: EndlessResponse(),  # type: ignore[arg-type,return-value]
        trusted_keyring=keyring,
        cancellation=token,
        # Bounds the test: if the signal were ignored, this would end in a timeout instead.
        resolve_timeout_seconds=5,
    )
    later(0.3, lambda: token.request(signal.SIGINT))
    started = time.monotonic()

    with pytest.raises(CancelledError):
        store.resolve()

    assert time.monotonic() - started < 3
    assert not list((tmp_path / "cache").glob(".partial-*"))


def test_image_store_uses_the_runners_token_by_default(tmp_path: Path) -> None:
    token = CancellationToken()
    token.request(signal.SIGTERM)
    called: list[str] = []
    store = ImageStore(
        tmp_path / "cache",
        downloader=lambda url: called.append(url),  # type: ignore[arg-type,return-value]
        command_runner=CommandRunner(cancellation=token),
    )

    with pytest.raises(CancelledError):
        store.resolve()
    assert called == []


# ----------------------------------------------------------------------------------------------------
# Coordinator


class SignalledProcess:
    """Stands in for QEMU's process; records the signals the escalation watcher sends."""

    sink_failures = ()

    def __init__(self) -> None:
        self.signals: list[str] = []

    def terminate(self) -> None:
        self.signals.append("term")

    def kill(self) -> None:
        self.signals.append("kill")


class SignallingHarness(Harness):
    """A fake host that delivers signals from inside chosen steps, as a user would."""

    def __init__(self, tmp_path: Path, deliver: dict[str, list[int]], **kwargs: Any) -> None:
        super().__init__(tmp_path, **kwargs)
        self.token = CancellationToken()
        self.deliver = deliver
        self.process = SignalledProcess()

    def _step(self, name: str) -> None:
        # Guest commands go through the command runner in production, which refuses to run
        # them once the token says to stop; the fake does the same.
        if name.startswith(("copy:", "shutdown", "assert:", "cloud-init")):
            self.token.raise_if_aborted()
        super()._step(name)
        for signum in self.deliver.get(name, []):
            self.token.request(signum)

    def start(self, spec: VmLaunchSpec) -> VmHandle:
        handle = super().start(spec)
        return dataclasses.replace(handle, process=self.process)  # type: ignore[arg-type]

    def run(self, loaded: LoadedScenario) -> RunResult:
        return RunCoordinator(self.dependencies(), cancellation=self.token).run(loaded)


def report(harness: Harness) -> RunReportV1:
    assert harness.workspace is not None
    return RunReportV1.model_validate_json((harness.workspace.path / "report.json").read_text())


def events(harness: Harness) -> list[dict[str, Any]]:
    assert harness.workspace is not None
    text = (harness.workspace.path / "events.ndjson").read_text()
    return [json.loads(line) for line in text.splitlines()]


@pytest.mark.parametrize(
    ("signum", "exit_code"),
    [(signal.SIGINT, 130), (signal.SIGTERM, 143), (signal.SIGHUP, 129)],
)
def test_first_signal_checkpoints_cleans_up_in_order_and_exits_with_its_code(
    tmp_path: Path, scenario: LoadedScenario, signum: int, exit_code: int
) -> None:
    harness = SignallingHarness(tmp_path, {"wait_ready": [signum]})

    result = harness.run(scenario)

    assert result.exit_code == exit_code
    # The run stopped after SSH became ready and cleaned up in the ordinary order.
    assert harness.events[harness.events.index("wait_ready") :] == [
        "wait_ready",
        "copy:cloud-init.log",
        "copy:cloud-init-output.log",
        "shutdown",
        "stop",
        "destroy",
    ]
    final = report(harness)
    assert final.warnings == []  # Cleanup was not cut short by the first signal.
    collected = {ref.path for ref in final.artifacts}
    assert {"boots/001-boot/cloud-init.log", "boots/001-boot/cloud-init-output.log"} <= collected
    assert (final.state, final.exit_code) == (RunState.INTERRUPTED, exit_code)
    assert final.failure is not None
    assert final.failure.code == "interrupted"
    states = [event["state"] for event in events(harness)]
    assert states[-4:] == ["ssh_ready", "collecting", "stopping", "interrupted"]
    assert all(a.status == "blocked" for a in final.boots[0].assertions)


def test_a_signal_during_cleanup_does_not_cut_cleanup_short(
    tmp_path: Path, scenario: LoadedScenario
) -> None:
    harness = SignallingHarness(tmp_path, {"copy:cloud-init.log": [signal.SIGINT]})

    result = harness.run(scenario)

    assert result.exit_code == ExitCode.SIGINT
    assert harness.events[-4:] == ["copy:cloud-init-output.log", "shutdown", "stop", "destroy"]
    # The main phase had finished, so its assertions keep their real results.
    assert [a.status for a in report(harness).boots[0].assertions] == ["passed"] * 3


def test_second_signal_skips_guest_shutdown_and_stops_qemu_at_once(
    tmp_path: Path, scenario: LoadedScenario
) -> None:
    harness = SignallingHarness(tmp_path, {"wait_ready": [signal.SIGTERM, signal.SIGINT]})

    result = harness.run(scenario)

    assert result.exit_code == ExitCode.SIGTERM  # The first signal decides the code.
    after_ready = harness.events[harness.events.index("wait_ready") + 1 :]
    assert after_ready == ["stop", "destroy"]
    assert harness.stop_budget == pytest.approx(DEFAULT_TERMINATION_SECONDS)
    final = report(harness)
    assert "second termination signal" in " ".join(final.warnings)
    assert final.state == RunState.INTERRUPTED


class SlowShutdownHarness(SignallingHarness):
    """QEMU waits for a guest that never powers off, until the watcher signals it."""

    def stop(self, handle: VmHandle, *, deadline: float) -> StopResult:
        self.events.append("stop")
        self.token.request(signal.SIGINT)  # The second signal arrives mid-wait.
        end = time.monotonic() + 5
        while not self.process.signals and time.monotonic() < end:
            time.sleep(0.01)
        result = CommandResult(handle.argv, 0, b"", b"", 1.0)
        return StopResult(StopReason.EXITED, result)


def test_second_signal_while_waiting_for_the_guest_signals_the_qemu_group(
    tmp_path: Path, scenario: LoadedScenario
) -> None:
    harness = SlowShutdownHarness(tmp_path, {"shutdown": [signal.SIGINT]})
    started = time.monotonic()

    result = harness.run(scenario)

    assert time.monotonic() - started < 4
    assert harness.process.signals == ["term"]
    assert result.exit_code == ExitCode.SIGINT
    assert report(harness).boots[0].stop_reason == StopReason.TERMINATED


def test_second_signal_during_the_shutdown_request_is_noted_and_skips_the_wait(
    tmp_path: Path, scenario: LoadedScenario
) -> None:
    # Both signals arrive while the power-off request is still running.
    harness = SignallingHarness(tmp_path, {"copy:cloud-init-output.log": [signal.SIGINT]})
    harness.deliver["shutdown"] = [signal.SIGINT]

    harness.run(scenario)

    assert harness.stop_budget == pytest.approx(DEFAULT_TERMINATION_SECONDS)
    assert any("second termination signal" in w for w in report(harness).warnings)


def test_a_broken_progress_pipe_never_skips_stopping_qemu(
    tmp_path: Path, scenario: LoadedScenario
) -> None:
    harness = Harness(tmp_path)
    messages: list[str] = []

    def progress(phase: str, message: str) -> None:
        messages.append(phase)
        if phase == "shutdown":
            raise BrokenPipeError("stderr closed")

    result = RunCoordinator(harness.dependencies(), progress=progress).run(scenario)

    assert result.exit_code == 0
    assert harness.events[-2:] == ["stop", "destroy"]
    assert messages[-1] == "shutdown"  # Progress stopped at the first failure.


# ----------------------------------------------------------------------------------------------------
# CLI


def cli_with(runner_run: Callable[[RunContext], RunResult], tmp_path: Path) -> int:
    scenario = tmp_path / "basic-boot.yaml"
    scenario.write_text(SCENARIO)

    class Runner:
        def __init__(self, context: RunContext) -> None:
            self.context = context

        def run(self, _loaded: LoadedScenario) -> RunResult:
            return runner_run(self.context)

    return main(
        ["run", str(scenario)],
        stdout=io.StringIO(),
        stderr=io.StringIO(),
        environ={"HOME": "/nonexistent"},
        runner_factory=lambda _progress, _environ, context: Runner(context),
    )


def test_handlers_only_record_and_are_restored_after_the_run(tmp_path: Path) -> None:
    before = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}
    seen: dict[str, Any] = {}

    def run(context: RunContext) -> RunResult:
        signal.raise_signal(signal.SIGINT)  # Would raise KeyboardInterrupt with Python's handler.
        signal.raise_signal(signal.SIGTERM)  # Would kill the test process by default.
        seen["signals"] = list(context.cancellation._signals)
        return RunResult(0, "passed", None, None, None)

    assert cli_with(run, tmp_path) == 0
    assert seen["signals"] == [signal.SIGINT, signal.SIGTERM]
    assert {s: signal.getsignal(s) for s in before} == before


def test_an_ignored_sighup_and_python_sigpipe_disposition_are_left_alone(tmp_path: Path) -> None:
    original = signal.signal(signal.SIGHUP, signal.SIG_IGN)
    sigpipe = signal.getsignal(signal.SIGPIPE)
    seen: dict[str, Any] = {}

    def run(context: RunContext) -> RunResult:
        seen["sighup"] = signal.getsignal(signal.SIGHUP)
        seen["sigpipe"] = signal.getsignal(signal.SIGPIPE)
        signal.raise_signal(signal.SIGHUP)  # Ignored, as nohup intended.
        seen["recorded"] = context.cancellation.requested
        return RunResult(0, "passed", None, None, None)

    try:
        assert cli_with(run, tmp_path) == 0
        assert signal.getsignal(signal.SIGHUP) == signal.SIG_IGN
    finally:
        signal.signal(signal.SIGHUP, original)
    assert seen == {"sighup": signal.SIG_IGN, "sigpipe": sigpipe, "recorded": False}


class BrokenStream(io.StringIO):
    def write(self, text: str) -> int:
        raise BrokenPipeError("closed")


def test_broken_stdout_and_stderr_stop_output_but_not_the_run(tmp_path: Path) -> None:
    scenario = tmp_path / "basic-boot.yaml"
    scenario.write_text(SCENARIO)
    ran: list[bool] = []

    class Runner:
        def __init__(self, progress: Any) -> None:
            self.progress = progress

        def run(self, _loaded: LoadedScenario) -> RunResult:
            self.progress("boot", "starting QEMU")  # Must not raise into the run.
            ran.append(True)
            return RunResult(0, "passed", tmp_path, None, None)

    code = main(
        ["run", str(scenario)],
        stdout=BrokenStream(),
        stderr=BrokenStream(),
        environ={"HOME": "/nonexistent"},
        runner_factory=lambda progress, _environ, _context: Runner(progress),
    )

    assert (code, ran) == (0, [True])


def test_a_broken_real_pipe_is_redirected_so_the_exit_flush_cannot_fail() -> None:
    read_end, write_end = os.pipe()
    os.close(read_end)
    stream = os.fdopen(write_end, "w", buffering=1)
    wrapped = _RedactingStream(stream, Redactor())

    wrapped.write("first line\n")  # EPIPE: the descriptor now points at /dev/null.
    wrapped.write("dropped\n")
    stream.write("the interpreter's own flush at exit\n")
    stream.flush()  # Would raise BrokenPipeError without the redirect.
    stream.close()


def test_a_real_sigterm_ends_the_cli_with_143(tmp_path: Path) -> None:
    scenario = tmp_path / "basic-boot.yaml"
    scenario.write_text(SCENARIO)
    program = textwrap.dedent(
        f"""
        import sys, time
        from cloud_boot.cli import main
        from cloud_boot.coordinator import RunResult
        from cloud_boot.process import CancelledError

        class Runner:
            def __init__(self, context):
                self.token = context.cancellation
            def run(self, loaded):
                print("READY", file=sys.stderr, flush=True)
                while not self.token.requested:
                    time.sleep(0.01)
                error = CancelledError(self.token.signum)
                return RunResult(error.exit_code, "error", None, None, error)

        sys.exit(main(["run", {str(scenario)!r}],
                      runner_factory=lambda p, e, context: Runner(context)))
        """
    )
    child = subprocess.Popen(
        [sys.executable, "-c", program],
        stderr=subprocess.PIPE,
        text=True,
        cwd=REPO_ROOT,
        env={**os.environ, "HOME": str(tmp_path)},
    )
    assert child.stderr is not None
    assert child.stderr.readline().strip() == "READY"

    child.send_signal(signal.SIGTERM)

    assert child.wait(timeout=10) == ExitCode.SIGTERM
    assert "ERROR interrupt: interrupted by SIGTERM" in child.stderr.read()
