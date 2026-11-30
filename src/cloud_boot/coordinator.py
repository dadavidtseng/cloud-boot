# ----------------------------------------------------------------------------------------------------
# coordinator.py
# ----------------------------------------------------------------------------------------------------

"""Run coordinator: one scenario, one boot, one VM, one deterministic exit code.

`RunCoordinator` sequences a run through the ports in `RunDependencies`, so tests drive it with
fakes and `production_dependencies` wires the real image cache, QEMU, and SSH. Every resource
registers its cleanup as soon as it exists; cleanup always runs, and the report is written after
it, with the exit code the CLI returns.
"""

# ----------------------------------------------------------------------------------------------------
from __future__ import annotations

import contextlib
import functools
import json
import os
import shutil
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

from .artifacts import ArtifactError, RetentionPolicy, RunWorkspace, boot_directory
from .assertions import AssertionResult, all_required_passed, block_all, run_assertions
from .errors import CloudBootError, ErrorPhase, ExitCode
from .image_store import ImageStore, VerifiedImage
from .models import BootPlan, ImageSpec
from .process import (
    CancellationToken,
    CancelledError,
    Clock,
    CommandRunner,
    ProcessTimeoutError,
)
from .redact import Redactor
from .report import (
    REPORT_FILENAME,
    ArtifactReference,
    BootResult,
    FailureRecord,
    Outcome,
    RetentionRecord,
    RunReportV1,
    RunState,
    decide_outcome,
    image_identity,
    scenario_identity,
    seed_digests,
    terminal_state,
    write_report,
)
from .scenario import LoadedScenario
from .seed import SeedArtifact, build_seed
from .ssh import AccessIdentity, GuestResult, SshTransport, create_access_identity
from .vm import (
    DEFAULT_TERMINATION_SECONDS,
    DiskArtifact,
    QemuBackend,
    StopReason,
    StopResult,
    VmHandle,
    VmLaunchSpec,
)

# ----------------------------------------------------------------------------------------------------
__all__ = [
    "REQUIRED_TOOLS",
    "GuestSession",
    "HostUnavailableError",
    "ImageResolver",
    "RunCoordinator",
    "RunDependencies",
    "RunInterruptedError",
    "RunResult",
    "RunTimeoutError",
    "UnexpectedRunError",
    "VmBackend",
    "check_host",
    "default_artifact_root",
    "default_cache_dir",
    "production_dependencies",
]

# ----------------------------------------------------------------------------------------------------
REQUIRED_TOOLS = ("qemu-system-x86_64", "qemu-img", "ssh", "ssh-keygen")
KVM_DEVICE = Path("/dev/kvm")
# Fixed budgets outside the scenario timeout, so cleanup still runs after the run times out. The
# image download has its own budget in ImageStore.
PREPARATION_TIMEOUT_SECONDS = 60.0  # Each of the run key and the overlay.
COLLECTION_TIMEOUT_SECONDS = 30.0
SHUTDOWN_REQUEST_TIMEOUT_SECONDS = 30.0
STOP_TIMEOUT_SECONDS = 60.0
# After a second signal, how long QEMU gets after SIGTERM before SIGKILL.
ESCALATION_GRACE_SECONDS = 2.0
_ESCALATION_POLL_SECONDS = 0.05
# How much of a guest's stderr a collection warning keeps; a warning is one line in the report.
_WARNING_DETAIL_BYTES = 512
# `cloud-init status --wait` exits non-zero for error and degraded states, and the command is
# missing on an image without cloud-init; either way the assertions judge the result.
CLOUD_INIT_WAIT_SCRIPT = "cloud-init status --wait >/dev/null 2>&1\nexit 0\n"
COLLECTED_LOGS = (
    ("/var/log/cloud-init.log", "cloud-init.log"),
    ("/var/log/cloud-init-output.log", "cloud-init-output.log"),
)

type Progress = Callable[[str, str], None]
type WallClock = Callable[[], datetime]


# ----------------------------------------------------------------------------------------------------
class HostUnavailableError(CloudBootError):
    """A required host command or KVM access is missing."""

    def __init__(self, message: str, *, context: Mapping[str, object] | None = None) -> None:
        super().__init__(
            message,
            code="host-unavailable",
            phase=ErrorPhase.HOST,
            remediation=(
                "Install qemu-system-x86, qemu-utils, and openssh-client, and give your user "
                "read/write access to /dev/kvm (for example, add it to the kvm group and log in "
                "again)."
            ),
            context=context,
            exit_code=ExitCode.HOST_UNAVAILABLE,
        )


# ----------------------------------------------------------------------------------------------------
class RunTimeoutError(CloudBootError):
    """The run exceeded the scenario's time limit, in the phase it was in at the time."""

    def __init__(
        self, message: str, *, phase: ErrorPhase, context: Mapping[str, object] | None = None
    ) -> None:
        super().__init__(
            message,
            code="run-timeout",
            phase=phase,
            remediation="Raise the scenario's timeout_seconds or inspect the console log.",
            context=context,
            exit_code=ExitCode.TIMEOUT,
        )


# ----------------------------------------------------------------------------------------------------
class RunInterruptedError(CloudBootError):
    """The user interrupted the run; cleanup and the report still completed."""

    def __init__(self) -> None:
        super().__init__(
            "the run was interrupted",
            code="run-interrupted",
            phase=ErrorPhase.INTERRUPT,
            exit_code=ExitCode.SIGINT,
        )


# ----------------------------------------------------------------------------------------------------
class UnexpectedRunError(CloudBootError):
    """An unexpected exception, wrapped so the run still reports exit code 10."""

    def __init__(self, error: Exception) -> None:
        super().__init__(
            f"unexpected {type(error).__name__}: {error}",
            code="internal-error",
            phase=ErrorPhase.INTERNAL,
            remediation="Report this as a cloud-boot bug and attach the run directory.",
            exit_code=ExitCode.INTERNAL,
        )


# ----------------------------------------------------------------------------------------------------
class ImageResolver(Protocol):
    """Resolves the scenario's image to a verified local file (`ImageStore`); the first step."""

    def resolve(self, spec: ImageSpec | None = ..., *, deadline: float | None = ...) -> VerifiedImage:
        """Return a verified cached or freshly downloaded image."""
        ...


# ----------------------------------------------------------------------------------------------------
class VmBackend(Protocol):
    """Creates the overlay and starts and stops the guest (`QemuBackend`).

    `prepare` runs before boot, `start` boots the guest, and `stop` runs during cleanup.
    """

    def prepare(
        self, image: VerifiedImage, run_dir: str | Path, *, disk_gib: int, deadline: float
    ) -> DiskArtifact:
        """Create the run's overlay."""
        ...

    def start(self, spec: VmLaunchSpec) -> VmHandle:
        """Launch the guest."""
        ...

    def stop(self, handle: VmHandle, *, deadline: float) -> StopResult:
        """Stop the guest within the deadline."""
        ...


# ----------------------------------------------------------------------------------------------------
class GuestSession(Protocol):
    """Talks to the running guest (`SshTransport`), from SSH readiness to shutdown.

    Assertions get only the narrower `GuestTransport`, which can run scripts but not copy files
    or power the guest off.
    """

    def wait_ready(self, *, deadline: float) -> int:
        """Wait until the guest accepts commands."""
        ...

    def execute(self, script: str, args: Sequence[str] = ..., *, timeout: float = ...) -> GuestResult:
        """Run a fixed script in the guest."""
        ...

    def copy_from(self, remote: str, local: str | Path, *, timeout: float = ...) -> GuestResult:
        """Copy a guest file to the host."""
        ...

    def shutdown(self, *, timeout: float = ...) -> None:
        """Ask the guest to power off."""
        ...


# ----------------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class RunDependencies:
    """Every port the coordinator uses; production wiring and test fakes both fill this.

    Attributes:
        preflight: Checks host commands and KVM access.
        create_workspace: Allocates the run directory.
        image_store: Resolves the scenario's image.
        create_identity: `(run_dir, deadline)` to the run's SSH key pair.
        build_seed: `(plan, public_key, scenario_dir, output_dir)` to the seed media.
        vm_backend: Creates the overlay and starts and stops the guest.
        connect: `(identity, handle)` to a session with the running guest.
        clock: Monotonic clock for every deadline.
        wall_clock: Source of the report's timestamps.
    """

    preflight: Callable[[], None]
    create_workspace: Callable[[], RunWorkspace]
    image_store: ImageResolver
    create_identity: Callable[[Path, float], AccessIdentity]
    build_seed: Callable[[BootPlan, str, Path, Path], SeedArtifact]
    vm_backend: VmBackend
    connect: Callable[[AccessIdentity, VmHandle], GuestSession]
    clock: Clock = time.monotonic
    wall_clock: WallClock = field(default=lambda: datetime.now(UTC))


# ----------------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class RunResult:
    """What the CLI needs: the exit code, where evidence lives, and what went wrong.

    Attributes:
        exit_code: The process exit code.
        outcome: `passed`, `failed`, or `error`.
        run_dir: The run directory, or `None` if the run failed before creating it.
        report_path: The written report, or `None` if it was never written.
        failure: The error that ended the run, or `None`.
        assertions: Every assertion result, for the CLI's summary.
    """

    exit_code: int
    outcome: Outcome
    run_dir: Path | None
    report_path: Path | None
    failure: CloudBootError | None
    assertions: tuple[AssertionResult, ...] = ()


# ----------------------------------------------------------------------------------------------------
@dataclass(slots=True)
class _RunState:
    """What the run is and has learned so far, so a run that fails midway still reports it.

    The first four fields identify the run and never change; the rest grow as it proceeds.
    """

    loaded: LoadedScenario
    workspace: RunWorkspace
    started_at: datetime
    started: float
    lifecycle: RunState = RunState.CREATED
    image: VerifiedImage | None = None
    seed: SeedArtifact | None = None
    stop_reason: StopReason | None = None
    assertions: list[AssertionResult] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)


# ----------------------------------------------------------------------------------------------------
class _DeadlineSession:
    """Caps every guest command at the time left before the run deadline.

    Once the deadline has passed it refuses the command with a `ProcessTimeoutError` that has
    no `result`: `run_assertions` relies on that to block the remaining assertions instead of
    reporting them as timed out.
    """

    def __init__(self, session: GuestSession, deadline: float, clock: Clock) -> None:
        self._session = session
        self._deadline = deadline
        self._clock = clock

    def execute(self, script: str, args: Sequence[str] = (), *, timeout: float = 60.0) -> GuestResult:
        remaining = self._deadline - self._clock()
        if remaining <= 0:
            raise ProcessTimeoutError("the run deadline has passed")
        return self._session.execute(script, args, timeout=min(timeout, remaining))


# ----------------------------------------------------------------------------------------------------
def check_host(
    *,
    which: Callable[[str], str | None] = shutil.which,
    kvm_device: Path = KVM_DEVICE,
    access: Callable[[Path, int], bool] = os.access,
) -> None:
    """Check the commands and KVM access a run needs, reporting every problem at once.

    Whether KVM actually works is known only when QEMU starts; a failure there is a
    `VmLaunchError`.

    Raises:
        HostUnavailableError: If any command is missing or `/dev/kvm` is not usable.
    """
    problems: list[str] = []
    missing = [tool for tool in REQUIRED_TOOLS if which(tool) is None]
    if missing:
        problems.append(f"missing commands: {', '.join(missing)}")
    if not kvm_device.exists():
        problems.append(f"{kvm_device} does not exist, so KVM acceleration is unavailable")
    elif not access(kvm_device, os.R_OK | os.W_OK):
        problems.append(f"no read/write access to {kvm_device}")
    if problems:
        raise HostUnavailableError(
            "; ".join(problems), context={"missing_commands": missing, "kvm_device": str(kvm_device)}
        )


# ----------------------------------------------------------------------------------------------------
def default_cache_dir(environ: Mapping[str, str]) -> Path:
    """Return `$XDG_CACHE_HOME/cloud-boot`, falling back to `~/.cache/cloud-boot`."""
    return _xdg_base(environ, "XDG_CACHE_HOME", Path(".cache")) / "cloud-boot"


# ----------------------------------------------------------------------------------------------------
def default_artifact_root(environ: Mapping[str, str]) -> Path:
    """Return `$XDG_STATE_HOME/cloud-boot`, falling back to `~/.local/state/cloud-boot`."""
    return _xdg_base(environ, "XDG_STATE_HOME", Path(".local") / "state") / "cloud-boot"


# ----------------------------------------------------------------------------------------------------
def _xdg_base(environ: Mapping[str, str], variable: str, fallback: Path) -> Path:
    """Return the XDG base directory in `variable`, or `fallback` under the home directory.

    An empty or relative value is ignored, as the XDG specification requires.
    """
    value = environ.get(variable, "")
    if value and Path(value).is_absolute():
        return Path(value)
    return Path(environ.get("HOME") or Path.home()) / fallback


# ----------------------------------------------------------------------------------------------------
def production_dependencies(
    *,
    cache_dir: Path,
    artifact_root: Path,
    redactor: Redactor | None = None,
    cancellation: CancellationToken | None = None,
) -> RunDependencies:
    """Wire the real host adapters: image cache, QEMU, SSH, and the run workspace.

    Every adapter shares one `CommandRunner` and the default monotonic clock, which
    `QemuBackend` requires to measure its deadlines on the same timeline as its runner. The
    runner and the workspace share the run's one `redactor`, so live process output and every
    artifact are redacted before they are written. The runner, the image cache, and the SSH
    retry backoff share the run's `cancellation` token, so a termination signal stops every
    wait promptly.
    """
    host = CommandRunner(redactor=redactor, cancellation=cancellation)
    sleeper = cancellation.sleep if cancellation is not None else time.sleep
    return RunDependencies(
        preflight=check_host,
        create_workspace=lambda: RunWorkspace.create(artifact_root, redactor=redactor),
        image_store=ImageStore(cache_dir, command_runner=host),
        create_identity=lambda directory, deadline: create_access_identity(
            host, directory, deadline=deadline
        ),
        build_seed=lambda plan, key, scenario_dir, output_dir: build_seed(
            plan, ssh_public_key=key, scenario_dir=scenario_dir, output_dir=output_dir
        ),
        vm_backend=QemuBackend(host),
        connect=lambda identity, handle: SshTransport(
            host, identity, host=handle.ssh_host, port=handle.ssh_port, sleeper=sleeper
        ),
    )


# ----------------------------------------------------------------------------------------------------
class RunCoordinator:
    """Sequence one run and always finish with cleanup and a consistent report.

    Every acquired resource registers its cleanup at once; cleanups run in reverse order from a
    `finally` block. Each lifecycle transition appends an event and rewrites the report, so an
    interrupted run leaves its last state behind. The final report is written after cleanup and
    retention, so its warnings include cleanup problems, its artifact list matches what is left,
    and its exit code is the one the CLI returns.

    A termination signal recorded in `cancellation` stops the run at the next wait or step:
    cleanup then runs as usual and the run ends `interrupted` with exit code 128 plus the
    signal number. A second signal skips log collection and guest shutdown and stops the QEMU
    process group at once.

    Args:
        dependencies: The host adapters.
        progress: Receives `(phase, message)` progress lines. Failing to write them never
            affects the run.
        retention: What happens to sensitive artifacts when the run ends.
        cancellation: The run's cancellation token, shared with the adapters.
    """

    def __init__(
        self,
        dependencies: RunDependencies,
        *,
        progress: Progress | None = None,
        retention: RetentionPolicy | None = None,
        cancellation: CancellationToken | None = None,
    ) -> None:
        self._deps = dependencies
        self._emit = progress if progress is not None else (lambda _phase, _message: None)
        self._emit_failed = False
        self._retention = retention if retention is not None else RetentionPolicy()
        self._cancellation = cancellation

    def run(self, loaded: LoadedScenario) -> RunResult:
        """Run the scenario's single boot and return its exit code and evidence location.

        A failure in preflight or while creating the run directory returns at once, with no run
        directory and no report. After that, every lifecycle transition is checkpointed,
        cleanup always runs, the retention policy is applied, and a final report is always
        attempted, with every declared assertion in it.
        """
        try:
            self._progress("preflight", "checking host commands and KVM access")
            self._deps.preflight()
            workspace = self._deps.create_workspace()
        except CloudBootError as e:
            return RunResult(e.exit_code, "error", None, None, e)
        self._progress("workspace", f"writing evidence to {workspace.path}")
        state = _RunState(loaded, workspace, self._deps.wall_clock(), self._deps.clock())
        # Validation and preflight already happened, before the run directory existed.
        self._checkpoint(state, RunState.PREFLIGHTED)
        failure: CloudBootError | None = None
        try:
            with contextlib.ExitStack() as cleanup:
                try:
                    self._execute(loaded, workspace, state, cleanup)
                finally:
                    # From here on, a first signal no longer aborts waits: cleanup must finish.
                    if self._cancellation is not None:
                        self._cancellation.enter_cleanup()
        except CloudBootError as e:
            failure = e
        except KeyboardInterrupt:
            failure = RunInterruptedError()
        except Exception as e:
            failure = UnexpectedRunError(e)
        failure = self._prefer_interruption(failure)
        if failure is not None and not state.assertions:
            # Every declared assertion appears in the report; those that never ran are blocked.
            state.assertions = block_all(
                loaded.boots[0].assertions,
                boot=loaded.boots[0].name,
                reason=f"not run: {failure.message}",
            )
        passed = failure is None and all_required_passed(state.assertions)
        state.removed, warnings = workspace.apply_retention(
            keep_sensitive=self._retention.keeps_sensitive(passed=passed)
        )
        state.warnings.extend(warnings)
        return self._finish(state, failure)

    def _progress(self, phase: str, message: str) -> None:
        """Report progress; once writing it fails, stop trying and carry on with the run.

        A closed stderr pipe (`cloud-boot run ... | head`) or a vanished terminal raises
        `OSError` from the progress callback. That must never skip cleanup and leave QEMU
        running, so the error ends presentation, not the run.
        """
        if self._emit_failed:
            return
        try:
            self._emit(phase, message)
        except OSError:
            self._emit_failed = True

    def _prefer_interruption(self, failure: CloudBootError | None) -> CloudBootError | None:
        """Return the run's failure, or an interruption if a termination signal arrived.

        Once the user asked the run to stop, its exit code is the signal's, even if the step it
        interrupted then failed in its own way, for example an SSH command that was killed.
        The interrupted step's error stays in the context.
        """
        token = self._cancellation
        if token is None or token.signum is None or isinstance(failure, CancelledError):
            return failure
        context = (
            {} if failure is None else {"interrupted_step": f"{failure.code}: {failure.message}"}
        )
        return CancelledError(token.signum, context=context)

    def _checkpoint(self, state: _RunState, lifecycle: RunState) -> None:
        """Record a lifecycle transition: one event, then an unfinished report naming the state.

        A checkpoint that cannot be written is a warning, not a reason to abandon a running VM;
        the final report decides whether the run's evidence was persisted.
        """
        state.lifecycle = lifecycle
        try:
            state.workspace.append_event(
                {
                    "event": "state",
                    "state": lifecycle.value,
                    "at": self._deps.wall_clock().isoformat(),
                    "elapsed_seconds": round(max(0.0, self._deps.clock() - state.started), 3),
                }
            )
            write_report(state.workspace, self._build_report(state, failure=None))
        except ArtifactError as e:
            state.warnings.append(f"could not checkpoint {lifecycle.value}: {e.message}")

    def _execute(
        self,
        loaded: LoadedScenario,
        workspace: RunWorkspace,
        state: _RunState,
        cleanup: contextlib.ExitStack,
    ) -> None:
        """Run the steps in order, registering each resource's cleanup as soon as it exists.

        Cleanups run in reverse order, so the console closes after QEMU stops and the run key is
        removed last. Each one goes through `_run_quietly`, so its failure is only a warning.
        """
        scenario = loaded.scenario
        plan = loaded.boots[0]
        deps = self._deps
        self._stop_if_cancelled()  # A signal may have arrived during preflight.

        self._progress("image", f"resolving {scenario.image.release} {scenario.image.architecture}")
        image = deps.image_store.resolve(scenario.image)
        state.image = image
        self._advance(state, RunState.IMAGE_READY)

        self._progress("prepare", "creating the run key, seed media, and overlay")
        identity = deps.create_identity(
            workspace.transient_dir, self._deadline_in(PREPARATION_TIMEOUT_SECONDS)
        )
        cleanup.callback(self._run_quietly, state, "remove the run key", identity.destroy)
        seed = deps.build_seed(
            plan, identity.public_key, loaded.source_path.parent, workspace.transient_dir
        )
        state.seed = seed
        disk = deps.vm_backend.prepare(
            image,
            workspace.transient_dir,
            disk_gib=scenario.resources.disk_gib,
            deadline=self._deadline_in(PREPARATION_TIMEOUT_SECONDS),
        )
        self._advance(state, RunState.RUN_PREPARED)

        boot_dir = boot_directory(1, plan.name)
        console = workspace.open_new(f"{boot_dir}/console.log")
        # Registered before the VM starts, so the console closes only after QEMU has stopped.
        cleanup.callback(self._run_quietly, state, "close the console log", console.close)
        run_deadline = deps.clock() + scenario.timeout_seconds
        self._progress("boot", f"starting QEMU ({scenario.timeout_seconds} s limit)")
        handle = deps.vm_backend.start(
            VmLaunchSpec(
                disk=disk,
                seed_image=seed.path,
                resources=scenario.resources,
                console=console,
                name=scenario.name,
            )
        )
        session: dict[str, GuestSession] = {}
        stop_guest = functools.partial(self._stop_guest, handle, session, workspace, boot_dir, state)
        cleanup.callback(self._run_quietly, state, "stop the guest", stop_guest)
        workspace.write_text_atomic(
            f"{boot_dir}/qemu-command.json", json.dumps(list(handle.argv), indent=2) + "\n"
        )
        self._advance(state, RunState.BOOTING)

        guest = deps.connect(identity, handle)
        self._progress("ssh", f"waiting for SSH on {handle.ssh_host}:{handle.ssh_port}")
        guest.wait_ready(deadline=run_deadline)
        session["ready"] = guest
        self._advance(state, RunState.SSH_READY)
        capped = _DeadlineSession(guest, run_deadline, deps.clock)

        self._progress("cloud-init", "waiting for cloud-init to finish")
        try:
            capped.execute(CLOUD_INIT_WAIT_SCRIPT, (), timeout=float(scenario.timeout_seconds))
        except ProcessTimeoutError as e:
            raise RunTimeoutError(
                "the run reached its time limit while waiting for cloud-init",
                phase=ErrorPhase.VM,
                context={"timeout_seconds": scenario.timeout_seconds},
            ) from e
        self._advance(state, RunState.CLOUD_INIT_TERMINAL)

        self._advance(state, RunState.ASSERTING)
        self._progress("assertions", f"evaluating {len(plan.assertions)} assertions")
        state.assertions = run_assertions(plan.assertions, capped, boot=plan.name, clock=deps.clock)
        if deps.clock() > run_deadline:
            raise RunTimeoutError(
                "the run exceeded its time limit during assertions",
                phase=ErrorPhase.ASSERTION,
                context={"timeout_seconds": scenario.timeout_seconds},
            )

    def _advance(self, state: _RunState, lifecycle: RunState) -> None:
        """Checkpoint a transition of the main phase, then stop here if a signal arrived."""
        self._checkpoint(state, lifecycle)
        self._stop_if_cancelled()

    def _stop_if_cancelled(self) -> None:
        """Raise `CancelledError` if a termination signal asked the main phase to stop."""
        if self._cancellation is not None:
            self._cancellation.raise_if_aborted()

    def _deadline_in(self, seconds: float) -> float:
        """Return the monotonic deadline `seconds` from now."""
        return self._deps.clock() + seconds

    @staticmethod
    def _run_quietly(state: _RunState, action: str, step: Callable[[], object]) -> None:
        """Run one cleanup step; a failure becomes a warning, never the run's outcome.

        KeyboardInterrupt still propagates: the run is then reported as interrupted, and the
        remaining cleanups still run.
        """
        try:
            step()
        except Exception as e:
            state.warnings.append(f"could not {action}: {e}")

    def _stop_guest(
        self,
        handle: VmHandle,
        session: Mapping[str, GuestSession],
        workspace: RunWorkspace,
        boot_dir: str,
        state: _RunState,
    ) -> None:
        """Collect the guest logs, ask the guest to power off, then stop QEMU and keep its stderr.

        Logs and the shutdown request need SSH, so they are skipped if it never became ready.
        QEMU is then signalled at once instead of waiting for a guest that was not asked to stop.
        After a second termination signal they are skipped too, and a signal arriving while
        QEMU is stopping signals its process group at once. Every problem becomes a warning.
        """
        guest = session.get("ready")
        shutdown_requested = False
        if guest is not None and not self._note_escalation(state):
            self._checkpoint(state, RunState.COLLECTING)
            self._collect(guest, workspace, boot_dir, state)
            if not self._note_escalation(state):
                self._progress("shutdown", "asking the guest to power off")
                try:
                    guest.shutdown(timeout=SHUTDOWN_REQUEST_TIMEOUT_SECONDS)
                    shutdown_requested = True
                except CloudBootError as e:
                    state.warnings.append(f"guest shutdown request failed: {e.message}")
        # A second signal during or right after the shutdown request means: stop waiting.
        wait_for_guest = shutdown_requested and not self._note_escalation(state)
        self._checkpoint(state, RunState.STOPPING)
        self._progress("shutdown", "stopping QEMU")
        # A guest that was never asked to power off will not, so give QemuBackend only its own
        # signal window: it then sends SIGTERM at once instead of waiting for the guest.
        budget = STOP_TIMEOUT_SECONDS if wait_for_guest else DEFAULT_TERMINATION_SECONDS
        try:
            with self._escalation_watch(handle) as signalled:
                stopped = self._deps.vm_backend.stop(handle, deadline=self._deadline_in(budget))
        except CloudBootError as e:
            state.warnings.append(f"QEMU did not stop cleanly: {e.message}")
            return
        state.stop_reason = stopped.reason
        if signalled and stopped.reason == StopReason.EXITED:
            # QEMU exited because the watcher signalled it, not because the guest powered off.
            state.stop_reason = StopReason.KILLED if "kill" in signalled else StopReason.TERMINATED
        for failure in stopped.result.sink_failures:
            state.warnings.append(f"console log {failure.stream} write failed: {failure.error}")
        try:
            workspace.write_bytes(f"{boot_dir}/qemu.stderr.log", stopped.result.stderr)
        except ArtifactError as e:
            state.warnings.append(f"could not save QEMU stderr: {e.message}")

    def _note_escalation(self, state: _RunState) -> bool:
        """Record a second termination signal as a warning, once; return whether one arrived."""
        if self._cancellation is None or not self._cancellation.escalated:
            return False
        note = "second termination signal: stopped QEMU without waiting for the guest"
        if note not in state.warnings:
            state.warnings.append(note)
        return True

    @contextlib.contextmanager
    def _escalation_watch(self, handle: VmHandle) -> Iterator[list[str]]:
        """While QEMU stops, answer a second signal by signalling its process group at once.

        A watcher thread, not the signal handler, sends SIGTERM to the group and SIGKILL after
        `ESCALATION_GRACE_SECONDS`, so a guest-shutdown wait never delays an escalation. The
        yielded list records what was sent: `"term"`, then `"kill"`.
        """
        token = self._cancellation
        signalled: list[str] = []
        if token is None:
            yield signalled
            return
        done = threading.Event()

        def watch() -> None:
            while not done.wait(_ESCALATION_POLL_SECONDS):
                if token.escalated:
                    handle.process.terminate()
                    signalled.append("term")
                    if not done.wait(ESCALATION_GRACE_SECONDS):
                        handle.process.kill()
                        signalled.append("kill")
                    return

        thread = threading.Thread(target=watch, name="cloud-boot-escalation", daemon=True)
        thread.start()
        try:
            yield signalled
        finally:
            done.set()
            thread.join(timeout=1.0)

    def _collect(
        self, guest: GuestSession, workspace: RunWorkspace, boot_dir: str, state: _RunState
    ) -> None:
        """Copy the cloud-init logs while the guest is still up; a failure is only a warning.

        `scp` writes into `transient/`, and the workspace imports each log redacted, so an
        unredacted copy never lands in the evidence.
        """
        self._progress("collect", "copying cloud-init logs")
        for remote, name in COLLECTED_LOGS:
            staged = workspace.transient_dir / f"collected-{name}"
            try:
                result = guest.copy_from(remote, staged, timeout=COLLECTION_TIMEOUT_SECONDS)
                if result.exit_status == 0:
                    workspace.import_text(f"{boot_dir}/{name}", staged)
            except CloudBootError as e:
                state.warnings.append(f"could not collect {remote}: {e.message}")
                continue
            if result.exit_status != 0:
                detail = result.stderr_tail(_WARNING_DETAIL_BYTES).strip()
                state.warnings.append(f"could not collect {remote}: {detail or result.exit_status}")

    def _finish(self, state: _RunState, failure: CloudBootError | None) -> RunResult:
        """Record the terminal state, then write the final report; runs after every cleanup.

        The final event carries the outcome and any failure record. The report then lists the
        files actually left, after the retention policy ran. If the report model refuses the
        fields, the coordinator has a bug: the `ValidationError` propagates and the CLI exits
        10 with the last checkpoint still on disk.
        """
        workspace = state.workspace
        outcome, exit_code = decide_outcome(failure=failure, assertions=state.assertions)
        state.lifecycle = terminal_state(failure)
        try:
            workspace.append_event(
                {
                    "event": "finished",
                    "state": state.lifecycle.value,
                    "at": self._deps.wall_clock().isoformat(),
                    "outcome": outcome,
                    "exit_code": exit_code,
                    "failure": (
                        FailureRecord.from_error(failure).model_dump(mode="json")
                        if failure is not None
                        else None
                    ),
                }
            )
        except ArtifactError as e:
            state.warnings.append(f"could not record the final event: {e.message}")
        report = self._build_report(state, failure=failure)
        self._progress("report", "writing the report")
        try:
            report_path = write_report(workspace, report)
        except ArtifactError as e:
            # Never report success without persisted evidence. The report can no longer say what
            # ended the run, so the returned error carries it.
            context = dict(e.context)
            if failure is not None:
                context["run_failure"] = f"{failure.code}: {failure.message}"
            reported = ArtifactError(e.message, context=context)
            return RunResult(
                reported.exit_code, "error", workspace.path, None, reported, tuple(state.assertions)
            )
        self._progress("report", f"{outcome} (exit code {exit_code})")
        return RunResult(
            exit_code, outcome, workspace.path, report_path, failure, tuple(state.assertions)
        )

    def _build_report(self, state: _RunState, *, failure: CloudBootError | None) -> RunReportV1:
        """Build the report for the run's current state: unfinished, or terminal with an outcome.

        The artifact list comes from the filesystem now, so it never names a removed file.
        """
        loaded, workspace = state.loaded, state.workspace
        plan = loaded.boots[0]
        finished = state.lifecycle.is_terminal
        outcome: Outcome | None = None
        exit_code: int | None = None
        if finished:
            outcome, exit_code = decide_outcome(failure=failure, assertions=state.assertions)
        return RunReportV1(
            run_id=workspace.run_id,
            state=state.lifecycle,
            scenario=scenario_identity(loaded),
            image=image_identity(state.image) if state.image is not None else None,
            started_at=state.started_at,
            finished_at=self._deps.wall_clock() if finished else None,
            duration_seconds=max(0.0, self._deps.clock() - state.started),
            outcome=outcome,
            exit_code=exit_code,
            boots=[
                BootResult(
                    name=plan.name,
                    index=1,
                    instance_id=plan.seed.instance_id,
                    seed_digests=seed_digests(state.seed) if state.seed is not None else {},
                    stop_reason=state.stop_reason,
                    assertions=state.assertions,
                )
            ],
            artifacts=[
                ArtifactReference(path=path, retention=retention)
                for path, retention in workspace.artifact_references(exclude={REPORT_FILENAME})
            ],
            retention=RetentionRecord(
                retain_sensitive_artifacts=self._retention.retain_sensitive,
                cleanup=self._retention.cleanup_on_success,
                removed=state.removed,
            ),
            warnings=list(state.warnings),
            failure=FailureRecord.from_error(failure) if failure is not None and finished else None,
        )
