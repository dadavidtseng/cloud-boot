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
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

from pydantic import JsonValue

from .artifacts import ArtifactError, RetentionPolicy, RunWorkspace, boot_directory
from .assertions import AssertionResult, all_required_passed, block_all, run_assertions
from .config import default_artifact_dir, default_cache_dir
from .diagnostics import collect, wait_terminal
from .errors import CloudBootError, ErrorPhase, ExitCode
from .image_store import DEFAULT_BASE_URL, DEFAULT_TRUSTED_KEYRING, ImageStore, VerifiedImage
from .models import BootPlan, ImageSpec
from .preflight import HostUnavailableError, check_host, require_host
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
    CloudInitStatus,
    ConfigurationValue,
    DiagnosticEntry,
    FailureRecord,
    Outcome,
    RetentionRecord,
    RunReportV1,
    RunState,
    TimingMetric,
    decide_outcome,
    fault_record,
    host_summary,
    image_identity,
    producer_record,
    scenario_identity,
    seed_digests,
    terminal_state,
    write_report,
    write_summary,
)
from .scenario import LoadedScenario
from .seed import SeedArtifact, build_seed
from .ssh import AccessIdentity, GuestResult, SshTransport, create_access_identity
from .vm import (
    DEFAULT_QEMU_BINARY,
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
    "default_artifact_dir",
    "default_cache_dir",
    "production_dependencies",
]

# ----------------------------------------------------------------------------------------------------
# Fixed budgets outside the scenario timeout, so cleanup still runs after the run times out. The
# image download has its own budget in ImageStore.
PREPARATION_TIMEOUT_SECONDS = 60.0  # Each of the run key and the overlay.
COLLECTION_TIMEOUT_SECONDS = 30.0
SHUTDOWN_REQUEST_TIMEOUT_SECONDS = 30.0
STOP_TIMEOUT_SECONDS = 60.0
# The effective configuration, written once at the start of a run.
RESOLVED_CONFIG_FILENAME = "resolved-config.redacted.json"
# After a second signal, how long QEMU gets after SIGTERM before SIGKILL.
ESCALATION_GRACE_SECONDS = 2.0
_ESCALATION_POLL_SECONDS = 0.05

type Progress = Callable[[str, str], None]
type WallClock = Callable[[], datetime]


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
class _BootState:
    """What one boot plan has done so far; a boot that never started keeps its defaults.

    Attributes:
        plan: The boot plan.
        index: Its 1-based position, which also numbers its artifact directory.
        seed: Its seed media, once built.
        stop_reason: How QEMU ended for this boot.
        cloud_init: How cloud-init ended in this boot.
        timings: cloud-init's timings for this boot.
        diagnostics: The guest evidence collected after this boot.
        assertions: This boot's assertion results.
    """

    plan: BootPlan
    index: int
    seed: SeedArtifact | None = None
    stop_reason: StopReason | None = None
    cloud_init: CloudInitStatus | None = None
    timings: list[TimingMetric] = field(default_factory=list)
    diagnostics: list[DiagnosticEntry] = field(default_factory=list)
    assertions: list[AssertionResult] = field(default_factory=list)

    @property
    def directory(self) -> str:
        """The boot's run-relative artifact directory, such as `boots/002-changed-instance`."""
        return boot_directory(self.index, self.plan.name)


# ----------------------------------------------------------------------------------------------------
@dataclass(slots=True)
class _RunState:
    """What the run is and has learned so far, so a run that fails midway still reports it.

    The first four fields identify the run and never change; the rest grow as it proceeds.
    `boots` holds one entry per boot plan, in order, from the start, so the report always lists
    every declared boot; `current` is the boot in progress, if any.
    """

    loaded: LoadedScenario
    workspace: RunWorkspace
    started_at: datetime
    started: float
    lifecycle: RunState = RunState.CREATED
    image: VerifiedImage | None = None
    boots: list[_BootState] = field(default_factory=list)
    current: _BootState | None = None
    warnings: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)

    @property
    def assertions(self) -> list[AssertionResult]:
        """Every boot's assertion results, in boot order."""
        return [result for boot in self.boots for result in boot.assertions]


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
def production_dependencies(
    *,
    cache_dir: Path,
    artifact_dir: Path,
    redactor: Redactor | None = None,
    cancellation: CancellationToken | None = None,
    qemu_binary: str = DEFAULT_QEMU_BINARY,
    image_base_url: str = DEFAULT_BASE_URL,
    trusted_keyring: Path = DEFAULT_TRUSTED_KEYRING,
) -> RunDependencies:
    """Wire the real host adapters: image cache, QEMU, SSH, and the run workspace.

    Preflight checks the same cache and artifact directories the run will use. Every adapter
    shares one `CommandRunner` and the default monotonic clock, which
    `QemuBackend` requires to measure its deadlines on the same timeline as its runner. The
    runner and the workspace share the run's one `redactor`, so live process output and every
    artifact are redacted before they are written. The runner, the image cache, and the SSH
    retry backoff share the run's `cancellation` token, so a termination signal stops every
    wait promptly. `qemu_binary`, `image_base_url`, and `trusted_keyring` come from the
    resolved configuration, and preflight checks the same binary and keyring the run uses.
    """
    host = CommandRunner(redactor=redactor, cancellation=cancellation)
    sleeper = cancellation.sleep if cancellation is not None else time.sleep
    return RunDependencies(
        preflight=lambda: require_host(
            check_host(
                cache_dir=cache_dir,
                artifact_dir=artifact_dir,
                trusted_keyring=trusted_keyring,
                qemu_binary=qemu_binary,
                runner=host,
            )
        ),
        create_workspace=lambda: RunWorkspace.create(artifact_dir, redactor=redactor),
        image_store=ImageStore(
            cache_dir, command_runner=host, base_url=image_base_url, trusted_keyring=trusted_keyring
        ),
        create_identity=lambda directory, deadline: create_access_identity(
            host, directory, deadline=deadline
        ),
        build_seed=lambda plan, key, scenario_dir, output_dir: build_seed(
            plan, ssh_public_key=key, scenario_dir=scenario_dir, output_dir=output_dir
        ),
        vm_backend=QemuBackend(host, qemu_binary=qemu_binary),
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
        ssh_seconds: How long to wait for the guest to accept SSH, within the run limit;
            `None` waits up to the run limit.
        configuration: The effective configuration and the source of each value, recorded
            in the report and in `resolved-config.redacted.json`.
        log_archive: Also fetch the guest's `cloud-init collect-logs` archive, which is kept
            only as a sensitive artifact.
    """

    def __init__(
        self,
        dependencies: RunDependencies,
        *,
        progress: Progress | None = None,
        retention: RetentionPolicy | None = None,
        cancellation: CancellationToken | None = None,
        ssh_seconds: float | None = None,
        configuration: Mapping[str, JsonValue] | None = None,
        log_archive: bool = False,
    ) -> None:
        self._deps = dependencies
        self._log_archive = log_archive
        self._emit = progress if progress is not None else (lambda _phase, _message: None)
        self._emit_failed = False
        self._retention = retention if retention is not None else RetentionPolicy()
        self._cancellation = cancellation
        self._ssh_seconds = ssh_seconds
        self._configuration = dict(configuration) if configuration is not None else None
        # Checked once here, so a malformed configuration fails before the run starts.
        self._report_configuration = (
            {name: ConfigurationValue.model_validate(entry) for name, entry in configuration.items()}
            if configuration is not None
            else None
        )

    def run(self, loaded: LoadedScenario) -> RunResult:
        """Run every boot of the scenario and return the exit code and evidence location.

        A failure in preflight or while creating the run directory returns at once, with no run
        directory and no report. After that, every lifecycle transition is checkpointed,
        cleanup always runs, the retention policy is applied, and a final report is always
        attempted, with every declared assertion in it.
        """
        try:
            self._progress("preflight", "checking host capabilities")
            self._deps.preflight()
            workspace = self._deps.create_workspace()
        except CloudBootError as e:
            return RunResult(e.exit_code, "error", None, None, e)
        self._progress("workspace", f"writing evidence to {workspace.path}")
        state = _RunState(loaded, workspace, self._deps.wall_clock(), self._deps.clock())
        state.boots = [_BootState(plan, index) for index, plan in enumerate(loaded.boots, 1)]
        if self._configuration is not None:
            try:
                workspace.write_json_atomic(RESOLVED_CONFIG_FILENAME, self._configuration)
            except ArtifactError as e:
                state.warnings.append(f"could not save the configuration: {e.message}")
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
        if failure is not None:
            # Every declared assertion appears in the report; those that never ran are blocked.
            for boot in state.boots:
                if not boot.assertions:
                    boot.assertions = block_all(
                        boot.plan.assertions,
                        boot=boot.plan.name,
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
                    "boot": state.current.plan.name if state.current is not None else None,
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
        """Prepare the run's shared resources, then run each boot in order on the same overlay.

        The run key and the overlay are created once and registered for cleanup at once; the
        overlay is never recreated, so each boot sees what the previous ones left on the disk.
        Each boot has its own cleanups, which stop its guest before the next boot builds its
        seed, so seed media only ever changes while QEMU is stopped. One time limit covers every
        boot. Assertion failures do not stop later boots; any error stops the run, and the
        boots after it are reported with their assertions blocked.
        """
        scenario = loaded.scenario
        deps = self._deps
        self._stop_if_cancelled()  # A signal may have arrived during preflight.

        self._progress("image", f"resolving {scenario.image.release} {scenario.image.architecture}")
        image = deps.image_store.resolve(scenario.image)
        state.image = image
        self._advance(state, RunState.IMAGE_READY)

        self._progress("prepare", "creating the run key and overlay")
        identity = deps.create_identity(
            workspace.transient_dir, self._deadline_in(PREPARATION_TIMEOUT_SECONDS)
        )
        cleanup.callback(self._run_quietly, state, "remove the run key", identity.destroy)
        disk = deps.vm_backend.prepare(
            image,
            workspace.transient_dir,
            disk_gib=scenario.resources.disk_gib,
            deadline=self._deadline_in(PREPARATION_TIMEOUT_SECONDS),
        )
        self._advance(state, RunState.RUN_PREPARED)

        run_deadline = deps.clock() + scenario.timeout_seconds
        token = self._cancellation
        for boot in state.boots:
            self._stop_if_cancelled()
            with contextlib.ExitStack() as boot_cleanup:
                try:
                    self._boot(loaded, state, boot, identity, disk, run_deadline, boot_cleanup)
                finally:
                    # Stopping this boot's guest is cleanup: only a second signal cuts it short.
                    if token is not None:
                        token.enter_cleanup()
            if token is not None and boot is not state.boots[-1]:
                token.leave_cleanup()

    def _boot(
        self,
        loaded: LoadedScenario,
        state: _RunState,
        boot: _BootState,
        identity: AccessIdentity,
        disk: DiskArtifact,
        run_deadline: float,
        cleanup: contextlib.ExitStack,
    ) -> None:
        """Run one boot: seed, start, SSH, cloud-init, assertions; `cleanup` then stops it.

        Its seed goes into its own directory under `transient/`. From the second boot on, the
        run's known-hosts file is emptied first: a changed instance ID makes cloud-init create
        new host keys, which ssh would refuse if the new boot reused an earlier port.
        """
        scenario, deps, workspace, plan = loaded.scenario, self._deps, state.workspace, boot.plan
        state.current = boot
        prefix = (
            f"boot {boot.index}/{len(state.boots)} ({plan.name}): " if len(state.boots) > 1 else ""
        )
        self._progress("seed", f"{prefix}building the seed media")
        boot.seed = deps.build_seed(
            plan,
            identity.public_key,
            loaded.source_path.parent,
            workspace.transient_dir / f"seed-{boot.index:03d}",
        )
        if boot.index > 1:
            identity.known_hosts.write_bytes(b"")

        boot_dir = boot.directory
        console = workspace.open_new(f"{boot_dir}/console.log")
        # Registered before the VM starts, so the console closes only after QEMU has stopped.
        cleanup.callback(self._run_quietly, state, "close the console log", console.close)
        remaining = max(0, round(run_deadline - deps.clock()))
        self._progress("boot", f"{prefix}starting QEMU ({scenario.network_mode}, {remaining} s left)")
        handle = deps.vm_backend.start(
            VmLaunchSpec(
                disk=disk,
                seed_image=boot.seed.path,
                resources=scenario.resources,
                console=console,
                name=scenario.name,
                network_mode=scenario.network_mode,
            )
        )
        session: dict[str, GuestSession] = {}
        stop_guest = functools.partial(self._stop_guest, handle, session, state, boot)
        cleanup.callback(self._run_quietly, state, "stop the guest", stop_guest)
        workspace.write_text_atomic(
            f"{boot_dir}/qemu-command.json", json.dumps(list(handle.argv), indent=2) + "\n"
        )
        self._advance(state, RunState.BOOTING)

        guest = deps.connect(identity, handle)
        self._progress("ssh", f"{prefix}waiting for SSH on {handle.ssh_host}:{handle.ssh_port}")
        ssh_deadline = run_deadline
        if self._ssh_seconds is not None:
            ssh_deadline = min(run_deadline, deps.clock() + self._ssh_seconds)
        guest.wait_ready(deadline=ssh_deadline)
        session["ready"] = guest
        self._advance(state, RunState.SSH_READY)
        capped = _DeadlineSession(guest, run_deadline, deps.clock)

        self._progress("cloud-init", f"{prefix}waiting for cloud-init to finish")
        observation = wait_terminal(
            capped, deadline=run_deadline, clock=deps.clock, sleep=self._sleep
        )
        boot.cloud_init = observation.status
        if observation.error is not None:
            raise observation.error
        if observation.status.state == "timeout":
            raise RunTimeoutError(
                "the run reached its time limit while waiting for cloud-init",
                phase=ErrorPhase.VM,
                context={"timeout_seconds": scenario.timeout_seconds, "boot": plan.name},
            )
        self._progress("cloud-init", f"{prefix}{observation.status.reason}")
        self._advance(state, RunState.CLOUD_INIT_TERMINAL)

        self._advance(state, RunState.ASSERTING)
        self._progress("assertions", f"{prefix}evaluating {len(plan.assertions)} assertions")
        boot.assertions = run_assertions(plan.assertions, capped, boot=plan.name, clock=deps.clock)
        if deps.clock() > run_deadline:
            raise RunTimeoutError(
                "the run exceeded its time limit during assertions",
                phase=ErrorPhase.ASSERTION,
                context={"timeout_seconds": scenario.timeout_seconds, "boot": plan.name},
            )

    def _sleep(self, seconds: float) -> None:
        """Wait between cloud-init polls, returning early on a termination signal."""
        if self._cancellation is None:
            time.sleep(seconds)
        else:
            self._cancellation.sleep(seconds)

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
        state: _RunState,
        boot: _BootState,
    ) -> None:
        """Collect the guest logs, ask the guest to power off, then stop QEMU and keep its stderr.

        Logs and the shutdown request need SSH, so they are skipped if it never became ready.
        QEMU is then signalled at once instead of waiting for a guest that was not asked to stop.
        After a second termination signal they are skipped too, and a signal arriving while
        QEMU is stopping signals its process group at once. Every problem becomes a warning.
        """
        workspace, boot_dir = state.workspace, boot.directory
        guest = session.get("ready")
        shutdown_requested = False
        if guest is not None and not self._note_escalation(state):
            self._checkpoint(state, RunState.COLLECTING)
            self._collect(guest, state, boot)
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
        boot.stop_reason = stopped.reason
        if signalled and stopped.reason == StopReason.EXITED:
            # QEMU exited because the watcher signalled it, not because the guest powered off.
            boot.stop_reason = StopReason.KILLED if "kill" in signalled else StopReason.TERMINATED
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

    def _collect(self, guest: GuestSession, state: _RunState, boot: _BootState) -> None:
        """Collect cloud-init's logs, diagnostics, and timings while the guest is still up.

        Nothing here fails the run: a log that cannot be copied becomes a warning, and every
        other gap is recorded in the boot's diagnostics. See `cloud_boot.diagnostics.collect`.
        """
        self._progress("collect", "collecting cloud-init logs and diagnostics")
        collected = collect(
            guest,
            state.workspace,
            boot.directory,
            status=boot.cloud_init,
            include_archive=self._log_archive,
            timeout=COLLECTION_TIMEOUT_SECONDS,
        )
        boot.diagnostics = collected.entries
        boot.timings = collected.timings
        state.warnings.extend(collected.warnings)

    def _finish(self, state: _RunState, failure: CloudBootError | None) -> RunResult:
        """Record the terminal state, then write the final report; runs after every cleanup.

        The final event carries the outcome and any failure record. The report then lists the
        files actually left, after the retention policy ran. `summary.md` is rendered from that
        report and written first; if it cannot be written, the report records a warning and the
        exit code is unchanged. If the report model refuses the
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
            write_summary(workspace, report)
        except ArtifactError as e:
            # The summary is a view of the report; losing it is a warning the report keeps.
            warning = f"could not write the summary: {e.message}"
            report = report.model_copy(update={"warnings": [*report.warnings, warning]})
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
        finished = state.lifecycle.is_terminal
        outcome: Outcome | None = None
        exit_code: int | None = None
        if finished:
            outcome, exit_code = decide_outcome(failure=failure, assertions=state.assertions)
        return RunReportV1(
            producer=producer_record(),
            run_id=workspace.run_id,
            state=state.lifecycle,
            scenario=scenario_identity(loaded),
            host=host_summary(),
            image=image_identity(state.image) if state.image is not None else None,
            started_at=state.started_at,
            finished_at=self._deps.wall_clock() if finished else None,
            duration_seconds=max(0.0, self._deps.clock() - state.started),
            outcome=outcome,
            exit_code=exit_code,
            network_mode=loaded.scenario.network_mode,
            boots=[
                BootResult(
                    name=boot.plan.name,
                    index=boot.index,
                    instance_id=boot.plan.seed.instance_id,
                    seed_digests=seed_digests(boot.seed) if boot.seed is not None else {},
                    cloud_init=boot.cloud_init,
                    timings=boot.timings,
                    diagnostics=boot.diagnostics,
                    fault=fault_record(boot.seed) if boot.seed is not None else None,
                    stop_reason=boot.stop_reason,
                    assertions=boot.assertions,
                )
                for boot in state.boots
            ],
            artifacts=[
                ArtifactReference(path=path, retention=retention)
                for path, retention in workspace.artifact_references(exclude={REPORT_FILENAME})
            ],
            configuration=self._report_configuration,
            retention=RetentionRecord(
                retain_sensitive_artifacts=self._retention.retain_sensitive,
                cleanup=self._retention.cleanup_on_success,
                removed=state.removed,
            ),
            warnings=list(state.warnings),
            failure=FailureRecord.from_error(failure) if failure is not None and finished else None,
        )
