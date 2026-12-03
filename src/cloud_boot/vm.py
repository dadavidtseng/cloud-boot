# ----------------------------------------------------------------------------------------------------
# vm.py
# ----------------------------------------------------------------------------------------------------

"""Launch and stop one QEMU/KVM guest on a qcow2 overlay of a verified base image.

- `QemuBackend` covers one guest's process lifecycle:
    - `~QemuBackend.prepare` creates the run's overlay
    - `~QemuBackend.start` launches QEMU and returns once it survives a short startup window
    - `~QemuBackend.stop` waits for QEMU to exit before escalating to signals.

Surviving the window means only that QEMU did not fail at once; whether the guest booted is decided
later, over SSH. The caller asks the guest to shut down; this module only manages the QEMU process.
"""

# ----------------------------------------------------------------------------------------------------
from __future__ import annotations

import contextlib
import math
import re
import signal
import socket
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from .errors import CloudBootError, ErrorPhase, ExitCode
from .image_store import VerifiedImage
from .models import NetworkMode, ResourceSpec
from .process import (
    ByteWriter,
    Clock,
    CommandResult,
    CommandRunner,
    CommandSpec,
    ManagedProcess,
    Sleeper,
    StreamSinks,
)

# ----------------------------------------------------------------------------------------------------
__all__ = [
    "CONSOLE_CAPTURE_LIMIT_BYTES",
    "DEFAULT_QEMU_BINARY",
    "DEFAULT_QEMU_IMG_BINARY",
    "MAX_LAUNCH_ATTEMPTS",
    "SSH_HOST",
    "DiskArtifact",
    "OverlayError",
    "QemuBackend",
    "StopReason",
    "StopResult",
    "VmHandle",
    "VmLaunchError",
    "VmLaunchSpec",
    "allocate_loopback_port",
    "build_qemu_argv",
]

# ----------------------------------------------------------------------------------------------------
DEFAULT_QEMU_BINARY = "qemu-system-x86_64"
DEFAULT_QEMU_IMG_BINARY = "qemu-img"
SSH_HOST = "127.0.0.1"  # Forward SSH on loopback only, so the guest is never reachable remotely.
MAX_LAUNCH_ATTEMPTS = 3  # Launches in all; only forwarding-port conflicts are retried.
# QEMU still running after this long counts as started; it says nothing about the guest's boot.
DEFAULT_STARTUP_WINDOW_SECONDS = 2.0
# The end of `stop`'s deadline reserved for SIGTERM and SIGKILL.
DEFAULT_TERMINATION_SECONDS = 10.0
# The full console goes to the caller's sink; memory keeps only a tail for error reports.
CONSOLE_CAPTURE_LIMIT_BYTES = 64 * 1024
_POLL_INTERVAL_SECONDS = 0.05
# QEMU prints this when the SSH forwarding port was taken between allocation and launch (checked
# against QEMU 8.2, Noble's version).
_PORT_CONFLICT_MARKER = b"Could not set up host forwarding rule"
# No "," or "=", so a name cannot add QEMU suboptions.
_NAME_PATTERN = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
# Extra `-netdev user` options for each network mode.
_NETWORK_OPTIONS: dict[str, str] = {"nat": "", "restricted": ",restrict=on"}

type ConsoleSink = ByteWriter | Callable[[bytes], object]
type PortAllocator = Callable[[], int]


# ----------------------------------------------------------------------------------------------------
class OverlayError(CloudBootError):
    """Expected failure while creating the run's qcow2 overlay."""

    def __init__(self, message: str, *, context: Mapping[str, object] | None = None) -> None:
        super().__init__(
            message,
            code="overlay-failed",
            phase=ErrorPhase.PREPARATION,
            remediation="Check that qemu-img is installed and the run directory is writable.",
            context=context,
            exit_code=ExitCode.PREPARATION,
        )


# ----------------------------------------------------------------------------------------------------
class VmLaunchError(CloudBootError):
    """Expected failure while starting QEMU."""

    def __init__(self, message: str, *, context: Mapping[str, object] | None = None) -> None:
        super().__init__(
            message,
            code="vm-launch-failed",
            phase=ErrorPhase.VM,
            remediation="Inspect QEMU's stderr in the error context; KVM needs /dev/kvm access.",
            context=context,
            exit_code=ExitCode.VM,
        )


# ----------------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class DiskArtifact:
    """A per-run qcow2 overlay backed read-only by the verified base image.

    Only `QemuBackend.prepare` creates one, so `VmLaunchSpec.disk` cannot be the base image
    itself, which a guest would otherwise write to.

    Attributes:
        path: The overlay, `overlay.qcow2` in the run directory.
    """

    path: Path


# ----------------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class VmLaunchSpec:
    """Inputs for one QEMU launch.

    Attributes:
        disk: The run's overlay; the base image is never passed to QEMU directly.
        seed_image: NoCloud seed media, attached read-only.
        resources: vCPU, memory, and disk bounds.
        console: Sink receiving every byte of the serial console.
        name: QEMU guest name; restricted so it cannot inject QEMU option separators.
        network_mode: `nat` lets the guest reach outside networks through QEMU user
            networking; `restricted` isolates it, keeping only DHCP and the SSH forward.
    """

    disk: DiskArtifact
    seed_image: Path
    resources: ResourceSpec
    console: ConsoleSink
    name: str = "cloud-boot"
    network_mode: NetworkMode = "nat"

    def __post_init__(self) -> None:
        if self.network_mode not in _NETWORK_OPTIONS:
            raise ValueError(f"unsupported network mode: {self.network_mode!r}")
        if not _NAME_PATTERN.fullmatch(self.name):
            raise ValueError("VM name must be 1-64 lowercase letters, digits, '.', '_', or '-'")


# ----------------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class VmHandle:
    """A running guest and its loopback SSH endpoint.

    Attributes:
        process: The QEMU process.
        argv: The exact QEMU command line, recorded in the run's artifacts.
        ssh_host: Always `SSH_HOST`; carried so callers need not import it.
        ssh_port: The host port forwarded to the guest's port 22.
        launch_attempts: QEMU launches needed, counting retries after port conflicts; the run
            report does not include it yet.
    """

    process: ManagedProcess
    argv: tuple[str, ...]
    ssh_host: str
    ssh_port: int
    launch_attempts: int


# ----------------------------------------------------------------------------------------------------
class StopReason(StrEnum):
    """How QEMU ended during `QemuBackend.stop`.

    Attributes:
        EXITED: QEMU exited by itself, typically after the guest shut down.
        TERMINATED: QEMU exited after SIGTERM.
        KILLED: QEMU needed SIGKILL.
    """

    EXITED = "exited"
    TERMINATED = "terminated"
    KILLED = "killed"


# ----------------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class StopResult:
    """The outcome of stopping a guest.

    Attributes:
        reason: How QEMU ended.
        result: QEMU's exit status, stderr, and the console tail.
    """

    reason: StopReason
    result: CommandResult


# ----------------------------------------------------------------------------------------------------
def allocate_loopback_port() -> int:
    """Return a TCP port on 127.0.0.1 that was free a moment ago.

    The probe socket closes before QEMU binds the port, so another process can still take it in
    between; `QemuBackend.start` retries when QEMU reports that conflict.
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind((SSH_HOST, 0))
        return int(probe.getsockname()[1])


# ----------------------------------------------------------------------------------------------------
def build_qemu_argv(
    spec: VmLaunchSpec, ssh_port: int, *, qemu_binary: str = DEFAULT_QEMU_BINARY
) -> tuple[str, ...]:
    """Assemble the deterministic QEMU argument array for one launch.

    The guest gets KVM with the host CPU model, virtio disks, the serial console on stdout, no
    display or monitor, and QEMU user networking whose only host forward is loopback SSH. In
    `restricted` mode the network also gets `restrict=on`: the guest still gets an address from
    QEMU's DHCP and the SSH forward still works, since explicit forwards are exempt, but the
    guest cannot reach the host or any outside network.

    Args:
        spec: Disk, seed, resources, and guest name for the launch.
        ssh_port: Host port on 127.0.0.1 forwarded to guest port 22.
        qemu_binary: The QEMU system emulator to execute.

    Returns:
        The full argument array, starting with `qemu_binary`.

    Raises:
        ValueError: If `ssh_port` is not a valid TCP port.
    """
    if not 1 <= ssh_port <= 65535:
        raise ValueError("ssh_port must be between 1 and 65535")
    resources = spec.resources
    return (
        qemu_binary,
        "-name",
        spec.name,
        # No default devices and no host config files, so a spec yields the same guest anywhere.
        "-nodefaults",
        "-no-user-config",
        "-machine",
        # KVM only: without it QEMU exits at once rather than falling back to slow emulation.
        "q35,accel=kvm",
        "-cpu",
        "host",
        "-smp",
        str(resources.cpus),
        "-m",
        f"{resources.memory_mib}M",
        "-display",
        "none",
        "-serial",
        "stdio",
        # Explicit formats stop QEMU from probing them. The overlay comes first, so it is the
        # guest's first disk and the one the firmware boots; cloud-init finds the seed by label.
        "-drive",
        f"file={_option_path(spec.disk.path)},if=virtio,format=qcow2",
        "-drive",
        f"file={_option_path(spec.seed_image)},if=virtio,format=raw,readonly=on",
        "-netdev",
        f"user,id=net0{_NETWORK_OPTIONS[spec.network_mode]},hostfwd=tcp:{SSH_HOST}:{ssh_port}-:22",
        "-device",
        "virtio-net-pci,netdev=net0",
    )


# ----------------------------------------------------------------------------------------------------
def _option_path(path: Path) -> str:
    """Return `path` as an absolute QEMU option value.

    QEMU resolves a relative path against its own working directory, and it separates
    suboptions with "," so a literal comma is written as ",,".
    """
    return str(path.absolute()).replace(",", ",,")


# ----------------------------------------------------------------------------------------------------
class QemuBackend:
    """Process-only QEMU backend: overlay creation, launch with port retry, and bounded stop.

    Pass the same monotonic clock and sleeper to this backend and its `CommandRunner` so startup
    observation and shutdown deadlines are measured on one timeline.

    Args:
        runner: Runs `qemu-img` and starts QEMU.
        qemu_binary: The QEMU system emulator to execute.
        qemu_img_binary: The `qemu-img` executable.
        port_allocator: Returns a free loopback port for SSH forwarding.
        clock: Monotonic clock, shared with `runner`.
        sleeper: Waits between process polls.
        startup_window_seconds: How long QEMU must keep running for `start` to succeed.
        termination_seconds: The end of `stop`'s deadline reserved for SIGTERM and SIGKILL.

    Raises:
        ValueError: If a window is not positive and finite.
    """

    def __init__(
        self,
        runner: CommandRunner,
        *,
        qemu_binary: str = DEFAULT_QEMU_BINARY,
        qemu_img_binary: str = DEFAULT_QEMU_IMG_BINARY,
        port_allocator: PortAllocator = allocate_loopback_port,
        clock: Clock = time.monotonic,
        sleeper: Sleeper = time.sleep,
        startup_window_seconds: float = DEFAULT_STARTUP_WINDOW_SECONDS,
        termination_seconds: float = DEFAULT_TERMINATION_SECONDS,
    ) -> None:
        for value in (startup_window_seconds, termination_seconds):
            if not math.isfinite(value) or value <= 0:
                raise ValueError("startup and termination windows must be positive and finite")
        self._runner = runner
        self._qemu_binary = qemu_binary
        self._qemu_img_binary = qemu_img_binary
        self._port_allocator = port_allocator
        self._clock = clock
        self._sleeper = sleeper
        self._startup_window_seconds = startup_window_seconds
        self._termination_seconds = termination_seconds

    def prepare(
        self, image: VerifiedImage, run_dir: str | Path, *, disk_gib: int, deadline: float
    ) -> DiskArtifact:
        """Create `overlay.qcow2` in `run_dir`, backed read-only by the verified image.

        The backing path is absolute because qemu-img resolves a relative one against the
        overlay's directory. An existing overlay is never overwritten.

        Args:
            image: The checksum-verified base image.
            run_dir: The run's directory, which must already exist.
            disk_gib: Virtual size of the guest disk. qemu-img accepts a size below the base
                image's, so `ResourceSpec` keeps it at least 4 GiB.
            deadline: Monotonic deadline for qemu-img.

        Returns:
            The overlay, ready to pass to `start` in a `VmLaunchSpec`.

        Raises:
            ValueError: If `disk_gib` is not a positive integer.
            OverlayError: If the overlay already exists or qemu-img fails.
            ProcessStartError: If qemu-img cannot be executed.
            ProcessTimeoutError: If qemu-img does not finish by `deadline`.
        """
        if isinstance(disk_gib, bool) or not isinstance(disk_gib, int) or disk_gib <= 0:
            raise ValueError("disk_gib must be a positive integer")
        overlay = Path(run_dir) / "overlay.qcow2"
        # qemu-img create overwrites an existing file, so this check is what protects it.
        if overlay.exists() or overlay.is_symlink():
            raise OverlayError("overlay already exists", context={"path": str(overlay)})
        backing = image.path.absolute()
        # -F names the backing format, so a base image that is not qcow2 fails instead of being
        # probed.
        argv = (
            self._qemu_img_binary,
            "create",
            "-q",
            "-f",
            "qcow2",
            "-F",
            "qcow2",
            "-b",
            str(backing),
            str(overlay),
            f"{disk_gib}G",
        )
        result = self._runner.run(CommandSpec(argv, name="qemu-img"), deadline=deadline)
        if not result.succeeded:
            overlay.unlink(missing_ok=True)
            raise OverlayError(
                "qemu-img could not create the overlay",
                context={"returncode": result.returncode, "stderr": result.stderr_tail()},
            )
        return DiskArtifact(path=overlay)

    def start(self, spec: VmLaunchSpec) -> VmHandle:
        """Launch QEMU and return once it survives the startup window.

        The console streams to `spec.console`; only a bounded tail stays in memory. After a
        forwarding-port conflict QEMU is relaunched on a fresh port, up to `MAX_LAUNCH_ATTEMPTS`
        launches in all; any other early exit fails immediately.

        Returns:
            The running guest. The caller must end it with `stop`.

        Raises:
            VmLaunchError: If QEMU exits during the startup window.
            ProcessStartError: If the QEMU binary cannot be executed.
        """
        attempt = 0
        while True:
            attempt += 1
            port = self._port_allocator()
            argv = build_qemu_argv(spec, port, qemu_binary=self._qemu_binary)
            process = self._runner.start(
                CommandSpec(argv, name="qemu", capture_limit_bytes=CONSOLE_CAPTURE_LIMIT_BYTES),
                StreamSinks(stdout=spec.console),
            )
            try:
                early_exit = self._await_startup(process)
            except BaseException:
                # QEMU runs in its own session, so a terminal Ctrl-C never reaches it: stop it
                # here, even on KeyboardInterrupt, without masking the original exception.
                with contextlib.suppress(Exception):
                    process.stop(timeout=self._termination_seconds)
                raise
            if early_exit is None:
                return VmHandle(
                    process=process,
                    argv=argv,
                    ssh_host=SSH_HOST,
                    ssh_port=port,
                    launch_attempts=attempt,
                )
            # QEMU exits at once when another process took the port after allocation.
            port_conflict = _PORT_CONFLICT_MARKER in early_exit.stderr
            if port_conflict and attempt < MAX_LAUNCH_ATTEMPTS:
                continue
            message = (
                f"QEMU could not bind an SSH forwarding port after {attempt} attempts"
                if port_conflict
                else "QEMU exited during startup"
            )
            raise VmLaunchError(
                message,
                context={
                    "returncode": early_exit.returncode,
                    "stderr": early_exit.stderr_tail(),
                    "attempts": attempt,
                    "port_conflict": port_conflict,
                },
            )

    def _await_startup(self, process: ManagedProcess) -> CommandResult | None:
        """Poll QEMU until it exits or the startup window ends.

        Returns:
            QEMU's result if it exited during the window, with its output fully collected, or
            `None` if it is still running.
        """
        end = self._clock() + self._startup_window_seconds
        while True:
            if process.poll() is not None:
                return process.wait(timeout=self._termination_seconds)
            remaining = end - self._clock()
            if remaining <= 0:
                return None
            self._sleeper(min(_POLL_INTERVAL_SECONDS, remaining))

    def stop(self, handle: VmHandle, *, deadline: float) -> StopResult:
        """Wait for QEMU to exit, then escalate to SIGTERM and SIGKILL within `deadline`.

        The caller requests guest shutdown first (for example over SSH). The last
        `termination_seconds` before `deadline` are reserved for process-group signals, so the
        whole stop never outlasts the caller's deadline.

        Returns:
            How QEMU ended, with its exit status and captured output.

        Raises:
            ValueError: If `deadline` is not finite.
            ProcessTimeoutError: If QEMU survives SIGKILL until `deadline`.
        """
        if not math.isfinite(deadline):
            raise ValueError("deadline must be finite")
        process = handle.process
        # Phase 1: leave the guest time to shut down on its own.
        signal_from = max(self._clock(), deadline - self._termination_seconds)
        while process.poll() is None:
            remaining = signal_from - self._clock()
            if remaining <= 0:
                break
            self._sleeper(min(_POLL_INTERVAL_SECONDS, remaining))
        if process.poll() is not None:
            return StopResult(StopReason.EXITED, process.wait(deadline=deadline))
        result = process.stop(deadline=deadline)
        # QEMU handles SIGTERM by shutting down and exits 0 (checked against QEMU 8.2), so only
        # -SIGKILL tells KILLED from TERMINATED; EXITED is known by the branch above, not the code.
        killed = result.returncode == -signal.SIGKILL
        return StopResult(StopReason.KILLED if killed else StopReason.TERMINATED, result)
