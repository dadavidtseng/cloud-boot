# ----------------------------------------------------------------------------------------------------
# preflight.py
# ----------------------------------------------------------------------------------------------------

"""Host preflight: every capability a run needs, checked together, before any costly work.

`check_host` runs every check and returns all results, so `cloud-boot doctor` can show the
whole picture and a failing `run` can name every problem at once instead of the first. The
checks only look: they never install packages, change permissions, or create directories.

`require_host` turns the failed checks among those results into one `HostUnavailableError`. Its
context says whether the failures are all about KVM, the one capability a CI runner may
legitimately lack; only then may `--skip-unavailable-host` report the run as skipped instead of
failed.
"""

# ----------------------------------------------------------------------------------------------------
from __future__ import annotations

import os
import platform
import shutil
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from .errors import CloudBootError, ErrorPhase, ExitCode
from .image_store import DEFAULT_TRUSTED_KEYRING
from .process import CommandRunner, CommandSpec, ProcessStartError, ProcessTimeoutError

# ----------------------------------------------------------------------------------------------------
__all__ = [
    "KVM_DEVICE",
    "KVM_PROBE_SECONDS",
    "MIN_ARTIFACT_FREE_BYTES",
    "MIN_CACHE_FREE_BYTES",
    "CheckResult",
    "CheckStatus",
    "HostUnavailableError",
    "check_host",
    "require_host",
]

# ----------------------------------------------------------------------------------------------------
KVM_DEVICE = Path("/dev/kvm")
# The image is about 600 MB; the overlay, logs, and seed of one run fit comfortably in 2 GiB.
MIN_CACHE_FREE_BYTES = 1024**3
MIN_ARTIFACT_FREE_BYTES = 2 * 1024**3
# A QEMU that fails to initialize KVM exits within milliseconds; one still running after this
# long has KVM working.
KVM_PROBE_SECONDS = 1.0

# Host commands a run uses, with the Ubuntu package that provides each.
_COMMANDS = {
    "qemu-system-x86_64": "qemu-system-x86",
    "qemu-img": "qemu-utils",
    "gpgv": "gpgv",
    "ssh": "openssh-client",
    "scp": "openssh-client",
    "ssh-keygen": "openssh-client",
}
_SUPPORTED_MACHINES = frozenset({"x86_64", "amd64"})
_KVM_REMEDIATION = (
    "give your user read/write access to /dev/kvm (for example, add it to the kvm group and log "
    "in again), and enable virtualization in the firmware or the hypervisor"
)
_DEFAULT_REMEDIATION = (
    "Install qemu-system-x86, qemu-utils, and openssh-client, and give your user read/write "
    "access to /dev/kvm (for example, add it to the kvm group and log in again)."
)


# ----------------------------------------------------------------------------------------------------
class CheckStatus(StrEnum):
    """The result of one capability check.

    Attributes:
        PASSED: The capability is present.
        FAILED: The capability is missing; `detail` and `remediation` say why and what to do.
        NOT_CHECKED: A check it depends on failed, so it could not run; never a pass.
    """

    PASSED = "passed"
    FAILED = "failed"
    NOT_CHECKED = "not_checked"


# ----------------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class CheckResult:
    """One capability check.

    Attributes:
        name: Stable identifier, such as `kvm-device` or `command:qemu-img`.
        status: Whether the capability is present.
        detail: What was found, in one line.
        remediation: What to do about a failure, or `None`.
        kvm: The check is about KVM, the one capability `--skip-unavailable-host` may skip.
    """

    name: str
    status: CheckStatus
    detail: str
    remediation: str | None = None
    kvm: bool = False

    def as_dict(self) -> dict[str, object]:
        """Return the result as JSON-ready values, for `doctor --format json` and reports."""
        return {
            "name": self.name,
            "status": self.status.value,
            "detail": self.detail,
            "remediation": self.remediation,
            "kvm": self.kvm,
        }


# ----------------------------------------------------------------------------------------------------
class HostUnavailableError(CloudBootError):
    """Required host capabilities are missing; the message lists every one of them.

    Args:
        message: Every failed check, in one line.
        context: Diagnostics; from `require_host`, the failed check names, every result, and
            whether all failures are about KVM (`skippable`).
        remediation: What to do; defaults to installing the host packages and joining the
            `kvm` group.
    """

    def __init__(
        self,
        message: str,
        *,
        context: Mapping[str, object] | None = None,
        remediation: str | None = None,
    ) -> None:
        super().__init__(
            message,
            code="host-unavailable",
            phase=ErrorPhase.HOST,
            remediation=remediation or _DEFAULT_REMEDIATION,
            context=context,
            exit_code=ExitCode.HOST_UNAVAILABLE,
        )


# ----------------------------------------------------------------------------------------------------
def check_host(
    *,
    cache_dir: Path,
    artifact_dir: Path,
    trusted_keyring: Path = DEFAULT_TRUSTED_KEYRING,
    qemu_binary: str = "qemu-system-x86_64",
    runner: CommandRunner | None = None,
    kvm_device: Path = KVM_DEVICE,
    which: Callable[[str], str | None] = shutil.which,
    access: Callable[[Path, int], bool] = os.access,
    disk_free: Callable[[Path], int] = lambda path: shutil.disk_usage(path).free,
    system: Callable[[], str] = platform.system,
    machine: Callable[[], str] = platform.machine,
) -> tuple[CheckResult, ...]:
    """Run every capability check and return all results, in a stable order.

    Only the QEMU KVM probe starts a process: QEMU with KVM and no machine, paused, for
    `KVM_PROBE_SECONDS`. Everything else inspects the host without changing it.

    Args:
        cache_dir: Where images are cached; it may not exist yet.
        artifact_dir: Where run directories go; it may not exist yet.
        trusted_keyring: The keyring that authenticates Ubuntu's image manifests.
        qemu_binary: The QEMU the run will use: a command name or a path. It is what
            `command:qemu-system-x86_64` checks and what the KVM probe starts.
        runner: Runs the KVM probe; defaults to a new `CommandRunner`.
        kvm_device: The KVM device node.
        which: Finds a command on `PATH`.
        access: Tests file permissions, like `os.access`.
        disk_free: Free bytes on the file system holding a path.
        system: The operating system name, like `platform.system`.
        machine: The CPU architecture, like `platform.machine`.
    """
    results = [_check_platform(system(), machine())]
    # The configured QEMU is looked up under the standard name, so results keep stable names.
    lookup = {name: qemu_binary if name == "qemu-system-x86_64" else name for name in _COMMANDS}
    commands = {name: which(lookup[name]) for name in _COMMANDS}
    results.extend(_check_command(name, path) for name, path in commands.items())
    device = _check_kvm_device(kvm_device, access)
    results.append(device)
    results.append(
        _probe_kvm(runner or CommandRunner(), commands["qemu-system-x86_64"], device.status)
    )
    results.append(_check_keyring(trusted_keyring, access))
    for label, directory, minimum in (
        ("cache", cache_dir, MIN_CACHE_FREE_BYTES),
        ("artifact", artifact_dir, MIN_ARTIFACT_FREE_BYTES),
    ):
        writable = _check_writable(label, directory, access)
        results.append(writable)
        results.append(_check_space(label, directory, minimum, writable.status, disk_free))
    return tuple(results)


# ----------------------------------------------------------------------------------------------------
def require_host(results: Sequence[CheckResult]) -> None:
    """Raise one error naming every failed check in `results`, or return if none failed.

    Raises:
        HostUnavailableError: One or more checks failed. Its context holds `failed_checks`,
            every result under `checks`, and `skippable`: true when every failure is about KVM.
    """
    failed = [result for result in results if result.status == CheckStatus.FAILED]
    if not failed:
        return
    remediations = list(dict.fromkeys(r.remediation for r in failed if r.remediation))
    raise HostUnavailableError(
        "; ".join(f"{result.name}: {result.detail}" for result in failed),
        context={
            "failed_checks": [result.name for result in failed],
            "checks": [result.as_dict() for result in results],
            "skippable": all(result.kvm for result in failed),
        },
        remediation="; ".join(remediations) if remediations else None,
    )


# ----------------------------------------------------------------------------------------------------
def _check_platform(system: str, machine: str) -> CheckResult:
    """Pass only Linux on x86_64, the one platform cloud-boot supports."""
    if system == "Linux" and machine.lower() in _SUPPORTED_MACHINES:
        return CheckResult("platform", CheckStatus.PASSED, f"{system} {machine}")
    return CheckResult(
        "platform",
        CheckStatus.FAILED,
        f"{system} {machine} is not supported; cloud-boot needs Linux on x86_64",
        "run cloud-boot on an x86_64 Linux host",
    )


# ----------------------------------------------------------------------------------------------------
def _check_command(name: str, path: str | None) -> CheckResult:
    """Pass if `name` is on `PATH`; otherwise name the package that provides it."""
    if path is not None:
        return CheckResult(f"command:{name}", CheckStatus.PASSED, path)
    return CheckResult(
        f"command:{name}",
        CheckStatus.FAILED,
        f"{name} is not on PATH",
        f"install the {_COMMANDS[name]} package",
    )


# ----------------------------------------------------------------------------------------------------
def _check_kvm_device(device: Path, access: Callable[[Path, int], bool]) -> CheckResult:
    """Check that the KVM device exists and is readable and writable."""
    if not device.exists():
        detail = f"{device} does not exist, so KVM acceleration is unavailable"
    elif not access(device, os.R_OK | os.W_OK):
        detail = f"no read/write access to {device}"
    else:
        return CheckResult(
            "kvm-device", CheckStatus.PASSED, f"{device} is readable and writable", kvm=True
        )
    return CheckResult("kvm-device", CheckStatus.FAILED, detail, _KVM_REMEDIATION, kvm=True)


# ----------------------------------------------------------------------------------------------------
def _probe_kvm(runner: CommandRunner, qemu: str | None, device: CheckStatus) -> CheckResult:
    """Start QEMU with KVM, paused and with no machine, and see whether it stays up."""
    if qemu is None or device != CheckStatus.PASSED:
        return CheckResult(
            "kvm-probe",
            CheckStatus.NOT_CHECKED,
            "needs qemu-system-x86_64 and a usable /dev/kvm",
            kvm=True,
        )
    argv = (qemu, "-accel", "kvm", "-machine", "none", "-nodefaults", "-display", "none")
    spec = CommandSpec((*argv, "-monitor", "none", "-serial", "none", "-S"), name="kvm-probe")
    try:
        result = runner.run(spec, timeout=KVM_PROBE_SECONDS)
    except ProcessTimeoutError:
        # Still running when the probe ended, so KVM initialized; the runner stopped it.
        return CheckResult("kvm-probe", CheckStatus.PASSED, "QEMU initialized KVM", kvm=True)
    except ProcessStartError as e:
        return CheckResult("kvm-probe", CheckStatus.FAILED, e.message, _KVM_REMEDIATION, kvm=True)
    reason = result.stderr_tail(512).strip().splitlines()
    return CheckResult(
        "kvm-probe",
        CheckStatus.FAILED,
        f"QEMU could not use KVM: {reason[-1] if reason else f'exit status {result.returncode}'}",
        _KVM_REMEDIATION,
        kvm=True,
    )


# ----------------------------------------------------------------------------------------------------
def _check_keyring(keyring: Path, access: Callable[[Path, int], bool]) -> CheckResult:
    """Check that the keyring for authenticating image manifests is readable."""
    if keyring.is_file() and access(keyring, os.R_OK):
        return CheckResult("trusted-keyring", CheckStatus.PASSED, str(keyring))
    return CheckResult(
        "trusted-keyring",
        CheckStatus.FAILED,
        f"{keyring} is missing or unreadable, so downloaded images cannot be authenticated",
        "install the ubuntu-keyring package",
    )


# ----------------------------------------------------------------------------------------------------
def _check_writable(label: str, directory: Path, access: Callable[[Path, int], bool]) -> CheckResult:
    """Check that `directory` exists and is writable, or could be created by this user."""
    existing = _existing_ancestor(directory)
    name = f"{label}-dir"
    if not existing.is_dir():
        return CheckResult(
            name,
            CheckStatus.FAILED,
            f"{existing} is not a directory, so {directory} cannot be created",
            f"remove or move {existing}, or choose another {label} directory",
        )
    if access(existing, os.W_OK | os.X_OK):
        where = "exists" if existing == directory.absolute() else f"can be created in {existing}"
        return CheckResult(name, CheckStatus.PASSED, f"{directory} {where}")
    return CheckResult(
        name,
        CheckStatus.FAILED,
        f"{existing} is not writable, so {directory} cannot be used",
        f"make {existing} writable for your user, or choose another {label} directory",
    )


# ----------------------------------------------------------------------------------------------------
def _existing_ancestor(path: Path) -> Path:
    """Return `path` or its nearest existing ancestor: where it would be created."""
    current = path.absolute()
    while not current.exists() and current != current.parent:
        current = current.parent
    return current


# ----------------------------------------------------------------------------------------------------
def _check_space(
    label: str,
    directory: Path,
    minimum: int,
    writable: CheckStatus,
    disk_free: Callable[[Path], int],
) -> CheckResult:
    """Check free space where `directory` lives; not checked if it is unusable."""
    name = f"{label}-space"
    if writable != CheckStatus.PASSED:
        return CheckResult(name, CheckStatus.NOT_CHECKED, f"needs a usable {label} directory")
    free = disk_free(_existing_ancestor(directory))
    detail = f"{free / 1024**3:.1f} GiB free, {minimum / 1024**3:.0f} GiB needed"
    if free >= minimum:
        return CheckResult(name, CheckStatus.PASSED, detail)
    return CheckResult(
        name, CheckStatus.FAILED, detail, f"free up space under {_existing_ancestor(directory)}"
    )
