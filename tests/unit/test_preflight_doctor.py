"""Unit tests for host preflight, `cloud-boot doctor`, and the explicit skip policy.

Every check runs against injected host facts, so these tests cover hosts this machine is not:
macOS, ARM, no KVM, missing packages, read-only directories, and full disks.
"""

from __future__ import annotations

import io
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from coordinator_fakes import SCENARIO

from cloud_boot.cli import main
from cloud_boot.coordinator import RunResult, production_dependencies
from cloud_boot.errors import ErrorPhase, ExitCode
from cloud_boot.preflight import (
    KVM_PROBE_SECONDS,
    MIN_ARTIFACT_FREE_BYTES,
    MIN_CACHE_FREE_BYTES,
    CheckResult,
    CheckStatus,
    HostUnavailableError,
    check_host,
    require_host,
)
from cloud_boot.process import (
    CommandResult,
    CommandRunner,
    CommandSpec,
    ProcessStartError,
    ProcessTimeoutError,
)
from cloud_boot.scenario import LoadedScenario

PLENTY = 100 * 1024**3


# ----------------------------------------------------------------------------------------------------
# A host where everything works, and ways to break it


class ProbeRunner(CommandRunner):
    """Answers the KVM probe: QEMU stays up (`alive`), exits with an error, or cannot start."""

    def __init__(self, outcome: str = "alive") -> None:
        super().__init__()
        self.outcome = outcome
        self.specs: list[CommandSpec] = []
        self.timeouts: list[float | None] = []

    def run(self, spec: CommandSpec, *, timeout: float | None = None, **_: Any) -> CommandResult:
        self.specs.append(spec)
        self.timeouts.append(timeout)
        if self.outcome == "alive":
            raise ProcessTimeoutError()
        if self.outcome == "unstartable":
            raise ProcessStartError("unable to start host command")
        stderr = b"qemu-system-x86_64: -accel kvm: failed to initialize kvm: Permission denied\n"
        return CommandResult(spec.argv, 1, b"", stderr, 0.01)


def host(tmp_path: Path, **overrides: Any) -> tuple[CheckResult, ...]:
    keyring = tmp_path / "keyring.gpg"
    keyring.touch()
    kvm = tmp_path / "kvm"
    kvm.touch()
    facts: dict[str, Any] = {
        "cache_dir": tmp_path / "cache" / "cloud-boot",
        "artifact_root": tmp_path / "state" / "cloud-boot",
        "trusted_keyring": keyring,
        "runner": ProbeRunner(),
        "kvm_device": kvm,
        "which": lambda name: f"/usr/bin/{name}",
        "access": lambda _path, _mode: True,
        "disk_free": lambda _path: PLENTY,
        "system": lambda: "Linux",
        "machine": lambda: "x86_64",
    }
    facts.update(overrides)
    return check_host(**facts)


def by_name(results: Sequence[CheckResult]) -> dict[str, CheckResult]:
    return {result.name: result for result in results}


def failed(results: Sequence[CheckResult]) -> list[str]:
    return [result.name for result in results if result.status == CheckStatus.FAILED]


# ----------------------------------------------------------------------------------------------------
# Every capability


def test_a_good_host_passes_every_check(tmp_path: Path) -> None:
    results = host(tmp_path)

    assert [r.name for r in results] == [
        "platform",
        "command:qemu-system-x86_64",
        "command:qemu-img",
        "command:gpgv",
        "command:ssh",
        "command:scp",
        "command:ssh-keygen",
        "kvm-device",
        "kvm-probe",
        "trusted-keyring",
        "cache-dir",
        "cache-space",
        "artifact-dir",
        "artifact-space",
    ]
    assert all(r.status == CheckStatus.PASSED for r in results)
    require_host(results)  # No error.


@pytest.mark.parametrize(("system", "machine"), [("Darwin", "x86_64"), ("Linux", "aarch64")])
def test_only_x86_64_linux_is_supported(tmp_path: Path, system: str, machine: str) -> None:
    platform = by_name(host(tmp_path, system=lambda: system, machine=lambda: machine))["platform"]

    assert platform.status == CheckStatus.FAILED
    assert "x86_64 Linux" in (platform.remediation or "")


@pytest.mark.parametrize(
    ("command", "package"),
    [
        ("qemu-system-x86_64", "qemu-system-x86"),
        ("qemu-img", "qemu-utils"),
        ("gpgv", "gpgv"),
        ("ssh", "openssh-client"),
        ("scp", "openssh-client"),
        ("ssh-keygen", "openssh-client"),
    ],
)
def test_each_missing_command_names_its_package(tmp_path: Path, command: str, package: str) -> None:
    results = host(tmp_path, which=lambda name: None if name == command else f"/usr/bin/{name}")

    assert failed(results) == [f"command:{command}"]
    assert by_name(results)[f"command:{command}"].remediation == f"install the {package} package"


def test_missing_kvm_device_fails_and_skips_the_probe(tmp_path: Path) -> None:
    runner = ProbeRunner()
    results = by_name(host(tmp_path, kvm_device=tmp_path / "absent", runner=runner))

    assert results["kvm-device"].status == CheckStatus.FAILED
    assert "does not exist" in results["kvm-device"].detail
    assert results["kvm-probe"].status == CheckStatus.NOT_CHECKED
    assert runner.specs == []


def test_unwritable_kvm_device_fails(tmp_path: Path) -> None:
    kvm = tmp_path / "kvm"

    results = host(tmp_path, access=lambda path, _mode: path != kvm)

    assert by_name(results)["kvm-device"].detail == f"no read/write access to {kvm}"


def test_probe_without_qemu_is_not_checked_and_never_passes(tmp_path: Path) -> None:
    results = by_name(
        host(tmp_path, which=lambda name: None if "qemu-system" in name else f"/usr/bin/{name}")
    )

    assert results["kvm-probe"].status == CheckStatus.NOT_CHECKED


def test_probe_runs_qemu_with_kvm_paused_for_a_moment(tmp_path: Path) -> None:
    runner = ProbeRunner()

    results = by_name(host(tmp_path, runner=runner))

    assert results["kvm-probe"].status == CheckStatus.PASSED
    (spec,) = runner.specs
    assert spec.argv[:3] == ("/usr/bin/qemu-system-x86_64", "-accel", "kvm")
    assert "-S" in spec.argv
    assert runner.timeouts == [KVM_PROBE_SECONDS]


@pytest.mark.parametrize("outcome", ["exits", "unstartable"])
def test_a_failing_probe_quotes_the_reason(tmp_path: Path, outcome: str) -> None:
    probe = by_name(host(tmp_path, runner=ProbeRunner(outcome)))["kvm-probe"]

    assert probe.status == CheckStatus.FAILED
    assert probe.kvm is True
    if outcome == "exits":
        assert probe.detail.endswith("failed to initialize kvm: Permission denied")


def test_missing_keyring_fails(tmp_path: Path) -> None:
    keyring = by_name(host(tmp_path, trusted_keyring=tmp_path / "absent.gpg"))["trusted-keyring"]

    assert keyring.status == CheckStatus.FAILED
    assert keyring.remediation == "install the ubuntu-keyring package"


def test_unwritable_directory_fails_and_skips_its_space_check(tmp_path: Path) -> None:
    (tmp_path / "cache").mkdir()  # The nearest existing parent, which is the one checked.
    results = by_name(host(tmp_path, access=lambda path, _mode: "cache" not in str(path)))

    assert results["cache-dir"].status == CheckStatus.FAILED
    assert "not writable" in results["cache-dir"].detail
    assert results["cache-space"].status == CheckStatus.NOT_CHECKED
    assert results["artifact-dir"].status == CheckStatus.PASSED


def test_a_file_in_the_way_of_a_directory_fails(tmp_path: Path) -> None:
    blocker = tmp_path / "state"
    blocker.write_text("not a directory")

    artifact = by_name(host(tmp_path))["artifact-dir"]

    assert artifact.status == CheckStatus.FAILED
    assert f"{blocker} is not a directory" in artifact.detail


@pytest.mark.parametrize(
    ("label", "minimum"), [("cache", MIN_CACHE_FREE_BYTES), ("artifact", MIN_ARTIFACT_FREE_BYTES)]
)
def test_too_little_space_fails(tmp_path: Path, label: str, minimum: int) -> None:
    def disk_free(path: Path) -> int:
        return minimum - 1 if path == tmp_path else PLENTY

    results = by_name(host(tmp_path, disk_free=disk_free))

    assert results[f"{label}-space"].status == CheckStatus.FAILED


def test_checks_never_change_the_host(tmp_path: Path) -> None:
    host(tmp_path)

    assert not (tmp_path / "cache").exists()
    assert not (tmp_path / "state").exists()


# ----------------------------------------------------------------------------------------------------
# Aggregation and the skip rule


def test_every_failure_is_reported_at_once_with_deduplicated_hints(tmp_path: Path) -> None:
    results = host(
        tmp_path,
        which=lambda name: None if name in {"ssh", "scp", "gpgv"} else f"/usr/bin/{name}",
        kvm_device=tmp_path / "absent",
        system=lambda: "Darwin",
    )

    with pytest.raises(HostUnavailableError) as caught:
        require_host(results)

    error = caught.value
    assert error.exit_code == ExitCode.HOST_UNAVAILABLE
    assert error.phase == ErrorPhase.HOST
    assert error.context["failed_checks"] == [
        "platform",
        "command:gpgv",
        "command:ssh",
        "command:scp",
        "kvm-device",
    ]
    assert error.context["skippable"] is False
    assert error.remediation is not None
    assert error.remediation.count("install the openssh-client package") == 1
    assert len(error.context["checks"]) == len(results)  # type: ignore[arg-type]


def test_kvm_only_failures_are_skippable(tmp_path: Path) -> None:
    with pytest.raises(HostUnavailableError) as caught:
        require_host(host(tmp_path, runner=ProbeRunner("exits")))

    assert caught.value.context["skippable"] is True


# ----------------------------------------------------------------------------------------------------
# doctor


def doctor(results: Sequence[CheckResult], *flags: str) -> tuple[int, str, str]:
    stdout, stderr = io.StringIO(), io.StringIO()
    code = main(
        ["doctor", *flags],
        stdout=stdout,
        stderr=stderr,
        environ={"HOME": "/nonexistent"},
        host_checks=lambda _environ: results,
    )
    return code, stdout.getvalue(), stderr.getvalue()


def test_doctor_lists_every_check_and_exits_0_when_all_pass(tmp_path: Path) -> None:
    code, stdout, stderr = doctor(host(tmp_path))

    lines = stdout.splitlines()
    assert code == 0
    assert stderr == ""
    assert len(lines) == 15
    assert all(line.startswith("PASS") for line in lines[:-1])
    assert lines[-1] == "all checks passed"


def test_doctor_shows_failures_hints_and_unchecked_never_as_pass(tmp_path: Path) -> None:
    results = host(
        tmp_path, kvm_device=tmp_path / "absent", which=lambda n: None if n == "scp" else f"/b/{n}"
    )

    code, stdout, _ = doctor(results)

    assert code == ExitCode.HOST_UNAVAILABLE
    assert "FAIL  command:scp" in stdout
    assert "hint: install the openssh-client package" in stdout
    assert "FAIL  kvm-device" in stdout
    probe_line = next(line for line in stdout.splitlines() if "kvm-probe" in line)
    assert probe_line.startswith("----")
    assert stdout.splitlines()[-1] == "2 of 14 checks failed"


def test_doctor_json_is_one_machine_readable_document(tmp_path: Path) -> None:
    code, stdout, _ = doctor(host(tmp_path, runner=ProbeRunner("exits")), "--format", "json")

    document = json.loads(stdout)
    assert code == ExitCode.HOST_UNAVAILABLE
    assert document["ok"] is False
    assert document["exit_code"] == ExitCode.HOST_UNAVAILABLE
    assert document["skippable"] is True
    probe = next(check for check in document["checks"] if check["name"] == "kvm-probe")
    assert probe == {
        "name": "kvm-probe",
        "status": "failed",
        "detail": probe["detail"],
        "remediation": probe["remediation"],
        "kvm": True,
    }


# ----------------------------------------------------------------------------------------------------
# run and the skip policy


def run_cli(tmp_path: Path, error: HostUnavailableError, *flags: str) -> tuple[int, str, str]:
    scenario = tmp_path / "basic-boot.yaml"
    scenario.write_text(SCENARIO)

    class Refused:
        def run(self, _loaded: LoadedScenario) -> RunResult:
            return RunResult(error.exit_code, "error", None, None, error)

    stdout, stderr = io.StringIO(), io.StringIO()
    code = main(
        ["run", str(scenario), *flags],
        stdout=stdout,
        stderr=stderr,
        environ={"HOME": "/nonexistent"},
        runner_factory=lambda _progress, _environ, _context: Refused(),
    )
    return code, stdout.getvalue(), stderr.getvalue()


def host_error(tmp_path: Path, **overrides: Any) -> HostUnavailableError:
    with pytest.raises(HostUnavailableError) as caught:
        require_host(host(tmp_path, **overrides))
    return caught.value


def test_run_fails_on_a_required_check_without_the_policy(tmp_path: Path) -> None:
    code, stdout, stderr = run_cli(tmp_path, host_error(tmp_path, runner=ProbeRunner("exits")))

    assert code == ExitCode.HOST_UNAVAILABLE
    assert stdout == ""
    assert "ERROR host: kvm-probe: QEMU could not use KVM" in stderr
    assert "SKIP" not in stderr


def test_explicit_policy_skips_a_host_without_kvm_with_exit_77(tmp_path: Path) -> None:
    error = host_error(tmp_path, kvm_device=tmp_path / "absent")

    code, stdout, stderr = run_cli(tmp_path, error, "--skip-unavailable-host")

    assert code == int(ExitCode.SKIPPED) == 77
    assert stdout == ""  # No run directory: nothing ran.
    assert stderr.splitlines()[-1].startswith("SKIP host: run skipped, KVM is unavailable:")
    assert "ERROR" not in stderr
    assert "PASS" not in stderr


def test_policy_never_skips_a_host_missing_more_than_kvm(tmp_path: Path) -> None:
    error = host_error(
        tmp_path,
        kvm_device=tmp_path / "absent",
        which=lambda n: None if n == "qemu-img" else f"/b/{n}",
    )

    code, _, stderr = run_cli(tmp_path, error, "--skip-unavailable-host")

    assert code == ExitCode.HOST_UNAVAILABLE
    assert "not skipped: --skip-unavailable-host covers only missing KVM" in stderr
    assert "ERROR host:" in stderr


def test_skip_is_a_distinct_json_record(tmp_path: Path) -> None:
    error = host_error(tmp_path, kvm_device=tmp_path / "absent")

    _, _, stderr = run_cli(tmp_path, error, "--skip-unavailable-host", "--log-format", "json")

    record = json.loads(stderr.splitlines()[-1])
    assert record["level"] == "warning"
    assert record["skipped"] is True
    assert record["exit_code"] == 77
    assert record["failed_checks"] == ["kvm-device"]


# ----------------------------------------------------------------------------------------------------
# Production wiring


def test_production_preflight_checks_the_runs_own_directories(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, Any] = {}

    def fake_check_host(**kwargs: Any) -> tuple[CheckResult, ...]:
        seen.update(kwargs)
        return ()

    monkeypatch.setattr("cloud_boot.coordinator.check_host", fake_check_host)
    deps = production_dependencies(cache_dir=tmp_path / "c", artifact_root=tmp_path / "a")

    deps.preflight()

    assert (seen["cache_dir"], seen["artifact_root"]) == (tmp_path / "c", tmp_path / "a")
    assert isinstance(seen["runner"], CommandRunner)


def test_host_error_default_hint_is_kept_for_direct_use() -> None:
    error = HostUnavailableError("no read/write access to /dev/kvm")

    assert error.remediation is not None
    assert error.remediation.startswith("Install qemu-system-x86")


def test_skipped_exit_code_is_77() -> None:
    assert int(ExitCode.SKIPPED) == 77
