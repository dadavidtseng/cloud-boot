"""Integration tests for the timing-baseline scenario and the identity its reports share.

The coordinator runs the shipped `scenarios/timing-baseline.yaml` with its real seed builder,
run workspace, assertions, diagnostics, and report. Only the VM is simulated: each run's guest
reports the same cloud-init steps with different durations, as repeated boots do, and runs may
boot different image builds. The comparator matches reports on what must stay the same.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
import yaml

from cloud_boot.artifacts import RunWorkspace
from cloud_boot.assertions import CLOUD_INIT_STATUS_SCRIPT
from cloud_boot.coordinator import RunCoordinator, RunDependencies
from cloud_boot.diagnostics import ANALYZE_SCRIPT, STATUS_POLL_SCRIPT
from cloud_boot.image_store import VerifiedImage
from cloud_boot.models import CloudInitStatusAssertion, ImageSpec
from cloud_boot.process import CommandResult
from cloud_boot.report import REPORT_FILENAME, RunReportV1, read_report
from cloud_boot.scenario import LoadedScenario, load_scenario
from cloud_boot.seed import SeedArtifact, build_seed
from cloud_boot.ssh import AccessIdentity, GuestResult
from cloud_boot.vm import DiskArtifact, StopReason, StopResult, VmHandle, VmLaunchSpec

SCENARIO = Path(__file__).resolve().parents[2] / "scenarios" / "timing-baseline.yaml"
STARTED = datetime(2026, 12, 3, 10, 0, tzinfo=UTC)
PUBLIC_KEY = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIIntegrationTestKey cloud-boot-run"
DONE = {"status": "done", "extended_status": "done", "datasource": "nocloud"}

# What cloud-init does in a first boot with nothing to configure: each stage and its steps.
BOOT_STEPS: dict[str, list[str]] = {
    "init-local": ["init-local/search-NoCloud"],
    "init-network": ["init-network/config-growpart", "init-network/config-ssh"],
    "modules-config": ["modules-config/config-locale"],
    "modules-final": ["modules-final/config-final_message"],
}


def analyze_dump(scale: float) -> list[dict[str, Any]]:
    """`cloud-init analyze dump` events for one boot, every step taking `scale` times as long."""
    events: list[dict[str, Any]] = []
    now = 100.0
    for stage, steps in BOOT_STEPS.items():
        events.append({"name": stage, "event_type": "start", "timestamp": now})
        for step in steps:
            events.append({"name": step, "event_type": "start", "timestamp": now})
            now += 0.1 * scale
            events.append(
                {"name": step, "event_type": "finish", "timestamp": now, "result": "SUCCESS"}
            )
        now += 0.05 * scale
        events.append({"name": stage, "event_type": "finish", "timestamp": now, "result": "SUCCESS"})
        now += 0.5
    return events


# ----------------------------------------------------------------------------------------------------
class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


class Process:
    sink_failures = ()


def guest(exit_status: int = 0, stdout: bytes = b"") -> GuestResult:
    return GuestResult(exit_status, stdout, b"", 0.1)


class TimedGuest:
    """Image store, VM backend, and guest for one run whose cloud-init takes `scale` times as long.

    `digest` names the image build the run boots, since comparisons often span image builds.
    """

    def __init__(self, tmp_path: Path, *, scale: float, digest: str) -> None:
        self.tmp_path = tmp_path
        self.scale = scale
        self.digest = digest
        self.clock = Clock()
        self.workspace: RunWorkspace | None = None

    def dependencies(self) -> RunDependencies:
        return RunDependencies(
            preflight=lambda: None,
            create_workspace=self.create_workspace,
            image_store=self,
            create_identity=self.create_identity,
            build_seed=self.build_seed,
            vm_backend=self,
            connect=lambda identity, handle: self,
            clock=self.clock,
            wall_clock=lambda: STARTED,
        )

    def create_workspace(self) -> RunWorkspace:
        # Every run lands in the same parent with the same start time; only its token differs.
        self.workspace = RunWorkspace.create(self.tmp_path / "runs", wall_clock=lambda: STARTED)
        return self.workspace

    def resolve(
        self, spec: ImageSpec | None = None, *, deadline: float | None = None
    ) -> VerifiedImage:
        return VerifiedImage(
            self.tmp_path / "base.img", self.digest, 1, "https://images.test/noble.img", 0.0
        )

    def create_identity(self, directory: Path, deadline: float) -> AccessIdentity:
        key = directory / "id_ed25519"
        key.write_text("PRIVATE KEY")
        known_hosts = directory / "known_hosts"
        known_hosts.touch()
        return AccessIdentity(key, PUBLIC_KEY, known_hosts)

    def build_seed(
        self, plan: Any, public_key: str, scenario_dir: Path, output_dir: Path
    ) -> SeedArtifact:
        return build_seed(
            plan, ssh_public_key=public_key, scenario_dir=scenario_dir, output_dir=output_dir
        )

    def prepare(
        self, image: VerifiedImage, run_dir: Any, *, disk_gib: int, deadline: float
    ) -> DiskArtifact:
        overlay = Path(run_dir) / "overlay.qcow2"
        overlay.write_bytes(b"overlay")
        return DiskArtifact(overlay)

    def start(self, spec: VmLaunchSpec) -> VmHandle:
        return VmHandle(Process(), ("qemu-system-x86_64",), "127.0.0.1", 40001, 1)  # type: ignore[arg-type]

    def stop(self, handle: VmHandle, *, deadline: float) -> StopResult:
        return StopResult(StopReason.EXITED, CommandResult(handle.argv, 0, b"", b"", 1.0))

    def wait_ready(self, *, deadline: float) -> int:
        return 1

    def execute(self, script: str, args: Sequence[str] = (), *, timeout: float = 60.0) -> GuestResult:
        if script in (STATUS_POLL_SCRIPT, CLOUD_INIT_STATUS_SCRIPT):
            return guest(stdout=json.dumps(DONE).encode())
        if script == ANALYZE_SCRIPT:
            return guest(stdout=json.dumps(analyze_dump(self.scale)).encode())
        return guest(3)  # Other diagnostics: the simulated guest has no such tool.

    def copy_from(self, remote: str, local: str | Path, *, timeout: float = 60.0) -> GuestResult:
        return guest(1)

    def shutdown(self, *, timeout: float = 30.0) -> None:
        pass

    def run(self, loaded: LoadedScenario) -> RunReportV1:
        result = RunCoordinator(self.dependencies()).run(loaded)
        assert (result.exit_code, result.outcome) == (0, "passed"), result.failure
        assert self.workspace is not None
        return read_report(self.workspace.path / REPORT_FILENAME)


def metric_identity(report: RunReportV1) -> list[tuple[str, list[tuple[str, str]]]]:
    """What a comparison matches on per boot: its name and its metrics' names and kinds."""
    return [
        (boot.name, [(metric.name, metric.kind) for metric in boot.timings]) for boot in report.boots
    ]


# ----------------------------------------------------------------------------------------------------
# The scenario


@pytest.fixture
def loaded() -> LoadedScenario:
    return load_scenario(SCENARIO)


def test_timing_baseline_is_one_boot_with_nothing_to_configure(loaded: LoadedScenario) -> None:
    scenario = loaded.scenario

    assert scenario.name == "timing-baseline"
    assert scenario.network_mode == "restricted"
    assert len(loaded.boots) == 1
    (plan,) = loaded.boots
    assert plan.fault is None
    seed = plan.seed
    assert (seed.vendor_data, seed.network_config) == (None, None)
    assert seed.user_data.inline is not None
    assert seed.user_data.inline.startswith("#cloud-config\n")
    # Valid cloud-config with no keys: no packages, commands, or files to slow the boot.
    assert yaml.safe_load(seed.user_data.inline) == {}


def test_timing_baseline_only_requires_cloud_init_to_finish(loaded: LoadedScenario) -> None:
    (plan,) = loaded.boots

    assert plan.assertions == [
        CloudInitStatusAssertion(id="cloud-init-done", type="cloud-init-status", expected="done")
    ]
    assert plan.assertions[0].required


# ----------------------------------------------------------------------------------------------------
# Repeated runs


def test_repeated_runs_keep_the_identity_a_timing_comparison_needs(
    tmp_path: Path, loaded: LoadedScenario
) -> None:
    runs = [(1.0, "a" * 64), (1.3, "a" * 64), (0.8, "b" * 64)]

    reports = [TimedGuest(tmp_path, scale=scale, digest=digest).run(loaded) for scale, digest in runs]

    # Each run is its own experiment.
    assert len({report.run_id for report in reports}) == len(runs)
    # What a comparison requires to match is identical in every report.
    assert len({report.scenario for report in reports}) == 1
    assert len({report.host.architecture for report in reports}) == 1
    identities = [metric_identity(report) for report in reports]
    assert identities[1:] == identities[:1] * (len(runs) - 1)
    # The report carries the stage, module, and total metrics a comparison reads.
    (boot,) = reports[0].boots
    kinds = {metric.kind for metric in boot.timings}
    assert {"stage", "module", "total"} <= kinds
    assert {name for name, kind in identities[0][0][1] if kind == "stage"} == set(BOOT_STEPS)
    # Image builds may differ between runs, and each report names its own.
    assert [report.image.digest for report in reports if report.image is not None] == [
        digest for _, digest in runs
    ]


def test_repeated_runs_record_each_run_own_durations(tmp_path: Path, loaded: LoadedScenario) -> None:
    fast = TimedGuest(tmp_path, scale=1.0, digest="a" * 64).run(loaded)
    slow = TimedGuest(tmp_path, scale=2.0, digest="a" * 64).run(loaded)

    def seconds(report: RunReportV1) -> dict[str, float]:
        return {metric.name: metric.seconds for metric in report.boots[0].timings}

    fast_seconds, slow_seconds = seconds(fast), seconds(slow)
    assert fast_seconds.keys() == slow_seconds.keys()
    module = "init-network/config-ssh"
    assert slow_seconds[module] == pytest.approx(2 * fast_seconds[module])
    assert slow_seconds["cloud-init"] > fast_seconds["cloud-init"]
