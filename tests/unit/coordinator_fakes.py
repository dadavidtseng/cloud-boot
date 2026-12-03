"""Shared fakes for coordinator tests: a fake host that logs every step and fails on demand.

`Harness` stands in for the image store, QEMU backend, and guest session at once; tests pass
`fail={step: error}` to make a step raise, and read `events`, `report()`, and the workspace.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from cloud_boot.artifacts import RunWorkspace
from cloud_boot.assertions import (
    CLOUD_INIT_STATUS_SCRIPT,
    FILE_SCRIPT,
    PACKAGE_SCRIPT,
)
from cloud_boot.coordinator import (
    RunCoordinator,
    RunDependencies,
    RunResult,
)
from cloud_boot.diagnostics import (
    ANALYZE_SCRIPT,
    JOURNAL_SCRIPT,
    LOG_ARCHIVE_SCRIPT,
    QUERY_SCRIPT,
    STATUS_POLL_SCRIPT,
)
from cloud_boot.image_store import VerifiedImage
from cloud_boot.models import BootPlan, ImageSpec
from cloud_boot.process import CommandResult
from cloud_boot.scenario import LoadedScenario
from cloud_boot.seed import SeedArtifact, SeedFile
from cloud_boot.ssh import AccessIdentity, GuestResult
from cloud_boot.vm import (
    DiskArtifact,
    StopReason,
    StopResult,
    VmHandle,
    VmLaunchSpec,
)

STARTED = datetime(2026, 11, 8, 2, 0, 0, tzinfo=UTC)


SCENARIO = """\
scenario_version: 1
name: basic-boot
seed:
  instance_id: cloud-boot-basic-001
  user_data:
    inline: |
      #cloud-config
      {}
assertions:
  - id: cloud-init-done
    type: cloud-init-status
  - id: marker-created
    type: file
    path: /var/tmp/boot-marker
    content_contains: boot-ok
  - id: ssh-installed
    type: package-installed
    name: openssh-server
"""


CLOUD_INIT_DONE = {"status": "done", "extended_status": "done", "datasource": "nocloud"}
ANALYZE_EVENTS = [
    {"name": "init-local", "event_type": "start", "timestamp": 10.0},
    {"name": "init-local", "event_type": "finish", "timestamp": 10.5, "result": "SUCCESS"},
    {"name": "modules-final", "event_type": "start", "timestamp": 12.0},
    {"name": "modules-final/config-scripts-user", "event_type": "start", "timestamp": 12.1},
    {"name": "modules-final/config-scripts-user", "event_type": "finish", "timestamp": 12.3},
    {"name": "modules-final", "event_type": "finish", "timestamp": 13.0, "result": "SUCCESS"},
]


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


class FakeProcess:
    sink_failures = ()


class RecordingIdentity(AccessIdentity):
    """Records when the coordinator destroys the run key."""

    def destroy(self) -> None:
        self.events.append("destroy")  # type: ignore[attr-defined]
        super().destroy()


def guest(exit_status: int = 0, stdout: bytes = b"") -> GuestResult:
    return GuestResult(exit_status=exit_status, stdout=stdout, stderr=b"", duration_seconds=0.1)


class Harness:
    """Fake image store, QEMU backend, and guest session that log calls and fail on demand."""

    def __init__(
        self,
        tmp_path: Path,
        *,
        fail: Mapping[str, BaseException] | None = None,
        file_stdout: bytes = b"file 7\nboot-ok",
        assertion_seconds: float = 0.0,
    ) -> None:
        self.tmp_path = tmp_path
        self.fail = dict(fail or {})
        self.file_stdout = file_stdout
        self.assertion_seconds = assertion_seconds
        self.events: list[str] = []
        self.clock = FakeClock()
        self.workspace: RunWorkspace | None = None
        self.launch: VmLaunchSpec | None = None
        self.stop_budget: float | None = None

    def _step(self, name: str) -> None:
        self.events.append(name)
        if name in self.fail:
            raise self.fail[name]

    def preflight(self) -> None:
        self._step("preflight")

    def create_workspace(self) -> RunWorkspace:
        self._step("workspace")
        self.workspace = RunWorkspace.create(
            self.tmp_path / "state", wall_clock=lambda: STARTED, token_factory=lambda: "a1b2c3d4"
        )
        return self.workspace

    def resolve(
        self, spec: ImageSpec | None = None, *, deadline: float | None = None
    ) -> VerifiedImage:
        self._step("image")
        return VerifiedImage(
            path=self.tmp_path / "base.img",
            digest="0" * 64,
            size_bytes=1,
            source_url="https://images.test/noble-server-cloudimg-amd64.img",
            retrieved_at=0.0,
        )

    def create_identity(self, directory: Path, deadline: float) -> AccessIdentity:
        self._step("identity")
        key = directory / "id_ed25519"
        key.write_text("PRIVATE KEY")
        Path(f"{key}.pub").write_text("ssh-ed25519 AAAA test")
        identity = RecordingIdentity(key, "ssh-ed25519 AAAA test", directory / "known_hosts")
        object.__setattr__(identity, "events", self.events)
        return identity

    def build_seed(
        self, plan: BootPlan, public_key: str, scenario_dir: Path, output_dir: Path
    ) -> SeedArtifact:
        self._step("seed")
        output_dir.mkdir(parents=True, exist_ok=True)
        path = output_dir / "seed.iso"
        path.write_bytes(b"iso")
        return SeedArtifact(path, (SeedFile("meta-data", "a" * 64, 1),))

    def prepare(
        self, image: VerifiedImage, run_dir: str | Path, *, disk_gib: int, deadline: float
    ) -> DiskArtifact:
        self._step("prepare")
        overlay = Path(run_dir) / "overlay.qcow2"
        overlay.write_bytes(b"qcow2")
        return DiskArtifact(overlay)

    def start(self, spec: VmLaunchSpec) -> VmHandle:
        self._step("start")
        self.launch = spec
        spec.console.write(b"[    0.000000] Linux version 6.8\n")  # type: ignore[union-attr]
        return VmHandle(
            process=FakeProcess(),  # type: ignore[arg-type]
            argv=("qemu-system-x86_64", "-name", spec.name),
            ssh_host="127.0.0.1",
            ssh_port=40001,
            launch_attempts=1,
        )

    def stop(self, handle: VmHandle, *, deadline: float) -> StopResult:
        self._step("stop")
        self.stop_budget = deadline - self.clock()
        result = CommandResult(
            argv=handle.argv, returncode=0, stdout=b"", stderr=b"qemu stderr", duration_seconds=1.0
        )
        return StopResult(StopReason.EXITED, result)

    def connect(self, identity: AccessIdentity, handle: VmHandle) -> Harness:
        self.events.append("connect")
        return self

    def wait_ready(self, *, deadline: float) -> int:
        self._step("wait_ready")
        return 1

    def execute(self, script: str, args: Sequence[str] = (), *, timeout: float = 60.0) -> GuestResult:
        if script == STATUS_POLL_SCRIPT:
            self._step("cloud-init")
            return guest(stdout=json.dumps(CLOUD_INIT_DONE).encode())
        diagnostic = {
            QUERY_SCRIPT: ("diag:query", b'{"platform": "nocloud"}\n'),
            ANALYZE_SCRIPT: ("diag:analyze", json.dumps(ANALYZE_EVENTS).encode()),
            JOURNAL_SCRIPT: ("diag:journal", b"[    5.000000] cloud-init[600]: done\n"),
            LOG_ARCHIVE_SCRIPT: ("diag:archive", b"/tmp/tmp.x/logs.tar.gz\n"),
        }.get(script)
        if diagnostic is not None:
            self._step(diagnostic[0])
            return guest(stdout=diagnostic[1])
        if script.startswith('rm -rf -- "$(dirname'):
            self._step("diag:archive-cleanup")
            return guest()
        name = {
            CLOUD_INIT_STATUS_SCRIPT: "assert:cloud-init",
            FILE_SCRIPT: "assert:file",
            PACKAGE_SCRIPT: "assert:package",
        }[script]
        self._step(name)
        self.clock.now += self.assertion_seconds
        if name == "assert:cloud-init":
            return guest(stdout=json.dumps({"status": "done", "extended_status": "done"}).encode())
        if name == "assert:file":
            return guest(stdout=self.file_stdout)
        return guest(stdout=b"installed\t1:9.6p1-3ubuntu13.20\n")

    def copy_from(self, remote: str, local: str | Path, *, timeout: float = 60.0) -> GuestResult:
        self._step(f"copy:{Path(remote).name}")
        Path(local).write_bytes(b"log line\n")
        return guest()

    def shutdown(self, *, timeout: float = 30.0) -> None:
        self._step("shutdown")

    def dependencies(self) -> RunDependencies:
        return RunDependencies(
            preflight=self.preflight,
            create_workspace=self.create_workspace,
            image_store=self,
            create_identity=self.create_identity,
            build_seed=self.build_seed,
            vm_backend=self,
            connect=self.connect,
            clock=self.clock,
            wall_clock=lambda: STARTED,
        )

    def run(self, loaded: LoadedScenario) -> RunResult:
        return RunCoordinator(self.dependencies()).run(loaded)

    def report(self) -> dict[str, Any]:
        assert self.workspace is not None
        document: dict[str, Any] = json.loads((self.workspace.path / "report.json").read_text())
        return document
