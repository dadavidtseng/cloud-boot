"""Integration tests for multi-boot runs, recovery, and network modes.

The coordinator runs with its real seed builder, run workspace, assertions, diagnostics, and
QEMU argument builder. Only the VM is simulated: `SimulatedVm` keeps the guest disk in the
overlay file and reads each boot's real seed ISO the way cloud-init would, so tests observe
what really persists across boots and what each seed really contains.
"""

from __future__ import annotations

import hashlib
import io
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pycdlib
import pytest
import yaml

from cloud_boot.artifacts import RunWorkspace
from cloud_boot.assertions import CLOUD_INIT_STATUS_SCRIPT, FILE_SCRIPT
from cloud_boot.coordinator import RunCoordinator, RunDependencies, RunResult
from cloud_boot.diagnostics import STATUS_POLL_SCRIPT
from cloud_boot.image_store import VerifiedImage
from cloud_boot.models import ImageSpec
from cloud_boot.process import CancellationToken, CommandResult
from cloud_boot.scenario import LoadedScenario, load_scenario
from cloud_boot.seed import SeedArtifact, build_seed
from cloud_boot.ssh import AccessIdentity, GuestResult, SshTransportError
from cloud_boot.vm import (
    DiskArtifact,
    StopReason,
    StopResult,
    VmHandle,
    VmLaunchSpec,
    build_qemu_argv,
)

STARTED = datetime(2026, 12, 2, 10, 0, tzinfo=UTC)
PUBLIC_KEY = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIIntegrationTestKey cloud-boot-run"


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


def read_seed(path: Path) -> dict[str, bytes]:
    """Read every file on a seed ISO by its Rock Ridge name, as the guest would."""
    iso = pycdlib.PyCdlib()
    iso.open(str(path))
    try:
        files: dict[str, bytes] = {}
        for child in iso.list_children(rr_path="/"):
            if child.is_dot() or child.is_dotdot() or child.rock_ridge is None:
                continue
            name = child.rock_ridge.name().decode()
            data = io.BytesIO()
            iso.get_file_from_iso_fp(data, rr_path=f"/{name}")
            files[name] = data.getvalue()
        return files
    finally:
        iso.close()


class SimulatedVm:
    """Image store, VM backend, and guest session for a guest whose disk is the overlay file.

    Starting the guest reads its seed ISO like cloud-init: a new instance ID runs the
    per-instance `write_files`; the same ID does not; unparsable user-data leaves cloud-init
    `degraded done` and writes nothing. The disk state lives in the overlay as JSON, so it
    persists across boots only if the coordinator really reuses the overlay.
    """

    def __init__(self, tmp_path: Path, *, fail: dict[str, Exception] | None = None) -> None:
        self.tmp_path = tmp_path
        self.fail = fail or {}
        self.clock = Clock()
        self.events: list[str] = []
        self.argvs: list[tuple[str, ...]] = []
        self.overlay: Path | None = None
        self.running_seed: tuple[Path, str] | None = None
        self.status: dict[str, Any] = {}
        self.workspace: RunWorkspace | None = None
        self.identity: AccessIdentity | None = None
        self.boots_started = 0
        self.last_disk: dict[str, Any] = {}
        # Steps at which a SIGINT is recorded in the given token, as the signal handler would.
        self.signals: dict[str, CancellationToken] = {}
        self.port = 40000

    def step(self, name: str) -> None:
        self.events.append(name)
        if name in self.signals:
            self.signals[name].request(2)
        if name in self.fail:
            raise self.fail[name]

    # Ports ----------------------------------------------------------------------------------------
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
        self.workspace = RunWorkspace.create(self.tmp_path / "runs", wall_clock=lambda: STARTED)
        return self.workspace

    def resolve(
        self, spec: ImageSpec | None = None, *, deadline: float | None = None
    ) -> VerifiedImage:
        return VerifiedImage(
            self.tmp_path / "base.img", "0" * 64, 1, "https://images.test/x.img", 0.0
        )

    def create_identity(self, directory: Path, deadline: float) -> AccessIdentity:
        key = directory / "id_ed25519"
        key.write_text("PRIVATE KEY")
        Path(f"{key}.pub").write_text(PUBLIC_KEY)
        known_hosts = directory / "known_hosts"
        known_hosts.touch()
        self.identity = AccessIdentity(key, PUBLIC_KEY, known_hosts)
        return self.identity

    def build_seed(
        self, plan: Any, public_key: str, scenario_dir: Path, output_dir: Path
    ) -> SeedArtifact:
        self.step(f"seed:{plan.name}")
        # The seed may only change while the guest is stopped.
        assert self.running_seed is None, "seed media built while the guest was running"
        return build_seed(
            plan, ssh_public_key=public_key, scenario_dir=scenario_dir, output_dir=output_dir
        )

    def prepare(
        self, image: VerifiedImage, run_dir: Any, *, disk_gib: int, deadline: float
    ) -> DiskArtifact:
        self.step("prepare")
        assert self.overlay is None, "the overlay was created twice"
        self.overlay = Path(run_dir) / "overlay.qcow2"
        self.overlay.write_text(json.dumps({"instances": [], "files": {}, "boots": 0}))
        return DiskArtifact(self.overlay)

    def start(self, spec: VmLaunchSpec) -> VmHandle:
        self.boots_started += 1
        self.step(f"start:{self.boots_started}")
        assert spec.disk.path == self.overlay, "a boot did not get the run's overlay"
        self.port += 1
        argv = build_qemu_argv(spec, self.port)
        self.argvs.append(argv)
        spec.console.write(f"boot {self.boots_started} console\n".encode())  # type: ignore[union-attr]
        self.running_seed = (
            spec.seed_image,
            hashlib.sha256(spec.seed_image.read_bytes()).hexdigest(),
        )
        self.boot_guest(read_seed(spec.seed_image))
        return VmHandle(Process(), argv, "127.0.0.1", self.port, 1)  # type: ignore[arg-type]

    def boot_guest(self, seed: dict[str, bytes]) -> None:
        """Do what cloud-init does with the seed, against the disk in the overlay."""
        assert self.overlay is not None
        disk = json.loads(self.overlay.read_text())
        disk["boots"] += 1
        meta = yaml.safe_load(seed["meta-data"]) if "meta-data" in seed else None
        try:
            user = yaml.safe_load(seed["user-data"])
            parsed = True
        except yaml.YAMLError:
            user, parsed = None, False
        if meta is None:
            self.status = {"status": "disabled", "extended_status": "disabled", "datasource": None}
        else:
            instance = meta["instance-id"]
            if instance not in disk["instances"]:
                disk["instances"].append(instance)
                for entry in (user or {}).get("write_files", []) if parsed else []:
                    disk["files"][entry["path"]] = entry.get("content", "")
            disk["files"]["/var/lib/cloud/data/instance-id"] = instance
            extended = "done" if parsed else "degraded done"
            self.status = {"status": "done", "extended_status": extended, "datasource": "nocloud"}
        self.overlay.write_text(json.dumps(disk))

    def stop(self, handle: VmHandle, *, deadline: float) -> StopResult:
        self.step(f"stop:{self.boots_started}")
        assert self.running_seed is not None
        path, digest = self.running_seed
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, "seed changed while running"
        self.running_seed = None
        # Retention removes the overlay at the end of the run; keep what each boot left.
        assert self.overlay is not None
        self.last_disk = json.loads(self.overlay.read_text())
        return StopResult(StopReason.EXITED, CommandResult(handle.argv, 0, b"", b"", 1.0))

    # Guest session ----------------------------------------------------------------------------------
    def wait_ready(self, *, deadline: float) -> int:
        self.step(f"ssh:{self.boots_started}")
        assert self.identity is not None
        if self.boots_started > 1:
            # Each boot after the first starts from an empty known-hosts file.
            assert self.identity.known_hosts.read_text() == ""
        self.identity.known_hosts.write_text(f"[127.0.0.1]:{self.port} ssh-ed25519 KEY\n")
        return 1

    def execute(self, script: str, args: Sequence[str] = (), *, timeout: float = 60.0) -> GuestResult:
        if script in (STATUS_POLL_SCRIPT, CLOUD_INIT_STATUS_SCRIPT):
            self.step(f"cloud-init:{self.boots_started}")
            return guest(stdout=json.dumps(self.status).encode())
        if script == FILE_SCRIPT:
            self.step(f"assert:{self.boots_started}")
            assert self.overlay is not None
            files = json.loads(self.overlay.read_text())["files"]
            path = args[0]
            if path not in files:
                return guest(stdout=b"missing\n")
            content = files[path].encode()
            return guest(stdout=f"file {len(content)}\n".encode() + content)
        return guest(3)  # Other diagnostics: the simulated guest has no such tool.

    def copy_from(self, remote: str, local: str | Path, *, timeout: float = 60.0) -> GuestResult:
        return guest(1)

    def shutdown(self, *, timeout: float = 30.0) -> None:
        self.step(f"shutdown:{self.boots_started}")

    # Results --------------------------------------------------------------------------------------
    def run(self, loaded: LoadedScenario, **options: Any) -> RunResult:
        return RunCoordinator(self.dependencies(), **options).run(loaded)

    def report(self) -> dict[str, Any]:
        assert self.workspace is not None
        report: dict[str, Any] = json.loads((self.workspace.path / "report.json").read_text())
        return report

    def disk(self) -> dict[str, Any]:
        """The guest disk as the last boot left it."""
        return self.last_disk


def boot(
    name: str,
    instance: str,
    user_data: str,
    assertions: Sequence[dict[str, Any]] = (),
    fault: dict[str, Any] | None = None,
) -> dict[str, Any]:
    plan: dict[str, Any] = {
        "name": name,
        "seed": {"instance_id": instance, "user_data": {"inline": user_data}},
        "assertions": list(assertions),
    }
    if fault is not None:
        plan["fault"] = fault
    return plan


def exists(id_: str, path: str, present: bool = True) -> dict[str, Any]:
    return {"id": id_, "type": "file", "path": path, "exists": present}


def scenario(tmp_path: Path, boots: list[dict[str, Any]], **fields: Any) -> LoadedScenario:
    document = {"scenario_version": 1, "name": "sequence", "boots": boots, **fields}
    path = tmp_path / "scenario.yaml"
    path.write_text(yaml.safe_dump(document))
    return load_scenario(path)


FIRST = "#cloud-config\nwrite_files:\n  - path: /var/tmp/first\n    content: one\n"
SECOND = "#cloud-config\nwrite_files:\n  - path: /var/tmp/second\n    content: two\n"


# ----------------------------------------------------------------------------------------------------
# Overlay persistence and instance-ID boundaries


def test_a_changed_instance_id_reruns_per_instance_modules_on_the_same_disk(tmp_path: Path) -> None:
    vm = SimulatedVm(tmp_path)
    loaded = scenario(
        tmp_path,
        [
            boot("first-boot", "id-001", FIRST, [exists("first", "/var/tmp/first")]),
            boot(
                "changed-instance",
                "id-002",
                SECOND,
                [exists("kept", "/var/tmp/first"), exists("second", "/var/tmp/second")],
            ),
        ],
    )

    result = vm.run(loaded)

    assert (result.exit_code, result.outcome) == (0, "passed"), result.failure
    # One overlay, created once, carried both boots.
    assert vm.events.count("prepare") == 1
    assert vm.disk()["instances"] == ["id-001", "id-002"]
    assert vm.disk()["boots"] == 2
    report = vm.report()
    assert [(b["name"], b["index"], b["instance_id"]) for b in report["boots"]] == [
        ("first-boot", 1, "id-001"),
        ("changed-instance", 2, "id-002"),
    ]
    assert [[a["status"] for a in b["assertions"]] for b in report["boots"]] == [
        ["passed"],
        ["passed", "passed"],
    ]


def test_the_same_instance_id_does_not_rerun_per_instance_modules(tmp_path: Path) -> None:
    vm = SimulatedVm(tmp_path)
    loaded = scenario(
        tmp_path,
        [
            boot("first-boot", "id-001", FIRST, [exists("first", "/var/tmp/first")]),
            boot(
                "reboot",
                "id-001",
                SECOND,
                [exists("not-rerun", "/var/tmp/second", present=False)],
            ),
        ],
    )

    result = vm.run(loaded)

    assert result.exit_code == 0, result.failure
    assert vm.disk()["instances"] == ["id-001"]
    assert "/var/tmp/second" not in vm.disk()["files"]


def test_each_boot_gets_its_own_seed_and_evidence(tmp_path: Path) -> None:
    vm = SimulatedVm(tmp_path)
    loaded = scenario(
        tmp_path, [boot("first-boot", "id-001", FIRST), boot("changed-instance", "id-002", SECOND)]
    )

    vm.run(loaded, retention=_keep_sensitive())

    assert vm.workspace is not None
    run_dir = vm.workspace.path
    for index, (name, instance) in enumerate(
        [("first-boot", "id-001"), ("changed-instance", "id-002")], 1
    ):
        boot_dir = run_dir / f"boots/{index:03d}-{name}"
        assert (boot_dir / "console.log").read_text() == f"boot {index} console\n"
        assert json.loads((boot_dir / "qemu-command.json").read_text()) == list(vm.argvs[index - 1])
        seed = run_dir / f"transient/seed-{index:03d}/seed.iso"
        assert yaml.safe_load(read_seed(seed)["meta-data"])["instance-id"] == instance
        digests = vm.report()["boots"][index - 1]["seed_digests"]
        assert digests["meta-data"] == hashlib.sha256(read_seed(seed)["meta-data"]).hexdigest()


def test_guests_stop_before_the_next_seed_is_built(tmp_path: Path) -> None:
    vm = SimulatedVm(tmp_path)
    loaded = scenario(
        tmp_path,
        [boot("a", "id-001", FIRST), boot("b", "id-002", SECOND), boot("c", "id-003", FIRST)],
    )

    vm.run(loaded)

    lifecycle = [e for e in vm.events if e.split(":")[0] in ("seed", "start", "shutdown", "stop")]
    assert lifecycle == [
        "seed:a", "start:1", "shutdown:1", "stop:1",
        "seed:b", "start:2", "shutdown:2", "stop:2",
        "seed:c", "start:3", "shutdown:3", "stop:3",
    ]  # fmt: skip


def test_every_boot_checkpoints_its_own_lifecycle(tmp_path: Path) -> None:
    vm = SimulatedVm(tmp_path)
    loaded = scenario(tmp_path, [boot("a", "id-001", FIRST), boot("b", "id-002", SECOND)])

    vm.run(loaded)

    assert vm.workspace is not None
    events = [
        json.loads(line) for line in (vm.workspace.path / "events.ndjson").read_text().splitlines()
    ]
    per_boot = [(e["boot"], e["state"]) for e in events if e.get("boot") is not None]
    cycle = ["booting", "ssh_ready", "cloud_init_terminal", "asserting", "collecting", "stopping"]
    assert per_boot == [("a", state) for state in cycle] + [("b", state) for state in cycle]


# ----------------------------------------------------------------------------------------------------
# Recovery


def test_invalid_seed_then_valid_seed_recovers(tmp_path: Path) -> None:
    vm = SimulatedVm(tmp_path)
    loaded = scenario(
        tmp_path,
        [
            boot(
                "broken",
                "id-001",
                FIRST,
                [
                    {"id": "degraded", "type": "stage", "stage": "init", "required": False},
                    exists("not-written", "/var/tmp/first", present=False),
                ],
                fault={"type": "malformed-cloud-config", "target": "user-data"},
            ),
            boot("recovered", "id-002", SECOND, [exists("written", "/var/tmp/second")]),
        ],
    )

    result = vm.run(loaded)

    boots = vm.report()["boots"]
    assert boots[0]["cloud_init"]["state"] == "degraded"
    assert boots[0]["fault"]["type"] == "malformed-cloud-config"
    assert boots[1]["cloud_init"]["state"] == "done"
    assert boots[1]["fault"] is None
    assert [a["status"] for a in boots[1]["assertions"]] == ["passed"]
    assert vm.disk()["files"]["/var/lib/cloud/data/instance-id"] == "id-002"
    # The optional stage check failed (the simulation has no status.json); required ones passed.
    assert result.exit_code == 0


def test_continued_failure_is_reported_per_boot(tmp_path: Path) -> None:
    vm = SimulatedVm(tmp_path)
    fault = {"type": "malformed-cloud-config", "target": "user-data"}
    loaded = scenario(
        tmp_path,
        [
            boot("broken", "id-001", FIRST, fault=fault),
            boot("still-broken", "id-002", SECOND, [exists("written", "/var/tmp/second")], fault),
        ],
    )

    result = vm.run(loaded)

    assert result.exit_code == 7
    boots = vm.report()["boots"]
    assert [b["cloud_init"]["state"] for b in boots] == ["degraded", "degraded"]
    assert boots[1]["assertions"][0]["status"] == "failed"


def test_an_assertion_failure_does_not_stop_later_boots(tmp_path: Path) -> None:
    vm = SimulatedVm(tmp_path)
    loaded = scenario(
        tmp_path,
        [
            boot("a", "id-001", FIRST, [exists("absent", "/var/tmp/nowhere")]),
            boot("b", "id-002", SECOND, [exists("second", "/var/tmp/second")]),
        ],
    )

    result = vm.run(loaded)

    assert result.exit_code == 7
    assert [a.status for a in result.assertions] == ["failed", "passed"]
    assert vm.boots_started == 2


# ----------------------------------------------------------------------------------------------------
# Failure in an intermediate boot


def test_failure_in_a_middle_boot_cleans_up_and_blocks_the_rest(tmp_path: Path) -> None:
    vm = SimulatedVm(tmp_path, fail={"ssh:2": SshTransportError("connection refused")})
    loaded = scenario(
        tmp_path,
        [
            boot("a", "id-001", FIRST, [exists("first", "/var/tmp/first")]),
            boot("b", "id-002", SECOND, [exists("second", "/var/tmp/second")]),
            boot("c", "id-003", FIRST, [exists("again", "/var/tmp/first")]),
        ],
    )

    result = vm.run(loaded)

    assert result.exit_code == 6
    # Boot b's QEMU was still stopped; boot c never started.
    assert vm.events[-2:] == ["ssh:2", "stop:2"]
    assert vm.boots_started == 2
    report = vm.report()
    statuses = [[a["status"] for a in b["assertions"]] for b in report["boots"]]
    assert statuses == [["passed"], ["blocked"], ["blocked"]]
    assert report["boots"][2]["seed_digests"] == {}
    assert report["boots"][2]["cloud_init"] is None
    assert vm.workspace is not None
    assert not (vm.workspace.path / "transient").exists()  # Sensitive state removed.


# ----------------------------------------------------------------------------------------------------
# Network modes


@pytest.mark.parametrize(
    ("mode", "netdev"),
    [
        ("nat", "user,id=net0,hostfwd=tcp:127.0.0.1:{port}-:22"),
        ("restricted", "user,id=net0,restrict=on,hostfwd=tcp:127.0.0.1:{port}-:22"),
    ],
)
def test_network_mode_reaches_qemu_and_the_report(tmp_path: Path, mode: str, netdev: str) -> None:
    vm = SimulatedVm(tmp_path)
    loaded = scenario(
        tmp_path, [boot("a", "id-001", FIRST), boot("b", "id-002", SECOND)], network_mode=mode
    )

    vm.run(loaded)

    for index, argv in enumerate(vm.argvs):
        assert argv[argv.index("-netdev") + 1] == netdev.format(port=40001 + index)
        # The only host forward is the loopback SSH port.
        assert sum("hostfwd=" in arg for arg in argv) == 1
    assert vm.report()["network_mode"] == mode


def _keep_sensitive() -> Any:
    from cloud_boot.artifacts import RetentionPolicy

    return RetentionPolicy(retain_sensitive=True)


# ----------------------------------------------------------------------------------------------------
# Signals between boots


def test_a_signal_during_a_boots_shutdown_finishes_it_and_runs_no_more_boots(
    tmp_path: Path,
) -> None:
    token = CancellationToken()
    vm = SimulatedVm(tmp_path)
    vm.signals["shutdown:1"] = token
    loaded = scenario(
        tmp_path,
        [
            boot("a", "id-001", FIRST, [exists("first", "/var/tmp/first")]),
            boot("b", "id-002", SECOND, [exists("second", "/var/tmp/second")]),
        ],
    )

    result = vm.run(loaded, cancellation=token)

    assert result.exit_code == 130
    # Boot a's guest was still stopped normally; boot b never built a seed or started.
    assert vm.events[-2:] == ["shutdown:1", "stop:1"]
    assert "seed:b" not in vm.events
    statuses = [[a["status"] for a in b["assertions"]] for b in vm.report()["boots"]]
    assert statuses == [["passed"], ["blocked"]]


def test_a_signal_during_assertions_still_shuts_that_boot_down_cleanly(
    tmp_path: Path,
) -> None:
    token = CancellationToken()
    vm = SimulatedVm(tmp_path)
    vm.signals["assert:1"] = token
    loaded = scenario(
        tmp_path,
        [
            boot("a", "id-001", FIRST, [exists("first", "/var/tmp/first")]),
            boot("b", "id-002", SECOND),
        ],
    )

    result = vm.run(loaded, cancellation=token)

    assert result.exit_code == 130
    # The first signal arrived before cleanup, so boot a's guest was still asked to power off.
    assert "shutdown:1" in vm.events
    assert "start:2" not in vm.events
