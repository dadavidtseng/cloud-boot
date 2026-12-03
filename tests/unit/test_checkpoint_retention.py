"""Unit tests for lifecycle checkpoints, durable events, and the sensitive-artifact policy.

Coordinator tests reuse the fake host from coordinator_fakes.py, which fails any step on
demand, and read `report.json` and `events.ndjson` from disk the way a user would after a crash.
"""

from __future__ import annotations

import io
import json
import os
import stat
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
from coordinator_fakes import SCENARIO, STARTED, Harness
from pydantic import ValidationError

from cloud_boot.artifacts import EVENTS_FILENAME, ArtifactError, RetentionPolicy, RunWorkspace
from cloud_boot.cli import main
from cloud_boot.coordinator import RunCoordinator, RunResult
from cloud_boot.errors import ExitCode
from cloud_boot.image_store import ImageStoreError
from cloud_boot.process import ProcessTimeoutError
from cloud_boot.report import (
    FailureRecord,
    HostSummary,
    ProducerRecord,
    RunReportV1,
    RunState,
    ScenarioIdentity,
    terminal_state,
)
from cloud_boot.scenario import LoadedScenario
from cloud_boot.seed import SeedBuildError
from cloud_boot.ssh import SshTransportError

LIFECYCLE = [
    "preflighted",
    "image_ready",
    "run_prepared",
    "booting",
    "ssh_ready",
    "cloud_init_terminal",
    "asserting",
    "collecting",
    "stopping",
]


def run(
    harness: Harness, loaded: LoadedScenario, retention: RetentionPolicy | None = None
) -> RunResult:
    return RunCoordinator(harness.dependencies(), retention=retention).run(loaded)


def events(harness: Harness) -> list[dict[str, Any]]:
    assert harness.workspace is not None
    path = harness.workspace.path / EVENTS_FILENAME
    return [json.loads(line) for line in path.read_text().splitlines()]


def stored_report(harness: Harness) -> RunReportV1:
    assert harness.workspace is not None
    return RunReportV1.model_validate_json((harness.workspace.path / "report.json").read_text())


def assert_lists_only_existing_files(harness: Harness, report: RunReportV1) -> None:
    assert harness.workspace is not None
    for reference in report.artifacts:
        assert (harness.workspace.path / reference.path).is_file(), reference.path


# ----------------------------------------------------------------------------------------------------
# Report contract


def unfinished(**overrides: Any) -> RunReportV1:
    fields: dict[str, Any] = {
        "producer": ProducerRecord(version="0.1.0"),
        "run_id": "20261108T020000Z-a1b2c3d4",
        "host": HostSummary(
            system="Linux",
            kernel_release="6.8.0",
            architecture="x86_64",
            os_release=None,
            python_version="3.12.3",
        ),
        "state": RunState.BOOTING,
        "scenario": ScenarioIdentity(name="s", source_path="/s.yaml", source_sha256="0" * 64),
        "image": None,
        "started_at": STARTED,
        "finished_at": None,
        "duration_seconds": 1.0,
        "outcome": None,
        "exit_code": None,
        "boots": [],
        "artifacts": [],
        "warnings": [],
        "failure": None,
    }
    fields.update(overrides)
    return RunReportV1(**fields)


def test_unfinished_report_has_no_end_of_run_fields() -> None:
    assert unfinished().outcome is None

    for field, value in [("outcome", "passed"), ("exit_code", 0), ("finished_at", STARTED)]:
        with pytest.raises(ValidationError, match="unfinished run"):
            unfinished(**{field: value})


def test_finished_report_needs_its_end_of_run_fields() -> None:
    with pytest.raises(ValidationError, match="finished run needs"):
        unfinished(state=RunState.COMPLETED)


@pytest.mark.parametrize(
    ("state", "error", "valid"),
    [
        (RunState.TIMED_OUT, ProcessTimeoutError(), True),
        (RunState.FAILED, ProcessTimeoutError(), False),
        (RunState.FAILED, SshTransportError("x"), True),
        (RunState.INTERRUPTED, SshTransportError("x"), False),
        (RunState.COMPLETED, SshTransportError("x"), False),
    ],
)
def test_terminal_state_must_match_the_failure_exit_code(
    state: RunState, error: Any, valid: bool
) -> None:
    fields = {
        "state": state,
        "finished_at": STARTED,
        "outcome": "error",
        "exit_code": error.exit_code,
        "failure": FailureRecord.from_error(error),
    }
    if valid:
        assert unfinished(**fields).state == state
    else:
        with pytest.raises(ValidationError):
            unfinished(**fields)


def test_terminal_state_follows_the_exit_code() -> None:
    assert terminal_state(None) == RunState.COMPLETED
    assert terminal_state(ProcessTimeoutError()) == RunState.TIMED_OUT
    assert terminal_state(SshTransportError("x")) == RunState.FAILED


def test_lifecycle_values_are_a_stable_contract() -> None:
    assert [state.value for state in RunState] == [
        "created",
        "validated",
        *LIFECYCLE,
        "completed",
        "failed",
        "timed_out",
        "interrupted",
        "skipped",
    ]
    assert [state.value for state in RunState if state.is_terminal] == [
        "completed",
        "failed",
        "timed_out",
        "interrupted",
        "skipped",
    ]


# ----------------------------------------------------------------------------------------------------
# Workspace listing and retention


def test_references_classify_sensitive_assets_and_skip_symlinks(tmp_path: Path) -> None:
    workspace = RunWorkspace.create(tmp_path)
    (workspace.transient_dir / "seed.iso").write_bytes(b"iso")
    workspace.write_binary("boots/001-boot/logs.tar.gz", b"\x1f\x8b")
    workspace.write_bytes("boots/001-boot/console.log", b"boot\n")
    workspace.write_text_atomic("report.json", "{}")
    os.symlink(tmp_path, workspace.path / "link")

    assert workspace.artifact_references(exclude={"report.json"}) == [
        ("boots/001-boot/console.log", "durable"),
        ("boots/001-boot/logs.tar.gz", "sensitive"),
        ("transient/seed.iso", "sensitive"),
    ]


def test_retention_removes_only_sensitive_files_and_reports_what_went(tmp_path: Path) -> None:
    workspace = RunWorkspace.create(tmp_path)
    (workspace.transient_dir / "overlay.qcow2").write_bytes(b"qcow2")
    workspace.write_binary("boots/001-boot/logs.tar.gz", b"\x1f\x8b")
    workspace.write_bytes("boots/001-boot/console.log", b"boot\n")

    removed, warnings = workspace.apply_retention(keep_sensitive=False)

    assert removed == ["boots/001-boot/logs.tar.gz", "transient/overlay.qcow2"]
    assert warnings == []
    assert workspace.artifact_references() == [("boots/001-boot/console.log", "durable")]


def test_kept_sensitive_files_are_left_alone(tmp_path: Path) -> None:
    workspace = RunWorkspace.create(tmp_path)
    (workspace.transient_dir / "seed.iso").write_bytes(b"iso")

    assert workspace.apply_retention(keep_sensitive=True) == ([], [])
    assert (workspace.transient_dir / "seed.iso").exists()


def test_a_file_that_cannot_be_removed_is_a_warning_and_not_listed_as_removed(
    tmp_path: Path,
) -> None:
    workspace = RunWorkspace.create(tmp_path)
    workspace.write_binary("evidence/logs.tar.gz", b"\x1f\x8b")
    evidence = workspace.path / "evidence"
    evidence.chmod(stat.S_IRUSR | stat.S_IXUSR)  # The file can no longer be unlinked.
    try:
        removed, warnings = workspace.apply_retention(keep_sensitive=False)
    finally:
        evidence.chmod(stat.S_IRWXU)

    assert removed == []
    assert len(warnings) == 1
    assert "evidence/logs.tar.gz" in warnings[0]


@pytest.mark.parametrize(
    ("policy", "passed", "kept"),
    [
        (RetentionPolicy(), True, False),
        (RetentionPolicy(), False, False),
        (RetentionPolicy(retain_sensitive=True), True, True),
        (RetentionPolicy(retain_sensitive=True), False, True),
        (RetentionPolicy(retain_sensitive=True, cleanup_on_success=True), True, False),
        (RetentionPolicy(retain_sensitive=True, cleanup_on_success=True), False, True),
        (RetentionPolicy(cleanup_on_success=True), False, False),
    ],
)
def test_policy_decides_whether_sensitive_files_survive(
    policy: RetentionPolicy, passed: bool, kept: bool
) -> None:
    assert policy.keeps_sensitive(passed=passed) is kept


# ----------------------------------------------------------------------------------------------------
# Coordinator checkpoints


def test_every_transition_is_an_event_and_the_run_ends_completed(
    tmp_path: Path, scenario: LoadedScenario
) -> None:
    harness = Harness(tmp_path)

    result = run(harness, scenario)

    recorded = events(harness)
    assert [event["state"] for event in recorded] == [*LIFECYCLE, "completed"]
    assert recorded[-1] == {
        "event": "finished",
        "state": "completed",
        "at": STARTED.isoformat(),
        "outcome": "passed",
        "exit_code": 0,
        "failure": None,
    }
    report = stored_report(harness)
    assert (report.state, report.outcome, report.exit_code) == (RunState.COMPLETED, "passed", 0)
    assert result.exit_code == 0
    assert_lists_only_existing_files(harness, report)


class SnoopingHarness(Harness):
    """Reads report.json from disk while the guest is booting, as a crash would leave it."""

    snapshot: RunReportV1 | None = None

    def wait_ready(self, *, deadline: float) -> int:
        self.snapshot = stored_report(self)
        return super().wait_ready(deadline=deadline)


def test_mid_run_report_on_disk_is_valid_and_names_the_last_state(
    tmp_path: Path, scenario: LoadedScenario
) -> None:
    harness = SnoopingHarness(tmp_path)

    run(harness, scenario)

    snapshot = harness.snapshot
    assert snapshot is not None
    assert snapshot.state == RunState.BOOTING
    assert (snapshot.outcome, snapshot.exit_code, snapshot.finished_at) == (None, None, None)
    listed = {reference.path: reference.retention for reference in snapshot.artifacts}
    assert listed["boots/001-boot/console.log"] == "durable"
    assert listed["transient/seed-001/seed.iso"] == "sensitive"
    assert listed["transient/overlay.qcow2"] == "sensitive"


@pytest.mark.parametrize(
    ("step", "error", "state", "exit_code", "last_reached"),
    [
        ("image", ImageStoreError("checksum mismatch"), "failed", 4, "preflighted"),
        ("seed", SeedBuildError("payload missing"), "failed", 4, "run_prepared"),
        ("start", SshTransportError("no qemu"), "failed", 6, "run_prepared"),
        ("wait_ready", SshTransportError("unreachable"), "failed", 6, "stopping"),
        ("wait_ready", KeyboardInterrupt(), "interrupted", 130, "stopping"),
        ("cloud-init", ProcessTimeoutError(), "timed_out", 8, "stopping"),
        ("assert:file", KeyboardInterrupt(), "interrupted", 130, "stopping"),
    ],
)
def test_every_failure_phase_leaves_a_valid_terminal_report(
    tmp_path: Path,
    scenario: LoadedScenario,
    step: str,
    error: BaseException,
    state: str,
    exit_code: int,
    last_reached: str,
) -> None:
    harness = Harness(tmp_path, fail={step: error})

    result = run(harness, scenario)

    report = stored_report(harness)
    assert (report.state.value, report.exit_code, result.exit_code) == (state, exit_code, exit_code)
    recorded = events(harness)
    assert recorded[-2]["state"] == last_reached
    assert recorded[-1]["state"] == state
    assert recorded[-1]["failure"]["exit_code"] == exit_code
    assert_lists_only_existing_files(harness, report)
    assert harness.workspace is not None
    assert not harness.workspace.transient_dir.exists()
    assert all(ref.retention == "durable" for ref in report.artifacts)


def test_a_failed_checkpoint_is_a_warning_and_the_run_continues(
    tmp_path: Path, scenario: LoadedScenario, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = RunWorkspace.append_event
    calls = {"count": 0}

    def flaky(self: RunWorkspace, record: Mapping[str, object]) -> Path:
        calls["count"] += 1
        if calls["count"] == 2:  # The image_ready checkpoint.
            raise ArtifactError("disk full")
        return original(self, record)

    monkeypatch.setattr(RunWorkspace, "append_event", flaky)
    harness = Harness(tmp_path)

    result = run(harness, scenario)

    assert result.exit_code == 0
    report = stored_report(harness)
    assert report.warnings == ["could not checkpoint image_ready: disk full"]
    assert "image_ready" not in [event["state"] for event in events(harness)]


# ----------------------------------------------------------------------------------------------------
# Retention through the coordinator


@pytest.mark.parametrize(
    ("policy", "assertion_passes", "kept"),
    [
        (RetentionPolicy(), True, False),
        (RetentionPolicy(), False, False),
        (RetentionPolicy(retain_sensitive=True), True, True),
        (RetentionPolicy(retain_sensitive=True, cleanup_on_success=True), True, False),
        (RetentionPolicy(retain_sensitive=True, cleanup_on_success=True), False, True),
    ],
)
def test_sensitive_assets_follow_the_policy_and_the_report_says_so(
    tmp_path: Path,
    scenario: LoadedScenario,
    policy: RetentionPolicy,
    assertion_passes: bool,
    kept: bool,
) -> None:
    stdout = b"file 7\nboot-ok" if assertion_passes else b"file 7\nsomething else"
    harness = Harness(tmp_path, file_stdout=stdout)

    run(harness, scenario, policy)

    assert harness.workspace is not None
    seed = harness.workspace.transient_dir / "seed-001" / "seed.iso"
    report = stored_report(harness)
    sensitive = {ref.path for ref in report.artifacts if ref.retention == "sensitive"}
    assert report.retention.retain_sensitive_artifacts is policy.retain_sensitive
    assert report.retention.cleanup is policy.cleanup_on_success
    if kept:
        assert seed.exists()
        assert {"transient/seed-001/seed.iso", "transient/overlay.qcow2"} <= sensitive
        assert report.retention.removed == []
    else:
        assert not seed.exists()
        assert sensitive == set()
        assert {"transient/seed-001/seed.iso", "transient/overlay.qcow2"} <= set(
            report.retention.removed
        )
    assert_lists_only_existing_files(harness, report)
    # Durable evidence survives either way.
    assert {"boots/001-boot/console.log", "events.ndjson"} <= {ref.path for ref in report.artifacts}


# ----------------------------------------------------------------------------------------------------
# CLI options


def cli(tmp_path: Path, *flags: str, environ: Mapping[str, str]) -> tuple[int, str, list[Any]]:
    scenario = tmp_path / "basic-boot.yaml"
    scenario.write_text(SCENARIO)
    received: list[Any] = []

    def factory(_progress: Any, _environ: Any, context: Any) -> Any:
        received.append(context.retention)
        raise KeyboardInterrupt  # Stop before any host work; only the policy matters here.

    stderr = io.StringIO()
    code = main(
        ["run", str(scenario), *flags],
        stdout=io.StringIO(),
        stderr=stderr,
        environ={"HOME": "/nonexistent", **environ},
        runner_factory=factory,
    )
    return code, stderr.getvalue(), received


@pytest.mark.parametrize("value", ["true", "1", "yes", "TRUE"])
def test_retaining_sensitive_artifacts_is_refused_in_ci(tmp_path: Path, value: str) -> None:
    code, stderr, received = cli(tmp_path, "--retain-sensitive-artifacts", environ={"CI": value})

    assert code == ExitCode.VALIDATION
    assert "not allowed in CI" in stderr
    assert received == []


@pytest.mark.parametrize("value", [None, "", "0", "false"])
def test_retaining_outside_ci_warns_and_passes_the_policy(tmp_path: Path, value: str | None) -> None:
    environ = {} if value is None else {"CI": value}

    _, stderr, received = cli(tmp_path, "--retain-sensitive-artifacts", "--cleanup", environ=environ)

    assert received == [RetentionPolicy(retain_sensitive=True, cleanup_on_success=True)]
    assert "WARNING retention: keeping seed media" in stderr
    assert "if the run does not pass" in stderr


def test_default_policy_removes_sensitive_artifacts_without_a_warning(tmp_path: Path) -> None:
    _, stderr, received = cli(tmp_path, environ={"CI": "true"})

    assert received == [RetentionPolicy()]
    assert "WARNING" not in stderr
