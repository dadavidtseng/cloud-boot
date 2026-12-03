"""Unit tests for the finished report contract and the `summary.md` rendered from it."""

from __future__ import annotations

import platform
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
from coordinator_fakes import SCENARIO, STARTED, Harness
from pydantic import JsonValue, ValidationError

import cloud_boot.coordinator
from cloud_boot import __version__
from cloud_boot.artifacts import ArtifactError
from cloud_boot.assertions import AssertionResult, AssertionStatus
from cloud_boot.coordinator import RunCoordinator
from cloud_boot.errors import ErrorPhase
from cloud_boot.models import ConfigSource
from cloud_boot.report import (
    REPORT_FILENAME,
    SUMMARY_FILENAME,
    ArtifactReference,
    BootResult,
    CloudInitStatus,
    ConfigurationValue,
    DiagnosticEntry,
    FailureRecord,
    FaultRecord,
    HostSummary,
    ImageIdentity,
    ProducerRecord,
    RetentionRecord,
    RunReportV1,
    RunState,
    ScenarioIdentity,
    TimingMetric,
    host_summary,
    producer_record,
    read_report,
    render_summary,
)
from cloud_boot.scenario import LoadedScenario, load_scenario
from cloud_boot.vm import StopReason

HOST = HostSummary(
    system="Linux",
    kernel_release="6.8.0-49-generic",
    architecture="x86_64",
    os_release="Ubuntu 24.04.1 LTS",
    python_version="3.12.3",
)
SCENARIO_ID = ScenarioIdentity(
    name="instance-change", source_path="/work/instance-change.yaml", source_sha256="a" * 64
)
IMAGE = ImageIdentity(
    digest="b" * 64,
    size_bytes=123,
    source_url="https://cloud-images.ubuntu.com/noble/current/noble.img",
    checksum_verified=True,
    signature_authenticated=True,
    signer_fingerprint="ABCD1234",
)


def assertion(
    assertion_id: str,
    status: AssertionStatus,
    *,
    boot: str = "boot",
    type: str = "file",
    required: bool = True,
    expected: JsonValue = None,
    observed: JsonValue = None,
    reason: str = "checked",
) -> AssertionResult:
    return AssertionResult(
        id=assertion_id,
        type=type,
        boot=boot,
        required=required,
        status=status,
        expected=expected,
        observed=observed,
        reason=reason,
        duration_seconds=0.1,
        command=None,
    )


def failed_run(**overrides: Any) -> RunReportV1:
    """A finished two-boot run with an assertion failure, a fault, and partial evidence."""
    fields: dict[str, Any] = {
        "producer": ProducerRecord(version="0.1.0"),
        "run_id": "20261108T020000Z-a1b2c3d4",
        "state": RunState.COMPLETED,
        "scenario": SCENARIO_ID,
        "host": HOST,
        "image": IMAGE,
        # One hour east of UTC, so the report must convert it.
        "started_at": datetime(2026, 11, 8, 3, 0, 0, tzinfo=timezone(timedelta(hours=1))),
        "finished_at": datetime(2026, 11, 8, 3, 1, 35, tzinfo=timezone(timedelta(hours=1))),
        "duration_seconds": 95.3,
        "outcome": "failed",
        "exit_code": 7,
        "network_mode": "restricted",
        "boots": [
            BootResult(
                name="first-boot",
                index=1,
                instance_id="i-1",
                seed_digests={"user-data": "c" * 64},
                cloud_init=CloudInitStatus(state="done", polls=3, reason="cloud-init finished"),
                timings=[
                    TimingMetric(name="init-local", kind="stage", seconds=0.5, result="SUCCESS"),
                    TimingMetric(
                        name="modules-final/config-scripts-user",
                        kind="module",
                        seconds=0.2,
                        result="SUCCESS",
                    ),
                    TimingMetric(name="total", kind="total", seconds=3.0),
                ],
                diagnostics=[
                    DiagnosticEntry(
                        name="cloud-init-logs",
                        status="collected",
                        path="boots/001-first-boot/cloud-init.log",
                    ),
                    DiagnosticEntry(
                        name="journal", status="unavailable", reason="journalctl is not installed"
                    ),
                ],
                stop_reason=StopReason.EXITED,
                assertions=[assertion("done", "passed", boot="first-boot")],
            ),
            BootResult(
                name="changed-instance",
                index=2,
                instance_id="i-2",
                seed_digests={"user-data": "d" * 64},
                fault=FaultRecord(
                    type="malformed-cloud-config",
                    target="user-data",
                    parameters={},
                    before_sha256="e" * 64,
                    after_sha256="d" * 64,
                ),
                cloud_init=CloudInitStatus(
                    state="degraded",
                    polls=4,
                    reason="cloud-init finished with errors",
                    errors=1,
                ),
                stop_reason=StopReason.EXITED,
                assertions=[
                    assertion(
                        "marker",
                        "failed",
                        boot="changed-instance",
                        expected={"exists": True},
                        observed={"content": "a|b"},
                        reason="content differs",
                    ),
                    assertion(
                        "pkg",
                        "blocked",
                        boot="changed-instance",
                        type="package-installed",
                        required=False,
                        expected={"installed": True},
                        reason="transport lost",
                    ),
                ],
            ),
        ],
        "artifacts": [
            ArtifactReference(path="boots/001-first-boot/cloud-init.log", retention="durable"),
            ArtifactReference(path="transient/id_ed25519", retention="sensitive"),
        ],
        "configuration": {
            "cpus": ConfigurationValue(value=4, source=ConfigSource.PROJECT),
            "image_base_url": ConfigurationValue(
                value="https://mirror.example/", source=ConfigSource.CLI
            ),
            "memory_mib": ConfigurationValue(value=2048, source=ConfigSource.DEFAULT),
        },
        "retention": RetentionRecord(removed=["transient/seed-001/seed.iso"]),
        "warnings": ["could not remove transient/: busy"],
        "failure": None,
    }
    fields.update(overrides)
    return RunReportV1(**fields)


def errored_run() -> RunReportV1:
    """A run that failed while preparing its seed, so most evidence is unavailable."""
    return RunReportV1(
        producer=ProducerRecord(version="0.1.0"),
        run_id="20261108T020000Z-a1b2c3d4",
        state=RunState.FAILED,
        scenario=ScenarioIdentity(name="basic-boot", source_path="/s.yaml", source_sha256="0" * 64),
        host=HOST.model_copy(update={"kernel_release": "6.8.0", "os_release": None}),
        image=None,
        started_at=STARTED,
        finished_at=STARTED,
        duration_seconds=2.0,
        outcome="error",
        exit_code=4,
        network_mode="nat",
        boots=[
            BootResult(
                name="boot",
                index=1,
                instance_id="i-1",
                seed_digests={},
                stop_reason=None,
                assertions=[
                    assertion(
                        "marker",
                        "blocked",
                        expected={"exists": True},
                        reason="not run: cannot build the seed",
                    )
                ],
            )
        ],
        artifacts=[ArtifactReference(path="events.ndjson", retention="durable")],
        warnings=[],
        failure=FailureRecord(
            code="seed-build-failed",
            phase=ErrorPhase.PREPARATION,
            message="cannot build the seed",
            remediation="check the scenario's payload files",
            exit_code=4,
            context={"path": "/work/user-data"},
        ),
    )


# ----------------------------------------------------------------------------------------------------
# Summary snapshots

# The expected pages, kept as Markdown files so they can be read rendered.
SNAPSHOTS = Path(__file__).parent / "snapshots"


def snapshot(name: str) -> str:
    return (SNAPSHOTS / name).read_text(encoding="utf-8")


def test_summary_of_a_failed_run_leads_with_the_outcome_and_failed_assertions() -> None:
    assert render_summary(failed_run()) == snapshot("summary-failed.md")


def test_summary_of_an_errored_run_states_every_unavailable_value() -> None:
    assert render_summary(errored_run()) == snapshot("summary-errored.md")


def test_summary_of_a_passing_run_leaves_out_empty_sections() -> None:
    boots = [
        boot.model_copy(update={"assertions": [assertion("done", "passed", boot=boot.name)]})
        for boot in failed_run().boots
    ]
    configuration = {"memory_mib": ConfigurationValue(value=2048, source=ConfigSource.DEFAULT)}

    summary = render_summary(
        failed_run(
            outcome="passed", exit_code=0, boots=boots, warnings=[], configuration=configuration
        )
    )

    assert summary.startswith("# instance-change: passed\n\n- **Outcome:** passed, exit code 0")
    assert "- **Assertions:** 2 passed of 2\n" in summary
    for absent in ("## Failure", "## Failed assertions", "## Warnings"):
        assert absent not in summary
    assert summary.endswith("- **Configuration:** built-in defaults\n")


@pytest.mark.parametrize(
    ("state", "exit_code", "headline"),
    [
        (RunState.TIMED_OUT, 8, "error (timed out)"),
        (RunState.INTERRUPTED, 130, "error (interrupted)"),
        (RunState.SKIPPED, 77, "skipped"),
    ],
)
def test_summary_headline_names_how_an_errored_run_ended(
    state: RunState, exit_code: int, headline: str
) -> None:
    failure = errored_run().failure
    assert failure is not None
    report = errored_run().model_copy(
        update={
            "state": state,
            "exit_code": exit_code,
            "failure": failure.model_copy(update={"exit_code": exit_code}),
        }
    )

    assert render_summary(report).startswith(f"# basic-boot: {headline}\n")


def test_summary_of_an_unfinished_run_names_the_last_state() -> None:
    report = failed_run(
        state=RunState.BOOTING, finished_at=None, outcome=None, exit_code=None, failure=None
    )

    summary = render_summary(report)

    assert summary.startswith("# instance-change: unfinished\n")
    assert "- **Outcome:** not decided yet; the run last reached `booting`\n" in summary


def test_summary_table_cells_stay_on_one_line_and_keep_backticks_readable() -> None:
    long_output = "x" * 400
    boot = failed_run().boots[1]
    odd = assertion(
        "odd",
        "failed",
        boot=boot.name,
        expected="`quoted`",
        observed=long_output,
        reason="first line\nsecond | line",
    )
    report = failed_run(boots=[failed_run().boots[0], boot.model_copy(update={"assertions": [odd]})])

    row = next(line for line in render_summary(report).splitlines() if "`odd`" in line)

    assert '`` "`quoted`" ``' in row
    assert "first line second \\| line" in row
    clipped = row.split(" | ")[4]
    assert clipped == "`" + ('"' + "x" * 158)[:159] + "…`"


def test_summary_lists_only_the_slowest_modules_but_every_stage() -> None:
    modules = [
        TimingMetric(name=f"modules-config/config-{index}", kind="module", seconds=index / 10)
        for index in range(1, 9)
    ]
    stages = [TimingMetric(name=f"stage-{index}", kind="stage", seconds=1.0) for index in range(3)]
    boot = failed_run().boots[0].model_copy(update={"timings": [*modules, *stages]})

    summary = render_summary(failed_run(boots=[boot, failed_run().boots[1]]))

    listed = [line.split(" | ")[1] for line in summary.splitlines() if " | module | " in line]
    assert listed == [f"`modules-config/config-{index}`" for index in (8, 7, 6, 5, 4)]
    assert sum(" | stage | " in line for line in summary.splitlines()) == 3


# ----------------------------------------------------------------------------------------------------
# Report contract


def test_report_round_trips_and_regenerates_the_same_summary(tmp_path: Path) -> None:
    report = failed_run()
    path = tmp_path / REPORT_FILENAME
    path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")

    loaded = read_report(path)

    assert loaded == report
    assert render_summary(loaded) == render_summary(report)


def test_report_writes_wall_times_in_utc_with_a_z_suffix() -> None:
    document = failed_run().model_dump(mode="json")

    assert document["started_at"] == "2026-11-08T02:00:00Z"
    assert document["finished_at"] == "2026-11-08T02:01:35Z"


def test_report_writes_unavailable_values_explicitly() -> None:
    document = errored_run().model_dump(mode="json")

    assert document["image"] is None
    assert document["configuration"] is None
    assert document["host"]["os_release"] is None
    boot = document["boots"][0]
    assert (boot["cloud_init"], boot["stop_reason"], boot["timings"]) == (None, None, [])


def test_report_records_producer_host_and_configuration_provenance() -> None:
    document = failed_run().model_dump(mode="json")

    assert document["producer"] == {"name": "cloud-boot", "version": "0.1.0"}
    assert document["host"]["architecture"] == "x86_64"
    assert document["image"]["signer_fingerprint"] == "ABCD1234"
    assert document["configuration"]["cpus"] == {"value": 4, "source": "project"}


def test_report_rejects_a_configuration_value_without_a_known_source() -> None:
    with pytest.raises(ValidationError, match="source"):
        failed_run(configuration={"cpus": {"value": 4, "source": "environment"}})


@pytest.mark.parametrize("path", ["/var/log/cloud-init.log", "../escape", ""])
def test_report_keeps_every_path_run_relative(path: str) -> None:
    with pytest.raises(ValidationError, match="run-relative"):
        DiagnosticEntry(name="journal", status="collected", path=path)
    with pytest.raises(ValidationError, match="run-relative"):
        RetentionRecord(removed=[path])


def test_diagnostic_entry_names_its_file_or_why_it_is_missing() -> None:
    with pytest.raises(ValidationError, match="needs its path"):
        DiagnosticEntry(name="journal", status="collected")
    with pytest.raises(ValidationError, match="needs a reason"):
        DiagnosticEntry(name="journal", status="failed")


def test_producer_record_names_this_version() -> None:
    assert producer_record() == ProducerRecord(name="cloud-boot", version=__version__)


def test_host_summary_reports_an_unreadable_os_release_as_unknown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unreadable() -> dict[str, str]:
        raise OSError("no os-release")

    monkeypatch.setattr(platform, "freedesktop_os_release", unreadable)

    host = host_summary()

    assert host.os_release is None
    assert host.architecture == platform.machine()
    assert host.python_version == platform.python_version()


def test_host_summary_reads_the_distribution_name(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        platform, "freedesktop_os_release", lambda: {"PRETTY_NAME": "Ubuntu 24.04.1 LTS"}
    )

    assert host_summary().os_release == "Ubuntu 24.04.1 LTS"


# ----------------------------------------------------------------------------------------------------
# Coordinator output


@pytest.fixture
def scenario(tmp_path: Path) -> LoadedScenario:
    source = tmp_path / "scenario.yaml"
    source.write_text(SCENARIO, encoding="utf-8")
    return load_scenario(source)


def test_run_writes_a_summary_that_its_report_regenerates(
    tmp_path: Path, scenario: LoadedScenario
) -> None:
    harness = Harness(tmp_path)

    result = harness.run(scenario)

    assert result.exit_code == 0
    assert harness.workspace is not None
    report = read_report(harness.workspace.path / REPORT_FILENAME)
    summary = (harness.workspace.path / SUMMARY_FILENAME).read_text(encoding="utf-8")
    assert summary == render_summary(report)
    assert summary.startswith("# basic-boot: passed\n")
    assert report.producer == producer_record()
    assert report.host == host_summary()
    assert report.started_at == STARTED.astimezone(UTC)


def test_run_records_a_summary_it_cannot_write_as_a_warning(
    tmp_path: Path, scenario: LoadedScenario, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(*_args: object) -> Path:
        raise ArtifactError("cannot write an artifact file", context={"path": SUMMARY_FILENAME})

    monkeypatch.setattr(cloud_boot.coordinator, "write_summary", refuse)
    harness = Harness(tmp_path)

    result = harness.run(scenario)

    assert (result.exit_code, result.outcome) == (0, "passed")
    assert harness.workspace is not None
    assert not (harness.workspace.path / SUMMARY_FILENAME).exists()
    assert harness.report()["warnings"] == [
        "could not write the summary: cannot write an artifact file"
    ]


def test_run_rejects_a_malformed_configuration_before_starting(tmp_path: Path) -> None:
    harness = Harness(tmp_path)

    with pytest.raises(ValidationError):
        RunCoordinator(harness.dependencies(), configuration={"cpus": 4})
    assert harness.events == []
