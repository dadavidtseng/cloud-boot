# ----------------------------------------------------------------------------------------------------
# report.py
# ----------------------------------------------------------------------------------------------------

"""The versioned run report, its lifecycle checkpoints, and the single source of a run's exit code.

`decide_outcome` turns a run's failure and assertion results into its outcome and exit code;
the CLI and the report both use it, so they cannot disagree. `RunReportV1` refuses to be built
when its fields contradict each other, and `write_report` saves it atomically as `report.json`.

The coordinator rewrites the report at every lifecycle transition, so an interrupted run still
leaves a valid report naming the last state it reached. Until the state is terminal, the
outcome, exit code, finish time, and failure are `null`.

At the end of a run, `render_summary` turns the final report into `summary.md`, a short
Markdown page to read first or attach to an issue. It reads nothing but the report, so
`read_report` followed by `render_summary` regenerates the same page from a saved run.
"""

# ----------------------------------------------------------------------------------------------------
from __future__ import annotations

import json
import math
import platform
from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path, PurePosixPath
from typing import Literal

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    field_validator,
    model_validator,
)

from . import __version__
from .artifacts import Retention, RunWorkspace
from .assertions import AssertionResult, all_required_passed
from .errors import CloudBootError, ErrorPhase, ExitCode
from .image_store import VerifiedImage
from .models import ConfigSource, NetworkMode
from .scenario import LoadedScenario
from .seed import SeedArtifact
from .vm import StopReason

# ----------------------------------------------------------------------------------------------------
__all__ = [
    "REPORT_FILENAME",
    "SUMMARY_FILENAME",
    "ArtifactReference",
    "BootResult",
    "CloudInitState",
    "CloudInitStatus",
    "ConfigurationValue",
    "DiagnosticEntry",
    "FailureRecord",
    "FaultRecord",
    "HostSummary",
    "ImageIdentity",
    "Outcome",
    "ProducerRecord",
    "RetentionRecord",
    "RunReportV1",
    "RunState",
    "ScenarioIdentity",
    "TimingKind",
    "TimingMetric",
    "decide_outcome",
    "fault_record",
    "host_summary",
    "image_identity",
    "producer_record",
    "read_report",
    "render_summary",
    "scenario_identity",
    "seed_digests",
    "terminal_state",
    "write_report",
    "write_summary",
]

# ----------------------------------------------------------------------------------------------------
REPORT_FILENAME = "report.json"
SUMMARY_FILENAME = "summary.md"

# How many of each boot's slowest cloud-init modules the summary lists; the report has them all.
SUMMARY_SLOWEST_MODULES = 5

# The longest JSON value or reason a summary table cell shows before it is cut.
_SUMMARY_CELL_CHARS = 160

# passed: every required assertion passed; failed: one was failed or blocked (exit 7);
# error: a CloudBootError ended the run with its own exit code.
type Outcome = Literal["passed", "failed", "error"]

# Exit codes that mean a signal stopped the run.
_SIGNAL_EXIT_CODES = frozenset({ExitCode.SIGHUP, ExitCode.SIGINT, ExitCode.SIGTERM})


# ----------------------------------------------------------------------------------------------------
class RunState(StrEnum):
    """The last lifecycle state a run reached, in the order a run passes through them.

    Validation and preflight happen before the run directory exists, so the first checkpoint
    already records `PREFLIGHTED`. The last five are terminal; only they come with an outcome
    and exit code. Values appear in `report.json` and `events.ndjson`, so renaming one is a
    breaking change.

    Attributes:
        CREATED: The run directory exists.
        VALIDATED: The scenario was validated.
        PREFLIGHTED: Host commands and KVM access were checked.
        IMAGE_READY: The base image is authenticated and cached.
        RUN_PREPARED: The run key, seed media, and overlay exist.
        BOOTING: QEMU was started.
        SSH_READY: The guest accepts SSH.
        CLOUD_INIT_TERMINAL: cloud-init reached a final status.
        ASSERTING: Assertions are being checked.
        COLLECTING: Guest logs are being copied.
        STOPPING: The guest and QEMU are being stopped.
        COMPLETED: The run finished; assertions may still have failed.
        FAILED: An error ended the run.
        TIMED_OUT: A time limit ended the run.
        INTERRUPTED: A signal ended the run.
        SKIPPED: A missing host capability meant the run did not execute.
    """

    CREATED = "created"
    VALIDATED = "validated"
    PREFLIGHTED = "preflighted"
    IMAGE_READY = "image_ready"
    RUN_PREPARED = "run_prepared"
    BOOTING = "booting"
    SSH_READY = "ssh_ready"
    CLOUD_INIT_TERMINAL = "cloud_init_terminal"
    ASSERTING = "asserting"
    COLLECTING = "collecting"
    STOPPING = "stopping"
    COMPLETED = "completed"
    FAILED = "failed"
    TIMED_OUT = "timed_out"
    INTERRUPTED = "interrupted"
    SKIPPED = "skipped"

    @property
    def is_terminal(self) -> bool:
        """Whether the run has ended in this state."""
        return self in _TERMINAL_STATES


_TERMINAL_STATES = frozenset(
    {
        RunState.COMPLETED,
        RunState.FAILED,
        RunState.TIMED_OUT,
        RunState.INTERRUPTED,
        RunState.SKIPPED,
    }
)


# ----------------------------------------------------------------------------------------------------
def terminal_state(failure: CloudBootError | None) -> RunState:
    """Return the terminal state for a run that ended with `failure`, or completed without one."""
    return RunState.COMPLETED if failure is None else _failure_state(failure.exit_code)


# ----------------------------------------------------------------------------------------------------
def _failure_state(exit_code: int) -> RunState:
    """Return the terminal state an error's exit code implies: timed out, interrupted, or failed."""
    if exit_code == ExitCode.TIMEOUT:
        return RunState.TIMED_OUT
    if exit_code in _SIGNAL_EXIT_CODES:
        return RunState.INTERRUPTED
    return RunState.FAILED


# ----------------------------------------------------------------------------------------------------
class _ReportModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


# ----------------------------------------------------------------------------------------------------
class ScenarioIdentity(_ReportModel):
    """Which scenario ran, identified by the bytes that were validated.

    Attributes:
        name: The scenario's `name` field.
        source_path: The absolute path of the scenario file.
        source_sha256: SHA-256 of the file as it was loaded, even if it changed during the run.
    """

    name: str
    source_path: str
    source_sha256: str


# ----------------------------------------------------------------------------------------------------
class ImageIdentity(_ReportModel):
    """The base image the guest booted from, with its honest verification level.

    Attributes:
        digest: SHA-256 of the image file.
        size_bytes: The image file's size.
        source_url: Where the image was downloaded from.
        checksum_verified: Whether the image matched the release's SHA256SUMS.
        signature_authenticated: Whether `gpgv` accepted the signature on SHA256SUMS against
            the trusted keyring; always true for images from `ImageStore`.
        signer_fingerprint: Primary-key fingerprint of the key that signed SHA256SUMS, or
            `None` if it is not known.
    """

    digest: str
    size_bytes: int
    source_url: str
    checksum_verified: bool
    signature_authenticated: bool
    signer_fingerprint: str | None = None


# ----------------------------------------------------------------------------------------------------
class ProducerRecord(_ReportModel):
    """The tool that wrote the report, so a report found later can be tied to the code behind it.

    Attributes:
        name: Always `cloud-boot`.
        version: The cloud-boot version, such as `0.1.0`.
    """

    name: Literal["cloud-boot"] = "cloud-boot"
    version: str


# ----------------------------------------------------------------------------------------------------
def producer_record() -> ProducerRecord:
    """Describe this cloud-boot as the producer of a report."""
    return ProducerRecord(version=__version__)


# ----------------------------------------------------------------------------------------------------
class HostSummary(_ReportModel):
    """The host the run executed on, as Python reports it without running any command.

    Attributes:
        system: The operating system, such as `Linux`.
        kernel_release: The kernel release, such as `6.8.0-49-generic`.
        architecture: The machine architecture, such as `x86_64`.
        os_release: The distribution's `PRETTY_NAME`, such as `Ubuntu 24.04.1 LTS`, or `None`
            when no os-release file can be read.
        python_version: The Python that ran cloud-boot, such as `3.12.3`.
    """

    system: str
    kernel_release: str
    architecture: str
    os_release: str | None
    python_version: str


# ----------------------------------------------------------------------------------------------------
def host_summary() -> HostSummary:
    """Describe the current host; a missing os-release file leaves `os_release` unknown."""
    uname = platform.uname()
    try:
        os_release = platform.freedesktop_os_release().get("PRETTY_NAME")
    except OSError:
        os_release = None
    return HostSummary(
        system=uname.system,
        kernel_release=uname.release,
        architecture=uname.machine,
        os_release=os_release,
        python_version=platform.python_version(),
    )


# ----------------------------------------------------------------------------------------------------
# How cloud-init ended, or why that is unknown. `done`, `degraded`, `error`, and `disabled` are
# cloud-init's own terminal states; `running` is only seen while waiting.
type CloudInitState = Literal[
    "done",
    "degraded",
    "error",
    "disabled",
    "running",
    "timeout",
    "transport-unavailable",
    "unavailable",
]


# ----------------------------------------------------------------------------------------------------
class CloudInitStatus(_ReportModel):
    """cloud-init's state at the end of the wait, with the fields its status command reported.

    Attributes:
        state: The terminal state; `timeout`, `transport-unavailable`, or `unavailable` when
            cloud-init could not be observed to finish.
        polls: How many status polls ran.
        reason: One line explaining `state`.
        format: `json`, or `text` for an older cloud-init; `None` if nothing was parsed.
        status: cloud-init's `status` value, such as `done`.
        extended_status: Its `extended_status`, such as `degraded done`; `None` if not reported.
        datasource: The datasource it reported, such as `nocloud`.
        boot_status_code: Why cloud-init ran or not, such as `enabled-by-generator`.
        errors: How many errors it reported.
        recoverable_errors: How many recoverable errors (warnings and the like) it reported.
    """

    state: CloudInitState
    polls: int
    reason: str
    format: Literal["json", "text"] | None = None
    status: str | None = None
    extended_status: str | None = None
    datasource: str | None = None
    boot_status_code: str | None = None
    errors: int | None = None
    recoverable_errors: int | None = None


# ----------------------------------------------------------------------------------------------------
# `stage` is a cloud-init boot stage, `module` a config module within one, `event` any other
# measured step, and `total` the whole of cloud-init's work in the boot.
type TimingKind = Literal["stage", "module", "event", "total"]


# ----------------------------------------------------------------------------------------------------
class TimingMetric(_ReportModel):
    """How long one cloud-init step took in the guest, from `cloud-init analyze dump`.

    Attributes:
        name: The step, such as `init-network` or `modules-config/config-ssh`.
        kind: `stage`, `module`, `event`, or `total`.
        seconds: Its duration in seconds.
        result: cloud-init's result for it, such as `SUCCESS`; `None` if not reported.
    """

    name: str
    kind: TimingKind
    seconds: float
    result: str | None = None


# ----------------------------------------------------------------------------------------------------
class DiagnosticEntry(_ReportModel):
    """One piece of guest diagnostic evidence, and whether it was collected.

    Attributes:
        name: What it is, such as `cloud-init-analyze` or `journal`.
        status: `collected`; `unavailable` when the guest lacks the command or permission; or
            `failed` when collecting it went wrong.
        path: The run-relative file, when collected.
        reason: Why it is not collected.
        retention: `sensitive` for the raw log archive, which redaction cannot scan.
    """

    name: str
    status: Literal["collected", "unavailable", "failed"]
    path: str | None = None
    reason: str | None = None
    retention: Literal["durable", "sensitive"] = "durable"

    @field_validator("path")
    @classmethod
    def require_relative_path(cls, path: str | None) -> str | None:
        """Keep the evidence path portable: run-relative, never absolute or traversing."""
        return None if path is None else _run_relative(path)

    @model_validator(mode="after")
    def require_path_or_reason(self) -> DiagnosticEntry:
        """A collected entry names its file; any other names why it is missing."""
        if self.status == "collected" and self.path is None:
            raise ValueError("a collected diagnostic needs its path")
        if self.status != "collected" and not self.reason:
            raise ValueError(f"an {self.status} diagnostic needs a reason")
        return self


# ----------------------------------------------------------------------------------------------------
def _run_relative(path: str) -> str:
    """Return `path` if it is run-relative; reject an empty, absolute, or traversing path."""
    pure = PurePosixPath(path)
    if not pure.parts or pure.is_absolute() or ".." in pure.parts:
        raise ValueError(f"artifact paths must be run-relative: {path!r}")
    return path


# ----------------------------------------------------------------------------------------------------
class FaultRecord(_ReportModel):
    """A deliberate NoCloud fault as it was applied to a boot's seed media.

    Attributes:
        type: The fault type, such as `malformed-cloud-config`.
        target: The NoCloud file it changed, such as `user-data`.
        parameters: Its other settings, such as `size_bytes`; empty if it has none.
        before_sha256: SHA-256 of the file as cloud-boot would have written it.
        after_sha256: SHA-256 of the file on the media, or `None` if the fault removed it.
    """

    type: str
    target: str
    parameters: dict[str, int]
    before_sha256: str
    after_sha256: str | None


# ----------------------------------------------------------------------------------------------------
class BootResult(_ReportModel):
    """What happened during one boot plan.

    Attributes:
        name: The boot plan's name.
        index: Its 1-based position in the run.
        instance_id: The NoCloud instance ID the plan boots with.
        seed_digests: SHA-256 of each NoCloud file on its seed media, by file name; empty if the
            seed was never built. With a fault, these are the faulted files.
        fault: The NoCloud fault applied to this boot's seed, or `None`.
        cloud_init: How cloud-init ended, or `None` if the run never waited for it.
        timings: cloud-init's stage and module timings; empty when unavailable.
        diagnostics: The guest evidence collected, or why each piece is missing.
        stop_reason: How QEMU ended (`exited`, `terminated`, or `killed`), or `None` if QEMU
            never started or did not stop cleanly.
        assertions: One result per assertion, in declaration order.
    """

    name: str
    index: int
    instance_id: str | None
    seed_digests: dict[str, str]
    fault: FaultRecord | None = None
    cloud_init: CloudInitStatus | None = None
    timings: list[TimingMetric] = Field(default_factory=list)
    diagnostics: list[DiagnosticEntry] = Field(default_factory=list)
    stop_reason: StopReason | None
    assertions: list[AssertionResult]


# ----------------------------------------------------------------------------------------------------
def _json_value(value: object) -> JsonValue:
    """Return `value` as JSON: lists and tuples recurse, dict keys become text, the rest `str()`."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    return str(value)


# ----------------------------------------------------------------------------------------------------
class FailureRecord(_ReportModel):
    """The `CloudBootError` that ended the run, in its stable serialized shape.

    Attributes:
        code: The error's stable machine-readable code, such as `seed-build-failed`.
        phase: Where in the run it happened (an `ErrorPhase` value).
        message: What went wrong.
        remediation: What the user can do about it, if known.
        exit_code: The exit code the run ends with.
        context: Details for diagnosis, reduced to JSON values.
    """

    code: str
    phase: ErrorPhase
    message: str
    remediation: str | None
    exit_code: int
    context: dict[str, JsonValue]

    @classmethod
    def from_error(cls, error: CloudBootError) -> FailureRecord:
        """Build a record whose context holds only JSON values; anything else becomes text."""
        return cls(
            code=error.code,
            phase=ErrorPhase(error.phase),
            message=error.message,
            remediation=error.remediation,
            exit_code=error.exit_code,
            context={key: _json_value(value) for key, value in error.context.items()},
        )


# ----------------------------------------------------------------------------------------------------
class ArtifactReference(_ReportModel):
    """One file the run directory held when the report was written.

    Attributes:
        path: Run-relative path, never absolute or traversing.
        retention: `durable` for redacted evidence that is kept, `sensitive` for seed media,
            overlays, keys, and raw binaries that were never scanned for secrets.
    """

    path: str
    retention: Retention

    @field_validator("path")
    @classmethod
    def require_relative_path(cls, path: str) -> str:
        """Keep artifact references portable: run-relative, never absolute or traversing."""
        return _run_relative(path)


# ----------------------------------------------------------------------------------------------------
class RetentionRecord(_ReportModel):
    """The sensitive-artifact policy the run used, and what it removed.

    Attributes:
        retain_sensitive_artifacts: `--retain-sensitive-artifacts` was given.
        cleanup: `--cleanup` was given: retained sensitive files are kept only if the run
            does not pass.
        removed: Run-relative paths of sensitive files the policy deleted when the run ended;
            empty until then.
    """

    retain_sensitive_artifacts: bool = False
    cleanup: bool = False
    removed: list[str] = []

    @field_validator("removed")
    @classmethod
    def require_relative_paths(cls, removed: list[str]) -> list[str]:
        """Keep the removed paths run-relative, like every other path in the report."""
        return [_run_relative(path) for path in removed]


# ----------------------------------------------------------------------------------------------------
class ConfigurationValue(_ReportModel):
    """One effective setting of the run and the source it came from.

    Attributes:
        value: The value, without credentials.
        source: The source that set it: `default`, `user`, `project`, `scenario`, or `cli`.
    """

    value: JsonValue
    source: ConfigSource


# ----------------------------------------------------------------------------------------------------
class RunReportV1(_ReportModel):
    """The version-1 run report written as `report.json`, at every checkpoint and at the end.

    Construction fails if the fields disagree, so an inconsistent report can never be written.
    Until `state` is terminal, `finished_at`, `outcome`, `exit_code`, and `failure` are `None`;
    once it is, the state, outcome, exit code, failure, and assertion results must agree.

    Values that could not be observed stay explicit: they are written as `null`, or as a
    status with a reason, never left out or replaced by a plausible default.

    Attributes:
        report_version: The report format version, always 1.
        producer: The cloud-boot version that wrote the report.
        run_id: The run ID, which is also the run directory's name.
        state: The last lifecycle state the run reached.
        scenario: Which scenario ran.
        host: The host the run executed on.
        image: The base image, or `None` if the run has not resolved one.
        started_at: Wall-clock start time, in UTC.
        finished_at: Wall-clock end time in UTC, or `None` while the run is unfinished. The two
            are not checked against each other: the wall clock may be adjusted during a run,
            which must not make the report unwritable.
        duration_seconds: Elapsed time so far, measured on a monotonic clock.
        outcome: `passed`, `failed`, or `error`; `None` while the run is unfinished.
        exit_code: The exit code the run ends with; `None` while the run is unfinished.
        network_mode: The guest network mode every boot used, `nat` or `restricted`.
        boots: One result per boot plan, in order.
        artifacts: Every file in the run directory when the report was written, except the
            report itself and `summary.md`, sorted by path. Files the retention policy removed
            are not listed.
        configuration: Every effective setting with the source it came from (`default`,
            `user`, `project`, `scenario`, or `cli`), without credentials; `None` when the run
            was started without a resolved configuration.
        retention: The sensitive-artifact policy and what it removed.
        warnings: Problems that did not change the outcome, such as cleanup failures.
        failure: The error that ended the run, or `None`.
    """

    report_version: Literal[1] = 1
    producer: ProducerRecord
    run_id: str
    state: RunState
    scenario: ScenarioIdentity
    host: HostSummary
    image: ImageIdentity | None
    started_at: AwareDatetime
    finished_at: AwareDatetime | None
    duration_seconds: float
    outcome: Outcome | None
    exit_code: int | None
    network_mode: NetworkMode | None = None
    boots: list[BootResult]
    artifacts: list[ArtifactReference]
    configuration: dict[str, ConfigurationValue] | None = None
    retention: RetentionRecord = RetentionRecord()
    warnings: list[str]
    failure: FailureRecord | None

    @field_validator("started_at", "finished_at")
    @classmethod
    def normalize_to_utc(cls, value: datetime | None) -> datetime | None:
        """Keep wall times in UTC, so they are written as RFC 3339 with a `Z` suffix."""
        return None if value is None else value.astimezone(UTC)

    @field_validator("duration_seconds")
    @classmethod
    def require_finite_duration(cls, value: float) -> float:
        """Reject negative, infinite, or NaN durations."""
        if not math.isfinite(value) or value < 0:
            raise ValueError("duration must be finite and non-negative")
        return value

    @model_validator(mode="after")
    def require_consistent_outcome(self) -> RunReportV1:
        """Tie state, outcome, exit code, failure, and assertion results together.

        An unfinished run has none of the end-of-run fields. A finished run with a failure has
        outcome `error`, the failure's exit code, and the state that exit code implies; without
        one, the state is `completed`, and the outcome is `passed` with exit code 0 when every
        required assertion passed, and `failed` with exit code 7 otherwise.
        """
        if not self.state.is_terminal:
            if (self.finished_at, self.outcome, self.exit_code, self.failure) != (None,) * 4:
                raise ValueError("an unfinished run has no finish time, outcome, or failure yet")
            return self
        if self.finished_at is None or self.outcome is None or self.exit_code is None:
            raise ValueError("a finished run needs a finish time, outcome, and exit code")
        all_assertions = [result for boot in self.boots for result in boot.assertions]
        if self.failure is not None:
            if self.outcome != "error" or self.exit_code != self.failure.exit_code:
                raise ValueError("a failed run must report outcome 'error' and the failure exit code")
            if self.state not in {RunState.SKIPPED, _failure_state(self.exit_code)}:
                raise ValueError(f"exit code {self.exit_code} contradicts state {self.state}")
        elif self.state != RunState.COMPLETED:
            raise ValueError(f"state {self.state} requires a failure record")
        elif self.outcome == "error":
            raise ValueError("outcome 'error' requires a failure record")
        elif self.outcome == "passed":
            if self.exit_code != ExitCode.SUCCESS or not all_required_passed(all_assertions):
                raise ValueError("outcome 'passed' requires exit code 0 and passing assertions")
        elif self.exit_code != ExitCode.ASSERTION or all_required_passed(all_assertions):
            raise ValueError(
                "outcome 'failed' requires exit code 7 and a failed or blocked assertion"
            )
        return self


# ----------------------------------------------------------------------------------------------------
def decide_outcome(
    *, failure: CloudBootError | None, assertions: Sequence[AssertionResult]
) -> tuple[Outcome, int]:
    """Return the run outcome and exit code; the CLI and the report must both use this result.

    The most specific terminal condition wins: an error's own exit code beats assertion results.
    """
    if failure is not None:
        return "error", failure.exit_code
    if all_required_passed(assertions):
        return "passed", int(ExitCode.SUCCESS)
    return "failed", int(ExitCode.ASSERTION)


# ----------------------------------------------------------------------------------------------------
def write_report(workspace: RunWorkspace, report: RunReportV1) -> Path:
    """Write `report.json` atomically.

    Raises:
        ArtifactError: If the report cannot be persisted; the run must then exit 9, never 0.
    """
    return workspace.write_text_atomic(REPORT_FILENAME, report.model_dump_json(indent=2) + "\n")


# ----------------------------------------------------------------------------------------------------
def read_report(path: Path) -> RunReportV1:
    """Load a saved `report.json`, validated exactly as it was when it was written.

    Raises:
        OSError: If the file cannot be read.
        pydantic.ValidationError: If it is not a valid version-1 report.
    """
    return RunReportV1.model_validate_json(path.read_bytes())


# ----------------------------------------------------------------------------------------------------
def write_summary(workspace: RunWorkspace, report: RunReportV1) -> Path:
    """Write `summary.md`, rendered from `report`, redacted and atomically.

    Raises:
        ArtifactError: If the summary cannot be persisted.
    """
    return workspace.write_text_atomic(SUMMARY_FILENAME, render_summary(report))


# ----------------------------------------------------------------------------------------------------
def scenario_identity(loaded: LoadedScenario) -> ScenarioIdentity:
    """Identify the scenario by name, path, and the SHA-256 of the bytes that were validated."""
    return ScenarioIdentity(
        name=loaded.scenario.name,
        source_path=str(loaded.source_path),
        source_sha256=loaded.source_sha256,
    )


# ----------------------------------------------------------------------------------------------------
def image_identity(image: VerifiedImage) -> ImageIdentity:
    """Copy the verified image's identity, including how it was verified."""
    return ImageIdentity(
        digest=image.digest,
        size_bytes=image.size_bytes,
        source_url=image.source_url,
        checksum_verified=image.checksum_verified,
        signature_authenticated=image.signature_authenticated,
        signer_fingerprint=image.signer_fingerprint,
    )


# ----------------------------------------------------------------------------------------------------
def seed_digests(seed: SeedArtifact) -> dict[str, str]:
    """Map each NoCloud file on the seed media to its SHA-256, keyed by file name."""
    return {entry.name: entry.sha256 for entry in seed.files}


# ----------------------------------------------------------------------------------------------------
def fault_record(seed: SeedArtifact) -> FaultRecord | None:
    """Describe the fault applied to the seed media, or return `None` if there was none."""
    fault = seed.fault
    if fault is None:
        return None
    return FaultRecord(
        type=fault.type,
        target=fault.target,
        parameters=dict(fault.parameters),
        before_sha256=fault.before_sha256,
        after_sha256=fault.after_sha256,
    )


# ----------------------------------------------------------------------------------------------------
def render_summary(report: RunReportV1) -> str:
    """Render `summary.md` from the report alone, so a saved report regenerates the same page.

    The page opens with the outcome, then why the run failed, the failed and blocked
    assertions, each boot, the diagnostics that are missing, the cloud-init timings, any
    warnings, and what identifies the run for reproduction. Sections with nothing to say are
    left out, except that missing diagnostics and timings are stated. The text depends on
    nothing but `report`: no clock, locale, or file system.
    """
    lines = [f"# {report.scenario.name}: {_headline(report)}", "", *_overview(report)]
    for section in (
        _failure_section(report.failure),
        _failed_assertions_section(report.boots),
        _boots_section(report.boots),
        _diagnostics_section(report.boots),
        _timings_section(report.boots),
        _warnings_section(report.warnings),
        _reproduction_section(report),
    ):
        if section:
            lines += ["", *section]
    return "\n".join(lines) + "\n"


# ----------------------------------------------------------------------------------------------------
def _headline(report: RunReportV1) -> str:
    """Say how the run ended: its outcome, the state an error left it in, or unfinished."""
    if report.outcome is None:
        return "unfinished"
    if report.state is RunState.SKIPPED:
        return "skipped"
    if report.outcome == "error":
        return f"error ({report.state.value.replace('_', ' ')})"
    return report.outcome


# ----------------------------------------------------------------------------------------------------
def _overview(report: RunReportV1) -> list[str]:
    """Return the opening bullets: outcome, run, assertion counts, and evidence."""
    if report.outcome is None:
        outcome = f"not decided yet; the run last reached `{report.state.value}`"
    else:
        outcome = f"{report.outcome}, exit code {report.exit_code}, state `{report.state.value}`"
    started = report.started_at.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    results = [result for boot in report.boots for result in boot.assertions]
    sensitive = sum(1 for artifact in report.artifacts if artifact.retention == "sensitive")
    files = _plural(len(report.artifacts), "file")
    evidence = f"{files} listed in `{REPORT_FILENAME}`, {sensitive} sensitive"
    if report.retention.removed:
        removed = _plural(len(report.retention.removed), "sensitive file")
        evidence += f"; {removed} removed at the end"
    return [
        f"- **Outcome:** {outcome}",
        f"- **Run:** `{report.run_id}`, started {started}, took {report.duration_seconds:.1f} s",
        f"- **Assertions:** {_tally(results)}",
        f"- **Evidence:** {evidence}",
    ]


# ----------------------------------------------------------------------------------------------------
def _tally(results: Sequence[AssertionResult]) -> str:
    """Count results by status, such as `2 passed, 1 failed of 3`, or say none were declared."""
    if not results:
        return "none declared"
    counts = Counter(result.status for result in results)
    parts = [
        f"{counts[status]} {status}" for status in ("passed", "failed", "blocked") if counts[status]
    ]
    return f"{', '.join(parts)} of {len(results)}"


# ----------------------------------------------------------------------------------------------------
def _plural(count: int, noun: str) -> str:
    """Return `count` and `noun`, adding an `s` unless the count is one."""
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"


# ----------------------------------------------------------------------------------------------------
def _failure_section(failure: FailureRecord | None) -> list[str]:
    """Describe the error that ended the run, what to do next, and its context."""
    if failure is None:
        return []
    lines = [
        "## Failure",
        "",
        (
            f"`{failure.code}` during {failure.phase.value}, exit code {failure.exit_code}: "
            f"{failure.message}"
        ),
    ]
    if failure.remediation:
        lines += ["", f"**Next step:** {failure.remediation}"]
    if failure.context:
        lines.append("")
        lines += [
            f"- `{key}`: {_code(_clip(_json(failure.context[key])))}"
            for key in sorted(failure.context)
        ]
    return lines


# ----------------------------------------------------------------------------------------------------
def _failed_assertions_section(boots: Sequence[BootResult]) -> list[str]:
    """Tabulate every failed or blocked assertion with what was expected and observed."""
    rows = [
        _row(
            f"`{result.boot}`",
            f"`{result.id}` ({result.type})",
            result.status if result.required else f"{result.status} (optional)",
            _code(_clip(_json(result.expected))),
            _code(_clip(_json(result.observed))),
            _clip(result.reason),
        )
        for boot in boots
        for result in boot.assertions
        if result.status != "passed"
    ]
    if not rows:
        return []
    return [
        "## Failed assertions",
        "",
        "| Boot | Assertion | Status | Expected | Observed | Reason |",
        "| --- | --- | --- | --- | --- | --- |",
        *rows,
    ]


# ----------------------------------------------------------------------------------------------------
def _boots_section(boots: Sequence[BootResult]) -> list[str]:
    """Tabulate each boot's instance ID, cloud-init result, assertions, and QEMU stop, then faults."""
    if not boots:
        return []
    lines = [
        "## Boots",
        "",
        "| # | Boot | Instance ID | cloud-init | Assertions | QEMU stop |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    faults: list[str] = []
    for boot in boots:
        passed = sum(1 for result in boot.assertions if result.status == "passed")
        lines.append(
            _row(
                str(boot.index),
                f"`{boot.name}`",
                _code(boot.instance_id) if boot.instance_id is not None else "not set",
                _cloud_init(boot.cloud_init),
                f"{passed}/{len(boot.assertions)} passed",
                boot.stop_reason.value if boot.stop_reason is not None else "not recorded",
            )
        )
        if boot.fault is not None:
            parameters = "".join(
                f", {name} {value}" for name, value in sorted(boot.fault.parameters.items())
            )
            faults.append(
                f"- `{boot.name}` booted with fault `{boot.fault.type}` on "
                f"`{boot.fault.target}`{parameters}"
            )
    return [*lines, "", *faults] if faults else lines


# ----------------------------------------------------------------------------------------------------
def _cloud_init(status: CloudInitStatus | None) -> str:
    """Summarize cloud-init's end state, its error counts, and why, unless it is plain `done`."""
    if status is None:
        return "not observed"
    text: str = status.state
    if status.errors:
        text += f", {_plural(status.errors, 'error')}"
    if status.recoverable_errors:
        text += f", {_plural(status.recoverable_errors, 'recoverable error')}"
    if status.state != "done":
        text += f": {_clip(status.reason, 80)}"
    return text


# ----------------------------------------------------------------------------------------------------
def _diagnostics_section(boots: Sequence[BootResult]) -> list[str]:
    """Count each boot's collected diagnostics and name every missing one with its reason."""
    if not boots:
        return []
    lines = ["## Diagnostics", ""]
    for boot in boots:
        if not boot.diagnostics:
            lines.append(f"- `{boot.name}`: none collected")
            continue
        collected = sum(1 for entry in boot.diagnostics if entry.status == "collected")
        lines.append(f"- `{boot.name}`: {collected} of {len(boot.diagnostics)} collected")
        lines += [
            f"  - `{entry.name}` {entry.status}: {entry.reason}"
            for entry in boot.diagnostics
            if entry.status != "collected"
        ]
    return lines


# ----------------------------------------------------------------------------------------------------
def _timings_section(boots: Sequence[BootResult]) -> list[str]:
    """Tabulate each boot's cloud-init total, stages, and slowest modules, or say none exist."""
    if not boots:
        return []
    rows: list[str] = []
    for boot in boots:
        stages = sorted(
            (metric for metric in boot.timings if metric.kind in ("total", "stage")),
            key=lambda metric: metric.kind != "total",
        )
        modules = sorted(
            (metric for metric in boot.timings if metric.kind == "module"),
            key=lambda metric: (-metric.seconds, metric.name),
        )[:SUMMARY_SLOWEST_MODULES]
        rows += [
            _row(
                f"`{boot.name}`",
                f"`{metric.name}`",
                metric.kind,
                f"{metric.seconds:.3f}",
                metric.result or "",
            )
            for metric in (*stages, *modules)
        ]
    if not rows:
        return ["## cloud-init timings", "", "No timings were recorded."]
    return [
        "## cloud-init timings",
        "",
        (
            f"The total, every stage, and the {SUMMARY_SLOWEST_MODULES} slowest modules of each "
            f"boot; `{REPORT_FILENAME}` has every metric."
        ),
        "",
        "| Boot | Step | Kind | Seconds | Result |",
        "| --- | --- | --- | ---: | --- |",
        *rows,
    ]


# ----------------------------------------------------------------------------------------------------
def _warnings_section(warnings: Sequence[str]) -> list[str]:
    """List the problems that did not change the outcome."""
    if not warnings:
        return []
    return ["## Warnings", "", *(f"- {warning}" for warning in warnings)]


# ----------------------------------------------------------------------------------------------------
def _reproduction_section(report: RunReportV1) -> list[str]:
    """Name everything needed to rerun the same experiment: inputs, tool, host, and settings."""
    scenario, host = report.scenario, report.host
    network = f"`{report.network_mode}`" if report.network_mode is not None else "not recorded"
    distribution = host.os_release if host.os_release is not None else "distribution unknown"
    return [
        "## Reproduce",
        "",
        (
            f"- **Scenario:** `{scenario.name}` from {_code(scenario.source_path)}, "
            f"SHA-256 `{scenario.source_sha256}`"
        ),
        f"- **Image:** {_image(report.image)}",
        f"- **Network mode:** {network}",
        f"- **Producer:** {report.producer.name} {report.producer.version}",
        (
            f"- **Host:** {host.system} {host.kernel_release} ({host.architecture}), "
            f"{distribution}, Python {host.python_version}"
        ),
        *_configuration(report.configuration),
    ]


# ----------------------------------------------------------------------------------------------------
def _image(image: ImageIdentity | None) -> str:
    """Identify the base image and how it was verified, or say it was never resolved."""
    if image is None:
        return "not resolved"
    checksum = "checksum verified" if image.checksum_verified else "checksum not verified"
    if not image.signature_authenticated:
        signature = "signature not authenticated"
    elif image.signer_fingerprint is not None:
        signature = f"signature authenticated by `{image.signer_fingerprint}`"
    else:
        signature = "signature authenticated"
    return (
        f"SHA-256 `{image.digest}`, {image.size_bytes} bytes, from {_code(image.source_url)}; "
        f"{checksum}, {signature}"
    )


# ----------------------------------------------------------------------------------------------------
def _configuration(configuration: dict[str, ConfigurationValue] | None) -> list[str]:
    """List the settings that did not come from the built-in defaults, with their sources."""
    if configuration is None:
        return ["- **Configuration:** not recorded"]
    chosen = [
        f"  - `{name}` = {_code(_json(configuration[name].value))} from "
        f"{configuration[name].source.value}"
        for name in sorted(configuration)
        if configuration[name].source is not ConfigSource.DEFAULT
    ]
    if not chosen:
        return ["- **Configuration:** built-in defaults"]
    return ["- **Configuration:** built-in defaults, except", *chosen]


# ----------------------------------------------------------------------------------------------------
def _json(value: JsonValue) -> str:
    """Encode `value` as compact JSON with sorted keys, so the same value always reads the same."""
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(", ", ": "))


# ----------------------------------------------------------------------------------------------------
def _clip(text: str, limit: int = _SUMMARY_CELL_CHARS) -> str:
    """Return `text` on one line, cut to `limit` characters with an ellipsis if longer."""
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


# ----------------------------------------------------------------------------------------------------
def _code(text: str) -> str:
    """Format `text` as inline code, with a longer fence when it contains a backtick."""
    if "`" not in text:
        return f"`{text}`"
    return f"`` {text} ``"


# ----------------------------------------------------------------------------------------------------
def _row(*cells: str) -> str:
    """Return one Markdown table row; a pipe in a cell is escaped and a newline becomes a space."""
    escaped = (" ".join(cell.split("\n")).replace("|", "\\|") for cell in cells)
    return "| " + " | ".join(escaped) + " |"
