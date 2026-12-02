# ----------------------------------------------------------------------------------------------------
# cli.py
# ----------------------------------------------------------------------------------------------------

"""Command-line entry point: `cloud-boot doctor` and `cloud-boot run <scenario>`.

`doctor` prints every host capability check on stdout and exits 0 or 3.

For `run`, stdout carries only the run directory's path, so scripts can capture it; everything
else goes to stderr, one record per line: `INFO <phase>: …` for progress, `FAIL`/`WARN <id>
(<status>): …` for required and optional assertions that did not pass, then `ERROR <phase>: …`
and `HINT …` for the failure that ended the run. The return value is the process exit code.
With `--skip-unavailable-host`, a host that lacks only KVM gets `SKIP host: …` and exit 77
instead of exit 3; nothing runs, so stdout stays empty.

`--quiet` keeps only warnings and errors, `--verbose` adds elapsed times, and `--debug` adds
`DEBUG` records and writes every record to `tool.log` in the run directory. `--log-format json`
writes the same records as one JSON object per line instead. Neither format is the report
contract.

Every line written to stdout, stderr, or `tool.log` first passes through one run-scoped
`Redactor`, which holds every `CLOUD_BOOT_SECRET_*` value from the environment. Debug mode never
turns redaction off.

Seed media, overlays, and raw binaries are removed when a run ends. `--retain-sensitive-artifacts`
keeps them, with a warning, and is refused when the `CI` environment variable is set; adding
`--cleanup` keeps them only if the run does not pass.

During a run, SIGINT, SIGTERM, and SIGHUP are recorded rather than raised: the run stops at its
next wait or step, cleans up, writes its report, and exits 130, 143, or 129. A second signal
skips the guest shutdown and stops QEMU at once. If stdout or stderr is closed, output stops
but the run still cleans up.
"""

# ----------------------------------------------------------------------------------------------------
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import json
import os
import signal
import sys
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import FrameType
from typing import NoReturn, Protocol, TextIO

from . import __version__
from .artifacts import RetentionPolicy
from .config import CliOverrides, ConfigError, apply_to_scenario, resolve_config
from .coordinator import (
    RunCoordinator,
    RunResult,
    production_dependencies,
)
from .errors import CloudBootError, ErrorPhase, ExitCode
from .models import ResolvedConfig
from .preflight import CheckResult, CheckStatus, check_host
from .process import CancellationToken
from .redact import SECRET_ENV_PREFIX, Redactor
from .scenario import LoadedScenario, ScenarioValidationError, load_scenario

# ----------------------------------------------------------------------------------------------------
__all__ = ["RunContext", "build_parser", "main"]

type Progress = Callable[[str, str], None]


# ----------------------------------------------------------------------------------------------------
class _TextSink(Protocol):
    """The part of a text stream the CLI writes to: a real stream or a redacting wrapper."""

    def write(self, text: str, /) -> object: ...

    def flush(self) -> None: ...


# ----------------------------------------------------------------------------------------------------
class Runner(Protocol):
    """The coordinator surface the CLI drives."""

    def run(self, loaded: LoadedScenario) -> RunResult:
        """Run one loaded scenario."""
        ...


# ----------------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class RunContext:
    """The run-wide objects the CLI creates once per invocation and hands to the runner.

    Attributes:
        redactor: The run's only redactor; the runner passes it to its process and artifact
            sinks.
        retention: What happens to sensitive artifacts when the run ends.
        cancellation: Records termination signals; the runner passes it to every wait.
        config: The resolved configuration; `None` uses the built-in defaults.
        log_archive: Whether to fetch the guest's `cloud-init collect-logs` archive.
    """

    redactor: Redactor
    retention: RetentionPolicy = field(default_factory=RetentionPolicy)
    cancellation: CancellationToken = field(default_factory=CancellationToken)
    config: ResolvedConfig | None = None
    log_archive: bool = False


# Builds the runner for one invocation from its progress callback, environment, and context.
type RunnerFactory = Callable[[Progress, Mapping[str, str], RunContext], Runner]
# Runs every host capability check for `doctor`, given the environment.
type HostChecks = Callable[[Mapping[str, str]], Sequence[CheckResult]]

_STATUS_LABELS = {
    CheckStatus.PASSED: "PASS",
    CheckStatus.FAILED: "FAIL",
    CheckStatus.NOT_CHECKED: "----",
}

# Signals that stop a run in order. SIGPIPE is deliberately absent: Python ignores it, so a
# closed pipe raises an error that presentation handles instead of killing cloud-boot.
_STOP_SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)

# Values of `CI` that do not mean "running in CI".
_NOT_CI = frozenset({"", "0", "false", "no"})

_LEVELS = {"DEBUG": 10, "INFO": 20, "WARNING": 30, "ERROR": 40}
_TOOL_LOG = "tool.log"


# ----------------------------------------------------------------------------------------------------
class _ParserExit(Exception):
    """Raised by `_Parser` in place of `sys.exit`, carrying the exit status."""

    def __init__(self, status: int) -> None:
        super().__init__(status)
        self.status = status


# ----------------------------------------------------------------------------------------------------
class _Parser(argparse.ArgumentParser):
    """An ArgumentParser that returns control to `main` instead of calling `sys.exit`."""

    def __init__(self, *args: object, stdout: _TextSink, stderr: _TextSink, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)  # type: ignore[arg-type]
        self._stdout = stdout
        self._stderr = stderr

    def _print_message(self, message: str, file: object = None) -> None:
        if message:
            (self._stderr if file is sys.stderr else self._stdout).write(message)

    def exit(self, status: int = 0, message: str | None = None) -> NoReturn:
        """Raise instead of exiting, so `main` can return the status."""
        if message:
            self._stderr.write(message)
        raise _ParserExit(status)

    def error(self, message: str) -> NoReturn:
        """Report a usage error with the validation exit code."""
        self._stderr.write(self.format_usage())
        self._stderr.write(f"{self.prog}: error: {message}\n")
        raise _ParserExit(ExitCode.VALIDATION)


# ----------------------------------------------------------------------------------------------------
class _RedactingStream:
    """A text stream wrapper that redacts everything written through it.

    `argparse` writes usage errors and help itself, and an error can quote an argument, so the
    parser gets these wrappers instead of the raw streams.

    If the stream breaks, for example a closed pipe (`cloud-boot run ... | head`) or a vanished
    terminal, further writes are dropped instead of raised: presentation stops, the run does
    not. The broken descriptor is pointed at `/dev/null`, so Python's flush at exit cannot fail
    and replace the run's exit code with 120.
    """

    def __init__(self, stream: _TextSink, redactor: Redactor) -> None:
        self._stream = stream
        self._redactor = redactor
        self._broken = False

    def write(self, text: str) -> int:
        """Write `text` redacted; once the stream has broken, drop it."""
        if not self._broken:
            try:
                self._stream.write(self._redactor.redact_text(text))
            except OSError:
                self._break()
        return len(text)

    def flush(self) -> None:
        """Flush the stream, unless it has broken."""
        if not self._broken:
            try:
                self._stream.flush()
            except OSError:
                self._break()

    def _break(self) -> None:
        """Stop writing, and point a real broken descriptor at `/dev/null`."""
        self._broken = True
        try:
            descriptor = self._stream.fileno()  # type: ignore[attr-defined]
        except (AttributeError, OSError, ValueError):
            return  # Not a real file, such as a test's StringIO; nothing flushes it at exit.
        devnull = os.open(os.devnull, os.O_WRONLY)
        try:
            os.dup2(devnull, descriptor)
        finally:
            os.close(devnull)


# ----------------------------------------------------------------------------------------------------
class _Console:
    """Writes the CLI's stderr records: filtered by level, rendered as text or JSON, redacted.

    Text records keep the established `LABEL subject: message` lines; the label is the level
    name unless a record names another, such as `FAIL`. JSON records carry `level`, `phase`,
    `message`, `elapsed_seconds`, and any extra fields.

    Args:
        stream: Where records go; normally stderr.
        redactor: The run's redactor; every line passes through it before it is written or kept.
        threshold: Lowest level written, such as `"INFO"`.
        log_format: `"text"` or `"json"`.
        show_elapsed: Append the elapsed time to text records (`--verbose` and `--debug`).
        keep_lines: Keep every record, rendered as redacted text, for `tool.log`.
        monotonic: Clock for elapsed times.
    """

    def __init__(
        self,
        stream: _TextSink,
        redactor: Redactor,
        *,
        threshold: str = "INFO",
        log_format: str = "text",
        show_elapsed: bool = False,
        keep_lines: bool = False,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self._stream = stream
        self._redactor = redactor
        self._threshold = _LEVELS[threshold]
        self._json = log_format == "json"
        self._show_elapsed = show_elapsed
        self._kept: list[str] | None = [] if keep_lines else None
        self._monotonic = monotonic
        self._started = monotonic()

    @property
    def kept_lines(self) -> list[str]:
        """Redacted text records kept for `tool.log`; empty unless `keep_lines` was set."""
        return list(self._kept or [])

    def log(
        self, level: str, phase: str, message: str, *, label: str | None = None, **fields: object
    ) -> None:
        """Write one record if its level passes the threshold, and keep it for `tool.log`."""
        elapsed = round(self._monotonic() - self._started, 3)
        text = f"{label or level} {phase}: {message}"
        if self._show_elapsed:
            text += f" (+{elapsed:.1f}s)"
        text = self._redactor.redact_text(text)
        if self._kept is not None:
            self._kept.append(text)
        if _LEVELS[level] < self._threshold:
            return
        if self._json:
            record = {
                "level": level.lower(),
                "phase": phase,
                "message": message,
                "elapsed_seconds": elapsed,
                **fields,
            }
            # Redact the values before encoding; the encoded line is redacted again in case
            # escaping produced a form only the JSON-escaped pattern matches.
            line = json.dumps(self._redactor.redact_object(record), sort_keys=True)
            self._stream.write(self._redactor.redact_text(line) + "\n")
        else:
            self._stream.write(text + "\n")
        self._stream.flush()

    def debug(self, phase: str, message: str) -> None:
        """Log a `DEBUG` record."""
        self.log("DEBUG", phase, message)

    def info(self, phase: str, message: str) -> None:
        """Log an `INFO` record; this is the progress callback the runner gets."""
        self.log("INFO", phase, message)

    def failure(self, failure: CloudBootError) -> None:
        """Write the failure that ended the run, then its remediation as a `HINT` line.

        In JSON the remediation is a field of the one error record instead.
        """
        if self._json:
            self.log(
                "ERROR",
                failure.phase,
                failure.message,
                code=failure.code,
                exit_code=failure.exit_code,
                remediation=failure.remediation,
            )
            return
        self.log("ERROR", failure.phase, failure.message)
        if failure.remediation:
            # A HINT line has no phase: `HINT <remediation>`.
            text = self._redactor.redact_text(f"HINT {failure.remediation}")
            if self._kept is not None:
                self._kept.append(text)
            self._stream.write(text + "\n")


# ----------------------------------------------------------------------------------------------------
def build_parser(*, stdout: _TextSink, stderr: _TextSink) -> argparse.ArgumentParser:
    """Build the parser: `doctor`, `run <scenario>` with its options, `--help`, and `--version`."""
    parser = _Parser(
        prog="cloud-boot",
        description="Boot an Ubuntu cloud image with QEMU/KVM and verify cloud-init behavior.",
        stdout=stdout,
        stderr=stderr,
    )
    parser.add_argument("--version", action="version", version=f"cloud-boot {__version__}")
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    doctor = commands.add_parser(
        "doctor",
        help="check that this host can run scenarios",
        description=(
            "Check every host capability a run needs and print each result on stdout. "
            "Exits 0 when all pass and 3 otherwise; nothing on the host is changed."
        ),
        stdout=stdout,
        stderr=stderr,
    )
    doctor.add_argument(
        "--format",
        choices=("text", "json"),
        default="text",
        help="text lines, or one JSON document (default: text)",
    )
    run = commands.add_parser(
        "run",
        help="run one scenario and write a report",
        description="Run one scenario. The run directory path is printed on stdout.",
        stdout=stdout,
        stderr=stderr,
    )
    run.add_argument("scenario", help="path to the scenario YAML file")
    run.add_argument(
        "--cache-dir", type=Path, help="image cache directory; overrides every configuration file"
    )
    run.add_argument(
        "--artifact-dir",
        type=Path,
        help="where run directories are written; overrides every configuration file",
    )
    run.add_argument(
        "--skip-unavailable-host",
        action="store_true",
        help=(
            f"exit {int(ExitCode.SKIPPED)} (skipped) instead of {int(ExitCode.HOST_UNAVAILABLE)} "
            "when the only missing host capability is KVM, for CI runners without it"
        ),
    )
    verbosity = run.add_mutually_exclusive_group()
    verbosity.add_argument("--quiet", action="store_true", help="show only warnings and errors")
    verbosity.add_argument("--verbose", action="store_true", help="add elapsed times")
    verbosity.add_argument(
        "--debug",
        action="store_true",
        help=f"add debug records and write them all to {_TOOL_LOG} in the run directory",
    )
    run.add_argument(
        "--retain-sensitive-artifacts",
        action="store_true",
        help="keep seed media, overlays, and raw binaries in the run directory; refused in CI",
    )
    run.add_argument(
        "--cleanup",
        action="store_true",
        help="with --retain-sensitive-artifacts, keep them only if the run does not pass",
    )
    run.add_argument(
        "--collect-log-archive",
        action="store_true",
        help="also fetch the guest's cloud-init collect-logs archive; it cannot be redacted, so "
        "it is kept only with --retain-sensitive-artifacts",
    )
    run.add_argument(
        "--log-format",
        choices=("text", "json"),
        default="text",
        help="stderr format: text lines, or one JSON object per line (default: text)",
    )
    return parser


# ----------------------------------------------------------------------------------------------------
def _production_runner(progress: Progress, environ: Mapping[str, str], context: RunContext) -> Runner:
    """Build the real coordinator from the run's resolved configuration.

    The context's redactor and cancellation token are the run's only ones: the coordinator
    shares them with every process sink, artifact writer, and wait. Without a resolved
    configuration, the built-in defaults apply.
    """
    config = context.config or resolve_config(environ=environ, search_from=Path.cwd())
    dependencies = production_dependencies(
        cache_dir=config.cache_dir,
        artifact_dir=config.artifact_dir,
        redactor=context.redactor,
        cancellation=context.cancellation,
        qemu_binary=config.qemu_binary,
        image_base_url=config.image_base_url,
        trusted_keyring=config.trusted_keyring,
    )
    return RunCoordinator(
        dependencies,
        progress=progress,
        retention=context.retention,
        cancellation=context.cancellation,
        ssh_seconds=config.ssh_seconds,
        configuration=config.report_values(),
        log_archive=context.log_archive,
    )


# ----------------------------------------------------------------------------------------------------
def main(
    argv: Sequence[str] | None = None,
    *,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
    environ: Mapping[str, str] | None = None,
    runner_factory: RunnerFactory = _production_runner,
    monotonic: Callable[[], float] = time.monotonic,
    host_checks: HostChecks | None = None,
) -> int:
    """Parse arguments, run the command, and return the process exit code.

    The run's redactor is built first, from the `CLOUD_BOOT_SECRET_*` variables, so that even
    usage errors are redacted. A rejected secret does not stop `--help` or `--version`, but it
    stops `run` with the validation exit code before the scenario is read, as does
    `--retain-sensitive-artifacts` in CI.
    """
    environment = environ if environ is not None else os.environ
    redactor = Redactor()
    rejected = redactor.register_environment(environment)
    out = _RedactingStream(stdout if stdout is not None else sys.stdout, redactor)
    err = _RedactingStream(stderr if stderr is not None else sys.stderr, redactor)
    try:
        args = build_parser(stdout=out, stderr=err).parse_args(argv)
    except _ParserExit as e:
        return e.status
    if args.command == "doctor":
        try:
            checks = (host_checks or _production_host_checks)(environment)
        except ConfigError as e:
            _Console(err, redactor).failure(e)
            return int(ExitCode.VALIDATION)
        return _doctor(args.format, out, checks)

    console = _Console(
        err,
        redactor,
        threshold="WARNING" if args.quiet else "DEBUG" if args.debug else "INFO",
        log_format=args.log_format,
        show_elapsed=args.verbose or args.debug,
        keep_lines=args.debug,
        monotonic=monotonic,
    )
    if rejected:
        for error in rejected:
            console.failure(error)
        return int(ExitCode.VALIDATION)
    retention = RetentionPolicy(
        retain_sensitive=args.retain_sensitive_artifacts, cleanup_on_success=args.cleanup
    )
    if retention.retain_sensitive:
        if _is_ci(environment):
            # Kept seed media and overlays could hold secrets, and CI uploads run directories.
            console.log(
                "ERROR",
                ErrorPhase.VALIDATION,
                "--retain-sensitive-artifacts is not allowed in CI (the CI variable is set)",
            )
            return int(ExitCode.VALIDATION)
        when = " if the run does not pass" if retention.cleanup_on_success else ""
        console.log(
            "WARNING",
            "retention",
            f"keeping seed media, overlays, and raw binaries in the run directory{when}; "
            "they may contain secrets",
        )
    secret_names = sorted(name for name in environment if name.startswith(SECRET_ENV_PREFIX))
    console.debug(
        "cli",
        f"cloud-boot {__version__}, arguments: {list(argv if argv is not None else sys.argv[1:])}",
    )
    console.debug("cli", f"redacting secrets from: {', '.join(secret_names) or 'none'}")
    try:
        context = RunContext(redactor, retention, log_archive=args.collect_log_archive)
        overrides = CliOverrides(
            cache_dir=args.cache_dir.absolute() if args.cache_dir else None,
            artifact_dir=args.artifact_dir.absolute() if args.artifact_dir else None,
        )
        return _run(
            args.scenario,
            out,
            console,
            environment,
            context,
            runner_factory,
            skip_unavailable_host=args.skip_unavailable_host,
            overrides=overrides,
        )
    except KeyboardInterrupt:
        # Interrupted outside a run, such as while loading the scenario or checking the host.
        console.log("ERROR", ErrorPhase.INTERRUPT, "interrupted")
        return int(ExitCode.SIGINT)
    except Exception as e:
        console.log("ERROR", ErrorPhase.INTERNAL, f"unexpected {type(e).__name__}: {e}")
        return int(ExitCode.INTERNAL)


# ----------------------------------------------------------------------------------------------------
def _is_ci(environ: Mapping[str, str]) -> bool:
    """Whether the `CI` variable says this is a CI job, as most CI systems set it to `true`."""
    return environ.get("CI", "").strip().lower() not in _NOT_CI


# ----------------------------------------------------------------------------------------------------
def _run(
    scenario: str,
    out: _TextSink,
    console: _Console,
    environ: Mapping[str, str],
    context: RunContext,
    runner_factory: RunnerFactory,
    skip_unavailable_host: bool = False,
    overrides: CliOverrides | None = None,
) -> int:
    """Load and run one scenario, write its summary to stderr, and return its exit code.

    The configuration is resolved right after the scenario loads, from the scenario's own
    directory, so a bad configuration file stops the run before anything is created.
    Termination signals are recorded, not raised, from just before the runner is built until
    it returns, so the run always reaches its cleanup and final report.
    """
    try:
        loaded = load_scenario(scenario, environ, redactor=context.redactor)
    except ScenarioValidationError as e:
        console.log("ERROR", ErrorPhase.VALIDATION, str(e))
        return int(ExitCode.VALIDATION)
    if len(loaded.boots) > 1:
        # The runner executes one boot; running only the first would look like a full pass.
        console.log(
            "ERROR",
            ErrorPhase.VALIDATION,
            f"{loaded.source_path} lists {len(loaded.boots)} boots; "
            "running more than one boot is not supported yet",
        )
        return int(ExitCode.VALIDATION)
    console.debug("scenario", f"loaded {loaded.source_path} (sha256 {loaded.source_sha256})")
    try:
        config = resolve_config(
            environ=environ,
            search_from=loaded.source_path.parent,
            scenario=loaded.scenario,
            cli=overrides,
        )
    except ConfigError as e:
        console.failure(e)
        return int(ExitCode.VALIDATION)
    for name, entry in config.report_values().items():
        console.debug("config", f"{name} = {entry['value']} ({entry['source']})")
    loaded = apply_to_scenario(loaded, config)
    context = dataclasses.replace(context, config=config)

    with _signals_recorded_in(context.cancellation):
        result = runner_factory(console.info, environ, context).run(loaded)
    for assertion in result.assertions:
        if assertion.status != "passed":
            console.log(
                "ERROR" if assertion.required else "WARNING",
                f"{assertion.id} ({assertion.status})",
                assertion.reason,
                label="FAIL" if assertion.required else "WARN",
                assertion=assertion.id,
                status=assertion.status,
                required=assertion.required,
            )
    if result.failure is not None:
        skipped = _skipped(result.failure, console, skip_unavailable_host)
        if skipped is not None:
            return skipped
        console.failure(result.failure)
    if result.run_dir is not None:
        if console.kept_lines:
            _write_tool_log(Path(result.run_dir), console)
        out.write(f"{result.run_dir}\n")
    return result.exit_code


# ----------------------------------------------------------------------------------------------------
@contextlib.contextmanager
def _signals_recorded_in(token: CancellationToken) -> Iterator[None]:
    """Record SIGINT, SIGTERM, and SIGHUP in `token` while the run executes, then restore.

    The handler only appends the signal to the token; the run notices it at its next wait or
    step, cleans up, and ends with exit code 128 plus the first signal's number. A SIGHUP the
    parent process set to be ignored, as `nohup` does, stays ignored. Handlers can only be
    installed from the main thread; anywhere else, nothing changes.
    """
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    def record(signum: int, _frame: FrameType | None) -> None:
        token.request(signum)  # State only: no I/O, no locks, no subprocesses.

    previous: dict[signal.Signals, object] = {}
    try:
        for stop_signal in _STOP_SIGNALS:
            current = signal.getsignal(stop_signal)
            if stop_signal == signal.SIGHUP and current == signal.SIG_IGN:
                continue
            previous[stop_signal] = current
            signal.signal(stop_signal, record)
        yield
    finally:
        for stop_signal, handler in previous.items():
            # `None` means a handler installed outside Python; the default is the closest match.
            signal.signal(stop_signal, signal.SIG_DFL if handler is None else handler)  # type: ignore[arg-type]


# ----------------------------------------------------------------------------------------------------
def _skipped(failure: CloudBootError, console: _Console, skip_unavailable_host: bool) -> int | None:
    """Report a preflight failure as skipped when policy allows; return the exit code, or `None`.

    Only a host whose every failed check is about KVM may be skipped, and only with
    `--skip-unavailable-host`; a skip is reported as `SKIP`, never as a pass.
    """
    if not skip_unavailable_host or failure.code != "host-unavailable":
        return None
    if failure.context.get("skippable") is not True:
        console.log(
            "INFO",
            ErrorPhase.HOST,
            "not skipped: --skip-unavailable-host covers only missing KVM, and other host "
            "capabilities are missing",
        )
        return None
    console.log(
        "WARNING",
        ErrorPhase.HOST,
        f"run skipped, KVM is unavailable: {failure.message}",
        label="SKIP",
        skipped=True,
        failed_checks=failure.context.get("failed_checks"),
        exit_code=int(ExitCode.SKIPPED),
    )
    return int(ExitCode.SKIPPED)


# ----------------------------------------------------------------------------------------------------
def _production_host_checks(environ: Mapping[str, str]) -> Sequence[CheckResult]:
    """Check this host against the directories, QEMU, and keyring the configuration names.

    There is no scenario, so the project file is searched for from the working directory.

    Raises:
        ConfigError: A configuration file is invalid.
    """
    config = resolve_config(environ=environ, search_from=Path.cwd())
    return check_host(
        cache_dir=config.cache_dir,
        artifact_dir=config.artifact_dir,
        trusted_keyring=config.trusted_keyring,
        qemu_binary=config.qemu_binary,
    )


# ----------------------------------------------------------------------------------------------------
def _doctor(output_format: str, out: _TextSink, checks: Sequence[CheckResult]) -> int:
    """Print every check on stdout; return 0 if none failed, else the host-unavailable code.

    Checks that could not run because another failed are shown as `----`, never as passed.
    """
    failed = [check for check in checks if check.status == CheckStatus.FAILED]
    code = int(ExitCode.HOST_UNAVAILABLE) if failed else int(ExitCode.SUCCESS)
    if output_format == "json":
        document = {
            "ok": not failed,
            "exit_code": code,
            "skippable": bool(failed) and all(check.kvm for check in failed),
            "checks": [check.as_dict() for check in checks],
        }
        out.write(json.dumps(document, indent=2) + "\n")
        return code
    width = max((len(check.name) for check in checks), default=0)
    for check in checks:
        out.write(f"{_STATUS_LABELS[check.status]}  {check.name:<{width}}  {check.detail}\n")
        if check.status == CheckStatus.FAILED and check.remediation:
            out.write(f"      {'':<{width}}  hint: {check.remediation}\n")
    summary = f"{len(failed)} of {len(checks)} checks failed" if failed else "all checks passed"
    out.write(f"{summary}\n")
    return code


# ----------------------------------------------------------------------------------------------------
def _write_tool_log(run_dir: Path, console: _Console) -> None:
    """Write the kept, already redacted records to `tool.log`, warning instead of failing.

    The file is created exclusively, never through a symlink, and readable only by the user.
    """
    path = run_dir / _TOOL_LOG
    content = "".join(f"{line}\n" for line in console.kept_lines).encode("utf-8")
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "wb") as file:
            file.write(content)
    except OSError as e:
        console.log("WARNING", "tool-log", f"could not write {path}: {e.strerror or e}")
