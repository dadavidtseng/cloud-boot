"""Unit tests for secret redaction and the CLI's logging destinations.

Every destination test plants the same secret in progress messages, assertion reasons, failure
messages, remediation text, and arguments, then checks that no form of it reaches stdout,
stderr, or `tool.log`.
"""

from __future__ import annotations

import base64
import io
import json
import os
import random
import re
import stat
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from urllib.parse import quote, quote_plus

import pytest

from cloud_boot.assertions import AssertionResult
from cloud_boot.cli import main
from cloud_boot.coordinator import RunResult
from cloud_boot.errors import CloudBootError, ErrorPhase, ExitCode
from cloud_boot.redact import (
    MIN_SECRET_LENGTH,
    REDACTED,
    RedactingLineSink,
    Redactor,
    SecretRejectedError,
)
from cloud_boot.scenario import LoadedScenario

SECRET = "s3cr3t-T0ken/with+chars"
SECRET_ENV = {"HOME": "/nonexistent", "CLOUD_BOOT_SECRET_API_TOKEN": SECRET}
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
"""


def all_forms(secret: str) -> list[str]:
    raw = secret.encode()
    encoded = [base64.b64encode(raw).decode(), base64.urlsafe_b64encode(raw).decode()]
    return [
        secret,
        json.dumps(secret)[1:-1],
        quote(secret, safe=""),
        quote_plus(secret, safe=""),
        *encoded,
        *(form.rstrip("=") for form in encoded),
    ]


def assert_leak_free(*texts: str) -> None:
    for text in texts:
        for form in all_forms(SECRET):
            assert form not in text, f"{form!r} leaked"


def redactor_with(secret: str = SECRET) -> Redactor:
    redactor = Redactor()
    redactor.register(secret)
    return redactor


# ----------------------------------------------------------------------------------------------------
# Redactor


def test_registration_rejects_short_and_multiline_secrets_without_echoing_them() -> None:
    redactor = Redactor()

    with pytest.raises(SecretRejectedError, match="shorter than 8") as short:
        redactor.register("x" * (MIN_SECRET_LENGTH - 1), source="CLOUD_BOOT_SECRET_PIN")
    with pytest.raises(SecretRejectedError, match="line break"):
        redactor.register("first-line\nsecond-line")

    assert short.value.exit_code == ExitCode.VALIDATION
    assert short.value.phase == ErrorPhase.VALIDATION
    assert "xxxxxxx" not in str(short.value)
    redactor.register("x" * MIN_SECRET_LENGTH)  # The boundary itself is accepted.


@pytest.mark.parametrize("form", all_forms(SECRET))
def test_plain_and_encoded_forms_are_redacted(form: str) -> None:
    redactor = redactor_with()

    assert redactor.redact_text(f"before {form} after") == f"before {REDACTED} after"
    assert redactor.redact_bytes(f"<{form}>".encode()) == f"<{REDACTED}>".encode()


def test_padded_base64_is_redacted_whole() -> None:
    padded = base64.b64encode(SECRET.encode()).decode()
    assert padded.endswith("=")

    assert redactor_with().redact_text(padded) == REDACTED


def test_non_ascii_secret_is_redacted_in_json_escaped_form() -> None:
    secret = "pässwörd-ünïcode"
    redactor = redactor_with(secret)

    assert redactor.redact_text(json.dumps({"token": secret})) == json.dumps({"token": REDACTED})
    assert redactor.redact_bytes(secret.encode()) == REDACTED.encode()


def test_nothing_registered_leaves_text_unchanged() -> None:
    assert Redactor().redact_text("plain text") == "plain text"


def test_nested_objects_are_redacted_recursively_including_keys() -> None:
    redactor = redactor_with()
    value = {
        "command": ["curl", "-H", f"Authorization: Bearer {SECRET}"],
        SECRET: ({"deep": SECRET.encode()}, 3, True, None),
    }

    assert redactor.redact_object(value) == {
        "command": ["curl", "-H", f"Authorization: Bearer {REDACTED}"],
        REDACTED: [{"deep": REDACTED.encode()}, 3, True, None],
    }


def test_environment_registration_keeps_valid_secrets_and_reports_rejected_names() -> None:
    redactor = Redactor()
    rejected = redactor.register_environment(
        {
            "CLOUD_BOOT_SECRET_GOOD": SECRET,
            "CLOUD_BOOT_SECRET_SHORT": "1234",
            "CLOUD_BOOT_SECRET_EMPTY": "",
            "UNRELATED": "not-a-secret-value",
        }
    )

    assert [e.context["source"] for e in rejected] == ["CLOUD_BOOT_SECRET_SHORT"]
    assert redactor.redact_text(SECRET) == REDACTED
    assert redactor.redact_text("not-a-secret-value") == "not-a-secret-value"


# ----------------------------------------------------------------------------------------------------
# Line-buffered sink


def collect(redactor: Redactor, chunks: list[bytes], **kwargs: Any) -> tuple[bytes, list[bytes]]:
    written: list[bytes] = []
    sink = redactor.line_sink(written.append, **kwargs)
    for chunk in chunks:
        sink.write(chunk)
    sink.close()
    return b"".join(written), written


def test_secret_split_across_every_possible_boundary_is_redacted() -> None:
    redactor = redactor_with()
    text = f"line one\nexport TOKEN={SECRET} done\nlast {SECRET}".encode()

    for cut in range(1, len(text)):
        output, _ = collect(redactor, [text[:cut], text[cut:]])
        assert output == redactor.redact_bytes(text), cut


def test_random_fragmentation_matches_whole_text_redaction() -> None:
    redactor = redactor_with()
    text = "\n".join(f"{i}: {form} tail" for i, form in enumerate(all_forms(SECRET))).encode()
    rng = random.Random(13)

    for _ in range(200):
        cuts = sorted(rng.sample(range(1, len(text)), rng.randint(1, 12)))
        chunks = [text[a:b] for a, b in zip([0, *cuts], [*cuts, len(text)], strict=True)]
        output, _ = collect(redactor, chunks)
        assert output == redactor.redact_bytes(text)


def test_incomplete_line_is_held_until_newline_or_eof() -> None:
    redactor = redactor_with()
    written: list[bytes] = []
    sink = redactor.line_sink(written.append)

    sink.write(SECRET[:5].encode())
    assert written == []
    sink.write(SECRET[5:].encode() + b"\nnext ")
    assert written == [REDACTED.encode() + b"\n"]
    sink.write(SECRET.encode())
    sink.close()  # The EOF fragment has no newline but is still redacted.
    assert written[-1] == f"next {REDACTED}".encode()
    with pytest.raises(ValueError, match="closed"):
        sink.write(b"late")


def test_long_line_is_flushed_early_without_splitting_a_secret() -> None:
    redactor = redactor_with()
    filler = b"x" * 37
    text = (filler + SECRET.encode()) * 50  # No newline anywhere.

    for size in (1, 7, 64, 500):
        chunks = [text[i : i + size] for i in range(0, len(text), size)]
        output, written = collect(redactor, chunks, max_line_bytes=100)
        assert output == redactor.redact_bytes(text), size
        assert len(written) > 1  # Memory stayed bounded: output started before EOF.


def test_safe_cut_moves_out_of_a_match() -> None:
    redactor = redactor_with()
    data = f"ab{SECRET}cd".encode()

    assert redactor.safe_cut(data, 5) == 2 + len(SECRET)
    assert redactor.safe_cut(data, 1) == 1
    assert redactor.safe_cut(data, 999) == len(data)


def test_sink_rejects_a_non_positive_line_limit() -> None:
    with pytest.raises(ValueError, match="positive"):
        RedactingLineSink(Redactor(), lambda _data: None, max_line_bytes=0)


# ----------------------------------------------------------------------------------------------------
# CLI destinations


class LeakyRunner:
    """A runner that puts the secret into every field the CLI prints."""

    def __init__(self, progress: Any, environ: Mapping[str, str], redactor: Redactor) -> None:
        self.progress = progress
        self.redactor = redactor
        self.run_dir: Path | None = None

    def run(self, loaded: LoadedScenario) -> RunResult:
        self.progress("boot", f"starting QEMU with -fw_cfg token={SECRET}")
        self.progress("ssh", f"key {base64.b64encode(SECRET.encode()).decode()}")
        failed = AssertionResult(
            id="marker-created",
            type="file",
            boot="boot",
            required=True,
            status="failed",
            expected={},
            observed={},
            reason=f"marker contains {SECRET}",
            duration_seconds=0.1,
            command=None,
        )
        failure = CloudBootError(
            f"guest printed {quote(SECRET, safe='')}",
            code="leaky",
            phase=ErrorPhase.SSH,
            remediation=f"rotate {SECRET}",
            exit_code=ExitCode.SSH,
        )
        assert self.run_dir is not None
        return RunResult(6, "error", self.run_dir, None, failure, (failed,))


def run_cli(
    tmp_path: Path, *flags: str, environ: Mapping[str, str] = SECRET_ENV
) -> tuple[int, str, str, LeakyRunner]:
    scenario = tmp_path / "basic-boot.yaml"
    scenario.write_text(SCENARIO)
    run_dir = tmp_path / "run"
    run_dir.mkdir(exist_ok=True)
    runners: list[LeakyRunner] = []

    def factory(
        progress: Any, env: Mapping[str, str], redactor: Redactor, _retention: Any
    ) -> LeakyRunner:
        runner = LeakyRunner(progress, env, redactor)
        runner.run_dir = run_dir
        runners.append(runner)
        return runner

    stdout, stderr = io.StringIO(), io.StringIO()
    ticks = iter(range(1000))
    code = main(
        ["run", str(scenario), *flags],
        stdout=stdout,
        stderr=stderr,
        environ=environ,
        runner_factory=factory,
        monotonic=lambda: float(next(ticks)),
    )
    return code, stdout.getvalue(), stderr.getvalue(), runners[0]


def test_default_text_output_is_redacted_and_keeps_its_line_shapes(tmp_path: Path) -> None:
    code, stdout, stderr, _ = run_cli(tmp_path)

    assert code == 6
    assert stdout == f"{tmp_path / 'run'}\n"  # stdout carries only the run directory.
    assert stderr.splitlines() == [
        f"INFO boot: starting QEMU with -fw_cfg token={REDACTED}",
        f"INFO ssh: key {REDACTED}",
        f"FAIL marker-created (failed): marker contains {REDACTED}",
        f"ERROR ssh: guest printed {REDACTED}",
        f"HINT rotate {REDACTED}",
    ]
    assert not (tmp_path / "run" / "tool.log").exists()


def test_cli_injects_the_one_redactor_it_logs_with(tmp_path: Path) -> None:
    _, _, _, runner = run_cli(tmp_path)

    # The runner received the CLI's redactor, already holding the environment's secret.
    assert runner.redactor.redact_text(SECRET) == REDACTED


def test_quiet_keeps_only_warnings_and_errors(tmp_path: Path) -> None:
    _, stdout, stderr, _ = run_cli(tmp_path, "--quiet")

    assert [line.split()[0] for line in stderr.splitlines()] == ["FAIL", "ERROR", "HINT"]
    assert stdout == f"{tmp_path / 'run'}\n"
    assert_leak_free(stderr)


def test_verbose_adds_elapsed_times(tmp_path: Path) -> None:
    _, _, stderr, _ = run_cli(tmp_path, "--verbose")

    assert all(re.search(r" \(\+\d+\.\ds\)$", line) for line in stderr.splitlines()[:-1])
    assert "DEBUG" not in stderr
    assert_leak_free(stderr)


def test_debug_adds_records_and_writes_a_private_redacted_tool_log(tmp_path: Path) -> None:
    _, stdout, stderr, _ = run_cli(tmp_path, "--debug")
    tool_log = tmp_path / "run" / "tool.log"

    assert "DEBUG cli: redacting secrets from: CLOUD_BOOT_SECRET_API_TOKEN" in stderr
    assert "DEBUG scenario: loaded" in stderr
    content = tool_log.read_text()
    assert content.splitlines()[0].startswith("DEBUG cli: cloud-boot")
    assert "FAIL marker-created" in content
    assert f"HINT rotate {REDACTED}" in content
    assert stat.S_IMODE(tool_log.stat().st_mode) == 0o600
    assert_leak_free(stdout, stderr, content)


def test_tool_log_never_follows_a_planted_symlink(tmp_path: Path) -> None:
    target = tmp_path / "elsewhere.txt"
    (tmp_path / "run").mkdir()
    os.symlink(target, tmp_path / "run" / "tool.log")

    code, _, stderr, _ = run_cli(tmp_path, "--debug")

    assert code == 6
    assert not target.exists()
    assert "WARNING tool-log: could not write" in stderr


def test_json_records_are_one_redacted_object_per_line(tmp_path: Path) -> None:
    _, stdout, stderr, _ = run_cli(tmp_path, "--log-format", "json")

    records = [json.loads(line) for line in stderr.splitlines()]
    assert [(r["level"], r["phase"]) for r in records] == [
        ("info", "boot"),
        ("info", "ssh"),
        ("error", "marker-created (failed)"),
        ("error", "ssh"),
    ]
    assert records[2]["assertion"] == "marker-created"
    assert records[2]["required"] is True
    assert records[3]["code"] == "leaky"
    assert records[3]["remediation"] == f"rotate {REDACTED}"
    assert all(isinstance(r["elapsed_seconds"], float) for r in records)
    assert stdout == f"{tmp_path / 'run'}\n"
    assert_leak_free(stderr)


def test_debug_json_still_redacts(tmp_path: Path) -> None:
    _, _, stderr, _ = run_cli(tmp_path, "--debug", "--log-format", "json")

    assert any(json.loads(line)["level"] == "debug" for line in stderr.splitlines())
    assert_leak_free(stderr, (tmp_path / "run" / "tool.log").read_text())


def test_console_redacts_json_records_itself_without_the_stream_wrapper() -> None:
    # main() also wraps stderr in a redacting stream; this pins the console's own layer.
    from cloud_boot.cli import _Console

    raw = io.StringIO()
    console = _Console(raw, redactor_with(), log_format="json", monotonic=lambda: 0.0)

    console.log("INFO", "boot", f"token {SECRET}", detail={"nested": [SECRET]})

    record = json.loads(raw.getvalue())
    assert record["message"] == f"token {REDACTED}"
    assert record["detail"] == {"nested": [REDACTED]}
    assert_leak_free(raw.getvalue())


def test_verbosity_flags_are_mutually_exclusive(tmp_path: Path) -> None:
    stderr = io.StringIO()
    code = main(["run", "s.yaml", "--quiet", "--debug"], stdout=io.StringIO(), stderr=stderr)

    assert code == ExitCode.VALIDATION
    assert "not allowed with argument" in stderr.getvalue()


def test_rejected_secret_stops_run_but_not_help(tmp_path: Path) -> None:
    environ = {**SECRET_ENV, "CLOUD_BOOT_SECRET_PIN": "1234"}
    stdout, stderr = io.StringIO(), io.StringIO()

    assert main(["--version"], stdout=stdout, stderr=stderr, environ=environ) == 0
    code, run_stdout, run_stderr = _run_without_runner(tmp_path, environ)

    assert code == ExitCode.VALIDATION
    assert run_stdout == ""
    assert run_stderr.splitlines() == [
        "ERROR validation: CLOUD_BOOT_SECRET_PIN is shorter than 8 characters",
        "HINT use a secret of at least 8 characters on a single line",
    ]


def _run_without_runner(tmp_path: Path, environ: Mapping[str, str]) -> tuple[int, str, str]:
    scenario = tmp_path / "basic-boot.yaml"
    scenario.write_text(SCENARIO)
    stdout, stderr = io.StringIO(), io.StringIO()

    def factory(*_args: object) -> Any:
        raise AssertionError("the run must not start")

    code = main(
        ["run", str(scenario)], stdout=stdout, stderr=stderr, environ=environ, runner_factory=factory
    )
    return code, stdout.getvalue(), stderr.getvalue()


def test_secret_in_arguments_is_redacted_from_usage_errors() -> None:
    stderr = io.StringIO()

    code = main(["run", "s.yaml", f"--token={SECRET}"], stderr=stderr, environ=SECRET_ENV)

    assert code == ExitCode.VALIDATION
    assert "unrecognized arguments" in stderr.getvalue()
    assert_leak_free(stderr.getvalue())


def test_unexpected_error_text_is_redacted(tmp_path: Path) -> None:
    scenario = tmp_path / "basic-boot.yaml"
    scenario.write_text(SCENARIO)
    stderr = io.StringIO()

    def broken(*_args: object) -> Any:
        raise RuntimeError(f"connection string postgres://user:{SECRET}@db")

    code = main(["run", str(scenario)], stderr=stderr, environ=SECRET_ENV, runner_factory=broken)

    assert code == ExitCode.INTERNAL
    assert f"postgres://user:{REDACTED}@db" in stderr.getvalue()
