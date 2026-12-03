"""Unit tests for redaction at the process and artifact persistence boundaries.

Process tests run real `sh` children that print a secret in timed fragments, so the reader
thread sees genuinely split reads. Artifact tests check file contents on disk, including while a
stream is still open.
"""

from __future__ import annotations

import base64
import json
import os
import stat
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import pytest

from cloud_boot.artifacts import EVENTS_FILENAME, ArtifactError, RunWorkspace
from cloud_boot.cli import RunContext, _production_runner
from cloud_boot.coordinator import RunCoordinator, _BootState, _RunState, production_dependencies
from cloud_boot.models import BootPlan
from cloud_boot.process import CommandRunner, CommandSpec, StreamSinks
from cloud_boot.redact import REDACTED, Redactor
from cloud_boot.scenario import LoadedScenario
from cloud_boot.ssh import GuestResult

SECRET = "s3cr3t-T0ken/with+chars"
B64 = base64.b64encode(SECRET.encode()).decode()


@pytest.fixture
def redactor() -> Redactor:
    redactor = Redactor()
    redactor.register(SECRET)
    return redactor


@pytest.fixture
def workspace(tmp_path: Path, redactor: Redactor) -> RunWorkspace:
    return RunWorkspace.create(tmp_path / "artifacts", redactor=redactor)


def assert_leak_free(data: bytes | str) -> None:
    text = data.decode() if isinstance(data, bytes) else data
    assert SECRET not in text
    assert B64 not in text
    assert json.dumps(SECRET)[1:-1] not in text


def fragmented(*pieces: str, newline_at_end: bool = True) -> CommandSpec:
    """A shell child that prints `pieces` with pauses between them, so reads arrive split."""
    script = "; sleep 0.05; ".join(f"printf '%s' '{piece}'" for piece in pieces)
    if newline_at_end:
        script += "; printf '\\n'"
    return CommandSpec(argv=("sh", "-c", script))


# ----------------------------------------------------------------------------------------------------
# Process sinks


def test_live_sinks_receive_only_redacted_lines_across_split_reads(redactor: Redactor) -> None:
    received: list[bytes] = []
    spec = fragmented("token=", SECRET[:6], SECRET[6:15], SECRET[15:], " done")

    result = CommandRunner(redactor=redactor).run(
        spec, timeout=10, sinks=StreamSinks(stdout=received.append)
    )

    assert b"".join(received) == f"token={REDACTED} done\n".encode()
    assert len(received) == 1  # The partial line was held, not forwarded piece by piece.
    # The in-memory capture stays raw: callers parse it, and it is never persisted as is.
    assert result.stdout == f"token={SECRET} done\n".encode()


def test_eof_fragment_without_newline_is_redacted(redactor: Redactor) -> None:
    received: list[bytes] = []
    spec = fragmented("last ", SECRET[:9], SECRET[9:], newline_at_end=False)

    CommandRunner(redactor=redactor).run(spec, timeout=10, sinks=StreamSinks(stdout=received.append))

    assert b"".join(received) == f"last {REDACTED}".encode()


def test_stderr_is_redacted_independently(redactor: Redactor) -> None:
    out: list[bytes] = []
    err: list[bytes] = []
    spec = CommandSpec(argv=("sh", "-c", f"echo out {B64}; echo err {SECRET} >&2"))

    CommandRunner(redactor=redactor).run(spec, timeout=10, sinks=StreamSinks(out.append, err.append))

    assert b"".join(out) == f"out {REDACTED}\n".encode()
    assert b"".join(err) == f"err {REDACTED}\n".encode()


def test_without_a_redactor_sinks_see_bytes_unchanged() -> None:
    received: list[bytes] = []

    CommandRunner().run(fragmented(SECRET), timeout=10, sinks=StreamSinks(stdout=received.append))

    assert b"".join(received) == f"{SECRET}\n".encode()


def test_failing_sink_is_recorded_and_the_child_still_drains(redactor: Redactor) -> None:
    def broken(_data: bytes) -> None:
        raise OSError("disk full")

    spec = CommandSpec(argv=("sh", "-c", f"for i in 1 2 3; do echo {SECRET}; done"))

    result = CommandRunner(redactor=redactor).run(spec, timeout=10, sinks=StreamSinks(stdout=broken))

    assert result.returncode == 0
    assert [failure.stream for failure in result.sink_failures] == ["stdout"]
    assert result.stdout.count(SECRET.encode()) == 3


def test_console_path_from_process_to_artifact_is_leak_free(
    redactor: Redactor, workspace: RunWorkspace
) -> None:
    # The production console path: a runner sink that is an artifact stream.
    console = workspace.open_new("boots/001-boot/console.log")
    spec = fragmented(
        "cloud-init: key ", SECRET[:4], SECRET[4:], "\nfinal ", B64[:7], B64[7:], newline_at_end=False
    )

    CommandRunner(redactor=redactor).run(spec, timeout=10, sinks=StreamSinks(stdout=console))
    console.close()

    content = (workspace.path / "boots/001-boot/console.log").read_text()
    assert content == f"cloud-init: key {REDACTED}\nfinal {REDACTED}"


# ----------------------------------------------------------------------------------------------------
# Artifact writers


def test_open_stream_never_persists_a_partial_secret(workspace: RunWorkspace) -> None:
    path = workspace.path / "console.log"
    stream = workspace.open_new("console.log")

    stream.write(f"boot ok\nkey {SECRET[:8]}".encode())
    stream.flush()
    assert path.read_bytes() == b"boot ok\n"  # The half-written secret is still held.
    stream.write(f"{SECRET[8:]}\ntail {SECRET}".encode())
    stream.close()
    stream.close()  # Closing twice is harmless.

    assert path.read_text() == f"boot ok\nkey {REDACTED}\ntail {REDACTED}"
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_open_stream_works_as_a_context_manager(workspace: RunWorkspace) -> None:
    with workspace.open_new("log.txt") as stream:
        stream.write(SECRET.encode())
    assert stream.closed
    assert (workspace.path / "log.txt").read_text() == REDACTED


def test_whole_file_writers_redact(workspace: RunWorkspace) -> None:
    workspace.write_bytes("qemu.stderr.log", f"qemu: -fw_cfg {SECRET}\n".encode())
    report = json.dumps({"failure": {"context": {"argv": ["ssh", f"-oToken={SECRET}"]}}})
    workspace.write_text_atomic("report.json", report)

    stderr_log = (workspace.path / "qemu.stderr.log").read_text()
    stored = json.loads((workspace.path / "report.json").read_text())  # Still valid JSON.
    assert stderr_log == f"qemu: -fw_cfg {REDACTED}\n"
    assert stored["failure"]["context"]["argv"] == ["ssh", f"-oToken={REDACTED}"]


def test_json_writer_redacts_nested_values_and_keys(workspace: RunWorkspace) -> None:
    value = {"env": {SECRET: [1, {"deep": f"Bearer {SECRET}"}]}, "ok": True}

    workspace.write_json_atomic("resolved-config.redacted.json", value)

    stored = json.loads((workspace.path / "resolved-config.redacted.json").read_text())
    assert stored == {"env": {REDACTED: [1, {"deep": f"Bearer {REDACTED}"}]}, "ok": True}


def test_events_are_appended_as_redacted_private_ndjson(workspace: RunWorkspace) -> None:
    workspace.append_event({"event": "boot", "argv": ["qemu", SECRET]})
    workspace.append_event({"event": "failure", "context": {"stderr": B64}})

    path = workspace.path / EVENTS_FILENAME
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert records == [
        {"argv": ["qemu", REDACTED], "event": "boot"},
        {"context": {"stderr": REDACTED}, "event": "failure"},
    ]
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert_leak_free(path.read_text())


def test_event_log_refuses_a_planted_symlink(workspace: RunWorkspace, tmp_path: Path) -> None:
    target = tmp_path / "elsewhere"
    os.symlink(target, workspace.path / EVENTS_FILENAME)

    with pytest.raises((ArtifactError, ValueError)):
        workspace.append_event({"event": "boot"})
    assert not target.exists()


def test_binary_artifacts_bypass_scanning_and_are_classified_sensitive(
    workspace: RunWorkspace,
) -> None:
    # Bytes that are not valid UTF-8 and contain the secret: they must be stored untouched.
    blob = b"\xff\xfe\x00" + SECRET.encode() + b"\x80"
    workspace.write_binary("evidence/disk.img", blob)
    with workspace.open_binary("evidence/archive.tar") as stream:
        stream.write(blob)
    workspace.write_bytes("text.log", b"plain")

    assert (workspace.path / "evidence/disk.img").read_bytes() == blob
    assert (workspace.path / "evidence/archive.tar").read_bytes() == blob
    assert workspace.sensitive_artifacts == ("evidence/archive.tar", "evidence/disk.img")


def test_import_text_redacts_a_staged_file_and_removes_it(workspace: RunWorkspace) -> None:
    staged = workspace.transient_dir / "collected-cloud-init-output.log"
    # Larger than one copy chunk, and ending without a newline.
    staged.write_text(f"runcmd: export TOKEN={SECRET}\n" * 20_000 + f"end {SECRET}")

    path = workspace.import_text("boots/001-boot/cloud-init-output.log", staged)

    content = path.read_text()
    assert content.count(REDACTED) == 20_001
    assert content.endswith(f"end {REDACTED}")
    assert_leak_free(content)
    assert not staged.exists()


def test_import_text_only_accepts_regular_files_in_transient(
    workspace: RunWorkspace, tmp_path: Path
) -> None:
    outside = tmp_path / "outside.log"
    outside.write_text("x")
    link = workspace.transient_dir / "link.log"
    os.symlink(outside, link)

    with pytest.raises(ValueError, match="transient"):
        workspace.import_text("a.log", outside)
    with pytest.raises(ValueError, match="transient"):
        workspace.import_text("b.log", link)
    with pytest.raises(ArtifactError):
        workspace.import_text("c.log", workspace.transient_dir / "missing.log")
    assert outside.exists()


def test_without_a_redactor_writers_store_text_unchanged(tmp_path: Path) -> None:
    workspace = RunWorkspace.create(tmp_path)
    workspace.write_bytes("a.log", SECRET.encode())

    assert (workspace.path / "a.log").read_text() == SECRET


# ----------------------------------------------------------------------------------------------------
# One redactor, end to end


def test_production_wiring_shares_the_cli_redactor(tmp_path: Path, redactor: Redactor) -> None:
    deps = production_dependencies(
        cache_dir=tmp_path / "cache", artifact_dir=tmp_path / "artifacts", redactor=redactor
    )
    workspace = deps.create_workspace()
    image_store: Any = deps.image_store
    runner = image_store._command_runner  # The runner every adapter shares.

    assert workspace._redactor is redactor
    assert runner._redactor is redactor


def test_cli_production_runner_forwards_its_redactor(tmp_path: Path, redactor: Redactor) -> None:
    environ = {"XDG_CACHE_HOME": str(tmp_path / "c"), "XDG_STATE_HOME": str(tmp_path / "s")}

    coordinator: Any = _production_runner(
        lambda _phase, _message: None, environ, RunContext(redactor)
    )

    assert coordinator._deps.create_workspace()._redactor is redactor


class LeakyGuest:
    """A guest whose logs contain the secret, copied the way `scp` does: straight to a path."""

    def __init__(self) -> None:
        self.targets: list[Path] = []

    def copy_from(self, remote: str, local: str | Path, *, timeout: float = 60.0) -> GuestResult:
        target = Path(local)
        self.targets.append(target)
        target.write_text(f"{remote}: runcmd export TOKEN={SECRET}\n")
        return GuestResult(exit_status=0, stdout=b"", stderr=b"", duration_seconds=0.1)

    def execute(self, script: str, args: Any = (), *, timeout: float = 60.0) -> GuestResult:
        # Other diagnostics are covered in test_diagnostics.py; here the guest has no tools.
        return GuestResult(exit_status=3, stdout=b"", stderr=b"", duration_seconds=0.1)


def test_collected_guest_logs_are_staged_then_imported_redacted(
    tmp_path: Path, redactor: Redactor, workspace: RunWorkspace
) -> None:
    deps = production_dependencies(
        cache_dir=tmp_path / "cache", artifact_dir=tmp_path / "artifacts", redactor=redactor
    )
    coordinator: Any = RunCoordinator(deps)
    guest = LeakyGuest()
    # _collect only touches the workspace and warnings; the scenario is never read.
    state = _RunState(cast(LoadedScenario, None), workspace, datetime.now(UTC), 0.0)
    plan = BootPlan.model_validate(
        {"name": "boot", "seed": {"instance_id": "i-1", "user_data": {"inline": "#cloud-config"}}}
    )

    coordinator._collect(guest, state, _BootState(plan, 1))

    assert state.warnings == []
    # scp only ever wrote inside transient/, never into the evidence directory.
    assert all(target.parent == workspace.transient_dir for target in guest.targets)
    for name in ("cloud-init.log", "cloud-init-output.log"):
        content = (workspace.path / "boots/001-boot" / name).read_text()
        assert f"TOKEN={REDACTED}" in content
        assert_leak_free(content)
    assert list(workspace.transient_dir.iterdir()) == []  # Staged copies were removed.
