# ----------------------------------------------------------------------------------------------------
# artifacts.py
# ----------------------------------------------------------------------------------------------------

"""Run workspace: a private, contained directory for one run's evidence and transient assets.

Each run gets `<artifact root>/runs/<run ID>/`, mode 0700. Evidence (the report, console logs,
the QEMU command line, collected guest logs) stays; `transient/` holds what only the run needs
(seed media, the overlay, the SSH key pair, known hosts) and is removed when the run ends.
Every path is checked to stay inside the run directory without crossing a symlink.

With the run's `Redactor`, every text write is redacted before its first byte reaches disk:
streams line by line, whole files and JSON documents at once, and structured values
recursively. Binary artifacts are the one exception: `open_binary` and `write_binary` never
scan or decode their bytes, and record the file as sensitive instead, so retention rules can
treat it as possibly secret-bearing.
"""

# ----------------------------------------------------------------------------------------------------
from __future__ import annotations

import contextlib
import json
import os
import secrets
import shutil
import tempfile
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from io import BufferedWriter
from pathlib import Path, PurePosixPath
from types import TracebackType
from typing import Literal

from .errors import CloudBootError, ErrorPhase, ExitCode
from .redact import RedactingLineSink, Redactor

# ----------------------------------------------------------------------------------------------------
__all__ = [
    "EVENTS_FILENAME",
    "RUNS_DIRNAME",
    "TRANSIENT_DIRNAME",
    "ArtifactError",
    "ArtifactStream",
    "Retention",
    "RetentionPolicy",
    "RunWorkspace",
    "boot_directory",
    "new_run_id",
]

# ----------------------------------------------------------------------------------------------------
RUNS_DIRNAME = "runs"
# Seed media, overlays, keys, and known hosts live here and are removed after collection.
TRANSIENT_DIRNAME = "transient"
# Durable state transitions and failure records, one redacted JSON object per line.
EVENTS_FILENAME = "events.ndjson"
_COPY_CHUNK_BYTES = 64 * 1024
_DIRECTORY_MODE = 0o700
_FILE_MODE = 0o600
_RUN_ID_ATTEMPTS = 3

type WallClock = Callable[[], datetime]
type TokenFactory = Callable[[], str]
# durable: redacted evidence that outlives the run. sensitive: seed media, overlays, keys, and
# raw binaries, which may hold secrets and are removed when the run ends unless retained.
type Retention = Literal["durable", "sensitive"]


# ----------------------------------------------------------------------------------------------------
class ArtifactError(CloudBootError):
    """Run evidence could not be created or written."""

    def __init__(self, message: str, *, context: Mapping[str, object] | None = None) -> None:
        super().__init__(
            message,
            code="artifact-write-failed",
            phase=ErrorPhase.ARTIFACT,
            remediation="Check that the artifact directory is writable and has free space.",
            context=context,
            exit_code=ExitCode.REPORT,
        )


# ----------------------------------------------------------------------------------------------------
def new_run_id(now: datetime, token: str) -> str:
    """Return a sortable run ID such as `20261107T190512Z-a1b2c3d4` from a UTC time and token.

    The fixed-width UTC timestamp makes IDs sort by start time; the token separates runs that
    start in the same second.

    Raises:
        ValueError: If `now` has no time zone, so its moment is ambiguous.
    """
    if now.utcoffset() is None:
        raise ValueError("run IDs need a timezone-aware time")
    return f"{now.astimezone(UTC):%Y%m%dT%H%M%SZ}-{token}"


# ----------------------------------------------------------------------------------------------------
def boot_directory(index: int, name: str) -> str:
    """Return the run-relative directory for one boot, such as `boots/001-boot`."""
    return f"boots/{index:03d}-{name}"


# ----------------------------------------------------------------------------------------------------
def _sync_directory(directory: Path) -> None:
    """Persist a rename in `directory`, best effort.

    The file's data is already durable. Some file systems refuse to sync a directory; then a
    crash may only lose the rename, leaving the previous version in place.
    """
    with contextlib.suppress(OSError):
        descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)


# ----------------------------------------------------------------------------------------------------
class ArtifactStream:
    """A new artifact file open for streaming text, such as the serial console log.

    With a redactor, writes pass through a `RedactingLineSink`: complete lines reach the file
    redacted, and an incomplete line waits for its newline or for `close`. Without one, bytes
    pass through unchanged. `flush` therefore never writes a held partial line.

    Args:
        file: The open file, which this stream owns and closes.
        redactor: The run's redactor, or `None` to write bytes unchanged.
    """

    def __init__(self, file: BufferedWriter, redactor: Redactor | None) -> None:
        self._file = file
        self._sink: RedactingLineSink | None = (
            redactor.line_sink(file.write) if redactor is not None else None
        )

    @property
    def closed(self) -> bool:
        """Whether the stream, and so the file, is closed."""
        return self._file.closed

    def write(self, data: bytes) -> int:
        """Write `data`, redacted line by line; return `len(data)`."""
        if self._sink is None:
            return self._file.write(data)
        return self._sink.write(data)

    def flush(self) -> None:
        """Flush complete lines to the file; a held partial line stays held."""
        self._file.flush()

    def close(self) -> None:
        """Write the redacted final fragment, then close the file. Safe to call twice."""
        if self._file.closed:
            return
        try:
            if self._sink is not None:
                self._sink.close()
        finally:
            self._file.close()

    def __enter__(self) -> ArtifactStream:
        return self

    def __exit__(
        self,
        _type: type[BaseException] | None,
        _value: BaseException | None,
        _traceback: TracebackType | None,
    ) -> None:
        self.close()


# ----------------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class RetentionPolicy:
    """What happens to sensitive artifacts when a run ends.

    By default they are removed, even after a failure. `retain_sensitive` keeps them for
    debugging; with `cleanup_on_success` as well, they are kept only if the run does not pass.

    Attributes:
        retain_sensitive: Keep sensitive artifacts (`--retain-sensitive-artifacts`).
        cleanup_on_success: Remove them anyway after a passing run (`--cleanup`).
    """

    retain_sensitive: bool = False
    cleanup_on_success: bool = False

    def keeps_sensitive(self, *, passed: bool) -> bool:
        """Return whether a run that `passed`, or did not, keeps its sensitive artifacts."""
        return self.retain_sensitive and not (self.cleanup_on_success and passed)


# ----------------------------------------------------------------------------------------------------
class RunWorkspace:
    """One run's directory under `<artifact root>/runs/`, with mode 0700 throughout.

    Every path handed out stays inside the run directory and has no symlink components, so a
    planted link cannot redirect a write elsewhere. Files are created 0600 and never overwrite an
    existing file, except through `write_text_atomic`, which replaces it in one step.

    Use `create` for a new run; the constructor only wraps an existing run directory.

    Args:
        path: The run directory.
        redactor: The run's redactor; every text write passes through it. `None` writes text
            unchanged, which only tests and runs without secrets should use.
    """

    def __init__(self, path: Path, *, redactor: Redactor | None = None) -> None:
        self._path = path
        self._redactor = redactor
        self._sensitive: set[str] = set()

    @classmethod
    def create(
        cls,
        artifact_root: str | Path,
        *,
        wall_clock: WallClock = lambda: datetime.now(UTC),
        token_factory: TokenFactory = lambda: secrets.token_hex(4),
        redactor: Redactor | None = None,
    ) -> RunWorkspace:
        """Allocate a new, uniquely named run directory and its `transient/` subdirectory.

        `artifact_root` itself may be a symlink, for example to another disk; everything cloud-boot
        creates below it must be a real directory.

        Args:
            artifact_root: Where `runs/` lives; created if missing.
            wall_clock: Source of the run ID's timestamp.
            token_factory: Source of the run ID's random suffix.
            redactor: The run's redactor, shared with every other destination.

        Raises:
            ArtifactError: If the runs directory is unusable or no unique name could be created.
        """
        runs = Path(artifact_root) / RUNS_DIRNAME
        try:
            runs.mkdir(mode=_DIRECTORY_MODE, parents=True, exist_ok=True)
        except OSError as e:
            raise ArtifactError(
                "cannot create the runs directory", context={"path": str(runs)}
            ) from e
        if runs.is_symlink() or not runs.is_dir():
            raise ArtifactError(
                "the runs directory must be a real directory", context={"path": str(runs)}
            )
        for _ in range(_RUN_ID_ATTEMPTS):
            # os.mkdir claims the name atomically; a clash means the token repeated, so draw again.
            path = runs / new_run_id(wall_clock(), token_factory())
            try:
                os.mkdir(path, _DIRECTORY_MODE)
                # mkdir applies the umask; set the mode explicitly.
                os.chmod(path, _DIRECTORY_MODE)
            except FileExistsError:
                continue
            except OSError as e:
                raise ArtifactError(
                    "cannot create the run directory", context={"path": str(path)}
                ) from e
            workspace = cls(path, redactor=redactor)
            workspace.make_dirs(TRANSIENT_DIRNAME)
            return workspace
        raise ArtifactError("could not allocate a unique run directory", context={"path": str(runs)})

    @property
    def path(self) -> Path:
        """Return the run directory."""
        return self._path

    @property
    def run_id(self) -> str:
        """Return the run ID, which is also the run directory's name."""
        return self._path.name

    @property
    def transient_dir(self) -> Path:
        """Return the directory for seed media, overlays, keys, and known hosts."""
        return self._path / TRANSIENT_DIRNAME

    @property
    def sensitive_artifacts(self) -> tuple[str, ...]:
        """Run-relative paths written as raw binary, which were never scanned for secrets."""
        return tuple(sorted(self._sensitive))

    def artifact_path(self, relative: str) -> Path:
        """Return the path for a run-relative name after checking it cannot escape.

        Raises:
            ValueError: If `relative` is empty, names the run directory itself, is absolute,
                contains NUL or `..`, or crosses a symlink.
        """
        if not relative or "\x00" in relative:
            raise ValueError("artifact paths must be non-empty and free of NUL bytes")
        parts = PurePosixPath(relative).parts
        # PurePosixPath drops "." and empty components, so "." alone has no parts at all.
        if not parts or PurePosixPath(relative).is_absolute() or ".." in parts:
            raise ValueError(
                f"artifact path must name something inside the run directory: {relative!r}"
            )
        current = self._path
        for part in parts:
            current = current / part
            if current.is_symlink():
                raise ValueError(f"artifact path crosses a symlink: {relative!r}")
        return current

    def relative(self, path: str | Path) -> str:
        """Return `path` relative to the run directory, for portable report references.

        Raises:
            ValueError: If `path` is outside the run directory.
        """
        relative = Path(path).relative_to(self._path)
        # relative_to compares text only, so "<run>/../x" would otherwise pass as "../x".
        if ".." in relative.parts:
            raise ValueError(f"path is outside the run directory: {path}")
        return relative.as_posix()

    def make_dirs(self, relative: str) -> Path:
        """Create the run-relative directory and any missing parents with mode 0700.

        Existing directories keep their mode. Each component is checked after creation, so a
        symlink planted under that name is refused.

        Raises:
            ValueError: If the path escapes the run directory or crosses a symlink.
            ArtifactError: If a directory cannot be created.
        """
        self.artifact_path(relative)
        current = self._path
        for part in PurePosixPath(relative).parts:
            current = current / part
            try:
                os.mkdir(current, _DIRECTORY_MODE)
                os.chmod(current, _DIRECTORY_MODE)
            except FileExistsError:
                pass
            except OSError as e:
                raise ArtifactError(
                    "cannot create an artifact directory", context={"path": str(current)}
                ) from e
            if current.is_symlink() or not current.is_dir():
                raise ValueError(f"artifact directory is not a real directory: {relative!r}")
        return current

    def _prepare_path(self, relative: str) -> Path:
        """Check `relative` and create its parent directories, ready for a new file."""
        path = self.artifact_path(relative)
        parent = PurePosixPath(relative).parent
        if str(parent) != ".":
            self.make_dirs(str(parent))
        return path

    def open_new(self, relative: str) -> ArtifactStream:
        """Create a new 0600 text file for streaming, such as the serial console log.

        The caller owns the stream and must close it; closing writes the redacted final
        fragment. O_EXCL never overwrites evidence, and O_NOFOLLOW refuses a symlink planted
        after the path was checked.

        Raises:
            ValueError: If the path escapes the run directory or crosses a symlink.
            ArtifactError: If the file already exists or cannot be created.
        """
        return ArtifactStream(self._open_exclusive(relative), self._redactor)

    def open_binary(self, relative: str) -> BufferedWriter:
        """Create a new 0600 file for raw bytes, which are never scanned, and mark it sensitive.

        Use it only for data that redaction cannot handle, such as disk images or archives.

        Raises:
            ValueError: If the path escapes the run directory or crosses a symlink.
            ArtifactError: If the file already exists or cannot be created.
        """
        stream = self._open_exclusive(relative)
        self._sensitive.add(self.relative(self.artifact_path(relative)))
        return stream

    def _open_exclusive(self, relative: str) -> BufferedWriter:
        """Create `relative` as a new 0600 file and return it open for binary writing."""
        path = self._prepare_path(relative)
        try:
            descriptor = os.open(
                path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, _FILE_MODE
            )
        except OSError as e:
            raise ArtifactError("cannot create an artifact file", context={"path": relative}) from e
        return os.fdopen(descriptor, "wb")

    def write_bytes(self, relative: str, data: bytes) -> Path:
        """Write a new 0600 text file in one call, redacted, refusing to overwrite.

        For captured command output such as QEMU's stderr. Use `write_binary` for bytes that
        must not be scanned.

        Raises:
            ValueError: If the path escapes the run directory or crosses a symlink.
            ArtifactError: If the file exists or cannot be written.
        """
        if self._redactor is not None:
            data = self._redactor.redact_bytes(data)
        return self._write_new(relative, data)

    def write_binary(self, relative: str, data: bytes) -> Path:
        """Write a new 0600 file of raw bytes, never scanned, and mark it sensitive.

        Raises:
            ValueError: If the path escapes the run directory or crosses a symlink.
            ArtifactError: If the file exists or cannot be written.
        """
        path = self._write_new(relative, data)
        self._sensitive.add(self.relative(path))
        return path

    def _write_new(self, relative: str, data: bytes) -> Path:
        """Write `data` unchanged to a new 0600 file."""
        try:
            with self._open_exclusive(relative) as stream:
                stream.write(data)
        except OSError as e:
            raise ArtifactError("cannot write an artifact file", context={"path": relative}) from e
        return self.artifact_path(relative)

    def write_text_atomic(self, relative: str, text: str) -> Path:
        """Replace a structured file in one step so readers never see a partial document.

        The text is redacted, then goes to a 0600 sibling temporary file, which is flushed,
        synced, and renamed over the destination; the directory is then synced so the rename
        survives a crash. JSON text stays valid, because the redactor also matches the
        JSON-escaped form of each secret.

        Raises:
            ArtifactError: If any step fails; the previous file, if any, is left intact.
        """
        if self._redactor is not None:
            text = self._redactor.redact_text(text)
        path = self._prepare_path(relative)
        temporary: str | None = None
        try:
            descriptor, temporary = tempfile.mkstemp(prefix=".tmp-", dir=path.parent)
            with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                stream.write(text)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
            temporary = None
            _sync_directory(path.parent)
        except OSError as e:
            raise ArtifactError("cannot write an artifact file", context={"path": relative}) from e
        finally:
            if temporary is not None:
                with contextlib.suppress(FileNotFoundError):
                    os.unlink(temporary)
        return path

    def write_json_atomic(self, relative: str, value: object) -> Path:
        """Redact a JSON-like value recursively, then replace `relative` with it atomically.

        Keys and values are redacted before encoding, so a secret is replaced even where JSON
        escaping would change how it is spelled.

        Raises:
            ArtifactError: If the file cannot be written.
        """
        if self._redactor is not None:
            value = self._redactor.redact_object(value)
        return self.write_text_atomic(relative, json.dumps(value, indent=2) + "\n")

    def append_event(self, record: Mapping[str, object]) -> Path:
        """Append one redacted JSON object as a line of `events.ndjson`, durably.

        The file is opened with O_APPEND, so each record lands whole at the end, and synced
        after each write, so the events up to a crash survive it.

        Raises:
            ArtifactError: If the event cannot be written.
        """
        value: object = dict(record)
        if self._redactor is not None:
            value = self._redactor.redact_object(value)
        line = (json.dumps(value, sort_keys=True) + "\n").encode("utf-8")
        path = self._prepare_path(EVENTS_FILENAME)
        try:
            descriptor = os.open(
                path,
                os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC,
                _FILE_MODE,
            )
            try:
                os.write(descriptor, line)
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
        except OSError as e:
            raise ArtifactError(
                "cannot append to the event log", context={"path": EVENTS_FILENAME}
            ) from e
        return path

    def import_text(self, relative: str, source: str | Path) -> Path:
        """Copy a text file staged in `transient/` into the run as redacted evidence.

        For files another program writes, such as logs copied from the guest with `scp`: they
        land in `transient/` first, so nothing unredacted is ever written to evidence. The
        staged file is removed afterwards.

        Raises:
            ValueError: If `source` is not directly inside `transient/`, or `relative` escapes
                the run directory.
            ArtifactError: If the staged file cannot be read or the copy cannot be written.
        """
        staged = Path(source)
        if staged.parent != self.transient_dir or staged.is_symlink():
            raise ValueError(f"only a regular file in transient/ can be imported: {staged}")
        try:
            # O_NOFOLLOW again: the symlink check above and this open are separate steps.
            descriptor = os.open(staged, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
        except OSError as e:
            raise ArtifactError("cannot read a staged artifact", context={"path": staged.name}) from e
        try:
            with os.fdopen(descriptor, "rb") as reader, self.open_new(relative) as writer:
                while chunk := reader.read(_COPY_CHUNK_BYTES):
                    writer.write(chunk)
        except OSError as e:
            raise ArtifactError("cannot write an artifact file", context={"path": relative}) from e
        with contextlib.suppress(FileNotFoundError):
            staged.unlink()
        return self.artifact_path(relative)

    def artifact_references(self, *, exclude: Collection[str] = ()) -> list[tuple[str, Retention]]:
        """List every regular file in the run directory now, with its retention class.

        Built from the filesystem each time, so a report never lists a file that is already
        gone. Files in `transient/` and raw binaries are sensitive; everything else is durable
        evidence. Symlinks are never listed.

        Args:
            exclude: Run-relative paths to leave out, such as the report being written.
        """
        references: list[tuple[str, Retention]] = []
        for path in self._path.rglob("*"):
            if not path.is_file() or path.is_symlink():
                continue
            relative = self.relative(path)
            if relative in exclude:
                continue
            references.append((relative, self._retention_of(relative)))
        return sorted(references)

    def _retention_of(self, relative: str) -> Retention:
        """Return `sensitive` for `transient/` and raw binaries, else `durable`."""
        in_transient = PurePosixPath(relative).parts[0] == TRANSIENT_DIRNAME
        return "sensitive" if in_transient or relative in self._sensitive else "durable"

    def apply_retention(self, *, keep_sensitive: bool) -> tuple[list[str], list[str]]:
        """Remove sensitive artifacts unless they are kept; return what was removed, and warnings.

        Removes raw binaries outside `transient/`, then `transient/` itself. The removed list
        holds only files that were present and are now gone, so it never overstates. Failures
        are warnings, never raised, so they cannot replace the run's primary outcome.
        """
        if keep_sensitive:
            return [], []
        present = [path for path, kind in self.artifact_references() if kind == "sensitive"]
        warnings: list[str] = []
        for relative in sorted(self._sensitive):
            try:
                (self._path / relative).unlink()
            except FileNotFoundError:
                pass
            except OSError as e:
                warnings.append(f"could not remove {relative}: {e}")
        warnings.extend(self.cleanup_transient())
        removed = [path for path in present if not (self._path / path).exists()]
        return removed, warnings

    def cleanup_transient(self) -> list[str]:
        """Delete `transient/` with its seed media, overlay, and keys; keep all other evidence.

        Safe to call more than once. Failures are returned as warnings instead of raised, so a
        cleanup problem never replaces the run's primary outcome.
        """
        transient = self.transient_dir
        warnings: list[str] = []
        if transient.is_symlink():
            # Something replaced the directory; remove only the link, never what it points to.
            warnings.append(f"{transient} was a symlink; removed the link only")
            try:
                transient.unlink()
            except FileNotFoundError:
                pass
            except OSError as e:
                warnings.append(f"could not remove {transient}: {e}")
            return warnings
        if not transient.exists():
            return warnings

        def record(_function: Callable[..., object], path: str, error: BaseException) -> None:
            warnings.append(f"could not remove {path}: {error}")

        # rmtree removes links inside without following them (avoids_symlink_attacks on Linux).
        shutil.rmtree(transient, onexc=record)
        return warnings
