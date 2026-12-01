# ----------------------------------------------------------------------------------------------------
# seed.py
# ----------------------------------------------------------------------------------------------------

"""Build and verify NoCloud seed media for one boot plan.

cloud-init's NoCloud datasource looks for a filesystem labeled `CIDATA` and reads its
configuration from files at the root. `build_seed` writes them into an ISO 9660 image, which the
VM attaches as a read-only disk:

- `meta-data`: written by cloud-boot, with the instance ID, hostname, and the run's SSH key.
- `user-data`: the scenario's payload.
- `vendor-data`: the scenario's payload, or empty.
- `network-config`: the scenario's payload, only when given.

A boot plan may also carry a deliberate NoCloud fault, which changes one of these files after
they are assembled: see `AppliedFault`. The result is checked to really have the fault, and the
ISO is verified against the faulted files, so expected malformed content is never rejected.

Every file is read back from the finished ISO and compared byte for byte before the seed is
published as `seed.iso`.
"""

# ----------------------------------------------------------------------------------------------------
from __future__ import annotations

import contextlib
import hashlib
import io
import os
import stat
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import pycdlib
import yaml
from pycdlib.pycdlibexception import PyCdlibException

from .errors import CloudBootError, ErrorPhase, ExitCode
from .models import MAX_PAYLOAD_BYTES, BootPlan, NoCloudFault, PayloadSpec, SeedSpec

# ----------------------------------------------------------------------------------------------------
__all__ = [
    "INVALID_SEED_CONTENT",
    "MALFORMED_CLOUD_CONFIG_LINE",
    "MAX_PAYLOAD_BYTES",
    "SEED_FILENAME",
    "SEED_LABEL",
    "AppliedFault",
    "SeedArtifact",
    "SeedBuildError",
    "SeedFile",
    "build_seed",
    "render_meta_data",
]

# ----------------------------------------------------------------------------------------------------
SEED_LABEL = "CIDATA"  # The volume label NoCloud searches for.
SEED_FILENAME = "seed.iso"

# `malformed-cloud-config` appends this line. An unclosed flow sequence at column 0 ends any block
# scalar above it, so no YAML parser accepts the result.
MALFORMED_CLOUD_CONFIG_LINE = b"cloud-boot-malformed: [unclosed\n"
# `invalid-seed-content` replaces its target with these bytes, which are not UTF-8.
INVALID_SEED_CONTENT = b"\xff\xfecloud-boot invalid seed content\xc0\x80\n"
# `oversized-input` pads with comment lines of this many bytes, newline included.
_PADDING_LINE_BYTES = 64

# NoCloud reads these Rock Ridge/Joliet names; each needs an ISO-9660 level-1 (8.3) alias.
_LEVEL1_PATHS: Mapping[str, str] = {
    "meta-data": "/METADATA.;1",
    "user-data": "/USERDATA.;1",
    "vendor-data": "/VENDORDA.;1",
    "network-config": "/NETWORKC.;1",
}


# ----------------------------------------------------------------------------------------------------
class SeedBuildError(CloudBootError):
    """Expected failure while preparing NoCloud seed media."""

    def __init__(self, message: str, *, context: Mapping[str, object] | None = None) -> None:
        super().__init__(
            message,
            code="seed-build-failed",
            phase=ErrorPhase.PREPARATION,
            remediation="Check the scenario payload files and that the run directory is writable.",
            context=context,
            exit_code=ExitCode.PREPARATION,
        )


# ----------------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class SeedFile:
    """Digest and size of one file stored on the seed media.

    Attributes:
        name: NoCloud file name, such as `user-data`.
        sha256: Lowercase hex SHA-256 of the file's bytes.
        size_bytes: File size in bytes; the run report does not include it yet.
    """

    name: str
    sha256: str
    size_bytes: int


# ----------------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class SeedArtifact:
    """A verified NoCloud seed ISO and the identity of each file it contains.

    Attributes:
        path: The published `seed.iso`.
        files: One entry per file on the media, in the order written; after any fault.
        fault: The fault applied to this seed, or `None`.
    """

    path: Path
    files: tuple[SeedFile, ...]
    fault: AppliedFault | None = None


# ----------------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class AppliedFault:
    """A NoCloud fault as applied to one seed: what it changed, and the file before and after.

    Attributes:
        type: The fault's `type`, such as `oversized-input`.
        target: The NoCloud file it changed, such as `user-data`.
        parameters: The fault's other settings, such as `size_bytes`; empty if it has none.
        before_sha256: SHA-256 of the target as cloud-boot would have written it.
        after_sha256: SHA-256 of the target on the media, or `None` if the fault removed it.
    """

    type: str
    target: str
    parameters: Mapping[str, int]
    before_sha256: str
    after_sha256: str | None


# ----------------------------------------------------------------------------------------------------
def build_seed(
    plan: BootPlan,
    *,
    ssh_public_key: str,
    scenario_dir: str | Path,
    output_dir: str | Path,
) -> SeedArtifact:
    """Build `seed.iso` for one boot plan and verify it before publishing.

    The ISO is written to a temporary file in `output_dir`, reopened, and checked for the
    `CIDATA` label, the exact Rock Ridge and Joliet file sets, and byte-identical contents. Only
    then is it renamed to `seed.iso`, so an unverified seed never appears under the final name.

    Args:
        plan: The boot plan whose seed inputs are materialized.
        ssh_public_key: The run's single-line OpenSSH public key, added to `public-keys`.
        scenario_dir: Directory that scenario-relative payload files resolve against.
        output_dir: Run directory that receives `seed.iso`; created with mode 0700 if missing.

    Returns:
        The verified seed's path and per-file SHA-256 digests.

    Raises:
        SeedBuildError: If a payload cannot be read, exceeds the size limit, or the ISO cannot
            be written or fails verification; or if the plan's fault cannot apply to its seed,
            such as `oversized-input` smaller than the payload.
    """
    contents = _collect_seed_contents(plan.seed, ssh_public_key, Path(scenario_dir))
    fault = None if plan.fault is None else _apply_fault(plan.fault, contents)
    destination = Path(output_dir)
    try:
        destination.mkdir(mode=0o700, parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(prefix=".seed-", suffix=".iso", dir=destination)
    except OSError as e:
        raise SeedBuildError(
            "cannot create the seed output directory", context={"path": str(destination)}
        ) from e
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w+b") as stream:
            _write_iso(contents, stream)
            stream.flush()
            # fsync surfaces write errors here, as a SeedBuildError. Verification reads back
            # through the page cache, so it checks pycdlib's output, not the disk.
            os.fsync(stream.fileno())
            stream.seek(0)
            _verify_iso(contents, stream)
        final_path = destination / SEED_FILENAME
        os.replace(temporary_path, final_path)
    except OSError as e:
        raise SeedBuildError("cannot write the seed ISO", context={"path": str(destination)}) from e
    finally:
        # After os.replace the temporary name no longer exists; this only cleans up failures.
        with contextlib.suppress(FileNotFoundError):
            temporary_path.unlink()
    return SeedArtifact(
        path=final_path,
        files=tuple(
            SeedFile(name=name, sha256=hashlib.sha256(data).hexdigest(), size_bytes=len(data))
            for name, data in contents.items()
        ),
        fault=fault,
    )


# ----------------------------------------------------------------------------------------------------
def _apply_fault(fault: NoCloudFault, contents: dict[str, bytes]) -> AppliedFault:
    """Change `contents` in place as `fault` says, check the fault took, and describe it.

    Raises:
        SeedBuildError: If the fault cannot apply to these files: `malformed-cloud-config` on a
            payload without a `#cloud-config` header, or `oversized-input` no larger than its
            payload. A payload file is read only now, so these cannot be validation errors.
    """
    target = getattr(fault, "target", "meta-data")
    before = contents[target]
    parameters: dict[str, int] = {}
    context = {"fault": fault.type, "target": target}
    match fault.type:
        case "malformed-cloud-config":
            if not before.startswith(b"#cloud-config"):
                raise SeedBuildError(
                    f"malformed-cloud-config needs {target} to start with #cloud-config",
                    context=context,
                )
            contents[target] = _end_line(before) + MALFORMED_CLOUD_CONFIG_LINE
        case "missing-meta-data":
            del contents[target]
        case "empty-instance-id":
            document = yaml.safe_load(before)
            document["instance-id"] = ""
            contents[target] = _dump_meta_data(document)
        case "invalid-seed-content":
            contents[target] = INVALID_SEED_CONTENT
        case "oversized-input":
            parameters["size_bytes"] = fault.size_bytes
            if fault.size_bytes <= len(before):
                raise SeedBuildError(
                    f"oversized-input size_bytes must exceed the {len(before)}-byte {target}",
                    context={**context, "size_bytes": fault.size_bytes},
                )
            contents[target] = _pad(before, fault.size_bytes)
    _check_fault(fault, target, contents)
    after = contents.get(target)
    return AppliedFault(
        type=fault.type,
        target=target,
        parameters=parameters,
        before_sha256=hashlib.sha256(before).hexdigest(),
        after_sha256=None if after is None else hashlib.sha256(after).hexdigest(),
    )


# ----------------------------------------------------------------------------------------------------
def _end_line(data: bytes) -> bytes:
    """Return `data` ending with a newline, unless it is empty."""
    return data if not data or data.endswith(b"\n") else data + b"\n"


# ----------------------------------------------------------------------------------------------------
def _pad(data: bytes, size_bytes: int) -> bytes:
    """Return `data` followed by YAML comment lines, exactly `size_bytes` long in total.

    The caller ensures `size_bytes` exceeds `len(data)`. Full lines are `_PADDING_LINE_BYTES`
    long; a last line of one byte is a bare newline, which is still a blank line.
    """
    padded = _end_line(data)
    if len(padded) > size_bytes:
        # Only the newline that ends the payload does not fit; the padding is then that byte.
        return data + b"\n"
    remaining = size_bytes - len(padded)
    line = b"#" + b"-" * (_PADDING_LINE_BYTES - 2) + b"\n"
    full, tail = divmod(remaining, _PADDING_LINE_BYTES)
    last = b"" if tail == 0 else b"\n" if tail == 1 else b"#" + b"-" * (tail - 2) + b"\n"
    return padded + line * full + last


# ----------------------------------------------------------------------------------------------------
def _check_fault(fault: NoCloudFault, target: str, contents: Mapping[str, bytes]) -> None:
    """Confirm that `contents` now has the fault, so the run tests what the scenario says.

    Raises:
        SeedBuildError: If the faulted file does not have the fault, which would be a bug in
            `_apply_fault` rather than in the scenario.
    """
    data = contents.get(target)
    match fault.type:
        case "malformed-cloud-config":
            applied = data is not None and not _parses_as_yaml(data)
        case "missing-meta-data":
            applied = data is None
        case "empty-instance-id":
            applied = data is not None and yaml.safe_load(data).get("instance-id") == ""
        case "invalid-seed-content":
            applied = data is not None and not _is_utf8(data)
        case "oversized-input":
            applied = data is not None and len(data) == fault.size_bytes
    if not applied:
        raise SeedBuildError(
            f"{fault.type} did not take effect on {target}",
            context={"fault": fault.type, "target": target},
        )


# ----------------------------------------------------------------------------------------------------
def _parses_as_yaml(data: bytes) -> bool:
    """Whether every YAML document in `data` parses."""
    try:
        for _ in yaml.safe_load_all(data):
            pass
    except yaml.YAMLError:
        return False
    return True


# ----------------------------------------------------------------------------------------------------
def _is_utf8(data: bytes) -> bool:
    """Whether `data` decodes as UTF-8."""
    try:
        data.decode("utf-8")
    except UnicodeDecodeError:
        return False
    return True


# ----------------------------------------------------------------------------------------------------
def _collect_seed_contents(
    seed: SeedSpec, ssh_public_key: str, scenario_dir: Path
) -> dict[str, bytes]:
    """Return each NoCloud file's bytes, keyed by file name, in the order they are written."""
    contents = {
        "meta-data": render_meta_data(seed, ssh_public_key),
        "user-data": _load_payload("user_data", seed.user_data, scenario_dir),
        # An empty vendor-data file is a valid "no vendor configuration" document.
        "vendor-data": (
            b""
            if seed.vendor_data is None
            else _load_payload("vendor_data", seed.vendor_data, scenario_dir)
        ),
    }
    if seed.network_config is not None:
        contents["network-config"] = _load_payload(
            "network_config", seed.network_config, scenario_dir
        )
    return contents


# ----------------------------------------------------------------------------------------------------
def render_meta_data(seed: SeedSpec, ssh_public_key: str) -> bytes:
    """Serialize the `meta-data` file, the one seed file cloud-boot writes itself.

    cloud-init installs `public-keys` for the image's default user, which is how cloud-boot
    later connects over SSH.

    Args:
        seed: Seed inputs supplying the instance ID and optional hostname.
        ssh_public_key: The run's single-line OpenSSH public key.

    Returns:
        UTF-8 YAML containing `instance-id`, optional `local-hostname`, and `public-keys`.

    Raises:
        SeedBuildError: If the public key is empty or spans more than one line.
    """
    _validate_public_key(ssh_public_key)
    document: dict[str, object] = {"instance-id": seed.instance_id}
    if seed.local_hostname is not None:
        document["local-hostname"] = seed.local_hostname
    document["public-keys"] = [ssh_public_key]
    return _dump_meta_data(document)


# ----------------------------------------------------------------------------------------------------
def _dump_meta_data(document: Mapping[str, object]) -> bytes:
    """Serialize a `meta-data` document as UTF-8 YAML, keys in insertion order."""
    # Keep the insertion order, which follows NoCloud's examples. A large width keeps PyYAML from
    # folding long keys across lines.
    rendered = yaml.safe_dump(
        dict(document), sort_keys=False, default_flow_style=False, width=1 << 16
    )
    return rendered.encode("utf-8")


# ----------------------------------------------------------------------------------------------------
def _validate_public_key(key: str) -> None:
    """Reject a public key that is not one `type data [comment]` line.

    Raises:
        SeedBuildError: If the key is empty, padded, multi-line, or lacks key data.
    """
    # YAML would quote a newline safely, but cloud-init writes each key as one `authorized_keys`
    # line, so an embedded newline would authorize an extra line.
    if not key or key != key.strip() or any(character in key for character in "\r\n\x00"):
        raise SeedBuildError("SSH public key must be one non-empty line")
    if len(key.split()) < 2:
        raise SeedBuildError("SSH public key must contain a key type and key data")


# ----------------------------------------------------------------------------------------------------
def _load_payload(field: str, payload: PayloadSpec, scenario_dir: Path) -> bytes:
    """Return one payload's bytes, from inline text or a scenario-relative file.

    Raises:
        SeedBuildError: If the file cannot be read or the payload exceeds `MAX_PAYLOAD_BYTES`.
    """
    if payload.inline is not None:
        data = payload.inline.encode("utf-8")
    elif payload.file is not None:
        data = _read_payload_file(field, payload.file, scenario_dir)
    else:
        # Unreachable through validation: `PayloadSpec` requires exactly one source.
        raise SeedBuildError(f"{field} has no payload source")
    if len(data) > MAX_PAYLOAD_BYTES:
        raise SeedBuildError(
            f"{field} exceeds the {MAX_PAYLOAD_BYTES}-byte payload limit",
            context={"field": field, "size_bytes": len(data)},
        )
    return data


# ----------------------------------------------------------------------------------------------------
def _read_payload_file(field: str, relative: str, scenario_dir: Path) -> bytes:
    """Read a payload file, checking again that it is a regular file inside `scenario_dir`.

    Returns:
        At most `MAX_PAYLOAD_BYTES + 1` bytes, so the caller can detect an oversized file
        without reading all of it.
    """
    # Re-check containment at read time: the file may have changed since the scenario loaded.
    context = {"field": field, "file": relative}
    try:
        root = scenario_dir.resolve(strict=True)
        candidate = (root / relative).resolve(strict=True)
    except OSError as e:
        raise SeedBuildError(f"cannot read {field} payload file", context=context) from e
    if not candidate.is_relative_to(root):
        raise SeedBuildError(
            f"{field} payload file resolves outside the scenario directory", context=context
        )
    try:
        # `candidate` is already resolved, so O_NOFOLLOW only catches its last component being
        # swapped for a symlink after the check above. O_NONBLOCK keeps a FIFO from blocking
        # open() until a writer appears, so the regular-file check below can reject it. It has no
        # effect on regular files.
        descriptor = os.open(candidate, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
        with os.fdopen(descriptor, "rb") as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                raise SeedBuildError(f"{field} payload is not a regular file", context=context)
            return stream.read(MAX_PAYLOAD_BYTES + 1)
    except OSError as e:
        raise SeedBuildError(f"cannot read {field} payload file", context=context) from e


# ----------------------------------------------------------------------------------------------------
def _write_iso(contents: Mapping[str, bytes], stream: BinaryIO) -> None:
    """Write `contents` to `stream` as an ISO 9660 image labeled `SEED_LABEL`.

    Raises:
        SeedBuildError: If pycdlib rejects the image.
    """
    iso = pycdlib.PyCdlib()
    try:
        # Rock Ridge 1.09 and Joliet level 3 match genisoimage, which `cloud-localds` uses; Linux
        # reads the Rock Ridge names, and level 1 needs the 8.3 aliases in `_LEVEL1_PATHS`.
        iso.new(interchange_level=1, vol_ident=SEED_LABEL, joliet=3, rock_ridge="1.09")
        for name, data in contents.items():
            iso.add_fp(
                io.BytesIO(data),
                len(data),
                iso_path=_LEVEL1_PATHS[name],
                rr_name=name,
                joliet_path=f"/{name}",
            )
        iso.write_fp(stream)
    except PyCdlibException as e:
        raise SeedBuildError("cannot build the seed ISO") from e
    finally:
        # close() raises on an object that new() never initialized; keep the original error.
        with contextlib.suppress(PyCdlibException):
            iso.close()


# ----------------------------------------------------------------------------------------------------
def _verify_iso(contents: Mapping[str, bytes], stream: BinaryIO) -> None:
    """Reopen the written image and check its label, file names, and file contents.

    Both name sets must equal the expected NoCloud files exactly, and each file read back
    through its Rock Ridge path must match its input byte for byte.

    Raises:
        SeedBuildError: If any check fails or the image cannot be reopened.
    """
    expected = sorted(contents)
    iso = pycdlib.PyCdlib()
    try:
        iso.open_fp(stream)
        # The volume identifier is a fixed 32-byte field padded with spaces.
        label = iso.pvd.volume_identifier.decode("ascii").rstrip(" ")
        if label != SEED_LABEL:
            raise SeedBuildError("seed ISO has the wrong volume label", context={"label": label})
        rock_ridge_names = sorted(_read_rock_ridge_names(iso))
        joliet_names = sorted(
            child.file_identifier().decode("utf-16-be")
            for child in iso.list_children(joliet_path="/")
            if not (child.is_dot() or child.is_dotdot())
        )
        if rock_ridge_names != expected or joliet_names != expected:
            raise SeedBuildError(
                "seed ISO file set does not match the expected NoCloud files",
                context={
                    "expected": expected,
                    "rock_ridge": rock_ridge_names,
                    "joliet": joliet_names,
                },
            )
        for name, data in contents.items():
            extracted = io.BytesIO()
            iso.get_file_from_iso_fp(extracted, rr_path=f"/{name}")
            if extracted.getvalue() != data:
                raise SeedBuildError(
                    "seed ISO content does not match its input", context={"file": name}
                )
    except PyCdlibException as e:
        raise SeedBuildError("cannot reopen the seed ISO for verification") from e
    finally:
        # close() raises on an object that open_fp() never initialized; keep the original error.
        with contextlib.suppress(PyCdlibException):
            iso.close()


# ----------------------------------------------------------------------------------------------------
def _read_rock_ridge_names(iso: pycdlib.PyCdlib) -> list[str]:
    """Return the Rock Ridge name of each root entry, the names Linux and cloud-init see.

    Raises:
        SeedBuildError: If an entry has no Rock Ridge name.
    """
    names: list[str] = []
    for child in iso.list_children(rr_path="/"):
        if child.is_dot() or child.is_dotdot():
            continue
        if child.rock_ridge is None:
            raise SeedBuildError("seed ISO entry is missing its Rock Ridge name")
        names.append(child.rock_ridge.name().decode("utf-8"))
    return names
