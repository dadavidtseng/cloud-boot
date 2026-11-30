"""Unit tests for authenticating Ubuntu's SHA256SUMS before an image is used.

Tests marked `real_gpg` create a throwaway signing key with `gpg` and verify with the real
`gpgv`; no production Ubuntu trust key is involved. The rest script `gpgv` with a fake runner.
"""

from __future__ import annotations

import hashlib
import io
import json
import shutil
import subprocess
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import pytest

from cloud_boot.errors import ExitCode
from cloud_boot.image_store import (
    GPGV_TIMEOUT_SECONDS,
    ImageStore,
    ImageStoreError,
    _signer_fingerprint,
)
from cloud_boot.process import (
    CommandResult,
    CommandRunner,
    CommandSpec,
    ProcessStartError,
    StreamSinks,
)

BASE_URL = "https://images.test/noble/current/"
CHECKSUMS_URL = f"{BASE_URL}SHA256SUMS"
SIGNATURE_URL = f"{CHECKSUMS_URL}.gpg"
IMAGE_NAME = "noble-server-cloudimg-amd64.img"
IMAGE_URL = f"{BASE_URL}{IMAGE_NAME}"
IMAGE_BYTES = b"cloud-boot image\n"
IMAGE_DIGEST = hashlib.sha256(IMAGE_BYTES).hexdigest()
CHECKSUMS = f"{IMAGE_DIGEST} *{IMAGE_NAME}\n".encode()
SIGNER = "D2EB44626FDDC30B513D5BB71A5D6C4C7DB87C81"
VALIDSIG = f"[GNUPG:] VALIDSIG {SIGNER} 2026-10-17 1792268628 0 4 0 1 10 00 {SIGNER}\n"
GOOD_STATUS = f"[GNUPG:] NEWSIG\n[GNUPG:] GOODSIG 1A5D6C4C7DB87C81 Ubuntu\n{VALIDSIG}".encode()

requires_gpg = pytest.mark.skipif(
    shutil.which("gpg") is None or shutil.which("gpgv") is None, reason="needs gpg and gpgv"
)


# ----------------------------------------------------------------------------------------------------
class FakeResponse(io.BytesIO):
    """Closable byte response with an HTTP status."""

    def __init__(self, data: bytes, *, status: int = 200) -> None:
        super().__init__(data)
        self.status = status
        self.headers: dict[str, str] = {}


class FakeDownloader:
    """Serves scripted responses per URL and records every request in order."""

    def __init__(self, responses: dict[str, list[FakeResponse | Exception]]) -> None:
        self.responses = responses
        self.calls: list[str] = []

    def __call__(self, url: str) -> FakeResponse:
        self.calls.append(url)
        value = self.responses[url].pop(0)
        if isinstance(value, Exception):
            raise value
        return value


class FakeGpgv(CommandRunner):
    """Answers every `gpgv` call with a scripted result, or raises a scripted error."""

    def __init__(
        self,
        *,
        returncode: int = 0,
        stdout: bytes = GOOD_STATUS,
        stdout_dropped_bytes: int = 0,
        error: Exception | None = None,
    ) -> None:
        super().__init__()
        self.returncode = returncode
        self.stdout = stdout
        self.stdout_dropped_bytes = stdout_dropped_bytes
        self.error = error
        self.specs: list[CommandSpec] = []
        self.timeouts: list[float | None] = []

    def run(
        self,
        spec: CommandSpec,
        *,
        timeout: float | None = None,
        deadline: float | None = None,
        sinks: StreamSinks | None = None,
    ) -> CommandResult:
        self.specs.append(spec)
        self.timeouts.append(timeout)
        if self.error is not None:
            raise self.error
        return CommandResult(
            argv=spec.argv,
            returncode=self.returncode,
            stdout=self.stdout,
            stderr=b"",
            duration_seconds=0.0,
            stdout_dropped_bytes=self.stdout_dropped_bytes,
        )


def responses(
    checksums: bytes = CHECKSUMS, signature: bytes = b"signature", image: bytes = IMAGE_BYTES
) -> dict[str, list[FakeResponse | Exception]]:
    return {
        CHECKSUMS_URL: [FakeResponse(checksums)],
        SIGNATURE_URL: [FakeResponse(signature)],
        IMAGE_URL: [FakeResponse(image)],
    }


def make_store(
    tmp_path: Path,
    downloader: FakeDownloader,
    runner: CommandRunner,
    keyring: Path | None = None,
    **kwargs: object,
) -> ImageStore:
    if keyring is None:
        keyring = tmp_path / "trusted.gpg"
        keyring.touch()
    return ImageStore(
        tmp_path / "cache",
        downloader=downloader,
        command_runner=runner,
        trusted_keyring=keyring,
        base_url=BASE_URL,
        retry_base_seconds=0.0,
        **kwargs,  # type: ignore[arg-type]
    )


def assert_nothing_published(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    assert not (cache / "releases" / "noble.json").exists()
    assert not list(cache.glob("sha256/*"))
    assert not list(cache.glob(".partial-*"))


# ----------------------------------------------------------------------------------------------------
# Real gpg fixtures


@dataclass(frozen=True)
class SigningKey:
    """A throwaway signing key: its gpg home, exported keyring, and primary fingerprint."""

    home: Path
    keyring: Path
    fingerprint: str

    def sign(self, data: bytes, directory: Path) -> bytes:
        data_path = directory / "to-sign"
        data_path.write_bytes(data)
        signature_path = directory / "to-sign.gpg"
        signature_path.unlink(missing_ok=True)
        _gpg(self.home, "--detach-sign", "--output", str(signature_path), str(data_path))
        return signature_path.read_bytes()


def _gpg(home: Path, *args: str) -> str:
    return subprocess.run(
        [
            "gpg",
            "--homedir",
            str(home),
            "--batch",
            "--pinentry-mode",
            "loopback",
            "--passphrase",
            "",
            *args,
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout


def _make_key(directory: Path, name: str) -> Iterator[SigningKey]:
    home = directory / "home"
    home.mkdir(mode=0o700, parents=True)
    try:
        _gpg(home, "--quick-gen-key", f"{name} <{name}@example.invalid>", "ed25519", "sign", "never")
        fingerprint = next(
            line.split(":")[9]
            for line in _gpg(home, "--with-colons", "--fingerprint").splitlines()
            if line.startswith("fpr:")
        )
        keyring = directory / "keyring.gpg"
        keyring.write_bytes(
            subprocess.run(
                ["gpg", "--homedir", str(home), "--export", fingerprint],
                check=True,
                capture_output=True,
            ).stdout
        )
        yield SigningKey(home=home, keyring=keyring, fingerprint=fingerprint)
    finally:
        subprocess.run(
            ["gpgconf", "--homedir", str(home), "--kill", "gpg-agent"],
            check=False,
            capture_output=True,
        )


@pytest.fixture(scope="session")
def signing_key(tmp_path_factory: pytest.TempPathFactory) -> Iterator[SigningKey]:
    if shutil.which("gpg") is None:
        pytest.skip("needs gpg")
    yield from _make_key(tmp_path_factory.mktemp("signer"), "cloud-boot-test")


@pytest.fixture(scope="session")
def other_key(tmp_path_factory: pytest.TempPathFactory) -> Iterator[SigningKey]:
    if shutil.which("gpg") is None:
        pytest.skip("needs gpg")
    yield from _make_key(tmp_path_factory.mktemp("stranger"), "cloud-boot-stranger")


# ----------------------------------------------------------------------------------------------------
# End to end with the real gpgv


@requires_gpg
def test_valid_signed_manifest_is_authenticated_and_cached(
    tmp_path: Path, signing_key: SigningKey
) -> None:
    signature = signing_key.sign(CHECKSUMS, tmp_path)
    downloader = FakeDownloader(responses(signature=signature))
    image_store = make_store(tmp_path, downloader, CommandRunner(), keyring=signing_key.keyring)

    image = image_store.resolve()

    assert downloader.calls == [CHECKSUMS_URL, SIGNATURE_URL, IMAGE_URL]
    assert image.signature_authenticated is True
    assert image.signer_fingerprint == signing_key.fingerprint
    metadata = json.loads((tmp_path / "cache" / "releases" / "noble.json").read_text())
    assert metadata["signature_authenticated"] is True
    assert metadata["signer_fingerprint"] == signing_key.fingerprint
    assert metadata["trusted_keyring"] == str(signing_key.keyring)


@requires_gpg
def test_tampered_manifest_fails_closed_before_the_image_download(
    tmp_path: Path, signing_key: SigningKey
) -> None:
    signature = signing_key.sign(CHECKSUMS, tmp_path)
    tampered = f"{'0' * 64} *{IMAGE_NAME}\n".encode()
    downloader = FakeDownloader(responses(checksums=tampered, signature=signature))
    image_store = make_store(tmp_path, downloader, CommandRunner(), keyring=signing_key.keyring)

    with pytest.raises(ImageStoreError) as caught:
        image_store.resolve()

    assert caught.value.code == "image-authentication-failed"
    assert caught.value.exit_code == ExitCode.PREPARATION
    assert "BADSIG" in str(caught.value.context["status_tail"])
    assert IMAGE_URL not in downloader.calls
    assert_nothing_published(tmp_path)


@requires_gpg
def test_signature_from_an_untrusted_key_fails_closed(
    tmp_path: Path, signing_key: SigningKey, other_key: SigningKey
) -> None:
    signature = other_key.sign(CHECKSUMS, tmp_path)
    downloader = FakeDownloader(responses(signature=signature))
    image_store = make_store(tmp_path, downloader, CommandRunner(), keyring=signing_key.keyring)

    with pytest.raises(ImageStoreError) as caught:
        image_store.resolve()

    assert caught.value.code == "image-authentication-failed"
    assert "NO_PUBKEY" in str(caught.value.context["status_tail"])
    assert IMAGE_URL not in downloader.calls
    assert_nothing_published(tmp_path)


@requires_gpg
def test_garbage_signature_fails_closed(tmp_path: Path, signing_key: SigningKey) -> None:
    downloader = FakeDownloader(responses(signature=b"not an OpenPGP signature"))
    image_store = make_store(tmp_path, downloader, CommandRunner(), keyring=signing_key.keyring)

    with pytest.raises(ImageStoreError, match="signature is not valid"):
        image_store.resolve()
    assert_nothing_published(tmp_path)


@requires_gpg
def test_signed_manifest_with_duplicate_entries_is_rejected(
    tmp_path: Path, signing_key: SigningKey
) -> None:
    # A valid signature vouches for the bytes, not for their shape; parsing still applies.
    duplicated = CHECKSUMS + CHECKSUMS
    signature = signing_key.sign(duplicated, tmp_path)
    downloader = FakeDownloader(responses(checksums=duplicated, signature=signature))
    image_store = make_store(tmp_path, downloader, CommandRunner(), keyring=signing_key.keyring)

    with pytest.raises(ImageStoreError, match="duplicate SHA256SUMS entry"):
        image_store.resolve()
    assert IMAGE_URL not in downloader.calls
    assert_nothing_published(tmp_path)


@requires_gpg
def test_signed_manifest_with_digest_mismatch_publishes_nothing(
    tmp_path: Path, signing_key: SigningKey
) -> None:
    signature = signing_key.sign(CHECKSUMS, tmp_path)
    downloader = FakeDownloader(responses(signature=signature, image=b"a different image\n"))
    image_store = make_store(tmp_path, downloader, CommandRunner(), keyring=signing_key.keyring)

    with pytest.raises(ImageStoreError, match="checksum does not match"):
        image_store.resolve()
    assert_nothing_published(tmp_path)


# ----------------------------------------------------------------------------------------------------
# Trust root


def test_missing_keyring_fails_before_any_download(tmp_path: Path) -> None:
    downloader = FakeDownloader(responses())
    runner = FakeGpgv()
    image_store = make_store(tmp_path, downloader, runner, keyring=tmp_path / "absent.gpg")

    with pytest.raises(ImageStoreError) as caught:
        image_store.resolve()

    assert caught.value.code == "trusted-keyring-unavailable"
    assert caught.value.remediation is not None
    assert "ubuntu-keyring" in caught.value.remediation
    assert downloader.calls == []
    assert runner.specs == []


def test_relative_keyring_is_made_absolute(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # gpgv resolves a relative --keyring inside its home directory, not the working directory.
    monkeypatch.chdir(tmp_path)
    (tmp_path / "relative.gpg").touch()
    runner = FakeGpgv()
    image_store = make_store(
        tmp_path, FakeDownloader(responses()), runner, keyring=Path("relative.gpg")
    )

    image_store.resolve()

    argv = runner.specs[0].argv
    assert argv[argv.index("--keyring") + 1] == str(tmp_path / "relative.gpg")


def test_gpgv_runs_isolated_with_status_output_and_a_bounded_timeout(tmp_path: Path) -> None:
    runner = FakeGpgv()
    make_store(tmp_path, FakeDownloader(responses()), runner).resolve()

    (spec,) = runner.specs
    argv = spec.argv
    assert argv[0] == "gpgv"
    assert argv[argv.index("--status-fd") + 1] == "1"
    home = Path(argv[argv.index("--homedir") + 1])
    assert home.name == "home"
    assert not home.exists()
    assert Path(argv[-1]).name == "SHA256SUMS"
    assert Path(argv[-2]).name == "SHA256SUMS.gpg"
    assert runner.timeouts[0] is not None
    assert 0 < runner.timeouts[0] <= GPGV_TIMEOUT_SECONDS


# ----------------------------------------------------------------------------------------------------
# Status parsing and the fail-closed rule


@pytest.mark.parametrize(
    "status",
    [
        pytest.param(b"", id="no-output"),
        pytest.param(b"[GNUPG:] NEWSIG\n[GNUPG:] GOODSIG 1A5D Ubuntu\n", id="goodsig-only"),
        pytest.param(b"[GNUPG:] BADSIG 1A5D6C4C7DB87C81 Ubuntu\n", id="badsig"),
        pytest.param(
            b"[GNUPG:] ERRSIG 1A5D 1 10 00 1 9 -\n[GNUPG:] NO_PUBKEY 1A5D\n", id="no-pubkey"
        ),
        pytest.param(f"[GNUPG:] EXPKEYSIG 1A5D Ubuntu\n{VALIDSIG}".encode(), id="expired-key"),
        pytest.param(f"[GNUPG:] REVKEYSIG 1A5D Ubuntu\n{VALIDSIG}".encode(), id="revoked-key"),
        pytest.param(f"{VALIDSIG}[GNUPG:] BADSIG 1A5D Ubuntu\n".encode(), id="good-then-bad"),
        pytest.param(b"[GNUPG:] VALIDSIG ABC 2026-10-17\n", id="truncated-validsig"),
        pytest.param(VALIDSIG.replace(SIGNER + "\n", "not-hex\n").encode(), id="bad-primary-fpr"),
        pytest.param(b"[GNUPG:] NODATA 1\n", id="nodata"),
    ],
)
def test_rejecting_or_incomplete_status_yields_no_signer(status: bytes) -> None:
    assert _signer_fingerprint(status) is None


def test_valid_status_yields_the_primary_key_fingerprint() -> None:
    subkey = "0123456789ABCDEF0123456789ABCDEF01234567"
    status = VALIDSIG.replace(f"VALIDSIG {SIGNER}", f"VALIDSIG {subkey}").encode()
    assert _signer_fingerprint(GOOD_STATUS) == SIGNER
    assert _signer_fingerprint(status) == SIGNER  # The primary key, not the signing subkey.


@pytest.mark.parametrize(
    ("returncode", "dropped"),
    [pytest.param(1, 0, id="nonzero-exit"), pytest.param(0, 10, id="truncated-status")],
)
def test_validsig_is_not_enough_without_a_clean_complete_run(
    tmp_path: Path, returncode: int, dropped: int
) -> None:
    downloader = FakeDownloader(responses())
    runner = FakeGpgv(returncode=returncode, stdout_dropped_bytes=dropped)

    with pytest.raises(ImageStoreError) as caught:
        make_store(tmp_path, downloader, runner).resolve()

    assert caught.value.code == "image-authentication-failed"
    assert IMAGE_URL not in downloader.calls
    assert_nothing_published(tmp_path)


# ----------------------------------------------------------------------------------------------------
# Retry policy


def test_retryable_signature_transport_errors_are_retried(tmp_path: Path) -> None:
    script = responses()
    script[SIGNATURE_URL] = [
        OSError("connection reset"),
        FakeResponse(b"", status=503),
        FakeResponse(b"signature"),
    ]
    downloader = FakeDownloader(script)

    image = make_store(tmp_path, downloader, FakeGpgv()).resolve()

    assert image.signature_authenticated is True
    assert downloader.calls == [
        CHECKSUMS_URL,
        SIGNATURE_URL,
        SIGNATURE_URL,
        SIGNATURE_URL,
        IMAGE_URL,
    ]


def test_missing_signature_is_not_retried(tmp_path: Path) -> None:
    script = responses()
    script[SIGNATURE_URL] = [FakeResponse(b"", status=404)]
    downloader = FakeDownloader(script)
    runner = FakeGpgv()

    with pytest.raises(ImageStoreError, match="HTTP 404"):
        make_store(tmp_path, downloader, runner).resolve()

    assert downloader.calls == [CHECKSUMS_URL, SIGNATURE_URL]
    assert runner.specs == []
    assert_nothing_published(tmp_path)


def test_authentication_failure_is_never_retried(tmp_path: Path) -> None:
    downloader = FakeDownloader(responses())
    runner = FakeGpgv(returncode=1, stdout=b"[GNUPG:] BADSIG 1A5D Ubuntu\n")

    with pytest.raises(ImageStoreError, match="signature is not valid"):
        make_store(tmp_path, downloader, runner).resolve()

    assert len(runner.specs) == 1
    assert downloader.calls == [CHECKSUMS_URL, SIGNATURE_URL]


def test_oversized_signature_is_rejected_before_gpgv(tmp_path: Path) -> None:
    downloader = FakeDownloader(responses(signature=b"x" * 65))
    runner = FakeGpgv()

    with pytest.raises(ImageStoreError, match=r"SHA256SUMS\.gpg exceeds"):
        make_store(tmp_path, downloader, runner, max_signature_bytes=64).resolve()
    assert runner.specs == []


def test_gpgv_that_cannot_start_is_a_host_failure(tmp_path: Path) -> None:
    runner = FakeGpgv(error=ProcessStartError("cannot start gpgv"))

    with pytest.raises(ProcessStartError) as caught:
        make_store(tmp_path, FakeDownloader(responses()), runner).resolve()

    assert caught.value.exit_code == ExitCode.HOST_UNAVAILABLE
    assert_nothing_published(tmp_path)


# ----------------------------------------------------------------------------------------------------
# Cache trust


def test_cache_hit_keeps_provenance_without_running_gpgv_again(tmp_path: Path) -> None:
    runner = FakeGpgv()
    image_store = make_store(tmp_path, FakeDownloader(responses()), runner)
    first = image_store.resolve()

    second = image_store.resolve()

    assert len(runner.specs) == 1
    assert second == first
    assert second.signature_authenticated is True
    assert second.signer_fingerprint == SIGNER


def _downgrade_pointer(tmp_path: Path, **changes: object) -> None:
    pointer = tmp_path / "cache" / "releases" / "noble.json"
    metadata = json.loads(pointer.read_text())
    metadata.update(changes)
    pointer.write_text(json.dumps(metadata))


@pytest.mark.parametrize(
    "changes",
    [
        pytest.param({"signature_authenticated": False}, id="checksum-only"),
        pytest.param({"signer_fingerprint": None}, id="no-signer"),
        pytest.param({"signer_fingerprint": "not-a-fingerprint"}, id="bad-signer"),
        pytest.param({"trusted_keyring": "/elsewhere/keyring.gpg"}, id="other-keyring"),
    ],
)
def test_unauthenticated_or_foreign_cache_entries_are_downloaded_again(
    tmp_path: Path, changes: dict[str, object]
) -> None:
    # Two of each response: the first resolve, then the forced download after the downgrade.
    downloader = FakeDownloader(
        {
            CHECKSUMS_URL: [FakeResponse(CHECKSUMS), FakeResponse(CHECKSUMS)],
            SIGNATURE_URL: [FakeResponse(b"signature"), FakeResponse(b"signature")],
            IMAGE_URL: [FakeResponse(IMAGE_BYTES), FakeResponse(IMAGE_BYTES)],
        }
    )
    runner = FakeGpgv()
    image_store = make_store(tmp_path, downloader, runner)
    image_store.resolve()
    _downgrade_pointer(tmp_path, **changes)

    image = image_store.resolve()

    assert len(runner.specs) == 2
    assert downloader.calls.count(IMAGE_URL) == 2
    assert image.signature_authenticated is True
