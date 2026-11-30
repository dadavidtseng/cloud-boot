# ----------------------------------------------------------------------------------------------------
# redact.py
# ----------------------------------------------------------------------------------------------------

"""Run-scoped secret redaction for text, bytes, structured objects, and streamed output.

One `Redactor` exists per invocation. The CLI registers every `CLOUD_BOOT_SECRET_*` variable in
it before anything is written, and every destination (stderr, stdout, `tool.log`, process
output, artifacts, and reports) passes its output through the same instance before persisting
it.

Each secret is matched in its plain form and in common encodings: JSON string escaping, URL
encoding, and base64 (standard and URL-safe, padded and unpadded) of the whole value. An
encoding of a larger value that merely contains the secret, such as HTTP Basic credentials, is
not recognized.

Streams are redacted a line at a time: `RedactingLineSink` holds an incomplete line until its
newline or until `close`, so a secret split across two reads is still found.
"""

# ----------------------------------------------------------------------------------------------------
from __future__ import annotations

import base64
import json
import re
import threading
from collections.abc import Callable, Mapping
from urllib.parse import quote, quote_plus

from .errors import CloudBootError, ErrorPhase, ExitCode

# ----------------------------------------------------------------------------------------------------
__all__ = [
    "MIN_SECRET_LENGTH",
    "REDACTED",
    "SECRET_ENV_PREFIX",
    "RedactingLineSink",
    "Redactor",
    "SecretRejectedError",
]

# ----------------------------------------------------------------------------------------------------
REDACTED = "[REDACTED]"
MIN_SECRET_LENGTH = 8  # Shorter values would replace common words and numbers everywhere.
SECRET_ENV_PREFIX = "CLOUD_BOOT_SECRET_"
DEFAULT_MAX_LINE_BYTES = 64 * 1024
_REDACTED_BYTES = REDACTED.encode()


# ----------------------------------------------------------------------------------------------------
def _encoded_forms(secret: str) -> set[str]:
    """Return the secret and the encodings of it that commonly appear in logs and reports."""
    raw = secret.encode("utf-8")
    forms = {
        secret,
        json.dumps(secret, ensure_ascii=False)[1:-1],
        json.dumps(secret)[1:-1],  # The \\uXXXX form `json.dumps` writes by default.
        quote(secret, safe=""),
        quote_plus(secret, safe=""),
    }
    for encoded in (base64.b64encode(raw), base64.urlsafe_b64encode(raw)):
        text = encoded.decode("ascii")
        forms.update({text, text.rstrip("=")})
    return forms


# ----------------------------------------------------------------------------------------------------
class SecretRejectedError(CloudBootError):
    """A secret cannot be redacted reliably, so the run must not start.

    The message names where the secret came from, never its value.
    """

    def __init__(self, message: str, *, source: str) -> None:
        super().__init__(
            message,
            code="secret-rejected",
            phase=ErrorPhase.VALIDATION,
            remediation=(f"use a secret of at least {MIN_SECRET_LENGTH} characters on a single line"),
            context={"source": source},
            exit_code=ExitCode.VALIDATION,
        )


# ----------------------------------------------------------------------------------------------------
class Redactor:
    """Replaces registered secrets, and their common encodings, with `[REDACTED]`.

    Registration and redaction are thread-safe: process readers may redact on their own threads
    while the CLI registers secrets. Matching is longest-form first, so a padded base64 form wins
    over its unpadded prefix.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._forms: set[str] = set()
        self._text_pattern: re.Pattern[str] | None = None
        self._bytes_pattern: re.Pattern[bytes] | None = None
        self._longest_form_bytes = 0

    @property
    def longest_form_bytes(self) -> int:
        """UTF-8 length of the longest registered form; 0 when nothing is registered."""
        return self._longest_form_bytes

    def register(self, secret: str, *, source: str = "secret") -> None:
        """Start redacting `secret` and its encoded forms everywhere from now on.

        Args:
            secret: The value to hide.
            source: Where the value came from, such as an environment variable name; used only
                in the error message.

        Raises:
            SecretRejectedError: The value is shorter than `MIN_SECRET_LENGTH` characters or
                contains a line break, which line-buffered redaction cannot see across.
        """
        if len(secret) < MIN_SECRET_LENGTH:
            raise SecretRejectedError(
                f"{source} is shorter than {MIN_SECRET_LENGTH} characters", source=source
            )
        if "\n" in secret or "\r" in secret:
            raise SecretRejectedError(f"{source} contains a line break", source=source)
        with self._lock:
            self._forms |= _encoded_forms(secret)
            ordered = sorted(self._forms, key=len, reverse=True)
            # Built fully before being published, so a reader on another thread sees either the
            # old patterns or the new ones, never a half-built pair.
            text_pattern = re.compile("|".join(re.escape(form) for form in ordered))
            bytes_pattern = re.compile(b"|".join(re.escape(form.encode()) for form in ordered))
            self._text_pattern, self._bytes_pattern = text_pattern, bytes_pattern
            self._longest_form_bytes = max(len(form.encode()) for form in ordered)

    def register_environment(self, environ: Mapping[str, str]) -> list[SecretRejectedError]:
        """Register every non-empty `CLOUD_BOOT_SECRET_*` variable in `environ`.

        Valid secrets are registered even when others are rejected, so that whatever is written
        while the caller reports the rejection is still redacted.

        Returns:
            One error per rejected variable, in name order; empty when all were accepted.
        """
        rejected: list[SecretRejectedError] = []
        for name in sorted(environ):
            if name.startswith(SECRET_ENV_PREFIX) and environ[name]:
                try:
                    self.register(environ[name], source=name)
                except SecretRejectedError as e:
                    rejected.append(e)
        return rejected

    def redact_text(self, text: str) -> str:
        """Return `text` with every registered form replaced."""
        pattern = self._text_pattern
        return text if pattern is None else pattern.sub(REDACTED, text)

    def redact_bytes(self, data: bytes) -> bytes:
        """Return `data` with the UTF-8 encoding of every registered form replaced."""
        pattern = self._bytes_pattern
        return data if pattern is None else pattern.sub(_REDACTED_BYTES, data)

    def safe_cut(self, data: bytes, position: int) -> int:
        """Return `position`, moved to the end of any match in `data` that it would split.

        Splitting `data` there and redacting both parts separately finds the same matches as
        redacting it whole, so a streaming writer can flush part of a long line.
        """
        position = min(max(position, 0), len(data))
        pattern = self._bytes_pattern
        if pattern is not None:
            for match in pattern.finditer(data):
                if match.start() < position < match.end():
                    return match.end()
                if match.start() >= position:
                    break
        return position

    def redact_object(self, value: object) -> object:
        """Return a copy of a JSON-like value with every string and bytes value redacted.

        Mappings become `dict` objects, with keys redacted too, and lists and tuples become
        `list` objects; other values, such as numbers and booleans, are returned unchanged.
        """
        if isinstance(value, str):
            return self.redact_text(value)
        if isinstance(value, bytes):
            return self.redact_bytes(value)
        if isinstance(value, Mapping):
            return {self.redact_object(key): self.redact_object(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [self.redact_object(item) for item in value]
        return value

    def line_sink(
        self, write: Callable[[bytes], object], *, max_line_bytes: int = DEFAULT_MAX_LINE_BYTES
    ) -> RedactingLineSink:
        """Return a sink that redacts complete lines before passing them to `write`."""
        return RedactingLineSink(self, write, max_line_bytes=max_line_bytes)


# ----------------------------------------------------------------------------------------------------
class RedactingLineSink:
    """A `ByteWriter` that redacts each complete line, and the final fragment on `close`.

    An incomplete line is held until its newline arrives, so a secret split across reads is
    still matched. A line longer than `max_line_bytes` is flushed early, except for a tail one
    byte shorter than the longest registered form: any match that starts in the flushed part
    then ends inside the buffer, and is redacted before it is written.

    Args:
        redactor: The run's redactor.
        write: Receives redacted bytes.
        max_line_bytes: How much of one line may be held before part of it is flushed.

    Raises:
        ValueError: `max_line_bytes` is not positive.
    """

    def __init__(
        self,
        redactor: Redactor,
        write: Callable[[bytes], object],
        *,
        max_line_bytes: int = DEFAULT_MAX_LINE_BYTES,
    ) -> None:
        if max_line_bytes <= 0:
            raise ValueError("max_line_bytes must be positive")
        self._redactor = redactor
        self._write = write
        self._max_line_bytes = max_line_bytes
        self._buffer = bytearray()
        self._closed = False

    def write(self, data: bytes) -> int:
        """Buffer `data` and pass on every line it completes; return `len(data)`."""
        if self._closed:
            raise ValueError("write to a closed redacting sink")
        self._buffer.extend(data)
        end = self._buffer.rfind(b"\n") + 1
        if end:
            self._emit(bytes(self._buffer[:end]))
            del self._buffer[:end]
        if len(self._buffer) > self._max_line_bytes:
            self._flush_long_line()
        return len(data)

    def close(self) -> None:
        """Redact and pass on the final fragment; later writes raise `ValueError`."""
        if self._closed:
            return
        self._closed = True
        if self._buffer:
            self._emit(bytes(self._buffer))
            self._buffer.clear()

    def _flush_long_line(self) -> None:
        """Pass on all of an over-long line except a tail that could start a secret."""
        held = bytes(self._buffer)
        cut = self._redactor.safe_cut(held, len(held) - self._redactor.longest_form_bytes + 1)
        if cut > 0:
            self._emit(held[:cut])
            del self._buffer[:cut]

    def _emit(self, data: bytes) -> None:
        """Redact `data` and pass it to the destination."""
        self._write(self._redactor.redact_bytes(data))
