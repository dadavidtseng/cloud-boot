# ----------------------------------------------------------------------------------------------------
# models.py
# ----------------------------------------------------------------------------------------------------

"""The scenario and configuration schemas, as Pydantic models.

These models only describe and validate data; `scenario.py` reads the YAML and payload files,
and `config.py` reads the TOML configuration files. Every field uses a strict type, so a value
of the wrong type is rejected instead of coerced: YAML and Pydantic would otherwise silently
turn `"2"` into 2 or `yes` into True. `ScenarioV1` is the user-facing scenario schema and
`BootPlan` the normalized form the runner consumes; `ConfigFileV1` is one configuration file and
`ResolvedConfig` the merged result, with the source of every value.
"""

# ----------------------------------------------------------------------------------------------------
from __future__ import annotations

import ipaddress
from enum import StrEnum
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Annotated, Literal
from urllib.parse import urlsplit, urlunsplit

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    StrictBool,
    StrictInt,
    StrictStr,
    field_validator,
    model_validator,
)

# ----------------------------------------------------------------------------------------------------
__all__ = [
    "MAX_BOOTS",
    "MAX_COMMAND_SCRIPT_BYTES",
    "MAX_PAYLOAD_BYTES",
    "SHORTHAND_BOOT_NAME",
    "AssertionSpec",
    "BootPlan",
    "CloudInitStatusAssertion",
    "CommandAssertion",
    "ConfigFileV1",
    "ConfigSource",
    "DatasourceAssertion",
    "DirectoryAssertion",
    "DnsAssertion",
    "EmptyInstanceId",
    "FileAssertion",
    "ImageSpec",
    "InvalidSeedContent",
    "MalformedCloudConfig",
    "MissingMetaData",
    "NetworkInterfaceAssertion",
    "NetworkMode",
    "NoCloudFault",
    "OversizedInput",
    "PackageInstalledAssertion",
    "PayloadSpec",
    "ResolvedConfig",
    "ResourceSpec",
    "RouteAssertion",
    "ScenarioV1",
    "SeedSpec",
    "ServiceAssertion",
    "StageAssertion",
    "UserAssertion",
]

# Names that may end up in paths, QEMU arguments, or reports, such as scenario, boot, and
# assertion IDs: 1-64 characters, starting with a lowercase letter or digit, then only lowercase
# letters, digits, dots, underscores, or hyphens.
type Identifier = Annotated[
    StrictStr,
    Field(min_length=1, max_length=64, pattern=r"^[a-z0-9][a-z0-9._-]*$"),
]

# A scenario runs at most this many boots; each one is a full guest boot.
MAX_BOOTS = 10
# The largest payload a seed may carry, and the cap on `oversized-input`.
MAX_PAYLOAD_BYTES = 16 * 1024 * 1024
# The name the single-boot shorthand gives its one boot.
SHORTHAND_BOOT_NAME = "boot"

# The largest command assertion script, as UTF-8; it travels as one SSH argument.
MAX_COMMAND_SCRIPT_BYTES = 16 * 1024

# The whole run's time limit: 1 second to 1 hour. Assertions have their own, shorter limit.
type PositiveTimeout = Annotated[StrictInt, Field(ge=1, le=3600)]
# Guest hardware limits, shared by scenarios and configuration so both reject the same values.
type CpuCount = Annotated[StrictInt, Field(ge=1, le=16)]
type MemoryMiB = Annotated[StrictInt, Field(ge=512, le=32768)]

# The guest's network mode, shared with the VM backend so both change together. `nat` lets
# the guest reach outside networks; `restricted` isolates it, keeping DHCP and the SSH forward.
type NetworkMode = Literal["nat", "restricted"]

# A DNS host name (RFC 1123): dot-separated labels of 1-63 letters, digits, or hyphens, each
# starting and ending with a letter or digit. The 253-character total is checked separately.
_HOSTNAME_LABEL = r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?"
_HOSTNAME_PATTERN = rf"^{_HOSTNAME_LABEL}(?:\.{_HOSTNAME_LABEL})*$"

# A user or group name as Debian's adduser accepts it by default: a lowercase letter or
# underscore, then lowercase letters, digits, underscores, or hyphens.
type PosixName = Annotated[
    StrictStr, Field(min_length=1, max_length=32, pattern=r"^[a-z_][a-z0-9_-]*$")
]


# ----------------------------------------------------------------------------------------------------
class StrictModel(BaseModel):
    """Base for every scenario model: unknown keys rejected, frozen, defaults validated.

    `extra="forbid"` turns a misspelled key such as `timeout_second` into an error instead of a
    silently ignored setting.
    `frozen=True` keeps a validated scenario from changing while it is passed between components.
    `validate_default=True` checks defaults against the same constraints as user values.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, validate_default=True)


# ----------------------------------------------------------------------------------------------------
class ImageSpec(StrictModel):
    """Which Ubuntu cloud image to boot; only the official Noble amd64 server image for now.

    Each field allows a single value today, so the schema already has a place for future
    releases and architectures: widening a `Literal` keeps existing scenario files valid. The
    fields form the image file name, such as `noble-server-cloudimg-amd64.img`, and `source`
    is reserved for non-official images. `ImageStore` re-checks the values, since it can be
    called without going through scenario validation.
    """

    release: Literal["noble"] = "noble"
    architecture: Literal["amd64"] = "amd64"
    variant: Literal["server-cloudimg"] = "server-cloudimg"
    source: Literal["official"] = "official"


# ----------------------------------------------------------------------------------------------------
class ResourceSpec(StrictModel):
    """Virtual hardware for the guest, each value bounded to catch typos before QEMU sees them.

    `cpus` and `memory_mib` are passed to QEMU as the virtual CPU count (`-smp`) and memory size
    in MiB (`-m`). `disk_gib` is the virtual size of the qcow2 overlay, which is sparse, so it
    costs host space only as the guest writes. Its minimum of 4 sits just above the 3.5 GiB
    virtual size of the Noble cloud image, which an overlay must not be smaller than.
    """

    cpus: CpuCount = 2
    memory_mib: MemoryMiB = 2048
    disk_gib: Annotated[StrictInt, Field(ge=4, le=128)] = 8


# ----------------------------------------------------------------------------------------------------
def _validate_relative_file(value: str) -> str:
    """Validate that a payload path stays inside the scenario directory.

    The path is checked as both a POSIX path and a Windows path, so a scenario is rejected if either
    platform would read it as absolute or as escaping the directory. This text-only check is the
    first of three: `cloud_boot.scenario._validate_payload_containment` resolves symlinks when the
    scenario loads, and `cloud_boot.seed._read_payload_file` checks again when the file is read,
    since it may have changed in between.

    Args:
        value: A file path from the scenario, relative to the scenario file's directory.

    Returns:
        The unchanged `value` when it is a safe relative path.

    Raises:
        ValueError: If `value` is empty, contains a NUL byte, is absolute, or contains a `..`
            component.
    """
    # NUL bytes truncate paths at the OS level and make open() raise.
    if "\x00" in value:
        raise ValueError("file path must not contain a NUL byte")
    if not value:
        raise ValueError("file path must not be empty")

    # Parse both ways: "C:\x" is relative in POSIX, and "..\x" only shows ".." in Windows.
    posix_path = PurePosixPath(value)
    windows_path = PureWindowsPath(value)

    if posix_path.is_absolute() or windows_path.is_absolute():
        raise ValueError("file path must be relative to the scenario directory")
    if ".." in posix_path.parts or ".." in windows_path.parts:
        raise ValueError("file path must not traverse outside the scenario directory")
    return value


# ----------------------------------------------------------------------------------------------------
class PayloadSpec(StrictModel):
    """One cloud-init input (user-data, vendor-data, or network-config), inline or from a file.

    Exactly one of `inline` and `file` must be set. Inline text is encoded as UTF-8; a file's
    bytes are passed through unchanged, so they reach cloud-init exactly as written. `file` is
    relative to the scenario file's directory and must stay inside it. Either way, a payload is
    limited to `MAX_PAYLOAD_BYTES` (16 MiB).

    Only `inline` text may use `${secret:NAME}` references, which the loader expands; a file's
    bytes are never changed, so a file that needs a secret must be made inline.
    """

    model_config = ConfigDict(
        json_schema_extra={"oneOf": [{"required": ["inline"]}, {"required": ["file"]}]}
    )

    inline: StrictStr | None = None
    file: StrictStr | None = None

    @field_validator("file")
    @classmethod
    def validate_file(cls, value: str | None) -> str | None:
        """Reject absolute or traversing file paths when a source is provided."""
        return None if value is None else _validate_relative_file(value)

    @model_validator(mode="after")
    def require_one_source(self) -> PayloadSpec:
        """Raise ValueError unless exactly one payload source is provided."""
        # True when both are missing or both are set; exactly one is required.
        if (self.inline is None) == (self.file is None):
            raise ValueError("exactly one of 'inline' or 'file' is required")
        return self


# ----------------------------------------------------------------------------------------------------
class SeedSpec(StrictModel):
    """What goes on the NoCloud seed disk that cloud-init reads at boot.

    cloud-boot writes `meta-data` itself from `instance_id`, `local_hostname`, and the run's SSH
    public key, so the run's own key is always installed. `user_data` is required. A missing
    `vendor_data` becomes an empty file, which cloud-init reads as no vendor configuration, and
    a missing `network_config` leaves the file off the disk, so cloud-init applies its default
    networking.

    `instance_id` is how cloud-init tells instances apart: modules that run once per instance
    run again only when it changes. `local_hostname` must be a valid DNS name.
    """

    instance_id: Annotated[StrictStr, Field(min_length=1, max_length=128)]
    local_hostname: (
        Annotated[
            StrictStr,
            Field(
                min_length=1,
                max_length=253,
                pattern=_HOSTNAME_PATTERN,
            ),
        ]
        | None
    ) = None
    user_data: PayloadSpec
    vendor_data: PayloadSpec | None = None
    network_config: PayloadSpec | None = None


# ----------------------------------------------------------------------------------------------------
class AssertionBase(StrictModel):
    """Fields every assertion has: its ID, whether it counts, and its own time limit.

    An assertion with `required: false` is still run and reported, but its failure does not fail
    the run. `timeout_seconds` bounds this one check on the guest; the run's own limit still
    applies.
    """

    id: Identifier
    required: StrictBool = True
    timeout_seconds: Annotated[StrictInt, Field(ge=1, le=300)] = 30


# ----------------------------------------------------------------------------------------------------
class CloudInitStatusAssertion(AssertionBase):
    """Require cloud-init to have finished cleanly: its extended status must be exactly `done`.

    A run that finished with warnings reports `degraded done` and fails this check. `expected`
    allows only `done` today; the field leaves room for other terminal states later.
    """

    type: Literal["cloud-init-status"]
    expected: Literal["done"] = "done"


# ----------------------------------------------------------------------------------------------------
def _validate_guest_path(value: str) -> str:
    """Require an absolute guest path without NUL bytes or `..` components.

    Rejecting `..` keeps the reported path the one that was checked. It is not a security
    boundary: checks run with sudo and may read any guest file.
    """
    path = PurePosixPath(value)

    if "\x00" in value:
        raise ValueError("guest path must not contain a NUL byte")
    if not path.is_absolute():
        raise ValueError("guest path must be absolute")
    if ".." in path.parts:
        raise ValueError("guest path must not contain parent traversal")
    return value


# An absolute path in the guest; see `_validate_guest_path`.
type GuestPath = Annotated[StrictStr, AfterValidator(_validate_guest_path)]


# ----------------------------------------------------------------------------------------------------
class FileAssertion(AssertionBase):
    """Require a guest file to exist, optionally containing some text, or to be absent.

    `content_contains` is a plain substring match on the file's bytes and only works for files up
    to `cloud_boot.assertions.MAX_FILE_CONTENT_BYTES` (512 KiB); a larger file fails the check.
    """

    type: Literal["file"]
    path: GuestPath
    exists: StrictBool = True
    content_contains: StrictStr | None = None

    @model_validator(mode="after")
    def validate_content_expectation(self) -> FileAssertion:
        """Reject content matching when the file is expected to be absent."""
        if not self.exists and self.content_contains is not None:
            raise ValueError("content_contains cannot be used when exists is false")
        return self


# ----------------------------------------------------------------------------------------------------
class PackageInstalledAssertion(AssertionBase):
    """Require a Debian package to be installed on the guest, as reported by dpkg.

    `name` follows Debian Policy: at least two characters of lowercase letters, digits, `+`, `-`,
    and `.`, starting with a letter or digit.
    """

    type: Literal["package-installed"]
    name: Annotated[
        StrictStr,
        Field(min_length=2, max_length=128, pattern=r"^[a-z0-9][a-z0-9+.-]*$"),
    ]


# ----------------------------------------------------------------------------------------------------
class DatasourceAssertion(AssertionBase):
    """Require cloud-init to have used a given datasource, as `cloud-init status` reports it.

    `expected` is compared case-insensitively, since cloud-init reports `nocloud` for the
    `NoCloud` datasource. A guest whose seed was not used reports `none` or nothing.
    """

    type: Literal["datasource"]
    expected: Annotated[StrictStr, Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9-]+$")] = (
        "nocloud"
    )


# ----------------------------------------------------------------------------------------------------
class StageAssertion(AssertionBase):
    """Require one cloud-init boot stage to have ended a certain way.

    The stages are the ones cloud-init records in `/run/cloud-init/status.json`. `done` means
    the stage finished without errors, `error` that it reported at least one error, and
    `not-run` that it never started, as when cloud-init found no datasource.
    """

    type: Literal["stage"]
    stage: Literal["init-local", "init", "modules-config", "modules-final"]
    expected: Literal["done", "error", "not-run"] = "done"


# ----------------------------------------------------------------------------------------------------
class DirectoryAssertion(AssertionBase):
    """Require a guest path to be a directory, or to be absent."""

    type: Literal["directory"]
    path: GuestPath
    exists: StrictBool = True


# ----------------------------------------------------------------------------------------------------
class UserAssertion(AssertionBase):
    """Require a guest user account to exist, optionally with a shell and group memberships.

    `groups` must each include the user, which may belong to others too. A user expected to be
    absent cannot also name a shell or groups.
    """

    type: Literal["user"]
    name: PosixName
    exists: StrictBool = True
    shell: GuestPath | None = None
    groups: list[PosixName] = Field(default_factory=list, max_length=32)

    @model_validator(mode="after")
    def validate_absent_user(self) -> UserAssertion:
        """Reject shell or group expectations for a user expected to be absent."""
        if not self.exists and (self.shell is not None or self.groups):
            raise ValueError("shell and groups cannot be used when exists is false")
        return self


# ----------------------------------------------------------------------------------------------------
class ServiceAssertion(AssertionBase):
    """Require a systemd unit to be in an active state, and optionally enabled or not.

    `name` is a unit name such as `ssh.service` or `ssh`; systemd adds `.service` when the
    suffix is missing. A unit systemd does not know fails the check.
    """

    type: Literal["service"]
    name: Annotated[
        StrictStr,
        Field(min_length=1, max_length=256, pattern=r"^[A-Za-z0-9_][A-Za-z0-9:_.@-]*$"),
    ]
    active: Literal["active", "inactive", "failed"] = "active"
    enabled: StrictBool | None = None


# ----------------------------------------------------------------------------------------------------
class CommandAssertion(AssertionBase):
    """Run a script in the guest and check its exit status and, optionally, its output.

    The script runs with `sh` as the SSH user (use `sudo -n` inside it for root), with stdin
    from `/dev/null`. It is passed to the guest as one argument, never through a host shell.
    `stdout_contains` and `stderr_contains` are plain substring matches. Output appears in the
    report only as a bounded, redacted tail.
    """

    type: Literal["command"]
    script: Annotated[StrictStr, Field(min_length=1, max_length=MAX_COMMAND_SCRIPT_BYTES)]
    exit_code: Annotated[StrictInt, Field(ge=0, le=255)] = 0
    stdout_contains: StrictStr | None = None
    stderr_contains: StrictStr | None = None

    @field_validator("script")
    @classmethod
    def validate_script(cls, value: str) -> str:
        """Reject NUL bytes, which no shell argument can carry, and oversized UTF-8."""
        if "\x00" in value:
            raise ValueError("script must not contain a NUL byte")
        if len(value.encode("utf-8")) > MAX_COMMAND_SCRIPT_BYTES:
            raise ValueError(f"script must be at most {MAX_COMMAND_SCRIPT_BYTES} bytes as UTF-8")
        return value


# ----------------------------------------------------------------------------------------------------
class NetworkInterfaceAssertion(AssertionBase):
    """Require a guest network interface to exist in a link state, optionally with an address.

    `state` is the kernel's operational state. `address` is an exact address with its prefix
    length, such as `10.0.2.15/24`; `network`, such as `10.0.2.0/24`, accepts any address
    inside it. Both may be IPv4 or IPv6.
    """

    type: Literal["network-interface"]
    interface: Annotated[
        StrictStr, Field(min_length=1, max_length=15, pattern=r"^[A-Za-z0-9][A-Za-z0-9_.:@-]*$")
    ]
    state: Literal["up", "down"] = "up"
    address: StrictStr | None = None
    network: StrictStr | None = None

    @field_validator("address")
    @classmethod
    def validate_address(cls, value: str | None) -> str | None:
        """Require an address with a prefix length, and normalize it."""
        if value is None:
            return None
        if "/" not in value:
            raise ValueError("address needs a prefix length, such as 10.0.2.15/24")
        return str(ipaddress.ip_interface(value))

    @field_validator("network")
    @classmethod
    def validate_network(cls, value: str | None) -> str | None:
        """Require a network without host bits, and normalize it."""
        return None if value is None else str(ipaddress.ip_network(value))


# ----------------------------------------------------------------------------------------------------
class DnsAssertion(AssertionBase):
    """Require a host name to resolve in the guest, optionally to an address, or not to resolve.

    Resolution uses the guest's own resolver configuration through `getent ahosts`, so
    `/etc/hosts` counts. `address` must be among the answers.
    """

    type: Literal["dns"]
    name: Annotated[StrictStr, Field(min_length=1, max_length=253, pattern=_HOSTNAME_PATTERN)]
    resolves: StrictBool = True
    address: StrictStr | None = None

    @field_validator("address")
    @classmethod
    def validate_address(cls, value: str | None) -> str | None:
        """Require an IP address, and normalize it."""
        return None if value is None else str(ipaddress.ip_address(value))

    @model_validator(mode="after")
    def validate_unresolved(self) -> DnsAssertion:
        """Reject an expected address for a name expected not to resolve."""
        if not self.resolves and self.address is not None:
            raise ValueError("address cannot be used when resolves is false")
        return self


# ----------------------------------------------------------------------------------------------------
class RouteAssertion(AssertionBase):
    """Require a route in the guest's main routing table.

    `destination` is `default` (the IPv4 default route), `default6`, or a network such as
    `10.0.2.0/24`. `via` and `dev` narrow the match to a gateway and an outgoing interface.
    """

    type: Literal["route"]
    destination: StrictStr
    via: StrictStr | None = None
    dev: (
        Annotated[
            StrictStr, Field(min_length=1, max_length=15, pattern=r"^[A-Za-z0-9][A-Za-z0-9_.:@-]*$")
        ]
        | None
    ) = None

    @field_validator("destination")
    @classmethod
    def validate_destination(cls, value: str) -> str:
        """Accept `default`, `default6`, or a network, normalized."""
        return value if value in ("default", "default6") else str(ipaddress.ip_network(value))

    @field_validator("via")
    @classmethod
    def validate_via(cls, value: str | None) -> str | None:
        """Require an IP address, and normalize it."""
        return None if value is None else str(ipaddress.ip_address(value))

    @property
    def family(self) -> Literal[4, 6]:
        """The IP version of the route, from its destination."""
        if self.destination == "default":
            return 4
        if self.destination == "default6":
            return 6
        return 6 if ipaddress.ip_network(self.destination).version == 6 else 4

    @model_validator(mode="after")
    def validate_family(self) -> RouteAssertion:
        """Reject a gateway of a different IP version than the destination."""
        if self.via is not None and ipaddress.ip_address(self.via).version != self.family:
            raise ValueError("via must be the same IP version as destination")
        return self


# ----------------------------------------------------------------------------------------------------
# One scenario assertion. Pydantic picks the class from the `type` field, so a mistake is
# reported against that one class instead of against every possible assertion type.
type AssertionSpec = Annotated[
    CloudInitStatusAssertion
    | DatasourceAssertion
    | StageAssertion
    | FileAssertion
    | DirectoryAssertion
    | UserAssertion
    | PackageInstalledAssertion
    | ServiceAssertion
    | CommandAssertion
    | NetworkInterfaceAssertion
    | DnsAssertion
    | RouteAssertion,
    Field(discriminator="type"),
]


# ----------------------------------------------------------------------------------------------------
class MalformedCloudConfig(StrictModel):
    """Make a `#cloud-config` payload fail to parse as YAML.

    The seed builder keeps the payload and appends a line with an unclosed flow sequence, so
    cloud-init sees its `#cloud-config` header but cannot parse the document. The target must
    start with `#cloud-config`; the builder checks, since a payload file is read only then.
    """

    type: Literal["malformed-cloud-config"]
    target: Literal["user-data", "vendor-data"]


# ----------------------------------------------------------------------------------------------------
class MissingMetaData(StrictModel):
    """Leave `meta-data` off the seed media.

    NoCloud needs `meta-data`, so cloud-init should not use the seed at all. The file also
    carries the run's SSH key, so the guest is not reachable over SSH in this boot.
    """

    type: Literal["missing-meta-data"]


# ----------------------------------------------------------------------------------------------------
class EmptyInstanceId(StrictModel):
    """Write `meta-data` with an empty `instance-id` instead of the seed's own.

    The rest of `meta-data`, including the run's SSH key, is unchanged.
    """

    type: Literal["empty-instance-id"]


# ----------------------------------------------------------------------------------------------------
class InvalidSeedContent(StrictModel):
    """Replace one seed file with bytes that are not UTF-8, so no YAML parser accepts them.

    The replacement is the fixed `cloud_boot.seed.INVALID_SEED_CONTENT`. Targeting `meta-data`
    also drops the run's SSH key.
    """

    type: Literal["invalid-seed-content"]
    target: Literal["meta-data", "user-data", "vendor-data", "network-config"]


# ----------------------------------------------------------------------------------------------------
class OversizedInput(StrictModel):
    """Pad a payload with YAML comment lines until it is exactly `size_bytes` long.

    Comments keep a valid document valid, so only its size changes. `size_bytes` is capped at
    `MAX_PAYLOAD_BYTES` (16 MiB) and must exceed the payload's own size, which the seed builder
    checks.
    """

    type: Literal["oversized-input"]
    target: Literal["user-data", "vendor-data", "network-config"]
    size_bytes: Annotated[StrictInt, Field(ge=1, le=MAX_PAYLOAD_BYTES)]


# ----------------------------------------------------------------------------------------------------
# One deliberate NoCloud fault for a boot. Faults are typed so that a malformed payload is the
# scenario's stated intent, not a mistake: the scenario itself stays valid, and the report says
# what was changed.
type NoCloudFault = Annotated[
    MalformedCloudConfig | MissingMetaData | EmptyInstanceId | InvalidSeedContent | OversizedInput,
    Field(discriminator="type"),
]


# ----------------------------------------------------------------------------------------------------
def _require_fault_target(seed: SeedSpec, fault: NoCloudFault | None) -> None:
    """Raise ValueError if `fault` targets a payload the seed does not set.

    `user-data` and `meta-data` always exist. `vendor-data` is written empty when not set, but
    a fault must name a payload the scenario wrote, so it must be set too.
    """
    target = getattr(fault, "target", None)
    if target in ("vendor-data", "network-config") and (
        getattr(seed, target.replace("-", "_")) is None
    ):
        raise ValueError(f"fault targets {target}, which the seed does not set")


# ----------------------------------------------------------------------------------------------------


class BootPlan(StrictModel):
    """One boot of the guest, in the normalized form every downstream component consumes.

    A scenario lists its boots under `boots`, or uses the single-boot shorthand, which
    `ScenarioV1.boot_plans` turns into one plan named `boot`. Each boot gets its own seed, exactly
    as written: nothing carries over from the previous boot except the guest disk. `name`
    names the boot's artifact directory, such as `boots/001-boot`, so names must be unique
    within a scenario.

    `fault` deliberately breaks this boot's seed media, and only this boot's; a fault that
    targets a payload must name one the seed sets.

    `wait_for_cloud_init` is reserved for multi-boot runs. Nothing reads it yet: the runner
    always waits for cloud-init, and the cloud-init status assertion decides what counts as
    success.
    """

    name: Identifier
    seed: SeedSpec
    fault: NoCloudFault | None = None
    wait_for_cloud_init: StrictBool = True
    assertions: list[AssertionSpec] = Field(default_factory=list, max_length=100)

    @field_validator("assertions")
    @classmethod
    def require_unique_assertion_ids(cls, value: list[AssertionSpec]) -> list[AssertionSpec]:
        """Reject repeated assertion IDs; reports identify each result by its ID."""
        return _require_unique_assertion_ids(value)

    @model_validator(mode="after")
    def require_fault_target(self) -> BootPlan:
        """Reject a fault aimed at a payload this boot's seed does not set."""
        _require_fault_target(self.seed, self.fault)
        return self


# ----------------------------------------------------------------------------------------------------
def _require_unique_assertion_ids(assertions: list[AssertionSpec]) -> list[AssertionSpec]:
    """Return `assertions` unchanged, or raise ValueError naming each repeated ID."""
    repeated = _repeated([assertion.id for assertion in assertions])
    if repeated:
        raise ValueError(f"assertion ids must be unique; repeated: {', '.join(repeated)}")
    return assertions


# ----------------------------------------------------------------------------------------------------
def _repeated(names: list[str]) -> list[str]:
    """Each name that appears more than once, in order of its first appearance."""
    seen: set[str] = set()
    repeated: dict[str, None] = {}
    for name in names:
        if name in seen:
            repeated[name] = None
        seen.add(name)
    return list(repeated)


# ----------------------------------------------------------------------------------------------------
class ScenarioV1(StrictModel):
    """A version 1 scenario file: the guest, its boots, and the checks to run after each boot.

    A scenario takes one of two forms, never both. The shorthand sets `seed` and `assertions`
    at the top level for the common single boot. The explicit form lists 1-10 named boots
    under `boots`, for scenarios that need guest disk state to survive a reboot, such as a
    changed instance ID. `boot_plans` turns either form into the same tuple of `BootPlan` objects,
    and nothing downstream sees which form was written.

    Attributes:
        scenario_version: Schema version; must be 1.
        name: Scenario identifier, also used as the QEMU VM name.
        description: Free text for readers; no code reads it.
        image: Which Ubuntu cloud image to boot (a VM disk image, not a container image).
        resources: Virtual CPU, memory, and disk for the guest.
        network_mode: Guest networking through QEMU user mode: `nat` (the default) lets the
            guest reach outside networks, as package installs need; `restricted` keeps only DHCP
            and the SSH forward, so the guest cannot reach the host or any outside network.
        timeout_seconds: Limit for the whole run: every boot, waiting for cloud-init, and
            assertions.
        seed: Shorthand form: contents of the NoCloud seed disk.
        fault: Shorthand form: a deliberate NoCloud fault applied to the seed disk.
        assertions: Shorthand form: checks run on the guest after cloud-init finishes. IDs must
            be unique.
        boots: Explicit form: the boots in order, with unique names.
    """

    # The schema states the one-form rule too, so editors that read it can flag a mix.
    model_config = ConfigDict(
        json_schema_extra={"oneOf": [{"required": ["seed"]}, {"required": ["boots"]}]}
    )

    scenario_version: Literal[1]
    name: Identifier
    description: Annotated[StrictStr, Field(max_length=4096)] | None = None
    image: ImageSpec = Field(default_factory=ImageSpec)
    resources: ResourceSpec = Field(default_factory=ResourceSpec)
    network_mode: NetworkMode = "nat"
    timeout_seconds: PositiveTimeout = 300
    seed: SeedSpec | None = None
    fault: NoCloudFault | None = None
    assertions: list[AssertionSpec] = Field(default_factory=list, max_length=100)
    boots: Annotated[list[BootPlan], Field(min_length=1, max_length=MAX_BOOTS)] | None = None

    @field_validator("assertions")
    @classmethod
    def require_unique_assertion_ids(cls, value: list[AssertionSpec]) -> list[AssertionSpec]:
        """Reject repeated assertion IDs; reports identify each result by its ID."""
        return _require_unique_assertion_ids(value)

    @field_validator("boots")
    @classmethod
    def require_unique_boot_names(cls, value: list[BootPlan] | None) -> list[BootPlan] | None:
        """Reject repeated boot names; each one names an artifact directory."""
        if value is not None:
            repeated = _repeated([boot.name for boot in value])
            if repeated:
                raise ValueError(f"boot names must be unique; repeated: {', '.join(repeated)}")
        return value

    @model_validator(mode="after")
    def require_one_form(self) -> ScenarioV1:
        """Require exactly one of the shorthand `seed` and the explicit `boots`.

        Top-level `fault` and `assertions` belong to the shorthand, so they cannot go with
        `boots` either, even as an empty list: each boot sets its own. A shorthand fault must
        target a payload the seed sets.
        """
        if self.boots is None:
            if self.seed is None:
                raise ValueError("exactly one of 'seed' or 'boots' is required")
            _require_fault_target(self.seed, self.fault)
            return self
        mixed = [
            repr(name) for name in ("seed", "fault", "assertions") if name in self.model_fields_set
        ]
        if mixed:
            names = mixed[0] if len(mixed) == 1 else f"{', '.join(mixed[:-1])} and {mixed[-1]}"
            raise ValueError(f"{names} cannot be used with 'boots'; set them in each boot instead")
        return self

    def boot_plans(self) -> tuple[BootPlan, ...]:
        """Return the boots to run, in order; the shorthand becomes one boot named `boot`.

        Raises:
            ValueError: If neither form is set, which validation prevents unless the model was
                built with `model_construct`.
        """
        if self.boots is not None:
            return tuple(self.boots)
        if self.seed is None:
            raise ValueError("scenario has neither 'seed' nor 'boots'")
        return (
            BootPlan(
                name=SHORTHAND_BOOT_NAME,
                seed=self.seed,
                fault=self.fault,
                assertions=self.assertions,
            ),
        )


# ----------------------------------------------------------------------------------------------------
def _require_https_url(value: str | None) -> str | None:
    """Accept only an `https://` URL with a host, and no query or fragment."""
    if value is None:
        return value
    parts = urlsplit(value)
    if parts.scheme != "https" or not parts.hostname or parts.query or parts.fragment:
        raise ValueError("must be an https:// URL with a host and no query or fragment")
    return value


# ----------------------------------------------------------------------------------------------------
class ConfigSource(StrEnum):
    """Where an effective configuration value came from, lowest precedence first.

    Values appear in `report.json`, so renaming one is a breaking change.

    Attributes:
        DEFAULT: Built into cloud-boot.
        USER: The user configuration file, `$XDG_CONFIG_HOME/cloud-boot/config.toml`.
        PROJECT: The nearest `cloud-boot.toml` above the scenario.
        SCENARIO: The scenario file itself.
        CLI: A command-line option.
    """

    DEFAULT = "default"
    USER = "user"
    PROJECT = "project"
    SCENARIO = "scenario"
    CLI = "cli"


# ----------------------------------------------------------------------------------------------------
class _ConfigSection(StrictModel):
    """Base for a configuration file section: every key optional, unset meaning "no opinion"."""


# ----------------------------------------------------------------------------------------------------
class ConfigPaths(_ConfigSection):
    """`[paths]`: where images are cached and where run directories are written.

    A relative path is relative to the directory of the file that sets it.
    """

    cache_dir: Annotated[StrictStr, Field(min_length=1)] | None = None
    artifact_dir: Annotated[StrictStr, Field(min_length=1)] | None = None


# ----------------------------------------------------------------------------------------------------
class ConfigQemu(_ConfigSection):
    """`[qemu]`: the emulator, and guest hardware for scenarios that do not set their own.

    `binary` is a command name looked up on `PATH`, or a path containing `/`.
    """

    binary: Annotated[StrictStr, Field(min_length=1)] | None = None
    memory_mib: MemoryMiB | None = None
    cpus: CpuCount | None = None


# ----------------------------------------------------------------------------------------------------
class ConfigTimeouts(_ConfigSection):
    """`[timeouts]`: the run limit for scenarios that do not set one, and the SSH wait.

    `ssh_seconds` caps how long the run waits for the guest to accept SSH, within the run limit.
    """

    run_seconds: PositiveTimeout | None = None
    ssh_seconds: PositiveTimeout | None = None


# ----------------------------------------------------------------------------------------------------
class ConfigImages(_ConfigSection):
    """`[images]`: where the Ubuntu image comes from, and the keyring that authenticates it."""

    base_url: Annotated[StrictStr, Field(min_length=1)] | None = None
    trusted_keyring: Annotated[StrictStr, Field(min_length=1)] | None = None

    _check_base_url = field_validator("base_url")(_require_https_url)


# ----------------------------------------------------------------------------------------------------
class ConfigFileV1(StrictModel):
    """One version 1 configuration file: a user `config.toml` or a project `cloud-boot.toml`.

    Every key except `config_version` is optional; a key that is left out takes its value from
    a lower-precedence source instead of erasing it.

    Attributes:
        config_version: Schema version; must be 1.
        paths: Cache and artifact directories.
        qemu: Emulator and default guest hardware.
        timeouts: Default run limit and the SSH wait.
        images: Image source and trusted keyring.
    """

    config_version: Literal[1]
    paths: ConfigPaths = Field(default_factory=ConfigPaths)
    qemu: ConfigQemu = Field(default_factory=ConfigQemu)
    timeouts: ConfigTimeouts = Field(default_factory=ConfigTimeouts)
    images: ConfigImages = Field(default_factory=ConfigImages)


# ----------------------------------------------------------------------------------------------------
class ResolvedConfig(StrictModel):
    """The effective configuration for one run, and the source of every value.

    Attributes:
        cache_dir: Where images are cached.
        artifact_dir: The directory that holds the run directories.
        qemu_binary: The QEMU system emulator: a command name or an absolute path.
        memory_mib: Guest memory for this run.
        cpus: Guest CPU count for this run.
        run_seconds: The run's time limit.
        ssh_seconds: How long to wait for SSH, within the run limit; `None` waits up to it.
        image_base_url: Directory holding the image, `SHA256SUMS`, and its signature.
        trusted_keyring: Keyring that authenticates `SHA256SUMS`.
        sources: For every field above, the source its value came from.
    """

    cache_dir: Path
    artifact_dir: Path
    qemu_binary: Annotated[StrictStr, Field(min_length=1)]
    memory_mib: MemoryMiB
    cpus: CpuCount
    run_seconds: PositiveTimeout
    ssh_seconds: PositiveTimeout | None
    image_base_url: Annotated[StrictStr, Field(min_length=1)]
    trusted_keyring: Path
    sources: dict[str, ConfigSource]

    _check_base_url = field_validator("image_base_url")(_require_https_url)

    def report_values(self) -> dict[str, dict[str, JsonValue]]:
        """Return every value with its source, as JSON-ready data that holds no credentials.

        A base URL with `user:password@` keeps its host but loses the credentials.
        """
        url = urlsplit(self.image_base_url)
        if url.username is not None or url.password is not None:
            host = url.hostname or ""
            netloc = f"{host}:{url.port}" if url.port else host
            safe_url = urlunsplit((url.scheme, netloc, url.path, "", ""))
        else:
            safe_url = self.image_base_url
        values = self.model_dump(mode="json", exclude={"sources"})
        values["image_base_url"] = safe_url
        return {
            name: {"value": value, "source": self.sources[name].value}
            for name, value in values.items()
        }
