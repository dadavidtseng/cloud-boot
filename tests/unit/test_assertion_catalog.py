"""Unit tests for the full guest assertion catalog added after Milestone 0."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from collections.abc import Sequence
from typing import Any

import pytest
from pydantic import TypeAdapter, ValidationError
from test_assertions import FakeClock, FakeTransport, guest

from cloud_boot.assertions import (
    CLOUD_INIT_STATUS_SCRIPT,
    COMMAND_SCRIPT,
    DNS_SCRIPT,
    FILE_SCRIPT,
    INTERFACE_SCRIPT,
    ROUTE_SCRIPT,
    SERVICE_SCRIPT,
    STAGE_SCRIPT,
    USER_SCRIPT,
    run_assertions,
)
from cloud_boot.models import MAX_COMMAND_SCRIPT_BYTES, AssertionSpec
from cloud_boot.process import CommandResult, ProcessTimeoutError
from cloud_boot.ssh import GuestResult, SshTransportError

SPECS: TypeAdapter[AssertionSpec] = TypeAdapter(AssertionSpec)


def make(type_name: str, **fields: Any) -> AssertionSpec:
    return SPECS.validate_python({"id": "check", "type": type_name, **fields})


def evaluate(assertion: AssertionSpec, *responses: GuestResult | Exception) -> Any:
    """Run one assertion against scripted responses; return its result and the transport."""
    transport = FakeTransport(list(responses))
    [result] = run_assertions([assertion], transport, boot="boot", clock=FakeClock())
    return result, transport


def status_json(**stages: dict[str, Any] | None) -> bytes:
    done = {"start": 1.0, "finished": 2.0, "errors": [], "recoverable_errors": {}}
    names = ("init-local", "init", "modules-config", "modules-final")
    v1: dict[str, Any] = dict.fromkeys(names, done)
    v1.update(stages)
    return b"present\n" + json.dumps({"v1": {"datasource": "nocloud", "stage": None, **v1}}).encode()


PASSWD = b"ubuntu:x:1000:1000:Ubuntu:/home/ubuntu:/bin/bash\nubuntu adm cdrom sudo\n"
UNIT = b"LoadState=loaded\nActiveState=active\nSubState=running\nUnitFileState=enabled\n"
LINK = [
    {
        "ifname": "ens3",
        "flags": ["BROADCAST", "MULTICAST", "UP", "LOWER_UP"],
        "operstate": "UP",
        "addr_info": [
            {"family": "inet", "local": "10.0.2.15", "prefixlen": 24},
            {"family": "inet6", "local": "fec0::5054:ff:fe12:3456", "prefixlen": 64},
        ],
    }
]
AHOSTS = b"10.0.2.3        STREAM localhost\n10.0.2.3        DGRAM\n::1             STREAM\n"
ROUTES = [
    {"dst": "default", "gateway": "10.0.2.2", "dev": "ens3", "protocol": "dhcp"},
    {"dst": "10.0.2.0/24", "dev": "ens3", "prefsrc": "10.0.2.15"},
    {"dst": "10.0.2.2", "dev": "ens3"},
]


def link(**changes: Any) -> bytes:
    return b"present\n" + json.dumps([{**LINK[0], **changes}]).encode()


def command_output(status: int, stdout: bytes = b"", stderr: bytes = b"") -> GuestResult:
    """What the command wrapper prints: the script's output, then its status on stderr."""
    return guest(stdout=stdout, stderr=stderr + f"\ncloud-boot-command-status {status}\n".encode())


# ----------------------------------------------------------------------------------------------------
# Every type: one passing case, which also pins the script, arguments, and evidence


PASSING: list[tuple[str, dict[str, Any], GuestResult, str, tuple[str, ...], Any]] = [
    (
        "datasource",
        {},
        guest(stdout=json.dumps({"status": "done", "datasource": "nocloud"}).encode()),
        CLOUD_INIT_STATUS_SCRIPT,
        (),
        {"datasource": "nocloud"},
    ),
    (
        "stage",
        {"stage": "modules-final"},
        guest(stdout=status_json()),
        STAGE_SCRIPT,
        (),
        {"state": "done", "errors": 0},
    ),
    (
        "directory",
        {"path": "/etc/cloud"},
        guest(stdout=b"directory\n"),
        FILE_SCRIPT,
        ("/etc/cloud", "", "0"),
        {"exists": True, "type": "directory"},
    ),
    (
        "user",
        {"name": "ubuntu", "shell": "/bin/bash", "groups": ["sudo", "adm"]},
        guest(stdout=PASSWD),
        USER_SCRIPT,
        ("ubuntu",),
        {
            "exists": True,
            "uid": 1000,
            "shell": "/bin/bash",
            "groups": ["ubuntu", "adm", "cdrom", "sudo"],
        },
    ),
    (
        "service",
        {"name": "ssh.service", "enabled": True},
        guest(stdout=UNIT),
        SERVICE_SCRIPT,
        ("ssh.service",),
        {
            "load_state": "loaded",
            "active_state": "active",
            "sub_state": "running",
            "unit_file_state": "enabled",
        },
    ),
    (
        "command",
        {"script": "echo hello", "stdout_contains": "hell"},
        command_output(0, stdout=b"hello\n"),
        COMMAND_SCRIPT,
        ("echo hello",),
        {
            "exit_code": 0,
            "stdout_tail": "hello\n",
            "stderr_tail": "",
            "stdout_contains": True,
            "stderr_contains": None,
        },
    ),
    (
        "network-interface",
        {"interface": "ens3", "address": "10.0.2.15/24", "network": "fec0::/64"},
        guest(stdout=link()),
        INTERFACE_SCRIPT,
        ("ens3",),
        {
            "exists": True,
            "state": "up",
            "operstate": "UP",
            "addresses": ["10.0.2.15/24", "fec0::5054:ff:fe12:3456/64"],
        },
    ),
    (
        "dns",
        {"name": "localhost", "address": "::1"},
        guest(stdout=AHOSTS),
        DNS_SCRIPT,
        ("localhost",),
        {"resolves": True, "addresses": ["10.0.2.3", "::1"]},
    ),
    (
        "route",
        {"destination": "default", "via": "10.0.2.2", "dev": "ens3"},
        guest(stdout=json.dumps(ROUTES).encode()),
        ROUTE_SCRIPT,
        ("-4",),
        {
            "routes": [
                {"destination": "default", "via": "10.0.2.2", "dev": "ens3"},
                {"destination": "10.0.2.0/24", "via": None, "dev": "ens3"},
                {"destination": "10.0.2.2/32", "via": None, "dev": "ens3"},
            ],
            "matched": True,
        },
    ),
]


@pytest.mark.parametrize(
    ("type_name", "fields", "response", "script", "args", "observed"),
    PASSING,
    ids=[case[0] for case in PASSING],
)
def test_each_type_passes_with_stable_evidence(
    type_name: str,
    fields: dict[str, Any],
    response: GuestResult,
    script: str,
    args: tuple[str, ...],
    observed: Any,
) -> None:
    result, transport = evaluate(make(type_name, timeout_seconds=7, **fields), response)

    assert (result.status, result.observed) == ("passed", observed), result.reason
    assert transport.calls == [(script, args, 7)]
    assert result.type == type_name
    assert result.command is not None


# ----------------------------------------------------------------------------------------------------
# Failing cases


FAILING: list[tuple[str, dict[str, Any], GuestResult, str]] = [
    (
        "datasource",
        {},
        guest(stdout=b'{"datasource": ""}'),
        "cloud-init used no datasource, expected nocloud",
    ),
    (
        "datasource",
        {"expected": "ec2"},
        guest(stdout=b'{"datasource": "nocloud"}'),
        "cloud-init used nocloud, expected ec2",
    ),
    (
        "stage",
        {"stage": "init"},
        guest(stdout=status_json(init={"start": 1.0, "finished": 2.0, "errors": ["boom"]})),
        "stage init is error, expected done",
    ),
    (
        "stage",
        {"stage": "init", "expected": "error"},
        guest(stdout=status_json(init={"start": 1.0, "finished": None, "errors": []})),
        "stage init is running, expected error",
    ),
    ("stage", {"stage": "init"}, guest(stdout=b"missing\n"), "stage init is not-run, expected done"),
    ("directory", {"path": "/srv"}, guest(stdout=b"missing\n"), "/srv does not exist"),
    ("directory", {"path": "/srv"}, guest(stdout=b"file 3\n"), "/srv is a file, not a directory"),
    ("directory", {"path": "/srv", "exists": False}, guest(stdout=b"directory\n"), "/srv exists"),
    ("user", {"name": "alice"}, guest(stdout=b"missing\n"), "user alice does not exist"),
    ("user", {"name": "ubuntu", "exists": False}, guest(stdout=PASSWD), "user ubuntu exists"),
    (
        "user",
        {"name": "ubuntu", "shell": "/bin/sh"},
        guest(stdout=PASSWD),
        "user ubuntu has shell /bin/bash, expected /bin/sh",
    ),
    (
        "user",
        {"name": "ubuntu", "groups": ["docker", "sudo", "lxd"]},
        guest(stdout=PASSWD),
        "user ubuntu is not in group(s) docker, lxd",
    ),
    (
        "service",
        {"name": "nope"},
        guest(stdout=b"LoadState=not-found\nActiveState=inactive\nSubState=dead\nUnitFileState=\n"),
        "unit nope does not exist",
    ),
    (
        "service",
        {"name": "ssh", "active": "inactive"},
        guest(stdout=UNIT),
        "unit ssh is active, expected inactive",
    ),
    (
        "service",
        {"name": "ssh", "enabled": False},
        guest(stdout=UNIT),
        "unit ssh is enabled, expected not enabled",
    ),
    (
        "service",
        {"name": "ssh", "enabled": True},
        guest(stdout=UNIT.replace(b"=enabled", b"=static")),
        "unit ssh is static, expected enabled",
    ),
    ("command", {"script": "false"}, command_output(1), "exited 1, expected 0"),
    (
        "command",
        {"script": "x", "exit_code": 3, "stdout_contains": "a", "stderr_contains": "b"},
        command_output(0, stdout=b"z", stderr=b"y"),
        (
            "exited 0, expected 3; stdout does not contain the expected text; "
            "stderr does not contain the expected text"
        ),
    ),
    (
        "network-interface",
        {"interface": "ens4"},
        guest(stdout=b"missing\n"),
        "interface ens4 does not exist",
    ),
    (
        "network-interface",
        {"interface": "ens3"},
        guest(stdout=link(operstate="DOWN")),
        "interface ens3 is down, expected up",
    ),
    (
        "network-interface",
        {"interface": "ens3", "state": "down"},
        guest(stdout=link()),
        "interface ens3 is up, expected down",
    ),
    (
        "network-interface",
        {"interface": "ens3", "address": "10.0.2.15/16"},
        guest(stdout=link()),
        "interface ens3 does not have 10.0.2.15/16",
    ),
    (
        "network-interface",
        {"interface": "ens3", "network": "192.168.0.0/16"},
        guest(stdout=link()),
        "interface ens3 has no address in 192.168.0.0/16",
    ),
    ("dns", {"name": "example.invalid"}, guest(), "example.invalid does not resolve"),
    (
        "dns",
        {"name": "localhost", "address": "127.0.0.1"},
        guest(stdout=AHOSTS),
        "localhost does not resolve to 127.0.0.1",
    ),
    ("dns", {"name": "localhost", "resolves": False}, guest(stdout=AHOSTS), "localhost resolves"),
    (
        "route",
        {"destination": "default", "via": "10.0.2.1"},
        guest(stdout=json.dumps(ROUTES).encode()),
        "no route default via 10.0.2.1",
    ),
    ("route", {"destination": "192.168.1.0/24"}, guest(stdout=b"[]"), "no route 192.168.1.0/24"),
]


@pytest.mark.parametrize(("type_name", "fields", "response", "reason"), FAILING)
def test_mismatches_fail_with_a_precise_reason(
    type_name: str, fields: dict[str, Any], response: GuestResult, reason: str
) -> None:
    result, _ = evaluate(make(type_name, **fields), response)

    assert (result.status, result.reason) == ("failed", reason)
    assert result.observed is not None


@pytest.mark.parametrize(
    ("type_name", "fields", "stdout", "status"),
    [
        ("directory", {"path": "/srv", "exists": False}, b"missing\n", "passed"),
        ("user", {"name": "alice", "exists": False}, b"missing\n", "passed"),
        ("dns", {"name": "example.invalid", "resolves": False}, b"", "passed"),
        ("stage", {"stage": "init", "expected": "not-run"}, b"missing\n", "passed"),
        (
            "network-interface",
            {"interface": "lo"},
            link(ifname="lo", operstate="UNKNOWN", flags=["LOOPBACK", "UP", "LOWER_UP"]),
            "passed",
        ),
        ("network-interface", {"interface": "lo"}, link(operstate="UNKNOWN", flags=["UP"]), "failed"),
        (
            "service",
            {"name": "ssh", "enabled": True},
            UNIT.replace(b"=enabled", b"=enabled-runtime"),
            "passed",
        ),
        ("route", {"destination": "10.0.2.2/32"}, json.dumps(ROUTES).encode(), "passed"),
        (
            "route",
            {"destination": "default6"},
            json.dumps([{"dst": "default", "dev": "ens3"}]).encode(),
            "passed",
        ),
    ],
)
def test_absence_and_edge_states(
    type_name: str, fields: dict[str, Any], stdout: bytes, status: str
) -> None:
    result, _ = evaluate(make(type_name, **fields), guest(stdout=stdout))

    assert result.status == status, result.reason


def test_route_family_follows_the_destination() -> None:
    _, transport = evaluate(make("route", destination="fec0::/64"), guest(stdout=b"[]"))

    assert transport.calls[0][1] == ("-6",)


def test_command_status_comes_from_the_wrapper_even_for_255() -> None:
    result, _ = evaluate(
        make("command", script="exit 255", exit_code=255),
        command_output(255, stderr=b"warning\n"),
    )

    assert result.status == "passed"
    assert result.observed["stderr_tail"] == "warning\n"


def test_command_reference_names_the_script_by_digest() -> None:
    script = "cat /etc/hostname"
    result, _ = evaluate(make("command", script=script), command_output(0))

    assert result.command.model_dump() == {
        "script": "command",
        "args": (f"sha256:{hashlib.sha256(script.encode()).hexdigest()}",),
    }
    assert result.expected == {
        "script": script,
        "exit_code": 0,
        "stdout_contains": None,
        "stderr_contains": None,
    }


def test_command_output_is_reported_as_a_bounded_tail() -> None:
    result, _ = evaluate(
        make("command", script="yes", stdout_contains="missing"),
        GuestResult(
            exit_status=0,
            stdout=b"y\n" * 4000,
            stderr=b"\ncloud-boot-command-status 0\n",
            duration_seconds=1.0,
            stdout_dropped_bytes=10,
        ),
    )

    assert len(result.observed["stdout_tail"]) == 4096
    assert result.reason == (
        "stdout does not contain the expected text "
        "(output was longer than the capture limit; only its end was checked)"
    )


# ----------------------------------------------------------------------------------------------------
# Malformed output, unobservable guests, timeouts, and transport loss, for every type


ALL_TYPES: list[tuple[str, dict[str, Any]]] = [
    ("datasource", {}),
    ("stage", {"stage": "init"}),
    ("directory", {"path": "/srv"}),
    ("user", {"name": "ubuntu"}),
    ("service", {"name": "ssh"}),
    ("command", {"script": "true"}),
    ("network-interface", {"interface": "ens3"}),
    ("dns", {"name": "localhost"}),
    ("route", {"destination": "default"}),
]
IDS = [case[0] for case in ALL_TYPES]

MALFORMED = {
    "datasource": b"not json",
    "stage": b"present\n{broken",
    "directory": b"\x00weird\n",
    "user": b"ubuntu:x:notanumber\n",
    "service": b"garbage\n",
    "command": b"",
    "network-interface": b"present\n[]",
    "dns": b"not-an-address STREAM x\n",
    "route": b'[{"dst": "nonsense"}]',
}


@pytest.mark.parametrize(("type_name", "fields"), ALL_TYPES, ids=IDS)
def test_malformed_guest_output_fails_without_crashing(
    type_name: str, fields: dict[str, Any]
) -> None:
    result, _ = evaluate(make(type_name, **fields), guest(stdout=MALFORMED[type_name]))

    assert result.status == "failed"
    assert result.observed == {"exit_status": 0}
    assert result.reason.startswith(("could not parse", "could not read"))


@pytest.mark.parametrize(
    ("type_name", "fields"), [c for c in ALL_TYPES if c[0] != "command"], ids=IDS[:5] + IDS[6:]
)
@pytest.mark.parametrize(
    ("exit_status", "reason"),
    [(3, "a guest tool needed to check"), (5, "could not"), (4, "sudo -n is not available")],
)
def test_unobservable_guests_fail_instead_of_passing(
    type_name: str, fields: dict[str, Any], exit_status: int, reason: str
) -> None:
    result, _ = evaluate(make(type_name, **fields), guest(exit_status, stderr=b"boom"))

    assert result.status == "failed"
    assert result.reason.startswith(reason)
    assert result.observed == {"exit_status": exit_status}


@pytest.mark.parametrize(("type_name", "fields"), ALL_TYPES, ids=IDS)
def test_a_timeout_fails_only_that_assertion(type_name: str, fields: dict[str, Any]) -> None:
    stopped = CommandResult(("ssh",), -15, b"", b"", 3.0, timed_out=True)

    result, transport = evaluate(
        make(type_name, timeout_seconds=3, **fields), ProcessTimeoutError(result=stopped)
    )

    assert result.status == "failed"
    assert "3-second timeout" in result.reason
    assert transport.calls[0][2] == 3


@pytest.mark.parametrize(("type_name", "fields"), ALL_TYPES, ids=IDS)
def test_transport_loss_blocks_this_and_later_assertions(
    type_name: str, fields: dict[str, Any]
) -> None:
    transport = FakeTransport([SshTransportError("SSH transport failed during guest command")])
    assertions = [make(type_name, **fields), make("dns", name="localhost")]

    results = run_assertions(assertions, transport, boot="boot", clock=FakeClock())

    assert [result.status for result in results] == ["blocked", "blocked"]
    assert len(transport.calls) == 1


# ----------------------------------------------------------------------------------------------------
# Models


@pytest.mark.parametrize(
    "fields",
    [
        {"type": "datasource", "expected": "No Cloud"},
        {"type": "stage", "stage": "modules"},
        {"type": "stage", "stage": "init", "expected": "ok"},
        {"type": "directory", "path": "relative/dir"},
        {"type": "directory", "path": "/a/../b"},
        {"type": "user", "name": "Root"},
        {"type": "user", "name": "a b"},
        {"type": "user", "name": "ubuntu", "exists": False, "groups": ["sudo"]},
        {"type": "user", "name": "ubuntu", "shell": "bash"},
        {"type": "service", "name": "-ssh"},
        {"type": "service", "name": "ssh; reboot"},
        {"type": "service", "name": "ssh", "active": "running"},
        {"type": "command", "script": ""},
        {"type": "command", "script": "a\x00b"},
        {"type": "command", "script": "é" * (MAX_COMMAND_SCRIPT_BYTES // 2 + 1)},
        {"type": "command", "script": "true", "exit_code": 256},
        {"type": "network-interface", "interface": "../eth0"},
        {"type": "network-interface", "interface": "a" * 16},
        {"type": "network-interface", "interface": "ens3", "address": "10.0.2.15"},
        {"type": "network-interface", "interface": "ens3", "network": "10.0.2.15/24"},
        {"type": "network-interface", "interface": "ens3", "state": "unknown"},
        {"type": "dns", "name": "bad_name"},
        {"type": "dns", "name": "x", "address": "999.1.1.1"},
        {"type": "dns", "name": "x", "resolves": False, "address": "10.0.0.1"},
        {"type": "route", "destination": "everywhere"},
        {"type": "route", "destination": "10.0.2.1/24"},
        {"type": "route", "destination": "default", "via": "fe80::1"},
        {"type": "route", "destination": "default", "dev": "a/b"},
    ],
)
def test_rejects_invalid_assertion_fields(fields: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        SPECS.validate_python({"id": "check", **fields})


def test_normalizes_addresses_and_networks() -> None:
    interface = make(
        "network-interface", interface="ens3", address="fec0:0::5/64", network="10.0.0.0/8"
    )
    dns = make("dns", name="localhost", address="0:0::1")
    route = make("route", destination="fec0:0::/64", via="fec0::1")

    assert (interface.address, interface.network) == ("fec0::5/64", "10.0.0.0/8")  # type: ignore[union-attr]
    assert dns.address == "::1"  # type: ignore[union-attr]
    assert route.destination == "fec0::/64"  # type: ignore[union-attr]


# ----------------------------------------------------------------------------------------------------
# The fixed scripts, run by a real local shell


class LocalTransport:
    """Runs scripts with the local `sh` exactly as the SSH transport runs them in the guest."""

    def execute(self, script: str, args: Sequence[str] = (), *, timeout: float = 10.0) -> GuestResult:
        completed = subprocess.run(
            ["sh", "-s", "--", *args],
            input=script.encode(),
            capture_output=True,
            timeout=timeout,
            check=False,
        )
        return guest(completed.returncode, completed.stdout, completed.stderr)


def run_locally(assertion: AssertionSpec) -> Any:
    [result] = run_assertions([assertion], LocalTransport(), boot="boot", clock=FakeClock())
    return result


@pytest.mark.parametrize(
    ("script", "exit_code", "stdout", "stderr"),
    [
        ("echo out; echo err >&2; exit 255", 255, "out\n", "err\n"),
        ("cat; echo after", 0, "after\n", ""),
        ("printf 'a %s' \"$0\"", 0, "a cloud-boot-command", ""),
        ("exit 7", 7, "", ""),
    ],
)
def test_command_wrapper_reports_status_and_isolates_stdin(
    script: str, exit_code: int, stdout: str, stderr: str
) -> None:
    result = run_locally(make("command", script=script, exit_code=exit_code))

    assert result.status == "passed", result.reason
    assert (result.observed["stdout_tail"], result.observed["stderr_tail"]) == (stdout, stderr)


@pytest.mark.skipif(shutil.which("getent") is None, reason="needs getent")
def test_user_and_dns_scripts_against_the_local_system() -> None:
    assert run_locally(make("user", name="root", groups=["root"])).status == "passed"
    assert run_locally(make("user", name="cloud-boot-no-user", exists=False)).status == "passed"
    assert run_locally(make("dns", name="localhost")).status == "passed"


@pytest.mark.skipif(shutil.which("ip") is None, reason="needs iproute2")
def test_interface_and_route_scripts_against_the_local_system() -> None:
    assert run_locally(make("network-interface", interface="lo", address="127.0.0.1/8")).status == (
        "passed"
    )
    missing = run_locally(make("network-interface", interface="cbnope0"))
    assert missing.reason == "interface cbnope0 does not exist"
    routes = run_locally(make("route", destination="203.0.113.0/24", dev="cbnope0"))
    assert routes.status == "failed"
    assert routes.reason == "no route 203.0.113.0/24 dev cbnope0"
    assert isinstance(routes.observed["routes"], list)
