"""Unit tests for typed NoCloud fault variants on seed media."""

from __future__ import annotations

import dataclasses
import hashlib
from pathlib import Path
from typing import Any

import pytest
import yaml
from coordinator_fakes import Harness
from pydantic import TypeAdapter, ValidationError
from test_seed import PUBLIC_KEY, USER_DATA, read_iso

from cloud_boot import seed as seed_module
from cloud_boot.errors import ErrorPhase, ExitCode
from cloud_boot.models import MAX_PAYLOAD_BYTES, BootPlan, NoCloudFault, SeedSpec
from cloud_boot.report import BootResult, fault_record
from cloud_boot.scenario import LoadedScenario
from cloud_boot.seed import (
    INVALID_SEED_CONTENT,
    MALFORMED_CLOUD_CONFIG_LINE,
    AppliedFault,
    SeedArtifact,
    SeedBuildError,
    build_seed,
)

VENDOR_DATA = "#cloud-config\nruncmd: [echo vendor]\n"
NETWORK_CONFIG = "version: 2\nethernets: {}\n"


def plan(fault: dict[str, Any] | None = None, **seed: Any) -> BootPlan:
    fields: dict[str, Any] = {
        "instance_id": "cloud-boot-fault-001",
        "local_hostname": "faulty",
        "user_data": {"inline": USER_DATA},
        "vendor_data": {"inline": VENDOR_DATA},
        "network_config": {"inline": NETWORK_CONFIG},
    }
    fields.update(seed)
    return BootPlan.model_validate({"name": "boot", "seed": fields, "fault": fault})


def build(tmp_path: Path, boot: BootPlan, run: str = "run") -> SeedArtifact:
    scenario_dir = tmp_path / "scenario"
    scenario_dir.mkdir(exist_ok=True)
    return build_seed(
        boot, ssh_public_key=PUBLIC_KEY, scenario_dir=scenario_dir, output_dir=tmp_path / run
    )


def iso_files(seed: SeedArtifact) -> dict[str, bytes]:
    label, files, joliet = read_iso(seed.path)
    assert label == "CIDATA"
    assert joliet == sorted(files)
    return files


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def normal(tmp_path: Path) -> dict[str, bytes]:
    """The seed files that the same plan produces without a fault."""
    return iso_files(build(tmp_path, plan(), run="normal"))


# ----------------------------------------------------------------------------------------------------
# Each fault, read back from the ISO


@pytest.mark.parametrize(
    ("target", "original"), [("user-data", USER_DATA), ("vendor-data", VENDOR_DATA)]
)
def test_malformed_cloud_config_keeps_the_header_and_breaks_the_yaml(
    tmp_path: Path, normal: dict[str, bytes], target: str, original: str
) -> None:
    seed = build(tmp_path, plan({"type": "malformed-cloud-config", "target": target}))

    files = iso_files(seed)
    assert files[target] == original.encode() + MALFORMED_CLOUD_CONFIG_LINE
    assert files[target].startswith(b"#cloud-config\n")
    with pytest.raises(yaml.YAMLError):
        yaml.safe_load(files[target])
    assert {name: data for name, data in files.items() if name != target} == {
        name: data for name, data in normal.items() if name != target
    }
    assert seed.fault == AppliedFault(
        type="malformed-cloud-config",
        target=target,
        parameters={},
        before_sha256=sha256(normal[target]),
        after_sha256=sha256(files[target]),
    )


def test_malformed_cloud_config_ends_an_unterminated_last_line_first(tmp_path: Path) -> None:
    boot = plan(
        {"type": "malformed-cloud-config", "target": "user-data"},
        user_data={"inline": "#cloud-config\nruncmd:\n  - |\n    echo hi"},
    )

    files = iso_files(build(tmp_path, boot))

    assert files["user-data"] == (
        b"#cloud-config\nruncmd:\n  - |\n    echo hi\n" + MALFORMED_CLOUD_CONFIG_LINE
    )
    with pytest.raises(yaml.YAMLError):
        yaml.safe_load(files["user-data"])


def test_malformed_cloud_config_reads_a_payload_file(tmp_path: Path) -> None:
    (tmp_path / "scenario").mkdir()
    (tmp_path / "scenario" / "user-data").write_bytes(USER_DATA.encode())
    boot = plan(
        {"type": "malformed-cloud-config", "target": "user-data"},
        user_data={"file": "user-data"},
    )

    files = iso_files(build(tmp_path, boot))

    assert files["user-data"] == USER_DATA.encode() + MALFORMED_CLOUD_CONFIG_LINE


def test_malformed_cloud_config_needs_a_cloud_config_target(tmp_path: Path) -> None:
    boot = plan(
        {"type": "malformed-cloud-config", "target": "user-data"},
        user_data={"inline": "#!/bin/sh\necho hi\n"},
    )

    with pytest.raises(SeedBuildError) as raised:
        build(tmp_path, boot)

    assert str(raised.value) == "malformed-cloud-config needs user-data to start with #cloud-config"
    assert raised.value.exit_code == ExitCode.PREPARATION
    assert raised.value.phase == ErrorPhase.PREPARATION
    assert not (tmp_path / "run").exists()


def test_missing_meta_data_leaves_only_the_payloads(tmp_path: Path, normal: dict[str, bytes]) -> None:
    seed = build(tmp_path, plan({"type": "missing-meta-data"}))

    files = iso_files(seed)
    assert sorted(files) == ["network-config", "user-data", "vendor-data"]
    assert [entry.name for entry in seed.files] == ["user-data", "vendor-data", "network-config"]
    assert seed.fault == AppliedFault(
        type="missing-meta-data",
        target="meta-data",
        parameters={},
        before_sha256=sha256(normal["meta-data"]),
        after_sha256=None,
    )


def test_empty_instance_id_changes_only_the_instance_id(
    tmp_path: Path, normal: dict[str, bytes]
) -> None:
    seed = build(tmp_path, plan({"type": "empty-instance-id"}))

    files = iso_files(seed)
    assert yaml.safe_load(files["meta-data"]) == {
        **yaml.safe_load(normal["meta-data"]),
        "instance-id": "",
    }
    assert files["meta-data"].startswith(b"instance-id: ''\n")
    assert list(yaml.safe_load(files["meta-data"])) == [
        "instance-id",
        "local-hostname",
        "public-keys",
    ]
    assert seed.fault is not None
    assert (seed.fault.target, seed.fault.after_sha256) == ("meta-data", sha256(files["meta-data"]))


@pytest.mark.parametrize("target", ["meta-data", "user-data", "vendor-data", "network-config"])
def test_invalid_seed_content_replaces_the_target_with_non_utf8_bytes(
    tmp_path: Path, normal: dict[str, bytes], target: str
) -> None:
    seed = build(tmp_path, plan({"type": "invalid-seed-content", "target": target}))

    files = iso_files(seed)
    assert files[target] == INVALID_SEED_CONTENT
    with pytest.raises(UnicodeDecodeError):
        files[target].decode("utf-8")
    assert sorted(files) == sorted(normal)
    assert seed.fault is not None
    assert seed.fault.before_sha256 == sha256(normal[target])
    assert seed.fault.after_sha256 == sha256(INVALID_SEED_CONTENT)


@pytest.mark.parametrize("extra", [1, 2, 63, 64, 65, 1000, 4097])
@pytest.mark.parametrize("payload", [USER_DATA, USER_DATA.rstrip("\n")])
def test_oversized_input_pads_to_the_exact_size_with_comments(
    tmp_path: Path, payload: str, extra: int
) -> None:
    original = payload.encode()
    size = len(original) + extra
    boot = plan(
        {"type": "oversized-input", "target": "user-data", "size_bytes": size},
        user_data={"inline": payload},
    )

    seed = build(tmp_path, boot)

    data = iso_files(seed)["user-data"]
    assert len(data) == size
    assert data.startswith(original)
    assert yaml.safe_load(data) == yaml.safe_load(original)
    padding = data[len(original) :].lstrip(b"\n")
    assert all(line == b"" or line.startswith(b"#") for line in padding.split(b"\n"))
    assert seed.fault is not None
    assert seed.fault.parameters == {"size_bytes": size}
    assert seed.fault.before_sha256 == sha256(original)
    assert seed.fault.after_sha256 == sha256(data)


def test_oversized_input_reaches_the_16_mib_cap(tmp_path: Path) -> None:
    boot = plan(
        {"type": "oversized-input", "target": "network-config", "size_bytes": MAX_PAYLOAD_BYTES}
    )

    data = iso_files(build(tmp_path, boot))["network-config"]

    assert len(data) == MAX_PAYLOAD_BYTES
    assert yaml.safe_load(data) == yaml.safe_load(NETWORK_CONFIG)


@pytest.mark.parametrize("delta", [0, -1])
def test_oversized_input_must_exceed_the_payload(tmp_path: Path, delta: int) -> None:
    size = len(USER_DATA.encode()) + delta
    boot = plan({"type": "oversized-input", "target": "user-data", "size_bytes": size})

    with pytest.raises(SeedBuildError) as raised:
        build(tmp_path, boot)

    assert str(raised.value) == (
        f"oversized-input size_bytes must exceed the {len(USER_DATA)}-byte user-data"
    )
    assert raised.value.context["size_bytes"] == size


def test_fault_bytes_and_digests_are_deterministic(tmp_path: Path) -> None:
    boots: list[dict[str, Any]] = [
        {"type": "malformed-cloud-config", "target": "user-data"},
        {"type": "missing-meta-data"},
        {"type": "empty-instance-id"},
        {"type": "invalid-seed-content", "target": "vendor-data"},
        {"type": "oversized-input", "target": "user-data", "size_bytes": 5000},
    ]
    for index, fault in enumerate(boots):
        first = build(tmp_path, plan(fault), run=f"a{index}")
        second = build(tmp_path, plan(fault), run=f"b{index}")

        assert iso_files(first) == iso_files(second)
        assert (first.files, first.fault) == (second.files, second.fault)


def test_a_fault_changes_only_the_boot_that_declares_it(
    tmp_path: Path, normal: dict[str, bytes]
) -> None:
    build(tmp_path, plan({"type": "missing-meta-data"}), run="faulted")

    later = build(tmp_path, plan(), run="later")

    assert later.fault is None
    assert iso_files(later) == normal


def test_a_fault_that_does_not_take_effect_stops_the_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(seed_module, "MALFORMED_CLOUD_CONFIG_LINE", b"still: valid\n")

    with pytest.raises(SeedBuildError, match="malformed-cloud-config did not take effect"):
        build(tmp_path, plan({"type": "malformed-cloud-config", "target": "user-data"}))

    assert not (tmp_path / "run" / "seed.iso").exists()


# ----------------------------------------------------------------------------------------------------
# Fault models


FAULTS: TypeAdapter[NoCloudFault] = TypeAdapter(NoCloudFault)


@pytest.mark.parametrize(
    "fault",
    [
        {"type": "corrupt-disk"},
        {"type": "malformed-cloud-config"},
        {"type": "malformed-cloud-config", "target": "meta-data"},
        {"type": "missing-meta-data", "target": "user-data"},
        {"type": "empty-instance-id", "value": "x"},
        {"type": "invalid-seed-content", "target": "seed.iso"},
        {"type": "oversized-input", "target": "user-data"},
        {"type": "oversized-input", "target": "meta-data", "size_bytes": 10},
        {"type": "oversized-input", "target": "user-data", "size_bytes": 0},
        {"type": "oversized-input", "target": "user-data", "size_bytes": MAX_PAYLOAD_BYTES + 1},
        {"type": "oversized-input", "target": "user-data", "size_bytes": "10"},
    ],
)
def test_rejects_unknown_or_incomplete_faults(fault: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        FAULTS.validate_python(fault)


@pytest.mark.parametrize(
    ("fault", "unset"),
    [
        ({"type": "malformed-cloud-config", "target": "vendor-data"}, "vendor_data"),
        ({"type": "invalid-seed-content", "target": "network-config"}, "network_config"),
        ({"type": "oversized-input", "target": "vendor-data", "size_bytes": 10}, "vendor_data"),
    ],
)
def test_rejects_a_fault_aimed_at_a_payload_the_seed_does_not_set(
    fault: dict[str, Any], unset: str
) -> None:
    seed = {"instance_id": "x", "user_data": {"inline": USER_DATA}}

    with pytest.raises(ValidationError, match=f"fault targets {fault['target']}, which the seed"):
        BootPlan.model_validate({"name": "boot", "seed": seed, "fault": fault})
    assert SeedSpec.model_validate(seed).model_dump()[unset] is None


# ----------------------------------------------------------------------------------------------------
# Report


def test_report_records_the_applied_fault(tmp_path: Path) -> None:
    seed = build(
        tmp_path, plan({"type": "oversized-input", "target": "user-data", "size_bytes": 900})
    )

    record = fault_record(seed)

    assert record is not None
    assert record.model_dump() == {
        "type": "oversized-input",
        "target": "user-data",
        "parameters": {"size_bytes": 900},
        "before_sha256": sha256(USER_DATA.encode()),
        "after_sha256": sha256(iso_files(seed)["user-data"]),
    }
    boot = BootResult(
        name="boot",
        index=1,
        instance_id="x",
        seed_digests={},
        fault=record,
        stop_reason=None,
        assertions=[],
    )
    assert boot.model_dump(mode="json")["fault"]["parameters"] == {"size_bytes": 900}


def test_report_has_no_fault_for_a_normal_seed(tmp_path: Path) -> None:
    assert fault_record(build(tmp_path, plan())) is None


def test_run_report_carries_the_boots_fault(tmp_path: Path, scenario: LoadedScenario) -> None:
    harness = Harness(tmp_path)
    applied = AppliedFault("missing-meta-data", "meta-data", {}, "b" * 64, None)
    fake_build = harness.build_seed

    def build_with_fault(*args: Any) -> SeedArtifact:
        return dataclasses.replace(fake_build(*args), fault=applied)

    harness.build_seed = build_with_fault  # type: ignore[method-assign, assignment]

    harness.run(scenario)

    assert harness.report()["boots"][0]["fault"] == {
        "type": "missing-meta-data",
        "target": "meta-data",
        "parameters": {},
        "before_sha256": "b" * 64,
        "after_sha256": None,
    }
