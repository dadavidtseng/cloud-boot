# ----------------------------------------------------------------------------------------------------
# test_multiboot_schema.py
# ----------------------------------------------------------------------------------------------------

"""
Tests for multi-boot normalization, secret references, and scenario schema export.
"""

# ----------------------------------------------------------------------------------------------------
from __future__ import annotations

import io
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from cloud_boot.cli import main
from cloud_boot.coordinator import RunResult
from cloud_boot.errors import ExitCode
from cloud_boot.models import MAX_BOOTS, BootPlan, ScenarioV1
from cloud_boot.redact import REDACTED, Redactor
from cloud_boot.scenario import (
    JSON_SCHEMA_DIALECT,
    LoadedScenario,
    ScenarioValidationError,
    export_schema,
    load_scenario,
)

# ----------------------------------------------------------------------------------------------------
SHORTHAND = """\
scenario_version: 1
name: one-boot
seed:
  instance_id: cloud-boot-001
  user_data:
    inline: |
      #cloud-config
      {}
assertions:
  - id: cloud-init-done
    type: cloud-init-status
"""

EXPLICIT_SINGLE = """\
scenario_version: 1
name: one-boot
boots:
  - name: boot
    seed:
      instance_id: cloud-boot-001
      user_data:
        inline: |
          #cloud-config
          {}
    assertions:
      - id: cloud-init-done
        type: cloud-init-status
"""

# The design's multi-boot example.
MULTI_BOOT = """\
scenario_version: 1
name: instance-id-cache-boundary
image:
  release: noble
  architecture: amd64
boots:
  - name: first-boot
    seed:
      instance_id: cloud-boot-001
      local_hostname: first
      user_data:
        inline: |
          #cloud-config
          write_files:
            - path: /var/tmp/first-boot
              content: created
    assertions:
      - id: cloud-init-done
        type: cloud-init-status
        expected: done
      - id: marker-created
        type: file
        path: /var/tmp/first-boot
        exists: true
  - name: changed-instance
    seed:
      instance_id: cloud-boot-002
      local_hostname: second
      user_data:
        inline: |
          #cloud-config
          write_files:
            - path: /var/tmp/second-boot
              content: created
    assertions:
      - id: new-marker-created
        type: file
        path: /var/tmp/second-boot
        exists: true
"""

SECRET = "s3cret-token-value"


# ----------------------------------------------------------------------------------------------------
def write(tmp_path: Path, content: str, name: str = "scenario.yaml") -> Path:
    path = tmp_path / name
    path.write_text(content, encoding="utf-8")
    return path


def boots_document(count: int, *, name: str = "boot-{n}") -> str:
    boots = "".join(
        f"""\
  - name: {name.format(n=n)}
    seed:
      instance_id: id-{n}
      user_data: {{inline: "#cloud-config"}}
"""
        for n in range(count)
    )
    return (
        f"scenario_version: 1\nname: many\nboots:\n{boots}"
        if count
        else ("scenario_version: 1\nname: many\nboots: []\n")
    )


def issues(tmp_path: Path, content: str, **kwargs: Any) -> list[tuple[str, str]]:
    with pytest.raises(ScenarioValidationError) as raised:
        load_scenario(write(tmp_path, content), **kwargs)
    return [(issue.field, issue.message) for issue in raised.value.issues]


def with_inline(text: str) -> str:
    """The shorthand scenario with `text` as its user-data."""
    return SHORTHAND.replace("{}", text)


# ----------------------------------------------------------------------------------------------------
# Normalization


def test_both_forms_normalize_to_the_same_boot_plans(tmp_path: Path) -> None:
    shorthand = load_scenario(write(tmp_path, SHORTHAND, "a.yaml"))
    explicit = load_scenario(write(tmp_path, EXPLICIT_SINGLE, "b.yaml"))

    assert shorthand.boots == explicit.boots
    assert [boot.name for boot in shorthand.boots] == ["boot"]
    assert shorthand.scenario.boots is None
    assert explicit.scenario.seed is None


def test_explicit_boots_keep_their_order_and_their_own_seeds(tmp_path: Path) -> None:
    loaded = load_scenario(write(tmp_path, MULTI_BOOT))

    assert [boot.name for boot in loaded.boots] == ["first-boot", "changed-instance"]
    assert [boot.seed.instance_id for boot in loaded.boots] == ["cloud-boot-001", "cloud-boot-002"]
    assert [boot.seed.local_hostname for boot in loaded.boots] == ["first", "second"]
    assert [[a.id for a in boot.assertions] for boot in loaded.boots] == [
        ["cloud-init-done", "marker-created"],
        ["new-marker-created"],
    ]
    assert all(boot.wait_for_cloud_init for boot in loaded.boots)
    assert loaded.boots == loaded.scenario.boot_plans()


def test_boot_plans_rejects_a_model_built_without_validation() -> None:
    scenario = ScenarioV1.model_construct(scenario_version=1, name="x", seed=None, boots=None)

    with pytest.raises(ValueError, match="neither 'seed' nor 'boots'"):
        scenario.boot_plans()


@pytest.mark.parametrize("count", [1, MAX_BOOTS])
def test_accepts_between_one_and_ten_boots(tmp_path: Path, count: int) -> None:
    loaded = load_scenario(write(tmp_path, boots_document(count)))

    assert [boot.name for boot in loaded.boots] == [f"boot-{n}" for n in range(count)]


@pytest.mark.parametrize(
    ("count", "message"),
    [
        (0, "List should have at least 1 item after validation, not 0"),
        (MAX_BOOTS + 1, "List should have at most 10 items after validation, not 11"),
    ],
)
def test_rejects_boot_counts_outside_the_bounds(tmp_path: Path, count: int, message: str) -> None:
    assert issues(tmp_path, boots_document(count)) == [("$.boots", message)]


def test_rejects_repeated_boot_names_naming_each_once(tmp_path: Path) -> None:
    document = (
        boots_document(4, name="boot-{n}").replace("boot-2", "boot-0").replace("boot-3", "boot-0")
    )

    assert issues(tmp_path, document) == [
        ("$.boots", "Value error, boot names must be unique; repeated: boot-0")
    ]


@pytest.mark.parametrize(
    ("addition", "mixed"),
    [
        ("seed: {instance_id: x, user_data: {inline: x}}\n", "'seed'"),
        ("assertions: []\n", "'assertions'"),
        (
            "seed: {instance_id: x, user_data: {inline: x}}\nassertions: []\n",
            "'seed' and 'assertions'",
        ),
    ],
)
def test_rejects_mixing_the_shorthand_with_boots(tmp_path: Path, addition: str, mixed: str) -> None:
    assert issues(tmp_path, MULTI_BOOT + addition) == [
        ("$", f"Value error, {mixed} cannot be used with 'boots'; set them in each boot instead")
    ]


def test_requires_one_of_seed_or_boots(tmp_path: Path) -> None:
    assert issues(tmp_path, "scenario_version: 1\nname: empty\n") == [
        ("$", "Value error, exactly one of 'seed' or 'boots' is required")
    ]


def test_assertion_ids_are_unique_per_boot_not_per_scenario(tmp_path: Path) -> None:
    reused = MULTI_BOOT.replace("id: new-marker-created", "id: marker-created")
    assert len(load_scenario(write(tmp_path, reused, "ok.yaml")).boots) == 2

    repeated = MULTI_BOOT.replace("id: marker-created", "id: cloud-init-done")
    assert issues(tmp_path, repeated) == [
        (
            "$.boots[0].assertions",
            "Value error, assertion ids must be unique; repeated: cloud-init-done",
        )
    ]


def test_shorthand_names_repeated_assertion_ids_at_the_top_level(tmp_path: Path) -> None:
    document = SHORTHAND + "  - id: cloud-init-done\n    type: cloud-init-status\n"

    assert issues(tmp_path, document) == [
        ("$.assertions", "Value error, assertion ids must be unique; repeated: cloud-init-done")
    ]


@pytest.mark.parametrize(
    ("change", "field"),
    [
        (
            ("  - name: changed-instance\n", "  - name: changed-instance\n    colour: red\n"),
            "$.boots[1].colour",
        ),
        (("name: changed-instance", "name: Changed"), "$.boots[1].name"),
        (("instance_id: cloud-boot-002", "instance_id: ''"), "$.boots[1].seed.instance_id"),
        (
            ("type: file\n        path: /var/tmp/second-boot", "type: smtp\n        path: x"),
            "$.boots[1].assertions[0]",
        ),
    ],
)
def test_reports_invalid_boot_fields_at_their_location(
    tmp_path: Path, change: tuple[str, str], field: str
) -> None:
    found = issues(tmp_path, MULTI_BOOT.replace(*change))

    assert [location for location, _ in found] == [field]


def test_rejects_boots_that_are_not_a_list(tmp_path: Path) -> None:
    found = issues(tmp_path, "scenario_version: 1\nname: x\nboots: {name: boot}\n")

    assert found == [("$.boots", "Input should be a valid list")]


def test_keeps_each_boots_fault_with_that_boot(tmp_path: Path) -> None:
    document = MULTI_BOOT.replace(
        "  - name: changed-instance\n",
        "  - name: changed-instance\n    fault: {type: empty-instance-id}\n",
    )

    loaded = load_scenario(write(tmp_path, document))

    assert loaded.boots[0].fault is None
    assert loaded.boots[1].fault is not None
    assert loaded.boots[1].fault.type == "empty-instance-id"


def test_rejects_a_top_level_fault_with_boots(tmp_path: Path) -> None:
    assert issues(tmp_path, MULTI_BOOT + "fault: {type: missing-meta-data}\n") == [
        ("$", "Value error, 'fault' cannot be used with 'boots'; set them in each boot instead")
    ]


def test_resolves_each_boots_payload_files_from_the_scenario_directory(tmp_path: Path) -> None:
    (tmp_path / "payloads").mkdir()
    (tmp_path / "payloads" / "second.yaml").write_text("#cloud-config\n")
    document = MULTI_BOOT.replace(
        """        inline: |
          #cloud-config
          write_files:
            - path: /var/tmp/second-boot
              content: created
""",
        "        file: payloads/second.yaml\n",
    )

    loaded = load_scenario(write(tmp_path, document))

    assert loaded.boots[1].seed.user_data.file == "payloads/second.yaml"
    assert loaded.boots[0].seed.user_data.inline is not None


def test_reports_payload_file_problems_in_the_boot_that_names_them(tmp_path: Path) -> None:
    outside = tmp_path / "outside.yaml"
    outside.write_text("#cloud-config\n")
    scenario_dir = tmp_path / "scenario"
    scenario_dir.mkdir()
    (scenario_dir / "escape.yaml").symlink_to(outside)
    document = MULTI_BOOT.replace(
        "      local_hostname: first\n",
        "      local_hostname: first\n      vendor_data: {file: escape.yaml}\n",
    ).replace(
        "      local_hostname: second\n",
        "      local_hostname: second\n      network_config: {file: missing.yaml}\n",
    )

    assert issues(scenario_dir, document) == [
        ("$.boots[0].seed.vendor_data.file", "file path resolves outside the scenario directory"),
        ("$.boots[1].seed.network_config.file", "file does not exist or is not a regular file"),
    ]


# ----------------------------------------------------------------------------------------------------
# Secret references


def test_expands_secrets_in_inline_payloads_and_registers_them(tmp_path: Path) -> None:
    redactor = Redactor()
    environ = {"CLOUD_BOOT_SECRET_TOKEN": SECRET, "CLOUD_BOOT_SECRET_api_key": "key-1234567"}
    document = MULTI_BOOT.replace(
        "content: created\n    assertions:\n      - id: cloud-init-done",
        "content: ${secret:TOKEN}/${secret:api_key}\n      vendor_data:\n"
        "        inline: 'token: ${secret:TOKEN}'\n    assertions:\n      - id: cloud-init-done",
    )

    loaded = load_scenario(write(tmp_path, document), environ, redactor=redactor)

    first = loaded.boots[0].seed
    assert first.user_data.inline is not None
    assert f"content: {SECRET}/key-1234567\n" in first.user_data.inline
    assert first.vendor_data is not None
    assert first.vendor_data.inline == f"token: {SECRET}"
    assert redactor.redact_text(first.user_data.inline).count(REDACTED) == 2
    assert SECRET not in redactor.redact_text(first.vendor_data.inline)


def test_expands_a_secret_shared_by_alias_in_every_boot(tmp_path: Path) -> None:
    document = """\
scenario_version: 1
name: shared
boots:
  - name: first
    seed: &seed
      instance_id: id-1
      user_data: {inline: "password: ${secret:TOKEN}"}
  - name: second
    seed: *seed
"""
    loaded = load_scenario(write(tmp_path, document), {"CLOUD_BOOT_SECRET_TOKEN": SECRET})

    assert [boot.seed.user_data.inline for boot in loaded.boots] == [f"password: {SECRET}"] * 2


def test_reads_os_environ_when_no_environment_is_given(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CLOUD_BOOT_SECRET_TOKEN", SECRET)

    loaded = load_scenario(write(tmp_path, with_inline("${secret:TOKEN}")))

    assert loaded.boots[0].seed.user_data.inline == f"#cloud-config\n{SECRET}\n"


def test_registers_secrets_before_later_validation_can_fail(tmp_path: Path) -> None:
    redactor = Redactor()
    document = with_inline("${secret:TOKEN}").replace("cloud-boot-001", "''")

    found = issues(tmp_path, document, environ={"CLOUD_BOOT_SECRET_TOKEN": SECRET}, redactor=redactor)

    assert [field for field, _ in found] == ["$.seed.instance_id"]
    assert redactor.redact_text(SECRET) == REDACTED


@pytest.mark.parametrize(
    ("before", "after", "field"),
    [
        ("name: one-boot", "name: ${secret:TOKEN}", "$.name"),
        ("instance_id: cloud-boot-001", "instance_id: ${secret:TOKEN}", "$.seed.instance_id"),
        ("type: cloud-init-status", "type: ${secret:TOKEN}", "$.assertions[0].type"),
        ("assertions:", "description: x ${secret:TOKEN}\nassertions:", "$.description"),
        ("assertions:", "${secret:TOKEN}: 1\nassertions:", "$.${secret:TOKEN}"),
    ],
)
def test_rejects_secret_references_outside_inline_payloads(
    tmp_path: Path, before: str, after: str, field: str
) -> None:
    found = issues(
        tmp_path, SHORTHAND.replace(before, after), environ={"CLOUD_BOOT_SECRET_TOKEN": SECRET}
    )

    assert [location for location, _ in found] == [field]
    assert all(SECRET not in message for _, message in found)


def test_rejects_a_secret_reference_as_a_payload_file_path(tmp_path: Path) -> None:
    document = SHORTHAND.replace(
        "    inline: |\n      #cloud-config\n      {}\n", "    file: ${secret:TOKEN}\n"
    )

    assert issues(tmp_path, document, environ={"CLOUD_BOOT_SECRET_TOKEN": SECRET}) == [
        ("$.seed.user_data.file", "secret references are allowed only in inline payload text")
    ]


def test_leaves_secret_references_in_payload_files_unexpanded(tmp_path: Path) -> None:
    payload = "#cloud-config\npassword: ${secret:TOKEN}\n"
    (tmp_path / "user-data").write_text(payload)
    document = SHORTHAND.replace(
        "    inline: |\n      #cloud-config\n      {}\n", "    file: user-data\n"
    )
    redactor = Redactor()

    loaded = load_scenario(
        write(tmp_path, document), {"CLOUD_BOOT_SECRET_TOKEN": SECRET}, redactor=redactor
    )

    assert loaded.boots[0].seed.user_data.file == "user-data"
    assert (tmp_path / "user-data").read_text() == payload
    assert redactor.redact_text(SECRET) == SECRET


@pytest.mark.parametrize(
    ("environ", "message"),
    [
        ({}, "secret TOKEN needs CLOUD_BOOT_SECRET_TOKEN to be set"),
        ({"CLOUD_BOOT_SECRET_TOKEN": ""}, "secret TOKEN needs CLOUD_BOOT_SECRET_TOKEN to be set"),
        (
            {"CLOUD_BOOT_SECRET_TOKEN": "short"},
            "CLOUD_BOOT_SECRET_TOKEN is shorter than 8 characters",
        ),
        (
            {"CLOUD_BOOT_SECRET_TOKEN": "two\nlines-long"},
            "CLOUD_BOOT_SECRET_TOKEN contains a line break",
        ),
    ],
)
def test_rejects_unusable_secret_values(
    tmp_path: Path, environ: Mapping[str, str], message: str
) -> None:
    assert issues(tmp_path, with_inline("${secret:TOKEN}"), environ=environ) == [
        ("$.seed.user_data.inline", message)
    ]


def test_reports_every_unusable_secret_in_one_error(tmp_path: Path) -> None:
    document = with_inline("${secret:ONE} ${secret:TWO}")

    assert [message for _, message in issues(tmp_path, document, environ={})] == [
        "secret ONE needs CLOUD_BOOT_SECRET_ONE to be set",
        "secret TWO needs CLOUD_BOOT_SECRET_TWO to be set",
    ]


@pytest.mark.parametrize(
    "reference", ["${secret:}", "${secret:bad-name}", "${secret:TOKEN", "x ${secret: TOKEN}"]
)
def test_rejects_malformed_secret_references(tmp_path: Path, reference: str) -> None:
    found = issues(
        tmp_path, with_inline(f"'{reference}'"), environ={"CLOUD_BOOT_SECRET_TOKEN": SECRET}
    )

    assert found == [
        (
            "$.seed.user_data.inline",
            "secret reference must look like ${secret:NAME}, NAME being letters, digits, or _",
        )
    ]


def test_validation_messages_never_quote_an_expanded_secret(tmp_path: Path) -> None:
    document = with_inline("${secret:TOKEN}").replace("cloud-boot-001", "[1]")

    with pytest.raises(ScenarioValidationError) as raised:
        load_scenario(write(tmp_path, document), {"CLOUD_BOOT_SECRET_TOKEN": SECRET})

    assert SECRET not in str(raised.value)


# ----------------------------------------------------------------------------------------------------
# Schema export


def test_exports_a_deterministic_json_schema() -> None:
    first = json.dumps(export_schema(), indent=2, sort_keys=True)

    assert first == json.dumps(export_schema(), indent=2, sort_keys=True)
    assert json.loads(first) == export_schema()


def test_schema_describes_both_forms_and_their_limits() -> None:
    schema: Any = export_schema()
    definitions: Any = schema["$defs"]
    properties: Any = schema["properties"]
    boots = next(item for item in properties["boots"]["anyOf"] if item.get("type") == "array")

    assert schema["$schema"] == JSON_SCHEMA_DIALECT
    assert schema["oneOf"] == [{"required": ["seed"]}, {"required": ["boots"]}]
    assert properties["scenario_version"]["const"] == 1
    assert set(schema["required"]) == {"scenario_version", "name"}
    assert (boots["minItems"], boots["maxItems"]) == (1, MAX_BOOTS)
    assert boots["items"] == {"$ref": "#/$defs/BootPlan"}
    assert set(definitions["BootPlan"]["required"]) == {"name", "seed"}
    assert definitions["BootPlan"]["additionalProperties"] is False
    assert definitions["PayloadSpec"]["oneOf"] == [
        {"required": ["inline"]},
        {"required": ["file"]},
    ]


def test_schema_comes_from_the_scenario_model() -> None:
    schema = export_schema()
    del schema["$schema"]

    assert schema == ScenarioV1.model_json_schema(mode="validation")
    assert BootPlan.model_json_schema()["title"] == "BootPlan"


# ----------------------------------------------------------------------------------------------------
# CLI


def run_cli(scenario: Path, environ: Mapping[str, str]) -> tuple[int, str, list[Any]]:
    """Run `cloud-boot run` with a fake runner; return the code, stderr, and runner calls."""
    calls: list[Any] = []

    def factory(_progress: Any, _environ: Mapping[str, str], context: Any) -> Any:
        class Runner:
            def run(self, loaded: LoadedScenario) -> RunResult:
                calls.append((loaded, context.redactor))
                return RunResult(0, "passed", None, None, None)

        return Runner()

    stderr = io.StringIO()
    code = main(
        ["run", str(scenario)],
        stdout=io.StringIO(),
        stderr=stderr,
        environ={"HOME": "/nonexistent", **environ},
        runner_factory=factory,
    )
    return code, stderr.getvalue(), calls


def test_cli_rejects_more_than_one_boot_before_running(tmp_path: Path) -> None:
    source = write(tmp_path, MULTI_BOOT)

    code, stderr, calls = run_cli(source, {})

    assert (code, calls) == (ExitCode.VALIDATION, [])
    assert stderr == (
        f"ERROR validation: {source} lists 2 boots; running more than one boot is not supported yet\n"
    )


def test_cli_runs_a_single_explicit_boot(tmp_path: Path) -> None:
    code, _, calls = run_cli(write(tmp_path, EXPLICIT_SINGLE), {})

    assert code == 0
    assert [boot.name for boot in calls[0][0].boots] == ["boot"]


def test_cli_expands_secrets_with_the_runs_redactor(tmp_path: Path) -> None:
    code, _, calls = run_cli(
        write(tmp_path, with_inline("${secret:TOKEN}")), {"CLOUD_BOOT_SECRET_TOKEN": SECRET}
    )

    loaded, redactor = calls[0]
    assert code == 0
    assert loaded.boots[0].seed.user_data.inline == f"#cloud-config\n{SECRET}\n"
    assert redactor.redact_text(loaded.boots[0].seed.user_data.inline) == (
        f"#cloud-config\n{REDACTED}\n"
    )


def test_cli_reports_a_missing_secret_without_running(tmp_path: Path) -> None:
    code, stderr, calls = run_cli(write(tmp_path, with_inline("${secret:TOKEN}")), {})

    assert (code, calls) == (ExitCode.VALIDATION, [])
    assert "$.seed.user_data.inline: secret TOKEN needs CLOUD_BOOT_SECRET_TOKEN to be set" in stderr
