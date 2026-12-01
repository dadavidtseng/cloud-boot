"""Unit tests for layered configuration: files, precedence, provenance, and where it is used."""

from __future__ import annotations

import dataclasses
import io
import json
import textwrap
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
from coordinator_fakes import SCENARIO, Harness
from pydantic import JsonValue

from cloud_boot.cli import RunContext, _production_runner, main
from cloud_boot.config import (
    CliOverrides,
    ConfigError,
    apply_to_scenario,
    find_project_config,
    load_config_file,
    resolve_config,
    user_config_path,
)
from cloud_boot.coordinator import RESOLVED_CONFIG_FILENAME, RunCoordinator, RunResult
from cloud_boot.errors import ExitCode
from cloud_boot.image_store import DEFAULT_BASE_URL, DEFAULT_TRUSTED_KEYRING
from cloud_boot.models import ConfigSource, ResolvedConfig
from cloud_boot.redact import REDACTED, Redactor
from cloud_boot.scenario import LoadedScenario, load_scenario
from cloud_boot.vm import DEFAULT_QEMU_BINARY

MIRROR = "https://mirror.example/noble/current/"


def write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(text))
    return path


@pytest.fixture
def home(tmp_path: Path) -> dict[str, str]:
    """An environment whose home is empty, so no real user configuration leaks in."""
    return {"HOME": str(tmp_path / "home")}


def user_file(environ: Mapping[str, str], text: str) -> Path:
    return write(Path(environ["HOME"]) / ".config/cloud-boot/config.toml", text)


def scenario_in(directory: Path, extra: str = "") -> LoadedScenario:
    return load_scenario(write(directory / "basic-boot.yaml", SCENARIO + extra))


# ----------------------------------------------------------------------------------------------------
# Defaults and files


def test_without_any_file_every_value_is_a_documented_default(
    tmp_path: Path, home: dict[str, str]
) -> None:
    config = resolve_config(environ=home, search_from=tmp_path)

    assert config.cache_dir == Path(home["HOME"]) / ".cache/cloud-boot"
    assert config.artifact_dir == Path(home["HOME"]) / ".local/state/cloud-boot/runs"
    assert config.qemu_binary == DEFAULT_QEMU_BINARY
    assert (config.memory_mib, config.cpus, config.run_seconds) == (2048, 2, 300)
    assert config.ssh_seconds is None
    assert config.image_base_url == DEFAULT_BASE_URL
    assert config.trusted_keyring == DEFAULT_TRUSTED_KEYRING
    assert set(config.sources.values()) == {ConfigSource.DEFAULT}


def test_the_design_example_file_loads(tmp_path: Path) -> None:
    path = write(
        tmp_path / "cloud-boot.toml",
        """\
        config_version = 1

        [paths]
        cache_dir = ".cloud-boot/cache"
        artifact_dir = "runs"

        [qemu]
        binary = "qemu-system-x86_64"
        memory_mib = 2048
        cpus = 2

        [timeouts]
        run_seconds = 300
        ssh_seconds = 120

        [images]
        base_url = "https://cloud-images.ubuntu.com/noble/current/"
        trusted_keyring = "/usr/share/keyrings/ubuntu-cloudimage-keyring.gpg"
        """,
    )

    config = load_config_file(path)

    assert config.timeouts.ssh_seconds == 120


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("[qemu]\ncpus = 2\n", "has no config_version"),
        ("config_version = 2\n", "config_version 2; this cloud-boot reads only version 1"),
        ('config_version = "1"\n', "config_version '1'"),
        ("config_version = 1\n[qemu]\ncpu = 2\n", "qemu.cpu: Extra inputs are not permitted"),
        ('config_version = 1\n[qemu]\ncpus = "2"\n', "qemu.cpus: Input should be a valid integer"),
        ("config_version = 1\n[qemu]\ncpus = 64\n", "qemu.cpus"),
        ('config_version = 1\n[images]\nbase_url = "http://x/"\n', "must be an https:// URL"),
        ("config_version = 1\n[paths\n", "not valid UTF-8 TOML"),
        ("config_version = 1\n[timeouts]\nrun_seconds = 0\n", "timeouts.run_seconds"),
    ],
)
def test_invalid_files_are_rejected_with_the_file_named(
    tmp_path: Path, text: str, message: str
) -> None:
    path = write(tmp_path / "cloud-boot.toml", text)

    with pytest.raises(ConfigError, match=message) as caught:
        load_config_file(path)

    assert str(path) in caught.value.message
    assert caught.value.exit_code == ExitCode.VALIDATION


def test_every_problem_in_a_file_is_listed(tmp_path: Path) -> None:
    path = write(
        tmp_path / "cloud-boot.toml", "config_version = 1\n[qemu]\ncpus = 0\nmemory_mib = 1\n"
    )

    with pytest.raises(ConfigError) as caught:
        load_config_file(path)

    assert len(caught.value.context["problems"]) == 2  # type: ignore[arg-type]


def test_non_utf8_and_oversized_files_are_rejected(tmp_path: Path) -> None:
    binary = tmp_path / "a.toml"
    binary.write_bytes(b"config_version = 1\n# \xff\n")
    huge = tmp_path / "b.toml"
    huge.write_text("config_version = 1\n" + "#" * (1024 * 1024 + 1))

    with pytest.raises(ConfigError, match="UTF-8"):
        load_config_file(binary)
    with pytest.raises(ConfigError, match="larger than"):
        load_config_file(huge)


# ----------------------------------------------------------------------------------------------------
# Where files are found


def test_user_file_follows_xdg_and_falls_back_to_dot_config(tmp_path: Path) -> None:
    assert user_config_path({"HOME": "/h", "XDG_CONFIG_HOME": "/x"}) == Path(
        "/x/cloud-boot/config.toml"
    )
    for ignored in ("", "relative/dir"):
        assert user_config_path({"HOME": "/h", "XDG_CONFIG_HOME": ignored}) == Path(
            "/h/.config/cloud-boot/config.toml"
        )


def test_project_file_is_the_nearest_one_at_or_above_the_start(tmp_path: Path) -> None:
    outer = write(tmp_path / "cloud-boot.toml", "config_version = 1\n")
    inner = write(tmp_path / "repo/cloud-boot.toml", "config_version = 1\n")
    deep = tmp_path / "repo/scenarios/smoke"
    deep.mkdir(parents=True)

    assert find_project_config(deep) == inner
    assert find_project_config(tmp_path) == outer
    assert find_project_config(tmp_path / "elsewhere") == outer


def test_project_file_is_found_from_the_scenario_not_the_working_directory(
    tmp_path: Path, home: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    write(tmp_path / "repo/cloud-boot.toml", "config_version = 1\n[qemu]\ncpus = 6\n")
    loaded = scenario_in(tmp_path / "repo/scenarios")
    monkeypatch.chdir(tmp_path)  # Somewhere without a project file.

    config = resolve_config(
        environ=home, search_from=loaded.source_path.parent, scenario=loaded.scenario
    )

    assert (config.cpus, config.sources["cpus"]) == (6, ConfigSource.PROJECT)


# ----------------------------------------------------------------------------------------------------
# Precedence and provenance


def test_each_layer_overrides_the_one_below(tmp_path: Path, home: dict[str, str]) -> None:
    user_file(home, 'config_version = 1\n[paths]\ncache_dir = "/user/cache"\n')
    write(tmp_path / "cloud-boot.toml", 'config_version = 1\n[paths]\ncache_dir = "/project/cache"\n')

    from_files = resolve_config(environ=home, search_from=tmp_path)
    from_cli = resolve_config(
        environ=home, search_from=tmp_path, cli=CliOverrides(cache_dir=Path("/cli/cache"))
    )

    assert (from_files.cache_dir, from_files.sources["cache_dir"]) == (
        Path("/project/cache"),
        ConfigSource.PROJECT,
    )
    assert (from_cli.cache_dir, from_cli.sources["cache_dir"]) == (
        Path("/cli/cache"),
        ConfigSource.CLI,
    )


def test_mixed_fields_come_from_different_layers_and_unset_never_erases(
    tmp_path: Path, home: dict[str, str]
) -> None:
    user_file(
        home,
        """\
        config_version = 1
        [qemu]
        cpus = 4
        memory_mib = 4096
        [images]
        base_url = "https://user.example/"
        """,
    )
    write(tmp_path / "cloud-boot.toml", "config_version = 1\n[qemu]\ncpus = 8\n")
    loaded = scenario_in(tmp_path, "timeout_seconds: 600\n")

    config = resolve_config(
        environ=home,
        search_from=tmp_path,
        scenario=loaded.scenario,
        cli=CliOverrides(artifact_dir=Path("/cli/runs")),
    )

    assert config.sources == {
        "cache_dir": ConfigSource.DEFAULT,
        "artifact_dir": ConfigSource.CLI,
        "qemu_binary": ConfigSource.DEFAULT,
        "memory_mib": ConfigSource.USER,  # The project file is silent, so the user value stays.
        "cpus": ConfigSource.PROJECT,
        "run_seconds": ConfigSource.SCENARIO,
        "ssh_seconds": ConfigSource.DEFAULT,
        "image_base_url": ConfigSource.USER,
        "trusted_keyring": ConfigSource.DEFAULT,
    }
    assert (config.memory_mib, config.cpus, config.run_seconds) == (4096, 8, 600)


def test_scenario_values_count_only_where_the_file_sets_them(
    tmp_path: Path, home: dict[str, str]
) -> None:
    write(
        tmp_path / "cloud-boot.toml",
        "config_version = 1\n[qemu]\ncpus = 8\nmemory_mib = 8192\n[timeouts]\nrun_seconds = 900\n",
    )
    silent = scenario_in(tmp_path / "a")
    explicit = scenario_in(tmp_path / "b", "timeout_seconds: 300\nresources:\n  cpus: 2\n")

    from_silent = resolve_config(environ=home, search_from=tmp_path, scenario=silent.scenario)
    from_explicit = resolve_config(environ=home, search_from=tmp_path, scenario=explicit.scenario)

    assert (from_silent.run_seconds, from_silent.cpus) == (900, 8)
    # Writing the default value explicitly still counts as the scenario deciding.
    assert (from_explicit.run_seconds, from_explicit.cpus) == (300, 2)
    assert from_explicit.sources["run_seconds"] == ConfigSource.SCENARIO
    assert from_explicit.sources["memory_mib"] == ConfigSource.PROJECT


def test_apply_to_scenario_fills_the_run_limit_and_hardware(
    tmp_path: Path, home: dict[str, str]
) -> None:
    write(
        tmp_path / "cloud-boot.toml",
        "config_version = 1\n[qemu]\ncpus = 8\n[timeouts]\nrun_seconds = 900\n",
    )
    loaded = scenario_in(tmp_path)
    config = resolve_config(environ=home, search_from=tmp_path, scenario=loaded.scenario)

    applied = apply_to_scenario(loaded, config)

    assert (applied.scenario.timeout_seconds, applied.scenario.resources.cpus) == (900, 8)
    assert applied.scenario.resources.disk_gib == loaded.scenario.resources.disk_gib
    assert applied.source_sha256 == loaded.source_sha256


def test_relative_paths_are_relative_to_the_file_that_sets_them(
    tmp_path: Path, home: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    write(
        tmp_path / "repo/cloud-boot.toml",
        """\
        config_version = 1
        [paths]
        cache_dir = ".cloud-boot/cache"
        [qemu]
        binary = "tools/qemu"
        [images]
        trusted_keyring = "keys/ubuntu.gpg"
        """,
    )
    user_file(home, 'config_version = 1\n[paths]\nartifact_dir = "runs"\n')
    monkeypatch.chdir(tmp_path)

    config = resolve_config(environ=home, search_from=tmp_path / "repo")

    repo = (tmp_path / "repo").absolute()
    assert config.cache_dir == repo / ".cloud-boot/cache"
    assert config.qemu_binary == str(repo / "tools/qemu")
    assert config.trusted_keyring == repo / "keys/ubuntu.gpg"
    assert config.artifact_dir == Path(home["HOME"]).absolute() / ".config/cloud-boot/runs"


def test_a_qemu_command_name_stays_a_name(tmp_path: Path, home: dict[str, str]) -> None:
    write(tmp_path / "cloud-boot.toml", 'config_version = 1\n[qemu]\nbinary = "qemu-kvm"\n')

    assert resolve_config(environ=home, search_from=tmp_path).qemu_binary == "qemu-kvm"


def test_a_broken_user_file_is_reported_even_with_a_good_project_file(
    tmp_path: Path, home: dict[str, str]
) -> None:
    bad = user_file(home, "config_version = 3\n")
    write(tmp_path / "cloud-boot.toml", "config_version = 1\n")

    with pytest.raises(ConfigError) as caught:
        resolve_config(environ=home, search_from=tmp_path)
    assert caught.value.context["path"] == str(bad)


# ----------------------------------------------------------------------------------------------------
# Recording and redaction


def test_report_values_hold_every_setting_with_its_source_and_no_credentials(
    tmp_path: Path, home: dict[str, str]
) -> None:
    write(
        tmp_path / "cloud-boot.toml",
        'config_version = 1\n[images]\nbase_url = "https://ci:hunter2-token@mirror.example:8443/noble/"\n',
    )

    values = resolve_config(environ=home, search_from=tmp_path).report_values()

    assert values["image_base_url"] == {
        "value": "https://mirror.example:8443/noble/",
        "source": "project",
    }
    assert "hunter2" not in json.dumps(values)
    assert values["cpus"] == {"value": 2, "source": "default"}


def test_coordinator_records_the_configuration_and_redacts_it(
    tmp_path: Path, scenario: LoadedScenario
) -> None:
    secret = "s3cr3t-in-a-path"
    harness = Harness(tmp_path)
    redactor = Redactor()
    redactor.register(secret)
    deps = harness.dependencies()
    deps = dataclasses.replace(deps, create_workspace=lambda: _redacting_workspace(harness, redactor))
    configuration: dict[str, JsonValue] = {
        "cache_dir": {"value": f"/cache/{secret}", "source": "cli"}
    }

    RunCoordinator(deps, configuration=configuration).run(scenario)

    assert harness.workspace is not None
    saved = (harness.workspace.path / RESOLVED_CONFIG_FILENAME).read_text()
    report = harness.report()
    assert json.loads(saved) == {"cache_dir": {"value": f"/cache/{REDACTED}", "source": "cli"}}
    assert report["configuration"] == {"cache_dir": {"value": f"/cache/{REDACTED}", "source": "cli"}}
    assert {"path": RESOLVED_CONFIG_FILENAME, "retention": "durable"} in report["artifacts"]


def _redacting_workspace(harness: Harness, redactor: Redactor) -> Any:
    from cloud_boot.artifacts import RunWorkspace

    workspace = harness.create_workspace()
    harness.workspace = RunWorkspace(workspace.path, redactor=redactor)
    return harness.workspace


def test_ssh_seconds_caps_the_ssh_wait_within_the_run_limit(
    tmp_path: Path, scenario: LoadedScenario
) -> None:
    deadlines: list[float] = []

    class Recording(Harness):
        def wait_ready(self, *, deadline: float) -> int:
            deadlines.append(deadline - self.clock())
            return super().wait_ready(deadline=deadline)

    for ssh_seconds in (None, 45.0, 10_000.0):
        harness = Recording(tmp_path / str(ssh_seconds))
        RunCoordinator(harness.dependencies(), ssh_seconds=ssh_seconds).run(scenario)

    assert deadlines == [300.0, 45.0, 300.0]


# ----------------------------------------------------------------------------------------------------
# CLI and production wiring


def run_cli(
    tmp_path: Path, environ: Mapping[str, str], *flags: str
) -> tuple[int, str, list[RunContext], list[LoadedScenario]]:
    scenario = write(tmp_path / "repo/scenarios/basic-boot.yaml", SCENARIO)
    contexts: list[RunContext] = []
    scenarios: list[LoadedScenario] = []

    class Runner:
        def run(self, loaded: LoadedScenario) -> RunResult:
            scenarios.append(loaded)
            return RunResult(0, "passed", None, None, None)

    def factory(_progress: Any, _environ: Any, context: RunContext) -> Runner:
        contexts.append(context)
        return Runner()

    stderr = io.StringIO()
    code = main(
        ["run", str(scenario), *flags],
        stdout=io.StringIO(),
        stderr=stderr,
        environ=environ,
        runner_factory=factory,
    )
    return code, stderr.getvalue(), contexts, scenarios


def test_cli_resolves_from_the_scenario_and_applies_overrides(
    tmp_path: Path, home: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    write(tmp_path / "repo/cloud-boot.toml", "config_version = 1\n[timeouts]\nrun_seconds = 900\n")
    monkeypatch.chdir(tmp_path)

    code, _, contexts, scenarios = run_cli(tmp_path, home, "--cache-dir", "relative/cache")

    (context,) = contexts
    assert code == 0
    assert context.config is not None
    assert context.config.cache_dir == (tmp_path / "relative/cache").absolute()
    assert context.config.sources["cache_dir"] == ConfigSource.CLI
    assert scenarios[0].scenario.timeout_seconds == 900


def test_cli_rejects_a_bad_configuration_before_running(tmp_path: Path, home: dict[str, str]) -> None:
    bad = write(tmp_path / "repo/cloud-boot.toml", "config_version = 9\n")

    code, stderr, contexts, _ = run_cli(tmp_path, home)

    assert code == ExitCode.VALIDATION
    assert contexts == []
    assert f"ERROR validation: {bad} has config_version 9" in stderr
    assert f"HINT fix {bad}" in stderr


def test_debug_lists_every_setting_and_its_source(tmp_path: Path, home: dict[str, str]) -> None:
    _, stderr, _, _ = run_cli(tmp_path, home, "--debug")

    assert "DEBUG config: run_seconds = 300 (default)" in stderr
    assert "DEBUG config: cache_dir = " in stderr


def test_production_runner_takes_every_setting_from_the_configuration(tmp_path: Path) -> None:
    config = ResolvedConfig(
        cache_dir=tmp_path / "cache",
        artifact_dir=tmp_path / "runs",
        qemu_binary="/opt/qemu/bin/qemu-system-x86_64",
        memory_mib=4096,
        cpus=4,
        run_seconds=600,
        ssh_seconds=90,
        image_base_url=MIRROR,
        trusted_keyring=tmp_path / "keyring.gpg",
        sources=dict.fromkeys(
            [
                "cache_dir",
                "artifact_dir",
                "qemu_binary",
                "memory_mib",
                "cpus",
                "run_seconds",
                "ssh_seconds",
                "image_base_url",
                "trusted_keyring",
            ],
            ConfigSource.PROJECT,
        ),
    )

    coordinator: Any = _production_runner(
        lambda _p, _m: None, {"HOME": str(tmp_path)}, RunContext(Redactor(), config=config)
    )

    deps = coordinator._deps
    assert deps.image_store._base_url == MIRROR
    assert deps.image_store._trusted_keyring == (tmp_path / "keyring.gpg").absolute()
    assert deps.vm_backend._qemu_binary == "/opt/qemu/bin/qemu-system-x86_64"
    assert deps.create_workspace().path.parent == tmp_path / "runs"
    assert coordinator._ssh_seconds == 90
    assert coordinator._configuration["cpus"] == {"value": 4, "source": "project"}


def test_doctor_checks_what_the_configuration_names(
    tmp_path: Path, home: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    write(
        tmp_path / "cloud-boot.toml",
        'config_version = 1\n[qemu]\nbinary = "qemu-kvm"\n[paths]\ncache_dir = "c"\n',
    )
    monkeypatch.chdir(tmp_path)
    seen: dict[str, Any] = {}

    def fake_check_host(**kwargs: Any) -> tuple[()]:
        seen.update(kwargs)
        return ()

    monkeypatch.setattr("cloud_boot.cli.check_host", fake_check_host)

    code = main(["doctor"], stdout=io.StringIO(), stderr=io.StringIO(), environ=home)

    assert code == 0
    assert seen["qemu_binary"] == "qemu-kvm"
    assert seen["cache_dir"] == tmp_path.absolute() / "c"


def test_doctor_reports_a_bad_configuration(
    tmp_path: Path, home: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    write(tmp_path / "cloud-boot.toml", "config_version = 1\n[qemu]\nbogus = 1\n")
    monkeypatch.chdir(tmp_path)
    stderr = io.StringIO()

    code = main(["doctor"], stdout=io.StringIO(), stderr=stderr, environ=home)

    assert code == ExitCode.VALIDATION
    assert "qemu.bogus" in stderr.getvalue()
