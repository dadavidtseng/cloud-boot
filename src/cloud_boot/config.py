# ----------------------------------------------------------------------------------------------------
# config.py
# ----------------------------------------------------------------------------------------------------

"""Layered tool configuration: where each setting of a run comes from, and its effective value.

`resolve_config` merges five sources, lowest precedence first: built-in defaults, the user file
`$XDG_CONFIG_HOME/cloud-boot/config.toml` (or `~/.config/cloud-boot/config.toml`), the nearest
`cloud-boot.toml` at or above the scenario's directory, the scenario's own `timeout_seconds` and
`resources`, and command-line options. A source that leaves a setting out never erases a lower
one, and `ResolvedConfig.sources` records which source won for every setting.

Every file must start with `config_version = 1`; unknown versions, unknown keys, and bad
values are rejected before anything is created. Relative paths are relative to the file that
sets them, so a project's `.cloud-boot/cache` means the same thing from any working directory.
"""

# ----------------------------------------------------------------------------------------------------
from __future__ import annotations

import dataclasses
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from pydantic import ValidationError

from .errors import CloudBootError, ErrorPhase, ExitCode
from .image_store import DEFAULT_BASE_URL, DEFAULT_TRUSTED_KEYRING
from .models import ConfigFileV1, ConfigSource, ResolvedConfig, ResourceSpec, ScenarioV1
from .scenario import LoadedScenario
from .vm import DEFAULT_QEMU_BINARY

# ----------------------------------------------------------------------------------------------------
__all__ = [
    "PROJECT_CONFIG_FILENAME",
    "CliOverrides",
    "ConfigError",
    "apply_to_scenario",
    "default_artifact_dir",
    "default_cache_dir",
    "find_project_config",
    "load_config_file",
    "resolve_config",
    "user_config_path",
]

# ----------------------------------------------------------------------------------------------------
PROJECT_CONFIG_FILENAME = "cloud-boot.toml"
MAX_CONFIG_BYTES = 1024 * 1024  # Far above any real configuration; bounds a hostile file.
SUPPORTED_CONFIG_VERSION = 1


# ----------------------------------------------------------------------------------------------------
class ConfigError(CloudBootError):
    """A configuration file cannot be read or is invalid; nothing has been created yet.

    Args:
        message: What is wrong, naming the file.
        path: The configuration file.
        problems: Every invalid field, as `location: reason`.
    """

    def __init__(self, message: str, *, path: Path, problems: tuple[str, ...] = ()) -> None:
        super().__init__(
            message,
            code="invalid-config",
            phase=ErrorPhase.VALIDATION,
            remediation=f"fix {path}, or move it aside to use the defaults",
            context={"path": str(path), "problems": list(problems)},
            exit_code=ExitCode.VALIDATION,
        )


# ----------------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class CliOverrides:
    """Settings given on the command line, which win over every other source.

    Attributes:
        cache_dir: `--cache-dir`, already absolute, or `None` when not given.
        artifact_dir: `--artifact-dir`, already absolute, or `None` when not given.
    """

    cache_dir: Path | None = None
    artifact_dir: Path | None = None


# ----------------------------------------------------------------------------------------------------
def resolve_config(
    *,
    environ: Mapping[str, str],
    search_from: Path,
    scenario: ScenarioV1 | None = None,
    cli: CliOverrides | None = None,
) -> ResolvedConfig:
    """Merge every configuration source into the effective settings for one run.

    Args:
        environ: The environment, for the XDG directories and `HOME`.
        search_from: Where the project file search starts: the scenario's directory for `run`,
            or the working directory for `doctor`.
        scenario: The loaded scenario, whose `timeout_seconds` and `resources` count only where
            the file sets them.
        cli: Command-line overrides.

    Raises:
        ConfigError: A configuration file is unreadable, not TOML, or invalid.
    """
    values: dict[str, object] = {
        "cache_dir": default_cache_dir(environ),
        "artifact_dir": default_artifact_dir(environ),
        "qemu_binary": DEFAULT_QEMU_BINARY,
        "memory_mib": ResourceSpec.model_fields["memory_mib"].default,
        "cpus": ResourceSpec.model_fields["cpus"].default,
        "run_seconds": ScenarioV1.model_fields["timeout_seconds"].default,
        "ssh_seconds": None,
        "image_base_url": DEFAULT_BASE_URL,
        "trusted_keyring": DEFAULT_TRUSTED_KEYRING,
    }
    sources = dict.fromkeys(values, ConfigSource.DEFAULT)

    def apply(source: ConfigSource, settings: Mapping[str, object]) -> None:
        for name, value in settings.items():
            if value is not None:
                values[name] = value
                sources[name] = source

    user_file = user_config_path(environ)
    if user_file.is_file():
        apply(ConfigSource.USER, _file_settings(user_file, load_config_file(user_file)))
    project_file = find_project_config(search_from)
    if project_file is not None:
        apply(ConfigSource.PROJECT, _file_settings(project_file, load_config_file(project_file)))
    if scenario is not None:
        apply(ConfigSource.SCENARIO, _scenario_settings(scenario))
    if cli is not None:
        apply(ConfigSource.CLI, {"cache_dir": cli.cache_dir, "artifact_dir": cli.artifact_dir})
    return ResolvedConfig.model_validate({**values, "sources": sources})


# ----------------------------------------------------------------------------------------------------
def default_cache_dir(environ: Mapping[str, str]) -> Path:
    """Return `$XDG_CACHE_HOME/cloud-boot`, falling back to `~/.cache/cloud-boot`."""
    return _xdg_base(environ, "XDG_CACHE_HOME", Path(".cache")) / "cloud-boot"


# ----------------------------------------------------------------------------------------------------
def default_artifact_dir(environ: Mapping[str, str]) -> Path:
    """Return `$XDG_STATE_HOME/cloud-boot/runs`, falling back to `~/.local/state/cloud-boot/runs`."""
    return _xdg_base(environ, "XDG_STATE_HOME", Path(".local") / "state") / "cloud-boot" / "runs"


# ----------------------------------------------------------------------------------------------------
def user_config_path(environ: Mapping[str, str]) -> Path:
    """Return `$XDG_CONFIG_HOME/cloud-boot/config.toml`, or `~/.config/cloud-boot/config.toml`."""
    return _xdg_base(environ, "XDG_CONFIG_HOME", Path(".config")) / "cloud-boot" / "config.toml"


# ----------------------------------------------------------------------------------------------------
def _xdg_base(environ: Mapping[str, str], variable: str, fallback: Path) -> Path:
    """Return the XDG base directory in `variable`, or `fallback` under the home directory.

    An empty or relative value is ignored, as the XDG specification requires.
    """
    value = environ.get(variable, "")
    if value and Path(value).is_absolute():
        return Path(value)
    return Path(environ.get("HOME") or Path.home()) / fallback


# ----------------------------------------------------------------------------------------------------
def find_project_config(start: Path) -> Path | None:
    """Return the nearest `cloud-boot.toml` in `start` or any parent, or `None` if there is none."""
    for directory in (start.absolute(), *start.absolute().parents):
        candidate = directory / PROJECT_CONFIG_FILENAME
        if candidate.is_file():
            return candidate
    return None


# ----------------------------------------------------------------------------------------------------
def load_config_file(path: Path) -> ConfigFileV1:
    """Read and validate one configuration file, reporting every problem in it at once.

    Raises:
        ConfigError: The file is unreadable, larger than `MAX_CONFIG_BYTES`, not UTF-8 TOML,
            has a missing or unsupported `config_version`, or has unknown keys or bad values.
    """
    try:
        with path.open("rb") as stream:
            data = stream.read(MAX_CONFIG_BYTES + 1)
    except OSError as e:
        raise ConfigError(f"cannot read {path}: {e.strerror or e}", path=path) from e
    if len(data) > MAX_CONFIG_BYTES:
        raise ConfigError(f"{path} is larger than {MAX_CONFIG_BYTES} bytes", path=path)
    try:
        document = tomllib.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, tomllib.TOMLDecodeError) as e:
        raise ConfigError(f"{path} is not valid UTF-8 TOML: {e}", path=path) from e
    # Checked before the schema, so an old or newer file gets a version message, not a list
    # of fields this version does not know.
    version = document.get("config_version")
    if version is None:
        raise ConfigError(
            f"{path} has no config_version; add `config_version = {SUPPORTED_CONFIG_VERSION}`",
            path=path,
        )
    if version != SUPPORTED_CONFIG_VERSION:
        raise ConfigError(
            f"{path} has config_version {version!r}; this cloud-boot reads only "
            f"version {SUPPORTED_CONFIG_VERSION}",
            path=path,
        )
    try:
        return ConfigFileV1.model_validate(document)
    except ValidationError as e:
        problems = tuple(
            f"{'.'.join(str(part) for part in error['loc'])}: {error['msg']}" for error in e.errors()
        )
        raise ConfigError(
            f"{path} is invalid: {'; '.join(problems)}", path=path, problems=problems
        ) from e


# ----------------------------------------------------------------------------------------------------
def _file_settings(path: Path, config: ConfigFileV1) -> dict[str, object]:
    """Return the settings one file sets, with its relative paths made absolute.

    Paths are relative to the file's directory. A QEMU binary without a `/` is a command name,
    looked up on `PATH` when the run starts.
    """
    base = path.parent.absolute()

    def file_path(raw: str | None) -> Path | None:
        if raw is None:
            return None
        candidate = Path(raw).expanduser()
        return candidate if candidate.is_absolute() else base / candidate

    binary = config.qemu.binary
    if binary is not None and "/" in binary:
        binary = str(file_path(binary))
    return {
        "cache_dir": file_path(config.paths.cache_dir),
        "artifact_dir": file_path(config.paths.artifact_dir),
        "qemu_binary": binary,
        "memory_mib": config.qemu.memory_mib,
        "cpus": config.qemu.cpus,
        "run_seconds": config.timeouts.run_seconds,
        "ssh_seconds": config.timeouts.ssh_seconds,
        "image_base_url": config.images.base_url,
        "trusted_keyring": file_path(config.images.trusted_keyring),
    }


# ----------------------------------------------------------------------------------------------------
def _scenario_settings(scenario: ScenarioV1) -> dict[str, object]:
    """Return only the settings the scenario file actually sets, not its schema defaults."""
    settings: dict[str, object] = {}
    if "timeout_seconds" in scenario.model_fields_set:
        settings["run_seconds"] = scenario.timeout_seconds
    if "resources" in scenario.model_fields_set:
        for name in ("memory_mib", "cpus"):
            if name in scenario.resources.model_fields_set:
                settings[name] = getattr(scenario.resources, name)
    return settings


# ----------------------------------------------------------------------------------------------------
def apply_to_scenario(loaded: LoadedScenario, config: ResolvedConfig) -> LoadedScenario:
    """Return `loaded` with its run limit and guest hardware taken from `config`.

    Values the scenario sets itself are already the effective ones, since the scenario ranks
    above every configuration file; this fills in only what the scenario left out.
    """
    scenario = loaded.scenario
    resources = scenario.resources.model_copy(
        update={"memory_mib": config.memory_mib, "cpus": config.cpus}
    )
    updated = scenario.model_copy(
        update={"timeout_seconds": config.run_seconds, "resources": resources}
    )
    return dataclasses.replace(loaded, scenario=updated)
