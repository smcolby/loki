"""Configuration loading and path resolution for loki."""

import hashlib
import os
import re
import secrets
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

# Only accurate for editable installs; kept for backward-compatibility with tests
REPO_ROOT = Path(__file__).parent.parent

ENGINE_NAME = re.compile(r"[a-z0-9][a-z0-9_-]*")
MODEL_ID = re.compile(r"[A-Za-z0-9._:/-]+")


def _default_root() -> Path:
    """Return the working root directory for config and data path resolution.

    Checks the ``LOKI_ROOT`` environment variable first, then falls back to
    the current working directory. This makes loki work correctly whether
    installed as an editable package or a standard wheel.

    Returns
    -------
    Path
        The resolved root directory as an absolute ``Path``.
    """
    env = os.environ.get("LOKI_ROOT")
    return Path(env) if env else Path.cwd()


class KiwixFile(BaseModel):
    """A ZIM file entry from the configuration.

    Attributes
    ----------
    name : str
        Human-readable label for the ZIM file.
    url : str
        Direct download URL for the .zim file.
    """

    name: str
    url: str


class PortsConfig(BaseModel):
    """Host port assignments for Docker Compose services.

    Attributes
    ----------
    caddy : int
        Host port for the Caddy reverse proxy. Default is 80.
    kiwix : int
        Host port for the Kiwix server. Default is 8080.
    api : int
        Host port for the gateway's OpenAI- and Anthropic-compatible API, which
        serves every engine's models. Default is 8090.
    """

    model_config = ConfigDict(extra="forbid")

    caddy: int = 80
    kiwix: int = 8080
    api: int = 8090


ENV_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
GPU_ID = re.compile(r"[A-Za-z0-9_-]+")


def _check_gpu_ids(kind: str, value: list[str]) -> list[str]:
    """Validate non-empty GPU id lists used for gateway arbitration."""
    if not value:
        raise ValueError(f"{kind} gpus must list at least one GPU id")
    for item in value:
        if not GPU_ID.fullmatch(item):
            raise ValueError(
                f"{kind} gpu id {item!r} must contain only letters, digits, '_' or '-'"
            )
    return value


# Settings applied to every model unless its preset.ini overrides them
DEFAULT_PRESET_SETTINGS: dict[str, str | int | float | bool] = {
    "n-gpu-layers": 99,
    "fit": "off",
    "flash-attn": "on",
    "cache-type-k": "q8_0",
    "cache-type-v": "q8_0",
    "parallel": 3,
    "kv-unified": True,
    "cache-ram": 16384,
    "cache-idle-slots": True,
    "ctx-checkpoints": 32,
}


def _check_env_map(kind: str, value: dict[str, str]) -> dict[str, str]:
    """Validate environment variable entries before writing them to env files or Compose."""
    for key, val in value.items():
        if not ENV_KEY.fullmatch(key):
            raise ValueError(f"{kind} env variable {key!r} is not a valid shell identifier")
        if "\n" in val or "\r" in val:
            raise ValueError(f"{kind} env variable {key!r} must be a single line")
    return value


class LlamaConfig(BaseModel):
    """Settings for the llama-server container and the models it serves.

    Attributes
    ----------
    models_dir : Path
        Directory whose subdirectories each hold GGUF files and a ``preset.ini``.
        Mounted read-only into the container at the same absolute path.
    ref : str
        llama.cpp commit the image is built from.
    rdna_boosts_ref : str
        Optional ``llama-cpp-rdna-boosts`` commit applied on top of ``ref``.
    gpu_targets : str
        AMD GPU architecture the image is compiled for (e.g. ``"gfx1100"``).
    rocm_version : str
        ROCm release of the build toolchain and bundled runtime libraries.
    max_loaded : int
        Number of models held in VRAM at once; the least recently used is
        unloaded when another is requested.
    env : dict of str to str
        Container environment variables written to ``llama.env`` (for example,
        ``ROCR_VISIBLE_DEVICES`` and ``MOE_*`` tuning variables).
    gpus : list of str
        Logical GPU ids claimed by llama-server in the gateway arbiter.
    defaults : dict of str to scalar
        llama-server options applied to every model, written as the preset's
        global section. Keys are long option names without leading dashes.
    """

    model_config = ConfigDict(extra="forbid")

    models_dir: Path = Field(default=Path("~/.llms"), validate_default=True)
    ref: str = "23deec025587a58469bdf0120313ff88a1ddcc7b"
    rdna_boosts_ref: str = ""
    gpu_targets: str = "gfx1100"
    rocm_version: str = "7.2.4"
    max_loaded: int = 1
    env: dict[str, str] = {}
    gpus: list[str] = Field(default_factory=lambda: ["0"])
    defaults: dict[str, str | int | float | bool] = Field(
        default_factory=lambda: dict(DEFAULT_PRESET_SETTINGS)
    )

    @field_validator("env")
    @classmethod
    def _valid_env(cls, value: dict[str, str]) -> dict[str, str]:
        """Reject malformed env entries before generating ``llama.env``."""
        return _check_env_map("llama", value)

    @field_validator("gpus")
    @classmethod
    def _valid_gpus(cls, value: list[str]) -> list[str]:
        """Reject empty or malformed GPU id lists."""
        return _check_gpu_ids("llama", value)

    @field_validator("models_dir")
    @classmethod
    def _absolute_models_dir(cls, value: Path) -> Path:
        """Expand ``~`` and anchor relative paths so the container mount matches the host."""
        return value.expanduser().absolute()


def _check_engine_name(kind: str, name: str) -> None:
    """Raise ValueError unless ``name`` can form a Compose service and container name."""
    if not ENGINE_NAME.fullmatch(name):
        raise ValueError(
            f"{kind} engine name {name!r} must be lowercase letters, digits, "
            "'_' or '-', starting with a letter or digit"
        )


class StrataConfig(BaseModel):
    """Settings for the optional Strata containers and the models they serve.

    Attributes
    ----------
    engines : dict of str to str
        Engine name to its engine config file, relative to ``data_dir``. Each
        entry runs one container (Compose service ``strata-<name>``) serving
        one model; an empty mapping leaves Strata out of the stack.
    data_dir : Path
        Directory holding the engine configs and the model files they name.
        Mounted read-only into every Strata container at the same absolute path.
    ref : str
        Strata commit the image is built from.
    gpu_targets : str
        AMD GPU architecture the engine is compiled for (e.g. ``"gfx1100"``).
    rocm_version : str
        Version of AMD's TheRock ROCm wheels used to build and run the engine.
    """

    model_config = ConfigDict(extra="forbid")

    engines: dict[str, str] = {}
    data_dir: Path = Field(default=Path("~/.llms/strata"), validate_default=True)
    ref: str = "60ae5d102c20aa51bde0eeb77ab4cb21d935973b"
    gpu_targets: str = "gfx1100"
    rocm_version: str = "7.10.0a20251120"
    gpus: list[str] = Field(default_factory=lambda: ["0"])

    @field_validator("gpus")
    @classmethod
    def _valid_gpus(cls, value: list[str]) -> list[str]:
        """Reject empty or malformed GPU id lists."""
        return _check_gpu_ids("strata", value)

    @field_validator("engines")
    @classmethod
    def _valid_engines(cls, value: dict[str, str]) -> dict[str, str]:
        """Reject names unusable in a service name and configs outside ``data_dir``."""
        for name, config_file in value.items():
            _check_engine_name("Strata", name)
            path = Path(config_file)
            if path.is_absolute() or ".." in path.parts:
                raise ValueError(
                    f"Strata engine {name!r} config {config_file!r} must be relative to data_dir"
                )
        return value

    @field_validator("data_dir")
    @classmethod
    def _absolute_data_dir(cls, value: Path) -> Path:
        """Expand ``~`` and anchor relative paths so the container mount matches the host."""
        return value.expanduser().absolute()

    def services(self) -> dict[str, Path]:
        """Return each engine's Compose service name and the engine config it mounts."""
        return {f"strata-{name}": self.data_dir / file for name, file in self.engines.items()}


class ImageEngineConfig(BaseModel):
    """One image generation engine: an sd-server container serving one model.

    Attributes
    ----------
    model : str
        Model id clients request. The gateway publishes it in place of
        sd-server's fixed ``sd-cpp-local``.
    args : list of str
        sd-server arguments naming the model files (absolute paths inside
        ``models_dir``) and the generation defaults.
    """

    model_config = ConfigDict(extra="forbid")

    model: str
    args: list[str] = []

    @field_validator("model")
    @classmethod
    def _valid_model(cls, value: str) -> str:
        """Reject ids that would break the gateway's ``name=model`` list."""
        if not MODEL_ID.fullmatch(value):
            raise ValueError(
                f"image model id {value!r} must be letters, digits, '.', '_', ':', '/' or '-'"
            )
        return value


class ImageConfig(BaseModel):
    """Settings for the optional stable-diffusion.cpp containers that generate images.

    Attributes
    ----------
    engines : dict of str to ImageEngineConfig
        Engine name to its model id and sd-server arguments. Each entry runs
        one container (Compose service ``image-<name>``); an empty mapping
        leaves image generation out of the stack.
    models_dir : Path
        Directory holding the model files the engines name. Mounted read-only
        into every image container at the same absolute path.
    ref : str
        stable-diffusion.cpp commit the image is built from.
    gpu_targets : str
        AMD GPU architecture the server is compiled for (e.g. ``"gfx1100"``).
    rocm_version : str
        ROCm release of the build toolchain and bundled runtime libraries.
    env : dict of str to str
        Extra container environment variables passed to every image service
        (for example, ``ROCR_VISIBLE_DEVICES`` to pin a specific GPU).
    """

    model_config = ConfigDict(extra="forbid")

    engines: dict[str, ImageEngineConfig] = {}
    models_dir: Path = Field(default=Path("~/.llms"), validate_default=True)
    ref: str = "3f8527a46c54ecf4cb4ed6003da8e8982283c73c"
    gpu_targets: str = "gfx1100"
    rocm_version: str = "7.2.4"
    env: dict[str, str] = {}
    gpus: list[str] = Field(default_factory=lambda: ["0"])

    @field_validator("env")
    @classmethod
    def _valid_env(cls, value: dict[str, str]) -> dict[str, str]:
        """Reject malformed env entries before writing Compose output."""
        return _check_env_map("image", value)

    @field_validator("gpus")
    @classmethod
    def _valid_gpus(cls, value: list[str]) -> list[str]:
        """Reject empty or malformed GPU id lists."""
        return _check_gpu_ids("image", value)

    @field_validator("engines")
    @classmethod
    def _valid_engines(cls, value: dict[str, ImageEngineConfig]) -> dict[str, ImageEngineConfig]:
        """Reject names unusable in a service name."""
        for name in value:
            _check_engine_name("Image", name)
        return value

    @field_validator("models_dir")
    @classmethod
    def _absolute_models_dir(cls, value: Path) -> Path:
        """Expand ``~`` and anchor relative paths so the container mount matches the host."""
        return value.expanduser().absolute()

    def services(self) -> dict[str, ImageEngineConfig]:
        """Return each engine's Compose service name and its settings."""
        return {f"image-{name}": engine for name, engine in self.engines.items()}


class TtsConfig(BaseModel):
    """Settings for the optional Kokoro server that reads replies aloud in Open WebUI.

    Attributes
    ----------
    enabled : bool
        Run Kokoro-FastAPI on the CPU as Compose service ``kokoro``, reachable
        inside the stack at ``http://kokoro:8880/v1``. Default is ``False``.
    image : str
        Kokoro-FastAPI CPU image, pinned to a release.
    voice : str
        Voice used when a request names none; Kokoro loads it at startup.
        Default is ``"af_heart"``.
    """

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    image: str = "ghcr.io/remsky/kokoro-fastapi-cpu:v0.9.0"
    voice: str = "af_heart"


SPEECH_SERVICE = "speech-breeze"


class SpeechConfig(BaseModel):
    """Settings for the optional Breeze TTS 2 container that clones voices and reads text aloud.

    Breeze runs under a supervisor that starts it for the first request and stops it
    when the gateway hands the GPU to another engine. The supervisor stays up, so the
    voice library and saved audio remain available while another model is loaded.

    Attributes
    ----------
    enabled : bool
        Run the speech container as Compose service ``speech-breeze`` and serve its
        Studio at ``/breeze/``. Default is ``False``.
    data_dir : Path
        Directory holding ``model/`` (the Breeze checkpoint, mounted read-only),
        ``library/`` (saved voices and audio) and ``cache/`` (compile caches kept
        between starts, which cut a start from about 94 s to about 43 s).
    ref : str
        Breeze TTS 2 inference code commit the image is built from.
    rocm_version : str
        ROCm release of the PyTorch base image.
    torch_version : str
        PyTorch release of the base image; Breeze pins ``torch==2.9.1``.
    args : list of str
        Extra ``breeze_infer.api`` options, such as ``--fast-depth-decoder``.
    workers : int
        Breeze processes a narration job speaks on at once, 1 or 2. Two finish a job about
        1.5 times faster than one and use about 21 of 24 GiB of GPU memory; the second
        starts with a job and stops when it ends. Single generations always use one.
        Default is 1.
    env : dict of str to str
        Extra container environment variables passed to the speech service
        (for example, ``ROCR_VISIBLE_DEVICES`` to pin a specific GPU).
    """

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    data_dir: Path = Field(default=Path("~/.llms/breeze"), validate_default=True)
    ref: str = "a43d19e718b322e1cb3b2aa66f6d37d7945f4b21"
    rocm_version: str = "7.2.4"
    torch_version: str = "2.9.1"
    args: list[str] = ["--fast-depth-decoder"]
    workers: int = Field(default=1, ge=1, le=2)
    env: dict[str, str] = {}
    gpus: list[str] = Field(default_factory=lambda: ["0"])

    @field_validator("env")
    @classmethod
    def _valid_env(cls, value: dict[str, str]) -> dict[str, str]:
        """Reject malformed env entries before writing Compose output."""
        return _check_env_map("speech", value)

    @field_validator("gpus")
    @classmethod
    def _valid_gpus(cls, value: list[str]) -> list[str]:
        """Reject empty or malformed GPU id lists."""
        return _check_gpu_ids("speech", value)

    @field_validator("data_dir")
    @classmethod
    def _absolute_data_dir(cls, value: Path) -> Path:
        """Expand ``~`` and anchor relative paths so the container mounts match the host."""
        return value.expanduser().absolute()

    def services(self) -> list[str]:
        """Return the Compose service names the speech engine runs as."""
        return [SPEECH_SERVICE] if self.enabled else []


RADIANCE_SERVICE = "radiance"


class PyroclastEngineConfig(BaseModel):
    """One Pyroclast engine container serving one GGUF model on a single GPU.

    Attributes
    ----------
    model : str
        Model id clients request through the gateway.
    args : list of str
        ``pyroclast serve`` arguments naming the model, drafter, vision
        projector, slots, and memory budgets.
    """

    model_config = ConfigDict(extra="forbid")

    model: str
    args: list[str] = []

    @field_validator("model")
    @classmethod
    def _valid_model(cls, value: str) -> str:
        """Reject ids that would break the gateway routing tables."""
        if not MODEL_ID.fullmatch(value):
            raise ValueError(
                f"Pyroclast model id {value!r} must be letters, digits, '.', '_', ':', '/' or '-'"
            )
        return value


class PyroclastConfig(BaseModel):
    """Settings for optional Pyroclast containers serving single-GPU MoE models.

    Attributes
    ----------
    engines : dict of str to PyroclastEngineConfig
        Engine name to its published model id and ``pyroclast serve`` arguments.
        Each entry runs as Compose service ``pyroclast-<name>``.
    models_dir : Path
        Host directory mounted read-only at the same absolute path inside each
        Pyroclast container.
    ref : str
        Pyroclast git commit compiled into the local image.
    gpu_targets : str
        AMD GPU architecture compiled into the Pyroclast binary.
    rocm_version : str
        ROCm release of the build toolchain and staged runtime libraries.
    kernels : str
        Comma-separated Pyroclast kernel families to compile.
    env : dict of str to str
        Extra container environment variables (for example,
        ``ROCR_VISIBLE_DEVICES`` to pin one card).
    gpus : list of str
        Logical GPU ids claimed by Pyroclast engines in the gateway arbiter.
    """

    model_config = ConfigDict(extra="forbid")

    engines: dict[str, PyroclastEngineConfig] = {}
    models_dir: Path = Field(default=Path("~/.llms"), validate_default=True)
    ref: str = "8ffb066a3353fbb77ce2dfbb7a7cafa1d4c233be"
    gpu_targets: str = "gfx1100"
    rocm_version: str = "7.2.4"
    kernels: str = "nemochonk,nemochonka,nemochonki,nemochonkm,qwen4,qwen4f,qwen4g,qwen4i,probe"
    env: dict[str, str] = {}
    gpus: list[str] = Field(default_factory=lambda: ["0"])

    @field_validator("env")
    @classmethod
    def _valid_env(cls, value: dict[str, str]) -> dict[str, str]:
        """Reject malformed env entries before writing Compose output."""
        return _check_env_map("pyroclast", value)

    @field_validator("gpus")
    @classmethod
    def _valid_gpus(cls, value: list[str]) -> list[str]:
        """Reject empty or malformed GPU id lists."""
        return _check_gpu_ids("pyroclast", value)

    @field_validator("engines")
    @classmethod
    def _valid_engines(
        cls, value: dict[str, PyroclastEngineConfig]
    ) -> dict[str, PyroclastEngineConfig]:
        """Reject engine names unusable in Compose service names."""
        for name in value:
            _check_engine_name("Pyroclast", name)
        return value

    @field_validator("models_dir")
    @classmethod
    def _absolute_models_dir(cls, value: Path) -> Path:
        """Expand ``~`` and anchor relative paths so container mounts match host paths."""
        return value.expanduser().absolute()

    def services(self) -> dict[str, PyroclastEngineConfig]:
        """Return each engine's Compose service name and settings."""
        return {f"pyroclast-{name}": engine for name, engine in self.engines.items()}


class RadianceConfig(BaseModel):
    """Settings for the optional Radiance Omni fleet container.

    Attributes
    ----------
    enabled : bool
        Run Radiance Omni as Compose service ``radiance``. Default is ``False``.
    image : str
        Published Radiance Omni container image.
    models_dir : Path
        Host directory holding ``.omni`` and ``.rad`` bundles, mounted read-only
        at the same absolute path.
    gpu_headroom_mib : int
        VRAM headroom left unclaimed per card in MiB. Default is 1024.
    host_mib : int or None
        Optional pinned host RAM cap in MiB.
    models : dict of str to dict
        Model id to Radiance YAML per-model settings (``model``, ``tp``,
        ``tp-wire``, ``kv-cache-dtype``, ``max-model-len``, ``max-num-seqs``,
        ``control-vector``, ``reasoning-effort``, etc.).
    env : dict of str to str
        Extra container environment variables passed to the ``radiance``
        service.
    gpus : list of str
        Logical GPU ids claimed by Radiance in the gateway arbiter.
    """

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    image: str = "ghcr.io/rkcth/radiance-omni:latest"
    models_dir: Path = Field(default=Path("~/.llms/radiance"), validate_default=True)
    gpu_headroom_mib: int = Field(default=1024, ge=64)
    host_mib: int | None = Field(default=None, ge=1024)
    models: dict[str, dict[str, object]] = {}
    env: dict[str, str] = {}
    gpus: list[str] = Field(default_factory=lambda: ["0"])

    @field_validator("env")
    @classmethod
    def _valid_env(cls, value: dict[str, str]) -> dict[str, str]:
        """Reject malformed env entries before writing Compose output."""
        return _check_env_map("radiance", value)

    @field_validator("gpus")
    @classmethod
    def _valid_gpus(cls, value: list[str]) -> list[str]:
        """Reject empty or malformed GPU id lists."""
        return _check_gpu_ids("radiance", value)

    @field_validator("models")
    @classmethod
    def _valid_models(cls, value: dict[str, dict[str, object]]) -> dict[str, dict[str, object]]:
        """Reject invalid model ids or entries missing a ``model`` path."""
        for model_id, entry in value.items():
            if not MODEL_ID.fullmatch(model_id):
                raise ValueError(
                    f"Radiance model id {model_id!r} must be letters, digits, "
                    "'.', '_', ':', '/' or '-'"
                )
            if not isinstance(entry.get("model"), str) or not str(entry["model"]).strip():
                raise ValueError(f"Radiance model {model_id!r} must configure a 'model' file path")
        return value

    @field_validator("models_dir")
    @classmethod
    def _absolute_models_dir(cls, value: Path) -> Path:
        """Expand ``~`` and anchor relative paths so container mounts match host paths."""
        return value.expanduser().absolute()

    def services(self) -> list[str]:
        """Return the Compose service names Radiance runs as."""
        return [RADIANCE_SERVICE] if (self.enabled and self.models) else []


class LokiConfig(BaseModel):
    """Top-level configuration for the loki stack.

    Attributes
    ----------
    url : str
        Local hostname to expose via Caddy. Default is ``"loki.local"``.
    ports : PortsConfig
        Host port assignments for each service.
    llama : LlamaConfig
        llama-server image and model settings.
    radiance : RadianceConfig
        Radiance Omni fleet image and model settings.
    pyroclast : PyroclastConfig
        Pyroclast single-GPU MoE engine image and model settings.
    strata : StrataConfig
        Strata image and model settings.
    image : ImageConfig
        Image generation engine settings.
    tts : TtsConfig
        Text-to-speech server settings.
    speech : SpeechConfig
        Breeze TTS 2 voice cloning engine settings.
    preload : str or None
        Id of a text model the gateway loads when it starts, so the first
        request skips the load. ``None`` (the default) loads nothing until a
        request arrives.
    kiwix_files : list of KiwixFile
        ZIM files to download during setup.
    """

    model_config = ConfigDict(extra="forbid")

    url: str = "loki.local"
    ports: PortsConfig = PortsConfig()
    llama: LlamaConfig = Field(default_factory=LlamaConfig)
    radiance: RadianceConfig = Field(default_factory=RadianceConfig)
    pyroclast: PyroclastConfig = Field(default_factory=PyroclastConfig)
    strata: StrataConfig = Field(default_factory=StrataConfig)
    image: ImageConfig = Field(default_factory=ImageConfig)
    tts: TtsConfig = Field(default_factory=TtsConfig)
    speech: SpeechConfig = Field(default_factory=SpeechConfig)
    preload: str | None = None
    kiwix_files: list[KiwixFile] = []

    @field_validator("preload")
    @classmethod
    def _valid_preload(cls, value: str | None) -> str | None:
        """Reject ids that would break the gateway's environment variable."""
        if value is not None and not MODEL_ID.fullmatch(value):
            raise ValueError(
                f"preload model id {value!r} must be letters, digits, '.', '_', ':', '/' or '-'"
            )
        return value

    def engine_services(self) -> list[str]:
        """Return the Compose services that serve models, in gateway listing order."""
        return [
            "llama",
            *self.radiance.services(),
            *self.pyroclast.services(),
            *self.strata.services(),
            *self.image.services(),
            *self.speech.services(),
        ]

    def engine_gpus(self) -> dict[str, list[str]]:
        """Return each configured engine service mapped to the logical GPU ids it claims."""
        mapping: dict[str, list[str]] = {"llama": list(self.llama.gpus)}
        for name in self.radiance.services():
            mapping[name] = list(self.radiance.gpus)
        for name in self.pyroclast.services():
            mapping[name] = list(self.pyroclast.gpus)
        for name in self.strata.services():
            mapping[name] = list(self.strata.gpus)
        for name in self.image.services():
            mapping[name] = list(self.image.gpus)
        for name in self.speech.services():
            mapping[name] = list(self.speech.gpus)
        return mapping


def load_config(path: Path | None = None) -> LokiConfig:
    """Load and validate config.yaml, returning a LokiConfig instance.

    Parameters
    ----------
    path : Path or None, optional
        Explicit path to the config file. If ``None``, defaults to
        ``$LOKI_ROOT/config.yaml`` when ``LOKI_ROOT`` is set, otherwise
        ``./config.yaml`` relative to the current working directory.

    Returns
    -------
    LokiConfig
        Validated configuration parsed from the YAML file.

    Raises
    ------
    SystemExit
        If the config file does not exist or contains invalid YAML.
    """
    config_path = path or _default_root() / "config.yaml"
    try:
        with open(config_path) as f:
            data = yaml.safe_load(f) or {}
    except FileNotFoundError:
        raise SystemExit(
            f"Error: config file not found: {config_path}\n"
            "Run 'loki setup' to create it from the bundled defaults."
        ) from None
    except yaml.YAMLError as exc:
        raise SystemExit(f"Error: invalid YAML in {config_path}: {exc}") from exc
    return LokiConfig.model_validate(data)


def kiwix_dir() -> Path:
    """Return the path to the kiwix data directory under ``LOKI_ROOT``.

    Returns
    -------
    Path
        ``<LOKI_ROOT>/data/kiwix``
    """
    return _default_root() / "data" / "kiwix"


def caddyfile_path() -> Path:
    """Return the path to the Caddyfile under ``LOKI_ROOT``.

    Returns
    -------
    Path
        ``<LOKI_ROOT>/Caddyfile``
    """
    return _default_root() / "Caddyfile"


def env_file_path() -> Path:
    """Return the path to the generated ``.env`` file under ``LOKI_ROOT``.

    Returns
    -------
    Path
        ``<LOKI_ROOT>/.env``
    """
    return _default_root() / ".env"


def llama_env_path() -> Path:
    """Return the path to the generated ``llama.env`` file under ``LOKI_ROOT``.

    Returns
    -------
    Path
        ``<LOKI_ROOT>/llama.env``
    """
    return _default_root() / "llama.env"


def radiance_config_path() -> Path:
    """Return the path to the generated ``radiance.yaml`` file under ``LOKI_ROOT``.

    Returns
    -------
    Path
        ``<LOKI_ROOT>/radiance.yaml``
    """
    return _default_root() / "radiance.yaml"


def radiance_api_key(env_path: Path | None = None) -> str:
    """Return the internal bearer token shared between gateway and Radiance.

    Reuses an existing ``RADIANCE_API_KEY`` entry from ``.env`` when present,
    generating a new random token otherwise.

    Parameters
    ----------
    env_path : Path or None, optional
        Path to ``.env``; defaults to :func:`env_file_path`.

    Returns
    -------
    str
        48-character hex bearer token.
    """
    path = env_path or env_file_path()
    if path.is_file():
        for line in path.read_text().splitlines():
            if line.startswith("RADIANCE_API_KEY="):
                existing = line.partition("=")[2].strip()
                if existing:
                    return existing
    return secrets.token_hex(24)


def loki_root() -> Path:
    """Return the working root directory (``LOKI_ROOT`` env var or ``cwd``).

    Returns
    -------
    Path
        The resolved root directory; equivalent to ``_default_root()``.
    """
    return _default_root()


def avahi_pid_file() -> Path:
    """Return the path to the avahi-publish PID file under ``LOKI_ROOT``.

    Returns
    -------
    Path
        ``<LOKI_ROOT>/.avahi.pid``
    """
    return _default_root() / ".avahi.pid"


def models_preset_path() -> Path:
    """Return the path to the generated llama-server models preset under ``LOKI_ROOT``.

    Returns
    -------
    Path
        ``<LOKI_ROOT>/models.ini``
    """
    return _default_root() / "models.ini"


def engines_compose_path() -> Path:
    """Return the path to the generated Compose file for engines and optional services.

    Returns
    -------
    Path
        ``<LOKI_ROOT>/compose.engines.yaml``
    """
    return _default_root() / "compose.engines.yaml"


GATEWAY_SOURCES = ("Dockerfile", "requirements.txt", "gateway.py")


def gateway_dir() -> Path:
    """Return the gateway image's build context under ``LOKI_ROOT``.

    Returns
    -------
    Path
        ``<LOKI_ROOT>/gateway``
    """
    return _default_root() / "gateway"


def gateway_tag(source_dir: Path) -> str:
    """Return an image tag that changes whenever the gateway's build inputs change.

    Parameters
    ----------
    source_dir : Path
        Directory holding the gateway's Dockerfile, requirements, and source.

    Returns
    -------
    str
        First 12 hex digits of a SHA-256 over the build inputs.

    Raises
    ------
    OSError
        If a build input is missing or unreadable.
    """
    digest = hashlib.sha256()
    for name in GATEWAY_SOURCES:
        digest.update(name.encode() + b"\0" + (source_dir / name).read_bytes() + b"\0")
    return digest.hexdigest()[:12]


SPEECH_SOURCES = (
    "Dockerfile",
    "constraints.txt",
    "speech_supervisor.py",
    "narration.py",
    "textimport.py",
    "studio/index.html",
)


def speech_dir() -> Path:
    """Return the speech image's build context under ``LOKI_ROOT``.

    Returns
    -------
    Path
        ``<LOKI_ROOT>/speech``
    """
    return _default_root() / "speech"


def speech_tag(source_dir: Path) -> str:
    """Return an image tag part that changes whenever the speech image's build inputs change.

    Parameters
    ----------
    source_dir : Path
        Directory holding the speech image's Dockerfile, constraints, supervisor,
        narration and import modules, and Studio.

    Returns
    -------
    str
        First 12 hex digits of a SHA-256 over the build inputs.

    Raises
    ------
    OSError
        If a build input is missing or unreadable.
    """
    digest = hashlib.sha256()
    for name in SPEECH_SOURCES:
        digest.update(name.encode() + b"\0" + (source_dir / name).read_bytes() + b"\0")
    return digest.hexdigest()[:12]


PYROCLAST_SOURCES = ("Dockerfile", "requirements.txt", "pyroclast_supervisor.py")


def pyroclast_dir() -> Path:
    """Return the Pyroclast image's build context under ``LOKI_ROOT``.

    Returns
    -------
    Path
        ``<LOKI_ROOT>/pyroclast``
    """
    return _default_root() / "pyroclast"


def pyroclast_tag(source_dir: Path) -> str:
    """Return an image tag part that changes whenever Pyroclast's build inputs change.

    Parameters
    ----------
    source_dir : Path
        Directory holding Pyroclast's Dockerfile, requirements, and supervisor.

    Returns
    -------
    str
        First 12 hex digits of a SHA-256 over the build inputs.

    Raises
    ------
    OSError
        If a build input is missing or unreadable.
    """
    digest = hashlib.sha256()
    for name in PYROCLAST_SOURCES:
        digest.update(name.encode() + b"\0" + (source_dir / name).read_bytes() + b"\0")
    return digest.hexdigest()[:12]


def image_names(
    config: LokiConfig, gateway: str, speech: str = "", pyroclast: str = ""
) -> dict[str, str]:
    """Return the ``repo:tag`` each locally built Compose service runs.

    Tags carry every build input, so changing the GPU target, ROCm version,
    or commit names a new image and an existing image is not rebuilt in place.

    Parameters
    ----------
    config : LokiConfig
        Configuration holding each engine's build settings.
    gateway : str
        Tag from :func:`gateway_tag`.
    speech : str, optional
        Tag from :func:`speech_tag`; empty (the default) when the speech image is not built.
    pyroclast : str, optional
        Tag from :func:`pyroclast_tag`; empty (the default) when Pyroclast is not built.

    Returns
    -------
    dict of str to str
        Service name (``llama``, ``pyroclast``, ``strata``, ``image``, ``speech``, ``gateway``)
        to image name.
    """
    llama, pyro = config.llama, config.pyroclast
    strata, image, breeze = config.strata, config.image, config.speech
    llama_ref = (
        f"{llama.ref[:12]}-{llama.rdna_boosts_ref[:12]}" if llama.rdna_boosts_ref else llama.ref
    )
    pyro_kernels = hashlib.sha256(pyro.kernels.encode()).hexdigest()[:8]
    return {
        "llama": f"loki-llama:{llama.gpu_targets}-rocm{llama.rocm_version}-{llama_ref}",
        "pyroclast": (
            f"loki-pyroclast:{pyro.gpu_targets}-rocm{pyro.rocm_version}"
            f"-{pyro.ref[:12]}-{pyro_kernels}-{pyroclast}"
        ),
        "strata": f"loki-strata:{strata.gpu_targets}-rocm{strata.rocm_version}-{strata.ref}",
        "image": f"loki-image:{image.gpu_targets}-rocm{image.rocm_version}-{image.ref}",
        "speech": (
            f"loki-speech:rocm{breeze.rocm_version}-torch{breeze.torch_version}"
            f"-{breeze.ref[:12]}-{speech}"
        ),
        "gateway": f"loki-gateway:{gateway}",
    }


def build_caddyfile(caddy_url: str) -> str:
    """Return the Caddyfile content that routes a URL to Open WebUI, the dashboard, and the Studio.

    ``/strata`` and ``/breeze`` and everything under them go to the gateway, which
    serves the live Strata engine's dashboard and the Breeze Studio; every other
    path goes to Open WebUI.

    Parameters
    ----------
    caddy_url : str
        Local hostname to expose (e.g. ``"loki.local"``).

    Returns
    -------
    str
        Caddyfile configuration as a string.
    """
    return (
        f"# Route the Strata dashboard and Breeze Studio to the gateway, the rest to Open WebUI.\n"
        f"http://{caddy_url} {{\n"
        f"\thandle /strata* {{\n"
        f"\t\treverse_proxy gateway:8080\n"
        f"\t}}\n"
        f"\thandle /breeze* {{\n"
        f"\t\treverse_proxy gateway:8080\n"
        f"\t}}\n"
        f"\thandle {{\n"
        f"\t\treverse_proxy open-webui:8080\n"
        f"\t}}\n"
        f"}}\n"
    )


def build_env_file(config: LokiConfig, images: dict[str, str], radiance_key: str = "") -> str:
    """Return .env file content with ports, images, and engine settings for Docker Compose.

    Parameters
    ----------
    config : LokiConfig
        Configuration whose ports and engine settings are written to the file.
    images : dict of str to str
        Image names from :func:`image_names`.
    radiance_key : str, optional
        Internal bearer token shared between gateway and Radiance when Radiance
        is enabled. Empty by default.

    Returns
    -------
    str
        Contents of the .env file as a string.
    """
    ports, llama = config.ports, config.llama
    engines = ",".join(f"{name}=http://{name}:8080" for name in config.engine_services())
    image_models = ",".join(
        f"{name}={engine.model}" for name, engine in config.image.services().items()
    )
    engine_gpus = ",".join(
        f"{name}={'+'.join(gpus)}" for name, gpus in config.engine_gpus().items()
    )
    has_radiance = bool(config.radiance.services())
    token_value = radiance_key if has_radiance else ""
    engine_tokens = f"{RADIANCE_SERVICE}={token_value}" if token_value else ""
    return (
        "# Generated by loki from config.yaml; do not edit by hand.\n"
        f"CADDY_PORT={ports.caddy}\n"
        f"KIWIX_PORT={ports.kiwix}\n"
        f"API_PORT={ports.api}\n"
        f"LOKI_ENGINES={engines}\n"
        f"LOKI_IMAGE_MODELS={image_models}\n"
        f"LOKI_ENGINE_GPUS={engine_gpus}\n"
        f"LOKI_ENGINE_TOKENS={engine_tokens}\n"
        f"RADIANCE_API_KEY={token_value}\n"
        f"LOKI_PRELOAD={config.preload or ''}\n"
        f"GATEWAY_IMAGE={images['gateway']}\n"
        f"LLAMA_IMAGE={images['llama']}\n"
        f"LLAMA_MODELS_DIR={llama.models_dir}\n"
        f"LLAMA_CPP_REF={llama.ref}\n"
        f"RDNA_BOOSTS_REF={llama.rdna_boosts_ref}\n"
        f"LLAMA_GPU_TARGETS={llama.gpu_targets}\n"
        f"LLAMA_ROCM_VERSION={llama.rocm_version}\n"
        f"LLAMA_MAX_LOADED={llama.max_loaded}\n"
    )


def build_radiance_config(config: LokiConfig) -> str:
    """Return ``radiance.yaml`` content mounted into the ``radiance`` container.

    Parameters
    ----------
    config : LokiConfig
        Configuration supplying ``radiance`` fleet and model settings.

    Returns
    -------
    str
        YAML configuration text with a generated header comment.
    """
    rad = config.radiance
    memory: dict[str, object] = {"gpu-headroom-mib": rad.gpu_headroom_mib}
    if rad.host_mib is not None:
        memory["host-mib"] = rad.host_mib
    models: dict[str, dict[str, object]] = {}
    for model_id, settings in rad.models.items():
        # Default to lazy load and full unload so gateway swaps release VRAM and RAM
        merged: dict[str, object] = {"preload": False, "park": "unload"}
        merged.update(settings)
        models[model_id] = merged
    payload: dict[str, object] = {
        "server": {
            "host": "0.0.0.0",  # noqa: S104 (compose network only)
            "port": 8080,
            "api-key-env": "RADIANCE_API_KEY",
        },
        "memory": memory,
        "models": models,
    }
    header = "# Generated by loki from config.yaml; do not edit by hand.\n"
    return header + yaml.safe_dump(payload, sort_keys=False)


def build_llama_env_file(config: LokiConfig) -> str:
    """Return ``llama.env`` content passed into the ``llama`` container via ``env_file``.

    Parameters
    ----------
    config : LokiConfig
        Configuration supplying ``llama.env``.

    Returns
    -------
    str
        Line-oriented env file text with a generated header comment.
    """
    lines = ["# Generated by loki from config.yaml; do not edit by hand."]
    lines.extend(f"{key}={val}" for key, val in config.llama.env.items())
    return "\n".join(lines) + "\n"


def device_groups() -> list[str]:
    """Return the numeric group ids that own the GPU device nodes.

    A container run as the host user needs these groups to open ``/dev/kfd`` and the
    render nodes; the groups' names do not exist inside every image, so ids are used.

    Returns
    -------
    list of str
        Sorted distinct group ids, empty when no GPU device node exists.
    """
    nodes = [Path("/dev/kfd"), *sorted(Path("/dev/dri").glob("render*"))]
    gids = {node.stat().st_gid for node in nodes if node.exists()}
    return [str(gid) for gid in sorted(gids)]


def build_engines_compose(config: LokiConfig, images: dict[str, str], root: Path) -> str:
    """Return a Compose file with one service per configured engine, plus Kokoro if enabled.

    Generates optional ``radiance``, ``pyroclast-<name>``, ``strata-<name>``,
    ``image-<name>``, ``speech-breeze``, and CPU-only ``kokoro`` services.
    Every Strata, Pyroclast, and image service mounts its model directory
    read-only at its host path so paths inside arguments and engine configs
    resolve unchanged. The Radiance service mounts ``models_dir`` read-only and
    binds the generated ``radiance.yaml`` at ``/etc/radiance.yaml``.

    The Breeze speech service mounts its checkpoint read-only and its library
    and compile cache read-write, and passes the configured Breeze options as
    its command. Kokoro runs its published CPU image with no GPU devices, so it
    does not contend with GPU engines.

    Parameters
    ----------
    config : LokiConfig
        Configuration supplying engine sections and optional Kokoro settings.
    images : dict of str to str
        Image names from :func:`image_names`.
    root : Path
        Repository root holding build contexts and generated ``radiance.yaml``.

    Returns
    -------
    str
        Compose YAML; its ``services`` mapping is empty when no optional engine
        or Kokoro is configured.
    """
    # Give each service its own dicts so the YAML carries no anchors
    strata = config.strata
    data_dir = str(strata.data_dir)
    services: dict[str, dict[str, object]] = {
        service: {
            "build": {
                "context": str(root / "strata"),
                "args": {
                    "STRATA_REF": strata.ref,
                    "GPU_TARGETS": strata.gpu_targets,
                    "ROCM_VERSION": strata.rocm_version,
                },
            },
            "image": images["strata"],
            "container_name": f"loki-{service}",
            "restart": "unless-stopped",
            "devices": ["/dev/kfd", "/dev/dri"],
            "security_opt": ["seccomp=unconfined"],
            "ulimits": {"memlock": -1},
            # Strata answers only Host names it knows, and the gateway calls it by service name
            "environment": [f"STRATA_ALLOWED_HOSTS={service}"],
            "volumes": [
                f"{data_dir}:{data_dir}:ro",
                {
                    "type": "bind",
                    "source": str(config_file),
                    "target": "/etc/strata/strata.json",
                    "read_only": True,
                    "bind": {"create_host_path": False},
                },
            ],
            "networks": ["loki-net"],
        }
        for service, config_file in strata.services().items()
    }

    # Add the Radiance Omni fleet container when configured
    rad = config.radiance
    if rad.services():
        rad_models_dir = str(rad.models_dir)
        services[RADIANCE_SERVICE] = {
            "image": rad.image,
            "container_name": f"loki-{RADIANCE_SERVICE}",
            "restart": "unless-stopped",
            "ipc": "host",
            "devices": ["/dev/kfd", "/dev/dri"],
            "security_opt": ["seccomp=unconfined"],
            "ulimits": {"memlock": -1, "core": 0},
            "environment": [
                "HSA_ENABLE_COREDUMP=0",
                "RADIANCE_API_KEY=${RADIANCE_API_KEY}",
                *(f"{key}={val}" for key, val in rad.env.items()),
            ],
            "volumes": [
                f"{rad_models_dir}:{rad_models_dir}:ro",
                {
                    "type": "bind",
                    "source": str(root / "radiance.yaml"),
                    "target": "/etc/radiance.yaml",
                    "read_only": True,
                    "bind": {"create_host_path": False},
                },
            ],
            "command": ["--config", "/etc/radiance.yaml"],
            "networks": ["loki-net"],
        }

    # Add one Pyroclast container per configured Pyroclast engine
    pyro = config.pyroclast
    pyro_models_dir = str(pyro.models_dir)
    for service, engine in pyro.services().items():
        services[service] = {
            "build": {
                "context": str(root / "pyroclast"),
                "args": {
                    "PYROCLAST_REF": pyro.ref,
                    "GPU_TARGETS": pyro.gpu_targets,
                    "ROCM_VERSION": pyro.rocm_version,
                    "PYROCLAST_KERNELS": pyro.kernels,
                },
            },
            "image": images["pyroclast"],
            "container_name": f"loki-{service}",
            "restart": "unless-stopped",
            "devices": ["/dev/kfd", "/dev/dri"],
            "security_opt": ["seccomp=unconfined"],
            "ulimits": {"memlock": -1},
            "environment": [
                f"PYROCLAST_MODEL_ID={engine.model}",
                *(f"{key}={val}" for key, val in pyro.env.items()),
            ],
            "volumes": [f"{pyro_models_dir}:{pyro_models_dir}:ro"],
            "command": list(engine.args),
            "networks": ["loki-net"],
        }

    # Add one sd-server container per image engine
    image = config.image
    models_dir = str(image.models_dir)
    for service, engine in image.services().items():
        service_def: dict[str, object] = {
            "build": {
                "context": str(root / "image"),
                "args": {
                    "SD_CPP_REF": image.ref,
                    "GPU_TARGETS": image.gpu_targets,
                    "ROCM_VERSION": image.rocm_version,
                },
            },
            "image": images["image"],
            "container_name": f"loki-{service}",
            "restart": "unless-stopped",
            "devices": ["/dev/kfd", "/dev/dri"],
            "security_opt": ["seccomp=unconfined"],
            "volumes": [f"{models_dir}:{models_dir}:ro"],
            "command": list(engine.args),
            "networks": ["loki-net"],
        }
        if image.env:
            service_def["environment"] = [f"{key}={val}" for key, val in image.env.items()]
        services[service] = service_def

    # Add the Breeze speech engine, run as the host user so its library files belong to that user
    speech = config.speech
    if speech.enabled:
        data = str(speech.data_dir)
        services[SPEECH_SERVICE] = {
            "build": {
                "context": str(root / "speech"),
                "args": {
                    "ROCM_VERSION": speech.rocm_version,
                    "TORCH_VERSION": speech.torch_version,
                    "BREEZE_REF": speech.ref,
                },
            },
            "image": images["speech"],
            "container_name": f"loki-{SPEECH_SERVICE}",
            "restart": "unless-stopped",
            "init": True,
            "user": f"{os.getuid()}:{os.getgid()}",
            "group_add": device_groups(),
            "devices": ["/dev/kfd", "/dev/dri"],
            "security_opt": ["seccomp=unconfined"],
            "environment": [
                "HOME=/tmp/home",
                "HF_HUB_OFFLINE=1",
                "TRANSFORMERS_OFFLINE=1",
                "TORCHINDUCTOR_CACHE_DIR=/cache/inductor",
                "TRITON_CACHE_DIR=/cache/triton",
                "MIOPEN_USER_DB_PATH=/cache/miopen",
                "MIOPEN_CUSTOM_CACHE_DIR=/cache/miopen",
                f"SPEECH_WORKERS={speech.workers}",
                *(f"{key}={val}" for key, val in speech.env.items()),
            ],
            "volumes": [
                f"{data}/model:/model:ro",
                f"{data}/library:/data",
                f"{data}/cache:/cache",
            ],
            "command": list(speech.args),
            "networks": ["loki-net"],
        }

    # Add the text-to-speech server, which runs on the CPU only
    tts = config.tts
    if tts.enabled:
        services["kokoro"] = {
            "image": tts.image,
            "container_name": "loki-kokoro",
            "restart": "unless-stopped",
            "environment": ["API_LOG_LEVEL=WARNING", f"DEFAULT_VOICE={tts.voice}"],
            "networks": ["loki-net"],
        }

    header = "# Generated by loki from config.yaml; do not edit by hand.\n"
    return header + yaml.safe_dump({"services": services}, sort_keys=False)
