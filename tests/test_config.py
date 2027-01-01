"""Tests for config.py: YAML loading, path resolution, image names, and generated files."""

import textwrap

import pytest
import yaml
from pydantic import ValidationError

from loki.config import (
    DEFAULT_PRESET_SETTINGS,
    REPO_ROOT,
    ImageConfig,
    ImageEngineConfig,
    LlamaConfig,
    LokiConfig,
    PortsConfig,
    PyroclastConfig,
    PyroclastEngineConfig,
    RadianceConfig,
    SpeechConfig,
    StrataConfig,
    TtsConfig,
    build_caddyfile,
    build_engines_compose,
    build_env_file,
    build_llama_env_file,
    build_radiance_config,
    caddyfile_path,
    device_groups,
    engines_compose_path,
    env_file_path,
    gateway_tag,
    image_names,
    kiwix_dir,
    llama_env_path,
    load_config,
    models_preset_path,
    pyroclast_tag,
    radiance_api_key,
    radiance_config_path,
    speech_tag,
)


def test_load_config_parses_kiwix_files(tmp_path):
    """load_config returns a LokiConfig with a populated kiwix_files list."""
    config_text = textwrap.dedent("""\
        kiwix_files:
          - name: wikipedia_en_test
            url: https://download.kiwix.org/zim/wikipedia/wikipedia_en_test.zim
    """)
    config_file = tmp_path / "config.yaml"
    config_file.write_text(config_text)

    config = load_config(config_file)

    assert len(config.kiwix_files) == 1
    assert config.kiwix_files[0].name == "wikipedia_en_test"
    assert config.kiwix_files[0].url.endswith(".zim")


def test_load_config_parses_llama_section(tmp_path):
    """load_config reads the llama image settings and replaces the default preset settings."""
    config_text = textwrap.dedent(f"""\
        llama:
          models_dir: {tmp_path / "models"}
          ref: deadbeef
          gpu_targets: gfx1201
          rocm_version: 7.2.4
          max_loaded: 2
          defaults:
            n-gpu-layers: 40
            jinja: true
    """)
    config_file = tmp_path / "config.yaml"
    config_file.write_text(config_text)

    llama = load_config(config_file).llama

    assert llama.models_dir == tmp_path / "models"
    assert (llama.ref, llama.gpu_targets, llama.max_loaded) == ("deadbeef", "gfx1201", 2)
    assert llama.defaults == {"n-gpu-layers": 40, "jinja": True}


def test_load_config_empty_lists(tmp_path):
    """load_config handles configs with an empty kiwix_files list."""
    config_file = tmp_path / "config.yaml"
    config_file.write_text("kiwix_files: []\n")

    config = load_config(config_file)

    assert config.kiwix_files == []


@pytest.mark.parametrize(
    "text",
    [
        "ollama_models:\n  - llama3:8b\n",
        "ports:\n  ollama: 11434\n",
        "ports:\n  llama: 8090\n",
        "llama:\n  model_dir: /x\n",
    ],
    ids=["ollama-models", "ollama-port", "retired-llama-port", "misspelled-llama-key"],
)
def test_load_config_rejects_unknown_keys(tmp_path, text):
    """load_config fails loudly on keys it does not understand, including retired Ollama keys."""
    config_file = tmp_path / "config.yaml"
    config_file.write_text(text)

    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        load_config(config_file)


def test_load_config_applies_defaults_for_missing_keys(tmp_path):
    """load_config fills in model defaults when optional keys are absent."""
    config_file = tmp_path / "config.yaml"
    config_file.write_text("{}\n")

    config = load_config(config_file)

    assert config.url == "loki.local"
    assert config.ports.caddy == 80
    assert config.ports.kiwix == 8080
    assert config.ports.api == 8090
    assert config.llama.defaults == DEFAULT_PRESET_SETTINGS
    assert config.strata.engines == {}
    assert config.engine_services() == ["llama"]


def test_load_config_raises_on_invalid_port_type(tmp_path):
    """load_config raises a ValidationError when a port value is not an integer."""
    config_file = tmp_path / "config.yaml"
    config_file.write_text("ports:\n  caddy: not_a_number\n")

    with pytest.raises(ValidationError):
        load_config(config_file)


def test_load_config_raises_on_missing_kiwix_url(tmp_path):
    """load_config raises a ValidationError when a kiwix_files entry is missing the url field."""
    config_file = tmp_path / "config.yaml"
    config_file.write_text("kiwix_files:\n  - name: test\n")

    with pytest.raises(ValidationError):
        load_config(config_file)


def test_load_config_raises_on_missing_file(tmp_path):
    """load_config exits with a clear message when config.yaml does not exist."""
    with pytest.raises(SystemExit, match="not found"):
        load_config(tmp_path / "nonexistent.yaml")


def test_load_config_raises_on_malformed_yaml(tmp_path):
    """load_config exits with a clear message when the YAML is syntactically invalid."""
    bad_config = tmp_path / "config.yaml"
    bad_config.write_text(":\n  bad: [unclosed\n")
    with pytest.raises(SystemExit, match="invalid YAML"):
        load_config(bad_config)


def test_kiwix_dir_is_under_loki_root(monkeypatch, tmp_path):
    """kiwix_dir returns a path inside the directory set by LOKI_ROOT."""
    monkeypatch.setenv("LOKI_ROOT", str(tmp_path))
    assert kiwix_dir() == tmp_path / "data" / "kiwix"


def test_repo_root_contains_pyproject():
    """REPO_ROOT points to the actual repository root (contains pyproject.toml)."""
    assert (REPO_ROOT / "pyproject.toml").exists()


def test_build_caddyfile_contains_url():
    """build_caddyfile returns content that routes the given URL to Open WebUI."""
    result = build_caddyfile("loki.local")
    assert "http://loki.local" in result
    assert "reverse_proxy open-webui:8080" in result


def test_build_caddyfile_sends_the_strata_dashboard_to_the_gateway():
    """Paths under /strata go to the gateway, ahead of the Open WebUI catch-all."""
    result = build_caddyfile("loki.local")

    assert "\thandle /strata* {\n\t\treverse_proxy gateway:8080" in result
    assert result.index("gateway:8080") < result.index("open-webui:8080")


def test_build_caddyfile_sends_the_breeze_studio_to_the_gateway():
    """Paths under /breeze go to the gateway, ahead of the Open WebUI catch-all."""
    result = build_caddyfile("loki.local")

    assert "\thandle /breeze* {\n\t\treverse_proxy gateway:8080" in result
    assert result.index("handle /breeze*") < result.index("open-webui:8080")


def test_build_caddyfile_uses_custom_url():
    """build_caddyfile uses the provided URL, not the default."""
    result = build_caddyfile("myserver.local")
    assert "http://myserver.local" in result
    assert "loki.local" not in result


def test_loki_config_default_url_is_local_tld():
    """LokiConfig defaults to a .local TLD for mDNS compatibility."""
    assert LokiConfig().url.endswith(".local")


def test_models_dir_expands_home(monkeypatch, tmp_path):
    """A models_dir starting with ~ resolves against the user's home directory."""
    monkeypatch.setenv("HOME", str(tmp_path))
    assert LlamaConfig(models_dir="~/weights").models_dir == tmp_path / "weights"


def test_default_models_dir_expands_home(monkeypatch, tmp_path):
    """The default models_dir is expanded too, so the container mount path is absolute."""
    monkeypatch.setenv("HOME", str(tmp_path))
    assert LlamaConfig().models_dir == tmp_path / ".llms"


def test_relative_models_dir_becomes_absolute(monkeypatch, tmp_path):
    """A relative models_dir is anchored to the current directory."""
    monkeypatch.chdir(tmp_path)
    assert LlamaConfig(models_dir="models").models_dir == tmp_path / "models"


def test_default_preset_settings_are_not_shared_between_configs():
    """Mutating one config's defaults leaves new configs untouched."""
    first = LlamaConfig()
    first.defaults["n-gpu-layers"] = 1
    assert LlamaConfig().defaults["n-gpu-layers"] == DEFAULT_PRESET_SETTINGS["n-gpu-layers"]


def test_models_preset_path_is_under_loki_root(monkeypatch, tmp_path):
    """models_preset_path returns models.ini inside the LOKI_ROOT directory."""
    monkeypatch.setenv("LOKI_ROOT", str(tmp_path))
    assert models_preset_path() == tmp_path / "models.ini"


def test_caddyfile_path_is_under_loki_root(monkeypatch, tmp_path):
    """caddyfile_path returns the Caddyfile path inside the LOKI_ROOT directory."""
    monkeypatch.setenv("LOKI_ROOT", str(tmp_path))
    assert caddyfile_path() == tmp_path / "Caddyfile"


def test_ports_config_defaults():
    """PortsConfig provides default values when no ports are specified."""
    ports = PortsConfig()
    assert ports.caddy == 80
    assert ports.kiwix == 8080
    assert ports.api == 8090


def test_ports_config_partial_override():
    """PortsConfig uses the provided value for a given key and defaults for the rest."""
    ports = PortsConfig(kiwix=9090)
    assert ports.kiwix == 9090
    assert ports.caddy == 80
    assert ports.api == 8090


def test_ports_config_full_override():
    """PortsConfig accepts fully custom port values."""
    ports = PortsConfig(caddy=8000, kiwix=9090, api=9000)
    assert ports.caddy == 8000
    assert ports.kiwix == 9090
    assert ports.api == 9000


IMAGES = {
    "llama": "loki-llama:x",
    "pyroclast": "loki-pyroclast:p",
    "strata": "loki-strata:y",
    "image": "loki-image:w",
    "speech": "loki-speech:v",
    "gateway": "loki-gateway:z",
}
QWEN_IMAGE = ImageEngineConfig(
    model="qwen-image-2.1-q8_0", args=["--diffusion-model", "/m/q.gguf", "--steps", "20"]
)


def test_build_env_file_contains_all_ports():
    """build_env_file returns content with CADDY_PORT, KIWIX_PORT, and API_PORT."""
    lines = build_env_file(LokiConfig(), IMAGES).splitlines()
    assert "CADDY_PORT=80" in lines
    assert "KIWIX_PORT=8080" in lines
    assert "API_PORT=8090" in lines


def test_build_env_file_uses_custom_ports():
    """build_env_file reflects custom port values."""
    config = LokiConfig(ports=PortsConfig(caddy=8000, kiwix=9090, api=9000))
    lines = build_env_file(config, IMAGES).splitlines()
    assert "CADDY_PORT=8000" in lines
    assert "KIWIX_PORT=9090" in lines
    assert "API_PORT=9000" in lines


def test_build_env_file_contains_llama_build_settings(tmp_path):
    """build_env_file passes the models mount, image, and build arguments to Compose."""
    llama = LlamaConfig(
        models_dir=tmp_path,
        ref="deadbeef",
        gpu_targets="gfx1201",
        rocm_version="7.2.4",
        max_loaded=2,
    )

    lines = build_env_file(LokiConfig(llama=llama), IMAGES).splitlines()

    assert "LLAMA_IMAGE=loki-llama:x" in lines
    assert f"LLAMA_MODELS_DIR={tmp_path}" in lines
    assert "LLAMA_CPP_REF=deadbeef" in lines
    assert "RDNA_BOOSTS_REF=" in lines
    assert "LLAMA_GPU_TARGETS=gfx1201" in lines
    assert "LLAMA_MAX_LOADED=2" in lines
    assert "LLAMA_ROCM_VERSION=7.2.4" in lines
    assert "GATEWAY_IMAGE=loki-gateway:z" in lines


def test_build_env_file_includes_rdna_boosts_ref():
    """build_env_file passes RDNA_BOOSTS_REF when configured."""
    llama = LlamaConfig(ref="96585a55b40f7262", rdna_boosts_ref="07868150fafbaf20")

    lines = build_env_file(LokiConfig(llama=llama), IMAGES).splitlines()

    assert "LLAMA_CPP_REF=96585a55b40f7262" in lines
    assert "RDNA_BOOSTS_REF=07868150fafbaf20" in lines


def test_build_llama_env_file_renders_entries():
    """build_llama_env_file writes each llama container env entry after the header."""
    llama = LlamaConfig(
        env={
            "ROCR_VISIBLE_DEVICES": "GPU-1,GPU-2",
            "MOE_HOST_POOL_RAM_PCT": "55",
        }
    )

    lines = build_llama_env_file(LokiConfig(llama=llama)).splitlines()

    assert lines[0].startswith("# Generated")
    assert lines[1:] == [
        "ROCR_VISIBLE_DEVICES=GPU-1,GPU-2",
        "MOE_HOST_POOL_RAM_PCT=55",
    ]


@pytest.mark.parametrize(
    ("env", "message"),
    [
        ({"1BAD": "x"}, "shell identifier"),
        ({"BAD-KEY": "x"}, "shell identifier"),
        ({"GOOD": "a\nb"}, "single line"),
    ],
    ids=["leading-digit", "hyphen-key", "multiline-value"],
)
def test_env_rejects_malformed_entries(env, message):
    """Malformed environment entries fail validation before writing generated files."""
    with pytest.raises(ValidationError, match=message):
        LlamaConfig(env=env)
    with pytest.raises(ValidationError, match=message):
        ImageConfig(env=env)
    with pytest.raises(ValidationError, match=message):
        SpeechConfig(env=env)


def test_build_env_file_without_engines_routes_only_llama():
    """Without Strata or image engines, the gateway sees only llama."""
    lines = build_env_file(LokiConfig(), IMAGES).splitlines()

    assert "LOKI_ENGINES=llama=http://llama:8080" in lines
    assert "LOKI_IMAGE_MODELS=" in lines


def test_build_env_file_routes_every_strata_engine(tmp_path):
    """Each Strata engine is routed under its service name, in config order."""
    strata = StrataConfig(engines={"qwen": "qwen.json", "swift": "swift.json"}, data_dir=tmp_path)

    lines = build_env_file(LokiConfig(strata=strata), IMAGES).splitlines()

    assert (
        "LOKI_ENGINES=llama=http://llama:8080,"
        "strata-qwen=http://strata-qwen:8080,strata-swift=http://strata-swift:8080"
    ) in lines


def test_build_env_file_routes_image_engines_with_their_model_ids():
    """Image engines follow Strata in the routes, and each publishes its configured id."""
    image = ImageConfig(engines={"qwen": QWEN_IMAGE})

    lines = build_env_file(LokiConfig(image=image), IMAGES).splitlines()

    assert "LOKI_ENGINES=llama=http://llama:8080,image-qwen=http://image-qwen:8080" in lines
    assert "LOKI_IMAGE_MODELS=image-qwen=qwen-image-2.1-q8_0" in lines


def test_build_engines_compose_runs_one_container_per_strata_engine(tmp_path):
    """Each engine gets a service on the shared image that mounts its own engine config."""
    strata = StrataConfig(
        engines={"qwen": "qwen.json", "swift": "configs/swift.json"},
        data_dir=tmp_path,
        ref="cafe",
        gpu_targets="gfx1100",
        rocm_version="7.10",
    )

    text = build_engines_compose(LokiConfig(strata=strata), IMAGES, tmp_path / "root")
    services = yaml.safe_load(text)["services"]

    assert list(services) == ["strata-qwen", "strata-swift"]
    swift = services["strata-swift"]
    assert swift["image"] == "loki-strata:y"
    assert swift["container_name"] == "loki-strata-swift"
    assert swift["build"] == {
        "context": str(tmp_path / "root" / "strata"),
        "args": {"STRATA_REF": "cafe", "GPU_TARGETS": "gfx1100", "ROCM_VERSION": "7.10"},
    }
    assert swift["volumes"][0] == f"{tmp_path}:{tmp_path}:ro"
    assert swift["volumes"][1]["source"] == str(tmp_path / "configs" / "swift.json")
    assert swift["volumes"][1]["target"] == "/etc/strata/strata.json"
    assert swift["environment"] == ["STRATA_ALLOWED_HOSTS=strata-swift"]
    assert swift["networks"] == ["loki-net"]
    assert "&" not in text


def test_build_engines_compose_runs_image_engines_with_their_args(tmp_path):
    """An image engine runs sd-server with its arguments and the models directory mounted."""
    image = ImageConfig(
        engines={"qwen": QWEN_IMAGE},
        models_dir=tmp_path,
        ref="beef",
        gpu_targets="gfx1201",
        rocm_version="7.2.4",
    )

    text = build_engines_compose(LokiConfig(image=image), IMAGES, tmp_path / "root")
    services = yaml.safe_load(text)["services"]

    assert list(services) == ["image-qwen"]
    qwen = services["image-qwen"]
    assert qwen["image"] == "loki-image:w"
    assert qwen["container_name"] == "loki-image-qwen"
    assert qwen["build"] == {
        "context": str(tmp_path / "root" / "image"),
        "args": {"SD_CPP_REF": "beef", "GPU_TARGETS": "gfx1201", "ROCM_VERSION": "7.2.4"},
    }
    assert qwen["command"] == ["--diffusion-model", "/m/q.gguf", "--steps", "20"]
    assert qwen["volumes"] == [f"{tmp_path}:{tmp_path}:ro"]
    assert qwen["devices"] == ["/dev/kfd", "/dev/dri"]
    assert "environment" not in qwen


def test_build_engines_compose_passes_env_to_image_and_speech(tmp_path):
    """Configured env entries reach image and speech container definitions."""
    image = ImageConfig(
        engines={"qwen": QWEN_IMAGE},
        models_dir=tmp_path,
        env={"ROCR_VISIBLE_DEVICES": "GPU-fast"},
    )
    speech = SpeechConfig(
        enabled=True,
        data_dir=tmp_path / "breeze",
        env={"ROCR_VISIBLE_DEVICES": "GPU-fast"},
    )

    text = build_engines_compose(LokiConfig(image=image, speech=speech), IMAGES, tmp_path)
    services = yaml.safe_load(text)["services"]

    assert services["image-qwen"]["environment"] == ["ROCR_VISIBLE_DEVICES=GPU-fast"]
    assert "ROCR_VISIBLE_DEVICES=GPU-fast" in services["speech-breeze"]["environment"]


def test_build_engines_compose_runs_kokoro_on_the_cpu(tmp_path):
    """Enabled Kokoro runs its published image with the default voice and no GPU devices."""
    tts = TtsConfig(enabled=True, image="kokoro:cpu", voice="bf_emma")

    text = build_engines_compose(LokiConfig(tts=tts), IMAGES, tmp_path)

    assert yaml.safe_load(text)["services"] == {
        "kokoro": {
            "image": "kokoro:cpu",
            "container_name": "loki-kokoro",
            "restart": "unless-stopped",
            "environment": ["API_LOG_LEVEL=WARNING", "DEFAULT_VOICE=bf_emma"],
            "networks": ["loki-net"],
        }
    }


def test_build_engines_compose_without_engines_has_no_services(tmp_path):
    """Without Strata or image engines the file still parses, with no services."""
    text = build_engines_compose(LokiConfig(), IMAGES, tmp_path)

    assert yaml.safe_load(text) == {"services": {}}


@pytest.mark.parametrize(
    ("engines", "message"),
    [
        ({"Qwen": "q.json"}, "lowercase"),
        ({"-qwen": "q.json"}, "lowercase"),
        ({"qwen": "/abs/q.json"}, "relative to data_dir"),
        ({"qwen": "../q.json"}, "relative to data_dir"),
    ],
    ids=["uppercase", "leading-hyphen", "absolute", "parent"],
)
def test_strata_rejects_bad_engines(engines, message):
    """Engine names must fit a Compose service name and configs must stay in data_dir."""
    with pytest.raises(ValidationError, match=message):
        StrataConfig(engines=engines)


@pytest.mark.parametrize(
    ("engines", "message"),
    [
        ({"Qwen": {"model": "q"}}, "lowercase"),
        ({"qwen": {"model": "a,b"}}, "image model id"),
        ({"qwen": {"model": "a=b"}}, "image model id"),
        ({"qwen": {}}, "model"),
    ],
    ids=["uppercase-name", "comma-id", "equals-id", "no-id"],
)
def test_image_rejects_bad_engines(engines, message):
    """Engine names must fit a service name and model ids must fit the gateway's list."""
    with pytest.raises(ValidationError, match=message):
        ImageConfig.model_validate({"engines": engines})


@pytest.mark.parametrize(
    ("preload", "line"),
    [("swift-flash", "LOKI_PRELOAD=swift-flash"), (None, "LOKI_PRELOAD=")],
    ids=["set", "unset"],
)
def test_build_env_file_passes_the_preload_model(preload, line):
    """The gateway receives the preload model id, or an empty value to load nothing."""
    lines = build_env_file(LokiConfig(preload=preload), IMAGES).splitlines()

    assert line in lines


def test_preload_rejects_an_id_that_breaks_the_env_file():
    """A preload id with whitespace would split the .env line, so config loading rejects it."""
    with pytest.raises(ValidationError, match="preload model id"):
        LokiConfig(preload="qwen flash")


def test_image_names_carry_every_build_input():
    """Image tags name the GPU target, ROCm version, and commit, so a change names a new image."""
    config = LokiConfig(
        llama=LlamaConfig(ref="aaa", gpu_targets="gfx1201", rocm_version="7.2.4"),
        pyroclast=PyroclastConfig(
            ref="eeeeeeeeeeeeffff",
            gpu_targets="gfx1100",
            rocm_version="7.2.4",
            kernels="nemochonk,probe",
        ),
        strata=StrataConfig(ref="bbb", gpu_targets="gfx1100", rocm_version="7.10.0a1"),
        image=ImageConfig(ref="ccc", gpu_targets="gfx1030", rocm_version="7.2.3"),
        speech=SpeechConfig(ref="ddddddddddddeeee", rocm_version="7.2.4", torch_version="2.9.1"),
    )

    names = image_names(config, "0123abcd", "feed12345678", "cafe98765432")

    assert names == {
        "llama": "loki-llama:gfx1201-rocm7.2.4-aaa",
        "pyroclast": "loki-pyroclast:gfx1100-rocm7.2.4-eeeeeeeeeeee-d062297c-cafe98765432",
        "strata": "loki-strata:gfx1100-rocm7.10.0a1-bbb",
        "image": "loki-image:gfx1030-rocm7.2.3-ccc",
        "speech": "loki-speech:rocm7.2.4-torch2.9.1-dddddddddddd-feed12345678",
        "gateway": "loki-gateway:0123abcd",
    }

    with_flash = config.model_copy(
        update={
            "pyroclast": config.pyroclast.model_copy(update={"kernels": "nemochonk,qwen4g,probe"})
        }
    )
    assert (
        image_names(with_flash, "0123abcd", "feed12345678", "cafe98765432")["pyroclast"]
        != names["pyroclast"]
    )


def test_image_names_truncate_llama_and_rdna_boosts_refs():
    """When rdna_boosts_ref is present, the llama tag includes 12 hex digits of each commit."""
    config = LokiConfig(
        llama=LlamaConfig(
            ref="96585a55b40f7262bffabb0093e13ed3de24f4e7",
            rdna_boosts_ref="07868150fafbaf200a1c27c53534810ea3b32b5b",
            gpu_targets="gfx1100",
            rocm_version="7.2.4",
        )
    )

    assert (
        image_names(config, "0123abcd")["llama"]
        == "loki-llama:gfx1100-rocm7.2.4-96585a55b40f-07868150fafb"
    )


def test_gateway_tag_tracks_source_contents(gateway_sources):
    """The gateway tag is stable for unchanged sources and changes when any source changes."""
    first = gateway_tag(gateway_sources)
    assert gateway_tag(gateway_sources) == first
    assert len(first) == 12

    (gateway_sources / "gateway.py").write_text("changed\n")

    assert gateway_tag(gateway_sources) != first


def test_gateway_tag_fails_on_missing_source(tmp_path):
    """A gateway directory without its sources raises instead of naming an arbitrary image."""
    with pytest.raises(FileNotFoundError):
        gateway_tag(tmp_path)


def test_speech_tag_tracks_every_build_input(speech_sources):
    """The speech tag changes when the Dockerfile, supervisor, or Studio page changes."""
    first = speech_tag(speech_sources)
    assert speech_tag(speech_sources) == first
    assert len(first) == 12

    for name in (
        "Dockerfile",
        "speech_supervisor.py",
        "narration.py",
        "textimport.py",
        "studio/index.html",
    ):
        path = speech_sources / name
        original = path.read_text()
        path.write_text("changed\n")
        assert speech_tag(speech_sources) != first, name
        path.write_text(original)


def test_speech_tag_fails_on_missing_source(tmp_path):
    """A speech directory without its sources raises instead of naming an arbitrary image."""
    with pytest.raises(FileNotFoundError):
        speech_tag(tmp_path)


def test_speech_engine_is_off_by_default_and_listed_once_enabled():
    """The speech service joins the engines the gateway lists only when enabled."""
    assert LokiConfig().speech.services() == []
    assert "speech-breeze" not in LokiConfig().engine_services()

    enabled = LokiConfig(speech=SpeechConfig(enabled=True))

    assert enabled.speech.services() == ["speech-breeze"]
    assert enabled.engine_services()[-1] == "speech-breeze"


def test_speech_data_dir_expands_home(monkeypatch, tmp_path):
    """The default Breeze data_dir is absolute and lives under ~/.llms."""
    monkeypatch.setenv("HOME", str(tmp_path))

    assert SpeechConfig().data_dir == tmp_path / ".llms" / "breeze"


def test_build_engines_compose_runs_the_speech_engine_as_the_host_user(tmp_path, mocker):
    """The speech container mounts the checkpoint read-only and runs with the GPU's groups."""
    mocker.patch("loki.config.device_groups", return_value=["44", "992"])
    mocker.patch("loki.config.os.getuid", return_value=1000)
    mocker.patch("loki.config.os.getgid", return_value=1001)
    speech = SpeechConfig(enabled=True, data_dir=tmp_path / "breeze", ref="beef")

    text = build_engines_compose(LokiConfig(speech=speech), IMAGES, tmp_path / "root")
    services = yaml.safe_load(text)["services"]

    assert list(services) == ["speech-breeze"]
    breeze = services["speech-breeze"]
    assert breeze["image"] == "loki-speech:v"
    assert breeze["container_name"] == "loki-speech-breeze"
    assert breeze["user"] == "1000:1001"
    assert breeze["group_add"] == ["44", "992"]
    assert breeze["build"] == {
        "context": str(tmp_path / "root" / "speech"),
        "args": {"ROCM_VERSION": "7.2.4", "TORCH_VERSION": "2.9.1", "BREEZE_REF": "beef"},
    }
    assert breeze["volumes"] == [
        f"{tmp_path}/breeze/model:/model:ro",
        f"{tmp_path}/breeze/library:/data",
        f"{tmp_path}/breeze/cache:/cache",
    ]
    assert breeze["command"] == ["--fast-depth-decoder"]
    assert "TORCHINDUCTOR_CACHE_DIR=/cache/inductor" in breeze["environment"]
    assert "HF_HUB_OFFLINE=1" in breeze["environment"]
    assert "SPEECH_WORKERS=1" in breeze["environment"]


def test_speech_workers_default_to_one_and_pass_to_the_container(tmp_path):
    """Two workers reach the supervisor as an environment variable; one is the default."""
    assert SpeechConfig().workers == 1

    speech = SpeechConfig(enabled=True, data_dir=tmp_path / "breeze", workers=2)
    text = build_engines_compose(LokiConfig(speech=speech), IMAGES, tmp_path / "root")

    environment = yaml.safe_load(text)["services"]["speech-breeze"]["environment"]
    assert "SPEECH_WORKERS=2" in environment


@pytest.mark.parametrize("workers", [0, 3])
def test_speech_workers_outside_one_or_two_are_refused(workers):
    """Only one or two Breeze processes fit in the GPU's memory."""
    with pytest.raises(ValidationError):
        SpeechConfig(workers=workers)


def test_build_engines_compose_omits_the_speech_engine_when_disabled(tmp_path):
    """A disabled speech section adds no service."""
    text = build_engines_compose(LokiConfig(speech=SpeechConfig()), IMAGES, tmp_path)

    assert "speech-breeze" not in yaml.safe_load(text)["services"]


def test_device_groups_lists_numeric_ids():
    """Group ids come back as sorted decimal strings, empty when no GPU node exists."""
    groups = device_groups()

    assert all(group.isdigit() for group in groups)
    assert groups == sorted(set(groups), key=int)


def test_strata_data_dir_expands_home(monkeypatch, tmp_path):
    """The default Strata data_dir is absolute, and engine configs resolve inside it."""
    monkeypatch.setenv("HOME", str(tmp_path))
    strata = StrataConfig(engines={"qwen": "qwen.json"})
    assert strata.data_dir == tmp_path / ".llms" / "strata"
    assert strata.services() == {"strata-qwen": tmp_path / ".llms" / "strata" / "qwen.json"}


def test_env_file_path_is_under_loki_root(monkeypatch, tmp_path):
    """env_file_path returns the .env path inside the LOKI_ROOT directory."""
    monkeypatch.setenv("LOKI_ROOT", str(tmp_path))
    assert env_file_path() == tmp_path / ".env"


def test_llama_env_path_is_under_loki_root(monkeypatch, tmp_path):
    """llama_env_path returns llama.env inside the LOKI_ROOT directory."""
    monkeypatch.setenv("LOKI_ROOT", str(tmp_path))
    assert llama_env_path() == tmp_path / "llama.env"


def test_engines_compose_path_is_under_loki_root(monkeypatch, tmp_path):
    """engines_compose_path returns the generated Compose file inside LOKI_ROOT."""
    monkeypatch.setenv("LOKI_ROOT", str(tmp_path))
    assert engines_compose_path() == tmp_path / "compose.engines.yaml"


def test_radiance_config_path_is_under_loki_root(monkeypatch, tmp_path):
    """radiance_config_path returns radiance.yaml inside LOKI_ROOT."""
    monkeypatch.setenv("LOKI_ROOT", str(tmp_path))
    assert radiance_config_path() == tmp_path / "radiance.yaml"


def test_build_radiance_config_defaults_to_lazy_unload_and_api_key_env():
    """build_radiance_config writes server api-key-env and defaults models to lazy full unload."""
    rad = RadianceConfig(
        enabled=True,
        gpu_headroom_mib=1024,
        host_mib=32768,
        models={
            "glimmer-sq": {"model": "/models/sq.omni", "tp": 2, "control-vector": "disabled"},
            "glimmer-iq6": {"model": "/models/iq6.rad", "preload": True},
        },
    )

    rendered = yaml.safe_load(build_radiance_config(LokiConfig(radiance=rad)))

    assert rendered["server"] == {
        "host": ".".join(("0", "0", "0", "0")),
        "port": 8080,
        "api-key-env": "RADIANCE_API_KEY",
    }
    assert rendered["memory"] == {"gpu-headroom-mib": 1024, "host-mib": 32768}
    assert rendered["models"]["glimmer-sq"]["preload"] is False
    assert rendered["models"]["glimmer-sq"]["park"] == "unload"
    assert rendered["models"]["glimmer-iq6"]["preload"] is True


def test_build_env_file_emits_gpu_assignments_and_radiance_tokens():
    """build_env_file writes per-engine GPU sets and internal Radiance bearer token."""
    config = LokiConfig(
        llama=LlamaConfig(gpus=["0", "1"]),
        radiance=RadianceConfig(
            enabled=True,
            models={"glimmer": {"model": "/m/g.omni"}},
            gpus=["0", "1"],
        ),
        pyroclast=PyroclastConfig(
            engines={"nemochonk": PyroclastEngineConfig(model="nemochonk-mxfp4")},
            gpus=["0"],
        ),
        image=ImageConfig(engines={"qwen": QWEN_IMAGE}, gpus=["1"]),
        speech=SpeechConfig(enabled=True, gpus=["1"]),
    )

    lines = build_env_file(config, IMAGES, radiance_key="abc123").splitlines()

    assert (
        "LOKI_ENGINE_GPUS=llama=0+1,radiance=0+1,pyroclast-nemochonk=0,image-qwen=1,speech-breeze=1"
    ) in lines
    assert "LOKI_ENGINE_TOKENS=radiance=abc123" in lines
    assert "RADIANCE_API_KEY=abc123" in lines


def test_build_engines_compose_adds_radiance_and_pyroclast_services(tmp_path):
    """build_engines_compose configures radiance and pyroclast-* containers with mounts and env."""
    config = LokiConfig(
        radiance=RadianceConfig(
            enabled=True,
            image="ghcr.io/rkcth/radiance-omni:latest",
            models_dir=tmp_path / "radiance",
            models={"glimmer": {"model": "/m/g.omni"}},
            env={"ROCR_VISIBLE_DEVICES": "GPU-0,GPU-1"},
            gpus=["0", "1"],
        ),
        pyroclast=PyroclastConfig(
            models_dir=tmp_path / "llms",
            engines={
                "nemochonk": PyroclastEngineConfig(
                    model="nemochonk-mxfp4",
                    args=["--model", "/m/n.gguf", "--slots", "3"],
                )
            },
            env={"ROCR_VISIBLE_DEVICES": "GPU-0"},
            gpus=["0"],
        ),
    )

    services = yaml.safe_load(build_engines_compose(config, IMAGES, tmp_path / "root"))["services"]

    assert set(services) == {"radiance", "pyroclast-nemochonk"}
    rad = services["radiance"]
    assert rad["image"] == "ghcr.io/rkcth/radiance-omni:latest"
    assert rad["container_name"] == "loki-radiance"
    assert rad["command"] == ["--config", "/etc/radiance.yaml"]
    assert rad["volumes"] == [
        f"{tmp_path / 'radiance'}:{tmp_path / 'radiance'}:ro",
        {
            "type": "bind",
            "source": str(tmp_path / "root" / "radiance.yaml"),
            "target": "/etc/radiance.yaml",
            "read_only": True,
            "bind": {"create_host_path": False},
        },
    ]
    assert "RADIANCE_API_KEY=${RADIANCE_API_KEY}" in rad["environment"]
    assert "ROCR_VISIBLE_DEVICES=GPU-0,GPU-1" in rad["environment"]

    pyro = services["pyroclast-nemochonk"]
    assert pyro["image"] == "loki-pyroclast:p"
    assert pyro["container_name"] == "loki-pyroclast-nemochonk"
    assert pyro["command"] == ["--model", "/m/n.gguf", "--slots", "3"]
    assert "PYROCLAST_MODEL_ID=nemochonk-mxfp4" in pyro["environment"]
    assert "ROCR_VISIBLE_DEVICES=GPU-0" in pyro["environment"]


def test_radiance_api_key_reuses_existing_env_value_and_generates_when_absent(tmp_path):
    """radiance_api_key preserves an existing .env key and generates a hex token otherwise."""
    env_path = tmp_path / ".env"

    generated = radiance_api_key(env_path)
    assert len(generated) == 48

    env_path.write_text("CADDY_PORT=80\nRADIANCE_API_KEY=existing-token-value\n")
    assert radiance_api_key(env_path) == "existing-token-value"


def test_pyroclast_tag_tracks_every_build_input(pyroclast_sources):
    """The Pyroclast tag changes when Dockerfile, supervisor, or requirements change."""
    first = pyroclast_tag(pyroclast_sources)
    assert len(first) == 12

    for name in ("Dockerfile", "pyroclast_supervisor.py", "requirements.txt"):
        path = pyroclast_sources / name
        original = path.read_text()
        path.write_text("changed\n")
        assert pyroclast_tag(pyroclast_sources) != first, name
        path.write_text(original)


@pytest.mark.parametrize("gpus", [[], ["gpu 0"], ["0+1"]], ids=["empty", "space", "plus"])
def test_gpus_rejects_empty_or_malformed_ids(gpus):
    """GPU id lists must be non-empty alphanumeric identifiers."""
    with pytest.raises(ValidationError):
        PyroclastConfig(gpus=gpus)
    with pytest.raises(ValidationError):
        RadianceConfig(gpus=gpus)
