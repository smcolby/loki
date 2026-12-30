"""Tests for strata/entrypoint.py: merging the user engine config with image paths."""

from pathlib import Path

import entrypoint
import pytest

ROOT = Path("/opt/strata")
TUNING = ROOT / "hipblaslt-tuning.txt"


def _user(**extra) -> dict:
    """Build a minimal valid user config."""
    return {"args": ["--spec", "4"], "tokenizer": "/data/tok", "model_name": "flash", **extra}


def test_merge_fills_image_paths():
    """The engine, libraries, backend, and log come from the image."""
    merged = entrypoint.merge_config(_user(), ROOT, TUNING)

    assert merged["exe"] == "/opt/strata/engine/strata"
    assert merged["cwd"] == "/opt/strata"
    assert merged["lib_dirs"] == ["/opt/strata/lib"]
    assert merged["backend"] == "hip"
    assert merged["args"] == ["--spec", "4"]
    assert merged["env"] == {"STRATA_HIPBLASLT_TUNING": str(TUNING)}
    assert "geometry" not in merged
    assert "arch" not in merged


def test_merge_selects_q4_lite_geometry_and_arch():
    """Geometry q4_lite resolves to the q4_lite engine binary and sets the Qwen4 arch."""
    merged = entrypoint.merge_config(_user(geometry="q4_lite"), ROOT, TUNING)

    assert merged["exe"] == "/opt/strata/engine/q4_lite/strata"
    assert merged["arch"] == "qwen4exp_q4_lite"
    assert "geometry" not in merged


@pytest.mark.parametrize(
    ("gpu", "expected_exe"),
    [
        (False, "/opt/strata/engine/strata-vision"),
        (True, "/opt/strata/engine/strata-vision-hip"),
    ],
    ids=["cpu-reader", "hip-reader"],
)
def test_merge_wires_vision_reader_exe(gpu: bool, expected_exe: str):
    """Vision configs receive the CPU or HIP reader binary from the image."""
    user = _user(
        vision={
            "mmproj": "/data/mmproj.gguf",
            "model": "/data/model.gguf",
            "gpu": gpu,
            "image_token_budget": 1024,
        }
    )

    merged = entrypoint.merge_config(user, ROOT, TUNING)

    assert merged["vision"] == {
        "mmproj": "/data/mmproj.gguf",
        "model": "/data/model.gguf",
        "gpu": gpu,
        "image_token_budget": 1024,
        "exe": expected_exe,
    }


def test_merge_keeps_user_env_and_tuning_override():
    """User env passes through, and a user tuning table wins over the image's."""
    user = _user(env={"STRATA_RESIDENT_PIN": "0", "STRATA_HIPBLASLT_TUNING": "/data/t.txt"})

    merged = entrypoint.merge_config(user, ROOT, TUNING)

    assert merged["env"] == {"STRATA_RESIDENT_PIN": "0", "STRATA_HIPBLASLT_TUNING": "/data/t.txt"}


def test_merge_without_tuning_table_sets_no_tuning_env():
    """An image without a tuning table leaves the variable unset."""
    assert entrypoint.merge_config(_user(), ROOT, None)["env"] == {}


@pytest.mark.parametrize(
    ("user", "message"),
    [
        ({"args": []}, "missing tokenizer, model_name"),
        (_user(exe="/bin/strata"), "sets exe; the image provides these"),
        (_user(cwd="/x", log="/y"), "sets cwd, log"),
        (_user(geometry="unknown"), "geometry 'unknown' must be one of"),
        (_user(vision="bad"), "vision must be an object"),
        (_user(vision={"mmproj": "/a", "model": "/b", "exe": "/x"}), "vision sets exe"),
        (_user(vision={"mmproj": "/a"}), "vision is missing model"),
    ],
    ids=[
        "missing-keys",
        "sets-exe",
        "sets-several",
        "bad-geometry",
        "non-dict-vision",
        "vision-sets-exe",
        "vision-missing-model",
    ],
)
def test_merge_rejects_invalid_config(user, message):
    """Missing required keys, unknown geometry, and image-owned keys raise ValueError."""
    with pytest.raises(ValueError, match=message):
        entrypoint.merge_config(user, ROOT, TUNING)
