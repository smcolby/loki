"""Start the Strata server from a user engine config plus the facts this image provides.

The mounted config (``/etc/strata/strata.json``) supplies the model choice: engine
``args``, ``tokenizer``, ``model_name``, and optional ``geometry``, ``vision``, and
``env``. This script fills in where the engine, vision reader, libraries, and GEMM
tuning table live inside the image, then replaces itself with
``terminal/serve/server.py`` listening on all interfaces with the model unloaded
until the first request.
"""

import json
import os
import sys
from pathlib import Path
from typing import Any

STRATA_ROOT = Path("/opt/strata")
USER_CONFIG = Path("/etc/strata/strata.json")
MERGED_CONFIG = Path("/tmp/strata.json")  # noqa: S108 (container-private path)
TUNING_TABLE = STRATA_ROOT / "hipblaslt-tuning.txt"
IMAGE_KEYS = ("exe", "cwd", "lib_dirs", "backend", "log")
GEOMETRIES: dict[str, tuple[str, ...]] = {
    "flash_next": ("engine", "strata"),
    "q4_lite": ("engine", "q4_lite", "strata"),
}
GEOMETRY_ARCHS: dict[str, str] = {
    "q4_lite": "qwen4exp_q4_lite",
}


def _merge_vision(raw: Any, root: Path) -> dict[str, Any]:
    """Validate a user vision block and inject the image's picture-reader binary."""
    if not isinstance(raw, dict):
        raise ValueError("strata.json vision must be an object")
    if "exe" in raw:
        raise ValueError("strata.json vision sets exe; the image provides it")
    missing = [key for key in ("mmproj", "model") if key not in raw]
    if missing:
        raise ValueError(f"strata.json vision is missing {', '.join(missing)}")

    vision = dict(raw)
    reader = "strata-vision-hip" if vision.get("gpu") else "strata-vision"
    vision["exe"] = str(root / "engine" / reader)
    return vision


def merge_config(user: dict[str, Any], root: Path, tuning: Path | None) -> dict[str, Any]:
    """Combine a user engine config with the image's engine and vision paths.

    Parameters
    ----------
    user : dict[str, Any]
        Engine config with at least ``args``, ``tokenizer``, and ``model_name``.
    root : Path
        Directory containing the engines, vision readers, libraries, and server sources.
    tuning : Path or None
        hipBLASLt tuning table built for this image, if one exists.

    Returns
    -------
    dict[str, Any]
        Config ready for ``terminal/serve/server.py --config``.

    Raises
    ------
    ValueError
        If a required key is missing, geometry is invalid, or the user config specifies
        a key supplied by the image.
    """
    missing = [key for key in ("args", "tokenizer", "model_name") if key not in user]
    if missing:
        raise ValueError(f"strata.json is missing {', '.join(missing)}")
    owned = [key for key in IMAGE_KEYS if key in user]
    if owned:
        raise ValueError(f"strata.json sets {', '.join(owned)}; the image provides these")

    # Select the compiled engine binary for the requested geometry
    geometry = user.get("geometry", "flash_next")
    if not isinstance(geometry, str) or geometry not in GEOMETRIES:
        allowed = ", ".join(sorted(GEOMETRIES))
        raise ValueError(f"strata.json geometry {geometry!r} must be one of {allowed}")

    merged = dict(user)
    merged.pop("geometry", None)
    merged.update(
        exe=str(root.joinpath(*GEOMETRIES[geometry])),
        cwd=str(root),
        lib_dirs=[str(root / "lib")],
        backend="hip",
        log="/dev/stderr",
    )

    # Stamp the model arch when a non-default geometry requires server-side Qwen4 handling
    if geometry in GEOMETRY_ARCHS:
        merged.setdefault("arch", GEOMETRY_ARCHS[geometry])

    # Wire the image's CPU or HIP vision reader when vision is configured
    if "vision" in merged and merged["vision"] is not None:
        merged["vision"] = _merge_vision(merged["vision"], root)

    # Default to the image's tuning table unless the config supplies another
    env = dict(user.get("env") or {})
    if tuning is not None:
        env.setdefault("STRATA_HIPBLASLT_TUNING", str(tuning))
    merged["env"] = env
    return merged


def main() -> None:
    """Write the merged config and exec the Strata server."""
    try:
        user = json.loads(USER_CONFIG.read_text())
        merged = merge_config(user, STRATA_ROOT, TUNING_TABLE if TUNING_TABLE.is_file() else None)
    except (OSError, ValueError) as exc:
        sys.exit(f"Cannot start Strata: {exc}")
    MERGED_CONFIG.write_text(json.dumps(merged, indent=1))

    server = STRATA_ROOT / "terminal" / "serve" / "server.py"
    argv = [
        sys.executable,
        str(server),
        "--engine",
        "strata",
        "--config",
        str(MERGED_CONFIG),
        "--host",
        "0.0.0.0",  # noqa: S104 (published only through the compose network)
        "--port",
        "8080",
        "--lazy",
        *sys.argv[1:],
    ]
    os.execv(sys.executable, argv)  # noqa: S606 (fixed interpreter and script)


if __name__ == "__main__":
    main()
