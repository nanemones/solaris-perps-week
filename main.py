"""Deterministic sandbox entrypoint for make.fun predicted-perps-week-01.

Runs offline inside the program/v1 Python 3.13 sandbox and copies PREDICTED.json
verbatim to /output/PREDICTED.json (or $MAKEFUN_OUTPUT_DIR/PREDICTED.json).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys

MAX_BIND_BYTES = 16_384


def resolve_source_path() -> Path:
    """Locate PREDICTED.json from MAKEFUN_BOT_DIR, /bot, or repo root."""
    env_bot_dir = os.environ.get("MAKEFUN_BOT_DIR", "").strip()
    if env_bot_dir:
        return Path(env_bot_dir) / "PREDICTED.json"

    sandbox_path = Path("/bot/PREDICTED.json")
    if sandbox_path.is_file():
        return sandbox_path

    return Path(__file__).resolve().parent / "PREDICTED.json"


def copy_bind_file(src: Path, output_dir: Path) -> Path:
    """Validate and write PREDICTED.json byte-for-byte into output_dir."""
    raw = src.read_bytes()
    if not raw or len(raw) > MAX_BIND_BYTES:
        raise ValueError(
            f"PREDICTED.json size {len(raw)} out of valid range (1..{MAX_BIND_BYTES})"
        )
    # Verify well-formed UTF-8 JSON without re-serializing bytes.
    parsed = json.loads(raw.decode("utf-8"))
    if not isinstance(parsed, dict) or "receipt" not in parsed or "order" not in parsed:
        raise ValueError("PREDICTED.json missing required order/receipt fields")

    output_dir.mkdir(parents=True, exist_ok=True)
    dst = output_dir / "PREDICTED.json"
    dst.write_bytes(raw)
    return dst


def main() -> int:
    src = resolve_source_path()
    output_dir = Path(os.environ.get("MAKEFUN_OUTPUT_DIR", "/output"))
    try:
        copy_bind_file(src, output_dir)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"Failed to stage PREDICTED.json from {src}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
