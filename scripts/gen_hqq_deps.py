"""Generate ``cloudrun/hqq-deps.json`` from the committed export ``vendor/hqq-0.2.8.post1/``.

The output is ``[{path, nbytes, sha256}]`` over every file of the export, sorted by POSIX path
(the order ``quantlab.hf32_hqq.verify_dependencies`` requires), as indented JSON with a final
newline. A tree that holds bytecode or another excluded file is refused.

Usage, from the repo root: ``python -m scripts.gen_hqq_deps [--vendor DIR] [--out FILE]``
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from scripts.export_vendor import ExportError, excluded, regular_files

REPO = Path(__file__).resolve().parents[1]
DEFAULT_VENDOR = REPO / "vendor" / "hqq-0.2.8.post1"
DEFAULT_OUT = REPO / "cloudrun" / "hqq-deps.json"


def records(vendor: Path) -> list[dict[str, object]]:
    """One ``{path, nbytes, sha256}`` record per file of the export, sorted by path."""
    rows: list[dict[str, object]] = []
    for relative in regular_files(vendor):
        if excluded(relative):
            raise ExportError(f"not an export (excluded file present): {relative}")
        raw = (vendor / relative).read_bytes()
        rows.append(
            {"path": relative, "nbytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
        )
    if not rows:
        raise ExportError("the export holds no file")
    return rows


def render(rows: list[dict[str, object]]) -> bytes:
    return (json.dumps(rows, indent=2) + "\n").encode("ascii")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate cloudrun/hqq-deps.json from the export.")
    parser.add_argument("--vendor", type=Path, default=DEFAULT_VENDOR)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    rows = records(args.vendor)
    raw = render(rows)
    args.out.write_bytes(raw)
    print(f"wrote {args.out.name}: {len(rows)} records, sha256 {hashlib.sha256(raw).hexdigest()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
