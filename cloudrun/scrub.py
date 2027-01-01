"""Secret and private-path patterns: one table for the log scrub, pull scrub and upload scan.

Every pattern is built from string fragments, so this file never matches its own table.
P1 holds the table and ``scrub --check``; P8a extends the module.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

_DRIVE = "C" + ":"
_USERS = "Us" + "ers"
_SEP = r"[\\/]+"
_USERNAME = "gow" + "th"

PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("hf-token", re.compile("h" + "f_[A-Za-z0-9]{20,}", re.IGNORECASE)),
    ("authorization-header", re.compile("Authoriz" + "ation:", re.IGNORECASE)),
    ("bearer", re.compile("Bear" + "er ", re.IGNORECASE)),
    ("token-assignment", re.compile("tok" + "en" + r"\s*=\s*(['\"])[^'\"\n]+\1", re.IGNORECASE)),
    ("windows-user-path", re.compile(_DRIVE + _SEP + _USERS + _SEP, re.IGNORECASE)),
    ("wsl-user-path", re.compile("/" + "mnt/c/" + _USERS + "/", re.IGNORECASE)),
    ("username", re.compile(_USERNAME, re.IGNORECASE)),
)


@dataclass(frozen=True)
class Finding:
    """One pattern hit. It never carries the matched text."""

    pattern: str
    line: int
    column: int


def findings(text: str) -> list[Finding]:
    """Return every pattern hit in ``text``, ordered by line, column and pattern name."""
    hits: list[Finding] = []
    for number, line in enumerate(text.splitlines(), start=1):
        for name, pattern in PATTERNS:
            for match in pattern.finditer(line):
                hits.append(Finding(pattern=name, line=number, column=match.start() + 1))
    return sorted(hits, key=lambda hit: (hit.line, hit.column, hit.pattern))


def redact(text: str) -> str:
    """Replace private text with a fixed marker; shared by laptop pull and log handling."""
    for _, pattern in PATTERNS:
        text = pattern.sub("[REDACTED]", text)
    return text


def check_files(paths: Sequence[Path]) -> int:
    """Print one line per hit (argument index, line, column, pattern) and return 0 or 1.

    The matched text, the file name and the path are never printed, because any may be the secret.
    """
    total = 0
    for index, path in enumerate(paths, start=1):
        text = path.read_bytes().decode("utf-8", errors="replace")
        for hit in findings(text):
            total += 1
            print(f"[{index}] {hit.line}:{hit.column}: {hit.pattern}")
    if total:
        print(f"scrub: {total} finding(s) in {len(paths)} file(s)")
        return 1
    print(f"scrub: clean ({len(paths)} file(s))")
    return 0
