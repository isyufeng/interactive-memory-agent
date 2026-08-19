"""Fail when repository text contains CJK, Japanese, or Korean code points.

This is a narrow, deterministic guard for the repository's English-only policy. It
cannot prove that arbitrary ASCII prose is grammatical English, but it catches the
language drift this extracted repository was created to avoid.
"""

from __future__ import annotations

import sys
from pathlib import Path

FORBIDDEN_RANGES = (
    (0x3000, 0x30FF),  # CJK punctuation, Hiragana, and Katakana
    (0x3400, 0x4DBF),  # CJK extension A
    (0x4E00, 0x9FFF),  # CJK unified ideographs
    (0xAC00, 0xD7AF),  # Hangul syllables
    (0xF900, 0xFAFF),  # CJK compatibility ideographs
    (0x20000, 0x2FA1F),  # supplementary CJK blocks
)
SKIP_PARTS = {".git", ".pytest_cache", ".ruff_cache", "__pycache__"}


def forbidden_characters(text: str) -> str:
    """Return distinct forbidden characters in first-seen order."""
    return "".join(
        dict.fromkeys(
            character
            for character in text
            if any(start <= ord(character) <= end for start, end in FORBIDDEN_RANGES)
        )
    )


def check(root: Path) -> list[str]:
    """Return human-readable findings for repository files below root."""
    findings = []
    for path in sorted(candidate for candidate in root.rglob("*") if candidate.is_file()):
        if set(path.parts) & SKIP_PARTS:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            findings.append(f"{path}: file is not UTF-8 text")
            continue
        for line_number, line in enumerate(text.splitlines(), start=1):
            characters = forbidden_characters(line)
            if characters:
                findings.append(f"{path}:{line_number}: forbidden characters {characters!r}")
    return findings


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    findings = check(root)
    if findings:
        print("\n".join(findings), file=sys.stderr)
        return 1
    print("English-only text audit passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

