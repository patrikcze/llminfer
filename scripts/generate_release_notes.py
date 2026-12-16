#!/usr/bin/env python3
"""Generates structured Conventional Commits release notes for a git tag."""

from __future__ import annotations

import argparse
import re
import subprocess
from collections import defaultdict
from pathlib import Path

SECTION_ORDER = [
    ("feat", "Features"),
    ("fix", "Bug Fixes"),
    ("perf", "Performance"),
    ("security", "Security"),
    ("refactor", "Refactoring"),
    ("test", "Testing & Documentation"),
    ("docs", "Testing & Documentation"),
    ("build", "Build & CI/CD"),
    ("ci", "Build & CI/CD"),
    ("chore", "Build & CI/CD"),
]

CONV_RE = re.compile(r"^([a-zA-Z0-9,_/-]+)(?:\(([^)]+)\))?(!)?:\s*(.+)$")


def git_output(args: list[str]) -> str:
    res = subprocess.run(["git", *args], capture_output=True, text=True, check=False)
    return res.stdout.strip()


def find_previous_tag(current_tag: str) -> str | None:
    tags = [t for t in git_output(["tag", "--sort=-v:refname"]).splitlines() if t and t != current_tag]
    return tags[0] if tags else None


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate Conventional Commits release notes")
    parser.add_argument("--tag", required=True, help="Release git tag (e.g. v0.1.0)")
    parser.add_argument("--output", default="RELEASE_NOTES.md")
    args = parser.parse_args()

    tag = args.tag
    ver = tag.lstrip("v")
    prev_tag = find_previous_tag(tag)
    rev_range = f"{prev_tag}..{tag}" if prev_tag else tag

    raw = git_output(["log", rev_range, "--no-merges", "--pretty=format:%h%x1f%s"])
    if not raw:
        raw = git_output(["log", "HEAD", "--no-merges", "--pretty=format:%h%x1f%s"])

    grouped: dict[str, list[str]] = defaultdict(list)
    breaking: list[str] = []
    other: list[str] = []

    type_to_title = dict(SECTION_ORDER)

    for line in raw.splitlines():
        if "\x1f" not in line:
            continue
        sha, subject = line.split("\x1f", 1)
        m = CONV_RE.match(subject.strip())
        if not m:
            if subject.strip().lower() != "init":
                other.append(f"- {subject.strip()} (`{sha}`)")
            continue

        raw_types, scope, bang, desc = m.groups()
        primary_type = raw_types.split(",")[0].strip().lower()
        prefix = f"**{scope}:** " if scope else ""
        entry = f"- {prefix}{desc} (`{sha}`)"
        if bang:
            breaking.append(entry)
        title = type_to_title.get(primary_type)
        if title:
            grouped[title].append(entry)
        else:
            other.append(entry)

    lines: list[str] = [
        f"# llminfer {tag}",
        "",
        "Native cross-platform local LLM inference runtime (CLI, interactive REPL, and secure OpenAI/Anthropic-compatible HTTP/HTTPS server) powered by `llama.cpp` (GGUF) and native Apple Silicon Swift `mlx-swift-lm` (MLX).",
        "",
        "## Release Artifacts",
        "",
        "| Platform | Architecture | Package | Backends Included |",
        "|---|---|---|---|",
        f"| **macOS (Darwin)** | ARM64 (Apple Silicon) | `llminfer-{ver}-darwin-arm64.tar.gz` | GGUF (Metal + CPU/Accelerate, static OpenSSL 3) + Native Swift MLX Worker |",
        f"| **Windows** | x86_64 | `llminfer-{ver}-windows-x86_64.zip` | GGUF (CPU + OpenSSL 3 TLS) |",
        f"| **Linux** | x86_64 | `llminfer-{ver}-linux-x86_64.tar.gz` | GGUF (CPU + OpenSSL 3 TLS) |",
        f"| **Linux** | ARM64 | `llminfer-{ver}-linux-arm64.tar.gz` | GGUF (CPU + OpenSSL 3 TLS) |",
        f"| **SBOM & Checksums** | All | `llminfer-{ver}-sbom.cdx.json`, `SHA256SUMS.txt` | CycloneDX 1.5 SBOM & SHA-256 checksums |",
        "",
        "### Verify Downloads",
        "",
        "```bash",
        "# macOS",
        "shasum -a 256 -c SHA256SUMS.txt",
        "# Linux",
        "sha256sum -c SHA256SUMS.txt",
        "```",
        "",
    ]

    if breaking:
        lines.append("## Breaking Changes")
        lines.append("")
        lines.extend(breaking)
        lines.append("")

    seen_titles: set[str] = set()
    for _, title in SECTION_ORDER:
        if title in seen_titles or not grouped[title]:
            continue
        seen_titles.add(title)
        lines.append(f"## {title}")
        lines.append("")
        lines.extend(grouped[title])
        lines.append("")

    if other:
        lines.append("## Other Changes")
        lines.append("")
        lines.extend(other)
        lines.append("")

    if prev_tag:
        lines.append(f"**Full Changelog**: https://github.com/patrikcze/llminfer/compare/{prev_tag}...{tag}")
        lines.append("")

    Path(args.output).write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote Conventional Release Notes to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
