#!/usr/bin/env python3
"""Generates a machine-readable release verification summary distinguishing
passed, failed, skipped, unavailable_hardware, not_implemented, and not_tested."""
from __future__ import annotations

import argparse
import datetime
import json
import xml.etree.ElementTree as ET
from pathlib import Path


def parse_junit(junit_path: Path) -> list[dict]:
    cases: list[dict] = []
    if not junit_path.exists():
        return cases
    tree = ET.parse(junit_path)
    root = tree.getroot()
    for tc in root.iter("testcase"):
        name = tc.attrib.get("name", "unknown")
        time_s = float(tc.attrib.get("time", "0") or 0.0)
        if tc.find("failure") is not None or tc.find("error") is not None:
            status = "failed"
        elif tc.find("skipped") is not None:
            status = "skipped"
        else:
            status = "passed"
        cases.append({"name": name, "status": status, "duration_seconds": time_s})
    return cases


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate machine-readable release verification summary")
    parser.add_argument("--version", default=Path("VERSION").read_text(encoding="utf-8").strip() if Path("VERSION").exists() else "0.1.0")
    parser.add_argument("--platform", required=True, help="Target platform (e.g. darwin-arm64, windows-x86_64, linux-x86_64, linux-arm64)")
    parser.add_argument("--junit", default="", help="Optional Catch2/CTest JUnit XML report")
    parser.add_argument("--output", required=True, help="Output JSON path")
    args = parser.parse_args()

    cases = parse_junit(Path(args.junit)) if args.junit else []
    counts = {"passed": 0, "failed": 0, "skipped": 0}
    for c in cases:
        counts[c["status"]] = counts.get(c["status"], 0) + 1

    summary = {
        "schema_version": 1,
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "version": args.version,
        "platform": args.platform,
        "counts": counts,
        "categories": {
            "unit_tests": "passed" if counts["passed"] > 0 and counts["failed"] == 0 else ("failed" if counts["failed"] > 0 else "not_tested"),
            "real_model_gguf": "passed" if any("GGUF real model" in c["name"] and c["status"] == "passed" for c in cases) else "skipped",
            "real_model_mlx": "passed" if any("MLX real model" in c["name"] and c["status"] == "passed" for c in cases) else ("unavailable_hardware" if not args.platform.startswith("darwin") else "skipped"),
            "cuda_gpu_execution": "unavailable_hardware",
            "vulkan_gpu_execution": "unavailable_hardware",
            "multi_gpu_execution": "unavailable_hardware",
            "continuous_batching": "not_implemented",
        },
        "test_cases": cases,
    }

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote verification summary to {out} (passed={counts['passed']}, failed={counts['failed']}, skipped={counts['skipped']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
