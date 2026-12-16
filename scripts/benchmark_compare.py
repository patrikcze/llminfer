#!/usr/bin/env python3
"""Compares two llminfer benchmark v2 JSON reports (or llminfer vs upstream baseline)
and flags median generation throughput regressions exceeding the investigation threshold (default 5%)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare benchmark v2 JSON reports for performance regression detection")
    parser.add_argument("--baseline", required=True, help="Baseline benchmark JSON path")
    parser.add_argument("--candidate", required=True, help="Candidate benchmark JSON path")
    parser.add_argument("--threshold-pct", type=float, default=5.0, help="Investigation threshold percentage (default: 5.0)")
    args = parser.parse_args()

    base = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
    cand = json.loads(Path(args.candidate).read_text(encoding="utf-8"))

    if base.get("model") != cand.get("model"):
        print(f"ERROR: Refusing cross-model comparison ({base.get('model')} vs {cand.get('model')})", file=sys.stderr)
        return 2

    base_tg = float(base["summary"]["gen_tok_per_sec"]["median"])
    cand_tg = float(cand["summary"]["gen_tok_per_sec"]["median"])
    base_pp = float(base["summary"]["prompt_tok_per_sec"]["median"])
    cand_pp = float(cand["summary"]["prompt_tok_per_sec"]["median"])
    base_ttft = float(base["summary"]["ttft_ms"]["median"])
    cand_ttft = float(cand["summary"]["ttft_ms"]["median"])

    tg_delta_pct = ((cand_tg - base_tg) / base_tg * 100.0) if base_tg > 0 else 0.0
    pp_delta_pct = ((cand_pp - base_pp) / base_pp * 100.0) if base_pp > 0 else 0.0
    ttft_delta_pct = ((cand_ttft - base_ttft) / base_ttft * 100.0) if base_ttft > 0 else 0.0

    report = {
        "model": cand.get("model"),
        "backend": cand.get("backend"),
        "baseline_median_gen_tok_s": base_tg,
        "candidate_median_gen_tok_s": cand_tg,
        "gen_delta_pct": round(tg_delta_pct, 2),
        "prompt_delta_pct": round(pp_delta_pct, 2),
        "ttft_delta_pct": round(ttft_delta_pct, 2),
        "threshold_pct": args.threshold_pct,
        "investigation_triggered": tg_delta_pct < -args.threshold_pct,
    }
    print(json.dumps(report, indent=2))
    return 1 if report["investigation_triggered"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
