#!/usr/bin/env python3
"""Generates a CycloneDX 1.5 JSON SBOM from the C++ and Swift dependency locks."""

import argparse
import datetime
import json
import uuid
from pathlib import Path


def default_version() -> str:
    vf = Path("VERSION")
    return vf.read_text(encoding="utf-8").strip() if vf.exists() else "0.1.0"


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate CycloneDX SBOM for llminfer")
    parser.add_argument("--lockfile", default="dependencies/deps.lock.json")
    parser.add_argument("--swift-lockfile", default="workers/mlx/Package.resolved")
    parser.add_argument("--version", default=default_version())
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    out_path = args.output or f"dist/llminfer-{args.version}-sbom.cdx.json"
    lock = json.loads(Path(args.lockfile).read_text(encoding="utf-8"))
    swift = json.loads(Path(args.swift_lockfile).read_text(encoding="utf-8"))
    dependencies = {dep["name"]: dep for dep in lock["dependencies"]}
    for pin in swift["pins"]:
        name = pin["identity"]
        state = pin["state"]
        if name in dependencies:
            dep = dependencies[name]
            if dep["commit"] != state["revision"] or dep["version"] != state["version"]:
                raise ValueError(f"Swift and project dependency locks disagree for {name}")
            continue
        dependencies[name] = {
            "name": name,
            "repository": pin["location"],
            "version": state["version"],
            "commit": state["revision"],
            "purpose": "Transitive MLX worker dependency",
        }

    components = []
    for dep in dependencies.values():
        comp = {
            "type": "library",
            "name": dep["name"],
            "version": dep["version"],
            "description": dep.get("purpose", ""),
            "externalReferences": [
                {"type": "vcs", "url": dep["repository"]}
            ],
            "properties": [
                {"name": "llminfer:pinned_commit", "value": dep["commit"]}
            ],
        }
        if "license" in dep:
            comp["licenses"] = [{"license": {"id": dep["license"]}}]
        components.append(comp)

    sbom = {
        "bomFormat": "CycloneDX",
        "specVersion": "1.5",
        "serialNumber": f"urn:uuid:{uuid.uuid4()}",
        "version": 1,
        "metadata": {
            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "component": {
                "type": "application",
                "name": "llminfer",
                "version": args.version,
                "licenses": [{"license": {"id": "MIT"}}],
                "description": "Native Cross-Platform LLM Inference Runtime",
            },
        },
        "components": components,
    }

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(sbom, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote CycloneDX SBOM to {out} ({len(components)} components)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
