#!/usr/bin/env python3
"""Explicit, auditable test fixture fetcher.

Only downloads model fixtures pinned with an immutable revision and verified SHA-256
in tests/fixtures/models.lock.json. Never accepts arbitrary URLs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch a pinned test fixture with strict SHA-256 verification")
    parser.add_argument("--manifest", default="tests/fixtures/models.lock.json")
    parser.add_argument("--id", required=True, help="Fixture ID from models.lock.json")
    parser.add_argument("--dest-dir", default="tests/fixtures/cache")
    args = parser.parse_args()

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    entry = next((f for f in manifest.get("fixtures", []) if f["id"] == args.id), None)
    if entry is None:
        print(f"ERROR: fixture id '{args.id}' not found in {args.manifest}", file=sys.stderr)
        return 2
    if entry.get("enabled_for_fetch") is False or len(entry.get("sha256", "")) != 64:
        print(f"ERROR: fixture '{args.id}' does not have an immutable SHA-256 pin enabled for download", file=sys.stderr)
        return 2

    dest_dir = Path(args.dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_file = dest_dir / Path(entry["filename"]).name

    if dest_file.exists():
        actual = sha256_file(dest_file)
        if actual == entry["sha256"]:
            print(f"Verified cached fixture: {dest_file} (sha256={actual})")
            return 0
        print(f"WARNING: cached fixture checksum mismatch ({actual} != {entry['sha256']}); re-downloading", file=sys.stderr)

    url = f"{entry['source_repo'].rstrip('/')}/resolve/{entry['revision']}/{entry['filename']}"
    tmp_file = dest_file.with_suffix(dest_file.suffix + ".part")
    print(f"Downloading pinned fixture '{args.id}' from {url} ...")
    urllib.request.urlretrieve(url, tmp_file)
    actual = sha256_file(tmp_file)
    if actual != entry["sha256"]:
        tmp_file.unlink(missing_ok=True)
        print(f"ERROR: SHA-256 mismatch for '{args.id}': got {actual}, expected {entry['sha256']}", file=sys.stderr)
        return 1
    tmp_file.rename(dest_file)
    print(f"Verified fixture saved to {dest_file} (sha256={actual})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
