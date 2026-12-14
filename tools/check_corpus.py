"""Validate the source lock, derived files and case counts without importing kernels."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OPS = ROOT / "ops"


def index(path):
    entries = json.loads(path.read_text(encoding="utf-8"))["operators"]
    rows = {entry["path"]: entry for entry in entries}
    if len(rows) != len(entries):
        raise ValueError(f"Duplicate operator path in {path}")
    return rows


def main():
    original = index(ROOT / "docs/compiler-agent/CORPUS_LOCK.json")
    derived = index(OPS / ".a100-derived.json")
    suite = index(OPS / "suite/manifest.json")
    paths = {p.relative_to(OPS).as_posix()
             for lane in ("dev", "perf")
             for p in (OPS / "suite" / lane).glob("*.py")}
    if not paths == original.keys() == derived.keys() == suite.keys():
        raise ValueError("Operator paths differ between the files and manifests")
    for path in sorted(paths):
        source = OPS / path
        if source.is_symlink() or not source.resolve().is_relative_to(OPS):
            raise ValueError(f"Expected a local source file at {path}")
        if original[path]["sha256"] != derived[path]["original_sha256"]:
            raise ValueError(f"Original source hash mismatch for {path}")
        if hashlib.sha256(source.read_bytes()).hexdigest() != derived[path]["derived_sha256"]:
            raise ValueError(f"Derived source hash mismatch for {path}")
        if original[path]["cases"] != suite[path]["case_count"]:
            raise ValueError(f"Case count mismatch for {path}")
    cases = sum(entry["case_count"] for entry in suite.values())
    if (len(paths), cases) != (500, 2734):
        raise ValueError(f"Unexpected corpus size ({len(paths)} operators, {cases} cases)")
    print(f"Verified {len(paths)} operator sources and {cases} declared cases")


if __name__ == "__main__":
    main()
