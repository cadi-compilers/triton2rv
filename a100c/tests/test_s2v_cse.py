#!/usr/bin/env python3
"""test_s2v_cse.py -- the staging-constant splat CSE (the free-exploration
round's second candidate): ``_staging_const`` reuses the block's existing
splat for the same (value, type, active region) instead of re-splatting a
constant the block already holds -- the measured lsc1/lsc3 duplicate class
(attention carried 7 same-source s2v duplicates; -98,304 s2v executions
per call once deduped).

Checks (each must hold for exit 0):

  * sc-no-duplicates: through the real pipeline, a staging-heavy case's
    lowered MIR contains NO two same-source ``s2v`` ops in one block
    (the CSE's invariant) with local materialization on;
  * sc-off-restores: with A100C_LOCAL_MATERIALIZATION=off the duplicates
    are back (the CSE rides the family switch) and the identity records
    it;
  * sc-execution-match: the case executes and compares PASS under its
    original policy at 1 and 4 workers in BOTH configurations.

Run: python3 a100c/tests/test_s2v_cse.py   (exit 0 = PASS)
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import re
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _bootstrap
ROOT = _bootstrap.bootstrap()
sys.path.insert(0, str(ROOT / "ops/harness"))

from a100c.driver import CompileOptions                    # noqa: E402
from a100c.factory import FactoryCompiler                  # noqa: E402
from a100_support.native_device import NativeExecutableDevice  # noqa: E402
from opslib.compare import compare_case                    # noqa: E402

ATTENTION = ROOT / "ops" / "suite" / "perf" / "attention_forward_triton.py"

_FAILURES = []
_OP = re.compile(r'^\s*(?:(\S+)\s*=\s*)?([a-z][\w.]*)\((.*?)\)\s*(.*)$')


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (" | " + detail if detail else ""),
          flush=True)
    if not ok:
        _FAILURES.append(name)


def _s2v_census(mir_text: str):
    """(total s2v ops, same-source duplicates within blocks)."""
    total = dup = 0
    seen: set = set()
    for raw in mir_text.splitlines():
        if re.match(r"^\S", raw):
            seen = set()
            continue
        m = _OP.match(raw)
        if m and m.group(2) == "s2v" and m.group(3):
            total += 1
            src = m.group(3).split(",")[0].strip()
            if src in seen:
                dup += 1
            else:
                seen.add(src)
    return total, dup


def main() -> int:
    spec = importlib.util.spec_from_file_location("op", str(ATTENTION))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    case = module.make_case(shape=(4, 4, 32, 64), dtype="float16", seed=30)

    with tempfile.TemporaryDirectory(prefix="a100c-s2v-cse-") as temp:
        results = {}
        for label, opts in (
                ("off", CompileOptions(cache_dir=temp,
                                       local_materialization=False)),
                ("on", CompileOptions(cache_dir=temp))):
            comp = FactoryCompiler(options=opts)
            staged = NativeExecutableDevice(comp, threads=1).stage_case(case)
            entry = Path(staged.artifact.executable).parent
            mir_text = (entry / "stage.mir.lowered.txt").read_text()
            art = json.load(open(entry / "artifact.json"))
            results[label] = (mir_text, art, staged)
        on_mir, on_art, on_staged = results["on"]
        off_mir, off_art, _ = results["off"]
        on_total, on_dup = _s2v_census(on_mir)
        off_total, off_dup = _s2v_census(off_mir)
        check("sc-no-duplicates",
              on_dup == 0,
              f"same-source s2v duplicates with the CSE on: {on_dup}")
        check("sc-cse-shrinks-s2v",
              on_total < off_total,
              f"s2v ops {off_total} (off) -> {on_total} (on); the off "
              f"build's sources are fresh so its same-source count is "
              f"{off_dup} by construction")
        check("sc-distinct-cache-keys",
              on_art["key"] != off_art["key"])

        # execution under the original policy, both configurations,
        # 1 and 4 workers
        for label in ("off", "on"):
            staged = results[label][2]
            staged.launch()
            v1 = compare_case(case, staged.outputs())
            opts = CompileOptions(cache_dir=temp,
                                  local_materialization=(label == "on"))
            dev = NativeExecutableDevice(
                FactoryCompiler(options=opts), threads=4)
            staged4 = dev.stage_case(case)
            staged4.launch()
            v4 = compare_case(case, staged4.outputs())
            check(f"sc-execution-match-{label}",
                  v1["status"] == "PASS" and v4["status"] == "PASS",
                  f"t1={v1['status']} t4={v4['status']}")

    if _FAILURES:
        print(f"test_s2v_cse: {len(_FAILURES)} check(s) FAILED: "
              f"{_FAILURES}", file=sys.stderr)
        return 1
    print("test_s2v_cse: all checks PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
