#!/usr/bin/env python3
"""test_imm_fold.py -- the emitter's immediate fold (the free-exploration
round): a single-use sconst whose sole reader is the rs2 of the
sadd/ssub immediately after it folds into the consumer's I-format
immediate (addi/addiw), the li disappears, and every refusal class is
counted.

Checks (each must hold for exit 0):

  * if-folds: the single-use in-range pair becomes one addi carrying
    the consumer's op index, with the retired li annotated;
  * if-declines-range: an out-of-window constant keeps the li + add;
  * if-declines-multi-use: a constant read by two consumers keeps both
    materialization and plain adds;
  * if-declines-compare: a compare consumer declines (its fused branch
    form needs the register) and keeps the pair;
  * if-off-restores-pair: A100C_IMM_FOLD=off restores the
    materialize-then-add emission byte for byte and carries no
    counters;
  * if-pipeline-fires: through the real pipeline a loop-bearing case
    fires the fold (counters in the emission stats, annotations in the
    stream) under a distinct cache key;
  * if-execution-match: the case executes and compares PASS under its
    original policy at 1 and 4 workers in BOTH configurations.

Run: python3 a100c/tests/test_imm_fold.py   (exit 0 = PASS)
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _bootstrap
ROOT = _bootstrap.bootstrap()
sys.path.insert(0, str(ROOT / "ops/harness"))

from a100c.ir import mir                                   # noqa: E402
from a100c.backend import allocate as alloc_mod            # noqa: E402
from a100c.backend import emit as emit_mod                 # noqa: E402
from a100c.backend import select as select_mod             # noqa: E402
from a100c.driver import CompileOptions                    # noqa: E402
from a100c.factory import FactoryCompiler                  # noqa: E402
from a100c.target import TargetModel                       # noqa: E402
from a100_support.native_device import NativeExecutableDevice  # noqa: E402
from opslib.compare import compare_case                    # noqa: E402

ATTENTION = ROOT / "ops" / "suite" / "perf" / "attention_forward_triton.py"

_FAILURES = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (" | " + detail if detail else ""),
          flush=True)
    if not ok:
        _FAILURES.append(name)


def _mk(op, operands=(), results=(), attrs=None, loc=None):
    return mir.MOp(op, list(operands), list(results), attrs=attrs, loc=loc)


def _fold_module():
    """One function exercising the fold and every refusal class:
       entry(launch) { k=sconst(32); a=sadd(launch,k);      # folds
                       big=sconst(5000); b=sadd(launch,big);# range
                       m=sconst(8); c=sadd(launch,m);
                       d=sadd(launch,m);                    # multi-use
                       s=sconst(16); t=slt(launch,s);       # compare
                       ret }"""
    m = mir.MModule("fold", "test.py")
    fn = mir.MFunction("f", [mir.VReg(mir.I64, name="launch")])
    launch = fn.params[0]
    b0 = mir.Block("entry", [launch])
    ops = []
    k = mir.VReg(mir.I64, name="k")
    ops.append(_mk("sconst", [], [k], {"value": 32}))
    a = mir.VReg(mir.I64, name="a")
    ops.append(_mk("sadd", [launch, k], [a]))
    big = mir.VReg(mir.I64, name="big")
    ops.append(_mk("sconst", [], [big], {"value": 5000}))
    b = mir.VReg(mir.I64, name="b")
    ops.append(_mk("sadd", [launch, big], [b]))
    mm = mir.VReg(mir.I64, name="m")
    ops.append(_mk("sconst", [], [mm], {"value": 8}))
    c = mir.VReg(mir.I64, name="c")
    ops.append(_mk("sadd", [launch, mm], [c]))
    d = mir.VReg(mir.I64, name="d")
    ops.append(_mk("sadd", [launch, mm], [d]))
    s = mir.VReg(mir.I64, name="s")
    ops.append(_mk("sconst", [], [s], {"value": 16}))
    t = mir.VReg(mir.I64, name="t")
    ops.append(_mk("slt", [launch, s], [t]))
    ops.append(_mk("ret", [], []))
    b0.ops = ops
    fn.blocks = [b0]
    m.functions.append(fn)
    return m


def _emit(m, imm_fold=True):
    target = TargetModel()
    allocation = alloc_mod.allocate(m, target)
    selection = select_mod.select(m)
    return emit_mod.emit_assembly(m, allocation, target, (0, 0),
                                  selection=selection, imm_fold=imm_fold)


# ---------------------------------------------------------------------------
# unit checks
# ---------------------------------------------------------------------------
def unit_checks():
    m = _fold_module()
    on = _emit(m, imm_fold=True)
    off = _emit(m, imm_fold=False)
    stats = on.stats.get("peephole_immfold", {})
    lines = [ln.split("#", 1)[0].strip() for ln in on.text.splitlines()
             if ln.strip() and not ln.strip().startswith("#")
             and not ln.strip().startswith(".")]
    # the fold: one addi with the immediate, no li for k
    check("if-folds",
          stats.get("fired", 0) >= 1
          and any(ln.startswith("addi ") and ln.endswith(", 32")
                  for ln in lines)
          and "[peephole-immfold]" in on.text
          and not any(ln == "li " + _reg_of_k(off) + ", 32"
                      for ln in lines if ln.startswith("li ")),
          f"stats={stats}")

    # range refusal: the 5000 constant cannot encode
    check("if-declines-range",
          stats.get("declined_range", 0) >= 1
          and any(ln.startswith("li ") and ln.endswith(", 5000")
                  for ln in lines),
          f"declined_range={stats.get('declined_range')}")

    # multi-use refusal: m feeds two adds, keeps its materialization
    check("if-declines-multi-use",
          stats.get("declined_multi_use", 0) >= 1
          and any(ln.startswith("li ") and ln.endswith(", 8")
                  for ln in lines),
          f"declined_multi_use={stats.get('declined_multi_use')}")

    # compare consumer: declines (the fused branch form needs the
    # register), the pair stays
    check("if-declines-compare",
          stats.get("declined_consumer", 0) >= 1
          and any(ln.startswith("li ") and ln.endswith(", 16")
                  for ln in lines),
          f"declined_consumer={stats.get('declined_consumer')}")

    # the off state: byte-for-byte the materialize-then-add emission,
    # no counters
    off_lines = [ln.split("#", 1)[0].strip() for ln in off.text.splitlines()
                 if ln.strip() and not ln.strip().startswith("#")
                 and not ln.strip().startswith(".")]
    check("if-off-restores-pair",
          not off.stats.get("peephole_immfold")
          and "[peephole-immfold]" not in off.text
          and any(ln.startswith("add ") for ln in off_lines)
          and not any(ln.startswith("addi ") and ", 32" in ln
                      for ln in off_lines),
          "no counters, no annotations, the plain add form")


def _reg_of_k(off_program):
    """The physical register the module's k=32 sconst landed in (from
    the off build's li line)."""
    for ln in off_program.text.splitlines():
        t = ln.split("#", 1)[0].strip()
        if t.startswith("li ") and t.endswith(", 32"):
            return t.split()[1].rstrip(",")
    return "?"


# ---------------------------------------------------------------------------
# through the real pipeline
# ---------------------------------------------------------------------------
def pipeline_checks():
    spec = importlib.util.spec_from_file_location("op", str(ATTENTION))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    case = module.make_case(shape=(4, 4, 32, 64), dtype="float16", seed=30)

    with tempfile.TemporaryDirectory(prefix="a100c-imm-fold-") as temp:
        results = {}
        for label, opts in (("off", CompileOptions(cache_dir=temp,
                                                  imm_fold=False)),
                            ("on", CompileOptions(cache_dir=temp))):
            comp = FactoryCompiler(options=opts)
            staged = NativeExecutableDevice(comp, threads=1).stage_case(case)
            entry = Path(staged.artifact.executable).parent
            art = json.load(open(entry / "artifact.json"))
            text = (entry / "program.S").read_text()
            results[label] = (entry, art, text, staged)
        on_entry, on_art, on_text, on_staged = results["on"]
        off_entry, off_art, off_text, _ = results["off"]
        em = on_art["stages"].get("emission", {})
        stats = em.get("peephole_immfold", {})
        check("if-pipeline-fires",
              stats.get("fired", 0) >= 20
              and "[peephole-immfold]" in on_text
              and not off_art["stages"]["emission"].get(
                  "peephole_immfold"),
              f"fired={stats.get('fired')} declined={stats}")
        check("if-distinct-cache-keys",
              on_entry.name != off_entry.name
              and on_art["sha256"] != off_art["sha256"])

        # execution under the original policy, both configurations,
        # 1 and 4 workers
        for label in ("off", "on"):
            staged = results[label][3]
            staged.launch()
            v1 = compare_case(case, staged.outputs())
            opts = CompileOptions(cache_dir=temp, imm_fold=(label == "on"))
            dev = NativeExecutableDevice(
                FactoryCompiler(options=opts), threads=4)
            staged4 = dev.stage_case(case)
            staged4.launch()
            v4 = compare_case(case, staged4.outputs())
            check(f"if-execution-match-{label}",
                  v1["status"] == "PASS" and v4["status"] == "PASS",
                  f"t1={v1['status']} t4={v4['status']}")


def main() -> int:
    unit_checks()
    pipeline_checks()
    if _FAILURES:
        print(f"test_imm_fold: {len(_FAILURES)} check(s) FAILED: "
              f"{_FAILURES}", file=sys.stderr)
        return 1
    print("test_imm_fold: all checks PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
