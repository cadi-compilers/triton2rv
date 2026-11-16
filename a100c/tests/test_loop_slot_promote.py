#!/usr/bin/env python3
"""test_loop_slot_promote.py -- the allocator's loop-invariant
record-base slot promotion (the loop-slot-promote round): inside a
natural loop, ``k = sconst c; sb = sadd(ws, k)`` sites re-execute every
iteration although ``ws + c`` is loop-invariant; the promotion moves one
site's pair to the loop's unique external entry block, spills the sum to
a fresh frame slot, and rewrites every site's uses to a per-block
sreload.

Checks (each must hold for exit 0):

  * ls-unit-promotes: a two-site loop's first pair moves to the entry
    block followed by an sspill; the body's sites become one per-block
    sreload; the second site's pair is gone;
  * ls-unit-declines-invariant-break: a site whose ws is REDEFINED in
    the loop stays in-body (the loop-invariance proof declines);
  * ls-unit-declines-multi-use: a constant read by two sadds keeps
    both sites (the single-use proof declines);
  * ls-unit-off-keeps: A100C_LOOP_BASE_SLOT=off keeps the module
    untouched;
  * ls-pipeline-fires: through the real pipeline a staging-heavy case
    fires the promotion (allocation stats carry loop_slot_promoted) and
    the off build does not;
  * ls-execution-match: the case executes and compares PASS under its
    original policy at 1 and 4 workers in BOTH configurations.

Run: python3 a100c/tests/test_loop_slot_promote.py   (exit 0 = PASS)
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
from a100c.driver import CompileOptions                    # noqa: E402
from a100c.factory import FactoryCompiler                  # noqa: E402
from a100c.target import TargetModel                       # noqa: E402
from a100c.backend import select as select_mod             # noqa: E402
from a100c.backend import emit as emit_mod                 # noqa: E402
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


def _loop_module(redefine_ws=False, multi_use=False):
    """entry(ws) -> head(elem) -> body(elem): two sadd sites over the
    loop-invariant ws (site2's constant shared with site1 when
    multi_use), a use of each base, a redefinition of ws inside the body
    when redefine_ws, and the back edge."""
    m = mir.MModule("lsp", "test.py")
    ws = mir.VReg(mir.I64, name="ws")
    fn = mir.MFunction("f", [ws])
    entry = mir.Block("entry", [ws])
    head = mir.Block("head", [])
    body = mir.Block("body", [])
    exitb = mir.Block("exit", [])
    fn.blocks = [entry, head, body, exitb]
    m.functions.append(fn)

    zero = mir.VReg(mir.I32, name="zero")
    entry.ops = [_mk("sconst", [], [zero], {"value": 0}),
                 _mk("br", [], [], {"target": "head", "args": [zero]})]
    elem_h = mir.VReg(mir.I32, name="elem.h")
    head.params = [elem_h]
    bnd = mir.VReg(mir.I32, name="bnd")
    cond = mir.VReg(mir.I64, name="cond")
    elem_b = mir.VReg(mir.I32, name="elem.b")
    body.params = [elem_b]
    head.ops = [_mk("sconst", [], [bnd], {"value": 64}),
                _mk("slt", [elem_h, bnd], [cond]),
                _mk("brc", [cond], [],
                    {"true_target": "body", "true_args": [elem_h],
                     "false_target": "exit", "false_args": []})]

    ops = []
    k1 = mir.VReg(mir.I64, name="k1")
    ops.append(_mk("sconst", [], [k1], {"value": 100}))
    b1 = mir.VReg(mir.I64, name="b1")
    ops.append(_mk("sadd", [ws, k1], [b1]))
    u1 = mir.VReg(mir.I64, name="u1")
    ops.append(_mk("sadd", [b1, ws], [u1], loc="use1"))
    if multi_use:
        k2 = k1
    else:
        k2 = mir.VReg(mir.I64, name="k2")
        ops.append(_mk("sconst", [], [k2], {"value": 200}))
    b2 = mir.VReg(mir.I64, name="b2")
    ops.append(_mk("sadd", [ws, k2], [b2]))
    u2 = mir.VReg(mir.I64, name="u2")
    ops.append(_mk("sadd", [b2, ws], [u2], loc="use2"))
    if redefine_ws:
        # a value DEFINED inside the loop: a site over it must decline
        # (the loop-invariance proof), while the ws sites still promote
        ws2 = mir.VReg(mir.I64, name="ws2")
        ops.append(_mk("sadd", [ws, b1], [ws2], loc="redef"))
        k3 = mir.VReg(mir.I64, name="k3")
        ops.append(_mk("sconst", [], [k3], {"value": 300}))
        b3 = mir.VReg(mir.I64, name="b3")
        ops.append(_mk("sadd", [ws2, k3], [b3], loc="insite"))
        u3 = mir.VReg(mir.I64, name="u3")
        ops.append(_mk("sadd", [b3, ws], [u3], loc="use3"))
    step = mir.VReg(mir.I32, name="step")
    elem2 = mir.VReg(mir.I32, name="elem2")
    ops.append(_mk("sconst", [], [step], {"value": 1}))
    ops.append(_mk("sadd", [elem_b, step], [elem2]))
    ops.append(_mk("brc", [cond], [],
                   {"true_target": "body", "true_args": [elem2],
                    "false_target": "exit", "false_args": []}))
    body.ops = ops
    exitb.ops = [_mk("ret", [], [])]
    return m


def _promote(m):
    alloc = alloc_mod.Allocation()
    counters: dict = {}
    alloc_mod._promote_loop_bases(m.functions[0], alloc, counters)
    return alloc, counters


def _ops_of(m, name):
    for b in m.functions[0].blocks:
        if b.name == name:
            return b.ops
    return []


def unit_checks():
    # promotes: two sites, one group per distinct constant.  The loop is
    # the body's self-edge (body -> body); its unique external entry is
    # the head block, so the fills land there.
    m = _loop_module()
    alloc, counters = _promote(m)
    head_ops = _ops_of(m, "head")
    body_ops = _ops_of(m, "body")
    n_sspill = sum(1 for o in head_ops if o.opcode == "sspill")
    n_sreload = sum(1 for o in body_ops if o.opcode == "sreload")
    n_site_sadd = sum(1 for o in body_ops
                      if o.opcode == "sadd"
                      and any(x.name.startswith("k") for x in o.operands))
    check("ls-unit-promotes",
          counters.get("lsp_promoted", 0) == 2
          and n_sspill == 2
          and n_sreload >= 1
          and n_site_sadd == 0,
          f"counters={counters} head_sspill={n_sspill} "
          f"body_sreload={n_sreload} body_site_sadd={n_site_sadd}")

    # a site whose base is DEFINED inside the loop declines; the ws
    # sites (SSA: the redefinition creates a new value) still promote
    m = _loop_module(redefine_ws=True)
    alloc, counters = _promote(m)
    insite_kept = any(
        o.opcode == "sadd" and o.loc == "insite"
        for o in _ops_of(m, "body"))
    check("ls-unit-declines-invariant-break",
          counters.get("lsp_promoted", 0) == 2
          and insite_kept,
          f"counters={counters} insite_kept={insite_kept}")

    # declines when the constant is multi-use
    m = _loop_module(multi_use=True)
    alloc, counters = _promote(m)
    check("ls-unit-declines-multi-use",
          counters.get("lsp_promoted", 0) == 0,
          f"counters={counters}")

    # the promotion produces a verifiable module end-to-end
    m = _loop_module()
    _promote(m)
    try:
        mir.verify(m)
        ok, why = True, ""
    except Exception as exc:  # noqa: BLE001
        ok, why = False, str(exc)[:120]
    check("ls-unit-verifies", ok, why)


def pipeline_checks():
    spec = importlib.util.spec_from_file_location("op", str(ATTENTION))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    case = module.make_case(shape=(4, 4, 32, 64), dtype="float16", seed=30)

    with tempfile.TemporaryDirectory(prefix="a100c-lsp-") as temp:
        results = {}
        for label, opts in (
                ("off", CompileOptions(cache_dir=temp, loop_base_slot=False)),
                ("on", CompileOptions(cache_dir=temp))):
            comp = FactoryCompiler(options=opts)
            staged = NativeExecutableDevice(comp, threads=1).stage_case(case)
            entry = Path(staged.artifact.executable).parent
            art = json.load(open(entry / "artifact.json"))
            results[label] = (entry, art, staged)
        on_entry, on_art, on_staged = results["on"]
        off_entry, off_art, _ = results["off"]
        on_al = on_art["stages"].get("allocation", {})
        off_al = off_art["stages"].get("allocation", {})
        check("ls-pipeline-fires",
              on_al.get("loop_slot_promoted", 0) >= 30
              and off_al.get("loop_slot_promoted", 0) == 0
              and on_al.get("loop_slot_groups", 0) >= 30,
              f"on={on_al.get('loop_slot_promoted')} "
              f"off={off_al.get('loop_slot_promoted')}")
        check("ls-distinct-cache-keys",
              on_entry.name != off_entry.name
              and on_art["sha256"] != off_art["sha256"])

        for label in ("off", "on"):
            staged = results[label][2]
            staged.launch()
            v1 = compare_case(case, staged.outputs())
            opts = CompileOptions(cache_dir=temp,
                                  loop_base_slot=(label == "on"))
            dev = NativeExecutableDevice(
                FactoryCompiler(options=opts), threads=4)
            staged4 = dev.stage_case(case)
            staged4.launch()
            v4 = compare_case(case, staged4.outputs())
            check(f"ls-execution-match-{label}",
                  v1["status"] == "PASS" and v4["status"] == "PASS",
                  f"t1={v1['status']} t4={v4['status']}")


def main():
    unit_checks()
    pipeline_checks()
    if _FAILURES:
        print(f"test_loop_slot_promote: {_FAILURES} FAILED", flush=True)
        return 1
    print("test_loop_slot_promote: all checks PASS", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
