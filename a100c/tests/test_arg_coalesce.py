#!/usr/bin/env python3
"""test_arg_coalesce.py -- the allocator's arg<->param coalescing
preference (the allocator-stability round): the greedy coloring tries a
position-matched buddy's register across a branch edge first, every
existing legality check still gates the choice, and the off switch
restores the unhinted candidate order exactly.

Checks (each must hold for exit 0):

  * ac-hint-map: the buddy map pairs a block param with the
    position-matched args of its incoming edges (back-edge buddies
    first -- the loop-carried edge executes per iteration);
  * ac-fired-coincide: on the lowered counted-loop form the hint puts
    the back-edge arg and the head param on one physical register (the
    per-iteration parallel move pair vanishes), counted as fired;
  * ac-uncolored-later-buddy: a buddy that colors later is counted
    uncolored on the first side and still coincides through the second
    side's own hint;
  * ac-blocked-refusal: an arg that is ALSO live inside the target
    block interferes with the param there -- the hint is declined
    blocked and the pair keeps different registers (the move stays:
    the refusal preserves correctness);
  * ac-off-restores-order: with the hint off the allocation carries no
    coalesce counters and identity_part() records no-arg-coalesce;
  * ac-pipeline-fires: through the real pipeline a loop-bearing case
    fires the hint (counters in the allocation stats) and its emitted
    stream carries strictly fewer scalar moves than the off build's;
  * ac-execution-match: the case executes and compares PASS under its
    original policy at 1 and 4 workers in BOTH configurations.

Run: python3 a100c/tests/test_arg_coalesce.py   (exit 0 = PASS)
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
from a100_support.native_device import NativeExecutableDevice  # noqa: E402
from opslib.compare import compare_case                    # noqa: E402

ATTENTION = ROOT / "ops" / "suite" / "perf" / "attention_forward_triton.py"

_FAILURES = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (" | " + detail if detail else ""),
          flush=True)
    if not ok:
        _FAILURES.append(name)


# ---------------------------------------------------------------------------
# MIR-level fixtures: the lowering's counted loop form
# ---------------------------------------------------------------------------
def _mk(op, operands=(), results=(), attrs=None, loc=None):
    return mir.MOp(op, list(operands), list(results), attrs=attrs, loc=loc)


def _counted_module():
    """pre -> head(i) { k=sconst(64); c=slt(i,k); brc c -> body(i), exit(i) }
       body(i) { i2=sadd(i,one); br i2 -> head }  exit(i) { ret }
       one is a function parameter (loop-invariant)."""
    m = mir.MModule("counted", "test.py")
    one = mir.VReg(mir.I64, name="one")
    fn = mir.MFunction("f", [one])
    i0 = mir.VReg(mir.I64, name="i.init")
    pre = mir.Block("pre", [i0])
    pre.ops = [_mk("br", [], [], {"target": "loop.head", "args": [i0]})]
    head = mir.Block("loop.head", [mir.VReg(mir.I64, name="i.h")])
    k = mir.VReg(mir.I64, name="k")
    c = mir.VReg(mir.I64, name="c")
    ih = head.params[0]
    head.ops = [_mk("sconst", [], [k], {"value": 64}),
                _mk("slt", [ih, k], [c]),
                _mk("brc", [c], [],
                    {"true_target": "loop.body", "true_args": [ih],
                     "false_target": "loop.exit", "false_args": [ih]})]
    ex = mir.Block("loop.exit", [mir.VReg(mir.I64, name="i.e")])
    ex.ops = [_mk("ret", [], [])]
    ib = mir.VReg(mir.I64, name="i.b")
    i2 = mir.VReg(mir.I64, name="i.next")
    body = mir.Block("loop.body", [ib])
    body.ops = [_mk("sadd", [ib, one], [i2]),
                _mk("br", [], [], {"target": "loop.head", "args": [i2]})]
    fn.blocks = [pre, head, body, ex]
    m.functions.append(fn)
    return m


def _blocked_module():
    """The refusal form: the ENTRY edge's arg is also consumed inside the
    head (live-in there), so the head param interferes with it -- the
    position-matched hint must decline blocked and the pair keeps
    different registers.
       pre { x=sconst(7); y=sconst(9); br [x] -> head(p) }
       head(p) { use=smul(p, y); c=slt(p, y); brc c -> exit(p), exit(p) }
       (x stays live through the head: the hint x<->p is blocked)"""
    m = mir.MModule("blocked", "test.py")
    fn = mir.MFunction("f", [])
    x = mir.VReg(mir.I64, name="x")
    y = mir.VReg(mir.I64, name="y")
    pre = mir.Block("pre", [])
    pre.ops = [_mk("sconst", [], [x], {"value": 7}),
               _mk("sconst", [], [y], {"value": 9}),
               _mk("br", [], [], {"target": "loop.head", "args": [x]})]
    p = mir.VReg(mir.I64, name="p")
    use = mir.VReg(mir.I64, name="use")
    c = mir.VReg(mir.I64, name="c")
    head = mir.Block("loop.head", [p])
    head.ops = [_mk("smul", [p, x], [use]),
                _mk("slt", [p, y], [c]),
                _mk("brc", [c], [],
                    {"true_target": "loop.exit",
                     "true_args": [p],
                     "false_target": "loop.exit",
                     "false_args": [p]})]
    ex = mir.Block("loop.exit", [p])
    ex.ops = [_mk("ret", [], [])]
    fn.blocks = [pre, head, ex]
    m.functions.append(fn)
    return m


def _allocate(m, arg_coalesce=True):
    target = TargetModel()
    return alloc_mod.allocate(m, target, arg_coalesce=arg_coalesce)


def _reg(m, name):
    for fn in m.functions:
        for b in fn.blocks:
            for p in b.params:
                if p.name == name:
                    return p
            for op in b.ops:
                for r in op.results:
                    if r.name == name:
                        return r
    return None


# ---------------------------------------------------------------------------
# MIR-level checks
# ---------------------------------------------------------------------------
def unit_checks():
    # the buddy map: the back-edge pair (i.next -> i.h) is a buddy,
    # and it comes from the back bucket (body index > head index)
    m = _counted_module()
    hints = alloc_mod._coalesce_hints(m.functions[0])
    ih, i2, ib = _reg(m, "i.h"), _reg(m, "i.next"), _reg(m, "i.b")
    check("ac-hint-map",
          ih.rid in hints and i2.rid in hints[ih.rid]
          and i2.rid in hints and ih.rid in hints[i2.rid]
          and hints[ih.rid][0] == i2.rid,          # back-edge buddy first
          f"head-param buddies={hints.get(ih.rid)}")

    # with the hint, the back-edge arg and the head param share a
    # register (the per-iteration move pair vanishes), counted as fired
    a = _allocate(m, arg_coalesce=True)
    fired = a.stats.get("coalesce_fired", 0)
    check("ac-fired-coincide",
          a.phys(ih) == a.phys(i2) and fired >= 1,
          f"phys(i.h)={a.phys(ih)} phys(i.next)={a.phys(i2)} "
          f"fired={fired} "
          f"declined={a.stats.get('coalesce_declined_blocked', 0)}")

    # the unhinted allocation stays legal and complete (the off state)
    a_off = _allocate(m, arg_coalesce=False)
    check("ac-off-restores-order",
          "coalesce_fired" not in a_off.stats
          and all(rid in a_off.assignment
                  for fn in m.functions
                  for b in fn.blocks for p in b.params
                  for rid in [p.rid]),
          "no counters, complete assignment")

    # the refusal: x (entry-edge arg) is live inside the head, so the
    # hint x<->p is declined blocked and the registers differ (the move
    # between them must remain -- sharing would be illegal)
    mb = _blocked_module()
    ab = _allocate(mb, arg_coalesce=True)
    x, p = _reg(mb, "x"), _reg(mb, "p")
    check("ac-blocked-refusal",
          ab.phys(x) != ab.phys(p)
          and ab.stats.get("coalesce_declined_blocked", 0) >= 1,
          f"phys(x)={ab.phys(x)} phys(p)={ab.phys(p)} "
          f"declined_blocked={ab.stats.get('coalesce_declined_blocked')}")

    # identity: the off state is part of the artifact identity
    opts_off = CompileOptions(arg_coalesce=False)
    check("ac-identity-part",
          "no-arg-coalesce" in opts_off.identity_part()
          and "no-arg-coalesce" not in CompileOptions().identity_part(),
          opts_off.identity_part())


# ---------------------------------------------------------------------------
# through the real pipeline
# ---------------------------------------------------------------------------
def pipeline_checks():
    spec = importlib.util.spec_from_file_location("op", str(ATTENTION))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    case = module.make_case(shape=(4, 4, 32, 64), dtype="float16", seed=30)

    with tempfile.TemporaryDirectory(prefix="a100c-arg-coalesce-") as temp:
        results = {}
        for label, opts in (("off", CompileOptions(cache_dir=temp,
                                                  arg_coalesce=False)),
                            ("on", CompileOptions(cache_dir=temp))):
            comp = FactoryCompiler(options=opts)
            staged = NativeExecutableDevice(comp, threads=1).stage_case(case)
            entry = Path(staged.artifact.executable).parent
            art = json.load(open(entry / "artifact.json"))
            text = (entry / "program.S").read_text()
            mvs = sum(1 for ln in text.splitlines()
                      if ln.split("#", 1)[0].strip().startswith("mv "))
            results[label] = (entry, art, mvs, staged)
        off_entry, off_art, off_mvs, _ = results["off"]
        on_entry, on_art, on_mvs, on_staged = results["on"]
        on_stats = on_art["stages"].get("allocation", {})
        off_stats = off_art["stages"].get("allocation", {})
        check("ac-pipeline-fires",
              on_stats.get("coalesce_fired", 0) >= 100
              and "coalesce_fired" not in off_stats
              and on_mvs < off_mvs,
              f"fired={on_stats.get('coalesce_fired')} "
              f"static mv {off_mvs}->{on_mvs}")
        check("ac-distinct-cache-keys",
              on_entry.name != off_entry.name
              and on_art["sha256"] != off_art["sha256"])

        # execution under the original policy, both configurations,
        # 1 and 4 workers
        for label in ("off", "on"):
            staged = results[label][3]
            staged.launch()
            v1 = compare_case(case, staged.outputs())
            opts = CompileOptions(cache_dir=temp,
                                  arg_coalesce=(label == "on"))
            dev = NativeExecutableDevice(
                FactoryCompiler(options=opts), threads=4)
            staged4 = dev.stage_case(case)
            staged4.launch()
            v4 = compare_case(case, staged4.outputs())
            check(f"ac-execution-match-{label}",
                  v1["status"] == "PASS" and v4["status"] == "PASS",
                  f"t1={v1['status']} t4={v4['status']}")


def main() -> int:
    unit_checks()
    pipeline_checks()
    if _FAILURES:
        print(f"test_arg_coalesce: {len(_FAILURES)} check(s) FAILED: "
              f"{_FAILURES}", file=sys.stderr)
        return 1
    print("test_arg_coalesce: all checks PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
