#!/usr/bin/env python3
"""test_vsl_deaddst.py -- the emitter's dead-dst exact-dedup widening (the
vsl-deaddst round): a config-redundant vsetvli whose vl-result dst differs
from the previous setter's is removed when the vl result is MIR-dead
module-wide (the exact def-use count over operands and br/brc edge args),
instead of being blocked by the allocator's fresh dead-dst choice.

Checks (each must hold for exit 0):

  * vd-unit-fires: the dead-dst duplicate setter disappears (the
    [peephole-vsetvli] annotation carries its op index), the stream
    loses exactly that instruction;
  * vd-unit-declines-mir-live: the same shape with a LIVE vl result
    (the op not in the dead set) keeps the setter;
  * vd-unit-declines-config: a different (sew, lmul) setter is not
    deduped by this arm;
  * vd-unit-off-keeps: A100C_VSL_DEADDST=off keeps the setter (the
    pre-round dst-equality-only behavior);
  * vd-pipeline-fires: through the real pipeline a staging-heavy case
    fires the widening (counters in the emission stats, annotations in
    the stream) under a distinct cache key, and the switched-off build
    reports zero widenings;
  * vd-execution-match: the case executes and compares PASS under its
    original policy at 1 and 4 workers in BOTH configurations.

Run: python3 a100c/tests/test_vsl_deaddst.py   (exit 0 = PASS)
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

from a100c.backend import emit as emit_mod               # noqa: E402
from a100c.driver import CompileOptions                  # noqa: E402
from a100c.factory import FactoryCompiler                # noqa: E402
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
# unit checks over _peephole directly (the peephole-unit pattern of
# test_backend_vector_state.py: the dead-set is op indexes)
# ---------------------------------------------------------------------------
_UNIT_LINES = [
    "vsetvli t5, x0, e32, m1, ta,ma  # [op1] u",
    "vluxei64.v v1, (s1), v2  # [op2] u",
    "li s1, 84864  # [op3] u",
    "add t1, t1, s1  # [op4] u",
    "vsetvli s1, x0, e32, m1, ta,ma  # [op5] u",
    "vsuxei64.v v1, (t1), v2  # [op6] u",
    "addi a1, a1, 32  # [op7] u",
    "blt t2, t0, .Lbody  # [op8] u",
]


def _instr(text):
    return [ln.split("#", 1)[0].strip() for ln in text.splitlines()
            if ln.strip() and not ln.strip().startswith("#")
            and not ln.strip().startswith(".")]


def unit_checks():
    # fires: op5's vl result is MIR-dead and the config matches op1's
    out = emit_mod._peephole(list(_UNIT_LINES), vsl_deaddst=True,
                             dead_vl_ops={5})
    instr = _instr("\n".join(out))
    check("vd-unit-fires",
          sum(1 for ln in instr if ln.startswith("vsetvli")) == 1
          and "[peephole-vsetvli] [op5]" in "\n".join(out),
          f"setters kept={sum(1 for ln in instr if ln.startswith('vsetvli'))}")

    # declines-mir-live: op5's vl result has an MIR reader -> not dead
    out = emit_mod._peephole(list(_UNIT_LINES), vsl_deaddst=True,
                             dead_vl_ops=set())
    instr = _instr("\n".join(out))
    check("vd-unit-declines-mir-live",
          sum(1 for ln in instr if ln.startswith("vsetvli")) == 2,
          "a live vl result keeps the setter")

    # declines-config: a different sew is a different region request
    lines = list(_UNIT_LINES)
    lines[4] = "vsetvli s1, x0, e64, m2, ta,ma  # [op5] u"
    out = emit_mod._peephole(lines, vsl_deaddst=True, dead_vl_ops={5})
    instr = _instr("\n".join(out))
    check("vd-unit-declines-config",
          sum(1 for ln in instr if ln.startswith("vsetvli")) == 2,
          "a config change is not redundant")

    # off: the pre-round dst-equality-only behavior
    out = emit_mod._peephole(list(_UNIT_LINES), vsl_deaddst=False,
                             dead_vl_ops={5})
    instr = _instr("\n".join(out))
    check("vd-unit-off-keeps",
          sum(1 for ln in instr if ln.startswith("vsetvli")) == 2
          and "dead-dst widening" not in "\n".join(out),
          "the off switch restores the dst-equality-only dedup")


# ---------------------------------------------------------------------------
# through the real pipeline
# ---------------------------------------------------------------------------
def pipeline_checks():
    spec = importlib.util.spec_from_file_location("op", str(ATTENTION))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    case = module.make_case(shape=(4, 4, 32, 64), dtype="float16", seed=30)

    with tempfile.TemporaryDirectory(prefix="a100c-vsl-deaddst-") as temp:
        results = {}
        for label, opts in (
                ("off", CompileOptions(cache_dir=temp,
                                       vsetvli_dead_dst_dedup=False)),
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
        stats = em.get("peephole_vsl_deaddst", {})
        off_stats = off_art["stages"].get("emission", {}).get(
            "peephole_vsl_deaddst", {})
        on_n = sum(1 for ln in _instr(on_text)
                   if ln.startswith("vsetvli"))
        off_n = sum(1 for ln in _instr(off_text)
                    if ln.startswith("vsetvli"))
        check("vd-pipeline-fires",
              stats.get("fired", 0) >= 20
              and off_stats.get("fired", 0) == 0
              and on_n < off_n,
              f"fired={stats.get('fired')} on_vsetvli={on_n} "
              f"off_vsetvli={off_n}")
        check("vd-distinct-cache-keys",
              on_entry.name != off_entry.name
              and on_art["sha256"] != off_art["sha256"])

        # execution under the original policy, both configurations,
        # 1 and 4 workers
        for label in ("off", "on"):
            staged = results[label][3]
            staged.launch()
            v1 = compare_case(case, staged.outputs())
            opts = CompileOptions(
                cache_dir=temp,
                vsetvli_dead_dst_dedup=(label == "on"))
            dev = NativeExecutableDevice(
                FactoryCompiler(options=opts), threads=4)
            staged4 = dev.stage_case(case)
            staged4.launch()
            v4 = compare_case(case, staged4.outputs())
            check(f"vd-execution-match-{label}",
                  v1["status"] == "PASS" and v4["status"] == "PASS",
                  f"t1={v1['status']} t4={v4['status']}")


def main():
    unit_checks()
    pipeline_checks()
    if _FAILURES:
        print(f"test_vsl_deaddst: {_FAILURES} FAILED", flush=True)
        return 1
    print("test_vsl_deaddst: all checks PASS", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
