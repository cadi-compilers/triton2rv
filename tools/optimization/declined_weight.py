#!/usr/bin/env python3
"""Rank refused-optimization sites by dynamic weight -- the widening backlog.

The rounds record declined counters per rule (observable refusals), but
nothing ranks them by what the refusals COST.  This tool joins three
existing sources, inventing no new measurement:

* the canonical staging path (evaluate_candidate's helpers) for the default
  configuration's cache entry -- identity-bound like every other tool;
* ``tools/profiling/collect_metrics.py`` for the per-pc dynamic counts
  (run per case at the default configuration; QEMU, threads=1);
* ``tools/profiling/insn_manifest.py``'s pc map (source-attributed,
  byte-verified against the shipped executable) for instruction text and
  locations.

Over the sorted pcs it detects the DECLINED FORMS of the landed rules --
the original patterns a rule left in place.  Two forms are detected in this
version (the table below is deliberately extensible, one entry per rule):

* ``imm-fold:li+add-foldable`` -- an ``li rd, K`` (K inside the foldable
  window) whose immediately following source instruction consumes ``rd`` as
  the last operand of an add/addw/sub/subw.  The stream alone cannot prove
  single-use, so this is the foldable-LOOKING mass: the reason split
  (multi-use vs consumer vs range) comes from the artifact counters.
* ``branch-fuse:unfused-slt+branch`` -- a ``slt/sltu`` whose result feeds
  only the immediately following conditional branch's rs1 (the pair the
  fusion would have replaced with one blt/bltu).

Each detected site is weighted by its per-pc per-call dynamic executions;
sites are ranked by weight, aggregated per form per case and across cases.
The artifact's declined counters (rule x reason) are reported alongside --
the counters say WHY, this ranking says WHERE and HOW MUCH.

Usage:
  python3 tools/optimization/declined_weight.py --out <dir>            # all paired cases
  python3 tools/optimization/declined_weight.py --only attn --out <dir>

Raw per-pc count dumps and the staged assembly are deleted after reading
(--keep-raw retains them) -- the round-evidence hygiene rule as a default,
not an exhortation.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "tools" / "profiling"))

import evaluate_candidate as ec                     # noqa: E402
from insn_manifest import Manifest                  # noqa: E402

FOLDABLE_LO, FOLDABLE_HI = -2047, 2047


def _clean(text):
    """Instruction text without the trailing ``# [opN]`` annotation."""
    return (text or "").split("#", 1)[0].strip()


def _operands(text):
    """'add t2, t2, s11' -> ('add', ['t2', 't2', 's11'])."""
    parts = _clean(text).replace(",", " ").split()
    if not parts:
        return "", []
    return parts[0], parts[1:]


def per_call_counts(metrics_dir: Path, steady_repeats: int):
    """pc -> per-call executions from the two raw count files."""
    def load(name):
        rows = json.loads((metrics_dir / name).read_text())["instructions"]
        return {row["pc"]: row.get("executions", 0) for row in rows}

    r1, r2 = load("counts.r1.json"), load("counts.r2.json")
    out = {}
    for pc, total in r2.items():
        delta = total - r1.get(pc, 0)
        out[pc] = max(delta, 0) / steady_repeats
    return out


def detect_declined_forms(pc_map, weights):
    """The declined-form census over the sorted pcs.

    Returns {form: {sites: N, dynamic_per_call: W, top_sites: [...]}}.
    ``li`` is a pseudo-instruction the assembler may expand to two real
    instructions, so consecutive pcs with the same li text are one run and
    the pair test looks at the run boundary, not naive pc+4 adjacency.
    """
    forms = {
        "imm-fold:li+add-foldable": {"sites": 0, "dynamic_per_call": 0.0,
                                     "top_sites": []},
        "branch-fuse:unfused-slt+branch": {"sites": 0, "dynamic_per_call": 0.0,
                                           "top_sites": []},
    }
    pcs = sorted(pc_map)
    li_run = []          # consecutive pcs of one li source line

    def flush_li_run():
        li_run.clear()

    for index, pc in enumerate(pcs):
        record = pc_map[pc]
        mnemonic, operands = _operands(record.get("text", ""))
        weight = weights.get(pc, 0.0)

        if mnemonic == "li" and len(operands) >= 2:
            # a new li source line starts unless this pc continues the run
            prev = pc_map[pcs[index - 1]] if index else None
            prev_text = _clean(prev.get("text", "")) if prev else ""
            if prev_text != _clean(record.get("text", "")):
                flush_li_run()
            li_run.append((pc, record, weight, operands))
            continue

        # imm-fold: the instruction right after the li run consumes rd
        if li_run and mnemonic in ("add", "addw", "sub", "subw") \
                and operands and operands[-1] == li_run[0][3][0]:
            try:
                value = int(li_run[0][3][1])
            except ValueError:
                flush_li_run()
                continue
            if FOLDABLE_LO <= value <= FOLDABLE_HI:
                entry = forms["imm-fold:li+add-foldable"]
                entry["sites"] += 1
                run_weight = sum(item[2] for item in li_run)
                entry["dynamic_per_call"] += run_weight
                entry["top_sites"].append({
                    "pc": li_run[0][0], "per_call": round(run_weight, 2),
                    "text": _clean(li_run[0][1].get("text", "")),
                    "loc": li_run[0][1].get("loc")})
            flush_li_run()
            continue

        flush_li_run()

        # branch-fuse: slt/sltu whose rd is the next instruction's branch rs1
        if index and mnemonic in ("bne", "beq") and operands:
            prev = pc_map[pcs[index - 1]]
            prev_mnemonic, prev_ops = _operands(prev.get("text", ""))
            if prev_mnemonic in ("slt", "sltu") and prev_ops \
                    and prev_ops[0] == operands[0]:
                entry = forms["branch-fuse:unfused-slt+branch"]
                entry["sites"] += 1
                pair_weight = weight + weights.get(pcs[index - 1], 0.0)
                entry["dynamic_per_call"] += pair_weight
                entry["top_sites"].append({
                    "pc": pcs[index - 1], "per_call": round(pair_weight, 2),
                    "text": _clean(prev.get("text", "")),
                    "loc": prev.get("loc")})

    for entry in forms.values():
        entry["dynamic_per_call"] = round(entry["dynamic_per_call"], 2)
        entry["top_sites"] = sorted(entry["top_sites"],
                                    key=lambda s: -s["per_call"])[:10]
    return forms


def artifact_counters(entry: Path):
    """The declined counters (rule x reason) from the cache entry."""
    art = json.loads((entry / "artifact.json").read_text())
    stages = art.get("stages", {})
    counters = {
        "emission": {k: v for k, v in stages.get("emission", {}).items()
                     if isinstance(v, dict)},
        "allocation": {k: v for k, v in stages.get("allocation", {}).items()
                       if "coalesce" in k},
    }
    passes_file = entry / "stage.passes.txt"
    if passes_file.is_file():
        try:
            passes = json.loads(passes_file.read_text()).get("passes") or {}
            counters["passes"] = {
                name: {"fired": p.get("fired"), "declined": p.get("declined"),
                       "reasons": p.get("reasons")}
                for name, p in passes.items() if p.get("declined")}
        except ValueError:
            pass
    return counters


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cases-file", default=str(
        ROOT / "tools" / "optimization" / "paired_cases.json"))
    parser.add_argument("--only", help="comma-separated case names")
    parser.add_argument("--steady-repeats", type=int, default=5)
    parser.add_argument("--keep-raw", action="store_true",
                        help="retain the raw per-pc counts and staged "
                             "assembly (default: deleted after reading)")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    ec.load_env()
    scan = ec.import_scan_driver()
    case_defs = json.loads(Path(args.cases_file).read_text())["cases"]
    if args.only:
        wanted = {v.strip() for v in args.only.split(",")}
        case_defs = [c for c in case_defs if c["name"] in wanted]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    verdict = {"schema": "a100c-declined-weight/v1", "git": ec.git_facts(),
               "cases": {}, "ranking": [], "problems": []}

    for case_def in case_defs:
        name = case_def["name"]
        shape_text = ",".join(str(v) for v in case_def["shape"])
        row = ec.find_row(scan, case_def["operator"], case_def["shape"],
                          case_def["dtype"])
        print(f"[{name}] staging the default configuration ...", flush=True)
        with ec.env_overrides({}):
            import a100_support.native_device as nd
            device = nd.make_device()
            device.threads = 1
            case = scan.build_case(row, seed=30)
            staged = device.stage_case(case)
            executable = Path(staged.artifact.executable)
            meta = json.loads((executable.parent / "artifact.json").read_text())
        entry = ROOT / "a100c" / "cache" / meta["key"]

        metrics_dir = out / "metrics" / name
        print(f"[{name}] collect_metrics (default config) ...", flush=True)
        began = time.monotonic()
        proc = subprocess.run(
            [sys.executable, "-B",
             str(ROOT / "tools" / "profiling" / "collect_metrics.py"),
             "--operator", case_def["operator"], "--shape", shape_text,
             "--dtype", case_def["dtype"], "--threads", "1",
             "--steady-repeats", str(args.steady_repeats),
             "--out", str(metrics_dir)],
            capture_output=True, text=True, timeout=1800)
        if proc.returncode != 0:
            verdict["problems"].append(
                f"{name}: collect_metrics exited {proc.returncode}: "
                f"{proc.stderr.strip()[-300:]}")
            continue
        metrics = json.loads((metrics_dir / "metrics.json").read_text())
        if metrics["artifact"]["key"] != meta["key"]:
            verdict["problems"].append(
                f"{name}: identity mismatch -- staged {meta['key'][:12]} vs "
                f"measured {metrics['artifact']['key'][:12]}")
            continue

        weights = per_call_counts(metrics_dir, args.steady_repeats)
        manifest = Manifest(entry)
        pc_map, _, _ = manifest.build_pc_map(executable,
                                             out / "asm" / name)
        forms = detect_declined_forms(pc_map, weights)

        verdict["cases"][name] = {
            "case": metrics["case"], "key": meta["key"],
            "identity": metrics["artifact"]["identity"],
            "counters": artifact_counters(entry),
            "declined_forms": forms,
        }
        if not args.keep_raw:
            for raw in metrics_dir.glob("counts.r*.json"):
                raw.unlink()
        print(f"[{name}] done ({round(time.monotonic() - began, 1)}s): "
              + "; ".join(f"{form} sites={data['sites']} "
                          f"weight={data['dynamic_per_call']}/call"
                          for form, data in forms.items()), flush=True)

    # the cross-case ranking: which refused form carries the most weight
    ranking = {}
    for name, data in verdict["cases"].items():
        for form, entry in data["declined_forms"].items():
            slot = ranking.setdefault(form, {"sites": 0,
                                             "dynamic_per_call": 0.0,
                                             "cases": {}})
            slot["sites"] += entry["sites"]
            slot["dynamic_per_call"] += entry["dynamic_per_call"]
            slot["cases"][name] = entry["dynamic_per_call"]
    verdict["ranking"] = sorted(
        ({"form": form, **data} for form, data in ranking.items()),
        key=lambda r: -r["dynamic_per_call"])
    if not args.keep_raw:
        for asm_dir in (out / "asm").glob("*"):
            for stale in asm_dir.glob("program.o"):
                stale.unlink()

    verdict["ok"] = not verdict["problems"]
    (out / "declined-weight.json").write_text(json.dumps(
        verdict, indent=2, default=str) + "\n")
    print(json.dumps({"ranking": [
        {"form": r["form"], "sites": r["sites"],
         "dynamic_per_call": r["dynamic_per_call"],
         "by_case": r["cases"]} for r in verdict["ranking"]],
        "problems": verdict["problems"],
        "verdict": str(out / "declined-weight.json")}, indent=1), flush=True)
    return 0 if verdict["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
