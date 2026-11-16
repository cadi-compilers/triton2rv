#!/usr/bin/env python3
"""One call for the develop-optimization-pass verification chain.

This tool only wraps the established entry points -- it invents no new
measurement, comparison or staging path:

* staging/compilation goes through exactly the acceptance scan's route
  (``tools/run_scan.py``'s ``enumerated_rows`` + ``build_case`` +
  ``a100_support.native_device``, golden inputs, seed 30), so every identity
  it reports is the identity that path produces -- never an ad-hoc
  ``make_case`` identity (the recorded staging-identity trap);
* correctness is ``ScanDriver.run_case``: stage, launch, compare under the
  case's own policy -- tolerances and references are read from the case;
* paired metrics are ``tools/profiling/collect_metrics.py`` (steady-state
  per-call guest dynamic instructions; QEMU wall time auxiliary);
* witnesses are the four ``tools/check_*.py`` checks (positive mode, and
  ``--witness-mode`` additionally proves each must fail);
* the off-control compares the switched build's header-stripped
  instruction stream against a recorded baseline ``program.S`` byte for
  byte.

The default steps (``census,offcontrol``) are compile-only and fast; add
``correctness``, ``witnesses`` and ``paired`` when the rule is ready for
them.  The case set defaults to the latest round's paired set
(``tools/optimization/paired_cases.json`` -- maintained at each round's
close).  Full-set runs with correctness/paired are long: run them detached
per the long-command rule and poll ``verdict.json``.

Usage:
  python3 tools/optimization/evaluate_candidate.py \
      --switch A100C_EDGE_RELOAD --switch-value off \
      --steps census,offcontrol --out <round-dir>/eval
  python3 tools/optimization/evaluate_candidate.py \
      --switch A100C_BRANCH_FUSE --switch-value off --only matmul16 \
      --steps census,correctness,paired --out <round-dir>/eval
  python3 tools/optimization/evaluate_candidate.py \
      --switch A100C_MIRPASS_PRED --switch-value on --steps witnesses \
      --witness-mode --out <round-dir>/eval

Exit code 0 means every executed step's hard gate held: the switch changed
the artifact identity (census), every correctness row PASSed, every witness
check behaved (positive exits 0, witness mode exits nonzero), the paired
metrics collected without problems, and -- when a baseline was given -- the
off-control stream is byte-identical to it.
"""
from __future__ import annotations

import argparse
import difflib
import json
import os
import re
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
# the four declared witness checks.  Three follow the inject-a-defect
# convention: --witness must exit NONZERO (the check catches the defect).
# check_masked_tails.py inverts it: --witness builds the degraded
# (tail-predicate-dropped) artifact and requires the ragged CASE to fail --
# the script exits 0 when that demonstration succeeds, and exits 1 when the
# witness is vacuous (the degraded build left the guard intact).  The
# expected exit codes below encode each script's actual convention.
WITNESS_CHECKS = {
    "check_no_name_dispatch.py": ("nonzero", "injects a name branch; the check must catch it"),
    "check_numeric_policy.py": ("nonzero", "widens a tolerance; the check must catch it"),
    "check_masked_tails.py": (0, "drops the tail predicate; the ragged case must fail (exit 1 would mean the witness is vacuous)"),
    "check_stage_barriers.py": ("nonzero", "drops the stage barrier; the check must catch it"),
}
VERDICT_SCHEMA = "a100c-candidate-evaluation/v1"


def load_env():
    """The project .env, exactly as the other tools load it."""
    for line in (ROOT / ".env").read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ[key.strip()] = value.strip()


def import_scan_driver():
    for path in (str(ROOT), str(ROOT / "ops" / "harness")):
        if path not in sys.path:
            sys.path.insert(0, path)
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "a100c_scan_driver", ROOT / "tools" / "run_scan.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@contextmanager
def env_overrides(overrides):
    """Temporarily set/unset environment variables (None unsets)."""
    saved = {k: os.environ.get(k) for k in overrides}
    try:
        for key, value in overrides.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        yield
    finally:
        for key, old in saved.items():
            if old is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old


def find_row(scan, operator: str, shape, dtype: str):
    """The scan's own case lookup -- the canonical staging identity source."""
    rows = list(scan.enumerated_rows(
        str(ROOT / "ops" / "suite" / "manifest.json"), None, [operator]))
    matches = [r for r in rows if r["shape"] == list(shape)
               and r["dtype"] == dtype]
    if not matches:
        available = sorted({(tuple(r["shape"]), r["dtype"]) for r in rows})
        raise SystemExit(f"case not found: {operator} {shape} {dtype}; "
                         f"available: {available}")
    return matches[0]


def instruction_stream(program_s: Path):
    """The pure instruction stream: header lines dropped, trailing
    ``# [opN]``/``[peephole-*]`` annotations stripped, blanks removed."""
    stream = []
    for line in program_s.read_text().splitlines():
        if line.lstrip().startswith("#"):
            continue                      # header + rewritten-to-comment lines
        stream.append(line.split("#", 1)[0].rstrip())
    return [line for line in stream if line.strip()]


def cache_facts(key: str):
    """The recorded facts of one cache entry: identity, counters, header."""
    entry = ROOT / "a100c" / "cache" / key
    art = json.loads((entry / "artifact.json").read_text())
    facts = {
        "key": art["key"],
        "identity": art["identity"],
        "sha256": art["sha256"],
        "provenance": art.get("provenance"),
        "compile_ms": art.get("compile_ms"),
        "emission": art.get("stages", {}).get("emission"),
        "allocation": art.get("stages", {}).get("allocation"),
        "cache_entry": str(entry),
    }
    program_s = entry / "program.S"
    if program_s.is_file():
        header = [ln for ln in program_s.read_text().splitlines()
                  if ln.startswith("#")]
        facts["header"] = header
        facts["stream_lines"] = len(instruction_stream(program_s))
    passes_file = entry / "stage.passes.txt"
    if passes_file.is_file():
        try:
            facts["passes"] = json.loads(passes_file.read_text()).get("passes")
        except ValueError:
            facts["passes"] = None
    return facts


def stage_one(scan, row, seed: int, overrides: dict):
    """Compile one case through the canonical staging path under env
    overrides; returns the cache facts of the produced artifact."""
    import a100_support.native_device as nd
    with env_overrides(overrides):
        device = nd.make_device()
        device.threads = 1
        case = scan.build_case(row, seed=seed)
        staged = device.stage_case(case)
        executable = Path(staged.artifact.executable)
        meta = json.loads((executable.parent / "artifact.json").read_text())
        cache_hit = bool(getattr(staged.artifact, "cache_hit", False))
    facts = cache_facts(meta["key"])
    facts["cache_hit"] = cache_hit
    return facts


def stream_diff(default_stream, switched_stream):
    """The change surface between the two configs' instruction streams."""
    matcher = difflib.SequenceMatcher(a=default_stream, b=switched_stream,
                                      autojunk=False)
    removed, added, hunks = [], [], []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        removed.extend(default_stream[i1:i2])
        added.extend(switched_stream[j1:j2])
        if len(hunks) < 5:
            hunks.append({"tag": tag,
                          "default": default_stream[i1:i2][:5],
                          "switched": switched_stream[j1:j2][:5]})

    def mnemonic_histogram(lines):
        table = {}
        for line in lines:
            token = line.strip().split(" ")[0] if line.strip() else "(blank)"
            if token.endswith(":"):
                token = "(label)"
            table[token] = table.get(token, 0) + 1
        return dict(sorted(table.items(), key=lambda kv: -kv[1])[:12])

    return {"identical": not removed and not added,
            "removed_lines": len(removed), "added_lines": len(added),
            "removed_mnemonics": mnemonic_histogram(removed),
            "added_mnemonics": mnemonic_histogram(added),
            "first_hunks": hunks}


def step_census(case_defs, rows, scan, args, verdict):
    """Compile-only: both configs' cache facts + the stream change surface."""
    for case_def in case_defs:
        name = case_def["name"]
        print(f"[census] {name}: staging default config ...", flush=True)
        default = stage_one(scan, rows[name], args.seed, {})
        print(f"[census] {name}: staging switched config "
              f"({args.switch}={args.switch_value}) ...", flush=True)
        switched = stage_one(scan, rows[name], args.seed,
                             {args.switch: args.switch_value})
        entry = {"case": case_def["id"], "default": default,
                 "switched": switched}
        # the cache key is the full artifact identity (specialization +
        # compiler revision + options + layout + pass config); the
        # artifact.json "identity" field is the specialization part only and
        # is legitimately equal across configurations
        if default["key"] == switched["key"]:
            entry["identity_gate"] = "FAILED_switch_not_in_identity"
            verdict["problems"].append(
                f"{name}: {args.switch}={args.switch_value} did not change "
                f"the artifact key -- the switch is not plumbed into "
                f"CompileOptions.identity_part() (both staged as "
                f"{default['key']})")
        else:
            entry["identity_gate"] = "ok"
        entry["stream_diff"] = stream_diff(
            instruction_stream(Path(default["cache_entry"]) / "program.S"),
            instruction_stream(Path(switched["cache_entry"]) / "program.S"))
        # compile-time visibility: the pass's own cost is part of the rule's
        # profitability (two rounds learned compile-time blowups only from
        # full-input TIMEOUTs).  The stored compile_ms is the ORIGINAL
        # compile of each cache entry, so a fresh/cached mix is not a
        # comparable pair; the binding check for a rule remains a cold
        # compile of the heaviest identity (the gdn2 pattern).
        entry["compile_ms"] = {
            "default": default.get("compile_ms"),
            "switched": switched.get("compile_ms"),
            "cache_hit": {"default": default.get("cache_hit"),
                          "switched": switched.get("cache_hit")},
            "note": "comparable only when both entries were built in the "
                    "same session or both carry their original compile; "
                    "the binding compile-time check is a cold compile of "
                    "the heaviest identity",
        }
        if isinstance(entry["compile_ms"]["default"], (int, float)) \
                and isinstance(entry["compile_ms"]["switched"], (int, float)):
            entry["compile_ms"]["delta"] = (entry["compile_ms"]["switched"]
                                            - entry["compile_ms"]["default"])
        verdict["cases"][name]["census"] = entry
        diff = entry["stream_diff"]
        cm = entry["compile_ms"]
        print(f"[census] {name}: key {default['key'][:12]} vs "
              f"{switched['key'][:12]} ({entry['identity_gate']}); "
              f"specialization {default['identity']}; stream "
              f"-{diff['removed_lines']}/+{diff['added_lines']} lines"
              + (" (identical -- the rule does not change this case's "
                 "emission)" if diff["identical"] else ""),
              flush=True)
        print(f"[census] {name}: compile_ms default {cm['default']} / "
              f"switched {cm['switched']}"
              + (f" (delta {cm['delta']:+d}ms)" if "delta" in cm else "")
              + f"; cache_hit {cm['cache_hit']['default']}/"
              f"{cm['cache_hit']['switched']}", flush=True)


def step_offcontrol(case_defs, verdict, args):
    """The switched stream vs a recorded pre-change baseline, byte for byte."""
    if not args.baseline_program_S:
        verdict["offcontrol"] = {"status": "skipped_no_baseline",
                                 "note": "pass --baseline-program-S (the same "
                                         "case compiled at the pre-change "
                                         "revision, same staging path)"}
        print("[offcontrol] skipped: no --baseline-program-S", flush=True)
        return
    if len(case_defs) != 1:
        raise SystemExit("--baseline-program-S applies to exactly one case: "
                         "narrow with --only <name>")
    name = case_defs[0]["name"]
    census = verdict["cases"][name].get("census")
    if not census:
        raise SystemExit("offcontrol needs the census step first")
    switched_stream = instruction_stream(
        Path(census["switched"]["cache_entry"]) / "program.S")
    baseline_stream = instruction_stream(Path(args.baseline_program_S))
    identical = switched_stream == baseline_stream
    first_diff = None
    if not identical:
        for index, (a, b) in enumerate(zip(switched_stream, baseline_stream)):
            if a != b:
                first_diff = {"line": index, "switched": a, "baseline": b}
                break
        if first_diff is None:
            first_diff = {"line": min(len(switched_stream),
                                      len(baseline_stream)),
                          "switched": "(stream length differs)",
                          "baseline": "(stream length differs)"}
    verdict["offcontrol"] = {
        "status": "identical" if identical else "DIFFERS",
        "case": case_defs[0]["id"],
        "baseline_program_s": str(args.baseline_program_S),
        "switched_stream_lines": len(switched_stream),
        "baseline_stream_lines": len(baseline_stream),
        "first_difference": first_diff,
    }
    if not identical:
        verdict["problems"].append(
            f"{name}: off-control stream differs from the baseline "
            f"artifact -- first difference at instruction "
            f"{first_diff['line']}: {first_diff['switched']!r} vs "
            f"{first_diff['baseline']!r}")
    print(f"[offcontrol] {name}: "
          f"{verdict['offcontrol']['status']}", flush=True)


def step_correctness(case_defs, rows, scan, args, verdict):
    """Execute-and-compare under each case's own policy, both configs."""
    for case_def in case_defs:
        name = case_def["name"]
        for threads in args.threads_correctness:
            for label, overrides in (("default", {}),
                                     ("switched",
                                      {args.switch: args.switch_value})):
                tag = f"{name}[{label},t{threads}]"
                print(f"[correctness] {tag}: run_case ...", flush=True)
                began = time.monotonic()
                with env_overrides(overrides):
                    driver = scan.ScanDriver(SimpleNamespace(
                        threads=threads, case_timeout=args.case_timeout,
                        seed=args.seed, no_golden=False,
                        run_id=f"eval-candidate", resource_evidence=False,
                        resource_threads=4, fault_timeout=2.0,
                        flag_resource=[], manifest_path=None, group=None,
                        operator=None))
                    row = driver.run_case(rows[name])
                row["seconds"] = round(time.monotonic() - began, 3)
                verdict["cases"][name].setdefault(
                    "correctness", {})[f"{label},t{threads}"] = row
                if row["status"] != "PASS":
                    verdict["problems"].append(
                        f"{tag}: {row['status']} {row.get('detail', '')}")
                print(f"[correctness] {tag}: {row['status']} "
                      f"({row['seconds']}s)", flush=True)


def step_witnesses(verdict, args):
    """The four declared checks; --witness-mode also proves each can fail
    (per each script's exit-code convention -- see WITNESS_CHECKS)."""
    verdict["witnesses"] = {}
    for script, (witness_expectation, description) in WITNESS_CHECKS.items():
        modes = [((), 0)]
        if args.witness_mode:
            modes.append((("--witness",), witness_expectation))
        for extra, expected_rc in modes:
            label = script if not extra else f"{script} --witness"
            print(f"[witnesses] {label} ...", flush=True)
            began = time.monotonic()
            try:
                proc = subprocess.run(
                    [sys.executable, "-B", str(ROOT / "tools" / script),
                     *extra],
                    capture_output=True, text=True,
                    timeout=args.witness_timeout)
                rc, err = proc.returncode, proc.stderr.strip()[-300:]
            except subprocess.TimeoutExpired:
                rc, err = None, f"timeout after {args.witness_timeout}s"
            record = {"exit_code": rc, "expected": expected_rc,
                      "description": description,
                      "seconds": round(time.monotonic() - began, 3),
                      "stderr_tail": err}
            if expected_rc == 0 and rc != 0:
                verdict["problems"].append(
                    f"{label}: positive check exited {rc}")
                record["gate"] = "FAILED"
            elif expected_rc == "nonzero" and rc == 0:
                verdict["problems"].append(
                    f"{label}: witness did NOT fail (exited 0)")
                record["gate"] = "FAILED"
            else:
                record["gate"] = "ok"
            verdict["witnesses"][label] = record
            print(f"[witnesses] {label}: exit {rc} "
                  f"({record['gate']})", flush=True)


def step_paired(case_defs, verdict, args):
    """collect_metrics per case per config; the paired per-call table."""
    for case_def in case_defs:
        name = case_def["name"]
        shape_text = ",".join(str(v) for v in case_def["shape"])
        per_config = {}
        for label, overrides in (("default", {}),
                                 ("switched", {args.switch:
                                               args.switch_value})):
            out_dir = Path(args.out) / "paired" / f"{label}-{name}"
            cmd = [sys.executable, "-B",
                   str(ROOT / "tools" / "profiling" / "collect_metrics.py"),
                   "--operator", case_def["operator"], "--shape", shape_text,
                   "--dtype", case_def["dtype"], "--threads", "1",
                   "--out", str(out_dir)]
            print(f"[paired] {name}[{label}]: collect_metrics ...",
                  flush=True)
            began = time.monotonic()
            try:
                proc = subprocess.run(
                    cmd, env={**os.environ, **overrides},
                    capture_output=True, text=True,
                    timeout=args.paired_timeout)
                if proc.returncode != 0:
                    verdict["problems"].append(
                        f"{name}[{label}]: collect_metrics exited "
                        f"{proc.returncode}: {proc.stderr.strip()[-300:]}")
                    continue
                metrics = json.loads((out_dir / "metrics.json").read_text())
                if metrics.get("problems"):
                    verdict["problems"].append(
                        f"{name}[{label}]: metrics problems: "
                        f"{metrics['problems']}")
                # program-region total alongside the per-call total: the
                # per-call number carries the ~500-600-op runtime dispatch
                # floor and a 10-25% runtime-region noise band on small
                # cases, while the program region (sum of
                # program_region.origins_per_call) is deterministic --
                # small-case comparisons judge on it (the case library's
                # measurement rule)
                origins = (metrics.get("program_region", {})
                                  .get("origins_per_call") or {})
                per_config[label] = {
                    "per_call_total": metrics["steady_state"]
                                            ["per_call_total"],
                    "program_region_total": round(sum(origins.values()), 1)
                    if origins else None,
                    "identity": metrics["artifact"]["identity"],
                    "evidence": str(out_dir / "metrics.json")}
            except subprocess.TimeoutExpired:
                verdict["problems"].append(
                    f"{name}[{label}]: collect_metrics timeout after "
                    f"{args.paired_timeout}s")
            print(f"[paired] {name}[{label}]: done "
                  f"({round(time.monotonic() - began, 1)}s)", flush=True)
        entry = {"configs": per_config}
        if "default" in per_config:
            entry["default_per_call"] = per_config["default"]["per_call_total"]
            if per_config["default"].get("program_region_total") is not None:
                entry["default_program_region"] = \
                    per_config["default"]["program_region_total"]
            if "baseline_per_call" in case_def:
                base = case_def["baseline_per_call"]
                entry["round_delta_vs_baseline"] = round(
                    (per_config["default"]["per_call_total"] - base) / base
                    * 100, 3)
            if ("baseline_program_region" in case_def
                    and per_config["default"].get(
                        "program_region_total") is not None):
                base = case_def["baseline_program_region"]
                entry["round_delta_vs_baseline_program_region"] = round(
                    (per_config["default"]["program_region_total"] - base)
                    / base * 100, 3)
        if "default" in per_config and "switched" in per_config:
            d, s = (per_config["default"]["per_call_total"],
                    per_config["switched"]["per_call_total"])
            entry["rule_marginal_default_vs_switched"] = round(
                (d - s) / s * 100, 3)
            dp = per_config["default"].get("program_region_total")
            sp = per_config["switched"].get("program_region_total")
            if dp is not None and sp is not None:
                entry["rule_marginal_program_region"] = round(
                    (dp - sp) / sp * 100, 3)
            entry["note"] = ("negative marginal = the default (rule-on) "
                             "configuration executes fewer instructions; "
                             "small cases judge on program_region "
                             "(deterministic), per_call carries the "
                             "runtime noise band")
        verdict["cases"][name]["paired"] = entry
        print(f"[paired] {name}: " + json.dumps(
            {k: v for k, v in entry.items() if k != "configs"}), flush=True)


def git_facts():
    def run(*cmd):
        try:
            return subprocess.run(["git", *cmd], cwd=ROOT,
                                  capture_output=True, text=True,
                                  timeout=30).stdout.strip()
        except Exception:                              # noqa: BLE001
            return None
    head = run("rev-parse", "HEAD")
    dirty = run("status", "--porcelain")
    return {"head": head,
            "dirty_files": len(dirty.splitlines()) if dirty else 0,
            "dirty": bool(dirty)}


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--switch", required=True,
                        help="the candidate's behavior switch, e.g. "
                             "A100C_EDGE_RELOAD")
    parser.add_argument("--switch-value", default="off",
                        help="the switched configuration's value (default "
                             "off; use on for opt-in rules)")
    parser.add_argument("--cases-file", default=str(
        ROOT / "tools" / "optimization" / "paired_cases.json"))
    parser.add_argument("--only",
                        help="comma-separated case names from the cases file")
    parser.add_argument("--steps", default="census,offcontrol",
                        help="comma-separated from census,offcontrol,"
                             "correctness,witnesses,paired")
    parser.add_argument("--threads-correctness", default="1,4",
                        help="comma-separated worker counts for the "
                             "correctness step")
    parser.add_argument("--baseline-program-S",
                        help="the same case's program.S compiled at the "
                             "pre-change revision (off-control; one case only)")
    parser.add_argument("--witness-mode", action="store_true",
                        help="also run each check's --witness form and "
                             "require it to fail")
    parser.add_argument("--case-timeout", type=float, default=120.0)
    parser.add_argument("--witness-timeout", type=float, default=900.0)
    parser.add_argument("--paired-timeout", type=float, default=1800.0)
    parser.add_argument("--seed", type=int, default=30)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    if not re.fullmatch(r"A100C_[A-Z0-9_]+", args.switch):
        raise SystemExit(f"--switch must be an A100C_* env switch, not "
                         f"{args.switch!r}")
    args.threads_correctness = [int(v) for v in
                                args.threads_correctness.split(",") if v]
    steps = [s.strip() for s in args.steps.split(",") if s.strip()]
    unknown = set(steps) - {"census", "offcontrol", "correctness",
                            "witnesses", "paired"}
    if unknown:
        raise SystemExit(f"unknown steps: {sorted(unknown)}")

    load_env()
    case_defs_all = json.loads(Path(args.cases_file).read_text())["cases"]
    if args.only:
        wanted = {v.strip() for v in args.only.split(",")}
        missing = wanted - {c["name"] for c in case_defs_all}
        if missing:
            raise SystemExit(f"unknown case names: {sorted(missing)}")
        case_defs = [c for c in case_defs_all if c["name"] in wanted]
    else:
        case_defs = case_defs_all
    for case_def in case_defs:
        # run_scan's case_id form: operator#shape#dtype
        case_def["id"] = (f"{case_def['operator']}#"
                          f"{json.dumps([int(v) for v in case_def['shape']])}"
                          f"#{case_def['dtype']}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    verdict = {"schema": VERDICT_SCHEMA,
               "switch": args.switch, "switch_value": args.switch_value,
               "steps": steps, "git": git_facts(),
               "cases": {c["name"]: {"id": c["id"]} for c in case_defs},
               "problems": []}

    print(f"evaluating {args.switch}={args.switch_value} on "
          f"{[c['name'] for c in case_defs]}; steps: {steps}", flush=True)
    began = time.monotonic()

    rows = {}
    if "census" in steps or "correctness" in steps:
        scan = import_scan_driver()
        for case_def in case_defs:
            rows[case_def["name"]] = find_row(
                scan, case_def["operator"], case_def["shape"],
                case_def["dtype"])

    if "census" in steps:
        step_census(case_defs, rows, scan, args, verdict)
    if "offcontrol" in steps:
        step_offcontrol(case_defs, verdict, args)
    if "correctness" in steps:
        step_correctness(case_defs, rows, scan, args, verdict)
    if "witnesses" in steps:
        step_witnesses(verdict, args)
    if "paired" in steps:
        step_paired(case_defs, verdict, args)

    verdict["seconds"] = round(time.monotonic() - began, 1)
    verdict["ok"] = not verdict["problems"]
    (out / "verdict.json").write_text(json.dumps(
        verdict, indent=2, default=str) + "\n")
    print(json.dumps({"ok": verdict["ok"],
                      "problems": verdict["problems"],
                      "seconds": verdict["seconds"],
                      "verdict": str(out / "verdict.json")}, indent=1),
          flush=True)
    return 0 if verdict["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
