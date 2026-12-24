# Triton2RV

[中文](README.md) · [Architecture](COMPILER_ARCHITECTURE.md) · [Operator corpus](ops/README.md) · [CADI workflow](https://github.com/cadi-compilers/cadi/blob/main/README.en.md)

**Triton2RV compiles Triton operators into native RISC-V programs for the A100 cores of the SpacemiT K3.** It targets a [subset of Triton used in LLM inference](ops/docs/SUBSET.md) and supports RVV vectorization, IME matrix instructions where applicable, and multithreaded execution.

Triton2RV was developed with [CADI](https://github.com/cadi-compilers/cadi). This repository includes the compiler, C runtime, QEMU runner and 500 operators. You can build and test the compiler without a model or a zcode session.

## Run your first operator

The examples were tested on x86-64 Linux with Python 3.10 and 3.11. You will need Bash, Git, Make and Python with `venv` and pip. The first check verifies the corpus hashes, case counts and Python syntax using only the Python standard library.

```bash
git clone https://github.com/cadi-compilers/triton2rv.git
cd triton2rv
make check
```

Running the generated programs requires the cross toolchain and QEMU. If you already have the [pinned versions](a100_support/lock.json), skip this step. Otherwise, use CADI's installer from the current directory. It needs curl, tar with xz support and sha256sum, and installs under `~/.local/opt/a100` by default. Skip the clone if you already have a sibling `cadi` checkout.

```bash
git clone https://github.com/cadi-compilers/cadi.git ../cadi
A100_LOCK="$PWD/a100_support/lock.json" bash ../cadi/examples/a100/setup_toolchain.sh
```

On Debian or Ubuntu, install `python3-venv` if needed. Install the Python dependencies and run the [absolute-value operator](ops/suite/dev/absolute_kernel.py).

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
source a100_support/env.sh
make smoke
```

The smoke test uses four compute threads to run vectors of length 17 and 97 in FP32, FP16 and BF16. QEMU executes the native programs. The host reads back the outputs and compares them with independent references. Look for `QEMU smoke passed (6 executed and compared cases)`.

## Trace a Triton kernel to assembly

[`absolute_kernel.py`](ops/suite/dev/absolute_kernel.py#L15-L20) masks loads and stores at the end of a vector. Follow a case from its report to `program.S` to see how that mask reaches the RVV instructions. Use the same shell environment as above. By default, Triton2RV stores build artifacts in the `cache/` directory of its `a100c` Python package.

```bash
python3 tools/run_scan.py --no-golden --seed 30 run \
  --operator suite/dev/absolute_kernel.py --threads 4 \
  --report results/absolute.json &&
python3 - <<'PY'
import json
from pathlib import Path

report = json.loads(Path("results/absolute.json").read_text())
case = next(row for row in report["cases"] if row["dtype"] == "float32")
print(case["id"], case["status"])
assembly = Path("a100c/cache") / case["artifact_key"] / "program.S"
print(assembly)
for line in assembly.read_text().splitlines():
    if line.strip().startswith(("vle32.v ", "vse32.v ")):
        print(line)
PY
```

In the FP32 program, `v0.t` on `vle32.v` and `vse32.v` corresponds to the kernel's `mask`. Comments point back to lines in the Triton source. The same directory contains `stage.tir.txt`, `stage.mir.allocated.txt` and the native executable `operator_exec`.

## Compilation pipeline

| Stage | Responsibility |
| --- | --- |
| [Frontend](a100c/frontend/) | Parse Triton, specialize on data types and compile-time constants, then build and verify [TIR](a100c/ir/tir.py) |
| [Optimization passes](a100c/passes/pipeline.py) | Fold and propagate constants, propagate copies, reduce operation strength, eliminate common subexpressions, hoist loop invariants and remove dead code |
| [Planning](a100c/plan/) and [lowering](a100c/lower/) | Partition work across threads, handle vector tails, reductions and matrix tiles, and lower to [MIR](a100c/ir/mir.py) |
| [Backend](a100c/backend/) and [runtime](a100c/runtime/) | Select instructions, allocate registers, emit assembly and link the thread pool, synchronization and I/O code |

The [compiler entry point](a100c/factory.py) produces a complete program for one operator. Python prepares inputs and compares results. Computation runs in the native program. The scan driver accepts 1, 2, 4 or 8 compute threads via `--threads`. The native executable `operator_exec` also supports [`--threads auto`](a100c/tests/test_worker_policy.py) to select a worker count based on workload and available CPUs.

## Tests and reproduction

The following results cover [revision `5301bb9`](https://github.com/cadi-compilers/triton2rv/commit/5301bb9b317600087563b17652ea80b26dfff6b1) (compiler source digest `5d6241aabe253f40`) under QEMU 10.0.2 with four compute threads and seed 30. The run reused verified compiled artifacts, regenerated the inputs, executed every case and compared all outputs.

| Suite | Operators | Executed and passed |
| --- | ---: | ---: |
| [dev](ops/suite/dev/) | 400 | 2,192 / 2,192 |
| [perf](ops/suite/perf/) | 100 | 542 / 542 |
| **Total** | **500** | **2,734 / 2,734** |

Both suites check correctness. Integer, index and Boolean outputs must match exactly. Floating-point results use each case's original tolerance. These results cover the included corpus under functional emulation. Board performance was not measured.

### Run the focused tests

`make test` covers the smoke test, frontend, IR verifiers, native runtime, worker selection and IME instruction checks. The IME tests and full scan require the QEMU instruction-count plugin. Install host GCC, pkg-config and GLib development headers (`libglib2.0-dev` on Debian or Ubuntu), then build the plugin from the repository root.

```bash
source a100_support/env.sh
mkdir -p a100_support/build
gcc -O2 -shared -fPIC -pthread \
  -I"$A100_PREFIX/jdsk-qemu-10.0.2/include" \
  $(pkg-config --cflags glib-2.0) \
  a100_support/probes/instruction_counts.c \
  -o a100_support/build/instruction_counts.so
make test
```

### Run the full corpus

Cold compilation of `complex_svd_pick_orthonormal_v_kernel` and `deconv3d_fwd_kernel` can take several minutes. This command increases the timeout and writes `results/full.json` without loading a previous run's journal. The `--no-golden` flag regenerates inputs and reference outputs while allowing reuse of compiled programs.

```bash
A100_EXECUTION_TIMEOUT=1200 python3 tools/run_scan.py --no-golden --seed 30 run \
  --threads 4 --report results/full.json &&
python3 - <<'PY'
import json
from pathlib import Path
from tools.run_scan import DEFAULT_MANIFEST, enumerated_rows

report = json.loads(Path("results/full.json").read_text())
rows = report["cases"]
expected = {r["id"] for r in enumerated_rows(DEFAULT_MANIFEST)}
actual = {r["id"] for r in rows}
if report["partial"] or actual != expected or len(rows) != len(expected) or not rows:
    raise SystemExit("Incomplete report or unexpected case IDs")
checks = ("compiled", "executed", "compared", "passed")
failed = [r["id"] for r in rows
          if r["status"] != "PASS" or not all(r[k] is True for k in checks)]
if failed:
    raise SystemExit(f"{len(failed)} failed, including {failed[:5]}")
print(f"{len(rows)}/{len(expected)} PASS")
PY
```

The [scan driver](tools/run_scan.py) records individual failures and continues. Check `partial` and each case's status before accepting a run. To force a cold build, set `export A100C_CACHE_DIR="$(mktemp -d)"` before the scan.

## License and provenance

The compiler, runtime and project-authored tools are licensed under [Apache-2.0](LICENSE). Third-party material in `ops/` retains its own licenses and attribution. See the [third-party notices](THIRD_PARTY_NOTICES), [source records](docs/compiler-agent/CORPUS_LOCK.json) and [corpus changes](ops/.a100-derived.json).
