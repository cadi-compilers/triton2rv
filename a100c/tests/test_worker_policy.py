"""Execute a single artifact at two workloads and two CPU limits."""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _bootstrap  # noqa: E402

ROOT = _bootstrap.bootstrap()

import numpy as np  # noqa: E402
from a100_support.native_io import pack_case, unpack_outputs  # noqa: E402
from a100c.driver import CompileOptions  # noqa: E402
from a100c.factory import FactoryCompiler  # noqa: E402


def main():
    path = ROOT / "ops" / "suite" / "perf" / "add_value.py"
    spec = importlib.util.spec_from_file_location("add_value_specimen", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    allowed = sorted(os.sched_getaffinity(0))[:8]
    maximum = max(count for count in (1, 2, 4, 8) if count <= len(allowed))
    with tempfile.TemporaryDirectory() as scratch:
        root = Path(scratch)
        compiler = FactoryCompiler(options=CompileOptions(cache_dir=str(root / "cache")))
        small = module.make_case(shape=(16,), dtype="float32")
        large = module.make_case(shape=(131072,), dtype="float32")
        artifact = compiler.compile_case(small)
        assert compiler.compile_case(large).executable == artifact.executable
        for index, (case, cpus, expected_workers) in enumerate(
            ((small, allowed, 1), (large, allowed, maximum), (large, allowed[:1], 1))
        ):
            bundle = root / str(index)
            pack_case(case, bundle)
            result = subprocess.run(
                ["taskset", "-c", ",".join(map(str, cpus)), str(ROOT / "a100_support/run-riscv.sh"),
                 str(artifact.executable), "--bundle", str(bundle / "bundle.bin"), "--threads", "auto",
                 "--repeats", "3"],
                check=True, capture_output=True, text=True, timeout=120,
            )
            status = json.loads(result.stdout.splitlines()[-1])
            assert status["threads"] == expected_workers and status["pool_initializations"] == 1, status
            assert status["repeats_all_equal"] and status["status"] == "ok", status
            assert sum(worker["items"] for worker in status["workers"]) == case["args"]["N"]
            np.testing.assert_array_equal(unpack_outputs(bundle)["output_ptr"], case["expected"]["output_ptr"])
    print("test_worker_policy: workload and CPU-limit adaptation passed")


if __name__ == "__main__":
    main()
