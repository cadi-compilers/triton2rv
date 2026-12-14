"""Compile and run the six absolute-value cases with four guest workers."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    root = Path(__file__).resolve().parents[1]
    operator = "suite/dev/absolute_kernel.py"
    with tempfile.TemporaryDirectory(prefix="a100c-smoke-") as directory:
        report = Path(directory) / "report.json"
        subprocess.run([sys.executable, "tools/run_scan.py", "--no-golden", "run",
                        "--operator", operator, "--threads", "4", "--report", str(report)],
                       cwd=root, check=True)
        results = json.loads(report.read_text())
    rows = results["cases"]
    expected = {(n, dtype) for n in (17, 97) for dtype in ("float32", "float16", "bfloat16")}
    observed = {(row["shape"][0], row["dtype"]) for row in rows if len(row["shape"]) == 1}
    if results["partial"] or len(rows) != len(expected) or observed != expected:
        raise SystemExit("Incomplete smoke report")
    for row in rows:
        if (row["operator"] != operator or row["status"] != "PASS" or row["threads"] != 4
                or not all(row[k] is True for k in ("compiled", "executed", "compared", "passed"))):
            raise SystemExit(f"Unverified case {row['id']}: {row['status']}")
    print("QEMU smoke passed (6 executed and compared cases)")


if __name__ == "__main__":
    main()
