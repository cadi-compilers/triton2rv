# Triton2RV

[English](README.en.md) · [编译器架构](COMPILER_ARCHITECTURE.md) · [算子语料](ops/README.md) · [CADI 工作流](https://github.com/cadi-compilers/cadi)

**Triton2RV 将 Triton 算子编译成在进迭时空（SpacemiT）K3 A100 核心上运行的 RISC-V 原生程序。** 它面向[大模型推理所用的 Triton 子集](ops/docs/SUBSET.md)，支持 RVV 向量化、适用的 IME 矩阵指令和多线程执行。

Triton2RV 是用 [CADI](https://github.com/cadi-compilers/cadi) 开发的编译器。这个仓库包含编译器、C 运行时、QEMU 执行工具和 500 个算子。编译和测试可以独立运行，无需模型或 zcode。

## 先跑一个算子

以下命令在 x86-64 Linux 上用 Python 3.10 和 3.11 验证过。请准备 Bash、Git、Make、Python、`venv` 和 pip。`make check` 只用 Python 标准库，检查语料文件的 SHA-256、用例数量和 Python 语法。

```bash
git clone https://github.com/cadi-compilers/triton2rv.git
cd triton2rv
make check
```

执行生成的程序需要交叉工具链和 QEMU。已有[锁定版本](a100_support/lock.json)的用户可以跳过下面的安装步骤。否则，从当前目录借用 CADI 的安装脚本。脚本需要 curl、支持 xz 的 tar 和 sha256sum，默认安装到 `~/.local/opt/a100`。如果相邻目录已有 `cadi`，跳过第一行即可。

```bash
git clone https://github.com/cadi-compilers/cadi.git ../cadi
A100_LOCK="$PWD/a100_support/lock.json" bash ../cadi/examples/a100/setup_toolchain.sh
```

如果系统缺少 `venv`，Debian 或 Ubuntu 用户可先安装 `python3-venv`。安装 Python 依赖后，运行[绝对值算子](ops/suite/dev/absolute_kernel.py)。

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
source a100_support/env.sh
make smoke
```

测试用 4 个计算线程运行长度为 17 和 97 的输入，分别覆盖 FP32、FP16 和 BF16。程序在 QEMU 中执行，主机读取输出并与独立参考结果比较。全部通过后，终端会显示 `QEMU smoke passed (6 executed and compared cases)`。

## 从 Triton 源码追到汇编

[`absolute_kernel.py`](ops/suite/dev/absolute_kernel.py#L15-L20) 用掩码保护向量尾部的读写。可以从一次运行的报告找到生成的 `program.S`，查看掩码如何传递到 RVV 指令。下面的命令沿用上一步的环境。Triton2RV 默认将编译产物保存在 Python 包 `a100c` 的 `cache/` 目录中。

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

在 FP32 版本中，`vle32.v` 和 `vse32.v` 的 `v0.t` 对应源码中的 `mask`。汇编注释标出算子文件和行号。同一目录里还有 `stage.tir.txt`、`stage.mir.allocated.txt` 和最终的可执行文件 `operator_exec`。

## 编译过程

| 阶段 | 做了什么 |
| --- | --- |
| [前端](a100c/frontend/) | 解析 Triton 源码，根据数据类型和编译期常量特化，生成并校验 [TIR](a100c/ir/tir.py) |
| [基础优化](a100c/passes/pipeline.py) | 常量折叠与传播、复制传播、强度削减、公共子表达式消除、循环不变量外提和死代码消除 |
| [执行规划](a100c/plan/)与[指令转换](a100c/lower/) | 划分线程工作，处理向量尾部、归约和矩阵分块，生成 [MIR](a100c/ir/mir.py) |
| [后端](a100c/backend/)与[运行时](a100c/runtime/) | 选择指令、分配寄存器、发射汇编，链接线程池、同步和数据读写代码 |

[编译入口](a100c/factory.py)生成完整的单算子程序。Python 负责准备输入和比对输出，目标程序在原生运行时内完成计算。扫描工具的 `--threads` 可选 1、2、4、8 个计算线程。原生程序 `operator_exec` 还支持 [`--threads auto`](a100c/tests/test_worker_policy.py)，可按工作量和可用 CPU 数选择线程数。

## 测试与复现

下表记录了[版本 `5301bb9`](https://github.com/cadi-compilers/triton2rv/commit/5301bb9b317600087563b17652ea80b26dfff6b1)（编译器源码摘要 `5d6241aabe253f40`）的全量复测结果。复测使用 QEMU 10.0.2、4 个计算线程和随机种子 30。核对并复用已有编译产物后，重新生成输入、执行所有用例并比对输出。

| 语料 | 算子 | 执行并比对通过 |
| --- | ---: | ---: |
| [dev](ops/suite/dev/) | 400 | 2,192 / 2,192 |
| [perf](ops/suite/perf/) | 100 | 542 / 542 |
| **合计** | **500** | **2,734 / 2,734** |

两组均按原始正确性规则验收。整数、索引和布尔输出精确比较，浮点输出使用各用例声明的容差。结果仅覆盖随仓库发布的语料和 QEMU 功能模拟，未测量实板性能。

### 运行专项测试

`make test` 包含冒烟测试、前端与中间表示校验、原生运行时、线程选择和 IME 指令验证。IME 测试与全量扫描需要 QEMU 指令计数插件。安装主机 GCC、pkg-config 和 GLib 开发头文件（Debian 或 Ubuntu 的 `libglib2.0-dev`）后，在仓库根目录构建插件。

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

### 扫描全部用例

首次编译 `complex_svd_pick_orthonormal_v_kernel` 和 `deconv3d_fwd_kernel` 可能需要数分钟。下面的命令提高超时上限，将结果写入 `results/full.json`，不读取历史运行日志。`--no-golden` 重新生成测试输入和参考结果，编译产物仍可复用。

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

[扫描工具](tools/run_scan.py)会把单个用例的失败写入报告并继续运行。判断结果时请检查 `partial` 和每一行的状态。要强制重新编译，可在扫描前用 `export A100C_CACHE_DIR="$(mktemp -d)"` 指定空缓存目录。

## 许可与来源

编译器、运行时及项目自有工具采用 [Apache-2.0](LICENSE)。`ops/` 中的第三方内容沿用各自的许可与署名，详见 [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES)、[来源记录](docs/compiler-agent/CORPUS_LOCK.json)和[语料变更记录](ops/.a100-derived.json)。
