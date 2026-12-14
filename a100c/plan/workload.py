"""Cold-path worker selection from identity-stable TIR and the opened bundle."""
from __future__ import annotations

from math import prod

from a100c.frontend.gridmodel import Bin, Ind, Lit, MinMax, Ref, SumLoop
from a100c.ir import tir


def _scalar_read(binding):
    bits = f"bundle->scalars[{binding.record_index}].bits"
    cast = ("int" if binding.signed else "uint") + str(binding.width) + "_t"
    return f"((uint64_t)(int64_t)({cast}){bits})"


def _program_cost(block, parameters):
    cost, terms = 0, []

    def bound(value):
        if value is None or not value.type.is_int() or value.rank:
            return None
        producer = value.producer
        if producer is not None and producer.op == "const" and type(producer.attrs.get("value")) is int:
            return str(producer.attrs["value"])
        if value.vid in parameters:
            return f"((int64_t){_scalar_read(parameters[value.vid])})"
        return None

    for statement in block.statements:
        if isinstance(statement, tir.If):
            left = _program_cost(statement.then, parameters)
            right = _program_cost(statement.els, parameters)
            cost += 12
            terms.append(f"max_cost({left}, {right})")
        elif isinstance(statement, tir.Loop):
            bounds = [bound(value) for value in (statement.lower, statement.upper, statement.step)]
            count = f"trips({', '.join(bounds)})" if all(v is not None for v in bounds) else "2"
            terms.append(f"scale_cost({_program_cost(statement.body, parameters)}, {count})")
            cost += 12
        else:
            assert isinstance(statement, tir.Op)
            op = statement.op
            values = (*statement.operands, *statement.results)
            lanes = max((prod(extent.value for extent in value.shape) for value in values), default=1)
            if op == "linalg.dot":
                lhs, rhs = statement.operands[:2]
                cost += prod(extent.value for extent in lhs.shape) * rhs.shape[-1].value * 2
            elif op.startswith("atomic"):
                cost += 100 * lanes
            elif op in ("load", "store") and any(value.rank > 1 for value in values):
                cost += 48 * lanes
            elif op.startswith(("math.", "rng.", "arith.fdiv")):
                cost += 8 * lanes
            elif op not in ("const", "arange", "broadcast", "reshape", "realize"):
                cost += 6 * max(1, (lanes + 31) // 32)
    terms.insert(0, f"UINT64_C({min(cost, 1 << 40)})")
    return "(" + " + ".join(terms) + ")"


def native_selector(module, grid, layout, can_split):
    """Generate a selector translation unit; it does not change the worker hot path.

    The grid has the same proven ties as the generated worker. Shape/scalar
    values are loaded from the actual bundle, never from the compile case.
    The cost estimate is a scheduling hint, not an execution bound.
    """
    lines = ['#include "a100rt.h"', '',
             'static inline uint64_t max_cost(uint64_t a, uint64_t b) { return a > b ? a : b; }',
             'static inline uint64_t scale_cost(uint64_t cost, uint64_t count) {',
             '  const uint64_t cap = UINT64_C(1) << 40;',
             '  return count && cost > cap / count ? cap : cost * count;',
             '}',
             'static inline uint64_t trips(int64_t from, int64_t to, int64_t step) {',
             '  if (!step || (step > 0 ? to <= from : from <= to)) return 0;',
             '  uint64_t span = step > 0 ? (uint64_t)to - from : (uint64_t)from - to;',
             '  uint64_t stride = step > 0 ? step : -(uint64_t)step;',
             '  return 1 + (span - 1) / stride;',
             '}', '',
             'unsigned operator_choose_workers(const struct a100rt_bundle *bundle, unsigned limit) {']
    if layout.view_order:
        lines.append(f'  if (bundle->nviews < {len(layout.view_order)}) return 1;')
    if layout.scalar_order:
        lines.append(f'  if (bundle->nscalars < {len(layout.scalar_order)}) return 1;')
    serial = 0

    def emit(expression, indent="  ", indices=None):
        nonlocal serial
        if indices is None:
            indices = {}
        if isinstance(expression, Lit):
            return f"UINT64_C({expression.value % (1 << 64)})"
        if isinstance(expression, Ind):
            return indices[expression.loop]
        if isinstance(expression, Ref):
            kind, name, *axis = grid.ties[expression.key]
            if kind == "scalar":
                binding = layout.scalar_of(name)
                return _scalar_read(binding)
            assert kind == "view_extent"
            view = layout.view_of(name).view_index
            dim = axis[0] if axis else 0
            lines.append(f"{indent}if (bundle->views[{view}].ndim <= {dim}) return 1;")
            return f"((uint64_t)bundle->views[{view}].shape[{dim}])"
        if isinstance(expression, SumLoop):
            count = emit(expression.count, indent, indices)
            serial += 1
            index, accumulator = f"index_{serial}", f"sum_{serial}"
            lines.append(f"{indent}if ({count} > (UINT64_C(1) << 20)) return 1;")
            lines.append(f"{indent}uint64_t {accumulator} = 0;")
            lines.append(f"{indent}for (uint64_t {index} = 0; {index} < {count}; ++{index}) {{")
            value = emit(expression.body, indent + "  ", {**indices, expression.loop: index})
            lines.append(f"{indent}  {accumulator} += {value};")
            lines.append(f"{indent}}}")
            return accumulator
        left = emit(expression.left, indent, indices)
        right = emit(expression.right, indent, indices)
        if isinstance(expression, MinMax):
            comparison = "<" if expression.op == "min" else ">"
            return f"(((int64_t){left} {comparison} (int64_t){right}) ? {left} : {right})"
        assert isinstance(expression, Bin)
        if expression.op == "floordiv":
            lines.append(f"{indent}if (!{right}) return 1;")
        symbol = {"add": "+", "sub": "-", "mul": "*", "floordiv": "/"}[expression.op]
        return f"({left} {symbol} {right})"

    lines.append("  uint64_t programs = 1;")
    for index, axis in enumerate(grid.axes):
        expression = emit(axis)
        lines.append(f"  uint64_t axis_{index} = {expression};")
        lines.append(f"  if (!axis_{index} || axis_{index} > UINT64_MAX / programs) return 1;")
        lines.append(f"  programs *= axis_{index};")
    function = module.functions[0]
    parameters = {value.vid: layout.scalar_of(value.name) for value in function.params
                  if layout.scalar_of(value.name) is not None}
    cost = _program_cost(function.body, parameters)
    lines += [
        f"  const uint64_t program_ns = max_cost(1, {cost});",
        "  const uint64_t cap = UINT64_C(1) << 52;",
        "  uint64_t work_ns = programs <= cap / program_ns ? programs * program_ns : cap;",
        "  uint64_t bytes = 0;",
        "  for (uint32_t view = 0; view < bundle->nviews; ++view) {",
        "    uint64_t size = bundle->views[view].storage_size;",
        "    bytes += size < (cap - bytes) ? size : (cap - bytes);",
        "  }",
        "  if (work_ns < bytes / 2) work_ns = bytes / 2;",
        "  uint64_t tasks = programs;",
    ]
    if can_split:
        lines.append("  if (tasks == 1 && bytes >= 32768) tasks = 8;")
    lines += ["  return a100rt_choose_workers(tasks, work_ns, limit);", "}", ""]
    return "\n".join(lines)
