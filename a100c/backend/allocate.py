"""Allocation (BE-ALLOCATION-CORRECTNESS): every live value gets a location.

32 GPRs (minus the reserved ABI registers) and the 32 x 128 B vector
register file (F023/F028/F039/F041).  Interference comes from a real
liveness analysis over the real CFG (backward dataflow to a fixpoint, so
values live across back edges keep their whole-loop live ranges -- the
AM0128 prior), never from a linear scan of instruction order.

Register classes share the physical files they occupy:
  - GPR scalars        -> t0-t6, a1-a7, s1-s11 (a0/ra/sp/gp/tp/zero reserved;
    a0 carries the launch pointer at entry and call arguments);
  - vector m1 / masks  -> v1..v31 (v0 is the fixed working mask, never
    allocated; fixed v0 values are pre-colored);
  - vector m2 groups   -> even-aligned pairs (v2, v4, ..., v30).

Interference is recorded at definition points (a def interferes with
everything live after it), at block entries (block parameters interfere
with each other and with everything live-in), and across calls
(a100rt_stage_barrier clobbers every caller-saved GPR, psABI F045, so
values live across a call avoid those registers).

Instruction-local operand legality is separate from interference
(because an interference edge is absolute -- it would also forbid legal
exact-base placements): a mask-destination compare (vcmp/vcmpx) must not
place its one-register destination strictly inside an LMUL>1 source
register group (probed SIGILL on the pinned QEMU; the group's exact base
and disjoint registers are legal, T042).  The coloring checks this
against the pair's actual placement in both directions, and
_check_group_overlap asserts it after every successful coloring.

Exceeding a file is a compiler-owned spill/split decision (the vector file
has no architectural spill, F041): the live range is split -- the value is
stored to a stack slot after each definition (block parameters included,
stored at block entry) and reloaded into a fresh short-range value before
each use -- and coloring restarts (bounded rounds).  Vector groups spill
through whole-register transfers, preserving every byte without changing
VL/VTYPE, including runtime and zero AVL. Masks remain a located refusal
(a bounded, declared refusal, see ABSENT_FORMS).

The greedy coloring's candidate order carries the arg<->param coalescing
preference (OPT-ARG-COALESCE, default on; ``A100C_ARG_COALESCE=off``
restores the unhinted order byte for byte): a block parameter and the
position-matched argument of an incoming edge have no interference edge
between them, and the emitter's per-edge parallel move between them
vanishes exactly when the two land on one physical register -- the hint
tries that register first, gated by every existing legality check.  This
is the allocator-stability term the loop-rotation round's measured NET
asked for (attention's +120k mv/call coloring perturbation class).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from a100c.ir import mir
from a100c.target import TargetModel

__all__ = ["AllocationError", "Allocation", "allocate", "GPR_NAMES",
           "ALLOCATABLE_GPRS", "CALLER_SAVED", "register_pressure"]

#: ABI register names by index (RISC-V psABI, lp64d; F045)
GPR_NAMES = ["zero", "ra", "sp", "gp", "tp",
             "t0", "t1", "t2", "s0", "s1",
             "a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7",
             "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10", "s11",
             "t3", "t4", "t5", "t6"]

#: allocatable GPR indices (a0 carries launch/args; ra/sp/gp/tp/zero reserved)
ALLOCATABLE_GPRS = [5, 6, 7, 9, 11, 12, 13, 14, 15, 16, 17,
                    18, 19, 20, 21, 22, 23, 24, 25, 26, 27,
                    28, 29, 30, 31]

#: clobbered by every call (t0-t6, a0-a7)
CALLER_SAVED = {GPR_NAMES[i] for i in
                [5, 6, 7, 10, 11, 12, 13, 14, 15, 16, 17, 28, 29, 30, 31]}


class AllocationError(Exception):
    def __init__(self, loc, message: str):
        super().__init__(f"allocation: {message}"
                         + (f" (at {loc})" if loc else ""))
        self.loc = loc
        self.message = message


@dataclass
class Allocation:
    """The allocation result: every vreg has a physical location."""

    #: vreg rid -> physical name ('t0', 's3', 'v5', 'v0')
    assignment: Dict[int, str] = field(default_factory=dict)
    #: vreg rid -> (kind, span) for budget accounting
    shapes: Dict[int, Tuple[str, int]] = field(default_factory=dict)
    #: vreg rid -> spill slot index (spilled values only)
    spilled: Dict[int, int] = field(default_factory=dict)
    #: slot -> byte size
    slots: List[int] = field(default_factory=list)
    #: statistics reported against the budget (TGT-RESOURCE-BUDGET)
    stats: Dict[str, object] = field(default_factory=dict)

    def phys(self, reg: mir.VReg) -> str:
        got = self.assignment.get(reg.rid)
        if got is None:
            raise AllocationError(reg.loc,
                                  f"vreg {reg.name} has no physical location")
        return got

    def frame_bytes(self) -> int:
        return (sum(self.slots) + 15 + 16) & ~15

    def describe(self) -> dict:
        return {"assignment": dict(self.assignment),
                "spilled": dict(self.spilled),
                "slots": list(self.slots),
                "stats": dict(self.stats)}


# ---------------------------------------------------------------------------
# Liveness over the real CFG
# ---------------------------------------------------------------------------


def _block_uses_defs(fn: mir.MFunction):
    """Per-block use/def sets; branch arguments are uses of the terminator."""
    uses: Dict[str, Set[int]] = {b.name: set() for b in fn.blocks}
    defs: Dict[str, Set[int]] = {b.name: set() for b in fn.blocks}
    for b in fn.blocks:
        for p in b.params:
            defs[b.name].add(p.rid)
        for op in b.ops:
            for o in op.operands:
                if o.rid not in defs[b.name]:
                    uses[b.name].add(o.rid)
            for r in op.results:
                defs[b.name].add(r.rid)
        for _target, args in b.branch_args().items():
            for a in args:
                if a.rid not in defs[b.name]:
                    uses[b.name].add(a.rid)
    return uses, defs


def _live_in(fn: mir.MFunction) -> Dict[str, Set[int]]:
    """live-in per block, iterated to a fixpoint (back edges included)."""
    uses, defs = _block_uses_defs(fn)
    succs = {b.name: b.successors() for b in fn.blocks}
    live_in: Dict[str, Set[int]] = {b.name: set() for b in fn.blocks}
    changed = True
    while changed:
        changed = False
        for b in reversed(fn.blocks):
            out: Set[int] = set()
            for s in succs[b.name]:
                out |= live_in[s]
            live = (out | uses[b.name]) - defs[b.name]
            if live != live_in[b.name]:
                live_in[b.name] = live
                changed = True
    return live_in


def _live_before(fn: mir.MFunction) -> Dict[str, List[Set[int]]]:
    """Per-block list ``before[i]`` = the live set immediately before op i,
    plus ``before[N]`` = the block-exit (live-out) set."""
    live_in = _live_in(fn)
    succs = {b.name: b.successors() for b in fn.blocks}
    result: Dict[str, List[Set[int]]] = {}
    for b in fn.blocks:
        out: Set[int] = set()
        for s in succs[b.name]:
            out |= live_in[s]
        live = set(out)
        befores: List[Set[int]] = [set(live)]          # before op N (exit)
        for op in reversed(b.ops):
            for r in op.results:
                live.discard(r.rid)
            for o in op.operands:
                live.add(o.rid)
            if op is b.ops[-1]:
                for _target, args in b.branch_args().items():
                    for a in args:
                        live.add(a.rid)
            befores.append(set(live))
        befores.reverse()                              # before[i] for op i
        result[b.name] = befores
    return result


def register_pressure(fn: mir.MFunction) -> Dict[str, int]:
    """Conservative register-file demand for a lowering cost decision.

    This read-only query uses the allocator's real CFG liveness and the
    indexed-memory EEW/EMUL constraints.  Inputs and results are counted
    together, including fixed masks.  It predicts demand, not successful
    coloring; allocation still owns all placement and spill decisions.
    """
    live = _live_before(fn)
    implied = _index_implied_groups(fn)
    regs = {reg.rid: reg for reg in _all_values(fn)}
    peak_gpr = peak_vector = 0
    for block in fn.blocks:
        for i, op in enumerate(block.ops):
            active = live[block.name][i] | {reg.rid for reg in op.results}
            scalar = vector = 0
            for rid in active:
                reg = regs.get(rid)
                if reg is None:
                    continue
                if reg.is_scalar():
                    scalar += 1
                elif reg.is_mask():
                    vector += 1
                elif reg.is_vector():
                    vector += max(reg.type.lmul, implied.get(rid, 1))
            peak_gpr = max(peak_gpr, scalar)
            peak_vector = max(peak_vector, vector)
    return {"gpr": peak_gpr, "vector_registers": peak_vector}


def _failure_live_set(fn: mir.MFunction, failed: Optional[mir.VReg]) -> Set[int]:
    """The rids live at the failing value's definition (the pressure
    source the non-convergence refusal names; empty when the value has
    no resolvable definition)."""
    if failed is None:
        return set()
    befores = _live_before(fn)
    for b in fn.blocks:
        for p in b.params:
            if p.rid == failed.rid:
                return set(befores[b.name][0])
        for i, op in enumerate(b.ops):
            if any(r.rid == failed.rid for r in op.results):
                after = befores[b.name][i + 1] if i + 1 <= len(b.ops) \
                    else befores[b.name][-1]
                return set(after)
    return set()


# ---------------------------------------------------------------------------
# Interference
# ---------------------------------------------------------------------------


def _loop_depths(fn: mir.MFunction) -> Dict[str, int]:
    index = {b.name: i for i, b in enumerate(fn.blocks)}
    headers = {s for b in fn.blocks for s in b.successors()
               if s in index and index[s] <= index[b.name]}
    depth = {b.name: 0 for b in fn.blocks}
    for h in headers:
        stack = [h]
        while stack:
            n = stack.pop()
            for b in fn.blocks:
                if n in b.successors() and depth[b.name] == 0:
                    depth[b.name] = 1
                    stack.append(b.name)
    return depth


def _interference(fn: mir.MFunction) -> Tuple[Dict[int, Set[int]], Dict[int, Set[str]]]:
    """The interference graph and the per-value physical avoid-sets."""
    befores = _live_before(fn)
    graph: Dict[int, Set[int]] = {}
    avoid: Dict[int, Set[str]] = {}

    def touch(r: mir.VReg) -> None:
        graph.setdefault(r.rid, set())
        avoid.setdefault(r.rid, set())

    def edge(a: int, b: int) -> None:
        if a != b:
            graph.setdefault(a, set()).add(b)
            graph.setdefault(b, set()).add(a)

    for b in fn.blocks:
        n = len(b.ops)
        # block-entry: params interfere with each other and with live-in
        entry_live = befores[b.name][0] if n else befores[b.name][0]
        for p in b.params:
            touch(p)
            for other in b.params:
                edge(p.rid, other.rid)
            for rid in entry_live:
                edge(p.rid, rid)
        for i, op in enumerate(b.ops):
            after = befores[b.name][i + 1] if i + 1 <= n else befores[b.name][-1]
            for r in op.results:
                touch(r)
                for rid in after:
                    edge(r.rid, rid)
                # mixed-LMUL vector ops (the widening address form: an m1
                # source feeding an m2 destination; an m2 index feeding an
                # m1 load result): the destination group must not overlap
                # ANY source group, even a dying one -- the hardware reads
                # the whole source group while writing the destination
                # group (a probe-found illegal-instruction form)
                for o in op.operands:
                    if o.is_vector() and r.is_vector() \
                            and r.type.lmul != o.type.lmul:
                        edge(r.rid, o.rid)
            for o in op.operands:
                touch(o)
            if op.opcode in ("callbarrier", "vmath"):
                # a100rt_stage_barrier and the libm calls behind vmath
                # clobber every caller-saved GPR (psABI, F045), so values
                # live across them avoid those registers
                for rid in after:
                    avoid.setdefault(rid, set()).update(CALLER_SAVED)
            if op.opcode == "vloadix":
                # T014: the indexed load reads its index vector while
                # writing the destination -- vd == vs2 is a broken form
                # under the pinned QEMU (probed: SIGILL; the mixed-LMUL
                # case is already covered above, the same-LMUL narrow
                # index class needed the explicit edge)
                idx = op.operands[1] if len(op.operands) >= 2 else None
                if idx is not None and idx.is_vector():
                    for r in op.results:
                        if r.is_vector():
                            edge(r.rid, idx.rid)
            if op.opcode == "vstoreix":
                # T036: the indexed store reads its index vector AND its
                # data operand -- the data register inside the index's
                # implied EMUL group is an illegal form (probed: SIGILL,
                # masked and unmasked).  The edge plus the index's
                # implied-group span keeps the data outside the group.
                idx = op.operands[1] if len(op.operands) >= 2 else None
                data = op.operands[2] if len(op.operands) > 2 else None
                if idx is not None and idx.is_vector() \
                        and data is not None and data.is_vector():
                    edge(data.rid, idx.rid)
            if op.opcode == "vrgather":
                # RVV vrgather: the destination must not overlap either
                # source (the index is read while the destination is
                # written -- vd == vs1 is an illegal form the hardware
                # traps on)
                for o in op.operands:
                    for r in op.results:
                        edge(r.rid, o.rid)
            if op.opcode == "vfmacc":
                # T013: vfmacc reads vs1/vs2 while accumulating into vd --
                # the destination group must not overlap either source
                # (the third operand z legitimately shares vd: the emitter
                # pre-copies it there)
                for o in op.operands[:2]:
                    for r in op.results:
                        edge(r.rid, o.rid)
            if op.opcode in ("vfncvt", "vfwcvt", "vmovv"):
                # T012: the widening/narrowing converts and the register
                # move read their source group while writing the
                # destination -- vd overlapping vs2 is an illegal form on
                # this target (probed: SIGILL)
                for o in op.operands:
                    for r in op.results:
                        edge(r.rid, o.rid)
        for _target, args in b.branch_args().items():
            for a in args:
                touch(a)
            for i, a in enumerate(args):
                for c in args[i + 1:]:
                    edge(a.rid, c.rid)
    return graph, avoid


def _file_of(reg: mir.VReg) -> str:
    return "gpr" if reg.is_scalar() else "vec"


def _candidates(reg: mir.VReg, target: TargetModel) -> List[int]:
    if reg.is_scalar():
        return list(ALLOCATABLE_GPRS)
    if reg.is_mask() or reg.type.lmul == 1:
        return list(range(1, target.vector_registers))
    # T029: LMUL > 1 groups allocate as naturally aligned register
    # groups (vN with N % lmul == 0; RVV requires group bases aligned to
    # the group size), v0 reserved as the working mask.  m4 groups cover
    # v4..v28 (7 slots), m8 v8..v24 (3 slots) -- the whole legal LMUL
    # range fits the 32 x 128 B file and the interference coloring owns
    # the budget (the plan's chunk decision already bounded its demand
    # to the same file)
    lmul = reg.type.lmul
    if lmul not in (2, 4, 8):
        raise AllocationError(reg.loc,
                              f"vector LMUL {lmul} is not a legal register "
                              "group (1/2/4/8)")
    return list(range(lmul, target.vector_registers, lmul))


def _phys_name(reg: mir.VReg, index: int) -> str:
    return GPR_NAMES[index] if reg.is_scalar() else f"v{index}"


def _all_values(fn: mir.MFunction) -> List[mir.VReg]:
    out: List[mir.VReg] = []
    seen: Set[int] = set()
    for b in fn.blocks:
        for p in b.params:
            if p.rid not in seen:
                seen.add(p.rid)
                out.append(p)
        for op in b.ops:
            for r in op.results:
                if r.rid not in seen:
                    seen.add(r.rid)
                    out.append(r)
    return out


def _coalesce_hints(fn: mir.MFunction) -> Dict[int, List[int]]:
    """rid -> ordered buddy rids for the arg<->param coalescing preference.

    A block parameter and the position-matched argument of an incoming
    edge have NO interference edge between them (branch args interfere
    with the co-args of their own edge, block params with the co-params
    of their own block entry, and a param is a def at its own block's
    entry so it is never live-in there) -- the emitter's parallel move
    between the two vanishes exactly when they land on one physical
    register.  The greedy order has no term for that coincidence, so it
    happens by luck; this map is the term.  Back-edge buddies come first
    (a loop's carried edge executes per iteration, its entry edge once),
    by the same reverse-order back-edge test ``_loop_depths`` uses.
    """
    index = {b.name: i for i, b in enumerate(fn.blocks)}
    by_name = {b.name: b for b in fn.blocks}
    back: Dict[int, List[int]] = {}
    fwd: Dict[int, List[int]] = {}

    def pair(a: int, p: int, bucket: Dict[int, List[int]]) -> None:
        lst = bucket.setdefault(a, [])
        if p not in lst:
            lst.append(p)
        lst = bucket.setdefault(p, [])
        if a not in lst:
            lst.append(a)

    for b in fn.blocks:
        for target_name, args in b.branch_args().items():
            tgt = by_name.get(target_name)
            if tgt is None or len(args) != len(tgt.params):
                continue
            is_back = (target_name in index
                       and index[target_name] <= index[b.name])
            for arg, param in zip(args, tgt.params):
                if arg.rid != param.rid:
                    pair(arg.rid, param.rid, back if is_back else fwd)
    hints: Dict[int, List[int]] = {}
    for rid in set(back) | set(fwd):
        buddies = back.get(rid, []) + fwd.get(rid, [])
        if buddies:
            hints[rid] = buddies
    return hints


def _try_color(fn: mir.MFunction, target: TargetModel,
               fixed: Dict[int, str],
               coalesce_hints: Optional[Dict[int, List[int]]] = None,
               counters: Optional[Dict[str, int]] = None
               ) -> Tuple[Optional[Dict[int, str]], Optional[mir.VReg]]:
    """Greedy graph coloring by spill weight.

    Returns (assignment, None) on success or (None, failing_value) when a
    value cannot be colored -- the failing value is the spill victim the
    caller splits (targeting the actual pressure, not a guess).

    ``coalesce_hints`` (OPT-ARG-COALESCE) biases the candidate order: a
    value with a position-matched buddy across a branch edge (a block
    param and its incoming arg, or an edge arg and its target param)
    tries the buddy's already-assigned register first.  Every existing
    legality check still gates the choice (interference, avoid sets,
    span/alignment, the T042 mask-group forms); a blocked hint falls
    through to the normal order, so the hint can only choose among
    registers the plain greedy could have chosen anyway -- never a
    coloring the unhinted pass would reject.
    """
    graph, avoid = _interference(fn)
    use_counts: Dict[int, int] = {}
    for b in fn.blocks:
        for op in b.ops:
            for o in op.operands:
                use_counts[o.rid] = use_counts.get(o.rid, 0) + 1
        for _target, args in b.branch_args().items():
            for a in args:
                use_counts[a.rid] = use_counts.get(a.rid, 0) + 1
    depth = _loop_depths(fn)
    values = _all_values(fn)
    # MECH-COMPILE-COST-LINEAR: every value's defining block as one
    # indexed map (a full _def_block scan per value made the weight
    # build quadratic; the big unrolled bodies -- complex_svd's
    # static_range nest -- spent the whole compile budget inside it,
    # and _try_color re-runs it per spill round)
    def_block: Dict[int, str] = {}
    for b in fn.blocks:
        for p in b.params:
            def_block.setdefault(p.rid, b.name)
        for op in b.ops:
            for r in op.results:
                def_block.setdefault(r.rid, b.name)
    weights = {v.rid: (use_counts.get(v.rid, 0) + 1)
               * (10.0 ** depth.get(def_block.get(v.rid, ""), 0))
               for v in values}

    assignment: Dict[int, str] = {}
    for v in values:
        if v.rid in fixed:
            assignment[v.rid] = fixed[v.rid]

    # the full physical span of every already-assigned value (an m2 value
    # at v2 occupies v2 and v3: a span-1 neighbour must not land on v3 --
    # the interference graph records the base name only).  T036: a value
    # consumed as an EEW>SEW indexed-access index occupies its IMPLIED
    # EMUL group even when its own type is narrower (the hardware reads
    # the whole group; the base must be group-aligned) -- the implied
    # width (from _index_implied_groups) overrides the value's own LMUL
    # for both the neighbour blocking and the value's own alignment.
    implied = _index_implied_groups(fn)
    mask_defs, mask_uses = _mask_compare_groups(fn)
    spans: Dict[int, int] = {
        v.rid: max(v.type.lmul if v.is_vector() else 1,
                   implied.get(v.rid, 1))
        for v in values}

    def _group_names(name: str, span: int) -> List[str]:
        if span <= 1 or not name.startswith("v"):
            return [name]
        try:
            base = int(name[1:])
        except ValueError:
            return [name]
        return [f"v{base + k}" for k in range(span)]

    for reg in sorted(values, key=lambda v: (-weights[v.rid], v.rid)):
        if reg.rid in fixed:
            continue
        taken: Set[str] = set()
        for n in graph.get(reg.rid, ()):
            name = assignment.get(n)
            if name is not None:
                taken.update(_group_names(name, spans.get(n, 1)))
        blocked = avoid.get(reg.rid, set())
        span = spans[reg.rid]
        if reg.is_scalar():
            candidates: List[int] = list(ALLOCATABLE_GPRS)
        elif reg.is_mask() or span == 1:
            candidates = list(range(1, target.vector_registers))
        elif span in (2, 4, 8):
            # naturally aligned groups (RVV): the implied EMUL group
            # aligns like an explicit LMUL group of the same width
            candidates = list(range(span, target.vector_registers, span))
        else:
            return None, reg        # an unalignable implied width
        chosen = None
        # OPT-ARG-COALESCE: the position-matched buddies' registers first
        # (back-edge buddies before entry-edge ones); every check below
        # still gates the choice, so a blocked or class-illegal hint just
        # falls through to the normal candidate order
        preferred: List[str] = []
        if coalesce_hints is not None and coalesce_hints.get(reg.rid):
            for buddy in coalesce_hints[reg.rid]:
                name = assignment.get(buddy)
                if name is not None and name not in preferred:
                    preferred.append(name)
            if preferred:
                base_name = (lambda idx: _phys_name(reg, idx)) if span == 1 \
                    else (lambda idx: f"v{idx}")
                by_name = {base_name(idx): idx for idx in candidates}
                hinted = [by_name[n] for n in preferred if n in by_name]
                if hinted:
                    candidates = hinted + [idx for idx in candidates
                                           if idx not in set(hinted)]
        for idx in candidates:
            names = ([_phys_name(reg, idx)] if span == 1
                     else [f"v{idx + k}" for k in range(span)])
            if any(nm in taken or nm in blocked for nm in names):
                continue
            if reg.is_mask():
                # T042: a mask-destination compare's vd must not fall
                # strictly inside an LMUL>1 source group (probed SIGILL on
                # the pinned QEMU); the group's exact base and any
                # disjoint register stay legal
                illegal = False
                for o_rid in mask_defs.get(reg.rid, ()):
                    name = assignment.get(o_rid)
                    if name is not None and name.startswith("v"):
                        base = int(name[1:])
                        if base < idx < base + spans.get(o_rid, 1):
                            illegal = True
                            break
                if illegal:
                    continue
            elif span > 1:
                # T042, reverse direction: a compare operand's register
                # group must not strictly contain an already-assigned
                # mask destination of a compare that reads this value
                illegal = False
                for m_rid in mask_uses.get(reg.rid, ()):
                    name = assignment.get(m_rid)
                    if name is not None and name.startswith("v"):
                        midx = int(name[1:])
                        if idx < midx < idx + span:
                            illegal = True
                            break
                if illegal:
                    continue
            chosen = names[0]
            break
        if chosen is None:
            return None, reg
        assignment[reg.rid] = chosen
        # the hint's own accounting (per spill round, aggregated by the
        # caller): fired / blocked (a colored buddy existed but the
        # checks or the class rejected every hinted register) / uncolored
        # (every buddy colors later -- its own coloring may still hint
        # off this value)
        if counters is not None and coalesce_hints is not None \
                and coalesce_hints.get(reg.rid):
            if chosen in preferred:
                counters["coalesce_fired"] = \
                    counters.get("coalesce_fired", 0) + 1
            elif preferred:
                counters["coalesce_declined_blocked"] = \
                    counters.get("coalesce_declined_blocked", 0) + 1
            else:
                counters["coalesce_declined_uncolored"] = \
                    counters.get("coalesce_declined_uncolored", 0) + 1
    return assignment, None


def _def_block(fn: mir.MFunction, reg: mir.VReg) -> str:
    for b in fn.blocks:
        if any(p.rid == reg.rid for p in b.params):
            return b.name
        for op in b.ops:
            if any(r.rid == reg.rid for r in op.results):
                return b.name
    return ""


# ---------------------------------------------------------------------------
# Spill / split
# ---------------------------------------------------------------------------


def _const_vl_regions(fn: mir.MFunction) -> Set[Tuple[int, int]]:
    """(sew, lmul) regions whose every establishing vsetvli carries a
    materialized CONSTANT AVL -- where a vector spill is legal in this
    slice.

    The spill sequence switches to vlmax to store the whole register
    group and then restores the displaced region; the emitter restores
    ANY constant AVL (vsetivli, or the register form past 31) and
    refuses a runtime AVL.  T014 allowed only AVL == vlmax; T036
    generalizes to every constant AVL: the tail-chunked lowering runs
    its regions at constant AVLs below vlmax (forward_pass_chunks'
    ``vb1`` lives in a vl=2 region of a 32-element file), and those
    spills restore exactly as well.  A (sew, lmul) established anywhere
    with a runtime AVL stays unspillable -- one runtime site would leave
    the restore refusing at emission."""
    consts: Dict[int, int] = {}
    for b in fn.blocks:
        for op in b.ops:
            if op.opcode == "sconst":
                consts[op.results[0].rid] = op.attrs["value"]
    avls: Dict[Tuple[int, int], List[Optional[int]]] = {}
    for b in fn.blocks:
        for op in b.ops:
            if op.opcode == "vsetvli":
                key = (op.attrs["sew"], op.attrs["lmul"])
                avl = op.operands[0] if op.operands else None
                avls.setdefault(key, []).append(
                    consts.get(avl.rid) if avl is not None else None)
    return {k for k, seen in avls.items()
            if seen and all(a is not None for a in seen)}


def _avl_feeds(fn: mir.MFunction) -> Set[int]:
    """Rids consumed as a vsetvli AVL operand.  Splitting or
    rematerializing such a value through the STACK replaces the AVL with
    a reload -- the emitter's region tracking would lose the constant
    and a later spill's region restore would refuse at emission (a
    pressure decision turning into an emission-time crash class).  A
    constant rematerialization keeps the sconst form, so constants stay
    eligible; everything else that feeds an AVL is never a victim."""
    feeds: Set[int] = set()
    for b in fn.blocks:
        for op in b.ops:
            if op.opcode == "vsetvli" and op.operands:
                feeds.add(op.operands[0].rid)
    return feeds


def _index_implied_groups(fn: mir.MFunction) -> Dict[int, int]:
    """rid -> the implied register-group width (EMUL) an indexed access
    reads its index operand at, when wider than the value's own LMUL.

    The RVV indexed-access rule: the index register group has
    EMUL = (EEW / SEW) * LMUL of the access's vtype.  The address
    machinery types its indices at that EMUL (``vi64m2`` beside an
    ``e32m1`` load), but a hand-computed index can arrive as ``vi64m1``
    (naive_attn's gather): the value needs one register, the HARDWARE
    reads the implied two-register group.  Probed on the pinned QEMU
    (T036): a destination -- or an indexed store's data operand --
    allocated inside the implied group raises an illegal instruction
    (SIGILL), and the group must be aligned.  The allocator reserves the
    implied width for the index value (alignment included) and the
    access's data side avoids the whole group."""
    implied: Dict[int, int] = {}
    for b in fn.blocks:
        for op in b.ops:
            if op.opcode not in ("vloadix", "vstoreix") or len(op.operands) < 2:
                continue
            idx = op.operands[1]
            if not idx.is_vector():
                continue
            data = op.results[0] if op.results else (
                op.operands[2] if len(op.operands) > 2 else None)
            if data is None or not data.is_vector():
                continue
            eew = op.attrs.get("eew", data.type.sew)
            sew = data.type.sew
            if eew <= sew or eew % sew:
                continue
            width = (eew // sew) * data.type.lmul
            if width > implied.get(idx.rid, 1):
                implied[idx.rid] = width
    return implied


def _mask_compare_groups(
        fn: mir.MFunction) -> Tuple[Dict[int, List[int]], Dict[int, List[int]]]:
    """The mask-destination compare maps (T042): mask rid -> its defining
    compares' vector-operand rids, and the reverse.

    ``vcmp``/``vcmpx`` write a one-register mask destination while reading
    their vector operands at the operands' full register-group span.
    Probed on the pinned QEMU endpoint (the declared target, F005/F042):
    a compare whose destination mask register falls STRICTLY INSIDE an
    LMUL>1 source group (group base < vd < base + span) raises an illegal
    instruction (SIGILL -- the fp16/bf16 reduction class: amax/count/
    mean/nansum/norm compare widened i64 offsets at e64,m2 and the mask
    landed at v5 inside the splat's v4-v5 group).  A destination at the
    group's exact base (``vmslt.vv v4, v2, v4``) or at any disjoint
    register is legal.  The probe matrix, at e64,m2 vl=32 VLEN=1024:
    vd=v5 over vs2 group v4-v5 SIGILL, vd=v4 (== vs2 base) ok, vd=v6
    (disjoint) ok, vd=v3 over vs1 group v2-v3 SIGILL, vd=v2 (== vs1
    base) ok, the same vd=v5 at m1 (no group) ok.

    The constraint is instruction-local, not a global interference edge:
    an edge would also forbid the legal exact-base form the fp32
    artifacts already use, so it is checked against the pair's actual
    placement in BOTH coloring directions -- the mask against
    already-assigned operand groups, and an operand group against an
    already-assigned mask it would strictly contain.
    """
    defs: Dict[int, List[int]] = {}
    uses: Dict[int, List[int]] = {}
    for b in fn.blocks:
        for op in b.ops:
            if op.opcode not in ("vcmp", "vcmpx"):
                continue
            if not op.results or not op.results[0].is_mask():
                continue
            mrid = op.results[0].rid
            for o in op.operands:
                if o.is_vector() and o.type.lmul > 1:
                    defs.setdefault(mrid, []).append(o.rid)
                    uses.setdefault(o.rid, []).append(mrid)
    return defs, uses


def _spill_attrs(reg: mir.VReg, slot: int) -> dict:
    if reg.is_vector():
        return {"slot": slot, "sew": reg.type.sew, "lmul": reg.type.lmul}
    return {"slot": slot}


def _split_value(fn: mir.MFunction, reg: mir.VReg, slot: int) -> bool:
    """Split one live range: store after every definition (block parameters
    get a store at block entry), reload before every use -- except that a
    block containing NO definition of the value reloads ONCE at its first
    use and shares that register for the whole block (a straight-line
    block's uses cannot observe the slot changing between them, so one
    load is observationally identical to per-use loads; the hot loop
    bodies otherwise pay one load per use for the most-used values --
    attention's staging bodies reloaded the workspace base 5-6x per
    iteration).  Returns False when the split is not implementable."""
    if reg.is_mask():
        return False
    if reg.is_vector() and reg.type.lmul not in (1, 2, 4, 8):
        return False
    fresh = [0]
    for b in fn.blocks:
        new_ops: List[mir.MOp] = []
        for p in b.params:
            if p.rid == reg.rid:
                new_ops.append(mir.MOp(
                    "vspill" if reg.is_vector() else "sspill", [p], [],
                    attrs=_spill_attrs(reg, slot), loc=p.loc))
        # the block-scoped reload: no definition of the value inside this
        # block means the spill slot's content is constant throughout the
        # block -- one reload before the first use serves every use,
        # including the terminator's carried args
        has_def = any(r.rid == reg.rid
                      for op in b.ops for r in op.results)
        first_use = None
        if not has_def:
            for i, op in enumerate(b.ops):
                if any(o.rid == reg.rid for o in op.operands) or (
                        op is b.ops[-1] and any(
                            a.rid == reg.rid for args in
                            b.branch_args().values() for a in args)):
                    first_use = i
                    break
        if first_use is not None:
            fresh[0] += 1
            value = mir.VReg(reg.type, name=f"{reg.name}.r{fresh[0]}",
                             loc=reg.loc)
            reload_op = mir.MOp(
                "vreload" if reg.is_vector() else "sreload", [], [value],
                attrs=_spill_attrs(reg, slot), loc=b.ops[first_use].loc)
            for i, op in enumerate(b.ops):
                if i == first_use:
                    new_ops.append(reload_op)
                op.operands = tuple(value if o.rid == reg.rid else o
                                    for o in op.operands)
                if op is b.ops[-1]:
                    op.attrs = dict(op.attrs)
                    for key in ("args", "true_args", "false_args"):
                        if key in op.attrs:
                            op.attrs[key] = [
                                value if a.rid == reg.rid else a
                                for a in op.attrs[key]]
                new_ops.append(op)
            b.ops = new_ops
            continue
        for i, op in enumerate(b.ops):
            is_term = op is b.ops[-1]
            uses_it = any(o.rid == reg.rid for o in op.operands)
            if is_term:
                uses_it = uses_it or any(
                    a.rid == reg.rid
                    for args in b.branch_args().values() for a in args)
            if uses_it:
                fresh[0] += 1
                value = mir.VReg(reg.type, name=f"{reg.name}.r{fresh[0]}",
                                 loc=reg.loc)
                new_ops.append(mir.MOp(
                    "vreload" if reg.is_vector() else "sreload", [], [value],
                    attrs=_spill_attrs(reg, slot), loc=op.loc))
                op.operands = tuple(value if o.rid == reg.rid else o
                                    for o in op.operands)
                if is_term:
                    op.attrs = dict(op.attrs)
                    for key in ("args", "true_args", "false_args"):
                        if key in op.attrs:
                            op.attrs[key] = [
                                value if a.rid == reg.rid else a
                                for a in op.attrs[key]]
            new_ops.append(op)
            for r in op.results:
                if r.rid == reg.rid:
                    new_ops.append(mir.MOp(
                        "vspill" if reg.is_vector() else "sspill", [r], [],
                        attrs=_spill_attrs(reg, slot), loc=r.loc))
        b.ops = new_ops
    return True


def _reload_defs(fn: mir.MFunction) -> Set[int]:
    """rids defined by a spill reload (values whose live range is already
    minimal: the reload sits immediately before its single use)."""
    out: Set[int] = set()
    for b in fn.blocks:
        for op in b.ops:
            if op.opcode in ("sreload", "vreload"):
                out.update(r.rid for r in op.results)
    return out


#: pure scalar defs whose op may be dropped once no use remains (a dead
#: def still interferes with everything live after it -- a phantom
#: register requirement at a point that can already sit at the file
#: limit, which is exactly what rematerialization is supposed to remove)
_PURE_SCALAR_DEFS = ("sconst", "sload", "strunc", "swext", "smove")


def _prune_dead_defs(fn: mir.MFunction, rids: Set[int]) -> None:
    """Drop the pure definition ops of ``rids`` that no use remains of
    (T036's convergence repair, the dead-original half).

    ``_remat_constant`` / ``_remat_argload`` rewrite every use to a fresh
    per-use product and used to leave the original definition behind
    ("dead, one op long").  A dead definition still needs a physical
    register at its own position -- interference is recorded at the def
    against everything live after it -- so every rematerialized original
    kept demanding a register at a point where the long-lived values
    already fill the file, and the round budget burned against phantoms.
    Only pure single-purpose defs are dropped; a block parameter or a
    value with any remaining use (operand or branch argument) keeps its
    definition."""
    params = {p.rid for b in fn.blocks for p in b.params}
    used: Set[int] = set()
    for b in fn.blocks:
        for op in b.ops:
            for o in op.operands:
                used.add(o.rid)
        for _target, args in b.branch_args().items():
            for a in args:
                used.add(a.rid)
    prunable = {r for r in rids if r not in used and r not in params}
    if not prunable:
        return
    for b in fn.blocks:
        kept: List[mir.MOp] = []
        for op in b.ops:
            results = {r.rid for r in op.results}
            if op.opcode in _PURE_SCALAR_DEFS and results and \
                    results <= prunable:
                continue                      # the dead original dissolves
            kept.append(op)
        b.ops = kept


def _const_values(fn: mir.MFunction) -> Dict[int, int]:
    """rid -> value for scalar constants: every def is an ``sconst``
    carrying the same value and the value is not a block parameter (a
    rematerializable constant -- T029's measured pressure source: the
    matrix lane hoists ~10 such constants, live across whole loop bodies
    with up to 27 uses each)."""
    def_values: Dict[int, List[int]] = {}
    params = {p.rid for b in fn.blocks for p in b.params}
    for b in fn.blocks:
        for op in b.ops:
            if op.opcode != "sconst":
                continue
            for r in op.results:
                if not r.is_scalar() or r.rid in params:
                    continue
                value = op.attrs.get("value")
                if not isinstance(value, int):
                    continue
                def_values.setdefault(r.rid, []).append(value)
    return {rid: values[0] for rid, values in def_values.items()
            if len(set(values)) == 1}


def _remat_constant(fn: mir.MFunction, reg: mir.VReg,
                    value: int) -> Set[int]:
    """Rematerialize one scalar constant at each of its uses (T029's
    convergence repair): every use is rewritten to a fresh ``sconst``
    materialized immediately before it -- the classic remat alternative
    to spill/split.  No stack slot, no store: the constant is pure, so
    the whole long live range dissolves into per-use one-op ranges.  The
    original definition is pruned once no use remains of it (T036: a
    dead def still demands a register at its position, and the
    vsetvli-AVL tracking only reads constants through their uses, which
    the rewrite has moved to the products).  Returns the fresh rids (the
    remat products -- never victims again)."""
    fresh = [0]
    products: Set[int] = set()
    for b in fn.blocks:
        new_ops: List[mir.MOp] = []
        for i, op in enumerate(b.ops):
            is_term = op is b.ops[-1]
            uses_it = any(o.rid == reg.rid for o in op.operands)
            if is_term:
                uses_it = uses_it or any(
                    a.rid == reg.rid
                    for args in b.branch_args().values() for a in args)
            if uses_it:
                fresh[0] += 1
                cv = mir.VReg(reg.type, name=f"{reg.name}.c{fresh[0]}",
                              loc=reg.loc)
                products.add(cv.rid)
                new_ops.append(mir.MOp("sconst", [], [cv],
                                       attrs={"value": value}, loc=op.loc))
                op.operands = tuple(cv if o.rid == reg.rid else o
                                    for o in op.operands)
                if is_term:
                    op.attrs = dict(op.attrs)
                    for key in ("args", "true_args", "false_args"):
                        if key in op.attrs:
                            op.attrs[key] = [
                                cv if a.rid == reg.rid else a
                                for a in op.attrs[key]]
            new_ops.append(op)
        b.ops = new_ops
    _prune_dead_defs(fn, {reg.rid})
    return products


def _argload_chains(fn: mir.MFunction) -> Dict[int, List[mir.MOp]]:
    """rid -> the reproducing op chain (root first) for scalar ARGUMENT
    LOADS (T032's convergence repair for the restructured-region
    pressure): a value whose whole definition is ``sload`` over the
    function's launch/bundle descriptor chain (constant offsets) plus
    the width-view ops ``strunc``/``swext``/``smove``.

    Pure within the program: the launch struct and the bundle descriptors
    are read-only for the program's duration (the program's stores go to
    the view buffers and the stats area, never the descriptors), and the
    chain's root is the entry parameter (fixed, always available).  The
    i32 argument views (``in_h`` narrowed, the strides) live across whole
    restructured loop nests -- adaptive_avg_pool2d holds eight of them
    against 25 allocatable GPRs -- so rematerializing them at their uses
    dissolves the long ranges exactly like the constants."""
    params = {p.rid for b in fn.blocks for p in b.params}
    defs: Dict[int, mir.MOp] = {}
    for b in fn.blocks:
        for op in b.ops:
            for r in op.results:
                defs[r.rid] = op
    chains: Dict[int, List[mir.MOp]] = {}

    def chain_of(rid: int, depth: int) -> Optional[List[mir.MOp]]:
        if rid in chains:
            return chains[rid]
        if depth > 4:
            return None
        op = defs.get(rid)
        if op is None:
            return None
        if op.opcode in ("strunc", "swext", "smove"):
            sub = chain_of(op.operands[0].rid, depth + 1)
            if sub is None:
                return None
            chains[rid] = sub + [op]
            return chains[rid]
        if op.opcode == "sload" and len(op.operands) == 1 \
                and isinstance(op.attrs.get("offset"), int) \
                and op.operands[0].rid in params:
            chains[rid] = [op]
            return chains[rid]
        if op.opcode == "sload" and len(op.operands) == 1 \
                and isinstance(op.attrs.get("offset"), int):
            sub = chain_of(op.operands[0].rid, depth + 1)
            if sub is not None:
                chains[rid] = sub + [op]
                return chains[rid]
        return None

    for rid, op in defs.items():
        chain_of(rid, 0)
    # a block-parameter occurrence breaks the single-def assumption --
    # exclude any value that is also a parameter
    for b in fn.blocks:
        for p in b.params:
            chains.pop(p.rid, None)
    return chains


def _remat_argload(fn: mir.MFunction, reg: mir.VReg,
                   chain: List[mir.MOp]) -> Set[int]:
    """Rematerialize one scalar argument load at each of its uses: the
    value's OWN def op is re-emitted with fresh vregs immediately before
    every use, and the use is rewritten to the fresh value.

    T032 (the single-op form): the operands' ranges already span the
    whole function (the entry's descriptor loads and views), so a fresh
    use adds no range extension and exactly ONE register at the use --
    the full-chain re-emission instead held the chain's intermediates
    live at the hottest points and made the pressure worse (the measured
    adaptive_avg_pool2d round burn).  A later split of an operand
    rewrites these uses like any other (the split walks the current
    module's ops)."""
    products: Set[int] = set()
    fresh = [0]
    def_op = chain[-1]
    for b in fn.blocks:
        new_ops: List[mir.MOp] = []
        for i, op in enumerate(b.ops):
            is_term = op is b.ops[-1]
            uses_it = any(o.rid == reg.rid for o in op.operands)
            if is_term:
                uses_it = uses_it or any(
                    a.rid == reg.rid
                    for args in b.branch_args().values() for a in args)
            if uses_it:
                fresh[0] += 1
                cv = mir.VReg(reg.type, name=f"{reg.name}.a{fresh[0]}",
                              loc=reg.loc)
                products.add(cv.rid)
                new_ops.append(mir.MOp(def_op.opcode,
                                       tuple(def_op.operands), [cv],
                                       attrs=dict(def_op.attrs),
                                       loc=op.loc))
                op.operands = tuple(cv if o.rid == reg.rid else o
                                    for o in op.operands)
                if is_term:
                    op.attrs = dict(op.attrs)
                    for key in ("args", "true_args", "false_args"):
                        if key in op.attrs:
                            op.attrs[key] = [
                                cv if a.rid == reg.rid else a
                                for a in op.attrs[key]]
            new_ops.append(op)
        b.ops = new_ops
    _prune_dead_defs(fn, {reg.rid})
    return products


def _pick_victim(fn: mir.MFunction, fixed: Dict[int, str],
                 exclude: Set[int],
                 failed: Optional[mir.VReg] = None,
                 graph: Optional[Dict[int, set]] = None,
                 consts: Optional[Dict[int, int]] = None,
                 rematted: Optional[Set[int]] = None,
                 argloads: Optional[Dict[int, List[mir.MOp]]] = None,
                 live_set: Optional[Set[int]] = None,
                 avl_feeds: Optional[Set[int]] = None,
                 ) -> Optional[mir.VReg]:
    """The spill/remat candidate, chosen against the failing point.

    The primary candidates are the values SIMULTANEOUSLY LIVE at the
    failing point (``live_set``, plus the failing value itself): only
    dissolving one of those relieves that point.  Interference
    neighbours are the secondary pool (a long-lived value interferes
    with thousands of defs, so the neighbour set is not the pressure --
    adaptive_avg_pool2d's whole-function live ``gn2`` has 2349
    neighbours while only 17 values are live at its def), and the whole
    function is the fallback.

    Within a pool the candidate with the MOST USES wins -- a many-use
    value has the long range, and dissolving it (remat or split) removes
    it from every failing point that range crosses, so one round
    relieves every such point at once.  T029/T032's classes are the
    equal-use special case: among equally-used candidates a
    rematerializable constant comes first (dissolution with no stack
    traffic), then an argument-load chain, then the failing value
    itself, then any other spillable.  The measured non-convergence this
    replaces spent the whole round budget dissolving one single-use
    constant after another -- each relieved only its own tiny window
    while ~20 long-lived descriptor/stride/pointer values carried 26-31
    simultaneously-live values at every point (T036).

    Masks, reload values and non-m1/m2/m4/m8 vectors are not spillable
    in this slice; ``exclude`` carries the consumed set (split, rematted
    AND the remat products -- re-rematerializing a product is a no-op
    that relieves nothing).
    """
    use_counts: Dict[int, int] = {}
    regs: Dict[int, mir.VReg] = {}
    reload_defs: Set[int] = set()
    for b in fn.blocks:
        for p in b.params:
            regs[p.rid] = p
        for op in b.ops:
            if op.opcode in ("sreload", "vreload"):
                reload_defs.update(r.rid for r in op.results)
            for o in op.operands:
                use_counts[o.rid] = use_counts.get(o.rid, 0) + 1
            for r in op.results:
                regs[r.rid] = r

    def rematable(reg: mir.VReg) -> bool:
        # ``exclude`` carries the consumed set (split, rematted AND the
        # remat products): re-rematerializing a product is a no-op that
        # relieves nothing
        return consts is not None and reg.rid in consts \
            and reg.rid not in exclude \
            and (rematted is None or reg.rid not in rematted) \
            and reg.rid not in reload_defs

    def argloadable(reg: mir.VReg) -> bool:
        return argloads is not None and reg.rid in argloads \
            and reg.rid not in consts \
            and reg.rid not in exclude \
            and (rematted is None or reg.rid not in rematted) \
            and reg.rid not in reload_defs \
            and reg.rid not in (avl_feeds or ())

    def spillable(reg: mir.VReg) -> bool:
        if reg.rid in fixed or reg.rid in exclude or reg.is_mask():
            return False
        if reg.rid in reload_defs:
            return False                  # already a short-range reload
        if reg.rid in (avl_feeds or ()):
            return False   # a reload as a vsetvli AVL de-constantizes
                           # the region the emitter must be able to
                           # restore around a spill
        if reg.is_vector() and reg.type.lmul not in (1, 2, 4, 8):
            return False
        return True

    def eligible(reg: mir.VReg) -> bool:
        return rematable(reg) or argloadable(reg) or spillable(reg)

    def class_rank(reg: mir.VReg) -> int:
        if rematable(reg):
            return 0
        if argloadable(reg):
            return 1
        if failed is not None and reg.rid == failed.rid:
            return 2                      # the failed value, T029/T032
        if spillable(reg):
            return 3
        if reg.is_mask():
            # only when nothing eligible exists anywhere: picking a mask
            # reaches the located mask-file exhaustion refusal instead
            # of silently giving up
            return 4
        return 5                          # never a victim (reload/consumed)

    def best_of(pool) -> Optional[mir.VReg]:
        best: Optional[mir.VReg] = None
        best_key = None
        for reg in pool:
            rank = class_rank(reg)
            if rank >= 5:
                continue        # reload products / consumed: never victims
            key = (-use_counts.get(reg.rid, 0), rank, reg.rid)
            if best_key is None or key < best_key:
                best, best_key = reg, key
        return best

    # primary pool: the failing point's simultaneously-live values
    pool: List[mir.VReg] = []
    if failed is not None and failed.rid in regs and eligible(regs[failed.rid]):
        pool.append(regs[failed.rid])
    for rid in (live_set or ()):
        if rid in regs and rid != (failed.rid if failed else None) \
                and eligible(regs[rid]):
            pool.append(regs[rid])
    victim = best_of(pool)
    if victim is not None:
        return victim
    # secondary: interference neighbours (a value live across the whole
    # function fails at defs far from its own -- the live set there is
    # what must shrink, and its members are the failed value's neighbours)
    neighbours: List[mir.VReg] = []
    if failed is not None and graph is not None:
        for n in graph.get(failed.rid, ()):
            if n in regs and n != failed.rid and eligible(regs[n]):
                neighbours.append(regs[n])
    victim = best_of(neighbours)
    if victim is not None:
        return victim
    # fallback: every value (masks included at rank 4 so the located
    # mask-exhaustion refusal still fires when nothing else remains)
    return best_of(regs.values())


def _allocate_function(module: mir.MModule, fn: mir.MFunction,
                       target: TargetModel, alloc: Allocation,
                       arg_coalesce: bool = True,
                       counters: Optional[Dict[str, int]] = None) -> None:
    fixed: Dict[int, str] = {}
    for b in fn.blocks:
        for op in b.ops:
            for r in op.results:
                if r.fixed_phys == "v0":
                    fixed[r.rid] = "v0"
    graph, _ = _interference(fn)
    fixed_ids = list(fixed)
    for i, a in enumerate(fixed_ids):
        for c in fixed_ids[i + 1:]:
            if c in graph.get(a, ()):
                raise AllocationError(
                    None, "two fixed v0 working masks are simultaneously "
                    "live; the lowering must serialize their uses")

    rounds = 0
    split_once: Set[int] = set()
    rematted: Set[int] = set()
    #: remat products (the fresh per-use sconsts): re-rematerializing one
    #: is a no-op that adds ops without relieving any pressure, so they
    #: are never victims again (T029's convergence repair)
    remat_products: Set[int] = set()
    while True:
        # the hint map is rebuilt each round: spill splits replace edge
        # args with fresh reload vregs, and the preference must follow
        # the CURRENT arg/param pairs
        hints = _coalesce_hints(fn) if arg_coalesce else None
        assignment, failed = _try_color(fn, target, fixed,
                                        coalesce_hints=hints,
                                        counters=counters)
        if assignment is not None:
            alloc.assignment.update(assignment)
            implied = _index_implied_groups(fn)
            for v in _all_values(fn):
                span = max(v.type.lmul if v.is_vector() else 1,
                           implied.get(v.rid, 1))
                alloc.shapes[v.rid] = ("mask" if v.is_mask() else
                                       "vec" if v.is_vector() else "gpr", span)
            return
        rounds += 1
        if rounds > 64:
            # the located refusal names the pressure source (T029): the
            # failing value, its position, and the simultaneous liveness
            # that exceeds the file at that point
            live_at = _failure_live_set(fn, failed)
            raise AllocationError(
                failed.loc,
                f"allocation did not converge for '{fn.name}' after "
                f"{rounds} spill rounds (each round rematerializes or "
                f"splits one value); the pressure source is value "
                f"'{failed.name}' ({failed.type!r}) at "
                f"{failed.loc or 'an unlocated position'} with "
                f"{len(live_at)} values simultaneously live against "
                f"{len(ALLOCATABLE_GPRS)} allocatable GPRs and "
                f"{target.vector_registers - len(target.reserved_vector_regs)}"
                f" vector registers -- a register-pressure pattern the "
                "splitter cannot resolve (a bounded, located refusal)")
        consts = _const_values(fn)
        argloads = _argload_chains(fn)
        reloads = _reload_defs(fn)
        consumed = split_once | rematted | remat_products
        # T029/T032/T036: the victim is chosen against the failing point
        # -- the failing value and its interference neighbours, most
        # relief first (a many-use rematerializable dissolves from every
        # point its range crosses; a many-use spillable splits into
        # reload windows).  The failed value itself is rung 3, so the
        # old failed-first policy's outcomes (T029's hoisted constants,
        # T032's argument views -- the failed value WAS the pressure
        # source) are preserved, while a failing single-use constant at
        # a point carried by long-lived values no longer spends the
        # round budget one tiny range at a time.  The interference is
        # recomputed each round so the preference targets the CURRENT
        # pressure (a stale graph leaves fresh reloads/remat products
        # neighbourless and the global fallback split uselessly).
        graph_now, _ = _interference(fn)
        victim = _pick_victim(fn, fixed, consumed, failed, graph_now,
                              consts=consts, rematted=rematted,
                              argloads=argloads,
                              live_set=_failure_live_set(fn, failed),
                              avl_feeds=_avl_feeds(fn))
        if victim is None:
            raise AllocationError(
                None, f"register pressure in '{fn.name}' exceeds the "
                "allocatable files and no spillable value remains (mask "
                "spill is not implemented; a bounded refusal)")
        if victim.rid in consts and victim.rid not in rematted:
            # rematerialization: no slot, no store -- every use gets a
            # fresh sconst immediately before it
            products = _remat_constant(fn, victim, consts[victim.rid])
            rematted.add(victim.rid)
            remat_products.update(products)
            continue
        if victim.rid in argloads and victim.rid not in rematted:
            # T032: the argument-load chain rematerializes the same way
            # (a few pure loads per use, no stack traffic)
            products = _remat_argload(fn, victim, argloads[victim.rid])
            rematted.add(victim.rid)
            remat_products.update(products)
            continue
        if victim.is_mask():
            raise AllocationError(
                victim.loc,
                f"mask value '{victim.name}' cannot be spilled: the mask "
                "file is exhausted and mask spill is not implemented (a "
                "bounded, located refusal -- see ABSENT_FORMS)")
        slot = len(alloc.slots)
        alloc.slots.append(target.vlenb * victim.type.lmul
                           if victim.is_vector() else 8)
        split_once.add(victim.rid)
        if not _split_value(fn, victim, slot):
            raise AllocationError(
                victim.loc,
                f"value '{victim.name}' cannot be spilled (a bounded "
                "refusal, not a silent misallocation)")
        alloc.spilled[victim.rid] = slot


def _check_group_overlap(fn: mir.MFunction, alloc: "Allocation") -> None:
    """Post-allocation invariant: in a mixed-LMUL vector op the destination
    group must not overlap any source group (a hardware illegal-instruction
    form the allocator prevents by construction and asserts here)."""
    def indices(reg: mir.VReg) -> Set[int]:
        name = alloc.assignment.get(reg.rid)
        if name is None or not name.startswith("v"):
            return set()
        base = int(name[1:])
        span = alloc.shapes.get(reg.rid, ("vec", 1))[1]
        return set(range(base, base + span))

    for b in fn.blocks:
        for op in b.ops:
            for r in op.results:
                if not r.is_vector():
                    continue
                dst = indices(r)
                for o in op.operands:
                    if not o.is_vector():
                        continue
                    if o.type.lmul == r.type.lmul and \
                            op.opcode not in ("vfncvt", "vfwcvt", "vmovv",
                                              "vfmacc"):
                        continue
                    if op.opcode == "vfmacc" and o is op.operands[2]:
                        continue      # z legitimately pre-copied into vd
                    overlap = dst & indices(o)
                    if overlap:
                        raise AllocationError(
                            op.loc,
                            f"allocation gives '{r.name}' ({alloc.assignment.get(r.rid)}) "
                            f"a destination group overlapping source "
                            f"'{o.name}' ({alloc.assignment.get(o.rid)}) in "
                            f"'{op.opcode}' -- an overlap the "
                            "hardware rejects (illegal instruction)")
            # T042: a mask-destination compare's vd must not sit strictly
            # inside an LMUL>1 source register group (probed SIGILL on the
            # pinned QEMU; the exact group base and disjoint registers are
            # legal forms).  The coloring prevents this by construction;
            # this assert makes a regression fail at compile time instead
            # of launching an illegal instruction.
            if op.opcode in ("vcmp", "vcmpx") and op.results \
                    and op.results[0].is_mask():
                dst_name = alloc.assignment.get(op.results[0].rid)
                if dst_name is not None and dst_name.startswith("v"):
                    dst_index = int(dst_name[1:])
                    for o in op.operands:
                        if not o.is_vector():
                            continue
                        src_name = alloc.assignment.get(o.rid)
                        if src_name is None or not src_name.startswith("v"):
                            continue
                        base = int(src_name[1:])
                        span = alloc.shapes.get(o.rid, ("vec", 1))[1]
                        if base < dst_index < base + span:
                            raise AllocationError(
                                op.loc,
                                f"allocation gives the mask destination "
                                f"'{op.results[0].name}' ({dst_name}) a "
                                f"position strictly inside source "
                                f"'{o.name}' register group ({src_name}, "
                                f"span {span}) in '{op.opcode}' -- the "
                                "hardware rejects this form (illegal "
                                "instruction)")


def _promote_loop_bases(fn: mir.MFunction, alloc: Allocation,
                        counters: Dict[str, int]) -> None:
    """OPT-LOOP-SLOT-PROMOTE: hoist loop-invariant workspace-base sums
    into preheader-filled frame slots (the campaign round 2 rule).

    Inside one natural loop, a site ``k = sconst c; sb = sadd(ws, k)``
    re-executes every iteration although ``ws + c`` is loop-invariant.
    Per (loop, ws, c) group: MOVE the group's first site's sconst+sadd
    pair to the loop's unique external entry block (before its
    terminator -- the moved ops keep their selection entries; selection
    is position-independent), append ``sspill sb -> new slot`` there,
    and rewrite every site's uses of its sadd result to a per-block
    ``sreload slot`` (the block-scoped reload discipline).  The other
    sites' pairs are deleted.  Pressure-free by construction: the fill
    is spilled at its definition, the body holds only short-range
    reload results, and the ws pointer's own in-loop uses vanish (its
    live range shrinks) -- the NEW AXIS vs the closed MIR-LICM verdict
    (whose closure axis was register-pressure perturbation).
    """
    from a100c.passes.mir_optimize import (_dominators, _natural_loops,
                                           _terminator_targets)
    byname = {b.name: b for b in fn.blocks}
    preds: Dict[str, Set[str]] = {b.name: set() for b in fn.blocks}
    succs: Dict[str, Set[str]] = {b.name: set() for b in fn.blocks}
    for b in fn.blocks:
        if not b.ops:
            continue
        for t in _terminator_targets(b.ops[-1]):
            succs[b.name].add(t)
            preds[t].add(b.name)

    def _branch_args(op: mir.MOp) -> List[mir.VReg]:
        out: List[mir.VReg] = []
        for key in ("args", "true_args", "false_args"):
            out.extend(op.attrs.get(key, ()))
        return out

    # module-wide use counts (operands + branch args) and the def site
    # of every sconst
    use_count: Dict[int, int] = {}
    sconst_def: Dict[int, mir.MOp] = {}
    for b in fn.blocks:
        for op in b.ops:
            for o in op.operands:
                use_count[o.rid] = use_count.get(o.rid, 0) + 1
            for a in _branch_args(op):
                use_count[a.rid] = use_count.get(a.rid, 0) + 1
            if op.opcode == "sconst" and op.results:
                sconst_def[op.results[0].rid] = op

    # ops the earlier (inner) promotions moved or created -- never
    # re-promotion candidates for an enclosing loop
    touched: Set[int] = set()

    def _defs_in(blocks: Set[str]) -> Set[int]:
        out: Set[int] = set()
        for bn in blocks:
            blk = byname[bn]
            for p in blk.params:
                out.add(p.rid)
            for op in blk.ops:
                for r in op.results:
                    out.add(r.rid)
        return out

    dom = _dominators(fn, preds, succs)
    for head, body in _natural_loops(fn, preds, dom):
        defined_in = _defs_in(body)
        ext = preds[head] - body
        if len(ext) != 1:
            counters["lsp_declined_entry"] = \
                counters.get("lsp_declined_entry", 0) + 1
            continue
        entry_blk = byname[next(iter(ext))]
        # candidate sites in this loop: sadd(ws, k) with k a single-use
        # sconst, ws loop-invariant, and the sadd result's uses confined
        # to the loop body
        groups: Dict[Tuple[int, int], List[mir.MOp]] = {}
        site_ws: Dict[int, mir.VReg] = {}
        # deterministic order: the function's own block order (a set of
        # block NAMES iterates under hash randomization -- the group->
        # slot numbering would differ per process and break the
        # emission-determinism property)
        for blk in fn.blocks:
            if blk.name not in body:
                continue
            for op in blk.ops:
                if op.opcode != "sadd" or len(op.operands) != 2 \
                        or not op.results or op.results[0].rid in touched:
                    continue
                lhs, rhs = op.operands
                k = None
                ws = None
                for a, b_ in ((lhs, rhs), (rhs, lhs)):
                    if a.rid in sconst_def and use_count.get(a.rid, 0) == 1:
                        k, ws = a, b_
                        break
                if k is None or ws.rid in defined_in:
                    continue
                if op.results[0].type != mir.I64 or ws.type != mir.I64:
                    # the slot is one 8-byte cell; narrower sums keep
                    # their in-body form (an observable decline class)
                    counters["lsp_declined_width"] = \
                        counters.get("lsp_declined_width", 0) + 1
                    continue
                # the sadd result's uses must stay inside the body
                escapes = False
                for b2 in fn.blocks:
                    for o in b2.ops:
                        if o is op:
                            continue
                        for x in o.operands:
                            if x.rid == op.results[0].rid \
                                    and b2.name not in body:
                                escapes = True
                    for a2 in _branch_args(b2.ops[-1] if b2.ops
                                           else mir.MOp("ret", [], [])):
                        if a2.rid == op.results[0].rid \
                                and b2.name not in body:
                            escapes = True
                if escapes:
                    counters["lsp_declined_escape"] = \
                        counters.get("lsp_declined_escape", 0) + 1
                    continue
                value = sconst_def[k.rid].attrs.get("value")
                if not isinstance(value, int):
                    continue
                groups.setdefault((ws.rid, value), []).append(op)
                site_ws[id(op)] = ws
        for (ws_rid, value) in sorted(groups):
            sites = groups[(ws_rid, value)]
            slot = len(alloc.slots)
            alloc.slots.append(8)
            first = sites[0]
            first_blk = None
            for blk in fn.blocks:
                if blk.name not in body:
                    continue
                if any(o is first for o in blk.ops):
                    first_blk = blk
                    break
            # the fill: the first site's sconst+sadd move to the entry
            # block, followed by the spill
            k_op = None
            for a in first.operands:
                if a.rid in sconst_def:
                    k_op = sconst_def[a.rid]
            moved_ops: List[mir.MOp] = []
            if k_op is not None:
                moved_ops.append(k_op)
            moved_ops.append(first)
            # delete every site's sconst+sadd from the body
            remove_ids = {id(first), id(k_op)} if k_op is not None \
                else {id(first)}
            for st in sites[1:]:
                remove_ids.add(id(st))
                for a in st.operands:
                    if a.rid in sconst_def:
                        k2 = sconst_def[a.rid]
                        remove_ids.add(id(k2))
            # uses of every site's sadd result -> per-block sreload
            result_rids = {st.results[0].rid for st in sites}
            for blk in fn.blocks:
                if blk.name not in body:
                    continue
                new_ops = [o for o in blk.ops if id(o) not in remove_ids]
                uses_here = any(
                    set(x.rid for x in o.operands) & result_rids
                    or (o is new_ops[-1] and set(
                        a.rid for a in _branch_args(o)) & result_rids)
                    for o in new_ops) if new_ops else False
                if not uses_here:
                    blk.ops = new_ops
                    continue
                fresh = mir.VReg(mir.I64, name=f"lsp{slot}.{blk.name}",
                                 loc=first.loc)
                ins = mir.MOp("sreload", [], [fresh],
                              attrs={"slot": slot}, loc=first.loc)
                first_use = None
                for i, o in enumerate(new_ops):
                    if set(x.rid for x in o.operands) & result_rids \
                            or (o is new_ops[-1] and set(
                                a.rid for a in _branch_args(o)) & result_rids):
                        first_use = i
                        break
                insert_at = first_use if first_use is not None \
                    else max(len(new_ops) - 1, 0)
                blk.ops = new_ops[:insert_at] + [ins] + \
                    new_ops[insert_at:]
                # rewrite the operands and the terminator args
                for o in blk.ops:
                    if o is ins:
                        continue
                    o.operands = tuple(
                        fresh if x.rid in result_rids else x
                        for x in o.operands)
                    if o is blk.ops[-1]:
                        o.attrs = dict(o.attrs)
                        for key in ("args", "true_args", "false_args"):
                            if key in o.attrs:
                                o.attrs[key] = [
                                    fresh if a.rid in result_rids else a
                                    for a in o.attrs[key]]
            # the fill lands before the entry block's terminator
            term = entry_blk.ops[-1] if entry_blk.ops else None
            spill = mir.MOp("sspill", [first.results[0]], [],
                            attrs={"slot": slot}, loc=first.loc)
            if term is None:
                entry_blk.ops = moved_ops + [spill]
            else:
                entry_blk.ops = entry_blk.ops[:-1] + moved_ops + [spill] \
                    + [term]
            touched.update(first.results[0].rid for first in sites)
            if k_op is not None:
                touched.add(k_op.results[0].rid)
            counters["lsp_promoted"] = counters.get("lsp_promoted", 0) \
                + len(sites)
            counters["lsp_slots"] = counters.get("lsp_slots", 0) + 1


def allocate(module: mir.MModule, target: TargetModel,
             arg_coalesce: bool = True,
             loop_base_slot: bool = True) -> Allocation:
    """Allocate every function in the module; returns the Allocation.

    ``arg_coalesce`` (OPT-ARG-COALESCE, default on; A100C_ARG_COALESCE=off
    restores the unhinted candidate order byte for byte) biases the
    greedy coloring's candidate order with the arg<->param coalescing
    preference -- see :func:`_coalesce_hints`.

    ``loop_base_slot`` (OPT-LOOP-SLOT-PROMOTE, default on;
    A100C_LOOP_BASE_SLOT=off restores the in-body base materialization
    byte for byte) runs the loop-invariant record-base slot promotion
    before coloring -- see :func:`_promote_loop_bases`.
    """
    alloc = Allocation()
    counters: Dict[str, int] = {}
    for fn in module.functions:
        if loop_base_slot:
            _promote_loop_bases(fn, alloc, counters)
        _allocate_function(module, fn, target, alloc,
                           arg_coalesce=arg_coalesce, counters=counters)
        _check_group_overlap(fn, alloc)
    vec_indices: Set[int] = set()
    for rid, name in alloc.assignment.items():
        if name.startswith("v"):
            base = int(name[1:])
            span = alloc.shapes.get(rid, ("vec", 1))[1]
            vec_indices.update(range(base, base + span))
    gpr_names = {n for n in alloc.assignment.values() if not n.startswith("v")}
    stats = {
        "gprs_used": len(gpr_names),
        "vector_regs_used": len(vec_indices),
        "vector_bytes_used": len(vec_indices) * target.vlenb,
        "vector_file_bytes": target.vector_file_bytes,
        "spill_slots": len(alloc.slots),
        "spilled_values": len(alloc.spilled),
        "frame_bytes": alloc.frame_bytes(),
        "spill_rounds_bound": 64,
    }
    if arg_coalesce:
        stats["coalesce_fired"] = counters.get("coalesce_fired", 0)
        stats["coalesce_declined_blocked"] = \
            counters.get("coalesce_declined_blocked", 0)
        stats["coalesce_declined_uncolored"] = \
            counters.get("coalesce_declined_uncolored", 0)
    if loop_base_slot:
        stats["loop_slot_promoted"] = counters.get("lsp_promoted", 0)
        stats["loop_slot_groups"] = counters.get("lsp_slots", 0)
        for key in ("lsp_declined_entry", "lsp_declined_escape",
                    "lsp_declined_width"):
            if counters.get(key):
                stats["loop_slot_" + key[4:]] = counters[key]
    alloc.stats = stats
    module.meta["allocation"] = stats
    return alloc
