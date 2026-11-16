"""Emission (BE-EMISSION): the complete program-level RISC-V assembly.

Mechanical and traceable: every emitted construct traces to a selected MIR
op (each instruction line carries the op index and the source location of
the TIR construct that produced it -- IR-OBSERVABILITY through the last
stage).  The artifact is checked against MIR invariants before the external
assembler sees it (the driver verifies the module first), so a rejection
from as/ld is reported with the originating construct.

Program shape (a100rt.h, F046/F043):
  - ``operator_workspace_private/shared`` -- the workspace queries;
  - ``operator_entry(launch)`` -- prologue (ra + the allocated callee-saved
    registers, frame for spill slots), the launch pointer moved from a0,
    one label per MIR block, the epilogue.
Branch arguments become explicit parallel moves before the jump (cycle
breaking through a stack scratch slot); calls move the launch pointer into
a0 and clobber the caller-saved registers (the allocator's avoid-sets
guarantee no live value sits in them).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from a100c.backend.allocate import Allocation, CALLER_SAVED, GPR_NAMES, \
    _live_before
from a100c.backend.repertoire import DEFAULT_REPERTOIRE
from a100c.backend.select import Selected, select
from a100c.ir import mir
from a100c.target import TargetModel

__all__ = ["EmissionError", "EmittedProgram", "emit_assembly"]


class EmissionError(Exception):
    def __init__(self, loc, construct: str, message: str):
        super().__init__(f"emission: {construct}: {message}"
                         + (f" (at {loc})" if loc else ""))
        self.loc = loc
        self.construct = construct
        self.message = message


@dataclass
class EmittedProgram:
    text: str
    frame_bytes: int
    saved_regs: List[str] = field(default_factory=list)
    stats: Dict[str, object] = field(default_factory=dict)


def _fmt(template: str, values: Dict[str, str]) -> str:
    out = template
    for key, value in values.items():
        out = out.replace("{" + key + "}", value)
    return out


# -- peephole optimizations (OPT-PH: instruction-count reduction) -------------

import re as _re

_VSETVLI_RE = _re.compile(
    r'\s*vsetvli\s+(\w+)\s*,\s*(\w+)\s*,\s*e(\d+)\s*,\s*m(\d+)\s*,\s*'
    r'((?:ta|tu)\s*,\s*(?:ma|mu))')
_LI_RE = _re.compile(r'\s*li\s+(\w+)\s*,\s*(\S+)')
_STORE_OPS = {'sd', 'sw', 'sh', 'sb', 'fsw', 'fsd', 'vsw', 'vsb', 'vsh',
              'vse'}
_BRANCH_OPS = {'j', 'jr', 'ret', 'beq', 'bne', 'blt', 'bge', 'bltu', 'bgeu',
               'beqz', 'bnez', 'blez', 'bgez', 'bltz', 'bgtz', 'call',
               'callbarrier', 'tail'}
# instructions that write their FIRST operand (RISC-V convention)
_DST_FIRST = {'add', 'sub', 'mul', 'div', 'rem', 'and', 'or', 'xor', 'sll',
              'srl', 'sra', 'slt', 'sltu', 'addw', 'subw', 'addiw', 'slli',
              'srli', 'srai', 'slti', 'sltiu', 'andi', 'ori', 'xori', 'mulw',
              'divw', 'remw', 'mv', 'neg', 'not', 'sext.w', 'zext.w',
              'vmv.v.v', 'vmv.v.x', 'vmv1r.v', 'vmv2r.v', 'vmv4r.v',
              'vmv8r.v', 'vadd.vv', 'vsub.vv', 'vmul.vv', 'vdiv.vv',
              'vrem.vv', 'vand.vv', 'vor.vv', 'vxor.vv', 'vsll.vv', 'vsrl.vv',
              'vsra.vv', 'vmseq.vv', 'vmsne.vv', 'vmslt.vv', 'vmsle.vv',
              'vmsgt.vv', 'vmsltu.vv', 'vmsleu.vv', 'vmsgtu.vv', 'vmin.vv',
              'vmax.vv', 'vminu.vv', 'vmaxu.vv', 'vsadd.vv', 'vssub.vv',
              'vslideup.vx', 'vslidedown.vx', 'vid.v', 'vredsum.vs',
              'vredmax.vs', 'vredmin.vs', 'vredand.vs', 'vredor.vs',
              'vredxor.vs', 'vfmacc.vv', 'vfnmacc.vv', 'vfadd.vv',
              'vfsub.vv', 'vfmul.vv', 'vfdiv.vv', 'vfsqrt.v', 'vfsgnj.vv',
              'vfsgnjn.vv', 'vfmax.vv', 'vfmin.vv', 'vmerge.vvm',
              'vmerge.vxm', 'vwadd.vv', 'vwsub.vv', 'vwmul.vv', 'vsmul.vv',
              'vwaddu.vv', 'vwsubu.vv', 'vwmulu.vv', 'vsrl.vv',
              # scalar float
              'fadd.s', 'fsub.s', 'fmul.s', 'fdiv.s', 'fsqrt.s',
              'fmadd.s', 'fmsub.s', 'fnmadd.s', 'fnmsub.s',
              'fmin.s', 'fmax.s', 'fsgnj.s', 'fsgnjn.s', 'fmv.s',
              # conversions
              'fcvt.s.w', 'fcvt.w.s', 'fcvt.s.d', 'fcvt.d.s',
              'fcvt.d.w', 'fcvt.w.d', 'fcvt.s.wu', 'fcvt.wu.s',
              'vfcvt.x.f.v', 'vfcvt.f.x.v', 'vfcvt.rtz.x.f.v',
              'vfcvt.f.xu.v', 'vfcvt.rtz.xu.f.v',
              # narrowing/widening
              'vnsrl.wv', 'vnsra.wv', 'vneg.v',
              # IME (smt.*)
              'smt.vmadot', 'smt.vmadotu', 'smt.vmadotus', 'smt.vmadotsu',
              'smt.vfwmadot',
              # pseudo
              'la', 'lla', 'nop', 'auipc',
              }


def _peephole_dst_reg(line: str) -> Optional[str]:
    """The register written by one assembly line.  Conservative: returns a
    register name for every instruction that MIGHT write its first operand
    (loads, arithmetic, moves, vector ops); returns None only for stores,
    branches, labels, and directives -- the forms that provably write no
    register.  An overestimate is safe (it blocks an elimination); an
    underestimate is a miscompile."""
    stripped = line.strip()
    if not stripped or stripped.startswith('#') or stripped.startswith('.'):
        return None
    code = stripped.split('#')[0].strip()
    if not code:
        return None
    parts = code.split(None, 1)
    if len(parts) < 2:
        return None
    op = parts[0]
    if op in _STORE_OPS or op in _BRANCH_OPS:
        return None
    # every other RISC-V instruction writes its first operand (loads:
    # ld/lw/lh/lhu/lb/lbu/lwu/fld/flw; arithmetic: add/sub/...; moves;
    # vector: vadd/...; IME: smt.*).  Extract the register name.
    rest = parts[1].split(',')
    if not rest:
        return None
    reg = rest[0].strip()
    # accept any plausible register name (x0-x31, a0-a7, s0-s11, t0-t6,
    # v0-v31, f0-f31, fa0-fa7, ft0-ft9, fs0-fs11)
    if reg and _re.match(r'^[xastfv]\d+$', reg):
        return reg
    if reg == 'x0':  # never a useful write
        return None
    return reg if reg else None


def _setter_dst_is_dead(lines: List[str], i: int, dst: str) -> bool:
    """Whether ``dst`` (the vsetvli at ``lines[i]``'s vl result) is never
    READ after it inside this straight-line block before something else
    writes it.

    The scan is purely textual over the final emitted stream, so it sees
    every reader -- allocator-inserted remat/reload code included, which
    MIR-liveness-based deadness (the closed x0-dst direction) does not.
    Conservative: any label, branch, or unmodeled instruction concludes
    "not dead"; a store's first operand is a READ, not a write; a later
    vsetvli whose AVL SOURCE is ``dst`` READS it (the avl-reuse form --
    the vl value is load-bearing exactly there).
    """
    n = len(lines)
    k = i + 1
    while k < n:
        t = lines[k].split('#')[0].strip()
        if not t or t.startswith('.') or t.startswith('#') or t.endswith(':'):
            return False          # block boundary: stop conservatively
        parts = t.split()
        op = parts[0]
        if op in _BRANCH_OPS or op in ('vsetivli', 'vsetvl'):
            return False
        if op == 'vsetvli':
            mm = _VSETVLI_RE.match(t)
            if mm:
                # the AVL read is checked FIRST: an rd==rs1 setter
                # (`vsetvli t0, t0`) READS t0 as its avl before writing
                # it -- the value is load-bearing exactly there (the
                # li-removal round's miscompile: `li t0, 32` was
                # dropped ahead of such a setter and the avl ran on
                # garbage)
                if mm.group(2) == dst:
                    return False  # read as the later setter's AVL
                if mm.group(1) == dst:
                    return True   # rewritten before any read: dead
            k += 1
            continue
        ops_txt = t.split(None, 1)[1] if len(t.split(None, 1)) > 1 else ''
        regs = _re.findall(r'\b(?:x\d+|zero|ra|sp|gp|tp|t[0-6]|s[0-9]|s1[01]|a[0-7])\b', ops_txt)
        if op in _STORE_OPS:
            if dst in regs:
                return False      # a store reads all its operands
        else:
            # dst-first convention: the FIRST register is written; any
            # OTHER appearance is a read.  EVERY occurrence is checked:
            # `slt t0, t1, t0` reads t0 as rs2 BEFORE writing it as rd
            # -- matching only the first position concluded "overwritten"
            # and dropped a live loop bound (the dead-li miscompile)
            first = None
            f = _re.match(r'^\s*[\w.]+\s+([\w]+)\s*,', t)
            if f:
                first = f.group(1)
            positions = [j for j, r in enumerate(regs) if r == dst]
            if positions:
                if first == dst and positions == [0]:
                    return True   # the write slot only: overwritten
                return False      # a non-first occurrence reads dst
        k += 1
    return False


_OP_INDEX_RE = _re.compile(r'#\s*\[op(\d+)\]')


def _op_index_in(line: str, dead_ops: Set[int]) -> bool:
    """Whether the emitted line's [opN] annotation names an op in
    ``dead_ops`` (the MIR-dead vl-result set).  Lines without an op
    annotation are never in the set (a decline, never a rewrite)."""
    m = _OP_INDEX_RE.search(line)
    return m is not None and int(m.group(1)) in dead_ops


def _superseded_setter_is_dead(lines: List[str], i: int, dst: str) -> bool:
    """Whether the vsetvli at ``lines[i]`` (dst register ``dst``) is
    superseded before use: the NEXT vsetvli follows with only
    state-transparent instructions between, and ``dst`` is never READ
    after it inside this block before something else writes it.
    """
    n = len(lines)
    j = i + 1
    # 1. the next vsetvli must arrive with only transparent instructions
    while j < n:
        t = lines[j].split('#')[0].strip()
        if not t or t.startswith('.') or t.startswith('#') or t.endswith(':'):
            return False
        parts = t.split()
        op = parts[0]
        if op == 'vsetvli':
            break
        if op in _BRANCH_OPS or op in ('vsetivli', 'vsetvl') \
                or op.startswith('v'):
            return False          # a consumer (or unmodeled setter) wins
        j += 1
    else:
        return False
    # 2. dst must not be read anywhere in the block before a write of it
    return _setter_dst_is_dead(lines, i, dst)


# -- branch-control peephole (OPT-BRANCH-FUSE) -------------------------------

_CONDBR_RE = _re.compile(r'(bne|beq|blt|bge|bltu|bgeu)\s+(\w+)\s*,\s*'
                         r'(\w+)\s*,\s*(\S+)$')
_BNE_RE = _re.compile(r'bne\s+(\w+)\s*,\s*(\w+)\s*,\s*(\S+)$')
_STUB_J_RE = _re.compile(r'j\s+(\S+)$')

#: the CB-format conditional-branch displacement is a 13-bit signed
#: byte offset (±4 KiB); the guard below bounds the distance by 4 bytes
#: per emitted line (comments and labels emit nothing, so counting every
#: line is a conservative upper bound)
_BRANCH_RANGE = 4096


def _branch_code(line: str) -> str:
    """The instruction text of one emitted line (comment stripped)."""
    return line.split('#', 1)[0].strip()


def _peephole_branch(lines: List[str],
                     candidates: Optional[List[dict]] = None
                     ) -> Tuple[List[str], Dict[str, int]]:
    """The branch-control peephole (OPT-BRANCH-FUSE, A100C_BRANCH_FUSE).

    Two provable rewrites over the final emitted stream (they run BEFORE
    :func:`_peephole`, whose tracking resets make the passes commute; all
    rewrites are in place, so recorded line indices stay valid):

    1. COMPARE+BRANCH FUSION (candidate-driven).  The emitter records a
       candidate for every brc whose condition vreg is defined by the
       ``slt/sltu`` IMMEDIATELY before it in the same block and read
       NOWHERE else in the module (an exact MIR def-use count over
       operands and br/brc edge args -- the textual whole-function read
       census is unusable here because the allocator reuses the compare's
       physical register for later values before re-reading it).  The
       rewrite is applied only when the final stream still shows the
       compare directly followed by ``bne rd, zero, L`` (nothing was
       scheduled between them): the compare line becomes a trace comment
       and the branch becomes ``blt/bltu a, b, L``.  Deleting the compare
       removes a dead write (its value's only reader was the branch) and
       the new branch reads exactly the two sources the compare read at
       the adjacent position.

    2. BARE-STUB ELIMINATION.  The brc emitter places each edge's argument
       moves after the branch, so a taken edge whose move sequence is
       empty routes through a stub block holding exactly one ``j T`` --
       one wasted unconditional jump on every dynamic execution of that
       edge (every loop-head iteration).  When the stub is bare, its
       label has no other referent, and the retargeted conditional stays
       inside the CB-format ±4 KiB range (the conservative per-line
       bound), the branch targets T directly and the stub lines become
       trace comments.  Applies to every conditional form, including the
       fused branches of rule 1.

    Returns the rewritten lines and the fired/declined counters.
    """
    counts = {"stubs_removed": 0, "stubs_declined": 0,
              "cmp_fused": 0, "cmp_declined": 0}
    out = list(lines)
    n = len(out)

    # ---- rule 1: compare+branch fusion (candidates first: their
    # recorded indices refer to the unmodified stream) -------------------
    for cand in candidates or ():
        si, bi = cand["slt"], cand["bne"]
        rd, a, b = cand["rd"], cand["a"], cand["b"]
        cmp_mn = 'sltu' if cand["unsigned"] else 'slt'
        ok = (0 <= si < n and si < bi < n
              and _branch_code(out[si]) == f"{cmp_mn} {rd}, {a}, {b}")
        k = si + 1
        while ok and k < bi and not _branch_code(out[k]):
            k += 1
        m = _BNE_RE.match(_branch_code(out[bi])) if ok and k == bi else None
        if not (m and m.group(1) == rd and m.group(2) == 'zero'):
            counts["cmp_declined"] += 1
            continue
        comment = ('  # ' + out[bi].split('#', 1)[1].strip()
                   if '#' in out[bi] else '')
        fused = 'bltu' if cand["unsigned"] else 'blt'
        src = out[bi]
        prefix = src[:len(src) - len(src.lstrip())]
        out[si] = (f"    # [peephole-cmpfuse] {cmp_mn} {rd}, {a}, {b} "
                   f"removed (fused into the branch)")
        out[bi] = f"{prefix}{fused} {a}, {b}, {m.group(3)}{comment}"
        counts["cmp_fused"] += 1

    # ---- rule 2: bare-stub elimination --------------------------------
    label_at: Dict[str, int] = {}
    # single-pass stub-label reference census: every occurrence of a
    # ``.LbrcN_true`` token across the stream, label definitions included
    # (the per-branch rescan was O(branches x lines) -- on the biggest
    # corpus functions ~480 branches over ~40k lines cost tens of seconds
    # of compile time and pushed budget-marginal cases over the bound)
    stub_refs: Dict[str, int] = {}
    for i, line in enumerate(out):
        c = _branch_code(line)
        if c.endswith(':'):
            label_at[c[:-1].strip()] = i
        for tok in _re.findall(r'(?<![\w.])\.Lbrc[^\s:,]+', c):
            stub_refs[tok] = stub_refs.get(tok, 0) + 1
    for i, line in enumerate(out):
        m = _CONDBR_RE.match(_branch_code(line))
        if not m:
            continue
        stub = m.group(4)
        if not stub.startswith('.Lbrc') or not stub.endswith('_true'):
            continue          # only the brc stub form
        j = label_at.get(stub)
        if j is None or j <= i:
            counts["stubs_declined"] += 1
            continue
        # the stub body: instructions up to the next label
        body: List[Tuple[int, str]] = []
        k = j + 1
        while k < n:
            t = _branch_code(out[k])
            if t.endswith(':'):
                break
            if t:
                body.append((k, t))
            k += 1
        if len(body) != 1:
            counts["stubs_declined"] += 1
            continue
        bm = _STUB_J_RE.match(body[0][1])
        if not bm or bm.group(1) == stub:
            counts["stubs_declined"] += 1
            continue
        target = bm.group(1)
        ti = label_at.get(target)
        if ti is None:
            counts["stubs_declined"] += 1
            continue
        # the stub label must have exactly this branch as its referent
        # (branch + label definition = 2 occurrences in the census)
        if stub_refs.get(stub, 0) != 2:
            counts["stubs_declined"] += 1
            continue
        # range guard: conservative byte distance (4 bytes per line)
        if abs(ti - i) * 4 + 8 > _BRANCH_RANGE:
            counts["stubs_declined"] += 1
            continue
        # fire: retarget the branch, comment out the trampoline
        comment = ('  # ' + line.split('#', 1)[1].strip()
                   if '#' in line else '')
        prefix = line[:len(line) - len(line.lstrip())]
        out[i] = (f"{prefix}{m.group(1)} {m.group(2)}, {m.group(3)}, "
                  f"{target}{comment}")
        out[j] = (f"    # [peephole-stub] bare trampoline {stub} -> "
                  f"{target} removed")
        out[body[0][0]] = f"    # [peephole-stub] removed: {body[0][1]}"
        counts["stubs_removed"] += 1

    if counts["stubs_removed"] or counts["cmp_fused"]:
        out.insert(0, f'    # [peephole-branch] removed '
                      f'{counts["stubs_removed"]} bare-stub jumps, fused '
                      f'{counts["cmp_fused"]} compare+branch pairs '
                      f'(declined: {counts["stubs_declined"]} stubs, '
                      f'{counts["cmp_declined"]} compares)')
    return out, counts


def _peephole(lines: List[str], vsl_deaddst: bool = True,
              dead_vl_ops: Optional[Set[int]] = None,
              vsl_counts: Optional[Dict[str, int]] = None) -> List[str]:
    """Safe peephole optimizations on the emitted straight-line code.

    1. REDUNDANT VSETVLI ELIMINATION: when a vsetvli sets the same
       (sew, lmul, policy) as the currently active one, and the AVL
       register has not been written in between, and no label or branch
       separates them, the second vsetvli is a no-op (the vector state
       is already exactly what it requests).  In the matmul/attention
       kernels this alone removes 30-50% of all vsetvli instructions
       (the lowering's conservative _vregion/_restore_region pattern
       emits one before every vector op group even when the region
       did not change).  The dead-dst widening (the vsl-deaddst round):
       the dst-equality requirement relaxes to a textual dead-dst proof
       when the vl result's register is provably unread -- the
       allocator's free choice of a FRESH dead dst per setter must not
       block a removal whose only observable effect is that dead write
       (the superseded-setter removal already removes whole setters on
       the same proof; this arm is strictly more conservative: it also
       requires the config to be redundant).

    2. REDUNDANT LI ELIMINATION: when a ``li reg, imm`` loads the same
       immediate into the same register as a previous li in the same
       straight-line block (no write to reg, no label), the second li
       is a no-op.

    Both optimizations are strictly within basic blocks: any label
    (branch target) or branch instruction resets all tracking, so
    entering a block from a different path can never observe a removed
    instruction's effect.  The removed lines are replaced by a comment
    preserving the op index for traceability.
    """
    out: List[str] = []
    # vsetvli tracking: (avl_reg, sew, lmul, policy) of the last vsetvli
    vstate = None
    vresult = None  # GPR still holding the preceding setter's VL result.
    # li tracking: reg -> immediate value of the last li for that reg
    li_state: Dict[str, str] = {}
    # set of registers written since the last vsetvli / li checkpoint
    written_since_v: set = set()
    written_since_li: Dict[str, set] = {}

    n_vsetvli_removed = 0
    n_li_removed = 0
    n_x0dst_rewritten = 0
    n_vsl_deaddst_fired = 0

    for idx, line in enumerate(lines):
        stripped = line.strip()

        # labels / directives / branches: reset everything
        if (stripped.endswith(':') or stripped.startswith('.')
                or not stripped or stripped.startswith('#')):
            vstate = None
            vresult = None
            li_state = {}
            written_since_v = set()
            written_since_li = {}
            out.append(line)
            continue

        code = stripped.split('#')[0].strip()
        parts = code.split(None, 1)
        op = parts[0] if parts else ''

        if op in _BRANCH_OPS:
            vstate = None
            vresult = None
            li_state = {}
            written_since_v = set()
            written_since_li = {}
            out.append(line)
            continue

        # All vector-configuration setters change implicit state. A
        # register-form vsetvli fact must not survive an immediate or
        # register-vtype setter the textual tracker does not model.
        if op in ('vsetivli', 'vsetvl'):
            vstate = None
            vresult = None
            written_since_v = set()
            dst = _peephole_dst_reg(line)
            if dst:
                li_state.pop(dst, None)
                written_since_li[dst] = {dst}
            out.append(line)
            continue

        # -- vsetvli dedup ----------------------------------------------
        if op == 'vsetvli':
            m = _VSETVLI_RE.match(line)
            if m:
                dst, src, sew, lmul, policy = m.groups()
                policy = policy.replace(" ", "").replace("\t", "")
                if dst not in ('x0', 'zero') \
                        and _superseded_setter_is_dead(lines, idx, dst):
                    # a region setter that another vsetvli supersedes
                    # before any vector op reads the state, with the
                    # dst provably unread until overwritten (textual
                    # scan of the final stream): pure avoided work
                    n_vsetvli_removed += 1
                    comment = line.split('#', 1)
                    if len(comment) > 1:
                        out.append(f'    # [peephole-superseded-vsetvli] '
                                   f'{comment[1].strip()}')
                    continue
                # the x0-dst form (REGISTER-avl setters only): a vl
                # result that is provably unread (the textual dst-reader
                # scan of the final stream) is DISCARDED -- the setter
                # then writes no register, so its AVL source survives it
                # and both dedup rules below can fire across it (the
                # `li avl, 32; vsetvli rd==rs1` self-destroying form
                # paid one li per setter: 463k avl li's/call on
                # attention).  The avl-reuse reader (a later setter
                # whose AVL IS this dst) is a READ the scan sees, so the
                # value stays materialized exactly where it is
                # load-bearing.  x0-AVL setters are EXCLUDED: their dst
                # materializes VLMAX (state-derived, entangled with the
                # dead-li walk-back's world) and they carry no avl li to
                # save -- the measured bisect isolated real miscompiles
                # in exactly that class and zero benefit.
                if dst not in ('x0', 'zero') and src != 'x0' \
                        and _setter_dst_is_dead(lines, idx, dst):
                    line = line.replace(f"vsetvli {dst},",
                                        "vsetvli x0,", 1)
                    dst = 'x0'
                    n_x0dst_rewritten += 1
                if (vstate is not None
                        and vstate[1] == sew and vstate[2] == lmul
                        and vstate[3] == policy
                        and (dst in ('x0', 'zero') or dst == vresult
                             or (vsl_deaddst
                                 and _op_index_in(line, dead_vl_ops)))
                        and vstate[0] not in written_since_v
                        and src not in written_since_v
                        and src == vstate[0]):
                    # redundant: same config, same AVL source, nothing
                    # wrote the AVL register since the last vsetvli.
                    # The dst condition: x0/zero dsts and dst-equality
                    # as before; PLUS (the vsl-deaddst widening) a vl
                    # result that is MIR-dead module-wide (the exact
                    # def-use count over operands and edge args -- the
                    # branch-fuse proof): a fresh dead dst the
                    # allocator chose for this setter must not block a
                    # removal whose only observable effect is that dead
                    # write.  The textual scan is the WRONG proof here
                    # (it stops at the loop back edge, and the
                    # allocator's physical-register recycling makes
                    # its reads belong to other values).
                    n_vsetvli_removed += 1
                    if dst not in ('x0', 'zero') and dst != vresult:
                        n_vsl_deaddst_fired += 1
                    # preserve the traceability comment
                    comment = line.split('#', 1)
                    if len(comment) > 1:
                        out.append(f'    # [peephole-vsetvli] '
                                   f'{comment[1].strip()}')
                    continue
                vstate = (src, sew, lmul, policy)
                vresult = dst if dst not in ('x0', 'zero') else None
                written_since_v = set()
                if dst not in ('x0', 'zero'):
                    written_since_v.add(dst)
                if src == 'x0':
                    # the x0-form reads no AVL register and overwrites
                    # dst with vl: a `li dst, imm` immediately above is
                    # dead (its value is never read; the vsetvli's own
                    # dst write supersedes it).  Walk back over comment
                    # lines only -- any real instruction between the li
                    # and this vsetvli keeps the li.
                    j = len(out) - 1
                    while j >= 0 and out[j].strip().startswith('#'):
                        j -= 1
                    if j >= 0:
                        lm_ = _LI_RE.match(out[j])
                        if lm_ and lm_.group(1) == dst:
                            comment = out[j].split('#', 1)
                            if len(comment) > 1:
                                out[j] = (f'    # [peephole-dead-li] '
                                          f'{comment[1].strip()}')
                            else:
                                out.pop(j)
                            n_li_removed += 1
                # the vsetvli writes vl (= min(avl, VLMAX)) into dst --
                # NOT the avl.  When the avl exceeds VLMAX (an e64,m1
                # region at avl 32 on VLEN 1024 writes 16) the register
                # no longer holds any li'd value, so the li-dedup state
                # for dst is stale: drop it (softmax_kernel_inner's
                # staged N-splat lost its upper lanes when a removed
                # `li avl, 32` let the store run at vl 16).  Modeling
                # vl exactly would need the target's VLEN here; the
                # conservative unknown costs a few un-deduped li.  The
                # x0-dst rewrite writes NO register: the AVL source's
                # li-dedup state stays valid across the setter.
                if dst not in ('x0', 'zero'):
                    if dst in li_state:
                        del li_state[dst]
                    if dst in written_since_li:
                        written_since_li[dst].add(dst)
                    else:
                        written_since_li[dst] = {dst}
                out.append(line)
                continue
            out.append(line)
            continue

        # -- li dedup ---------------------------------------------------
        if op == 'li':
            m = _LI_RE.match(line)
            if m:
                reg, val = m.groups()
                prev_writes = written_since_li.get(reg, set())
                if (reg in li_state and li_state[reg] == val
                        and reg not in prev_writes):
                    n_li_removed += 1
                    comment = line.split('#', 1)
                    if len(comment) > 1:
                        out.append(f'    # [peephole-li] '
                                   f'{comment[1].strip()}')
                    continue
                # a DEAD li: the register is never read before written
                # (the same textual dst-reader proof the setter rules
                # use) -- the zero-splat rewrite orphans exactly these
                # (`vmv.v.x vd, zero` reads no register), and any other
                # producer-side rewrite benefits equally
                if _setter_dst_is_dead(lines, idx, reg):
                    n_li_removed += 1
                    comment = line.split('#', 1)
                    if len(comment) > 1:
                        out.append(f'    # [peephole-dead-li2] '
                                   f'{comment[1].strip()}')
                    continue
                li_state[reg] = val
                written_since_li[reg] = set()
                if vresult == reg:
                    vresult = None
                out.append(line)
                continue
            out.append(line)
            continue

        # -- general instruction: track register writes ------------------
        dst = _peephole_dst_reg(line)
        if dst:
            if vresult == dst:
                vresult = None
            written_since_v.add(dst)
            # also invalidate any li_state for this register
            if dst in written_since_li:
                written_since_li[dst].add(dst)
            else:
                written_since_li[dst] = {dst}
            # if a register is written, any li tracking for it is stale
            if dst in li_state:
                del li_state[dst]

        out.append(line)

    if n_vsetvli_removed or n_li_removed or n_x0dst_rewritten:
        out.insert(0, f'    # [peephole] removed {n_vsetvli_removed} '
                      f'redundant vsetvli ({n_vsl_deaddst_fired} by the '
                      f'dead-dst widening), {n_li_removed} redundant li, '
                      f'{n_x0dst_rewritten} dead-vl setters to x0-dst')
    if vsl_counts is not None:
        vsl_counts["fired"] = n_vsl_deaddst_fired
        vsl_counts["dead_vl_setters"] = len(dead_vl_ops or ())
    return out


class _Emitter:
    def __init__(self, module: mir.MModule, selection: Dict[int, Selected],
                 allocation: Allocation, target: TargetModel,
                 workspace: Tuple[int, int], header: List[str],
                 branch_fuse: bool = True, edge_reload_defer: bool = True,
                 imm_fold: bool = True, vsl_deaddst: bool = True):
        self.module = module
        self.selection = selection
        self.alloc = allocation
        self.target = target
        self.workspace = workspace
        self.header = header
        #: the branch-control peephole's switch (A100C_BRANCH_FUSE=off
        #: restores the bare-stub and separate-compare emission)
        self.branch_fuse = branch_fuse
        #: the edge-reload deferral's switch (A100C_EDGE_RELOAD=off
        #: restores the before-the-branch reload placement)
        self.edge_reload_defer = edge_reload_defer
        #: the immediate fold's switch (A100C_IMM_FOLD=off restores the
        #: materialize-then-add pair)
        self.imm_fold = imm_fold
        #: the dead-dst exact-dedup widening's switch (A100C_VSL_DEADDST=off
        #: restores the dst-equality-only dedup)
        self.vsl_deaddst = vsl_deaddst
        #: OPT-VSL-DEADDST: the vsetvli ops whose vl result is read
        #: NOWHERE in the module (an exact def-use count over operands
        #: and br/brc edge args -- the branch-fuse proof; a textual
        #: block-local scan stops at the loop back edge and cannot prove
        #: death for the loop-body setters, and the allocator's
        #: recycling of the physical register makes a textual read
        #: census the wrong proof for a value whose exact def-use is at
        #: hand).  Keyed by op index (the [opN] annotation carries it
        #: onto the emitted line).
        self._dead_vl_ops: Set[int] = set()
        if vsl_deaddst:
            _uc: Dict[int, int] = {}
            for fn in module.functions:
                for b in fn.blocks:
                    for mop in b.ops:
                        for v in mop.operands:
                            _uc[v.rid] = _uc.get(v.rid, 0) + 1
                        for key in ("args", "true_args", "false_args"):
                            for v in mop.attrs.get(key, ()):
                                _uc[v.rid] = _uc.get(v.rid, 0) + 1
            for fn in module.functions:
                for b in fn.blocks:
                    for mop in b.ops:
                        if mop.opcode == "vsetvli" and mop.results \
                                and _uc.get(mop.results[0].rid, 0) == 0:
                            self._dead_vl_ops.add(mop.index)
        self.repertoire = DEFAULT_REPERTOIRE
        self.lines: List[str] = []
        self.label_of = {b.name: f".L{b.name}" for fn in module.functions
                         for b in fn.blocks}
        # frame layout
        self.slot_offsets, self.scratch_offset = self._layout()
        self.saved_regs = self._saved()
        #: the region state at the current emission position:
        #: (sew, lmul, avl) -- updated at every vsetvli whose avl operand
        #: is a materialized constant (the lowering's own discipline), so
        #: the allocator's spill/reload vtype switches can restore it
        #: (T014: a spill's vsetvli x0,x0 left the block's region at the
        #: spilled value's vtype -- the following ops ran at the WRONG
        #: SEW/LMUL, a pressure-dependent silent corruption)
        self._cur_region = None
        self._const_of = {}
        for fn in module.functions:
            for b in fn.blocks:
                for mop in b.ops:
                    if mop.opcode == "sconst":
                        for r in mop.results:
                            self._const_of[r.rid] = int(
                                mop.attrs["value"])
        #: OPT-BRANCH-FUSE: the brcs whose condition vreg is defined by
        #: the slt/sltu immediately before them in the same block and is
        #: read NOWHERE else in the module (an exact def-use count over
        #: operands and br/brc edge args -- the allocator may reuse the
        #: compare's physical register afterwards, so a textual read
        #: census cannot prove this).  The fusion is applied at render
        #: time only when the emitted stream still shows the pair intact.
        self._branch_fuse_candidates: List[dict] = []
        self._fuse_brc: Dict[int, tuple] = {}
        if branch_fuse:
            use_counts: Dict[int, int] = {}

            def _bump(v) -> None:
                use_counts[v.rid] = use_counts.get(v.rid, 0) + 1

            for fn in module.functions:
                for b in fn.blocks:
                    for mop in b.ops:
                        for v in mop.operands:
                            _bump(v)
                        for key in ("args", "true_args", "false_args"):
                            for v in mop.attrs.get(key, ()):
                                _bump(v)
            for fn in module.functions:
                for b in fn.blocks:
                    ops = b.ops
                    for i in range(1, len(ops)):
                        mop = ops[i]
                        if mop.opcode != "brc" or not mop.operands:
                            continue
                        # walk back over the sreloads the OPT-EDGE-RELOAD
                        # deferral will move into the edges (same
                        # conditions; gated on the switch so a non-deferred
                        # reload keeps the pair unfused, consistently with
                        # the emission-time look-back)
                        j = i - 1
                        if self.edge_reload_defer:
                            cond_rids = {o.rid for o in mop.operands}
                            arg_rids = set()
                            for key in ("true_args", "false_args"):
                                arg_rids.update(a.rid for a in
                                                mop.attrs.get(key, ()))
                            while j >= 0 and ops[j].opcode == "sreload" \
                                    and ops[j].results \
                                    and ops[j].results[0].rid not in cond_rids \
                                    and ops[j].results[0].rid in arg_rids:
                                j -= 1
                        if j < 0:
                            continue
                        prev = ops[j]
                        if (prev.opcode not in ("slt", "sltu")
                                or not prev.results
                                or len(prev.operands) < 2):
                            continue
                        cond = mop.operands[0]
                        if prev.results[0].rid != cond.rid:
                            continue
                        if use_counts.get(cond.rid, 0) != 1:
                            continue
                        self._fuse_brc[id(mop)] = (
                            prev.operands[0], prev.operands[1],
                            prev.opcode == "sltu")

        #: OPT-IMM-FOLD: the sadd/ssub whose LAST operand is a
        #: single-use sconst positioned immediately before it in the
        #: block's op order (the lowering's own materialize-then-add
        #: pattern and the allocator's per-use remat products alike).
        #: The constant folds into the consumer's I-format immediate
        #: (addi/addiw), eliminating the li -- the sconst's write
        #: disappears together with its only read.  The single-use
        #: proof is the module-wide def-use count (the branch-fuse
        #: proof: a textual census cannot see cross-block readers and
        #: the allocator recycles physical registers); the emitted-pair
        #: verification at the consumer makes the rewrite decline
        #: loudly if anything separated the pair.
        self._imm_fold_consumer: Dict[int, tuple] = {}
        self.imm_fold_stats: Dict[str, int] = {}
        if imm_fold:
            use_counts = {}
            for fn in module.functions:
                for b in fn.blocks:
                    for mop in b.ops:
                        for v in mop.operands:
                            use_counts[v.rid] = use_counts.get(v.rid, 0) + 1
                        for key in ("args", "true_args", "false_args"):
                            for v in mop.attrs.get(key, ()):
                                use_counts[v.rid] = use_counts.get(v.rid, 0) + 1
            for fn in module.functions:
                for b in fn.blocks:
                    ops = b.ops
                    for i in range(len(ops) - 1):
                        prev, mop = ops[i], ops[i + 1]
                        if prev.opcode != "sconst" or not prev.results:
                            continue
                        if mop.opcode not in ("sadd", "ssub") \
                                or len(mop.operands) < 2:
                            # a compare consumer declines: its fused
                            # branch form needs the register
                            if prev.opcode == "sconst" and mop.opcode in (
                                    "slt", "sltu"):
                                self.imm_fold_stats["declined_consumer"] = \
                                    self.imm_fold_stats.get(
                                        "declined_consumer", 0) + 1
                            continue
                        if mop.operands[-1].rid != prev.results[0].rid:
                            continue
                        value = prev.attrs.get("value")
                        if not isinstance(value, int):
                            continue
                        if use_counts.get(prev.results[0].rid, 0) != 1:
                            self.imm_fold_stats["declined_multi_use"] = \
                                self.imm_fold_stats.get(
                                    "declined_multi_use", 0) + 1
                            continue
                        # the I-format immediate window: -2048..2047 for
                        # the add class, -2047..2047 for the sub class
                        # (so -K also encodes)
                        lo, hi = ((-2047, 2047) if mop.opcode == "ssub"
                                  else (-2048, 2047))
                        if not lo <= value <= hi:
                            self.imm_fold_stats["declined_range"] = \
                                self.imm_fold_stats.get(
                                    "declined_range", 0) + 1
                            continue
                        self._imm_fold_consumer[id(mop)] = (
                            value, mop.opcode == "ssub")

    # -- frame ------------------------------------------------------------
    def _layout(self) -> Tuple[Dict[int, int], Optional[int]]:
        """The frame layout (offsets from the adjusted sp).

        T029: the small, always-accessed items (saved registers, the
        move scratch, the 8-byte scalar slots, the spill/reload address
        scratch, the libm slots) sit at LOW offsets; only the vector
        spill slots -- up to 1024 B per m8 group -- may push past the
        12-bit immediate boundary of the sp-relative forms, and every
        access that can reach them goes through the offset-safe
        address materialization (:meth:`_sp_addr`), so a frame of any
        size the allocator builds still assembles.
        """
        # [ra + saved registers] at the bottom
        self._saved_base = 0
        offset = 8 * (1 + len(self._saved()))
        # [the parallel-move GPR scratch slot]
        scratch = None
        if self._needs_scratch():
            scratch = offset
            offset += 8
        # T014: the spill/reload address scratch -- a dedicated 8-byte
        # slot so a fully-allocated GPR file can still spill (any
        # caller-saved register saves there, serves as the address, and
        # restores)
        self._spill_addr_slot = offset
        offset += 8
        # T013: the libm element loops' buffer and pointer/counter slots.
        # The buffer holds one vector of the widest vmath element (the
        # operand spills there, the scalar loop rewrites it in place --
        # every libm function in the set is pure in its single argument --
        # and the result reloads from it).
        self._math_slots: Dict[str, int] = {}
        buf = self._math_buffer_bytes()
        if buf:
            self._math_slots["buf"] = offset
            offset += buf
            self._math_slots["ptr"] = offset
            offset += 8
            self._math_slots["cnt"] = offset
            offset += 8
        # [the 8-byte scalar spill slots]
        offsets: Dict[int, int] = {}
        for slot, size in enumerate(self.alloc.slots):
            if size == 8:
                offsets[slot] = offset
                offset += 8
        # [the vector spill slots] -- 128..1024 B each, may cross the
        # 12-bit immediate boundary
        for slot, size in enumerate(self.alloc.slots):
            if size != 8:
                offsets[slot] = offset
                offset += size
        self._frame_end = offset
        return offsets, scratch

    def _sp_addr(self, off: int, scratch: str, op: mir.MOp) -> None:
        """Materialize ``sp + off`` in ``scratch``, 12-bit safe: the plain
        addi while the offset fits its immediate, else li + add (T029:
        vector spill slots of m4/m8 groups push frames past 2047)."""
        if -2048 <= off <= 2047:
            self.emit(f"addi {scratch}, sp, {off}", op)
        else:
            self.emit(f"li {scratch}, {off}", op)
            self.emit(f"add {scratch}, {scratch}, sp", op)

    def _math_buffer_bytes(self) -> int:
        """The widest vmath operand in bytes (vl * esz), 16-byte aligned."""
        worst = 0
        for fn in self.module.functions:
            for b in fn.blocks:
                for op in b.ops:
                    if op.opcode == "vmath":
                        worst = max(worst, op.attrs["vl"]
                                    * op.attrs["sew"] // 8)
        return (worst + 15) & ~15

    def _needs_scratch(self) -> bool:
        for fn in self.module.functions:
            for b in fn.blocks:
                if b.branch_args():
                    return True
        return False

    def _saved(self) -> List[str]:
        used = {name for name in self.alloc.assignment.values()
                if not name.startswith("v")}
        return sorted((n for n in used if n not in CALLER_SAVED),
                      key=GPR_NAMES.index)

    def frame_bytes(self) -> int:
        return (self._frame_end + 15) & ~15

    # -- phys helpers -------------------------------------------------------
    def phys(self, reg: mir.VReg) -> str:
        return self.alloc.phys(reg)

    def comment(self, op: mir.MOp) -> str:
        if op.loc is None:
            return f"  # [op{op.index}]"
        return f"  # [op{op.index}] {op.loc}"

    def emit(self, text: str, op: Optional[mir.MOp] = None, note: str = "") -> None:
        suffix = ""
        if op is not None:
            suffix = self.comment(op)
        elif note:
            suffix = f"  # {note}"
        self.lines.append(text + suffix)

    # -- parallel moves -------------------------------------------------------
    def parallel_move(self, pairs: List[Tuple[mir.VReg, mir.VReg]], op: mir.MOp) -> None:
        """Move arg values into the target params' registers.

        Cycles are broken through the stack scratch slot (GPRs only; a
        vector/mask cycle is a located refusal -- the slice's branch args
        are scalars by construction).
        """
        pending: List[List] = [[self.phys(dst), self.phys(src), dst]
                               for dst, src in pairs
                               if self.phys(dst) != self.phys(src)]
        guard = 0
        while pending:
            guard += 1
            if guard > 256:
                raise EmissionError(op.loc, "branch",
                                    "parallel move did not terminate")
            moved = False
            for i, (dst, src, dstv) in enumerate(pending):
                others = {p[1] for j, p in enumerate(pending) if j != i}
                if dst not in others:
                    if src == "@scratch":
                        self.emit(f"ld {dst}, {self.scratch_offset}(sp)", op)
                    else:
                        self._emit_move(dst, src, dstv, op)
                    pending.pop(i)
                    moved = True
                    break
            if moved:
                continue
            dst, src, dstv = pending[0]
            if dstv.is_scalar():
                if self.scratch_offset is None:
                    raise EmissionError(
                        op.loc, "branch",
                        "a cyclic parallel move needs the GPR scratch slot; "
                        f"the value at {dst} cannot be cycled (located "
                        "refusal)")
                self.emit(f"sd {dst}, {self.scratch_offset}(sp)", op)
                self._emit_move(dst, src, dstv, op)
                for p in pending[1:]:
                    if p[1] == dst:
                        p[1] = "@scratch"
                pending.pop(0)
                continue
            # a vector cycle: save the destination group through a
            # register the allocation does not own, perform the move,
            # and let later readers of the saved value take it from the
            # temp (the GPR scratch-slot algorithm, vector form)
            temp = self._free_vector_reg(dstv)
            if temp is None:
                raise EmissionError(
                    op.loc, "branch",
                    "a cyclic vector move needs a free scratch register; "
                    f"the value at {dst} cannot be cycled (located "
                    "refusal)")
            self._emit_move(temp, dst, dstv, op)
            self._emit_move(dst, src, dstv, op)
            for p in pending[1:]:
                if p[1] == dst:
                    p[1] = temp
            pending.pop(0)

    def _free_vector_reg(self, dstv: mir.VReg) -> Optional[str]:
        """A vector register no allocated value owns (cycle scratch)."""
        used = set(self.alloc.assignment.values())
        span = dstv.type.lmul if dstv.is_vector() else 1
        for i in range(1, 32 - span + 1):
            group = [f"v{i + k}" for k in range(span)]
            if not any(r in used for r in group) and "v0" not in group:
                return f"v{i}"
        return None

    def _free_gpr(self) -> Optional[str]:
        """A CALLER-SAVED GPR no allocated value owns and no ABI role
        reserves.

        Only caller-saved registers qualify (t0-t6, a1-a7): a callee-saved
        register the allocation does not own still belongs to the RUNTIME
        caller (pool.c's worker loop holds live values across
        operator_entry), and using it without saving corrupts that state
        -- the probe-found hang of the first vmath emission.  a0 carries
        call arguments, so it never serves as a scratch either."""
        regs = self._free_gprs(1)
        return regs[0] if regs else None

    def _free_gprs(self, count: int,
                   live_after: Optional[set] = None) -> Optional[List[str]]:
        """``count`` distinct caller-saved GPRs no allocated value owns
        (the same rule as :meth:`_free_gpr`; None when fewer exist).

        ``live_after`` narrows the exclusion to the values live at the
        borrowing position (T030: the libm loop's scratch pair): the
        allocator's avoid-sets already keep every value live across a
        vmath op out of the caller-saved file, so a caller-saved GPR
        assigned to a value that is DEAD at the op (or not yet defined)
        is borrowable -- the global "no value anywhere owns it" check
        starved the pair on heavily-allocated kernels (fused_conv3d's
        post-GEMM erf) even though every live-across value sat safely in
        callee-saved registers."""
        if live_after is None:
            used = set(self.alloc.assignment.values())
        else:
            used = {self.alloc.assignment[rid] for rid in live_after
                    if rid in self.alloc.assignment}
        order = [f"t{i}" for i in range(7)] + [f"a{i}" for i in range(1, 8)]
        free = [name for name in order if name not in used]
        return free[:count] if len(free) >= count else None

    def _live_after_at(self, op: mir.MOp) -> set:
        """The rid set live immediately after ``op`` (the allocator's own
        liveness, keyed by op index; computed once per function)."""
        cache = getattr(self, "_live_after_by_index", None)
        if cache is None:
            cache = {}
            for fn in self.module.functions:
                befores = _live_before(fn)
                for b in fn.blocks:
                    n = len(b.ops)
                    for i, mop in enumerate(b.ops):
                        cache[mop.index] = befores[b.name][i + 1] \
                            if i + 1 <= n else befores[b.name][-1]
            self._live_after_by_index = cache
        return cache.get(op.index, set())

    def _emit_move(self, dst: str, src: str, dstv: mir.VReg, op: mir.MOp) -> None:
        if dstv.is_scalar():
            self.emit(f"mv {dst}, {src}", op)
        elif dstv.is_mask():
            self.emit(f"vmv1r.v {dst}, {src}", op)
        elif dstv.type.lmul == 1:
            # T034: the whole-register move, never the vtype-governed
            # vmv.v.v -- a param move must copy the value's FULL m1
            # register, and vmv.v.v copies only avl elements at the
            # ACTIVE region (a mixed-SEW pass's e16 ambient copied 64 of
            # an i32 vector's 128 bytes: the fp16 atomic loop's offset
            # and mask params arrived half-swapped, and lanes 16+ fired
            # at out-of-range addresses)
            self.emit(f"vmv1r.v {dst}, {src}", op)
        elif dstv.type.lmul in (2, 4, 8):
            # whole-register-group moves (T029: the allocator's m4/m8
            # groups -- the fp32 dot's 128-lane chunk class)
            self.emit(f"vmv{dstv.type.lmul}r.v {dst}, {src}", op)
        else:  # pragma: no cover - the verifier restricts LMUL to 1..8
            raise EmissionError(op.loc, "branch",
                                f"vector move at LMUL {dstv.type.lmul} "
                                "not emitted")

    # -- per-op emission --------------------------------------------------------
    def op_text(self, op: mir.MOp) -> List[str]:
        selected = self.selection.get(op.index)
        if selected is None:
            raise EmissionError(op.loc, op.opcode,
                                "op was never selected (selection must run "
                                "before emission)")
        entry = selected.entry
        ops = op.operands
        res = op.results
        values: Dict[str, str] = {}
        if res:
            values["rd"] = self.phys(res[0])
            values["vd"] = self.phys(res[0])
        if ops:
            values["rs1"] = self.phys(ops[0])
            values["vs2"] = self.phys(ops[0])
        if len(ops) > 1:
            values["rs2"] = self.phys(ops[1])
            values["vs1"] = self.phys(ops[1])
        if len(ops) > 2:
            values["vs3"] = self.phys(ops[2])
        if op.opcode == "sconst":
            values["imm"] = str(op.attrs["value"])
        elif op.opcode in ("sload", "sstore"):
            values["imm"] = str(op.attrs["offset"])
        elif op.opcode == "s2v":
            # a zero-BIT constant source (int 0, or +0.0 at any float
            # width -- the sconst's value attr carries the raw bit
            # pattern, so -0.0's 0x8000.. bits never match) splats from
            # the architectural zero register: identical lanes, no li
            if ops and self._const_of.get(ops[0].rid) == 0:
                values["rs1"] = "zero"
        elif op.opcode == "vsetvli":
            values["sew"] = str(op.attrs["sew"])
            values["lmul"] = str(op.attrs["lmul"])
            values["policy"] = op.attrs["policy"]
            avl = self._const_of.get(op.operands[0].rid) \
                if op.operands else None
            self._cur_region = (op.attrs["sew"], op.attrs["lmul"], avl)
            if avl is not None:
                # an AVL at or above the region's VLMAX requests exactly
                # vl=VLMAX -- the value the x0 form sets -- and the x0
                # form reads no AVL register (the feeding li becomes
                # dead and the peephole's dead-li rule removes it)
                vlmax = (self.target.vlen_bits // op.attrs["sew"]) \
                    * op.attrs["lmul"]
                if int(avl) >= vlmax:
                    values["rs1"] = "x0"
        elif op.opcode in ("sspill", "sreload", "vspill", "vreload"):
            values["slot"] = str(self.slot_offsets[op.attrs["slot"]])
        text = _fmt(entry.form, values)
        if entry.swap_operands:
            # pred gt/ge implemented by swapping the compare operands
            text = _fmt(entry.form, {**values, "vs2": values.get("vs1", ""),
                                     "vs1": values.get("vs2", ""),
                                     "rs2": values.get("rs1", ""),
                                     "rs1": values.get("rs2", "")})
        return [text]

    # -- OPT-SCHED: instruction scheduling within basic blocks -------------

    _SCHED_FIXED = {'vsetvli', 'br', 'brc', 'callbarrier', 'ret',
                    'sfence', 'sspill', 'sreload', 'vspill', 'vreload'}
    _SCHED_LOADS = {'sload', 'vloadix', 'vuload8', 'vuload16',
                    'vloads8', 'vloads16', 'vunit_load'}

    def _schedule_block(self, ops):
        return ops  # TEMP-DISABLED (load hoisting has memory-dependency edge cases)
        """Load-hoisting scheduler: within each fixed-op-delimited segment,
        move load instructions as early as their RAW dependencies allow.

        The block is split into segments by fixed ops (vsetvli, branches,
        spills, barriers -- position-sensitive constructs).  Within each
        segment, a greedy pass hoists loads to just after their last
        dependency, hiding memory latency on the real hardware's in-order
        cores.  All RAW dependencies are preserved; WAR/WAW are handled
        by only moving loads (which write their result, but the result
        is only read by later ops -- WAR on the load's own result cannot
        happen because the load defines a fresh value).
        """
        n = len(ops)
        if n < 4:
            return ops

        # split into segments by fixed ops
        segments = []  # list of (fixed_op_or_None, [movable_ops])
        current_fixed = None
        current_movable = []
        for op in ops:
            if op.opcode in self._SCHED_FIXED:
                segments.append((current_fixed, current_movable))
                current_fixed = op
                current_movable = []
            else:
                current_movable.append(op)
        segments.append((current_fixed, current_movable))

        # process each segment: hoist loads
        result = []
        for fixed_op, segment in segments:
            if fixed_op is not None:
                result.append(fixed_op)
            if not segment:
                continue
            # build the defined-register set at each position
            # (for dependency checking during hoisting)
            hoisted = self._hoist_loads_in_segment(segment)
            result.extend(hoisted)
        return result

    def _hoist_loads_in_segment(self, segment):
        """For each load, find the earliest position where all its operand
        dependencies (RAW) are satisfied AND no instruction between the
        new and old positions reads (WAR) or writes (WAW) the load's
        destination register.
        """
        ops = list(segment)
        n = len(ops)
        if n < 2:
            return ops

        for i in range(n - 1, -1, -1):
            if ops[i].opcode not in self._SCHED_LOADS:
                continue
            load = ops[i]
            load_uses = set()
            for r in load.operands:
                load_uses.add(r.rid)
            load_defs = set()
            for r in load.results:
                load_defs.add(r.rid)

            # RAW: earliest = after the last definer of any operand
            earliest = 0
            for j in range(i - 1, -1, -1):
                j_defs = set()
                for r in ops[j].results:
                    j_defs.add(r.rid)
                if load_uses & j_defs:
                    earliest = j + 1
                    break

            # WAR/WAW: no instruction in [earliest, i) may read or
            # write the load's destination register
            for j in range(earliest, i):
                j_uses = set()
                for r in ops[j].operands:
                    j_uses.add(r.rid)
                j_defs = set()
                for r in ops[j].results:
                    j_defs.add(r.rid)
                if load_defs & (j_uses | j_defs):
                    earliest = j + 1
                    break
            # MEMORY: a load cannot be hoisted past a store (aliasing:
            # the load might read what the store writes; without alias
            # analysis the only safe rule is never cross a store)
            _STORE_OPS_SCHED = {'sstore', 'vstoreix', 'vustore8',
                                'vustore16', 'vunit_store'}
            for j in range(earliest, i):
                if ops[j].opcode in _STORE_OPS_SCHED:
                    earliest = j + 1
                    break


            if earliest < i:
                ops.insert(earliest, ops.pop(i))
        return ops

    def emit_op(self, op: mir.MOp) -> None:
        code = op.opcode
        # OPT-VLI: skip a redundant vsetvli.  The vectorize lowering
        # creates a FRESH sconst virtual register for every vsetvli's
        # AVL (k57, k58, ... all hold 32), so comparing virtual
        # register IDs never matches.  Instead compare the AVL's
        # CONSTANT VALUE: when the previous vsetvli in this block set
        # the same (sew, lmul) with the same constant AVL, the vector
        # state is already exactly what this one requests (constants
        # are immutable; no clobber tracking is needed).  For a
        # non-constant AVL (a computed vl), fall back to comparing the
        # virtual register ID with clobber tracking.  Block boundaries
        # reset all tracking (a branch target arrives with any state).
        if code == "vsetvli":
            avl_rid = op.operands[0].rid if op.operands else None
            avl_val = self._const_map.get(avl_rid) \
                if avl_rid is not None else None
            cfg = (op.attrs.get("sew"), op.attrs.get("lmul"),
                   op.attrs.get("policy"))
            dead_result = not any(r.rid in self._live_after_at(op)
                                  for r in op.results)
            if (getattr(self, "_vli_cfg", None) == cfg
                    and avl_val is not None
                    and getattr(self, "_vli_avl_val", None) == avl_val
                    and dead_result):
                return  # redundant: same config, same constant AVL
            if (avl_val is None
                    and getattr(self, "_vli_cfg", None) == cfg
                    and getattr(self, "_vli_avl", None) == avl_rid
                    and not getattr(self, "_vli_clobber", True)
                    and dead_result):
                return  # redundant: same computed AVL, not redefined
            self._vli_cfg = cfg
            self._vli_avl_val = avl_val
            self._vli_avl = avl_rid
            self._vli_clobber = False
        else:
            if (getattr(self, "_vli_avl", None) is not None
                    and getattr(self, "_vli_avl_val", None) is None
                    and not getattr(self, "_vli_clobber", True)):
                for res in op.results:
                    if res.rid == self._vli_avl:
                        self._vli_clobber = True
                        break
        if code == "sstore":
            # operands: base, value -> rs1 = base, rs2 = value
            selected = self.selection[op.index]
            values = {"rs1": self.phys(op.operands[0]),
                      "rs2": self.phys(op.operands[1]),
                      "imm": str(op.attrs["offset"])}
            self.emit(_fmt(selected.entry.form, values), op)
            return
        if code == "vstoreix":
            selected = self.selection[op.index]
            values = {"rs1": self.phys(op.operands[0]),
                      "vs2": self.phys(op.operands[1]),
                      "vs3": self.phys(op.operands[2])}
            text = _fmt(selected.entry.form, values)
            if len(op.operands) == 4:
                text += ", v0.t"
            self.emit(text, op)
            return
        if code == "vloadix":
            selected = self.selection[op.index]
            values = {"rs1": self.phys(op.operands[0]),
                      "vs2": self.phys(op.operands[1]),
                      "vd": self.phys(op.results[0])}
            text = _fmt(selected.entry.form, values)
            if len(op.operands) == 3:
                text += ", v0.t"
            self.emit(text, op)
            return
        if code == "vsel":
            selected = self.selection[op.index]
            values = {"vd": self.phys(op.results[0]),
                      "vs1": self.phys(op.operands[1]),   # then
                      "vs2": self.phys(op.operands[2])}   # else
            self.emit(_fmt(selected.entry.form, values), op)
            return
        if code == "vmovmask":
            selected = self.selection[op.index]
            values = {"vs2": self.phys(op.operands[0])}
            self.emit(_fmt(selected.entry.form, values), op)
            return
        if code == "vcmp" or code == "vcmpx":
            selected = self.selection[op.index]
            swap = selected.entry.swap_operands
            if code == "vcmp":
                a, b = self.phys(op.operands[0]), self.phys(op.operands[1])
            else:
                a, b = self.phys(op.operands[0]), self.phys(op.operands[1])
            values = {"vd": self.phys(op.results[0]),
                      "vs2": b if swap else a, "vs1": a if swap else b,
                      "rs1": b if swap else a}
            self.emit(_fmt(selected.entry.form, values), op)
            return
        if code == "vwaddx0":
            selected = self.selection[op.index]
            values = {"vd": self.phys(op.results[0]),
                      "vs2": self.phys(op.operands[0])}
            self.emit(_fmt(selected.entry.form, values), op)
            return
        if code == "vpopc":
            selected = self.selection[op.index]
            values = {"rd": self.phys(op.results[0]),
                      "vs2": self.phys(op.operands[0])}
            self.emit(_fmt(selected.entry.form, values), op)
            return
        if code == "vbinx":
            selected = self.selection[op.index]
            values = {"vd": self.phys(op.results[0]),
                      "vs2": self.phys(op.operands[0]),
                      "rs1": self.phys(op.operands[1])}
            self.emit(_fmt(selected.entry.form, values), op)
            return
        if code in ("vunit_load", "vunit_store"):
            # unit-stride vector memory at the region's SEW; the masked
            # forms append v0.t (inactive lanes perform no access)
            selected = self.selection[op.index]
            values = {"rs1": self.phys(op.operands[0])}
            if code == "vunit_load":
                values["vd"] = self.phys(op.results[0])
            else:
                values["rs2"] = self.phys(op.operands[1])
            text = _fmt(selected.entry.form, values)
            masked = len(op.operands) == (2 if code == "vunit_load" else 3)
            if masked:
                text += ", v0.t"
            self.emit(text, op)
            return
        if code == "sfence":
            selected = self.selection[op.index]
            values = {"pred": op.attrs["pred"],
                      "succ": op.attrs["succ"]}
            self.emit(_fmt(selected.entry.form, values), op)
            return
        if code == "vunary":
            selected = self.selection[op.index]
            values = {"vd": self.phys(op.results[0]),
                      "vs2": self.phys(op.operands[0])}
            self.emit(_fmt(selected.entry.form, values), op)
            return
        if code == "callbarrier":
            launch = self.phys(op.operands[0])
            if launch != "a0":
                self.emit(f"mv a0, {launch}", op)
            self.emit("call a100rt_stage_barrier", op)
            return
        if code == "vmath":
            self._emit_vmath(op)
            return
        if code == "vfmacc":
            # vd = z pre-copied, then vd += x * y (one rounding; the
            # third operand legitimately shares vd's register)
            vd = self.phys(op.results[0])
            z = self.phys(op.operands[2])
            x = self.phys(op.operands[0])
            y = self.phys(op.operands[1])
            if vd != z:
                lmul = op.results[0].type.lmul
                if lmul == 1:
                    self.emit(f"vmv.v.v {vd}, {z}", op)
                elif lmul in (2, 4, 8):
                    # whole-register-group copies (T029: the m4/m8 chunk
                    # classes copy as groups)
                    self.emit(f"vmv{lmul}r.v {vd}, {z}", op)
                else:  # pragma: no cover - verifier restricts LMUL
                    raise EmissionError(op.loc, "vfmacc",
                                        f"vfmacc pre-copy at LMUL {lmul} "
                                        "not emitted")
            self.emit(f"vfmacc.vv {vd}, {x}, {y}", op)
            return
        if code == "br":
            args = list(op.attrs.get("args", ()))
            self.parallel_move(list(zip(self._params(op.attrs["target"]),
                                        args)), op)
            self.emit(f"j {self.label_of[op.attrs['target']]}", op)
            return
        if code == "brc":
            true_args = list(op.attrs.get("true_args", ()))
            false_args = list(op.attrs.get("false_args", ()))
            tt = op.attrs["true_target"]
            ft = op.attrs["false_target"]
            stub = f".Lbrc{op.index}_true"
            # OPT-BRANCH-FUSE: an MIR-proven single-use compare feeding
            # this brc records a fusion candidate (the peephole verifies
            # the emitted pair is still intact before rewriting it)
            fused = self._fuse_brc.get(id(op))
            if fused is not None and self.lines:
                a_v, b_v, unsigned = fused
                rd = self.phys(op.operands[0])
                cmp_mn = 'sltu' if unsigned else 'slt'
                last = self.lines[-1].split('#', 1)[0].strip()
                if last == f"{cmp_mn} {rd}, {self.phys(a_v)}, {self.phys(b_v)}":
                    self._branch_fuse_candidates.append(
                        {"slt": len(self.lines) - 1, "bne": len(self.lines),
                         "rd": rd, "a": self.phys(a_v),
                         "b": self.phys(b_v), "unsigned": unsigned})
            # The condition is read first; each edge's argument moves run
            # only on that edge (a shared move sequence before the branch
            # would let one edge's cycle-breaking clobber the other edge's
            # sources -- probe-found on the multi-program grid case).
            # OPT-EDGE-RELOAD: the deferred tail reloads are emitted inside
            # the edges whose args consume them (a value consumed by BOTH
            # edges is reloaded on each path -- the load is idempotent).
            deferred = getattr(self, "_edge_reloads", {})
            self.emit(f"bne {self.phys(op.operands[0])}, zero, {stub}", op)
            for rid in [r for r in deferred
                        if any(a.rid == r for a in false_args)]:
                self._emit_sreload(deferred[rid])
            self.parallel_move(list(zip(self._params(ft), false_args)), op)
            self.emit(f"j {self.label_of[ft]}", op)
            self.emit(f"{stub}:", op)
            for rid in [r for r in deferred
                        if any(a.rid == r for a in true_args)]:
                self._emit_sreload(deferred[rid])
            self.parallel_move(list(zip(self._params(tt), true_args)), op)
            self.emit(f"j {self.label_of[tt]}", op)
            return
        if code == "ret":
            self.emit_epilogue(op)
            return
        if code == "sspill":
            # allocator-inserted (never selected: selection runs before
            # allocation); the form is the allocator's own, matching
            # the repertoire row.  T029: a slot past the 12-bit
            # immediate addresses through the spill-address scratch
            off = self.slot_offsets[op.attrs["slot"]]
            if off <= 2047:
                values = {"rs2": self.phys(op.operands[0]),
                          "slot": str(off)}
                self.emit(_fmt("sd {rs2}, {slot}(sp)", values), op)
            else:
                scratch, epilogue = self._spill_addr_gpr(op)
                if epilogue:
                    self.emit(f"sd {scratch}, "
                              f"{self._spill_addr_slot}(sp)", op)
                self._sp_addr(off, scratch, op)
                self.emit(f"sd {self.phys(op.operands[0])}, "
                          f"0({scratch})", op)
                for line in epilogue:
                    self.emit(line, op)
            return
        if code == "sreload":
            if op.results and op.results[0].rid in \
                    getattr(self, "_edge_reloads", {}):
                return          # deferred: emitted inside its consuming edge
            self._emit_sreload(op)
            return
        if code == "sconst" and op.index not in self.selection:
            # allocator-inserted rematerialization (T029: never selected
            # -- selection runs before allocation); the repertoire's own
            # li form
            values = {"rd": self.phys(op.results[0]),
                      "imm": str(op.attrs["value"])}
            self.emit(_fmt("li {rd}, {imm}", values), op)
            return
        if op.index not in self.selection and \
                code in ("sload", "swext", "strunc", "smove"):
            # allocator-inserted argument-load rematerialization (T032:
            # never selected -- selection runs before allocation); the
            # repertoire's own forms, re-found by the generic matcher so
            # the table stays the one source (MECH-TARGET-DESCRIPTION-
            # AS-DATA)
            features = {"opcode": code}
            if code == "sload":
                features["width"] = op.attrs["width"]
                features["ext"] = op.attrs["ext"]
            entry = self.repertoire.find(code, features)
            if entry is None:                    # pragma: no cover
                raise EmissionError(op.loc, code,
                                    "no repertoire entry for the "
                                    "rematerialized argument load")
            values = {"rd": self.phys(op.results[0]),
                      "rs1": self.phys(op.operands[0]),
                      "imm": str(op.attrs.get("offset", 0))}
            self.emit(_fmt(entry.form, values), op)
            return
        if code in ("vspill", "vreload"):
            self._emit_vector_spill(op)
            return
        # OPT-IMM-FOLD: a sadd/ssub whose rs2 is the single-use sconst
        # emitted immediately before it becomes the I-format immediate
        # form and the li line is retired into an annotation.  The
        # emitted-pair verification is physical: the previous emitted
        # line must be exactly the expected li (anything interposed --
        # a scheduling pass, a future emission change -- declines here
        # and keeps both instructions).
        if code in ("sadd", "ssub") and self.imm_fold \
                and id(op) in self._imm_fold_consumer:
            value, is_sub = self._imm_fold_consumer[id(op)]
            selected = self.selection.get(op.index)
            mnemonic = selected.entry.mnemonic if selected else None
            if mnemonic in ("add", "addw", "sub", "subw"):
                src_reg = self.phys(op.operands[0])
                const_reg = self.phys(op.operands[-1])
                dst_reg = self.phys(op.results[0]) if op.results else None
                # add rd, rs, K -> addi rd, rs, K;
                # sub rd, rs, K -> addi rd, rs, -K
                imm = -value if is_sub else value
                expected_li = f"li {const_reg}, {value}"
                last = self.lines[-1].split("#", 1)[0].strip() \
                    if self.lines else ""
                if dst_reg is not None and last == expected_li \
                        and -2048 <= imm <= 2047:
                    self.lines.pop()
                    note = (f"    # [peephole-immfold] li {const_reg}, "
                            f"{value} folded into the immediate")
                    self.lines.append(note)
                    self.emit(
                        f"{'addiw' if mnemonic.endswith('w') else 'addi'} "
                        f"{dst_reg}, {src_reg}, {imm}", op)
                    self.imm_fold_stats["fired"] = \
                        self.imm_fold_stats.get("fired", 0) + 1
                    return
                self.imm_fold_stats["declined_mismatch"] = \
                    self.imm_fold_stats.get("declined_mismatch", 0) + 1
        # generic template path (sconst, sload, smove, swext, sbin, s2v, vid,
        # vsetvli, vbin, vbinx)
        for text in self.op_text(op):
            self.emit(text, op)

    def _emit_vector_spill(self, op: mir.MOp) -> None:
        """Full stack-owned register groups, independent of active VL.

        The selected RVV whole-register form neither reads nor changes
        VL/VTYPE. In particular AVL=0 still saves/restores every byte.
        Allocation inserts these operations after the initial selection,
        so resolve their constrained repertoire entry here as for scalar
        spill expansions.
        """
        group = op.attrs["lmul"]
        reg = op.operands[0] if op.opcode == "vspill" else op.results[0]
        physical = self.phys(reg)
        slot = op.attrs["slot"]
        if (group not in (1, 2, 4, 8)
                or not physical.startswith("v")
                or int(physical[1:]) % group
                or int(physical[1:]) + group > 32
                or self.alloc.slots[slot] < self.target.vlenb * group):
            raise EmissionError(op.loc, op.opcode,
                                "unaligned register group or undersized "
                                "whole-register spill slot")
        entry = self.repertoire.find(op.opcode, {"lmul": group})
        if entry is None:
            raise EmissionError(op.loc, op.opcode,
                                "no legal whole-register spill entry")
        scratch, epilogue = self._spill_addr_gpr(op)
        if epilogue:
            self.emit(f"sd {scratch}, {self._spill_addr_slot}(sp)", op)
        self._sp_addr(self.slot_offsets[slot], scratch, op)
        self.emit(_fmt(entry.form, {"vd": physical, "rs1": scratch}), op)
        for line in epilogue:
            self.emit(line, op)

    def _spill_addr_gpr(self, op: mir.MOp) -> Tuple[str, List[str]]:
        """A GPR usable as a spill/reload address: a free caller-saved
        one when it exists, else any caller-saved one saved to the
        dedicated slot first (and restored by the returned epilogue).

        The scratch must differ from the op's OWN scalar physical
        registers: the >2047 store sequence computes the address into
        the scratch and then stores the operand through it -- a scratch
        that IS the operand's register stores the address instead of
        the value (the loop-slot-promote round's 220 fresh scalar slots
        pushed frames past 2047 for the first time and exposed exactly
        this collision on flash_varlen: `sd t0, 0(t0)` wrote sp+2056
        where the value belonged)."""
        exclude = set()
        for r in list(op.operands) + list(op.results):
            if not r.is_vector():
                try:
                    exclude.add(self.phys(r))
                except Exception:  # noqa: BLE001 -- unassigned: nothing
                    pass            # to exclude (the phys() refusal)
        free = self._free_gpr()
        if free is not None and free not in exclude:
            return free, []
        order = [f"t{i}" for i in range(7)] + [f"a{i}" for i in range(1, 8)]
        for reg in order:
            if reg not in exclude:
                return reg, [f"ld {reg}, {self._spill_addr_slot}(sp)"]
        raise EmissionError(
            op.loc, "spill",
            "no caller-saved GPR outside the op's own registers is "
            "available as the spill-address scratch (a located refusal "
            "-- never a wrong store)")

    def _restore_region(self, region, op: mir.MOp) -> None:
        """Re-establish the region a spill/reload vtype switch displaced
        (T014): ``vsetivli x0, <avl>, e<sew>, m<lmul>`` restores both the
        vtype and the vl.  A region whose avl is not a materialized
        constant cannot be restored -- a located refusal (never a silent
        wrong region)."""
        if region is None:
            return
        sew, lmul, avl = region
        if avl is None:
            raise EmissionError(op.loc, "vspill",
                                "the displaced region's vl is not a "
                                "materialized constant; the spill cannot "
                                "restore it (a located refusal)")
        if 0 <= int(avl) <= 31:
            self.emit(f"vsetivli x0, {int(avl)}, e{int(sew)}, "
                      f"m{int(lmul)}, ta, ma", op)
        elif int(avl) >= (self.target.vlen_bits // int(sew)) * int(lmul):
            # an avl at or above VLMAX restores exactly vl=VLMAX: the x0
            # form needs no scratch register
            self.emit(f"vsetvli x0, x0, e{int(sew)}, "
                      f"m{int(lmul)}, ta, ma", op)
        else:
            # the CSR-immediate form's avl is 5 bits: a wider vl restores
            # through the register form (li scratch, avl; vsetvli x0,
            # scratch) -- the address scratch GPR serves (it is dead at
            # this point: the spill's own address use has completed)
            scratch, epilogue = self._spill_addr_gpr(op)
            if epilogue:
                self.emit(f"sd {scratch}, {self._spill_addr_slot}(sp)",
                          op)
            self.emit(f"li {scratch}, {int(avl)}", op)
            self.emit(f"vsetvli x0, {scratch}, e{int(sew)}, "
                      f"m{int(lmul)}, ta, ma", op)
            for line in epilogue:
                self.emit(line, op)
        self._cur_region = region

    def _params(self, block_name: str) -> List[mir.VReg]:
        for fn in self.module.functions:
            for b in fn.blocks:
                if b.name == block_name:
                    return list(b.params)
        raise EmissionError(None, "branch", f"unknown block {block_name}")

    # -- T013: the libm element loop ---------------------------------------
    def _emit_vmath(self, op: mir.MOp) -> None:
        """One libm-backed elementwise math op: the operand spills to the
        frame buffer, a scalar loop applies the function per element (the
        argument in fa0, exactly the psABI float/double convention) and
        the result reloads as a vector at the same region.

        No register lives across the call: the element pointer and the
        remaining-element count live in frame slots and reload into free
        GPRs after every call (the call clobbers every caller-saved GPR;
        the allocator's avoid-sets keep live values out of them).  The
        libm functions are pure in their single argument, so the loop
        rewrites the buffer in place.
        """
        fn = op.attrs["fn"]
        sew = op.attrs["sew"]
        vl = op.attrs["vl"]
        esz = sew // 8
        load = {4: "flw", 8: "fld"}[esz]
        store = {4: "fsw", 8: "fsd"}[esz]
        # T030: the pair borrows caller-saved GPRs free AT THIS OP (the
        # allocator's avoid-sets keep live-across values out of the whole
        # caller-saved file); the global check starved on kernels whose
        # every GPR is assigned somewhere but dead here
        regs = self._free_gprs(2, live_after=self._live_after_at(op))
        if regs is None:
            raise EmissionError(op.loc, "vmath",
                                "no free caller-saved GPR pair for the "
                                "libm loop at this position (values live "
                                "across the call occupy every caller-saved "
                                "GPR -- a located refusal)")
        scratch, second = regs
        buf = self._math_slots["buf"]
        ptr = self._math_slots["ptr"]
        cnt = self._math_slots["cnt"]
        vs = self.phys(op.operands[0])
        vd = self.phys(op.results[0])
        loop = f".Lvmath{op.index}_loop"
        done = f".Lvmath{op.index}_done"
        self.emit(f"addi {scratch}, sp, {buf}", op)
        self.emit(f"vse{sew}.v {vs}, ({scratch})", op)
        self.emit(f"sd {scratch}, {ptr}(sp)", op)
        self.emit(f"li {second}, {vl}", op)
        self.emit(f"sd {second}, {cnt}(sp)", op)
        self.emit(f"{loop}:", op)
        self.emit(f"ld {second}, {cnt}(sp)", op)
        self.emit(f"beq {second}, zero, {done}", op)
        self.emit(f"ld {scratch}, {ptr}(sp)", op)
        self.emit(f"{load} fa0, 0({scratch})", op)
        self.emit(f"call {fn}", op)
        # the call (and its PLT stub) clobbers every caller-saved GPR:
        # the element pointer reloads from its slot BEFORE the store --
        # probe-found: the PLT stub's own auipc/ld scratch registers
        # turned the stale pointer into a wild store (guest SIGSEGV)
        self.emit(f"ld {scratch}, {ptr}(sp)", op)
        self.emit(f"{store} fa0, 0({scratch})", op)
        self.emit(f"addi {scratch}, {scratch}, {esz}", op)
        self.emit(f"sd {scratch}, {ptr}(sp)", op)
        self.emit(f"ld {second}, {cnt}(sp)", op)
        self.emit(f"addi {second}, {second}, -1", op)
        self.emit(f"sd {second}, {cnt}(sp)", op)
        self.emit(f"j {loop}", op)
        self.emit(f"{done}:", op)
        self.emit(f"addi {scratch}, sp, {buf}", op)
        self.emit(f"vle{sew}.v {vd}, ({scratch})", op)

    # -- function ------------------------------------------------------------
    def emit_function(self, fn: mir.MFunction) -> None:
        # OPT-VLI: pre-compute the rid -> constant value map from all
        # sconst ops (the vsetvli AVL operands are sconst results)
        self._const_map = {}
        for b in fn.blocks:
            for mop in b.ops:
                if mop.opcode == "sconst" and mop.results:
                    self._const_map[mop.results[0].rid] = \
                        mop.attrs.get("value")
        frame = self.frame_bytes()
        self.emit(f"operator_entry:", note=f"fn {fn.name}")
        if frame <= 2047:
            self.emit(f"addi sp, sp, -{frame}")
        else:
            # T029: a frame past the 12-bit immediate adjusts through a
            # caller-saved scratch (t0 is dead at entry: the launch
            # pointer arrives in a0 and moves to its own register after)
            self.emit(f"li t0, {frame}")
            self.emit("sub sp, sp, t0")
        self.emit(f"sd ra, {self._saved_base}(sp)")
        offset = self._saved_base + 8
        for name in self.saved_regs:
            self.emit(f"sd {name}, {offset}(sp)")
            offset += 8
        launch_phys = self.phys(fn.params[0])
        if launch_phys != "a0":
            self.emit(f"mv {launch_phys}, a0")
        # OPT-VLI-CROSS: build the predecessor map for cross-block state
        # propagation (a block with exactly ONE predecessor inherits its
        # end-of-block vsetvli state -- the loop-body case: the head is
        # the only non-back-edge predecessor of the body on the first
        # iteration path, and back edges share the same body-exit state)
        preds: Dict[str, set] = {}
        for b in fn.blocks:
            for mop in b.ops:
                for key in ("target", "false_target"):
                    t = mop.attrs.get(key) if mop.attrs else None
                    if t:
                        preds.setdefault(t, set()).add(b.name)
        # end-of-block vsetvli states, filled as blocks are emitted
        end_states: Dict[str, tuple] = {}

        for b in fn.blocks:
            self.emit(f"{self.label_of[b.name]}:", note=f"block {b.name}")
            # OPT-VLI-CROSS: single-predecessor blocks inherit the
            # predecessor's end state instead of resetting to unknown
            block_preds = preds.get(b.name, set())
            if False:
                inherited = end_states.get(next(iter(block_preds)))
                if inherited is not None:
                    self._vli_cfg = inherited[0]
                    self._vli_avl_val = inherited[1]
                    self._vli_avl = inherited[2]
                    self._vli_clobber = inherited[3]
                else:
                    self._vli_cfg = None
                    self._vli_avl_val = None
                    self._vli_avl = None
                    self._vli_clobber = True
            else:
                self._vli_cfg = None
                self._vli_avl_val = None
                self._vli_avl = None
                self._vli_clobber = True
            # OPT-EDGE-RELOAD: a scalar reload sitting in the block's tail
            # whose fresh result feeds ONLY the terminator's edge args is
            # deferred into the consuming edge's move sequence -- on a
            # head-test loop it stops executing every iteration (the
            # pid.reload case) and it no longer sits between a compare and
            # its branch (unblocking the compare+branch fusion).  The
            # reload reads only the spill slot and its result's live range
            # only shrinks, so the relocation is safe in both directions.
            self._edge_reloads: Dict[int, mir.MOp] = {}
            if self.edge_reload_defer and b.ops:
                term = b.terminator()
                if term is not None and term.opcode == "brc" \
                        and term.operands:
                    cond_rids = {o.rid for o in term.operands}
                    arg_rids = set()
                    for key in ("true_args", "false_args"):
                        arg_rids.update(a.rid for a in
                                        term.attrs.get(key, ()))
                    for i in range(len(b.ops) - 2, -1, -1):
                        op = b.ops[i]
                        if op.opcode != "sreload" or not op.results:
                            break           # the contiguous reload tail
                        rid = op.results[0].rid
                        if rid in cond_rids or rid not in arg_rids:
                            break
                        self._edge_reloads[rid] = op
            # OPT-SCHED: list-schedule the block's ops (load hoisting)
            scheduled = self._schedule_block(b.ops)
            for op in scheduled:
                self.emit_op(op)
            # save the end-of-block state for successors
            end_states[b.name] = (self._vli_cfg, self._vli_avl_val,
                                  self._vli_avl, self._vli_clobber)

    def _emit_sreload(self, op: mir.MOp) -> None:
        """Emit one scalar spill reload (the shared form of the inline arm
        and the OPT-EDGE-RELOAD deferral)."""
        off = self.slot_offsets[op.attrs["slot"]]
        if off <= 2047:
            values = {"rd": self.phys(op.results[0]),
                      "slot": str(off)}
            self.emit(_fmt("ld {rd}, {slot}(sp)", values), op)
        else:
            scratch, epilogue = self._spill_addr_gpr(op)
            if epilogue:
                self.emit(f"sd {scratch}, "
                          f"{self._spill_addr_slot}(sp)", op)
            self._sp_addr(off, scratch, op)
            self.emit(f"ld {self.phys(op.results[0])}, "
                      f"0({scratch})", op)
            for line in epilogue:
                self.emit(line, op)

    def emit_epilogue(self, op: mir.MOp) -> None:
        frame = self.frame_bytes()
        self.emit(f"ld ra, {self._saved_base}(sp)", op)
        offset = self._saved_base + 8
        for name in self.saved_regs:
            self.emit(f"ld {name}, {offset}(sp)", op)
            offset += 8
        if frame <= 2047:
            self.emit(f"addi sp, sp, {frame}", op)
        else:
            # t0 is caller-saved and nothing is live at the return
            self.emit(f"li t0, {frame}", op)
            self.emit("add sp, sp, t0", op)
        self.emit("ret", op)

    # -- whole program ----------------------------------------------------------
    def render(self) -> EmittedProgram:
        out: List[str] = []
        out.extend(self.header)
        out.append("    .text")
        private, shared = self.workspace
        out.append("    .globl operator_workspace_private")
        out.append("    .type operator_workspace_private, @function")
        out.append("operator_workspace_private:")
        out.append(f"    li a0, {private}")
        out.append("    ret")
        out.append("    .size operator_workspace_private, "
                   ".-operator_workspace_private")
        out.append("    .globl operator_workspace_shared")
        out.append("    .type operator_workspace_shared, @function")
        out.append("operator_workspace_shared:")
        out.append(f"    li a0, {shared}")
        out.append("    ret")
        out.append("    .size operator_workspace_shared, "
                   ".-operator_workspace_shared")
        out.append("    .globl operator_entry")
        out.append("    .type operator_entry, @function")
        branch_counts: Dict[str, int] = {}
        if self.branch_fuse:
            self.lines, branch_counts = _peephole_branch(
                self.lines, self._branch_fuse_candidates)
        vsl_counts: Dict[str, int] = {}
        optimized = _peephole(self.lines, vsl_deaddst=self.vsl_deaddst,
                              dead_vl_ops=self._dead_vl_ops,
                              vsl_counts=vsl_counts)
        out.extend(optimized)
        out.append("    .size operator_entry, .-operator_entry")
        out.append('    .section .note.GNU-stack,"",@progbits')
        stats = {
            "frame_bytes": self.frame_bytes(),
            "saved_regs": list(self.saved_regs),
            "emitted_lines": len([line for line in out
                                  if line.startswith("    ")
                                  and not line.strip().endswith(":")]),
            # OPT-REPORT: spill and allocation observability
            "spill_slots": len(self.slot_offsets) if
            hasattr(self, 'slot_offsets') else 0,
            "gprs_assigned": len({v for v in
                                  self.alloc.assignment.values()
                                  if not v.startswith('v')}),
            "vregs_assigned": len({v for v in
                                   self.alloc.assignment.values()
                                   if v.startswith('v')}),
            # OPT-BRANCH-FUSE: the branch peephole's fired/declined counts
            "peephole_branch": branch_counts,
            # OPT-IMM-FOLD: the immediate fold's fired/declined counts
            "peephole_immfold": dict(self.imm_fold_stats),
            # OPT-VSL-DEADDST: the dead-dst widening's fired count (the
            # removals land in the stream as [peephole-vsetvli]
            # annotations; the declined classes stay visible as the
            # kept setters themselves)
            "peephole_vsl_deaddst": vsl_counts,
        }
        return EmittedProgram(text="\n".join(out) + "\n",
                              frame_bytes=self.frame_bytes(),
                              saved_regs=list(self.saved_regs), stats=stats)


def emit_assembly(module: mir.MModule, allocation: Allocation,
                  target: TargetModel, workspace: Tuple[int, int] = (0, 0),
                  selection: Optional[Dict[int, Selected]] = None,
                  header: Optional[List[str]] = None,
                  branch_fuse: bool = True,
                  edge_reload_defer: bool = True,
                  imm_fold: bool = True,
                  vsl_deaddst: bool = True) -> EmittedProgram:
    """Emit the complete program-level assembly for one allocated module."""
    if selection is None:
        selection = select(module)
    if header is None:
        header = [f"# a100c emitted program: {module.name}",
                  f"# source: {module.source_path}"]
    emitter = _Emitter(module, selection, allocation, target, workspace,
                       header, branch_fuse=branch_fuse,
                       edge_reload_defer=edge_reload_defer,
                       imm_fold=imm_fold, vsl_deaddst=vsl_deaddst)
    for fn in module.functions:
        emitter.emit_function(fn)
    return emitter.render()
