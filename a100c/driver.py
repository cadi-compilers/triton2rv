"""The a100c driver: pipeline orchestration, artifact cache, factory shim.

Pipeline (one compile, from the case payload the a100_support transport
hands over -- never the expected outputs):

  source (AST) -> specialization (identity = meta tier) -> TIR (verified)
  -> grid model (provenance-checked, self-checked) -> execution plan
  -> MIR (verified) -> legalisation -> selection -> allocation -> emission
  -> cross as + ld + precompiled runtime -> ELF64-little-RISC-V

Cache identity (BE-ARTIFACT-IDENTITY, F043): specialization identity +
compiler revision (digest of the code-affecting files, not the whole tree)
+ target-model version + compile options that affect codegen + the
argument-layout digest.  Shapes, grid values, buffer contents, scalar
values and worker counts are runtime inputs and NEVER enter the key: one
artifact serves every case of an identity and every thread count (the
program computes its partition from --threads).

Per-stage dumps (TIR, plan, MIR after each backend stage, the assembly
listing) are written beside the artifact with source attribution
(IR-OBSERVABILITY); identical inputs produce identical artifact bytes
(RT-DETERMINISM).
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from a100c.backend import allocate as alloc_mod
from a100c.backend import emit as emit_mod
from a100c.backend import legalize as legal_mod
from a100c.backend import select as select_mod
from a100c.frontend import lower_tir, source as fe_source, specialize as fe_spec
from a100c.frontend.source import FrontendError
from a100c.ir import dump as tir_dump
from a100c.ir import mir, tir
from a100c.lower import binding as binding_mod
from a100c.passes import mir_optimize as mir_opt_mod
from a100c.lower import vectorize
from a100c.lower.vectorize import LowerOptions, VectorizeError
from a100c.plan import grid as grid_mod
from a100c.plan import partition as part_mod
from a100c.plan import workload
from a100c.plan.grid import GridError
from a100c.target import DEFAULT_TARGET, TargetModel

__all__ = ["CompileOptions", "Compiler", "make_compiler", "compiler_revision",
           "PipelineError"]

ROOT = Path(__file__).resolve().parents[1]

def _revision_files():
    """Discover production inputs, including new passes and native headers.

    A hand-maintained list missed factory/pass/planning dependencies and
    silently reused stale complete programs. Tests, caches and build
    products do not affect generated code and stay outside the identity.
    """
    package = ROOT / "a100c"
    ignored = {"tests", "cache", "build", "__pycache__"}
    paths = []
    for directory, subdirs, files in os.walk(package):
        # Prune before descent: the shared cache can contain hundreds of
        # thousands of entries and must not be traversed per lookup.
        subdirs[:] = [name for name in subdirs if name not in ignored]
        for name in files:
            path = Path(directory) / name
            if (path.suffix == ".py"
                    or (path.is_relative_to(package / "runtime")
                        and path.suffix in (".c", ".h", ".S"))):
                paths.append(path.relative_to(ROOT).as_posix())
    return sorted(paths)


class PipelineError(Exception):
    """A located compile refusal from any stage (never a silent guess)."""

    def __init__(self, loc, construct: str, message: str):
        super().__init__(f"{construct}: {message}"
                         + (f" (at {loc})" if loc else ""))
        self.loc = loc
        self.construct = construct
        self.message = message


@dataclass
class CompileOptions:
    #: where artifacts + dumps are cached (default a100c/cache)
    cache_dir: Optional[str] = None
    #: write per-stage dumps (TIR, plan, MIR stages, assembly)
    dumps: bool = True
    #: witness-only degraded build (tools/check_masked_tails.py); recorded
    #: in the artifact identity so it can never leak into the normal cache
    witness_drop_tail_predicates: bool = False
    #: witness-only degraded build (tools/check_stage_barriers.py): the
    #: stage barrier call is dropped from the two-phase split path so the
    #: cross-worker visibility race becomes observable; recorded in the
    #: artifact identity when set
    witness_drop_stage_barrier: bool = False
    #: witness-only degraded build (T011 test_atomics.py): the masked
    #: block atomic's disabled-lane address redirection is dropped so the
    #: out-of-range lanes touch a poisoned guard region; recorded in the
    #: artifact identity when set
    witness_drop_atomic_masks: bool = False
    #: the B-operand staging pack rides the vector strided load (vlse,
    #: the matmul optimization round); True forces the scalar per-element
    #: pack loops -- the on/off contrast and rollback path.  Recorded in
    #: the artifact identity when set.  Env route (the A100C_PASS_*
    #: switches' pattern): A100C_MATRIX_PACK=scalar.
    matrix_scalar_pack: bool = False
    #: the fp32 transcendental vector-polynomial path (the unified
    #: optimization round's W1); True forces the per-element libm vmath
    #: path -- the on/off contrast and rollback.  Env route:
    #: A100C_VMATH_LIBM=1.
    vmath_libm: bool = False
    #: Structurally guarded lowering optimizations. Disabled forms are
    #: retained for controlled comparisons and have distinct artifact keys.
    kept_axis_reduction: bool = True
    neutral_reduction_trim: bool = True
    matrix_row_reuse: bool = True
    guarded_narrow_access: bool = True
    elementwise_width: bool = True
    #: Block-scoped materialization reuse in the lowering's emission
    #: context (the loop-body cost round): per-block sconst / lane-index
    #: / splat caches and exact vsetvli deduplication at the emission
    #: chokepoint.  Env route (the A100C_PASS_* switches' pattern):
    #: A100C_LOCAL_MATERIALIZATION=off.
    local_materialization: bool = True
    #: P2 (the loop-body cost round): the elementwise-clamped chunk loop
    #: splits into a full-chunk loop (the shared prefix mask bypassed)
    #: plus one masked tail chunk.  Default OFF (the manifest geometry is
    #: 1 chunk/program: the per-program overhead exceeds the per-chunk
    #: saving); A100C_CHUNK_MASK_SPLIT=on enables it for multi-chunk
    #: shapes.
    chunk_mask_split: bool = False
    #: The pressure-bounded loop-invariant sconst hoist (P3b).  DEFAULT
    #: OFF (the on/off contrast: attention -0.98% vs matmul16 +2.44%,
    #: inseparable by structure).  Env: A100C_LOOP_CONST_HOIST=on opts in.
    loop_const_hoist: bool = False
    #: The staging lane index materializes natively at the 64-bit index
    #: class (one e64 episode per access group: vid.v + the widened
    #: element base, the sdiv/srem axis decomposition and the esz scale
    #: together) instead of the 32-bit lane class followed by a
    #: per-consumer vwiden -- the live region-dance boundary the
    #: superseded-setter round recorded.  The wide class is exactly the
    #: doubled form the vwiden produced, so every indexed access's
    #: EEW/EMUL relationship is unchanged; the lane index is the
    #: lowering's own addressing machinery (never a TIR-observable
    #: value).  Env: A100C_WIDE_LANE_INDEX=off restores e32 + vwiden.
    wide_lane_index: bool = True
    #: The branch-control peephole at the emission stage (the branch-fuse
    #: round): a taken brc edge with an empty argument-move sequence routes
    #: through a bare ``j``-only stub (one wasted jump per dynamic
    #: execution); when the stub is bare, its label unreferenced elsewhere
    #: and the retargeted conditional inside the CB-format ±4 KiB range
    #: (conservative per-line bound), the branch targets its destination
    #: directly.  An immediately-preceding ``slt/sltu`` whose result is
    #: read nowhere else in the function fuses into the branch
    #: (``blt/bltu``).  Env: A100C_BRANCH_FUSE=off restores both original
    #: forms.
    branch_fuse: bool = True
    #: The emitter's edge-reload deferral: a scalar spill reload in a
    #: block's tail whose fresh result feeds only the terminator's edge
    #: args is emitted inside the consuming edge's move sequence instead
    #: of before the branch -- head-test loops stop reloading it every
    #: iteration and a compare directly feeding the branch is no longer
    #: separated from it (the compare+branch fusion unblocks).
    #: Env: A100C_EDGE_RELOAD=off restores the before-branch placement.
    edge_reload_defer: bool = True
    #: The mir-optimize stage's loop rotation (the loop-predicate round).
    #: DEFAULT ON since the allocator-stability round (opt-out:
    #: A100C_MIRPASS_PRED=off restores the head-test form): the arg<->param
    #: coalescing preference (arg_coalesce) removed the coloring
    #: perturbation that kept this pass opt-in -- the rotation's own
    #: marginal on the coalescing allocator is measured -1.49% aggregate
    #: per-call on the 8-case paired set (attention -1.88%, matmul16
    #: -1.85%; softmax_log +0.19% inside its noise envelope; program-
    #: region marginals -0.67..-2.39% on 7/8), on top of the preference's
    #: own -2.00% default-configuration aggregate.  The structural win:
    #: one branch per iteration instead of the head-test pair plus the
    #: back-edge jump (attention's j class -94.7k/call), with the rotated
    #: back edge coalesced free (no stub, no per-iteration moves).
    #: When enabled: the lowering's head-test loops become guarded
    #: do-while loops -- the preheader evaluates the condition on the
    #: initial values once (zero-trip safety preserved), the body's back
    #: edge becomes the conditional branch, and the head block
    #: disappears.  Structural legality: unique preheader, single body
    #: block, the head's ops exactly the condition computation, identity
    #: true-args and substitutable false-args.
    mir_loop_predicate: bool = True
    #: The allocator's arg<->param coalescing preference (the allocator-
    #: stability round): the greedy coloring tries the already-assigned
    #: register of a position-matched buddy across a branch edge (a block
    #: param and its incoming arg, or an edge arg and its target param)
    #: before the normal candidate order -- back-edge buddies first (the
    #: loop-carried edge executes per iteration).  The pair has no
    #: interference edge by construction, so the hint only chooses among
    #: registers the plain greedy could have chosen; when it fires, the
    #: emitter's per-edge parallel move for that pair is elided (the
    #: loop-rotation round's +120k mv/call coloring-perturbation class on
    #: attention).  Env: A100C_ARG_COALESCE=off restores the unhinted
    #: order byte for byte.
    arg_coalesce: bool = True
    #: The emitter's immediate fold (the free-exploration round): a
    #: single-use sconst whose sole reader is the rs2 of the sadd/ssub
    #: immediately after it (the lowering's materialize-then-add pattern
    #: and the allocator's per-use remat products alike) folds into the
    #: consumer's I-format immediate -- ``li s11, 256; add t2, t2, s11``
    #: becomes ``addi t2, t2, 256`` -- eliminating the materialization
    #: entirely (measured 422,400 li executions/call on attention, 3.25%
    #: of its program region).  The single-use proof is the module-wide
    #: MIR def-use count (the branch-fuse proof); the rewrite verifies
    #: the emitted pair physically and declines on any mismatch.
    #: Env: A100C_IMM_FOLD=off restores the materialize-then-add pair.
    imm_fold: bool = True
    #: The emitter's dead-dst exact-dedup widening (the vsl-deaddst round):
    #: the vsetvli exact dedup also fires when the setter's vl-result dst
    #: DIFFERS from the previous setter's but is provably unread on the
    #: final stream (the paranoid textual dst-reader scan the superseded
    #: rule uses) -- the allocator's free choice of a fresh dead dst per
    #: setter no longer blocks a removal whose only observable effect is
    #: that dead write.  Census at landing: 21 sites / 432,128 dynamic
    #: instructions per call on attention [4,4,32,64] f16 (3.21% of its
    #: per-call total), all in the staging loops.
    #: Env: A100C_VSL_DEADDST=off restores the dst-equality-only dedup.
    vsetvli_dead_dst_dedup: bool = True
    #: The allocator's loop-invariant record-base slot promotion (the
    #: loop-slot-promote round): inside a natural loop, a
    #: ``k = sconst c; sb = sadd(ws, k)`` site re-executes every
    #: iteration although ``ws + c`` is loop-invariant; the promotion
    #: moves one site's pair to the loop's unique external entry block,
    #: spills the sum to a fresh frame slot there, and rewrites every
    #: site's uses to a per-block sreload -- pressure-free by
    #: construction (the fill is spilled at its definition; the ws
    #: pointer's in-loop uses vanish).  Env: A100C_LOOP_BASE_SLOT=off
    #: restores the in-body materialization byte for byte.
    loop_base_slot: bool = True

    def __post_init__(self):
        if os.environ.get("A100C_MATRIX_PACK", "").strip().lower() in \
                ("scalar", "1", "true", "yes"):
            self.matrix_scalar_pack = True
        if os.environ.get("A100C_VMATH_LIBM", "").strip().lower() in \
                ("libm", "1", "true", "yes", "on"):
            self.vmath_libm = True
        for field_name, env_name in (
                ("kept_axis_reduction", "A100C_KEPT_AXIS_REDUCTION"),
                ("neutral_reduction_trim", "A100C_NEUTRAL_REDUCTION_TRIM"),
                ("matrix_row_reuse", "A100C_MATRIX_ROW_REUSE"),
                ("guarded_narrow_access", "A100C_GUARDED_NARROW_ACCESS"),
                ("elementwise_width", "A100C_ELEMENTWISE_WIDTH"),
                ("local_materialization", "A100C_LOCAL_MATERIALIZATION"),
                ("wide_lane_index", "A100C_WIDE_LANE_INDEX"),
                ("branch_fuse", "A100C_BRANCH_FUSE"),
                ("edge_reload_defer", "A100C_EDGE_RELOAD"),
                ("arg_coalesce", "A100C_ARG_COALESCE"),
                ("imm_fold", "A100C_IMM_FOLD"),
                ("vsetvli_dead_dst_dedup", "A100C_VSL_DEADDST"),
                ("loop_base_slot", "A100C_LOOP_BASE_SLOT")):
            if os.environ.get(env_name, "").strip().lower() in \
                    ("off", "0", "false", "no"):
                setattr(self, field_name, False)
        # the opt-in switch (default off): A100C_CHUNK_MASK_SPLIT=on
        if os.environ.get("A100C_CHUNK_MASK_SPLIT", "").strip().lower() in \
                ("on", "1", "true", "yes"):
            self.chunk_mask_split = True
        if os.environ.get("A100C_LOOP_CONST_HOIST", "").strip().lower() in \
                ("on", "1", "true", "yes"):
            self.loop_const_hoist = True
        # the opt-out switch (default on since the allocator-stability
        # round): A100C_MIRPASS_PRED=off restores the head-test form
        if os.environ.get("A100C_MIRPASS_PRED", "").strip().lower() in \
                ("off", "0", "false", "no"):
            self.mir_loop_predicate = False
    def identity_part(self) -> str:
        parts = []
        if self.witness_drop_tail_predicates:
            parts.append("witness-drop-tail-predicates")
        if self.witness_drop_stage_barrier:
            parts.append("witness-drop-stage-barrier")
        if self.witness_drop_atomic_masks:
            parts.append("witness-drop-atomic-masks")
        if self.matrix_scalar_pack:
            parts.append("matrix-scalar-pack")
        if self.vmath_libm:
            parts.append("vmath-libm")
        for field_name in ("kept_axis_reduction", "neutral_reduction_trim",
                           "matrix_row_reuse", "guarded_narrow_access",
                           "elementwise_width", "local_materialization",
                           "chunk_mask_split", "loop_const_hoist",
                           "wide_lane_index", "branch_fuse",
                           "edge_reload_defer", "mir_loop_predicate",
                           "arg_coalesce", "imm_fold",
                           "vsetvli_dead_dst_dedup",
                           "loop_base_slot"):
            if not getattr(self, field_name):
                parts.append("no-" + field_name.replace("_", "-"))
        if not self.dumps:
            parts.append("no-dumps")      # dumps do not affect the ELF
        return ",".join(parts) if parts else "default"


def compiler_revision() -> str:
    """Digest of the code-affecting files (not the whole tree)."""
    digest = hashlib.sha256()
    for rel in _revision_files():
        path = ROOT / rel
        if path.is_file():
            digest.update(rel.encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def _load_runtime_build():
    import importlib.util
    path = ROOT / "a100c" / "runtime" / "build.py"
    spec = importlib.util.spec_from_file_location("a100c_runtime_build", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@dataclass
class _Artifact:
    executable: Path
    arguments: Tuple[str, ...] = ("--bundle", "{bundle}", "--threads",
                                  "{threads}")
    provenance: str = ""
    identity: str = ""
    cache_hit: bool = False
    sha256: str = ""
    compile_ms: int = 0
    stage_stats: Dict[str, object] = field(default_factory=dict)


class Compiler:
    """The compile_case protocol target (a100_support/native_device)."""

    def __init__(self, target: Optional[TargetModel] = None,
                 options: Optional[CompileOptions] = None):
        self.target = target or DEFAULT_TARGET
        self.options = options or CompileOptions()
        self.cache_dir = Path(self.options.cache_dir) if self.options.cache_dir \
            else ROOT / "a100c" / "cache"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._runtime = _load_runtime_build()
        self.compile_count = 0
        self.cache_hits = 0

    # -- public protocol -------------------------------------------------------
    def compile_case(self, case: dict) -> _Artifact:
        """Compile one case payload to a cached native executable.

        Idempotent per artifact identity: a second call for the same identity
        is a cache lookup (no toolchain invocation).
        """
        started = time.monotonic()
        key_material = self._identity(case)
        entry = self.cache_dir / key_material["key"]
        marker = entry / "artifact.json"
        executable = entry / "operator_exec"
        if marker.is_file() and executable.is_file():
            meta = json.loads(marker.read_text())
            self.cache_hits += 1
            return _Artifact(executable=executable,
                             provenance=meta["provenance"],
                             identity=meta["identity"], cache_hit=True,
                             sha256=meta["sha256"],
                             stage_stats=meta.get("stages", {}))
        self.compile_count += 1
        entry.mkdir(parents=True, exist_ok=True)
        stages = self._compile_into(case, entry, key_material)
        elapsed = int((time.monotonic() - started) * 1000)
        meta = {"identity": key_material["specialization"],
                "key": key_material["key"],
                "provenance": f"a100c/{compiler_revision()}",
                "sha256": _sha256_file(executable),
                "stages": stages, "compile_ms": elapsed}
        marker.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
        return _Artifact(executable=executable,
                         provenance=meta["provenance"],
                         identity=meta["identity"], cache_hit=False,
                         sha256=meta["sha256"], compile_ms=elapsed,
                         stage_stats=stages)

    # -- identity ------------------------------------------------------------------
    def _identity(self, case: dict) -> Dict[str, str]:
        src = self._load_source(case)
        spec = fe_spec.specialize(src, case)
        layout = binding_mod.argument_layout(case, spec)
        key = hashlib.sha256(
            "a100c-artifact/1\n".encode()
            + f"specialization={spec.identity}\n".encode()
            + f"revision={compiler_revision()}\n".encode()
            + f"target={self.target.model_version}\n".encode()
            + f"options={self.options.identity_part()}\n".encode()
            + f"layout={layout.digest}\n".encode()
            + f"abi={self.target.abi}\n".encode()
            + f"build={self._runtime.build_identity()}\n".encode()
        ).hexdigest()
        return {"key": key, "specialization": spec.identity,
                "layout": layout.digest}

    # -- the pipeline -----------------------------------------------------------------
    def _load_source(self, case: dict):
        kernel = case.get("kernel")
        path = None
        # unwrap the kernel wrapper chain: a bare @triton.jit hands the
        # raw function (its __code__ names the operator file); an
        # @triton.autotune operator hands an Autotuner whose .fn is the
        # JITFunction whose .fn is the raw function -- ONE unwrap level
        # never reached the source, so the 11 autotune operators could
        # not load their compile unit at all (the T024 'case' class).
        # The chosen config is the specialization's deterministic pick
        # (frontend.specialize.chosen_autotune_config: the FIRST declared
        # config; correctness-neutral, part of the identity, never
        # re-tuned per key), so the unwrap only needs the source file.
        fn = kernel
        for _ in range(8):
            code = getattr(fn, "__code__", None)
            if code is not None and code.co_filename:
                path = code.co_filename
                break
            nxt = getattr(fn, "fn", None)
            if nxt is None or nxt is fn:
                break
            fn = nxt
        if path is None:
            raise PipelineError(
                None, "case",
                "the case carries no kernel function with a source file; "
                "the AST frontend cannot load the compile unit")
        try:
            return fe_source.load_operator(path)
        except FrontendError as exc:
            raise PipelineError(f"{exc.path}:{exc.line}:{exc.col}",
                                exc.construct, exc.message) from None

    def _link_with_selector(self, asm_path, entry, tir_module, grid, layout, mir_module):
        build_dir = self.cache_dir / "build"
        obj, tools, assembled, invocations = self._runtime.assemble_operator(
            asm_path, build_dir=build_dir)
        selector_path = entry / "selector.c"
        selector_path.write_text(workload.native_selector(
            tir_module, grid, layout, mir_module.meta.get("worker_split", False)))
        selector, selector_invocations = self._runtime.compile_selector(selector_path, build_dir)
        info = self._runtime.link_operator(
            [obj, selector], entry / "operator_exec", build_dir=build_dir,
            extra_invocations=[*invocations, *selector_invocations])
        return info, tools, assembled

    def _compile_into(self, case: dict, entry: Path,
                      key_material: Dict[str, str]) -> Dict[str, object]:
        dumps = self.options.dumps
        src = self._load_source(case)
        # 1. specialization
        spec = fe_spec.specialize(src, case)
        # 2. TIR (frontend) + verification
        try:
            tir_module = lower_tir.lower(src, spec)
        except FrontendError as exc:
            raise PipelineError(f"{exc.path}:{exc.line}:{exc.col}",
                                exc.construct, exc.message) from None
        errors = tir.verify_module(tir_module)
        if errors:
            raise PipelineError(None, "tir-verifier", str(errors[0]))
        if dumps:
            (entry / "stage.tir.txt").write_text(tir_dump.dump_module(tir_module))
        # 3. grid model (provenance-checked, self-checked).  T039: a grid
        #    whose axes are individually untraceable but whose product is
        #    bundle-visible flattens to one product axis when the kernel's
        #    whole pid surface is the C-order linear index -- the TIR is
        #    then rewritten to program_id(0) before the MIR lowering
        try:
            grid = grid_mod.extract_grid(src, case, tir_module=tir_module)
        except GridError as exc:
            raise PipelineError(f"{exc.path}:{exc.line}:{exc.col}",
                                exc.construct, exc.message) from None
        if grid.linear_ndim:
            grid_mod.apply_linear_flattening(tir_module, grid.linear_ndim)
            errors = tir.verify_module(tir_module)
            if errors:
                raise PipelineError(
                    None, "tir-verifier-post-flatten", str(errors[0]))
        # 4. execution plan (work partition; the chunk plan is refined by the
        #    lowering from the TIR block form)
        plan = part_mod.ExecutionPlan()
        # 5. argument layout
        layout = binding_mod.argument_layout(case, spec)
        # 6. TIR -> MIR + verification
        options = LowerOptions(
            witness_drop_tail_predicates=self.options.witness_drop_tail_predicates,
            witness_drop_stage_barrier=self.options.witness_drop_stage_barrier,
            witness_drop_atomic_masks=self.options.witness_drop_atomic_masks,
            # the identity records these switches, so the compile must
            # honor them here too (the plain-driver path predated the
            # matrix pack switch and silently ignored it; W1 adds both)
            matrix_scalar_pack=self.options.matrix_scalar_pack,
            vmath_libm=self.options.vmath_libm,
            kept_axis_reduction=self.options.kept_axis_reduction,
            neutral_reduction_trim=self.options.neutral_reduction_trim,
            matrix_row_reuse=self.options.matrix_row_reuse,
            guarded_narrow_access=self.options.guarded_narrow_access,
            elementwise_width=self.options.elementwise_width,
            local_materialization=self.options.local_materialization,
            chunk_mask_split=self.options.chunk_mask_split,
            loop_const_hoist=self.options.loop_const_hoist,
            wide_lane_index=self.options.wide_lane_index)
        try:
            mir_module = vectorize.lower_to_mir(tir_module, plan, self.target,
                                                layout, grid, options)
        except VectorizeError as exc:
            raise PipelineError(exc.loc, exc.construct, exc.message) from None
        except vectorize.scalar_mod.ScalarLoweringError as exc:
            # a located scalar-core refusal surfacing through the vector
            # path (T012: the widened conversion matrix reaches deeper
            # before refusing)
            raise PipelineError(None, "scalar-lowering", str(exc)) from None
        from a100c.lower import matrix as matrix_verify
        errors = matrix_verify.verify_module(mir_module)
        if errors:
            raise PipelineError(None, "mir-verifier", str(errors[0]))
        # 6b. mir-optimize (the declared stage; the pass is opt-in --
        #     A100C_MIRPASS_PRED=on -- and the stage records the disabled
        #     state when off; the verifier runs only when the pass ran --
        #     the disabled stage mutates nothing)
        mir_opt_mod.run(mir_module, self.options)
        if self.options.mir_loop_predicate:
            errors = matrix_verify.verify_module(mir_module)
            if errors:
                raise PipelineError(None, "mir-verifier-post-mir-optimize",
                                    str(errors[0]))
        if dumps:
            (entry / "stage.plan.txt").write_text(
                json.dumps({"plan": plan.describe(),
                            "grid": grid.describe(),
                            "layout": layout.describe(),
                            "target": self.target.describe()}, indent=2,
                           sort_keys=True) + "\n")
            (entry / "stage.mir.lowered.txt").write_text(mir.dump_module(mir_module))
            if self.options.mir_loop_predicate:
                (entry / "stage.mir.optimized.txt").write_text(
                    mir.dump_module(mir_module))
        # 7. legalisation (contract: after it, everything is in the repertoire)
        report = legal_mod.legalize(mir_module)
        from a100c.lower import matrix as matrix_verify
        errors = matrix_verify.verify_module(mir_module)
        if errors:
            raise PipelineError(None, "mir-verifier-post-legalize",
                                str(errors[0]))
        # 8. selection (one generic matcher over the repertoire table)
        try:
            selection = select_mod.select(mir_module)
        except select_mod.SelectionError as exc:
            raise PipelineError(exc.loc, exc.construct, exc.message) from None
        if dumps:
            (entry / "stage.mir.legalized.txt").write_text(mir.dump_module(mir_module))
        # 9. allocation (interference + spill/split against the budget)
        try:
            allocation = alloc_mod.allocate(
                mir_module, self.target,
                arg_coalesce=self.options.arg_coalesce,
                loop_base_slot=self.options.loop_base_slot)
        except alloc_mod.AllocationError as exc:
            raise PipelineError(exc.loc, "allocation", exc.message) from None
        # 9b. stabilize the op indices after allocation: the allocator
        # INSERTS ops (remat sconsts, sreloads, spill pairs) whose index
        # is -1, and pre-existing indices are not unique across the
        # module's build history -- the emitter's [opN] annotations and
        # the profiling manifest's pc->MIR join need one unique
        # sequential id per op.  Renumber now (dump order == index) and
        # re-key the selection dict by OBJECT IDENTITY (it was keyed by
        # the pre-allocation indices, which the renumber invalidates).
        _sel_by_id = {}
        for fn in mir_module.functions:
            for b in fn.blocks:
                for op in b.ops:
                    sel = selection.get(op.index)
                    if sel is not None and id(op) not in _sel_by_id:
                        _sel_by_id[id(op)] = sel
        mir_module.renumber()
        selection = {}
        for fn in mir_module.functions:
            for b in fn.blocks:
                for op in b.ops:
                    sel = _sel_by_id.get(id(op))
                    if sel is not None:
                        selection[op.index] = sel
        if dumps:
            (entry / "stage.mir.allocated.txt").write_text(
                mir.dump_module(mir_module)
                + "\n// allocation: " + json.dumps(allocation.describe(),
                                                   sort_keys=True) + "\n")
        # 10. emission (complete program-level assembly).  T030: an
        #     emission refusal is located (construct + source position) --
        #     surfaced as a PipelineError so the census counts it as a
        #     located refusal, never as an unclassified crash
        header = [
            f"# a100c emitted program: {tir_module.name}",
            f"# source: {src.rel_path}",
            f"# specialization identity: {spec.identity}",
            f"# compiler revision: {compiler_revision()}",
            f"# target model: {self.target.model_version} "
            f"(VLEN={self.target.vlen_bits}, file="
            f"{self.target.vector_file_bytes}B)",
            f"# options: {self.options.identity_part()}",
            f"# argument layout: {layout.digest}",
            "# every instruction below traces to a selected MIR op: "
            "[opN] carries the source location",
        ]
        try:
            program = emit_mod.emit_assembly(
                mir_module, allocation, self.target,
                workspace=(plan.workspace_private,
                           plan.workspace_shared),
                selection=selection, header=header,
                branch_fuse=self.options.branch_fuse,
                edge_reload_defer=self.options.edge_reload_defer,
                imm_fold=self.options.imm_fold,
                vsl_deaddst=self.options.vsetvli_dead_dst_dedup)
        except emit_mod.EmissionError as exc:
            raise PipelineError(exc.loc, f"emission:{exc.construct}",
                                exc.message) from None
        asm_path = entry / "program.S"
        asm_path.write_text(program.text)
        # 11. cross as + ld + precompiled runtime -> ELF
        info, tools, assembled = self._link_with_selector(
            asm_path, entry, tir_module, grid, layout, mir_module)
        stages = {
            "specialization": spec.identity,
            "tir_ops": sum(1 for fn in tir_module.functions
                           for st in fn.body.statements if isinstance(st, tir.Op)),
            "grid": grid.describe(),
            "mir-optimize": mir_module.meta.get("mir_passes", {}),
            "legalize": report.describe(),
            "selection": mir_module.meta.get("selection", {}),
            "allocation": allocation.stats,
            "emission": program.stats,
            "address_trees": mir_module.meta.get("address_trees", []),
            "witness": mir_module.meta.get("witness", "default"),
            "matrix_segments": mir_module.meta.get("matrix_segments", []),
            "matrix_staging_offset":
                mir_module.meta.get("matrix_staging_offset"),
            "toolchain": {
                "as": str(tools["as"]),
                "ld": str(tools["gcc"]),
                "invocations": [" ".join(str(p) for p in cmd)
                                for cmd in info["invocations"]],
            },
        }
        if dumps:
            (entry / "stage.selection.txt").write_text(
                json.dumps({"mnemonics": selection_mnemonics(selection),
                            "per_op": {str(idx): s.mnemonic
                                       for idx, s in sorted(selection.items())}},
                           indent=2) + "\n")
        return stages


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def selection_mnemonics(selection: Dict[int, "select_mod.Selected"]) -> List[str]:
    return sorted({s.mnemonic for s in selection.values()})


def make_compiler() -> Compiler:
    """The factory shim: A100_COMPILER_FACTORY=a100c.driver:make_compiler."""
    return Compiler()
