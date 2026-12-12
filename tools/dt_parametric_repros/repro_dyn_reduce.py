"""Reductions over a runtime-length span: plain parameter vs record field."""
from __future__ import annotations
import os, sys, time
from pathlib import Path
ROOT = Path(os.environ.get("TURING_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))); sys.path.insert(0, str(ROOT))
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa  # noqa: E402
from src.compiler.extraction_contract import ExtractionContract  # noqa: E402
from src.common.dt_system import dt_controller as dc  # noqa: E402
from src.common.tensors.abstraction import AbstractTensor  # noqa: E402
from src.common.tensors.accelerator_backends.c_backend_llvm_ssa import c_backend_repository_ssa_reference  # noqa: E402
sys.path.insert(0, str(ROOT / "examples")); import llvm_dt_system as dts  # noqa: E402
FORM = os.environ.get("FORM", "plain")
EXPR = {
    "plain": "float(v.min().item()) + float(v.any().item())",
    "sum": "float(v.sum().item())",
    "min": "float(v.min().item())",
    "max": "float(v.max().item())",
    "any": "1.0 if bool(v.any().item()) else 0.0",
    "masked": "float(AbstractTensor.where(v > 0.0, v * 2.0, AbstractTensor.ones_like(v) * x).min().item())",
    "field": "float(m.pub_exchange_time.min().item())",
    "fieldsum": "float(m.pub_exchange_time.sum().item())",
    "maskedsum": "float(AbstractTensor.where(v > 0.0, v * 2.0, AbstractTensor.ones_like(v) * x).sum().item())",
    "prodmin": "float((v * 2.0).min().item())",
    "prodsum": "float((v * 2.0).sum().item())",
    "prodany": "1.0 if bool((v * 2.0).any().item()) else 0.0",
    "fscale": "float((m.pub_contract * 2.0).min().item())",
    "fprod": "float((m.pub_contract * m.pub_exchange_time_present).min().item())",
    "fcmp": "float(((m.pub_contract == 1.0) * 1.0).min().item())",
    "fmaskmin": "float(((m.pub_contract == 1.0) * m.pub_exchange_time_present).min().item())",
    "vcmp": "float(((v == 1.0) * 1.0).min().item())",
    "vmask": "float(((v == 1.0) * v).min().item())",
    "wheremin": "float(AbstractTensor.where(v > 1.0, v * 2.0, AbstractTensor.ones_like(v) * x).min().item())",
    "fwheremin": "float(AbstractTensor.where((m.pub_contract == 1.0) * m.pub_exchange_time_present, m.pub_exchange_time * 0.5, AbstractTensor.ones_like(m.pub_exchange_time) * x).min().item())",
    "onesmin": "float(AbstractTensor.ones_like(v).min().item())",
    "onesxmin": "float((AbstractTensor.ones_like(v) * x).min().item())",
    "where2": "float(AbstractTensor.where(v > 1.0, v * 2.0, v).min().item())",
    "absmin": "float(v.abs().min().item())",
    "fieldmask": "float(((m.pub_contract == 1.0) * m.pub_exchange_time_present).any().item())",
    "cmpany": "1.0 if bool((m.pub_contract == 1.0).any().item()) else 0.0",
    "vcmpany": "1.0 if bool((v == 1.0).any().item()) else 0.0",
    "cmpall": "1.0 if bool((m.pub_contract == 1.0).all().item()) else 0.0",
    "elim1": "float(AbstractTensor.where(m.error_present[0:1] * m.error_present[1:2] * m.error_channels[0:1].isfinite() * m.error_channels[1:2].isfinite() * (m.error_channels[0:1] > 0.0) * (m.error_channels[1:2] > 0.0), x * m.error_channels[0:1] / AbstractTensor.where(m.error_channels[1:2] > 0.0, m.error_channels[1:2], AbstractTensor.ones_like(m.error_channels[1:2])), AbstractTensor.zeros_like(m.error_channels[0:1])).item())",
    "elim2": "float(AbstractTensor.where(m.error_present[0:1] * m.error_present[1:2], m.error_channels[0:1], AbstractTensor.zeros_like(m.error_channels[0:1])).item())",
    "elim3": "float((m.error_present[0:1] * m.error_present[1:2] * (m.error_channels[0:1] > 0.0)).item())",
    "elimit": "elimit(m, x)[0]",
    "elimitp": "elimit(m, x)[1]",
    "energy": "float((m.error_present[0:1] * m.error_present[1:2] * m.error_channels[0:1].isfinite() * m.error_channels[1:2].isfinite() * (m.error_channels[0:1] > 0.0) * (m.error_channels[1:2] > 0.0)).item())",
    "epres": "float((m.error_present[0:1] * m.error_present[1:2]).item())",
    "efin": "float((m.error_present[0:1] * m.error_channels[0:1].isfinite()).item())",
    "egt": "float((m.error_present[0:1] * (m.error_channels[0:1] > 0.0)).item())",
    "real": "_energy_time_limit(m, targets)[0]",
    "realp": "_energy_time_limit(m, targets)[1]",
}[FORM]
import inspect as _inspect
import src.common.dt_system.dt_controller as _dcm
import src.common.dt_system.error_channels as _ech
REAL_SOURCE = (f"ENERGY_J = {int(_ech.ENERGY_J)}\nPOWER_W = {int(_ech.POWER_W)}\n\n\n"
               + _inspect.getsource(_dcm._energy_time_limit))
SOURCE = dts.state_source((), 0) + REAL_SOURCE + f"""
from src.common.tensors.abstraction import AbstractTensor
from src.common.dt_system.dt_controller import Metrics, Targets


def elimit(metrics, fraction: float):
    if int(metrics.pub_exchange_time.shape[0]) > 0:
        return 0.0, 0.0
    energy = metrics.error_channels[0:1]
    power = metrics.error_channels[1:2]
    present = (metrics.error_present[0:1] * metrics.error_present[1:2]
               * energy.isfinite() * power.isfinite() * (energy > 0.0) * (power > 0.0))
    safe_power = AbstractTensor.where(power > 0.0, power, AbstractTensor.ones_like(power))
    limit = AbstractTensor.where(
        present, float(fraction) * energy / safe_power, AbstractTensor.zeros_like(energy))
    return float(limit.item()), float(present.item())


def root(v, m, {"targets, " if FORM.startswith("real") else ""}x: float):
    return {EXPR}
"""
def _install_where_spy():
    if not os.environ.get("WSPY"):
        return
    import src.compiler.tensor_ssa_lowering as tsl
    orig_sel = tsl._shared_select_geometry
    orig_ev = tsl._dynamic_tensor_geometry_evidence
    def sel(module, function, operands, *, pending=()):
        r = orig_sel(module, function, operands, pending=pending)
        def traced(o):
            import sys as _s
            code = orig_ev.__code__
            last = {}
            def tr(frame, event, arg):
                if frame.f_code is code:
                    if event == "return":
                        last["ret"] = frame.f_lineno
                    return tr
                return None
            old = _s.gettrace(); _s.settrace(tr)
            try:
                r = orig_ev(module, function, int(o.id), pending=pending)
            finally:
                _s.settrace(old)
            if r is None:
                print("WSPY   ev-none", int(o.id), "returned at line", last.get("ret"), flush=True)
                if last.get("ret", 0) > 4870:
                    from src.compiler.concordance_declarations import TENSOR_METADATA_CALL_BINDING
                    from src.compiler.ssa_record_return_state import function_scope_of
                    bk = tsl.identity_book(module)
                    for row in bk.page(TENSOR_METADATA_CALL_BINDING).rows():
                        if row[4] != function.name:
                            continue
                        ref = bk.latest_ref(TENSOR_METADATA_CALL_BINDING, row)
                        pairs = tuple(zip(*bk.page(ref.page).cell(ref.row, ref.column), strict=True))
                        caller = module.functions.get(str(row[1]))
                        blk = caller.blocks.get(str(row[2])) if caller else None
                        calls = [i for i in (blk.instrs if blk else []) if i.op == "Call" and i.attributes.get("callee") == function.name]
                        live = [] if not calls else [(int(a.id), int(f.id)) for a, f in zip(calls[0].args, function.args)]
                        print("WSPY    row", str(row).replace("2305843010213","~")[:160], "calls", [int(c.res.id) if c.res is not None else None for c in calls],
                              "nargs", [len(c.args) for c in calls], "nformals", len(function.args),
                              "pairs-missing", [str(pp).replace("2305843010213","~") for pp in pairs if pp not in live][:4], flush=True)
            return r
        ev = [traced(o) for o in operands]
        print("WSPY select", function.name, [int(o.id) for o in operands], "->", None if r is None else [int(v.id) for v in r[0]],
              "ev", [None if e is None else [int(v.id) for v in e[0]] for e in ev], flush=True)
        table = module.tensor_tables.get(function.name)
        for o in operands:
            d = None if table is None else table.by_id(int(o.id))
            ids = None if d is None else (d.shape_value_id, d.rank_value_id, d.element_count_value_id)
            formals = [int(a.id) for a in function.args]
            print("WSPY  op", int(o.id), "state", None if d is None else d.metadata_state, "ids", ids,
                  "formal?", int(o.id) in formals, "ids-formal", None if ids is None else [i in formals for i in ids], flush=True)
            from src.compiler.concordance_declarations import CONTROL_VALUE_BINDING
            from src.compiler.ssa_record_return_state import function_scope_of, posted_ssa_value_fact
            bk = tsl.identity_book(module)
            ref = bk.latest_ref(CONTROL_VALUE_BINDING, (function_scope_of(function), int(o.id)))
            b = None if ref is None else bk.page(ref.page).cell(ref.row, ref.column)
            print("WSPY   binding", repr(b)[:260], "fact", repr(posted_ssa_value_fact(function, int(o.id), book=bk))[:200], flush=True)
        return r
    tsl._shared_select_geometry = sel

def _install_lcs_spy():
    if not os.environ.get("LCSSPY"):
        return
    import src.compiler.precompile_to_ssa as pts
    orig = pts.lower_control_sections_to_ssa
    want = {int(x) for x in os.environ["LCSSPY"].split(",")}
    def spy(control, *a, **k):
        from src.compiler.identity_concordance import current_identity_book
        from src.compiler.concordance_declarations import CANONICAL_VALUE, VALUE_TYPE_ABI, INGESTION_VALUE
        bk = current_identity_book(); lrs = k.get("lexical_read_scope")
        print("LCS", k.get("control_name"), "lrs", repr(lrs)[:80], flush=True)
        for pg in (CANONICAL_VALUE, INGESTION_VALUE, VALUE_TYPE_ABI):
            for v in want:
                if lrs is None: continue
                ref = bk.latest_ref(pg, (tuple(lrs), v))
                if ref is not None:
                    print("LCS  ", pg.name, v, "->", repr(bk.page(pg.name).cell(ref.row, ref.column))[:600], flush=True)
        return orig(control, *a, **k)
    pts.lower_control_sections_to_ssa = spy

def _install_pub_spy():
    if not os.environ.get("PUBSPY"):
        return
    import src.compiler.tensor_ssa_lowering as tsl
    orig = tsl.publish_computed_region_result_metadata
    fname, vid = os.environ["PUBSPY"].split(":")
    def spy(module, *a, **k):
        tt = module.tensor_tables.get(fname)
        d = None if tt is None else tt.by_id(int(vid))
        fn = module.functions.get(fname)
        rets = [] if fn is None else [int(x.id) for b in fn.blocks.values() for i in b.instrs if i.op == "Ret" for x in i.args]
        print("PUB before", repr(d)[:500], "ret", rets, flush=True)
        r = orig(module, *a, **k)
        rets = [] if fn is None else [int(x.id) for b in fn.blocks.values() for i in b.instrs if i.op == "Ret" for x in i.args]
        print("PUB after ret", rets, flush=True)
        return r
    tsl.publish_computed_region_result_metadata = spy

def _install_mint_trace():
    if not os.environ.get("MINTTRACE"):
        return
    import traceback
    from src.compiler.identity_concordance import IdentityBook
    want = int(os.environ["MINTTRACE"])
    orig = IdentityBook.post
    seen = set()
    def post(self, page, row, *a, **k):
        name = getattr(page, "name", page)
        if (isinstance(row, tuple) and len(row) == 2 and row[1] == want
                and name in ("ssa_value", "ssa_constant_materialization") and name not in seen):
            seen.add(name)
            print("MT", name, repr(a[0])[:160] if a else "", flush=True)
            for line in traceback.format_stack(limit=14)[:-1]:
                print("MT  ", line.strip().splitlines()[0][:200], flush=True)
        if (isinstance(row, tuple) and len(row) == 4 and row[3] == want
                and name == "ssa_constant_materialization" and "cm" not in seen):
            seen.add("cm")
            print("MT cm", repr(a[0])[:160] if a else "", flush=True)
            for line in traceback.format_stack(limit=14)[:-1]:
                print("MT  ", line.strip().splitlines()[0][:200], flush=True)
        if os.environ.get("ABITRACE") and name == "value_type_abi" and "abi" not in seen and a:
            arms = getattr(a[0], "physical_alternatives", ())
            if arms and any(k0 == "program_abi_parameter" for k0, *_ in (arms[0].storage_identity or ()) if isinstance(k0, str)):
                seen.add("abi")
                print("MT abi", row, repr(arms[0])[:400], flush=True)
                for line in traceback.format_stack(limit=12)[:-1]:
                    print("MT  ", line.strip().splitlines()[0][:200], flush=True)
        return orig(self, page, row, *a, **k)
    IdentityBook.post = post

def main():
    _install_where_spy()
    _install_lcs_spy()
    _install_pub_spy()
    _install_mint_trace()
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import probe_findings; probe_findings.install()
    policy = dts.dt_system_contract("root", (), None, None)
    r = policy.program_abi.receipt()
    r["bindings"].append({"function": "root", "parameter": "m", "record": "Metrics"})
    r["values"] += [{"function": "root", "parameter": "v", "storage": "span", "dtype": "float64", "rank": 1,
                     "python_type": "src.common.tensors.abstraction.AbstractTensor"},
                    {"function": "root", "parameter": "x", "storage": "scalar", "dtype": "float64", "rank": 0,
                     "python_type": "builtins.float"}]
    policy = policy.with_program_abi(r); t0 = time.time()
    try:
        module, _o, _e = lower_ast_source_to_ssa(SOURCE, "root", name="dyn_reduce", extraction_contract=policy, runtime_closure_only=True,
                                python_bindings={"AbstractTensor": AbstractTensor, "Metrics": dc.Metrics, "Targets": dc.Targets},
                                tensor_ssa_reference=c_backend_repository_ssa_reference())
        print(f"LOWERED in {time.time()-t0:.2f}s", flush=True)
        if os.environ.get("DUMP"):
            for fname in sorted(module.functions):
                if not fname.startswith("dyn_reduce"):
                    continue
                fn = module.functions[fname]
                print("FN", fname, "args", [(a.id, a.dtype) for a in fn.args])
                if os.environ.get("DUMP") == "2":
                    from src.compiler.identity_concordance import current_identity_book
                    from src.compiler.concordance_declarations import CONTROL_VALUE_BINDING
                    from src.compiler.ssa_record_return_state import function_scope_of
                    bk = getattr(module, "identity_book", None) or current_identity_book()
                    for a in fn.args:
                        acct = {k: v for k, v in dict(a.accounting or {}).items() if "abi" in k or "record" in k}
                        b = bk.page(CONTROL_VALUE_BINDING).latest((function_scope_of(fn), int(a.id)))
                        print("   ARG", a.id, acct, "binding", repr(b)[:200])
                for blk in fn.blocks.values():
                    for ins in blk.instrs:
                        at = ins.attributes or {}
                        print("   ", ins.res.id if ins.res is not None else None, "=", ins.op, [a.id for a in ins.args], at.get("callee", ""), at.get("values", at.get("value", "")))
        return 0
    except Exception as error:  # noqa: BLE001
        if os.environ.get('TB_ON'):
            import traceback; traceback.print_exc()
        if os.environ.get("DUMPFAIL"):
            import src.compiler.identity_concordance as _ic
            m = getattr(error, "module", None)
        if os.environ.get("BOOKIDS"):
            from src.compiler.identity_concordance import current_identity_book
            from src.compiler.concordance_declarations import CANONICAL_VALUE, VALUE_TYPE_ABI, INGESTION_VALUE
            bk = current_identity_book()
            want = {int(x) for x in os.environ["BOOKIDS"].split(",")}
            for pg in (CANONICAL_VALUE, INGESTION_VALUE, VALUE_TYPE_ABI):
                page = bk.pages.get(pg.name)
                if page is None: continue
                for row in page.rows():
                    if isinstance(row, tuple) and len(row) == 2 and isinstance(row[1], int) and row[1] in want:
                        print("BOOK", pg.name, repr(row)[:120], "->", repr(page.latest(row))[:500])
        if os.environ.get("DUMPFAIL"):
            import gc
            from src.transmogrifier.ssa import Function as _F
            seen = set()
            for o in gc.get_objects():
                if isinstance(o, _F) and o.name.startswith(os.environ.get("DUMPFN", "dyn_reduce__root")) and o.name not in seen:
                    seen.add(o.name)
                    print("FN", o.name, "args", [int(a.id) for a in o.args])
                    if os.environ.get("ACCT"):
                        for a in o.args:
                            acct = {k: v for k, v in dict(a.accounting or {}).items() if "extent" in k or "tensor_" in k}
                            print("   ARG", int(a.id), acct)
                    for blk in o.blocks.values():
                        for ins in blk.instrs:
                            if ins.op in ("Const",):
                                continue
                            print("   ", ins.res.id if ins.res is not None else None, "=", ins.op, [a.id for a in ins.args], (ins.attributes or {}).get("callee", ""))
                            if os.environ.get("DUMPATTR") and ins.res is not None and str(int(ins.res.id)) in os.environ["DUMPATTR"].split(","):
                                print("      ATTR", {k: (repr(v)[:200]) for k, v in dict(ins.attributes or {}).items()})
                                from src.compiler.identity_concordance import current_identity_book
                                from src.compiler.concordance_declarations import CONTROL_VALUE_BINDING
                                from src.compiler.ssa_record_return_state import function_scope_of
                                import gc as _gc
                                from src.compiler.identity_concordance import IdentityBook as _IB
                                _books = [b for b in _gc.get_objects() if isinstance(b, _IB) and "source_tensor_shape_dimension" in b.pages]
                                bk = _books[-1] if _books else current_identity_book(); sc = function_scope_of(o)
                                print("      BOOKS", len(_books))
                                src_cell = (ins.attributes or {}).get("source_shape_dimension_cell")
                                if src_cell is not None:
                                    fact = bk.pages[getattr(src_cell.page, "name", src_cell.page)].cell(src_cell.row, src_cell.column)
                                    print("      SHAPEFACT", repr(fact)[:400])
                                    for gid in (int(fact[0].row[1]), int(src_cell.row[1])):
                                        r = bk.latest_ref(CONTROL_VALUE_BINDING, (sc, gid))
                                        print("      BIND", gid, None if r is None else repr(bk.page(CONTROL_VALUE_BINDING).cell(r.row, r.column))[:300])
                                        from src.compiler.identity_concordance import _canonical_identity_base
                                        from src.compiler.concordance_declarations import CANONICAL_VALUE as _CV
                                        if r is not None:
                                            for cz, _s in bk.edges_into(r):
                                                print("        CAUSE", repr(cz)[:220], "base=", repr(_canonical_identity_base(bk, cz))[:160] if cz.page == _CV else "")
                                    for lab, a in (("authored", fact[0]), ("result", bk.latest_ref(_CV, src_cell.row))):
                                        print("      ", lab, repr(a)[:220], "base=", repr(_canonical_identity_base(bk, a))[:160] if a is not None else None)
        if os.environ.get("MDPAGES"):
            import gc
            from src.compiler.identity_concordance import IdentityBook
            for bk in [o for o in gc.get_objects() if isinstance(o, IdentityBook)]:
                for name in os.environ["MDPAGES"].split(","):
                    page = bk.pages.get(name)
                    if page is None: continue
                    for row in page.rows():
                        if any("dyn_reduce__root" in str(x) for x in row):
                            print("MD", name, repr(row)[-120:], "->", repr(page.latest(row))[:300])
        if os.environ.get("TTAB"):
            import gc
            fname, vid = os.environ["TTAB"].split(":")
            for o in gc.get_objects():
                tt = getattr(o, "tensor_tables", None)
                if isinstance(tt, dict) and hasattr(o, "functions") and fname in getattr(o, "functions", {}):
                    if fname not in tt:
                        print("TTAB no table; tables", sorted(tt)[:20]); continue
                    d = tt[fname].by_id(int(vid))
                    print("TTAB", fname, vid, repr(d)[:600])
                    fn = o.functions.get(fname)
                    if fn is not None:
                        rets = [i for b in fn.blocks.values() for i in b.instrs if i.op == "Ret"]
                        print("TTAB ret", [int(a.id) for r in rets for a in r.args], "meta", {k: v for k, v in (fn.metadata or {}).items() if "output" in k or "integral" in k})
        if os.environ.get("BOOKVAL"):
            import gc
            from src.compiler.identity_concordance import IdentityBook
            want = {int(x) for x in os.environ["BOOKVAL"].split(",")}
            for bk in [o for o in gc.get_objects() if isinstance(o, IdentityBook)]:
                for name, page in bk.pages.items():
                    for row in page.rows():
                        if isinstance(row, tuple) and any(type(x) is int and x in want for x in row):
                            ref = bk.latest_ref(page.declaration if hasattr(page, "declaration") else name, row) if False else None
                            try:
                                from src.compiler.identity_concordance import Ref
                                cols = len(page.cells(row)) if hasattr(page, "cells") else None
                            except Exception:
                                cols = None
                            print("BV", name, repr(row)[-90:], "->", repr(page.latest(row))[:260])
                            try:
                                from src.compiler.identity_concordance import Ref
                                r = Ref(page.declaration if hasattr(page, "declaration") else bk.latest_ref(next(d for d in [] ), row), row, 0) if False else None
                                decl = next((d for d in __import__("src.compiler.concordance_declarations", fromlist=["x"]).__dict__.values() if getattr(d, "name", None) == name and hasattr(d, "fields")), None)
                                r = bk.latest_ref(decl, row)
                                print("BV   causes", sorted(f"{c.page}:{repr(c.row)[-60:]}@{c.column}" for c, _ in bk.edges_into(r))[:12])
                            except Exception as e:
                                print("BV   causes ?", type(e).__name__, str(e)[:80])
        print(f"FAILED after {time.time()-t0:.2f}s: {type(error).__name__}: {str(error)[:1500]}", flush=True); return 1
if __name__ == "__main__":
    raise SystemExit(main())
