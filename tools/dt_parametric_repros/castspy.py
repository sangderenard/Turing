"""Wrap the cast fact readers to print what the dynamic-cast proof sees."""
import sys, runpy, os
sys.path.insert(0, os.environ.get("TURING_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
import src.compiler.ssa_record_return_state as tsl
_cf, _cc = tsl.posted_ssa_value_fact, tsl.ssa_value_identity_cell
def cf(fn, vid, *, book):
    r = _cf(fn, vid, book=book)
    print("CASTFACT", getattr(fn, "name", fn), vid, repr(r)[:300], flush=True)
    return r
def cc(fn, vid, *, book):
    r = _cc(fn, vid, book=book)
    print("CASTCELL", getattr(fn, "name", fn), vid, repr(r)[:200], flush=True)
    return r
import traceback
def _in_cast():
    fr = traceback.extract_stack(limit=3)[0]
    return fr.name == "lower_tensor_calls_to_repository_ssa" and 16820 < fr.lineno < 16880
def cf2(fn, vid, **kw):
    r = _cf(fn, vid, **kw)
    fr = traceback.extract_stack(limit=2)[0]
    if fr.name == "enrich" and 7095 < fr.lineno < 7110 and "energy_time_limit" in str(getattr(fn, "name", "")):
        print("EDGESRC", getattr(fn, "name", fn), vid, repr(r)[:300], flush=True)
    if _in_cast(): print("CASTFACT", getattr(fn, "name", fn), vid, repr(r)[:300], flush=True)
    return r
def cc2(fn, vid, **kw):
    r = _cc(fn, vid, **kw)
    if _in_cast(): print("CASTCELL", getattr(fn, "name", fn), vid, repr(r)[:200], flush=True)
    return r
tsl.posted_ssa_value_fact, tsl.ssa_value_identity_cell = cf2, cc2
from src.compiler.identity_concordance import IdentityBook
_post = IdentityBook.post
WANT = int(os.environ.get("POSTID", "-1"))
def post(self, page, row, *a, **k):
    name = getattr(page, "name", page)
    if (name in ("ssa_value", "value_type_abi") and isinstance(row, tuple) and len(row) == 2
            and row[1] == WANT and os.environ.get("POSTFN", "energy_time_limit") in str(row[0])):
        st = k.get("stage")
        print("POST", name, row[0][-40:], repr(a[0])[:260] if a else "", "stage=", getattr(st, "name", st), "mode=", k.get("mode"), flush=True)
        for f in traceback.extract_stack(limit=7)[:-1]:
            print("   ", f.filename.split("\\")[-1], f.lineno, f.name, flush=True)
    return _post(self, page, row, *a, **k)
IdentityBook.post = post
import src.compiler.frame_identity_book as _fib
_fm = _fib._frame_mint
def _frame_mint(function, transform, cells, **kw):
    r = _fm(function, transform, cells, **kw)
    if int(r) == WANT:
        print("MINT", getattr(function, "name", function), getattr(transform, "name", transform), kw.get("dtype"), flush=True)
        for f in traceback.extract_stack(limit=8)[:-1]:
            print("   ", f.filename.split("\\")[-1], f.lineno, f.name, flush=True)
    return r
_fib._frame_mint = _frame_mint
import src.compiler.fortran_c_shell as _fcs
_fcs._frame_mint = _frame_mint
_pu = _fcs._post_unread_span_field_type_abi
def _pu2(function, value_id, record, parameter_name, field_name, field, demand, **kw):
    r = _pu(function, value_id, record, parameter_name, field_name, field, demand, **kw)
    if int(value_id) == WANT:
        from src.compiler.identity_concordance import current_identity_book as _cib
        _bk = _cib()
        _pg = _bk.pages.get("class_field_declaration")
        print("DECLROWS", [r for r in (_pg.rows() if _pg else ()) if "PieceState" in str(r)][:4], flush=True)
        _dp = _bk.pages.get("contract_demand")
        print("DEMANDROWS", [r for r in (_dp.rows() if _dp else ()) if "PieceState" in str(r) or "Metrics" in str(r)][:6], flush=True)
        print("UNREAD", parameter_name, field_name, sorted(dict(record).keys()), {k: v for k, v in dict(record).items() if k != "fields"}, "identity=", dict(record).get("identity"), "schema=", dict(record).get("source_record_view_schema"), "demand=", demand, "decl=", _fib._record_field_declaration_cell(record, field_name), "->", r, flush=True)
    return r
_fcs._post_unread_span_field_type_abi = _pu2
sys.argv = [sys.argv[1]]
try:
    runpy.run_path(sys.argv[0], run_name="__main__")
finally:
    if os.environ.get("FACTS"):
        import gc
        from src.transmogrifier.ssa import Function as _F
        from src.compiler.ssa_record_return_state import posted_ssa_value_fact as _pf
        from src.compiler.identity_concordance import IdentityBook as _IB
        books = [o for o in gc.get_objects() if isinstance(o, _IB)]
        fns = {}
        for o in gc.get_objects():
            if isinstance(o, _F):
                fns.setdefault(o.name, o)
        for spec in os.environ["FACTS"].split(";"):
            fname, vid = spec.rsplit(":", 1)
            for name, fn in fns.items():
                if name.endswith(fname):
                    for bk in books:
                        try:
                            f = _pf(fn, int(vid), book=bk)
                        except Exception as e:
                            f = repr(e)[:80]
                        if f is not None:
                            print("FACT", name, vid, f, flush=True)
                            break
    if os.environ.get("DUMPFN"):
        import gc
        from src.transmogrifier.ssa import Function as _F
        seen = set()
        for o in gc.get_objects():
            if isinstance(o, _F) and os.environ["DUMPFN"] in o.name and o.name not in seen:
                seen.add(o.name)
                print("FN", o.name, "args", [int(a.id) for a in o.args])
                for blk in o.blocks.values():
                    for ins in blk.instrs:
                        if ins.op == "Const": continue
                        at = ins.attributes or {}
                        print("   ", ins.res.id if ins.res is not None else None, "=", ins.op, [a.id for a in ins.args], at.get("callee", ""), at.get("operation", at.get("tensor_operation", "")))
