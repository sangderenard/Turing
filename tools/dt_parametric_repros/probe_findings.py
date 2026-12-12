import os
def install():
    if not os.environ.get("FINDSPY"):
        return
    import src.compiler.identity_concordance as icm
    from src.compiler.identity_concordance import identity_book
    cls = None
    for name in dir(icm):
        obj = getattr(icm, name)
        if isinstance(obj, type) and hasattr(obj, "_tensor_elementwise_extent_binding_findings"):
            cls = obj; break
    orig_e = cls._tensor_elementwise_extent_binding_findings
    orig_c = cls._tensor_metadata_call_binding_findings
    def spy_e(module):
        from src.compiler.concordance_declarations import TENSOR_ELEMENTWISE_EXTENT_BINDING
        from src.compiler.tensor_ssa_lowering import _dynamic_tensor_geometry_evidence, _elementwise_extent_execution
        from src.compiler.ssa_record_return_state import ssa_value_identity_cell
        found = orig_e(module)
        book = identity_book(module)
        page = book.page(TENSOR_ELEMENTWISE_EXTENT_BINDING)
        for f in found:
            for row in page.rows():
                if row[1] == f.function if hasattr(f, "function") else False:
                    pass
            for row in page.rows():
                if str(row[1]).endswith("region_1"):
                    ref = book.latest_ref(TENSOR_ELEMENTWISE_EXTENT_BINDING, row)
                    fact = page.cell(ref.row, ref.column)
                    fn = module.functions[str(row[1])]
                    table = module.tensor_tables.get(fn.name)
                    print("ESPY row", row[1:], "fact", fact)
                    print("ESPY src", None if table is None else table.by_id(fact[1]))
                    print("ESPY res", None if table is None else table.by_id(row[2]))
                    print("ESPY args", [int(a.id) for a in fn.args])
                    causes = {c for c, _ in book.edges_into(ref)}
                    print("ESPY causes", sorted(repr(c)[:90] for c in causes))
                    ev = _dynamic_tensor_geometry_evidence(module, fn, fact[1])
                    print("ESPY evidence", None if ev is None else ([int(v.id) for v in ev[0]], [repr(c)[:90] for c in ev[1]]))
                    ins = [i for b in fn.blocks.values() for i in b.instrs if i.res is not None and int(i.res.id) == row[2]]
                    ex = _elementwise_extent_execution(module, fn, ins[0], fact, book=book) if len(ins) == 1 else "noins"
                    print("ESPY exec", ex)
                    for vid in (fact[1], row[2], *fact[-3:]):
                        c = ssa_value_identity_cell(fn, vid, book=book)
                        print("ESPY cell", vid, repr(c)[:90], c in causes)
            break
        return found
    def spy_c(module):
        from src.compiler.concordance_declarations import TENSOR_METADATA_CALL_BINDING, SSA_VALUE
        found = orig_c(module)
        if found:
            book = identity_book(module)
            page = book.page(TENSOR_METADATA_CALL_BINDING)
            for row in page.rows():
                if str(row[4]).endswith("region_3"):
                    cell = book.latest_ref(TENSOR_METADATA_CALL_BINDING, row)
                    fact = page.cell(cell.row, cell.column)
                    caller = module.functions[str(row[1])]; callee = module.functions[str(row[4])]
                    call = [i for b in caller.blocks.values() for i in b.instrs if i.res is not None and int(i.res.id) == row[3]]
                    print("CSPY fact", fact, "col", cell.column)
                    print("CSPY live", [(int(a.id), int(f.id)) for a, f in zip(call[0].args, callee.args)] if call else None, len(call[0].args) if call else None, len(callee.args))
                    from src.compiler.identity_concordance import Ref
                    for col in range(cell.column + 1):
                        r = Ref(TENSOR_METADATA_CALL_BINDING, row, col)
                        cs = {c for c, _ in book.edges_into(r)}
                        print("CSPY col", col, page.cell(row, col))
                        print("CSPY   causes", sorted(f"{c.page}:{c.row[-1] if isinstance(c.row, tuple) else c.row}@{c.column}" for c in cs))
        return found
    cls._tensor_elementwise_extent_binding_findings = staticmethod(spy_e)
    cls._tensor_metadata_call_binding_findings = staticmethod(spy_c)
