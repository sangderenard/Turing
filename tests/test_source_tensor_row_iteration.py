"""Resident tensor row indices retain their declared storage in source loops."""
import ast
from pathlib import Path

import pytest

from src.compiler import glsl_deployment_strategy as planner
from src.compiler.extraction_contract import ExtractionContract
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.identity_concordance import concordant_shape_transformation_state,shape_scope_of


class Observed(Exception):
    pass


@pytest.mark.parametrize("case",["comprehension","for","wrong-width","crossed","duplicate"])
def test_declared_matrix_row_projection_has_exact_scalar_width(monkeypatch,case):
    source="""def root(faces):
    selected = [b for a,b,c in faces]
    return selected[0]
"""
    if case=="for":
        source="""def root(faces):
    result = 0
    for a,b,c in faces:
        result = result + b
    return result
"""
    contract=ExtractionContract(Path(__file__).resolve().parents[1]/"extraction_contracts/program_extraction.yaml").with_program_abi({
        "records":{},"bindings":[],"values":[{"function":"root","parameter":"faces","storage":"span",
            "dtype":"int32","rank":2,"shape":[4,2 if case=="wrong-width" else 3],
            "python_type":"src.common.tensors.abstraction.AbstractTensor"}]})
    original=planner._publish_exact_zip_loop_target_descriptors
    def observe(graph):
        loops=[data for _,data in graph.G.nodes(data=True)
               if isinstance(data.get("expr_obj"),(ast.For,ast.comprehension))
               and isinstance(data["expr_obj"].target,ast.Tuple)]
        if not loops:return original(graph)
        loop,=loops
        bindings=loop["attributes"]["loop_target_bindings"]
        before=dict(bindings)
        if case=="crossed":bindings["a"],bindings["b"]=bindings["b"],bindings["a"]
        if case=="duplicate":bindings["b"]=bindings["a"]
        original(graph)
        states=[concordant_shape_transformation_state(shape_scope_of(graph),ident) for ident in before.values()]
        if case in {"comprehension","for"}:
            assert states==[((),"int32",0,"static",None)]*3
        else:
            assert all(state is None for state in states)
        raise Observed()
    monkeypatch.setattr(planner,"_publish_exact_zip_loop_target_descriptors",observe)
    with pytest.raises(Observed):
        lower_ast_source_to_ssa(source,"root",name="tensor_row_iteration",extraction_contract=contract,
            progress=lambda _:None,progress_bars=False)


@pytest.mark.parametrize("dtype", ["int32", "float32"])
def test_native_row_loop_reads_each_column_and_each_row(tmp_path, dtype):
    import numpy as np
    from src.compiler.ssa_llvm_backend import emit_ssa_function_to_llvm,compile_artifact,prepare_artifact_execution
    source="""def sum_rows(faces):
    total = 0
    for a,b,c in faces:
        total = total + a + 10*b + 100*c
    return total

def root(faces):
    return sum_rows(faces)
"""
    if dtype == "float32":
        source = source.replace("total = 0", "total = 0.0")
    contract=ExtractionContract(Path(__file__).resolve().parents[1]/"extraction_contracts/program_extraction.yaml").with_program_abi({
        "records":{},"bindings":[],"values":[{"function":"root","parameter":"faces","storage":"span",
            "dtype":dtype,"rank":2,"shape":[4,3],
            "python_type":"src.common.tensors.abstraction.AbstractTensor"}]})
    module,_,exports=lower_ast_source_to_ssa(source,"root",name="native_tensor_rows",extraction_contract=contract,
        progress=lambda _:None,progress_bars=False)
    artifact=emit_ssa_function_to_llvm(module,exports[0])
    assert artifact.complete,[str(s) for s in artifact.shortfalls]
    native=compile_artifact(artifact,directory=tmp_path)
    ids=dict(module.functions[exports[0]].metadata["parameter_names"])
    values=np.asarray([[1,2,3],[-4,5,-6],[7,-8,9],[10,11,12]],dtype)
    if dtype == "float32":
        values *= .125
    execution=prepare_artifact_execution(native,{ids["faces"]:values}).run()
    output,=(v.id for b in module.functions[exports[0]].blocks.values() for i in b.instrs if str(i.op)=="Ret" for v in i.args)
    assert np.asarray(execution.buffers[output]).item()==(values@np.array([1,10,100])).sum()


@pytest.mark.parametrize("selector", ["implicit", "explicit", "negative"])
def test_static_vector_callsite_indexing_retains_shape(tmp_path, selector):
    import numpy as np
    from src.common.tensors.accelerator_backends.c_backend_llvm_ssa import c_backend_repository_ssa_reference
    from src.compiler.ssa_llvm_backend import emit_ssa_function_to_llvm,compile_artifact,prepare_artifact_execution
    source="""def dot(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]

def root(vertices):
    return dot(vertices[0], vertices[1])
"""
    if selector == "explicit":
        source=source.replace("vertices[0], vertices[1]", "vertices[0,:], vertices[1,:]")
    elif selector == "negative":
        source=source.replace("vertices[1]", "vertices[-1]")
    contract=ExtractionContract(Path(__file__).resolve().parents[1]/"extraction_contracts/program_extraction.yaml").with_program_abi({
        "records":{},"bindings":[],"values":[{"function":"root","parameter":"vertices","storage":"span",
            "dtype":"float32","rank":2,"shape":[2,3],
            "python_type":"src.common.tensors.abstraction.AbstractTensor"}]})
    module,_,exports=lower_ast_source_to_ssa(source,"root",name="native_vector_projection",extraction_contract=contract,
        tensor_ssa_reference=c_backend_repository_ssa_reference(),progress=lambda _:None,progress_bars=False)
    callees=[function for name,function in module.functions.items()
             if "__dot__specialized_" in name and "__planned_region_" not in name]
    assert callees
    for function in callees:
        assert [(tuple(value.shape),str(value.dtype)) for value in function.args]==[
            ((3,),"float32"),((3,),"float32")]
    artifact=emit_ssa_function_to_llvm(module,exports[0])
    assert artifact.complete,[str(s) for s in artifact.shortfalls]
    native=compile_artifact(artifact,directory=tmp_path)
    ids=dict(module.functions[exports[0]].metadata["parameter_names"])
    vertices=np.asarray([[1.25,-2.5,3.75],[4.5,5.25,-6.125]],np.float32)
    execution=prepare_artifact_execution(native,{ids["vertices"]:vertices}).run()
    output,=(v.id for b in module.functions[exports[0]].blocks.values() for i in b.instrs if str(i.op)=="Ret" for v in i.args)
    assert np.asarray(execution.buffers[output]).item()==np.dot(vertices[0],vertices[1])


@pytest.mark.parametrize("nested", [False, True])
def test_native_loop_tuple_capture_uses_current_matrix_row(tmp_path, nested):
    import numpy as np
    from src.compiler.ssa_llvm_backend import emit_ssa_function_to_llvm,compile_artifact,prepare_artifact_execution
    source="""def root(axes, points):
    total = 0.0
    for a,b,c in axes:
        unit = (a,b,c)
        def interval(points):
            return points[0,0]*unit[0] + points[0,1]*unit[1] + points[0,2]*unit[2]
        total = total + interval(points)
    return total
"""
    if nested:
        source=source.replace("unit = (a,b,c)","unit = ((a,b),c)").replace(
            "points[0,0]*unit[0] + points[0,1]*unit[1] + points[0,2]*unit[2]",
            "points[0,0]*unit[0][0] + points[0,1]*unit[0][1] + points[0,2]*unit[1]")
    contract=ExtractionContract(Path(__file__).resolve().parents[1]/"extraction_contracts/program_extraction.yaml").with_program_abi({
        "records":{},"bindings":[],"values":[
            {"function":"root","parameter":name,"storage":"span","dtype":"float32","rank":2,
             "shape":[count,3],"python_type":"src.common.tensors.abstraction.AbstractTensor"}
            for name,count in (("axes",4),("points",2))]})
    module,_,exports=lower_ast_source_to_ssa(source,"root",name="native_axis_capture",extraction_contract=contract,
        progress=lambda _:None,progress_bars=False)
    captures=[entry["name"] for function in module.functions.values()
              for entry in function.metadata.get("closure_formals",())]
    assert set(captures)==({"unit[0][0]","unit[0][1]","unit[1]"} if nested else {"unit[0]","unit[1]","unit[2]"})
    artifact=emit_ssa_function_to_llvm(module,exports[0])
    assert artifact.complete,[str(s) for s in artifact.shortfalls]
    native=compile_artifact(artifact,directory=tmp_path)
    ids=dict(module.functions[exports[0]].metadata["parameter_names"])
    axes=np.asarray([[1,2,3],[-4,5,-6],[7,-8,9],[10,11,12]],np.float32)*.125
    points=np.asarray([[2,-3,4],[8,6,-9]],np.float32)
    output,=(v.id for b in module.functions[exports[0]].blocks.values() for i in b.instrs if str(i.op)=="Ret" for v in i.args)
    for factor in (1.,1.5):
        rows=axes*factor
        execution=prepare_artifact_execution(native,{ids["axes"]:rows,ids["points"]:points}).run()
        assert np.asarray(execution.buffers[output]).item()==(rows@points[0]).sum()


@pytest.mark.parametrize("start", [0, 3])
def test_native_enumerated_matrix_rows_reach_nested_closure(tmp_path, start):
    import numpy as np
    from src.common.tensors.accelerator_backends.c_backend_llvm_ssa import c_backend_repository_ssa_reference
    from src.compiler.ssa_llvm_backend import emit_ssa_function_to_llvm,compile_artifact,prepare_artifact_execution
    source=f"""def root(axes, points):
    total = 0.0
    for index,axis in enumerate(axes, start={start}):
        unit = (axis[0]/2.0,axis[1]/2.0,axis[2]/2.0)
        def interval(points):
            return points[0,0]*unit[0]+points[0,1]*unit[1]+points[0,2]*unit[2]
        total = total + interval(points) + index
    return total
"""
    contract=ExtractionContract(Path(__file__).resolve().parents[1]/"extraction_contracts/program_extraction.yaml").with_program_abi({
        "records":{},"bindings":[],"values":[
            {"function":"root","parameter":name,"storage":"span","dtype":"float32","rank":2,
             "shape":[count,3],"python_type":"src.common.tensors.abstraction.AbstractTensor"}
            for name,count in (("axes",4),("points",2))]})
    module,_,exports=lower_ast_source_to_ssa(source,"root",name="native_enumerated_rows",extraction_contract=contract,
        tensor_ssa_reference=c_backend_repository_ssa_reference(),progress=lambda _:None,progress_bars=False)
    artifact=emit_ssa_function_to_llvm(module,exports[0])
    assert artifact.complete,[str(s) for s in artifact.shortfalls]
    native=compile_artifact(artifact,directory=tmp_path)
    ids=dict(module.functions[exports[0]].metadata["parameter_names"])
    axes=np.asarray([[1,2,3],[-4,5,-6],[7,-8,9],[10,11,12]],np.float32)*.125
    points=np.asarray([[2,-3,4],[8,6,-9]],np.float32)
    output,=(v.id for b in module.functions[exports[0]].blocks.values() for i in b.instrs if str(i.op)=="Ret" for v in i.args)
    execution=prepare_artifact_execution(native,{ids["axes"]:axes,ids["points"]:points}).run()
    assert np.asarray(execution.buffers[output]).item()==(axes@points[0]).sum()/2+sum(range(start,start+4))


@pytest.mark.parametrize("dtype", ["float32", "float64", "int32", "int64"])
def test_native_runtime_row_selector_keeps_every_component_and_checks_bounds(tmp_path, dtype):
    import numpy as np
    from src.common.tensors.accelerator_backends.c_backend_llvm_ssa import c_backend_repository_ssa_reference
    from src.compiler.ssa_llvm_backend import emit_ssa_function_to_llvm,compile_artifact,prepare_artifact_execution
    contract=ExtractionContract(Path(__file__).resolve().parents[1]/"extraction_contracts/program_extraction.yaml").with_program_abi({
        "records":{},"bindings":[],"values":[
            {"function":"root","parameter":"data","storage":"span","dtype":dtype,"rank":2,
             "shape":[4,3],"python_type":"src.common.tensors.abstraction.AbstractTensor"},
            {"function":"root","parameter":"index","storage":"scalar","dtype":"int32","rank":0,
             "shape":[],"python_type":"builtins.int"}]})
    module,_,exports=lower_ast_source_to_ssa("def root(data, index):\n    return data[index]\n",
        "root",name="native_runtime_row",extraction_contract=contract,
        tensor_ssa_reference=c_backend_repository_ssa_reference(),progress=lambda _:None,progress_bars=False)
    artifact=emit_ssa_function_to_llvm(module,exports[0])
    assert artifact.complete,[str(s) for s in artifact.shortfalls]
    native=compile_artifact(artifact,directory=tmp_path)
    ids=dict(module.functions[exports[0]].metadata["parameter_names"])
    data=np.arange(12,dtype=np.int64).reshape(4,3)
    if dtype=="int64":data=data+2**60
    elif dtype=="int32":data=data+2**30
    else:data=data*.125-1.25
    data=data.astype(dtype)
    output,=(v.id for b in module.functions[exports[0]].blocks.values() for i in b.instrs if str(i.op)=="Ret" for v in i.args)
    for index in (0,2,-1,-4):
        execution=prepare_artifact_execution(native,{ids["data"]:data,ids["index"]:np.int32(index)}).run()
        actual=np.asarray(execution.buffers[output])
        assert actual.dtype==data.dtype
        np.testing.assert_array_equal(actual,data[index])
    for index in (4,-5):
        with pytest.raises(IndexError):
            prepare_artifact_execution(native,{ids["data"]:data,ids["index"]:np.int32(index)}).run()


def test_native_called_tensor_span_len_is_loop_bound(tmp_path):
    import numpy as np
    from src.compiler.ssa_llvm_backend import emit_ssa_function_to_llvm,compile_artifact,prepare_artifact_execution

    source="""def count_rows(points):
    first = points[0,0]
    total = first * 0.0
    for index in range(1, len(points)):
        total = total + first
    return total

def root(points):
    return count_rows(points)
"""
    contract=ExtractionContract(Path(__file__).resolve().parents[1]/"extraction_contracts/program_extraction.yaml").with_program_abi({
        "records":{},"bindings":[],"values":[
            {"function":"root","parameter":"points","storage":"span","dtype":"float32","rank":2,
             "shape":[8,3],"python_type":"src.common.tensors.abstraction.AbstractTensor"}]})
    module,_,exports=lower_ast_source_to_ssa(source,"root",name="native_span_len_loop",
        extraction_contract=contract,progress=lambda _:None,progress_bars=False)
    callee=next(function for name,function in module.functions.items()
                if "__count_rows__specialized_" in name and "__planned_region_" not in name)
    assert any(instruction.attributes.get("tensor_operation")=="extent"
               and instruction.attributes.get("source_value_id") is not None
               for instruction in callee.blocks["entry"].instrs)
    artifact=emit_ssa_function_to_llvm(module,exports[0])
    assert artifact.complete,[str(shortfall) for shortfall in artifact.shortfalls]
    native=compile_artifact(artifact,directory=tmp_path)
    root=module.functions[exports[0]]
    ids=dict(root.metadata["parameter_names"])
    output,=(value.id for block in root.blocks.values() for instruction in block.instrs
             if str(instruction.op)=="Ret" for value in instruction.args)
    for first in (np.float32(2.0),np.float32(-3.5)):
        points=np.zeros((8,3),np.float32)
        points[0,0]=first
        execution=prepare_artifact_execution(native,{ids["points"]:points}).run()
        assert np.asarray(execution.buffers[output]).item()==float(first*7)
