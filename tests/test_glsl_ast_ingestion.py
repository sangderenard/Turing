import ast

import pytest

from src.compiler.glsl_ast_ingestion import lower_glsl_source_to_ast


def test_glsl_parser_can_build_inspectable_python_ast_without_glsl_ops():
    result = lower_glsl_source_to_ast(
        """
        uniform float x;
        uniform float lo;
        uniform float hi;
        uniform float alpha;
        out float color;
        void main() {
            float bounded = clamp(x, lo, hi);
            color = mix(bounded, lo, alpha);
        }
        """
    )

    assert result.complete, result.shortfall_report()
    dumped = ast.dump(result.module, include_attributes=False)
    assert "clamp" not in dumped
    assert "mix" not in dumped
    assert "IfExp" in dumped
    assert "BinOp" in dumped

    namespace = {}
    exec(compile(result.module, "<glsl-ast>", "exec"), namespace)
    assert namespace["main"](2.0, 0.0, 1.0, 0.25) == 0.75


def test_ast_path_uses_canonical_existing_call_names():
    result = lower_glsl_source_to_ast(
        """
        in float x;
        out float color;
        void main() { color = sin(x) + sqrt(x); }
        """
    )

    calls = [
        node.func.id
        for node in ast.walk(result.module)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    ]
    assert result.complete, result.shortfall_report()
    assert sorted(calls) == ["__glsl_sqrt", "sin"]
    assert any(node.module == "math" and {item.name for item in node.names} == {"sin", "sqrt"}
               for node in result.module.body if isinstance(node, ast.ImportFrom))


@pytest.mark.parametrize("expression", ["length(vec3(x, 3.0, 4.0))",
                                        "normalize(vec3(x, 3.0, 4.0)).x"])
def test_glsl_vector_square_root_emits_float32_ssa(expression):
    from pathlib import Path
    from src.compiler.extraction_contract import ExtractionContract
    from src.compiler.fortran_c_shell import lower_ast_source_to_ssa

    root = Path(__file__).resolve().parents[1]
    contract = ExtractionContract(
        root / "extraction_contracts/program_extraction.yaml"
    ).with_program_abi({"records": {}, "bindings": [], "values": [{
        "function": "main", "parameter": "x", "storage": "scalar",
        "dtype": "float32", "rank": 0, "shape": [], "python_type": "float",
    }]}).with_execution_file(root / "extraction_contracts/vehicle_full_native_execution.yaml")
    source = "uniform float x; out float answer; void main(){ answer = " + expression + "; }"
    module, _, exports = lower_ast_source_to_ssa(
        source, "main", source_language="glsl", extraction_contract=contract,
        progress_bars=False,
    )
    assert exports
    roots = [instruction for fn in module.functions.values() for block in fn.blocks.values()
             for instruction in block.instrs if str(instruction.op) == "Sqrt"]
    assert len(roots) == 1
    assert roots[0].args[0].dtype == roots[0].res.dtype == "float32"


@pytest.mark.parametrize(
    ("body", "expected_ops"),
    [
        ("answer = exp(-x) + cos(x) + sin(x);", {"exp", "cos", "sin"}),
        ("vec3 up = x < 0.0 ? vec3(0.0, 1.0, 2.0) : vec3(1.0, 2.0, 3.0);"
         "answer = normalize(cross(vec3(0.0, 0.0, x), up)).y;", {"sqrt"}),
    ],
)
def test_glsl_phase_and_conditional_record_fields_keep_float32(body, expected_ops):
    from pathlib import Path
    from src.compiler.extraction_contract import ExtractionContract
    from src.compiler.fortran_c_shell import lower_ast_source_to_ssa

    root = Path(__file__).resolve().parents[1]
    contract = ExtractionContract(
        root / "extraction_contracts/program_extraction.yaml"
    ).with_program_abi({"records": {}, "bindings": [], "values": [{
        "function": "main", "parameter": "x", "storage": "scalar",
        "dtype": "float32", "rank": 0, "shape": [], "python_type": "float",
    }]}).with_execution_file(root / "extraction_contracts/vehicle_full_native_execution.yaml")
    module, _, exports = lower_ast_source_to_ssa(
        "uniform float x; out float answer; void main(){" + body + "}",
        "main", source_language="glsl", extraction_contract=contract, progress_bars=False,
    )
    assert exports
    matching = [instruction for fn in module.functions.values() for block in fn.blocks.values()
                for instruction in block.instrs
                if str(instruction.op).casefold() in expected_ops]
    assert {str(instruction.op).casefold() for instruction in matching} == expected_ops
    assert all(instruction.args[0].dtype == instruction.res.dtype == "float32"
               for instruction in matching)


def test_ast_path_reports_webgl_only_calls_without_placeholder_nodes():
    result = lower_glsl_source_to_ast(
        """
        uniform float source;
        out float color;
        void main() { color = texture(source, 0.0); }
        """
    )

    assert not result.complete
    assert "texture" not in {
        node.func.id
        for node in ast.walk(result.module)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }

def test_existing_ast_reader_loops_and_continue():
    result = lower_glsl_source_to_ast("""uniform int n; out int answer;
    void main() { int total = 0;
      for (int i=0; i<n; ++i) { if (i == 2) continue; total += i; }
      answer = total;
    }""")
    assert result.complete, result.shortfall_report()
    ns = {}; exec(compile(result.module, '<source>', 'exec'), ns)
    assert ns['main'](5) == 8
    assert ns['main'](0) == 0


def test_existing_ast_reader_preserves_short_circuit_index_guard():
    result = lower_glsl_source_to_ast("""uniform int n; uniform int values[2]; out int answer;
    void main() { int x=0;
      if (n == 0 || values[n] == 3) { x=1; } else { x=2; }
      answer=x;
    }""")
    assert result.complete, result.shortfall_report()
    ns = {}; exec(compile(result.module, '<source>', 'exec'), ns)
    assert ns['main'](0, []) == 1
    assert ns['main'](1, [0, 0]) == 2


def test_counter_for_continue_does_not_rewrite_nested_loop_continue():
    result = lower_glsl_source_to_ast('''uniform int n; out int answer;
    void main() { int total=0;
      for(int i=0;i<n;i++) { int j=0; while(j<2){ j+=1; if(j==1) continue; total+=i; } }
      answer=total;
    }''')
    assert result.complete, result.shortfall_report()
    ns={}; exec(compile(result.module,'<source>','exec'),ns)
    assert ns['main'](4)==6


def test_ast_reader_loop_reaches_sanctioned_source_compiler():
    from pathlib import Path
    from src.compiler.extraction_contract import ExtractionContract
    from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
    result=lower_glsl_source_to_ast('''uniform int n; out int answer;
      void main(){int total=0;int k=0;while(k<n){total+=k;k+=1;}answer=total;}''')
    assert result.complete,result.shortfall_report()
    root=Path(__file__).resolve().parents[1]
    contract=ExtractionContract(root/'extraction_contracts/program_extraction.yaml').with_program_abi({
      'records':{},'bindings':[],'values':[{'function':'main','parameter':'n',
      'storage':'scalar','dtype':'int32','rank':0,'shape':[],'python_type':'int'}]
    }).with_execution_file(root/'extraction_contracts/vehicle_full_native_execution.yaml')
    module,outputs,exports=lower_ast_source_to_ssa(ast.unparse(result.module),'main',
      extraction_contract=contract,progress_bars=False)
    assert exports and all(name in module.functions for name in exports)
    assert any(instruction.op == 'CondBr'
      for fn in module.functions.values() for block in fn.blocks.values()
      for instruction in block.instrs)

def test_ast_reader_lowers_glsl_block_scopes():
    # The inner x is a different variable; the outer x is unchanged after
    # the block.  Two loops may each declare their own counter.
    result=lower_glsl_source_to_ast('''out int answer; void main(){
      int x=1; {int x=2; x=x+10;} int t=0;
      for(int i=0;i<3;++i){t+=i;} for(int i=0;i<2;++i){t+=i*10;}
      answer=x*100+t;}''')
    assert result.complete,result.shortfall_report()
    ns={};exec(compile(result.module,'<source>','exec'),ns)
    assert ns['main']()==113


def test_ast_reader_local_scalar_array_is_a_typed_list():
    result=lower_glsl_source_to_ast("""out float answer; void main(){
      float a[2]; a[0]=1.5; answer=a[0]+a[1];}""")
    assert result.complete,result.shortfall_report()
    declaration=next(node for node in ast.walk(result.module)
        if isinstance(node,ast.AnnAssign) and getattr(node.target,'id','')=='a')
    assert ast.unparse(declaration.annotation)=="list['float32']"
    ns={};exec(compile(result.module,'<source>','exec'),ns)
    assert ns['main']()==1.5


def test_large_private_array_keeps_its_initializer_through_span_ingestion():
    from src.transmogrifier.graph.node_special_cases import dissolve_spans

    lowered = lower_glsl_source_to_ast(
        "out int answer; void main() { int stack[64]; stack[63] = 9; answer = stack[63]; }"
    )
    assert lowered.complete, lowered.shortfall_report()
    tree = dissolve_spans(lowered.module)
    declaration = next(
        node for node in ast.walk(tree)
        if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", "") == "stack"
    )
    assert ast.unparse(declaration.annotation) == "list['i32']"
    assert ast.unparse(declaration.value) == "[0] * 64"
    ordinary_fill = dissolve_spans(ast.parse("feed = [0] * 64"))
    assert ordinary_fill.body[0].value._special_case.type == "fill"


def test_ast_reader_vector_compare_reflect_refract_and_increments():
    import math
    result=lower_glsl_source_to_ast("""uniform float eta; out float answer;
      void main(){
        int stack[4]; int sp=0; stack[sp++]=7; stack[sp++]=9; int top=stack[--sp];
        vec3 i=normalize(vec3(1.0,-1.0,0.0)); vec3 n=vec3(0.0,1.0,0.0);
        vec3 r=reflect(i,n); vec3 t=refract(i,n,eta);
        bool below=all(lessThan(vec2(r.x,t.y),vec2(1.0,0.0)));
        answer=float(top)*1000.0+float(sp)*100.0+(below?10.0:0.0)+t.x+r.y;
      }""")
    assert result.complete,result.shortfall_report()
    ns={'__name__':__name__,'sqrt':math.sqrt};exec(compile(result.module,'<source>','exec'),ns)
    s=1/math.sqrt(2.0)
    def expect(eta):
        c=-s; k=1-eta*eta*(1-c*c)
        tx=0.0 if k<0 else eta*s; ty=0.0 if k<0 else eta*-s-(eta*c+math.sqrt(k))*1.0
        below=(s<1.0) and (ty<0.0)
        return 9*1000+1*100+(10.0 if below else 0.0)+tx+s
    for eta in (0.5,1.0/1.5,2.0):
        assert ns['main'](eta)==expect(eta)


def test_ast_reader_hex_literals_and_bitwise_assignments():
    result=lower_glsl_source_to_ast("""uniform uint s; out uint answer; void main(){
      uint x=s; x^=x*0x9e3779b9u; x&=0x00ffffffu; x|=0x10u; x<<=1u; answer=x;}""")
    assert result.complete,result.shortfall_report()
    ns={};exec(compile(result.module,'<source>','exec'),ns)
    x=3; x^=x*0x9e3779b9; x&=0x00ffffff; x|=0x10; x<<=1
    assert ns['main'](3)==x


def test_ast_reader_keeps_source_helpers_as_normal_calls():
    result=lower_glsl_source_to_ast('''
      int twice(int x){ return x*2; }
      uniform int n; out int answer;
      void main(){ answer=twice(n)+twice(3); }
    ''')
    assert result.complete,result.shortfall_report()
    assert [fn.name for fn in result.module.body]==['twice','main']
    ns={};exec(compile(result.module,'<source>','exec'),ns)
    assert ns['main'](4)==14


def test_ast_reader_threads_uniforms_through_helpers_without_changing_entry_abi():
    result = lower_glsl_source_to_ast("""
      uniform int n_mats;
      out int answer;
      int leaf(int mat) { return mat < n_mats ? mat : -1; }
      int wrapper(int n_mats) { return leaf(3) + n_mats; }
      void main() { answer = wrapper(2); }
    """)
    assert result.complete, result.shortfall_report()
    functions = {node.name: node for node in result.module.body if isinstance(node, ast.FunctionDef)}
    assert [arg.arg for arg in functions["main"].args.args] == ["n_mats"]
    assert [arg.arg for arg in functions["leaf"].args.args] == ["mat", "__glsl_input_n_mats"]
    assert [arg.arg for arg in functions["wrapper"].args.args] == ["n_mats", "__glsl_input_n_mats"]
    namespace = {}
    exec(compile(result.module, "<glsl-ast>", "exec"), namespace)
    assert namespace["main"](4) == 5
    assert namespace["main"](3) == 1


def test_ast_reader_inout_helper_copies_out_to_the_caller():
    # GLSL copies inout/out parameters back on return.  The helper returns
    # (result, outs...) and the call site unpacks them before the consumer.
    result=lower_glsl_source_to_ast('''
      bool update(inout float x){x+=1.0;return true;}
      void reset(out float y, in float z){y=z*2.0;}
      out float answer;void main(){float x=1.0;float y;
        bool ok=update(x);reset(y,x);answer=ok?x+y:0.0;}
    ''')
    assert result.complete,result.shortfall_report()
    ns={};exec(compile(result.module,'<source>','exec'),ns)
    assert ns['main']()==6.0


def test_chained_assignment_runs_rhs_once_and_stores_right_to_left():
    result = lower_glsl_source_to_ast('''
      int next_value(inout int calls) { calls += 1; return 2; }
      out float answer;
      void main() {
        int calls = 0;
        int index = 1;
        int values[3];
        float converted;
        converted = index = values[index] = next_value(calls);
        answer = converted + float(index * 10 + values[1] * 100
                                   + values[2] * 1000 + calls * 10000);
      }
    ''')
    assert result.complete, result.shortfall_report()
    namespace = {}
    exec(compile(result.module, "<glsl-ast>", "exec"), namespace)
    assert namespace["main"]() == 10222.0


def test_chained_assignment_copies_both_float_out_parameters():
    result = lower_glsl_source_to_ast('''
      float intersect(float determinant, out float u, out float v) {
        if (abs(determinant) < 1e-9) { u = v = 0.0; return -1.0; }
        u = 2.0;
        v = 3.0;
        return 4.0;
      }
      uniform float determinant;
      out float answer;
      void main() {
        float u = 8.0;
        float v = 9.0;
        float distance = intersect(determinant, u, v);
        answer = distance + 10.0 * u + 100.0 * v;
      }
    ''')
    assert result.complete, result.shortfall_report()
    helper = next(node for node in result.module.body
                  if isinstance(node, ast.FunctionDef) and node.name == "intersect")
    annotations = [node.annotation.value for node in ast.walk(helper)
                   if isinstance(node, ast.AnnAssign)
                   and isinstance(node.annotation, ast.Constant)]
    assert annotations and set(annotations) == {"float32"}
    namespace = {}
    exec(compile(result.module, "<glsl-ast>", "exec"), namespace)
    assert namespace["main"](0.0) == -1.0
    assert namespace["main"](1.0) == 324.0


def test_min_max_have_distinct_comparison_and_branch_occurrences():
    result = lower_glsl_source_to_ast('''
      float twice(float x) { return x * 2.0; }
      uniform float x;
      out float answer;
      void main() { answer = min(max(twice(x), 1.0), 4.0); }
    ''')
    assert result.complete, result.shortfall_report()
    main = result.module.body[-1]
    selects = [node for node in ast.walk(main) if isinstance(node, ast.IfExp)]
    assert len(selects) == 2
    for select in selects:
        assert select.test.left is not select.body
        assert select.test.comparators[0] is not select.orelse
    calls = [node for node in ast.walk(main) if isinstance(node, ast.Call)
             and isinstance(node.func, ast.Name) and node.func.id == "twice"]
    assert len(calls) == 1
    namespace = {}
    exec(compile(result.module, "<glsl-ast>", "exec"), namespace)
    assert [namespace["main"](x) for x in (0.0, 1.0, 3.0)] == [1.0, 2.0, 4.0]


def test_glsl_normalize_mix_and_chained_stores_use_distinct_ast_occurrences():
    import math

    result = lower_glsl_source_to_ast('''
      vec3 make_vec(float x) { return vec3(x, x, 0.0); }
      float make_value(float x) { return x * 2.0; }
      uniform float x;
      out float answer;
      void main() {
        vec3 direction = normalize(make_vec(x));
        float a;
        float b;
        a = b = mix(make_value(x), 4.0, 0.5);
        answer = direction.x + a + b;
      }
    ''')
    assert result.complete, result.shortfall_report()
    main = result.module.body[-1]
    nodes = [node for node in ast.walk(main) if isinstance(node, (ast.expr, ast.stmt))]
    assert len({id(node) for node in nodes}) == len(nodes)
    for function in ("make_vec", "make_value"):
        calls = [node for node in nodes if isinstance(node, ast.Call)
                 and isinstance(node.func, ast.Name) and node.func.id == function]
        assert len(calls) == 1
    namespace = {"__name__": __name__, "sqrt": math.sqrt}
    exec(compile(result.module, "<glsl-ast>", "exec"), namespace)
    assert math.isclose(namespace["main"](1.0), 6.0 + math.sqrt(0.5))


def test_ast_reader_vectors_and_structs_are_dataclass_records():
    result=lower_glsl_source_to_ast('''
      struct Ray { vec3 origin; vec3 direction; float t; };
      vec3 at(Ray r){ return r.origin + r.direction * r.t; }
      uniform float s; out float answer;
      void main(){
        Ray r = Ray(vec3(1.0, 2.0, 3.0), normalize(vec3(0.0, 3.0, 4.0)), s);
        vec3 p = at(r);
        vec2 q = p.zy;
        q *= 2.0;
        p.xz = q;
        answer = dot(p, vec3(1.0)) + length(cross(vec3(1.0,0.0,0.0), vec3(0.0,1.0,0.0)));
      }
    ''')
    assert result.complete,result.shortfall_report()
    records=[node.name for node in result.module.body if isinstance(node, ast.ClassDef)]
    assert set(records)=={'vec3','Ray','vec2'}
    dumped=ast.dump(result.module, include_attributes=False)
    for spelling in ('normalize','cross','dot',"'zy'","'xz'"):
        assert spelling not in dumped
    import math
    # A namespace without __name__ would create these record classes under
    # the ``builtins`` module, leaking them into later compiler runs.
    ns={'__name__':__name__,'sqrt': math.sqrt};exec(compile(result.module,'<source>','exec'),ns)
    # r.t = 5: p = (1, 2+3, 3+4) = (1, 5, 7); q = (7, 5) * 2 = (14, 10);
    # p.xz = q -> (14, 5, 10); dot with 1s = 29; |x cross y| = 1.
    assert ns['main'](5.0)==30.0
    fields={node.name:[(f.target.id, ast.unparse(f.annotation)) for f in node.body]
            for node in result.module.body if isinstance(node, ast.ClassDef)}
    assert fields['vec3']==[('x',"'float32'"),('y',"'float32'"),('z',"'float32'")]
    assert fields['Ray']==[('origin','vec3'),('direction','vec3'),('t',"'float32'")]


def test_ast_reader_vector_operand_is_evaluated_once():
    # A per-component expansion must not repeat its operand's evaluation.
    result=lower_glsl_source_to_ast('''
      vec3 make(float a){ return vec3(a, a + 1.0, a + 2.0); }
      uniform float s; out float answer;
      void main(){ vec3 v = make(s) * 2.0; answer = v.x + v.y + v.z; }
    ''')
    assert result.complete,result.shortfall_report()
    main=result.module.body[-1]
    calls=[n for n in ast.walk(main) if isinstance(n,ast.Call) and getattr(n.func,'id','')=='make']
    assert len(calls)==1
    ns={'__name__':__name__};exec(compile(result.module,'<source>','exec'),ns)
    assert ns['main'](1.0)==12.0


def test_ast_reader_conditional_operand_statements_run_only_when_selected():
    # make() counts its calls through an inout parameter.  GLSL evaluates
    # the right of && and one arm of ?: only when selected, so the count
    # shows exactly which operands ran.
    result=lower_glsl_source_to_ast('''
      vec3 make(float a, inout int calls){ calls += 1; return vec3(a); }
      uniform float s; out float answer;
      void main(){
        int calls = 0;
        bool hit = s > 0.0 && dot(make(s, calls), vec3(1.0)) > 1.0;
        float v = hit ? make(2.0, calls).x : 0.5;
        answer = v * 10.0 + float(calls);
      }
    ''')
    assert result.complete,result.shortfall_report()
    ns={'__name__':__name__};exec(compile(result.module,'<source>','exec'),ns)
    assert ns['main'](-1.0)==5.0    # neither make() ran
    assert ns['main'](0.2)==6.0     # && ran make(); dot = 0.6, not a hit
    assert ns['main'](1.0)==22.0    # both ran; v = 2

def test_ast_reader_preserves_declared_scalar_width_annotations():
    result=lower_glsl_source_to_ast('''uniform float value;out float result;
      void main(){float local=value*2.0;int counter=1;result=local;}''')
    assert result.complete,result.shortfall_report()
    fn=result.module.body[-1]
    assert fn.args.args[0].annotation.value=='float32'
    annotations={node.target.id:node.annotation.value for node in ast.walk(fn)
      if isinstance(node,ast.AnnAssign) and not node.target.id.startswith('__glsl_literal_')}
    assert annotations=={'local':'float32','counter':'i32'}


def test_source_annotations_resolve_through_shared_layout_authority():
    from src.transmogrifier.dtype_layout import source_annotation_dtype
    assert source_annotation_dtype('int')=='int64'
    assert source_annotation_dtype('float')=='float64'
    assert source_annotation_dtype("'float32'")=='float32'
    assert source_annotation_dtype("'i32'")=='int32'
    assert source_annotation_dtype('uint32')=='uint32'
    assert source_annotation_dtype('list[float]') is None

def test_glsl_float_literals_and_arithmetic_stay_f32_in_sanctioned_ssa():
    from pathlib import Path
    from src.compiler.extraction_contract import ExtractionContract
    from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
    source='''uniform float value;out float answer;
      void main(){float x=value*2.0;answer=x;}'''
    result=lower_glsl_source_to_ast(source)
    assert result.complete,result.shortfall_report()
    root=Path(__file__).resolve().parents[1]
    contract=ExtractionContract(root/'extraction_contracts/program_extraction.yaml').with_program_abi({
      'records':{},'bindings':[],'values':[{'function':'main','parameter':'value',
      'storage':'scalar','dtype':'float32','rank':0,'shape':[],'python_type':'float'}]
    }).with_execution_file(root/'extraction_contracts/vehicle_full_native_execution.yaml')
    module,_,_=lower_ast_source_to_ssa(source,'main',source_language='glsl',
      extraction_contract=contract,progress_bars=False)
    products=[ins for fn in module.functions.values() for block in fn.blocks.values()
      for ins in block.instrs if ins.op=='Mul']
    assert products
    assert all(ins.res.dtype=='float32' and all(arg.dtype=='float32' for arg in ins.args)
      for ins in products)
    assert module.metadata["glsl_source_ingestion"]["source_sha256"]
    from src.compiler.concordance_declarations import SOURCE_SPAN
    book=module.metadata["identity_book"]
    page=book.page(SOURCE_SPAN)
    token_rows=[row for row in page.rows() if page.latest(row).kind=="GLSLToken"]
    assert token_rows
    assert any(tuple(book.edges_out_of(book.latest_ref(SOURCE_SPAN,row))) for row in token_rows)


def test_glsl_source_evidence_keeps_token_declarations_after_comments():
    from src.compiler.glsl_ast_ingestion import retain_glsl_source_evidence
    from src.transmogrifier.graph.graph_express2 import SourceDefinition
    source='uniform float x;out float y;void main(){ /* note */ y=x+2.0;}'
    result=lower_glsl_source_to_ast(source)
    assert result.complete,result.shortfall_report()
    retain_glsl_source_evidence(result.module,source)
    constants=[n for n in ast.walk(result.module) if isinstance(n,ast.Constant) and n.value==2.0]
    assert constants
    assert all(isinstance(cell,SourceDefinition) for cell in constants[0]._turing_source_cells)
    assert constants[0]._turing_source_cells[-1].fact.kind=='GLSLToken'


def test_glsl_source_evidence_keeps_multiline_helper_body_coordinates():
    from src.compiler.glsl_ast_ingestion import retain_glsl_source_evidence

    source = """float helper(
    float x)
{float offset = 2.0;
return x + offset + 3.0;}
out float answer;
void main(){answer = helper(1.0);}
"""
    result = lower_glsl_source_to_ast(source)
    assert result.complete, result.shortfall_report()
    retain_glsl_source_evidence(result.module, source)
    literals = {node.value: node._glsl_source_location for node in ast.walk(result.module)
                if isinstance(node, ast.Constant) and type(node.value) is float}
    assert literals[2.0] == (3, 17, "2.0")
    assert literals[3.0] == (4, 21, "3.0")


def test_glsl_source_evidence_keeps_macro_use_sites_and_following_tokens():
    from src.compiler.glsl_ast_ingestion import retain_glsl_source_evidence

    source = """#define BASE 2.0
#define SCALE (BASE * 3.0)
const float OFFSET =
    7.0;
out float answer;
void main(){answer = SCALE + OFFSET + 11.0;}
"""
    result = lower_glsl_source_to_ast(source)
    assert result.complete, result.shortfall_report()
    retain_glsl_source_evidence(result.module, source)
    locations = {node.value: node._glsl_source_location for node in ast.walk(result.module)
                 if isinstance(node, ast.Constant) and type(node.value) is float}
    assert locations[2.0] == locations[3.0] == (6, 22, "SCALE")
    assert locations[7.0] == (6, 30, "OFFSET")
    assert locations[11.0] == (6, 39, "11.0")


def test_glsl_source_correspondence_rejects_changed_literal_location():
    import pytest
    from src.compiler.glsl_ast_ingestion import retain_glsl_source_evidence
    source='out float y;void main(){y=2.0;}'
    result=lower_glsl_source_to_ast(source)
    node=next(n for n in ast.walk(result.module) if isinstance(n,ast.Constant) and n.value==2.0)
    node._glsl_source_location=(1,1,'2.0')
    with pytest.raises(ValueError,match='correspondence'):
        retain_glsl_source_evidence(result.module,source)


def _declared_literals(function):
    return {node.target.id: (node.annotation.value,
                             ast.literal_eval(ast.unparse(node.value)))
            for node in function.body
            if isinstance(node, ast.AnnAssign)
            and node.target.id.startswith('__glsl_literal_')}


def test_negated_int_literal_is_one_declared_int32_literal_unsigned_keeps_operator():
    result = lower_glsl_source_to_ast('''uniform float x;out int a;out uint b;
      void main(){a = x > 0.0 ? 1 : -1; b = -1u;}''')
    assert result.complete, result.shortfall_report()
    fn = result.module.body[-1]
    literals = _declared_literals(fn)
    selected = next(node for node in ast.walk(fn) if isinstance(node, ast.IfExp))
    arms = [selected.body, selected.orelse]
    # Both arms of ``? 1 : -1`` are declared int32 literals (no UnaryOp).
    assert all(isinstance(arm, ast.Name) for arm in arms)
    assert [literals[arm.id] for arm in arms] == [
        ('int32', 1), ('int32', -1)]
    # ``-1u`` wraps: the unsigned literal keeps its negation operator.
    negations = [node for node in ast.walk(fn)
                 if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub)
                 and isinstance(node.operand, ast.Name)]
    assert len(negations) == 1
    assert literals[negations[0].operand.id] == ('uint32', 1)


def test_scalar_conversion_and_return_are_held_at_the_glsl_width():
    result = lower_glsl_source_to_ast('''uniform float x;out int y;
      int pick(float v){ if (v < 0.0) return -1; return int(v) - 2; }
      void main(){ y = pick(x); }''')
    assert result.complete, result.shortfall_report()
    pick = next(node for node in result.module.body
                if isinstance(node, ast.FunctionDef) and node.name == 'pick')
    held = {node.target.id: (node.annotation.value, ast.unparse(node.value))
            for node in ast.walk(pick) if isinstance(node, ast.AnnAssign)
            and not node.target.id.startswith('__glsl_literal_')}
    # ``int(v)`` is an int32 conversion, not the Python int class.
    assert ('i32', 'int(v)') in held.values()
    # Every returned value is a temporary declared with the result type.
    returns = [node for node in ast.walk(pick) if isinstance(node, ast.Return)]
    assert len(returns) == 2
    assert all(isinstance(node.value, ast.Name) and held[node.value.id][0] == 'i32'
               for node in returns)


def test_declared_int_return_and_folded_constants_keep_glsl_widths_on_llvm():
    import tempfile
    from pathlib import Path
    import numpy as np
    from src.common.tensors.abstraction import AbstractTensor
    from src.common.tensors.accelerator_backends.c_backend_llvm_ssa import (
        c_backend_repository_ssa_reference,
    )
    from src.compiler.extraction_contract import ExtractionContract
    from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
    from src.compiler.ssa_llvm_backend import (
        compile_artifact, emit_ssa_function_to_llvm, prepare_artifact_execution,
    )
    # The Studio response shader's int widths: a declared ``int`` return
    # computed as ``int(...) - 2`` or ``-1``, its caller's ``int`` local, a
    # conditional whose arm folds (``2 * 3``) beside ``-1``, and a folded
    # float constant.  Before: "authored local scalar conflicts with an
    # existing physical ABI" / "conditional union arm changes its physical
    # ABI" (int32 against int64).
    source = '''#version 430
    layout(local_size_x = 1) in;
    layout(std430, binding = 0) buffer Vals { float vals[]; };
    layout(std430, binding = 1) buffer Outs { int outs[]; };
    int pick(float x) { if (x < 0.0) return -1; return int(x) - 2; }
    void main() {
        int m = pick(vals[0]);
        int s = m + (vals[0] > 0.0 ? 2 * 3 : -1);
        float f = vals[0] * (0.5 * 4.0);
        outs[0] = s + int(f);
    }'''
    result = lower_glsl_source_to_ast(source)
    assert result.complete, result.shortfall_report()
    root = Path(__file__).resolve().parents[1]
    span = {'function': '*', 'storage': 'span', 'rank': 1,
            'python_type': 'src.common.tensors.abstraction.AbstractTensor'}
    contract = ExtractionContract(
        root / 'extraction_contracts/program_extraction.yaml'
    ).with_program_abi({'records': {}, 'bindings': [], 'values': [
        {**span, 'parameter': 'vals', 'dtype': 'float32'},
        {**span, 'parameter': 'outs', 'dtype': 'int32'},
    ]}).with_execution_file(
        root / 'extraction_contracts/vehicle_full_native_execution.yaml')
    module, _outputs, exports = lower_ast_source_to_ssa(
        ast.unparse(result.module), 'main', extraction_contract=contract,
        python_bindings={'AbstractTensor': AbstractTensor},
        tensor_ssa_reference=c_backend_repository_ssa_reference(),
        runtime_closure_only=True, progress_bars=False)
    phis = [ins for fn in module.functions.values() for block in fn.blocks.values()
            for ins in block.instrs if ins.op == 'Phi']
    assert phis and all(arg.dtype == 'int32' for ins in phis for arg in ins.args)
    entry = exports[0]
    names = dict(module.functions[entry].metadata['parameter_names'])
    emitted = emit_ssa_function_to_llvm(module, entry)
    assert not emitted.shortfalls
    artifact = compile_artifact(emitted, directory=tempfile.mkdtemp())
    for x, expected in ((5.7, 3 + 6 + 11), (-1.0, -1 - 1 - 2), (2.0, 0 + 6 + 4)):
        vals = np.array([x], dtype=np.float32)
        outs = np.zeros(1, dtype=np.int32)
        prepare_artifact_execution(
            artifact, {names['vals']: vals, names['outs']: outs}).run()
        assert int(outs[0]) == expected


def test_unsigned_glsl_bit_operations_keep_shift_and_bitcast_widths(tmp_path):
    from pathlib import Path

    import numpy as np
    from src.compiler.extraction_contract import ExtractionContract
    from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
    from src.compiler.ssa_c_backend import emit_ssa_module_to_c
    from src.compiler.ssa_llvm_backend import (
        compile_artifact, emit_ssa_function_to_llvm, prepare_artifact_execution,
    )

    source = """#version 430
    layout(local_size_x = 1) in;
    layout(std430, binding = 0) readonly buffer Flags { uint flags[]; };
    layout(std430, binding = 1) buffer Output { float out_values[]; };
    void main() {
        uint flag = flags[0];
        out_values[0] = float((flag >> 8u) & 0xffu);
        out_values[1] = uintBitsToFloat(flag | (1u << 1u));
    }
    """
    root = Path(__file__).resolve().parents[1]
    span = {"function": "main", "storage": "span", "rank": 1,
            "python_type": "src.common.tensors.abstraction.AbstractTensor"}
    contract = ExtractionContract(
        root / "extraction_contracts/program_extraction.yaml"
    ).with_execution_file(
        root / "extraction_contracts/vehicle_full_native_execution.yaml"
    ).with_program_abi({"records": {}, "bindings": [], "values": [
        {**span, "parameter": "flags", "dtype": "uint32"},
        {**span, "parameter": "out_values", "dtype": "float32"},
    ]})
    module, _, exports = lower_ast_source_to_ssa(
        source, "main", source_language="glsl", extraction_contract=contract,
        name=str(tmp_path / "glsl_word"), progress_bars=False,
    )
    entry = exports[0]
    assert not emit_ssa_module_to_c(module, entry).shortfalls
    emitted = emit_ssa_function_to_llvm(module, entry)
    assert not emitted.shortfalls
    artifact = compile_artifact(emitted, directory=str(tmp_path))
    names = dict(module.functions[entry].metadata["parameter_names"])
    output = np.zeros(2, dtype=np.float32)
    prepare_artifact_execution(artifact, {
        names["flags"]: np.array([0xC0000100], dtype=np.uint32),
        names["out_values"]: output,
    }).run()
    assert output[0] == 1.0
    assert output.view(np.uint32)[1] == 0xC0000102


def test_compute_invocation_components_are_named_launcher_inputs(tmp_path):
    from pathlib import Path

    import numpy as np
    from src.compiler.extraction_contract import ExtractionContract
    from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
    from src.compiler.ssa_c_backend import emit_ssa_module_to_c
    from src.compiler.ssa_llvm_backend import (
        compile_artifact, emit_ssa_function_to_llvm, prepare_artifact_execution,
    )

    source = """#version 430
    layout(local_size_x = 64) in;
    layout(std430, binding = 0) buffer Results { uint output_values[]; };
    uint read_x() { return gl_GlobalInvocationID.x; }
    uint forward_x() { return read_x(); }
    void main() { output_values[0] = forward_x() + gl_GlobalInvocationID.y; }
    """
    root = Path(__file__).resolve().parents[1]
    contract = ExtractionContract(
        root / "extraction_contracts/program_extraction.yaml"
    ).with_execution_file(
        root / "extraction_contracts/vehicle_full_native_execution.yaml"
    ).with_program_abi({"records": {}, "bindings": [], "values": [{
        "function": "main", "parameter": "output_values", "storage": "span",
        "rank": 1, "dtype": "uint32",
        "python_type": "src.common.tensors.abstraction.AbstractTensor",
    }]})
    module, _, exports = lower_ast_source_to_ssa(
        source, "main", source_language="glsl", extraction_contract=contract,
        name=str(tmp_path / "invocation_components"), progress_bars=False,
    )
    builtin_inputs = module.metadata["glsl_source_ingestion"]["builtin_inputs"]
    assert tuple(row[1:] for row in builtin_inputs) == (
        ("global_invocation_id", "x", "uint32"),
        ("global_invocation_id", "y", "uint32"),
    )
    entry = exports[0]
    assert not emit_ssa_module_to_c(module, entry).shortfalls
    names = dict(module.functions[entry].metadata["parameter_names"])
    emitted = emit_ssa_function_to_llvm(module, entry)
    assert not emitted.shortfalls
    artifact = compile_artifact(emitted, directory=str(tmp_path))
    output = np.zeros(1, dtype=np.uint32)
    launcher_values = {
        names[name]: np.array([value], dtype=np.uint32)
        for (name, *_), value in zip(builtin_inputs, (4000000000, 39), strict=True)
    }
    prepare_artifact_execution(artifact, {
        **launcher_values, names["output_values"]: output,
    }).run()
    assert output[0] == 4000000039


@pytest.mark.parametrize("invalid", (
    "gl_GlobalInvocationID.x = 3u;",
    "++gl_GlobalInvocationID.y;",
    "write(gl_GlobalInvocationID.z);",
))
def test_compute_invocation_components_refuse_writes(invalid):
    source = ("layout(local_size_x = 1) in; void write(out uint n) { n = 1u; } "
              f"void main() {{ {invalid} }}")
    result = lower_glsl_source_to_ast(source)
    assert not result.complete
    assert "compute invocation inputs are read-only" in result.shortfall_report()


def test_bitcast_helper_return_keeps_the_loop_seed_at_glsl_width(tmp_path):
    from pathlib import Path

    import numpy as np
    from src.compiler.extraction_contract import ExtractionContract
    from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
    from src.compiler.ssa_llvm_backend import (
        compile_artifact, emit_ssa_function_to_llvm, prepare_artifact_execution,
    )

    source = """#version 430
    layout(local_size_x = 1) in;
    layout(std430, binding = 0) readonly buffer Bounds { float bounds[]; };
    layout(std430, binding = 1) readonly buffer IDs { int ids[]; };
    layout(std430, binding = 2) buffer Output { int result[]; };
    int begin(int n) { return floatBitsToInt(bounds[n * 10 + 8]); }
    int end(int n) { return floatBitsToInt(bounds[n * 10 + 9]); }
    void main() {
        int node = result[1];
        int first = begin(node);
        int last = end(node);
        int total = 0;
        for (int k = first; k < last; ++k) {
            total += ids[k];
        }
        result[0] = total;
    }
    """
    root = Path(__file__).resolve().parents[1]
    span = {"function": "*", "storage": "span", "rank": 1,
            "python_type": "src.common.tensors.abstraction.AbstractTensor"}
    contract = ExtractionContract(
        root / "extraction_contracts/program_extraction.yaml"
    ).with_execution_file(
        root / "extraction_contracts/vehicle_full_native_execution.yaml"
    ).with_program_abi({"records": {}, "bindings": [], "values": [
        {**span, "parameter": name, "dtype": dtype}
        for name, dtype in (("bounds", "float32"), ("ids", "int32"), ("result", "int32"))
    ]})
    module, _, exports = lower_ast_source_to_ssa(
        source, "main", source_language="glsl", extraction_contract=contract,
        name=str(tmp_path / "bitcast_loop"), progress_bars=False,
    )
    instructions = [
        ins for function in module.functions.values()
        for block in function.blocks.values() for ins in block.instrs
    ]
    bitcasts = [ins for ins in instructions if ins.op == "BitCast"]
    assert len(bitcasts) == 2
    assert all(ins.args[0].dtype == "float32" and ins.res.dtype == "int32"
               for ins in bitcasts)
    linked_returns = [
        ins.res for ins in instructions if ins.op == "Call"
        and ins.attributes.get("source_linked")
        and any(f"__{helper}__" in ins.attributes["callee"] for helper in ("begin", "end"))
    ]
    assert len(linked_returns) == 2
    assert all(value.dtype == "int32" for value in linked_returns)
    linked_ids = {value.id for value in linked_returns}
    loop_seeds = [
        ins for ins in instructions if ins.op == "Phi"
        and ins.attributes.get("binding") == "loop_carried"
        and ins.args[0].id in linked_ids
    ]
    assert len(loop_seeds) == 1
    assert loop_seeds[0].res.dtype == "int32"
    assert all(arg.dtype == "int32" for arg in loop_seeds[0].args)

    entry = exports[0]
    names = dict(module.functions[entry].metadata["parameter_names"])
    emitted = emit_ssa_function_to_llvm(module, entry)
    assert not emitted.shortfalls
    artifact = compile_artifact(emitted, directory=str(tmp_path))
    bounds = np.zeros(20, dtype=np.float32)
    bounds.view(np.int32)[[8, 9, 18, 19]] = [1, 3, 2, 2]
    ids = np.array([40, 7, -3], dtype=np.int32)
    for node, expected in ((0, 4), (1, 0)):
        result = np.array([-1, node], dtype=np.int32)
        prepare_artifact_execution(artifact, {
            names["bounds"]: bounds, names["ids"]: ids, names["result"]: result,
        }).run()
        assert result[0] == expected


def test_mixed_width_atomics_fan_one_body_per_element_type_at_depth_zero():
    import tempfile
    from pathlib import Path
    import numpy as np
    from src.common.tensors.abstraction import AbstractTensor
    from src.common.tensors.accelerator_backends.c_backend_llvm_ssa import (
        c_backend_repository_ssa_reference,
    )
    from src.compiler.extraction_contract import ExtractionContract
    from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
    from src.compiler.ssa_llvm_backend import (
        compile_artifact, emit_ssa_function_to_llvm, prepare_artifact_execution,
    )
    from src.compiler.work_contract import (
        active_contract, scoped_work_contract, with_expansion_policy,
    )
    # The Studio response shader at expansion depth 0: ``atomicAdd`` on a
    # ``uint`` buffer and on an ``int`` buffer are both
    # ``AbstractTensor.atomic_add``.  Before: the one generic body received a
    # uint32 and an int32 span for ``self`` ("native union alternative has
    # conflicting physical ProgramABI"), and even a single call lost its
    # declared literal widths (the shell's dict folded ``index``/``value``
    # with no ``planner_specialization`` row: "exact integer domain").
    # Now: one body per element type (the fanned copy), widths kept.
    source = '''#version 430
    layout(local_size_x = 1) in;
    layout(std430, binding = 0) buffer UWords { uint uwords[]; };
    layout(std430, binding = 1) buffer IWords { int iwords[]; };
    void main() {
        uint a = atomicAdd(uwords[0], 1u);
        int b = atomicAdd(iwords[0], 2);
        uwords[1] = a;
        iwords[1] = b;
    }'''
    result = lower_glsl_source_to_ast(source)
    assert result.complete, result.shortfall_report()
    root = Path(__file__).resolve().parents[1]
    span = {'function': '*', 'storage': 'span', 'rank': 1,
            'python_type': 'src.common.tensors.abstraction.AbstractTensor'}
    contract = ExtractionContract(
        root / 'extraction_contracts/program_extraction.yaml'
    ).with_program_abi({'records': {}, 'bindings': [], 'values': [
        {**span, 'parameter': 'uwords', 'dtype': 'uint32'},
        {**span, 'parameter': 'iwords', 'dtype': 'int32'},
    ]}).with_execution_file(
        root / 'extraction_contracts/vehicle_full_native_execution.yaml')
    depth_zero = with_expansion_policy(active_contract(), {
        'inline_depth': 0, 'custom_version_depth': 0, 'unroll_depth': 0,
    })
    with scoped_work_contract(depth_zero):
        module, _outputs, exports = lower_ast_source_to_ssa(
            ast.unparse(result.module), 'main', extraction_contract=contract,
            python_bindings={'AbstractTensor': AbstractTensor},
            tensor_ssa_reference=c_backend_repository_ssa_reference(),
            runtime_closure_only=True, progress_bars=False)
    bodies = [name for name in module.functions
              if 'atomic_add' in name and '__planned_region' not in name]
    assert len(bodies) == 2, bodies
    entry = exports[0]
    names = dict(module.functions[entry].metadata['parameter_names'])
    emitted = emit_ssa_function_to_llvm(module, entry)
    assert not emitted.shortfalls
    artifact = compile_artifact(emitted, directory=tempfile.mkdtemp())
    uwords = np.array([0xFFFFFFFF, 0], dtype=np.uint32)
    iwords = np.array([5, 0], dtype=np.int32)
    prepare_artifact_execution(
        artifact, {names['uwords']: uwords, names['iwords']: iwords}).run()
    assert uwords.tolist() == [0, 0xFFFFFFFF]
    assert iwords.tolist() == [7, 5]


def _record_bump_call_edges():
    """Patch the called inventory to record each ``bump`` call edge.

    Returns the patcher and ``{call_id: {class spellings}}`` for formal ``x``:
    what the inventory saw per edge, so a test can show each edge's rank-0
    actual was spelled with its dtype (``int[uint32]``), not bare ``int``.
    """
    from unittest import mock
    from src.compiler import called_inventory
    original = called_inventory.post_call_edge_actual
    seen = {}

    def record(book, callee, formal, scope, call_id, spelling, *a, **k):
        if str(callee) == 'bump' and str(formal) == 'x':
            seen.setdefault(int(call_id), set()).add(str(spelling))
        return original(book, callee, formal, scope, call_id, spelling,
                        *a, **k)
    return mock.patch.object(
        called_inventory, 'post_call_edge_actual', record), seen


def _bump_calls(module, entry):
    """``[(plan_callsite_id, callee, actual dtype)]`` of entry's bump calls:
    the physical target each call edge selected."""
    calls = []
    for block in module.functions[entry].blocks.values():
        for instr in block.instrs:
            callee = str((instr.attributes or {}).get('callee') or '')
            if (instr.op == 'Call' and '__bump' in callee
                    and '__planned_region' not in callee):
                calls.append((instr.attributes.get('plan_callsite_id'),
                              callee, instr.args[0].dtype))
    return calls


def test_scalar_span_element_reads_fan_one_body_per_element_dtype_at_depth_zero():
    import tempfile
    from pathlib import Path
    import numpy as np
    from src.common.tensors.abstraction import AbstractTensor
    from src.common.tensors.accelerator_backends.c_backend_llvm_ssa import (
        c_backend_repository_ssa_reference,
    )
    from src.compiler.extraction_contract import ExtractionContract
    from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
    from src.compiler.ssa_llvm_backend import (
        compile_artifact, emit_ssa_function_to_llvm, prepare_artifact_execution,
    )
    from src.compiler.work_contract import (
        active_contract, scoped_work_contract, with_expansion_policy,
    )
    # Issue 2d716306: an unannotated scalar helper called with an element
    # read of a uint32 span and of an int32 span, at expansion depth 0.
    # Before: the element reads had no class, so fanning skipped both edges
    # and the one generic ``bump`` was refused ("2 incompatible final
    # physical call inputs").  Now: the reads keep their element dtypes,
    # the second edge gets its own copy, and the generic body's formal
    # carries the class it was claimed for.  The formals stay unannotated.
    source = '''
def bump(x):
    return x + 1

def main(uwords, iwords):
    uwords[1] = bump(uwords[0])
    iwords[1] = bump(iwords[0])
'''
    root = Path(__file__).resolve().parents[1]
    span = {'function': '*', 'storage': 'span', 'rank': 1,
            'python_type': 'src.common.tensors.abstraction.AbstractTensor'}
    contract = ExtractionContract(
        root / 'extraction_contracts/program_extraction.yaml'
    ).with_program_abi({'records': {}, 'bindings': [], 'values': [
        {**span, 'parameter': 'uwords', 'dtype': 'uint32'},
        {**span, 'parameter': 'iwords', 'dtype': 'int32'},
    ]}).with_execution_file(
        root / 'extraction_contracts/vehicle_full_native_execution.yaml')
    depth_zero = with_expansion_policy(active_contract(), {
        'inline_depth': 0, 'custom_version_depth': 0, 'unroll_depth': 0,
    })
    recorder, spellings = _record_bump_call_edges()
    with recorder, scoped_work_contract(depth_zero):
        module, _outputs, exports = lower_ast_source_to_ssa(
            source, 'main', extraction_contract=contract,
            python_bindings={'AbstractTensor': AbstractTensor},
            tensor_ssa_reference=c_backend_repository_ssa_reference(),
            runtime_closure_only=True, progress_bars=False)
    bodies = [name for name in module.functions
              if '__bump' in name and '__planned_region' not in name]
    assert len(bodies) == 2, bodies
    entry = exports[0]
    # Each call edge reached the inventory with its rank-0 dtype, and each
    # selected its own physical target: the uint32 read calls one body, the
    # int32 read the other (11acb707 comment 940, 0c938b90 comment 951).
    assert sorted(spellings.values(), key=sorted) == [
        {'int[int32]'}, {'int[uint32]'}], spellings
    calls = _bump_calls(module, entry)
    assert len(calls) == 2, calls
    assert len({callee for _, callee, _ in calls}) == 2, calls
    assert {callee for _, callee, _ in calls} == set(bodies), calls
    assert sorted(dtype for _, _, dtype in calls) == ['int32', 'uint32']
    for call_id, _callee, dtype in calls:
        assert spellings[int(call_id)] == {f'int[{dtype}]'}, (calls, spellings)
    names = dict(module.functions[entry].metadata['parameter_names'])
    emitted = emit_ssa_function_to_llvm(module, entry)
    assert not emitted.shortfalls
    artifact = compile_artifact(emitted, directory=tempfile.mkdtemp())
    # 0xFFFFFFFE + 1 fits uint32 and not int32: the uint32 body kept its
    # width.  (0xFFFFFFFF + 1 is a Python int past uint32 and is refused.)
    uwords = np.array([0xFFFFFFFE, 0], dtype=np.uint32)
    iwords = np.array([-5, 0], dtype=np.int32)
    prepare_artifact_execution(
        artifact, {names['uwords']: uwords, names['iwords']: iwords}).run()
    assert uwords.tolist() == [0xFFFFFFFE, 0xFFFFFFFF]
    assert iwords.tolist() == [-5, -4]


def test_ordinary_scalar_calls_of_one_dtype_keep_one_body_at_depth_zero():
    import tempfile
    from pathlib import Path
    import numpy as np
    from src.common.tensors.abstraction import AbstractTensor
    from src.common.tensors.accelerator_backends.c_backend_llvm_ssa import (
        c_backend_repository_ssa_reference,
    )
    from src.compiler.extraction_contract import ExtractionContract
    from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
    from src.compiler.ssa_llvm_backend import (
        compile_artifact, emit_ssa_function_to_llvm, prepare_artifact_execution,
    )
    from src.compiler.work_contract import (
        active_contract, scoped_work_contract, with_expansion_policy,
    )
    # Issue 2d716306, control for the rank-0 dtype spelling: two calls of
    # the unannotated helper with ordinary scalars of ONE dtype (locals, not
    # span element reads) must still share one generic body at depth 0.
    source = '''
def bump(x):
    return x + 1

def main(iwords):
    k = 4
    iwords[0] = bump(k)
    iwords[1] = bump(k + 2)
'''
    root = Path(__file__).resolve().parents[1]
    contract = ExtractionContract(
        root / 'extraction_contracts/program_extraction.yaml'
    ).with_program_abi({'records': {}, 'bindings': [], 'values': [
        {'function': '*', 'storage': 'span', 'rank': 1,
         'python_type': 'src.common.tensors.abstraction.AbstractTensor',
         'parameter': 'iwords', 'dtype': 'int32'},
    ]}).with_execution_file(
        root / 'extraction_contracts/vehicle_full_native_execution.yaml')
    depth_zero = with_expansion_policy(active_contract(), {
        'inline_depth': 0, 'custom_version_depth': 0, 'unroll_depth': 0,
    })
    recorder, spellings = _record_bump_call_edges()
    with recorder, scoped_work_contract(depth_zero):
        module, _outputs, exports = lower_ast_source_to_ssa(
            source, 'main', extraction_contract=contract,
            python_bindings={'AbstractTensor': AbstractTensor},
            tensor_ssa_reference=c_backend_repository_ssa_reference(),
            runtime_closure_only=True, progress_bars=False)
    bodies = [name for name in module.functions
              if '__bump' in name and '__planned_region' not in name]
    assert len(bodies) == 1, bodies
    entry = exports[0]
    # Both edges entered the rank-0 dtype spelling with the calls' actual
    # dtype (int64, not bare ``int`` nor some other dtype), and both calls
    # selected the one shared body (985cd741 comments 954, 955).
    assert len(spellings) == 2, spellings
    calls = _bump_calls(module, entry)
    assert len(calls) == 2, calls
    assert {callee for _, callee, _ in calls} == set(bodies), calls
    assert {int(call_id) for call_id, _, _ in calls} == set(spellings), calls
    assert {dtype for _, _, dtype in calls} == {'int64'}, calls
    for call_id, _callee, dtype in calls:
        assert spellings[int(call_id)] == {f'int[{dtype}]'}, (calls, spellings)
    names = dict(module.functions[entry].metadata['parameter_names'])
    emitted = emit_ssa_function_to_llvm(module, entry)
    assert not emitted.shortfalls
    artifact = compile_artifact(emitted, directory=tempfile.mkdtemp())
    iwords = np.array([0, 0], dtype=np.int32)
    prepare_artifact_execution(artifact, {names['iwords']: iwords}).run()
    assert iwords.tolist() == [5, 7]


def test_span_element_read_class_needs_one_proven_element_dtype(monkeypatch):
    import networkx as nx
    from src.common.tensors import topological_reducer
    from src.compiler import glsl_deployment_strategy as strategy

    # Issue 2d716306, the boundary of the element-read rule: only a rank-0,
    # non-slice read whose dtype is its span's one proven, mapped element
    # dtype is classed.  An unknown dtype, a reinterpretation (read dtype
    # other than the span's), a slice or a rank > 0 result stays unclassed.
    posted = []
    monkeypatch.setattr(
        topological_reducer, '_concord_source_value_class',
        lambda scope, value_id, identity, **kw: posted.append(
            (value_id, identity, kw['source'])),
    )
    monkeypatch.setattr(
        topological_reducer, 'node_identity_cell',
        lambda caller, node: ('cell', int(node)),
    )

    class Page:
        def latest(self, row):
            return None

    class Book:
        def page(self, page):
            return Page()

    def caller(read_dtype, span_dtype, *, rank=0, expr=None):
        graph = nx.DiGraph()
        graph.add_node(1, type='Input', attributes={
            'program_abi_storage': 'span', 'program_abi_rank': 1,
            'program_abi_dtype': span_dtype,
        })
        graph.add_node(2, type='Indexed', parents=((1, 'base'),),
                       expr_obj=expr, attributes={
            'program_abi_storage': 'scalar' if rank == 0 else 'span',
            'program_abi_rank': rank, 'program_abi_dtype': read_dtype,
        })
        return type('Caller', (), {'G': graph})()

    def classify(*args, **kw):
        posted.clear()
        strategy._class_span_element_read(Book(), caller(*args, **kw), 'scope', 2)
        return list(posted)

    assert classify('int32', 'int32') == [
        (2, 'builtins.int', strategy._SPAN_ELEMENT_READ_SOURCE)]
    assert classify('uint32', 'uint32')[0][1] == 'builtins.int'
    assert classify('unknown', 'unknown') == []
    assert classify('', '') == []
    assert classify('int32', 'uint32') == []
    assert classify('int32', 'int32', rank=1) == []
    assert classify('int32', 'int32', expr=ast.parse('w[0:1]', mode='eval').body) == []


def test_uint_conditional_compared_to_uint_literal_stays_uint32_on_llvm():
    import tempfile
    from pathlib import Path
    import numpy as np
    from src.common.tensors.abstraction import AbstractTensor
    from src.common.tensors.accelerator_backends.c_backend_llvm_ssa import (
        c_backend_repository_ssa_reference,
    )
    from src.compiler.extraction_contract import ExtractionContract
    from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
    from src.compiler.ssa_llvm_backend import (
        compile_artifact, emit_ssa_function_to_llvm, prepare_artifact_execution,
    )
    # The Studio response shader's studio_response_copy termination code:
    # ``(... ? 2u : ...) == 0u ? 8u : ...``.  Before: the conditional's
    # contract named only its class (builtins.int), whose int64 default
    # was seeded over its uint32 arms, so the comparison's region was fed
    # int64 from the uint32 Phi ("incompatible final physical call
    # inputs"; in the whole shader "native union alternative has
    # conflicting physical ProgramABI" uint32 != int64).
    source = '''#version 430
    layout(local_size_x = 1) in;
    layout(std430, binding = 0) buffer Vals { float vals[]; };
    layout(std430, binding = 1) buffer Outs { uint outs[]; };
    void main() {
        float z = vals[0];
        outs[0] = (z < 0.0 ? 2u : 3u) == 2u ? 8u : 1u;
    }'''
    result = lower_glsl_source_to_ast(source)
    assert result.complete, result.shortfall_report()
    root = Path(__file__).resolve().parents[1]
    span = {'function': '*', 'storage': 'span', 'rank': 1,
            'python_type': 'src.common.tensors.abstraction.AbstractTensor'}
    contract = ExtractionContract(
        root / 'extraction_contracts/program_extraction.yaml'
    ).with_program_abi({'records': {}, 'bindings': [], 'values': [
        {**span, 'parameter': 'vals', 'dtype': 'float32'},
        {**span, 'parameter': 'outs', 'dtype': 'uint32'},
    ]}).with_execution_file(
        root / 'extraction_contracts/vehicle_full_native_execution.yaml')
    module, _outputs, exports = lower_ast_source_to_ssa(
        ast.unparse(result.module), 'main', extraction_contract=contract,
        python_bindings={'AbstractTensor': AbstractTensor},
        tensor_ssa_reference=c_backend_repository_ssa_reference(),
        runtime_closure_only=True, progress_bars=False)
    phis = [ins for fn in module.functions.values() for block in fn.blocks.values()
            for ins in block.instrs if ins.op == 'Phi']
    assert phis and all(arg.dtype == 'uint32' for ins in phis for arg in ins.args)
    entry = exports[0]
    names = dict(module.functions[entry].metadata['parameter_names'])
    emitted = emit_ssa_function_to_llvm(module, entry)
    assert not emitted.shortfalls
    artifact = compile_artifact(emitted, directory=tempfile.mkdtemp())
    for z, expected in ((-1.0, 8), (0.5, 1), (float('nan'), 1)):
        vals = np.array([z], dtype=np.float32)
        outs = np.zeros(1, dtype=np.uint32)
        prepare_artifact_execution(
            artifact, {names['vals']: vals, names['outs']: outs}).run()
        assert int(outs[0]) == expected


def test_float_returned_through_inout_tuple_stays_float32_on_llvm():
    import tempfile
    from pathlib import Path
    import numpy as np
    from src.common.tensors.abstraction import AbstractTensor
    from src.common.tensors.accelerator_backends.c_backend_llvm_ssa import (
        c_backend_repository_ssa_reference,
    )
    from src.compiler.extraction_contract import ExtractionContract
    from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
    from src.compiler.ssa_llvm_backend import (
        compile_artifact, emit_ssa_function_to_llvm, prepare_artifact_execution,
    )
    # The Studio response shader's rand01 -> cosine_dir: a float result of an
    # inout helper (returned with its uint state) feeds ``max(0.0, 1.0 - u)``.
    # Before: ``float(...)`` was described float64 by its class, the formal
    # ``u: 'float32'`` and ``1.0 - u`` followed, and the conditional's arms
    # refused ("conditional union arm changes its physical ABI").
    source = '''#version 430
    layout(local_size_x = 1) in;
    layout(std430, binding = 0) buffer Seeds { uint seeds[]; };
    layout(std430, binding = 1) buffer Outs { float outs[]; };
    float rand01(inout uint s) {
        s = s * 1664525u + 1013904223u;
        return float(s & 0x00ffffffu) / 16777215.0;
    }
    float f(float u) { return max(0.0, 1.0 - u); }
    void main() {
        uint rng = seeds[0];
        outs[0] = f(rand01(rng));
        seeds[0] = rng;
    }'''
    result = lower_glsl_source_to_ast(source)
    assert result.complete, result.shortfall_report()
    root = Path(__file__).resolve().parents[1]
    span = {'function': '*', 'storage': 'span', 'rank': 1,
            'python_type': 'src.common.tensors.abstraction.AbstractTensor'}
    contract = ExtractionContract(
        root / 'extraction_contracts/program_extraction.yaml'
    ).with_program_abi({'records': {}, 'bindings': [], 'values': [
        {**span, 'parameter': 'seeds', 'dtype': 'uint32'},
        {**span, 'parameter': 'outs', 'dtype': 'float32'},
    ]}).with_execution_file(
        root / 'extraction_contracts/vehicle_full_native_execution.yaml')
    module, _outputs, exports = lower_ast_source_to_ssa(
        ast.unparse(result.module), 'main', extraction_contract=contract,
        python_bindings={'AbstractTensor': AbstractTensor},
        tensor_ssa_reference=c_backend_repository_ssa_reference(),
        runtime_closure_only=True, progress_bars=False)
    widths = {getattr(value, 'dtype', None)
              for fn in module.functions.values() for block in fn.blocks.values()
              for ins in block.instrs for value in (*ins.args, ins.res)}
    assert 'float64' not in widths
    entry = exports[0]
    names = dict(module.functions[entry].metadata['parameter_names'])
    emitted = emit_ssa_function_to_llvm(module, entry)
    assert not emitted.shortfalls
    artifact = compile_artifact(emitted, directory=tempfile.mkdtemp())
    for seed in (0, 12345, 4000000000):
        seeds = np.array([seed], dtype=np.uint32)
        outs = np.zeros(1, dtype=np.float32)
        prepare_artifact_execution(
            artifact, {names['seeds']: seeds, names['outs']: outs}).run()
        state = np.uint32((seed * 1664525 + 1013904223) % (1 << 32))
        unit = np.float32(state & 0x00ffffff) / np.float32(16777215.0)
        expected = max(np.float32(0.0), np.float32(1.0) - unit)
        assert int(seeds[0]) == int(state)
        # Within one float32 ulp: the LLVM lane evaluates a float32 region
        # in double and rounds at the store.
        assert abs(float(outs[0]) - float(expected)) <= float(np.spacing(expected))


def test_declared_float32_formal_converts_a_float64_actual_on_llvm():
    import tempfile
    from pathlib import Path
    import numpy as np
    from src.common.tensors.abstraction import AbstractTensor
    from src.common.tensors.accelerator_backends.c_backend_llvm_ssa import (
        c_backend_repository_ssa_reference,
    )
    from src.compiler.extraction_contract import ExtractionContract
    from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
    from src.compiler.ssa_llvm_backend import (
        compile_artifact, emit_ssa_function_to_llvm, prepare_artifact_execution,
    )
    # The Studio response shader's cosine_dir(float u, ...): a declared
    # ``u: 'float32'`` formal reached by a float64 actual.  Before: the
    # formal took the actual's float64, so ``1.0 - u`` was float64 beside the
    # float32 literal arm of ``max(0.0, 1.0 - u)`` ("conditional union arm
    # changes its physical ABI").  The declared width governs; the actual
    # converts at the call.
    source = '''
from src.common.tensors.abstraction import AbstractTensor
def f(u: 'float32') -> 'float32':
    zero: 'float32' = 0.0
    one: 'float32' = 1.0
    held: 'float32' = zero if zero > one - u else one - u
    return held
def main(x: float, out: AbstractTensor):
    out[0] = f(x)
'''
    root = Path(__file__).resolve().parents[1]
    contract = ExtractionContract(
        root / 'extraction_contracts/program_extraction.yaml'
    ).with_program_abi({'records': {}, 'bindings': [], 'values': [
        {'function': 'main', 'parameter': 'x', 'storage': 'scalar',
         'dtype': 'float64', 'rank': 0, 'shape': [], 'python_type': 'builtins.float'},
        {'function': '*', 'parameter': 'out', 'storage': 'span', 'dtype': 'float32',
         'rank': 1, 'python_type': 'src.common.tensors.abstraction.AbstractTensor'},
    ]}).with_execution_file(
        root / 'extraction_contracts/vehicle_full_native_execution.yaml')
    module, _outputs, exports = lower_ast_source_to_ssa(
        source, 'main', extraction_contract=contract,
        python_bindings={'AbstractTensor': AbstractTensor},
        tensor_ssa_reference=c_backend_repository_ssa_reference(),
        runtime_closure_only=True, progress_bars=False)
    callee_widths = {getattr(value, 'dtype', None)
                     for name, fn in module.functions.items() if '__f__' in name
                     for block in fn.blocks.values()
                     for ins in block.instrs for value in (*ins.args, ins.res)}
    assert 'float64' not in callee_widths
    entry = exports[0]
    names = dict(module.functions[entry].metadata['parameter_names'])
    emitted = emit_ssa_function_to_llvm(module, entry)
    assert not emitted.shortfalls
    artifact = compile_artifact(emitted, directory=tempfile.mkdtemp())
    for x in (0.25, 1.5, 1.0 / 3.0):
        out = np.zeros(1, dtype=np.float32)
        prepare_artifact_execution(artifact, {names['x']: x, names['out']: out}).run()
        u = np.float32(x)
        expected = max(np.float32(0.0), np.float32(1.0) - u)
        assert float(out[0]) == float(expected)


_INT_ACTUAL_TO_UINT_FORMAL = '''#version 430
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer UWords { uint uwords[]; };
layout(std430, binding = 1) buffer IWords { int iwords[]; };
uint bump(uint x) { return x + 1u; }
void main() {
    uwords[0] = bump(7u);
    uwords[1] = bump(2);
    iwords[1] = 3;
}'''


def test_int_literal_actual_takes_its_uint_formal_type():
    # GLSL converts the int literal ``2`` to the ``uint`` formal at the call
    # site (issue 8f9fd379); the ingested literal is declared uint32.
    result = lower_glsl_source_to_ast(_INT_ACTUAL_TO_UINT_FORMAL)
    assert result.complete, result.shortfall_report()
    main = next(node for node in result.module.body
                if isinstance(node, ast.FunctionDef) and node.name == 'main')
    widths = {statement.value.value: statement.annotation.value
              for statement in main.body if isinstance(statement, ast.AnnAssign)
              and isinstance(statement.value, ast.Constant)
              and statement.value.value in (2, 7)}
    assert widths == {7: 'uint32', 2: 'uint32'}


def test_int_variable_actual_takes_the_uint_bit_conversion():
    # A non-literal int actual (read from storage, so the literal fast path
    # cannot apply) goes through the explicit ``uint(int)`` constructor:
    # the call's actual is ``int_bits_to_uint(n)`` (issue 8f9fd379).
    source = '''#version 430
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer UWords { uint uwords[]; };
layout(std430, binding = 1) buffer IWords { int iwords[]; };
uint bump(uint x) { return x + 1u; }
void main() {
    int n = iwords[0];
    uwords[1] = bump(n);
}'''
    result = lower_glsl_source_to_ast(source)
    assert result.complete, result.shortfall_report()
    main = next(node for node in result.module.body
                if isinstance(node, ast.FunctionDef) and node.name == 'main')
    calls = [node for node in ast.walk(main) if isinstance(node, ast.Call)
             and isinstance(node.func, ast.Name) and node.func.id == 'bump']
    assert len(calls) == 1
    (actual,) = calls[0].args
    assert isinstance(actual, ast.Call), ast.unparse(actual)
    assert isinstance(actual.func, ast.Name)
    assert actual.func.id == 'int_bits_to_uint'
    assert [ast.unparse(arg) for arg in actual.args] == ['n']


def test_int_literal_actual_to_uint_formal_runs_at_depth_zero():
    import tempfile
    from pathlib import Path
    import numpy as np
    from src.common.tensors.abstraction import AbstractTensor
    from src.common.tensors.accelerator_backends.c_backend_llvm_ssa import (
        c_backend_repository_ssa_reference,
    )
    from src.compiler.extraction_contract import ExtractionContract
    from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
    from src.compiler.ssa_llvm_backend import (
        compile_artifact, emit_ssa_function_to_llvm, prepare_artifact_execution,
    )
    from src.compiler.work_contract import (
        active_contract, scoped_work_contract, with_expansion_policy,
    )
    # Before: the one ``bump`` body received a uint32 and an int32 actual
    # ("native union alternative has conflicting physical ProgramABI").
    result = lower_glsl_source_to_ast(_INT_ACTUAL_TO_UINT_FORMAL)
    assert result.complete, result.shortfall_report()
    root = Path(__file__).resolve().parents[1]
    span = {'function': '*', 'storage': 'span', 'rank': 1,
            'python_type': 'src.common.tensors.abstraction.AbstractTensor'}
    contract = ExtractionContract(
        root / 'extraction_contracts/program_extraction.yaml'
    ).with_program_abi({'records': {}, 'bindings': [], 'values': [
        {**span, 'parameter': 'uwords', 'dtype': 'uint32'},
        {**span, 'parameter': 'iwords', 'dtype': 'int32'},
    ]}).with_execution_file(
        root / 'extraction_contracts/vehicle_full_native_execution.yaml')
    depth_zero = with_expansion_policy(active_contract(), {
        'inline_depth': 0, 'custom_version_depth': 0, 'unroll_depth': 0,
    })
    with scoped_work_contract(depth_zero):
        module, _outputs, exports = lower_ast_source_to_ssa(
            ast.unparse(result.module), 'main', extraction_contract=contract,
            python_bindings={'AbstractTensor': AbstractTensor},
            tensor_ssa_reference=c_backend_repository_ssa_reference(),
            runtime_closure_only=True, progress_bars=False)
    entry = exports[0]
    names = dict(module.functions[entry].metadata['parameter_names'])
    emitted = emit_ssa_function_to_llvm(module, entry)
    assert not emitted.shortfalls
    artifact = compile_artifact(emitted, directory=tempfile.mkdtemp())
    uwords = np.zeros(2, dtype=np.uint32)
    iwords = np.zeros(2, dtype=np.int32)
    prepare_artifact_execution(
        artifact, {names['uwords']: uwords, names['iwords']: iwords}).run()
    assert uwords.tolist() == [8, 3]
    assert iwords.tolist() == [0, 3]


_UINT_ADD_WRAPS_IN_SPECIALIZATION = '''#version 430
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer UWords { uint uwords[]; };
layout(std430, binding = 1) buffer IWords { int iwords[]; };
uint bump(uint x) { return x + 1u; }
void main() {
    uwords[0] = bump(4294967295u);
    uwords[1] = bump(7u);
    iwords[1] = 3;
}'''


def test_uint_add_wraps_in_default_depth_specialization():
    # Issue 250c1b07: at the default expansion depth the specialized copy of
    # ``bump`` folded ``x + 1u`` with x = 4294967295 to the Python int
    # 4294967296 and materialized it as uint32 ("materialization
    # dtype='uint32', exact integer domain='int64'").  GLSL uint arithmetic
    # wraps modulo 2**32, as the native add does at depth 0.
    import tempfile
    from pathlib import Path
    import numpy as np
    from src.common.tensors.abstraction import AbstractTensor
    from src.common.tensors.accelerator_backends.c_backend_llvm_ssa import (
        c_backend_repository_ssa_reference,
    )
    from src.compiler.extraction_contract import ExtractionContract
    from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
    from src.compiler.ssa_llvm_backend import (
        compile_artifact, emit_ssa_function_to_llvm, prepare_artifact_execution,
    )
    result = lower_glsl_source_to_ast(_UINT_ADD_WRAPS_IN_SPECIALIZATION)
    assert result.complete, result.shortfall_report()
    root = Path(__file__).resolve().parents[1]
    span = {'function': '*', 'storage': 'span', 'rank': 1,
            'python_type': 'src.common.tensors.abstraction.AbstractTensor'}
    contract = ExtractionContract(
        root / 'extraction_contracts/program_extraction.yaml'
    ).with_program_abi({'records': {}, 'bindings': [], 'values': [
        {**span, 'parameter': 'uwords', 'dtype': 'uint32'},
        {**span, 'parameter': 'iwords', 'dtype': 'int32'},
    ]}).with_execution_file(
        root / 'extraction_contracts/vehicle_full_native_execution.yaml')
    module, _outputs, exports = lower_ast_source_to_ssa(
        ast.unparse(result.module), 'main', extraction_contract=contract,
        python_bindings={'AbstractTensor': AbstractTensor},
        tensor_ssa_reference=c_backend_repository_ssa_reference(),
        runtime_closure_only=True, progress_bars=False)
    assert any('__bump__specialized_' in name for name in module.functions)
    entry = exports[0]
    names = dict(module.functions[entry].metadata['parameter_names'])
    emitted = emit_ssa_function_to_llvm(module, entry)
    assert not emitted.shortfalls
    artifact = compile_artifact(emitted, directory=tempfile.mkdtemp())
    uwords = np.zeros(2, dtype=np.uint32)
    iwords = np.zeros(2, dtype=np.int32)
    prepare_artifact_execution(
        artifact, {names['uwords']: uwords, names['iwords']: iwords}).run()
    assert uwords.tolist() == [0, 8]
    assert iwords.tolist() == [0, 3]


_UINT_FOLD_BESIDE_DYNAMIC_ACTUAL = '''#version 430
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer UWords { uint uwords[]; };
layout(std430, binding = 1) buffer IWords { int iwords[]; };
uint bump(uint x) { return x + 1u; }
void main() {
    int k = iwords[0];
    uwords[0] = bump(uint(k));
    uwords[1] = bump(7u);
    iwords[1] = 3;
}'''


def _run_uint_fold_beside_dynamic_actual(depth_zero):
    import tempfile
    from pathlib import Path
    import numpy as np
    from src.common.tensors.abstraction import AbstractTensor
    from src.common.tensors.accelerator_backends.c_backend_llvm_ssa import (
        c_backend_repository_ssa_reference,
    )
    from src.compiler.extraction_contract import ExtractionContract
    from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
    from src.compiler.ssa_llvm_backend import (
        compile_artifact, emit_ssa_function_to_llvm, prepare_artifact_execution,
    )
    from src.compiler.work_contract import (
        active_contract, scoped_work_contract, with_expansion_policy,
    )
    result = lower_glsl_source_to_ast(_UINT_FOLD_BESIDE_DYNAMIC_ACTUAL)
    assert result.complete, result.shortfall_report()
    root = Path(__file__).resolve().parents[1]
    span = {'function': '*', 'storage': 'span', 'rank': 1,
            'python_type': 'src.common.tensors.abstraction.AbstractTensor'}
    contract = ExtractionContract(
        root / 'extraction_contracts/program_extraction.yaml'
    ).with_program_abi({'records': {}, 'bindings': [], 'values': [
        {**span, 'parameter': 'uwords', 'dtype': 'uint32'},
        {**span, 'parameter': 'iwords', 'dtype': 'int32'},
    ]}).with_execution_file(
        root / 'extraction_contracts/vehicle_full_native_execution.yaml')
    policy = active_contract()
    if depth_zero:
        policy = with_expansion_policy(policy, {
            'inline_depth': 0, 'custom_version_depth': 0, 'unroll_depth': 0,
        })
    with scoped_work_contract(policy):
        module, _outputs, exports = lower_ast_source_to_ssa(
            ast.unparse(result.module), 'main', extraction_contract=contract,
            python_bindings={'AbstractTensor': AbstractTensor},
            tensor_ssa_reference=c_backend_repository_ssa_reference(),
            runtime_closure_only=True, progress_bars=False)
    entry = exports[0]
    names = dict(module.functions[entry].metadata['parameter_names'])
    emitted = emit_ssa_function_to_llvm(module, entry)
    assert not emitted.shortfalls
    artifact = compile_artifact(emitted, directory=tempfile.mkdtemp())
    uwords = np.zeros(2, dtype=np.uint32)
    iwords = np.array([-1, 0], dtype=np.int32)
    prepare_artifact_execution(
        artifact, {names['uwords']: uwords, names['iwords']: iwords}).run()
    return uwords.tolist(), iwords.tolist()


@pytest.mark.parametrize('depth_zero', [True, False],
                         ids=['depth0', 'default_depth'])
def test_proven_uint_fold_beside_dynamic_actual_keeps_declared_width(
        depth_zero):
    # Issue 250c1b07 part 2: with one dynamic actual beside ``bump(7u)``,
    # the planner's structural fold proved ``x + 1u`` == 8 (PROVEN_LITERAL)
    # and the shell made it a Const uint32, but its receipt cited only the
    # copy's canonical identity, which has no VALUE_TYPE_ABI row; the final
    # audit refused it ("materialization dtype='uint32', exact integer
    # domain='int64'").  The receipt now cites the proven literal and the
    # operands' ABI cells, and the audit accepts the width they agree on.
    # Both depths must run (reviews be7e5c3e comments 1001/1002).
    assert _run_uint_fold_beside_dynamic_actual(depth_zero) == (
        [0, 8], [-1, 3])


@pytest.mark.parametrize('consumer', [
    'src.compiler.fortran_c_shell', 'src.compiler.identity_concordance',
])
def test_proven_uint_fold_needs_copy_binding_at_each_consumer(
        monkeypatch, consumer):
    # Reviews be7e5c3e comments 1001/1002 (issue 250c1b07): the shell
    # receipt and the final audit each bind the shared proven_literal row
    # to the receiving copy with ``proven_literal_copy_scope``.  Both import
    # it from ``concorded_literals`` at the call, so the helper is gated by
    # its caller: when one consumer gets no proving copy, the default-depth
    # specialization of ``bump`` must lose its width evidence and be
    # refused, so each call site is shown to carry the case.
    import sys
    import src.compiler.concorded_literals as literals
    from src.compiler.identity_concordance import ConcordanceRefusal
    original = literals.proven_literal_copy_scope
    callers = []

    def gated(*args, **kwargs):
        caller = sys._getframe(1).f_globals.get('__name__', '')
        callers.append(caller)
        if caller == consumer:
            return None
        return original(*args, **kwargs)

    monkeypatch.setattr(literals, 'proven_literal_copy_scope', gated)
    with pytest.raises(ConcordanceRefusal, match=(
            r"materialization dtype='uint32', exact integer domain='int64'")):
        _run_uint_fold_beside_dynamic_actual(False)
    assert consumer in callers


_FIXED_WIDTH_FOLDS_WRAP = '''#version 430
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer UWords { uint uwords[]; };
layout(std430, binding = 1) buffer IWords { int iwords[]; };
uint drop(uint x) { return x - 1u; }
int inc(int x) { return x + 1; }
int dec(int x) { return x - 1; }
void main() {
    uwords[0] = drop(0u);
    uwords[1] = drop(9u);
    iwords[0] = inc(2147483647);
    iwords[1] = dec(2147483647);
    iwords[2] = inc(5);
    iwords[3] = dec(5);
}'''


def test_fixed_width_folds_wrap_signed_and_unsigned_subtraction():
    # Review a8976d53 / issue 250c1b07: the declared-width reduction of a
    # folded Add/Sub must also cover unsigned subtraction underflow
    # (0u - 1u -> 4294967295) and signed two's complement overflow
    # (int max + 1 -> int min), as the native ops wrap at depth 0.
    # dec(2147483647), inc(5), dec(5) and drop(9u) are in-range controls.
    # An int min actual (`-2147483647 - 1`) is covered by
    # test_folded_arithmetic_actual_keeps_declared_width.
    import tempfile
    from pathlib import Path
    import numpy as np
    from src.common.tensors.abstraction import AbstractTensor
    from src.common.tensors.accelerator_backends.c_backend_llvm_ssa import (
        c_backend_repository_ssa_reference,
    )
    from src.compiler.extraction_contract import ExtractionContract
    from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
    from src.compiler.ssa_llvm_backend import (
        compile_artifact, emit_ssa_function_to_llvm, prepare_artifact_execution,
    )
    result = lower_glsl_source_to_ast(_FIXED_WIDTH_FOLDS_WRAP)
    assert result.complete, result.shortfall_report()
    root = Path(__file__).resolve().parents[1]
    span = {'function': '*', 'storage': 'span', 'rank': 1,
            'python_type': 'src.common.tensors.abstraction.AbstractTensor'}
    contract = ExtractionContract(
        root / 'extraction_contracts/program_extraction.yaml'
    ).with_program_abi({'records': {}, 'bindings': [], 'values': [
        {**span, 'parameter': 'uwords', 'dtype': 'uint32'},
        {**span, 'parameter': 'iwords', 'dtype': 'int32'},
    ]}).with_execution_file(
        root / 'extraction_contracts/vehicle_full_native_execution.yaml')
    module, _outputs, exports = lower_ast_source_to_ssa(
        ast.unparse(result.module), 'main', extraction_contract=contract,
        python_bindings={'AbstractTensor': AbstractTensor},
        tensor_ssa_reference=c_backend_repository_ssa_reference(),
        runtime_closure_only=True, progress_bars=False)
    for callee in ('drop', 'inc', 'dec'):
        assert any(f'__{callee}__specialized_' in name
                   for name in module.functions), callee
    entry = exports[0]
    names = dict(module.functions[entry].metadata['parameter_names'])
    emitted = emit_ssa_function_to_llvm(module, entry)
    assert not emitted.shortfalls
    artifact = compile_artifact(emitted, directory=tempfile.mkdtemp())
    uwords = np.zeros(2, dtype=np.uint32)
    iwords = np.zeros(4, dtype=np.int32)
    prepare_artifact_execution(
        artifact, {names['uwords']: uwords, names['iwords']: iwords}).run()
    assert uwords.tolist() == [4294967295, 8]
    assert iwords.tolist() == [-2147483648, 2147483646, 6, 4]


_FOLDED_ARITHMETIC_ACTUAL = '''#version 430
layout(local_size_x = 1) in;
layout(std430, binding = 1) buffer IWords { int iwords[]; };
int dec(int x) { return x - 1; }
void main() {
    iwords[0] = dec(-2147483647 - 1);
    iwords[1] = dec(3 + 4);
}'''


def test_folded_arithmetic_actual_keeps_declared_width():
    # Issue 250c1b07: an actual written as int arithmetic is folded to a
    # Constant that no binding holds.  Its specialization carried no dtype,
    # so the copy's formal materialized -2147483648 as int64 and final
    # concordance refused "materialization dtype='int64', exact integer
    # domain='int32'".  The folded constant keeps its own int32
    # declaration; dec(int min) wraps to int max, as at depth 0.
    import tempfile
    from pathlib import Path
    import numpy as np
    from src.common.tensors.abstraction import AbstractTensor
    from src.common.tensors.accelerator_backends.c_backend_llvm_ssa import (
        c_backend_repository_ssa_reference,
    )
    from src.compiler.extraction_contract import ExtractionContract
    from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
    from src.compiler.ssa_llvm_backend import (
        compile_artifact, emit_ssa_function_to_llvm, prepare_artifact_execution,
    )
    result = lower_glsl_source_to_ast(_FOLDED_ARITHMETIC_ACTUAL)
    assert result.complete, result.shortfall_report()
    root = Path(__file__).resolve().parents[1]
    span = {'function': '*', 'storage': 'span', 'rank': 1,
            'python_type': 'src.common.tensors.abstraction.AbstractTensor'}
    contract = ExtractionContract(
        root / 'extraction_contracts/program_extraction.yaml'
    ).with_program_abi({'records': {}, 'bindings': [], 'values': [
        {**span, 'parameter': 'iwords', 'dtype': 'int32'},
    ]}).with_execution_file(
        root / 'extraction_contracts/vehicle_full_native_execution.yaml')
    module, _outputs, exports = lower_ast_source_to_ssa(
        ast.unparse(result.module), 'main', extraction_contract=contract,
        python_bindings={'AbstractTensor': AbstractTensor},
        tensor_ssa_reference=c_backend_repository_ssa_reference(),
        runtime_closure_only=True, progress_bars=False)
    assert any('__dec__specialized_' in name for name in module.functions)
    entry = exports[0]
    names = dict(module.functions[entry].metadata['parameter_names'])
    emitted = emit_ssa_function_to_llvm(module, entry)
    assert not emitted.shortfalls
    artifact = compile_artifact(emitted, directory=tempfile.mkdtemp())
    iwords = np.zeros(2, dtype=np.int32)
    prepare_artifact_execution(artifact, {names['iwords']: iwords}).run()
    assert iwords.tolist() == [2147483647, 6]


def test_folded_actual_declaration_fallback_boundaries(monkeypatch):
    # Review ef22a0f4: the fallback of _source_declared_scalar_dtype (an
    # argument no binding declares takes its own local_scalar_annotation)
    # holds only for a Constant whose declaration is a row of the caller's
    # own authored function.  A non-Constant node, a row owned by another
    # function, and a bare literal with no declaration (a plain Python
    # ``dec(7)``) all declare nothing.
    from types import SimpleNamespace
    import networkx as nx
    from src.compiler import identity_concordance
    from src.compiler.concordance_declarations import ANNOTATION_DECLARATION
    from src.compiler.glsl_deployment_strategy import (
        _source_declared_scalar_dtype,
    )
    own = ('glsl', 'main', '__glsl_literal_0')
    foreign = ('glsl', 'dec', '__glsl_literal_0')
    rows = {own: SimpleNamespace(annotation='int32'),
            foreign: SimpleNamespace(annotation='int32')}
    page = SimpleNamespace(latest=lambda row: rows.get(tuple(row)))
    book = SimpleNamespace(pages={ANNOTATION_DECLARATION.name: page},
                           latest_ref=lambda *_args: None)
    monkeypatch.setattr(identity_concordance, 'current_identity_book',
                        lambda: book)
    G = nx.DiGraph()
    G.graph.update(authored_function_identity=('glsl', 'main'),
                   identity_table={})

    def annotated(row):
        cell = SimpleNamespace(page=ANNOTATION_DECLARATION, row=row)
        return {'local_scalar_annotation': ('int32', cell)}

    G.add_node(1, type='Constant', op='const', value=-2147483648,
               attributes=annotated(own))
    G.add_node(2, type='Constant', op='const', value=7,
               attributes=annotated(foreign))
    G.add_node(3, type='BinOp', op='sub', attributes=annotated(own))
    G.add_node(4, type='Constant', op='const', value=7, attributes={})
    graph = SimpleNamespace(G=G)
    assert _source_declared_scalar_dtype(graph, 1) == 'int32'
    assert _source_declared_scalar_dtype(graph, 2) is None
    assert _source_declared_scalar_dtype(graph, 3) is None
    assert _source_declared_scalar_dtype(graph, 4) is None
