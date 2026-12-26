# Small programs that stop the compiler, and the ones that must keep lowering

Turing `python-rows-compiled` `618cfe89a`, 2026-12-25. 44 programs, each lowered once with `lower_ast_source_to_ssa`: 15 lower, 29 stop. 'Lowers' means the final concordance passed; these runs did not emit or execute native code.

Run one from a Turing checkout with the system Python 3.11: `python <this folder>/repros.py CASE`. Sources and port kinds are in `repro_cases.json`. Bytes ports are int64 rank-1 spans, one element per byte, declared `builtins.bytes`.

Wanted for every case: it lowers, runs natively, and returns what Python returns. 'Python' below is CPython's own answer for the sample input.

## Dataclass and object state (main session's decision: carry fields on the existing instance-state route)

`H` lowers and must keep lowering. Pinned test touched: `tests/test_class_construction_refusals.py`. `L` pins `record_stored_by_call`. The real row behind these is `freight_lift_control.step`; `module_global_object` is the shape of `_nodus_dt_policy.steer`.

### H_direct_object_fields

Ports: `{"x": "float64", "dt": "float64"}`

```python
from dataclasses import dataclass, field
@dataclass
class Pack:
    oil_l: float = 0.
    temp_k: float = 293.15
    heat_w: float = 0.
    def step(self, dt, flow):
        self.temp_k += dt * flow
        return {"delivered": flow * .5, "t": self.temp_k}
@dataclass
class Machine:
    identity: str
    parts: list = field(default_factory=list)
    hpu: Pack | None = None
def cabinet() -> Machine:
    m = Machine(identity="x", hpu=Pack(oil_l=360.))
    pass
    return m
def root(x, dt):
    pack = Pack(oil_l=360.)
    pack.temp_k = max(293.15, x)
    pack.heat_w = dt * 3.
    return (pack.oil_l * 2., pack.temp_k + pack.heat_w)
```

Python: `root(x=0.75, dt=0.75)` is `(720.0, 295.4)`

Now:

```
LOWERED in 13 s
```

### I_factory_optional_field

Ports: `{"x": "float64", "dt": "float64"}`

```python
from dataclasses import dataclass, field
@dataclass
class Pack:
    oil_l: float = 0.
    temp_k: float = 293.15
    heat_w: float = 0.
    def step(self, dt, flow):
        self.temp_k += dt * flow
        return {"delivered": flow * .5, "t": self.temp_k}
@dataclass
class Machine:
    identity: str
    parts: list = field(default_factory=list)
    hpu: Pack | None = None
def cabinet() -> Machine:
    m = Machine(identity="x", hpu=Pack(oil_l=360.))
    pass
    return m
def root(x, dt):
    pack = cabinet().hpu
    pack.temp_k = max(293.15, x)
    pack.heat_w = dt * 3.
    return (pack.oil_l * 2., pack.temp_k + pack.heat_w)
```

Python: `root(x=0.75, dt=0.75)` is `(720.0, 295.4)`

Now:

```
STOP at 15 s, ConcordanceRefusal: record constructor requires a complete physical schema, but only an exact projection view is available: record='Machine', fields=('identity', 'hpu')
  raised at abi_record_for_call:37575 <- _class_surface_ssa_program:37607 <- _lower_resolved_process_graph_deployment:68459 <- _lower_ast_source_to_ssa_impl:71633
```

### J_factory_plain_field

Ports: `{"x": "float64", "dt": "float64"}`

```python
from dataclasses import dataclass, field
@dataclass
class Pack:
    oil_l: float = 0.
    temp_k: float = 293.15
    heat_w: float = 0.
    def step(self, dt, flow):
        self.temp_k += dt * flow
        return {"delivered": flow * .5, "t": self.temp_k}
@dataclass
class Machine:
    identity: str
    parts: list = field(default_factory=list)
    hpu: Pack = None
def cabinet() -> Machine:
    m = Machine(identity="x", hpu=Pack(oil_l=360.))
    pass
    return m
def root(x, dt):
    pack = cabinet().hpu
    pack.temp_k = max(293.15, x)
    pack.heat_w = dt * 3.
    return (pack.oil_l * 2., pack.temp_k + pack.heat_w)
```

Python: `root(x=0.75, dt=0.75)` is `(720.0, 295.4)`

Now:

```
STOP at 15 s, ConcordanceRefusal: record constructor requires a complete physical schema, but only an exact projection view is available: record='Machine', fields=('identity', 'hpu')
  raised at abi_record_for_call:37575 <- _class_surface_ssa_program:37607 <- _lower_resolved_process_graph_deployment:68459 <- _lower_ast_source_to_ssa_impl:71633
```

### K_factory_mutated_list

Ports: `{"x": "float64", "dt": "float64"}`

```python
from dataclasses import dataclass, field
@dataclass
class Pack:
    oil_l: float = 0.
    temp_k: float = 293.15
    heat_w: float = 0.
    def step(self, dt, flow):
        self.temp_k += dt * flow
        return {"delivered": flow * .5, "t": self.temp_k}
@dataclass
class Machine:
    identity: str
    parts: list = field(default_factory=list)
    hpu: Pack | None = None
def cabinet() -> Machine:
    m = Machine(identity="x", hpu=Pack(oil_l=360.))
    m.parts = [1, 2]
    return m
def root(x, dt):
    pack = cabinet().hpu
    pack.temp_k = max(293.15, x)
    pack.heat_w = dt * 3.
    return (pack.oil_l * 2., pack.temp_k + pack.heat_w)
```

Python: `root(x=0.75, dt=0.75)` is `(720.0, 295.4)`

Now:

```
STOP at 16 s, ConcordanceRefusal: record constructor requires a complete physical schema, but only an exact projection view is available: record='Machine', fields=('identity', 'hpu')
  raised at abi_record_for_call:37575 <- _class_surface_ssa_program:37607 <- _lower_resolved_process_graph_deployment:68459 <- _lower_ast_source_to_ssa_impl:71633
```

### L_method_dict_result

Ports: `{"x": "float64", "dt": "float64"}`

```python
from dataclasses import dataclass, field
@dataclass
class Pack:
    oil_l: float = 0.
    temp_k: float = 293.15
    heat_w: float = 0.
    def step(self, dt, flow):
        self.temp_k += dt * flow
        return {"delivered": flow * .5, "t": self.temp_k}
@dataclass
class Machine:
    identity: str
    parts: list = field(default_factory=list)
    hpu: Pack | None = None
def cabinet() -> Machine:
    m = Machine(identity="x", hpu=Pack(oil_l=360.))
    pass
    return m
def root(x, dt):
    pack = Pack(oil_l=360.)
    pack.temp_k = max(293.15, x)
    s = pack.step(dt, 2.)
    return (pack.oil_l * s["delivered"], pack.temp_k)
```

Python: `root(x=0.75, dt=0.75)` is `(360.0, 294.65)`

Now:

```
STOP at 2 s, ValueError: local record field read after a call that may store into it has no reloaded value: pack.oil_l at line 23 (record_stored_by_call)
  raised at resolve_expression_value:13519 <- resolve_expression:12633 <- resolve_expression_value:16067 <- resolve_expression:12633
```

### M_factory_method_dict

Ports: `{"x": "float64", "dt": "float64"}`

```python
from dataclasses import dataclass, field
@dataclass
class Pack:
    oil_l: float = 0.
    temp_k: float = 293.15
    heat_w: float = 0.
    def step(self, dt, flow):
        self.temp_k += dt * flow
        return {"delivered": flow * .5, "t": self.temp_k}
@dataclass
class Machine:
    identity: str
    parts: list = field(default_factory=list)
    hpu: Pack | None = None
def cabinet() -> Machine:
    m = Machine(identity="x", hpu=Pack(oil_l=360.))
    m.parts = [1, 2]
    return m
def root(x, dt):
    pack = cabinet().hpu
    pack.temp_k = max(293.15, x)
    s = pack.step(dt, 2.)
    return (pack.oil_l * s["delivered"], pack.temp_k)
```

Python: `root(x=0.75, dt=0.75)` is `(360.0, 294.65)`

Now:

```
STOP at 15 s, ValueError: value 10 (Indexed in function 'root') was consumed as a host scalar but class resolution returned missing_source_value_class and there is no planned scalar dtype
  raised at _refuse_unsettled_host_scalars:6131 <- _build_shell_hierarchy_plan:9697 <- refresh_hierarchy_plan:43566 <- _class_surface_ssa_program:31060
```

### module_global_object

Ports: `{"x": "float64", "reset": "int64"}`

```python
class Controller:
    def __init__(self):
        self.total = 0.0
    def update(self, x):
        self.total += x
        return self.total

_controller = Controller()

def root(x, reset):
    global _controller
    if reset:
        _controller = Controller()
    return _controller.update(x)
```

Python: `root(x=0.75, reset=2)` is `0.75`

Now:

```
STOP at 16 s, ConcordanceRefusal: final concordance refused 1 finding(s):
repro__root value 7: the source returns 1 value(s), but a Ret in block if_merge returns none
  raised at _run_source_lowering:73148 <- lower_ast_source_to_ssa:72751 <- <module>:31
```


## Bytes as 8-byte words (owner's answer: identity-table entries on shl/shr/bitand/bitor/bitcast, bitcast widened to 64-bit pairs)

`pcb_roundtrip_i64` is `engine_toy/pcb.py` pack and unpack as written, with the format taken from a module dictionary by a literal key: what `print_packet` needs. `frombuffer_*` is what the slime stage and the cycle rows need.

### struct_iter_unpack_i64

Ports: `{"request": "bytes"}`

```python
def root(request):
    import struct
    packet = [v for (v,) in struct.iter_unpack("<q", bytes(request))]
    return packet[0]
```

Python: `root(request=b'\x05\x01\x00\x00\x00\x00\x00\x00\xff\x02\x00\x00\x00\x00\x00\x00')` is `261`

Now:

```
STOP at 12 s, ValueError: region value 11 has no settled dtype in the region's value records: function='repro__root' scope=("lexical_reads:('repro', 'root')|fork", 1) region='region_0' captures=(12,) occurrences=(('Indexed', (11,), (12, 4)),) recorded=(4,)
  raised at value:935 <- plan_region_to_ssa_instrs:1125 <- expand_plan_regions:289 <- lower_control_sections_to_ssa:32385
```

### struct_iter_unpack_f64

Ports: `{"request": "bytes"}`

```python
def root(request):
    import struct
    packet = [v for (v,) in struct.iter_unpack("<d", bytes(request))]
    return packet[0]
```

Python: `root(request=b'\x00\x00\x00\x00\x00\x00\x02\xc0\xfc\xa9\xf1\xd2MbP?')` is `-2.25`

Now:

```
STOP at 11 s, ValueError: region value 11 has no settled dtype in the region's value records: function='repro__root' scope=("lexical_reads:('repro', 'root')|fork", 1) region='region_0' captures=(12,) occurrences=(('Indexed', (11,), (12, 4)),) recorded=(4,)
  raised at value:935 <- plan_region_to_ssa_instrs:1125 <- expand_plan_regions:289 <- lower_control_sections_to_ssa:32385
```

### struct_pack_join_i64

Ports: `{"a": "int64", "b": "int64"}`

```python
def root(a, b):
    import struct
    return b"".join(struct.pack("<q", int(v)) for v in (a, b))
```

Python: `root(a=-7, b=1099511627779)` is `b'\xf9\xff\xff\xff\xff\xff\xff\xff\x03\x00\x00\x00\x00\x01\x00\x00'`

Now:

```
STOP at 15 s, ConcordanceRefusal: final concordance refused 3 finding(s):
repro__root value 6: dtype=int64 accounting_keys=['iterable_element_dtype', 'iterable_target_value_id', 'linked_parameter_provenance', 'native_exact_type', 'source_execution_receipt']
repro__root value 9: dtype=None accounting_keys=['source_execution_receipt']
repro__root value 13: the source returns 1 value(s), but a Ret in block loop_exit returns none
  raised at _run_source_lowering:73148 <- lower_ast_source_to_ssa:72751 <- <module>:31
```

### struct_pack_join_f64

Ports: `{"a": "float64", "b": "float64"}`

```python
def root(a, b):
    import struct
    return b"".join(struct.pack("<d", v) for v in (a, b))
```

Python: `root(a=-0.1, b=3.5)` is `b'\x9a\x99\x99\x99\x99\x99\xb9\xbf\x00\x00\x00\x00\x00\x00\x0c@'`

Now:

```
STOP at 14 s, ConcordanceRefusal: final concordance refused 3 finding(s):
repro__root value 7: dtype=None accounting_keys=['linked_parameter_provenance', 'source_execution_receipt']
repro__root value 6: dtype=None accounting_keys=['source_execution_receipt']
repro__root value 11: the source returns 1 value(s), but a Ret in block loop_exit returns none
  raised at _run_source_lowering:73148 <- lower_ast_source_to_ssa:72751 <- <module>:31
```

### pcb_roundtrip_i64

Ports: `{"request": "bytes"}`

```python
PACK = {"f64": "<d", "i32": "<i", "i64": "<q", "bool": "<B"}

def pack(values, element):
    import struct
    return b"".join(struct.pack(PACK[element], v if element == "f64" else int(v)) for v in values)

def unpack(data, element):
    import struct
    return [v for (v,) in struct.iter_unpack(PACK[element], bytes(data))]

def root(request):
    packet = unpack(request, "i64")
    order, paper = packet
    return pack((order, paper + 1), "i64")
```

Python: `root(request=b'\x05\x01\x00\x00\x00\x00\x00\x00\xff\x02\x00\x00\x00\x00\x00\x00')` is `b'\x05\x01\x00\x00\x00\x00\x00\x00\x00\x03\x00\x00\x00\x00\x00\x00'`

Now:

```
STOP at 20 s, ValueError: region value 1 (input 'v' in function 'pack') has no settled dtype in the tensor, specialization, node, descriptor, planned scalar types, its operands, its call actuals or domain
  raised at _decide_value_shape:9511 <- _typed_value_shape:9525 <- <genexpr>:9535 <- <genexpr>:9532
```

### frombuffer_f64

Ports: `{"request": "bytes", "lanes": "int64"}`

```python
import numpy as np

def root(request, lanes):
    rows = np.frombuffer(request, np.float64, 5 * lanes).reshape(5, lanes)
    return float(rows[2].max())
```

Python: `root(request=b'\x00\x00\x00\x00\x00\x00\x0c\xc0\x00\x00\x00\x00\x00\x00\x04\xc0\x00\x00\x00\x00\x00\x00\xf8\xbf\x00\x00\x00\x00\x00\x00\xe0\xbf\x00\x00\x00\x00\x00\x00\xe0?\x00\x00\x00\x00\x00\x00\xf8?\x00\x00\x00\x00\x00\x00\x04@\x00\x00\x00\x00\x00\x00\x0c@\x00\x00\x00\x00\x00\x00\x12@\x00\x00\x00\x00\x00\x00\x16@', lanes=2)` is `1.5`

Now:

```
STOP at 13 s, ValueError: region value 7 has no settled dtype in the region's value records: function='repro__root' scope=("lexical_reads:('repro', 'root')|fork", 1) region='region_1' captures=(4, 0) occurrences=(('reshape', (7,), (4, 6, 0)),) recorded=(0, 6)
  raised at value:935 <- plan_region_to_ssa_instrs:1125 <- lower:267 <- run:58
```

### frombuffer_tobytes

Ports: `{"request": "bytes", "lanes": "int64"}`

```python
import numpy as np

def root(request, lanes):
    rows = np.frombuffer(request, np.float64, 5 * lanes).reshape(5, lanes)
    out = bytearray(request)
    out[:rows.nbytes] = np.ascontiguousarray(2.0 * rows, np.float64).tobytes()
    return bytes(out)
```

Python: `root(request=b'\x00\x00\x00\x00\x00\x00\x0c\xc0\x00\x00\x00\x00\x00\x00\x04\xc0\x00\x00\x00\x00\x00\x00\xf8\xbf\x00\x00\x00\x00\x00\x00\xe0\xbf\x00\x00\x00\x00\x00\x00\xe0?\x00\x00\x00\x00\x00\x00\xf8?\x00\x00\x00\x00\x00\x00\x04@\x00\x00\x00\x00\x00\x00\x0c@\x00\x00\x00\x00\x00\x00\x12@\x00\x00\x00\x00\x00\x00\x16@\x07\x07', lanes=2)` is `b'\x00\x00\x00\x00\x00\x00\x1c\xc0\x00\x00\x00\x00\x00\x00\x14\xc0\x00\x00\x00\x00\x00\x00\x08\xc0\x00\x00\x00\x00\x00\x00\xf0\xbf\x00\x00\x00\x00\x00\x00\xf0?\x00\x00\x00\x00\x00\x00\x08@\x00\x00\x00\x00\x00\x00\x14@\x00\x00\x00\x00\x00\x00\x1c@\x00\x00\x00\x00\x00\x00"@\x00\x00\x00\x00\x00\x00&@\x07\x07'`

Now:

```
STOP at 13 s, ValueError: region value 7 has no settled dtype in the region's value records: function='repro__root' scope=("lexical_reads:('repro', 'root')|fork", 1) region='region_1' captures=(4, 0) occurrences=(('reshape', (7,), (4, 6, 0)),) recorded=(0, 6)
  raised at value:935 <- plan_region_to_ssa_instrs:1125 <- lower:267 <- run:58
```


## Bytes without words

`return len(x)` at the entry fails for every span class, so it is not a bytes matter. `bytes_of_bytes_two_results` is the slime stage's stop; `isinstance_bytes_or_list` is `fab_chips._lanes`.

### bytes_length

Ports: `{"request": "bytes"}`

```python
def root(request):
    return len(request)
```

Python: `root(request=b'\x05\x01\x00\x00\x00\x00\x00\x00\xff\x02\x00\x00\x00\x00\x00\x00')` is `16`

Now:

```
STOP at 16 s, ConcordanceRefusal: final concordance refused 1 finding(s):
repro__root value 2: the source returns 1 value(s), but a Ret in block entry returns none
  raised at _run_source_lowering:73148 <- lower_ast_source_to_ssa:72751 <- <module>:31
```

### len_ndarray

Ports: `{"request": "ndarray"}`

```python
def root(request):
    return len(request)
```

Python: `root(request=array([ 0.,  1.,  2.,  3.,  4.,  5.,  6.,  7.,  8.,  9., 10., 11.]))` is `12`

Now:

```
STOP at 26 s, ConcordanceRefusal: final concordance refused 1 finding(s):
repro__root value 2: the source returns 1 value(s), but a Ret in block entry returns none
  raised at _run_source_lowering:73148 <- lower_ast_source_to_ssa:72751 <- <module>:31
```

### len_list

Ports: `{"request": "list"}`

```python
def root(request):
    return len(request)
```

Python: `root(request=[1.5, 2.5, 3.5])` is `3`

Now:

```
STOP at 16 s, ConcordanceRefusal: final concordance refused 1 finding(s):
repro__root value 2: the source returns 1 value(s), but a Ret in block entry returns none
  raised at _run_source_lowering:73148 <- lower_ast_source_to_ssa:72751 <- <module>:31
```

### bytes_compcopy

Ports: `{"request": "bytes"}`

```python
def root(request):
    data = bytes(request)
    packet = [data[i] | (data[i + 1] << 8) for i in range(0, len(data), 8)]
    return packet[0]
```

Python: `root(request=b'\x05\x01\x00\x00\x00\x00\x00\x00\xff\x02\x00\x00\x00\x00\x00\x00')` is `261`

Now:

```
STOP at 22 s, ConcordanceRefusal: final concordance refused 1 finding(s):
repro__root value 15: dtype=int64 accounting_keys=['linked_parameter_provenance', 'native_exact_type', 'physical_dtype', 'program_abi_rank', 'program_abi_storage']
  raised at _run_source_lowering:73148 <- lower_ast_source_to_ssa:72751 <- <module>:31
```

### bytes_join

Ports: `{"a": "int64", "b": "int64"}`

```python
def root(a, b):
    return b''.join(bytes([v & 255, (v >> 8) & 255]) for v in (a, b))
```

Python: `root(a=777, b=2)` is `b'\t\x03\x02\x00'`

Now:

```
STOP at 21 s, ConcordanceRefusal: final concordance refused 2 finding(s):
repro__root value 12: dtype=int64 accounting_keys=['iterable_element_dtype', 'iterable_target_value_id', 'linked_parameter_provenance', 'native_exact_type', 'source_execution_receipt']
repro__root value 17: the source returns 1 value(s), but a Ret in block loop_exit returns none
  raised at _run_source_lowering:73148 <- lower_ast_source_to_ssa:72751 <- <module>:31
```

### bytes_byteslist

Ports: `{"a": "int64"}`

```python
def root(a):
    return bytes([a & 255, (a >> 8) & 255])
```

Python: `root(a=777)` is `b'\t\x03'`

Now:

```
STOP at 15 s, ConcordanceRefusal: final concordance refused 2 finding(s):
repro__root value 9: alias of 7 which is never defined
repro__root value 9: the source returns 1 value(s), but a Ret in block entry returns none
  raised at _run_source_lowering:73148 <- lower_ast_source_to_ssa:72751 <- <module>:31
```

### bytearray_store_then_bytes

Ports: `{"field": "bytes", "a": "int64"}`

```python
def root(field, a):
    out = bytearray(field)
    out[0] = a & 255
    return bytes(out)
```

Python: `root(field=b'\x05\x01\x00\x00\x00\x00\x00\x00\xff\x02\x00\x00\x00\x00\x00\x00', a=2)` is `b'\x02\x01\x00\x00\x00\x00\x00\x00\xff\x02\x00\x00\x00\x00\x00\x00'`

Now:

```
STOP at 13 s, ValueError: region value 7 has no settled dtype in the region's value records: function='repro__root' scope=("lexical_reads:('repro', 'root')|fork", 1) region='region_1' captures=(6, 4) occurrences=(('IndexedStore', (7,), (6, 2, 4)),) recorded=(2, 4, 6)
  raised at value:935 <- plan_region_to_ssa_instrs:1125 <- lower:267 <- run:58
```

### bytes_of_bytes_two_results

Ports: `{"state": "bytes", "rk_x": "bytes"}`

```python
def root(state, rk_x):
    return (bytes(state), bytes(rk_x), 1)
```

Python: `root(state=b'\x05\x01\x00\x00\x00\x00\x00\x00\xff\x02\x00\x00\x00\x00\x00\x00', rk_x=b'\x05\x01\x00\x00\x00\x00\x00\x00\xff\x02\x00\x00\x00\x00\x00\x00')` is `(b'\x05\x01\x00\x00\x00\x00\x00\x00\xff\x02\x00\x00\x00\x00\x00\x00', b'\x05\x01\x00\x00\x00\x00\x00\x00\xff\x02\x00\x00\x00\x00\x00\x00', 1)`

Now:

```
STOP at 12 s, ConcordanceRefusal: bytes snapshot before its authored return requires independent storage
  raised at _immutable_bytes_result_source:24959 <- graph_storage_aliases:25226 <- <genexpr>:25242 <- _settle_linked_dynamic_sequences:25239
```

### isinstance_bytes_or_list

Ports: `{"request": "bytes"}`

```python
def _lanes(x):
    return list(x) if isinstance(x, (bytes, bytearray)) else list(x)

def root(request):
    return _lanes(request)[0]
```

Python: `root(request=b'\x05\x01\x00\x00\x00\x00\x00\x00\xff\x02\x00\x00\x00\x00\x00\x00')` is `5`

Now:

```
STOP at 15 s, ConcordanceRefusal: final concordance refused 3 finding(s):
repro___lanes__specialized_ecf22125d6c4 value 2305843010213694172: dtype=int64 accounting_keys=['native_value_union_alternative', 'native_value_union_parameter', 'native_value_union_source_id', 'program_abi_rank', 'program_abi_storage']
repro___lanes__specialized_ecf22125d6c4 value 2305843010213694173: dtype=int64 accounting_keys=['native_value_union_alternative', 'native_value_union_parameter', 'native_value_union_source_id', 'program_abi_rank', 'program_abi_storage']
repro___lanes__specialized_ecf22125d6c4 value 6: alias of 0 which is never defined
  raised at _run_source_lowering:73148 <- lower_ast_source_to_ssa:72751 <- <module>:31
```


## Lists and slices

`slice_comprehension` is reduced from `fab_kpath.unpack` and `returned_list_copy` from `fab_chips.home_cycle`, but both reductions stop with a different message than the real function did (`List 61 lacks one exact element producer`; `returned sequence views disagree about dynamic capacity`). Treat them as stops of their own, not as proof about those two functions.

### slice_comprehension

Ports: `{"body": "ndarray", "a": "int64", "s": "int64"}`

```python
def root(body, a, s):
    deltas = [body[k * s:(k + 1) * s] for k in range(a)]
    return float(deltas[a - 1][0])
```

Python: `root(body=array([ 0.,  1.,  2.,  3.,  4.,  5.,  6.,  7.,  8.,  9., 10., 11.]), a=3, s=4)` is `8.0`

Now:

```
STOP at 17 s, ConcordanceRefusal: final concordance refused 1 finding(s):
repro__root value 8: dtype=opaque_ref accounting_keys=['source_execution_receipt']
  raised at _run_source_lowering:73148 <- lower_ast_source_to_ssa:72751 <- <module>:31
```

### returned_list_copy

Ports: `{"base": "list", "period_s": "float64"}`

```python
def home(base, period_s):
    base = list(base)
    base[0] += period_s
    return base, 1

def root(base, period_s):
    pos, flag = home(base, period_s)
    return pos[0] + flag
```

Python: `root(base=[1.5, 2.5, 3.5], period_s=0.75)` is `3.25`

Now:

```
STOP at 15 s, ValueError: value 6 (Indexed in function 'home') was consumed as a host scalar but class resolution returned missing_source_value_class and there is no planned scalar dtype
  raised at _refuse_unsettled_host_scalars:6131 <- _build_shell_hierarchy_plan:9697 <- _build_shell_hierarchy_plan:7384 <- refresh_hierarchy_plan:43566
```


## A typed port rebound to module constants in the entry

`C` is the same code behind a helper; it lowers and must keep lowering.

### A_branch_const_then_int

Ports: `{"a": "float64", "mode": "float64"}`

```python
GRID, PARALLEL, ISLAND = 0, 1, 2
def root(a, mode):
    if not (a > 1.):
        mode = GRID
    elif a <= .9:
        mode = ISLAND
    else:
        mode = PARALLEL
    return (int(mode), a*2.)
```

Python: `root(a=0.75, mode=0.75)` is `(0, 1.5)`

Now:

```
STOP at 12 s, ValueError: native union Phi has an incoming value without exact type evidence: result=15, incoming=(12, 13), binding='conditional_carried_native_type_tag'
  raised at merge_native_type_tags:17764 <- lower_conditional:22513 <- _lower:13690 <- lower:13519
```

### B_compare_and_assign

Ports: `{"a": "float64", "mode": "float64"}`

```python
GRID, PARALLEL, ISLAND = 0, 1, 2
def root(a, mode):
    cheaper = a < 2.*(1.-.05 if mode == GRID else 1.+.05)
    if not cheaper:
        mode = GRID
    elif a <= .9:
        mode = ISLAND
    else:
        mode = PARALLEL
    out = a if mode == ISLAND else a*.8 if mode == PARALLEL else 0.
    return (int(mode), out)
```

Python: `root(a=0.75, mode=0.75)` is `(2, 0.75)`

Now:

```
STOP at 13 s, ValueError: native union Phi has an incoming value without exact type evidence: result=25, incoming=(22, 23), binding='conditional_carried_native_type_tag'
  raised at merge_native_type_tags:17764 <- lower_conditional:22513 <- _lower:13690 <- lower:13519
```

### C_through_helper

Ports: `{"a": "float64", "mode": "float64"}`

```python
GRID, PARALLEL, ISLAND = 0, 1, 2
def _step(a, mode):
    cheaper = a < 2.*(1.-.05 if mode == GRID else 1.+.05)
    if not cheaper:
        mode = GRID
    elif a <= .9:
        mode = ISLAND
    else:
        mode = PARALLEL
    out = a if mode == ISLAND else a*.8 if mode == PARALLEL else 0.
    return (int(mode), out)
def root(a, mode):
    return _step(a, mode)
```

Python: `root(a=0.75, mode=0.75)` is `(2, 0.75)`

Now:

```
LOWERED in 15 s
```


## Lower today; keep lowering

### D_uint8_and_not

Ports: `{"flag": "uint8", "seen": "uint8", "x": "float64"}`

```python
def root(flag, seen, x):
    if flag and not seen:
        x += 1.
    seen = int(bool(flag))
    return (x, seen)
```

Python: `root(flag=1, seen=1, x=0.75)` is `(0.75, 1)`

Now:

```
LOWERED in 8 s
```

### E_int64_and_not

Ports: `{"flag": "int64", "seen": "int64", "x": "float64"}`

```python
def root(flag, seen, x):
    if flag and not seen:
        x += 1.
    seen = int(bool(flag))
    return (x, seen)
```

Python: `root(flag=2, seen=2, x=0.75)` is `(0.75, 1)`

Now:

```
LOWERED in 10 s
```

### F_range_unpack

Ports: `{"command": "float64", "x": "float64"}`

```python
IDLE, UP, DOWN = range(3)
def root(command, x):
    if command == UP:
        x += 1.
    return (x, int(command))
```

Python: `root(command=0.75, x=0.75)` is `(0.75, 0)`

Now:

```
LOWERED in 10 s
```

### G_literal_unpack

Ports: `{"command": "float64", "x": "float64"}`

```python
IDLE, UP, DOWN = 0, 1, 2
def root(command, x):
    if command == UP:
        x += 1.
    return (x, int(command))
```

Python: `root(command=0.75, x=0.75)` is `(0.75, 0)`

Now:

```
LOWERED in 9 s
```

### bytes_copy

Ports: `{"request": "bytes"}`

```python
def root(request):
    return bytes(request)
```

Python: `root(request=b'\x05\x01\x00\x00\x00\x00\x00\x00\xff\x02\x00\x00\x00\x00\x00\x00')` is `b'\x05\x01\x00\x00\x00\x00\x00\x00\xff\x02\x00\x00\x00\x00\x00\x00'`

Now:

```
LOWERED in 7 s
```

### bytes_first

Ports: `{"request": "bytes"}`

```python
def root(request):
    return request[0]
```

Python: `root(request=b'\x05\x01\x00\x00\x00\x00\x00\x00\xff\x02\x00\x00\x00\x00\x00\x00')` is `5`

Now:

```
LOWERED in 9 s
```

### bytes_sum

Ports: `{"request": "bytes"}`

```python
def root(request):
    total = 0
    for x in request:
        total += x
    return total
```

Python: `root(request=b'\x05\x01\x00\x00\x00\x00\x00\x00\xff\x02\x00\x00\x00\x00\x00\x00')` is `263`

Now:

```
LOWERED in 10 s
```

### bytes_word

Ports: `{"request": "bytes"}`

```python
def root(request):
    return request[0] | (request[1] << 8)
```

Python: `root(request=b'\x05\x01\x00\x00\x00\x00\x00\x00\xff\x02\x00\x00\x00\x00\x00\x00')` is `261`

Now:

```
LOWERED in 9 s
```

### bytes_copyfirst

Ports: `{"request": "bytes"}`

```python
def root(request):
    data = bytes(request)
    return data[0]
```

Python: `root(request=b'\x05\x01\x00\x00\x00\x00\x00\x00\xff\x02\x00\x00\x00\x00\x00\x00')` is `5`

Now:

```
LOWERED in 10 s
```

### bytes_comp

Ports: `{"request": "bytes"}`

```python
def root(request):
    packet = [request[i] | (request[i + 1] << 8) for i in range(0, len(request), 8)]
    return packet[0]
```

Python: `root(request=b'\x05\x01\x00\x00\x00\x00\x00\x00\xff\x02\x00\x00\x00\x00\x00\x00')` is `261`

Now:

```
LOWERED in 10 s
```

### bytes_build

Ports: `{"request": "bytes"}`

```python
def root(request):
    out = bytearray()
    for x in request:
        out.append(x)
    return bytes(out)
```

Python: `root(request=b'\x05\x01\x00\x00\x00\x00\x00\x00\xff\x02\x00\x00\x00\x00\x00\x00')` is `b'\x05\x01\x00\x00\x00\x00\x00\x00\xff\x02\x00\x00\x00\x00\x00\x00'`

Now:

```
LOWERED in 8 s
```

### bytes_buildword

Ports: `{"a": "int64"}`

```python
def root(a):
    out = bytearray()
    for i in range(8):
        out.append((a >> (8 * i)) & 255)
    return bytes(out)
```

Python: `root(a=-7)` is `b'\xf9\xff\xff\xff\xff\xff\xff\xff'`

Now:

```
LOWERED in 8 s
```

## Added from the row submissions of 2026-12-25

### starred_call_of_sequence

The real construct of `print_packet`: `print_single_sheet(*packet)`, same message.

Ports: `{"packet": "ndarray"}`

```python
def sheet(order, paper):
    if order <= 0 or paper <= 0:
        return 0.0, paper
    return order, paper - 1

def root(packet):
    if len(packet) == 2:
        a, b = sheet(*packet)
        return a + b
    return packet[0]
```

Python: `root(packet=array([4., 9.]))` is `12.0`

Now:

```
STOP at 14 s, ValueError: region value 0 (input 'order' in function 'sheet') has no settled dtype in the tensor, specialization, node, descriptor, planned scalar types, its operands, its call actuals or domain; no call record reaches formal 'order' of 'sheet': an unannotated formal is typed by the classes its callers pass, and an entry's caller is its host, so lower the entry with the host's calls as root_calls
  raised at _decide_value_shape:9511 <- _typed_value_shape:9525 <- <genexpr>:9535 <- <genexpr>:9532
```

### record_list_field_after_call

The construct of `fabricator_pickup_row` (`incoming.files` in `engine_toy/server_os.py`), same message; also case `L`.

Ports: `{"a": "float64"}`

```python
from dataclasses import dataclass, field

@dataclass
class Job:
    name: str
    files: list = field(default_factory=list)

def take(job, a):
    job.files.append(a)
    return a

def total(files):
    s = 0.0
    for f in files:
        s += f
    return s

def root(a):
    job = Job('x')
    b = take(job, a)
    return b + total(job.files)
```

Python: `root(a=0.75)` is `1.5`

Now:

```
STOP at 2 s, ValueError: local record field read after a call that may store into it has no reloaded value: job.files at line 21 (record_stored_by_call)
  raised at resolve_expression_value:13519 <- resolve_expression:12633 <- resolved_call_argument:14488 <- resolve_expression_value:15225
```

### divergent_list_returns

The construct of `fab_chips.run_tape`, which stops all three cycle rows. The real rows say "returns different collections in return slot 0"; this reduction stops later with another message, so it does not reproduce theirs.

Ports: `{"base": "list", "stopped": "int64"}`

```python
def run_tape(base, stopped):
    base = list(base)
    if stopped:
        return base, 0
    pos = list(base)
    pos[0] = base[0] + 1.0
    return pos, 1

def root(base, stopped):
    pos, moved = run_tape(base, stopped)
    return pos[0] + moved
```

Python: `root(base=[1.5, 2.5], stopped=0)` is `3.5`

Now:

```
STOP at 20 s, ConcordanceRefusal: withdrawn sequence descriptor: (('repro__root', 1), 5)
  raised at _storage_structure:533 <- derive_current:22535 <- current_ref:22603 <- <genexpr>:22458
```

### return_inside_while_true

The loop shape of `sampled_visibility`'s tracer drain. It LOWERS, so it does not reproduce that row's stop ("loop exit state has no ingested control ownership"); the row's cause is not reduced.

Ports: `{"n": "int64", "limit": "int64"}`

```python
def root(n, limit):
    ticks = 0
    while True:
        left = n - ticks
        if left <= 0:
            return ticks
        if ticks >= limit:
            raise RuntimeError('did not drain')
        ticks += 1
```

Python: `root(n=2, limit=10)` is `2`

Now:

```
LOWERED in 9 s
```

