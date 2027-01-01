"""Host implementation of the shell external-reference record ABI.

The compiler-facing ABI is deliberately smaller than Python's object model:
requests and completions are the eight-i32 records declared by :mod:`shell_io`,
while argument/result spans contain tagged scalar values or shell-owned opaque
handles.  No ``PyObject *`` and no guest pointer crosses this boundary.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import importlib
import struct
from typing import Any, Mapping, Sequence


_RECORD = struct.Struct("<8i")
_U32 = struct.Struct("<I")
_I64 = struct.Struct("<q")
_F64 = struct.Struct("<d")
_ARGUMENT_HEADER = struct.Struct("<4sII")
_ARGUMENT_MAGIC = b"TXA1"

EXTERNAL_RESOLVE = 1
EXTERNAL_CALL = 2
EXTERNAL_RELEASE = 3

EXTERNAL_OK = 0
EXTERNAL_UNKNOWN_OPERATION = 1
EXTERNAL_UNKNOWN_REFERENCE = 2
EXTERNAL_INVOCATION_FAILED = 3
EXTERNAL_RESULT_CAPACITY = 4
EXTERNAL_INVALID_PAYLOAD = 5
EXTERNAL_CALLBACK_REJECTED = 6

_NONE = 0
_BOOL = 1
_INT64 = 2
_FLOAT64 = 3
_BYTES = 4
_TEXT = 5
_HANDLE = 6
_TUPLE = 7

EXTERNAL_RESULT_OPAQUE_HANDLE = 1
EXTERNAL_RESULT_FLOAT64 = 2


def external_reference_thunk_symbol(
    function_name: str, callsite_id: int, identity: str,
) -> str:
    """Stable C symbol for one typed repository-SSA boundary occurrence."""

    digest = hashlib.sha256(
        f"{function_name}\0{int(callsite_id)}\0{identity}".encode("utf-8")
    ).hexdigest()[:20]
    return f"turing_external_reference_{digest}"


@dataclass(frozen=True)
class ExternalReferenceRequestRecord:
    operation: int
    request_id: int
    reference_id: int = 0
    arguments_offset: int = 0
    arguments_length: int = 0
    result_offset: int = 0
    result_capacity: int = 0
    flags: int = 0

    def pack(self) -> bytes:
        return _RECORD.pack(*self.__dict__.values())

    @classmethod
    def unpack(cls, payload: bytes) -> "ExternalReferenceRequestRecord":
        if len(payload) != _RECORD.size:
            raise ValueError("external-reference request record must be 32 bytes")
        return cls(*_RECORD.unpack(payload))


@dataclass(frozen=True)
class ExternalReferenceCompletionRecord:
    operation: int
    request_id: int
    reference_id: int
    status: int
    result_length: int = 0
    effects_offset: int = 0
    effects_length: int = 0
    generation: int = 0

    def pack(self) -> bytes:
        return _RECORD.pack(*self.__dict__.values())

    @classmethod
    def unpack(cls, payload: bytes) -> "ExternalReferenceCompletionRecord":
        if len(payload) != _RECORD.size:
            raise ValueError("external-reference completion record must be 32 bytes")
        return cls(*_RECORD.unpack(payload))


class ExternalReferenceValueCodec:
    """Tagged values for external argument/result spans.

    Scalars and immutable byte/text values travel by value. Everything else is
    a broker-owned handle, which is the only representation used for Python
    objects such as file objects and unpickled graphs.
    """

    def __init__(self) -> None:
        self._objects: dict[int, Any] = {}
        self._next_handle = 1
        self._native_object_boundary = None

    def retain(self, value: Any) -> int:
        if self._native_object_boundary is not None:
            raise RuntimeError('native object domain is leased; finish its boundary before retaining')
        handle = self._next_handle
        self._next_handle += 1
        self._objects[handle] = value
        return handle

    def object(self, handle: int) -> Any:
        try:
            return self._objects[int(handle)]
        except KeyError as error:
            raise ValueError(f"unknown external object handle {handle}") from error

    def release(self, handle: int) -> None:
        if self._native_object_boundary is not None:
            raise RuntimeError('native object domain is leased; finish its boundary before releasing')
        if int(handle) not in self._objects:
            raise ValueError(f"unknown external object handle {handle}")
        del self._objects[int(handle)]

    def bind_native_objects(self, context, roots: Sequence[Any]):
        """Lease this codec's handle domain to the explicit native context.

        Conversion runs once at entry/exit. Native operations use resident
        table columns, not calls back to this codec. This does not authorize
        Python equality/hash operations on reference-identity member tables.
        """
        from .native_object_boundary import NativeObjectBoundary
        return NativeObjectBoundary(self, context, roots)

    def encode(self, value: Any) -> bytes:
        if value is None:
            return bytes((_NONE,))
        if isinstance(value, bool):
            return bytes((_BOOL, int(value)))
        if isinstance(value, int) and -(1 << 63) <= value < (1 << 63):
            return bytes((_INT64,)) + _I64.pack(value)
        if isinstance(value, float):
            return bytes((_FLOAT64,)) + _F64.pack(value)
        if isinstance(value, bytes):
            return bytes((_BYTES,)) + _U32.pack(len(value)) + value
        if isinstance(value, str):
            payload = value.encode("utf-8")
            return bytes((_TEXT,)) + _U32.pack(len(payload)) + payload
        if isinstance(value, tuple):
            encoded = tuple(self.encode(item) for item in value)
            return bytes((_TUPLE,)) + _U32.pack(len(encoded)) + b"".join(
                _U32.pack(len(item)) + item for item in encoded
            )
        return bytes((_HANDLE,)) + _I64.pack(self.retain(value))

    def decode(self, payload: bytes) -> Any:
        if not payload:
            raise ValueError("empty external-reference value")
        tag = payload[0]
        body = payload[1:]
        if tag == _NONE and not body:
            return None
        if tag == _BOOL and len(body) == 1:
            return bool(body[0])
        if tag == _INT64 and len(body) == _I64.size:
            return _I64.unpack(body)[0]
        if tag == _FLOAT64 and len(body) == _F64.size:
            return _F64.unpack(body)[0]
        if tag in {_BYTES, _TEXT} and len(body) >= _U32.size:
            length = _U32.unpack_from(body)[0]
            value = body[_U32.size:]
            if len(value) != length:
                raise ValueError("external-reference scalar span length disagrees")
            return value if tag == _BYTES else value.decode("utf-8")
        if tag == _HANDLE and len(body) == _I64.size:
            return self.object(_I64.unpack(body)[0])
        if tag == _TUPLE and len(body) >= _U32.size:
            count = _U32.unpack_from(body)[0]
            cursor = _U32.size
            values = []
            for _ in range(count):
                if cursor + _U32.size > len(body):
                    raise ValueError("truncated external-reference tuple")
                length = _U32.unpack_from(body, cursor)[0]
                cursor += _U32.size
                end = cursor + length
                if end > len(body):
                    raise ValueError("truncated external-reference tuple value")
                values.append(self.decode(body[cursor:end]))
                cursor = end
            if cursor != len(body):
                raise ValueError("external-reference tuple has trailing bytes")
            return tuple(values)
        raise ValueError(f"unknown or malformed external-reference value tag {tag}")

    def encode_arguments(
        self, args: Sequence[Any], kwargs: Mapping[str, Any] | None = None,
    ) -> bytes:
        keywords = dict(kwargs or {})
        encoded_args = tuple(self.encode(value) for value in args)
        encoded_keywords = tuple(
            (str(name).encode("utf-8"), self.encode(value))
            for name, value in keywords.items()
        )
        return b"".join((
            _ARGUMENT_HEADER.pack(
                _ARGUMENT_MAGIC, len(encoded_args), len(encoded_keywords)
            ),
            *( _U32.pack(len(value)) + value for value in encoded_args ),
            *(
                _U32.pack(len(name)) + name + _U32.pack(len(value)) + value
                for name, value in encoded_keywords
            ),
        ))

    def decode_arguments(self, payload: bytes) -> tuple[tuple[Any, ...], dict[str, Any]]:
        if len(payload) < _ARGUMENT_HEADER.size:
            raise ValueError("truncated external-reference argument frame")
        magic, argument_count, keyword_count = _ARGUMENT_HEADER.unpack_from(payload)
        if magic != _ARGUMENT_MAGIC:
            raise ValueError("unknown external-reference argument frame")
        cursor = _ARGUMENT_HEADER.size

        def take() -> bytes:
            nonlocal cursor
            if cursor + _U32.size > len(payload):
                raise ValueError("truncated external-reference argument length")
            length = _U32.unpack_from(payload, cursor)[0]
            cursor += _U32.size
            end = cursor + length
            if end > len(payload):
                raise ValueError("truncated external-reference argument")
            value = payload[cursor:end]
            cursor = end
            return value

        args = tuple(self.decode(take()) for _ in range(argument_count))
        kwargs = {}
        for _ in range(keyword_count):
            name = take().decode("utf-8")
            kwargs[name] = self.decode(take())
        if cursor != len(payload):
            raise ValueError("external-reference argument frame has trailing bytes")
        return args, kwargs


class PythonModuleExternalReferenceHost:
    """Resolve exact module identities in this shell's CPython runtime."""

    def __init__(self) -> None:
        self.values = ExternalReferenceValueCodec()
        self._references: dict[int, Any] = {}
        self._next_reference = 1
        self._generation = 0

    @staticmethod
    def _span(memory: bytearray, offset: int, length: int) -> bytes:
        if offset < 0 or length < 0 or offset + length > len(memory):
            raise ValueError("external-reference span is outside artifact memory")
        return bytes(memory[offset:offset + length])

    def _resolve(self, identity: str) -> tuple[int, Any]:
        module_name, separator, qualname = identity.partition(".")
        if not separator or not module_name or not qualname:
            raise ValueError("external identity must be module-qualified")
        value: Any = importlib.import_module(module_name)
        for component in qualname.split("."):
            value = getattr(value, component)
        reference_id = self._next_reference
        self._next_reference += 1
        self._references[reference_id] = value
        return reference_id, value

    def service(
        self, request: ExternalReferenceRequestRecord, memory: bytearray,
    ) -> ExternalReferenceCompletionRecord:
        self._generation += 1
        reference_id = int(request.reference_id)
        result = b""
        status = EXTERNAL_OK
        try:
            payload = self._span(
                memory, request.arguments_offset, request.arguments_length
            )
            if request.operation == EXTERNAL_RESOLVE:
                identity = self.values.decode(payload)
                if not isinstance(identity, str):
                    raise ValueError("resolve payload must contain an identity string")
                reference_id, _value = self._resolve(identity)
                result = self.values.encode(reference_id)
            elif request.operation == EXTERNAL_CALL:
                try:
                    function = self._references[reference_id]
                except KeyError as error:
                    raise LookupError(reference_id) from error
                args, kwargs = self.values.decode_arguments(payload)
                if any(callable(value) for value in (*args, *kwargs.values())):
                    status = EXTERNAL_CALLBACK_REJECTED
                else:
                    returned = function(*args, **kwargs)
                    result = (
                        bytes((_HANDLE,))
                        + _I64.pack(self.values.retain(returned))
                        if request.flags == EXTERNAL_RESULT_OPAQUE_HANDLE
                        else self.values.encode(returned)
                    )
            elif request.operation == EXTERNAL_RELEASE:
                if reference_id not in self._references:
                    raise LookupError(reference_id)
                del self._references[reference_id]
            else:
                status = EXTERNAL_UNKNOWN_OPERATION
        except LookupError:
            status = EXTERNAL_UNKNOWN_REFERENCE
        except (ValueError, UnicodeError, struct.error):
            status = EXTERNAL_INVALID_PAYLOAD
        except Exception:
            # The physical completion reports failure without smuggling a
            # Python exception object into artifact memory. A future effects
            # journal can carry a durable, policy-scrubbed diagnostic.
            status = EXTERNAL_INVOCATION_FAILED
        if status == EXTERNAL_OK and len(result) > request.result_capacity:
            status = EXTERNAL_RESULT_CAPACITY
            result = b""
        if status == EXTERNAL_OK and result:
            start = int(request.result_offset)
            end = start + len(result)
            if start < 0 or end > len(memory):
                status = EXTERNAL_INVALID_PAYLOAD
                result = b""
            else:
                memory[start:end] = result
        return ExternalReferenceCompletionRecord(
            operation=request.operation,
            request_id=request.request_id,
            reference_id=reference_id,
            status=status,
            result_length=len(result),
            generation=self._generation,
        )


ExistingModuleExternalReferenceHost = PythonModuleExternalReferenceHost


class PythonShellExternalReferenceResolver:
    """Python-shell owner for the physical external-reference record ABI.

    Generated Python control calls this small adapter; the adapter does not
    bypass the shell contract.  It resolves and invokes through the same
    request/completion records used by other shell profiles and keeps the
    resulting reference IDs local to this shell instance.
    """

    def __init__(self, host: PythonModuleExternalReferenceHost | None = None) -> None:
        self.host = host or PythonModuleExternalReferenceHost()
        self._reference_ids: dict[str, int] = {}
        self._request_id = 0

    def _next_request_id(self) -> int:
        self._request_id += 1
        return self._request_id

    def _service(
        self,
        *,
        operation: int,
        reference_id: int = 0,
        arguments: bytes = b"",
        flags: int = 0,
    ) -> bytes:
        result_offset = len(arguments)
        result_capacity = max(4096, len(arguments) * 4)
        memory = bytearray(result_offset + result_capacity)
        memory[:len(arguments)] = arguments
        completion = self.host.service(ExternalReferenceRequestRecord(
            operation=operation,
            request_id=self._next_request_id(),
            reference_id=reference_id,
            arguments_offset=0,
            arguments_length=len(arguments),
            result_offset=result_offset,
            result_capacity=result_capacity,
            flags=flags,
        ), memory)
        if completion.status != EXTERNAL_OK:
            raise RuntimeError(
                "Python shell external-reference request failed: "
                f"operation={operation}, status={completion.status}"
            )
        return bytes(memory[result_offset:result_offset + completion.result_length])

    def resolve(self, identity: str) -> int:
        known = self._reference_ids.get(str(identity))
        if known is not None:
            return known
        payload = self.host.values.encode(str(identity))
        result = self._service(operation=EXTERNAL_RESOLVE, arguments=payload)
        reference_id = int(self.host.values.decode(result))
        self._reference_ids[str(identity)] = reference_id
        return reference_id

    def call(
        self,
        identity: str,
        args: Sequence[Any] = (),
        kwargs: Mapping[str, Any] | None = None,
        result_dtype: str | None = None,
    ) -> Any:
        reference_id = self.resolve(identity)
        arguments = self.host.values.encode_arguments(tuple(args), kwargs)
        result = self._service(
            operation=EXTERNAL_CALL,
            reference_id=reference_id,
            arguments=arguments,
            flags=(
                EXTERNAL_RESULT_OPAQUE_HANDLE
                if str(result_dtype) == "opaque_ref" else 0
            ),
        )
        return self.host.values.decode(result)


_ENTROPY_IDENTITIES = frozenset({"nt.urandom", "posix.urandom"})


def llvm_entropy_plan(shell_io: Mapping[str, Any]) -> Mapping[str, Any]:
    """Resolve the host entropy gate from the active module's declared plan."""
    return llvm_binary_reference_plan(shell_io, _ENTROPY_IDENTITIES)


def llvm_binary_reference_plan(
    shell_io: Mapping[str, Any], identities: frozenset[str],
) -> Mapping[str, Any]:
    """Require a unique active shell plan and its native host capability."""
    from .shell_io import (
        NATIVE_PROCESS_SHELL, ShellIOManifest, ShellIORequest, plan_shell_stack,
    )

    plans = [
        plan for plan in shell_io.get("external_reference_plans", ())
        if plan.get("identity") in identities
    ]
    if len(plans) != 1:
        raise ValueError(f"LLVM binary call requires one exact plan for {sorted(identities)}")
    plan, = plans
    required = {
        "callbacks": "reject", "execution": "shell_io.external_references",
        "shell_capability": "host_references",
        "shell_abi": "turing-shell-io-abi.external_references",
        "external_domain": "host_system", "runtime_owner": "shell",
        "result_dtype": "bytes_sequence",
    }
    if plan["identity"] in _ENTROPY_IDENTITIES:
        required.update(
            loader="operating_system", symbol_resolution="broker",
            native_abi="turing-system-v1", result_length_argument=0,
            result_length=None, argument_sequences=(),
        )
    else:
        required.update(loader="existing_module", symbol_resolution="in_place")
    if (not plan.get("native_abi") or plan["native_abi"] == "cpython-c-api"
            or "llvm" not in plan.get("shell_profiles", ())
            or any(plan.get(key) != value for key, value in required.items())):
        raise ValueError(f"{plan['identity']} is not authorized for the native LLVM shell")
    requests = tuple(
        ShellIORequest.create(**request)
        for request in (shell_io.get("requirements") or {}).get("requests", ())
        if request["capability"] == plan["shell_capability"]
        and not request.get("optional")
        and all(request["attributes"].get(key) == plan[key]
                for key in ("execution", "shell_abi"))
    )
    if not requests:
        raise ValueError("missing required host reference capability for native binary call")
    plan_shell_stack("llvm", ShellIOManifest(requests=requests), (NATIVE_PROCESS_SHELL,))
    return plan


def emit_native_external_reference_adapter(
    thunks: Sequence[Mapping[str, Any]],
    *,
    entropy_plan: Mapping[str, Any] | None = None,
) -> str:
    """Emit typed C thunks for compiler-owned non-Python native ABIs.

    Sequence arguments use the physical descriptor declared by repository
    SSA: a resident int64 codepoint/byte column followed by its int64 length.
    The adapter neither receives nor reconstructs a Python object.
    """

    records = tuple(dict(thunk) for thunk in thunks)
    supported = {
        "turing-file-broker-v1", "turing-system-v1",
        "turing-liblzma-v1", "turing-pcre2-v1", "turing-openssl-v1",
    }
    unknown = sorted({
        str(record.get("native_abi") or "")
        for record in records
        if str(record.get("native_abi") or "") not in supported
    })
    if unknown:
        raise ValueError(
            "no compiler-owned native external adapter for ABI(s): "
            + ", ".join(map(repr, unknown))
        )
    needs_liblzma = any(
        str(record.get("native_abi") or "") == "turing-liblzma-v1"
        for record in records
    )
    lines = [
        "#if defined(__linux__) && !defined(_DEFAULT_SOURCE)",
        "#define _DEFAULT_SOURCE",
        "#endif",
        f"#define TURING_NATIVE_HAS_LIBLZMA {int(needs_liblzma)}",
        r'''
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#if TURING_NATIVE_HAS_LIBLZMA
#include <lzma.h>
#endif
#if defined(_WIN32)
#include <process.h>
#else
#include <unistd.h>
#endif

static char *turing_native_utf8(
    const int64_t *codepoints, const int64_t *length_address
) {
    int64_t length = length_address == NULL ? -1 : *length_address;
    size_t capacity;
    size_t cursor = 0;
    char *text;
    int64_t index;
    if (codepoints == NULL || length < 0 || (uint64_t)length > (SIZE_MAX - 1) / 4)
        return NULL;
    capacity = (size_t)length * 4 + 1;
    text = (char *)malloc(capacity);
    if (text == NULL) return NULL;
    for (index = 0; index < length; ++index) {
        uint32_t value = (uint32_t)codepoints[index];
        if (codepoints[index] < 0 || value > 0x10FFFFu
            || (value >= 0xD800u && value <= 0xDFFFu)) {
            free(text);
            return NULL;
        }
        if (value <= 0x7Fu) text[cursor++] = (char)value;
        else if (value <= 0x7FFu) {
            text[cursor++] = (char)(0xC0u | (value >> 6));
            text[cursor++] = (char)(0x80u | (value & 0x3Fu));
        } else if (value <= 0xFFFFu) {
            text[cursor++] = (char)(0xE0u | (value >> 12));
            text[cursor++] = (char)(0x80u | ((value >> 6) & 0x3Fu));
            text[cursor++] = (char)(0x80u | (value & 0x3Fu));
        } else {
            text[cursor++] = (char)(0xF0u | (value >> 18));
            text[cursor++] = (char)(0x80u | ((value >> 12) & 0x3Fu));
            text[cursor++] = (char)(0x80u | ((value >> 6) & 0x3Fu));
            text[cursor++] = (char)(0x80u | (value & 0x3Fu));
        }
    }
    text[cursor] = '\0';
    return text;
}

static int turing_native_decode_utf8(
    const char *text, int64_t *result_data, int64_t *result_length,
    const int64_t *result_capacity, int32_t *result_status
) {
    const unsigned char *cursor = (const unsigned char *)text;
    int64_t length = 0;
    int64_t capacity = result_capacity == NULL ? 0 : *result_capacity;
    if (text == NULL || result_data == NULL || result_length == NULL
        || result_status == NULL || capacity < 0) return 0;
    while (*cursor != 0) {
        uint32_t value;
        size_t width;
        if (*cursor < 0x80u) { value = *cursor; width = 1; }
        else if ((*cursor & 0xE0u) == 0xC0u) {
            value = (uint32_t)(*cursor & 0x1Fu); width = 2;
        } else if ((*cursor & 0xF0u) == 0xE0u) {
            value = (uint32_t)(*cursor & 0x0Fu); width = 3;
        } else if ((*cursor & 0xF8u) == 0xF0u) {
            value = (uint32_t)(*cursor & 0x07u); width = 4;
        } else return 0;
        for (size_t index = 1; index < width; ++index) {
            if ((cursor[index] & 0xC0u) != 0x80u) return 0;
            value = (value << 6) | (uint32_t)(cursor[index] & 0x3Fu);
        }
        if (length >= capacity || value > 0x10FFFFu
            || (value >= 0xD800u && value <= 0xDFFFu)) return 0;
        result_data[length++] = (int64_t)value;
        cursor += width;
    }
    *result_length = length;
    *result_status = 1;
    return 1;
}

#if TURING_NATIVE_HAS_LIBLZMA
#define TURING_XZ_CAPACITY 64
typedef struct {
    FILE *file;
    lzma_stream stream;
} turing_xz_writer;
static turing_xz_writer turing_xz_writers[TURING_XZ_CAPACITY];

static int turing_xz_emit(turing_xz_writer *writer, lzma_action action) {
    uint8_t output[65536];
    lzma_ret status;
    do {
        writer->stream.next_out = output;
        writer->stream.avail_out = sizeof(output);
        status = lzma_code(&writer->stream, action);
        size_t produced = sizeof(output) - writer->stream.avail_out;
        if (produced != 0 && fwrite(output, 1, produced, writer->file) != produced)
            return 0;
        if (status != LZMA_OK && status != LZMA_STREAM_END) return 0;
    } while (writer->stream.avail_in != 0
             || (action == LZMA_FINISH && status != LZMA_STREAM_END));
    return 1;
}
#endif
''']
    if entropy_plan is not None:
        if (entropy_plan["identity"] not in _ENTROPY_IDENTITIES
                or entropy_plan["native_abi"] != "turing-system-v1"
                or entropy_plan["runtime_owner"] != "shell"):
            raise ValueError("invalid native shell entropy plan")
        lines.append(r'''
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <bcrypt.h>
#elif defined(__APPLE__)
#include <sys/random.h>
#endif

/* The PRNG and authored byte calls use the same native-process broker.
   No Python runtime or fallback generator is involved. */
int turing_shell_urandom(unsigned char *out, size_t count) {
    if (!count) return 0;
    if (!out) return -1;
#ifdef _WIN32
    HMODULE lib = LoadLibraryExW(L"bcrypt.dll", NULL, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!lib) return -1;
    typedef NTSTATUS (WINAPI *generate_fn)(BCRYPT_ALG_HANDLE, PUCHAR, ULONG, ULONG);
    generate_fn generate = (generate_fn)GetProcAddress(lib, "BCryptGenRandom");
    while (generate && count) {
        ULONG chunk = count > UINT32_MAX ? UINT32_MAX : (ULONG)count;
        if (generate(NULL, out, chunk, BCRYPT_USE_SYSTEM_PREFERRED_RNG) != 0) break;
        out += chunk;
        count -= chunk;
    }
    FreeLibrary(lib);
    return count ? -1 : 0;
#else
    while (count) {
        size_t chunk = count > 256 ? 256 : count;
        if (getentropy(out, chunk) != 0) return -1;
        out += chunk;
        count -= chunk;
    }
    return 0;
#endif
}
''')
    if any(record["native_abi"] == "turing-pcre2-v1" for record in records):
        from .native_faults import SOURCE_RAISE

        lines.extend((f"#define TURING_RE_RAISE {SOURCE_RAISE}u", '#include "runtime.h"'))
    if any(record["native_abi"] == "turing-openssl-v1" for record in records):
        lines.append('#include "turing_openssl.h"')
    for record in records:
        symbol = str(record["symbol"])
        identity = str(record["identity"])
        sequences = {
            int(item["position"]): str(item["encoding"])
            for item in record.get("argument_sequences") or ()
        }
        dtypes = tuple(map(str, record.get("argument_dtypes") or ()))
        arguments = []
        for position, _dtype in enumerate(dtypes):
            if position in sequences:
                arguments.extend((
                    f"const int64_t *a{position}_data",
                    f"const int64_t *a{position}_length",
                ))
            else:
                arguments.append(f"const int64_t *a{position}")
        result_dtype = str(record.get("result_dtype") or "")
        if result_dtype in {"utf8_sequence", "bytes_sequence"}:
            arguments.extend((
                "int64_t *result_data", "int64_t *result_length",
                "const int64_t *result_capacity", "int32_t *result_status",
            ))
        else:
            arguments.append("int64_t *result")
        lines.append(f"void {symbol}({', '.join(arguments)}) {{")
        if record["native_abi"] == "turing-pcre2-v1":
            from .native_regex import emit_call

            lines.append(emit_call(record, sequences, dtypes, result_dtype))
        elif record["native_abi"] == "turing-openssl-v1":
            from .native_openssl import emit_call

            lines.append(emit_call(record, sequences, dtypes, result_dtype))
        elif identity == "turing.native.files.remove" and sequences == {0: "unicode-codepoints"}:
            lines.extend((
                "    char *path = turing_native_utf8(a0_data, a0_length);",
                "    *result = path != NULL && remove(path) == 0;",
                "    free(path);",
            ))
        elif identity == "turing.native.files.rename" and sequences == {
            0: "unicode-codepoints", 1: "unicode-codepoints",
        }:
            lines.extend((
                "    char *source = turing_native_utf8(a0_data, a0_length);",
                "    char *destination = turing_native_utf8(a1_data, a1_length);",
                "    *result = source != NULL && destination != NULL && rename(source, destination) == 0;",
                "    free(source);",
                "    free(destination);",
            ))
        elif (entropy_plan is not None and identity == entropy_plan["identity"]
              and record["native_abi"] == entropy_plan["native_abi"]
              and dtypes == ("int64",) and not sequences
              and result_dtype == "bytes_sequence"):
            lines.append(r'''
    *result_status = 0;
    *result_length = 0;
    if (!a0 || !result_capacity || *a0 < 0 || *a0 > *result_capacity
            || (uint64_t)*a0 > SIZE_MAX / sizeof(*result_data)) return;
    size_t count = (size_t)*a0;
    unsigned char *bytes = (unsigned char *)result_data;
    if (turing_shell_urandom(bytes, count) != 0) return;
    /* Expand in place from the end. Never interpret octets as UTF-8. */
    for (size_t i = count; i; --i) result_data[i - 1] = bytes[i - 1];
    *result_length = (int64_t)count;
    *result_status = 1;
''')
        elif identity in {"nt.getpid", "posix.getpid"} and not dtypes:
            lines.extend((
                "#if defined(_WIN32)",
                "    *result = (int64_t)_getpid();",
                "#else",
                "    *result = (int64_t)getpid();",
                "#endif",
            ))
        elif (
            identity == "turing.native.system.getenv"
            and sequences == {
                0: "unicode-codepoints", 1: "unicode-codepoints",
            }
            and result_dtype == "utf8_sequence"
        ):
            lines.extend((
                "    char *key = turing_native_utf8(a0_data, a0_length);",
                "    char *fallback = turing_native_utf8(a1_data, a1_length);",
                "    const char *value = key == NULL ? NULL : getenv(key);",
                "    *result_status = 0;",
                "    *result_length = 0;",
                "    if (value == NULL) value = fallback;",
                "    (void)turing_native_decode_utf8(value, result_data, result_length, result_capacity, result_status);",
                "    free(key);",
                "    free(fallback);",
            ))
        elif (
            identity == "turing.native.liblzma.open"
            and sequences == {0: "unicode-codepoints"}
            and len(dtypes) == 2
        ):
            lines.extend((
                "    char *path = turing_native_utf8(a0_data, a0_length);",
                "    uint32_t preset = a1 == NULL ? 3u : (uint32_t)*a1;",
                "    int64_t handle;",
                "    *result = 0;",
                "    for (handle = 1; handle < TURING_XZ_CAPACITY; ++handle) {",
                "        turing_xz_writer *writer = &turing_xz_writers[handle];",
                "        if (writer->file != NULL) continue;",
                "        writer->file = path == NULL ? NULL : fopen(path, \"wb\");",
                "        writer->stream = (lzma_stream)LZMA_STREAM_INIT;",
                "        if (writer->file != NULL && lzma_easy_encoder(&writer->stream, preset, LZMA_CHECK_CRC64) == LZMA_OK) *result = handle;",
                "        else { if (writer->file != NULL) fclose(writer->file); writer->file = NULL; }",
                "        break;",
                "    }",
                "    free(path);",
            ))
        elif (
            identity == "turing.native.liblzma.write"
            and sequences == {1: "unicode-codepoints"}
            and len(dtypes) == 2
        ):
            lines.extend((
                "    int64_t handle = a0 == NULL ? 0 : *a0;",
                "    char *text = turing_native_utf8(a1_data, a1_length);",
                "    turing_xz_writer *writer = (handle > 0 && handle < TURING_XZ_CAPACITY) ? &turing_xz_writers[handle] : NULL;",
                "    *result = 0;",
                "    if (writer != NULL && writer->file != NULL && text != NULL) {",
                "        writer->stream.next_in = (const uint8_t *)text;",
                "        writer->stream.avail_in = strlen(text);",
                "        if (turing_xz_emit(writer, LZMA_RUN)) *result = (int64_t)writer->stream.avail_in == 0;",
                "    }",
                "    free(text);",
            ))
        elif (
            identity == "turing.native.liblzma.close"
            and not sequences and len(dtypes) == 1
        ):
            lines.extend((
                "    int64_t handle = a0 == NULL ? 0 : *a0;",
                "    turing_xz_writer *writer = (handle > 0 && handle < TURING_XZ_CAPACITY) ? &turing_xz_writers[handle] : NULL;",
                "    *result = 0;",
                "    if (writer != NULL && writer->file != NULL) {",
                "        writer->stream.next_in = NULL; writer->stream.avail_in = 0;",
                "        *result = turing_xz_emit(writer, LZMA_FINISH) && fclose(writer->file) == 0;",
                "        lzma_end(&writer->stream); writer->file = NULL;",
                "    }",
            ))
        else:
            raise ValueError(
                "native external identity has no exact typed adapter: "
                f"{identity!r}"
            )
        lines.append("}")
    return "\n".join(lines)


__all__ = [
    "EXTERNAL_CALL", "EXTERNAL_OK", "EXTERNAL_RELEASE", "EXTERNAL_RESOLVE",
    "EXTERNAL_RESULT_FLOAT64", "EXTERNAL_RESULT_OPAQUE_HANDLE",
    "ExistingModuleExternalReferenceHost", "ExternalReferenceCompletionRecord",
    "ExternalReferenceRequestRecord", "ExternalReferenceValueCodec",
    "PythonShellExternalReferenceResolver",
    "PythonModuleExternalReferenceHost",
    "external_reference_thunk_symbol",
    "llvm_binary_reference_plan", "llvm_entropy_plan",
    "emit_native_external_reference_adapter",
]
