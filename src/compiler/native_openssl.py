"""OpenSSL one-shot calls proved from the constructor and method at pursuit."""

import ast
import inspect

from .concordance_declarations import PURSUIT, SOURCE_DIRECT_NATIVE_RECEIVER
from .identity_concordance import Derived, Mode, current_identity_book


def project_direct_digests(calls, owners, parents, module, bindings, policy):
    """Project only the immediately consumed, immutable input of SHA-256.

    A handle assigned to a variable could have been updated or copied. The
    single expression has no intervening operation or escaping hash object.
    Resolve the actual constructor and the static descriptor, never a method
    name read from source. A free method descriptor has no such admission.
    """
    from .extraction_contract import ExtractionContract

    if not isinstance(policy, ExtractionContract):
        return {}, set()
    try:
        import _hashlib
    except ImportError:
        return {}, set()
    from ..common.tensors.topological_reducer import _static_symbol_definition_cell
    from ..transmogrifier.graph.graph_express2 import (
        _resolve_ast_parent_reference, post_source_span,
    )
    from .ast_control_normalization import _rebound_names

    book = current_identity_book()
    methods, consumed = {}, set()
    active = set(calls)
    for call in dict.fromkeys(calls):
        if (not isinstance(call.func, ast.Attribute) or call.args or call.keywords
                or not isinstance(call.func.value, ast.Call)):
            continue
        receiver = call.func.value
        if (receiver not in active or len(receiver.args) != 1 or receiver.keywords
                or isinstance(receiver.args[0], ast.Starred)):
            continue
        factory = _resolve_ast_parent_reference(
            receiver.func, bindings.get(id(receiver), {}),
        )
        if factory is not _hashlib.openssl_sha256:
            continue
        method = inspect.getattr_static(_hashlib.HASH, call.func.attr, None)
        if method is not _hashlib.HASH.digest:
            continue
        owner = owners.get(id(call))
        if owner is None or owners.get(id(receiver)) is not owner:
            continue
        symbol = receiver.func
        while isinstance(symbol, ast.Attribute):
            symbol = symbol.value
        if not isinstance(symbol, ast.Name):
            continue
        scope = owner
        while scope is not None and scope is not module:
            if symbol.id in _rebound_names(scope):
                break
            scope = parents.get(id(scope))
        else:
            constructor = getattr(receiver, "_extraction_contract", None) or {}
            if constructor.get("action") != "use_native":
                continue
            decision = policy.decide(method, receiver_factory=factory)
            if (decision.action.value != "use_native"
                    or decision.parameters.get("native_abi") != "turing-openssl-v1"):
                continue
            method_span, receiver_span, buffer_span = (
                post_source_span(owner, node, stage=PURSUIT)
                for node in (call, receiver, receiver.args[0])
            )
            factory_cell = _static_symbol_definition_cell(factory)
            method_cell = _static_symbol_definition_cell(method)
            evidence = (receiver_span, factory_cell, method_cell, buffer_span)
            if None in (method_span, *evidence):
                continue
            proof = book.post(
                SOURCE_DIRECT_NATIVE_RECEIVER, (method_span,), evidence,
                stage=PURSUIT, provenance=Derived((method_span, *evidence)),
                mode=Mode.CONCORD,
            )
            # Keep the original buffer expression, evaluated once. The
            # authorized method owns the resulting single native call.
            call.func, call.args = receiver.func, receiver.args
            call._extraction_contract = decision.receipt()
            post_source_span(owner, call, stage=PURSUIT, source_cells=(proof,))
            methods[call] = method
            consumed.add(receiver)
    return methods, consumed


def emit_call(record, sequences, dtypes, result_dtype):
    """Marshal the resident byte columns to OpenSSL's binary buffer ABI."""
    if (record["identity"] != "_hashlib.HASH.digest" or dtypes != ("int64",)
            or sequences != {0: "octets"} or result_dtype != "bytes_sequence"
            or record.get("result_length") != 32
            or record.get("result_length_argument") is not None
            or record.get("runtime_owner") != "shell"
            or record.get("external_domain") != "host_system"
            or record.get("shell_abi") != "turing-shell-io-abi.external_references"
            or "llvm" not in record.get("shell_profiles", ())):
        raise ValueError("unsupported OpenSSL native digest signature")
    return r'''
    *result_length = 0;
    *result_status = 0;
    if (!result_capacity || *result_capacity < 32 || !result_data
            || !a0_length || *a0_length < 0 || (*a0_length && !a0_data)
            || (uint64_t)*a0_length > SIZE_MAX / sizeof(*a0_data)) return;
    size_t count = (size_t)*a0_length;
    turing_crypto_library lib = turing_crypto_open();
    if (!lib) return;
    turing_digest_fn EVP_Q_digest = (turing_digest_fn)TURING_CRYPTO_SYMBOL(lib, "EVP_Q_digest");
    turing_cleanse_fn OPENSSL_cleanse = (turing_cleanse_fn)TURING_CRYPTO_SYMBOL(lib, "OPENSSL_cleanse");
    if (EVP_Q_digest && OPENSSL_cleanse) {
        unsigned char *bytes = malloc(count ? count : 1);
        if (bytes) {
            unsigned char digest[32];
            size_t i = 0, written = 0;
            for (; i < count; ++i) {
                if ((uint64_t)a0_data[i] > 255) break;
                bytes[i] = (unsigned char)a0_data[i];
            }
            if (i == count && EVP_Q_digest(NULL, "SHA256", NULL,
                    bytes, count, digest, &written) == 1 && written == sizeof(digest)) {
                for (i = 0; i < written; ++i) result_data[i] = digest[i];
                *result_length = (int64_t)written;
                *result_status = 1;
            }
            OPENSSL_cleanse(digest, sizeof(digest));
            OPENSSL_cleanse(bytes, count);
            free(bytes);
        }
    }
    turing_crypto_close(lib);
'''
