"""Python exceptions a native module reports through ``turing_validation_error``.

The host decodes authored raise packets before interpreting numeric validation
codes. Prepared calls retain RuntimeError compatibility and carry the source
exception identity when the native runtime supplied it.
"""

from __future__ import annotations

import ctypes
from functools import lru_cache


# Source raises and the legacy unnamed broadcast-shape fault share this
# number. Only an authored raise carries an exception identity at this code.
SOURCE_RAISE = 100


class NativeErrorPacket(ctypes.Structure):
    """The turing_error_packet layout from turing_validation_runtime.h."""

    _fields_ = [
        ("code", ctypes.c_uint32),
        ("worker_token", ctypes.c_uint64),
        ("worker_function", ctypes.c_char_p),
        ("exception_type", ctypes.c_char_p),
        ("message", ctypes.c_char_p),
        ("suppress_context", ctypes.c_uint8),
    ]


@lru_cache(maxsize=32)
def _packet_reader(library):
    # Bind independently of consumers that configure the CDLL attribute.
    try:
        return ctypes.CFUNCTYPE(
            ctypes.c_int, ctypes.POINTER(NativeErrorPacket)
        )(("turing_validation_error_take_packet", library))
    except AttributeError:
        # Older published libraries may only export the numeric ABI.
        return None

#: ``pop`` from an empty list, or a list read/write outside ``-len <= i < len``.
LIST_INDEX_OUT_OF_RANGE = 71

#: A subscript read of a mapping key it does not hold (``required_key_absent``).
MAPPING_KEY_ABSENT = 84

#: A Python ``int`` result no interval proves inside its native width (int64,
#: or int128 over an operand proven past int64) left that width, or a wider
#: result did not fit the int64 slot it was declared into.  Python would
#: have continued exactly; until that result continues as Precision limbs,
#: the native module reports it rather than return a wrapped value.
INT_OVERFLOW = 86

#: ``a << b`` or ``a >> b`` with ``b < 0``: Python raises ``ValueError``.
NEGATIVE_SHIFT_COUNT = 87

#: ``a // 0`` or ``a % 0`` on ints: Python raises ``ZeroDivisionError``; the
#: native divide would trap the host process instead.
INT_ZERO_DIVISION = 88

#: ``a ** b`` / ``pow(a, b, m)`` typed int reached ``b < 0``.  Python's
#: result is a float (``2 ** -1 == 0.5``) or, with a modulus, a modular
#: inverse; the int-typed native power reports it instead of returning an
#: int Python never computes.
INT_POWER_NEGATIVE_EXPONENT = 89

#: ``pow(a, b, 0)``: Python raises ``ValueError``.
POW_MODULUS_ZERO = 90

#: ``a / b`` on ints where ``a`` or ``b`` is not exactly a float64.  Python
#: returns the correctly rounded quotient of the exact ints; ``float(a) /
#: float(b)`` rounds twice and can differ in the last place.  Until that
#: quotient is computed on Precision limbs, the native module reports it.
INT_TRUE_DIVISION_INEXACT = 91

#: ``0.0 ** y`` (``-0.0`` too) with a finite ``y < 0``: Python raises
#: ``ZeroDivisionError`` ("0.0 cannot be raised to a negative power").
FLOAT_POW_ZERO_NEGATIVE = 92

#: ``x ** y`` on floats with finite ``x < 0`` and finite non-integer ``y``:
#: Python returns a ``complex``.  A float-typed native power cannot carry
#: it, so the module reports it by name rather than return a float Python
#: never computes (whether to lower it to complex is the user's choice).
FLOAT_POW_COMPLEX_RESULT = 93

#: ``math.pow`` (and ``math`` functions generally) outside the domain:
#: ``ValueError("math domain error")``.
FLOAT_MATH_DOMAIN = 94

#: ``x ** y`` on floats whose finite operands give a result past the
#: largest double: ``OverflowError((34, 'Numerical result out of range'))``.
FLOAT_POW_OVERFLOW = 95

#: ``math.pow`` overflow: ``OverflowError("math range error")``.
FLOAT_MATH_RANGE = 96

#: ``reshape(-1, width)`` with invalid width or a source element count not
#: divisible by width: the authored tensor operation raises ``ValueError``.
RESHAPE_INVALID_SHAPE = 98

#: Two tensor dimensions disagree and neither is one. The authored
#: broadcast_shape_extents law reports incompatibility before elementwise
#: storage may be read or written.
BROADCAST_INCOMPATIBLE_SHAPE = 100

#: A tensor integer selector lies outside -axis_extent <= index < axis_extent.
TENSOR_INDEX_OUT_OF_RANGE = 101

#: Scatter updates must have the destination's shape with the selected axis
#: replaced by the length of the selector span.
SCATTER_INCOMPATIBLE_SHAPE = 102

#: NumPy's offset/count cannot describe whole elements inside the buffer.
FROMBUFFER_INVALID_EXTENT = 103

#: Min and max have no identity for a zero-size reduction axis.
EMPTY_EXTREMUM = 104

# A native entropy provider could not produce the requested PRNG state.
PRNG_SEED_UNAVAILABLE = 105


class NativeIndexError(RuntimeError, IndexError):
    """``IndexError`` raised from a native validation code."""


class NativeIntOverflow(RuntimeError, OverflowError):
    """An int64 result past int64 that Python would have kept exact."""


class NativeValueError(RuntimeError, ValueError):
    """``ValueError`` raised from a native validation code."""


class NativeZeroDivisionError(RuntimeError, ZeroDivisionError):
    """``ZeroDivisionError`` raised from a native validation code."""


class NativeIntPowerNegativeExponent(RuntimeError):
    """An int-typed ``a ** b`` whose exponent was negative at run time.

    Python returns a float there (or a modular inverse for three-argument
    ``pow``); the program's int type cannot carry it.
    """


class NativeFloatOverflow(RuntimeError, OverflowError):
    """A float result Python reports as ``OverflowError``."""


class NativeFloatPowComplexResult(RuntimeError):
    """A negative float ``**`` a non-integer float: complex in Python."""


class NativeKeyError(RuntimeError, KeyError):
    """``KeyError`` raised from a native validation code."""

    def __str__(self) -> str:
        return RuntimeError.__str__(self)


class NativeTypeError(RuntimeError, TypeError):
    """TypeError raised by the authored program."""


def check_native_validation(library, take_code, runtime_name):
    """Consume one fault, retaining the authored fields when the DLL has them."""
    read = _packet_reader(library)
    packet = NativeErrorPacket()
    if read is None:
        code = take_code()
    else:
        if not read(ctypes.byref(packet)):
            return
        code = packet.code
    if not code:
        return

    context = f"{runtime_name} validation failed with code {code}"
    if code != SOURCE_RAISE or packet.exception_type is None:
        raise validation_fault(code, context)

    identity = packet.exception_type.decode("utf-8", errors="replace")
    message = packet.message
    error_type = {
        "builtins.ValueError": NativeValueError,
        "builtins.IndexError": NativeIndexError,
        "builtins.KeyError": NativeKeyError,
        "builtins.TypeError": NativeTypeError,
        "builtins.ZeroDivisionError": NativeZeroDivisionError,
    }.get(identity, RuntimeError)
    error = (error_type() if message is None else
             error_type(message.decode("utf-8", errors="replace")))
    error.native_exception_type = identity
    error.native_validation_code = code
    error.native_worker_token = packet.worker_token
    error.native_worker_function = (
        None if packet.worker_function is None else
        packet.worker_function.decode("utf-8", errors="replace")
    )
    error.__suppress_context__ = bool(packet.suppress_context)
    error.add_note(f"{context} ({identity})")
    raise error


def validation_fault(code: int, runtime_message: str) -> RuntimeError:
    """The exception for one recorded validation code."""

    if int(code) == LIST_INDEX_OUT_OF_RANGE:
        return NativeIndexError(f"list index out of range ({runtime_message})")
    if int(code) == TENSOR_INDEX_OUT_OF_RANGE:
        return NativeIndexError(f"tensor index out of range ({runtime_message})")
    if int(code) == MAPPING_KEY_ABSENT:
        return NativeKeyError(f"key not in mapping ({runtime_message})")
    if int(code) == INT_OVERFLOW:
        return NativeIntOverflow(
            "int result left its native width (int64, or int128 past a "
            f"proven-wide operand); no interval proves it ({runtime_message})"
        )
    if int(code) == NEGATIVE_SHIFT_COUNT:
        return NativeValueError(f"negative shift count ({runtime_message})")
    if int(code) == INT_TRUE_DIVISION_INEXACT:
        return NativeIntOverflow(
            "int / int operand is not exact in float64; Python's correctly "
            f"rounded quotient needs Precision limbs ({runtime_message})"
        )
    if int(code) == INT_ZERO_DIVISION:
        return NativeZeroDivisionError(
            f"integer division or modulo by zero ({runtime_message})"
        )
    if int(code) == INT_POWER_NEGATIVE_EXPONENT:
        return NativeIntPowerNegativeExponent(
            "int ** negative int is not an int in Python "
            f"({runtime_message})"
        )
    if int(code) == POW_MODULUS_ZERO:
        return NativeValueError(
            f"pow() 3rd argument cannot be 0 ({runtime_message})"
        )
    if int(code) == FLOAT_POW_ZERO_NEGATIVE:
        return NativeZeroDivisionError(
            f"0.0 cannot be raised to a negative power ({runtime_message})"
        )
    if int(code) == FLOAT_POW_COMPLEX_RESULT:
        return NativeFloatPowComplexResult(
            "negative float ** non-integer float is complex in Python "
            f"({runtime_message})"
        )
    if int(code) == FLOAT_MATH_DOMAIN:
        return NativeValueError(f"math domain error ({runtime_message})")
    if int(code) == FLOAT_POW_OVERFLOW:
        return NativeFloatOverflow(
            f"(34, 'Numerical result out of range') ({runtime_message})"
        )
    if int(code) == FLOAT_MATH_RANGE:
        return NativeFloatOverflow(f"math range error ({runtime_message})")
    if int(code) == RESHAPE_INVALID_SHAPE:
        return NativeValueError(f"invalid reshape shape ({runtime_message})")
    if int(code) == BROADCAST_INCOMPATIBLE_SHAPE:
        return NativeValueError(f"incompatible broadcast shapes ({runtime_message})")
    if int(code) == SCATTER_INCOMPATIBLE_SHAPE:
        return NativeValueError(f"incompatible scatter update shape ({runtime_message})")
    if int(code) == FROMBUFFER_INVALID_EXTENT:
        return NativeValueError(f"invalid frombuffer offset or count ({runtime_message})")
    if int(code) == EMPTY_EXTREMUM:
        return NativeValueError(f"zero-size reduction has no identity ({runtime_message})")
    if int(code) == PRNG_SEED_UNAVAILABLE:
        return RuntimeError(f"native PRNG seed acquisition failed ({runtime_message})")
    return RuntimeError(runtime_message)
