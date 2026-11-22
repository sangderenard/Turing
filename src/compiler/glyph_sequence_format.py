"""Authored scalar formatting for resident glyph-token sequences.

These are ordinary Python helpers on ``list[int]``.  Source pursuit lowers
their arithmetic, loops, branches, and ``append`` calls through the normal
ProcessGraph and resident-sequence path; no backend formatting opcode or host
object is involved.  Each list element is the incumbent reversible
``StringTable`` token for one character.
"""
from __future__ import annotations

import math

from .string_table import string_token


_GLYPH_MINUS = string_token("-")
_GLYPH_LOWER_X = string_token("x")
_GLYPH_DIGITS = (
    string_token("0"),
    string_token("1"),
    string_token("2"),
    string_token("3"),
    string_token("4"),
    string_token("5"),
    string_token("6"),
    string_token("7"),
    string_token("8"),
    string_token("9"),
)
_GLYPH_LOWER_HEX_DIGITS = (
    string_token("0"),
    string_token("1"),
    string_token("2"),
    string_token("3"),
    string_token("4"),
    string_token("5"),
    string_token("6"),
    string_token("7"),
    string_token("8"),
    string_token("9"),
    string_token("a"),
    string_token("b"),
    string_token("c"),
    string_token("d"),
    string_token("e"),
    string_token("f"),
)
_INT64_MIN = -(1 << 63)


def quoted_string_glyph_tokens(value: str) -> list[int]:
    """Return a lossless, Python-readable quoted spelling of ``value``.

    This is the compiler's authored string representation.  It deliberately
    does not call CPython's ``repr``: every delimiter and escape is selected
    here and converted through the incumbent reversible ``StringTable``.
    Printable Unicode remains itself; control and non-printing code points
    use fixed-width hexadecimal escapes.
    """

    quote = '"' if "'" in value and '"' not in value else "'"
    spelling: list[str] = [quote]
    short_escapes = {
        "\\": "\\\\",
        "\t": "\\t",
        "\n": "\\n",
        "\r": "\\r",
    }
    for character in value:
        if character == quote:
            spelling.extend(("\\", quote))
            continue
        escaped = short_escapes.get(character)
        if escaped is not None:
            spelling.extend(escaped)
            continue
        codepoint = ord(character)
        if character.isprintable():
            spelling.append(character)
        elif codepoint <= 0xFF:
            spelling.extend((
                "\\", "x",
                "0123456789abcdef"[(codepoint >> 4) & 0xF],
                "0123456789abcdef"[codepoint & 0xF],
            ))
        elif codepoint <= 0xFFFF:
            spelling.extend(("\\", "u"))
            for shift in (12, 8, 4, 0):
                spelling.append(
                    "0123456789abcdef"[(codepoint >> shift) & 0xF]
                )
        else:
            spelling.extend(("\\", "U"))
            for shift in (28, 24, 20, 16, 12, 8, 4, 0):
                spelling.append(
                    "0123456789abcdef"[(codepoint >> shift) & 0xF]
                )
    spelling.append(quote)
    return [string_token(character) for character in spelling]


def static_literal_repr_glyph_tokens(value: object) -> list[int] | None:
    """Spell the closed literal subset with authored glyph operations.

    ``None`` means that the literal is outside this formatter's declared
    scalar faculty; callers must retain the ordinary resident-value path
    rather than asking the host interpreter for a representation.
    """

    if value is None:
        return [string_token(character) for character in "None"]
    if value is True:
        return [string_token(character) for character in "True"]
    if value is False:
        return [string_token(character) for character in "False"]
    if isinstance(value, int):
        return decimal_integer_glyph_tokens(value)
    if isinstance(value, str):
        return quoted_string_glyph_tokens(value)
    return None


def decimal_digit_glyph_token(digit: int) -> int:
    """Return the single-glyph token for a proven decimal digit."""

    if digit == 0:
        return _GLYPH_DIGITS[0]
    if digit == 1:
        return _GLYPH_DIGITS[1]
    if digit == 2:
        return _GLYPH_DIGITS[2]
    if digit == 3:
        return _GLYPH_DIGITS[3]
    if digit == 4:
        return _GLYPH_DIGITS[4]
    if digit == 5:
        return _GLYPH_DIGITS[5]
    if digit == 6:
        return _GLYPH_DIGITS[6]
    if digit == 7:
        return _GLYPH_DIGITS[7]
    if digit == 8:
        return _GLYPH_DIGITS[8]
    return _GLYPH_DIGITS[9]


def append_decimal_integer_glyphs(destination: list[int], value: int) -> None:
    """Append Python's base-ten spelling of one signed int64 value.

    The minimum int64 value is written literally so negation never overflows
    in native fixed-width arithmetic.  Every other value is emitted from the
    most-significant digit, avoiding a second sequence or a reverse mutation.
    """

    if value == _INT64_MIN:
        destination.append(_GLYPH_MINUS)
        destination.append(_GLYPH_DIGITS[9])
        destination.append(_GLYPH_DIGITS[2])
        destination.append(_GLYPH_DIGITS[2])
        destination.append(_GLYPH_DIGITS[3])
        destination.append(_GLYPH_DIGITS[3])
        destination.append(_GLYPH_DIGITS[7])
        destination.append(_GLYPH_DIGITS[2])
        destination.append(_GLYPH_DIGITS[0])
        destination.append(_GLYPH_DIGITS[3])
        destination.append(_GLYPH_DIGITS[6])
        destination.append(_GLYPH_DIGITS[8])
        destination.append(_GLYPH_DIGITS[5])
        destination.append(_GLYPH_DIGITS[4])
        destination.append(_GLYPH_DIGITS[7])
        destination.append(_GLYPH_DIGITS[7])
        destination.append(_GLYPH_DIGITS[5])
        destination.append(_GLYPH_DIGITS[8])
        destination.append(_GLYPH_DIGITS[0])
        destination.append(_GLYPH_DIGITS[8])
        return
    if value < 0:
        destination.append(_GLYPH_MINUS)
        value = -value
    if value == 0:
        destination.append(_GLYPH_DIGITS[0])
        return
    divisor = 1
    while value // divisor >= 10:
        divisor *= 10
    while divisor > 0:
        digit = value // divisor
        destination.append(decimal_digit_glyph_token(digit))
        value %= divisor
        divisor //= 10


def decimal_integer_glyph_tokens(value: int) -> list[int]:
    """Construct one resident-sequence-shaped integer spelling."""

    result: list[int] = []
    append_decimal_integer_glyphs(result, value)
    return result


def lower_hex_digit_glyph_token(digit: int) -> int:
    """Return the single-glyph token for a proven hexadecimal digit."""

    if digit < 10:
        return decimal_digit_glyph_token(digit)
    if digit == 10:
        return _GLYPH_LOWER_HEX_DIGITS[10]
    if digit == 11:
        return _GLYPH_LOWER_HEX_DIGITS[11]
    if digit == 12:
        return _GLYPH_LOWER_HEX_DIGITS[12]
    if digit == 13:
        return _GLYPH_LOWER_HEX_DIGITS[13]
    if digit == 14:
        return _GLYPH_LOWER_HEX_DIGITS[14]
    return _GLYPH_LOWER_HEX_DIGITS[15]


_GLYPH_DOT = string_token(".")
_GLYPH_PLUS = string_token("+")
_GLYPH_LOWER_E = string_token("e")
_GLYPH_LOWER_N = string_token("n")
_GLYPH_LOWER_A = string_token("a")
_GLYPH_LOWER_I = string_token("i")
_GLYPH_LOWER_F = string_token("f")
#: One decimal limb of the exact digit expansion: nine digits, so a limb
#: times a factor below 2**31 plus its carry stays inside int64.
_DECIMAL_LIMB = 1000000000
_POW2_CHUNK = 1073741824          # 2**30
_POW5_CHUNK = 1220703125          # 5**13
_FLOAT_TWO_53 = 9007199254740992.0
_FLOAT_TWO_52 = 4503599627370496.0
_FLOAT_MAX = 1.7976931348623157e308


def general_float_glyph_tokens(value: float, precision: int) -> list[int]:
    """Construct Python's ``format(value, f".{precision}g")`` spelling.

    The double is decomposed exactly as ``m * 2**e`` (``m`` at most 53 bits),
    its exact decimal digits are expanded in base-10**9 limbs (``m * 2**e``,
    or ``m * 5**-e`` with the point moved ``-e`` places), rounded to
    ``precision`` (at least 1; the linker passes ``max(p, 1)``, Python's
    ``.0g`` rule) significant digits half-to-even on those exact digits, and
    laid out by the ``g`` rule: fixed notation when ``-4 <= exponent <
    precision``, else scientific, trailing zeros and a bare point removed.
    """

    result: list[int] = []
    if value != value:
        result.append(_GLYPH_LOWER_N)
        result.append(_GLYPH_LOWER_A)
        result.append(_GLYPH_LOWER_N)
        return result
    negative = value < 0.0 or (value == 0.0 and math.copysign(1.0, value) < 0.0)
    magnitude = -value if value < 0.0 else value
    if negative:
        result.append(_GLYPH_MINUS)
    if magnitude > _FLOAT_MAX:
        result.append(_GLYPH_LOWER_I)
        result.append(_GLYPH_LOWER_N)
        result.append(_GLYPH_LOWER_F)
        return result
    if magnitude == 0.0:
        result.append(_GLYPH_DIGITS[0])
        return result
    # Exact decomposition: scaling a double by two is exact, and a double in
    # [2**52, 2**53) is an integer.
    scaled = magnitude
    binary_exponent = 0
    while scaled >= _FLOAT_TWO_53:
        scaled = scaled * 0.5
        binary_exponent += 1
    while scaled < _FLOAT_TWO_52:
        scaled = scaled * 2.0
        binary_exponent -= 1
    mantissa = int(scaled)
    while mantissa % 2 == 0:
        mantissa = mantissa // 2
        binary_exponent += 1
    limbs: list[int] = []
    limbs.append(mantissa % _DECIMAL_LIMB)
    limbs.append((mantissa // _DECIMAL_LIMB) % _DECIMAL_LIMB)
    limbs.append(mantissa // (_DECIMAL_LIMB * _DECIMAL_LIMB))
    # The exact integer is ``m * 2**e`` (e >= 0) or ``m * 5**-e`` with the
    # decimal point moved ``-e`` places (e < 0): the factors first, then one
    # in-place limb multiplication per factor.
    decimal_shift = 0
    remaining = binary_exponent
    base = 2
    chunk = _POW2_CHUNK
    chunk_power = 30
    if binary_exponent < 0:
        remaining = -binary_exponent
        decimal_shift = remaining
        base = 5
        chunk = _POW5_CHUNK
        chunk_power = 13
    factors: list[int] = []
    while remaining >= chunk_power:
        factors.append(chunk)
        remaining -= chunk_power
    factor = 1
    while remaining > 0:
        factor *= base
        remaining -= 1
    factors.append(factor)
    factor_index = 0
    while factor_index < len(factors):
        multiplier = factors[factor_index]
        carry = 0
        limb_index = 0
        while limb_index < len(limbs):
            product = limbs[limb_index] * multiplier + carry
            limbs[limb_index] = product % _DECIMAL_LIMB
            carry = product // _DECIMAL_LIMB
            limb_index += 1
        while carry > 0:
            limbs.append(carry % _DECIMAL_LIMB)
            carry = carry // _DECIMAL_LIMB
        factor_index += 1
    # The exact digits, most significant first: the top limb without leading
    # zeros, every lower limb as nine digits.
    digits: list[int] = []
    top = len(limbs) - 1
    while top > 0 and limbs[top] == 0:
        top -= 1
    limb_value = limbs[top]
    divisor = 1
    while limb_value // divisor >= 10:
        divisor *= 10
    while divisor > 0:
        digits.append(limb_value // divisor)
        limb_value %= divisor
        divisor //= 10
    limb_index = top - 1
    while limb_index >= 0:
        limb_value = limbs[limb_index]
        divisor = 100000000
        while divisor > 0:
            digits.append(limb_value // divisor)
            limb_value %= divisor
            divisor //= 10
        limb_index -= 1
    exponent = len(digits) - 1 - decimal_shift
    # Round the exact digits to ``precision`` significant digits, half to
    # even, exactly as CPython's correctly rounded float formatting does.
    significant: list[int] = []
    index = 0
    while index < precision:
        significant.append(digits[index] if index < len(digits) else 0)
        index += 1
    round_up = False
    if len(digits) > precision:
        first_dropped = digits[precision]
        if first_dropped > 5:
            round_up = True
        elif first_dropped == 5:
            later = precision + 1
            nonzero_later = False
            while later < len(digits):
                if digits[later] != 0:
                    nonzero_later = True
                later += 1
            if nonzero_later:
                round_up = True
            elif significant[precision - 1] % 2 == 1:
                round_up = True
    # The rounding carry runs as arithmetic on every digit it reaches; a
    # carry out of the first digit (all nines) leaves zeros, so the first
    # digit takes the carry and the exponent grows by it.
    carry = 1 if round_up else 0
    position = precision - 1
    while position >= 0 and carry == 1:
        total = significant[position] + carry
        significant[position] = total % 10
        carry = total // 10
        position -= 1
    significant[0] = significant[0] + carry
    exponent += carry
    # Trailing zeros of the significant digits are not printed under ``g``.
    last = precision - 1
    while last > 0 and significant[last] == 0:
        last -= 1
    if -4 <= exponent < precision:
        if exponent >= 0:
            position = 0
            while position <= exponent:
                result.append(decimal_digit_glyph_token(significant[position]))
                position += 1
            if last > exponent:
                result.append(_GLYPH_DOT)
                while position <= last:
                    result.append(decimal_digit_glyph_token(significant[position]))
                    position += 1
        else:
            result.append(_GLYPH_DIGITS[0])
            result.append(_GLYPH_DOT)
            zeros = -exponent - 1
            while zeros > 0:
                result.append(_GLYPH_DIGITS[0])
                zeros -= 1
            position = 0
            while position <= last:
                result.append(decimal_digit_glyph_token(significant[position]))
                position += 1
        return result
    result.append(decimal_digit_glyph_token(significant[0]))
    if last > 0:
        result.append(_GLYPH_DOT)
        position = 1
        while position <= last:
            result.append(decimal_digit_glyph_token(significant[position]))
            position += 1
    # Python's exponent suffix: ``e``, a sign, at least two digits.
    result.append(_GLYPH_LOWER_E)
    exponent_magnitude = exponent
    if exponent < 0:
        result.append(_GLYPH_MINUS)
        exponent_magnitude = -exponent
    else:
        result.append(_GLYPH_PLUS)
    if exponent_magnitude < 10:
        result.append(_GLYPH_DIGITS[0])
    divisor = 1
    while exponent_magnitude // divisor >= 10:
        divisor *= 10
    while divisor > 0:
        result.append(decimal_digit_glyph_token(exponent_magnitude // divisor))
        exponent_magnitude %= divisor
        divisor //= 10
    return result


def prefixed_lower_hex_integer_glyph_tokens(value: int) -> list[int]:
    """Construct Python's ``#x`` spelling for one signed int64 value."""

    result: list[int] = []
    if value == _INT64_MIN:
        result.append(_GLYPH_MINUS)
        result.append(_GLYPH_DIGITS[0])
        result.append(_GLYPH_LOWER_X)
        result.append(_GLYPH_LOWER_HEX_DIGITS[8])
        index = 0
        while index < 15:
            result.append(_GLYPH_DIGITS[0])
            index += 1
        return result
    if value < 0:
        result.append(_GLYPH_MINUS)
        value = -value
    result.append(_GLYPH_DIGITS[0])
    result.append(_GLYPH_LOWER_X)
    if value == 0:
        result.append(_GLYPH_DIGITS[0])
        return result
    divisor = 1
    while value // divisor >= 16:
        divisor *= 16
    while divisor > 0:
        digit = value // divisor
        result.append(lower_hex_digit_glyph_token(digit))
        value %= divisor
        divisor //= 16
    return result
