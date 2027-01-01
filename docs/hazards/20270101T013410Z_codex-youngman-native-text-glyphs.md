2027-01-01 Native text inside a formatted string (MEASURED, Windows Python 3.11, c36ef3e5)

Autograd.required_cache uses a raw f-string around re.escape(param).
The base test stops at formatted component 5 with projection scalar.
The use_native contract already says utf8_sequence, but the source class
publisher only recognized float64. Preserve the builtins.str evidence,
the native result's own sequence id and the recipe's literal cells.

Lexical scope can change when the compiler forks a process graph.
Relabel SOURCE_LITERAL_VALUE before the glyph recipes, then carry the
canonical literal Ref. Looking up a literal by the current lexical scope
loses it. StringTable glyph ids are signed tokens, never PCRE2 code units.
Check each literal against its token tuple before initializing UTF-8 bytes.
Only an all-byte recipe may pass its resident column to a UTF-8 consumer.

Repro from Turing with TMP and TEMP on F:/scratch/tmp
py -3.11 -m pytest -q tests/test_native_regex.py::test_joined_native_text_keeps_its_utf8_producer

The revised test passes with native PCRE2 for all five inputs. The original
literal search and the slice plus integer-formatting planner regression pass
too. The latter only checks planning. No sphere binary was run here.
