/* PCRE2 UTF-8 interface shared by the compiler's C shell and native rows.
 * Flag values are the public Python RegexFlag argument, never PCRE2 bits. */
#ifndef TURING_REGEX_H
#define TURING_REGEX_H
#include <stdint.h>
#define PCRE2_CODE_UNIT_WIDTH 8
#include <pcre2.h>

static inline int turing_regex_options(uint32_t flags, uint32_t *options) {
    enum { RE_I = 2, RE_M = 8, RE_S = 16, RE_U = 32, RE_X = 64, RE_A = 256 };
    if ((flags & ~(uint32_t)(RE_I|RE_M|RE_S|RE_U|RE_X|RE_A)) || ((flags & RE_U) && (flags & RE_A))) return 0;
    *options = PCRE2_UTF | PCRE2_NEVER_BACKSLASH_C |
        ((flags & RE_A) ? 0u : PCRE2_UCP) |
        ((flags & RE_I) ? PCRE2_CASELESS : 0u) |
        ((flags & RE_M) ? PCRE2_MULTILINE : 0u) |
        ((flags & RE_S) ? PCRE2_DOTALL : 0u) |
        ((flags & RE_X) ? PCRE2_EXTENDED : 0u);
    return 1;
}
#endif
