/* Native, length-delimited UTF-8 sequences. Handles belong to one launch.
 * Keep both the pattern and copied subject alive for the match data. */
#ifndef TURING_REGEX_RUNTIME_H
#define TURING_REGEX_RUNTIME_H
#include "turing_regex.h"
#include <stdlib.h>

extern void turing_validation_error_named(uint32_t, const char *, const char *);
static void turing_re_error(const char *message) {
    turing_validation_error_named(TURING_RE_RAISE, "builtins.RuntimeError", message);
}

typedef struct turing_re_object {
    pcre2_code *pattern;
    pcre2_match_data *match;
    struct turing_re_object *next;
} turing_re_object;
static _Thread_local turing_re_object *turing_re_objects;

void turing_re_release(void) {
    while (turing_re_objects) {
        turing_re_object *object = turing_re_objects;
        turing_re_objects = object->next;
        pcre2_match_data_free(object->match);
        pcre2_code_free(object->pattern);
        free(object);
    }
}

static uint8_t *turing_re_bytes(const int64_t *data, int64_t size) {
    if (!data || size < 0 || (uint64_t)size >= SIZE_MAX) return NULL;
    uint8_t *bytes = (uint8_t *)malloc((size_t)size + 1);
    if (!bytes) return NULL;
    for (int64_t i = 0; i < size; ++i) {
        if ((uint64_t)data[i] > 255) { free(bytes); return NULL; }
        bytes[i] = (uint8_t)data[i];
    }
    bytes[size] = 0;
    return bytes;
}

static int64_t turing_re_run(const int64_t *pattern, int64_t plen,
                             const int64_t *subject, int64_t slen,
                             int64_t flags, uint32_t mode, int compile_only) {
    uint32_t options = 0;
    if ((uint64_t)flags > UINT32_MAX || !turing_regex_options((uint32_t)flags, &options)) {
        turing_re_error("unsupported regular expression flags");
        return 0;
    }
    uint8_t *p = turing_re_bytes(pattern, plen);
    uint8_t *s = compile_only ? NULL : turing_re_bytes(subject, slen);
    int error = 0;
    PCRE2_SIZE offset = 0;
    pcre2_code *code = NULL;
    pcre2_match_data *match = NULL;
    int64_t result = 0;
    if (!p || (!compile_only && !s)) {
        turing_re_error("invalid native regular expression text buffer");
        goto done;
    }
    code = pcre2_compile(p, (PCRE2_SIZE)plen, options, &error, &offset, NULL);
    if (!code) {
        turing_re_error("PCRE2 could not compile the pattern");
        goto done;
    }
    if (!compile_only) {
        match = pcre2_match_data_create_from_pattern(code, NULL);
        if (!match) { turing_re_error("no memory for regular expression match"); goto done; }
        int rc = pcre2_match(code, s, (PCRE2_SIZE)slen, 0,
                             mode | PCRE2_COPY_MATCHED_SUBJECT, match, NULL);
        if (rc == PCRE2_ERROR_NOMATCH) goto done;
        if (rc < 0) { turing_re_error("PCRE2 match failed"); goto done; }
    }
    turing_re_object *object = (turing_re_object *)malloc(sizeof(*object));
    if (!object) { turing_re_error("no memory for regular expression handle"); goto done; }
    *object = (turing_re_object){code, match, turing_re_objects};
    turing_re_objects = object;
    result = (int64_t)(intptr_t)object;
    code = NULL;
    match = NULL;
done:
    pcre2_match_data_free(match);
    pcre2_code_free(code);
    free(p);
    free(s);
    return result;
}

/* The Python 3.11 re.escape punctuation and ASCII whitespace set. */
static void turing_re_escape(const int64_t *data, int64_t size, int64_t *out,
                             int64_t *length, int64_t capacity, int32_t *status) {
    *status = *length = 0;
    if (size < 0 || capacity < 0) return;
    for (int64_t i = 0; i < size; ++i) {
        int64_t ch = data[i];
        if ((uint64_t)ch > 255) return;
        int escape = ch && strchr("()[]{}?*+-|^$\\.&~# \t\n\r\v\f", (int)ch) != NULL;
        if (capacity - *length < 1 + escape) return;
        if (escape) out[(*length)++] = '\\';
        out[(*length)++] = ch;
    }
    *status = 1;
}
#endif
