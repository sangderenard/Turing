/* The native shell and PRNG share OpenSSL 3's opaque public ABI.
 * No Python headers, runtime symbols or hash object handles. */
#ifndef TURING_OPENSSL_H
#define TURING_OPENSSL_H

#include <stddef.h>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#ifndef TURING_LIBCRYPTO_LIBRARY
#define TURING_LIBCRYPTO_LIBRARY "libcrypto-3.dll"
#endif
typedef HMODULE turing_crypto_library;
#define TURING_CRYPTO_SYMBOL(lib, name) GetProcAddress(lib, name)
static inline turing_crypto_library turing_crypto_open(void) {
    return LoadLibraryExA(TURING_LIBCRYPTO_LIBRARY, NULL, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
}
static inline void turing_crypto_close(turing_crypto_library lib) { FreeLibrary(lib); }
#else
#include <dlfcn.h>
#ifndef TURING_LIBCRYPTO_LIBRARY
#ifdef __APPLE__
#define TURING_LIBCRYPTO_LIBRARY "libcrypto.3.dylib"
#else
#define TURING_LIBCRYPTO_LIBRARY "libcrypto.so.3"
#endif
#endif
typedef void *turing_crypto_library;
#define TURING_CRYPTO_SYMBOL(lib, name) dlsym(lib, name)
static inline turing_crypto_library turing_crypto_open(void) {
    return dlopen(TURING_LIBCRYPTO_LIBRARY, RTLD_NOW | RTLD_LOCAL);
}
static inline void turing_crypto_close(turing_crypto_library lib) { dlclose(lib); }
#endif

typedef struct ossl_lib_ctx_st OSSL_LIB_CTX;
typedef int (*turing_digest_fn)(OSSL_LIB_CTX *, const char *, const char *,
                                const void *, size_t, unsigned char *, size_t *);
typedef void (*turing_cleanse_fn)(void *, size_t);

#endif
