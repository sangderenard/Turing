/* Seed acquisition for abstraction_methods/random.py:random_generator(PRNG).
 * module_seed is the base passed to _expand_seed_bytes (integers as eight
 * little-endian bytes, strings already hashed by seed()). NULL means unset.
 * Every invocation owns its draw. The tensor fill consumes the two words. */
#if defined(__linux__) && !defined(_DEFAULT_SOURCE)
#define _DEFAULT_SOURCE
#endif
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <bcrypt.h>
#ifndef TURING_LIBCRYPTO_LIBRARY
#define TURING_LIBCRYPTO_LIBRARY "libcrypto-3.dll"
#endif
typedef HMODULE prng_library;
#define PRNG_SYMBOL(lib, name) GetProcAddress(lib, name)
static prng_library prng_open(void) {
    return LoadLibraryExA(TURING_LIBCRYPTO_LIBRARY, NULL, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
}
static void prng_close(prng_library lib) { FreeLibrary(lib); }

static int prng_os_bytes(unsigned char *out) {
    HMODULE lib = LoadLibraryExW(L"bcrypt.dll", NULL, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!lib) return -1;
    typedef NTSTATUS (WINAPI *generate_fn)(BCRYPT_ALG_HANDLE, PUCHAR, ULONG, ULONG);
    generate_fn generate = (generate_fn)GetProcAddress(lib, "BCryptGenRandom");
    int ok = generate && generate(NULL, out, 48, BCRYPT_USE_SYSTEM_PREFERRED_RNG) == 0;
    FreeLibrary(lib);
    return ok ? 0 : -1;
}
#else
#include <dlfcn.h>
#include <unistd.h>
#ifdef __APPLE__
#include <sys/random.h>
#endif
#ifndef TURING_LIBCRYPTO_LIBRARY
#ifdef __APPLE__
#define TURING_LIBCRYPTO_LIBRARY "libcrypto.3.dylib"
#else
#define TURING_LIBCRYPTO_LIBRARY "libcrypto.so.3"
#endif
#endif
typedef void *prng_library;
#define PRNG_SYMBOL(lib, name) dlsym(lib, name)
static prng_library prng_open(void) {
    return dlopen(TURING_LIBCRYPTO_LIBRARY, RTLD_NOW | RTLD_LOCAL);
}
static void prng_close(prng_library lib) { dlclose(lib); }
static int prng_os_bytes(unsigned char *out) { return getentropy(out, 48); }
#endif

/* OpenSSL 3's opaque public ABI. No Python headers or runtime symbols. */
typedef struct ossl_lib_ctx_st OSSL_LIB_CTX;
typedef struct evp_cipher_ctx_st EVP_CIPHER_CTX;
typedef struct evp_cipher_st EVP_CIPHER;
typedef struct engine_st ENGINE;

static int prng_draw(prng_library lib, uint64_t *out,
                     const unsigned char *base, size_t size) {
#define LOAD(result, name, args) \
    result (*name) args = (result (*) args)PRNG_SYMBOL(lib, #name); \
    if (!name) return -1
    LOAD(int, EVP_Q_digest, (OSSL_LIB_CTX *, const char *, const char *,
                            const void *, size_t, unsigned char *, size_t *));
    LOAD(const EVP_CIPHER *, EVP_chacha20, (void));
    LOAD(EVP_CIPHER_CTX *, EVP_CIPHER_CTX_new, (void));
    LOAD(void, EVP_CIPHER_CTX_free, (EVP_CIPHER_CTX *));
    LOAD(int, EVP_EncryptInit_ex, (EVP_CIPHER_CTX *, const EVP_CIPHER *, ENGINE *,
                                  const unsigned char *, const unsigned char *));
    LOAD(int, EVP_EncryptUpdate, (EVP_CIPHER_CTX *, unsigned char *, int *,
                                 const unsigned char *, int));
    LOAD(int, EVP_EncryptFinal_ex, (EVP_CIPHER_CTX *, unsigned char *, int *));
    LOAD(void, OPENSSL_cleanse, (void *, size_t));
#undef LOAD

    int status = -1, written = 0, tail = 0;
    EVP_CIPHER_CTX *ctx = NULL;
    unsigned char material[64], input[5 + 48], key[32], nonce[32], iv[16] = {0};
    unsigned char zeros[8] = {0}, stream[8 + 32];
    unsigned char *message = NULL;
    size_t length = 0;
    if (base) {
        static const unsigned char tag[] = "MODULE_SEED";
        const size_t prefix = sizeof(tag) - 1;
        if (size > SIZE_MAX - prefix - 4) return -1;
        length = prefix + size + 4;
        message = malloc(length);
        if (!message) return -1;
        memcpy(message, tag, prefix);
        memcpy(message + prefix, base, size);
        memset(message + prefix + size, 0, 4);
        /* First 48 bytes of SHA256(tag || base || LE32(i)), i = 1, 2. */
        for (unsigned i = 1; i <= 2; ++i) {
            message[prefix + size] = (unsigned char)i;
            if (EVP_Q_digest(NULL, "SHA256", NULL, message, length,
                             material + 32 * (i - 1), NULL) != 1) goto done;
        }
    } else if (prng_os_bytes(material) != 0) {
        goto done;
    }
    memcpy(input, "key", 3);
    memcpy(input + 3, material, 48);
    if (EVP_Q_digest(NULL, "SHA256", NULL, input, 3 + 48, key, NULL) != 1) goto done;
    memcpy(input, "nonce", 5);
    memcpy(input + 5, material, 48);
    if (EVP_Q_digest(NULL, "SHA256", NULL, input, 5 + 48, nonce, NULL) != 1) goto done;

    /* Only block zero is requested. Its last four state words are exactly
     * LE32(0) || nonce[:12] in the raw ChaCha20 IV. */
    memcpy(iv + 4, nonce, 12);
    ctx = EVP_CIPHER_CTX_new();
    if (!ctx || EVP_EncryptInit_ex(ctx, EVP_chacha20(), NULL, key, iv) != 1 ||
        EVP_EncryptUpdate(ctx, stream, &written, zeros, sizeof(zeros)) != 1 ||
        written != 8 || EVP_EncryptFinal_ex(ctx, stream + written, &tail) != 1 ||
        tail != 0) goto done;
    *out = 0;
    for (unsigned i = 0; i < 8; ++i) *out |= (uint64_t)stream[i] << (8 * i);
    status = 0;
done:
    if (ctx) EVP_CIPHER_CTX_free(ctx);
    if (message) {
        OPENSSL_cleanse(message, length);
        free(message);
    }
    OPENSSL_cleanse(material, sizeof(material));
    OPENSSL_cleanse(input, sizeof(input));
    OPENSSL_cleanse(key, sizeof(key));
    OPENSSL_cleanse(nonce, sizeof(nonce));
    OPENSSL_cleanse(iv, sizeof(iv));
    OPENSSL_cleanse(stream, sizeof(stream));
    return status;
}

int turing_prng_fresh64(uint64_t *out, const unsigned char *module_seed,
                        size_t module_seed_size) {
    if (!out || (!module_seed && module_seed_size)) return -1;
    prng_library lib = prng_open();
    if (!lib) return -1;
    int status = prng_draw(lib, out, module_seed, module_seed_size);
    prng_close(lib);
    return status;
}

/* A configured host seed is borrowed for one synchronous invocation only.
 * No PRNG state survives a draw. Native callers without a binding use OS
 * entropy. An empty byte seed is different from no seed. */
static _Thread_local const unsigned char *module_seed;
static _Thread_local size_t module_seed_size;

#ifdef _WIN32
__declspec(dllexport)
#endif
void turing_prng_bind(const unsigned char *bytes, size_t length) {
    module_seed = bytes;
    module_seed_size = length;
}

int turing_prng_seed(uint64_t *out) {
    uint64_t state;
    if (!out || turing_prng_fresh64(&state, module_seed, module_seed_size)) return -1;
    /* make_xoroshiro128ss initializes its two words with SplitMix64. */
    for (unsigned i = 0; i < 2; ++i) {
        state += UINT64_C(0x9e3779b97f4a7c15);
        uint64_t z = state;
        z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
        out[i] = z ^ (z >> 31);
    }
    return 0;
}
