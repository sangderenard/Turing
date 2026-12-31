// See turing_gl_lane.h for the contract.
#include "turing_gl_lane.h"
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#ifndef TURING_SDL2_LIBRARY
#error "TURING_SDL2_LIBRARY must name the SDL2 library this artifact loads"
#endif

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#define TURING_GL_API __stdcall
typedef HMODULE turing_library;
static turing_library turing_gl_open(const char *path) { return LoadLibraryA(path); }
static void *turing_gl_symbol(turing_library library, const char *name) {
    return (void *)GetProcAddress(library, name);
}
static CRITICAL_SECTION turing_gl_lock;
static INIT_ONCE turing_gl_lock_once = INIT_ONCE_STATIC_INIT;
static BOOL CALLBACK turing_gl_lock_init(PINIT_ONCE once, PVOID p, PVOID *c) {
    (void)once; (void)p; (void)c;
    InitializeCriticalSection(&turing_gl_lock);
    return TRUE;
}
static void turing_gl_enter(void) {
    InitOnceExecuteOnce(&turing_gl_lock_once, turing_gl_lock_init, NULL, NULL);
    EnterCriticalSection(&turing_gl_lock);
}
static void turing_gl_leave(void) { LeaveCriticalSection(&turing_gl_lock); }
#else
#include <dlfcn.h>
#include <pthread.h>
#define TURING_GL_API
typedef void *turing_library;
static turing_library turing_gl_open(const char *path) { return dlopen(path, RTLD_NOW | RTLD_LOCAL); }
static void *turing_gl_symbol(turing_library library, const char *name) { return dlsym(library, name); }
static pthread_mutex_t turing_gl_lock = PTHREAD_MUTEX_INITIALIZER;
static void turing_gl_enter(void) { pthread_mutex_lock(&turing_gl_lock); }
static void turing_gl_leave(void) { pthread_mutex_unlock(&turing_gl_lock); }
#endif

#define SDL_INIT_VIDEO 0x00000020u
#define SDL_WINDOWPOS_UNDEFINED 0x1FFF0000
#define SDL_WINDOW_OPENGL 0x00000002u
#define SDL_WINDOW_HIDDEN 0x00000008u
#define SDL_GL_CONTEXT_MAJOR_VERSION 17
#define SDL_GL_CONTEXT_MINOR_VERSION 18
#define SDL_GL_CONTEXT_PROFILE_MASK 21
#define SDL_GL_CONTEXT_PROFILE_CORE 1

#define GL_COMPUTE_SHADER 0x91B9u
#define GL_COMPILE_STATUS 0x8B81u
#define GL_LINK_STATUS 0x8B82u
#define GL_SHADER_STORAGE_BUFFER 0x90D2u
#define GL_DYNAMIC_COPY 0x88EAu
#define GL_SHADER_STORAGE_BARRIER_BIT 0x00002000u
#define GL_BUFFER_UPDATE_BARRIER_BIT 0x00000200u
#define GL_MAX_COMPUTE_WORK_GROUP_COUNT 0x91BEu
#define GL_RENDERER 0x1F01u
#define GL_NO_ERROR 0u

typedef unsigned int GLuint;
typedef unsigned int GLenum;
typedef unsigned int GLbitfield;
typedef int GLint;
typedef int GLsizei;
typedef char GLchar;
typedef ptrdiff_t GLsizeiptr;
typedef ptrdiff_t GLintptr;
typedef unsigned char GLubyte;

typedef int (*PFN_SDL_InitSubSystem)(uint32_t);
typedef int (*PFN_SDL_GL_SetAttribute)(int, int);
typedef void *(*PFN_SDL_CreateWindow)(const char *, int, int, int, int, uint32_t);
typedef void *(*PFN_SDL_GL_CreateContext)(void *);
typedef int (*PFN_SDL_GL_MakeCurrent)(void *, void *);
typedef void *(*PFN_SDL_GL_GetProcAddress)(const char *);
typedef void *(*PFN_SDL_GL_GetCurrentWindow)(void);
typedef void *(*PFN_SDL_GL_GetCurrentContext)(void);
typedef const char *(*PFN_SDL_GetError)(void);

typedef GLuint (TURING_GL_API *PFN_glCreateShader)(GLenum);
typedef void (TURING_GL_API *PFN_glShaderSource)(GLuint, GLsizei, const GLchar *const *, const GLint *);
typedef void (TURING_GL_API *PFN_glCompileShader)(GLuint);
typedef void (TURING_GL_API *PFN_glGetShaderiv)(GLuint, GLenum, GLint *);
typedef void (TURING_GL_API *PFN_glGetShaderInfoLog)(GLuint, GLsizei, GLsizei *, GLchar *);
typedef GLuint (TURING_GL_API *PFN_glCreateProgram)(void);
typedef void (TURING_GL_API *PFN_glAttachShader)(GLuint, GLuint);
typedef void (TURING_GL_API *PFN_glLinkProgram)(GLuint);
typedef void (TURING_GL_API *PFN_glGetProgramiv)(GLuint, GLenum, GLint *);
typedef void (TURING_GL_API *PFN_glGetProgramInfoLog)(GLuint, GLsizei, GLsizei *, GLchar *);
typedef void (TURING_GL_API *PFN_glDeleteShader)(GLuint);
typedef void (TURING_GL_API *PFN_glUseProgram)(GLuint);
typedef void (TURING_GL_API *PFN_glGenBuffers)(GLsizei, GLuint *);
typedef void (TURING_GL_API *PFN_glBindBuffer)(GLenum, GLuint);
typedef void (TURING_GL_API *PFN_glBufferData)(GLenum, GLsizeiptr, const void *, GLenum);
typedef void (TURING_GL_API *PFN_glBindBufferBase)(GLenum, GLuint, GLuint);
typedef void (TURING_GL_API *PFN_glDispatchCompute)(GLuint, GLuint, GLuint);
typedef void (TURING_GL_API *PFN_glMemoryBarrier)(GLbitfield);
typedef void (TURING_GL_API *PFN_glFinish)(void);
typedef void (TURING_GL_API *PFN_glGetBufferSubData)(GLenum, GLintptr, GLsizeiptr, void *);
typedef void (TURING_GL_API *PFN_glDeleteBuffers)(GLsizei, const GLuint *);
typedef void (TURING_GL_API *PFN_glGetIntegeri_v)(GLenum, GLuint, GLint *);
typedef const GLubyte *(TURING_GL_API *PFN_glGetString)(GLenum);
typedef GLenum (TURING_GL_API *PFN_glGetError)(void);

static struct {
    int state;  /* 0 untried, 1 ready, -1 unavailable for good */
    turing_library sdl;
    void *window, *context;
    PFN_SDL_GL_MakeCurrent make_current;
    PFN_SDL_GL_GetCurrentWindow current_window;
    PFN_SDL_GL_GetCurrentContext current_context;
    PFN_SDL_GetError sdl_error;
    PFN_glCreateShader CreateShader; PFN_glShaderSource ShaderSource;
    PFN_glCompileShader CompileShader; PFN_glGetShaderiv GetShaderiv;
    PFN_glGetShaderInfoLog GetShaderInfoLog; PFN_glCreateProgram CreateProgram;
    PFN_glAttachShader AttachShader; PFN_glLinkProgram LinkProgram;
    PFN_glGetProgramiv GetProgramiv; PFN_glGetProgramInfoLog GetProgramInfoLog;
    PFN_glDeleteShader DeleteShader; PFN_glUseProgram UseProgram;
    PFN_glGenBuffers GenBuffers; PFN_glBindBuffer BindBuffer;
    PFN_glBufferData BufferData; PFN_glBindBufferBase BindBufferBase;
    PFN_glDispatchCompute DispatchCompute; PFN_glMemoryBarrier MemoryBarrier;
    PFN_glFinish Finish; PFN_glGetBufferSubData GetBufferSubData;
    PFN_glDeleteBuffers DeleteBuffers; PFN_glGetIntegeri_v GetIntegeri_v;
    PFN_glGetString GetString; PFN_glGetError GetError;
    GLint max_groups_x;
    char renderer[256];
} turing_gl;

static char turing_gl_error[1024];
static unsigned long long turing_gl_completed;

static void turing_gl_refuse(const char *what, const char *detail) {
    snprintf(turing_gl_error, sizeof turing_gl_error, "%s%s%s",
             what, detail && *detail ? ": " : "", detail ? detail : "");
}

#define TURING_GL_LOAD(field, type, symbol) do { \
    turing_gl.field = (type)get_proc(symbol); \
    if (!turing_gl.field) { turing_gl_refuse("missing OpenGL entry", symbol); return -1; } \
} while (0)

/* Context bring-up, once. The host's current context (if any) is restored
 * by the caller around every use, so creating ours here never steals the
 * host's thread binding for longer than one dispatch. */
static int turing_gl_bring_up(void) {
    PFN_SDL_InitSubSystem init;
    PFN_SDL_GL_SetAttribute set_attribute;
    PFN_SDL_CreateWindow create_window;
    PFN_SDL_GL_CreateContext create_context;
    PFN_SDL_GL_GetProcAddress get_proc;
    turing_gl.sdl = turing_gl_open(TURING_SDL2_LIBRARY);
    if (!turing_gl.sdl) { turing_gl_refuse("cannot load SDL2", TURING_SDL2_LIBRARY); return -1; }
    init = (PFN_SDL_InitSubSystem)turing_gl_symbol(turing_gl.sdl, "SDL_InitSubSystem");
    set_attribute = (PFN_SDL_GL_SetAttribute)turing_gl_symbol(turing_gl.sdl, "SDL_GL_SetAttribute");
    create_window = (PFN_SDL_CreateWindow)turing_gl_symbol(turing_gl.sdl, "SDL_CreateWindow");
    create_context = (PFN_SDL_GL_CreateContext)turing_gl_symbol(turing_gl.sdl, "SDL_GL_CreateContext");
    get_proc = (PFN_SDL_GL_GetProcAddress)turing_gl_symbol(turing_gl.sdl, "SDL_GL_GetProcAddress");
    turing_gl.make_current = (PFN_SDL_GL_MakeCurrent)turing_gl_symbol(turing_gl.sdl, "SDL_GL_MakeCurrent");
    turing_gl.current_window = (PFN_SDL_GL_GetCurrentWindow)turing_gl_symbol(turing_gl.sdl, "SDL_GL_GetCurrentWindow");
    turing_gl.current_context = (PFN_SDL_GL_GetCurrentContext)turing_gl_symbol(turing_gl.sdl, "SDL_GL_GetCurrentContext");
    turing_gl.sdl_error = (PFN_SDL_GetError)turing_gl_symbol(turing_gl.sdl, "SDL_GetError");
    if (!init || !set_attribute || !create_window || !create_context || !get_proc
        || !turing_gl.make_current || !turing_gl.current_window
        || !turing_gl.current_context || !turing_gl.sdl_error) {
        turing_gl_refuse("SDL2 lacks a required entry", TURING_SDL2_LIBRARY);
        return -1;
    }
    if (init(SDL_INIT_VIDEO) != 0) { turing_gl_refuse("SDL video init failed", turing_gl.sdl_error()); return -1; }
    set_attribute(SDL_GL_CONTEXT_MAJOR_VERSION, 4);
    set_attribute(SDL_GL_CONTEXT_MINOR_VERSION, 3);
    set_attribute(SDL_GL_CONTEXT_PROFILE_MASK, SDL_GL_CONTEXT_PROFILE_CORE);
    turing_gl.window = create_window("turing-gl-lane", SDL_WINDOWPOS_UNDEFINED,
        SDL_WINDOWPOS_UNDEFINED, 1, 1, SDL_WINDOW_OPENGL | SDL_WINDOW_HIDDEN);
    if (!turing_gl.window) { turing_gl_refuse("SDL window failed", turing_gl.sdl_error()); return -1; }
    turing_gl.context = create_context(turing_gl.window);
    if (!turing_gl.context) { turing_gl_refuse("OpenGL 4.3 core context failed", turing_gl.sdl_error()); return -1; }
    TURING_GL_LOAD(CreateShader, PFN_glCreateShader, "glCreateShader");
    TURING_GL_LOAD(ShaderSource, PFN_glShaderSource, "glShaderSource");
    TURING_GL_LOAD(CompileShader, PFN_glCompileShader, "glCompileShader");
    TURING_GL_LOAD(GetShaderiv, PFN_glGetShaderiv, "glGetShaderiv");
    TURING_GL_LOAD(GetShaderInfoLog, PFN_glGetShaderInfoLog, "glGetShaderInfoLog");
    TURING_GL_LOAD(CreateProgram, PFN_glCreateProgram, "glCreateProgram");
    TURING_GL_LOAD(AttachShader, PFN_glAttachShader, "glAttachShader");
    TURING_GL_LOAD(LinkProgram, PFN_glLinkProgram, "glLinkProgram");
    TURING_GL_LOAD(GetProgramiv, PFN_glGetProgramiv, "glGetProgramiv");
    TURING_GL_LOAD(GetProgramInfoLog, PFN_glGetProgramInfoLog, "glGetProgramInfoLog");
    TURING_GL_LOAD(DeleteShader, PFN_glDeleteShader, "glDeleteShader");
    TURING_GL_LOAD(UseProgram, PFN_glUseProgram, "glUseProgram");
    TURING_GL_LOAD(GenBuffers, PFN_glGenBuffers, "glGenBuffers");
    TURING_GL_LOAD(BindBuffer, PFN_glBindBuffer, "glBindBuffer");
    TURING_GL_LOAD(BufferData, PFN_glBufferData, "glBufferData");
    TURING_GL_LOAD(BindBufferBase, PFN_glBindBufferBase, "glBindBufferBase");
    TURING_GL_LOAD(DispatchCompute, PFN_glDispatchCompute, "glDispatchCompute");
    TURING_GL_LOAD(MemoryBarrier, PFN_glMemoryBarrier, "glMemoryBarrier");
    TURING_GL_LOAD(Finish, PFN_glFinish, "glFinish");
    TURING_GL_LOAD(GetBufferSubData, PFN_glGetBufferSubData, "glGetBufferSubData");
    TURING_GL_LOAD(DeleteBuffers, PFN_glDeleteBuffers, "glDeleteBuffers");
    TURING_GL_LOAD(GetIntegeri_v, PFN_glGetIntegeri_v, "glGetIntegeri_v");
    TURING_GL_LOAD(GetString, PFN_glGetString, "glGetString");
    TURING_GL_LOAD(GetError, PFN_glGetError, "glGetError");
    turing_gl.GetIntegeri_v(GL_MAX_COMPUTE_WORK_GROUP_COUNT, 0u, &turing_gl.max_groups_x);
    {
        const GLubyte *renderer = turing_gl.GetString(GL_RENDERER);
        snprintf(turing_gl.renderer, sizeof turing_gl.renderer, "%s",
                 renderer ? (const char *)renderer : "");
    }
    return 1;
}

static int turing_gl_link(turing_gl_lane *lane) {
    GLint ok = 0;
    GLsizei written = 0;
    GLchar log[1024];
    GLuint shader = turing_gl.CreateShader(GL_COMPUTE_SHADER);
    GLuint program;
    turing_gl.ShaderSource(shader, 1, (const GLchar *const *)&lane->source, NULL);
    turing_gl.CompileShader(shader);
    turing_gl.GetShaderiv(shader, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        turing_gl.GetShaderInfoLog(shader, (GLsizei)sizeof log - 1, &written, log);
        log[written] = 0;
        turing_gl.DeleteShader(shader);
        turing_gl_refuse(lane->name, log);
        return -1;
    }
    program = turing_gl.CreateProgram();
    turing_gl.AttachShader(program, shader);
    turing_gl.LinkProgram(program);
    turing_gl.DeleteShader(shader);
    turing_gl.GetProgramiv(program, GL_LINK_STATUS, &ok);
    if (!ok) {
        turing_gl.GetProgramInfoLog(program, (GLsizei)sizeof log - 1, &written, log);
        log[written] = 0;
        turing_gl_refuse(lane->name, log);
        return -1;
    }
    lane->program = program;
    return 1;
}

static int turing_gl_run(
    turing_gl_lane *lane, int buffer_count, void *const *buffers,
    const size_t *buffer_bytes, const unsigned char *written,
    const void *feed, size_t feed_bytes, unsigned long long count)
{
    GLuint names[64];
    const double zero = 0.0;
    unsigned long long groups = (count + lane->local_size - 1u) / lane->local_size;
    int index, result = 0;
    if (buffer_count < 0 || buffer_count + 1 > (int)(sizeof names / sizeof names[0])) {
        turing_gl_refuse(lane->name, "more storage buffers than this runtime binds");
        return 1;
    }
    if (groups == 0u || groups > (unsigned long long)turing_gl.max_groups_x) {
        turing_gl_refuse(lane->name, "work-group count outside the device's x limit");
        return 1;
    }
    turing_gl.GetError();
    turing_gl.GenBuffers(buffer_count + 1, names);
    for (index = 0; index < buffer_count; ++index) {
        turing_gl.BindBuffer(GL_SHADER_STORAGE_BUFFER, names[index]);
        turing_gl.BufferData(GL_SHADER_STORAGE_BUFFER, (GLsizeiptr)buffer_bytes[index],
                             buffers[index], GL_DYNAMIC_COPY);
        turing_gl.BindBufferBase(GL_SHADER_STORAGE_BUFFER, (GLuint)index, names[index]);
    }
    /* An empty feed still binds a block: a zero-size storage buffer is not
     * a legal binding, so the block holds one unread double. */
    turing_gl.BindBuffer(GL_SHADER_STORAGE_BUFFER, names[buffer_count]);
    turing_gl.BufferData(GL_SHADER_STORAGE_BUFFER,
                         (GLsizeiptr)(feed_bytes ? feed_bytes : sizeof zero),
                         feed_bytes ? feed : (const void *)&zero, GL_DYNAMIC_COPY);
    turing_gl.BindBufferBase(GL_SHADER_STORAGE_BUFFER, (GLuint)buffer_count, names[buffer_count]);
    turing_gl.UseProgram(lane->program);
    turing_gl.DispatchCompute((GLuint)groups, 1u, 1u);
    turing_gl.MemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT | GL_BUFFER_UPDATE_BARRIER_BIT);
    turing_gl.Finish();
    if (turing_gl.GetError() != GL_NO_ERROR) {
        turing_gl_refuse(lane->name, "OpenGL reported an error during the dispatch");
        result = 1;
    } else {
        for (index = 0; index < buffer_count; ++index) {
            if (!written[index]) continue;
            turing_gl.BindBuffer(GL_SHADER_STORAGE_BUFFER, names[index]);
            turing_gl.GetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0,
                                       (GLsizeiptr)buffer_bytes[index], buffers[index]);
        }
        if (turing_gl.GetError() != GL_NO_ERROR) {
            turing_gl_refuse(lane->name, "OpenGL reported an error during readback");
            result = 1;
        }
    }
    turing_gl.UseProgram(0u);
    turing_gl.BindBuffer(GL_SHADER_STORAGE_BUFFER, 0u);
    turing_gl.DeleteBuffers(buffer_count + 1, names);
    return result;
}

int turing_gl_lane_dispatch(
    turing_gl_lane *lane, int buffer_count, void *const *buffers,
    const size_t *buffer_bytes, const unsigned char *written,
    const void *feed, size_t feed_bytes, unsigned long long count)
{
    void *host_window = NULL, *host_context = NULL;
#ifdef _WIN32
    HDC host_dc = NULL;
    HGLRC host_rc = NULL;
#endif
    int result = 1;
    if (lane == NULL || lane->state < 0) return 1;
    turing_gl_enter();
    if (turing_gl.state == 0) {
#ifdef _WIN32
        host_dc = wglGetCurrentDC();
        host_rc = wglGetCurrentContext();
#endif
        turing_gl.state = turing_gl_bring_up() > 0 ? 1 : -1;
        if (turing_gl.state < 0) {
#ifdef _WIN32
            wglMakeCurrent(host_dc, host_rc);
#endif
            turing_gl_leave();
            return 1;
        }
    } else if (turing_gl.state < 0) {
        turing_gl_leave();
        return 1;
    } else {
#ifdef _WIN32
        host_dc = wglGetCurrentDC();
        host_rc = wglGetCurrentContext();
#else
        host_window = turing_gl.current_window();
        host_context = turing_gl.current_context();
#endif
    }
    if (turing_gl.make_current(turing_gl.window, turing_gl.context) != 0) {
        turing_gl_refuse("cannot make the lane context current", turing_gl.sdl_error());
    } else if (lane->state == 0 && (lane->state = turing_gl_link(lane)) < 0) {
        /* refused for good: the reason is in turing_gl_error */
    } else {
        result = turing_gl_run(lane, buffer_count, buffers, buffer_bytes,
                               written, feed, feed_bytes, count);
        if (result == 0) ++turing_gl_completed;
    }
#ifdef _WIN32
    wglMakeCurrent(host_dc, host_rc);
#else
    turing_gl.make_current(host_window, host_context);
#endif
    turing_gl_leave();
    return result;
}

const char *turing_gl_lane_renderer(void) { return turing_gl.renderer; }
unsigned long long turing_gl_lane_dispatches(void) { return turing_gl_completed; }
const char *turing_gl_lane_last_error(void) { return turing_gl_error; }
