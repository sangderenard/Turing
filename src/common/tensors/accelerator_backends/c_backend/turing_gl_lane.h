// GL compute lowering of an outlined deployment lane, for CONVENTIONAL
// destinations (a compiled C/LLVM library that owns its own context).
//
// The compiler proves a loop's iterations independent (deployment_outlining),
// judges the lane GPU-eligible (deployment_compute_selection) and emits it as
// one GLSL compute shader, one invocation per iteration
// (ssa_glsl_compute_backend). The generated deploy site calls
// ``turing_gl_lane_dispatch`` first; a nonzero return means "not dispatched"
// and the site continues to the worker pool and then the serial loop, which
// compute the identical result. A Nodus destination never links this file:
// Nodus dispatches the same lane record itself.
//
// The context is owned here: SDL2 is loaded at run time from
// TURING_SDL2_LIBRARY (fixed at compile time from the same discovery the
// Python GL backend uses), a hidden 1x1 window carries an OpenGL 4.3 core
// context, and whatever context the host had current on the calling thread
// is current again when the call returns. Dispatches are serialized by one
// lock, because a GL context is current on one thread at a time.
#ifndef TURING_GL_LANE_H
#define TURING_GL_LANE_H
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct turing_gl_lane {
    const char *name;          // the outlined lane, for receipts and errors
    const char *source;        // GLSL 4.30 compute source, emitted by Turing
    unsigned local_size;       // local_size_x the source declares
    unsigned program;          // linked program, 0 until first dispatch
    int state;                 // 0 untried, 1 linked, -1 refused for good
} turing_gl_lane;

// Upload ``buffer_count`` float64 buffers (bindings 0..n-1 in order), bind
// the scalar feed block at binding n, dispatch ``count`` invocations, wait
// for completion and copy back every buffer whose ``written`` flag is set.
// Returns 0 when the results are in the host buffers; nonzero otherwise,
// with nothing written to the host buffers.
int turing_gl_lane_dispatch(
    turing_gl_lane *lane, int buffer_count, void *const *buffers,
    const size_t *buffer_bytes, const unsigned char *written,
    const void *feed, size_t feed_bytes, unsigned long long count);

// Receipts, exported from the artifact so its host can read which device
// ran the lanes: the renderer, how many dispatches completed, and the
// reason the last refused call returned nonzero ("" when none).
#ifdef _WIN32
#define TURING_GL_LANE_EXPORT __declspec(dllexport)
#else
#define TURING_GL_LANE_EXPORT __attribute__((visibility("default")))
#endif
TURING_GL_LANE_EXPORT const char *turing_gl_lane_renderer(void);
TURING_GL_LANE_EXPORT unsigned long long turing_gl_lane_dispatches(void);
TURING_GL_LANE_EXPORT const char *turing_gl_lane_last_error(void);

#ifdef __cplusplus
}
#endif
#endif
