#include "studio_property_view.h"
#include "studio_blueprint_machine.h"
#include "studio_map_machine.h"
#include "studio_property_scene.h"
#include "studio_route_trace.h"
#include "studio_view_rack.h"
#include "tensor_state_library_tool.h"
#include "thread_manager.h"
#include "machines/slime_core.h"

#include <functional>
#include <SDL3/SDL_opengl.h>
#include <SDL3/SDL_opengl_glext.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <numbers>
#include <numeric>
#include <mutex>
#include <set>
#include <span>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <thread>
#include <utility>
#include <variant>

namespace studio {
namespace {
#define STUDIO_GL_FUNCTIONS(X) \
    X(PFNGLCREATESHADERPROC, CreateShader) X(PFNGLSHADERSOURCEPROC, ShaderSource) \
    X(PFNGLCOMPILESHADERPROC, CompileShader) X(PFNGLGETSHADERIVPROC, GetShaderiv) \
    X(PFNGLGETSHADERINFOLOGPROC, GetShaderInfoLog) X(PFNGLDELETESHADERPROC, DeleteShader) \
    X(PFNGLCREATEPROGRAMPROC, CreateProgram) X(PFNGLDELETEPROGRAMPROC, DeleteProgram) \
    X(PFNGLATTACHSHADERPROC, AttachShader) \
    X(PFNGLLINKPROGRAMPROC, LinkProgram) X(PFNGLGETPROGRAMIVPROC, GetProgramiv) \
    X(PFNGLGETPROGRAMINFOLOGPROC, GetProgramInfoLog) X(PFNGLUSEPROGRAMPROC, UseProgram) \
    X(PFNGLGETUNIFORMLOCATIONPROC, GetUniformLocation) X(PFNGLUNIFORM1IPROC, Uniform1i) \
    X(PFNGLUNIFORM1FPROC, Uniform1f) X(PFNGLUNIFORM2FPROC, Uniform2f) X(PFNGLUNIFORM3FPROC, Uniform3f) \
    X(PFNGLUNIFORM4FPROC, Uniform4f) \
    X(PFNGLUNIFORMMATRIX3FVPROC, UniformMatrix3fv) X(PFNGLUNIFORMMATRIX4FVPROC, UniformMatrix4fv) \
    X(PFNGLGENVERTEXARRAYSPROC, GenVertexArrays) X(PFNGLBINDVERTEXARRAYPROC, BindVertexArray) \
    X(PFNGLDELETEVERTEXARRAYSPROC, DeleteVertexArrays) \
    X(PFNGLGENBUFFERSPROC, GenBuffers) X(PFNGLBINDBUFFERPROC, BindBuffer) \
    X(PFNGLBUFFERDATAPROC, BufferData) X(PFNGLBUFFERSUBDATAPROC, BufferSubData) \
    X(PFNGLGETBUFFERSUBDATAPROC, GetBufferSubData) X(PFNGLDELETEBUFFERSPROC, DeleteBuffers) \
    X(PFNGLBINDBUFFERBASEPROC, BindBufferBase) X(PFNGLDISPATCHCOMPUTEPROC, DispatchCompute) \
    X(PFNGLMEMORYBARRIERPROC, MemoryBarrier) X(PFNGLUNIFORM2IPROC, Uniform2i) \
    X(PFNGLENABLEVERTEXATTRIBARRAYPROC, EnableVertexAttribArray) \
    X(PFNGLVERTEXATTRIBPOINTERPROC, VertexAttribPointer) X(PFNGLVERTEXATTRIBIPOINTERPROC, VertexAttribIPointer) \
    X(PFNGLVERTEXATTRIBI4IPROC, VertexAttribI4i) X(PFNGLVERTEXATTRIBDIVISORPROC, VertexAttribDivisor) \
    X(PFNGLACTIVETEXTUREPROC, ActiveTexture) X(PFNGLTEXIMAGE3DPROC, TexImage3D) X(PFNGLTEXBUFFERPROC, TexBuffer) \
    X(PFNGLGENFRAMEBUFFERSPROC, GenFramebuffers) X(PFNGLBINDFRAMEBUFFERPROC, BindFramebuffer) \
    X(PFNGLDELETEFRAMEBUFFERSPROC, DeleteFramebuffers) \
    X(PFNGLGENRENDERBUFFERSPROC, GenRenderbuffers) X(PFNGLBINDRENDERBUFFERPROC, BindRenderbuffer) \
    X(PFNGLDELETERENDERBUFFERSPROC, DeleteRenderbuffers) X(PFNGLFRAMEBUFFERRENDERBUFFERPROC, FramebufferRenderbuffer) \
    X(PFNGLRENDERBUFFERSTORAGEMULTISAMPLEPROC, RenderbufferStorageMultisample) \
    X(PFNGLBLITFRAMEBUFFERPROC, BlitFramebuffer) X(PFNGLGETINTERNALFORMATIVPROC, GetInternalformativ) \
    X(PFNGLFENCESYNCPROC, FenceSync) X(PFNGLWAITSYNCPROC, WaitSync) X(PFNGLDELETESYNCPROC, DeleteSync) \
    X(PFNGLCLIENTWAITSYNCPROC, ClientWaitSync) \
    X(PFNGLFRAMEBUFFERTEXTURE2DPROC, FramebufferTexture2D) \
    X(PFNGLFRAMEBUFFERTEXTURELAYERPROC, FramebufferTextureLayer) \
    X(PFNGLCHECKFRAMEBUFFERSTATUSPROC, CheckFramebufferStatus) \
    X(PFNGLMULTIDRAWARRAYSINDIRECTPROC, MultiDrawArraysIndirect)

struct Gl {
#define GL_DECLARE(type, name) type name{};
    STUDIO_GL_FUNCTIONS(GL_DECLARE)
#undef GL_DECLARE
    Gl() {
#define STUDIO_GL_LOAD(type, name) name = reinterpret_cast<type>(SDL_GL_GetProcAddress("gl" #name)); \
    if (!name) throw std::runtime_error("OpenGL entry gl" #name " is unavailable");
        STUDIO_GL_FUNCTIONS(STUDIO_GL_LOAD)
#undef STUDIO_GL_LOAD
    }
};
#undef STUDIO_GL_FUNCTIONS

class Window {
public:
    explicit Window(bool smoke) {
        if (!SDL_InitSubSystem(SDL_INIT_VIDEO | SDL_INIT_GAMEPAD)) throw std::runtime_error(SDL_GetError());
        const SDL_GLAttr attributes[] = {SDL_GL_CONTEXT_MAJOR_VERSION, SDL_GL_CONTEXT_MINOR_VERSION,
                                         SDL_GL_CONTEXT_PROFILE_MASK, SDL_GL_DEPTH_SIZE, SDL_GL_DOUBLEBUFFER};
        const int values[] = {4, 3, SDL_GL_CONTEXT_PROFILE_CORE, 24, 1};
        for (int i = 0; i < 5; ++i) {
            SDL_GL_GetAttribute(attributes[i], &previous_settings[i]);
            SDL_GL_SetAttribute(attributes[i], values[i]);
        }
        window = SDL_CreateWindow("Marble Studio property | Click to walk", smoke ? 960 : 1280, smoke ? 600 : 800,
                                  SDL_WINDOW_OPENGL | SDL_WINDOW_RESIZABLE | SDL_WINDOW_HIGH_PIXEL_DENSITY |
                                  (smoke ? SDL_WINDOW_HIDDEN : 0));
        if (window) context = SDL_GL_CreateContext(window);
        for (int i = 0; i < 5; ++i) SDL_GL_SetAttribute(attributes[i], previous_settings[i]);
        if (!context) {
            const std::string why = SDL_GetError();
            close();
            throw std::runtime_error(why);
        }
        SDL_GL_SetSwapInterval(smoke ? 0 : 1);
    }
    ~Window() { close(); }
    SDL_Window* window{};
    void restore_context() const {
        if (!SDL_GL_MakeCurrent(window,context)) throw std::runtime_error(SDL_GetError());
    }
    SDL_GLContext share_context() const {
        const SDL_GLAttr settings[]{SDL_GL_CONTEXT_MAJOR_VERSION,SDL_GL_CONTEXT_MINOR_VERSION,
                                    SDL_GL_CONTEXT_PROFILE_MASK,SDL_GL_SHARE_WITH_CURRENT_CONTEXT};
        const int requested[]{4,3,SDL_GL_CONTEXT_PROFILE_CORE,1};
        int previous[4]{};
        for (int i=0; i<4; ++i) {
            SDL_GL_GetAttribute(settings[i],&previous[i]);
            SDL_GL_SetAttribute(settings[i],requested[i]);
        }
        const auto shared = SDL_GL_CreateContext(window);
        const std::string error = shared ? "" : SDL_GetError();
        for (int i=0; i<4; ++i) SDL_GL_SetAttribute(settings[i],previous[i]);
        if (!shared) throw std::runtime_error(error);
        if (!SDL_GL_MakeCurrent(window,context)) {
            SDL_GL_DestroyContext(shared);
            throw std::runtime_error(SDL_GetError());
        }
        return shared;
    }

private:
    void close() {
        if (context) SDL_GL_DestroyContext(context);
        if (window) SDL_DestroyWindow(window);
        if (previous_window && previous_context) SDL_GL_MakeCurrent(previous_window, previous_context);
        SDL_QuitSubSystem(SDL_INIT_VIDEO | SDL_INIT_GAMEPAD);
    }
    SDL_Window* previous_window = SDL_GL_GetCurrentWindow();
    SDL_GLContext previous_context = SDL_GL_GetCurrentContext();
    SDL_GLContext context{};
    int previous_settings[5]{};
};

std::string read_text(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("Missing Studio shader " + path.string());
    return {std::istreambuf_iterator<char>(in), {}};
}

std::vector<float> read_floats(const std::filesystem::path& path, std::size_t size, std::size_t padding = 0) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in || in.tellg() != std::streamoff(size*sizeof(float)))
        throw std::runtime_error("Wrong Studio buffer size in " + path.string());
    in.seekg(0);
    std::vector<float> result(size+padding);
    if (!in.read(reinterpret_cast<char*>(result.data()), size*sizeof(float)))
        throw std::runtime_error("Incomplete Studio buffer " + path.string());
    return result;
}

struct Program {
    const Gl& gl;
    GLuint id;
    Program(const Gl& gl, const std::string& vertex, const std::string& fragment)
        : Program(gl,{{GL_VERTEX_SHADER,vertex.c_str()},{GL_FRAGMENT_SHADER,fragment.c_str()}}) {}
    Program(const Gl& gl, const std::string& compute)
        : Program(gl,{{GL_COMPUTE_SHADER,compute.c_str()}}) {}
    Program(const Gl& gl, std::initializer_list<std::pair<GLenum,const char*>> sources)
        : gl(gl), id(gl.CreateProgram()) {
        for (const auto& [type, source] : sources) {
            const auto shader = gl.CreateShader(type);
            gl.ShaderSource(shader, 1, &source, nullptr);
            gl.CompileShader(shader);
            GLint compiled = 0;
            gl.GetShaderiv(shader, GL_COMPILE_STATUS, &compiled);
            if (!compiled) {
                char log[4096]{};
                gl.GetShaderInfoLog(shader, sizeof(log), nullptr, log);
                throw std::runtime_error(std::string("Studio shader compile: ") + log);
            }
            gl.AttachShader(id, shader);
            gl.DeleteShader(shader);
        }
        gl.LinkProgram(id);
        GLint linked = 0;
        gl.GetProgramiv(id, GL_LINK_STATUS, &linked);
        if (!linked) {
            char log[4096]{};
            gl.GetProgramInfoLog(id, sizeof(log), nullptr, log);
            throw std::runtime_error(std::string("Studio shader link: ") + log);
        }
    }
    GLint location(const std::string& name) const { return gl.GetUniformLocation(id, name.c_str()); }
    void integer(const char* name, int value) const { gl.Uniform1i(location(name), value); }
    void scalar(const char* name, float value) const { gl.Uniform1f(location(name), value); }
    void matrix(const char* name, const Mat& value) const {
        gl.UniformMatrix4fv(location(name), 1, GL_FALSE, value.data());
    }
};

Mat eye_view(const Vec& eye, const Vec& forward, const Vec& up = {0,1,0}) {
    const Vec z = forward * -1, x = unit(cross(up, z)), y = cross(z, x);
    Mat view = identity;
    for (int row = 0; row < 3; ++row) {
        const Vec& axis = row == 0 ? x : row == 1 ? y : z;
        for (int col = 0; col < 3; ++col) view[4*col+row] = float(axis[col]);
        view[12+row] = float(-dot(axis, eye));
    }
    return view;
}

Mat camera_projection(double aspect, double fov, double near_plane = .055, double far_plane = 175) {
    const double scale = 1/std::tan(fov*std::numbers::pi/360);
    return {float(scale/aspect), 0, 0, 0, 0, float(scale), 0, 0,
            0, 0, float((far_plane+near_plane)/(near_plane-far_plane)), -1,
            0, 0, float(2*far_plane*near_plane/(near_plane-far_plane)), 0};
}

Mat wall_projection(const WallProjection& wall) {
    const double throw_distance = wall.target[2]-wall.lens[2];
    const double fov = 2*std::atan(wall.half[1]/throw_distance)*180/std::numbers::pi;
    auto projection = camera_projection(wall.half[0]/wall.half[1], fov, .15, throw_distance + 1.);
    // Keep the film plane parallel to the wall. Lens shift keeps the image rectangular.
    projection[8] = float((wall.lens[0]-wall.target[0])/wall.half[0]);
    projection[9] = float((wall.target[1]-wall.lens[1])/wall.half[1]);
    return multiply(projection, eye_view(wall.lens, {0,0,1}));
}

// An orthographic light view over the whole walkable property, looking along `travel` (the light's direction of
// travel): the sun's shadow map, and the sky's top-down map.
Mat orthographic_light(const Scene& scene, const Vec& travel) {
    const Vec z = travel * -1;
    const Vec x = unit(cross(std::abs(z[1]) > .98 ? Vec{0, 0, 1} : Vec{0, 1, 0}, z)), y = cross(z, x);
    Mat result = identity;
    for (int row = 0; row < 3; ++row) {
        const Vec& axis = row == 0 ? x : row == 1 ? y : z;
        double lo = -.08, hi = .08;
        for (int i = 0; i < 3; ++i) {
            lo += axis[i]*(axis[i] < 0 ? scene.walking().maximum[i] : scene.walking().minimum[i]);
            hi += axis[i]*(axis[i] < 0 ? scene.walking().minimum[i] : scene.walking().maximum[i]);
        }
        const double sign = row == 2 ? -1 : 1;
        for (int i = 0; i < 3; ++i) result[4*i+row] = float(sign*2*axis[i]/(hi-lo));
        result[12+row] = float(-sign*(hi+lo)/(hi-lo));
    }
    return result;
}

Mat sunlight_projection(const Scene& scene) { return orthographic_light(scene, scene.sun_direction); }

// GL_DRAW_INDIRECT_BUFFER record layout, followed by per-instance material and pose indices.
struct Draw { GLuint count, instances, first, instance; };
struct Instance { Mat transform; GLint material, pose, phong_segment, light_surface; };
static_assert(sizeof(Draw) == 4*sizeof(GLuint));

struct ConsoleSurface {
    std::unique_ptr<SDL_Surface, decltype(&SDL_DestroySurface)> image{nullptr, SDL_DestroySurface};
    std::unique_ptr<SDL_Renderer, decltype(&SDL_DestroyRenderer)> canvas{nullptr, SDL_DestroyRenderer};
    void create(const Gl& gl, int unit, int width, int height);
    void upload(const Gl& gl, int unit);
};

struct GpuProfile {
    PFNGLGENQUERIESPROC generate{};
    PFNGLDELETEQUERIESPROC release{};
    PFNGLQUERYCOUNTERPROC timestamp{};
    PFNGLGETQUERYOBJECTUIVPROC ready{};
    PFNGLGETQUERYOBJECTUI64VPROC read{};
    GLuint marks[3]{};
    bool pending{}, measuring{};
    GpuProfile() {
        generate = reinterpret_cast<PFNGLGENQUERIESPROC>(SDL_GL_GetProcAddress("glGenQueries"));
        release = reinterpret_cast<PFNGLDELETEQUERIESPROC>(SDL_GL_GetProcAddress("glDeleteQueries"));
        timestamp = reinterpret_cast<PFNGLQUERYCOUNTERPROC>(SDL_GL_GetProcAddress("glQueryCounter"));
        ready = reinterpret_cast<PFNGLGETQUERYOBJECTUIVPROC>(SDL_GL_GetProcAddress("glGetQueryObjectuiv"));
        read = reinterpret_cast<PFNGLGETQUERYOBJECTUI64VPROC>(SDL_GL_GetProcAddress("glGetQueryObjectui64v"));
        if (generate && release && timestamp && ready && read) generate(3,marks);
    }
    ~GpuProfile() { if (marks[0]) release(3,marks); }
    std::array<double,2> begin() {
        std::array<double,2> sample{-1.,-1.};
        if (!marks[0]) return sample;
        if (pending) {
            GLuint available{};
            ready(marks[2],GL_QUERY_RESULT_AVAILABLE,&available);
            if (!available) return sample;
            GLuint64 nanos[3]{};
            for (int i = 0; i < 3; ++i) read(marks[i],GL_QUERY_RESULT,&nanos[i]);
            sample = {double(nanos[2]-nanos[0])*1e-6,double(nanos[1]-nanos[0])*1e-6};
            pending = false;
        }
        timestamp(marks[0],GL_TIMESTAMP);
        measuring = true;
        return sample;
    }
    void shadow_end() { if (measuring) timestamp(marks[1],GL_TIMESTAMP); }
    void end() {
        if (!measuring) return;
        timestamp(marks[2],GL_TIMESTAMP);
        pending = true;
        measuring = false;
    }
};

class CameraLensPass {
public:
    struct SensorTile {
        int full_width, full_height, input_x, input_y, output_x, output_y, output_width, output_height;
    };

    CameraLensPass(const Gl& gl, const std::filesystem::path& folder)
        : gl_(gl), program_(gl,read_text(folder/"studio-camera-dof.vert.glsl"),
                                 read_text(folder/"studio-camera-dof.frag.glsl")) {
        gl_.GenFramebuffers(1,&target_);
        glGenTextures(GLsizei(textures_.size()),textures_.data());
    }

    ~CameraLensPass() {
        glDeleteTextures(GLsizei(textures_.size()),textures_.data());
        gl_.DeleteFramebuffers(1,&target_);
    }

    GLuint target(int width, int height) {
        if (width_ == width && height_ == height) return target_;
        gl_.BindFramebuffer(GL_FRAMEBUFFER,target_);
        for (int i = 0; i < 2; ++i) {
            gl_.ActiveTexture(GL_TEXTURE21+i);
            glBindTexture(GL_TEXTURE_2D,textures_[i]);
            glTexImage2D(GL_TEXTURE_2D,0,i ? GL_DEPTH_COMPONENT24 : GL_RGBA32F,width,height,0,
                         i ? GL_DEPTH_COMPONENT : GL_RGBA,i ? GL_UNSIGNED_INT : GL_FLOAT,nullptr);
            glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MIN_FILTER,GL_NEAREST);
            glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MAG_FILTER,GL_NEAREST);
            glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_WRAP_S,GL_CLAMP_TO_EDGE);
            glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_WRAP_T,GL_CLAMP_TO_EDGE);
            gl_.FramebufferTexture2D(GL_FRAMEBUFFER,i ? GL_DEPTH_ATTACHMENT : GL_COLOR_ATTACHMENT0,
                                     GL_TEXTURE_2D,textures_[i],0);
        }
        if (gl_.CheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE)
            throw std::runtime_error("Studio Camera lens pass needs a complete linear color and depth target");
        width_ = width;
        height_ = height;
        return target_;
    }

    void upload(const std::vector<float>& color, const std::vector<float>& depth, int width, int height) {
        const auto framebuffer = target(width,height);
        gl_.ActiveTexture(GL_TEXTURE21);
        glBindTexture(GL_TEXTURE_2D,textures_[0]);
        glTexSubImage2D(GL_TEXTURE_2D,0,0,0,width,height,GL_RGB,GL_FLOAT,color.data());
        if (depth.empty()) {
            gl_.BindFramebuffer(GL_FRAMEBUFFER,framebuffer);
            glDepthMask(GL_TRUE);
            glClear(GL_DEPTH_BUFFER_BIT);
        } else {
            gl_.ActiveTexture(GL_TEXTURE22);
            glBindTexture(GL_TEXTURE_2D,textures_[1]);
            glTexSubImage2D(GL_TEXTURE_2D,0,0,0,width,height,GL_DEPTH_COMPONENT,GL_FLOAT,depth.data());
        }
    }

    bool can_resolve_linear() const { return program_.location("uLinearFilm") >= 0; }

    void expose(GLuint output, const ViewRack::Optics& optics, double fov, double ev, bool blur,
                std::optional<SensorTile> region = std::nullopt) {
        const auto tile = region.value_or(SensorTile{width_,height_,0,0,0,0,width_,height_});
        gl_.BindFramebuffer(GL_FRAMEBUFFER,output);
        glViewport(0,0,tile.output_width,tile.output_height);
        glDisable(GL_DEPTH_TEST);
        glDisable(GL_BLEND);
        glDepthMask(GL_FALSE);
        gl_.UseProgram(program_.id);
        gl_.ActiveTexture(GL_TEXTURE21);
        glBindTexture(GL_TEXTURE_2D,textures_[0]);
        gl_.ActiveTexture(GL_TEXTURE22);
        glBindTexture(GL_TEXTURE_2D,textures_[1]);
        program_.integer("uColor",21);
        program_.integer("uDepth",22);
        program_.integer("uSceneLinear",1);
        program_.integer("uLinearFilm",region.has_value());
        gl_.Uniform2f(program_.location("uSize"),float(tile.full_width),float(tile.full_height));
        gl_.Uniform2f(program_.location("uOutputOrigin"),float(tile.output_x),float(tile.output_y));
        gl_.Uniform4f(program_.location("uInputTile"),float(tile.input_x),float(tile.input_y),
                      float(width_),float(height_));
        gl_.Uniform2f(program_.location("uClip"),.055f,175.f);
        const auto tangent = std::tan(fov*std::numbers::pi/360.);
        const auto pupil_pixels = optics.pupil_radius*tile.full_height/(2.*tangent);
        gl_.Uniform4f(program_.location("uOptics"),1.f,float(optics.focus_m),
                      blur ? float(pupil_pixels) : 0.f,64.f);
        gl_.Uniform4f(program_.location("uPlane"),0.f,0.f,
                      float(tangent*tile.full_width/tile.full_height),float(tangent));
        gl_.Uniform2f(program_.location("uShift"),0.f,0.f);
        program_.scalar("uGain",float(optics.film_irradiance));
        program_.scalar("uExposure",float(std::exp2(ev)));
        glDrawArrays(GL_TRIANGLES,0,3);
        glDepthMask(GL_TRUE);
    }

private:
    const Gl& gl_;
    Program program_;
    GLuint target_{};
    std::array<GLuint,2> textures_{};
    int width_{}, height_{};
};

class PhongMultisampling {
public:
    explicit PhongMultisampling(const Gl& gl) : gl_(gl) {}
    ~PhongMultisampling() {
        gl_.DeleteFramebuffers(1,&framebuffer_);
        gl_.DeleteRenderbuffers(GLsizei(renderbuffers_.size()),renderbuffers_.data());
    }

    GLuint target(GLuint output, int width, int height, int requested, GLenum color) {
        if (width_ != width || height_ != height || requested_ != requested || color_ != color) {
            if (requested_ != requested || color_ != color)
                samples_ = requested ? supported_samples(requested,color) : 0;
            width_ = width;
            height_ = height;
            requested_ = requested;
            color_ = color;
            if (samples_) {
                if (!framebuffer_) {
                    gl_.GenFramebuffers(1,&framebuffer_);
                    gl_.GenRenderbuffers(GLsizei(renderbuffers_.size()),renderbuffers_.data());
                }
                gl_.BindFramebuffer(GL_FRAMEBUFFER,framebuffer_);
                for (int i = 0; i < 2; ++i) {
                    gl_.BindRenderbuffer(GL_RENDERBUFFER,renderbuffers_[i]);
                    gl_.RenderbufferStorageMultisample(GL_RENDERBUFFER,samples_,
                        i ? GL_DEPTH_COMPONENT24 : color_,width,height);
                    gl_.FramebufferRenderbuffer(GL_FRAMEBUFFER,i ? GL_DEPTH_ATTACHMENT : GL_COLOR_ATTACHMENT0,
                                                 GL_RENDERBUFFER,renderbuffers_[i]);
                }
                if (gl_.CheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE)
                    throw std::runtime_error("Cannot create Phong's multisample target");
            }
        }
        return samples_ ? framebuffer_ : output;
    }

    void resolve(GLuint output, int width, int height, bool depth) const {
        if (!samples_) return;
        gl_.BindFramebuffer(GL_READ_FRAMEBUFFER,framebuffer_);
        gl_.BindFramebuffer(GL_DRAW_FRAMEBUFFER,output);
        gl_.BlitFramebuffer(0,0,width,height,0,0,width,height,
                            GL_COLOR_BUFFER_BIT | (depth ? GL_DEPTH_BUFFER_BIT : 0),GL_NEAREST);
        gl_.BindFramebuffer(GL_FRAMEBUFFER,output);
    }

    int samples() const { return samples_; }

private:
    int supported_samples(int requested, GLenum color) const {
        const auto counts = [&](GLenum format) {
            GLint size{};
            gl_.GetInternalformativ(GL_RENDERBUFFER,format,GL_NUM_SAMPLE_COUNTS,1,&size);
            std::vector<GLint> values(std::max(0,size));
            if (size) gl_.GetInternalformativ(GL_RENDERBUFFER,format,GL_SAMPLES,size,values.data());
            return values;
        };
        const auto colors = counts(color), depths = counts(GL_DEPTH_COMPONENT24);
        int best{};
        for (const int count : colors)
            if (count > 1 && count <= requested && std::find(depths.begin(),depths.end(),count) != depths.end())
                best = std::max(best,count);
        return best;
    }

    const Gl& gl_;
    GLuint framebuffer_{};
    std::array<GLuint,2> renderbuffers_{};
    int width_{}, height_{}, requested_{}, samples_{};
    GLenum color_{};
};

enum class CapturePath { configured, sdl, tensor };

// The Player Camera has taken a capture's orders and answers them in the house tick; ask again after it.
struct CapturePending {};

struct CaptureTimings {
    double shadows{}, tiles{}, resolve{}, total{};
};

struct CaptureReference {
    std::vector<float> linear;
    std::vector<std::uint8_t> display;
};

struct StillSettings {
    Vec eye{}, direction{};
    double fov{};
    ViewRack::Optics optics{};
    PhongPanelSettings panel{};
    LightBudget budget{};
    LightSurface light{};
    PhongRenderer route{};
    bool optical{}, high_detail{}, projector{}, has_light{};
};

std::filesystem::path still_file(const StudioHdrCapture& shot, const char* extension) {
    auto result = shot.still_input;
    result.replace_extension(extension);
    return result;
}

// Both ends execute this binary. Publish complete messages by renaming the file.
template<class Write>
void write_still_file(const std::filesystem::path& path, Write write) {
    auto writing = path;
    writing += ".writing";
    std::ofstream stream(writing,std::ios::binary | std::ios::trunc);
    write(stream);
    stream.close();
    if (!stream) throw std::runtime_error("Cannot write still capture message");
    std::filesystem::rename(writing,path);
}

template<class T, std::size_t N>
void write_still(std::ostream& stream, std::span<const T,N> values) {
    stream.write(reinterpret_cast<const char*>(values.data()),std::streamsize(values.size_bytes()));
}

template<class T, std::size_t N>
void read_still(std::istream& stream, std::span<T,N> values) {
    if (!stream.read(reinterpret_cast<char*>(values.data()),std::streamsize(values.size_bytes())))
        throw std::runtime_error("Incomplete still capture message");
}

struct StillInput {
    StillSettings settings;
    std::vector<Mat> poses;
    std::vector<std::uint8_t> groups;
    std::vector<Scene::MeshUpdate> meshes;
    std::vector<LightMixValue> light_mix;

    void save(const std::filesystem::path& path) const {
        write_still_file(path,[&](auto& stream) {
            write_still(stream,std::span(&settings,1));
            write_still(stream,std::span(poses));
            write_still(stream,std::span(groups));
            const std::size_t count = meshes.size();
            write_still(stream,std::span(&count,1));
            for (const auto& mesh : meshes) {
                const std::array<std::size_t,2> range{mesh.first,mesh.vertices.size()};
                write_still(stream,std::span(range));
                write_still(stream,std::span(mesh.vertices));
            }
            const auto light_count = light_mix.size();
            write_still(stream,std::span(&light_count,1));
            write_still(stream,std::span(light_mix));
        });
    }

    void load(const std::filesystem::path& path, const Scene& scene, const ViewRack& rack) {
        std::ifstream stream(path,std::ios::binary);
        read_still(stream,std::span(&settings,1));
        poses.resize(scene.walking().poses.size());
        read_still(stream,std::span(poses));
        groups.resize(rack.geometry_groups().size());
        read_still(stream,std::span(groups));
        std::size_t count{};
        read_still(stream,std::span(&count,1));
        if (count > scene.placements.size()) throw std::runtime_error("Too many still capture meshes");
        for (std::size_t i=0; i<count; ++i) {
            std::array<std::size_t,2> range{};
            read_still(stream,std::span(range));
            if (range[0] >= scene.vertices || range[1]%18 || range[1]/6 > scene.vertices-range[0])
                throw std::runtime_error("Still capture mesh exceeds its geometry buffer");
            auto& mesh = meshes.emplace_back();
            mesh.first = static_cast<unsigned>(range[0]);
            mesh.revision = "still";
            mesh.vertices.resize(range[1]);
            read_still(stream,std::span(mesh.vertices));
        }
        if (stream.peek() == EOF) return;
        std::size_t light_count{};
        read_still(stream,std::span(&light_count,1));
        if (light_count > scene.lights.size()) throw std::runtime_error("Invalid still light controls");
        light_mix.resize(light_count);
        read_still(stream,std::span(light_mix));
    }
};

struct StillNormalization {
    HdrOutput result;
    std::uint64_t linear_revision{}, hdr_revision{};
};

StillNormalization normalize_still(const StudioHdrCapture& shot, std::span<const float> linear,
                                    float peak, double exposure) {
    const auto [width,height,left,top] = HdrMonitorFrame::fit(shot.width,shot.height);
    std::vector<float> preview(std::size_t(HdrMonitorFrame::width)*HdrMonitorFrame::height*3);
    for (int y=0; y<height; ++y) for (int x=0; x<width; ++x) {
        const int sx = (2*x+1)*shot.width/(2*width), sy = (2*y+1)*shot.height/(2*height);
        const auto source = (std::size_t(sy)*shot.width+sx)*3;
        const auto target = (std::size_t(top+y)*HdrMonitorFrame::width+left+x)*3;
        std::copy_n(linear.data()+source,3,preview.data()+target);
    }
    const auto target = still_file(shot,".preview");
    write_still_file(target,[&](auto& stream) {
        const std::array<double,2> meters{peak,exposure};
        write_still(stream,std::span(meters));
        write_still(stream,std::span<const float>(preview));
    });
    const auto reply = still_file(shot,".scale");
    const auto deadline = std::chrono::steady_clock::now()+std::chrono::seconds(60);
    while (!std::filesystem::is_regular_file(reply)) {
        if (std::chrono::steady_clock::now() >= deadline) throw std::runtime_error("The HDR board did not return still normalization");
        SDL_Delay(10);
    }
    std::ifstream stream(reply,std::ios::binary);
    StillNormalization response{};
    read_still(stream,std::span(&response,1));
    return response;
}

// The render job puts its own inputs with its library row's Put request, as the library's other rows do, while it
// holds its work order.
void put_phong_input(nodus::gpu::TensorStateLibraryTool& library, uint64_t address, std::span<const std::byte> bytes) {
    const uint64_t control_shape[1]{12}, payload_shape[1]{bytes.size()};
    const std::array<uint64_t,12> request{2,MapMachine::phong_card,1,address};
    const auto control = nodus_tensor_create(NODUS_DTYPE_U64,1,control_shape);
    const auto payload = nodus_tensor_create(NODUS_DTYPE_U8,1,payload_shape);
    uint64_t status = UINT64_MAX;
    RawStackFrame stack{};
    if (control && payload && raw_stack_init_frame(stack,4096)) {
        nodus_tensor_write(control,0,request.data(),sizeof(request));
        nodus_tensor_write(payload,0,bytes.data(),bytes.size());
        raw_stack_push_abstract_tensor(stack,{control});
        raw_stack_push_abstract_tensor(stack,{payload});
        ToolStackContext context{};
        context.stack.raw = &stack;
        library.execute_stack(context);
        nodus::tensors::AbstractTensorHandle receipt{};
        if (context.succeeded && raw_stack_pop_abstract_tensor(stack,receipt)) {
            nodus_tensor_read(receipt.id,0,&status,sizeof(status));
            nodus_tensor_destroy(receipt.id);
        }
        raw_stack_free_mask(stack);
        if (stack.backend) gp_mem_backend_release(stack.backend);
    }
    if (control) nodus_tensor_destroy(control);
    if (payload) nodus_tensor_destroy(payload);
    if (status) throw std::runtime_error("Phong input " + std::to_string(address) + " was refused: " + std::to_string(status));
}

struct PhongInputs {
    static constexpr uint64_t geometry = 1001, instances = 1002, poses = 1003, vert = 1004, frag = 1005;
    MapMachine& map;
    nodus::gpu::TensorStateLibraryTool& library;
    nodus::gpu::TensorStateLibraryTool::OpenGLBank buffers;

    PhongInputs(MapMachine& machine,nodus::gpu::TensorStateLibraryTool& state,std::size_t device,
                const gp_gl_compute_context& context,const gp_mem_backend_opengl_limits& limits)
        :map(machine),library(state),buffers(state,MapMachine::phong_card,device,context,limits) {}

    GLuint store(uint64_t address, std::span<const std::byte> bytes) {
        put_phong_input(library,address,bytes);
        return buffers.view(address).buffer;
    }

    // A screen input the resolve chip stored from its wire: the projector's or the Lab TV's newest frame.
    VideoFrame screen(int index) const {
        VideoFrame frame{};
        const auto loan = library.borrow_cpu(MapMachine::phong_card,MapMachine::phong_screens+std::uint64_t(index),false);
        if (loan && loan.bytes() == sizeof(frame)) std::memcpy(&frame,loan.data(),sizeof(frame));
        return frame;
    }

    std::string shader(uint64_t address,const std::filesystem::path& path) {
        const auto source = read_text(path);
        put_phong_input(library,address,std::as_bytes(std::span(source.data(),source.size())));
        const auto loan = library.borrow_cpu(MapMachine::phong_card,address,false);
        if (!loan) throw std::runtime_error("Cannot borrow the original Studio shader");
        return {static_cast<const char*>(loan.data()),loan.bytes()};
    }
};

// The render job's view input for a feed (-1 the direct view): what the Phong board's resolve chip stored from
// the view signal it carried; none until a view has arrived.
std::optional<PhongViewContext> job_view(nodus::gpu::TensorStateLibraryTool& library, int feed) {
    const auto loan = library.borrow_cpu(MapMachine::phong_card,MapMachine::phong_view+std::uint64_t(feed+1),false);
    if (!loan || loan.bytes() < sizeof(double)) return std::nullopt;
    const auto* slot = static_cast<const double*>(loan.data());
    const auto values = slot[0];
    if (!(values > 0) || (values+1)*sizeof(double) > loan.bytes()) return std::nullopt;
    return decode_phong_view(std::span(slot+1,std::size_t(values)));
}

// What a Phong job's ticket read from the library for the draw: the panel and the walker's poses. Empty on the
// shell's own draws, which read the scene.
struct PhongDrawInputs {
    // The feed lanes' settings (player, studio, map, slime), once the panel has sent them.
    std::optional<std::array<PhongPanelSettings,studio::machines::phong_lanes>> lanes;
    studio::machines::PhongRouting routing{};
    // Light's lighting and the emissive groups' importance, once the board has put them.
    std::optional<LightReading> lighting;
    std::optional<std::vector<std::size_t>> importance;
    // The heavens: the sky, the atmosphere's texture and the clouds, once their boards have sent them.
    std::optional<studio::machines::SkyState> sky;
    std::shared_ptr<studio::machines::SkyTexture> sky_texture;
    std::shared_ptr<studio::machines::CloudTexture> clouds;
    // The Player Camera's status: present once it has sent one.
    struct Camera {
        bool present{}, sampled{}, high_detail{true};
        std::uint64_t request{}, group_revision{};
        std::vector<double> group_mask;
        std::array<double,5> detents{};
        std::optional<std::array<int,5>> stops;   // the camera's optics, from its boot setup
    } camera;
    std::array<int,30> digits{};
    std::vector<Mat> poses;
    // The panel-position signals: where the Phong panel's servos have got to, and each machine's knobs.
    std::optional<std::array<double,7>> phong_knobs;
    enum Knobs { light_knobs, hdr_knobs, pad_knobs, slime_knobs, dt_knobs, knob_sets };
    std::array<std::vector<double>,knob_sets> knobs;
};

using KnobReader = std::function<std::optional<double>(std::string_view)>;

// Where a knob the draw turns stands, 0..1 of its travel, from the signals the job read; none: not on a wire.
std::optional<double> job_knob_position(const PhongDrawInputs& in, std::string_view action) {
    namespace m = studio::machines;
    const auto from = [&](int set, std::size_t index) -> std::optional<double> {
        const auto& values = in.knobs[std::size_t(set)];
        if (index >= values.size() || !std::isfinite(values[index])) return std::nullopt;
        return values[index];
    };
    if (in.phong_knobs) {
        constexpr std::string_view names[]{"coverage","aa","renderer","redraw","ev","softness","lane"};
        if (const auto found = std::ranges::find(names,action); found != std::end(names))
            return (*in.phong_knobs)[std::size_t(found-std::begin(names))];
    }
    if (in.lighting && action == "light_limit")
        return double(in.lighting->state.light_limit)/double(m::light_scene_limit_stops-1);
    if (in.lighting && action == "exposure_limit")
        return double(in.lighting->state.exposure_limit)/double(m::light_exposure_limit_stops-1);
    if (const auto found = std::ranges::find(m::light_knob_names,action); found != m::light_knob_names.end())
        return from(PhongDrawInputs::light_knobs,std::size_t(found-m::light_knob_names.begin()));
    if (action == "manual" || action == "normalization") return from(PhongDrawInputs::hdr_knobs,0);
    if (action == "trim_ev" || action == "hdr_ev") return from(PhongDrawInputs::hdr_knobs,1);
    if (action == "pad_select") return from(PhongDrawInputs::pad_knobs,0);
    if (action == "dt_window") return from(PhongDrawInputs::dt_knobs,0);
    if (action == "dt_max_step") return from(PhongDrawInputs::dt_knobs,1);
    if (const auto found = std::ranges::find(m::slime_dials,action); found != m::slime_dials.end())
        return from(PhongDrawInputs::slime_knobs,std::size_t(found-m::slime_dials.begin()));
    if (in.camera.present) {
        if (action == "detail" || action == "mesh_detail") return in.camera.high_detail ? 1. : 0.;
        if (action == "sampled_visibility") return in.camera.sampled ? 1. : 0.;
        constexpr std::string_view controls[]{"lens","focus","iris","back","finder"};
        if (const auto found = std::ranges::find(controls,action); found != std::end(controls) && in.camera.stops) {
            const auto i = std::size_t(found-std::begin(controls));
            return in.camera.detents[i]/((*in.camera.stops)[i]-1);
        }
    }
    const auto& r = in.routing;
    const auto selector = [&](int sink) -> std::optional<double> {
        if (sink >= int(r.sinks) || r.positions[std::size_t(sink)] < 2) return std::nullopt;
        return double(r.selection[std::size_t(sink)])/(r.positions[std::size_t(sink)]-1);
    };
    if (action == "shell_source") return selector(0);
    if (action == "projector_source") return selector(1);
    if (action == "tv_source") return selector(VideoMatrix::tv_sink);
    if (action == "dt_output_source" && r.dt_positions > 1) return double(r.dt_selection)/(r.dt_positions-1);
    return std::nullopt;
}

struct Renderer {
    explicit Renderer(Scene& scene, PhongInputs* inputs = nullptr);
    ~Renderer() {
        if (!inputs && mesh_buffer) gl.DeleteBuffers(1,&mesh_buffer);
        gl.DeleteBuffers(1,&shadow_draws);
        if (live_shadow_texture) glDeleteTextures(1,&live_shadow_texture);
        if (projector_slide) glDeleteTextures(1,&projector_slide);
        glDeleteTextures(GLsizei(hdr_textures.size()),hdr_textures.data());
    }
    void draw(int width, int height, bool changed, double exposure, GLuint output = 0,
              bool filter_view = true, bool camera_blur = true,
              const ViewRack::StillCamera* video_camera = nullptr);
    void draw_recovery(int width, int height, bool changed, double exposure);
    // The heavens' sky behind the scene: the atmosphere board's texture, as the map machine last took it off its
    // port. Without one the frame keeps its clear colour.
    void draw_sky(const PhongView& camera, bool linear);
    CaptureTimings hdr(const StudioHdrCapture& request, CapturePath path = CapturePath::configured,
                       CaptureReference* reference = nullptr);

    const Scene& scene;
    PhongInputs* inputs;
    std::vector<Mat> resident_poses;
    std::size_t pose_bytes_updated{};
    Gl gl;
    PhongMultisampling preview_msaa{gl};
    PhongMultisampling sensor_msaa{gl};
    std::optional<GpuProfile> gpu_profile;
    std::optional<CameraLensPass> lens_pass;
    std::string vertex;
    Program phong, shadow;
    std::unique_ptr<Program> accumulate;
    std::unique_ptr<Program> sky_program;
    GLuint sky_texture{}, sky_shadow{}, cloud_texture{};
    double sky_revision{-1.}, cloud_revision{-1.};
    Mat sky_matrix{};
    bool sky_shadow_ready{};
    Mat sun;
    Vec shadow_sun_direction{};
    std::optional<Mat> wall;
    GLuint vao{}, pose_buffer{}, draws{}, visible_draws{}, glass_draws{}, fbo{}, shadow_texture{}, projector_slide{};
    uint64_t projected_video{}, televised_video{};
    GLuint shadow_draws{};
    std::vector<Draw> caster_draws;
    GLuint mesh_buffer{}, instances_buffer{};
    GLuint lamp_pbr{};
    std::array<float,3> lamp_radiance{};
    struct KeyLamp { size_t source,instance; GLint off,last; std::array<double,3> rgb{}; };
    std::vector<KeyLamp> key_lamps;
    struct Throw { std::string panel; size_t instance; float center; int last{}; };
    std::vector<Throw> transfer_throws;
    std::map<unsigned,std::string> sheet_revisions;
    GLuint live_shadow_texture{};
    const std::vector<Light>* live_shadow_sources{};
    std::array<GLuint,2> hdr_textures{};
    std::array<std::uint64_t,2> hdr_revisions{};
    Uint64 live_shadow_dirty{};
    PhongPanelSettings panel_settings;
    // Set by a Phong job for its draw: the inputs its ticket read from the library.
    const PhongDrawInputs* job_inputs{};
    // The knobs' positions: a job's signals, else (the shell's own draws) none, and the shell's mirrors are used.
    KnobReader job_knobs;
    const KnobReader* knob_reader() {
        if (!job_inputs) return nullptr;
        job_knobs = [in = job_inputs](std::string_view action) { return job_knob_position(*in,action); };
        return &job_knobs;
    }
    // Light's reading: the job's lighting input, else (the shell's own draws) the map machine's mirror.
    std::optional<LightReading> lighting() const {
        if (job_inputs && job_inputs->lighting) return job_inputs->lighting;
        return scene.map_machine ? scene.map_machine->light_reading() : std::nullopt;
    }
    // The heavens: the job's inputs, else (the shell's own draws) the map machine's.
    const studio::machines::SkyState* sky_state() const {
        if (job_inputs && job_inputs->sky) return &*job_inputs->sky;
        return scene.map_machine ? scene.map_machine->sky() : nullptr;
    }
    const studio::machines::SkyTexture* sky_radiance() const {
        if (job_inputs && job_inputs->sky_texture) return job_inputs->sky_texture.get();
        return scene.map_machine ? scene.map_machine->sky_texture() : nullptr;
    }
    const studio::machines::CloudTexture* cloud_layer() const {
        if (job_inputs && job_inputs->clouds) return job_inputs->clouds.get();
        return scene.map_machine ? scene.map_machine->cloud_texture() : nullptr;
    }
    Vec sun_direction() const {
        if (job_inputs && job_inputs->sky) return {job_inputs->sky->light[0],job_inputs->sky->light[1],job_inputs->sky->light[2]};
        return scene.sun_direction;
    }
    std::vector<std::size_t> emissive_order() const {
        if (job_inputs && job_inputs->importance) return *job_inputs->importance;
        return scene.map_machine ? scene.map_machine->phong_emissive_order() : std::vector<std::size_t>{};
    }
    std::span<const Mat> walker_poses() const {
        return job_inputs && !job_inputs->poses.empty() ? std::span<const Mat>(job_inputs->poses)
                                                        : std::span<const Mat>(scene.walking().poses);
    }
    bool wall_shadow_ready{};
    bool sync_sun();
    std::vector<Draw> opaque;
    std::vector<Draw> alternate_opaque;
    std::vector<std::pair<Draw, std::size_t>> opaque_instances;
    std::vector<std::pair<Draw, std::size_t>> alternate_opaque_instances;
    std::vector<Draw> visible;
    std::uint64_t filter_revision{};
    std::uint64_t group_revision{};
    std::size_t glass_triangles{}, submitted_triangles{};
    std::size_t scene_occluded{};
    std::array<double,6> profile_sample{-1.,-1.,-1.,-1.,-1.,-1.};
    int still_shadow_waits_{};   // captures turned back while a still waited for its shadow masks
    bool hold_profile_digits{};
    bool sample_geometry = true;
    // The video feed being drawn (0 the walker's eye, 1 the selected head), or -1 for the direct view: the
    // Player Camera's own plan for it is used once its tick has built one.
    int live_feed = -1;
    // The view this draw uses, as the Phong scene chip holds it: decoded from the board's context token.
    std::optional<PhongViewContext> context_view;
    std::vector<std::pair<Draw, const Placement*>> glass;
    std::vector<std::pair<Draw, const Placement*>> alternate_glass;
    bool high_detail{}, mesh_changed{};
    bool frame_filtered{}, frame_has_camera{};
    struct LightFields { GLint position, color, power, axis, cone, world, falloff; };
    std::vector<LightFields> light_fields;
    ConsoleSurface overlay, roster;
    ConsoleSurface light_profiles;
    std::optional<uint64_t> light_profile_revision;
    std::optional<uint64_t> preview_mix_revision;
    std::vector<double> preview_influence_mask;
    std::vector<Light> preview_lights;
    std::vector<std::size_t> preview_emissive_order;
    std::size_t preview_light_limit{};
    ConsoleSurface blueprint_display;
    std::unique_ptr<SDL_Surface, decltype(&SDL_DestroySurface)> blueprint_slide{nullptr, SDL_DestroySurface};
    int last_blueprint_channel{-1};
    std::size_t last_blueprint_card{};
    struct Person {
        std::string name, room;
        int x{}, y{}, actual_x{}, actual_y{};
        int64_t flags{};
        bool selected{};
        bool operator==(const Person&) const = default;
    };
    std::vector<Person> last_people;
    std::optional<MapDisplaySettings> last_display;
    MapMonitor::View console_view{};
    std::unique_ptr<SDL_Surface,decltype(&SDL_DestroySurface)> console_blueprint{nullptr,SDL_DestroySurface};
    std::unique_ptr<SDL_Surface,decltype(&SDL_DestroySurface)> console_frame{nullptr,SDL_DestroySurface};
    uint64_t console_revision{}, composed_console{};
    int last_seek{};
    void update_console();
    void upload_console_video(GLuint texture);
    void update_light_profiles();
    void update_blueprint();
    const ViewRack::Plan* update_view(int width, int height, double exposure, std::size_t lights,
                                     std::span<const Mat> poses = {}, const ViewRack::StillCamera* still = nullptr);
    void select_mesh_detail(bool high);
    void sync_geometry_groups(bool use_filter = true);
    std::vector<std::uint32_t> shadow_masks(std::span<const Mat> views);
    std::span<const std::uint32_t> caster_mask(std::span<const std::uint32_t> masks, std::size_t view) const;
    void shadow_pass(const Mat& matrix, int layer, std::span<const std::uint32_t> casters,
                     GLuint texture = 0, int size = 2048);
    double point_shadow_far() const;
    void append_point_shadow_views(std::vector<Mat>& views, std::span<const Light> lights) const;
    struct LiveShadows {
        bool sun{}, wall{}, projector{};
        int seek{};
        const std::vector<Light>* lights{};
        std::vector<Mat> views;
        std::vector<std::uint32_t> masks;
    };
    LiveShadows prepare_live_shadows(bool changed,const PhongView& view);
    void update_live_shadows(const LiveShadows& frame, std::size_t first_view);
    void upload_poses(int seek);
    void upload_poses(std::span<const Mat> poses);
    void upload_sheet_meshes(const StillInput* still = nullptr);
    bool upload_light(const StillSettings* still = nullptr);
    std::optional<LightSurface> light_surface;
    std::size_t upload_lights(const Mat& view, bool project_wall, std::span<const Light> fixed,
                              std::span<const Light> mesh, bool captured_mix = false);
    void prepare_phong_display();
    void prepare_displays();
    void draw_frame(int width, int height, const LiveShadows& shadows, GLuint output, const ViewRack::Plan* plan,
                    const PhongView& camera, bool camera_blur, bool use_filter = true);
    GLsizei prepare_glass(const ViewRack::Plan* plan, const Vec& eye, const Vec& forward,
                          std::span<const Mat> poses = {}, bool use_filter = true);
    void draw_materials(const ViewRack::Plan* plan, GLsizei glass_count);
};

constexpr int fixed_shadow_size = 2048, mesh_shadow_size = 128;
constexpr int studio_light_slots = 100;
constexpr int live_shadow_unit = 18;
constexpr int light_profile_unit = 25;
constexpr int lab_tv_unit = 26;
constexpr int sky_unit = 27, sky_shadow_unit = 28, sky_shadow_size = 1024, cloud_unit = 29;
constexpr double point_near = .02;

void shadow_atlas(const Gl& gl, GLuint texture, int unit, int size, int layers) {
    gl.ActiveTexture(GL_TEXTURE0+unit);
    glBindTexture(GL_TEXTURE_2D_ARRAY,texture);
    gl.TexImage3D(GL_TEXTURE_2D_ARRAY,0,GL_DEPTH_COMPONENT24,size,size,layers,0,GL_DEPTH_COMPONENT,GL_UNSIGNED_INT,nullptr);
    glTexParameteri(GL_TEXTURE_2D_ARRAY,GL_TEXTURE_MIN_FILTER,GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D_ARRAY,GL_TEXTURE_MAG_FILTER,GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D_ARRAY,GL_TEXTURE_WRAP_S,GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D_ARRAY,GL_TEXTURE_WRAP_T,GL_CLAMP_TO_EDGE);
}

void bind_texture(const Gl& gl, int unit, GLenum target) {
    GLuint texture{};
    glGenTextures(1, &texture);
    gl.ActiveTexture(GL_TEXTURE0+unit);
    glBindTexture(target, texture);
    if (target == GL_TEXTURE_BUFFER) return;
    glTexParameteri(target, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(target, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(target, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(target, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
}

void load_monitor_texture(const Gl& gl, const std::filesystem::path& file, int unit, bool srgb) {
    using Surface = std::unique_ptr<SDL_Surface, decltype(&SDL_DestroySurface)>;
    const auto path = file.u8string();
    Surface image(SDL_LoadBMP(reinterpret_cast<const char*>(path.c_str())), SDL_DestroySurface);
    Surface rgba(image ? SDL_ConvertSurface(image.get(), SDL_PIXELFORMAT_RGBA32) : nullptr, SDL_DestroySurface);
    if (!rgba) throw std::runtime_error("Cannot load the map console image " + file.string());
    bind_texture(gl, unit, GL_TEXTURE_2D);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glPixelStorei(GL_UNPACK_ROW_LENGTH, rgba->pitch / 4);
    glTexImage2D(GL_TEXTURE_2D, 0, srgb ? GL_SRGB8_ALPHA8 : GL_RGBA8, rgba->w, rgba->h, 0,
                 GL_RGBA, GL_UNSIGNED_BYTE, rgba->pixels);
    glPixelStorei(GL_UNPACK_ROW_LENGTH, 0);
}

void ConsoleSurface::create(const Gl& gl, int unit, int width, int height) {
    image.reset(SDL_CreateSurface(width, height, SDL_PIXELFORMAT_RGBA32));
    if (image) canvas.reset(SDL_CreateSoftwareRenderer(image.get()));
    if (!canvas) throw std::runtime_error("Cannot create map console LCD surface");
    bind_texture(gl, unit, GL_TEXTURE_2D);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_SRGB8_ALPHA8, width, height, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
}

void ConsoleSurface::upload(const Gl& gl, int unit) {
    SDL_RenderPresent(canvas.get());
    gl.ActiveTexture(GL_TEXTURE0+unit);
    glPixelStorei(GL_UNPACK_ROW_LENGTH, image->pitch / 4);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, image->w, image->h, GL_RGBA, GL_UNSIGNED_BYTE, image->pixels);
    glPixelStorei(GL_UNPACK_ROW_LENGTH, 0);
}

void color(SDL_Renderer* canvas, SDL_Color rgba) {
    SDL_SetRenderDrawColor(canvas, rgba.r, rgba.g, rgba.b, rgba.a);
}

void box(SDL_Renderer* canvas, float x, float y, float width, float height, SDL_Color rgba) {
    const SDL_FRect bounds{x, y, width, height};
    color(canvas, rgba);
    SDL_RenderFillRect(canvas, &bounds);
}

void text_at(SDL_Renderer* canvas, float x, float y, std::string_view text, float scale, SDL_Color rgba) {
    color(canvas, rgba);
    SDL_SetRenderScale(canvas, scale, scale);
    SDL_RenderDebugText(canvas, x/scale, y/scale, std::string(text).c_str());
    SDL_SetRenderScale(canvas, 1.f, 1.f);
}

void dot_at(SDL_Renderer* canvas, float x, float y, int radius, SDL_Color rgba) {
    color(canvas, rgba);
    for (int dy = -radius; dy <= radius; ++dy) {
        const auto dx = std::floor(std::sqrt(double(radius*radius-dy*dy)));
        SDL_RenderLine(canvas, x-float(dx), y+dy, x+float(dx), y+dy);
    }
}

void Renderer::update_console() {
    const auto& monitor = *scene.monitor;
    const auto actors = scene.map_machine ? scene.map_machine->occupants() : std::vector<MapOccupant>{};
    const auto settings = scene.map_machine ? scene.map_machine->display_settings() : MapDisplaySettings{};
    std::optional<Vec> focus;
    std::vector<Vec> feet;
    for (const auto& actor : actors) {
        feet.push_back(actor.feet);
        if (actor.selected) focus = actor.feet;
    }
    const auto view = monitor.view(settings, focus);
    console_view = view;
    gl.Uniform4f(phong.location("uMonitorCrop"), float(view.crop[0]/monitor.width), float(view.crop[1]/monitor.height),
                 float(view.crop[2]/monitor.width), float(view.crop[3]/monitor.height));
    gl.Uniform2f(phong.location("uMonitorInset"), float(view.inset[0]), float(view.inset[1]));

    const auto markers = monitor.markers(feet);
    std::vector<Person> people;
    for (std::size_t i = 0; i < actors.size(); ++i) {
        const auto& actor = actors[i];
        const auto actual = monitor.pixel(actor.feet);
        people.push_back({actor.identity, actor.room, int(std::lround(markers[i][0])), int(std::lround(markers[i][1])),
                          int(std::lround(actual[0])), int(std::lround(actual[1])), actor.flags, actor.selected});
    }
    if (people == last_people && settings == last_display) return;
    last_people = people;
    last_display = settings;
    ++console_revision;
    constexpr SDL_Color palette[]{{66, 218, 255, 255}, {255, 181, 80, 255}, {122, 229, 146, 255},
                                  {213, 167, 255, 255}, {255, 129, 159, 255}, {236, 227, 125, 255}};
    constexpr SDL_Color white{229, 244, 255, 255};
    auto* graphics = overlay.canvas.get();
    SDL_SetRenderDrawBlendMode(graphics, SDL_BLENDMODE_NONE);
    color(graphics, {0, 0, 0, 0});
    SDL_RenderClear(graphics);
    std::vector<SDL_FRect> used;
    for (const auto& person : people) used.push_back({float(person.x - 8), float(person.y - 8), 17, 17});
    for (std::size_t i = 0; i < people.size(); ++i) {
        const auto& actor = people[i];
        const auto pigment = palette[i % std::size(palette)];
        const float x = float(actor.x), y = float(actor.y), width = 16.f*actor.name.size()+12;
        color(graphics, pigment);
        SDL_RenderLine(graphics, float(actor.actual_x), float(actor.actual_y), x, y);
        dot_at(graphics, x, y, actor.selected ? 9 : 7, {10, 25, 42, 255});
        dot_at(graphics, x, y, 6, pigment);
        const float limit = std::max(0.f, float(monitor.width)-width);
        SDL_FRect label{std::clamp(x+12, 0.f, limit), std::max(0.f, y-13), width, 24};
        for (int row = 0; row < 8; ++row) {
            const float offset = (row%2 == 0 ? 1.f : -1.f)*(row/2)*26;
            const float yy = std::clamp(y - 13 + offset, 0.f, float(monitor.height)-24);
            const SDL_FRect left{std::clamp(x-width-12, 0.f, limit), yy, width, 24};
            label.y = yy;
            const auto free = [&](const SDL_FRect& candidate) {
                return std::none_of(used.begin(), used.end(), [&](const auto& other) {
                    return SDL_HasRectIntersectionFloat(&candidate, &other);
                });
            };
            if (free(label)) break;
            if (free(left)) { label = left; break; }
        }
        used.push_back(label);
        box(graphics, label.x, label.y, label.w, label.h, {13, 31, 51, 255});
        text_at(graphics, label.x+6, label.y+4, actor.name, 2, pigment);
    }
    overlay.upload(gl, 13);

    graphics = roster.canvas.get();
    SDL_SetRenderDrawBlendMode(graphics, SDL_BLENDMODE_NONE);
    color(graphics, {22, 43, 58, 255});
    SDL_RenderClear(graphics);
    box(graphics, 0, 0, 480, 36, {36, 77, 94, 255});
    text_at(graphics, 12, 8, "HOUSE OCCUPANTS  " + std::to_string(people.size()), 2, white);
    const auto selected = std::find_if(people.begin(), people.end(), [](const auto& actor) { return actor.selected; });
    const std::size_t index = selected - people.begin();
    constexpr std::size_t visible = 7;
    const std::size_t offset = people.size() <= visible ? 0 :
        std::min(index > 3 ? index - 3 : 0, people.size() - visible);
    for (std::size_t i = offset; i < std::min(people.size(), offset+visible); ++i) {
        const auto& actor = people[i];
        const float y = 44 + 26.f*float(i-offset);
        if (actor.selected) box(graphics, 6, y-3, 468, 25, {31, 107, 125, 255});
        dot_at(graphics, 20, y+9, 5, palette[i % std::size(palette)]);
        const auto name = actor.name.size() > 16 ? actor.name.substr(0, 13)+"..." : actor.name;
        text_at(graphics, 36, y, name, 2, white);
        std::string status;
        if (actor.flags & MapOccupant::frozen) status = "FROZEN";
        if (actor.flags & MapOccupant::muted) status += status.empty() ? "MUTED" : " + MUTED";
        if (status.empty()) status = actor.room;
        text_at(graphics, 306, y+4, status.substr(0, 20), 1, {180, 223, 230, 255});
    }
    const auto label = settings.follow ? "FOLLOW" : settings.floor < 0 ? "ALL FLOORS" :
        "LEVEL " + std::to_string(settings.floor+1);
    text_at(graphics, 12, 245, label + "   ZOOM " + std::to_string(settings.zoom+1), 1.5f, white);
    roster.upload(gl, 14);
}

void Renderer::upload_console_video(GLuint texture) {
    const auto& monitor = *scene.monitor;
    if (!console_blueprint) {
        const auto file = (scene.folder/"map-screen.bmp").u8string();
        console_blueprint.reset(SDL_LoadBMP(reinterpret_cast<const char*>(file.c_str())));
        console_frame.reset(SDL_CreateSurface(monitor.width,monitor.height,SDL_PIXELFORMAT_RGBA32));
        if (!console_blueprint || !console_frame) throw std::runtime_error("Cannot open the Map Console DVI surface");
    }
    if (composed_console != console_revision) {
        const auto pixel = [](double value) { return static_cast<int>(std::lround(value)); };
        const auto& crop = console_view.crop;
        const SDL_Rect source{pixel(crop[0]),pixel(crop[1]),pixel(crop[2]),pixel(crop[3])};
        const int width = pixel(monitor.width*console_view.inset[0]), height = pixel(monitor.height*console_view.inset[1]);
        const SDL_Rect destination{(monitor.width-width)/2,(monitor.height-height)/2,width,height};
        if (!SDL_SetSurfaceBlendMode(overlay.image.get(),SDL_BLENDMODE_BLEND) ||
            !SDL_FillSurfaceRect(console_frame.get(),nullptr,SDL_MapSurfaceRGB(console_frame.get(),30,44,60)) ||
            !SDL_BlitSurfaceScaled(console_blueprint.get(),&source,console_frame.get(),&destination,SDL_SCALEMODE_LINEAR) ||
            !SDL_BlitSurfaceScaled(overlay.image.get(),&source,console_frame.get(),&destination,SDL_SCALEMODE_LINEAR) ||
            !SDL_FlipSurface(console_frame.get(),SDL_FLIP_VERTICAL))
            throw std::runtime_error(std::string("Cannot compose the Map Console DVI frame: ")+SDL_GetError());
        composed_console = console_revision;
    }
    gl.ActiveTexture(GL_TEXTURE15);
    glBindTexture(GL_TEXTURE_2D,texture);
    glPixelStorei(GL_UNPACK_ROW_LENGTH,console_frame->pitch/4);
    glTexSubImage2D(GL_TEXTURE_2D,0,0,0,monitor.width,monitor.height,GL_RGBA,GL_UNSIGNED_BYTE,console_frame->pixels);
    glPixelStorei(GL_UNPACK_ROW_LENGTH,0);
}

void Renderer::update_light_profiles() {
    const auto lit = lighting();
    const auto display = lit ? lit->display() : LightMixDisplay{};
    if (light_profile_revision == display.revision) return;
    light_profile_revision = display.revision;
    auto* canvas = light_profiles.canvas.get();
    constexpr SDL_Color ink{235,242,224,255}, dim{143,192,167,255};
    color(canvas,{19,35,31,255});
    SDL_RenderClear(canvas);
    const std::string title = std::string(display.grouped ? "TRIANGLE GROUP" : "EMISSIVE PROFILE") +
        (display.all ? "   ALL" : "") + (display.priority ? "   [PRIORITY]" : "   [INTENSITY]");
    text_at(canvas,10,8,title,1.25f,ink);
    text_at(canvas,10,32,"SOURCE                         PRI     INTENSITY     FALLOFF",1.f,dim);
    const auto selected = std::find_if(display.rows.begin(),display.rows.end(),
                                       [](const auto& row) { return row.selected; });
    const auto index = std::size_t(selected-display.rows.begin());
    constexpr std::size_t visible = 7;
    const auto first = display.rows.size() > visible && !display.all
        ? std::min(index > 3 ? index-3 : 0,display.rows.size()-visible) : 0;
    for (auto i = first; i<std::min(first+visible,display.rows.size()); ++i) {
        const auto& row = display.rows[i];
        const auto y = 52.f+25.f*float(i-first);
        if (row.selected || display.all) box(canvas,5,y-4,470,23,{35,69,54,255});
        const auto name = row.name.size() > 27 ? "..." + row.name.substr(row.name.size()-24) : row.name;
        text_at(canvas,10,y,name,1.f,ink);
        if (row.mixed) {
            text_at(canvas,258,y,"mixed",1.f,dim);
            continue;
        }
        text_at(canvas,258,y,std::to_string(int(row.value.priority)),1.f,ink);
        text_at(canvas,324,y,std::to_string(int(std::lround(row.value.intensity*100)))+"%",1.f,ink);
        box(canvas,314,y+12,89,3,{39,69,57,255});
        box(canvas,314,y+12,float(row.value.intensity)*89.f/4.f,3,dim);
        char falloff[12]{};
        std::snprintf(falloff,sizeof(falloff),"%.1f",row.value.falloff);
        text_at(canvas,432,y,falloff,1.f,ink);
    }
    light_profiles.upload(gl,light_profile_unit);
}

void Renderer::update_blueprint() {
    auto& blueprint = *scene.map_machine->blueprint();
    const auto channel = blueprint.channel();
    const auto index = blueprint.reference();
    if (channel == last_blueprint_channel && (channel == 0 || index == last_blueprint_card)) return;
    last_blueprint_channel = channel;
    last_blueprint_card = index;
    const auto& screen = *scene.projection;
    if (channel == 0) {
        if (!SDL_BlitSurface(blueprint_slide.get(), nullptr, blueprint_display.image.get(), nullptr))
            throw std::runtime_error("Cannot load the fiber-delivered Blueprint slide into the projector");
    } else {
        auto* canvas = blueprint_display.canvas.get();
        const auto& card = blueprint.card();
        constexpr SDL_Color paper{225, 237, 232, 255}, ink{25, 44, 56, 255}, white{239, 249, 246, 255};
        color(canvas, paper);
        SDL_RenderClear(canvas);
        const float k = screen.width/3840.f;
        box(canvas, 0, 0, static_cast<float>(screen.width), 171*k, {20, 58, 73, 255});
        text_at(canvas, 74*k, 55*k, "REFERENCE LIBRARY    " + std::to_string(index+1) + " / " +
                std::to_string(blueprint.card_count()), 7*k, white);
        text_at(canvas, 82*k, 246*k, card.title, 11*k, ink);
        text_at(canvas, 86*k, 388*k, card.identity, 5*k, ink);
        text_at(canvas, 86*k, 500*k, "Room: " + card.room, 6*k, ink);
        std::vector<const FaceControl*> controls;
        for (const auto& control : scene.face_controls)
            if (control.owner == card.identity && !control.rear) controls.push_back(&control);
        for (std::size_t j = 0; j < std::min<std::size_t>(card.details.size(), controls.empty() ? 12 : 4); ++j) {
            const auto& detail = card.details[j];
            text_at(canvas, 86*k, (628+91*j)*k, card.drawing.empty() ? detail : detail.substr(0,56), 5*k, ink);
        }
        if (!controls.empty()) {
            const auto& base = *controls.front();
            const auto origin = base.panel_half[0] > 0. ? base.panel_center : base.center;
            double left = -base.panel_half[0], right = base.panel_half[0];
            double bottom = -base.panel_half[1], top = base.panel_half[1];
            for (const auto* control : controls) {
                const auto center = control->center-origin;
                const double x = dot(center,base.right), y = dot(center,base.up);
                left = std::min(left,x-control->half[0]); right = std::max(right,x+control->half[0]);
                bottom = std::min(bottom,y-control->half[1]); top = std::max(top,y+control->half[1]);
            }
            const auto scale = std::min(1410./std::max(.01,right-left),345./std::max(.01,top-bottom))*k;
            const auto x0 = 107*k, y0 = 1100*k;
            box(canvas,x0-20*k,y0-20*k,float((right-left)*scale)+40*k,float((top-bottom)*scale)+40*k,ink);
            for (std::size_t i = 0; i < controls.size(); ++i) {
                const auto& control = *controls[i];
                const auto center = control.center-origin;
                const float x = x0 + float((dot(center,base.right)-left-control.half[0])*scale);
                const float y = y0 + float((top-dot(center,base.up)-control.half[1])*scale);
                box(canvas,x,y,float(2*control.half[0]*scale),float(2*control.half[1]*scale),{93,146,164,255});
                text_at(canvas,x+4*k,y+4*k,std::to_string(i+1),4*k,white);
                if (i < 24) text_at(canvas,(90+540*(i/8))*k,(1510+49*(i%8))*k,
                                    std::to_string(i+1)+"  "+control.label.substr(0,24),4*k,ink);
            }
        }
        if (!card.drawing.empty()) {
            const auto path = (scene.folder/"blueprint-library"/std::filesystem::u8path(card.drawing).filename()).u8string();
            using Surface = std::unique_ptr<SDL_Surface, decltype(&SDL_DestroySurface)>;
            using Texture = std::unique_ptr<SDL_Texture, decltype(&SDL_DestroyTexture)>;
            Surface sheet(SDL_LoadBMP(reinterpret_cast<const char*>(path.c_str())), SDL_DestroySurface);
            Texture image(sheet ? SDL_CreateTextureFromSurface(canvas, sheet.get()) : nullptr, SDL_DestroyTexture);
            if (!image) throw std::runtime_error("Cannot display the Fabricator board layout");
            const SDL_FRect target{1850*k, 620*k, 1840*k, 1840*k*sheet->h/sheet->w};
            SDL_RenderTexture(canvas, image.get(), nullptr, &target);
            SDL_FlushRenderer(canvas);
        }
        text_at(canvas, 86*k, 1960*k, "MAP  /  REFERENCE  /  PREV  /  NEXT", 5*k, ink);
    }
    blueprint_display.upload(gl, 16);
    if (const auto& projector = scene.wall_projection) {
        std::vector<uint8_t> frame(std::size_t(projector->width)*projector->height*4);
        std::unique_ptr<SDL_Surface, decltype(&SDL_DestroySurface)> signal(SDL_CreateSurfaceFrom(
            projector->width, projector->height, SDL_PIXELFORMAT_RGBA32, frame.data(), projector->width*4),
            SDL_DestroySurface);
        if (!signal || !SDL_BlitSurfaceScaled(blueprint_display.image.get(), nullptr, signal.get(), nullptr, SDL_SCALEMODE_LINEAR))
            throw std::runtime_error("Cannot supply the ceiling projector's DVI-D raster");
        const auto& received = blueprint.send_video(std::move(frame));
        gl.ActiveTexture(GL_TEXTURE17);
        glBindTexture(GL_TEXTURE_2D,projector_slide);
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, projector->width, projector->height, GL_RGBA, GL_UNSIGNED_BYTE,
                        received.data());
    }
}

Renderer::Renderer(Scene& scene, PhongInputs* resident) : scene(scene), inputs(resident),
    vertex(inputs ? inputs->shader(PhongInputs::vert,scene.folder/"studio.vert.glsl")
                  : read_text(scene.folder/"studio.vert.glsl")),
    phong(gl, vertex, inputs ? inputs->shader(PhongInputs::frag,scene.folder/"studio.frag.glsl")
                            : read_text(scene.folder/"studio.frag.glsl")),
    shadow(gl, vertex, "#version 430 core\nvoid main() {}"), sun(sunlight_projection(scene)) {
    gl.GenVertexArrays(1, &vao);
    gl.BindVertexArray(vao);
    {
        const auto local_mesh = scene.fiber_geometry ? std::vector<float>{}
                                                    : read_floats(scene.folder/"geometry.f32",scene.vertices*6);
        const std::span<const float> mesh = scene.fiber_geometry ? std::span(*scene.fiber_geometry)
                                                                 : std::span(local_mesh);
        if (inputs) {
            mesh_buffer = inputs->store(PhongInputs::geometry,std::as_bytes(std::span(mesh)));
            gl.BindBuffer(GL_ARRAY_BUFFER,mesh_buffer);
        } else {
            gl.GenBuffers(1,&mesh_buffer);
            gl.BindBuffer(GL_ARRAY_BUFFER,mesh_buffer);
            gl.BufferData(GL_ARRAY_BUFFER,mesh.size()*sizeof(float),mesh.data(),GL_STATIC_DRAW);
        }
    }
    for (GLuint slot : {0, 1}) {
        gl.EnableVertexAttribArray(slot);
        gl.VertexAttribPointer(slot, 3, GL_FLOAT, GL_FALSE, 6*sizeof(float),
                               reinterpret_cast<const void*>(slot*3*sizeof(float)));
    }
    // Sort the opaque instance ranges once. Repeated knobs, plates and fasteners
    // share one vertex range and one indirect draw for the shape.
    std::stable_sort(scene.placements.begin(), scene.placements.end(), [](const Placement& a, const Placement& b) {
        return a.first < b.first;
    });
    std::vector<Instance> instances;
    instances.reserve(scene.placements.size());
    for (const bool solid : {true, false}) {
        for (const auto& p : scene.placements) {
            if (p.opaque != solid) continue;
            const Draw command{p.count, 1, p.first, GLuint(instances.size())};
            const Draw detail = p.detail_count ? Draw{p.detail_count,1,p.detail_first,command.instance} : command;
            if (!solid) {
                glass.emplace_back(command, &p);
                alternate_glass.emplace_back(detail, &p);
            }
            else {
                opaque_instances.emplace_back(command, p.source);
                alternate_opaque_instances.emplace_back(detail,p.source);
                if (!opaque.empty() && opaque.back().first == p.first) ++opaque.back().instances;
                else opaque.push_back(command);
                if (!alternate_opaque.empty() && alternate_opaque.back().first == detail.first)
                    ++alternate_opaque.back().instances;
                else alternate_opaque.push_back(detail);
            }
            if (const auto blade=scene.transfer_throws.find(p.source);blade!=scene.transfer_throws.end())
                transfer_throws.push_back({blade->second,instances.size(),p.transform[13]});
            if (scene.hal_indicators.contains(p.source)) key_lamps.push_back({p.source,instances.size(),p.material,p.material});
            instances.push_back({p.transform, p.material, p.pose, p.phong_segment, p.light_surface});
        }
    }
    if (inputs) {
        instances_buffer = inputs->store(PhongInputs::instances,std::as_bytes(std::span(instances)));
        gl.BindBuffer(GL_ARRAY_BUFFER,instances_buffer);
    } else {
        gl.GenBuffers(1,&instances_buffer);
        gl.BindBuffer(GL_ARRAY_BUFFER,instances_buffer);
        gl.BufferData(GL_ARRAY_BUFFER,instances.size()*sizeof(Instance),instances.data(),GL_STATIC_DRAW);
    }
    for (GLuint col = 0; col < 4; ++col) {
        gl.EnableVertexAttribArray(8+col);
        gl.VertexAttribPointer(8+col, 4, GL_FLOAT, GL_FALSE, sizeof(Instance),
                               reinterpret_cast<const void*>(offsetof(Instance, transform)+col*4*sizeof(float)));
        gl.VertexAttribDivisor(8+col, 1);
    }
    for (const auto& [slot, offset] : {std::pair{2u, offsetof(Instance, material)}, {12u, offsetof(Instance, pose)},
                                     {13u, offsetof(Instance, phong_segment)}, {14u, offsetof(Instance, light_surface)}}) {
        gl.EnableVertexAttribArray(slot);
        gl.VertexAttribIPointer(slot, 1, GL_INT, sizeof(Instance), reinterpret_cast<const void*>(offset));
        gl.VertexAttribDivisor(slot, 1);
    }
    gl.VertexAttribI4i(4, 0, 0, 0, 0);
    gl.VertexAttribI4i(5, 1, 0, 0, 0);
    gl.GenBuffers(1, &draws);
    gl.BindBuffer(GL_DRAW_INDIRECT_BUFFER, draws);
    gl.BufferData(GL_DRAW_INDIRECT_BUFFER, opaque.size()*sizeof(Draw), opaque.data(), GL_STATIC_DRAW);
    select_mesh_detail(true);
    if (scene.map_machine && scene.map_machine->views()) gl.GenBuffers(1, &visible_draws);
    gl.GenBuffers(1, &glass_draws);
    if (inputs) {
        resident_poses = scene.walking().poses;
        pose_buffer = inputs->store(PhongInputs::poses,std::as_bytes(std::span(resident_poses)));
    } else {
        gl.GenBuffers(1,&pose_buffer);
        gl.BindBuffer(GL_TEXTURE_BUFFER,pose_buffer);
        gl.BufferData(GL_TEXTURE_BUFFER,scene.walking().poses.size()*sizeof(Mat),scene.walking().poses.data(),GL_DYNAMIC_DRAW);
    }
    bind_texture(gl, 11, GL_TEXTURE_BUFFER);
    gl.TexBuffer(GL_TEXTURE_BUFFER, GL_RGBA32F, pose_buffer);

    gl.UseProgram(phong.id);
    phong.integer("uPoseRows", 11);
    if (scene.phong_led >= 0) {
        phong.integer("uPhongLedOn",scene.phong_led);
        gpu_profile.emplace();
    }
    if (std::filesystem::exists(scene.folder/"camera-optics.txt"))
        lens_pass.emplace(gl,scene.folder);
    constexpr int width = 256;
    for (const auto& [name, unit] : {std::pair{"pbr", 0}, {"phong", 1}, {"enamel", 2}, {"texstack", 3}, {"thermal_k", 10}}) {
        const std::size_t count = unit == 10 ? 0 : scene.materials.at(name);
        const auto padded = std::max<std::size_t>(width, (count+width-1)/width*width);
        const auto values = count ? read_floats(scene.folder/(std::string(name)+".f32"), count, padded-count)
                                  : std::vector<float>(padded);
        bind_texture(gl, unit, GL_TEXTURE_2D);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_R32F, width, GLsizei(padded/width), 0, GL_RED, GL_FLOAT, values.data());
        if (unit==0 && !key_lamps.empty()) {
            GLint texture{};
            glGetIntegerv(GL_TEXTURE_BINDING_2D,&texture);
            lamp_pbr=GLuint(texture);
            for (const auto& [source,led]:scene.hal_indicators) {
                const auto start=size_t(led.slot)*16+8;
                for (int c=0;c<3;++c) lamp_radiance[c]=std::max(lamp_radiance[c],values.at(start+c));
            }
        }
        phong.integer((std::string("turing_ssbo_")+name).c_str(), unit);
    }
    for (const auto& [name, unit, texel] : {
            std::tuple{"uEmitUv", 4, std::array<GLubyte, 4>{0, 255, 128, 255}},
            {"uColorUv", 5, {255, 255, 255, 255}}, {"uDepthUv", 6, {128, 255, 255, 255}},
            {"uRemitUv", 7, {0, 0, 0, 0}}}) {
        bind_texture(gl, unit, GL_TEXTURE_2D_ARRAY);
        const std::array layers{texel, texel};
        gl.TexImage3D(GL_TEXTURE_2D_ARRAY, 0, GL_RGBA8, 1, 1, 2, 0, GL_RGBA, GL_UNSIGNED_BYTE, layers.data());
        phong.integer(name, unit);
    }
    if (const auto& monitor = scene.monitor) {
        load_monitor_texture(gl, scene.folder/"map-screen.bmp", 12, true);
        phong.integer("uMonitorBlueprint", 12);
        phong.integer("uMonitorMaterial", monitor->material);
        const auto basis = [&](const char* prefix, const MonitorSurface& screen) {
            for (const auto& [name, v] : {std::pair{"Center", screen.center}, {"Right", screen.right},
                                         {"Up", screen.up}, {"Normal", screen.normal}})
                gl.Uniform3f(phong.location((std::string(prefix)+name).c_str()), float(v[0]), float(v[1]), float(v[2]));
        };
        basis("uMonitor", *monitor);
        if (monitor->roster) {
            overlay.create(gl, 13, monitor->width, monitor->height);
            roster.create(gl, 14, monitor->roster->width, monitor->roster->height);
            phong.integer("uMonitorOverlay", 13);
            phong.integer("uMonitorRoster", 14);
            basis("uRoster", *monitor->roster);
        } else {
            load_monitor_texture(gl, scene.folder/"map-player.bmp", 13, false);
            phong.integer("uMonitorLabel", 13);
        }
    }
    if (const auto& panel = scene.light_profile_screen) {
        light_profiles.create(gl,light_profile_unit,panel->width,panel->height);
        phong.integer("uLightProfileFrame",light_profile_unit);
        phong.integer("uLightProfileMaterial",scene.light_profile_material);
        for (const auto& [name,v] : {std::pair{"uLightProfileCenter",panel->center},
                 {"uLightProfileRight",panel->right},{"uLightProfileUp",panel->up},{"uLightProfileNormal",panel->normal}})
            gl.Uniform3f(phong.location(name),float(v[0]),float(v[1]),float(v[2]));
    }
    if (const auto& screen = scene.lab_tv) {
        phong.integer("uLabTvFrame",lab_tv_unit);
        phong.integer("uLabTvMaterial",scene.lab_tv_material);
        for (const auto& [name,v] : {std::pair{"uLabTvCenter",screen->center},{"uLabTvRight",screen->right},
                                     {"uLabTvUp",screen->up},{"uLabTvNormal",screen->normal}})
            gl.Uniform3f(phong.location(name),float(v[0]),float(v[1]),float(v[2]));
    }
    if (scene.hdr_monitor_material >= 0) {
        phong.integer("uRackMonitorMaterial",scene.hdr_monitor_material);
        glGenTextures(GLsizei(hdr_textures.size()),hdr_textures.data());
        const std::vector<uint8_t> blank(HdrMonitorFrame::width*HdrMonitorFrame::height*3);
        for (int i = 0; i < 2; ++i) {
            const auto& screen = scene.hdr_monitors[i].value();
            const std::string prefix = i ? "uRackHdr" : "uRackLinear";
            gl.ActiveTexture(GL_TEXTURE19+i);
            glBindTexture(GL_TEXTURE_2D,hdr_textures[i]);
            glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MIN_FILTER,GL_LINEAR);
            glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MAG_FILTER,GL_LINEAR);
            glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_WRAP_S,GL_CLAMP_TO_EDGE);
            glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_WRAP_T,GL_CLAMP_TO_EDGE);
            glTexImage2D(GL_TEXTURE_2D,0,GL_SRGB8,screen.width,screen.height,0,GL_RGB,GL_UNSIGNED_BYTE,blank.data());
            phong.integer((prefix+"Frame").c_str(),19+i);
            for (const auto& [name,v] : {std::pair{"Center",screen.center},{"Right",screen.right},
                                         {"Up",screen.up},{"Normal",screen.normal}})
                gl.Uniform3f(phong.location((prefix+name).c_str()),float(v[0]),float(v[1]),float(v[2]));
        }
    }
    if (scene.projection) {
        const auto& screen = *scene.projection;
        if (scene.fiber_slide.empty()) {
            const auto path = (scene.folder/"blueprint-projection.bmp").u8string();
            blueprint_slide.reset(SDL_LoadBMP(reinterpret_cast<const char*>(path.c_str())));
        } else {
            SDL_IOStream* input = SDL_IOFromConstMem(scene.fiber_slide.data(), scene.fiber_slide.size());
            blueprint_slide.reset(input ? SDL_LoadBMP_IO(input, true) : nullptr);
        }
        if (!blueprint_slide || blueprint_slide->w != screen.width || blueprint_slide->h != screen.height)
            throw std::runtime_error("Invalid Blueprint projection slide over LC fiber");
        std::vector<uint8_t>().swap(scene.fiber_slide);
        blueprint_display.create(gl, 16, screen.width, screen.height);
        phong.integer("uBlueprintFrame", 16);
        phong.integer("uBlueprintMaterial", screen.material);
        for (const auto& [name, v] : {std::pair{"uBlueprintCenter", screen.center}, {"uBlueprintRight", screen.right},
                                     {"uBlueprintUp", screen.up}, {"uBlueprintNormal", screen.normal}})
            gl.Uniform3f(phong.location(name), float(v[0]), float(v[1]), float(v[2]));
    }
    if (const auto& projector = scene.wall_projection) {
        wall = wall_projection(*projector);
        glGenTextures(1,&projector_slide);
        gl.ActiveTexture(GL_TEXTURE17);
        glBindTexture(GL_TEXTURE_2D,projector_slide);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_SRGB8_ALPHA8, projector->width, projector->height, 0,
                     GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        phong.integer("uWallFrame", 17);
    }
    bind_texture(gl, 8, GL_TEXTURE_3D);
    const float zero = 0;
    gl.TexImage3D(GL_TEXTURE_3D, 0, GL_R32F, 1, 1, 1, 0, GL_RED, GL_FLOAT, &zero);
    phong.integer("uFieldVolume", 8);
    bind_texture(gl, 9, GL_TEXTURE_2D_ARRAY);
    gl.TexImage3D(GL_TEXTURE_2D_ARRAY, 0, GL_DEPTH_COMPONENT24, 2048, 2048, wall ? 2 : 1, 0,
                  GL_DEPTH_COMPONENT, GL_FLOAT, nullptr);
    GLint bound_shadow_texture{};
    glGetIntegerv(GL_TEXTURE_BINDING_2D_ARRAY, &bound_shadow_texture);
    shadow_texture = GLuint(bound_shadow_texture);
    gl.GenFramebuffers(1, &fbo);
    gl.BindFramebuffer(GL_FRAMEBUFFER, fbo);
    gl.FramebufferTextureLayer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, shadow_texture, 0, 0);
    glDrawBuffer(GL_NONE);
    glReadBuffer(GL_NONE);
    if (gl.CheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE)
        throw std::runtime_error("Studio sun shadow framebuffer is incomplete");
    gl.BindFramebuffer(GL_FRAMEBUFFER, 0);
    phong.integer("uShadowMaps", 9);
    phong.integer("uCaptureFixedMaps",23);
    phong.integer("uCapturePointMaps",24);
    phong.integer("uLivePointShadowMaps",live_shadow_unit);
    phong.integer("uShadowEnabled", 1);
    phong.integer("uShadowLightCount", wall ? 2 : 1);
    phong.matrix("uShadowMatrices[0]", sun);
    if (wall) phong.matrix("uShadowMatrices[1]", *wall);
    gl.Uniform2f(phong.location("uShadowTexelSize"), 1.0f/2048, 1.0f/2048);
    phong.scalar("uShadowBias", .0015f);
    phong.scalar("uLightCalibration", 1);
    phong.scalar("uAmbientFloorGain", 0);
    phong.scalar("uThermalGain", .025f);
    phong.scalar("uThermalRefK", 1000.f);
    phong.scalar("uThermalFloorK", 720.f);
    phong.scalar("uLightRadius",float(scene.light_mesh_radius));
    const auto& light_center = scene.light_mesh_center;
    gl.Uniform3f(phong.location("uLightCenter"),float(light_center[0]),float(light_center[1]),float(light_center[2]));
    phong.integer("uStudioSunIndex", 0);
    phong.integer("uEnableSpecular", 1);
    constexpr float ccm[] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    gl.UniformMatrix3fv(phong.location("uCatCcmMatrix"), 1, GL_FALSE, ccm);
    for (int i = 0; i < studio_light_slots; ++i) {
        const std::string suffix = "["+std::to_string(i)+"]";
        light_fields.push_back({phong.location("uLightPos"+suffix), phong.location("uLightColor"+suffix),
            phong.location("uLightIntensity"+suffix), phong.location("uLightSpotDir"+suffix),
            phong.location("uLightSpotCone"+suffix), phong.location("uLiveLightPosition"+suffix),
            phong.location("uLightFalloffPower"+suffix)});
        gl.Uniform1i(phong.location("uLightGroupId"+suffix), -1);
    }
    gl.UseProgram(shadow.id);
    shadow.integer("uPoseRows", 11);
    gl.Uniform3f(shadow.location("uLightCenter"),float(light_center[0]),float(light_center[1]),float(light_center[2]));
    if (const auto error = glGetError(); error != GL_NO_ERROR)
        throw std::runtime_error("Studio OpenGL setup error " + std::to_string(error));
}

std::vector<std::uint32_t> Renderer::shadow_masks(std::span<const Mat> views) {
    auto* rack = scene.map_machine ? scene.map_machine->views() : nullptr;
    return rack ? rack->shadow_casters(views) : std::vector<std::uint32_t>{};
}

std::span<const std::uint32_t> Renderer::caster_mask(std::span<const std::uint32_t> masks, std::size_t view) const {
    if (masks.empty()) return {};
    const auto words = (scene.placements.size()+31)/32;
    return masks.subspan(view*words,words);
}

void Renderer::shadow_pass(const Mat& matrix, int layer, std::span<const std::uint32_t> casters,
                           GLuint texture, int size) {
    gl.BindVertexArray(vao);
    GLsizei count = GLsizei(opaque.size());
    if (casters.empty()) {
        gl.BindBuffer(GL_DRAW_INDIRECT_BUFFER,draws);
    } else {
        caster_draws.clear();
        for (const auto& [command,source] : opaque_instances) {
            if (!(casters[source/32] & (std::uint32_t{1} << (source%32)))) continue;
            if (!caster_draws.empty() && caster_draws.back().first == command.first &&
                caster_draws.back().instance+caster_draws.back().instances == command.instance)
                ++caster_draws.back().instances;
            else caster_draws.push_back(command);
        }
        if (!shadow_draws) gl.GenBuffers(1,&shadow_draws);
        gl.BindBuffer(GL_DRAW_INDIRECT_BUFFER,shadow_draws);
        gl.BufferData(GL_DRAW_INDIRECT_BUFFER,caster_draws.size()*sizeof(Draw),caster_draws.data(),GL_STREAM_DRAW);
        count = GLsizei(caster_draws.size());
    }
    gl.BindFramebuffer(GL_FRAMEBUFFER, fbo);
    gl.FramebufferTextureLayer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, texture ? texture : shadow_texture, 0, layer);
    glViewport(0, 0, size, size);
    glClear(GL_DEPTH_BUFFER_BIT);
    gl.UseProgram(shadow.id);
    shadow.matrix("uMVP", matrix);
    glEnable(GL_POLYGON_OFFSET_FILL);
    glPolygonOffset(2, 4);
    if (count) gl.MultiDrawArraysIndirect(GL_TRIANGLES, nullptr, count, 0);
    glDisable(GL_POLYGON_OFFSET_FILL);
}

double Renderer::point_shadow_far() const {
    const auto extent = scene.walking().maximum-scene.walking().minimum;
    return std::sqrt(dot(extent,extent))+1.;
}

void Renderer::append_point_shadow_views(std::vector<Mat>& views, std::span<const Light> lights) const {
    constexpr Vec directions[]{{1,0,0},{-1,0,0},{0,1,0},{0,-1,0},{0,0,1},{0,0,-1}};
    const auto projection = camera_projection(1.,110.,point_near,point_shadow_far());
    for (const auto& light : lights)
        for (int face=0; face<6; ++face) {
            const auto up = face == 2 || face == 3 ? Vec{0,0,1} : Vec{0,1,0};
            const auto view = eye_view(light.position,directions[face],up);
            views.push_back(multiply(projection,view));
        }
}

bool Renderer::sync_sun() {
    if (shadow_sun_direction==sun_direction()) return false;
    shadow_sun_direction=sun_direction();
    sun=sunlight_projection(scene);
    gl.UseProgram(phong.id);
    phong.matrix("uShadowMatrices[0]",sun);
    return true;
}

Renderer::LiveShadows Renderer::prepare_live_shadows(bool changed,const PhongView& view) {
    LiveShadows frame;
    frame.seek = scene.map_machine ? scene.map_machine->seek_turn() : 0;
    frame.projector = wall && scene.map_machine && scene.map_machine->blueprint() &&
        scene.map_machine->blueprint()->wall_enabled();
    const bool hull_changed = upload_light();
    const bool density_changed = std::exchange(mesh_changed,false);
    const bool direction_changed=sync_sun();
    frame.sun = changed || frame.seek != last_seek || hull_changed || density_changed || direction_changed;
    frame.wall = frame.projector && (frame.sun || !wall_shadow_ready);
    const auto* map = scene.map_machine.get();
    const auto lit = lighting();
    const auto limit = std::min<std::size_t>(studio_light_slots,lit ? lit->budget().lights : studio_light_slots);
    const auto revision = lit ? lit->revision() : 0;
    const auto& candidates = scene.lights.size() > limit && !scene.grouped_lights.empty()
        ? scene.grouped_lights : scene.lights;
    const auto fixed=std::min(candidates.size(),std::size_t(wall ? 2 : 1));
    std::span<const double> influence;
    if (map && map->views() && candidates.size()>fixed) {
        const auto points=std::span(candidates).subspan(fixed);
        std::vector<LightMixValue> mixes;
        mixes.reserve(points.size());
        for (const auto& source:points) mixes.push_back(lit ? lit->value(source.profile,source.group) : LightMixValue{});
        influence=map->views()->live_light_mask(points,mixes,view,.055,175.);
    }
    auto importance = candidates.size() > limit ? emissive_order() : std::vector<std::size_t>{};
    const bool sun_power_changed=!preview_lights.empty() && !candidates.empty() &&
        preview_lights.front().intensity!=candidates.front().intensity;
    if (preview_mix_revision != revision || preview_light_limit != limit || preview_emissive_order != importance ||
        sun_power_changed || !std::ranges::equal(preview_influence_mask,influence)) {
        preview_mix_revision = revision;
        preview_light_limit = limit;
        preview_emissive_order = std::move(importance);
        auto selected = candidates;
        preview_influence_mask.assign(influence.begin(),influence.end());
        if (!influence.empty()) {
            std::size_t index{};
            selected.erase(std::remove_if(selected.begin()+fixed,selected.end(),
                [&](const Light&){return influence[index++]==0.;}),selected.end());
        }
        const auto first_point = selected.begin()+fixed;
        for (auto light = first_point; light != selected.end(); ++light)
            light->priority = lit ? lit->value(light->profile,light->group).priority : 0.;
        std::map<std::string_view,std::size_t> rank;
        if (map && map->views()) {
            const auto groups = map->views()->geometry_groups();
            for (std::size_t i=0; i<preview_emissive_order.size(); ++i) {
                const auto group = preview_emissive_order[i];
                if (group < groups.size()) rank.emplace(groups[group].identity,i);
            }
        }
        const auto order = [&](std::string_view group) {
            const auto match = rank.find(group);
            return match == rank.end() ? rank.size() : match->second;
        };
        std::stable_sort(first_point,selected.end(),[&](const auto& a,const auto& b) {
            if (a.priority != b.priority) return a.priority > b.priority;
            return order(a.group) < order(b.group);
        });
        if (selected.size() > limit) selected.resize(limit);
        // Only an actual change to the point-light positions invalidates the shadow layers.
        if (!std::equal(selected.begin(),selected.end(),preview_lights.begin(),preview_lights.end(),
                        [](const Light& a,const Light& b) { return a.position == b.position; }))
            live_shadow_sources = nullptr;
        preview_lights = std::move(selected);
    }
    frame.lights = &preview_lights;
    if (frame.sun) frame.views.push_back(sun);
    if (frame.wall) frame.views.push_back(*wall);
    const auto now = SDL_GetTicksNS();
    if (frame.sun) live_shadow_dirty = now;
    const auto points = std::span(*frame.lights).subspan(wall ? 2 : 1);
    // Keep the complete map during motion and refresh it when casters settle.
    if (panel_settings.full_shadows && !points.empty() && phong.location("uLiveFirstPoint") >= 0 &&
        (live_shadow_sources != frame.lights || density_changed ||
         (live_shadow_dirty && now-live_shadow_dirty >= 150'000'000)))
        append_point_shadow_views(frame.views,points);
    frame.masks = shadow_masks(frame.views);
    return frame;
}

void Renderer::update_live_shadows(const LiveShadows& frame, std::size_t first_view) {
    const auto& lights = *frame.lights;
    const int first = wall ? 2 : 1;
    const auto points = std::span(lights).subspan(first);
    const int layers = int(6*points.size());
    if (panel_settings.full_shadows && layers > 0 && phong.location("uLiveFirstPoint") >= 0) {
        const bool allocate = live_shadow_sources != &lights;
        if (allocate) {
            if (!live_shadow_texture) glGenTextures(1,&live_shadow_texture);
            shadow_atlas(gl,live_shadow_texture,live_shadow_unit,mesh_shadow_size,layers);
            if (glGetError() != GL_NO_ERROR) throw std::runtime_error("Cannot allocate live Phong point shadows");
            live_shadow_sources = &lights;
        }
        if (first_view < frame.views.size()) {
            for (std::size_t i = first_view; i < frame.views.size(); ++i)
                shadow_pass(frame.views[i],int(i-first_view),caster_mask(frame.masks,i),
                            live_shadow_texture,mesh_shadow_size);
            live_shadow_dirty = 0;
        }
        gl.UseProgram(phong.id);
        phong.integer("uLiveFirstPoint",first);
        phong.scalar("uLiveShadowTexel",1.f/mesh_shadow_size);
        gl.Uniform2f(phong.location("uLiveShadowPlanes"),float(point_near),float(point_shadow_far()));
    } else {
        gl.UseProgram(phong.id);
        phong.integer("uLiveFirstPoint",0);
    }
}

const ViewRack::Plan* Renderer::update_view(int width, int height, double exposure, std::size_t lights,
                                           std::span<const Mat> poses, const ViewRack::StillCamera* still) {
    auto* rack = scene.map_machine ? scene.map_machine->views() : nullptr;
    // A live view is the render job's view input: the Player Camera's view signal, carried across the Phong
    // board's scene, shade and resolve chips into the library. Only offline stills (no feed) still ask the camera.
    const bool live = inputs && (!still || live_feed >= 0);
    if (!live && !rack) return nullptr;
    if (live) {
        context_view = job_view(inputs->library,live_feed);
        if (!context_view) return nullptr;
    }
    const auto& plan = live ? context_view->plan : rack->update(scene.view_pose(), scene.fov, double(width)/height,
                                                                exposure,lights,poses,width,height,still);
    const auto revision = live ? context_view->render_revision : rack->render_revision();
    select_mesh_detail(plan.high_detail);
    if (plan.visible.size() != scene.placements.size())
        throw std::runtime_error("Geometry Filter plan does not match the current house");
    if (revision == filter_revision) return &plan;
    filter_revision = revision;
    visible.clear();
    for (const auto& [command, source] : opaque_instances) {
        if (!plan.visible[source]) continue;
        if (!visible.empty() && visible.back().first == command.first &&
            visible.back().instance+visible.back().instances == command.instance)
            ++visible.back().instances;
        else visible.push_back(command);
    }
    gl.BindBuffer(GL_DRAW_INDIRECT_BUFFER, visible_draws);
    gl.BufferData(GL_DRAW_INDIRECT_BUFFER, visible.size()*sizeof(Draw), visible.data(), GL_DYNAMIC_DRAW);
    return &plan;
}

void Renderer::select_mesh_detail(bool high) {
    if (high_detail == high) return;
    high_detail = high;
    mesh_changed = true;
    filter_revision = 0;
    opaque.swap(alternate_opaque);
    opaque_instances.swap(alternate_opaque_instances);
    glass.swap(alternate_glass);
    gl.BindBuffer(GL_DRAW_INDIRECT_BUFFER,draws);
    gl.BufferData(GL_DRAW_INDIRECT_BUFFER,opaque.size()*sizeof(Draw),opaque.data(),GL_STATIC_DRAW);
}

void Renderer::sync_geometry_groups(bool use_filter) {
    const auto* rack = use_filter && !job_inputs && scene.map_machine ? scene.map_machine->views() : nullptr;
    const bool camera = use_filter && job_inputs && job_inputs->camera.present;
    const auto revision = camera ? job_inputs->camera.group_revision : rack ? rack->geometry_group_revision() : 0;
    if (revision == group_revision) return;
    group_revision = revision;
    const auto mask = camera ? std::span<const double>(job_inputs->camera.group_mask)
                    : rack ? rack->geometry_group_mask() : std::span<const double>{};
    const auto rebuild = [&](auto& output,const auto& source) {
        output.clear();
        for (const auto& [command,id] : source) {
            if (!mask.empty() && !mask[id]) continue;
            if (!output.empty() && output.back().first == command.first &&
                output.back().instance+output.back().instances == command.instance) ++output.back().instances;
            else output.push_back(command);
        }
    };
    rebuild(opaque,opaque_instances);
    rebuild(alternate_opaque,alternate_opaque_instances);
    gl.BindBuffer(GL_DRAW_INDIRECT_BUFFER,draws);
    gl.BufferData(GL_DRAW_INDIRECT_BUFFER,opaque.size()*sizeof(Draw),opaque.data(),GL_STATIC_DRAW);
    mesh_changed = true;
}

void Renderer::upload_sheet_meshes(const StillInput* still) {
    bool changed{};
    const auto upload = [&](const Scene::MeshUpdate& mesh) {
        if (mesh.revision.empty() || sheet_revisions[mesh.first] == mesh.revision) return;
        const auto count = static_cast<GLuint>(mesh.vertices.size()/6);
        const auto offset = mesh.first*6*sizeof(float);
        const auto bytes = std::as_bytes(std::span(mesh.vertices));
        if (inputs) {
            inputs->buffers.update(PhongInputs::geometry,offset,bytes);
        } else {
            gl.BindBuffer(GL_ARRAY_BUFFER,mesh_buffer);
            gl.BufferSubData(GL_ARRAY_BUFFER,offset,bytes.size(),bytes.data());
        }
        for (auto* commands : {&opaque,&alternate_opaque})
            for (auto& command : *commands)
                if (command.first == mesh.first) command.count = count;
        for (auto* commands : {&opaque_instances,&alternate_opaque_instances})
            for (auto& [command,source] : *commands)
                if (command.first == mesh.first) command.count = count;
        for (auto* commands : {&glass,&alternate_glass})
            for (auto& [command,placement] : *commands)
                if (command.first == mesh.first) command.count = count;
        sheet_revisions[mesh.first] = mesh.revision;
        changed = true;
    };
    if (still) for (const auto& mesh : still->meshes) upload(mesh);
    else {
        for (const auto& mesh : scene.curtain_meshes) upload(mesh);
        for (const auto& [pose,mesh] : scene.sheet_meshes) upload(mesh);
        for (const auto& [pose,meshes] : scene.pcb_meshes)
            for (const auto& mesh : meshes) upload(mesh);
    }
    if (changed) {
        gl.BindBuffer(GL_DRAW_INDIRECT_BUFFER,draws);
        gl.BufferSubData(GL_DRAW_INDIRECT_BUFFER,0,opaque.size()*sizeof(Draw),opaque.data());
        filter_revision = 0;
        mesh_changed = true;
    }
}

std::vector<Mat> resolved_poses(const Scene& scene, int seek, std::span<const Mat> walker, const KnobReader* knobs = nullptr);
std::vector<Mat> resolved_poses(const Scene& scene, int seek) { return resolved_poses(scene,seek,scene.walking().poses); }
// knobs: where each knob stands, from the signals a Phong job read; without it, the shell's own mirrors.
std::vector<Mat> resolved_poses(const Scene& scene, int seek, std::span<const Mat> walker, const KnobReader* knobs) {
    std::vector<Mat> poses(walker.begin(),walker.end());
    if (const auto* inventory = scene.inventory_machine()) {
        const auto held = inventory->inventory_owners();
        const auto installed = inventory->installed_panel_boards();
        Mat hidden{};
        hidden[15] = 1.f;
        for (std::size_t item = 0; item < held.size(); ++item) {
            const auto& part = scene.inventory_parts[item];
            if (part.pose >= 0 && (part.panel_cover ? !installed[item] : held[item]) && !scene.case_booklet_open(item))
                poses.at(part.pose) = hidden;
        }
    }
    if (!scene.tone_segments.empty()) {
        constexpr std::array<std::string_view,10> segments{
            "abcdef", "bc", "abged", "abgcd", "fgbc", "afgcd", "afgecd", "abc", "abcdefg", "abcdfg"};
        constexpr std::array<int,7> place{1000000,100000,10000,1000,100,10,1};
        Mat hidden{};
        hidden[15] = 1.f;
        for (const auto& glyph : scene.tone_segments) {
            const double hz = scene.map_machine ? scene.map_machine->tone_frequency(glyph.owner).value_or(440.) : 440.;
            const bool kilo = hz >= 1000.;
            const auto digits = static_cast<int>(std::nearbyint(hz * (kilo ? .1 : 100.)));
            const bool active = glyph.slot == -1 ? kilo :
                segments[(digits/place[glyph.slot])%10].find(glyph.segment) != std::string_view::npos;
            if (!active || (scene.inventory_machine() &&
                (!scene.inventory_machine()->tone_powered(glyph.owner) ||
                 !scene.inventory_machine()->tone_panel_connected(glyph.owner))))
                poses.at(glyph.pose) = hidden;
        }
    }
    if (scene.monitor_knob_pose && scene.monitor) {
        const auto& monitor = *scene.monitor;
        const auto knob = std::find_if(monitor.controls.begin(), monitor.controls.end(), [](const auto& control) {
            return control.action == MapConsoleAction::seek;
        });
        if (knob != monitor.controls.end()) {
            const auto pose = rigid(monitor.normal, seek*std::numbers::pi/12, knob->center, knob->center);
            poses.at(scene.monitor_knob_pose) = pose;
        }
    }
    if (knobs) for (const auto& knob : scene.light_panel_poses) {
        const auto position = (*knobs)(knob.action);
        if (!position) continue;
        const auto pose = rigid(knob.normal,(.5-*position)*1.5*std::numbers::pi,knob.center,knob.center);
        poses.at(knob.pose) = multiply(poses.at(knob.pose),pose);
    }
    else if (const auto* map = scene.inventory_machine()) for (const auto& knob : scene.light_panel_poses) {
        auto position = map->phong_position(knob.action);
        if (scene.safety_mode() && !position) continue;
        if (!position) position = map->light_position(knob.action);
        if (!position) position = map->hdr_position(knob.action);
        if (!position) position = map->slime_position(knob.action);
        if (!position) position = map->joystick_position(knob.action);
        if (const auto* views = map->views()) {
            if (!position) position = views->camera_position(knob.action);
            if (knob.action == "detail" || knob.action == "mesh_detail")
                position = views->high_detail() ? 1. : 0.;
            if (knob.action == "sampled_visibility")
                position = views->sampled_visibility_enabled() ? 1. : 0.;
        }
        if (const auto* local=map->dt_video_matrix(); local && knob.action=="dt_output_source")
            position=double(local->selected(0))/(local->source_positions(0)-1);
        if (const auto* video = map->video_matrix()) {
            if (knob.action == "shell_source") position = double(video->selected(0))/(video->source_positions(0)-1);
            if (knob.action == "projector_source") position = double(video->selected(1))/(video->source_positions(1)-1);
            if (knob.action=="codec" && video->recorder())
                position=video->recorder()->codec_position();
            if (knob.action == "tv_source" && video->sink_count()>VideoMatrix::tv_sink)
                position = double(video->selected(VideoMatrix::tv_sink))/(video->source_positions(VideoMatrix::tv_sink)-1);
        }
        if (!position) continue;
        const auto pose = rigid(knob.normal,(.5-*position)*1.5*std::numbers::pi,knob.center,knob.center);
        poses.at(knob.pose) = multiply(poses.at(knob.pose),pose);
    }
    const auto& placement=scene.placement_tool;
    if (placement.item && placement.hit && scene.equipped_edit_tool()=="placement")
        poses.at(scene.inventory_parts[*placement.item].pose)=placement.transform;
    return poses;
}

void Renderer::upload_poses(int seek) {
    upload_poses(resolved_poses(scene,seek,walker_poses(),knob_reader()));
}

void Renderer::upload_poses(std::span<const Mat> poses) {
    for (auto& blade:transfer_throws) {
        const int position=int(scene.house_power.supply(blade.panel));
        if (position==blade.last) continue;
        const float y=blade.center+position*.026f;
        const auto offset=blade.instance*sizeof(Instance)+offsetof(Instance,transform)+13*sizeof(float);
        if (inputs) inputs->buffers.update(PhongInputs::instances,offset,std::as_bytes(std::span(&y,1)));
        else {
            gl.BindBuffer(GL_ARRAY_BUFFER,instances_buffer);
            gl.BufferSubData(GL_ARRAY_BUFFER,offset,sizeof(y),&y);
        }
        blade.last=position;
    }
    for (auto& lamp:key_lamps) {
        const auto& led=scene.hal_indicators.at(lamp.source);
        GLint material=lamp.off;
        if (scene.map_machine && scene.map_machine->hal_active(led.key)) {
            const auto rgb=scene.map_machine->hal_rgb(led.key);
            if (std::ranges::max(rgb)>0.) material=led.slot;
            if (material==led.slot && rgb!=lamp.rgb) {
                std::array<float,3> radiance{};
                for (int i=0;i<3;++i) radiance[i]=float(rgb[i])*lamp_radiance[i];
                gl.ActiveTexture(GL_TEXTURE0);
                glBindTexture(GL_TEXTURE_2D,lamp_pbr);
                const auto start=led.slot*16+8;
                glTexSubImage2D(GL_TEXTURE_2D,0,start%256,start/256,3,1,GL_RED,GL_FLOAT,radiance.data());
                lamp.rgb=rgb;
            }
        }
        if (material==lamp.last) continue;
        const auto offset=lamp.instance*sizeof(Instance)+offsetof(Instance,material);
        if (inputs) inputs->buffers.update(PhongInputs::instances,offset,std::as_bytes(std::span(&material,1)));
        else {
            gl.BindBuffer(GL_ARRAY_BUFFER,instances_buffer);
            gl.BufferSubData(GL_ARRAY_BUFFER,offset,sizeof(material),&material);
        }
        lamp.last=material;
    }
    if (!inputs) {
        gl.BindBuffer(GL_TEXTURE_BUFFER,pose_buffer);
        gl.BufferSubData(GL_TEXTURE_BUFFER,0,poses.size()*sizeof(Mat),poses.data());
        return;
    }
    if (poses.size() != resident_poses.size()) throw std::runtime_error("Resident pose layout changed");
    for (std::size_t pos = 0; pos < poses.size();) {
        if (poses[pos] == resident_poses[pos]) { ++pos; continue; }
        const auto start = pos++;
        while (pos < poses.size() && poses[pos] != resident_poses[pos]) ++pos;
        const auto delta = std::span(poses).subspan(start,pos-start);
        inputs->buffers.update(PhongInputs::poses,start*sizeof(Mat),std::as_bytes(delta));
        pose_bytes_updated += delta.size_bytes();
        std::copy(delta.begin(),delta.end(),resident_poses.begin()+start);
    }
}

void Renderer::draw(int width, int height, bool changed, double exposure, GLuint output, bool filter_view,
                    bool camera_blur, const ViewRack::StillCamera* video_camera) {
    upload_sheet_meshes();
    sync_geometry_groups();
    if (scene.safety_mode()) select_mesh_detail(false);
    // The feed's own lane: the player's frame is lane 0.
    panel_settings = job_inputs && job_inputs->lanes
                   ? (*job_inputs->lanes)[std::size_t(std::clamp(live_feed,0,studio::machines::phong_lanes-1))]
                   : scene.map_machine ? scene.map_machine->phong_panel() : PhongPanelSettings{};
    exposure += panel_settings.exposure_trim;
    const auto* rack = scene.map_machine ? scene.map_machine->views() : nullptr;
    const bool sampled = job_inputs ? job_inputs->camera.sampled : rack && rack->sampled_visibility_enabled();
    const auto poses = sample_geometry && sampled && filter_view
        ? resolved_poses(scene,scene.map_machine->seek_turn(),walker_poses(),knob_reader()) : std::vector<Mat>{};
    const auto* plan = filter_view ? update_view(width,height,exposure,scene.lights.size(),poses,video_camera) : nullptr;
    prepare_displays();
    if (wall && inputs && (job_inputs ? job_inputs->routing.present != 0 : scene.map_machine && scene.map_machine->video_matrix())) {
        const auto frame = inputs->screen(MapMachine::projector_screen);
        gl.ActiveTexture(GL_TEXTURE17);
        glBindTexture(GL_TEXTURE_2D,frame.texture ? frame.texture : projector_slide);
        phong.integer("uWallLiveVideo",frame.texture != 0);
        projected_video = frame.sequence;
    }
    if (scene.lab_tv && inputs && (job_inputs ? job_inputs->routing.present != 0 : scene.map_machine && scene.map_machine->video_matrix())) {
        const auto frame = inputs->screen(MapMachine::lab_tv_screen);
        gl.ActiveTexture(GL_TEXTURE0+lab_tv_unit);
        glBindTexture(GL_TEXTURE_2D,frame.texture);
        phong.integer("uLabTvEnabled",frame.texture != 0);
        televised_video = frame.sequence;
    }
    if (scene.map_machine) for (int i = 0; i < 2; ++i) {
        if (!hdr_textures[i]) continue;
        const auto* frame = scene.map_machine->hdr_monitor(i);
        if (!frame || frame->revision == hdr_revisions[i]) continue;
        gl.ActiveTexture(GL_TEXTURE19+i);
        glBindTexture(GL_TEXTURE_2D,hdr_textures[i]);
        glTexSubImage2D(GL_TEXTURE_2D,0,0,0,frame->width,frame->height,GL_RGB,GL_UNSIGNED_BYTE,frame->pixels.data());
        hdr_revisions[i] = frame->revision;
    }
    const PhongView active_view = plan ? PhongView{plan->eye,plan->direction,plan->fov,plan->aspect,plan->exposure}
        : PhongView{scene.view_pose().eye,scene.view_pose().heading,scene.fov,double(width)/height,exposure};
    const auto shadows = prepare_live_shadows(changed,active_view);
    frame_filtered = plan && plan->from_filter;
    scene_occluded = frame_filtered ? plan->scene_occluded : 0;
    frame_has_camera = plan != nullptr;
    draw_frame(width,height,shadows,output,plan,active_view,camera_blur);
    if (!inputs && gpu_profile && scene.map_machine) scene.map_machine->phong_profile(profile_sample);
}

void Renderer::draw_recovery(int width, int height, bool changed, double exposure) {
    upload_sheet_meshes();
    sync_geometry_groups(false);
    select_mesh_detail(false);
    panel_settings = {};
    LiveShadows shadows;
    const bool direction_changed=sync_sun();
    shadows.sun = changed || std::exchange(mesh_changed,false) || direction_changed;
    shadows.lights = &scene.light_sources(studio_light_slots);
    frame_filtered = frame_has_camera = false;
    scene_occluded = 0;
    gl.UseProgram(phong.id);
    prepare_phong_display();
    draw_frame(width,height,shadows,0,nullptr,
               {scene.view_pose().eye,scene.view_pose().heading,scene.fov,double(width)/height,exposure},false,false);
    if (gpu_profile && scene.map_machine) scene.map_machine->phong_profile(profile_sample);
}

void Renderer::draw_sky(const PhongView& camera, bool linear) {
    const auto* texture = sky_radiance();
    const auto* sky = sky_state();
    if (!texture || !sky) return;
    if (!sky_program) {
        // One triangle over the screen; each pixel looks up its view direction's radiance in the texture, which
        // is in the sun's frame: rows by the elevation sine (mu = sign(t) t^2), columns by the azimuth from the
        // sun, 0 to 180 degrees. The display transform is the Phong shader's (exposure, ACES, sRGB).
        sky_program = std::make_unique<Program>(gl, R"(#version 430 core
out vec2 vNdc;
void main() {
    vec2 corner = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
    vNdc = corner * 2.0 - 1.0;
    gl_Position = vec4(vNdc, 1.0, 1.0);
})", R"(#version 430 core
in vec2 vNdc;
out vec4 FragColor;
uniform sampler2D uSky, uClouds;
uniform vec3 uRight, uUp, uForward, uSun, uSunDisk, uCloudSun, uCloudSky;
uniform vec3 uMoon, uMoonLight, uPole, uMeridian, uWest;
uniform float uExposure, uSunCos, uMoonSin, uSidereal, uPixel;
uniform bool uLinearOutput, uHasClouds;
uint hash(uvec3 v) {
    v = v * 1664525u + 1013904223u;
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    v ^= v >> 16u;
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    return v.x ^ v.y ^ v.z;
}
float unit_hash(uvec3 v, uint salt) { return float(hash(v + uvec3(salt, 2u * salt, 3u * salt)) >> 8u) / 16777216.0; }
// The stars: fixed on the celestial sphere (right ascension, declination), turned by the local sidereal angle.
// One possible star per cell of a 60-per-unit grid over the sphere (about 5400 stars), their magnitudes drawn so
// that the counts grow by about three times per magnitude down to 6.5, the eye's limit; each star's irradiance is
// the moon's light scaled by the magnitude difference (Sirius, -1.46, against the full moon's 0.25 lux, a factor
// of 4e-5), spread over the pixel by a Gaussian a pixel wide. Not a catalogue: these are not the real stars.
vec3 stars(vec3 d) {
    float dec = asin(clamp(dot(d, uPole), -1.0, 1.0));
    float hour = atan(dot(d, uWest), dot(d, uMeridian));
    float ra = uSidereal - hour;
    vec3 c = vec3(cos(dec) * cos(ra), cos(dec) * sin(ra), sin(dec));
    const float K = 60.0;
    vec3 cell = floor(c * K);
    vec3 total = vec3(0.0);
    for (int i = -1; i <= 1; ++i) for (int j = -1; j <= 1; ++j) for (int k = -1; k <= 1; ++k) {
        uvec3 id = uvec3(ivec3(cell) + ivec3(i, j, k) + ivec3(4096));
        if (unit_hash(id, 1u) > 0.12) continue;
        vec3 s = normalize((cell + vec3(i, j, k) + vec3(unit_hash(id, 2u), unit_hash(id, 3u), unit_hash(id, 4u))) / K);
        float magnitude = max(-1.46, 6.5 + log(max(unit_hash(id, 5u), 1e-6)) / (0.48 * 2.302585));
        float irradiance = 0.08 * 4e-5 * pow(10.0, -0.4 * (magnitude + 1.46));
        float t = unit_hash(id, 6u);
        vec3 tint = mix(vec3(0.75, 0.85, 1.15), vec3(1.15, 0.9, 0.7), t);
        float theta2 = dot(c - s, c - s);
        total += tint * irradiance * exp(-0.5 * theta2 / (uPixel * uPixel)) / (6.2831853 * uPixel * uPixel);
    }
    return total;
}
vec3 display(vec3 c) {
    vec3 lin = max(c, vec3(0.0)) * max(uExposure, 0.0);
    lin = clamp((lin * (2.51 * lin + 0.03)) / (lin * (2.43 * lin + 0.59) + 0.14), 0.0, 1.0);
    vec3 s1 = lin * 12.92;
    vec3 s2 = 1.055 * pow(lin, vec3(1.0 / 2.4)) - 0.055;
    return mix(s1, s2, step(vec3(0.0031308), lin));
}
void main() {
    vec3 d = normalize(uForward + vNdc.x * uRight + vNdc.y * uUp);
    float mu = clamp(d.y, -1.0, 1.0);
    float t = sign(mu) * sqrt(abs(mu));
    vec2 h = d.xz, s = uSun.xz;
    float hl = length(h), sl = length(s);
    float c = (hl > 1e-5 && sl > 1e-5) ? dot(h / hl, s / sl) : 1.0;
    vec3 radiance = texture(uSky, vec2(acos(clamp(c, -1.0, 1.0)) / 3.14159265, 0.5 * (t + 1.0))).rgb;
    radiance += uSunDisk * smoothstep(uSunCos - 2e-6, uSunCos + 2e-6, dot(d, uSun));
    if (mu > 0.0) {
        // Night: the stars (faded into the horizon's haze), and the moon's disc lit from the sun's side. The disc's
        // radiance spreads the moon's light (uMoonLight, a full moon's) over its solid angle, Lambertian: a full disc
        // averages it.
        radiance += stars(d) * smoothstep(0.0, 0.08, mu);
        vec3 off = d - uMoon * dot(d, uMoon);
        float r = length(off) / uMoonSin;
        if (dot(d, uMoon) > 0.0 && r < 1.0) {
            vec3 normal = (r > 0.0 ? off / length(off) * r : vec3(0.0)) - uMoon * sqrt(1.0 - r * r);
            radiance += uMoonLight * 1.5 * max(dot(normal, uSun), 0.0) * smoothstep(1.0, 0.97, r);
        }
    }
    if (uHasClouds && mu > 0.0) {
        // The cloud layer: rows by sqrt(mu), columns by the house-frame azimuth. It lets through its share of the
        // sky and the sun behind it, and adds the sun's and the sky's light it scatters toward the eye.
        vec3 cloud = texture(uClouds, vec2(atan(d.z, d.x) / 6.28318531, sqrt(mu))).rgb;
        radiance = radiance * cloud.b + cloud.r * uCloudSun + cloud.g * uCloudSky;
    }
    FragColor = uLinearOutput ? vec4(radiance, 1.0) : vec4(display(radiance), 1.0);
})");
        glGenTextures(1, &sky_texture);
        gl.ActiveTexture(GL_TEXTURE0 + sky_unit);
        glBindTexture(GL_TEXTURE_2D, sky_texture);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        glGenTextures(1, &cloud_texture);
        gl.ActiveTexture(GL_TEXTURE0 + cloud_unit);
        glBindTexture(GL_TEXTURE_2D, cloud_texture);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    }
    const auto* clouds = cloud_layer();
    gl.ActiveTexture(GL_TEXTURE0 + cloud_unit);
    glBindTexture(GL_TEXTURE_2D, cloud_texture);
    if (clouds && clouds->revision != cloud_revision) {
        using Texture = studio::machines::CloudTexture;
        // Its columns run from azimuth 0 (+x) round to 360 degrees; the lookup wraps (negative azimuths repeat).
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA32F, Texture::width, Texture::height, 0, GL_RGBA, GL_FLOAT, clouds->texel);
        cloud_revision = clouds->revision;
    }
    gl.ActiveTexture(GL_TEXTURE0 + sky_unit);
    glBindTexture(GL_TEXTURE_2D, sky_texture);
    if (texture->revision != sky_revision) {
        using Texture = studio::machines::SkyTexture;
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB32F, Texture::width, Texture::height, 0, GL_RGB, GL_FLOAT, texture->rgb);
        sky_revision = texture->revision;
    }
    // The camera's basis, as eye_view builds it, scaled to the frustum (the field of view is vertical).
    const Vec forward = unit(camera.direction), z = forward * -1.;
    const Vec right = unit(cross(Vec{0,1,0}, z)), up = cross(z, right);
    const double tangent = std::tan(camera.fov * std::numbers::pi / 360.);
    const auto& p = *sky_program;
    gl.UseProgram(p.id);
    const auto vec3 = [&](const char* name, const Vec& v) {
        gl.Uniform3f(p.location(name), float(v[0]), float(v[1]), float(v[2]));
    };
    p.integer("uSky", sky_unit);
    p.integer("uClouds", cloud_unit);
    p.integer("uHasClouds", clouds != nullptr);
    // The clouds are lit by the sun's light after the air (zero with the sun down) and the sky's light from above.
    const double sun_up = sky->sun[1] > 0. ? 1. : 0.;
    gl.Uniform3f(p.location("uCloudSun"), float(sky->light_color[0] * sun_up), float(sky->light_color[1] * sun_up),
                 float(sky->light_color[2] * sun_up));
    gl.Uniform3f(p.location("uCloudSky"), texture->irradiance_up[0], texture->irradiance_up[1], texture->irradiance_up[2]);
    // The moon: a full moon's light is the ephemeris's 0.08 (its moonlight on the ground), spread over the disc's
    // solid angle; through the air like the light when it is the lighting body (the sun down).
    constexpr double moon_radius = .259 * std::numbers::pi / 180.;
    const double moon_solid_angle = 2. * std::numbers::pi * (1. - std::cos(moon_radius));
    const bool moonlit = sky->sun[1] <= 0. && sky->moon[1] > 0.;
    gl.Uniform3f(p.location("uMoon"), float(sky->moon[0]), float(sky->moon[1]), float(sky->moon[2]));
    gl.Uniform3f(p.location("uMoonLight"), float(.08 / moon_solid_angle * (moonlit ? sky->light_color[0] : 1.)),
                 float(.08 / moon_solid_angle * (moonlit ? sky->light_color[1] : 1.)),
                 float(.08 / moon_solid_angle * (moonlit ? sky->light_color[2] : 1.)));
    p.scalar("uMoonSin", float(std::sin(moon_radius)));
    // The celestial frame in the house frame: north (bearing 0) is (sin h, 0, cos h) for the house's heading h; the
    // pole stands the latitude above it, the meridian's equator point 90 degrees below the pole, west to its right.
    const double h = sky->heading_deg * std::numbers::pi / 180., phi = sky->latitude_deg * std::numbers::pi / 180.;
    const Vec north{std::sin(h), 0., std::cos(h)}, zenith{0., 1., 0.}, west{std::cos(h), 0., -std::sin(h)};
    vec3("uPole", north * std::cos(phi) + zenith * std::sin(phi));
    vec3("uMeridian", north * -std::sin(phi) + zenith * std::cos(phi));
    vec3("uWest", west);
    p.scalar("uSidereal", float(sky->local_sidereal_deg * std::numbers::pi / 180.));
    GLint viewport[4]{};
    glGetIntegerv(GL_VIEWPORT, viewport);
    p.scalar("uPixel", float(2. * tangent / std::max(1, viewport[3])));
    vec3("uRight", right * (tangent * camera.aspect));
    vec3("uUp", up * tangent);
    vec3("uForward", forward);
    vec3("uSun", unit(Vec{sky->sun[0], sky->sun[1], sky->sun[2]}));
    gl.Uniform3f(p.location("uSunDisk"), texture->sun_disk[0], texture->sun_disk[1], texture->sun_disk[2]);
    p.scalar("uSunCos", float(std::cos(.2667 * std::numbers::pi / 180.)));
    p.scalar("uExposure", float(std::exp2(camera.exposure)));
    p.integer("uLinearOutput", linear);
    glDisable(GL_DEPTH_TEST);
    glDepthMask(GL_FALSE);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    glDepthMask(GL_TRUE);
    glEnable(GL_DEPTH_TEST);
}

void Renderer::draw_frame(int width, int height, const LiveShadows& shadows, GLuint output, const ViewRack::Plan* plan,
                          const PhongView& camera, bool camera_blur, bool use_filter) {
    const auto timing = gpu_profile ? gpu_profile->begin() : std::array<double,2>{-1.,-1.};
    gl.BindVertexArray(vao);
    glEnable(GL_DEPTH_TEST);
    const bool project_wall = shadows.projector;
    last_seek = shadows.seek;
    std::size_t view_index{};
    const auto* sky_light = sky_radiance();
    if (sky_light && (shadows.sun || !sky_shadow_ready)) {
        // The sky's top-down map: what has open sky above it. Redrawn with the sun's map (when the geometry or
        // the sun moved).
        if (!shadows.sun) upload_poses(shadows.seek);
        if (!sky_shadow) {
            glGenTextures(1,&sky_shadow);
            shadow_atlas(gl,sky_shadow,sky_shadow_unit,sky_shadow_size,1);
        }
        sky_matrix = orthographic_light(scene,{0.,-1.,0.});
        shadow_pass(sky_matrix,0,{},sky_shadow,sky_shadow_size);
        sky_shadow_ready = true;
    }
    if (shadows.sun) {
        upload_poses(shadows.seek);
        shadow_pass(sun,0,caster_mask(shadows.masks,view_index++));
        wall_shadow_ready = false;
    } else if (!scene.light_panel_poses.empty() || !scene.tone_segments.empty() ||
               !scene.inventory_parts.empty()) upload_poses(shadows.seek);
    if (shadows.wall) {
        shadow_pass(*wall,1,caster_mask(shadows.masks,view_index++));
        wall_shadow_ready = true;
    }
    const auto& live_lights = *shadows.lights;
    const auto fixed = wall ? 2 : 1;
    update_live_shadows(shadows,view_index);
    if (gpu_profile) gpu_profile->shadow_end();
    const bool optical = lens_pass && plan && plan->optics;
    const auto color_target = optical ? lens_pass->target(width,height) : output;
    gl.BindFramebuffer(GL_FRAMEBUFFER,preview_msaa.target(color_target,width,height,panel_settings.samples,
                                                         optical ? GL_RGBA32F : GL_RGBA8));
    glViewport(0, 0, width, height);
    glClearColor(.035f, .075f, .12f, 1);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    draw_sky(camera,optical);
    gl.UseProgram(phong.id);
    phong.integer("uLinearOutput",optical);
    phong.scalar("uExposure", float(std::exp2(camera.exposure)));
    phong.scalar("uPanelShadowRadius",float(panel_settings.shadow_radius));
    const auto filter_texel = float(panel_settings.shadow_radius)/fixed_shadow_size;
    gl.Uniform2f(phong.location("uShadowTexelSize"), filter_texel,filter_texel);
    if (wall) phong.integer("uShadowLightCount", project_wall ? 2 : 1);
    const Mat view = eye_view(camera.eye,camera.direction);
    phong.matrix("uMV", view);
    phong.matrix("uMVP", multiply(camera_projection(camera.aspect,camera.fov),view));
    const auto active_lights = upload_lights(view,project_wall,std::span(live_lights).first(fixed),
                                             std::span(live_lights).subspan(fixed));
    if (sky_light && sky_shadow_ready) {
        gl.ActiveTexture(GL_TEXTURE0+sky_shadow_unit);
        glBindTexture(GL_TEXTURE_2D_ARRAY,sky_shadow);
        phong.integer("uSkyLight",1);
        phong.integer("uSkyShadow",sky_shadow_unit);
        phong.matrix("uSkyShadowMatrix",sky_matrix);
        // World up in the view frame: the view matrix's second column.
        gl.Uniform3f(phong.location("uSkyUpView"),view[4],view[5],view[6]);
        // Under clouds: the sky's light that gets through, plus the sun's light the clouds scatter down (a thin
        // cloud across the sun keeps the outdoors bright and soft; a deep overcast dims it). The ground's light
        // from below follows the ground's own light: the direct sun through the clouds plus the light from above.
        std::array<double,3> up{},down{};
        const auto* clouds=cloud_layer();
        const auto* sky_now=sky_state();
        for (int c=0;c<3;++c) {
            up[c]=sky_light->irradiance_up[c];
            down[c]=sky_light->irradiance_down[c];
            if (!clouds || !sky_now) continue;
            const double sun_color=sky_now->sun[1]>0.?sky_now->light_color[c]:0.;
            const double cloudy=up[c]*clouds->sky_through+sun_color*clouds->sun_scattered;
            const double direct=sun_color*std::max(0.,sky_now->sun[1]);
            const double clear_ground=direct+up[c];
            if (clear_ground>0.) down[c]*=(direct*(1.-sky_now->cloud_cover)+cloudy)/clear_ground;
            up[c]=cloudy;
        }
        gl.Uniform3f(phong.location("uSkyIrradianceUp"),float(up[0]),float(up[1]),float(up[2]));
        gl.Uniform3f(phong.location("uSkyIrradianceDown"),float(down[0]),float(down[1]),float(down[2]));
        gl.Uniform2f(phong.location("uSkyShadowTexel"),1.f/sky_shadow_size,1.f/sky_shadow_size);
    }
    draw_materials(plan,prepare_glass(plan,camera.eye,camera.direction,{},use_filter));
    phong.integer("uSkyLight",0);
    preview_msaa.resolve(color_target,width,height,optical);
    if (optical) {
        lens_pass->expose(output,*plan->optics,camera.fov,camera.exposure,camera_blur);
        gl.UseProgram(phong.id);
        phong.integer("uLinearOutput",0);
    }
    if (gpu_profile) {
        gpu_profile->end();
        profile_sample = {timing[0],timing[1],submitted_triangles*.001,-1.,double(active_lights),-1.};
    }
}

bool Renderer::upload_light(const StillSettings* still) {
    const auto next = still ? (still->has_light ? std::optional(still->light) : std::nullopt) :
        scene.map_machine ? [&]{ const auto lit = lighting();
                                 return lit ? std::optional(lit->surface()) : std::nullopt; }() :
        scene.safety_mode() ? std::optional(LightSurface{.gain=0.f,.hull_amount=0.f}) : std::nullopt;
    if (!next || next == light_surface) return false;
    const bool changed = !light_surface || light_surface->hull != next->hull ||
                         light_surface->hull_amount != next->hull_amount;
    light_surface = next;
    const auto& hull = next->hull;
    gl.UseProgram(phong.id);
    gl.Uniform3f(phong.location("uLightHull"),float(hull[0]),float(hull[1]),float(hull[2]));
    phong.scalar("uLightHullAmount",next->hull_amount);
    phong.scalar("uThermalGain",next->gain);
    for (std::size_t i=0; i<next->temperature.size(); ++i)
        phong.scalar(("uLightTemperature["+std::to_string(i)+"]").c_str(),next->temperature[i]);
    if (changed) {
        gl.UseProgram(shadow.id);
        gl.Uniform3f(shadow.location("uLightHull"),float(hull[0]),float(hull[1]),float(hull[2]));
        shadow.scalar("uLightHullAmount",next->hull_amount);
    }
    return changed;
}

void Renderer::prepare_phong_display() {
    if (scene.phong_led < 0 || hold_profile_digits) return;
    const auto digits = job_inputs && job_inputs->lanes ? job_inputs->digits
                      : scene.map_machine ? scene.map_machine->phong_digits() : std::array<int,30>{};
    for (std::size_t i = 0; i < digits.size(); ++i) {
        const auto field = "uPhongDigits["+std::to_string(i)+"]";
        phong.integer(field.c_str(),digits[i]);
    }
}

void Renderer::prepare_displays() {
    gl.UseProgram(phong.id);
    if (scene.light_profile_screen) update_light_profiles();
    prepare_phong_display();
    if (scene.projection && scene.map_machine && scene.map_machine->blueprint()) update_blueprint();
    if (scene.monitor) {
        if (scene.monitor->roster) update_console();
        else {
            const auto pixel = scene.monitor->player_pixel(scene.walking());
            gl.Uniform2f(phong.location("uMonitorPlayer"), float(pixel[0]), float(pixel[1]));
        }
    }
}

std::size_t Renderer::upload_lights(const Mat& view, bool project_wall, std::span<const Light> fixed,
                                    std::span<const Light> mesh, bool captured_mix) {
    const auto xyz = [&](GLint location, const Vec& v) { gl.Uniform3f(location, float(v[0]), float(v[1]), float(v[2])); };
    xyz(phong.location("uStudioSunDirection"), direction(view, sun_direction() * -1));
    const auto count = fixed.size()+mesh.size();
    if (count > light_fields.size()) throw std::runtime_error("Studio Phong light batch exceeds the shader array");
    phong.integer("uNumLights",int(count));
    const auto lit = lighting();
    std::size_t active{};
    for (std::size_t i = 0; i < count; ++i) {
        const auto& light = i < fixed.size() ? fixed[i] : mesh[i-fixed.size()];
        auto mix = !captured_mix && scene.map_machine
            ? (lit ? lit->value(light.profile,light.group) : LightMixValue{})
            : LightMixValue{light.intensity_gain,light.priority,light.falloff};
        if (!captured_mix && scene.map_machine) mix.intensity *= light.intensity_gain;
        const auto& fields = light_fields[i];
        const auto power = wall && i == 1 && !project_wall ? 0.f : float(light.intensity);
        if (power > 0.f && mix.intensity > 0. && light.color != Vec{}) ++active;
        xyz(fields.position, point(view, light.position));
        xyz(fields.color, light.color * mix.intensity);
        xyz(fields.axis, direction(view, light.axis));
        gl.Uniform1f(fields.power,power);
        gl.Uniform2f(fields.cone, float(light.cone[0]), float(light.cone[1]));
        xyz(fields.world,light.position);
        gl.Uniform1f(fields.falloff,float(mix.falloff));
    }
    return active;
}

GLsizei Renderer::prepare_glass(const ViewRack::Plan* plan, const Vec& eye, const Vec& forward,
                               std::span<const Mat> poses, bool use_filter) {
    glass_triangles = 0;
    std::vector<std::pair<double, Draw>> keyed;
    keyed.reserve(glass.size());
    const auto* rack = use_filter && !job_inputs && scene.map_machine ? scene.map_machine->views() : nullptr;
    const auto groups = use_filter && job_inputs && job_inputs->camera.present
        ? std::span<const double>(job_inputs->camera.group_mask)
        : rack ? rack->geometry_group_mask() : std::span<const double>{};
    if (poses.empty()) poses = walker_poses();
    for (const auto& [command, p] : glass) {
        if (!groups.empty() && !groups[p->source]) continue;
        if (plan && !plan->visible[p->source]) continue;
        glass_triangles += command.count/3;
        const Vec center = point(poses[p->pose], point(p->transform, p->center));
        keyed.emplace_back(dot(center-eye, forward), command);
    }
    std::stable_sort(keyed.begin(), keyed.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    std::vector<Draw> sorted;
    sorted.reserve(keyed.size());
    for (const auto& key : keyed) sorted.push_back(key.second);
    gl.BindBuffer(GL_DRAW_INDIRECT_BUFFER, glass_draws);
    gl.BufferData(GL_DRAW_INDIRECT_BUFFER, sorted.size()*sizeof(Draw), sorted.data(), GL_STREAM_DRAW);
    return GLsizei(sorted.size());
}

void Renderer::draw_materials(const ViewRack::Plan* plan, GLsizei glass_count) {
    const auto& color_draws = plan ? visible : opaque;
    submitted_triangles = glass_triangles;
    for (const auto& command : color_draws) submitted_triangles += std::size_t(command.count/3)*command.instances;
    gl.BindBuffer(GL_DRAW_INDIRECT_BUFFER, plan ? visible_draws : draws);
    phong.integer("uEnableEmissionDirect", 1);
    gl.MultiDrawArraysIndirect(GL_TRIANGLES, nullptr, GLsizei(color_draws.size()), 0);
    phong.integer("uEnableEmissionDirect", 0);
    if (!glass_count) return;
    gl.BindBuffer(GL_DRAW_INDIRECT_BUFFER, glass_draws);
    glEnable(GL_BLEND);
    glBlendFunc(GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
    glDepthMask(GL_FALSE);
    gl.MultiDrawArraysIndirect(GL_TRIANGLES, nullptr, glass_count, 0);
    glDepthMask(GL_TRUE);
    glDisable(GL_BLEND);
}

std::string gpu_name() {
    // Through SDL's loader, like every other GL call here: the libGL symbol can belong to a different
    // dispatch (GLX) than the context SDL made (EGL), and then reads null.
    using GetString = const GLubyte* (APIENTRY*)(GLenum);
    const auto get = reinterpret_cast<GetString>(SDL_GL_GetProcAddress("glGetString"));
    const auto* name = get ? get(GL_RENDERER) : nullptr;   // null when no GL context is current on this thread
    return name ? reinterpret_cast<const char*>(name) : std::string("(no current GL context)");
}

namespace {
struct HdrBuffers {
    const Gl& gl;
    enum Texture { fixed_shadow, exposure, depth, count };
    GLuint textures[count]{}, target{}, readback{};
    std::vector<GLuint> point_shadows;
    explicit HdrBuffers(const Gl& api) : gl(api) {
        glGenTextures(count, textures);
        gl.GenFramebuffers(1, &target);
        gl.GenBuffers(1,&readback);
    }
    ~HdrBuffers() {
        glDeleteTextures(count, textures);
        glDeleteTextures(GLsizei(point_shadows.size()),point_shadows.data());
        gl.DeleteBuffers(1,&readback);
        const auto remove = reinterpret_cast<PFNGLDELETEFRAMEBUFFERSPROC>(SDL_GL_GetProcAddress("glDeleteFramebuffers"));
        remove(1, &target);
    }
    void atlas(Texture index, int size, int layers) {
        shadow_atlas(gl,textures[index],9,size,layers);
    }
    void tiles(int width, int height) {
        gl.BindBuffer(GL_SHADER_STORAGE_BUFFER,readback);
        gl.BufferData(GL_SHADER_STORAGE_BUFFER,std::size_t(width)*height*4*sizeof(float),nullptr,GL_STREAM_READ);
        gl.ActiveTexture(GL_TEXTURE15);
        gl.BindFramebuffer(GL_FRAMEBUFFER,target);
        glBindTexture(GL_TEXTURE_2D,textures[exposure]);
        glTexImage2D(GL_TEXTURE_2D,0,GL_RGBA32F,width,height,0,GL_RGBA,GL_FLOAT,nullptr);
        glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MIN_FILTER,GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MAG_FILTER,GL_NEAREST);
        gl.FramebufferTexture2D(GL_FRAMEBUFFER,GL_COLOR_ATTACHMENT0,GL_TEXTURE_2D,textures[exposure],0);
        glBindTexture(GL_TEXTURE_2D,textures[depth]);
        glTexImage2D(GL_TEXTURE_2D,0,GL_DEPTH_COMPONENT24,width,height,0,GL_DEPTH_COMPONENT,GL_UNSIGNED_INT,nullptr);
        gl.FramebufferTexture2D(GL_FRAMEBUFFER,GL_DEPTH_ATTACHMENT,GL_TEXTURE_2D,textures[depth],0);
        if (gl.CheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE)
            throw std::runtime_error("Studio HDR tile framebuffer is incomplete");
    }
};

Mat tile_projection(const StudioHdrCapture& request, const ViewRack::Exposure& tile, const Mat& full) {
    // Same sensor sub-frustum as Studio's tileCamera, using top-left tile coordinates.
    const int bottom = request.height-tile.y-tile.height;
    Mat crop = identity;
    crop[0] = float(request.width)/tile.width;
    crop[5] = float(request.height)/tile.height;
    crop[12] = float(request.width-2*tile.x-tile.width)/tile.width;
    crop[13] = float(request.height-2*bottom-tile.height)/tile.height;
    return multiply(crop, full);
}

void save_hdr(const StudioHdrCapture& request, const std::vector<float>& rgb, std::vector<uint8_t> pixels) {
    auto linear = request.output;
    linear.replace_extension(".pfm");
    std::ofstream out(linear, std::ios::binary);
    out << "PF\n" << request.width << ' ' << request.height << "\n-1.0\n";
    for (int y = request.height-1; y >= 0; --y)
        out.write(reinterpret_cast<const char*>(rgb.data()+std::size_t(y)*request.width*3),
                  std::streamsize(request.width)*3*sizeof(float));
    if (!out) throw std::runtime_error("Cannot write the Camera's linear PFM");
    std::unique_ptr<SDL_Surface, decltype(&SDL_DestroySurface)> image(
        SDL_CreateSurfaceFrom(request.width,request.height,SDL_PIXELFORMAT_RGB24,pixels.data(),request.width*3),
        SDL_DestroySurface);
    const auto filename = request.output.u8string();
    if (!image || !SDL_SaveBMP(image.get(), reinterpret_cast<const char*>(filename.c_str())))
        throw std::runtime_error(std::string("Cannot save the Camera's display image: ") + SDL_GetError());
}
} // namespace

// An offline capture drawn by the shell itself: the house frame between attempts answers the Camera's orders.
static CaptureTimings capture_still(Renderer& renderer, const StudioHdrCapture& shot,
                                    CapturePath path = CapturePath::configured, CaptureReference* reference = nullptr) {
    for (int attempt = 0;; ++attempt) {
        try {
            return renderer.hdr(shot,path,reference);
        } catch (const CapturePending&) {
            if (attempt >= 12) throw std::runtime_error("Player Camera did not schedule the capture");
            renderer.scene.map_machine->idle(0.);
        }
    }
}

CaptureTimings Renderer::hdr(const StudioHdrCapture& request, CapturePath path, CaptureReference* reference) {
    auto* camera = scene.map_machine ? scene.map_machine->views() : nullptr;
    if (!camera || !lens_pass || phong.location("uCapturePass") < 0)
        throw std::runtime_error("This property package needs the installed HDR Player Camera and Studio shader");
    if (request.width < 1 || request.height < 1 || request.width > 16384 || request.height > 16384 ||
        std::uint64_t(request.width)*request.height > 100'000'000 || request.tile < 1 || request.tile > 4096 ||
        !std::isfinite(request.exposure) || std::abs(request.exposure) > 20 || request.output.extension() != ".bmp")
        throw std::runtime_error("Invalid HDR sensor, tile, EV or .bmp output");
    if (request.check_tiles && (request.width > 4096 || request.height > 4096))
        throw std::runtime_error("Tile comparison requires a sensor up to 4096 pixels per side");
    if (!request.output.parent_path().empty()) std::filesystem::create_directories(request.output.parent_path());
    const auto beginning = SDL_GetTicksNS();
    std::optional<StillInput> still;
    ViewRack::StillCamera still_camera{};
    if (!request.still_input.empty()) {
        still.emplace().load(request.still_input,scene,*camera);
        const auto& settings = still->settings;
        still_camera = {settings.eye,settings.direction,settings.fov,
                        settings.optical ? std::optional(settings.optics) : std::nullopt};
        camera->adjust_detail(settings.high_detail ? 1 : -1);
        for (std::size_t group=0; group<still->groups.size(); ++group)
            if (camera->geometry_group_enabled(group) != bool(still->groups[group])) camera->toggle_geometry_group(group);
    }
    upload_sheet_meshes(still ? &*still : nullptr);
    sync_geometry_groups();
    const auto shot_panel = still ? still->settings.panel : scene.map_machine->phong_panel();
    const bool benchmark = reference != nullptr;
    const bool rack_hdr = (request.rack_output || path != CapturePath::sdl) && scene.map_machine->has_hdr();
    if ((request.rack_output || (benchmark && path != CapturePath::sdl)) && !rack_hdr)
        throw std::runtime_error("This capture requires the placed HDR normalization board");
    const auto lit = lighting();
    const auto budget = still ? still->settings.budget : lit ? lit->budget() : LightBudget{};
    const int fixed = wall ? 2 : 1;
    const int point_slots = studio_light_slots-fixed;
    auto selected = scene.light_sources(std::min(budget.lights,budget.exposures*point_slots));
    if (still && !still->light_mix.empty() && still->light_mix.size() != selected.size())
        throw std::runtime_error("Still lighting controls differ from the saved light plan");
    for (std::size_t i=0; i<selected.size(); ++i) {
        auto& source = selected[i];
        const auto mix = still && !still->light_mix.empty() ? still->light_mix[i] :
            (lit ? lit->value(source.profile,source.group) : LightMixValue{});
        source.intensity_gain = mix.intensity *
            (still && !still->light_mix.empty() ? 1. : source.intensity_gain);
        source.priority = mix.priority;
        source.falloff = mix.falloff;
    }
    std::stable_sort(selected.begin()+fixed,selected.end(),
                     [](const auto& a,const auto& b) { return a.priority > b.priority; });
    if (benchmark) std::fprintf(stderr,"Render benchmark path %d: %zu lights on %s\n",
                                int(path),selected.size(),gpu_name().c_str());
    const std::span lights(selected);
    const auto fixed_lights = lights.first(fixed);
    const auto ev = request.exposure+(request.rack_output || (!rack_hdr && !benchmark) ? shot_panel.exposure_trim : 0.);
    const auto* plan = update_view(request.width,request.height,ev,lights.size(),{},still ? &still_camera : nullptr);
    const bool project_wall = wall && (still ? still->settings.projector : scene.map_machine->blueprint()->wall_enabled());
    if (plan->linear_passes.size() != lights.size()) throw std::runtime_error("Incomplete Camera light plan");
    for (std::size_t i = 0; i < plan->linear_passes.size(); ++i)
        if (plan->linear_passes[i] != i) throw std::runtime_error("Camera light plan repeated or omitted a source");

    if (!accumulate) accumulate = std::make_unique<Program>(gl,
        "#version 430 core\nlayout(local_size_x=16,local_size_y=16) in;"
        "uniform sampler2D uTile; uniform ivec2 uExtent; uniform bool uFirst;"
        "layout(std430,binding=0) buffer TilePixels { vec4 pixels[]; };"
        "void main(){ivec2 p=ivec2(gl_GlobalInvocationID.xy);if(any(greaterThanEqual(p,uExtent)))return;"
        "int i=p.y*uExtent.x+p.x;vec4 colour=texelFetch(uTile,p,0);pixels[i]=uFirst?colour:pixels[i]+colour;}");
    HdrBuffers buffers(gl);
    struct RestorePreview {
        Renderer& renderer;
        ~RestorePreview() {
            const auto& gl = renderer.gl;
            gl.ActiveTexture(GL_TEXTURE9);
            glBindTexture(GL_TEXTURE_2D_ARRAY,renderer.shadow_texture);
            gl.UseProgram(renderer.phong.id);
            renderer.phong.integer("uCapturePass",0);
            renderer.phong.integer("uLinearOutput",0);
            gl.BindFramebuffer(GL_FRAMEBUFFER,renderer.fbo);
            gl.FramebufferTextureLayer(GL_FRAMEBUFFER,GL_DEPTH_ATTACHMENT,renderer.shadow_texture,0,0);
            gl.BindFramebuffer(GL_FRAMEBUFFER,0);
            glDepthMask(GL_TRUE);
            glDisable(GL_BLEND);
        }
    } restore{*this};
    const int point_faces = 6*(int(lights.size())-fixed);
    // Align shadow atlas windows to Camera's exposure groups. Every window
    // fits the existing Phong uniforms and keeps its shadows for every tile.
    const int group_size = (int(lights.size())+budget.exposures-1)/budget.exposures;
    const int window = point_slots/group_size*group_size;
    const int windows = (int(lights.size())+window-1)/window;
    const auto points = [&](int index) {
        const int begin = std::max(index*window,fixed);
        const int end = std::min((index+1)*window,int(lights.size()));
        return lights.subspan(begin,end-begin);
    };
    buffers.atlas(HdrBuffers::fixed_shadow, fixed_shadow_size, fixed);
    buffers.point_shadows.resize(windows);
    glGenTextures(windows,buffers.point_shadows.data());
    for (int index=0; index<windows; ++index)
        if (!points(index).empty())
            shadow_atlas(gl,buffers.point_shadows[index],24,mesh_shadow_size,int(6*points(index).size()));
    upload_light(still ? &still->settings : nullptr);
    if (still) upload_poses(still->poses);
    else upload_poses(scene.map_machine->seek_turn());
    glEnable(GL_DEPTH_TEST);
    const double point_far = point_shadow_far();
    std::vector<Mat> shadow_views{sun};
    if (wall) shadow_views.push_back(*wall);
    append_point_shadow_views(shadow_views,lights.subspan(fixed));
    const auto masks = camera->shadow_casters(shadow_views,still.has_value());
    {
        // Every order goes to the Camera before any pass is drawn, so one house tick answers them all.
        const auto none = [](const ViewRack::Exposure&) {};
        const int whole = std::max(request.width,request.height);
        bool scheduled = camera->capture(request.width,request.height,request.tile,none,budget.exposures) > 0;
        if (request.check_tiles) {
            scheduled = camera->capture(request.width,request.height,whole,none,budget.exposures) > 0 && scheduled;
            if (lights.size() > std::size_t(budget.exposures))
                scheduled = camera->capture(request.width,request.height,whole,none,int(lights.size())) > 0 && scheduled;
        }
        // A still waits for the Filter's masks for its own light matrices; a few ticks on, the Desk masks serve.
        const bool masked = !still || camera->shadow_filtered() || still_shadow_waits_ >= 4;
        if (!scheduled || !masked) {
            ++still_shadow_waits_;
            throw CapturePending{};
        }
        still_shadow_waits_ = 0;
    }
    const auto cast = [&](const PhongView&) {
        shadow_pass(sun,0,caster_mask(masks,0),buffers.textures[HdrBuffers::fixed_shadow],fixed_shadow_size);
        if (wall) shadow_pass(*wall,1,caster_mask(masks,1),buffers.textures[HdrBuffers::fixed_shadow],fixed_shadow_size);
        std::size_t view_index = fixed;
        for (int index=0; index<windows; ++index) {
            for (int face=0; face<int(6*points(index).size()); ++face,++view_index)
                shadow_pass(shadow_views[view_index],face,caster_mask(masks,view_index),
                            buffers.point_shadows[index],mesh_shadow_size);
        }
    };
    const auto dispatch = [&](const std::function<void(const PhongView&)>& draw) {
        draw({plan->eye,plan->direction,plan->fov,plan->aspect,plan->exposure});
    };
    dispatch(cast);
    glFinish();
    std::fprintf(stderr,"Phong capture: %d shadow faces prepared\n",fixed+point_faces);
    const auto shadow_end = SDL_GetTicksNS();
    if (const auto error = glGetError(); error != GL_NO_ERROR)
        throw std::runtime_error("Studio HDR shadow atlas error " + std::to_string(error));
    const auto view = eye_view(plan->eye,plan->direction);
    const auto glass_count = prepare_glass(plan,plan->eye,plan->direction,
                                           still ? std::span<const Mat>(still->poses) : std::span<const Mat>{});
    gl.UseProgram(phong.id);
    phong.matrix("uMV",view);
    phong.integer("uLinearOutput",1);
    phong.scalar("uExposure",1);
    phong.integer("uCaptureFixedCount",fixed);
    phong.matrix("uCaptureShadowMatrices[0]",sun);
    if (wall) phong.matrix("uCaptureShadowMatrices[1]",*wall);
    gl.Uniform2f(phong.location("uCaptureShadowPlanes"),float(point_near),float(point_far));
    gl.Uniform2f(phong.location("uCaptureShadowTexel"),1.f/fixed_shadow_size,1.f/mesh_shadow_size);
    gl.ActiveTexture(GL_TEXTURE23);
    glBindTexture(GL_TEXTURE_2D_ARRAY,buffers.textures[HdrBuffers::fixed_shadow]);
    gl.ActiveTexture(GL_TEXTURE24);
    glBindTexture(GL_TEXTURE_2D_ARRAY,buffers.textures[HdrBuffers::fixed_shadow]);
    phong.scalar("uPanelShadowRadius",float(shot_panel.shadow_radius));
    if (scene.projection) update_blueprint();
    if (scene.monitor && scene.monitor->roster) update_console();
    const auto expose = [&](int tile_size, std::vector<float>& linear, bool point_shadows = true,
                            std::vector<float>* depth = nullptr, int exposure_limit = 0) {
        const auto tile_width = std::min(tile_size,request.width), tile_height = std::min(tile_size,request.height);
        if (benchmark) std::fputs("Render benchmark: preparing tile buffers\n",stderr);
        buffers.tiles(tile_width,tile_height);
        const auto target = sensor_msaa.target(buffers.target,tile_width,tile_height,shot_panel.samples,GL_RGBA32F);
        std::vector<float> readback(std::size_t(std::min(tile_size,request.width))*std::min(tile_size,request.height)*4);
        std::vector<float> depth_tile(depth ? readback.size()/4 : 0);
        std::vector<ViewRack::Exposure> schedule;
        camera->capture(request.width,request.height,tile_size,[&](const ViewRack::Exposure& sample) {
            schedule.push_back(sample);
        },exposure_limit ? exposure_limit : budget.exposures);
        if (benchmark) std::fprintf(stderr,"Render benchmark: scheduled %zu exposures\n",schedule.size());
        int loaded_window = -1;
        const auto shade = [&](const ViewRack::Exposure& sample, const Mat& sensor) {
            const int light = sample.light;
            gl.BindFramebuffer(GL_FRAMEBUFFER,target);
            glViewport(0,0,sample.width,sample.height);
            glEnable(GL_DEPTH_TEST);
            glDepthMask(GL_TRUE);
            glDisable(GL_BLEND);
            glClearColor(0,0,0,0);
            glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
            gl.UseProgram(phong.id);
            const int index = light < 0 ? 0 : light/window;
            if (light >= 0 && loaded_window != index) {
                upload_lights(view,project_wall,fixed_lights,points(index),true);
                gl.ActiveTexture(GL_TEXTURE24);
                glBindTexture(GL_TEXTURE_2D_ARRAY,points(index).empty() ? buffers.textures[HdrBuffers::fixed_shadow]
                                                                      : buffers.point_shadows[index]);
                loaded_window = index;
            }
            const int local = index == 0 ? light : light-index*window+fixed;
            phong.integer("uCapturePass",light < 0 ? -1 : local+1);
            phong.integer("uCaptureCount",sample.light_count);
            phong.integer("uCapturePointShadows",point_shadows);
            phong.matrix("uMVP",tile_projection(request,sample,sensor));
            draw_materials(plan,glass_count);
            sensor_msaa.resolve(buffers.target,sample.width,sample.height,depth != nullptr);

            gl.BindFramebuffer(GL_FRAMEBUFFER,0);
            gl.MemoryBarrier(GL_FRAMEBUFFER_BARRIER_BIT | GL_TEXTURE_FETCH_BARRIER_BIT);
            gl.UseProgram(accumulate->id);
            accumulate->integer("uTile",15);
            accumulate->integer("uFirst",light < 0);
            gl.Uniform2i(accumulate->location("uExtent"),sample.width,sample.height);
            gl.ActiveTexture(GL_TEXTURE15);
            glBindTexture(GL_TEXTURE_2D,buffers.textures[HdrBuffers::exposure]);
            gl.BindBufferBase(GL_SHADER_STORAGE_BUFFER,0,buffers.readback);
            gl.DispatchCompute((sample.width+15)/16,(sample.height+15)/16,1);
            gl.MemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
        };
        for (auto first = schedule.begin(); first != schedule.end();) {
            const auto last = std::find_if(first,schedule.end(),[](const auto& pass) { return pass.last; });
            if (last == schedule.end()) throw std::runtime_error("Player Camera left an HDR tile incomplete");
            const auto render_tile = [&](const PhongView& camera_view) {
                const auto sensor = multiply(camera_projection(camera_view.aspect,camera_view.fov),
                                             eye_view(camera_view.eye,camera_view.direction));
                for (auto pass = first; pass != last+1; ++pass) shade(*pass,sensor);
            };
            if (benchmark && first == schedule.begin()) std::fputs("Render benchmark: drawing first tile\n",stderr);
            dispatch(render_tile);
            const auto& sample = *last;
            // Stage the float tile through the same context's storage buffer.
            // Float framebuffer glReadPixels can stall the AMD Windows driver.
            gl.MemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
            gl.BindBuffer(GL_SHADER_STORAGE_BUFFER,buffers.readback);
            gl.GetBufferSubData(GL_SHADER_STORAGE_BUFFER,0,std::size_t(sample.width)*sample.height*4*sizeof(float),readback.data());
            if (benchmark && first == schedule.begin()) std::fputs("Render benchmark: read first tile\n",stderr);
            if (depth) {
                // Depth is shared by the light schedule and read once after the tile has finished.
                gl.BindFramebuffer(GL_FRAMEBUFFER,buffers.target);
                glReadPixels(0,0,sample.width,sample.height,GL_DEPTH_COMPONENT,GL_FLOAT,depth_tile.data());
                gl.BindFramebuffer(GL_FRAMEBUFFER,0);
            }
            if (const auto error = glGetError(); error != GL_NO_ERROR)
                throw std::runtime_error("Studio HDR tile error " + std::to_string(error));
            for (int y = 0; y < sample.height; ++y) {
                auto* destination = linear.data() + (std::size_t(sample.y+sample.height-1-y)*request.width+sample.x)*3;
                const auto* source = readback.data()+std::size_t(y)*sample.width*4;
                for (int x = 0; x < sample.width; ++x) std::copy_n(source+4*x,3,destination+3*x);
                if (depth) {
                    auto* output_depth = depth->data()+std::size_t(sample.y+sample.height-1-y)*request.width+sample.x;
                    std::copy_n(depth_tile.data()+std::size_t(y)*sample.width,sample.width,output_depth);
                }
            }
            first = last+1;
        }
        return schedule.size();
    };
    std::vector<float> linear(std::size_t(request.width)*request.height*3);
    const bool optical = plan->optics && lens_pass && lens_pass->can_resolve_linear();
    std::vector<float> depth(optical ? linear.size()/3 : 0);
    const auto passes = expose(request.tile,linear,true,optical ? &depth : nullptr);
    std::fprintf(stderr,"Phong capture: %zu linear passes completed\n",passes);
    const auto cpu_peak = [&] {
        float peak = 0.;
        for (const float sample : linear) {
            if (!std::isfinite(sample)) throw std::runtime_error("Studio Camera HDR image contains a nonfinite sample");
            peak = std::max(peak,sample);
        }
        return peak;
    };
    double tile_rms = 0;
    double group_rms = 0;
    std::size_t masked_samples = 0;
    if (request.check_tiles) {
        std::vector<float> single(linear.size());
        expose(std::max(request.width,request.height),single);
        double error = 0;
        for (std::size_t i = 0; i < linear.size(); ++i) {
            const double difference = double(single[i])-linear[i];
            error += difference*difference;
        }
        tile_rms = std::sqrt(error/linear.size());
        if (!std::isfinite(tile_rms) || tile_rms > .002*std::max(double(cpu_peak()),1.))
            throw std::runtime_error("Tiled HDR differs from the single-tile sensor render: RMS " + std::to_string(tile_rms));
        if (lights.size() > std::size_t(budget.exposures)) {
            expose(std::max(request.width,request.height),single,true,nullptr,int(lights.size()));
            double squared = 0.;
            for (std::size_t i = 0; i < linear.size(); ++i) {
                const double difference = single[i]-linear[i];
                squared += difference*difference;
            }
            group_rms = std::sqrt(squared/linear.size());
            if (!std::isfinite(group_rms) || group_rms > .002*std::max(double(cpu_peak()),1.))
                throw std::runtime_error("Grouped light exposures differ from the one-light exposure result");
        }
        expose(std::max(request.width,request.height),single,false);
        for (std::size_t i = 0; i < linear.size(); ++i)
            if (single[i]-linear[i] > .001) ++masked_samples;
        if (point_faces && !masked_samples) throw std::runtime_error("The Camera check view showed no point-light shadows");
    }
    if (optical) {
        constexpr int halo = 64;
        const double sensor_peak = cpu_peak();
        const int edge = request.tile;
        std::vector<float> film(linear.size()), color_tile, depth_tile;
        std::vector<float> readback(std::size_t(std::min(edge,request.width))*std::min(edge,request.height)*4);
        buffers.tiles(std::min(edge,request.width),std::min(edge,request.height));
        gl.BindVertexArray(vao);
        for (int y = 0; y < request.height; y += edge) for (int x = 0; x < request.width; x += edge) {
            const int width = std::min(edge,request.width-x), height = std::min(edge,request.height-y);
            const int left = std::max(0,x-halo), bottom = std::max(0,y-halo);
            const int padded_width = std::min(request.width,x+width+halo)-left;
            const int padded_height = std::min(request.height,y+height+halo)-bottom;
            color_tile.resize(std::size_t(padded_width)*padded_height*3);
            depth_tile.resize(std::size_t(padded_width)*padded_height);
            for (int row = 0; row < padded_height; ++row) {
                const auto origin = std::size_t(request.height-1-bottom-row)*request.width+left;
                std::copy_n(linear.data()+origin*3,padded_width*3,color_tile.data()+std::size_t(row)*padded_width*3);
                std::copy_n(depth.data()+origin,padded_width,depth_tile.data()+std::size_t(row)*padded_width);
            }
            lens_pass->upload(color_tile,depth_tile,padded_width,padded_height);
            lens_pass->expose(buffers.target,*plan->optics,plan->fov,0.,true,
                             CameraLensPass::SensorTile{request.width,request.height,left,bottom,x,y,width,height});
            gl.BindFramebuffer(GL_FRAMEBUFFER,0);
            gl.MemoryBarrier(GL_FRAMEBUFFER_BARRIER_BIT | GL_TEXTURE_FETCH_BARRIER_BIT);
            gl.UseProgram(accumulate->id);
            accumulate->integer("uTile",15);
            accumulate->integer("uFirst",1);
            gl.Uniform2i(accumulate->location("uExtent"),width,height);
            gl.ActiveTexture(GL_TEXTURE15);
            glBindTexture(GL_TEXTURE_2D,buffers.textures[HdrBuffers::exposure]);
            gl.BindBufferBase(GL_SHADER_STORAGE_BUFFER,0,buffers.readback);
            gl.DispatchCompute((width+15)/16,(height+15)/16,1);
            gl.MemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
            gl.GetBufferSubData(GL_SHADER_STORAGE_BUFFER,0,std::size_t(width)*height*4*sizeof(float),readback.data());
            if (const auto error = glGetError(); error != GL_NO_ERROR)
                throw std::runtime_error("Studio lens tile error " + std::to_string(error));
            for (int row = 0; row < height; ++row) {
                auto* destination = film.data()+(std::size_t(request.height-1-y-row)*request.width+x)*3;
                for (int column = 0; column < width; ++column)
                    std::copy_n(readback.data()+(std::size_t(row)*width+column)*4,3,destination+column*3);
            }
        }
        linear.swap(film);
        if (sensor_peak > 0. && cpu_peak() <= 0.)
            throw std::runtime_error("Studio lens pass dropped a lit sensor image");
    }
    const auto resolve_start = SDL_GetTicksNS();
    const auto peak = cpu_peak();
    StillNormalization response{};
    if (still) response = normalize_still(request,linear,peak,plan->exposure);
    else if (rack_hdr) response.result = scene.map_machine->run_hdr(linear,request.width,request.height,plan->exposure,peak);
    else response.result = {peak,0.};
    const auto& hdr = response.result;
    const double maximum = hdr.peak;
    const double normalization = rack_hdr ? hdr.scale : std::exp2(plan->exposure)/std::max(maximum,1.);
    std::vector<std::uint8_t> pixels(linear.size());
    const int tile_width = std::min(request.tile,request.width), tile_height = std::min(request.tile,request.height);
    buffers.tiles(tile_width,tile_height);
    std::vector<float> film(std::size_t(tile_width)*tile_height*3);
    std::vector<std::uint8_t> display(film.size());
    const ViewRack::Optics display_optics{.focus_m=1.,.film_irradiance=1.};
    GLint pack_alignment{};
    glGetIntegerv(GL_PACK_ALIGNMENT,&pack_alignment);
    glPixelStorei(GL_PACK_ALIGNMENT,1);
    gl.BindVertexArray(vao);
    for (int y=0; y<request.height; y+=tile_height) for (int x=0; x<request.width; x+=tile_width) {
        const int width = std::min(tile_width,request.width-x), height = std::min(tile_height,request.height-y);
        for (int row=0; row<height; ++row) {
            const auto offset = (std::size_t(y+height-1-row)*request.width+x)*3;
            std::copy_n(linear.data()+offset,std::size_t(width)*3,film.data()+std::size_t(row)*width*3);
        }
        lens_pass->upload(film,{},width,height);
        lens_pass->expose(buffers.target,display_optics,plan->fov,std::log2(normalization),false);
        glReadPixels(0,0,width,height,GL_RGB,GL_UNSIGNED_BYTE,display.data());
        for (int row=0; row<height; ++row) {
            const auto offset = (std::size_t(y+height-1-row)*request.width+x)*3;
            std::copy_n(display.data()+std::size_t(row)*width*3,std::size_t(width)*3,pixels.data()+offset);
        }
    }
    glPixelStorei(GL_PACK_ALIGNMENT,pack_alignment);
    if (const auto error = glGetError(); error != GL_NO_ERROR)
        throw std::runtime_error("Studio GPU display resolve error " + std::to_string(error));
    const auto resolve_end = SDL_GetTicksNS();
    const CaptureTimings timing{double(shadow_end-beginning)*1e-9, double(resolve_start-shadow_end)*1e-9,
        double(resolve_end-resolve_start)*1e-9,double(resolve_end-beginning)*1e-9};
    if (benchmark) {
        if (reference->linear.empty()) *reference = {std::move(linear),std::move(pixels)};
        else if (reference->linear != linear || reference->display != pixels)
            throw std::runtime_error("The render benchmark paths produced different pixels");
        return timing;
    }
    save_hdr(request,linear,std::move(pixels));
    auto receipt = request.output;
    receipt.replace_extension(".txt");
    std::ofstream report(receipt);
    report << std::setprecision(10) << "Player Camera HDR " << request.width << 'x' << request.height
           << ", tile edge " << request.tile << ", GPU " << gpu_name() << '\n'
           << "Camera revision " << camera->revision() << ", Walk / Collide override revision " << camera->override_revision() << '\n'
           << "Lights " << plan->linear_passes.size() << ", caster faces " << fixed+point_faces
           << ", light and intrinsic-emission passes across tiles " << passes << '\n'
           << "Mesh emitters " << lights.size()-fixed << " of " << scene.lights.size()-fixed
           << ", Phong shadow batches " << windows << '\n'
           << "Light source limit " << budget.lights << ", light exposure limit per tile " << budget.exposures << '\n'
           << "Scene-linear peak " << maximum << ", one normalization " << normalization
           << ", camera EV " << plan->exposure << '\n'
           << "Normalization owner " << (rack_hdr ? "placed HDR board" : "SDL fallback") << '\n'
           << "Phong antialiasing samples " << sensor_msaa.samples()
           << " from selector " << shot_panel.samples << '\n'
           << "Studio display resolve on the OpenGL GPU\n"
           << "Shadow atlas seconds " << double(shadow_end-beginning)*1e-9
           << ", total capture seconds " << double(SDL_GetTicksNS()-beginning)*1e-9 << '\n';
    if (request.check_tiles) report << "Single-tile comparison linear RMS " << tile_rms
        << ", samples masked by point-light shadows " << masked_samples << '\n';
    if (request.check_tiles && lights.size() > std::size_t(budget.exposures))
        report << "Grouped versus individual-light comparison linear RMS " << group_rms << '\n';
    if (rack_hdr) report << "Monitor FIFO revisions, linear "
                         << (still ? response.linear_revision : scene.map_machine->hdr_monitor(0)->revision)
                         << ", HDR " << (still ? response.hdr_revision : scene.map_machine->hdr_monitor(1)->revision) << '\n';
    if (optical) report << "Marble Studio lens and depth of field resolved in linear sensor tiles before HDR"
                        << ", " << plan->optics->focal_mm << " mm f/" << plan->optics->f_number
                        << ", focus " << plan->optics->focus_m << " m\n";
    if (!report) throw std::runtime_error("Could not write Player Camera HDR receipt");
    if (!still)
        scene.map_machine->phong_profile({-1.,-1.,-1.,timing.total,-1.,-1.});
    return timing;
}

GLuint capture_target(Renderer& renderer, int width, int height, std::array<GLuint,2>* attachments = nullptr) {
    GLuint output{}, textures[2]{};
    const auto& gl = renderer.gl;
    gl.GenFramebuffers(1, &output);
    gl.BindFramebuffer(GL_FRAMEBUFFER, output);
    gl.ActiveTexture(GL_TEXTURE15);
    glGenTextures(2, textures);
    glBindTexture(GL_TEXTURE_2D, textures[0]);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, width, height, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MIN_FILTER,GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MAG_FILTER,GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_WRAP_S,GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_WRAP_T,GL_CLAMP_TO_EDGE);
    gl.FramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, textures[0], 0);
    glBindTexture(GL_TEXTURE_2D, textures[1]);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT24, width, height, 0, GL_DEPTH_COMPONENT, GL_FLOAT, nullptr);
    gl.FramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, textures[1], 0);
    if (gl.CheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE)
        throw std::runtime_error("Studio camera framebuffer is incomplete");
    if (attachments) std::copy_n(textures,2,attachments->begin());
    return output;
}

std::vector<Uint32> read_camera(int width, int height, const std::filesystem::path& path);

void render_inventory_image(Renderer& renderer, const std::filesystem::path& source,
                            const std::filesystem::path& destination,
                            const std::map<std::string,int>& catalogue) {
    std::ifstream mesh(source,std::ios::binary);
    std::array<char,4> signature{};
    uint32_t groups{};
    mesh.read(signature.data(),signature.size());
    mesh.read(reinterpret_cast<char*>(&groups),sizeof(groups));
    const bool resident = signature == std::array{'P','I','R','1'};
    if (!mesh || (!resident && signature != std::array{'P','I','M','1'}) || !groups || groups > 32768)
        throw std::runtime_error("Invalid Phong inventory image mesh");
    std::vector<float> points;
    std::vector<Instance> instances;
    std::vector<Draw> draws;
    Vec low{INFINITY,INFINITY,INFINITY}, high{-INFINITY,-INFINITY,-INFINITY};
    if (resident) {
        std::array<float,6> bounds{};
        mesh.read(reinterpret_cast<char*>(bounds.data()),sizeof(bounds));
        for (int axis=0; axis<3; ++axis) {
            low[axis] = bounds[axis];
            high[axis] = bounds[axis+3];
            if (!std::isfinite(low[axis]) || !std::isfinite(high[axis]) || high[axis] < low[axis])
                throw std::runtime_error("Invalid resident image bounds");
        }
    }
    for (uint32_t group = 0; group < groups; ++group) {
        if (resident) {
            std::array<uint32_t,3> range{};
            Mat transform{};
            mesh.read(reinterpret_cast<char*>(range.data()),sizeof(range));
            mesh.read(reinterpret_cast<char*>(transform.data()),sizeof(transform));
            const auto [first,count,material] = range;
            if (!mesh || !count || count%3 || first > renderer.scene.vertices ||
                count > renderer.scene.vertices-first)
                throw std::runtime_error("Invalid resident image range");
            draws.push_back({count,1,first,GLuint(instances.size())});
            instances.push_back({transform,GLint(material),0,-1,0});
            continue;
        }
        uint32_t length{}, vertices{};
        mesh.read(reinterpret_cast<char*>(&length),sizeof(length));
        mesh.read(reinterpret_cast<char*>(&vertices),sizeof(vertices));
        if (!mesh || !length || length > 256 || !vertices || vertices%3 ||
            points.size()/6+vertices > 1'500'000)
            throw std::runtime_error("Invalid Phong inventory image group");
        std::string material(length,' ');
        mesh.read(material.data(),length);
        const auto slot = catalogue.find(material);
        if (slot == catalogue.end()) throw std::runtime_error("Unknown Studio inventory material "+material);
        draws.push_back({vertices,1,GLuint(points.size()/6),GLuint(instances.size())});
        instances.push_back({identity,slot->second,0,-1,0});
        const auto first = points.size();
        points.resize(first+6*std::size_t(vertices));
        mesh.read(reinterpret_cast<char*>(points.data()+first),std::streamsize(vertices)*6*sizeof(float));
        if (!mesh) throw std::runtime_error("Incomplete Phong inventory image mesh");
        for (std::size_t vertex=first; vertex<points.size(); vertex+=6)
            for (int axis=0; axis<3; ++axis) {
                const auto value = double(points[vertex+axis]);
                if (!std::isfinite(value)) throw std::runtime_error("Invalid Phong inventory vertex");
                low[axis] = std::min(low[axis],value);
                high[axis] = std::max(high[axis],value);
            }
    }
    constexpr int width=144, height=96;
    const auto& gl = renderer.gl;
    struct Targets {
        const Gl& gl;
        GLuint vao{}, fbo{}, pose_texture{};
        std::array<GLuint,2> attachments{};
        std::array<GLuint,4> buffers{};
        ~Targets() {
            gl.BindFramebuffer(GL_FRAMEBUFFER,0);
            gl.DeleteFramebuffers(1,&fbo);
            glDeleteTextures(2,attachments.data());
            glDeleteTextures(1,&pose_texture);
            gl.DeleteBuffers(GLsizei(buffers.size()),buffers.data());
            gl.DeleteVertexArrays(1,&vao);
        }
    } target{gl};
    target.fbo = capture_target(renderer,width,height,&target.attachments);
    gl.GenVertexArrays(1,&target.vao);
    gl.BindVertexArray(target.vao);
    gl.GenBuffers(GLsizei(target.buffers.size()),target.buffers.data());
    gl.BindBuffer(GL_ARRAY_BUFFER,resident ? renderer.mesh_buffer : target.buffers[0]);
    if (!resident) gl.BufferData(GL_ARRAY_BUFFER,points.size()*sizeof(float),points.data(),GL_STREAM_DRAW);
    for (GLuint slot : {0u,1u}) {
        gl.EnableVertexAttribArray(slot);
        gl.VertexAttribPointer(slot,3,GL_FLOAT,GL_FALSE,6*sizeof(float),
                               reinterpret_cast<const void*>(slot*3*sizeof(float)));
    }
    gl.BindBuffer(GL_ARRAY_BUFFER,target.buffers[1]);
    gl.BufferData(GL_ARRAY_BUFFER,instances.size()*sizeof(Instance),instances.data(),GL_STREAM_DRAW);
    for (GLuint col=0; col<4; ++col) {
        gl.EnableVertexAttribArray(8+col);
        gl.VertexAttribPointer(8+col,4,GL_FLOAT,GL_FALSE,sizeof(Instance),
                              reinterpret_cast<const void*>(offsetof(Instance,transform)+col*4*sizeof(float)));
        gl.VertexAttribDivisor(8+col,1);
    }
    for (const auto& [slot,offset] : {std::pair{2u,offsetof(Instance,material)}, {12u,offsetof(Instance,pose)},
                                    {13u,offsetof(Instance,phong_segment)}, {14u,offsetof(Instance,light_surface)}}) {
        gl.EnableVertexAttribArray(slot);
        gl.VertexAttribIPointer(slot,1,GL_INT,sizeof(Instance),reinterpret_cast<const void*>(offset));
        gl.VertexAttribDivisor(slot,1);
    }
    gl.VertexAttribI4i(4,0,0,0,0);
    gl.VertexAttribI4i(5,1,0,0,0);
    gl.BindBuffer(GL_TEXTURE_BUFFER,target.buffers[2]);
    gl.BufferData(GL_TEXTURE_BUFFER,sizeof(identity),identity.data(),GL_STREAM_DRAW);
    gl.ActiveTexture(GL_TEXTURE11);
    GLint poses{};
    glGetIntegerv(GL_TEXTURE_BINDING_BUFFER,&poses);
    glGenTextures(1,&target.pose_texture);
    glBindTexture(GL_TEXTURE_BUFFER,target.pose_texture);
    gl.TexBuffer(GL_TEXTURE_BUFFER,GL_RGBA32F,target.buffers[2]);
    gl.BindBuffer(GL_DRAW_INDIRECT_BUFFER,target.buffers[3]);
    gl.BufferData(GL_DRAW_INDIRECT_BUFFER,draws.size()*sizeof(Draw),draws.data(),GL_STREAM_DRAW);
    gl.BindFramebuffer(GL_FRAMEBUFFER,target.fbo);
    glViewport(0,0,width,height);
    glEnable(GL_DEPTH_TEST);
    glClearColor(.035f,.075f,.12f,1.f);
    glClear(GL_COLOR_BUFFER_BIT|GL_DEPTH_BUFFER_BIT);
    const auto camera = unit(Vec{-.7,-.55,-1.});
    const auto centre = (low+high)*.5;
    const double radius = std::max(.001,std::sqrt(dot(high-low,high-low))*.5);
    const auto view = eye_view(centre-camera*(3.*radius),camera);
    const auto projection = camera_projection(double(width)/height,42.);
    // Frame tiny components at a common scale while keeping the Studio near plane.
    auto model_view = view;
    const auto scale = std::max(1.,.5/radius);
    for (int col=0; col<4; ++col)
        for (int row=0; row<3; ++row) model_view[col*4+row] *= float(scale);
    auto& phong = renderer.phong;
    gl.UseProgram(phong.id);
    phong.matrix("uMV",model_view);
    phong.matrix("uMVP",multiply(projection,model_view));
    phong.integer("uShadowEnabled",0);
    phong.integer("uLinearOutput",0);
    phong.scalar("uExposure",1.f);
    phong.integer("uEnableEmissionDirect",1);
    const Light sun{{0,0,0},{1,1,1},{},2.,{-1,-1}};
    renderer.upload_lights(view,false,std::span(&sun,1),{},true);
    gl.MultiDrawArraysIndirect(GL_TRIANGLES,nullptr,GLsizei(draws.size()),0);
    phong.integer("uShadowEnabled",1);
    glBindTexture(GL_TEXTURE_BUFFER,GLuint(poses));
    // The scene renderer owns this resident binding. The image mesh has its own pose slot.
    const auto pending = std::filesystem::path(destination).concat(".writing");
    read_camera(width,height,pending);
    std::filesystem::rename(pending,destination);
}

class SlimePhongMesh {
public:
    SlimePhongMesh(Renderer& renderer,int material) : gl_(renderer.gl), particles_(gl_,
        R"(#version 430 core
        layout(location=0) in vec3 sample_state;
        out float drop;
        void main() {
            gl_Position=vec4(sample_state.x/320.0,1.0-sample_state.y/180.0,0.0,1.0);
            gl_PointSize=3.0;
            drop=sample_state.z;
        })",
        R"(#version 430 core
        in float drop;
        out vec4 color;
        void main() {
            vec2 xy=2.0*gl_PointCoord-1.0;
            float radius=dot(xy,xy);
            float brightness=0.10*max(0.0,1.0-radius);
            vec3 pigment=mix(vec3(0.10,0.85,0.47),vec3(0.15,0.60,0.85),drop);
            color=vec4(brightness*pigment,0.0);
        })") {
        gl_.GenVertexArrays(1,&cloud_vao_);
        gl_.GenBuffers(1,&cloud_buffer_);
        gl_.BindVertexArray(cloud_vao_);
        gl_.BindBuffer(GL_ARRAY_BUFFER,cloud_buffer_);
        gl_.EnableVertexAttribArray(0);
        gl_.VertexAttribPointer(0,3,GL_FLOAT,GL_FALSE,sizeof(SlimeCloud::Point),nullptr);
        struct Vertex { std::array<float,3> position,normal; GLint pose; };
        constexpr int slices=24, sphere_rings=10;
        std::vector<Vertex> points;
        const auto tube_vertex=[&](std::size_t ring,int slice) {
            const bool root_cap=ring<SlimeGeometry::cap_rings;
            const bool tip_cap=ring>=SlimeGeometry::cap_rings+SlimeGeometry::body_rings;
            const auto angle=root_cap ? -SlimeGeometry::cap_angle(ring) :
                tip_cap ? SlimeGeometry::cap_angle(SlimeGeometry::tube_rings-1-ring) : 0.;
            const auto azimuth=2.*std::numbers::pi*slice/slices;
            const auto x=float(std::cos(angle)*std::cos(azimuth));
            const auto z=float(std::cos(angle)*std::sin(azimuth));
            points.push_back({{x,0.f,z},{x,float(std::sin(angle)),z},GLint(1+ring)});
        };
        for (std::size_t ring=0;ring+1<SlimeGeometry::tube_rings;++ring) {
            for (int slice=0;slice<slices;++slice) {
                const auto next=(slice+1)%slices;
                if (ring) {
                    tube_vertex(ring,slice);
                    tube_vertex(ring+1,slice);
                    tube_vertex(ring,next);
                }
                if (ring+2<SlimeGeometry::tube_rings) {
                    tube_vertex(ring,next);
                    tube_vertex(ring+1,slice);
                    tube_vertex(ring+1,next);
                }
            }
        }
        const auto tube_vertices=GLuint(points.size());

        const auto sphere_vertex=[&](int ring,int slice) {
            const double a=std::numbers::pi*ring/sphere_rings, b=2.*std::numbers::pi*slice/slices;
            const std::array point{float(std::sin(a)*std::cos(b)),float(std::cos(a)),float(std::sin(a)*std::sin(b))};
            points.push_back({point,point,0});
        };
        for (int ring=0;ring<sphere_rings;++ring) for (int slice=0;slice<slices;++slice) {
            if (ring) { sphere_vertex(ring,slice); sphere_vertex(ring,slice+1); sphere_vertex(ring+1,slice); }
            if (ring+1<sphere_rings) {
                sphere_vertex(ring,slice+1); sphere_vertex(ring+1,slice+1); sphere_vertex(ring+1,slice);
            }
        }

        std::array<Instance,1+SlimeGeometry::drops> instances;
        instances[0]={identity,material,0,-1,0};
        for (std::size_t i=0;i<SlimeGeometry::drops;++i)
            instances[i+1]={identity,material,GLint(1+SlimeGeometry::tube_rings+i),-1,0};
        const std::array draws{Draw{tube_vertices,1,0,0},
            Draw{GLuint(points.size())-tube_vertices,GLuint(SlimeGeometry::drops),tube_vertices,1}};
        gl_.GenVertexArrays(GLsizei(vaos_.size()),vaos_.data());
        gl_.GenBuffers(GLsizei(buffers_.size()),buffers_.data());
        gl_.BindBuffer(GL_ARRAY_BUFFER,buffers_[0]);
        gl_.BufferData(GL_ARRAY_BUFFER,points.size()*sizeof(Vertex),points.data(),GL_STATIC_DRAW);
        gl_.BindBuffer(GL_ARRAY_BUFFER,buffers_[1]);
        gl_.BufferData(GL_ARRAY_BUFFER,sizeof(instances),instances.data(),GL_STATIC_DRAW);
        gl_.BindBuffer(GL_DRAW_INDIRECT_BUFFER,buffers_[2]);
        gl_.BufferData(GL_DRAW_INDIRECT_BUFFER,sizeof(draws),draws.data(),GL_STATIC_DRAW);
        for (std::size_t mesh=0;mesh<vaos_.size();++mesh) {
            gl_.BindVertexArray(vaos_[mesh]);
            gl_.BindBuffer(GL_ARRAY_BUFFER,buffers_[0]);
            for (const auto& [slot,offset] : {std::pair{0u,offsetof(Vertex,position)}, {1u,offsetof(Vertex,normal)}}) {
                gl_.EnableVertexAttribArray(slot);
                gl_.VertexAttribPointer(slot,3,GL_FLOAT,GL_FALSE,sizeof(Vertex),reinterpret_cast<const void*>(offset));
            }
            if (mesh==0) {
                gl_.EnableVertexAttribArray(12);
                gl_.VertexAttribIPointer(12,1,GL_INT,sizeof(Vertex),reinterpret_cast<const void*>(offsetof(Vertex,pose)));
            }
            gl_.BindBuffer(GL_ARRAY_BUFFER,buffers_[1]);
            for (GLuint col=0;col<4;++col) {
                gl_.EnableVertexAttribArray(8+col);
                gl_.VertexAttribPointer(8+col,4,GL_FLOAT,GL_FALSE,sizeof(Instance),
                                        reinterpret_cast<const void*>(offsetof(Instance,transform)+col*4*sizeof(float)));
                gl_.VertexAttribDivisor(8+col,1);
            }
            for (const auto& [slot,offset] : {std::pair{2u,offsetof(Instance,material)}, {12u,offsetof(Instance,pose)},
                                             {13u,offsetof(Instance,phong_segment)}, {14u,offsetof(Instance,light_surface)}}) {
                if (mesh==0 && slot==12) continue;
                gl_.EnableVertexAttribArray(slot);
                gl_.VertexAttribIPointer(slot,1,GL_INT,sizeof(Instance),reinterpret_cast<const void*>(offset));
                gl_.VertexAttribDivisor(slot,1);
            }
        }
        glGenTextures(1,&poses_);
    }

    ~SlimePhongMesh() {
        gl_.DeleteVertexArrays(1,&cloud_vao_);
        gl_.DeleteBuffers(1,&cloud_buffer_);
        gl_.DeleteVertexArrays(GLsizei(vaos_.size()),vaos_.data());
        gl_.DeleteBuffers(GLsizei(buffers_.size()),buffers_.data());
        glDeleteTextures(1,&poses_);
    }

    void draw(Renderer& renderer,const SlimeGeometry& geometry,GLuint target) const {
        if (geometry.cloud.count) {
            gl_.BindFramebuffer(GL_FRAMEBUFFER,target);
            glViewport(0,0,SlimeGeometry::width,SlimeGeometry::height);
            glClearColor(.018f,.032f,.044f,1.f);
            glDepthMask(GL_TRUE);
            glClear(GL_COLOR_BUFFER_BIT|GL_DEPTH_BUFFER_BIT);
            const auto depth=glIsEnabled(GL_DEPTH_TEST), blend=glIsEnabled(GL_BLEND);
            const auto point_size=glIsEnabled(GL_PROGRAM_POINT_SIZE);
            GLint source{}, destination{};
            glGetIntegerv(GL_BLEND_SRC_RGB,&source);
            glGetIntegerv(GL_BLEND_DST_RGB,&destination);
            glDisable(GL_DEPTH_TEST);
            glEnable(GL_BLEND);
            glBlendFunc(GL_ONE,GL_ONE);
            glEnable(GL_PROGRAM_POINT_SIZE);
            gl_.UseProgram(particles_.id);
            gl_.BindVertexArray(cloud_vao_);
            gl_.BindBuffer(GL_ARRAY_BUFFER,cloud_buffer_);
            gl_.BufferData(GL_ARRAY_BUFFER,geometry.cloud.count*sizeof(SlimeCloud::Point),
                           geometry.cloud.points.data(),GL_STREAM_DRAW);
            glDrawArrays(GL_POINTS,0,GLsizei(geometry.cloud.count));
            if (!point_size) glDisable(GL_PROGRAM_POINT_SIZE);
            glBlendFunc(GLenum(source),GLenum(destination));
            if (!blend) glDisable(GL_BLEND);
            if (depth) glEnable(GL_DEPTH_TEST);
            return;
        }
        gl_.BindBuffer(GL_DRAW_INDIRECT_BUFFER,buffers_[2]);
        gl_.BindBuffer(GL_TEXTURE_BUFFER,buffers_[3]);
        gl_.BufferData(GL_TEXTURE_BUFFER,sizeof(geometry.poses),geometry.poses.data(),GL_STREAM_DRAW);
        gl_.ActiveTexture(GL_TEXTURE11);
        GLint previous{};
        glGetIntegerv(GL_TEXTURE_BINDING_BUFFER,&previous);
        glBindTexture(GL_TEXTURE_BUFFER,poses_);
        gl_.TexBuffer(GL_TEXTURE_BUFFER,GL_RGBA32F,buffers_[3]);
        gl_.BindFramebuffer(GL_FRAMEBUFFER,target);
        glViewport(0,0,SlimeGeometry::width,SlimeGeometry::height);
        glEnable(GL_DEPTH_TEST);
        glDepthMask(GL_TRUE);
        glClearColor(.018f,.032f,.044f,1.f);
        glClear(GL_COLOR_BUFFER_BIT|GL_DEPTH_BUFFER_BIT);
        const Vec eye{.20,1.52,5.6};
        const auto view=eye_view(eye,unit(Vec{0.,1.35,0.}-eye));
        const auto projection=camera_projection(double(SlimeGeometry::width)/SlimeGeometry::height,32.);
        auto& phong=renderer.phong;
        gl_.UseProgram(phong.id);
        phong.matrix("uMV",view);
        phong.matrix("uMVP",multiply(projection,view));
        phong.integer("uLinearOutput",0);
        phong.integer("uShadowEnabled",0);
        phong.integer("uLiveFirstPoint",0);
        phong.scalar("uExposure",1.f);
        // Slot 1 belongs to the house projector. Keep it dark and light the
        // Slime shot from the camera side, independent of the house sun.
        const std::array<Light,3> lights{{
            {{0.,0.,0.},{.82,1.,.92},{},1.25,{-1,-1}},
            {{0.,0.,0.},{0.,0.,0.},{},0.,{}},
            {{1.6,1.5,2.6},{.48,.83,1.},{},14.,{}}}};
        renderer.upload_lights(view,false,std::span(lights).first(2),std::span(lights).last(1),true);
        const auto key=direction(view,unit(Vec{-.38,.28,1.}));
        gl_.Uniform3f(phong.location("uStudioSunDirection"),float(key[0]),float(key[1]),float(key[2]));
        const auto culling=glIsEnabled(GL_CULL_FACE);
        glEnable(GL_CULL_FACE);
        for (std::size_t mesh=0;mesh<vaos_.size();++mesh) {
            gl_.BindVertexArray(vaos_[mesh]);
            gl_.MultiDrawArraysIndirect(GL_TRIANGLES,reinterpret_cast<const void*>(mesh*sizeof(Draw)),1,0);
        }
        if (!culling) glDisable(GL_CULL_FACE);
        phong.integer("uShadowEnabled",1);
        glBindTexture(GL_TEXTURE_BUFFER,GLuint(previous));
    }

private:
    const Gl& gl_;
    Program particles_;
    GLuint poses_{}, cloud_vao_{}, cloud_buffer_{};
    std::array<GLuint,2> vaos_{};
    std::array<GLuint,4> buffers_{};
};

struct PhongWorkerGraphics {
    struct LiveSlot {
        VideoFrame frame{};
        GLuint target{};
        std::array<GLuint,2> attachments{};
        GLsync ready{}, read{};
        bool published{};
    };
    Scene* scene{};
    SDL_Window* window{};
    SDL_GLContext context{};
    std::string adapter;
    std::mutex access;
    std::exception_ptr failure;
    std::atomic<uint64_t> finished{};
    std::mutex image_sources_lock;
    std::map<std::filesystem::path,uint64_t> image_ids;
    std::map<uint64_t,std::filesystem::path> image_sources;
    Renderer* renderer{};
    GLuint color{}, read_target{};
    GLsync rendered{}, presented{};
    bool shown{};
    std::array<std::array<LiveSlot,2>,VideoMatrix::max_sources> live_slots{};
    std::array<bool,VideoMatrix::max_sources> live_changes{};
    // The change key each camera feed was last drawn with (and the direct path's): unchanged keys are not drawn.
    std::array<std::vector<double>,VideoMatrix::max_sources> live_keys{};
    std::vector<double> direct_key;
    uint64_t sent_console{}, sent_slime{};
    uint64_t live_sequence{};
    bool buffered{};
    std::optional<StudioHdrCapture> shot;
    bool hold_profile_digits{};
    bool sample_geometry = true;
    CaptureReference* reference{};
    CaptureTimings capture_timings;
    // The Lab VCR's recorder: the slime frames the worker draws for it are read back and written there.
    VideoRecorder* recorder{};
    // Light's sources, fixed at boot: what the lighting record's mix is read against.
    std::vector<LightReading::Source> light_sources;
    std::array<std::vector<std::string>,2> light_source_lists;
    std::optional<std::array<int,5>> camera_stops;   // the Player Camera's optics stops, from its boot setup
    // The Phong jobs' shared residence on this worker (PhongShaderJob).
    std::shared_ptr<struct PhongResidence> residence;

    // The last frame shown, kept so the window can show it again while the next is in flight.
    GLuint held_target{}, held_color{};
    int held_width{}, held_height{};
    // When the current order went in flight, and when the window began waiting with no frame to show (ns).
    std::uint64_t in_flight_since{}, waiting_since{};

    ~PhongWorkerGraphics() {
        if (held_target) Gl().DeleteFramebuffers(1,&held_target);
        if (held_color) glDeleteTextures(1,&held_color);
        if (read_target) Gl().DeleteFramebuffers(1,&read_target);
        if (context) SDL_GL_DestroyContext(context);
    }

    void attach(Window& presenter,Scene& property) {
        scene = &property;
        window = presenter.window;
        adapter = gpu_name();
        context = presenter.share_context();
        for (std::size_t index=0; index<property.inventory_parts.size(); ++index)
            if (const auto& mesh = property.inventory_parts[index].image_mesh; !mesh.empty())
                image_sources.emplace(index+1,mesh);
    }

    bool connected(const Scene& property) const {
        return context && property.map_machine && property.map_machine->phong_worker_connected();
    }

    void submit(const std::array<double,4>& frame) {
        failure = {};
        try {
            scene->map_machine->submit_phong(adapter,frame,access,finished);
            if (failure) std::rethrow_exception(failure);
        } catch (...) {
            std::lock_guard lock(access);
            if (failure) std::rethrow_exception(failure);
            throw;
        }
    }

    void request_image(std::size_t index) {
        if (!scene) return;
        const auto& part = scene->inventory_parts.at(index);
        if (!scene || !connected(*scene) || part.image_mesh.empty() ||
            !std::filesystem::is_regular_file(part.image_mesh)) return;
        auto image = part.image_mesh;
        image.replace_extension(".bmp");
        if (std::filesystem::is_regular_file(image)) return;
        const std::lock_guard lock(image_sources_lock);
        if (image_ids.contains(part.image_mesh)) return;
        const auto identity = index+1;
        if (scene->map_machine->queue_phong_image(identity)) {
            image_sources.insert_or_assign(identity,part.image_mesh);
            image_ids.emplace(part.image_mesh,identity);
        }
    }

    void service_images() {
        if (scene && connected(*scene)) scene->map_machine->service_phong_images(adapter,access,finished);
    }

    static bool signalled(const Gl& gl,GLsync fence) {
        if (!fence) return true;
        const auto result = gl.ClientWaitSync(fence,0,0);
        if (result == GL_WAIT_FAILED) throw std::runtime_error("Cannot poll the live video slot");
        return result == GL_ALREADY_SIGNALED || result == GL_CONDITION_SATISFIED;
    }

    // The newest frame off the window's own FIFO, and its sequence for the render worker's slot reuse.
    VideoFrame window_frame{};
    std::atomic<uint64_t> window_sequence{};

    void poll_video(VideoMatrix& matrix) {
        const Gl gl;
        matrix.receive();
        std::size_t size{};
        for (VideoFrame frame{}; nodus_headless_canvas_port_consume(matrix.shell_canvas(),matrix.shell_port(),
                                                                    &frame,sizeof(frame),&size);) {
            if (size != sizeof(frame)) throw std::runtime_error("Invalid window video frame");
            window_frame = frame;
            window_sequence.store(frame.sequence,std::memory_order_release);
        }
        if (!matrix.map_dvi_seated()) {
            sent_console = 0;
            for (auto& slot : live_slots[VideoMatrix::map_console_feed])
                if (slot.ready) gl.DeleteSync(std::exchange(slot.ready,nullptr));
        }
        if (!matrix.slime_routed()) {
            sent_slime = 0;
            for (auto& slot : live_slots[VideoMatrix::slime_feed])
                if (slot.ready) gl.DeleteSync(std::exchange(slot.ready,nullptr));
        }
        for (auto& feed : live_slots) {
            // Report completed generations in capture order even when the slots alternate.
            const auto first = feed[0].frame.sequence > feed[1].frame.sequence ? 1 : 0;
            if (publish_ready(gl,matrix,feed[first])) publish_ready(gl,matrix,feed[1-first]);
        }
    }

    uint64_t tapped_sequence{};
    bool present_video(const VideoFrame& frame,int width,int height,MapMachine* tap=nullptr) {
        if (!frame.sequence || !frame.texture) return false;
        auto& feed = live_slots.at(frame.feed);
        const auto slot = std::find_if(feed.begin(),feed.end(),[&](const auto& s) {
            return s.frame.sequence == frame.sequence && s.published;
        });
        if (slot == feed.end()) return false;
        const Gl gl;
        if (!read_target) gl.GenFramebuffers(1,&read_target);
        gl.BindFramebuffer(GL_READ_FRAMEBUFFER,read_target);
        gl.FramebufferTexture2D(GL_READ_FRAMEBUFFER,GL_COLOR_ATTACHMENT0,GL_TEXTURE_2D,frame.texture,0);
        // The installed reference chip has two RGB triples. Keep the complete
        // texture on the matrix and read only those lanes from a ready slot.
        if (tap && tap->hal_active("video") && frame.width>=2 && frame.height && frame.sequence!=tapped_sequence) {
            MapMachine::HalSource source{frame.sequence,frame.texture,{},frame.width,frame.height};
            std::array<float,6> rgb{};
            glReadPixels(int(frame.width/2)-1,int(frame.height/2),2,1,GL_RGB,GL_FLOAT,rgb.data());
            std::ranges::copy(rgb,source.values.begin());
            if (tap->hal_input(0,source)) tapped_sequence=frame.sequence;
        }
        gl.BindFramebuffer(GL_DRAW_FRAMEBUFFER,0);
        gl.BlitFramebuffer(0,0,int(frame.width),int(frame.height),0,0,width,height,GL_COLOR_BUFFER_BIT,GL_LINEAR);
        gl.BindFramebuffer(GL_READ_FRAMEBUFFER,0);
        if (slot->read) gl.DeleteSync(slot->read);
        slot->read = gl.FenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE,0);
        glFlush();
        if (!slot->read || glGetError()!=GL_NO_ERROR) throw std::runtime_error("Cannot blit the ready video frame");
        return true;
    }

    static bool publish_ready(const Gl& gl,VideoMatrix& matrix,LiveSlot& slot) {
        if (!slot.ready) return true;
        if (!signalled(gl,slot.ready) || !matrix.publish(slot.frame)) return false;
        gl.DeleteSync(std::exchange(slot.ready,nullptr));
        slot.published = true;
        return true;
    }

    // Publish a live order without waiting; false while the last one is unfinished.
    bool submit_live(const std::array<double,4>& frame) {
        failure = {};
        // The Player Camera serves this display: it builds its views from it on the house's next tick.
        if (auto* views = scene->map_machine->views())
            views->publish_display(int(frame[0]),int(frame[1]),frame[3]);
        const bool published = scene->map_machine->submit_phong(adapter,frame,access,finished,false);
        if (failure) std::rethrow_exception(failure);
        return published;
    }

    // Copy the frame just presented on the window's back buffer.
    void hold(int width,int height) {
        const Gl gl;
        if (!held_target || held_width != width || held_height != height) {
            GLint bound{};
            glGetIntegerv(GL_TEXTURE_BINDING_2D,&bound);
            if (!held_target) gl.GenFramebuffers(1,&held_target);
            if (held_color) glDeleteTextures(1,&held_color);
            glGenTextures(1,&held_color);
            glBindTexture(GL_TEXTURE_2D,held_color);
            glTexImage2D(GL_TEXTURE_2D,0,GL_RGBA8,width,height,0,GL_RGBA,GL_UNSIGNED_BYTE,nullptr);
            glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MIN_FILTER,GL_LINEAR);
            glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MAG_FILTER,GL_LINEAR);
            glBindTexture(GL_TEXTURE_2D,GLuint(bound));
            gl.BindFramebuffer(GL_DRAW_FRAMEBUFFER,held_target);
            gl.FramebufferTexture2D(GL_DRAW_FRAMEBUFFER,GL_COLOR_ATTACHMENT0,GL_TEXTURE_2D,held_color,0);
            held_width = width;
            held_height = height;
        }
        gl.BindFramebuffer(GL_READ_FRAMEBUFFER,0);
        gl.BindFramebuffer(GL_DRAW_FRAMEBUFFER,held_target);
        gl.BlitFramebuffer(0,0,width,height,0,0,width,height,GL_COLOR_BUFFER_BIT,GL_NEAREST);
        gl.BindFramebuffer(GL_DRAW_FRAMEBUFFER,0);
    }

    // Show the last frame again; false before any was kept.
    bool present_held(int width,int height) {
        if (!held_target) return false;
        const Gl gl;
        gl.BindFramebuffer(GL_READ_FRAMEBUFFER,held_target);
        gl.BindFramebuffer(GL_DRAW_FRAMEBUFFER,0);
        gl.BlitFramebuffer(0,0,held_width,held_height,0,0,width,height,GL_COLOR_BUFFER_BIT,GL_LINEAR);
        gl.BindFramebuffer(GL_READ_FRAMEBUFFER,0);
        return true;
    }

    // Show the newest finished frame, or the last one again; false before any has finished.
    bool present_latest(int width,int height) {
        if (!rendered && !shown) return false;
        present(width,height);
        return true;
    }

    void present(int width,int height) {
        const Gl gl;
        if (!rendered && !shown) throw std::runtime_error("The Phong worker has no completed presentation");
        if (rendered) {
            gl.WaitSync(rendered,0,GL_TIMEOUT_IGNORED);
            gl.DeleteSync(std::exchange(rendered,nullptr));
        }
        shown = true;
        if (presented) gl.DeleteSync(std::exchange(presented,nullptr));
        if (!read_target) gl.GenFramebuffers(1,&read_target);
        gl.BindFramebuffer(GL_READ_FRAMEBUFFER,read_target);
        gl.FramebufferTexture2D(GL_READ_FRAMEBUFFER,GL_COLOR_ATTACHMENT0,GL_TEXTURE_2D,color,0);
        gl.BindFramebuffer(GL_DRAW_FRAMEBUFFER,0);
        gl.BlitFramebuffer(0,0,width,height,0,0,width,height,GL_COLOR_BUFFER_BIT,GL_NEAREST);
        gl.BindFramebuffer(GL_READ_FRAMEBUFFER,0);
        presented = gl.FenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE,0);
        glFlush();
        if (!presented || glGetError()!=GL_NO_ERROR)
            throw std::runtime_error("Cannot present the Phong worker's finished texture");
    }

    CaptureTimings capture(const StudioHdrCapture& request,CaptureReference* comparison = nullptr) {
        shot = request;
        reference = comparison;
        try {
            // The worker's first turns place the Camera's orders; the house ticks of each submission answer them.
            for (int attempt = 0;; ++attempt) {
                try {
                    submit({double(request.width),double(request.height),1.,request.exposure});
                    break;
                } catch (const CapturePending&) {
                    if (attempt >= 12) throw std::runtime_error("Player Camera did not schedule the capture");
                }
            }
        } catch (...) {
            shot.reset();
            reference = nullptr;
            throw;
        }
        shot.reset();
        reference = nullptr;
        return capture_timings;
    }
};

// What the Phong jobs on one graphics worker share: the worker's context and renderer, the frames it drew, and the
// inputs the last ticket read from the library.
struct PhongResidence {
    int users{};
    bool registered{};
    std::unique_ptr<PhongInputs> inputs;
    std::unique_ptr<Renderer> renderer;
    std::unique_ptr<SlimePhongMesh> slime_mesh;
    GLuint target{};
    std::array<GLuint,2> attachments{};
    int width{}, height{};
    std::map<std::string,int> image_catalogue;
    std::unique_ptr<SlimeGeometry> slime_frame;   // the slime frame of the order in hand
    PhongDrawInputs drawn;
};

class PhongShaderJob final : public ITool {
public:
    // One of the Phong jobs (machines::PhongJob) on the device's graphics worker. The jobs share the worker's
    // residence: its context, its renderer and the frames it drew.
    PhongShaderJob(PhongWorkerGraphics& graphics,nodus::gpu::TensorStateLibraryTool& library,std::size_t device,
                   std::uint64_t job)
        : graphics_(graphics),library_(library),device_(device),job_(job),
          id_(std::string("nodus.studio.phong.opengl.")+std::to_string(job)) {
        if (!graphics_.residence) graphics_.residence = std::make_shared<PhongResidence>();
        residence_ = graphics_.residence;
        ++residence_->users;
    }
    const char* id_cstr() const noexcept override { return id_.c_str(); }
    const char* name_cstr() const noexcept override { return "Studio Phong"; }
    void initialize(const ToolInitContext&) override {}
    void tick(double,HostAPI&) override {}
    void render(RenderContext&) override {}
    void shutdown() override {
        auto& r = *residence_;
        if (std::exchange(shut_,true) || --r.users > 0 || !r.registered) return;
        auto& renderer_ = r.renderer;
        auto& target_ = r.target;
        auto& attachments_ = r.attachments;
        graphics_.renderer = nullptr;
        graphics_.color = 0;
        (void)glGetError();
        if (renderer_) {
            if (graphics_.presented) {
                renderer_->gl.WaitSync(graphics_.presented,0,GL_TIMEOUT_IGNORED);
                renderer_->gl.DeleteSync(std::exchange(graphics_.presented,nullptr));
            }
            if (graphics_.rendered) renderer_->gl.DeleteSync(std::exchange(graphics_.rendered,nullptr));
            glFinish();
            for (auto& feed : graphics_.live_slots) for (auto& slot : feed) {
                if (slot.ready) renderer_->gl.DeleteSync(slot.ready);
                if (slot.read) renderer_->gl.DeleteSync(slot.read);
                if (slot.target) renderer_->gl.DeleteFramebuffers(1,&slot.target);
                glDeleteTextures(2,slot.attachments.data());
                slot = {};
            }
        }
        if (target_) renderer_->gl.DeleteFramebuffers(1,&target_);
        glDeleteTextures(2,attachments_.data());
        r.slime_mesh.reset();
        renderer_.reset();
        r.inputs.reset();
        gp_mem_backend_unregister_gl_context(reinterpret_cast<uintptr_t>(graphics_.context));
        SDL_GL_MakeCurrent(graphics_.window,nullptr);
        r.registered = false;
    }

    void execute_stack(ToolStackContext& context) override {
        context.succeeded = false;
        nodus::tensors::AbstractTensorHandle input{};
        if (!context.stack.raw || !raw_stack_pop_abstract_tensor(*context.stack.raw,input)) return;
        std::array<uint64_t,4> ticket{};
        if (nodus_tensor_read(input.id,0,ticket.data(),sizeof(ticket))!=sizeof(ticket)) return;
        const uint64_t shape[]{9};
        const auto receipt = nodus_tensor_create(NODUS_DTYPE_U64,1,shape);
        if (!receipt) return;
        const auto started = SDL_GetTicksNS();
        auto status = nodus::gpu::TensorStateLibraryTool::kTerminalWorkFailure;
        {
            std::lock_guard lock(graphics_.access);
            try {
                run(ticket);
                status = 0;
            } catch (const std::exception& error) {
                if (ticket[1] == MapMachine::phong_image)
                    std::fprintf(stderr,"Phong image order: %s\n",error.what());
                else graphics_.failure = std::current_exception();
            } catch (...) {
                if (ticket[1] != MapMachine::phong_image) graphics_.failure = std::current_exception();
            }
            graphics_.finished.store(ticket[3],std::memory_order_release);
        }
        const auto elapsed = SDL_GetTicksNS()-started;
        const std::array<uint64_t,9> words{status,device_,ticket[2],elapsed,ticket[3],ticket[1],0,elapsed,status?0ull:1ull};
        if (nodus_tensor_write(receipt,0,words.data(),sizeof(words))==sizeof(words) &&
            raw_stack_push_abstract_tensor(*context.stack.raw,{receipt})) context.succeeded = true;
        else nodus_tensor_destroy(receipt);
    }

private:
    // The draw's state inputs from the library, read under this job's ticket.
    void load_inputs() {
        auto& in = residence_->drawn;
        studio::machines::PhongPanelState panel{};
        if (const auto loan = library_.borrow_cpu(MapMachine::phong_card,
                MapMachine::phong_state+studio::machines::phong_state_panel,false); loan && loan.bytes()==sizeof(panel)) {
            std::memcpy(&panel,loan.data(),sizeof(panel));
            std::array<PhongPanelSettings,studio::machines::phong_lanes> lanes{};
            for (int k = 0; k < studio::machines::phong_lanes; ++k) lanes[std::size_t(k)] = phong_lane_settings(panel,k);
            in.lanes = lanes;
            in.digits = phong_panel_digits(panel);
            in.phong_knobs = panel.knobs;
        }
        {
            namespace m = studio::machines;
            constexpr int inputs[]{m::phong_state_light_knobs,m::phong_state_hdr_knobs,m::phong_state_pad_knobs,
                                   m::phong_state_slime_knobs,m::phong_state_dt_knobs};
            for (std::size_t k = 0; k < std::size(inputs); ++k)
                if (const auto loan = library_.borrow_cpu(MapMachine::phong_card,MapMachine::phong_state+inputs[k],false);
                    loan && loan.bytes() && loan.bytes()%sizeof(double) == 0) {
                    in.knobs[k].resize(loan.bytes()/sizeof(double));
                    std::memcpy(in.knobs[k].data(),loan.data(),loan.bytes());
                }
        }
        if (const auto loan = library_.borrow_cpu(MapMachine::phong_card,
                MapMachine::phong_state+studio::machines::phong_state_poses,false);
            loan && loan.bytes() && loan.bytes()%sizeof(Mat)==0) {
            in.poses.resize(loan.bytes()/sizeof(Mat));
            std::memcpy(in.poses.data(),loan.data(),loan.bytes());
        }
        if (const auto loan = library_.borrow_cpu(MapMachine::phong_card,
                MapMachine::phong_state+studio::machines::phong_state_routing,false);
            loan && loan.bytes()==sizeof(in.routing))
            std::memcpy(&in.routing,loan.data(),sizeof(in.routing));
        if (const auto loan = library_.borrow_cpu(MapMachine::phong_card,
                MapMachine::phong_state+studio::machines::phong_state_lighting,false); loan && loan.bytes()) {
            LightReading lit{&graphics_.light_sources,&graphics_.light_source_lists};
            if (lit.read({static_cast<const std::uint8_t*>(loan.data()),loan.bytes()}) &&
                lit.mix.size() == 3*graphics_.light_sources.size())
                in.lighting = std::move(lit);
        }
        if (const auto loan = library_.borrow_cpu(MapMachine::phong_card,
                MapMachine::phong_state+studio::machines::phong_state_importance,false);
            loan && loan.bytes() && loan.bytes()%sizeof(double)==0) {
            std::vector<double> groups(loan.bytes()/sizeof(double));
            std::memcpy(groups.data(),loan.data(),loan.bytes());
            std::vector<std::size_t> order;
            for (const auto g : groups) if (g >= 0.) order.push_back(std::size_t(g));
            in.importance = std::move(order);
        }
        {
            namespace m = studio::machines;
            const auto record=[&](int input,auto& into) {
                using T = typename std::decay_t<decltype(into)>::element_type;
                const auto loan = library_.borrow_cpu(MapMachine::phong_card,MapMachine::phong_state+input,false);
                if (!loan || loan.bytes() != sizeof(T)) return;
                double revision{};
                std::memcpy(&revision,loan.data(),sizeof(revision));
                if (into && into->revision == revision) return;
                auto next = std::make_shared<T>();
                std::memcpy(next.get(),loan.data(),sizeof(T));
                into = std::move(next);
            };
            record(m::phong_state_sky_texture,in.sky_texture);
            record(m::phong_state_clouds,in.clouds);
            if (const auto loan = library_.borrow_cpu(MapMachine::phong_card,
                    MapMachine::phong_state+m::phong_state_sky,false); loan && loan.bytes() == sizeof(m::SkyState)) {
                m::SkyState sky{};
                std::memcpy(&sky,loan.data(),sizeof(sky));
                in.sky = sky;
            }
        }
        if (const auto loan = library_.borrow_cpu(MapMachine::phong_card,
                MapMachine::phong_state+studio::machines::phong_state_camera,false);
            loan && loan.bytes() && loan.bytes()%sizeof(double)==0) {
            namespace c = studio::machines::camera_status;
            std::vector<double> status(loan.bytes()/sizeof(double));
            std::memcpy(status.data(),loan.data(),loan.bytes());
            const auto count = status.size() > c::instances ? std::size_t(status[c::instances]) : 0;
            if (status.size() >= c::header+count) {
                in.camera.present = true;
                in.camera.request = std::uint64_t(status[c::request]);
                in.camera.group_revision = std::uint64_t(status[c::group_revision]);
                in.camera.high_detail = status[c::detail] != 0.;
                in.camera.sampled = status[c::sampled] != 0.;
                in.camera.group_mask.assign(status.begin()+std::ptrdiff_t(c::header),
                                            status.begin()+std::ptrdiff_t(c::header+count));
                for (std::size_t i = 0; i < in.camera.detents.size(); ++i) in.camera.detents[i] = status[c::detents+i];
                in.camera.stops = graphics_.camera_stops;
            }
        }
        residence_->renderer->job_inputs = &in;
    }

    void run(const std::array<uint64_t,4>& ticket) {
        auto& scene = *graphics_.scene;
        auto& r = *residence_;
        auto& renderer_ = r.renderer;
        auto& inputs_ = r.inputs;
        auto& image_catalogue_ = r.image_catalogue;
        auto& slime_frame_ = r.slime_frame;
        auto& target_ = r.target;
        auto& attachments_ = r.attachments;
        auto& width_ = r.width;
        auto& height_ = r.height;
        static constexpr std::uint64_t addresses[]{MapMachine::phong_frame,MapMachine::phong_slime,MapMachine::phong_image};
        if (!graphics_.connected(scene) || ticket[0]!=MapMachine::phong_card)
            throw std::runtime_error("Phong draw has no connected render context");
        if (ticket[1] != addresses[job_]) throw std::runtime_error("A Phong order reached another job");
        if (!renderer_) {
            if (!SDL_GL_MakeCurrent(graphics_.window,graphics_.context)) throw std::runtime_error(SDL_GetError());
            const auto id = reinterpret_cast<uintptr_t>(graphics_.context);
            if (!gp_mem_backend_register_gl_context(id,id))
                throw std::runtime_error("Cannot register the Phong worker's graphics context");
            r.registered = true;
            const gp_gl_compute_context context{id,
                [](const char* name,void*) { return reinterpret_cast<void*>(SDL_GL_GetProcAddress(name)); },
                [](void*) { return reinterpret_cast<uintptr_t>(SDL_GL_GetCurrentContext()); },nullptr};
            const std::size_t mesh = scene.vertices*6*sizeof(float);
            const std::size_t instances = scene.placements.size()*sizeof(Instance);
            const std::size_t poses = scene.walking().poses.size()*sizeof(Mat);
            const gp_mem_backend_opengl_limits limits{std::max({mesh,instances,poses}),mesh+instances+poses,3};
            inputs_ = std::make_unique<PhongInputs>(*scene.map_machine,library_,device_,context,limits);
            renderer_ = std::make_unique<Renderer>(scene,inputs_.get());
            renderer_->hold_profile_digits = graphics_.hold_profile_digits;
            renderer_->sample_geometry = graphics_.sample_geometry;
            graphics_.renderer = renderer_.get();
        }
        load_inputs();
        if (ticket[1] == MapMachine::phong_image) {
            uint64_t identity{};
            {
                const auto state = library_.borrow_cpu(ticket[0],ticket[1],false);
                if (!state || state.bytes()!=sizeof(identity)) throw std::runtime_error("Invalid Phong image context");
                std::memcpy(&identity,state.data(),sizeof(identity));
            }
            std::filesystem::path source;
            {
                const std::lock_guard lock(graphics_.image_sources_lock);
                source = graphics_.image_sources.at(identity);
            }
            if (image_catalogue_.empty()) {
                std::ifstream materials(scene.folder/"inventory-materials.txt");
                std::string name;
                int slot{};
                while (materials >> std::quoted(name) >> slot) image_catalogue_.emplace(name,slot);
                if (image_catalogue_.empty()) throw std::runtime_error("Missing Studio image material catalogue");
            }
            auto output = source;
            output.replace_extension(".bmp");
            if (!std::filesystem::is_regular_file(output)) render_inventory_image(*renderer_,source,output,image_catalogue_);
            return;
        }
        if (ticket[1] == MapMachine::phong_slime) {
            // The slime's own order: its frame is the input the board wrote ahead of it; only its feed is drawn, at
            // the slime's pace.
            {
                const auto state = library_.borrow_cpu(ticket[0],ticket[1],false);
                if (!state || state.bytes()!=sizeof(SlimeGeometry)) throw std::runtime_error("Invalid Phong slime frame");
                if (!slime_frame_) slime_frame_ = std::make_unique<SlimeGeometry>();
                std::memcpy(slime_frame_.get(),state.data(),sizeof(SlimeGeometry));
            }
            if (graphics_.buffered && r.drawn.routing.present) run_video({},r.drawn.routing,true);
            return;
        }
        if (ticket[1] != MapMachine::phong_frame) throw std::runtime_error("Unknown Phong work address");
        std::array<double,4> frame;
        {
            const auto state = library_.borrow_cpu(ticket[0],ticket[1],false);
            if (!state || state.bytes()!=sizeof(frame)) throw std::runtime_error("Invalid Phong work context");
            std::memcpy(frame.data(),state.data(),sizeof(frame));
        }
        if (graphics_.shot) {
            graphics_.capture_timings = renderer_->hdr(*graphics_.shot,CapturePath::tensor,graphics_.reference);
            return;
        }
        if (graphics_.buffered && r.drawn.routing.present) {
            run_video(frame,r.drawn.routing);
            return;
        }
        const auto& gl=renderer_->gl;
        if (r.drawn.camera.present) {
            auto key = change_key(scene,nullptr,0,int(frame[0]),int(frame[1]),frame[3]);
            // The last finished frame stays on screen: nothing it shows has changed.
            if (frame[2]==0. && (graphics_.rendered || graphics_.shown) && key==graphics_.direct_key) return;
            graphics_.direct_key = std::move(key);
        }
        if (graphics_.presented) {
            gl.WaitSync(graphics_.presented,0,GL_TIMEOUT_IGNORED);
            gl.DeleteSync(std::exchange(graphics_.presented,nullptr));
        }
        if (graphics_.rendered) gl.DeleteSync(std::exchange(graphics_.rendered,nullptr));
        const int width = int(frame[0]), height = int(frame[1]);
        const bool resized = width!=width_ || height!=height_;
        if (resized) {
            if (target_) {
                renderer_->gl.DeleteFramebuffers(1,&target_);
                glDeleteTextures(2,attachments_.data());
            }
            target_ = capture_target(*renderer_,width,height,&attachments_);
            width_ = width;
            height_ = height;
            graphics_.color = attachments_[0];
        }
        renderer_->draw(width,height,resized || frame[2]!=0.,frame[3],target_);
        graphics_.rendered = gl.FenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE,0);
        glFlush();
        if (const auto error=glGetError(); !graphics_.rendered || error!=GL_NO_ERROR)
            throw std::runtime_error("Studio Phong worker OpenGL error " + std::to_string(error));
    }

    // What a camera feed's draw depends on. The REDRAW KEY knob selects the full key (everything the draw reads)
    // or the narrow key (the camera, the frame and the in-scene screens); the scene-change flag forces a draw.
    std::vector<double> change_key(Scene& scene,const ViewRack::StillCamera* camera,int feed,
                                   int width,int height,double exposure) {
        const auto& views = residence_->drawn.camera;
        auto& machine = *scene.map_machine;
        auto& renderer_ = residence_->renderer;
        const auto& lanes = residence_->drawn.lanes;
        const auto settings = lanes ? (*lanes)[std::size_t(std::clamp(feed,0,studio::machines::phong_lanes-1))]
                                    : PhongPanelSettings{};
        std::vector<double> key{double(width),double(height),exposure,double(views.request)};
        const auto pose = scene.view_pose();
        const auto& eye = camera ? camera->eye : pose.eye;
        const auto& heading = camera ? camera->direction : pose.heading;
        key.insert(key.end(),{eye[0],eye[1],eye[2],heading[0],heading[1],heading[2],camera ? camera->fov : scene.fov});
        if (scene.monitor && scene.monitor->roster) {
            renderer_->gl.UseProgram(renderer_->phong.id);
            renderer_->update_console();
        }
        key.push_back(double(renderer_->console_revision));
        if (residence_->drawn.routing.present)
            key.insert(key.end(),{double(screen_sequence(MapMachine::projector_screen)),
                                 double(screen_sequence(MapMachine::lab_tv_screen))});
        for (int layer = 0; layer < 2; ++layer)
            if (const auto* monitor = machine.hdr_monitor(layer)) key.push_back(double(monitor->revision));
        if (const auto* blueprint = machine.blueprint())
            key.insert(key.end(),{double(blueprint->channel()),double(blueprint->reference())});
        if (settings.narrow_redraw) return key;
        key.insert(key.end(),{double(residence_->drawn.lighting ? residence_->drawn.lighting->revision() : 0),
                              double(views.group_revision),
                              settings.exposure_trim,settings.shadow_radius,double(settings.full_shadows),
                              double(settings.samples)});
        const auto& walk = scene.walking();
        key.push_back(double(walk.geometry_override_revision));
        for (const auto& matrix : renderer_->walker_poses()) key.insert(key.end(),matrix.begin(),matrix.end());
        const auto revision = [&](const std::string& text) { key.push_back(double(std::hash<std::string>{}(text)>>11)); };
        for (const auto& [_,mesh] : scene.sheet_meshes) revision(mesh.revision);
        for (const auto& [_,meshes] : scene.pcb_meshes) for (const auto& mesh : meshes) revision(mesh.revision);
        for (const auto& mesh : scene.curtain_meshes) revision(mesh.revision);
        return key;
    }

    // The frame a screen input shows: its slot is kept until the screen moves on.
    uint64_t screen_sequence(int screen) const {
        VideoFrame shown{};
        const auto loan = library_.borrow_cpu(MapMachine::phong_card,MapMachine::phong_screens+std::uint64_t(screen),false);
        if (loan && loan.bytes() == sizeof(shown)) std::memcpy(&shown,loan.data(),sizeof(shown));
        return shown.sequence;
    }

    void run_video(const std::array<double,4>& frame,const studio::machines::PhongRouting& routing,bool slime_order=false) {
        auto& scene = *graphics_.scene;
        auto& renderer_ = residence_->renderer;
        auto& slime_frame_ = residence_->slime_frame;
        auto& slime_mesh_ = residence_->slime_mesh;
        if (!residence_->drawn.camera.present) return;
        const auto& gl = renderer_->gl;
        if (!slime_order && frame[2]!=0.) graphics_.live_changes.fill(true);
        for (int feed=0; feed<int(routing.sources) && feed<int(routing.needs.size()); ++feed) {
            if (!routing.needs[feed]) continue;
            const bool console = feed == VideoMatrix::map_console_feed;
            const bool slime = feed == VideoMatrix::slime_feed;
            // The slime feed is drawn only on its own orders; a player order draws the other feeds.
            if (slime != slime_order) continue;
            const auto* geometry = slime && slime_frame_ && slime_frame_->revision ? slime_frame_.get() : nullptr;
            if (slime && (!routing.slime_dvi || !geometry || graphics_.sent_slime==geometry->revision))
                continue;
            if (console) {
                if (!routing.map_dvi || !scene.monitor || !scene.monitor->roster) continue;
                gl.UseProgram(renderer_->phong.id);
                renderer_->update_console();
                if (graphics_.sent_console == renderer_->console_revision) continue;
            }
            const int width = slime ? SlimeGeometry::width : console ? scene.monitor->width : int(frame[0]);
            const int height = slime ? SlimeGeometry::height : console ? scene.monitor->height : int(frame[1]);
            // A feed's camera is the view its context token carries; none until the camera has sent one.
            std::optional<ViewRack::StillCamera> camera;
            if (!console && !slime)
                if (const auto view = job_view(library_,feed))
                    camera = ViewRack::StillCamera{view->plan.eye,view->plan.direction,view->plan.fov,view->plan.optics};
            if (!console && !slime && !camera) continue;
            std::vector<double> key;
            if (!console && !slime) {
                key = change_key(scene,&*camera,feed,width,height,frame[3]);
                if (!graphics_.live_changes[feed] && key==graphics_.live_keys[feed]) continue;
            }
            auto& pool = graphics_.live_slots[feed];
            const auto slot = std::find_if(pool.begin(),pool.end(),[&](const auto& item) {
                return !item.ready && (!item.published || (!studio::machines::phong_retains(routing,item.frame.feed,
                        item.frame.sequence) &&
                        item.frame.sequence!=graphics_.window_sequence.load(std::memory_order_acquire) &&
                        item.frame.sequence!=screen_sequence(MapMachine::projector_screen) &&
                        item.frame.sequence!=screen_sequence(MapMachine::lab_tv_screen))) &&
                    PhongWorkerGraphics::signalled(gl,item.read);
            });
            if (slot == pool.end()) continue;
            if (slot->read) gl.DeleteSync(std::exchange(slot->read,nullptr));
            const bool resized = slot->frame.width != unsigned(width) || slot->frame.height != unsigned(height);
            if (resized || !slot->target) {
                if (slot->target) gl.DeleteFramebuffers(1,&slot->target);
                glDeleteTextures(2,slot->attachments.data());
                slot->target = capture_target(*renderer_,width,height,&slot->attachments);
            }
            slot->frame = {++graphics_.live_sequence,slot->attachments[0],unsigned(width),unsigned(height),unsigned(feed)};
            slot->published = false;
            if (console) {
                renderer_->upload_console_video(slot->attachments[0]);
                graphics_.sent_console = renderer_->console_revision;
            } else if (slime) {
                if (!slime_mesh_) {
                    std::ifstream catalogue(scene.folder/"inventory-materials.txt");
                    std::string name;
                    int material{};
                    while (catalogue >> std::quoted(name) >> material)
                        if (name=="earth_wire_green") break;
                    if (name!="earth_wire_green") throw std::runtime_error("Missing Slime Phong material");
                    slime_mesh_=std::make_unique<SlimePhongMesh>(*renderer_,material);
                }
                slime_mesh_->draw(*renderer_,*geometry,slot->target);
                graphics_.sent_slime=geometry->revision;
                // The VCR records the slime at its own pace: the frame is read back here, in the work that drew
                // it, and written on this thread; the main thread neither reads pixels nor writes the take.
                if (auto* vcr = graphics_.recorder; vcr && routing.vcr_recording && vcr->due()) {
                    gl.BindFramebuffer(GL_READ_FRAMEBUFFER,slot->target);
                    const auto pixels = read_camera(width,height,{});
                    gl.BindFramebuffer(GL_READ_FRAMEBUFFER,0);
                    vcr->append(slot->frame,std::as_bytes(std::span(pixels)));
                }
            } else {
                renderer_->live_feed = feed;
                renderer_->draw(width,height,resized || graphics_.live_changes[feed],frame[3],slot->target,true,true,&*camera);
                renderer_->live_feed = -1;
                graphics_.live_keys[feed] = std::move(key);
            }
            slot->ready = gl.FenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE,0);
            glFlush();
            if (!slot->ready || glGetError()!=GL_NO_ERROR)
                throw std::runtime_error("Cannot submit the live video frame");
            graphics_.live_changes[feed] = false;
        }
    }
    PhongWorkerGraphics& graphics_;
    nodus::gpu::TensorStateLibraryTool& library_;
    std::size_t device_;
    std::uint64_t job_;
    std::string id_;
    std::shared_ptr<PhongResidence> residence_;
    bool shut_{};
};

void benchmark_render_paths(Renderer& renderer, PhongWorkerGraphics& worker,
                            StudioHdrCapture shot, const std::filesystem::path& receipt) {
    if (!worker.connected(renderer.scene))
        throw std::runtime_error("The render-path benchmark needs the Phong cable plugged into the Library");
    if (!receipt.parent_path().empty()) std::filesystem::create_directories(receipt.parent_path());
    shot.output = receipt;
    shot.output.replace_extension(".bmp");
    constexpr std::array paths{CapturePath::sdl,CapturePath::tensor};
    constexpr std::array names{"SDL direct","Tensor State Library GPU worker"};
    constexpr std::size_t repetitions = 3;
    struct Sample {
        CaptureTimings capture;
        double end_to_end;
    };
    std::array<std::array<Sample,repetitions>,paths.size()> times{};
    CaptureReference reference;
    const auto run = [&](CapturePath path) {
        const auto start = SDL_GetTicksNS();
        const auto measured = path==CapturePath::tensor ? worker.capture(shot,&reference)
                                                        : capture_still(renderer,shot,path,&reference);
        return Sample{measured,double(SDL_GetTicksNS()-start)*1e-9};
    };
    for (const auto path : paths) run(path);
    for (std::size_t round=0; round<repetitions; ++round)
        for (std::size_t order=0; order<paths.size(); ++order) {
            const auto index = (round+order)%paths.size();
            times[index][round] = run(paths[index]);
        }
    std::ofstream report(receipt);
    report << std::setprecision(5) << "Same Camera plan and unchanged Studio Phong GLSL. "
           << shot.width << 'x' << shot.height << ", tile " << shot.tile << ", " << gpu_name()
           << ". One warmup and three interleaved captures per path. File I/O excluded.\n"
           << "All scene-linear and display pixels matched exactly.\n";
    for (std::size_t index=0; index<paths.size(); ++index) {
        const auto median = [&](auto value) {
            std::array<double,repetitions> values{};
            for (std::size_t run=0; run<repetitions; ++run) values[run] = value(times[index][run]);
            std::sort(values.begin(),values.end());
            return values[1];
        };
        report << names[index] << ": end-to-end " << median([](const Sample& s){ return s.end_to_end; })
               << " s, capture " << median([](const Sample& s){ return s.capture.total; })
               << " s, shadow " << median([](const Sample& s){ return s.capture.shadows; })
               << " s, tile and lens " << median([](const Sample& s){ return s.capture.tiles; })
               << " s, resolve " << median([](const Sample& s){ return s.capture.resolve; }) << " s\n";
    }
    if (!report) throw std::runtime_error("Cannot write the render benchmark receipt");
}

void benchmark_live_paths(Window& window, Scene& scene, Renderer& renderer, PhongWorkerGraphics& worker,
                          const StudioHdrCapture& settings,const std::filesystem::path& receipt) {
    if (!worker.connected(scene))
        throw std::runtime_error("The live benchmark needs the Phong cable plugged into the Library");
    if (settings.width<1 || settings.height<1 || settings.width>4096 || settings.height>4096 ||
        !std::isfinite(settings.exposure))
        throw std::runtime_error("Invalid live benchmark size or exposure");
    if (!SDL_SetWindowSize(window.window,settings.width,settings.height) || !SDL_SyncWindow(window.window))
        throw std::runtime_error(SDL_GetError());
    int width{}, height{};
    if (!SDL_GetWindowSizeInPixels(window.window,&width,&height) || width<1 || height<1)
        throw std::runtime_error("Cannot measure the live framebuffer size");
    renderer.hold_profile_digits = worker.hold_profile_digits = true;

    constexpr std::array paths{CapturePath::sdl,CapturePath::tensor};
    constexpr std::array names{"SDL direct","Tensor State Library GPU worker"};
    constexpr int groups = 6, frames = 16, warmup = 4;
    struct Sample {
        double complete_ms;
        double submission_ms;
        double gpu_ms;
        double shadow_ms;
        std::size_t triangles;
    };
    struct Results {
        std::vector<Sample> fixed, pan;
    };
    std::array<Results,paths.size()> samples;
    const auto yaw = scene.walking().yaw;
    const auto aim = [&](double angle) {
        const auto& walk = scene.walking();
        scene.look((yaw+angle-walk.yaw)/walk.sensitivity,0.);
    };
    const auto run = [&](CapturePath path,bool dirty) {
        const auto start = SDL_GetTicksNS();
        if (path==CapturePath::tensor)
            worker.submit({double(width),double(height),dirty?1.:0.,settings.exposure});
        else
            renderer.draw(width,height,dirty,settings.exposure);
        const auto submitted = SDL_GetTicksNS();
        if (path==CapturePath::tensor) worker.present(width,height);
        glFinish();
        const auto complete = SDL_GetTicksNS();
        const auto& active = path==CapturePath::tensor ? *worker.renderer : renderer;
        return Sample{double(complete-start)*1e-6,double(submitted-start)*1e-6,active.profile_sample[0],
                      active.profile_sample[1],active.submitted_triangles};
    };
    const auto measure = [&](bool pan) {
        for (int round=0; round<groups; ++round) {
            for (std::size_t order=0; order<paths.size(); ++order) {
                const auto path = (round+order)%paths.size();
                aim(0.);
                for (int i=0; i<warmup; ++i) run(paths[path],round==0 && !pan && i==0);
                auto& output = pan ? samples[path].pan : samples[path].fixed;
                for (int i=0; i<frames; ++i) {
                    if (pan) aim(std::sin(2.*std::numbers::pi*i/frames)*20.*std::numbers::pi/180.);
                    output.push_back(run(paths[path],false));
                }
            }
        }
    };
    measure(false);
    measure(true);
    aim(0.);
    if (const auto error=glGetError(); error!=GL_NO_ERROR)
        throw std::runtime_error("Live benchmark OpenGL error "+std::to_string(error));

    if (!receipt.parent_path().empty()) std::filesystem::create_directories(receipt.parent_path());
    std::ofstream report(receipt);
    report << std::fixed << std::setprecision(3)
           << "Live Studio preview " << width << 'x' << height << " on " << gpu_name() << ", "
           << scene.light_sources(studio_light_slots).size() << " active light records.\n"
           << groups*frames << " measured frames per path per view, four warmup frames per group, "
           << "rotating path order. Camera pans +/-20 degrees in the second view.\n"
           << "Wall time starts at the draw request and ends at GL completion, including the worker texture blit. "
           << "No swap, VSync, screenshot, HDR capture or walking physics in the samples.\n"
           << "GPU timestamps span the prior completed scene draw, including shadow refreshes and camera resolve.\n";
    const auto report_view = [&](std::string_view title,bool pan) {
        report << '\n' << title << '\n';
        for (std::size_t path=0; path<paths.size(); ++path) {
            const auto& route = pan ? samples[path].pan : samples[path].fixed;
            const auto percentile = [&](auto member,double fraction) {
                std::vector<double> sorted;
                for (const auto& sample : route)
                    if (const double value=sample.*member; value>=0.) sorted.push_back(value);
                if (sorted.empty()) return -1.;
                std::sort(sorted.begin(),sorted.end());
                return fraction==.5 ? (sorted[sorted.size()/2]+sorted[(sorted.size()-1)/2])*.5 :
                    sorted[std::size_t(std::ceil(fraction*sorted.size()))-1];
            };
            const auto triangles = std::accumulate(route.begin(),route.end(),std::size_t{},
                [](std::size_t sum,const Sample& sample){return sum+sample.triangles;})/route.size();
            report << names[path] << ": wall median " << percentile(&Sample::complete_ms,.5)
                   << " ms, p95 " << percentile(&Sample::complete_ms,.95)
                   << " ms, submission median " << percentile(&Sample::submission_ms,.5)
                   << " ms, GPU draw median " << percentile(&Sample::gpu_ms,.5)
                   << " ms, GPU shadows median " << percentile(&Sample::shadow_ms,.5)
                   << " ms, mean submitted triangles " << triangles << '\n';
        }
    };
    report_view("Stationary camera",false);
    report_view("Panning camera",true);
    if (!report) throw std::runtime_error("Cannot write the live render benchmark");
}

std::vector<Uint32> read_camera(int width, int height, const std::filesystem::path& path) {
    std::vector<Uint32> pixels(std::size_t(width)*height);
    glReadPixels(0, 0, width, height, GL_RGBA, GL_UNSIGNED_BYTE, pixels.data());
    if (const auto error = glGetError(); error != GL_NO_ERROR)
        throw std::runtime_error("Studio OpenGL draw error " + std::to_string(error));
    for (int row = 0; row < height/2; ++row)
        std::swap_ranges(pixels.begin()+row*width, pixels.begin()+(row+1)*width,
                         pixels.begin()+(height-1-row)*width);
    if (path.empty()) return pixels;
    SDL_Surface* surface = SDL_CreateSurfaceFrom(width, height, SDL_PIXELFORMAT_RGBA32, pixels.data(), width*4);
    const auto path_utf8 = path.u8string();
    const bool saved = surface && SDL_SaveBMP(surface, reinterpret_cast<const char*>(path_utf8.c_str()));
    SDL_DestroySurface(surface);
    if (!saved) throw std::runtime_error(SDL_GetError());
    return pixels;
}

void verify_exposure_rack(Scene& scene, Renderer& renderer, const std::filesystem::path& folder) {
    auto& map = *scene.map_machine;
    const auto aim = [&](const Vec& target, const Vec& eye) {
        scene.place_for_verification(eye);
        const auto direction = unit(target-eye);
        const auto& walk = scene.walking();
        scene.look((std::atan2(direction[2],direction[0])-walk.yaw)/walk.sensitivity,
                   (walk.pitch-std::asin(direction[1]))/walk.sensitivity);
    };
    const auto control = [&](std::string_view action) -> const FaceControl& {
        const auto knob = std::find_if(scene.face_controls.begin(),scene.face_controls.end(),[&](const auto& region) {
            return region.machine == "nodus.studio.hdr" && region.action == action;
        });
        if (knob == scene.face_controls.end()) throw std::runtime_error("Missing HDR panel control");
        aim(knob->center,knob->center+knob->normal*.44);
        return *knob;
    };
    const auto update = [&] {
        for (int i = 0; i < 8; ++i) map.idle(1./120.);
    };
    const auto original = *map.hdr_monitor(1);
    const auto linear_revision = map.hdr_monitor(0)->revision;
    control("trim_ev");
    if (!scene.use_face_control(0,true) || !scene.drag_face_control(12.))
        throw std::runtime_error("HDR output EV did not respond to a front-panel drag");
    scene.release_face_control();
    update();
    const auto& current = *map.hdr_monitor(1);
    if (current.revision <= original.revision || current.pixels == original.pixels)
        throw std::runtime_error("HDR output monitor did not update after changing its EV");
    const auto trim = current;
    if (!scene.use_face_control(2))
        throw std::runtime_error("Cannot restore HDR output EV");
    control("manual");
    if (!scene.use_face_control(1) || map.hdr_position("manual") != 1.)
        throw std::runtime_error("HDR selector did not reach Manual");
    update();
    if (current.revision <= trim.revision || current.pixels == trim.pixels ||
        map.hdr_monitor(0)->revision != linear_revision)
        throw std::runtime_error("Normalization did not independently update the HDR monitor");
    if (!scene.use_face_control(-1)) throw std::runtime_error("Cannot restore Peak normalization");
    update();
    if (current.pixels != original.pixels)
        throw std::runtime_error("Restoring Peak and output EV did not reproduce the original frame");

    const auto& output_screen = *scene.hdr_monitors[1];
    const Vec center = output_screen.center - Vec{0.,.012,0.};
    aim(center,center+output_screen.normal*.63);
    const auto target = capture_target(renderer,1920,1080);
    renderer.draw(1920,1080,true,0,target);
    read_camera(1920,1080,folder/"exposure-rack-monitors.bmp");
    std::ofstream report(folder/"exposure-rack.txt");
    report << "Physical EV drag and Peak/Manual selector changed the HDR monitor on the same capture.\n"
           << "Linear input stayed at revision " << linear_revision << ". HDR output advanced to revision "
           << current.revision << " and restored the original image.\n";
}

void press_hdr_capture_for_verification(Scene& scene) {
    const auto button = std::find_if(scene.face_controls.begin(),scene.face_controls.end(),[](const auto& region) {
        return region.machine == "nodus.studio.hdr" && region.action == "capture";
    });
    if (button == scene.face_controls.end()) throw std::runtime_error("Missing HDR Capture button");
    scene.place_for_verification(button->center+button->normal*.44);
    const auto direction = button->normal * -1.;
    const auto& walk = scene.walking();
    scene.look((std::atan2(direction[2],direction[0])-walk.yaw)/walk.sensitivity,
               (walk.pitch-std::asin(direction[1]))/walk.sensitivity);
    if (!scene.use_face_control(0,true)) throw std::runtime_error("The HDR Capture button did not send its FIFO pulse");

}

void verify_camera_lens(Scene& scene, Renderer& renderer, const std::filesystem::path& folder,
                        const std::filesystem::path& benchmark_receipt = {}) {
    const bool benchmark_cull = !benchmark_receipt.empty();
    auto* camera = scene.map_machine ? scene.map_machine->views() : nullptr;
    if (!camera || !camera->camera_position("finder")) return;
    const auto select = [&](std::string_view action, int detents) {
        const auto control = std::find_if(scene.face_controls.begin(),scene.face_controls.end(),[&](const auto& region) {
            return region.machine == "nodus.studio.geometry.camera" && region.action == action;
        });
        if (control == scene.face_controls.end()) throw std::runtime_error("Missing Player Camera panel control");
        scene.place_for_verification(control->center+control->normal*.45);
        const Vec direction = control->normal * -1.;
        const auto& walk = scene.walking();
        scene.look((std::atan2(direction[2],direction[0])-walk.yaw)/walk.sensitivity,
                   (walk.pitch-std::asin(direction[1]))/walk.sensitivity);
        if (!scene.use_face_control(detents)) throw std::runtime_error("Player Camera control did not respond");
    };
    select("finder",1);
    const auto wide = camera->camera_optics().value();
    select("lens",3);
    const auto tele = camera->camera_optics().value();
    if (!(tele.field(16./9.) < wide.field(16./9.) && tele.focal_mm > wide.focal_mm))
        throw std::runtime_error("Camera lens selector did not narrow the field of view");
    select("back",-3);
    const auto small = camera->camera_optics().value();
    if (!(small.field(16./9.) < tele.field(16./9.)))
        throw std::runtime_error("Camera back selector did not crop the gate");
    select("back",2);
    select("iris",4);
    const auto stopped = camera->camera_optics().value();
    if (!(stopped.pupil_radius < tele.pupil_radius && stopped.film_irradiance < tele.film_irradiance))
        throw std::runtime_error("Camera iris selector did not reduce its pupil and film light");
    select("iris",-4);
    select("focus",-3);
    if (!(camera->camera_optics()->focus_m < tele.focus_m &&
          camera->camera_optics()->image_distance > tele.image_distance))
        throw std::runtime_error("Camera focus selector did not move the film conjugate");

    const auto& screen = *scene.hdr_monitors[1];
    const auto center = screen.center - Vec{0.,.40,0.};
    scene.place_for_verification(center+screen.normal*.85);
    const Vec direction = screen.normal * -1.;
    const auto& walk = scene.walking();
    scene.look((std::atan2(direction[2],direction[0])-walk.yaw)/walk.sensitivity,
               (walk.pitch-std::asin(direction[1]))/walk.sensitivity);
    constexpr int width = 1920, height = 1080;
    const auto target = capture_target(renderer,width,height);
    renderer.draw(width,height,true,1.,target,true,false);
    const auto sharp = read_camera(width,height,folder/"studio-camera-sharp.bmp");
    renderer.draw(width,height,false,1.,target);
    const auto blurred = read_camera(width,height,folder/"studio-camera-bokeh.bmp");
    const auto changed = std::inner_product(sharp.begin(),sharp.end(),blurred.begin(),std::size_t{},
        std::plus<>{},std::not_equal_to<>{});
    if (changed < 100)
        throw std::runtime_error("The installed camera optics did not affect the Phong viewfinder");
    std::ofstream report(benchmark_cull ? benchmark_receipt : folder/"studio-camera-optics.txt");
    report << wide.focal_mm << " mm lens: " << wide.field(16./9.) << " degrees vertical. "
           << tele.focal_mm << " mm lens: " << tele.field(16./9.) << " degrees.\n"
           << "Same-position Phong view, optically matched sharp and depth-of-field frames: "
           << changed << " changed pixels.\n"
           << "Physical lens, back, iris, focus and finder selectors verified.\n";
    select("lens",-3);
    select("focus",2);
    select("finder",-1);

    std::optional<Vec> first_eye, first_heading;
    std::size_t installed_heads = 0;
    for (const auto& button : scene.face_controls) {
        if (button.machine != "nodus.studio.camera.head") continue;
        scene.place_for_verification(button.center+button.normal*.45);
        const auto ray = button.normal * -1.;
        const auto& eye = scene.walking();
        scene.look((std::atan2(ray[2],ray[0])-eye.yaw)/eye.sensitivity,
                   (eye.pitch-std::asin(ray[1]))/eye.sensitivity);
        if (!scene.use_face_control() || !camera->mounted_camera())
            throw std::runtime_error("The placed Studio Camera did not respond to its VIEW button");
        const auto& plan = camera->update(scene.view_pose(),scene.fov,double(width)/height,3.,scene.lights.size());
        if (plan.eye == scene.walking().eye() ||
            std::count(scene.walking().geometry_override.begin(),scene.walking().geometry_override.end(),1.) !=
                std::ptrdiff_t(scene.placements.size()))
            throw std::runtime_error("Mounted camera pose interfered with player collision");
        if (first_eye && (*first_eye == plan.eye || dot(*first_heading,plan.direction) > .95))
            throw std::runtime_error("The two placed Studio Camera heads did not deliver distinct views");
        if (!first_eye) { first_eye = plan.eye; first_heading = plan.direction; }
        renderer.draw(width,height,true,3.,target);
        const auto hidden = renderer.scene_occluded;
        const auto filtered = read_camera(width,height,folder/("studio-mounted-camera-"+std::to_string(++installed_heads)+".bmp"));
        camera->enable_guidance(false);
        renderer.draw(width,height,false,3.,target);
        const auto full = read_camera(width,height,{});
        camera->enable_guidance(true);
        if (filtered != full)
            throw std::runtime_error("Scene occlusion changed a mounted Studio Camera frame");
        report << "Mounted camera " << installed_heads << " culled " << hidden
               << " additional instances and matched the full-geometry frame.\n";
        if (!benchmark_cull) continue;
        for (const bool replan : {false,true}) {
            std::array<std::vector<double>,2> samples;
            std::array<std::size_t,2> triangles{};
            for (int pair=0; pair<8; ++pair) for (const int enabled : {pair%2,1-pair%2}) {
                camera->scene_occlusion_for_verification(bool(enabled));
                renderer.draw(width,height,false,3.,target);
                glFinish();
                triangles[enabled] = renderer.submitted_triangles;
                for (int frame=0; frame<6; ++frame) {
                    const auto start = SDL_GetTicksNS();
                    if (replan) camera->scene_occlusion_for_verification(bool(enabled));
                    renderer.draw(width,height,false,3.,target);
                    glFinish();
                    samples[enabled].push_back(double(SDL_GetTicksNS()-start)/1e6);
                }
            }
            const auto median = [](std::vector<double>& frames) {
                std::sort(frames.begin(),frames.end());
                const auto middle = frames.size()/2;
                return (frames[middle-1]+frames[middle])*.5;
            };
            const double off = median(samples[0]), on = median(samples[1]);
            report << "Mounted camera " << installed_heads << ", " << (replan ? "replanned" : "cached")
                   << ", " << width << 'x' << height << ", " << samples[0].size()
                   << " frames per mode, median ms off " << off << " on " << on
                   << ", submitted triangles off " << triangles[0] << " on " << triangles[1] << ".\n";
        }
        camera->scene_occlusion_for_verification(true);
    }
    if (benchmark_cull) {
        if (!installed_heads) throw std::runtime_error("Cull benchmark needs a placed Studio Camera");
        if (!report) throw std::runtime_error("Cannot write the cull benchmark receipt");
        return;
    }
    if (installed_heads) {
        const auto limit = std::find_if(scene.face_controls.begin(),scene.face_controls.end(),[](const auto& control) {
            return control.machine == "nodus.studio.light" && control.action == "exposure_limit";
        });
        if (limit != scene.face_controls.end()) {
            scene.place_for_verification(limit->center+limit->normal*.45);
            const auto ray = limit->normal*-1.;
            const auto& field = scene.walking();
            scene.look((std::atan2(ray[2],ray[0])-field.yaw)/field.sensitivity,
                       (field.pitch-std::asin(ray[1]))/field.sensitivity);
            if (!scene.use_face_control(-4) || scene.map_machine->light_budget().exposures != 8)
                throw std::runtime_error("Light's physical exposure dial did not select an eight-exposure budget");
        }
        StudioHdrCapture shot;
        shot.output = folder/"studio-mounted-optical-hdr.bmp";
        shot.width = 321;
        shot.height = 201;
        shot.tile = 192;
        shot.exposure = 3.;
        shot.check_tiles = true;
        capture_still(renderer,shot);
        if (limit != scene.face_controls.end() && !scene.use_face_control(4))
            throw std::runtime_error("Cannot restore Light's exposure budget");
        camera->adjust_camera("finder",-1);
        report << installed_heads << " placed camera heads supplied distinct native poses over their Nodus edges.\n";
    }
}

void verify_cabinet_access(Scene& scene, const std::filesystem::path& folder) {
    const auto& doors = scene.walking().doors;
    const auto door = std::find_if(doors.begin(),doors.end(),[](const auto& item) {
        return item.cabinet_height > 0. && item.name.starts_with("lab_scope_cabinet/");
    });
    if (door == doors.end()) return;
    const auto control = std::find_if(scene.face_controls.begin(),scene.face_controls.end(),[&](const auto& region) {
        if (!region.owner.starts_with("lab_scope_cabinet/") || region.rear || !region.drag) return false;
        const auto eye = region.center+region.normal*.65;
        const auto hit = door->cabinet_hit(eye,region.normal*-1.,scene.walking().poses.at(door->pose));
        return hit && *hit < .65;
    });
    if (control == scene.face_controls.end()) throw std::runtime_error("No cabinet control behind the authored door");
    scene.place_for_verification(control->center+control->normal*.65);
    const auto forward = control->normal*-1.;
    const auto& walk = scene.walking();
    scene.look((std::atan2(forward[2],forward[0])-walk.yaw)/walk.sensitivity,
               (walk.pitch-std::asin(forward[1]))/walk.sensitivity);
    if (scene.aimed_face_control() || scene.use_face_control())
        throw std::runtime_error("The closed scientific cabinet did not block interaction");
    if (scene.use_and_wait() != &*door) throw std::runtime_error("Use did not open the scientific cabinet");
    for (int frame = 0; frame < 140; ++frame) scene.move_doors(1./120.);
    if (door->value != door->open || scene.aimed_face_control() != &*control)
        throw std::runtime_error("The scientific cabinet did not expose its control after opening");
    std::size_t tuned{};
    for (const auto& coarse : scene.face_controls) {
        if (!scene.map_machine || !coarse.owner.starts_with("lab_scope_cabinet/") ||
            coarse.machine != "crt_tone_source.oscillator" || coarse.action != "coarse") continue;
        const auto start = scene.map_machine->tone_frequency(coarse.owner);
        if (!start) continue;
        const auto fine = std::find_if(scene.face_controls.begin(),scene.face_controls.end(),[&](const auto& region) {
            return region.owner == coarse.owner && region.action == "fine";
        });
        if (fine == scene.face_controls.end()) throw std::runtime_error("Tone generator lost its fine encoder");
        const auto aim = [&](const FaceControl& knob) {
            scene.place_for_verification(knob.center+knob.normal*.65);
            const auto direction = knob.normal*-1.;
            scene.look((std::atan2(direction[2],direction[0])-walk.yaw)/walk.sensitivity,
                       (walk.pitch-std::asin(direction[1]))/walk.sensitivity);
        };
        aim(coarse);
        if (scene.aimed_face_control() != &coarse || !scene.use_face_control(4) ||
            scene.map_machine->tone_frequency(coarse.owner) != *start+4.)
            throw std::runtime_error("Coarse tuning did not reach the tone oscillator table");
        aim(*fine);
        if (scene.aimed_face_control() != &*fine || !scene.use_face_control(0,true) ||
            !scene.drag_face_control(-6.) ||
            std::abs(scene.map_machine->tone_frequency(coarse.owner).value()-(*start+4.01)) > 1e-9)
            throw std::runtime_error("Fine tuning drag did not reach the tone oscillator table");
        scene.release_face_control();
        if (!scene.use_face_control(-1)) throw std::runtime_error("Cannot restore fine tuning");
        aim(coarse);
        if (!scene.use_face_control(-4) || scene.map_machine->tone_frequency(coarse.owner) != start)
            throw std::runtime_error("Cannot restore coarse tuning");
        ++tuned;
    }
    const auto center = point(scene.walking().poses.at(door->pose),door->threshold);
    const auto normal = direction(scene.walking().poses.at(door->pose),door->normal);
    scene.place_for_verification(center+normal*.5);
    const auto look = normal*-1.;
    scene.look((std::atan2(look[2],look[0])-walk.yaw)/walk.sensitivity,
               (walk.pitch-std::asin(look[1]))/walk.sensitivity);
    if (scene.use_and_wait() != &*door) throw std::runtime_error("Use did not close the scientific cabinet");
    for (int frame = 0; frame < 140; ++frame) scene.move_doors(1./120.);
    if (door->value != 0.) throw std::runtime_error("The scientific cabinet did not close");
    std::ofstream report(folder/"cabinet-access.txt");
    report << "The closed scientific cabinet blocked a mapped control. The normal use action opened"
              " the door and exposed the same control, then closed it again.\n";
    if (tuned) report << tuned << " tone generators accepted coarse wheel and fine drag on their running Nodus tables.\n";
}

void verify_office_studio_door(Scene& scene, Renderer& renderer, const std::filesystem::path& receipt) {
    scene.reset();
    const auto& walk = scene.walking();
    const auto door = std::find_if(walk.doors.begin(), walk.doors.end(),
                                  [](const auto& entry) { return entry.name == "office_studio_entry"; });
    if (door == walk.doors.end() || door->value != 0.)
        throw std::runtime_error("The office to Studio entrance is missing or starts open");
    const double wall = door->threshold[0];
    const auto arrive = [&](double offset, double yaw) {
        scene.stop();
        scene.place_for_verification(door->threshold + Vec{offset,WalkWorld::eye_height,0.});
        scene.look((yaw-walk.yaw)/walk.sensitivity,walk.pitch/walk.sensitivity);
    };
    const auto advance = [&](int frames, bool walking) {
        for (int i=0; i<frames; ++i) {
            scene.move_doors(1./120.);
            if (walking) scene.walk(1./120.,1.,0.,false,false);
        }
    };
    arrive(.62,std::numbers::pi);
    advance(80,true);
    if (walk.position[0] <= wall || scene.use_and_wait() != &*door)
        throw std::runtime_error("The closed Studio door failed to block the office approach or respond to Use");
    advance(120,false);
    arrive(.62,std::numbers::pi);
    advance(70,true);
    if (walk.position[0] >= wall-.20)
        throw std::runtime_error("The open Studio door blocked the office-to-studio route");
    arrive(-.62,0.);
    advance(70,true);
    if (walk.position[0] <= wall+.20)
        throw std::runtime_error("The open Studio door blocked the studio-to-office route");
    std::ofstream(receipt) << "Office door blocked the walking camera when closed, responded to Use, "
                              "and cleared both directions when open.\n";
    if (walk.curtains.empty() || !scene.machine_walking())
        throw std::runtime_error("Studio curtain verification needs the placed Walk / Collide board and cloth track");
    const auto& curtain = walk.curtains.front();
    const auto& cloth = scene.curtain_meshes.front();
    scene.stop();
    scene.place_for_verification(curtain.pull - Vec{0.,0.,1.});
    scene.look((std::numbers::pi/2-walk.yaw)/walk.sensitivity,walk.pitch/walk.sensitivity);
    for (const bool target : {false,true}) {
        scene.use_and_wait();
        if (curtain.target_open != target) throw std::runtime_error("Use did not move the curtain pull");
        advance(120,false);
        if (cloth.sample == curtain.open_frame || cloth.sample == 0 || cloth.sample == curtain.close_frame)
            throw std::runtime_error("The curtain skipped its intermediate baked poses");
        advance(115,false);
        if (cloth.sample != (target ? curtain.open_frame : curtain.close_frame))
            throw std::runtime_error("The curtain did not reach its settled pose");
        renderer.upload_sheet_meshes();
        std::vector<float> presented(cloth.vertices.size());
        renderer.gl.BindBuffer(GL_ARRAY_BUFFER,renderer.mesh_buffer);
        renderer.gl.GetBufferSubData(GL_ARRAY_BUFFER,cloth.first*6*sizeof(float),presented.size()*sizeof(float),
                                     presented.data());
        if (presented != cloth.vertices) throw std::runtime_error("SDL did not draw from the current curtain mesh");
    }
    std::ofstream(receipt,std::ios::app) << "Walk / Collide handled the bay-window pull in both directions and "
                                          "the renderer uploaded the matching baked mesh range.\n";
    if (!curtain.socket) throw std::runtime_error("The curtain has no simulation card socket");
    const auto card = std::find_if(scene.inventory_parts.begin(),scene.inventory_parts.end(),
                                  [](const auto& part) { return part.override_card; });
    if (card == scene.inventory_parts.end()) throw std::runtime_error("Missing manufactured spring fabric card");
    auto& map = *scene.map_machine;
    const auto aim = [&](const Vec& point) {
        scene.place_for_verification(point-Vec{0.,0.,.70});
        scene.look((std::numbers::pi/2-walk.yaw)/walk.sensitivity,walk.pitch/walk.sensitivity);
    };
    const auto item = static_cast<std::size_t>(card-scene.inventory_parts.begin());
    aim(card->center);
    if (scene.aimed_inventory_part() != item || !scene.use_inventory_part() ||
        !map.inventory_carried_here(item) || !map.equip_inventory_item(item))
        throw std::runtime_error("Cannot pick up and equip the fabric card");
    const auto& socket = scene.inventory_parts[*curtain.socket];
    aim(socket.center);
    if (scene.aimed_inventory_part() != curtain.socket || !scene.use_inventory_part() ||
        map.installed_panel_boards()[*curtain.socket] != item+1)
        throw std::runtime_error("The compatible fabric card did not seat");
    advance(10,false);
    if (curtain.positions.empty() || !cloth.revision.starts_with("live-"))
        throw std::runtime_error("The installed Nodus card did not publish a cloth mesh");
    const auto before = curtain.positions;
    aim(curtain.pull);
    scene.use_and_wait();
    advance(90,false);
    if (curtain.target_open || curtain.positions == before || !cloth.revision.starts_with("live-"))
        throw std::runtime_error("The live fabric did not follow the curtain pull");
    renderer.upload_sheet_meshes();
    std::vector<float> presented(cloth.vertices.size());
    renderer.gl.BindBuffer(GL_ARRAY_BUFFER,renderer.mesh_buffer);
    renderer.gl.GetBufferSubData(GL_ARRAY_BUFFER,cloth.first*6*sizeof(float),presented.size()*sizeof(float),presented.data());
    if (presented != cloth.vertices) throw std::runtime_error("The renderer missed the Nodus card's live frame");
    aim(socket.center);
    if (!scene.use_inventory_part() || map.installed_panel_boards()[*curtain.socket] != 0)
        throw std::runtime_error("The spring fabric card did not unplug");
    advance(10,false);
    if (!curtain.positions.empty() || cloth.revision.starts_with("live-"))
        throw std::runtime_error("The curtain did not resume its baked pose after unplugging");
    std::ofstream(receipt,std::ios::app) << "Picked up and seated the fabric card through Living Map inventory. Its tensor "
                                          "FIFO drove the live cloth mesh through the shared state library, and removing "
                                          "the card restored the baked track.\n";
}

// Only proofs wait for the exact revision being compared. Play takes the last available snapshot.
void settle_view(Scene& scene, int width, int height, double exposure) {
    auto& map = *scene.map_machine;
    auto& rack = *map.views();
    rack.update(scene.view_pose(),scene.fov,double(width)/height,exposure,scene.lights.size());
    const auto deadline = SDL_GetTicksNS()+10'000'000'000ULL;
    while (!rack.guidance_current() || rack.override_revision() != rack.revision()) {
        if (SDL_GetTicksNS() >= deadline)
            throw std::runtime_error("Geometry proof missed Camera or Walk revision " + std::to_string(rack.revision()) +
                " (walk " + std::to_string(rack.override_revision()) + ")");
        map.idle(1./120.);
        SDL_Delay(1);
    }
}

std::size_t verify_shadow_depth(Renderer& renderer, std::span<const Mat> shadow_views,
                                std::span<const std::uint32_t> masks) {
    // Compare the exact production shadow pass without overwriting the live point-light atlas.
    auto& gl = renderer.gl;
    GLuint proof_texture{};
    glGenTextures(1,&proof_texture);
    shadow_atlas(gl,proof_texture,live_shadow_unit,mesh_shadow_size,1);
    const auto read_depth = [&] {
        std::vector<float> depth(mesh_shadow_size*mesh_shadow_size);
        glGetTexImage(GL_TEXTURE_2D_ARRAY,0,GL_DEPTH_COMPONENT,GL_FLOAT,depth.data());
        if (glGetError() != GL_NO_ERROR) throw std::runtime_error("Cannot read verification depth texture");
        return depth;
    };
    std::size_t verified_shadow_casters{};
    bool compared_shadow{};
    glEnable(GL_DEPTH_TEST);
    for (int face = 0; face < int(shadow_views.size()); ++face) {
        const auto mask = renderer.caster_mask(masks,face);
        if (mask.empty()) throw std::runtime_error("The shadow view missed the Geometry Filter fiber");
        renderer.shadow_pass(shadow_views[face],0,mask,proof_texture,mesh_shadow_size);
        const auto filtered = read_depth();
        const auto casters = std::accumulate(renderer.caster_draws.begin(),renderer.caster_draws.end(),
            std::size_t{},[](std::size_t count,const Draw& draw) { return count+draw.instances; });
        renderer.shadow_pass(shadow_views[face],0,{},proof_texture,mesh_shadow_size);
        if (filtered != read_depth()) throw std::runtime_error("Geometry Filter changed point-shadow depth");
        if (casters < renderer.opaque_instances.size() &&
            std::any_of(filtered.begin(),filtered.end(),[](float depth) { return depth < 1.f; })) {
            compared_shadow = true;
            verified_shadow_casters = casters;
        }
    }
    if (!compared_shadow) throw std::runtime_error("The test light did not exercise filtered shadow casters");
    glBindTexture(GL_TEXTURE_2D_ARRAY,renderer.live_shadow_texture);
    glDeleteTextures(1,&proof_texture);
    return verified_shadow_casters;
}

void verify_view_fibers(Scene& scene, Renderer& renderer, const std::filesystem::path& receipt) {
    auto& map = *scene.map_machine;
    auto& rack = *map.views();
    constexpr int width=640, height=360;
    const auto output = capture_target(renderer,width,height);
    const auto change = [&](const std::string& name, bool seat) {
        const auto plug = std::ranges::find_if(scene.inventory_parts,[&](const auto& p) {
            return p.identity == "house_fiber/"+name+".tx";
        });
        if (plug == scene.inventory_parts.end() ||
            map.use_inventory_part(plug-scene.inventory_parts.begin()) != (seat ? 2 : 1) || rack.connected(name) != seat)
            throw std::runtime_error("Cannot change inventory lead "+name);
    };
    const auto view = [&]() -> const ViewRack::Plan& {
        return rack.update(scene.view_pose(),scene.fov,double(width)/height,0.,scene.lights.size());
    };
    settle_view(scene,width,height,0.);
    const auto before = view();
    if (before.visible == std::vector<double>(rack.geometry_group_mask().begin(),rack.geometry_group_mask().end()))
        throw std::runtime_error("No camera culling before unplug");
    scene.place_for_verification(scene.walking().position);
    const auto& placed = view();
    if (!rack.guidance_current() && !std::ranges::equal(placed.visible,rack.geometry_group_mask()))
        throw std::runtime_error("Teleport retained the previous room's visibility");
    settle_view(scene,width,height,0.);
    change("shadow_masks",false);
    const auto& lights = scene.light_sources(studio_light_slots);
    std::vector<Mat> faces;
    renderer.append_point_shadow_views(faces,std::span(lights).subspan(renderer.wall ? 2 : 1,1));
    const auto fallback = rack.shadow_casters(faces);
    if (fallback.empty() || rack.shadow_filtered()) throw std::runtime_error("Missing Blueprint shadow fallback");
    for (int i=0;i<4;++i) {
        scene.look(.035/scene.walking().sensitivity,0.);
        const auto& moving = view();
        if (!moving.from_filter || moving.direction == before.direction)
            throw std::runtime_error("A missing shadow cable stopped Camera movement");
        renderer.draw(width,height,true,0.,output);
    }
    settle_view(scene,width,height,0.);
    const auto pixels = read_camera(width,height,{});
    change("shadow_masks",true);
    auto masks = rack.shadow_casters(faces,true);
    for (int frame = 0; frame < 600 && !rack.shadow_filtered(); ++frame) {   // the Filter answers in the house tick
        map.idle(1./120.);
        masks = rack.shadow_casters(faces,true);
    }
    if (!rack.shadow_filtered() || masks == fallback || masks.size() != fallback.size())
        throw std::runtime_error("No fresh filtered shadow after reconnection");
    const auto casters = verify_shadow_depth(renderer,faces,masks);
    const auto reused = rack.shadow_casters(faces);
    if (!rack.shadow_filtered() || masks != reused) throw std::runtime_error("Lost held shadow mask");
    std::swap(faces.front(),faces.back());
    if (rack.shadow_casters(faces) != fallback || rack.shadow_filtered())
        throw std::runtime_error("A stale shadow face reached the wrong light");
    change("camera_plan",false);
    scene.look(.1/scene.walking().sensitivity,0.);
    const auto& backup = view();
    if (backup.from_filter || !std::ranges::equal(backup.visible,rack.geometry_group_mask()))
        throw std::runtime_error("No Blueprint fallback after plan unplug");
    renderer.draw(width,height,true,0.,output);
    if (pixels == read_camera(width,height,{})) throw std::runtime_error("Unplugged camera stopped drawing");
    change("camera_plan",true);
    settle_view(scene,width,height,0.);
    renderer.draw(width,height,true,0.,output);
    if (!renderer.frame_filtered) throw std::runtime_error("Missing restored Phong frame");
    std::ofstream(receipt) << "Camera and Walk matched revision " << rack.revision()
        << ". Six depth faces matched full geometry, " << casters << " / " << renderer.opaque_instances.size()
        << " casters on a culled face. Four moving Phong draws without shadow masks. Blueprint backup, six filtered faces, held mask, "
           "reordered-face rejection, plan unplug and restored filtered Phong draw passed.\n";
}

int verify(Window& window, Scene& scene, Renderer& renderer, const std::filesystem::path& receipt) {
    constexpr double dt = 1.0/120;
    int width{}, height{};
    SDL_GetWindowSizeInPixels(window.window, &width, &height);
    const GLuint output = capture_target(renderer, width, height);
    const auto capture = [&](const std::filesystem::path& path, bool changed) {
        renderer.draw(width, height, changed, 0, output);
        return read_camera(width, height, path);
    };
    const Vec spawn = scene.walking().position, forward = scene.heading();
    const auto spawn_pixel = scene.monitor ? scene.monitor->player_pixel(scene.walking()) : Point2{};
    auto* map = scene.map_machine.get();
    const bool has_roster = scene.monitor && scene.monitor->roster && map;
    const auto occupant = [&](std::string_view identity) {
        const auto people = map->occupants();
        const auto found = std::find_if(people.begin(), people.end(), [&](const auto& person) {
            return person.identity == identity;
        });
        if (found == people.end()) throw std::runtime_error("MapState is missing " + std::string(identity));
        return *found;
    };
    const auto resident = has_roster ? occupant("Resident") : MapOccupant{};
    const auto player_start = has_roster ? occupant("Player") : MapOccupant{};
    const auto map_revision = [&] {
        return map ? map->read_rest(map->game_address(), map->game_port(), "/map/revision").value_or(-1) : -1;
    };
    if (map && (map->room() != "rear_path" || map_revision() != 0))
        throw std::runtime_error("The placed map machine did not serve the entrance spawn");
    const double feet_before = spawn[1]-scene.walking().height();
    for (const auto [stance,height] : {std::pair{WalkStance::bend,WalkWorld::bend_eye_height},
                                      {WalkStance::crouch,WalkWorld::crouch_eye_height},
                                      {WalkStance::standing,WalkWorld::eye_height}}) {
        for (int i=0; i<36; ++i) scene.walk(dt,0,0,false,false,stance);
        const auto& walk = scene.walking();
        const double lean = dot(walk.eye()-walk.position,forward);
        if (std::abs(walk.height()-height) > 1e-6 ||
            std::abs(walk.position[1]-walk.height()-feet_before) > .02 ||
            (stance == WalkStance::bend ? lean < .10 : std::abs(lean) > 1e-6))
            throw std::runtime_error("The walker did not settle into its bend, crouch, or standing pose");
    }
    scene.reset();
    const auto closed_frame = capture(receipt.parent_path()/"entrance-closed.bmp", true);
    auto advance = [&](int steps) {
        for (int i = 0; i < steps; ++i) {
            scene.move_doors(dt);
            scene.walk(dt, 1, 0, false, false);
        }
    };
    advance(120);
    const Vec stopped = scene.walking().position;
    if (map && map_revision() != 0) throw std::runtime_error("MapState advanced through the closed entrance");
    const Door* door = scene.use_and_wait();
    if (!door || door->name != "house_entry" || dot(stopped-spawn, forward) >= .6)
        throw std::runtime_error("Closed house entrance failed to block the walking camera");
    for (int i = 0; i < 150; ++i) scene.move_doors(dt);
    scene.place_for_verification(spawn);
    const auto open_frame = capture(receipt.parent_path()/"entrance-open.bmp", true);
    scene.place_for_verification(stopped);
    advance(135);
    const double open_travel = dot(scene.walking().position-stopped, forward);
    if (door->value != door->open || open_travel < 1.75)
        throw std::runtime_error("The open house entrance failed to clear the walking camera");
    const auto traversed_room = map ? map->room() : std::string{};
    const auto traversed_revision = map_revision();
    const auto traversed_slot = map ? map->read_rest(map->game_address(), map->game_port(), "/map/state").value_or(-1) : -1;
    if (map && (traversed_room != "entry_gallery" || traversed_revision != 1 || traversed_slot < 0))
        throw std::runtime_error("The placed map chip did not serve the entered room through its REST declaration");
    if (has_roster && (occupant("Player").room != traversed_room || occupant("Player").feet == player_start.feet ||
                       occupant("Resident").feet != resident.feet))
        throw std::runtime_error("MapState occupants did not track their independent positions");
    if (scene.monitor && !has_roster && scene.monitor->player_pixel(scene.walking()) == spawn_pixel)
        throw std::runtime_error("The LCD player marker did not follow the walking pose");
    const auto inside_frame = capture(receipt.parent_path()/"entrance-inside.bmp", false);
    if (closed_frame == open_frame || inside_frame.empty() ||
        std::all_of(inside_frame.begin(), inside_frame.end(), [&](Uint32 p) { return p == inside_frame.front(); }))
        throw std::runtime_error("SDL Studio renders did not show the door motion and interior");
    glFinish();
    const auto frame_start = SDL_GetTicksNS();
    for (int i = 0; i < 12; ++i) renderer.draw(width, height, false, 0, output);
    glFinish();
    const double frame_ms = double(SDL_GetTicksNS()-frame_start)/12e6;

    scene.reset();
    if (scene.use_and_wait() != door) throw std::runtime_error("Could not close the Studio entrance again");
    for (int i = 0; i < 150; ++i) scene.move_doors(dt);
    advance(120);
    if (door->value != 0 || std::abs(dot(scene.walking().position-stopped, forward)) > 1e-4)
        throw std::runtime_error("Closing the Studio entrance did not restore its collision");
    const double reclosed_travel = dot(scene.walking().position-spawn, forward);

    std::ostringstream resident_report;
    if (map && map->resident_installed()) {
        map->verify_resident_bridge(resident_report);
        const auto local_position = scene.walking().position;
        const auto local_room = map->room();
        if (!map->update_occupant("Resident",spawn-Vec{0,WalkWorld::eye_height,0},"rear_path"))
            throw std::runtime_error("Cannot seed Resident entrance verification");
        const auto send = [&](const WalkCommand& command) {
            if (!map->resident_submit(command)) throw std::runtime_error("Resident order FIFO is full");
            for (int step = 0; step < 12; ++step) {
                map->idle(dt);
                if (const auto receipt = map->resident_receipt()) return *receipt;
            }
            throw std::runtime_error("No Resident walk receipt");
        };
        const auto& walk = scene.walking();
        send({WalkOperation{}});
        send({WalkOperation::look,{(std::atan2(forward[2],forward[0])-walk.yaw)/walk.sensitivity,
              -std::asin(forward[1])/walk.sensitivity}});
        const auto use = [&] {
            const auto result = send({WalkOperation::use});
            if (result[1] != static_cast<double>(door-scene.walking().doors.data()))
                throw std::runtime_error("Resident did not reach the house entrance interaction");
            for (int i = 0; i < 150; ++i) scene.move_doors(dt);
        };
        if (door->target != 0.) use();
        for (int i = 0; i < 120; ++i) send({WalkOperation::walk,{dt,1.,0.,0.}});
        const auto blocked = occupant("Resident");
        if (blocked.room != "rear_path" || dot(blocked.feet-(spawn-Vec{0,WalkWorld::eye_height,0}),forward) >= .6)
            throw std::runtime_error("Resident crossed the closed entrance");
        use();
        for (int i = 0; i < 135; ++i) send({WalkOperation::walk,{dt,1.,0.,0.}});
        const auto entered = occupant("Resident");
        const auto avatar = scene.walking().poses.at(scene.avatar_pose);
        if (entered.room != "entry_gallery" || dot(entered.feet-blocked.feet,forward) < 1.75 ||
            scene.walking().position != local_position || map->room() != local_room ||
            std::abs(avatar[12]-entered.feet[0]) > 1e-5 || std::abs(avatar[14]-entered.feet[2]) > 1e-5)
            throw std::runtime_error("Resident traversal, local player independence, or projected pose was incorrect");
        resident_report << "Resident orders and receipts crossed the three rack fibers. The same Walk / Collide blocked the "
               "closed door, opened it on Resident use, crossed into entry_gallery and drove the Avatar Projector.\n";
        if (!map->update_occupant("Resident",blocked.feet,blocked.room))
            throw std::runtime_error("Cannot return Resident to the entrance for verification cleanup");
        send({WalkOperation::look,{(std::atan2(forward[2],forward[0])-walk.yaw)/walk.sensitivity,
              -std::asin(forward[1])/walk.sensitivity}});
        use();
        if (!map->update_occupant("Resident",resident.feet,resident.room))
            throw std::runtime_error("Cannot restore the Resident spawn");
        send({WalkOperation{}});
        std::fputs(resident_report.str().c_str(),stdout);
    }
    if (std::getenv("NODUS_VERIFY_RESIDENT_RACK")) {
        if (resident_report.str().empty()) throw std::runtime_error("The placed Resident rack is missing");
        std::ofstream out(receipt);
        out << resident_report.str();
        if (!out) throw std::runtime_error("Could not write the Resident rack receipt");
        return 0;
    }


    const auto garage = std::find_if(scene.walking().doors.begin(), scene.walking().doors.end(),
                                    [](const Door& candidate) { return candidate.name == "garage_yard"; });
    if (garage == scene.walking().doors.end() || garage->track.empty())
        throw std::runtime_error("Missing authored Studio garage track");
    const auto panel = std::find_if(scene.walking().colliders.begin(), scene.walking().colliders.end(),
                                    [&](const Collider& box) { return box.pose == garage->pose; });
    if (panel == scene.walking().colliders.end()) throw std::runtime_error("Studio garage has no moving panel collider");
    const double bottom = panel->minimum[1];
    scene.open_for_verification(garage - scene.walking().doors.begin());
    for (int i = 0; i < 250; ++i) scene.move_doors(dt);
    const double garage_lift = panel->minimum[1]-bottom;
    if (garage_lift < 1.9) throw std::runtime_error("Studio garage collider failed to track its raised panel");
    if (map && !map->walk_identity().empty() && (!scene.machine_walking() || map->walk_commands() < 100))
        throw std::runtime_error("The placed Walk / Collide board did not serve this walk");
    if (scene.monitor) {
        const auto& monitor = *scene.monitor;
        const auto aim_at = [&](const Vec& target, double distance) {
            scene.place_for_verification(target + monitor.normal*distance);
            const Vec aim = monitor.normal * -1.;
            const auto& state = scene.walking();
            scene.look((std::atan2(aim[2], aim[0])-state.yaw)/state.sensitivity,
                       (state.pitch-std::asin(aim[1]))/state.sensitivity);
        };
        if (has_roster) {
            const auto turn = [&](MapConsoleAction action, int ticks = 0) {
                const auto part = std::find_if(monitor.controls.begin(), monitor.controls.end(), [&](const auto& button) {
                    return button.action == action;
                });
                if (part == monitor.controls.end()) throw std::runtime_error("Missing map console control");
                aim_at(part->center, .37);
                if (!(scene.face_controls.empty() ? scene.use_map_console(ticks) : scene.use_face_control(ticks)))
                    throw std::runtime_error("Cannot reach a map console control");
            };
            const auto roster_center = monitor.roster->center;
            const auto face = (monitor.center + roster_center)*.5;
            aim_at(face, .33);
            capture(receipt.parent_path()/"map-console.bmp", true);
            aim_at(face, .78);
            capture(receipt.parent_path()/"map-rack-height.bmp", true);
            turn(MapConsoleAction::seek, 1);
            if (!occupant("Resident").selected) throw std::runtime_error("Seek dial did not select Resident");
            turn(MapConsoleAction::follow);
            if (!map->display_settings().follow ||
                monitor.view(map->display_settings(), resident.feet).crop[2] >= monitor.width*.5)
                throw std::runtime_error("Follow did not crop the selected Resident");
            turn(MapConsoleAction::floor, 1);
            const auto zoom_control = std::find_if(monitor.controls.begin(),monitor.controls.end(),[](const auto& button) {
                return button.action == MapConsoleAction::zoom;
            });
            if (zoom_control == monitor.controls.end()) throw std::runtime_error("Missing map console zoom");
            aim_at(zoom_control->center,.37);
            const bool shared = !scene.face_controls.empty();
            const auto drag = [&](double delta) { return shared ? scene.drag_face_control(delta) : scene.drag_map_dial(delta); };
            if (!(shared ? scene.use_face_control(0,true) : scene.begin_map_dial_drag()) ||
                !drag(-5) || map->display_settings().zoom || !drag(-7))
                throw std::runtime_error("Cannot drag the placed map console dial");
            if (shared) scene.release_face_control();
            else scene.end_map_dial_drag();
            if (drag(-6)) throw std::runtime_error("Released map console dial still captures motion");
            turn(MapConsoleAction::pan_right);
            const auto manual = map->display_settings();
            if (manual.floor != 0 || manual.zoom != 2 || manual.pan_x != 1 || manual.follow)
                throw std::runtime_error("Manual blueprint controls did not reach MapState");
            turn(MapConsoleAction::pan_left);
            if (map->display_settings().pan_x != 0)
                throw std::runtime_error("Pan Left did not reach MapState");
            turn(MapConsoleAction::pan_up);
            if (map->display_settings().pan_y != -1)
                throw std::runtime_error("Pan Up did not reach MapState");
            turn(MapConsoleAction::pan_down);
            if (map->display_settings().pan_y != 0)
                throw std::runtime_error("Pan Down did not reach MapState");
            turn(MapConsoleAction::zoom, -2);
            turn(MapConsoleAction::floor, -1);
            turn(MapConsoleAction::freeze);
            if (!(occupant("Resident").flags & MapOccupant::frozen) ||
                map->update_occupant("Resident", resident.feet+Vec{.1,0,0}, resident.room))
                throw std::runtime_error("Frozen Resident accepted a pose");
            turn(MapConsoleAction::freeze);
            turn(MapConsoleAction::mute);
            if (!(occupant("Resident").flags & MapOccupant::muted))
                throw std::runtime_error("Mute control did not reach Resident's map state");
            turn(MapConsoleAction::mute);
            turn(MapConsoleAction::teleport);
            const auto player = occupant("Player");
            if (occupant("Resident").feet != player.feet || occupant("Resident").room != player.room ||
                !map->update_occupant("Resident", resident.feet, resident.room))
                throw std::runtime_error("Teleport did not set the selected occupant's location");
            if (!map->update_occupant("Console test guest", player.feet, player.room))
                throw std::runtime_error("MapState did not accept a new occupant");
            turn(MapConsoleAction::seek, 1);
            if (!occupant("Console test guest").selected) throw std::runtime_error("Seek did not include the new user");
            turn(MapConsoleAction::ban);
            if (map->occupants().size() != 2 || map->update_occupant("Console test guest", player.feet, player.room))
                throw std::runtime_error("Banned user stayed in the active roster");
            const auto people = map->occupants();
            std::vector<Vec> feet;
            for (const auto& person : people) feet.push_back(person.feet);
            const auto markers = monitor.markers(feet);
            for (std::size_t i = 0; i < people.size(); ++i) {
                if (people[i].identity != "Resident") continue;
                const auto& p = markers[i];
                const auto target = monitor.center +
                    monitor.right*((p[0]/monitor.width-.5)/dot(monitor.right, monitor.right)) +
                    monitor.up*((.5-p[1]/monitor.height)/dot(monitor.up, monitor.up));
                aim_at(target, .37);
                if (!scene.touch_map_console() || !occupant("Resident").selected)
                    throw std::runtime_error("Touching the Resident marker did not select it");
            }
        } else {
            aim_at(monitor.center, .27);
            capture(receipt.parent_path()/"map-console.bmp", true);
        }
    }
    const bool used_machine = scene.machine_walking();
    const auto machine_commands = map ? map->walk_commands() : 0;
    bool verified_wall = false, verified_light_panel = false, verified_quality = false;
    int verified_light_knobs{};
    std::size_t high_triangles{}, standard_triangles{};
    std::size_t rack_high_triangles{}, rack_standard_triangles{}, rack_detail_pixels{};
    std::size_t live_shadow_pixels{};
    std::size_t verified_shadow_casters{};
    std::size_t visible_instances{}, exposure_passes{}, scene_occluded{}, turned_scene_occluded{};
    if (scene.projection && map && map->blueprint()) {
        const auto& screen = *scene.projection;
        constexpr int projector_width = 1920, projector_height = 1080;
        const auto projector_framebuffer = capture_target(renderer, projector_width, projector_height);
        const auto capture_projector = [&](const char* name, bool changed, double exposure = 0.) {
            // A screenshot taken immediately after a test teleport must use that pose's visibility.
            settle_view(scene,projector_width,projector_height,exposure+map->phong_panel().exposure_trim);
            renderer.draw(projector_width, projector_height, changed, exposure, projector_framebuffer);
            return read_camera(projector_width, projector_height, receipt.parent_path()/name);
        };
        const auto desk_front = unit(Vec{screen.normal[0], 0., screen.normal[2]});
        const auto aim = [&](const Vec& at, const Vec& eye) {
            scene.place_for_verification(eye);
            const auto heading = unit(at-eye);
            const auto& camera = scene.walking();
            scene.look((std::atan2(heading[2], heading[0])-camera.yaw)/camera.sensitivity,
                       (camera.pitch-std::asin(heading[1]))/camera.sensitivity);
        };
        const auto standing = screen.center + desk_front*.86 + Vec{0., .46, 0.};
        const auto quality = std::find_if(scene.face_controls.begin(),scene.face_controls.end(),[](const auto& control) {
            return (control.machine == "geometry" && control.action == "detail") ||
                   (control.machine == "nodus.studio.geometry.filter" && control.action == "mesh_detail");
        });
        if (quality != scene.face_controls.end()) {
            if (!map->views() || !map->views()->high_detail() || !renderer.high_detail)
                throw std::runtime_error("Machine mesh detail did not default to High");
            const auto triangles = [&] {
                std::size_t count{};
                for (const auto& part : renderer.opaque) count += std::size_t(part.count/3)*part.instances;
                for (const auto& [draw,_] : renderer.glass) count += draw.count/3;
                return count;
            };
            high_triangles = triangles();
            aim(quality->center,quality->center+quality->normal*.49);
            if (!scene.use_face_control(0,true) || !scene.drag_face_control(6.) ||
                map->views()->high_detail()) throw std::runtime_error("Geometry Filter knob did not select Standard");
            scene.release_face_control();
            renderer.draw(width,height,false,0,output);
            standard_triangles = triangles();
            if (renderer.high_detail || standard_triangles >= high_triangles)
                throw std::runtime_error("Camera did not draw the Standard mesh ranges selected by the Geometry Filter");
            if (!scene.use_face_control(1)) throw std::runtime_error("Geometry Filter control missed its High detent");
            renderer.draw(width,height,true,0,output);
            if (!renderer.high_detail || triangles() != high_triangles)
                throw std::runtime_error("The Camera did not restore High machine meshes");
            verified_quality = true;
        }
        const auto phong_knob = [&](std::string_view action) {
            return std::find_if(scene.face_controls.begin(),scene.face_controls.end(),[&](const auto& control) {
                return (control.machine == "phong" || control.machine == "nodus.studio.phong.panel") &&
                       control.action == action;
            });
        };
        const auto ev = phong_knob("ev"), radius = phong_knob("softness"), coverage = phong_knob("coverage");
        if (ev != scene.face_controls.end()) {
            if (radius == scene.face_controls.end() || coverage == scene.face_controls.end())
                throw std::runtime_error("Phong panel is missing a shadow control");
            const auto original = map->phong_panel();
            aim(ev->center,ev->center+ev->normal*.44);
            if (!scene.use_face_control(0,true) || !scene.drag_face_control(-12.) ||
                map->phong_panel().exposure_trim != original.exposure_trim+.5)
                throw std::runtime_error("Phong exposure dial did not update the raster board");
            scene.release_face_control();
            renderer.draw(width,height,false,0,output);
            if (renderer.panel_settings.exposure_trim != map->phong_panel().exposure_trim ||
                map->views()->update(scene.view_pose(),scene.fov,double(width)/height,.5,scene.lights.size()).exposure != .5)
                throw std::runtime_error("Player Camera did not draw the Phong exposure trim");
            if (!scene.use_face_control(-2)) throw std::runtime_error("Cannot restore the Phong exposure dial");
            aim(radius->center,radius->center+radius->normal*.44);
            if (!scene.use_face_control(1) || map->phong_panel().shadow_radius != original.shadow_radius+.25 ||
                !scene.use_face_control(-1))
                throw std::runtime_error("Phong shadow filter dial did not update the raster board");
            const auto center = (ev->center+radius->center)*.5+ev->up*.12;
            aim(center,center+ev->normal*.57+ev->right*.065);
            capture_projector("rack-render-panel.bmp",true,.55);
            // The annex lamp is behind the faceplate. Compare the rack's
            // shadow on the floor in front, where that lamp actually shines.
            const auto aim_floor = [&] {
                aim(center-ev->up*.96+ev->normal*.25,center+ev->normal*1.15+ev->right*.31+ev->up*.34);
            };
            aim_floor();
            const auto fast = capture_projector("rack-shadow-fast.bmp",true,.55);
            // Read the isolated depth reference before allocating the large live atlas.
            const auto& lights = scene.light_sources(studio_light_slots);
            const auto first_point = std::span(lights).subspan(renderer.wall ? 2 : 1,1);
            std::vector<Mat> shadow_views;
            renderer.append_point_shadow_views(shadow_views,first_point);
            auto masks = map->views()->shadow_casters(shadow_views,true);
            for (int frame = 0; frame < 600 && !map->views()->shadow_filtered(); ++frame) {
                map->idle(1./120.);
                masks = map->views()->shadow_casters(shadow_views,true);
            }
            if (!map->views()->shadow_filtered()) throw std::runtime_error("No exact proof shadow reply");
            verified_shadow_casters = verify_shadow_depth(renderer,shadow_views,masks);
            std::fprintf(stderr,"Verified all six shadow depths, %zu / %zu casters on a culled face.\n",
                         verified_shadow_casters,renderer.opaque_instances.size());
            aim(coverage->center,coverage->center+coverage->normal*.44);
            if (!scene.use_face_control(1) || !map->phong_panel().full_shadows)
                throw std::runtime_error("Phong shadow selector did not reach the raster board");
            aim(center,center+ev->normal*.57+ev->right*.065);
            capture_projector("rack-render-panel-full.bmp",true,.55);
            aim_floor();
            const auto full = capture_projector("rack-shadow-full.bmp",false,.55);
            if (!renderer.live_shadow_texture)
                throw std::runtime_error("The Phong board did not build live point-light shadow maps");
            const auto brightness = [](Uint32 color) {
                return int(color & 255u)+int(color>>8 & 255u)+int(color>>16 & 255u);
            };
            for (std::size_t i=0; i<fast.size(); ++i)
                if (brightness(fast[i])-brightness(full[i]) > 12) ++live_shadow_pixels;
            if (!live_shadow_pixels) throw std::runtime_error("Full live shadows did not affect the rack view");
            aim(coverage->center,coverage->center+coverage->normal*.44);
            if (!scene.use_face_control(-1)) throw std::runtime_error("Cannot restore Fast live shadows");
            if (const auto aa = phong_knob("aa"); aa != scene.face_controls.end()) {
                aim(aa->center,aa->center+aa->normal*.44);
                if (!scene.use_face_control(-3) || map->phong_panel().samples != 0)
                    throw std::runtime_error("Phong antialiasing selector did not reach Off");
                aim(center,center+ev->normal*.57+ev->right*.065);
                const auto unsampled = capture_projector("phong-antialias-off.bmp",true,.55);
                aim(aa->center,aa->center+aa->normal*.44);
                if (!scene.use_face_control(2) || map->phong_panel().samples != 4)
                    throw std::runtime_error("Phong antialiasing selector did not reach 4x");
                aim(center,center+ev->normal*.57+ev->right*.065);
                const auto sampled = capture_projector("phong-antialias-4x.bmp",true,.55);
                if (renderer.preview_msaa.samples() < 2 || sampled == unsampled)
                    throw std::runtime_error("The Phong chip did not render a multisample view");
            }
        }
        aim(screen.center, standing);
        const auto map_frame = capture_projector("blueprint-map-channel.bmp", true);
        const auto button = std::find_if(screen.controls.begin(), screen.controls.end(), [](const auto& control) {
            return control.command == 2;
        });
        if (button == screen.controls.end()) throw std::runtime_error("Reference channel button is missing");
        aim(button->center, standing);
        if (!(scene.face_controls.empty() ? scene.use_blueprint() : scene.use_face_control()) ||
            map->blueprint()->channel() != 1)
            throw std::runtime_error("The placed Blueprint selector failed");
        aim(screen.center, standing);
        const auto ref = capture_projector("blueprint-reference-channel.bmp", false);
        if (map_frame == ref) throw std::runtime_error("Blueprint projector showed the same image on both channels");
        const auto chamber_control = [&](std::string_view action) {
            return std::find_if(scene.face_controls.begin(),scene.face_controls.end(),[&](const auto& control) {
                return (control.machine == "nodus.studio.light" ||
                        (control.machine == "light" && control.owner.ends_with("/light"))) &&
                       control.action == action;
            });
        };
        const auto rate = chamber_control("rate");
        if (rate != scene.face_controls.end()) {
            auto* library = map->blueprint();
            for (std::size_t i = 0; i < library->card_count() && library->card().identity != rate->owner; ++i)
                library->control(4);
            if (library->card().identity != rate->owner)
                throw std::runtime_error("Blueprint Desk is missing Light's faceplate map");
            capture_projector("blueprint-light-faceplate.bmp",false);
            const auto hold = chamber_control("hold");
            const auto link = chamber_control("link");
            if (hold == scene.face_controls.end()) throw std::runtime_error("Light has no placed Hold button");
            if (link == scene.face_controls.end()) throw std::runtime_error("Light has no placed Link button");
            const auto speed = map->light_rate();
            const auto before = map->light_surface().value();
            aim(rate->center,rate->center+rate->normal*.43);
            if (!scene.use_face_control(0,true) || !scene.drag_face_control(-12.) ||
                std::abs(map->light_rate()-speed-.30) > 1e-8)
                throw std::runtime_error("Light's 3D Rate drag did not reach the installed board");
            scene.release_face_control();
            if (scene.drag_face_control(-12.)) throw std::runtime_error("Released Light Rate still captures motion");
            aim(hold->center,hold->center+hold->normal*.43);
            if (!scene.use_face_control()) throw std::runtime_error("Light's 3D Hold button missed");
            const auto held_phase = map->light_phase();
            for (int tick=0; tick<8; ++tick) map->idle(1./120.);
            if (map->light_phase() != held_phase || !scene.use_face_control())
                throw std::runtime_error("Light's hold contact did not stop and release the sweep");
            for (int tick=0; tick<150; ++tick) map->idle(1./120.);
            if (map->light_phase() == held_phase) throw std::runtime_error("Light's sweep did not resume");
            aim(link->center,link->center+link->normal*.43);
            if (!scene.use_face_control()) throw std::runtime_error("Light's Link button did not resolve its route");
            const auto after = map->light_surface().value();
            const auto [min,max] = std::minmax_element(after.temperature.begin(),after.temperature.end());
            if (before.temperature == after.temperature || *max-*min < 5. || *min < 295. || !std::isfinite(*max))
                throw std::runtime_error("Light's thermal chip did not evolve a spatial temperature field");
            const auto chamber = rate->center-rate->right*.21;
            aim(chamber,chamber+rate->normal*.53+rate->up*.05+rate->right*.08);
            capture_projector("light-in-the-ray-rack.bmp",true,-1.35);
            const auto servo_knob = [&](std::string_view action) {
                return std::find_if(scene.face_controls.begin(),scene.face_controls.end(),[&](const auto& control) {
                    return (control.machine == "nodus.studio.light.panel" ||
                            (control.machine == "light" && control.owner.ends_with("/light-panel"))) &&
                           control.action == action;
                });
            };
            const auto heat = servo_knob("heat");
            if (heat != scene.face_controls.end()) {
                const auto local_rate = map->light_rate();
                for (const std::string_view action : {"heat","cooling","diffusion","contrast","gain","hull","refresh","rate"}) {
                    const auto knob = servo_knob(action);
                    if (knob == scene.face_controls.end()) throw std::runtime_error("Missing Light knob " + std::string(action));
                    const auto start = map->light_position(action).value();
                    aim(knob->center,knob->center+knob->normal*.49);
                    if (!scene.use_face_control(0,true) || !scene.drag_face_control(-6.) ||
                        map->light_position(action).value() <= start)
                        throw std::runtime_error("Light Controls did not move " + std::string(action));
                    scene.release_face_control();
                    if (action != "rate" && map->light_rate() != local_rate)
                        throw std::runtime_error("A separate DB-25 channel overwrote Light's local sweep setting");
                    if (!scene.use_face_control(-1) || std::abs(map->light_position(action).value()-start) > 1e-8)
                        throw std::runtime_error("Cannot restore Light Controls knob " + std::string(action));
                    ++verified_light_knobs;
                }
                const auto entire_panel = (heat->center+chamber)*.5;
                aim(entire_panel,entire_panel+heat->normal*.69+heat->right*.10);
                capture_projector("light-controls-and-chamber.bmp",true,-.9);
                if (verified_quality) {
                    const bool held_digits = std::exchange(renderer.hold_profile_digits,true);
                    const auto high = capture_projector("rack-detail-high.bmp",true,-.9);
                    rack_high_triangles = renderer.submitted_triangles;
                    if (!renderer.frame_filtered || !renderer.high_detail)
                        throw std::runtime_error("High rack detail did not use the Geometry Filter and Phong boards");
                    map->views()->adjust_detail(-1);
                    const auto standard = capture_projector("rack-detail-standard.bmp",true,-.9);
                    rack_standard_triangles = renderer.submitted_triangles;
                    if (!renderer.frame_filtered || renderer.high_detail ||
                        rack_high_triangles <= rack_standard_triangles)
                        throw std::runtime_error("Standard rack detail did not use the Geometry Filter and Phong boards");
                    for (std::size_t i=0; i<high.size(); ++i) {
                        for (unsigned shift : {0u,8u,16u}) {
                            if (std::abs(int(high[i]>>shift & 255u)-int(standard[i]>>shift & 255u)) <= 3) continue;
                            ++rack_detail_pixels;
                            break;
                        }
                    }
                    map->views()->adjust_detail(1);
                    renderer.hold_profile_digits = held_digits;
                }
            }
            library->control(1);
            library->control(2);
            verified_light_panel = true;
        }
        const auto desk_view = screen.center + desk_front*1.78 + unit(screen.right)*.98 + Vec{0., .46, 0.};
        aim(screen.center - Vec{0., .43, 0.}, desk_view);
        capture_projector("blueprint-drafting-desk.bmp", false);
        if (const auto& wall = scene.wall_projection) {
            const auto key = [&](int command) {
                const auto button = std::find_if(screen.controls.begin(), screen.controls.end(),
                    [&](const auto& control) { return control.command == command; });
                if (button == screen.controls.end()) throw std::runtime_error("Missing Blueprint desk control");
                aim(button->center, standing);
                if (!scene.use_blueprint()) throw std::runtime_error("Blueprint desk control missed");
            };
            const auto wall_eye = wall->target + Vec{.32,.05,-2.65};
            aim(wall->target, wall_eye);
            const auto off = capture_projector("blueprint-wall-off.bmp", false);
            key(6);
            aim(wall->target, wall_eye);
            const auto shown = capture_projector("blueprint-wall-reference.bmp", true);
            key(1);
            aim(wall->target, wall_eye);
            const auto wall_map = capture_projector("blueprint-wall-map.bmp", false);
            const auto& gl = renderer.gl;
            const auto caster = std::find_if(scene.walking().colliders.begin(), scene.walking().colliders.end(),
                [&](const auto& box) { return box.pose == door->pose; });
            if (caster == scene.walking().colliders.end()) throw std::runtime_error("No opaque door for the projection occlusion check");
            const auto initial = scene.walking().poses.at(door->pose);
            const auto occluder = rigid({0,1,0}, 0., caster->center, (wall->lens+wall->target)*.5 + Vec{.46,0.,0.});
            gl.BindBuffer(GL_TEXTURE_BUFFER, renderer.pose_buffer);
            gl.BufferSubData(GL_TEXTURE_BUFFER, door->pose*sizeof(Mat), sizeof(Mat), occluder.data());
            const auto mask = renderer.shadow_masks(std::span(&*renderer.wall,1));
            renderer.shadow_pass(*renderer.wall,1,mask);
            gl.BufferSubData(GL_TEXTURE_BUFFER, door->pose*sizeof(Mat), sizeof(Mat), initial.data());
            const auto blocked = capture_projector("blueprint-wall-shadow.bmp", false);
            const auto brightness = [](Uint32 color) {
                return int(color & 255) + int((color >> 8) & 255) + int((color >> 16) & 255);
            };
            std::size_t lit{}, shadowed{};
            for (std::size_t pixel = 0; pixel < wall_map.size(); ++pixel) {
                if (brightness(wall_map[pixel]) > brightness(off[pixel])+12) ++lit;
                if (brightness(wall_map[pixel]) > brightness(blocked[pixel])+12) ++shadowed;
            }
            if (!map->blueprint()->wall_enabled() || shown == wall_map || lit < 1000 || shadowed < 1000)
                throw std::runtime_error("Ceiling projector did not illuminate and shadow the wall as expected");
            verified_wall = true;
            key(6);
        }
    }
    if (map && map->views()) {
        renderer.hold_profile_digits = true;
        settle_view(scene,width,height,0.);
        const auto selected = capture(receipt.parent_path()/"geometry-filter-view.bmp", true);
        const auto& plan = map->views()->update(scene.view_pose(), scene.fov, double(width)/height, 0, scene.lights.size());
        visible_instances = std::count(plan.visible.begin(), plan.visible.end(), 1.);
        scene_occluded = plan.scene_occluded;
        exposure_passes = plan.linear_passes.size();
        if (visible_instances == 0 || visible_instances >= scene.placements.size() || exposure_passes != scene.lights.size())
            throw std::runtime_error("Geometry Filter failed to select visible geometry and plan each light");
        for (unsigned i = 0; i < exposure_passes; ++i)
            if (plan.linear_passes[i] != i) throw std::runtime_error("Geometry Filter repeated or omitted a light");
        renderer.draw(width, height, false, 0, output, false);
        if (selected != read_camera(width, height, receipt.parent_path()/"geometry-filter-full.bmp"))
            throw std::runtime_error("Geometry Filter changed the visible frame");
        const auto previous_mask = plan.visible;
        const auto previous_heading = plan.direction;
        scene.look(.73/scene.walking().sensitivity, 0.);
        settle_view(scene,width,height,0.);
        const auto turned = capture(receipt.parent_path()/"geometry-filter-turned.bmp", false);
        if (plan.direction == previous_heading || plan.visible == previous_mask)
            throw std::runtime_error("Geometry Filter did not follow the Walk / Collide orientation");
        renderer.draw(width, height, false, 0, output, false);
        if (turned != read_camera(width, height, receipt.parent_path()/"geometry-filter-turned-full.bmp"))
            throw std::runtime_error("Geometry Filter changed the visible frame after turning");
        turned_scene_occluded = plan.scene_occluded;
        const auto& override = scene.walking().geometry_override;
        const auto visible_after_turn = std::count(plan.visible.begin(),plan.visible.end(),1.);
        if (scene.walking().geometry_override_revision != map->views()->revision() ||
            override.size() != plan.visible.size() ||
            !std::equal(plan.visible.begin(),plan.visible.end(),override.begin(),
                        [](double camera, double walk) { return camera <= walk; }) ||
            std::count(override.begin(),override.end(),1.) < visible_after_turn)
            throw std::runtime_error("Walk / Collide missed its matching optical geometry override");
        map->views()->enable_guidance(false);
        const auto& backup = map->views()->update(scene.view_pose(),scene.fov,double(width)/height,0,scene.lights.size());
        if (backup.visible.size() != scene.placements.size() ||
            !std::equal(backup.visible.begin(),backup.visible.end(),map->views()->geometry_group_mask().begin(),
                        map->views()->geometry_group_mask().end()))
            throw std::runtime_error("The Camera's Blueprint backup did not supply the full geometry");
        map->views()->enable_guidance(true);
        scene.look(-.73/scene.walking().sensitivity, 0.);
        renderer.hold_profile_digits = false;
    }

    if (scene.phong_led >= 0) {
        Vec center{};
        std::array<Vec,9> first_segments{};
        int count = 0;
        for (const auto& part : scene.placements) if (part.phong_segment >= 0) {
            const Vec at{part.transform[12],part.transform[13],part.transform[14]};
            center = center + at;
            if (part.phong_segment < int(first_segments.size())) first_segments[part.phong_segment] = at;
            ++count;
        }
        if (!count) throw std::runtime_error("The Phong renderer has no placed profiling digits");
        center = center*(1./count);
        const Vec normal = unit(cross(first_segments[8]-first_segments[0],first_segments[0]-first_segments[3]));
        scene.place_for_verification(center + normal*.68 + Vec{0,.026,0});
        const auto ahead = unit(center-scene.walking().position);
        scene.look((std::atan2(ahead[2],ahead[0])-scene.walking().yaw)/scene.walking().sensitivity,
                   (scene.walking().pitch-std::asin(ahead[1]))/scene.walking().sensitivity);
        const auto panel_output = capture_target(renderer,1920,1080);
        for (int i = 0; i < 5; ++i) renderer.draw(1920,1080,i == 0,0,panel_output);
        read_camera(1920,1080,receipt.parent_path()/"phong-profile-panel.bmp");
    }
    std::ofstream out(receipt);
    out << "GPU " << gpu_name() << "\nOpenGL " << glGetString(GL_VERSION) << '\n'
        << "Door " << door->name << '\n' << "Closed travel m " << dot(stopped-spawn, forward) << '\n'
        << "Open travel m " << open_travel << '\n'
        << "Closed again travel m " << reclosed_travel << '\n'
        << "Garage panel collision lift m " << garage_lift << '\n'
        << "Warm " << width << "x" << height << " wall frame ms " << frame_ms << '\n'
        << "Triangle instances ";
    std::size_t triangles = 0;
    for (const auto& p : scene.placements) triangles += p.count/3;
    out << triangles << "\nUnique mesh vertices " << scene.vertices << '\n';
    if (map)
        out << "Map machine " << map->identity() << '\n'
            << "Map REST route " << map->game_address() << ':' << map->game_port()
            << " -> " << map->rest_address() << " GET /map/state\n"
            << "Map room after traversal " << traversed_room << " (slot " << traversed_slot
            << "), revision " << traversed_revision << '\n';
    if (used_machine)
        out << "Navigation owner " << map->walk_identity() << ", commands " << machine_commands << '\n';
    else out << "Navigation owner SDL standalone fallback\n";
    if (has_roster)
        out << "Map console " << scene.monitor->width << "x" << scene.monitor->height
            << ", roster " << scene.monitor->roster->width << "x" << scene.monitor->roster->height
            << ", both read Player and Resident from Nodus MapState\n"
            << "Front-panel firmware verified seek, floor, follow, zoom, pan, touch, freeze, mute state, teleport and ban\n";
    else if (scene.monitor)
        out << "Map console " << scene.monitor->width << "x" << scene.monitor->height << ", plan levels "
            << scene.monitor->levels.size() << ", Player marker follows active navigation pose\n";
    if (scene.map_machine) scene.map_machine->verify_compute(out);
    out << resident_report.str();
    if (map && map->blueprint()) map->blueprint()->verify(out, [&] { map->idle(1./120.); });
    if (verified_wall) out << "Ceiling projector, DVI-D 1920x1080 frames, Map and Reference, wall control and depth occlusion verified\n";
    if (verified_light_panel)
        out << "Shared faceplate regions: Blueprint Desk Light reference; local Rate, Hold and Link reached the Light board; "
            << verified_light_knobs << " servo knobs reached the chamber over DB-25. Compiled thermal field evolved across all 48 samples.\n";
    out << "Walk / Collide kept feet planted through standing 1.65 m, forward bend 1.36 m, full crouch 1.03 m\n";
    if (verified_quality)
        out << "Geometry Filter quality knob changed the running Camera from " << high_triangles
            << " High triangles to " << standard_triangles << " Standard triangles and back\n";
    if (rack_high_triangles)
        out << "Matched rack close-up used Geometry Filter and Phong in both levels, " << rack_high_triangles
            << " High submitted triangles vs " << rack_standard_triangles << " Standard, " << rack_detail_pixels
            << " pixels changed by more than 3 of 255 in an RGB channel at 1920x1080\n";
    if (live_shadow_pixels)
        out << "Phong panel EV and shadow filter updated the native board. Full point shadows darkened "
            << live_shadow_pixels << " pixels in the matched live rack view\n";
    if (verified_shadow_casters)
        out << "Geometry Filter fiber matched unculled depth on all six faces of a live point light. "
            << verified_shadow_casters << " of " << renderer.opaque_instances.size()
            << " opaque instances submitted on one nonempty face\n";
    if (visible_instances) out << "Geometry Filter and Player Camera optical FIFOs, retained " << visible_instances
        << " / " << scene.placements.size() << " instances, exact full-draw matches before and after turning; " << exposure_passes
        << " individual linear light passes, one final normalization planned\n";
    if (visible_instances) out << "Scene occlusion culled " << scene_occluded
        << " additional instances in the first view and " << turned_scene_occluded << " after turning\n";
    if (visible_instances) out << "Walk / Collide geometry override and Camera full-geometry backup verified\n";
    if (scene.phong_led >= 0) {
        const auto digits = map ? map->phong_digits() : std::array<int,30>{};
        if (!map || std::none_of(digits.begin(),digits.end(),
            [](int mask) { return mask != 0; })) throw std::runtime_error("Placed Phong chip did not update its readout");
    }
    if (used_machine) {
        // Suspension removes the board's row. Exercise recovery after the
        // checks that depend on the normal Walk / Collide outputs.
        scene.reset();
        if (door->target != 0.) {
            if (scene.use_and_wait() != door) throw std::runtime_error("Cannot reset the entrance for SDL recovery");
            for (int i = 0; i < 150; ++i) scene.move_doors(dt);
        }
        scene.map_machine->suspend_walk_for_verification();
        scene.reset();
        if (scene.machine_walking()) throw std::runtime_error("SDL did not assume local navigation after the board stopped");
        advance(120);
        if (std::abs(dot(scene.walking().position-stopped, forward)) > 1e-4 || map_revision() != 0)
            throw std::runtime_error("SDL fallback did not preserve the closed door collision");
        if (scene.use_and_wait() != door) throw std::runtime_error("SDL fallback could not use the entrance");
        for (int i = 0; i < 150; ++i) scene.move_doors(dt);
        advance(135);
        if (dot(scene.walking().position-stopped,forward) < 1.75 || map_revision() != 0)
            throw std::runtime_error("SDL recovery did not preserve local walking independently of MapState");
        out << "After firmware suspension SDL preserved walking and collision while MapState held its last revision.\n";
    }
    if (!out) throw std::runtime_error("Could not write SDL Studio verification receipt");
    return 0;
}

class PageSurface {
public:
    static constexpr int width = 1024, height = 720;
    PageSurface() {
        sheet_.create(gl_,20,width,height);
        GLint texture{};
        glGetIntegerv(GL_TEXTURE_BINDING_2D,&texture);
        texture_ = static_cast<GLuint>(texture);
        gl_.GenFramebuffers(1,&frame_);
        gl_.BindFramebuffer(GL_READ_FRAMEBUFFER,frame_);
        gl_.FramebufferTexture2D(GL_READ_FRAMEBUFFER,GL_COLOR_ATTACHMENT0,GL_TEXTURE_2D,texture_,0);
        gl_.BindFramebuffer(GL_READ_FRAMEBUFFER,0);
    }
    ~PageSurface() {
        gl_.DeleteFramebuffers(1,&frame_);
        glDeleteTextures(1,&texture_);
    }
    SDL_Renderer* canvas() const { return sheet_.canvas.get(); }
    static Point2 coordinates(float x,float y,int target_width,int target_height) {
        const auto scale = std::min(.94*target_width/width,.94*target_height/height);
        return {(x-(target_width-width*scale)*.5)/scale,(y-(target_height-height*scale)*.5)/scale};
    }
    void upload() {
        gl_.ActiveTexture(GL_TEXTURE0+20);
        glBindTexture(GL_TEXTURE_2D,texture_);
        sheet_.upload(gl_,20);
    }
    void present(int target_width, int target_height) const {
        const auto scale = std::min(.94*target_width/width,.94*target_height/height);
        const int w = static_cast<int>(scale*width), h = static_cast<int>(scale*height);
        const int x = (target_width-w)/2, y = (target_height-h)/2;
        gl_.BindFramebuffer(GL_READ_FRAMEBUFFER,frame_);
        gl_.BindFramebuffer(GL_DRAW_FRAMEBUFFER,0);
        gl_.BlitFramebuffer(0,height,width,0,x,y,x+w,y+h,GL_COLOR_BUFFER_BIT,GL_LINEAR);
        gl_.BindFramebuffer(GL_READ_FRAMEBUFFER,0);
    }
private:
    Gl gl_;
    ConsoleSurface sheet_;
    GLuint texture_{}, frame_{};
};

class IrrigationPage {
public:
    IrrigationPage(Scene& scene,Scene::GardenControl control):scene_(scene),control_(control) { paint(); }

    static std::string_view label(Scene::GardenControl control) {
        constexpr std::array<std::string_view,3> names{"Sprinkler programmer","Irrigation water meter","Soil wheelbarrow"};
        return names.at(static_cast<std::size_t>(control));
    }

    void key(SDL_Scancode key) {
        auto& water=*scene_.irrigation;
        if (control_==Scene::GardenControl::meter) {
            if (key==SDL_SCANCODE_SPACE) saved_=scene_.set_irrigation_open(!water.open);
        } else if (control_==Scene::GardenControl::programmer) {
            const auto slot=water.slots.at(selected_).region;
            select(key,water.slots.size());
            if (key==SDL_SCANCODE_LEFT || key==SDL_SCANCODE_RIGHT)
                saved_=scene_.exchange_irrigation_card(selected_,next_region(water,slot,key));
            if (key==SDL_SCANCODE_DELETE) saved_=scene_.exchange_irrigation_card(selected_,0);
            if (key==SDL_SCANCODE_SPACE) saved_=scene_.run_irrigation_card(selected_);
            if (key==SDL_SCANCODE_M) metric_=(metric_+1)%metrics.size();
        } else {
            select(key,water.soil_cards.size());
            auto card=water.soil_cards.at(selected_);
            if (key==SDL_SCANCODE_LEFT || key==SDL_SCANCODE_RIGHT) {
                do card.region=next_region(water,card.region,key);
                while (card.region && std::ranges::any_of(water.soil_cards,[&](const auto& other) {
                    return &other!=&water.soil_cards[selected_] && other.region==card.region;
                }));
                saved_=scene_.set_soil_card(selected_,card.region,card.profile);
            }
            if (key==SDL_SCANCODE_C && card.region) {
                auto profile=water.profiles.upper_bound(card.profile);
                if (profile==water.profiles.end()) profile=water.profiles.begin();
                saved_=scene_.set_soil_card(selected_,card.region,profile->first);
            }
            if (key==SDL_SCANCODE_DELETE) saved_=scene_.set_soil_card(selected_,0,"loam");
        }
        paint();
    }

    void present(int width,int height) {
        if (SDL_GetTicks()-last_paint_>=250) paint();
        sheet_.present(width,height);
    }

private:
    void select(SDL_Scancode key,std::size_t count) {
        if (key==SDL_SCANCODE_UP && selected_>0) --selected_;
        if (key==SDL_SCANCODE_DOWN && selected_+1<count) ++selected_;
    }

    static int next_region(const Scene::Irrigation& water,int region,SDL_Scancode key) {
        if (key==SDL_SCANCODE_RIGHT) {
            const auto next=water.regions.upper_bound(region);
            return next==water.regions.end()?0:next->first;
        }
        if (!region) return water.regions.rbegin()->first;
        const auto current=water.regions.lower_bound(region);
        return current==water.regions.begin()?0:std::prev(current)->first;
    }

    static std::string fmt(double value,int precision=2) {
        std::ostringstream out;
        out << std::fixed << std::setprecision(precision) << value;
        return out.str();
    }

    void paint() {
        last_paint_=SDL_GetTicks();
        constexpr SDL_Color paper{228,235,222,255}, ink{30,49,35,255}, selected{192,215,182,255};
        const auto& water=*scene_.irrigation;
        auto* canvas=sheet_.canvas();
        color(canvas,paper);
        SDL_RenderClear(canvas);
        text_at(canvas,42,34,label(control_),3,ink);
        if (control_==Scene::GardenControl::programmer) {
            text_at(canvas,56,90,"Slot",2,ink);
            text_at(canvas,246,90,"Region",2,ink);
            text_at(canvas,510,90,"State",2,ink);
            text_at(canvas,810,90,metrics[metric_],2,ink);
            const auto first=selected_>8?selected_-8:0;
            for (std::size_t i=first;i<water.slots.size() && i<first+10;++i) {
                const auto y=128+static_cast<int>(i-first)*44;
                highlight(canvas,selected,i,y);
                const auto number=water.slots[i].region;
                text_at(canvas,56,y,std::to_string(i+1),2,ink);
                text_at(canvas,246,y,number?"Bed "+std::to_string(number):"Empty",2,ink);
                if (!number) continue;
                const auto& zone=water.regions.at(number);
                const std::array<double,6> values{60.*zone.flow,zone.pressure,zone.applied,
                    zone.area?100.*std::min(1.,zone.soil/(zone.area*water.profile(number).capacity)):0.,
                    zone.area?zone.surface/zone.area:0.,zone.runoff};
                text_at(canvas,510,y,zone.waiting?"Waiting":zone.flow>0.?"Watering":water.open?"Idle":"Valve closed",2,ink);
                text_at(canvas,810,y,fmt(values[metric_]),2,ink);
            }
            text_at(canvas,42,610,"Up/Down Slot    Left/Right Exchange card    Delete Eject",2,ink);
            text_at(canvas,42,641,"Space Start cycle    M Change metric    Esc Close",2,ink);
        } else if (control_==Scene::GardenControl::meter) {
            text_at(canvas,42,120,water.open?"Valve open":"Valve closed",3,ink);
            text_at(canvas,42,200,"Flow                 "+fmt(water.flow*60.)+" / "+fmt(water.rating*60.)+" L/min",2,ink);
            text_at(canvas,42,250,"Outlet pressure      "+fmt(water.pressure)+" kPa",2,ink);
            text_at(canvas,42,300,"Total delivery       "+fmt(water.total)+" L",2,ink);
            text_at(canvas,42,350,"Regions waiting      "+std::to_string(water.waiting),2,ink);
            text_at(canvas,42,641,"Space Toggle valve    Esc Close",2,ink);
        } else {
            text_at(canvas,42,100,"Soil   "+fmt(scene_.garden_soil)+" / "+fmt(scene_.garden_capacity)+" L",2,ink);
            for (std::size_t i=0;i<water.soil_cards.size();++i) {
                const auto y=170+static_cast<int>(i)*52;
                highlight(canvas,selected,i,y);
                const auto& card=water.soil_cards[i];
                text_at(canvas,56,y,"Slot "+std::to_string(i+1),2,ink);
                text_at(canvas,270,y,card.region?"Bed "+std::to_string(card.region)+"    "+card.profile:"Unassigned",2,ink);
                if (!card.board.empty()) {
                    const auto* map=scene_.inventory_machine();
                    const bool fitted=map && map->socket_card_active(card.board);
                    text_at(canvas,655,y,fitted?(card.programmed?"Running":"Card fitted"):"Fit a fabricated card",2,ink);
                }
            }
            const auto& selected_card=water.soil_cards[selected_];
            if (selected_card.programmed) {
                const auto& profile=*selected_card.programmed;
                text_at(canvas,42,427,"Capacity "+fmt(profile.capacity)+" mm",2,ink);
                text_at(canvas,42,465,"Infiltration "+fmt(profile.infiltration,3)+" mm/s",2,ink);
                text_at(canvas,42,503,"Drain "+fmt(profile.drain,3)+" mm/s",2,ink);
            } else if (!selected_card.board.empty()) {
                const auto* map=scene_.inventory_machine();
                if (!map || !map->socket_card_active(selected_card.board))
                    text_at(canvas,42,470,"Fabricator notebook    Soil profile card "+std::to_string(selected_+1),2,ink);
            }
            text_at(canvas,42,610,"Up/Down Slot    Left/Right Assign bed    C Change soil",2,ink);
            text_at(canvas,42,641,"Delete Clear bed    Esc Close",2,ink);
        }
        if (!saved_) text_at(canvas,42,675,"Could not save irrigation settings",2,ink);
        sheet_.upload();
    }

    void highlight(SDL_Renderer* canvas,SDL_Color shade,std::size_t row,int y) const {
        if (row!=selected_) return;
        const SDL_FRect rect{42.f,static_cast<float>(y-8),940.f,36.f};
        color(canvas,shade);
        SDL_RenderFillRect(canvas,&rect);
    }

    static constexpr std::array<std::string_view,6> metrics{"Flow (L/min)","Pressure (kPa)","Applied (L)",
                                                            "Moisture (%)","Standing (mm)","Runoff (L)"};
    Scene& scene_;
    Scene::GardenControl control_;
    PageSurface sheet_;
    std::size_t selected_{}, metric_{};
    Uint64 last_paint_{};
    bool saved_{true};
};

class RoomPlanPage {
    Scene& scene_;
    PageSurface sheet_;
    std::size_t page_{};
    std::uint64_t painted_{};
public:
    explicit RoomPlanPage(Scene& scene):scene_(scene) { scene_.inventory_feedback.clear(); paint(); }
    void key(SDL_Scancode key) {
        auto& room=scene_.proposals.at(page_);
        switch (key) {
            case SDL_SCANCODE_TAB: page_=(page_+1)%scene_.proposals.size(); scene_.inventory_feedback.clear(); break;
            case SDL_SCANCODE_RIGHT: scene_.plan_room(room,1,0,false); break;
            case SDL_SCANCODE_LEFT: scene_.plan_room(room,-1,0,false); break;
            case SDL_SCANCODE_UP: scene_.plan_room(room,0,-1,false); break;
            case SDL_SCANCODE_DOWN: scene_.plan_room(room,0,1,false); break;
            case SDL_SCANCODE_RETURN: scene_.plan_room(room,0,0,true); break;
            case SDL_SCANCODE_SPACE: scene_.room_stock(room,false); break;
            case SDL_SCANCODE_DELETE: scene_.room_stock(room,true); break;
            default: return;
        }
        paint();
    }
    void present(int width,int height) {
        if (SDL_GetTicks()-painted_>1000) paint();
        sheet_.present(width,height);
    }
    void paint() {
        painted_=SDL_GetTicks();
        auto& room=scene_.proposals.at(page_);
        const auto& ground=*scene_.pond_terrain;
        const auto& grid=ground.geometry;
        std::array<double,4> status{};
        const bool live=scene_.proposal_status(room,status);
        constexpr SDL_Color ink{225,237,242,255}, muted{150,179,195,255}, navy{12,27,42,255};
        const SDL_Color accent{Uint8(room.colour[0]*255),Uint8(room.colour[1]*255),Uint8(room.colour[2]*255),255};
        auto* c=sheet_.canvas();
        color(c,navy);
        SDL_RenderClear(c);
        text_at(c,40,34,"BLUEPRINT DESK   /   ROOM PLANS",2,muted);
        text_at(c,40,78,room.label,4,accent);
        text_at(c,748,81,room.published?"PROJECTING":"DRAFT",3,room.published?accent:muted);
        const auto px=[&](double x){return int(std::round((x-grid.origin[0])/grid.spacing*26))+40;};
        const auto pz=[&](double z){return int(std::round((z-grid.origin[2])/grid.spacing*26))+146;};
        for (const auto& quad:ground.quadrants) {
            box(c,40+int(quad.x)*26,146+int(quad.z)*26,int(quad.size)*26-2,int(quad.size)*26-2,{24,47,65,255});
            text_at(c,45+int(quad.x)*26,152+int(quad.z)*26,quad.key,1,muted);
        }
        if (ground.aquarium) for (const auto& bounds:ground.aquarium->clearance) {
            const auto& a=bounds[0]; const auto& b=bounds[1];
            box(c,px(a[0]),pz(a[2]),px(b[0])-px(a[0]),pz(b[2])-pz(a[2]),{43,95,127,255});
        }
        for (const auto& piece:room.pieces) {
            const auto a=piece.center+room.offset-piece.half,b=piece.center+room.offset+piece.half;
            const auto hue=piece.kind=="floor"?SDL_Color{39,66,79,255}:piece.kind=="wall"?ink:accent;
            box(c,px(a[0]),pz(a[2]),std::max(2,px(b[0])-px(a[0])),std::max(2,pz(b[2])-pz(a[2])),hue);
        }
        text_at(c,497,147,"EXCAVATION    /    0.6 M GRID",2,muted);
        text_at(c,497,186,live?std::to_string(int(status[0]))+" cells to clear":"Fit Room planner card",3,ink);
        text_at(c,497,250,"ASSEMBLY ORDERS",2,muted);
        for (std::size_t n=0;n<room.jobs.size();++n) {
            const auto& job=room.jobs[n];
            const int y=293+int(n)*88;
            text_at(c,497,y,job.label,2,ink);
            text_at(c,497,y+28,std::to_string(job.quantity)+" x "+job.material,2,muted);
            text_at(c,851,y,!live?"OFFLINE":!room.published?"DRAFT":status[n+1]>.5?"READY":
                    job.stock.empty()?"NEEDED":"HELD",2,accent);
        }
        text_at(c,40,585,scene_.inventory_feedback.empty()?"Blue marks the aquarium. Aim at the projection with a kit and use E.":
                scene_.inventory_feedback.substr(0,73),2,accent);
        text_at(c,40,636,"TAB  Room      ARROWS  Move      ENTER  Publish / withdraw",2,ink);
        text_at(c,40,674,"SPACE  Reserve kit     DELETE  Return kit     ESC  Close",2,muted);
        sheet_.upload();
    }
};

class HousePowerPage {
public:
    HousePowerPage(HousePower& power, const HousePower::Control& control,bool handheld=false)
        : power_(power), id_(control.id), title_(control.label), rows_(power.breakers(control.id)),
          outlet_(id_.starts_with("outlet/")), handheld_(handheld) { paint(); }

    // The house transfer switch carries only its own supply lines; panels with
    // their own transformer on the estate backbone have no blade here.
    std::vector<const HousePower::Feeder*> switched_feeders() const {
        std::vector<const HousePower::Feeder*> lines;
        for (const auto& feed:power_.feeders()) if (feed.switched) lines.push_back(&feed);
        return lines;
    }

    void key(SDL_Scancode key) {
        if (id_=="meter" && key==SDL_SCANCODE_G) {
            graph_=!graph_;
            paint();
            return;
        }
        if (graph_) {
            const auto count=int(power_.panels().size());
            if (key==SDL_SCANCODE_UP) graph_panel_=std::max(0,graph_panel_-1);
            if (key==SDL_SCANCODE_DOWN) graph_panel_=std::min(std::max(0,count-1),graph_panel_+1);
            paint();
            return;
        }
        if (auto* unit=power_.transformer(id_)) {
            if (key==SDL_SCANCODE_C) power_.transformer_card(*unit);
            if (key==SDL_SCANCODE_T) power_.transformer_timing(*unit);
        }
        if (id_=="meter") {
            if (key==SDL_SCANCODE_U) power_.switch_utility();
            const bool enabled=power_.read("contract_active")>.5;
            const double rate=power_.read("contract_rate");
            if (key==SDL_SCANCODE_N) power_.export_contract(!enabled,rate);
            if (!enabled && (key==SDL_SCANCODE_EQUALS || key==SDL_SCANCODE_MINUS))
                power_.export_contract(false,std::max(0.,std::round(rate*100.+(key==SDL_SCANCODE_EQUALS?1.:-1.))/100.));
        }
        if (id_=="generator" && key==SDL_SCANCODE_G) power_.cycle_generator();
        if (id_=="branch-transfer" && key==SDL_SCANCODE_W) guide_=!guide_;
        if (guide_) { paint(); return; }
        if (!rows_.empty()) {
            auto& b=*rows_[selected_];
            if (key==SDL_SCANCODE_M || key==SDL_SCANCODE_RIGHT) mode_=(mode_+1)%5;
            if (key==SDL_SCANCODE_LEFT) mode_=(mode_+4)%5;
            if (handheld_ && key==SDL_SCANCODE_COMMA) offset_=std::max(-3.,offset_-.25);
            if (handheld_ && key==SDL_SCANCODE_PERIOD) offset_=std::min(3.,offset_+.25);
            if (outlet_==(b.protection==HousePower::Protection::outlet)) {
                if (key==SDL_SCANCODE_T) power_.test_ground(b);
                if (key==SDL_SCANCODE_R) power_.reset_ground(b);
            }
            if (outlet_) { paint(); return; }
            if (key==SDL_SCANCODE_LEFTBRACKET) power_.adjust_reactive(b,-50.);
            if (key==SDL_SCANCODE_RIGHTBRACKET) power_.adjust_reactive(b,50.);
            if (key==SDL_SCANCODE_UP) selected_=std::max(0,selected_-1);
            if (key==SDL_SCANCODE_DOWN) selected_=std::min(int(rows_.size())-1,selected_+1);
            if (key==SDL_SCANCODE_SPACE) power_.switch_branch(*rows_[selected_]);
            if (key==SDL_SCANCODE_C) power_.swap_card(*rows_[selected_]);
            if (key==SDL_SCANCODE_EQUALS || key==SDL_SCANCODE_KP_PLUS)
                power_.adjust_card(*rows_[selected_],100.);
            if (key==SDL_SCANCODE_MINUS || key==SDL_SCANCODE_KP_MINUS)
                power_.adjust_card(*rows_[selected_],-100.);
        }
        if (const auto lines=switched_feeders(); id_=="branch-transfer" && !lines.empty()) {
            if (key==SDL_SCANCODE_UP) selected_=std::max(0,selected_-1);
            if (key==SDL_SCANCODE_DOWN) selected_=std::min(int(lines.size())-1,selected_+1);
            const auto& feeder=lines.at(selected_)->id;
            if (key==SDL_SCANCODE_LEFT) power_.select_supply(feeder,HousePower::Supply::utility);
            if (key==SDL_SCANCODE_SPACE) power_.select_supply(feeder,HousePower::Supply::off);
            if (key==SDL_SCANCODE_RIGHT) power_.select_supply(feeder,HousePower::Supply::battery);
        }
        if (key==SDL_SCANCODE_B && id_=="branch-transfer") power_.switch_transfer();
        if (key==SDL_SCANCODE_B && power_.panels().contains(id_)) power_.switch_panel(id_);
        paint();
    }

    void present(int width,int height) {
        if (SDL_GetTicks()-last_paint_>=250) paint();
        sheet_.present(width,height);
    }

    void paint() {
        last_paint_=SDL_GetTicks();
        if (graph_) { paint_graph(); return; }
        constexpr SDL_Color paper{232,237,236,255}, ink{20,38,42,255}, line{204,217,218,255},
                            accent{26,83,81,255}, trip{140,47,31,255};
        auto* canvas=sheet_.canvas();
        color(canvas,paper);
        SDL_RenderClear(canvas);
        text_at(canvas,42,34,title_,3,ink);
        const auto fmt=[](double value,int decimals=1) {
            std::ostringstream out;
            out << std::fixed << std::setprecision(decimals) << value;
            return out.str();
        };
        const std::array<std::string_view,4> sources{"Utility","Generator","Battery inverter","Off"};
        const auto source=sources.at(static_cast<std::size_t>(power_.read("source")));
        text_at(canvas,42,85,"Utility "+fmt(power_.read("mains_v"))+" V    Backed "+fmt(power_.read("panel_v"))+
                " V    Transfer: "+std::string(source),2,accent);
        if (const auto* unit=power_.transformer(id_)) {
            text_at(canvas,42,146,unit->room,2,ink);
            text_at(canvas,42,196,"Primary    "+fmt(unit->primary_v)+" V    "+fmt(unit->primary_w)+" W",2,ink);
            text_at(canvas,42,248,"Secondary  "+fmt(unit->secondary_v)+" V    "+fmt(unit->secondary_a,2)+" A / "+
                    fmt(unit->rated_a,2)+" A",2,ink);
            text_at(canvas,42,294,"Equivalent load  "+fmt(unit->load_ohm)+" ohm",2,ink);
            text_at(canvas,42,366,"Retained numeric fields  "+fmt(unit->field_bytes/1024.,0)+" KiB",2,accent);
            text_at(canvas,42,412,unit->timing?"Nodus wall-time duty  "+fmt(unit->work_fraction*100.)+"%":
                    "Nodus timing disabled",2,accent);
            text_at(canvas,42,486,unit->card_installed?"Winding simulation card seated":"Expansion slot empty · Thin supply",2,ink);
            text_at(canvas,42,682,"C  Card    T  Optional timing    Esc  Close",2,ink);
        } else if (id_=="meter") {
            text_at(canvas,42,168,fmt(power_.read("utility_kwh"),3)+" kWh",4,ink);
            text_at(canvas,42,240,fmt(power_.read("utility_w"),0)+" W from utility",2,ink);
            text_at(canvas,42,295,power_.utility_closed()?"Utility service connected":"Utility service disconnected",2,ink);
            const bool signed_on=power_.read("contract_active")>.5;
            text_at(canvas,42,369,"EXPORT   "+fmt(power_.read("export_w"),0)+" W    "+
                fmt(power_.read("export_kwh"),4)+" kWh",2,accent);
            text_at(canvas,42,422,"Accrued credit   $"+fmt(power_.read("export_credit"),4),2,ink);
            text_at(canvas,42,485,std::string(signed_on?"Contract active":"Contract draft")+
                "    $"+fmt(power_.read("contract_rate"),2)+" / kWh",2,ink);
            text_at(canvas,42,540,"Surplus after charging and local loads only",2,accent);
            text_at(canvas,42,630,signed_on?"N  Suspend contract":"N  Accept contract    +/-  Rate per kWh",2,ink);
            text_at(canvas,42,682,"U  Switch utility    G  Power graph    Esc  Close",2,ink);
        } else if (id_=="generator") {
            const std::array<std::string_view,3> modes{"OFF","RUN","AUTO"};
            const auto mode=modes.at(static_cast<std::size_t>(power_.read("gen_mode")));
            const auto status=!power_.generator_available()?"No Engine Sim generator":
                power_.read("engine_running")>.5?"Engine running":power_.read("gen_run")>.5?"Starting":"Engine stopped";
            text_at(canvas,42,168,std::string(mode)+" · "+status,3,ink);
            text_at(canvas,42,241,"Battery "+fmt(power_.read("battery_soc")*100.)+"%",2,ink);
            if (power_.generator_available()) {
                text_at(canvas,42,293,fmt(power_.read("gen_rpm"),0)+" rpm   "+fmt(power_.read("gen_hz"),1)+" Hz",2,ink);
                text_at(canvas,42,345,fmt(power_.read("gen_v"),0)+" / "+fmt(power_.read("gen_line_v"),0)+" V   "+
                                      fmt(power_.read("gen_output_w"),0)+" W",2,ink);
                text_at(canvas,42,397,"Tank "+fmt(power_.read("gen_fuel")*100.)+"%",2,ink);
            }
            text_at(canvas,42,682,"G  Change start selector    Esc  Close",2,ink);
        } else {
            if (id_=="branch-transfer") {
                text_at(canvas,42,125,power_.transfer_closed()?"MASTER   CLOSED":"MASTER   OPEN",2,ink);
                text_at(canvas,610,125,guide_?"W   Back to switches":"W   Wire guide",2,accent);
                text_at(canvas,42,177,guide_?"DESTINATION             MAIN      FEEDER":"PANEL FEEDER",2,accent);
                const auto lines=switched_feeders();
                for (int i=0;i<int(lines.size());++i) {
                    const auto& feed=*lines[i];
                    const float y=224.f+i*65.f;
                    if (!guide_ && selected_==i) box(canvas,32,y-12,950,50,line);
                    text_at(canvas,42,y,feed.label,1.75f,ink);
                    if (guide_) {
                        if (feed.panel.empty()) {
                            text_at(canvas,425,y,"Capped in basement power trench",2,accent);
                            text_at(canvas,42,y+24,"No load or breaker panel connected",1.5f,ink);
                            continue;
                        }
                        text_at(canvas,425,y,fmt(power_.panels().at(feed.panel).rating,0)+" A",2,ink);
                        const auto wire=feed.gauge.empty()?std::string("Interior run"):
                            feed.gauge+" Cu "+feed.insulation+" / PVC  "+fmt(feed.length_m)+" m";
                        text_at(canvas,565,y,wire,1.65f,ink);
                        text_at(canvas,42,y+24,feed.panel+"    "+fmt(feed.amps,2)+" A    "+(feed.length_m>0.?
                            fmt(feed.drop_v,3)+" V line + neutral drop":"No cable model"),1.5f,accent);
                        continue;
                    }
                    int position=-1;
                    for (const auto* label:{"SERVICE","OFF","BATTERY"}) {
                        const auto x=565.f+(position+1)*140.f;
                        const bool engaged=int(feed.source)==position++;
                        if (engaged) box(canvas,x-9,y-7,126,32,accent);
                        text_at(canvas,x,y,label,2,engaged?paper:ink);
                    }
                }
                text_at(canvas,42,568,guide_?"Buried sets   BLACK line    WHITE neutral    GREEN earth":
                    "Battery selects the backed bus. Its source switches automatically.",1.75f,ink);
                if (guide_) {
                    text_at(canvas,42,604,"Line and neutral move together. Earth stays connected.",1.75f,ink);
                    for (const auto& [id,p]:power_.panels()) if (p.service_only)
                        text_at(canvas,42,635,p.label+"   "+fmt(p.rating,0)+" A   /   outside transfer",1.75f,accent);
                }
                text_at(canvas,42,676,guide_?"W  Close wire guide      Esc  Close box":
                    "Up/Down Select   Left Service   Space Off   Right Battery   B Main",1.75f,ink);
            } else if (!rows_.empty()) {
                const auto& selected=*rows_[selected_];
                if (!outlet_) {
                    const auto& panel=power_.panels().at(id_);
                    text_at(canvas,42,123,fmt(panel.rating,0)+" A main    "+
                        (panel.tripped?"Tripped":panel.closed?"Closed":"Open"),2,panel.tripped?trip:ink);
                }
                const auto m=power_.measure(selected,outlet_,offset_);
                static constexpr const char* units[]={"W","A","V","var inductive","ohm resistive"};
                const double values[]={m.watts,m.amps,m.volts,m.vars,m.ohms};
                const bool visible=!outlet_ || handheld_;
                if (visible) {
                    box(canvas,40,158,934,92,SDL_Color{13,29,32,255});
                    led(canvas,values[mode_]<0.?"----":fmt(values[mode_],mode_==1?3:1));
                    text_at(canvas,354,176,units[mode_],2,paper);
                    text_at(canvas,354,211,handheld_?"Probe  "+fmt(offset_,2)+" sigma   , / .  Move":
                        "Gaussian pickup   /   "+selected.label,1.5f,paper);
                    text_at(canvas,781,175,"< METER >",2,paper);
                    text_at(canvas,781,209,"M  Cycle",1.5f,paper);
                } else text_at(canvas,42,181,"Equip a multimeter to measure this outlet.",2,accent);
                if (!outlet_) {
                    constexpr int limit=9;
                    const int first=std::max(0,selected_-limit+1);
                    for (int i=first;i<std::min(int(rows_.size()),first+limit);++i) {
                        const auto& row=*rows_[i];
                        const float y=275.f+(i-first)*32.f;
                        if (i==selected_) box(canvas,36,y-6,950,28,line);
                        text_at(canvas,42,y,row.label,1.75f,ink);
                        text_at(canvas,365,y,power_.supply_label(row.feeder),1.75f,accent);
                        text_at(canvas,485,y,row.ground_open?(row.outlet_open()?"GFI OUT":"GFI TRIP"):
                            row.tripped?"TRIPPED":row.closed?"On":"Off",1.75f,row.tripped||row.ground_open?trip:ink);
                        text_at(canvas,615,y,fmt(row.volts,0)+" V",1.75f,ink);
                        text_at(canvas,717,y,fmt(row.amps)+"/"+fmt(row.rating,0)+" A",1.75f,ink);
                        text_at(canvas,887,y,row.card_installed?"Card":"Meter",1.5f,accent);
                    }
                    if (selected.card_installed)
                        text_at(canvas,42,571,"Card   "+fmt(selected.card_w,0)+" W   "+fmt(selected.card_var,0)+" var",1.75f,accent);
                }
                if (selected.protection!=HousePower::Protection::none) {
                    const bool local=outlet_==(selected.protection==HousePower::Protection::outlet);
                    const std::string where=selected.protection==HousePower::Protection::outlet?"outlet":"breaker";
                    text_at(canvas,42,611,"GFCI "+where+(selected.ground_open?"   TRIPPED":"   Closed")+
                        (local?"    T Test    R Reset":"    Test/reset at "+where),1.75f,selected.ground_open?trip:accent);
                }
                if (!outlet_) text_at(canvas,42,648,"Up/Down Circuit    Space Breaker    B Main    C Load card",1.75f,ink);
                text_at(canvas,42,680,outlet_?"Esc  Close":"+/- Watts    [ ] Inductive var    Left/Right Meter    Esc Close",1.75f,ink);
            }
        }
        sheet_.upload();
    }
private:
    bool graph_{};
    int graph_panel_{};

    void paint_graph() {
        constexpr SDL_Color bg{18,31,40,255}, ink{227,241,247,255}, quiet{164,204,221,255},
            utility{102,188,249,255}, backed{120,230,168,255}, off{149,163,173,255},
            trip{246,135,117,255}, card{31,54,66,255};
        const auto number=[](double n) {
            std::ostringstream out;
            out << std::fixed << std::setprecision(1) << n;
            return out.str();
        };
        auto* canvas=sheet_.canvas();
        color(canvas,bg);
        SDL_RenderClear(canvas);
        text_at(canvas,24,25,"UTILITY METER   /   POWER GRAPH",2.f,ink);
        text_at(canvas,24,63,"G Meter    Up/Down Select panel    Esc Close",1.f,quiet);
        box(canvas,24,125,245,66,card);
        text_at(canvas,37,138,"UTILITY",1.3f,utility);
        text_at(canvas,37,161,number(power_.read("mains_v"))+" V    "+number(power_.read("utility_w"))+" W",1.f,ink);
        box(canvas,24,223,245,69,card);
        const auto source=int(power_.read("source"));
        constexpr std::array names{"Utility","Generator","Battery inverter","Off"};
        const auto source_label=source>=0 && source<int(names.size()) ? names[source] : "Off";
        text_at(canvas,37,236,"BACKED   "+std::string(source_label),1.2f,backed);
        text_at(canvas,37,261,number(power_.read("panel_v"))+" V",1.f,ink);
        box(canvas,24,323,245,44,card);
        text_at(canvas,37,339,"OPEN OR UNPOWERED",1.f,off);
        if (power_.read("export_w")>0.)
            text_at(canvas,37,389,number(power_.read("export_w"))+" W exported",1.f,utility);
        text_at(canvas,319,95,"FEEDERS AND PANELS",1.15f,quiet);
        text_at(canvas,689,95,"BRANCHES ON SELECTED PANEL",1.15f,quiet);
        int index=0;
        for (const auto& [id,panel] : power_.panels()) {
            const auto feeder=std::ranges::find(power_.feeders(),id,&HousePower::Feeder::panel);
            const auto breaker=std::ranges::find(power_.branches(),id,&HousePower::Breaker::panel);
            const auto supply=feeder!=power_.feeders().end() ? feeder->source :
                breaker!=power_.branches().end() ? power_.supply(breaker->feeder) : HousePower::Supply::off;
            const bool is_backed=supply==HousePower::Supply::battery;
            const double source_v=power_.read(is_backed ? "panel_v" : "mains_v");
            const bool live=supply!=HousePower::Supply::off && source_v>0. && panel.closed && !panel.tripped &&
                (panel.service_only || power_.transfer_closed());
            const auto tone=live ? (is_backed ? backed : utility) : (panel.tripped ? trip : off);
            const float y=124.f+68.f*index;
            const float source_y=supply==HousePower::Supply::off ? 345.f : is_backed ? 257.f : 158.f;
            color(canvas,tone);
            SDL_RenderLine(canvas,269,source_y,316,y+27);
            box(canvas,316,y,320,55,index==graph_panel_ ? SDL_Color{51,81,94,255} : card);
            box(canvas,316,y,4,55,tone);
            text_at(canvas,330,y+8,panel.label.substr(0,35),1.f,ink);
            std::string reading=live ? number(source_v-(feeder!=power_.feeders().end() ? feeder->drop_v : 0.))+" V" :
                panel.tripped ? "Tripped" : "Unpowered";
            if (feeder!=power_.feeders().end()) reading+="    "+number(feeder->amps)+" A";
            text_at(canvas,330,y+30,reading,1.f,tone);
            if (index++!=graph_panel_) continue;
            color(canvas,tone);
            SDL_RenderLine(canvas,636,y+27,681,y+27);
            int branch_row=0;
            for (const auto& branch : power_.branches()) {
                if (branch.panel!=id) continue;
                const float by=124.f+41.f*branch_row++;
                if (by>666.f) {
                    text_at(canvas,689,683,"Open the panel for more branches",1.f,quiet);
                    break;
                }
                const auto branch_tone=branch.tripped || branch.ground_open ? trip : branch.volts>0. ? tone : off;
                box(canvas,689,by,315,35,card);
                box(canvas,689,by,3,35,branch_tone);
                text_at(canvas,699,by+3,branch.label.substr(0,36),1.f,ink);
                text_at(canvas,699,by+19,number(branch.volts)+" V    "+number(branch.amps)+" A    "+
                    number(branch.volts*branch.active_a)+" W",1.f,branch_tone);
            }
        }
        sheet_.upload();
    }

    static void led(SDL_Renderer* canvas,const std::string& digits) {
        static constexpr std::string_view segments[]={"abcdef","bc","abdeg","abcdg","bcfg",
            "acdfg","acdefg","abc","abcdefg","abcdfg"};
        float x=319.f;
        const SDL_Color on{99,255,197,255},off{25,54,52,255};
        for (auto it=digits.rbegin();it!=digits.rend();++it) {
            if (*it=='.') { dot_at(canvas,x-4,227,3,on); x-=10; continue; }
            const auto mask=*it=='-'?std::string_view("g"):segments[*it-'0'];
            const auto lit=[&](char c){return mask.find(c)==std::string_view::npos?off:on;};
            x-=34;
            box(canvas,x+5,177,18,4,lit('a')); box(canvas,x+24,182,4,19,lit('b'));
            box(canvas,x+24,206,4,19,lit('c')); box(canvas,x+5,226,18,4,lit('d'));
            box(canvas,x,206,4,19,lit('e')); box(canvas,x,182,4,19,lit('f'));
            box(canvas,x+5,202,18,4,lit('g'));
        }
    }
    HousePower& power_;
    std::string id_, title_;
    std::vector<HousePower::Breaker*> rows_;
    bool outlet_{},handheld_{},guide_{};
    int mode_{};
    double offset_{};
    Uint64 last_paint_{};
    int selected_{};
    PageSurface sheet_;
};

class HouseClockPage {
public:
    explicit HouseClockPage(const Scene& scene,bool tower=false) : scene_(scene), tower_(tower) {
        collect(scene.map_machine->house_graph(),"House canvas",0);
        if (tower_) analysis_=Analysis::graph;
        update_observation();
        if (!canvases_.empty()) paint();
    }
    ~HouseClockPage() { if (tower_) scene_.map_machine->observe_office_timing(nullptr); }
    void visual() { if (!tower_) analysis(analysis_==Analysis::graph ? Analysis::none : Analysis::graph); }
    void quartz() { if (!tower_) analysis(analysis_==Analysis::quartz ? Analysis::none : Analysis::quartz); }
    bool room_key(SDL_Scancode key) {
        if (tower_) return false;
        if (key==SDL_SCANCODE_C) {
            analysis(analysis_==Analysis::rooms ? Analysis::none : Analysis::rooms);
            return true;
        }
        if (analysis_!=Analysis::rooms) return false;
        auto& map=*scene_.map_machine;
        const auto rooms=map.room_clocks();
        if (rooms.empty()) return false;
        switch (key) {
        case SDL_SCANCODE_UP: selected_room_=std::max(0,selected_room_-1); break;
        case SDL_SCANCODE_DOWN: selected_room_=std::min(int(rooms.size())-1,selected_room_+1); break;
        case SDL_SCANCODE_LEFTBRACKET: map.adjust_room_clock(rooms[selected_room_].room,-1); break;
        case SDL_SCANCODE_RIGHTBRACKET: map.adjust_room_clock(rooms[selected_room_].room,1); break;
        case SDL_SCANCODE_MINUS: case SDL_SCANCODE_KP_MINUS: map.adjust_room_gate(-1); break;
        case SDL_SCANCODE_EQUALS: case SDL_SCANCODE_KP_PLUS: map.adjust_room_gate(1); break;
        case SDL_SCANCODE_P: map.toggle_room_priority(); break;
        case SDL_SCANCODE_SPACE: map.toggle_room_scheduling(); break;
        default: return false;
        }
        paint();
        return true;
    }
    bool find_slime() {
        if (tower_) return false;
        for (int canvas=0;canvas<int(canvases_.size());++canvas) {
            auto* graph=canvases_[canvas].graph;
            for (int module=0;module<nodus_headless_get_module_count(graph);++module) {
                if (!scene_.map_machine->is_dt_table(graph,module)) continue;
                select(canvas-selected_);
                module_=module;
                analysis(Analysis::graph);
                return true;
            }
        }
        return false;
    }

    int selected_execution_mode() const {
        int mode{-1};
        if (!canvases_.empty()) nodus_headless_get_module_exec_mode(canvases_[selected_].graph,module_,&mode);
        return mode;
    }

    bool slime_command(std::string_view action,int steps) {
        if (!at_slime()) return false;
        const bool accepted=scene_.map_machine->slime_control(action,steps);
        slime_command_refused_=!accepted;
        paint();
        return accepted;
    }

    void select(int offset) {
        if (canvases_.empty()) return;
        selected_ = std::clamp(selected_+offset,0,int(canvases_.size())-1);
        module_ = 0;
        selected_edge_ = 0;
        if (analysis_!=Analysis::graph) trace_.reset();
        first_row_ = 0;
        update_observation();
        paint();
    }
    void table(int offset) {
        if (canvases_.empty()) return;
        if (analysis_==Analysis::quartz) {
            crystal_scroll_=std::clamp(crystal_scroll_+offset,0,
                std::max(0,int(scene_.timing_crystals.size())-crystal_rows));
            paint();
            return;
        }
        if (analysis_==Analysis::none && trace_) {
            trace_row_ = std::clamp(trace_row_+offset,0,std::max(0,int(trace_->hops().size())-1));
            paint();
            return;
        }
        if (analysis_==Analysis::none && edge_list_) {
            const auto count=nodus_headless_get_edge_count(canvases_[selected_].graph);
            selected_edge_ = std::clamp(selected_edge_+offset,0,std::max(0,count-1));
            paint();
            return;
        }
        const auto count=nodus_headless_get_module_count(canvases_[selected_].graph);
        if (count <= 0) return;
        module_ = ((module_+offset)%count+count)%count;
        first_row_ = 0;
        paint();
    }
    void rows() {
        if (analysis_!=Analysis::none || edge_list_ || trace_) return;
        inspect_rows_ = !inspect_rows_;
        first_row_ = 0;
        paint();
    }
    void execution_mode(int mode) {
        if (canvases_.empty() || tower_ || analysis_==Analysis::quartz ||
            (analysis_==Analysis::none && (edge_list_ || trace_))) return;
        auto* graph=canvases_[selected_].graph;
        constexpr std::array actions{GP_CANVAS_ACTION_MODULE_EXEC_SEQUENTIAL,GP_CANVAS_ACTION_MODULE_EXEC_POOLED,
                                     GP_CANVAS_ACTION_MODULE_EXEC_SLIP,GP_CANVAS_ACTION_MODULE_EXEC_FREE};
        int current{};
        if (!nodus_headless_get_module_exec_mode(graph,module_,&current) || current == mode) return;
        const auto action=mode < 0 ? current : mode;
        if (action >= 0 && action < int(actions.size()))
            nodus_headless_module_action(graph,module_,actions[action]);
        paint();
    }
    void cadence(int step) {
        if (canvases_.empty() || tower_ || analysis_==Analysis::quartz ||
            (analysis_==Analysis::none && (edge_list_ || trace_))) return;
        if (scene_.map_machine->adjust_table_cadence(canvases_[selected_].graph,module_,step)) paint();
    }
    void edges() {
        if (tower_) return;
        trace_.reset();
        edge_list_=analysis_!=Analysis::none || !edge_list_;
        analysis(Analysis::none);
    }
    void trace() {
        if (canvases_.empty() || tower_) return;
        if (trace_) trace_.reset();
        else {
            auto* graph=canvases_[selected_].graph;
            const bool edge=analysis_==Analysis::none && edge_list_;
            if (edge && nodus_headless_get_edge_count(graph)<=selected_edge_) return;
            trace_=std::make_unique<RouteTrace>(scene_.map_machine->house_graph(),graph,
                edge ? selected_edge_ : module_,edge);
            trace_row_=0;
            trace_valid_=true;
            next_sample_=0;
        }
        paint();
    }
    void mouse(const SDL_Event& event,int width,int height) {
        if (canvases_.empty() || width <= 0 || height <= 0) return;
        const auto scale = std::min(.94*width/PageSurface::width,.94*height/PageSurface::height);
        const float left = float((width-PageSurface::width*scale)*.5);
        const float top = float((height-PageSurface::height*scale)*.5);
        float x{},y{},scroll{};
        if (event.type == SDL_EVENT_MOUSE_WHEEL) {
            x=event.wheel.mouse_x; y=event.wheel.mouse_y;
            scroll=event.wheel.y*(event.wheel.direction == SDL_MOUSEWHEEL_FLIPPED ? -1.f : 1.f);
        } else if (event.type == SDL_EVENT_MOUSE_BUTTON_UP) {
            x=event.button.x; y=event.button.y;
        } else return;
        x = float((x-left)/scale);
        y = float((y-top)/scale);
        if (event.type==SDL_EVENT_MOUSE_BUTTON_UP && event.button.button==SDL_BUTTON_LEFT && y>=56 && y<=81) {
            if (x>=690 && x<822) quartz();
            if (x>=832 && x<=1006) visual();
            return;
        }
        if (analysis_!=Analysis::none && y>=header) {
            if (event.type==SDL_EVENT_MOUSE_WHEEL) table(-int(std::round(scroll)));
            else if (event.button.button==SDL_BUTTON_LEFT) {
                const SDL_FPoint cursor{x,y};
                for (const auto& [id,bounds] : graph_hits_) {
                    if (!SDL_PointInRectFloat(&cursor,&bounds)) continue;
                    module_=id;
                    paint();
                    break;
                }
            }
            return;
        }
        if (y > 19 && y < 50 && event.type == SDL_EVENT_MOUSE_BUTTON_UP && event.button.button == SDL_BUTTON_LEFT) {
            if (x > 889 && x < 945) select(-1);
            if (x >= 945 && x < 1005) select(1);
        } else if ((edge_list_ || trace_) && y>=trace_top && y<trace_top+trace_rows*trace_stride &&
                   event.type==SDL_EVENT_MOUSE_BUTTON_UP && event.button.button==SDL_BUTTON_LEFT) {
            const auto row=static_cast<int>((y-trace_top)/trace_stride);
            table(trace_first()+row-(trace_ ? trace_row_ : selected_edge_));
        } else if (event.type == SDL_EVENT_MOUSE_WHEEL &&
                   x >= 0 && x < raster_width && y >= header && y < PageSurface::height) {
            if (edge_list_ || trace_) { table(-int(std::round(scroll))); return; }
            if (inspect_rows_) {
                constexpr int visible = 21;
                const auto count = nodus_headless_get_module_row_count(canvases_[selected_].graph,module_);
                first_row_ = std::clamp(first_row_ - int(std::round(scroll)),0,std::max(0,count-visible));
            } else nodus_headless_ui_mouse(canvases_[selected_].graph,4,x,y-header,0,0,0,scroll);
            paint();
        }
    }
    void present(int width,int height) {
        const auto now=SDL_GetTicksNS();
        if ((trace_ || analysis_!=Analysis::none) && now>=next_sample_) {
            refresh(now);
        }
        sheet_.present(width,height);
    }
    std::size_t canvas_count() const { return canvases_.size(); }
    void refresh(Uint64 now) {
        if (trace_ && trace_valid_) trace_valid_=trace_->sample();
        if (tower_ && !canvases_.empty()) sample_timing(now);
        next_sample_=now+500'000'000;
        paint();
    }
    bool observed_memory() const {
        return std::ranges::any_of(work_,[](const auto& sample) { return sample.bytes.value_or(0)>0; });
    }
    bool observed_work() const {
        return std::ranges::any_of(work_,[](const auto& sample) {
            return sample.duty && *sample.duty>0.;
        });
    }

private:
    static constexpr int header=87, raster_width=PageSurface::width, raster_height=PageSurface::height-header;
    struct Entry { NodusHeadlessGraph* graph; std::string title; };
    enum class Analysis { none, graph, quartz, rooms };
    struct WorkSample {
        Uint64 time{};
        std::uint64_t runs{};
        double wall{};
        std::optional<double> duty, runs_per_second;
        std::array<std::optional<double>,24> history{};
        std::optional<std::size_t> bytes;
    };
    const Scene& scene_;
    std::vector<Entry> canvases_;
    std::vector<uint8_t> pixels_=std::vector<uint8_t>(raster_width*raster_height*4);
    PageSurface sheet_;
    int selected_{},module_{},first_row_{};
    bool inspect_rows_{}, edge_list_{}, trace_valid_{true};
    int selected_edge_{},trace_row_{};
    Uint64 next_sample_{};
    std::unique_ptr<RouteTrace> trace_;
    Analysis analysis_{Analysis::none};
    std::vector<WorkSample> work_;
    std::vector<std::pair<int,SDL_FRect>> graph_hits_;
    bool tower_{}, slime_command_refused_{};
    int crystal_scroll_{};
    int selected_room_{};
    static constexpr int crystal_rows=16;
    bool at_slime() const {
        return !tower_ && analysis_==Analysis::graph && !canvases_.empty() &&
            scene_.map_machine->is_dt_table(canvases_[selected_].graph,module_);
    }
    static constexpr int trace_top=114,trace_rows=10,trace_stride=51;

    void analysis(Analysis view) {
        analysis_=view;
        update_observation();
        paint();
    }

    void update_observation() {
        next_sample_=0;
        if (!tower_ || canvases_.empty()) return;
        auto* graph=canvases_[selected_].graph;
        scene_.map_machine->observe_office_timing(graph);
        work_.clear();
        sample_timing(SDL_GetTicksNS());
    }

    void sample_timing(Uint64 now) {
        auto* graph=canvases_[selected_].graph;
        work_.resize(nodus_headless_get_module_count(graph));
        for (int i=0;i<int(work_.size());++i) {
            auto& sample=work_[i];
            sample.bytes=scene_.map_machine->table_field_bytes(graph,i);
            std::uint64_t runs{};
            double wall{};
            const bool measured=nodus_headless_get_module_timing(graph,i,&runs,&wall);
            sample.duty.reset();
            sample.runs_per_second.reset();
            if (measured && sample.time && now>sample.time && wall>=sample.wall && runs>=sample.runs) {
                const auto seconds=double(now-sample.time)*1.e-9;
                sample.duty=(wall-sample.wall)/seconds;
                sample.runs_per_second=double(runs-sample.runs)/seconds;
            }
            sample.time=measured ? now : 0;
            sample.wall=wall;
            sample.runs=runs;
            std::move(sample.history.begin()+1,sample.history.end(),sample.history.begin());
            sample.history.back()=sample.duty;
        }
    }

    int trace_first() const {
        const int count=trace_ ? int(trace_->hops().size()) :
            nodus_headless_get_edge_count(canvases_[selected_].graph);
        const int current=trace_ ? trace_row_ : selected_edge_;
        return std::clamp(current-trace_rows+1,0,std::max(0,count-trace_rows));
    }

    static std::string trim(std::string text,std::size_t length) {
        return text.size()>length ? "..."+text.substr(text.size()-length+3) : text;
    }

    static std::string mode_name(int mode) {
        constexpr std::array names{"Sequential","Pooled","Slip","Free"};
        return mode>=0 && mode<int(names.size()) ? names[mode] : "Inherit";
    }

    static std::string rate(std::optional<double> value) {
        if (!value) return "--";
        std::ostringstream out;
        out << std::fixed << std::setprecision(1) << *value;
        return out.str();
    }

    void analysis_buttons(SDL_Renderer* canvas) const {
        if (tower_) {
            box(canvas,0,52,1024,32,{18,31,40,255});
            text_at(canvas,18,60,"PgUp/PgDn Canvas    Click a table or use Up/Down    Esc Close",1.f,{164,204,221,255});
            return;
        }
        box(canvas,690,56,132,24,analysis_==Analysis::quartz ? SDL_Color{39,85,103,255} : SDL_Color{28,56,68,255});
        text_at(canvas,702,62,"Q  QUARTZ",1.f,{227,241,247,255});
        box(canvas,832,56,174,24,analysis_==Analysis::graph ? SDL_Color{39,85,103,255} : SDL_Color{28,56,68,255});
        text_at(canvas,844,62,analysis_==Analysis::graph ? "V  CLOSE GRAPH" : "V  TIMING GRAPH",1.f,{227,241,247,255});
    }

    void paint_quartz(SDL_Renderer* canvas) {
        constexpr SDL_Color ink{227,241,247,255}, quiet{164,204,221,255}, teal{118,238,174,255};
        graph_hits_.clear();
        text_at(canvas,24,107,"FITTED QUARTZ CRYSTALS",1.65f,ink);
        text_at(canvas,24,141,"Boards without a local quartz reference take their timing from the house clock.",1.f,quiet);
        text_at(canvas,24,179,"BOARD",1.f,quiet);
        text_at(canvas,744,179,"REFERENCE",1.f,quiet);
        text_at(canvas,876,179,"FREQUENCY",1.f,quiet);
        const auto count=int(scene_.timing_crystals.size());
        for (int i=crystal_scroll_;i<std::min(count,crystal_scroll_+crystal_rows);++i) {
            const auto y=202.f+29.f*(i-crystal_scroll_);
            const auto& crystal=scene_.timing_crystals[i];
            box(canvas,20,y,984,26,{28,56,68,255});
            text_at(canvas,29,y+7,trim(crystal.board,85),1.f,ink);
            text_at(canvas,744,y+7,crystal.reference,1.f,teal);
            text_at(canvas,876,y+7,trim(crystal.frequency,15),1.f,ink);
        }
        text_at(canvas,24,689,std::to_string(count)+" fitted   Up / Down or wheel to scroll   Q back",1.f,quiet);
    }

    void paint_graph(SDL_Renderer* canvas,NodusHeadlessGraph* graph) {
        constexpr SDL_Color ink{227,241,247,255}, quiet{164,204,221,255}, amber{255,181,89,255},
            blue{106,183,255,255}, active{118,238,174,255}, dim{83,127,148,255}, panel{27,49,61,255};
        constexpr std::array<SDL_Color,5> modes{{{238,165,103,255},{105,173,254,255},
            {200,153,244,255},{103,216,177,255},{146,165,175,255}}};
        graph_hits_.clear();
        std::vector<GP_CanvasModuleDesc> nodes(nodus_headless_get_module_count(graph));
        if (nodes.empty()) {
            text_at(canvas,24,106,"No tables on this canvas",1.25f,quiet);
            return;
        }
        SDL_FRect extent{};
        for (int i=0;i<int(nodes.size());++i) {
            auto& node=nodes[i];
            if (!nodus_headless_get_module_desc(graph,i,&node)) continue;
            const SDL_FRect bounds{float(node.x),float(node.y),float(node.w),float(node.h)};
            if (SDL_RectEmptyFloat(&extent)) extent=bounds;
            else SDL_GetRectUnionFloat(&extent,&bounds,&extent);
        }
        const float scale=std::min(652.f/std::max(1.f,extent.w),508.f/std::max(1.f,extent.h));
        std::vector<SDL_FRect> bounds;
        for (const auto& node : nodes) {
            bounds.push_back({24.f+(float(node.x)-extent.x)*scale,124.f+(float(node.y)-extent.y)*scale,
                              float(node.w)*scale,float(node.h)*scale});
        }
        std::map<int,const RouteTrace::Hop*> hops;
        if (trace_ && trace_valid_)
            for (const auto& hop : trace_->hops())
                if (hop.graph==graph) hops.emplace(hop.edge,&hop);
        for (int i=0;i<nodus_headless_get_edge_count(graph);++i) {
            GP_CanvasEdgeDesc edge{};
            int type{};
            if (!nodus_headless_get_edge(graph,i,&edge,&type) ||
                edge.a_module<0 || edge.b_module<0 ||
                edge.a_module>=int(bounds.size()) || edge.b_module>=int(bounds.size())) continue;
            const auto& a=bounds[edge.a_module];
            const auto& b=bounds[edge.b_module];
            const auto hop=hops.find(i);
            auto tone=trace_ ? SDL_Color{51,76,91,255} : dim;
            if (hop!=hops.end())
                tone=hop->second->writes_per_second.value_or(0.)>0. ? active : quiet;
            color(canvas,tone);
            SDL_RenderLine(canvas,a.x+a.w*.5f,a.y+a.h*.5f,b.x+b.w*.5f,b.y+b.h*.5f);
            if (hop!=hops.end())
                dot_at(canvas,(a.x+a.w*.5f+b.x+b.w*.5f)*.5f,(a.y+a.h*.5f+b.y+b.h*.5f)*.5f,2,tone);
        }
        for (int i=0;i<int(bounds.size());++i) {
            const auto& b=bounds[i];
            if (SDL_RectEmptyFloat(&b)) continue;
            graph_hits_.emplace_back(i,b);
            int mode{-1};
            nodus_headless_get_module_exec_mode(graph,i,&mode);
            const auto tint=modes[mode>=0 && mode<4 ? mode : 4];
            box(canvas,b.x,b.y,b.w,b.h,i==module_ ? SDL_Color{48,81,97,255} : panel);
            box(canvas,b.x,b.y,std::min(b.w,4.f),b.h,tint);
            if (b.w>=48.f && b.h>=11.f) {
                const auto length=static_cast<std::size_t>((b.w-9.f)/8.f);
                text_at(canvas,b.x+6,b.y+2,trim(nodes[i].label,length),1.f,ink);
            }
        }
        box(canvas,702,100,304,560,panel);
        const int module=std::clamp(module_,0,int(nodes.size())-1);
        text_at(canvas,719,119,trim(nodes[module].label,33),1.f,ink);
        int mode{-1}, skip{};
        nodus_headless_get_module_exec_mode(graph,module,&mode);
        gp_canvas_get_module_exec_skip_count(nodus_headless_canvas_context(graph),module,&skip);
        text_at(canvas,719,145,mode_name(mode)+"    Cadence 1 / "+std::to_string(int64_t(skip)+1),1.f,quiet);
        if (tower_ && module<int(work_.size())) {
            const auto& sample=work_[module];
            text_at(canvas,719,204,"PROCESSOR ACTIVITY",1.35f,amber);
            text_at(canvas,719,232,sample.duty ? rate(*sample.duty*1000.)+" ms wall time / s" : "Collecting table wall time",1.f,ink);
            text_at(canvas,719,253,rate(sample.runs_per_second)+" runs / s",1.f,quiet);
            box(canvas,719,274,270,87,{18,31,40,255});
            const auto peak=std::accumulate(sample.history.begin(),sample.history.end(),1.,
                [](double v,const auto& entry) { return std::max(v,entry.value_or(0.)); });
            color(canvas,amber);
            for (std::size_t i=1;i<sample.history.size();++i) {
                if (!sample.history[i-1] || !sample.history[i]) continue;
                SDL_RenderLine(canvas,725.f+11.f*float(i-1),351.f-68.f*float(*sample.history[i-1]/peak),
                                      725.f+11.f*float(i),351.f-68.f*float(*sample.history[i]/peak));
            }
            text_at(canvas,719,372,"Last 12 s   /   "+rate(peak*1000.)+" ms/s scale",1.f,quiet);
            text_at(canvas,719,437,"RETAINED BOARD MEMORY",1.35f,blue);
            if (sample.bytes) {
                const auto max_bytes=std::accumulate(work_.begin(),work_.end(),std::size_t{1},
                    [](std::size_t biggest,const auto& entry) { return std::max(biggest,entry.bytes.value_or(0)); });
                box(canvas,719,485,270,13,{18,31,40,255});
                box(canvas,719,485,270.f*float(double(*sample.bytes)/double(max_bytes)),13,blue);
                text_at(canvas,719,465,rate(double(*sample.bytes)/1024.)+" KiB of numeric fields",1.f,ink);
                text_at(canvas,719,515,"Bar scale   "+rate(double(max_bytes)/1024.)+" KiB",1.f,quiet);
            } else text_at(canvas,719,466,"No compiled table class reported",1.f,quiet);
            text_at(canvas,719,558,"Contract fields only",1.f,quiet);
        } else {
            text_at(canvas,719,210,"EXECUTION MODES",1.3f,quiet);
            for (int i=0;i<int(modes.size());++i) {
                const float y=243.f+24.f*i;
                box(canvas,719,y,10,10,modes[i]);
                text_at(canvas,739,y,mode_name(i),1.f,ink);
            }
            text_at(canvas,719,408,"FIFO ROUTE",1.3f,quiet);
            text_at(canvas,719,441,trace_ ? std::to_string(hops.size())+" traced edges on this canvas" :
                    "T traces the selected table",1.f,ink);
            if (trace_) {
                text_at(canvas,719,464,trace_valid_ ? "Green   Recent FIFO writes" : "Route changed   Reopen with T",1.f,active);
                text_at(canvas,719,485,"V opens the route readings",1.f,quiet);
            }
        }
        if (at_slime()) {
            const auto& map=*scene_.map_machine;
            text_at(canvas,719,545,"DT SYSTEM",1.25f,quiet);
            text_at(canvas,719,570,"[ / ]  Window   "+map.slime_readout("dt_window"),1.f,ink);
            text_at(canvas,719,589,"J / K  Step cap "+map.slime_readout("dt_max_step"),1.f,ink);
            text_at(canvas,719,608,"Next "+map.slime_readout("dt_proposed")+"   "+map.slime_readout("dt_substeps")+" substeps",1.f,quiet);
            text_at(canvas,719,627,"- / + Delay   "+map.slime_readout("dt_delay")+"   . Step",1.f,ink);
            text_at(canvas,719,646,slime_command_refused_ ? "Control FIFO could not take command" :
                "Space   "+map.slime_readout("run"),1.f,slime_command_refused_ ? amber : ink);
        }
        text_at(canvas,24,680,tower_ ? "Click a table or use Up/Down     PgUp/PgDn moves between canvases" :
                "Click a table or use Up/Down    PgUp/PgDn Canvas    S DT System",1.f,quiet);
    }

    void paint_trace(SDL_Renderer* canvas) {
        constexpr SDL_Color ink{227,241,247,255}, quiet{164,204,221,255}, active{118,238,174,255};
        const auto heading=trace_ ? "ROUTE TRACE" : "CANVAS EDGES";
        text_at(canvas,18,58,heading,1.55f,ink);
        text_at(canvas,18,83,trace_ ? trim(trace_->origin(),120) :
                "Select an edge, then press T or Enter. PgUp / PgDn changes canvas.",1.f,quiet);
        if (trace_ && !trace_valid_) {
            text_at(canvas,18,trace_top,"The route changed. Press T, then T again to rebuild the trace.",1.15f,quiet);
            return;
        }
        const auto graph=canvases_[selected_].graph;
        const int count=trace_ ? int(trace_->hops().size()) : nodus_headless_get_edge_count(graph);
        if (!count) text_at(canvas,18,trace_top,trace_ ? "No connected edges" : "No edges on this canvas",1.15f,quiet);
        const int first=trace_first();
        for (int i=first;i<std::min(first+trace_rows,count);++i) {
            const float y=float(trace_top+(i-first)*trace_stride);
            if (i==(trace_ ? trace_row_ : selected_edge_)) box(canvas,14,y-3,996,47,{28,56,68,255});
            if (trace_) {
                const auto& hop=trace_->hops()[i];
                const auto kind=hop.direction==-1 ? "Upstream" : hop.direction==1 ? "Downstream" :
                    hop.direction==2 ? "Loop" : "Selected";
                const auto tone=hop.writes_per_second.value_or(0.)>0. ? active : quiet;
                text_at(canvas,22,y,trim(hop.from,74),1.f,ink);
                text_at(canvas,22,y+16,"> "+trim(hop.to,71),1.f,ink);
                text_at(canvas,551,y+2,std::string(kind)+(hop.via_tool ? " via tool" : "")+
                    "    "+mode_name(hop.from_mode)+" > "+mode_name(hop.to_mode),1.f,tone);
                const auto queue=hop.occupancy ? std::to_string(*hop.occupancy) : "--";
                text_at(canvas,551,y+20,"Write "+rate(hop.writes_per_second)+"/s  Read "+
                    rate(hop.reads_per_second)+"/s  FIFO "+queue+"/"+std::to_string(hop.capacity)+
                    "  Refused "+(hop.refused ? std::to_string(*hop.refused) : "--"),1.f,tone);
            } else {
                GP_CanvasEdgeDesc edge{};
                int32_t type{};
                GP_CanvasModuleDesc from{},to{};
                if (!nodus_headless_get_edge(graph,i,&edge,&type)) continue;
                nodus_headless_get_module_desc(graph,edge.a_module,&from);
                nodus_headless_get_module_desc(graph,edge.b_module,&to);
                text_at(canvas,22,y,"#"+std::to_string(i)+"  "+std::string(from.label)+" : "+
                    std::to_string(edge.a_contact_idx),1.1f,ink);
                text_at(canvas,22,y+20,"> "+std::string(to.label)+" : "+
                    std::to_string(edge.b_contact_idx),1.1f,quiet);
            }
        }
        text_at(canvas,18,652,std::to_string(count)+" edges   Up / Down or wheel to scroll   T "+
            (trace_ ? "close trace" : "trace edge")+"   E edge list   Esc close",1.f,ink);
        if (trace_) text_at(canvas,18,679,
            "Green = recent writes. Tool continuations can branch. Counters observe FIFOs without consuming packets.",1.f,quiet);
    }

    void collect(NodusHeadlessGraph* graph,std::string title,int depth) {
        if (!graph) return;
        canvases_.push_back({graph,title});
        const auto count=nodus_headless_get_module_count(graph);
        for (int module=0; module<count; ++module) {
            GP_CanvasModuleDesc desc{};
            if (!nodus_headless_get_module_desc(graph,module,&desc)) continue;
            const auto rows=nodus_headless_get_module_row_count(graph,module);
            for (int row=0; row<rows; ++row)
                if (auto* child=nodus_headless_row_canvas(graph,module,row))
                    collect(child,depth==0 ? desc.label : title+" / "+desc.label,depth+1);
        }
    }
    void paint_rooms(SDL_Renderer* canvas) {
        constexpr SDL_Color ink{227,241,247,255}, quiet{164,204,221,255};
        const auto& map=*scene_.map_machine;
        const auto rooms=map.room_clocks();
        text_at(canvas,24,104,"ROOM CLOCKS",1.65f,ink);
        text_at(canvas,24,137,"ROOM",1.f,quiet);
        text_at(canvas,380,137,"HOPS",1.f,quiet);
        text_at(canvas,490,137,"RATE",1.f,quiet);
        text_at(canvas,620,137,"ELAPSED",1.f,quiet);
        constexpr int visible=17;
        const auto first=std::clamp(selected_room_-visible+1,0,std::max(0,int(rooms.size())-visible));
        for (int index=first;index<int(rooms.size()) && index<first+visible;++index) {
            const auto& room=rooms[index];
            const auto y=166.f+26.f*(index-first);
            if (index==selected_room_) box(canvas,18,y-5,726,24,{39,85,103,255});
            text_at(canvas,24,y,trim(room.room,39),1.f,ink);
            text_at(canvas,380,y,room.distance<0 ? "-" : std::to_string(room.distance),1.f,quiet);
            std::ostringstream reading;
            reading << std::fixed << std::setprecision(3) << room.effective_rate << "x";
            text_at(canvas,490,y,reading.str(),1.f,ink);
            reading.str("");
            reading << std::fixed << std::setprecision(1) << room.seconds << " s";
            text_at(canvas,620,y,reading.str(),1.f,quiet);
        }
        text_at(canvas,760,160,"P  DISTANCE PRIORITY",1.f,quiet);
        text_at(canvas,760,186,map.room_priority_enabled()?"ON":"OFF",1.f,ink);
        text_at(canvas,760,235,"SPACE  SLIME SCHEDULE",1.f,quiet);
        text_at(canvas,760,261,map.room_scheduling_enabled()?"ROOM CLOCK":"CONTINUOUS",1.f,ink);
        text_at(canvas,760,310,"- / + CARD GATE",1.f,quiet);
        text_at(canvas,760,336,"1 / "+std::to_string(map.room_gate_ratio()),1.f,ink);
        text_at(canvas,24,657,"UP/DOWN SELECT     [ / ] ROOM RATE     C TABLES",1.f,quiet);
    }

    void paint() {
        const auto& item=canvases_[selected_];
        auto* renderer=sheet_.canvas();
        color(renderer,{18,31,40,255});
        SDL_RenderClear(renderer);
        const auto title=(tower_ ? std::string("OFFICE CPU  /  ") : std::string{})+trim(item.title,51);
        text_at(renderer,18,10,title,1.5f,{227,241,247,255});
        GP_CanvasModuleDesc table{};
        int mode{-1},skip{};
        constexpr std::array modes{"Sequential","Pooled","Slip","Free"};
        if (nodus_headless_get_module_desc(item.graph,module_,&table) &&
            nodus_headless_get_module_exec_mode(item.graph,module_,&mode)) {
            const auto* name=mode >= 0 && mode < int(modes.size()) ? modes[mode] : "Inherit";
            gp_canvas_get_module_exec_skip_count(nodus_headless_canvas_context(item.graph),module_,&skip);
            text_at(renderer,18,36,std::string(table.label)+"   "+name+"   1 / "+std::to_string(int64_t(skip)+1),
                    1.f,{227,241,247,255});
        }
        text_at(renderer,18,60,"PgUp/PgDn Canvas  Up/Down Table  0-4 Mode  -/+ Cadence  R Rows  C Rooms",
                1.f,{164,204,221,255});
        text_at(renderer,768,22,std::to_string(selected_+1)+"/"+std::to_string(canvases_.size()),1.5f,{227,241,247,255});
        text_at(renderer,898,22,"PREV  NEXT",1.25f,{227,241,247,255});
        if (analysis_!=Analysis::none || trace_ || edge_list_) {
            box(renderer,0,52,1024,668,{18,31,40,255});
            if (analysis_==Analysis::graph) paint_graph(renderer,item.graph);
            else if (analysis_==Analysis::quartz) paint_quartz(renderer);
            else if (analysis_==Analysis::rooms) paint_rooms(renderer);
            else paint_trace(renderer);
            analysis_buttons(renderer);
            sheet_.upload();
            return;
        }
        text_at(renderer,18,77,"T Trace table   E Select edge",1.f,{164,204,221,255});
        const auto canvas = nodus_headless_canvas_context(item.graph);
        if (inspect_rows_) {
            const auto receipt = scene_.map_machine->clock_table_product(item.graph,module_,scene_.folder);
            constexpr SDL_Color heading{164,204,221,255}, body{227,241,247,255};
            if (!receipt.empty()) {
                const auto package = receipt.parent_path();
                text_at(renderer,18,93,receipt.lexically_relative(scene_.folder).generic_string(),1.f,heading);
                std::string retained;
                for (const auto* file : {"authored-source.py","compiler-request.json","extraction-contract.yaml","repository-ssa.txt"}) {
                    if (std::filesystem::is_regular_file(package/file)) {
                        if (!retained.empty()) retained += "   ";
                        retained += file;
                    }
                }
                text_at(renderer,18,112,retained,1.f,heading);
            }
            text_at(renderer,18,142,"ROW  KIND      IN  OUT  LIVE TOOL",1.f,heading);
            const int count = gp_canvas_get_module_row_count(canvas,module_);
            for (int row=first_row_; row<std::min(first_row_+21,count); ++row) {
                GP_CanvasModuleRowInfo info{};
                char plugin[512]{};
                if (!gp_canvas_get_module_row(canvas,module_,row,&info,plugin,sizeof(plugin))) continue;
                const auto kind = static_cast<ModuleRowKind>(info.kind);
                const char* name = kind == ModuleRowKind::Input ? "Input" : kind == ModuleRowKind::Output ? "Output" : "Tool";
                const float y = 169.f+24.f*float(row-first_row_);
                text_at(renderer,18,y,std::to_string(row+1),1.f,body);
                text_at(renderer,58,y,name,1.f,body);
                text_at(renderer,132,y,std::to_string(info.consumes),1.f,body);
                text_at(renderer,166,y,std::to_string(info.produces),1.f,body);
                text_at(renderer,212,y,*plugin ? std::string(plugin).substr(0,97) : std::to_string(info.tool),1.f,body);
            }
            analysis_buttons(renderer);
            sheet_.upload();
            return;
        }
        if (!nodus_headless_ui_viewport(item.graph,raster_width,raster_height) ||
            !gp_canvas_raster_rgba(canvas,pixels_.data(),int32_t(pixels_.size())))
            throw std::runtime_error("Cannot draw the live Nodus canvas");
        std::unique_ptr<SDL_Surface,decltype(&SDL_DestroySurface)> image(
            SDL_CreateSurfaceFrom(raster_width,raster_height,SDL_PIXELFORMAT_RGBA32,pixels_.data(),raster_width*4),
            SDL_DestroySurface);
        std::unique_ptr<SDL_Texture,decltype(&SDL_DestroyTexture)> texture(
            image ? SDL_CreateTextureFromSurface(renderer,image.get()) : nullptr,SDL_DestroyTexture);
        const SDL_FRect bounds{0,float(header),float(raster_width),float(raster_height)};
        if (!texture || !SDL_RenderTexture(renderer,texture.get(),nullptr,&bounds))
            throw std::runtime_error("Cannot present the live Nodus canvas");
        analysis_buttons(renderer);
        sheet_.upload();
    }
};

class GeometryGroupsPage {
public:
    explicit GeometryGroupsPage(ViewRack& filter) : filter_(filter) { paint(); }
    void scroll(int steps) {
        first_ = std::clamp(first_+steps,0,std::max(0,int(filter_.geometry_groups().size())-rows));
        paint();
    }
    void click(float x,float y,int width,int height) {
        const auto scale = std::min(.94*width/PageSurface::width,.94*height/PageSurface::height);
        if (scale <= 0.) return;
        x = float((x-(width-PageSurface::width*scale)/2)/scale);
        y = float((y-(height-PageSurface::height*scale)/2)/scale);
        if (x < 48 || x > 976 || y < top || y >= top+rows*stride) return;
        filter_.toggle_geometry_group(first_+int((y-top)/stride));
        paint();
    }
    void present(int width,int height) const { sheet_.present(width,height); }

private:
    static constexpr int top = 125, stride = 41, rows = 13;
    ViewRack& filter_;
    PageSurface sheet_;
    int first_{};

    void paint() {
        constexpr SDL_Color paper{233,237,237,255}, ink{21,39,43,255}, line{210,220,220,255},
                            accent{34,83,89,255}, quiet{59,72,74,255};
        auto* canvas = sheet_.canvas();
        color(canvas,paper);
        SDL_RenderClear(canvas);
        text_at(canvas,48,35,"GEOMETRY FILTER",4,ink);
        if (filter_.has_sampled_visibility()) {
            box(canvas,690,33,286,33,line);
            text_at(canvas,700,43,filter_.sampled_visibility_enabled()
                ? "LOS + 1 bounce  ON" : "LOS + 1 bounce  OFF",2,accent);
        }
        text_at(canvas,48,88,"TRIANGLE GROUP",2,accent);
        text_at(canvas,752,88,"LABELS",2,accent);
        text_at(canvas,872,88,"STATE",2,accent);
        const auto groups = filter_.geometry_groups();
        for (int i = first_; i < std::min(first_+rows,int(groups.size())); ++i) {
            const auto y = float(top+(i-first_)*stride);
            const auto& group = groups[i];
            const bool enabled = filter_.geometry_group_enabled(i);
            box(canvas,48,y-6,928,1,line);
            text_at(canvas,48,y,group.identity.substr(0,96),1,ink);
            std::string labels;
            for (const auto& label : group.labels) {
                if (!labels.empty()) labels += ", ";
                labels += label;
            }
            text_at(canvas,752,y,labels.substr(0,16),1,accent);
            text_at(canvas,872,y,enabled ? "Included" : "Excluded",2,enabled ? accent : quiet);
        }
        text_at(canvas,48,682,"Wheel  Scroll    Click  Toggle    Esc  Close",2,ink);
        text_at(canvas,804,682,std::to_string(first_+1)+"/"+std::to_string(groups.size()),2,ink);
        sheet_.upload();
    }
};

// Fabricator Server replies arrive on a later frame tick, possibly after the page that asked has closed.
// Wrapping a continuation in a page's guard drops the reply once that page is gone.
class ReplyGuard {
public:
    template<class F> MapMachine::Reply operator()(F handler) const {
        return [life=std::weak_ptr<const char>(token_),handler=std::move(handler)](const std::string& reply) mutable {
            if (!life.expired()) handler(reply);
        };
    }
private:
    std::shared_ptr<const char> token_ = std::make_shared<const char>();
};

class StockPage {
public:
    static constexpr std::string_view pending = "Waiting for the Fabricator Server...";
    StockPage(Scene& scene,std::optional<std::size_t> chassis = {},bool computer = false)
        : scene_(scene),chassis_(chassis),computer_(computer),
          can_restart_(computer && std::getenv("NODUS_PLAY_RESTART_REQUEST")) {
        for (const auto& entry : scene_.office_stock->entries)
            if (!chassis_ || *chassis_ == entry.chassis) entries_.push_back(&entry);
        if (entries_.empty()) throw std::runtime_error("No stock locations for this machine");
        paint();
    }

    void key(SDL_Scancode key) {
        switch (key) {
        case SDL_SCANCODE_UP: select(selected_-1); break;
        case SDL_SCANCODE_DOWN: select(selected_+1); break;
        case SDL_SCANCODE_PAGEUP: select(selected_-visible_); break;
        case SDL_SCANCODE_PAGEDOWN: select(selected_+visible_); break;
        case SDL_SCANCODE_LEFT: if (!chassis_ && quantity_ > 1) --quantity_; break;
        case SDL_SCANCODE_RIGHT: if (!chassis_ && quantity_ < std::numeric_limits<int>::max()) ++quantity_; break;
        case SDL_SCANCODE_RETURN: apply(); break;
        default: return;
        }
        paint();
    }

    void click(float mx,float my,int width,int height) {
        const auto scale = std::min(.94*width/PageSurface::width,.94*height/PageSurface::height);
        if (scale <= 0.) return;
        const auto x = (mx-(width-PageSurface::width*scale)*.5)/scale;
        const auto y = (my-(height-PageSurface::height*scale)*.5)/scale;
        if (x < 52. || x > 972.) return;
        if (can_restart_ && x >= 618. && y >= 563. && y < 610.) {
            if (confirm_restart_) restart_ = true;
            else confirm_restart_ = true;
        } else if (y >= 139. && y < 139.+visible_*42) {
            confirm_restart_ = false;
            const auto index = start()+static_cast<int>((y-139.)/42.);
            if (index < static_cast<int>(entries_.size())) select(index);
        } else if (y >= 563. && y < 610. && x < 318.) {
            apply();
        } else if (!chassis_ && y >= 563. && y < 610. && x >= 368. && x < 520.) {
            key(x < 424. ? SDL_SCANCODE_LEFT : SDL_SCANCODE_RIGHT);
            return;
        }
        paint();
    }

    const std::string& feedback() const { return feedback_; }
    bool restart_requested() const { return restart_; }
    void present(int width,int height) { sheet_.present(width,height); }

private:
    static constexpr int visible_ = 9;
    Scene& scene_;
    std::optional<std::size_t> chassis_;
    bool computer_{}, can_restart_{}, confirm_restart_{}, restart_{};
    std::vector<const OfficeStock::Entry*> entries_;
    PageSurface sheet_;
    int selected_{}, quantity_{1};
    std::string feedback_;
    ReplyGuard guard_;

    int start() const { return selected_/visible_*visible_; }
    void select(int index) { selected_ = std::clamp(index,0,static_cast<int>(entries_.size())-1); }

    void apply() {
        try {
            const auto& entry = *entries_[selected_];
            feedback_ = pending;
            auto done = guard_([this](const std::string& reply) {
                feedback_ = reply;
                if (feedback_.starts_with("OK ")) feedback_.erase(0,3);
                try { paint(); } catch (const std::exception&) {}
            });
            if (chassis_) scene_.load_office_parcel(entry,std::move(done));
            else scene_.order_office_part(entry.key,quantity_,std::move(done));
        } catch (const std::exception& error) { feedback_ = error.what(); }
    }

    void paint() {
        auto* canvas = sheet_.canvas();
        constexpr SDL_Color paper{241,235,218,255}, ink{29,36,39,255},
                            blue{33,78,88,255}, white{250,248,238,255};
        color(canvas,paper);
        SDL_RenderClear(canvas);
        text_at(canvas,52,45,chassis_ ? "LOAD RACK STOCK" : computer_ ? "OFFICE COMPUTER" : "PARTS CATALOGUE",4,ink);
        text_at(canvas,52,108,chassis_ ? scene_.inventory_parts[*chassis_].label : "Order electrical parts, stock and chips",2,ink);
        for (int row = start(); row < std::min(start()+visible_,static_cast<int>(entries_.size())); ++row) {
            const auto& entry = *entries_[row];
            const float y = 139.f+42.f*(row-start());
            const bool selected = row == selected_;
            if (selected) box(canvas,52,y,920,37,blue);
            const auto column = selected ? white : ink;
            text_at(canvas,65,y+8,entry.key,2,column);
            text_at(canvas,470,y+8,entry.location,2,column);
            if (!entry.typical.empty()) text_at(canvas,752,y+8,entry.typical,2,column);
        }
        text_at(canvas,52,528,entries_[selected_]->description,2,ink);
        box(canvas,52,563,266,47,blue);
        text_at(canvas,76,579,chassis_ ? "Load selected parcel" : "Order selected part",2,white);
        if (!chassis_) text_at(canvas,368,579,"<   "+std::to_string(quantity_)+"   >",2,ink);
        if (can_restart_) {
            box(canvas,618,563,354,47,blue);
            text_at(canvas,638,579,confirm_restart_ ? "Confirm rebuild and restart" : "Rebuild and restart",2,white);
        }
        if (!feedback_.empty()) text_at(canvas,52,626,feedback_,2,ink);
        else if (computer_ && scene_.inventory_parts[scene_.office_stock->mail].label == "Street mailbox")
            text_at(canvas,52,626,"Collect deliveries at the street mailbox",2,ink);
        text_at(canvas,52,671,chassis_ ? "Up / Down  Select    Enter  Load    Esc  Close" :
            "Up / Down  Select    Left / Right  Quantity    Enter  Order    Esc  Close",2,ink);
        sheet_.upload();
    }
};

// The office bulletin board: every text file in the folder its environment variable names, read when the
// board is opened and again on R. A file with a NUL byte in it is not text and is not pinned.
class BulletinPage {
public:
    explicit BulletinPage(std::string env) : env_(std::move(env)) { read(); paint(); }

    void key(SDL_Scancode key) {
        switch (key) {
        case SDL_SCANCODE_LEFT: select(selected_-1); break;
        case SDL_SCANCODE_RIGHT: case SDL_SCANCODE_TAB: select(selected_+1); break;
        case SDL_SCANCODE_UP: scroll(-1); return;
        case SDL_SCANCODE_DOWN: scroll(1); return;
        case SDL_SCANCODE_PAGEUP: scroll(-lines_); return;
        case SDL_SCANCODE_PAGEDOWN: case SDL_SCANCODE_SPACE: scroll(lines_); return;
        case SDL_SCANCODE_HOME: top_ = 0; break;
        case SDL_SCANCODE_R: read(); break;
        default: return;
        }
        paint();
    }

    void scroll(int steps) {
        if (docs_.empty()) return;
        const int last = std::max(0,static_cast<int>(docs_[selected_].lines.size())-lines_);
        top_ = std::clamp(top_+steps,0,last);
        paint();
    }

    void click(float mx,float my,int width,int height) {
        const auto [x,y] = PageSurface::coordinates(mx,my,width,height);
        if (x >= 40. && x < 300. && y >= top_y && y < top_y+titles_*row_h)
            select(static_cast<int>((y-top_y)/row_h));
        paint();
    }

    void present(int width,int height) { sheet_.present(width,height); }

private:
    struct Document { std::string name; std::vector<std::string> lines; };
    static constexpr float top_y = 104.f, row_h = 26.f, line_h = 17.f;
    static constexpr int titles_ = 21, lines_ = 32, columns_ = 54, title_columns_ = 20;
    std::string env_, folder_, status_;
    std::vector<Document> docs_;
    PageSurface sheet_;
    int selected_{}, top_{};

    void select(int index) {
        if (docs_.empty()) return;
        selected_ = std::clamp(index,0,static_cast<int>(docs_.size())-1);
        top_ = 0;
    }

    // The page's bitmap font is ASCII: the common typographic marks become their ASCII forms.
    static std::string ascii(const std::string& text) {
        std::string out;
        for (std::size_t i = 0; i < text.size();) {
            const auto c = static_cast<unsigned char>(text[i]);
            if (c < 0x80) {
                if (c == '\t') out += "    ";
                else if (c != '\r') out += static_cast<char>(c);
                ++i;
                continue;
            }
            const int length = c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : c >= 0xC0 ? 2 : 1;
            std::uint32_t point = length == 4 ? c & 7u : length == 3 ? c & 15u : c & 31u;
            for (int k = 1; k < length && i+k < text.size(); ++k) point = point<<6 | (static_cast<unsigned char>(text[i+k]) & 63u);
            i += length;
            switch (point) {
            case 0x2013: case 0x2014: case 0x2212: out += '-'; break;
            case 0x2018: case 0x2019: out += '\''; break;
            case 0x201C: case 0x201D: out += '"'; break;
            case 0x2026: out += "..."; break;
            case 0x00A0: out += ' '; break;
            case 0x00B0: out += " deg"; break;
            case 0x00D7: out += 'x'; break;
            case 0x2192: out += "->"; break;
            default: out += '?';
            }
        }
        return out;
    }

    static std::vector<std::string> wrap(const std::string& text,int columns) {
        std::vector<std::string> lines;
        std::istringstream source(text);
        for (std::string line; std::getline(source,line);) {
            const auto indent = std::min(line.find_first_not_of(' '),line.size());
            const std::string lead(std::min<std::size_t>(indent,12),' ');
            std::string current;
            std::istringstream words(line);
            for (std::string word; words >> word;) {
                while (static_cast<int>(word.size()) > columns-static_cast<int>(lead.size())) {
                    if (!current.empty()) lines.push_back(std::exchange(current,{}));
                    const auto room = columns-lead.size();
                    lines.push_back(lead+word.substr(0,room));
                    word.erase(0,room);
                }
                if (current.empty()) current = lead+word;
                else if (static_cast<int>(current.size()+1+word.size()) <= columns) current += ' '+word;
                else lines.push_back(std::exchange(current,lead+word));
            }
            lines.push_back(current);
        }
        return lines;
    }

    void read() {
        docs_.clear();
        status_.clear();
        selected_ = top_ = 0;
        const auto* folder = std::getenv(env_.c_str());
        if (!folder || !*folder) { status_ = "Set "+env_+" to a folder of text files to pin them here"; return; }
        folder_ = folder;
        try {
            const auto root = std::filesystem::u8path(folder_);
            if (!std::filesystem::is_directory(root)) { status_ = env_+" names no folder"; return; }
            for (const auto& entry : std::filesystem::directory_iterator(root)) {
                if (!entry.is_regular_file() || entry.file_size() > (std::uintmax_t{4} << 20)) continue;
                std::ifstream in(entry.path(),std::ios::binary);
                const std::string text{std::istreambuf_iterator<char>(in),std::istreambuf_iterator<char>()};
                if (!in.eof() && in.fail()) continue;
                if (text.find('\0') != std::string::npos) continue;
                const auto name = entry.path().filename().u8string();
                docs_.push_back({ascii(std::string(name.begin(),name.end())),wrap(ascii(text),columns_)});
            }
        } catch (const std::exception& error) {
            status_ = error.what();
        }
        std::ranges::sort(docs_,{},&Document::name);
        if (docs_.empty() && status_.empty()) status_ = "Nothing pinned: the folder holds no text files";
    }

    void paint() {
        auto* canvas = sheet_.canvas();
        constexpr SDL_Color cork{196,160,112,255}, paper{246,243,232,255}, ink{29,36,39,255},
                            blue{33,78,88,255}, white{250,248,238,255};
        color(canvas,cork);
        SDL_RenderClear(canvas);
        text_at(canvas,40,26,"BULLETIN BOARD",3,ink);
        text_at(canvas,40,66,ascii(folder_.empty() ? "$"+env_ : folder_),1.5,ink);
        const int first = selected_/titles_*titles_;
        for (int row = first; row < std::min(first+titles_,static_cast<int>(docs_.size())); ++row) {
            const float y = top_y+row_h*(row-first);
            const bool chosen = row == selected_;
            box(canvas,40,y,260,row_h-4,chosen ? blue : paper);
            auto title = docs_[row].name;
            if (static_cast<int>(title.size()) > title_columns_) title = title.substr(0,title_columns_-2)+"..";
            text_at(canvas,48,y+5,title,1.5,chosen ? white : ink);
        }
        box(canvas,318,top_y-8,666,lines_*line_h+16,paper);
        if (docs_.empty()) text_at(canvas,334,top_y+4,status_,1.5,ink);
        else {
            const auto& lines = docs_[selected_].lines;
            for (int k = 0; k < lines_ && top_+k < static_cast<int>(lines.size()); ++k)
                text_at(canvas,334,top_y+4+line_h*k,lines[top_+k],1.5,ink);
            text_at(canvas,334,top_y+lines_*line_h+14,std::to_string(top_+1)+"-"+
                std::to_string(std::min<int>(top_+lines_,lines.size()))+" of "+std::to_string(lines.size()),1.5,ink);
        }
        text_at(canvas,40,686,"Left / Right  Document    Up / Down / Wheel  Scroll    R  Reread    Esc  Close",1.5,ink);
        sheet_.upload();
    }
};

// The estate energy controller's page, on its server's front panel: what the strategy decided, what the backbone's
// meter reads, and the plant, as the controller last reported them on the house canvas's energy_state port.
// The weather vane's page: the property's heading, latitude and longitude, and the heavens' sun and moon for them.
class VanePage {
public:
    explicit VanePage(Scene& scene) : scene_(scene) { paint(); }
    void present(int width,int height) {
        if (SDL_GetTicks()-last_paint_>=250) paint();
        sheet_.present(width,height);
    }
    void key(SDL_Scancode key,bool shift) {
        if (key==SDL_SCANCODE_TAB || key==SDL_SCANCODE_DOWN) field_=(field_+1)%3;
        else if (key==SDL_SCANCODE_UP) field_=(field_+2)%3;
        else if (key==SDL_SCANCODE_LEFT || key==SDL_SCANCODE_RIGHT) {
            const double sign=key==SDL_SCANCODE_RIGHT?1.:-1.;
            const double step=field_==0 ? (shift?15.:1.) : (shift?1.:.1);
            auto next=scene_.vane;
            next[std::size_t(field_)]+=sign*step;
            if (!scene_.set_vane(next)) failed_=true;
        }
        paint();
    }
private:
    Scene& scene_;
    PageSurface sheet_;
    Uint64 last_paint_{};
    int field_{};
    bool failed_{};

    static std::string fmt(double value,int decimals=1) {
        std::ostringstream out;
        out << std::fixed << std::setprecision(decimals) << value;
        return out.str();
    }
    static std::string bearing(double degrees) {
        constexpr std::array<std::string_view,16> points{"N","NNE","NE","ENE","E","ESE","SE","SSE","S","SSW","SW",
                                                         "WSW","W","WNW","NW","NNW"};
        const auto at=std::size_t(std::lround(std::fmod(std::fmod(degrees,360.)+360.,360.)/22.5))%16;
        return fmt(degrees,1)+" ("+std::string(points[at])+")";
    }
    static std::string utc(double days) {
        const auto seconds=std::time_t(std::llround(days*86400.+946728000.));
        std::tm parts{};
        gmtime_s(&parts,&seconds);
        char text[32]{};
        std::strftime(text,sizeof(text),"%Y-%m-%d %H:%M UT",&parts);
        return text;
    }
    void paint() {
        last_paint_=SDL_GetTicks();
        constexpr SDL_Color paper{226,232,228,255}, ink{20,38,42,255}, accent{26,83,81,255}, muted{92,108,110,255},
                            warn{140,47,31,255};
        auto* canvas=sheet_.canvas();
        color(canvas,paper);
        SDL_RenderClear(canvas);
        text_at(canvas,42,30,"WEATHER VANE",3,ink);
        text_at(canvas,42,84,"The property's place on Earth. The heavens take their sun and moon from it.",1.5,muted);
        const std::array<std::string,3> rows{"Property heading  "+bearing(scene_.vane[0])+"  (its front)",
                                             "Latitude          "+fmt(scene_.vane[1],2)+(scene_.vane[1]>=0.?" N":" S"),
                                             "Longitude         "+fmt(scene_.vane[2],2)+(scene_.vane[2]>=0.?" E":" W")};
        for (int k=0;k<3;++k) {
            const int y=140+40*k;
            if (k==field_) text_at(canvas,24,y,">",2,accent);
            text_at(canvas,42,y,rows[std::size_t(k)],2,k==field_?accent:ink);
        }
        text_at(canvas,42,300,"THE HEAVENS NOW",2,muted);
        if (const auto* sky=scene_.map_machine?scene_.map_machine->sky():nullptr) {
            text_at(canvas,42,334,utc(sky->days),2,ink);
            text_at(canvas,42,370,"Sun   elevation "+fmt(sky->sun_elevation_deg)+"   bearing "+bearing(sky->sun_azimuth_deg)+
                    "   declination "+fmt(sky->sun_declination_deg),2,ink);
            text_at(canvas,42,406,"Moon  elevation "+fmt(sky->moon_elevation_deg)+"   bearing "+
                    bearing(sky->moon_azimuth_deg)+"   lit "+fmt(sky->moon_illuminated*100.,0)+"%",2,ink);
            text_at(canvas,42,442,"Outdoor light "+fmt(sky->light_intensity,2)+"   solar array "+
                    fmt(sky->sunlight_fraction*100.,0)+"% of rated   cloud "+fmt(sky->cloud_cover*100.,0)+"%",2,ink);
        } else text_at(canvas,42,334,"No sky from the heavens yet",2,muted);
        if (failed_) text_at(canvas,42,600,"Could not save the vane's settings",2,warn);
        text_at(canvas,42,650,"Tab / Up / Down  choose     Left / Right  nudge (Shift: 15 deg heading, 1 deg place)",1.5,ink);
        text_at(canvas,42,686,"Esc  Close",1.5,ink);
        sheet_.upload();
    }
};

class EnergyPage {
public:
    explicit EnergyPage(const MapMachine& map) : map_(map) { paint(); }
    void present(int width,int height) {
        if (SDL_GetTicks()-last_paint_>=250) paint();
        sheet_.present(width,height);
    }
private:
    const MapMachine& map_;
    PageSurface sheet_;
    Uint64 last_paint_{};

    static std::string fmt(double value,int decimals=1) {
        std::ostringstream out;
        out << std::fixed << std::setprecision(decimals) << value;
        return out.str();
    }

    void paint() {
        last_paint_=SDL_GetTicks();
        constexpr SDL_Color paper{226,232,228,255}, ink{20,38,42,255}, accent{26,83,81,255}, warn{140,47,31,255},
                            muted{92,108,110,255};
        auto* canvas=sheet_.canvas();
        color(canvas,paper);
        SDL_RenderClear(canvas);
        text_at(canvas,42,30,"ESTATE ENERGY CONTROLLER",3,ink);
        const auto* r=map_.energy_reading();
        if (!r) {
            text_at(canvas,42,100,"No reading from the controller yet",2,muted);
            text_at(canvas,42,686,"Esc  Close",1.5,ink);
            sheet_.upload();
            return;
        }
        constexpr std::array<std::string_view,3> modes{"GRID: the city carries the estate",
            "PARALLEL: the plant at its economic load, the city the rest",
            "ISLAND: the plant carries the estate load"};
        const auto mode=std::clamp(int(std::lround(r->mode)),0,2);
        text_at(canvas,42,84,std::string(modes[std::size_t(mode)]),2,accent);
        text_at(canvas,42,130,"STRATEGY",2,muted);
        text_at(canvas,42,164,"Grid judged at      "+fmt(r->grid_rate*100.,2)+" c/kWh",2,ink);
        text_at(canvas,42,194,"Plant judged at     "+fmt(r->plant_rate*100.,2)+" c/kWh  ("+fmt(r->l_per_kwh,3)+
                " L/kWh)",2,ink);
        text_at(canvas,42,224,"Plant dispatch      "+fmt(r->plant_w/1e3)+" kW",2,ink);
        text_at(canvas,42,254,"Grid import planned "+fmt(r->grid_w/1e3)+" kW",2,ink);
        text_at(canvas,42,306,"BACKBONE METER",2,muted);
        text_at(canvas,42,340,"Estate load         "+fmt(r->load_w/1e3)+" kW   "+fmt(r->load_var/1e3)+" kvar",2,ink);
        text_at(canvas,42,370,"City delivers       "+fmt(r->service_w/1e3)+" kW   "+fmt(r->service_var/1e3)+" kvar",2,
                r->service_w<0. ? accent : ink);
        text_at(canvas,42,422,"PLANT",2,muted);
        const auto state=r->plant_synchronized!=0. ? std::string("synchronized") :
                         r->plant_running!=0. ? std::string("running, not synchronized") : std::string("stopped");
        text_at(canvas,42,456,"C18  "+state+"   "+fmt(r->plant_rpm,0)+" rpm   "+fmt(r->plant_frequency_hz,2)+" Hz",2,ink);
        text_at(canvas,42,486,"Head  "+fmt(r->plant_output_w/1e3)+" kW   "+fmt(r->plant_output_var/1e3)+" kvar   pad-mount "+
                fmt(r->plant_port_v)+" V",2,ink);
        text_at(canvas,42,538,"FUEL",2,muted);
        text_at(canvas,42,572,"Day tank            "+fmt(r->fuel_l,0)+" L",2,r->resupply_needed!=0. ? warn : ink);
        if (r->resupply_needed!=0.) text_at(canvas,560,572,"RESUPPLY CALLED",2,warn);
        text_at(canvas,42,602,"Cost of error: last "+fmt(r->last_error,2)+"   total "+fmt(r->error_total,2),2,ink);
        text_at(canvas,42,686,"Esc  Close",1.5,ink);
        sheet_.upload();
    }
};

class InventoryImages {
public:
    bool refresh(SDL_Renderer* canvas,const InventoryPart& part) {
        if (part.image_mesh.empty() || textures_.contains(part.image_mesh)) return false;
        auto path = part.image_mesh;
        path.replace_extension(".bmp");
        if (!std::filesystem::is_regular_file(path)) return false;
        const auto filename = path.u8string();
        std::unique_ptr<SDL_Surface,decltype(&SDL_DestroySurface)> surface(
            SDL_LoadBMP(reinterpret_cast<const char*>(filename.c_str())),SDL_DestroySurface);
        if (!surface) return false;
        Texture texture(SDL_CreateTextureFromSurface(canvas,surface.get()),SDL_DestroyTexture);
        if (!texture) return false;
        textures_.emplace(part.image_mesh,std::move(texture));
        return true;
    }

    bool draw(SDL_Renderer* canvas,const InventoryPart& part,const SDL_FRect& bounds) const {
        const auto icon = textures_.find(part.image_mesh);
        return icon != textures_.end() && SDL_RenderTexture(canvas,icon->second.get(),nullptr,&bounds);
    }

private:
    using Texture = std::unique_ptr<SDL_Texture,decltype(&SDL_DestroyTexture)>;
    std::map<std::filesystem::path,Texture> textures_;
};

class RackPage {
public:
    explicit RackPage(Scene& scene,const RackBinder* binder = nullptr,bool carried = false)
        : scene_(scene), binder_(binder), carried_(carried) {
        if (!binder_ && !carried_) pickup_bin_ = scene_.aimed_inventory_part();
        if (const auto* map = scene.map_machine.get(); binder_ && map && map->blueprint())
            for (const auto& card : map->blueprint()->reference_cards())
                if (card.identity == binder_->rack || card.identity.starts_with(binder_->rack+"/")) cards_.push_back(&card);
        refresh();
        if (!tables_.empty()) requested_ = tables_.front().second;
        paint();
    }
    RackPage(Scene& scene,const InventoryPart& cover) : scene_(scene), cover_(&cover) {
        refresh();
        if (!tables_.empty()) requested_ = tables_.front().second;
        paint();
    }
    void turn(int step) {
        if (front_view_) { show_front(); return; }
        if (cover_) { select(selected_+step*4); return; }
        if (!binder_) { select(selected_+step*outputs_per_page_); return; }
        const auto page = std::clamp(page_+step,0,inspection_pages()+static_cast<int>(cards_.size()));
        if (page == page_) return;
        page_ = page;
        refresh();
        paint();
    }
    void select(int row) {
        if (!schedule()) {
            if (outputs_.empty()) return;
            selected_ = std::clamp(row,0,static_cast<int>(outputs_.size())-1);
            paint();
            return;
        }
        if (page_ || tables_.empty()) return;
        selected_ = std::clamp(row,0,static_cast<int>(tables_.size())-1);
        requested_ = tables_[selected_].second;
        result_.clear();
        paint();
    }
    bool select_table(std::string_view table) {
        refresh();
        const auto entry = std::find_if(tables_.begin(),tables_.end(),[&](const auto& row) {
            return row.first == table && row.second >= -1;
        });
        if (entry == tables_.end()) return false;
        select(int(entry-tables_.begin()));
        return true;
    }
    bool lists_machine(std::string_view label) const {
        return std::find(table_labels_.begin(),table_labels_.end(),label) != table_labels_.end();
    }
    std::size_t reference_count() const { return cards_.size(); }
    void scroll(int steps) {
        if (front_view_) {
            front_scroll_ = std::clamp(front_scroll_ + 85.f*steps,0.f,max_front_scroll());
            paint();
            return;
        }
        if (schedule() && !page_) select(selected_+steps);
        else turn(steps);
    }
    void key(SDL_Scancode key) {
        if (key == SDL_SCANCODE_F && binder_ && !binder_->front_image.empty()) {
            show_front();
            return;
        }
        if (front_view_ && (key == SDL_SCANCODE_UP || key == SDL_SCANCODE_DOWN)) {
            scroll(key == SDL_SCANCODE_UP ? -1 : 1);
            return;
        }
        if (front_view_) return;
        switch (key) {
        case SDL_SCANCODE_LEFT: turn(-1); break;
        case SDL_SCANCODE_RIGHT: turn(1); break;
        case SDL_SCANCODE_UP: select(selected_-1); break;
        case SDL_SCANCODE_DOWN: select(selected_+1); break;
        case SDL_SCANCODE_SPACE:
            if (!page_ && !tables_.empty() && tables_[selected_].second >= -1)
                propose(requested_ == 3 ? -1 : requested_+1);
            break;
        case SDL_SCANCODE_RETURN:
        case SDL_SCANCODE_KP_ENTER: apply(); break;
        default: break;
        }
    }
    void click(float window_x, float window_y, int width, int height) {
        const auto scale = std::min(.94*width/width_,.94*height/height_);
        if (scale <= 0.) return;
        const auto x = (window_x-(width-width_*scale)/2)/scale;
        const auto y = (window_y-(height-height_*scale)/2)/scale;
        if (!schedule()) {
            if (x >= 54 && x < 970 && y >= 181 && y < 181+36*outputs_per_page_) {
                const auto row = output_start()+static_cast<int>((y-181)/36);
                if (row < static_cast<int>(outputs_.size())) select(row);
            } else if (x >= 54 && x < 234 && y >= 525 && y < 578) apply();
            return;
        }
        if (binder_ && y >= 88 && y < 133 && x >= 745 && x < 970 &&
            !binder_->front_image.empty()) {
            show_front();
            return;
        }
        if (front_view_) return;
        if (binder_ && y >= 88 && y < 133 && x >= 545 && x < 729 && !tables_.empty()) {
            page_ = 0;
            refresh();
            select(0);
            return;
        }
        if (x >= 54 && x < 269 && y >= 639 && y < 699) {
            turn(x < 159 ? -1 : 1);
            return;
        }
        if (page_ || tables_.empty()) return;
        if (x >= 54 && x < 970 && y >= 208 && y < 208+42*std::min<std::size_t>(tables_.size(),4)) {
            select(std::max(0,selected_-3)+static_cast<int>((y-208)/42));
        } else if (x >= 54 && x < 954 && y >= 430 && y < 484) {
            propose(static_cast<int>((x-54)/180)-1);
        } else if (x >= 54 && x < 234 && y >= 536 && y < 592) apply();
    }
    void present(int width, int height, PhongWorkerGraphics* worker = nullptr) {
        const auto now = SDL_GetTicksNS();
        if (cover_ && now >= next_refresh_) {
            next_refresh_ = now+250'000'000;
            const auto old = tables_;
            const auto chosen = selected_ < static_cast<int>(old.size()) ? old[selected_] : std::pair<std::string,int>{};
            refresh();
            if (tables_ != old) {
                const auto row = std::find_if(tables_.begin(),tables_.end(),[&](const auto& item) { return item.first == chosen.first; });
                select(row == tables_.end() ? 0 : static_cast<int>(row-tables_.begin()));
                if (tables_.empty()) paint();
            }
        }
        if (!schedule() && scene_.map_machine && output_revision_ != scene_.map_machine->output_revision()) {
            refresh();
            selected_ = std::clamp(selected_,0,std::max(0,static_cast<int>(outputs_.size())-1));
            paint();
        }
        if (!schedule() && now >= next_image_refresh_) {
            next_image_refresh_ = now+150'000'000;
            bool changed = false;
            for (int i=output_start(); i<std::min(output_start()+outputs_per_page_,static_cast<int>(outputs_.size())); ++i) {
                if (worker) worker->request_image(outputs_[i]);
                changed |= images_.refresh(sheet_.canvas(),scene_.inventory_parts[outputs_[i]]);
            }
            if (changed) paint();
        }
        sheet_.present(width,height);
    }
private:
    bool schedule() const { return binder_ || cover_; }
    static constexpr float front_left_ = 54.f, front_top_ = 151.f, front_width_ = 916.f, front_height_ = 474.f;
    float max_front_scroll() const {
        return front_ ? std::max(0.f,front_->h * (front_width_/front_->w) - front_height_) : 0.f;
    }
    void show_front() {
        front_view_ = !front_view_;
        if (front_view_ && !front_) {
            const auto path = (scene_.folder/"blueprint-library"/
                std::filesystem::u8path(binder_->front_image).filename()).u8string();
            front_.reset(SDL_LoadBMP(reinterpret_cast<const char*>(path.c_str())));
            if (front_) {
                front_texture_.reset(SDL_CreateTextureFromSurface(sheet_.canvas(),front_.get()));
                if (front_texture_) SDL_SetTextureScaleMode(front_texture_.get(),SDL_SCALEMODE_LINEAR);
            }
        }
        paint();
    }
    static constexpr std::array<std::string_view,5> modes_{"Inherit","Sequential","Pooled","Slip","Free"};
    static constexpr std::size_t findings_per_page_ = 7;
    static constexpr int outputs_per_page_ = 9;
    uint64_t output_revision_{}, next_image_refresh_{};
    int output_start() const { return (selected_/outputs_per_page_)*outputs_per_page_; }
    int inspection_pages() const {
        return std::max(1,static_cast<int>((binder_->findings.size()+findings_per_page_-1)/findings_per_page_));
    }
    void refresh() {
        if (cover_) {
            const auto* map = scene_.inventory_machine();
            tables_ = map ? map->machine_table_modes((cover_->booklet?cover_->booklet->machine:cover_->open_schedule)) : decltype(tables_){};
            table_labels_.clear();
            for (const auto& [table,mode] : tables_) table_labels_.push_back(table);
            return;
        }
        if (const auto* map = scene_.map_machine.get()) {
            if (binder_) {
                const auto active = map->rack_table_modes(binder_->rack);
                auto roster = binder_->machines;
                if (roster.empty()) for (const auto* card : cards_) {
                    if (!card->identity.starts_with(binder_->rack+"/")) continue;
                    auto local = card->identity.substr(binder_->rack.size()+1);
                    local = local.substr(0,local.find('/'));
                    if (std::none_of(roster.begin(),roster.end(),[&](const auto& m) { return m.identity == local; }))
                        roster.push_back({local,local});
                }
                std::vector<bool> listed(active.size());
                tables_.clear();
                table_labels_.clear();
                rack_mixed_ = !active.empty() && std::ranges::any_of(active,[&](const auto& row) {
                    return row.second != active.front().second;
                });
                tables_.emplace_back("",active.empty() ? -2 : rack_mixed_ ? -1 : active.front().second);
                table_labels_.emplace_back("Whole rack");
                for (const auto& machine : roster) {
                    bool has_table = false;
                    for (std::size_t i=0; i<active.size(); ++i) {
                        const auto& [key,mode] = active[i];
                        if (key != machine.identity && !key.starts_with(machine.identity+"/") &&
                            !key.starts_with(machine.identity+" > ")) continue;
                        tables_.emplace_back(key,mode);
                        table_labels_.push_back(has_table ? "  "+key : machine.label);
                        listed[i] = true;
                        has_table = true;
                    }
                    if (!has_table) {
                        tables_.emplace_back(machine.identity,-2);
                        table_labels_.push_back(machine.label);
                    }
                }
                for (std::size_t i=0; i<active.size(); ++i) if (!listed[i]) {
                    tables_.push_back(active[i]);
                    table_labels_.push_back(active[i].first);
                }
            }
            else {
                output_revision_ = map->output_revision();
                outputs_.clear();
                for (std::size_t i = 0; i < scene_.inventory_parts.size(); ++i)
                    if (carried_ ? map->inventory_carried_here(i) :
                        scene_.inventory_parts[i].output_item && scene_.inventory_parts[i].pickup_bin == pickup_bin_ &&
                        map->fabrication_output_ready(i))
                        outputs_.push_back(i);
            }
        }
    }
    void propose(int mode) {
        if (tables_[selected_].second < -1) return;
        requested_ = mode;
        result_.clear();
        paint();
    }
    void apply() {
        if (!schedule()) {
            if (outputs_.empty()) return;
            const auto index = outputs_[selected_];
            const auto& label = scene_.inventory_parts[index].label;
            if (carried_) result_ = scene_.map_machine->equip_inventory_item(index) ?
                "Equipped " + label : "Could not equip " + label;
            else result_ = scene_.take_fabricator_output(index) ? "Picked up " + label : "Pickup was declined";
            refresh();
            selected_ = std::clamp(selected_,0,std::max(0,static_cast<int>(outputs_.size())-1));
            paint();
            return;
        }
        if (page_ || tables_.empty() || tables_[selected_].second < -1) return;
        const auto table = tables_[selected_].first;
        auto* map = cover_ ? scene_.inventory_machine() : scene_.map_machine.get();
        const bool rack_policy = binder_ && selected_ == 0;
        bool applied = false;
        if (map) {
            if (cover_) applied = map->set_machine_table_mode(
                cover_->booklet ? cover_->booklet->machine : cover_->open_schedule,table,requested_);
            else if (rack_policy) applied = map->set_rack_policy(binder_->rack,requested_);
            else applied = map->set_rack_table_mode(binder_->rack,table,requested_);
        }
        refresh();
        result_ = applied ? (rack_policy ? "Rack modes updated in Nodus" : table + " updated in Nodus") :
                            "Nodus declined the change";
        paint();
    }
    void paint() {
        auto* canvas = sheet_.canvas();
        constexpr SDL_Color paper{241,235,218,255}, ink{29,36,39,255}, rule{221,214,194,255},
                            blue{33,78,88,255}, white{250,248,238,255};
        color(canvas,paper);
        SDL_RenderClear(canvas);
        if (!schedule()) {
            const auto title = carried_ ? "Inventory" :
                pickup_bin_ ? scene_.inventory_parts[*pickup_bin_].label : "Pickup";
            text_at(canvas,54,50,title,4,ink);
            text_at(canvas,54,105,std::to_string(outputs_.size())+(carried_ ? " carried" : " ready for pickup"),2,ink);
            for (int i=output_start(); i<std::min(output_start()+outputs_per_page_,static_cast<int>(outputs_.size())); ++i) {
                const auto& part = scene_.inventory_parts[outputs_[i]];
                const auto y = 181.f+36.f*(i-output_start());
                const bool current = i == selected_;
                if (current) box(canvas,54,y,916,32,blue);
                const bool image = images_.draw(canvas,part,{61,y+2,42,28});
                text_at(canvas,image ? 115 : 65,y+8,part.label,2,current ? white : ink);
            }
            if (!outputs_.empty()) {
                box(canvas,54,525,180,53,blue);
                text_at(canvas,100,541,carried_ ? "Equip" : "Pick up",2,white);
            }
            if (!result_.empty()) text_at(canvas,255,541,result_,2,ink);
            text_at(canvas,54,665,carried_ ? "Up / Down  Select     Enter  Equip     Esc  Close" :
                    "Up / Down  Select     Enter  Pick up     Esc  Close",2,ink);
            sheet_.upload();
            return;
        }
        const bool inspection = page_ > 0 && page_ <= inspection_pages();
        text_at(canvas,54,50,front_view_ ? "RACK FACE" : cover_ ? "MACHINE TABLES" :
                !page_ ? "RACK SCHEDULE" : inspection ? "RACK INSPECTION" : "BOARD REFERENCE",4,ink);
        const auto title = cover_ ? (cover_->bench_parent?scene_.inventory_parts.at(*cover_->bench_parent).label:cover_->label) :
                           binder_->title.empty() ? binder_->rack : binder_->title;
        text_at(canvas,54,104,title.substr(0,38),2,ink);
        if (binder_ && !binder_->front_image.empty()) {
            box(canvas,745,88,225,45,blue);
            text_at(canvas,761,103,front_view_ ? "Back to book" : "View rack face",2,white);
        }
        if (front_view_) {
            if (front_texture_) {
                const float scale = front_width_/front_->w;
                const float source_height = std::min(float(front_->h),front_height_/scale);
                const SDL_FRect source{0,front_scroll_/scale,float(front_->w),source_height};
                const SDL_FRect target{front_left_,front_top_,front_width_,source_height*scale};
                SDL_RenderTexture(canvas,front_texture_.get(),&source,&target);
                if (const float overflow = max_front_scroll(); overflow > 0.) {
                    const float track = front_height_*front_height_/(front_height_+overflow);
                    box(canvas,976,front_top_,7,front_height_,rule);
                    box(canvas,976,front_top_+(front_height_-track)*front_scroll_/overflow,7,track,blue);
                }
                text_at(canvas,54,665,"Wheel / Up / Down  Scroll     F  Back to book     Esc  Close",2,ink);
            } else text_at(canvas,54,209,"Rack face image unavailable",2,ink);
            sheet_.upload();
            return;
        }
        if (binder_) {
            box(canvas,545,88,184,45,rule);
            text_at(canvas,559,103,"Rack policy",2,ink);
        }
        if (!page_) {
            text_at(canvas,54,172,cover_ ? "TABLE" : "MACHINE",2,ink);
            text_at(canvas,536,172,"NODUS MODE",2,ink);
            if (tables_.empty()) text_at(canvas,54,220,cover_ ? "No live tables in this machine" :
                                        "No running tables in this rack",2,ink);
            const auto start = std::max(0,selected_-3);
            for (int row = start; row < std::min(start+4,static_cast<int>(tables_.size())); ++row) {
                const auto mode = tables_[row].second;
                const SDL_Color muted{93,101,101,255};
                const auto tint = mode < -1 ? muted : row == selected_ ? white : ink;
                const auto y = 208.f+42.f*(row-start);
                if (row == selected_) box(canvas,54,y,916,37,mode < -1 ? rule : blue);
                text_at(canvas,67,y+10,table_labels_[row].substr(0,37),2,tint);
                text_at(canvas,536,y+10,mode < -1 ? "No live table" :
                    binder_ && row == 0 && rack_mixed_ ? "Mixed table modes" :
                    mode == -1 ? "Inherited from canvas" : modes_.at(mode+1),2,tint);
            }
            if (!tables_.empty() && tables_[selected_].second >= -1) {
                text_at(canvas,54,392,binder_ && selected_ == 0 ?
                        "APPLY ONE MODE TO EVERY LIVE TABLE" :
                        "EXECUTION MODE FOR " + table_labels_[selected_],2,ink);
                for (int i = 0; i < static_cast<int>(modes_.size()); ++i) {
                    const float x = 54.f+180.f*i;
                    const bool selected = requested_ == i-1;
                    box(canvas,x,430,169,54,selected ? blue : rule);
                    text_at(canvas,x+10,449,modes_[i],2,selected ? white : ink);
                }
                box(canvas,54,536,180,54,blue);
                text_at(canvas,104,554,"Apply",2,white);
                text_at(canvas,260,554,result_.empty() ?
                        "Up / Down  Table   Space  Mode   Enter  Apply" : result_,2,ink);
            }
        } else if (inspection) {
            const auto start = static_cast<std::size_t>(page_-1)*findings_per_page_;
            if (binder_->findings.empty()) text_at(canvas,54,206,"No missing panel parts or PCB bindings found",2,ink);
            float y = 167;
            for (std::size_t i = start; i < std::min(start+findings_per_page_,binder_->findings.size()); ++i) {
                const auto& finding = binder_->findings[i];
                box(canvas,54,y+48,916,1,rule);
                text_at(canvas,54,y,(finding.owner+"  /  "+finding.part).substr(0,56),2,ink);
                text_at(canvas,54,y+24,finding.issue,2,blue);
                y += 64;
            }
        } else {
            const auto& card = *cards_.at(static_cast<std::size_t>(page_-1-inspection_pages()));
            text_at(canvas,54,153,card.title,3,ink);
            const auto path = (scene_.folder/"blueprint-library"/std::filesystem::u8path(card.drawing).filename()).u8string();
            const std::unique_ptr<SDL_Surface,decltype(&SDL_DestroySurface)>
                drawing(card.drawing.empty() ? nullptr : SDL_LoadBMP(reinterpret_cast<const char*>(path.c_str())),SDL_DestroySurface);
            const std::unique_ptr<SDL_Texture,decltype(&SDL_DestroyTexture)>
                image(drawing ? SDL_CreateTextureFromSurface(canvas,drawing.get()) : nullptr,SDL_DestroyTexture);
            if (image) {
                const float s = std::min(916.f/drawing->w,430.f/drawing->h);
                const SDL_FRect bounds{54,208,drawing->w*s,drawing->h*s};
                SDL_RenderTexture(canvas,image.get(),nullptr,&bounds);
                SDL_FlushRenderer(canvas);
            } else {
                float y = 215;
                for (const auto& detail : card.details) {
                    if (y > 610) break;
                    text_at(canvas,54,y,detail.substr(0,74),2,ink);
                    y += 34;
                }
            }
        }
        text_at(canvas,54,665,"< Prev",2,ink);
        text_at(canvas,159,665,"Next >",2,ink);
        text_at(canvas,307,665,cover_ ? "Up / Down  Table     Esc  Close" : "Left / Right  Page     Esc  Close",2,ink);
        if (cover_) text_at(canvas,850,665,std::to_string(tables_.size())+" tables",2,ink);
        else text_at(canvas,850,665,std::to_string(page_+1)+"/"+std::to_string(cards_.size()+inspection_pages()+1),2,ink);
        sheet_.upload();
    }
    static constexpr int width_ = PageSurface::width, height_ = PageSurface::height;
    PageSurface sheet_;
    InventoryImages images_;
    std::unique_ptr<SDL_Surface,decltype(&SDL_DestroySurface)> front_{nullptr,SDL_DestroySurface};
    std::unique_ptr<SDL_Texture,decltype(&SDL_DestroyTexture)> front_texture_{nullptr,SDL_DestroyTexture};
    bool front_view_{}, rack_mixed_{};
    float front_scroll_{};
    Scene& scene_;
    const RackBinder* binder_{};
    const InventoryPart* cover_{};
    Uint64 next_refresh_{};
    bool carried_{};
    std::optional<std::size_t> pickup_bin_;
    std::vector<std::size_t> outputs_;
    std::vector<const BlueprintMachine::Card*> cards_;
    std::vector<std::pair<std::string,int>> tables_;
    std::vector<std::string> table_labels_;
    int page_{}, selected_{}, requested_{-1};
    std::string result_;
};

class NotebookPage {
public:
    explicit NotebookPage(MapMachine& map) : map_(map), source_(map.notebook_source()) {
        std::erase(source_,'\r');
    }

    void insert(std::string text) {
        if (show_mapping_) return;
        std::erase(text,'\r');
        const auto size = selected_ ? text.size() : source_.size()+text.size();
        if (size > 128*1024) {
            feedback_ = "Notebook exceeds job memory";
            repaint_ = true;
            return;
        }
        if (selected_) { source_.clear(); cursor_ = 0; selected_ = false; }
        source_.insert(cursor_,text);
        cursor_ += text.size();
        modified_ = repaint_ = true;
    }

    bool save() {
        if (!modified_) return true;
        try {
            map_.save_notebook(source_);
            modified_ = false;
            feedback_ = "Saved on the Fabricator drive";
        } catch (const std::exception& error) {
            feedback_ = error.what();
        }
        repaint_ = true;
        return !modified_;
    }

    void key(const SDL_KeyboardEvent& event) {
        repaint_ = true;
        if (event.mod & (SDL_KMOD_CTRL|SDL_KMOD_GUI)) {
            switch (event.scancode) {
            case SDL_SCANCODE_A: selected_ = true; return;
            case SDL_SCANCODE_S: save(); return;
            case SDL_SCANCODE_PAGEUP:
            case SDL_SCANCODE_PAGEDOWN:
                if (!event.repeat && map_.notebook_count() > 1 && save()) {
                    const int direction = event.scancode == SDL_SCANCODE_PAGEUP ? -1 : 1;
                    map_.cycle_notebook(direction);
                    try {
                        source_ = map_.notebook_source();
                        std::erase(source_,'\r');
                        cursor_ = top_ = left_ = 0;
                        selected_ = false;
                        show_mapping_ = false;
                        feedback_.clear();
                    } catch (const std::exception& error) {
                        map_.cycle_notebook(-direction);
                        feedback_ = error.what();
                    }
                }
                return;
            case SDL_SCANCODE_RETURN:
            case SDL_SCANCODE_KP_ENTER:
                if (!event.repeat && save()) {
                    map_.program_notebook(feedback_);
                    if (map_.math_notebook()) show_mapping_ = true;
                }
                return;
            case SDL_SCANCODE_C:
                if (selected_) SDL_SetClipboardText(source_.c_str());
                return;
            case SDL_SCANCODE_V: {
                std::unique_ptr<char,decltype(&SDL_free)> paste(SDL_GetClipboardText(),SDL_free);
                if (paste) insert(paste.get());
                return;
            }
            default: return;
            }
        }
        if (show_mapping_) return;
        if (selected_ && (event.scancode == SDL_SCANCODE_BACKSPACE || event.scancode == SDL_SCANCODE_DELETE)) {
            insert({});
            return;
        }
        const auto start = line_start(cursor_);
        const auto end = line_end(cursor_);
        const auto column = cursor_-start;
        switch (event.scancode) {
        case SDL_SCANCODE_BACKSPACE:
            if (cursor_) {
                const auto previous = previous_char(cursor_);
                source_.erase(previous,cursor_-previous);
                cursor_ = previous;
                modified_ = true;
            }
            break;
        case SDL_SCANCODE_DELETE:
            if (cursor_ < source_.size()) { source_.erase(cursor_,next_char(cursor_)-cursor_); modified_ = true; }
            break;
        case SDL_SCANCODE_LEFT: cursor_ = previous_char(cursor_); break;
        case SDL_SCANCODE_RIGHT: cursor_ = next_char(cursor_); break;
        case SDL_SCANCODE_HOME: cursor_ = start; break;
        case SDL_SCANCODE_END: cursor_ = end; break;
        case SDL_SCANCODE_UP:
            if (start) cursor_ = character_start(std::min(start-1,line_start(start-1)+column));
            break;
        case SDL_SCANCODE_DOWN:
            if (end < source_.size()) cursor_ = character_start(std::min(end+1+column,line_end(end+1)));
            break;
        case SDL_SCANCODE_RETURN:
        case SDL_SCANCODE_KP_ENTER: {
            auto indent = start;
            while (indent < cursor_ && source_[indent] == ' ') ++indent;
            insert("\n"+source_.substr(start,indent-start));
            return;
        }
        case SDL_SCANCODE_TAB: insert("    "); return;
        default: return;
        }
        selected_ = false;
    }

    void present(int width, int height) {
        auto status = map_.notebook_status();
        if (status != status_) { status_ = std::move(status); repaint_ = true; }
        if (repaint_) paint();
        sheet_.present(width,height);
    }

    void click(float mouse_x,float mouse_y,int width,int height) {
        const auto [x,y] = PageSurface::coordinates(mouse_x,mouse_y,width,height);
        if (x >= 771 && x < 974 && y >= 82 && y < 111 && save()) {
            if (map_.math_notebook()) map_.cycle_notebook(1);
            else if (!map_.select_math_notebook()) return;
            source_ = map_.notebook_source();
            std::erase(source_,'\r');
            cursor_ = top_ = left_ = 0;
            selected_ = show_mapping_ = false;
            feedback_.clear();
            repaint_ = true;
            return;
        }
        if (!map_.math_notebook()) return;
        if (y < 625 || y >= 658) return;
        repaint_ = true;
        if (x >= 54 && x < 210) show_mapping_ = false;
        else if (x >= 220 && x < 380 && save()) {
            map_.program_notebook(feedback_);
            show_mapping_ = true;
        } else if (x >= 390 && x < 550) show_mapping_ = true;
        else if (x >= 560 && x < 788 && save()) {
            try {
                feedback_ = "Sending the notebook to the Fabricator Server...";
                map_.fabricate_math_notebook(guard_([this](const std::string& reply) {
                    feedback_ = reply;
                    repaint_ = true;
                }));
            }
            catch (const std::exception& error) { feedback_ = error.what(); }
        }
    }

private:
    std::size_t line_start(std::size_t at) const {
        if (!at) return 0;
        const auto newline = source_.rfind('\n',at-1);
        return newline == std::string::npos ? 0 : newline+1;
    }
    std::size_t line_end(std::size_t at) const { return std::min(source_.find('\n',at),source_.size()); }
    bool continuation(std::size_t at) const { return at < source_.size() && (source_[at]&0xc0) == 0x80; }
    std::size_t character_start(std::size_t at) const {
        while (at && continuation(at)) --at;
        return at;
    }
    std::size_t previous_char(std::size_t at) const { return at ? character_start(at-1) : 0; }
    std::size_t next_char(std::size_t at) const {
        if (at < source_.size()) do { ++at; } while (continuation(at));
        return at;
    }
    void paint() {
        auto* canvas = sheet_.canvas();
        constexpr SDL_Color paper{241,235,218,255}, ink{29,36,39,255}, blue{33,78,88,255},
                            white{250,248,238,255};
        color(canvas,paper);
        SDL_RenderClear(canvas);
        text_at(canvas,54,44,"Workbench notebook",4,ink);
        const auto label = std::string(map_.notebook_label())+"  source.py"+(modified_ ? "  *" : "");
        text_at(canvas,54,88,label,2,ink);
        box(canvas,771,82,203,29,blue);
        text_at(canvas,785,90,map_.math_notebook() ? "Envelope notebook" : "Pure math chip",1.25f,white);
        text_at(canvas,54,116,status_,2,blue);
        if (!map_.notebook_board().empty()) text_at(canvas,54,139,map_.notebook_board(),1.f,ink);
        if (show_mapping_) {
            std::istringstream mapping(map_.math_notebook_mapping());
            std::string row;
            float y = 160.f;
            if (!mapping.peek() || mapping.eof()) text_at(canvas,54,y,"The LLVM mapping will appear after lowering succeeds.",1.5f,ink);
            while (std::getline(mapping,row)) {
                text_at(canvas,54,y,row,1.5f,ink);
                y += 23.f;
            }
        } else draw_source(canvas,blue,white,ink);
        if (map_.math_notebook()) {
            for (const auto& [x,w,label] : std::array<std::tuple<float,float,const char*>,4>{
                {{54,156,"Edit source"},{220,160,"Lower to LLVM"},{390,160,"LLVM mapping"},{560,228,"Fabricate card"}}}) {
                box(canvas,x,625,w,33,blue);
                text_at(canvas,x+10,635,label,1.25f,white);
            }
            if (!feedback_.empty()) text_at(canvas,54,604,feedback_.substr(0,110),1.f,ink);
        } else if (!feedback_.empty()) text_at(canvas,54,628,feedback_.substr(0,110),1.f,ink);
        text_at(canvas,54,665,"Ctrl+S Save    Ctrl+Enter Program    Ctrl+A Select all    Esc Save and close",1.25f,ink);
        if (map_.notebook_count() > 1) text_at(canvas,54,686,"Ctrl+Page Up / Down Change chip",1.25f,ink);
        sheet_.upload();
        repaint_ = false;
    }

    void draw_source(SDL_Renderer* canvas,SDL_Color blue,SDL_Color white,SDL_Color ink) {
        const auto cursor_start = line_start(cursor_);
        const auto row = static_cast<std::size_t>(std::count(source_.begin(),source_.begin()+cursor_start,'\n'));
        constexpr std::size_t visible_rows = 22, visible_columns = 104;
        if (row < top_) top_ = row;
        if (row >= top_+visible_rows) top_ = row-visible_rows+1;
        const auto col = cursor_-cursor_start;
        if (col < left_) left_ = col;
        if (col >= left_+visible_columns) left_ = col-visible_columns+1;
        std::size_t start = 0;
        for (std::size_t i = 0; i < top_; ++i) start = line_end(start)+1;
        for (std::size_t i = 0; i < visible_rows && start <= source_.size(); ++i) {
            const auto end = line_end(start);
            const auto y = 155.f+20.f*static_cast<float>(i);
            if (selected_) box(canvas,107,y-4,863,18,blue);
            text_at(canvas,57,y,std::to_string(top_+i+1),1.f,blue);
            const auto from = character_start(std::min(start+left_,end));
            const auto count = character_start(std::min(from+visible_columns,end))-from;
            text_at(canvas,111,y,std::string_view(source_).substr(from,count),1.f,selected_ ? white : ink);
            if (start == cursor_start && !selected_) box(canvas,110.f+8.f*(cursor_-from),y-3,1,14,blue);
            start = end+1;
        }
    }
    PageSurface sheet_;
    MapMachine& map_;
    std::string source_, feedback_, status_;
    std::size_t cursor_{}, top_{}, left_{};
    bool selected_{}, modified_{}, repaint_{true}, show_mapping_{};
    ReplyGuard guard_;
};

class FabricatorTerminalPage {
public:
    FabricatorTerminalPage(Scene& scene,bool keyboard) : scene_(scene), map_(*scene.map_machine), keyboard_(keyboard) {}

    void text(std::string_view text) {
        if (keyboard_ && input_.size()+text.size() <= 220) input_ += text;
        else if (printer_ && searching_ && query_.size()+text.size() <= 65) query_ += text;
        else if (board_entry_ && board_.size()+text.size() <= 65) board_ += text;
    }

    void key(const SDL_KeyboardEvent& event) {
        if (event.scancode == SDL_SCANCODE_TAB && !event.repeat) keyboard_ = !keyboard_;
        if (!keyboard_ && printer_ && searching_) {
            if (event.scancode == SDL_SCANCODE_BACKSPACE && !query_.empty()) query_.pop_back();
            if (event.scancode == SDL_SCANCODE_RETURN || event.scancode == SDL_SCANCODE_KP_ENTER) {
                searching_ = false;
                list(source_,0);
            }
        }
        if (!keyboard_ && board_entry_) {
            if (event.scancode == SDL_SCANCODE_BACKSPACE && !board_.empty()) board_.pop_back();
            if (event.scancode == SDL_SCANCODE_RETURN || event.scancode == SDL_SCANCODE_KP_ENTER) queue_board();
        }
        if (!keyboard_) return;
        if (event.scancode == SDL_SCANCODE_BACKSPACE && !input_.empty()) {
            auto end = input_.size()-1;
            while (end && (input_[end]&0xc0) == 0x80) --end;
            input_.erase(end);
        } else if ((event.scancode == SDL_SCANCODE_RETURN || event.scancode == SDL_SCANCODE_KP_ENTER) &&
                   !event.repeat && !input_.empty()) {
            const auto command = std::exchange(input_,{});
            if (command == "clear") messages_.clear();
            if (command.starts_with("fab ")) run("fabrication queue "+command.substr(4));
            else if (command.starts_with("fastener ")) log(scene_.set_construction_fastener(command.substr(9)));
            else if (command.starts_with("joint ")) log(scene_.set_wall_joint(command.substr(6)));
            else if (command.starts_with("print ")) print(command.substr(6));
            else if (command == "sheets") log(scene_.list_paper_sheets(1));
            else if (command.starts_with("sheets ") || command.starts_with("sheet ")) {
                std::istringstream argument(command.substr(command.find(' ')+1));
                std::size_t number{};
                if (!(argument >> number)) log("Use sheets PAGE or sheet NUMBER");
                else if (command.starts_with("sheets ")) log(scene_.list_paper_sheets(number));
                else scene_.print_paper_sheet(number,guard_([this](const std::string& reply) { log(reply); }));
            }
            else if (command == "clear") run("console clear");
            else {
                std::ostringstream request;
                request << "console " << std::quoted(command);
                run(request.str());
            }
        }
    }

    bool click(float mouse_x,float mouse_y,int width,int height) {
        const auto [x,y] = PageSurface::coordinates(mouse_x,mouse_y,width,height);
        if (x < 54 || x >= 946 || y < 109 || y >= 631) return false;
        if (y < 146) {
            keyboard_ = board_entry_ = false;
            printer_ = x >= 262 && x < 470;
            if (x < 262) { device_.clear(); run("console jobs"); }
            else if (printer_) { entries_.clear(); source_.clear(); }
            else if (x < 875) {
                device_ = x < 678 ? "etcher" : "assembler";
                run("fabrication state "+device_);
            }
        } else if (y >= 172 && y < 209 && !keyboard_) {
            if (!printer_) {
                if (x < 260) return map_.select_math_notebook();
                if (x < 468 && !device_.empty()) board_entry_ = true;
                return false;
            }
            if (x < 260) { source_.clear(); entries_.clear(); }
            else {
                query_.clear();
                list(x < 468 ? "machines" : x < 676 ? "disk" : "notebooks",0);
            }
        } else if (!keyboard_ && board_entry_ && y >= 277 && y < 314 && x >= 678) queue_board();
        else if (!keyboard_ && printer_) {
            if (source_.empty()) {
                if (y >= 276 && y < 313) {
                    if (x < 260) print("knob");
                    else if (x < 468) print("bracket");
                }
            } else if (y < 272) searching_ = true;
            else if (y >= 283 && y < 443 && x < 674) {
                const auto entry = std::size_t((y-283)/40);
                if (entry < entries_.size()) select(entry);
            } else if (y >= 453 && y < 490) {
                if (x < 260 && page_ > 0) list(source_,page_-1);
                else if (x < 468 && page_ < last_page_) list(source_,page_+1);
                else if (x >= 678 && !selected_.empty()) {
                    try { scene_.print_mesh(source_,selected_,guard_([this](const std::string& reply) { log(reply); })); }
                    catch (const std::exception& error) { log(error.what()); }
                }
            }
        }
        return false;
    }

    void present(int width,int height) {
        auto* canvas = sheet_.canvas();
        constexpr SDL_Color background{24,32,36,255}, panel{42,61,66,255}, ink{205,230,222,255};
        color(canvas,background);
        SDL_RenderClear(canvas);
        text_at(canvas,54,40,"Fabricator terminal",4,ink);
        const auto button = [&](float x,float y,const char* label) {
            box(canvas,x,y,197,37,panel);
            text_at(canvas,x+12,y+10,label,1.5f,ink);
        };
        button(54,109,"Jobs"); button(262,109,"3D printer"); button(470,109,"Etcher"); button(678,109,"Assembler");
        if (!keyboard_) {
            if (printer_) {
                button(54,172,"Presets"); button(262,172,"Machine meshes"); button(470,172,"Disk drive");
                button(678,172,"Design notebooks");
            }
            else {
                button(54,172,"Math notebook");
                if (!device_.empty()) button(262,172,"New board job");
            }
        }
        float log_y = 280.f;
        if (!keyboard_ && printer_) {
            if (source_.empty()) {
                button(54,276,"Print D-shaft knob"); button(262,276,"Print corner bracket");
            } else {
                box(canvas,54,232,616,39,panel);
                text_at(canvas,67,245,"Search: "+query_+(searching_ ? "_  Enter" : ""),1.25f,ink);
                for (std::size_t i = 0; i < entries_.size(); ++i) {
                    const float y = 283.f+40.f*i;
                    box(canvas,54,y,616,35,panel);
                    text_at(canvas,67,y+10,entries_[i].second,1.25f,ink);
                }
                has_preview(canvas,ink);
                if (page_ > 0) button(54,453,"Previous");
                if (page_ < last_page_) button(262,453,"Next");
                if (!selected_.empty()) button(678,453,"Print selected mesh");
            }
            text_at(canvas,54,508,map_.printer_wifi_associated() ? "Bench printer associated" : "Bench printer offline",1.25f,ink);
            log_y = 541.f;
        } else {
            text_at(canvas,54,243,map_.fabricator_status().substr(0,106),1.25f,ink);
            if (!keyboard_ && board_entry_) {
                box(canvas,54,277,610,37,panel);
                text_at(canvas,67,288,"Board name on disk: "+board_+"_",1.25f,ink);
                button(678,277,"Queue board");
                log_y = 329.f;
            }
        }
        const std::size_t rows = std::size_t((610.f-log_y)/19.f);
        const auto first = messages_.size() > rows ? messages_.size()-rows : 0;
        for (std::size_t n = first; n < messages_.size(); ++n)
            text_at(canvas,54,log_y+19.f*float(n-first),messages_[n].substr(0,110),1.f,ink);
        if (keyboard_) text_at(canvas,54,625,"> "+input_+(input_.size()<108 ? "_" : ""),1.f,ink);
        text_at(canvas,54,681,keyboard_ ? "Enter Run    Tab Job controls    Esc Close" : "Click a job control    Tab Keyboard    Esc Close",1.25f,ink);
        sheet_.upload();
        sheet_.present(width,height);
    }
private:
    void queue_board() {
        if (board_.empty()) return;
        std::ostringstream order;
        order << "fabrication queue " << std::quoted(board_);
        run(order.str());
        board_entry_ = false;
    }
    void list(std::string source,int page) {
        source_ = std::move(source);
        entries_.clear();
        selected_.clear();
        preview_.clear();
        // A newer listing supersedes replies to older ones.
        const auto listing = ++listing_;
        const auto request_listing = [this,page,listing] {
            std::ostringstream order;
            order << "printer list " << source_ << ' ' << page << ' ' << std::quoted(query_);
            map_.stock_command(order.str(),guard_([this,listing](const std::string& text) {
                if (listing != listing_) return;
                try {
                    entries_.clear();
                    std::istringstream reply(text);
                    std::string line;
                    if (!(reply >> page_ >> last_page_)) throw std::runtime_error(text);
                    std::getline(reply,line);
                    while (std::getline(reply,line)) {
                        std::istringstream entry(line);
                        std::string key,label;
                        if (entry >> std::quoted(key) && std::getline(entry >> std::ws,label)) entries_.emplace_back(key,label);
                    }
                    if (entries_.empty()) log("No matching meshes on this source");
                } catch (const std::exception& error) { log(error.what()); }
            }));
        };
        try {
            if (!attached_) {
                const auto path = scene_.folder.generic_string();
                std::ostringstream attach;
                attach << "printer attach " << std::quoted(path);
                map_.stock_command(attach.str(),guard_([this,listing,request_listing](const std::string& response) {
                    if (listing != listing_) return;
                    try {
                        if (!response.starts_with("OK ")) throw std::runtime_error(response);
                        attached_ = true;
                        request_listing();
                    } catch (const std::exception& error) { log(error.what()); }
                }));
            } else request_listing();
        } catch (const std::exception& error) { log(error.what()); }
    }
    void select(std::size_t entry) {
        selected_ = entries_.at(entry).first;
        preview_.clear();
        std::ostringstream request;
        request << "printer preview " << source_ << ' ' << std::quoted(selected_);
        try {
            map_.stock_command(request.str(),guard_([this,key=selected_,source=source_](const std::string& reply) {
                if (key != selected_ || source != source_) return;
                preview_ = reply;
                if (preview_.size() != 287) { log(preview_); preview_.clear(); }
            }));
        } catch (const std::exception& error) { log(error.what()); }
    }
    void has_preview(SDL_Renderer* canvas,SDL_Color ink) const {
        if (preview_.empty()) return;
        for (std::size_t i = 0; i < preview_.size(); ++i)
            if (preview_[i] == '#') box(canvas,685.f+7.f*(i%24),300.f+7.f*(i/24),7,7,ink);
    }
    void print(std::string_view recipe) {
        try { map_.print_preset(recipe,guard_([this](const std::string& reply) { log(reply); })); }
        catch (const std::exception& error) { log(error.what()); }
    }
    void run(const std::string& command) {
        try { map_.stock_command(command,guard_([this](const std::string& reply) { log(reply); })); }
        catch (const std::exception& error) { log(error.what()); }
    }
    void log(std::string_view text) {
        std::istringstream lines{std::string(text)};
        std::string line;
        while (std::getline(lines,line)) messages_.push_back(std::move(line));
        if (messages_.size()>40) messages_.erase(messages_.begin(),messages_.end()-40);
    }
    PageSurface sheet_;
    Scene& scene_;
    MapMachine& map_;
    bool keyboard_{}, printer_{}, attached_{}, searching_{}, board_entry_{};
    int page_{},last_page_{};
    std::uint64_t listing_{};
    ReplyGuard guard_;
    std::string input_, source_, query_, selected_, preview_, device_, board_;
    std::vector<std::pair<std::string,std::string>> entries_;
    std::vector<std::string> messages_;
};

class PanelSketchPage {
public:
    PanelSketchPage(Scene& scene, const PanelSketchbook& book)
        : scene_(scene), map_(*scene.map_machine), book_(book),
          offsets_(map_.panel_draft_offsets(book.machine,book.offsets)) {
        if (book.faces.empty()) throw std::runtime_error("This sketchbook has no panel drawings");
    }

    bool save() {
        if (!modified_) return true;
        try {
            map_.save_panel_draft(book_.machine,offsets_);
            modified_ = false;
            feedback_ = "Draft saved to the Fabricator drive";
        } catch (const std::exception& error) {
            feedback_ = error.what();
        }
        repaint_ = true;
        return !modified_;
    }

    const std::string& order_feedback() const { return feedback_; }

    void key(const SDL_KeyboardEvent& event) {
        if ((event.mod & (SDL_KMOD_CTRL|SDL_KMOD_GUI)) && event.scancode == SDL_SCANCODE_S) {
            save();
            return;
        }
        if (event.scancode == SDL_SCANCODE_TAB && !event.repeat) {
            change_face((face_+1)%book_.faces.size());
            return;
        }
        const auto& fittings = face().fittings;
        if (fittings.empty()) return;
        const auto step = (event.mod & SDL_KMOD_SHIFT) ? .1 : 1.;
        auto offset = offset_of(fittings[selected_]);
        switch (event.scancode) {
        case SDL_SCANCODE_PAGEUP: selected_ = (selected_+fittings.size()-1)%fittings.size(); break;
        case SDL_SCANCODE_PAGEDOWN: selected_ = (selected_+1)%fittings.size(); break;
        case SDL_SCANCODE_LEFT: offset[0] -= step; move(offset); break;
        case SDL_SCANCODE_RIGHT: offset[0] += step; move(offset); break;
        case SDL_SCANCODE_DOWN: offset[1] -= step; move(offset); break;
        case SDL_SCANCODE_UP: offset[1] += step; move(offset); break;
        case SDL_SCANCODE_DELETE: move({}); break;
        default: return;
        }
        repaint_ = true;
    }

    void click(float window_x, float window_y, int width, int height) {
        const auto p = page_point(window_x,window_y,width,height);
        if (p[1] >= 116. && p[1] <= 156.) {
            const auto tab = int((p[0]-56.)/159.);
            if (p[0] >= 56. && tab >= 0 && static_cast<std::size_t>(tab) < book_.faces.size())
                change_face(static_cast<std::size_t>(tab));
            return;
        }
        if (p[0] >= 54. && p[0] <= 202. && p[1] >= 583. && p[1] <= 626.) {
            save();
            return;
        }
        if (map_.has_panel_order() && p[0] >= 218. && p[0] <= 428. && p[1] >= 583. && p[1] <= 626.) {
            try {
                feedback_ = "Sending the panel order to the Fabricator Server...";
                scene_.prepare_panel_order(book_.machine,offsets_,guard_([this](const std::string& reply) {
                    feedback_ = reply;
                    repaint_ = true;
                }));
                modified_ = false;
            } catch (const std::exception& error) {
                feedback_ = error.what();
            }
            repaint_ = true;
            return;
        }
        const auto frame = drawing_frame();
        const auto local = frame.model(p);
        double nearest = std::numeric_limits<double>::infinity();
        for (std::size_t i = 0; i < face().fittings.size(); ++i) {
            const auto& part = face().fittings[i];
            const auto offset = offset_of(part);
            const Point2 gap{local[0]-part.center[0]-offset[0],local[1]-part.center[1]-offset[1]};
            const auto distance = std::hypot(gap[0],gap[1]);
            if (std::abs(gap[0]) > part.half[0]+5/frame.scale || std::abs(gap[1]) > part.half[1]+5/frame.scale ||
                distance >= nearest) continue;
            nearest = distance;
            selected_ = i;
            grab_ = gap;
            dragging_ = true;
            repaint_ = true;
        }
    }

    void drag(float x, float y, int width, int height) {
        if (!dragging_) return;
        const auto local = drawing_frame().model(page_point(x,y,width,height));
        const auto& part = face().fittings[selected_];
        move({std::round((local[0]-part.center[0]-grab_[0])*10.)/10.,
              std::round((local[1]-part.center[1]-grab_[1])*10.)/10.});
    }

    void release() { dragging_ = false; }

    void present(int width, int height) {
        if (auto status = map_.fabricator_status(); status != machine_status_) {
            machine_status_ = std::move(status);
            repaint_ = true;
        }
        if (repaint_) paint();
        sheet_.present(width,height);
    }

private:
    struct DrawingFrame {
        Point2 low, high, origin;
        double scale;
        Point2 pixel(Point2 p) const { return {origin[0]+p[0]*scale,origin[1]-p[1]*scale}; }
        Point2 model(Point2 p) const { return {(p[0]-origin[0])/scale,(origin[1]-p[1])/scale}; }
    };

    const PanelSketchbook::Face& face() const { return book_.faces[face_]; }
    static Point2 page_point(float x, float y, int width, int height) {
        const auto scale = std::min(.94*width/PageSurface::width,.94*height/PageSurface::height);
        if (scale <= 0.) return {-1.,-1.};
        return {(x-(width-PageSurface::width*scale)*.5)/scale,(y-(height-PageSurface::height*scale)*.5)/scale};
    }
    DrawingFrame drawing_frame() const {
        auto low = face().outline.front(), high = low;
        for (const auto& p : face().outline)
            for (int axis = 0; axis < 2; ++axis) {
                low[axis] = std::min(low[axis],p[axis]);
                high[axis] = std::max(high[axis],p[axis]);
            }
        const auto scale = std::min(880./std::max(1.,high[0]-low[0]),290./std::max(1.,high[1]-low[1]));
        return {low,high,{512.-(low[0]+high[0])*.5*scale,328.+(low[1]+high[1])*.5*scale},scale};
    }
    Point2 offset_of(const PanelSketchbook::Fitting& item) const {
        const auto value = offsets_.find(item.identity);
        return value == offsets_.end() ? Point2{} : value->second;
    }
    void change_face(std::size_t face) {
        face_ = face;
        selected_ = 0;
        release();
        repaint_ = true;
    }
    void move(Point2 offset) {
        const auto& part = face().fittings[selected_];
        const auto frame = drawing_frame();
        for (int axis = 0; axis < 2; ++axis) {
            const auto lower = frame.low[axis]+part.half[axis]-part.center[axis];
            const auto upper = frame.high[axis]-part.half[axis]-part.center[axis];
            if (lower > upper) return;
            offset[axis] = std::clamp(offset[axis],lower,upper);
        }
        if (offset == offset_of(part)) return;
        offsets_[part.identity] = offset;
        modified_ = repaint_ = true;
        feedback_.clear();
    }
    void paint() {
        auto* canvas = sheet_.canvas();
        constexpr SDL_Color paper{243,239,221,255}, ink{38,49,48,255}, guide{77,106,113,255},
                            selected{151,64,34,255}, white{250,248,238,255};
        color(canvas,paper);
        SDL_RenderClear(canvas);
        text_at(canvas,54,45,"Panel sketchbook",4,ink);
        text_at(canvas,56,88,book_.label+(modified_ ? "  *" : ""),2,ink);
        for (std::size_t i = 0; i < book_.faces.size(); ++i) {
            const auto x = 56.f+159.f*i;
            box(canvas,x,116,146,41,i == face_ ? guide : white);
            text_at(canvas,x+18,127,book_.faces[i].label,2,i == face_ ? white : ink);
        }
        const auto frame = drawing_frame();
        const auto line = [&](Point2 a, Point2 b) {
            a = frame.pixel(a);
            b = frame.pixel(b);
            SDL_RenderLine(canvas,float(a[0]),float(a[1]),float(b[0]),float(b[1]));
        };
        const auto contour = [&](const std::vector<Point2>& points) {
            for (std::size_t i = 0; i < points.size(); ++i) line(points[i],points[(i+1)%points.size()]);
        };
        const auto circle = [&](Point2 center, double radius) {
            Point2 previous{center[0]+radius,center[1]};
            for (int i = 1; i <= 32; ++i) {
                const double angle = i*(2.*std::numbers::pi/32.);
                const Point2 at{center[0]+radius*std::cos(angle),center[1]+radius*std::sin(angle)};
                line(previous,at);
                previous = at;
            }
        };
        color(canvas,ink);
        contour(face().outline);
        color(canvas,guide);
        for (const auto& window : face().windows) contour(window);
        for (const auto& hole : face().holes) circle({hole[0],hole[1]},hole[2]);
        for (std::size_t i = 0; i < face().fittings.size(); ++i) {
            const auto& part = face().fittings[i];
            const auto offset = offset_of(part);
            const Point2 center{part.center[0]+offset[0],part.center[1]+offset[1]};
            color(canvas,i == selected_ ? selected : guide);
            if (part.round) circle(center,part.half[0]);
            else {
                const auto [x,y] = center;
                const auto [hx,hy] = part.half;
                contour({{x-hx,y-hy},{x+hx,y-hy},{x+hx,y+hy},{x-hx,y+hy}});
            }
            const auto label = frame.pixel({center[0],center[1]-part.half[1]});
            if (i == selected_) text_at(canvas,float(label[0])+4.f,float(label[1])+6.f,part.label,1,selected);
        }
        if (!face().fittings.empty()) {
            const auto& part = face().fittings[selected_];
            const auto offset = offset_of(part);
            std::ostringstream detail;
            detail << part.label << "    Offset X " << std::fixed << std::setprecision(1) << offset[0]
                   << " mm    Y " << offset[1] << " mm";
            text_at(canvas,56,543,detail.str(),2,ink);
        }
        box(canvas,54,583,148,43,guide);
        text_at(canvas,73,594,"Save draft",2,white);
        if (map_.has_panel_order()) {
            box(canvas,218,583,210,43,guide);
            text_at(canvas,236,598,map_.has_fabricator_jobs() ? "Fabricate PCBs" : "Prepare PCB jobs",1.375f,white);
        }
        if (!machine_status_.empty()) text_at(canvas,446,598,machine_status_.substr(0,61),1.f,ink);
        if (!feedback_.empty()) text_at(canvas,55,632,feedback_.substr(0,97),1.125f,ink);
        text_at(canvas,54,664,"Drag a fitting    Arrows  Nudge    Tab  Change face    Ctrl+S  Save    Esc  Close",1.25f,ink);
        sheet_.upload();
        repaint_ = false;
    }

    PageSurface sheet_;
    Scene& scene_;
    MapMachine& map_;
    const PanelSketchbook& book_;
    PanelOffsets offsets_;
    std::size_t face_{}, selected_{};
    Point2 grab_{};
    std::string feedback_, machine_status_;
    bool modified_{}, repaint_{true}, dragging_{};
    ReplyGuard guard_;
};

class CircuitPage {
public:
    CircuitPage(MapMachine& map,const CircuitSketchbook& book) : map_(map), book_(book) {
        std::istringstream draft(map.circuit_draft(book.source));
        std::string line;
        if (!std::getline(draft,line) || line != "machine-sim.circuit-draft.v1")
            throw std::runtime_error("Unknown PCB draft format");
        while (std::getline(draft,line)) {
            std::istringstream row(line);
            std::string tag;
            if (!(row >> tag)) continue;
            if (tag == "board") row >> std::quoted(name_) >> size_[0] >> size_[1] >> rate_;
            else if (tag == "part") {
                Part part;
                std::string kind;
                row >> std::quoted(part.ref) >> std::quoted(kind) >> std::quoted(part.value)
                    >> part.at[0] >> part.at[1] >> part.angle;
                const auto type = std::find_if(book.parts.begin(),book.parts.end(),[&](const auto& entry) {
                    return entry.key == kind;
                });
                if (type == book.parts.end()) throw std::runtime_error("Unrecognized PCB footprint");
                part.type = &*type;
                parts_.push_back(std::move(part));
            } else if (tag == "pin") {
                std::string ref,pad,net;
                row >> std::quoted(ref) >> std::quoted(pad) >> std::quoted(net);
                pins_.emplace(std::pair{std::move(ref),std::move(pad)},std::move(net));
            } else if (tag == "input" || tag == "output") {
                std::string column,net;
                row >> std::quoted(column) >> std::quoted(net);
                (tag == "input" ? inputs_ : outputs_).emplace(std::move(column),std::move(net));
            } else throw std::runtime_error("Unknown PCB draft record");
            if (!row) throw std::runtime_error("Incomplete PCB draft record");
        }
        if (!(size_[0] > 0. && size_[1] > 0.)) throw std::runtime_error("Invalid PCB outline");
    }

    bool save() {
        repaint_ = true;
        if (!commit_field()) return false;
        try {
            map_.save_circuit_draft(source());
            feedback_ = "Circuit saved on the Fabricator drive";
            return true;
        } catch (const std::exception& error) {
            feedback_ = error.what();
            return false;
        }
    }

    void submit(bool bench_check = false) {
        if (!save()) return;
        try {
            feedback_ = bench_check ? "Bench check sent to the Fabricator Server..." : "Circuit sent to the Fabricator Server...";
            map_.run_circuit_draft(bench_check,guard_([this](const std::string& reply) {
                feedback_ = reply;
                repaint_ = true;
            }));
        }
        catch (const std::exception& error) { feedback_ = error.what(); }
    }

    void text(std::string_view input) {
        if (!field_) return;
        repaint_ = true;
        if (replace_) { text_.clear(); replace_ = false; }
        for (const auto ch : input)
            if (ch >= 32 && ch < 127 && text_.size() < 64) text_ += ch;
    }

    void key(const SDL_KeyboardEvent& event) {
        repaint_ = true;
        const bool ctrl = event.mod & (SDL_KMOD_CTRL|SDL_KMOD_GUI);
        if (ctrl && event.scancode == SDL_SCANCODE_S) { save(); return; }
        if (ctrl && event.scancode == SDL_SCANCODE_RETURN) { if (!event.repeat) submit(); return; }
        if (field_) {
            if (event.scancode == SDL_SCANCODE_RETURN) commit_field();
            else if (event.scancode == SDL_SCANCODE_A && ctrl) replace_ = true;
            else if (event.scancode == SDL_SCANCODE_BACKSPACE && !text_.empty()) {
                if (replace_) text_.clear(); else text_.pop_back();
                replace_ = false;
            }
            return;
        }
        if (!selected_) return;
        auto& part = parts_.at(*selected_);
        if (event.scancode == SDL_SCANCODE_R) part.angle = std::fmod(part.angle+90.,360.);
        if (event.scancode == SDL_SCANCODE_DELETE) {
            std::erase_if(pins_,[&](const auto& pin) { return pin.first.first == part.ref; });
            parts_.erase(parts_.begin()+static_cast<std::ptrdiff_t>(*selected_));
            selected_.reset();
        }
    }

    void click(float x,float y,int width,int height,bool clear_pin = false) {
        repaint_ = true;
        const auto at = page_point(x,y,width,height);
        if (!commit_field()) return;
        if (inside(at,47,68,220,33)) { edit(name_); return; }
        if (inside(at,277,68,84,33)) { edit(size_[0]); return; }
        if (inside(at,370,68,84,33)) { edit(size_[1]); return; }
        if (inside(at,463,68,110,33)) { edit(rate_); return; }
        if (inside(at,727,367,249,31)) { edit(net_); return; }
        if (inside(at,727,465,249,31) && selected_) { edit(parts_.at(*selected_).value); return; }
        if (inside(at,727,415,118,32)) { inputs_["vin"] = net_; return; }
        if (inside(at,854,415,122,32)) { outputs_["vout"] = net_; return; }
        if (inside(at,47,601,136,39)) { save(); return; }
        if (inside(at,197,601,247,39)) { submit(); return; }
        if (inside(at,458,601,190,39)) { submit(true); return; }
        for (std::size_t k = 0; k < book_.parts.size(); ++k) {
            if (!inside(at,727,149+40.*k,249,32)) continue;
            placement_ = &book_.parts[k];
            selected_.reset();
            return;
        }
        const auto frame = board_frame();
        if (!inside(at,frame[0],frame[1],size_[0]*frame[2],size_[1]*frame[2])) return;
        const auto position = model(at);
        if (placement_ && !clear_pin) {
            int number = 1;
            std::string ref;
            do { ref = placement_->key+std::to_string(number++); }
            while (std::any_of(parts_.begin(),parts_.end(),[&](const auto& part) { return part.ref == ref; }));
            parts_.push_back({placement_,std::move(ref),placement_->value,snap(position),0.});
            selected_ = parts_.size()-1;
            placement_ = nullptr;
            return;
        }
        for (std::size_t index = parts_.size(); index-- > 0;) {
            auto& part = parts_[index];
            for (const auto& pad : part.type->pads) {
                const auto aim = pixel(pad_position(part,pad));
                if (std::hypot(aim[0]-at[0],aim[1]-at[1]) > 9.) continue;
                const auto pin = std::pair{part.ref,pad.name};
                if (clear_pin) pins_.erase(pin); else pins_[pin] = net_;
                selected_ = index;
                return;
            }
            const auto local = rotate({position[0]-part.at[0],position[1]-part.at[1]},-part.angle);
            if (std::abs(local[0]) > part.type->half[0]+1. || std::abs(local[1]) > part.type->half[1]+1.) continue;
            selected_ = index;
            drag_offset_ = {part.at[0]-position[0],part.at[1]-position[1]};
            dragging_ = !clear_pin;
            return;
        }
        selected_.reset();
    }

    void drag(float x,float y,int width,int height) {
        if (!dragging_ || !selected_) return;
        repaint_ = true;
        const auto position = model(page_point(x,y,width,height));
        auto& part = parts_.at(*selected_);
        part.at = snap({position[0]+drag_offset_[0],position[1]+drag_offset_[1]});
    }

    void release() { dragging_ = false; }
    const std::string& feedback() const { return feedback_; }

    Point2 snap(Point2 position) const {
        for (int axis = 0; axis < 2; ++axis)
            position[axis] = std::clamp(std::round(position[axis]*4.)*.25,0.,size_[axis]);
        return position;
    }

    void present(int width,int height) {
        if (!repaint_) {
            surface_.present(width,height);
            return;
        }
        repaint_ = false;
        auto* canvas = surface_.canvas();
        const SDL_Color white{242,242,225,255}, ink{23,33,28,255}, accent{53,86,69,255};
        const SDL_Color field{219,224,205,255}, copper{245,188,104,255};
        SDL_SetRenderDrawColor(canvas,230,233,215,255);
        SDL_RenderClear(canvas);
        text_at(canvas,47,32,"PCB LAYOUT",3,ink);
        text_field(canvas,47,68,220,name_,white,ink,field);
        number_field(canvas,277,68,84,size_[0],white,ink,field);
        number_field(canvas,370,68,84,size_[1],white,ink,field);
        number_field(canvas,463,68,110,rate_,white,ink,field);
        text_at(canvas,277,104,"W mm         H mm         Rate Hz",1.15f,ink);
        const auto frame = board_frame();
        box(canvas,float(frame[0]),float(frame[1]),float(frame[2]*size_[0]),float(frame[2]*size_[1]),accent);
        std::map<std::string,Point2> nets;
        for (const auto& part : parts_) for (const auto& pad : part.type->pads) {
            const auto pin = pins_.find({part.ref,pad.name});
            if (pin == pins_.end()) continue;
            const auto xy = pixel(pad_position(part,pad));
            const auto [first,inserted] = nets.emplace(pin->second,xy);
            if (!inserted) {
                SDL_SetRenderDrawColor(canvas,212,181,111,255);
                SDL_RenderLine(canvas,float(first->second[0]),float(first->second[1]),float(xy[0]),float(xy[1]));
            }
        }
        for (std::size_t i = 0; i < parts_.size(); ++i) {
            const auto& part = parts_[i];
            const auto center = pixel(part.at);
            const auto half = part.type->half;
            std::array<Point2,4> points{{{-half[0],-half[1]},{half[0],-half[1]},{half[0],half[1]},{-half[0],half[1]}}};
            for (auto& p : points) {
                const auto local = rotate(p,part.angle);
                p = pixel({part.at[0]+local[0],part.at[1]+local[1]});
            }
            const auto color = selected_ == i ? white : copper;
            SDL_SetRenderDrawColor(canvas,color.r,color.g,color.b,255);
            for (std::size_t k = 0; k < points.size(); ++k) {
                const auto& next = points[(k+1)%points.size()];
                SDL_RenderLine(canvas,float(points[k][0]),float(points[k][1]),float(next[0]),float(next[1]));
            }
            for (const auto& pad : part.type->pads) {
                const auto pos = pixel(pad_position(part,pad));
                const auto net = pins_.find({part.ref,pad.name});
                box(canvas,float(pos[0])-3,float(pos[1])-3,6,6,net == pins_.end() ? white : copper);
                if (selected_ == i && net != pins_.end())
                    text_at(canvas,float(pos[0])+4,float(pos[1])+5,net->second,1.125f,white);
            }
            text_at(canvas,float(center[0])+4,float(center[1])-12,part.ref,1.25f,white);
        }
        text_at(canvas,727,123,"Footprints",1.75f,ink);
        for (std::size_t k = 0; k < book_.parts.size(); ++k)
            button(canvas,727,149+40.f*k,249,32,book_.parts[k].label,
                   placement_ == &book_.parts[k] ? ink : accent,white);
        text_at(canvas,727,344,"Net to connect",1.4f,ink);
        text_field(canvas,727,367,249,net_,white,ink,field);
        button(canvas,727,415,118,32,"Set input",accent,white);
        button(canvas,854,415,122,32,"Set output",accent,white);
        if (selected_) text_field(canvas,727,465,249,parts_.at(*selected_).value,white,ink,field);
        const auto vin = inputs_.find("vin"), vout = outputs_.find("vout");
        text_at(canvas,727,519,"Input  "+(vin == inputs_.end() ? std::string{} : vin->second),1.25f,ink);
        text_at(canvas,727,539,"Output  "+(vout == outputs_.end() ? std::string{} : vout->second),1.25f,ink);
        button(canvas,47,601,136,39,"Save PCB",accent,white);
        button(canvas,197,601,247,39,"Compile and fabricate",accent,white);
        button(canvas,458,601,190,39,"Check circuit",accent,white);
        text_at(canvas,47,650,feedback_.substr(0,114),1.2f,ink);
        text_at(canvas,47,682,"Drag parts  |  Click pads to connect  |  Right-click to clear  |  R rotate  |  Delete remove",1.12f,ink);
        surface_.upload();
        surface_.present(width,height);
    }

private:
    struct Part { const CircuitSketchbook::Part* type; std::string ref,value; Point2 at; double angle; };
    using StringField = std::variant<std::string*,double*>;
    static bool inside(Point2 p,double x,double y,double w,double h) {
        return x <= p[0] && p[0] <= x+w && y <= p[1] && p[1] <= y+h;
    }
    static Point2 page_point(float x,float y,int width,int height) {
        const auto scale = std::min(.94*width/PageSurface::width,.94*height/PageSurface::height);
        return {(x-(width-PageSurface::width*scale)*.5)/scale,(y-(height-PageSurface::height*scale)*.5)/scale};
    }
    std::array<double,3> board_frame() const {
        const auto scale = std::min(644./size_[0],460./size_[1]);
        return {47.+(644.-size_[0]*scale)*.5,122.+(460.-size_[1]*scale)*.5,scale};
    }
    Point2 pixel(Point2 p) const {
        const auto [x,y,scale] = board_frame();
        return {x+p[0]*scale,y+(size_[1]-p[1])*scale};
    }
    Point2 model(Point2 p) const {
        const auto [x,y,scale] = board_frame();
        return {(p[0]-x)/scale,size_[1]-(p[1]-y)/scale};
    }
    static Point2 rotate(Point2 p,double degrees) {
        const double radians = degrees*std::numbers::pi/180.;
        return {p[0]*std::cos(radians)-p[1]*std::sin(radians),p[0]*std::sin(radians)+p[1]*std::cos(radians)};
    }
    static Point2 pad_position(const Part& part,const CircuitSketchbook::Pad& pad) {
        const auto offset = rotate(pad.at,part.angle);
        return {part.at[0]+offset[0],part.at[1]+offset[1]};
    }
    void edit(std::string& value) { field_ = &value; text_ = value; replace_ = true; }
    void edit(double& value) {
        field_ = &value;
        std::ostringstream text;
        text << value;
        text_ = text.str();
        replace_ = true;
    }
    bool commit_field() {
        if (!field_) return true;
        if (auto value = std::get_if<std::string*>(&*field_)) **value = text_;
        else {
            auto* number = std::get<double*>(*field_);
            std::istringstream input{text_};
            double parsed{};
            if (!(input >> parsed) || !input.eof() || !std::isfinite(parsed) || parsed <= 0. ||
                (number == &size_[0] && parsed > 230.) || (number == &size_[1] && parsed > 160.)) {
                feedback_ = "Enter a positive size or sample rate within the board stock limits";
                return false;
            }
            *number = parsed;
        }
        field_.reset();
        return true;
    }
    static void button(SDL_Renderer* canvas,float x,float y,float w,float h,std::string_view label,
                       SDL_Color background,SDL_Color ink) {
        box(canvas,x,y,w,h,background);
        text_at(canvas,x+8,y+9,label,1.35f,ink);
    }
    void text_field(SDL_Renderer* canvas,float x,float y,float w,std::string& value,
                    SDL_Color active,SDL_Color ink,SDL_Color background) const {
        const bool editing = field_ && *field_ == StringField{&value};
        button(canvas,x,y,w,32,editing ? text_ : value,editing ? active : background,ink);
    }
    void number_field(SDL_Renderer* canvas,float x,float y,float w,double& value,
                      SDL_Color active,SDL_Color ink,SDL_Color background) const {
        std::ostringstream label;
        label << value;
        const bool editing = field_ && *field_ == StringField{&value};
        button(canvas,x,y,w,32,editing ? text_ : label.str(),editing ? active : background,ink);
    }
    std::string source() const {
        std::ostringstream out;
        out << std::setprecision(17) << "machine-sim.circuit-draft.v1\nboard " << std::quoted(name_)
            << ' ' << size_[0] << ' ' << size_[1] << ' ' << rate_ << '\n';
        for (const auto& part : parts_) out << "part " << std::quoted(part.ref) << ' ' << std::quoted(part.type->key)
            << ' ' << std::quoted(part.value) << ' ' << part.at[0] << ' ' << part.at[1] << ' ' << part.angle << '\n';
        for (const auto& [pin,net] : pins_) out << "pin " << std::quoted(pin.first) << ' '
            << std::quoted(pin.second) << ' ' << std::quoted(net) << '\n';
        for (const auto& [column,net] : inputs_) out << "input " << std::quoted(column) << ' ' << std::quoted(net) << '\n';
        for (const auto& [column,net] : outputs_) out << "output " << std::quoted(column) << ' ' << std::quoted(net) << '\n';
        return out.str();
    }

    PageSurface surface_;
    MapMachine& map_;
    const CircuitSketchbook& book_;
    std::vector<Part> parts_;
    std::map<std::pair<std::string,std::string>,std::string> pins_;
    std::map<std::string,std::string> inputs_,outputs_;
    Point2 size_{},drag_offset_{};
    double rate_{};
    std::string name_,net_{"IN"},text_,feedback_;
    const CircuitSketchbook::Part* placement_{};
    std::optional<std::size_t> selected_;
    std::optional<StringField> field_;
    bool replace_{},dragging_{},repaint_{true};
    ReplyGuard guard_;
};

class ConstructionGhost {
public:
    ConstructionGhost() : program_(gl_,
        "#version 430 core\nlayout(location=0) in vec3 point; uniform mat4 view;"
        "void main(){gl_Position=view*vec4(point,1.0);}",
        "#version 430 core\nuniform float r,g,b,a; out vec4 colour; void main(){colour=vec4(r,g,b,a);}") {
        gl_.GenVertexArrays(1,&vao_);
        gl_.BindVertexArray(vao_);
        gl_.GenBuffers(1,&buffer_);
        gl_.BindBuffer(GL_ARRAY_BUFFER,buffer_);
        gl_.EnableVertexAttribArray(0);
        gl_.VertexAttribPointer(0,3,GL_FLOAT,GL_FALSE,3*sizeof(float),nullptr);
    }
    ~ConstructionGhost() {
        gl_.DeleteProgram(program_.id);
        gl_.DeleteBuffers(1,&buffer_);
        gl_.DeleteVertexArrays(1,&vao_);
    }

    static const Scene::PaperSheet* selected(const Scene& scene) {
        if (!scene.map_machine) return nullptr;
        if (const auto* matrix = scene.map_machine->video_matrix(); matrix && matrix->selected(0) != 0) return nullptr;
        if (scene.shop_projecting && scene.house_power.volts_in("woodshop")>1.) {
            const auto it=std::ranges::find(scene.paper_sheets,true,&Scene::PaperSheet::construction);
            if (it!=scene.paper_sheets.end()) return &*it;
        }
        if (scene.construction_site) return &scene.paper_sheets.at(scene.construction_site->recipe);
        const auto slots = scene.map_machine->inventory_slots();
        const int slot = scene.map_machine->inventory_selection();
        if (slot < 1 || std::size_t(slot)>slots.size() || !slots[slot-1]) return nullptr;
        const auto& document = scene.inventory_parts.at(slots[slot-1]-1).paper_document;
        if (document.empty()) return nullptr;
        const auto paper = std::ranges::find(scene.paper_sheets,document,&Scene::PaperSheet::document);
        return paper == scene.paper_sheets.end() || paper->boxes.empty() ? nullptr : &*paper;
    }

    void present(const Scene& scene,const Scene::PaperSheet& sheet,int width,int height) {
        if (height<1) return;
        auto site=scene.construction_site?scene.construction_site:
            scene.construction_preview(&sheet-scene.paper_sheets.data());
        double scale=1.;
        if (scene.shop_projecting && scene.house_power.volts_in("woodshop")>1. && scene.learning_controls.contains("shop.frame")) {
            site.emplace();
            scale=.43;
            site->origin=scene.learning_controls.at("shop.frame")+Vec{-.27,.16,-.79};
        }
        if (!site) return;
        const auto yaw=site->yaw*std::numbers::pi/180.;
        const Vec normal{std::sin(yaw),0.,std::cos(yaw)},right{std::cos(yaw),0.,-std::sin(yaw)};
        const auto local_origin=site->origin;
        std::vector<std::array<float,3>> lines;
        lines.reserve(sheet.boxes.size()*24);
        for (const auto& [center,half] : sheet.boxes) {
            const auto corner = [&](int bits) {
                const auto at = local_origin+right*scale*(center[0]+((bits&1) ? half[0] : -half[0]))+
                    Vec{0.,scale*(center[1]+((bits&2) ? half[1] : -half[1])),0.}+
                    normal*scale*(center[2]+((bits&4) ? half[2] : -half[2]));
                return std::array{float(at[0]),float(at[1]),float(at[2])};
            };
            for (int corner_index=0; corner_index<8; ++corner_index)
                for (const int axis : {1,2,4})
                    if (!(corner_index&axis)) {
                        lines.push_back(corner(corner_index));
                        lines.push_back(corner(corner_index|axis));
                    }
        }
        draw(scene,width,height,lines,{.24,.79,1.},.62f,GL_LINES);
    }

    void present_plans(const Scene& scene,int width,int height) {
        if (height<1 || !scene.map_machine) return;
        if (const auto* matrix=scene.map_machine->video_matrix();matrix && matrix->selected(0)!=0) return;
        const auto eye=scene.view_pose().eye;
        for (const auto& room:scene.proposals) if (room.published) {
            const auto delta=(room.high+room.low)*.5+room.offset-eye;
            if (dot(delta,delta)>196.) continue;
            using Point=std::array<float,3>;
            std::vector<Point> edges,faces;
            for (const auto& piece:room.pieces) {
                std::array<Point,8> points{};
                for (int corner=0;corner<8;++corner) for (int axis=0;axis<3;++axis)
                    points[corner][axis]=float(piece.center[axis]+room.offset[axis]+
                                              ((corner&(1<<axis))?1.:-1.)*piece.half[axis]);
                for (int i=0;i<8;++i) for (int bit:{1,2,4}) if (!(i&bit))
                    edges.insert(edges.end(),{points[i],points[i|bit]});
                for (int a:{1,2,4}) {
                    const int b=a==4?1:a*2, d=7-a-b;
                    for (int i:{0,d}) for (int k:{0,a,a|b,0,a|b,b}) faces.push_back(points[i|k]);
                }
            }
            draw(scene,width,height,faces,room.colour,.055f,GL_TRIANGLES);
            draw(scene,width,height,edges,room.colour,.67f,GL_LINES);
        }
    }
    void draw(const Scene& scene,int width,int height,const std::vector<std::array<float,3>>& lines,
              Vec tint,float alpha,GLenum mode) {
        const auto [eye,forward]=scene.view_pose();
        const double aspect = double(width)/height;
        const auto* views = scene.map_machine->views();
        const auto optics = views ? views->camera_optics() : std::nullopt;
        const auto fov = optics ? optics->field(aspect) : scene.fov;
        gl_.BindFramebuffer(GL_DRAW_FRAMEBUFFER,0);
        glViewport(0,0,width,height);
        gl_.UseProgram(program_.id);
        program_.scalar("r",float(tint[0]));
        program_.scalar("g",float(tint[1]));
        program_.scalar("b",float(tint[2]));
        program_.scalar("a",alpha);
        program_.matrix("view",multiply(camera_projection(aspect,fov),eye_view(eye,forward)));
        gl_.BindVertexArray(vao_);
        gl_.BindBuffer(GL_ARRAY_BUFFER,buffer_);
        gl_.BufferData(GL_ARRAY_BUFFER,lines.size()*sizeof(lines.front()),lines.data(),GL_STREAM_DRAW);
        glDisable(GL_DEPTH_TEST);
        glEnable(GL_BLEND);
        glBlendFunc(GL_SRC_ALPHA,GL_ONE_MINUS_SRC_ALPHA);
        glDrawArrays(mode,0,GLsizei(lines.size()));
        glDisable(GL_BLEND);
    }

private:
    Gl gl_;
    Program program_;
    GLuint vao_{},buffer_{};
};

class HotbarOverlay {
public:
    HotbarOverlay() {
        sheet_.create(gl_,20,width_,height_);
        GLint texture{};
        glGetIntegerv(GL_TEXTURE_BINDING_2D,&texture);
        texture_ = static_cast<GLuint>(texture);
        gl_.GenFramebuffers(1,&frame_);
        gl_.BindFramebuffer(GL_READ_FRAMEBUFFER,frame_);
        gl_.FramebufferTexture2D(GL_READ_FRAMEBUFFER,GL_COLOR_ATTACHMENT0,GL_TEXTURE_2D,texture_,0);
        gl_.BindFramebuffer(GL_READ_FRAMEBUFFER,0);
    }
    ~HotbarOverlay() {
        gl_.DeleteFramebuffers(1,&frame_);
        glDeleteTextures(1,&texture_);
    }
    void present(const Scene& scene, int width, int height, std::string_view hint={}, PhongWorkerGraphics* worker=nullptr) {
        if (!scene.map_machine) return;
        const auto slots = scene.map_machine->inventory_slots();
        if (slots.empty()) return;
        const int selected = scene.map_machine->inventory_selection();
        const auto feedback=hint.empty()?std::string_view(scene.inventory_feedback):hint;
        bool changed = false;
        const auto now = SDL_GetTicksNS();
        if (now >= next_image_refresh_) {
            next_image_refresh_ = now+150'000'000;
            for (const auto slot : slots) if (slot) {
                if (worker) worker->request_image(slot-1);
                changed |= images_.refresh(sheet_.canvas.get(),scene.inventory_parts.at(slot-1));
            }
        }
        if (changed || !std::equal(slots.begin(),slots.end(),slots_.begin(),slots_.end()) ||
            selected != selected_ || feedback_ != feedback) {
            slots_.assign(slots.begin(),slots.end());
            selected_ = selected;
            feedback_ = feedback;
            auto* canvas = sheet_.canvas.get();
            box(canvas,0,0,width_,height_,{14,22,27,255});
            text_at(canvas,8,7,feedback_.empty() ? "1-0  Hotbar    I  Inventory" : feedback_,1.5f,{201,221,222,255});
            for (std::size_t index = 0; index < slots.size(); ++index) {
                const float x = static_cast<float>(index*100);
                const bool active = static_cast<int>(index+1) == selected;
                box(canvas,x+2,24,96,44,active ? SDL_Color{40,93,106,255} : SDL_Color{29,42,50,255});
                text_at(canvas,x+8,29,std::to_string((index+1)%10),1,{201,221,222,255});
                if (slots[index]) {
                    const auto& item = scene.inventory_parts.at(slots[index]-1);
                    const auto label = item.tool ? std::string("Driver") : item.label.substr(0,14);
                    images_.draw(canvas,item,{x+55,26,39,26});
                    text_at(canvas,x+8,49,label,1,{237,243,237,255});
                }
            }
            gl_.ActiveTexture(GL_TEXTURE0+20);
            glBindTexture(GL_TEXTURE_2D,texture_);
            sheet_.upload(gl_,20);
        }
        const auto w = std::min(width_,width-4);
        if (w < 1 || height < 84) return;
        const int x = (width-w)/2;
        gl_.BindFramebuffer(GL_READ_FRAMEBUFFER,frame_);
        gl_.BindFramebuffer(GL_DRAW_FRAMEBUFFER,0);
        gl_.BlitFramebuffer(0,height_,width_,0,x,12,x+w,12+height_,GL_COLOR_BUFFER_BIT,GL_LINEAR);
        gl_.BindFramebuffer(GL_READ_FRAMEBUFFER,0);
    }
private:
    static constexpr int width_ = 1000, height_ = 72;
    Gl gl_;
    ConsoleSurface sheet_;
    InventoryImages images_;
    uint64_t next_image_refresh_{};
    GLuint texture_{}, frame_{};
    std::vector<int64_t> slots_;
    int selected_{};
    std::string feedback_;
};

void verify_phong_image(MapMachine& map,PhongWorkerGraphics& worker,const std::filesystem::path& output) {
    const auto deadline = std::chrono::steady_clock::now()+std::chrono::seconds(20);
    do {
        worker.service_images();
        map.idle(1./120.);
        if (std::filesystem::is_regular_file(output)) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    } while (std::chrono::steady_clock::now()<deadline);
    const auto filename = output.u8string();
    std::unique_ptr<SDL_Surface,decltype(&SDL_DestroySurface)> image(
        SDL_LoadBMP(reinterpret_cast<const char*>(filename.c_str())),SDL_DestroySurface);
    if (!image || image->w!=144 || image->h!=96)
        throw std::runtime_error("The Phong worker did not produce an inventory image for "+output.string());
    Uint8 background[3]{};
    SDL_ReadSurfacePixel(image.get(),0,0,&background[0],&background[1],&background[2],nullptr);
    bool shaded = false;
    for (int y=6; y<image->h && !shaded; y+=4)
        for (int x=6; x<image->w && !shaded; x+=4) {
            Uint8 pixel[3]{};
            shaded = SDL_ReadSurfacePixel(image.get(),x,y,&pixel[0],&pixel[1],&pixel[2],nullptr) &&
                !std::equal(std::begin(pixel),std::end(pixel),std::begin(background));
        }
    if (!shaded) throw std::runtime_error("The inventory image contained only the clear colour");
}

void verify_inventory_hud(Window& window,Scene& scene,const std::filesystem::path& receipt,
                          PhongWorkerGraphics* worker=nullptr) {
    auto* map=scene.inventory_machine();
    const auto shovel=std::ranges::find(scene.inventory_parts,scene.garden_shovel,&InventoryPart::identity);
    if (!map || shovel==scene.inventory_parts.end())
        throw std::runtime_error("Inventory HUD check needs the installed garden shovel");
    const auto item=static_cast<std::size_t>(shovel-scene.inventory_parts.begin());
    if (map->use_inventory_part(item)!=1 || !map->equip_inventory_item(item))
        throw std::runtime_error("The inventory HUD check could not equip the shovel");
    const auto slots=map->inventory_slots();
    const auto selected=map->inventory_selection();
    if (selected<1 || static_cast<std::size_t>(selected)>slots.size() ||
        slots[selected-1]!=static_cast<int64_t>(item+1))
        throw std::runtime_error("The equipped shovel did not reach the selected hotbar slot");
    int width{}, height{};
    if (!SDL_GetWindowSizeInPixels(window.window,&width,&height) || width<100 || height<100)
        throw std::runtime_error("Inventory HUD check could not allocate the window");
    if (worker) {
        const auto alternate = std::find_if(scene.inventory_parts.begin(),scene.inventory_parts.end(),
            [&](const InventoryPart& part) {
                return part.tool && !part.image_mesh.empty() && part.image_mesh != shovel->image_mesh;
            });
        if (shovel->image_mesh.empty() || alternate==scene.inventory_parts.end())
            throw std::runtime_error("Missing the Phong inventory image sources");
        auto local = shovel->image_mesh;
        auto remote = alternate->image_mesh;
        local.replace_extension(".bmp");
        remote.replace_extension(".bmp");
        if (std::filesystem::exists(local) || std::filesystem::exists(remote))
            throw std::runtime_error("Run image verification with a fresh image cache");
        const auto remote_id = static_cast<std::size_t>(alternate-scene.inventory_parts.begin())+1;
        if (!map->spool_phong_image("10.40.0.43",80,"/images/spool",remote_id))
            throw std::runtime_error("The Phong Ethernet image spool rejected the offered request");
        worker->request_image(item);
        verify_phong_image(*map,*worker,local);
        if (std::filesystem::exists(remote)) throw std::runtime_error("Ethernet image overtook the local image lane");
        verify_phong_image(*map,*worker,remote);
    }
    glClearColor(0.f,0.f,0.f,1.f);
    glClear(GL_COLOR_BUFFER_BIT);
    const auto background=read_camera(width,height,{});
    HotbarOverlay hotbar;
    hotbar.present(scene,width,height,{},worker);
    const auto hotbar_pixels=read_camera(width,height,{});
    glClear(GL_COLOR_BUFFER_BIT);
    RackPage page(scene,nullptr,true);
    page.present(width,height,worker);
    const auto inventory_pixels=read_camera(width,height,{});
    if (hotbar_pixels==background || inventory_pixels==background || hotbar_pixels==inventory_pixels)
        throw std::runtime_error("The hotbar and carried inventory did not present distinct overlays");
    std::ofstream report(receipt);
    report << "Equipped the shed shovel in the installed Living Map inventory. The selected hotbar slot held "
           << "the shovel, and both the hotbar and the carried-inventory page rendered.\n";
    if (worker) report << "Local input 2 completed ahead of the input 3 Ethernet request. "
                       << "Both 144 x 96 images came from the Phong worker through the State Tensor Library.\n";
    if (!report) throw std::runtime_error("Could not write the inventory HUD receipt");
}

void verify_bench_printer(Scene& scene,const std::filesystem::path& receipt);

void verify_inventory(Scene& scene, const std::filesystem::path& receipt, bool print_knob = false) {
    auto* board = scene.map_machine.get();
    if (!board || scene.inventory_parts.empty()) return;
    const auto aim_point = [&](Vec center, Vec offset) {
        const auto& walk = scene.walking();
        const auto forward = unit(offset*-1.);
        scene.place_for_verification(center+offset);
        scene.look((std::atan2(forward[2],forward[0])-walk.yaw)/walk.sensitivity,
                   (walk.pitch-std::asin(forward[1]))/walk.sensitivity);
    };
    const auto aim_at = [&](const InventoryPart& part, Vec offset) {
        aim_point(point(scene.walking().poses.at(part.pose),part.center),offset);
    };
    const auto press_sheet = [&](std::string_view owner, std::string_view pin) {
        const auto contact = std::find_if(scene.face_controls.begin(),scene.face_controls.end(),[&](auto& control) {
            return control.owner == owner && control.action == pin &&
                (control.machine == "fab_chips:sheet_cycle" || control.machine == "fab_chips:sheet_cutter_cycle");
        });
        if (contact == scene.face_controls.end()) throw std::runtime_error("Missing sheet faceplate control");
        aim_point(contact->center,contact->normal*.55+Vec{0.,.28,0.});
        if (scene.aimed_face_control() != &*contact || !scene.use_face_control())
            throw std::runtime_error("Cannot press " + contact->identity);
    };
    const auto driver = std::find_if(scene.inventory_parts.begin(),scene.inventory_parts.end(),
                                    [](const auto& part) { return part.tool; });
    if (driver == scene.inventory_parts.end()) throw std::runtime_error("Missing Phillips driver");
    const auto driver_index = static_cast<std::size_t>(driver-scene.inventory_parts.begin());
    aim_at(*driver,{-.28,.48,0.});
    if (scene.aimed_inventory_part() != driver_index || !scene.use_inventory_part() ||
        !board->inventory_owners()[driver_index] || board->inventory_slots().front() != driver_index+1 ||
        board->inventory_selection())
        throw std::runtime_error("Driver pickup did not update the placed inventory board");
    if (print_knob) verify_bench_printer(scene,receipt);

    const auto serviceable = std::find_if(scene.inventory_parts.begin(),scene.inventory_parts.end(),
        [](const auto& part) { return part.chassis &&
            part.identity.ends_with("/tone_ch1/tone-generator.front_panel"); });
    if (serviceable != scene.inventory_parts.end()) {
        auto rack = serviceable->identity.substr(0,serviceable->identity.rfind('/'));
        rack.resize(rack.rfind('/')+1);
        const auto& doors = scene.walking().doors;
        const auto cabinet = std::find_if(doors.begin(),doors.end(),[&](const auto& door) {
            return door.cabinet_height > 0 && door.name.starts_with(rack);
        });
        if (cabinet != doors.end()) {
            scene.open_for_verification(static_cast<std::size_t>(cabinet-doors.begin()));
            for (int frame = 0; frame < 140; ++frame) scene.move_doors(1./120.);
        }
    }
    std::optional<std::size_t> screw;
    for (std::size_t i = 0; i < scene.inventory_parts.size(); ++i) {
        const auto& part = scene.inventory_parts[i];
        if (part.label != "Rack screw") continue;
        if (serviceable != scene.inventory_parts.end() &&
            std::find(serviceable->release.begin(),serviceable->release.end(),i) == serviceable->release.end())
            continue;
        aim_at(part,part.normal*.58);
        if (scene.aimed_inventory_part() == i) {
            screw = i;
            break;
        }
    }
    if (!screw) throw std::runtime_error("No reachable mounting screw for the selected rack chassis");
    if (!scene.use_inventory_part() || board->inventory_owners()[*screw])
        throw std::runtime_error("Rack fastener should require the equipped driver");
    const auto before_screw = board->inventory_slots();
    const auto screw_slot = std::find(before_screw.begin(),before_screw.end(),0)-before_screw.begin();
    if (screw_slot >= static_cast<std::ptrdiff_t>(before_screw.size()) || !board->select_inventory_slot(1) ||
        !scene.use_inventory_part() || !board->inventory_owners()[*screw] ||
        board->inventory_slots()[screw_slot] != *screw+1 ||
        scene.walking().poses.at(scene.inventory_parts[*screw].pose)[13] < 1000.)
        throw std::runtime_error("Rack screw did not transfer from its installed position to inventory");
    std::ofstream report(receipt,std::ios::app);
    const auto collect_output = [&](std::size_t index) {
        const auto& part = scene.inventory_parts.at(index);
        if (!part.pickup_bin || !board->fabrication_output_ready(index))
            throw std::runtime_error("No finished output for " + part.label);
        const auto& bin = scene.inventory_parts.at(*part.pickup_bin);
        aim_at(bin,bin.chassis ? bin.normal*.60 : bin.normal*.54+Vec{0.,.48,0.});
        if (!scene.aimed_fabricator_output() || scene.aimed_inventory_part() != part.pickup_bin)
            throw std::runtime_error("Cannot reach the pickup for " + part.label);
        const auto finished = board->fabricator_completed();
        RackPage pickup(scene);
        for (std::size_t i = 0; i < index; ++i)
            if (scene.inventory_parts[i].pickup_bin == part.pickup_bin && board->fabrication_output_ready(i))
                pickup.key(SDL_SCANCODE_DOWN);
        pickup.key(SDL_SCANCODE_RETURN);
        if (!board->inventory_carried_here(index) || board->fabrication_output_ready(index))
            throw std::runtime_error("The pickup page did not transfer " + part.label);
        if (part.pose < 0) {
            if (board->fabricator_completed() != finished-1 || scene.take_fabricator_output(index))
                throw std::runtime_error("The live PCB custody did not transfer exactly once");
            report << "Fabricator drawer transferred " << part.identity << ' ' << part.label << " revision "
                   << part.fabrication_key << " into Living Map inventory.\n";
        }
    };
    const auto cut_flat = [&](std::size_t index) {
        const auto& panel = scene.inventory_parts.at(index);
        const auto cutter = std::string_view(panel.output_producer).substr(0,panel.output_producer.rfind('/'));
        if (board->fabrication_output_ready(index) || board->collect_fabricator_output(index) ||
            scene.walking().poses.at(panel.pose)[13] < 1000.)
            throw std::runtime_error("A flat sheet was available before cutting");
        for (int attempt = 0; attempt < 3 && board->sheet_status(cutter)->job != panel.label; ++attempt)
            press_sheet(cutter,"select");
        const auto selected = board->sheet_status(cutter).value();
        if (selected.job != panel.label || selected.started || selected.completed)
            throw std::runtime_error("The cutter selected the wrong panel job or stock");
        press_sheet(cutter,"start");
        press_sheet(cutter,"select");
        if (board->sheet_status(cutter)->job != selected.job || board->sheet_status(cutter)->started != 1.)
            throw std::runtime_error("The cutter swapped jobs while cutting");
        const bool drilled = board->sheet_status(cutter)->stage == "spindle";
        if (drilled) board->step_sheet_for_verification(selected.duration+.125);
        if (board->sheet_status(cutter)->stage != "laser" || board->fabrication_output_ready(index))
            throw std::runtime_error("The cutter released a panel before laser cutting");
        board->step_sheet_for_verification(selected.duration+.125);
        scene.move_doors(0.);
        press_sheet(cutter,"start");
        if (board->sheet_status(cutter)->started != 1. || board->sheet_status(cutter)->completed != 1. ||
            !board->fabrication_output_ready(index) || std::abs(scene.walking().poses.at(panel.pose)[13]) > 1e-8)
            throw std::runtime_error("The cutter did not release exactly one finished panel mesh");
        collect_output(index);
        report << "Sheet cutter selected, " << (drilled ? "drilled and cut " : "cut ") << panel.label
               << ", consumed its own sheet, and handed its finished mesh to inventory.\n";
    };
    report
        << "House Map Server inventory picked up " << driver->identity
        << ", selected hotbar slot 1 and removed " << scene.inventory_parts[*screw].identity
        << " into slot " << screw_slot+1 << ". Before equipping, the same removal was refused.\n";
    const auto chassis = serviceable;
    if (!scene.inventory_workbench || chassis == scene.inventory_parts.end()) return;
    const auto workpiece = std::find_if(scene.inventory_parts.begin(),scene.inventory_parts.end(),
        [](const auto& part) { return part.workpiece && (part.output_recipe.empty() || part.output_recipe == "fold"); });
    if (workpiece != scene.inventory_parts.end()) {
        const auto index = static_cast<std::size_t>(workpiece-scene.inventory_parts.begin());
        if (!workpiece->pickup_bin || !scene.inventory_workbench ||
            std::count_if(scene.placements.begin(),scene.placements.end(),[&](const auto& placement) {
                return placement.pose == workpiece->pose && placement.count;
            }) != 4)
            throw std::runtime_error("The sheet brake output has no formed cover mesh or pickup point");
        if (!workpiece->output_producer.empty()) {
            const auto brake = std::string_view(workpiece->output_producer).substr(0,workpiece->output_producer.rfind('/'));
            const auto setup = board->sheet_status(brake);
            if (!setup || setup->source.empty()) throw std::runtime_error("The brake has no cutter supply");
            const auto cutter = setup->source;
            for (int step = 0; step < 3 && board->sheet_status(cutter)->recipe != "cover"; ++step)
                press_sheet(cutter,"select");
            if (scene.walking().poses.at(workpiece->pose)[13] < 1000. ||
                board->fabrication_output_ready(index) || board->collect_fabricator_output(index))
                throw std::runtime_error("The cover was available before the sheet job");
            press_sheet(brake,"start");
            if (board->sheet_status(brake)->started) throw std::runtime_error("The brake took uncut stock");
            press_sheet(cutter,"start");
            for (int step = 0; step < 15; ++step) scene.move_doors(1./120.);
            press_sheet(cutter,"pause");
            const auto held = board->sheet_status(cutter).value();
            for (int step = 0; step < 60; ++step) scene.move_doors(1./120.);
            const auto paused = board->sheet_status(cutter).value();
            if (!held.held || paused.cursor != held.cursor || paused.elapsed_step != held.elapsed_step)
                throw std::runtime_error("The cutter moved while held at its faceplate");
            press_sheet(cutter,"pause");
            board->step_sheet_for_verification(held.duration+.125);
            if (board->sheet_status(cutter)->phase != 2 || board->sheet_status(cutter)->completed)
                throw std::runtime_error("The cutter released the drilled blank before laser cutting");
            press_sheet(brake,"start");
            if (board->sheet_status(brake)->started) throw std::runtime_error("The brake took a partially cut blank");
            board->step_sheet_for_verification(held.duration+.125);
            press_sheet(cutter,"start");
            if (board->sheet_status(cutter)->started != 1. || board->sheet_status(cutter)->completed != 1.)
                throw std::runtime_error("The cutter did not spend exactly the supplied sheet");
            press_sheet(brake,"start");
            if (board->sheet_status(brake)->started != 1. || board->collect_fabricator_output(index))
                throw std::runtime_error("Folding did not reserve the cut blank");
            board->step_sheet_for_verification(setup->duration+.125);
            scene.move_doors(0.);
            if (board->sheet_status(brake)->completed != 1. || !board->fabrication_output_ready(index) ||
                std::abs(scene.walking().poses.at(workpiece->pose)[13]) > 1e-8)
                throw std::runtime_error("The brake did not release the finished cover and its mesh");
            press_sheet(brake,"start");
            if (board->sheet_status(brake)->started != 1.)
                throw std::runtime_error("The brake loaded the same blank twice");
            report << "Sheet faceplates started one stocked job, held and resumed the spindle, ran laser cutting"
                      " and folding on the placed boards, then released the formed cover to its pickup tray.\n";
        }
        const auto& pickup = scene.inventory_parts[*workpiece->pickup_bin];
        aim_at(pickup,pickup.normal*.54+Vec{0.,.48,0.});
        if (!scene.aimed_fabricator_output() || scene.aimed_inventory_part() != workpiece->pickup_bin ||
            !board->fabrication_output_ready(index) || scene.use_inventory_part(true) ||
            board->use_inventory_part(*workpiece->pickup_bin))
            throw std::runtime_error("Cannot reach the cover at the sheet brake");
        {
            RackPage output_page(scene);
            output_page.key(SDL_SCANCODE_RETURN);
        }
        if (!board->inventory_carried_here(index) || scene.walking().poses.at(workpiece->pose)[13] < 1000. ||
            !board->equip_inventory_item(index))
            throw std::runtime_error("Sheet workpiece pickup did not carry its actual mesh");
        aim_point(*scene.inventory_workbench,{-.34,.56,0.});
        if (!scene.place_inventory_part() || board->bench_inventory_part() != index ||
            board->fabrication_output_ready(index) || board->collect_fabricator_output(index))
            throw std::runtime_error("The finished cover did not transfer from inventory onto the workbench");
        const auto offset = *scene.inventory_workbench-workpiece->rest_origin;
        const auto& pose = scene.walking().poses.at(workpiece->pose);
        if (dot(offset-Vec{pose[12],pose[13],pose[14]},offset-Vec{pose[12],pose[13],pose[14]}) > 1e-8)
            throw std::runtime_error("The workpiece mesh stayed at the sheet brake");
        aim_at(*workpiece,{-.30,.46,0.});
        if (scene.aimed_inventory_part() != index || !scene.use_inventory_part() ||
            !board->inventory_carried_here(index) || board->bench_inventory_part())
            throw std::runtime_error("Cannot retrieve the same cover from the workbench");
        if (!board->equip_inventory_item(driver_index))
            throw std::runtime_error("Cannot re-equip the driver for rack service");
        report << "Sheet brake pickup moved " << workpiece->identity
               << " and its four mesh parts through inventory to the workbench and back.\n";
    }
    const auto chassis_index = static_cast<std::size_t>(chassis-scene.inventory_parts.begin());
    if (board->use_inventory_part(chassis_index) != -2)
        throw std::runtime_error("The inventory board let a connected rack machine move");
    bool removed_power = false;
    for (const auto i : chassis->release) {
        if (board->inventory_owners()[i]) continue;
        const auto& piece = scene.inventory_parts[i];
        for (const auto depth : {.52,.35,.24}) {
            aim_at(piece,piece.normal*depth);
            if (scene.aimed_inventory_part() == i) break;
        }
        if (scene.aimed_inventory_part() != i || !scene.use_inventory_part() || !board->inventory_owners()[i])
            throw std::runtime_error("Cannot release rack connection " + piece.identity);
        if (!piece.power_target.empty()) {
            if (board->tone_powered(piece.power_target))
                throw std::runtime_error("Disconnected signal generator still has power");
            removed_power = true;
        }
    }
    if (!removed_power) throw std::runtime_error("The rack transfer did not use its actual power connection");
    aim_at(*chassis,chassis->normal*.52);
    const auto aimed = scene.aimed_inventory_part();
    if (aimed != chassis_index)
        throw std::runtime_error("Cannot aim at the released rack machine; hit " +
                                 (aimed ? scene.inventory_parts[*aimed].identity : "no inventory part"));
    if (!scene.use_inventory_part() || !board->inventory_owners()[chassis_index])
        throw std::runtime_error("Released machine did not leave the rack: " + scene.inventory_feedback);
    const auto slots = board->inventory_slots();
    const auto position = std::find(slots.begin(),slots.end(),chassis_index+1);
    if (position == slots.end() || !board->select_inventory_slot(static_cast<int>(position-slots.begin()+1)))
        throw std::runtime_error("Carried machine did not have a usable hotbar slot");
    aim_point(*scene.inventory_workbench,{-.34,.56,0.});
    if (!scene.place_inventory_part() || board->bench_inventory_part() != chassis_index ||
        board->inventory_owners()[chassis_index])
        throw std::runtime_error("Could not set the carried chassis on the workbench");
    const auto placed = point(scene.walking().poses.at(chassis->pose),chassis->rest_origin);
    if (dot(placed-*scene.inventory_workbench,placed-*scene.inventory_workbench) > 1e-8)
        throw std::runtime_error("Workbench placed the wrong assembly transform");
    report << "Rack transfer rejected the connected machine, disconnected its leads and mounting screws, "
              "cut instrument power and transferred " << chassis->identity << " through the hotbar to its workbench.\n";
    const auto cover = std::find_if(scene.inventory_parts.begin(),scene.inventory_parts.end(),[&](const auto& part) {
        return part.cover && part.bench_parent == chassis_index;
    });
    if (cover == scene.inventory_parts.end() || cover->release.empty())
        throw std::runtime_error("The workbench tone generator has no serviceable cover");
    const auto cover_index = static_cast<std::size_t>(cover-scene.inventory_parts.begin());
    const auto seat = std::find_if(scene.inventory_parts.begin(),scene.inventory_parts.end(),[&](const auto& part) {
        return part.panel_cover == cover_index && !part.rear_board;
    });
    const auto seat_index = static_cast<std::size_t>(seat-scene.inventory_parts.begin());
    const auto rear = std::find_if(scene.inventory_parts.begin(),scene.inventory_parts.end(),[&](const auto& part) {
        return part.panel_cover == cover_index && part.rear_board;
    });
    for (const auto pcb : {seat,rear}) {
        if (pcb != scene.inventory_parts.end() && board->use_inventory_part(pcb-scene.inventory_parts.begin()) != -7)
            throw std::runtime_error("The enclosed " + pcb->label + " could be removed with the cover installed");
    }
    const auto bench_offset = placed-chassis->rest_origin;
    const auto aim_at_bench_part = [&](std::size_t i) {
        const auto& part = scene.inventory_parts.at(i);
        const Vec above = part.normal[1] > .5 ? Vec{-.26,.12,0.} : Vec{0.,.2,0.};
        for (const Vec reach : {part.normal*.48+above,part.normal*.30,part.normal*.68}) {
            aim_point(part.center+bench_offset,reach);
            if (scene.aimed_inventory_part() == i) return;
        }
        throw std::runtime_error("Cannot aim at workbench part " + part.identity);
    };
    aim_at_bench_part(cover_index);
    if (!scene.use_inventory_part() || board->inventory_owners()[cover_index] ||
        scene.inventory_feedback != "Remove the cover screws first")
        throw std::runtime_error("The cover released while still screwed down");
    if (!board->select_inventory_slot(1)) throw std::runtime_error("Cannot equip the bench driver");
    for (const auto i : cover->release) {
        aim_at_bench_part(i);
        if (!scene.use_inventory_part() || !board->inventory_carried_here(i))
            throw std::runtime_error("Cover screw did not enter inventory");
    }
    aim_at_bench_part(cover_index);
    if (!scene.use_inventory_part() || !board->inventory_carried_here(cover_index) ||
        (cover->booklet ? !scene.case_booklet_open(cover_index) : scene.walking().poses.at(cover->pose)[13] < 1000.) ||
        board->use_inventory_part(chassis_index) != -5)
        throw std::runtime_error("Cover pickup did not expose an otherwise stationary chassis");
    if (board->use_inventory_part(cover->release.front()) != -4)
        throw std::runtime_error("The inventory board fastened a missing cover");
    const auto service_pcb = [&](auto pcb) {
        if (pcb == scene.inventory_parts.end()) return;
        const auto index = static_cast<std::size_t>(pcb-scene.inventory_parts.begin());
        aim_at_bench_part(index);
        if (!scene.use_inventory_part() || board->installed_panel_boards()[index] ||
            !board->inventory_carried_here(index) || board->tone_panel_connected(pcb->machine_owner) != pcb->rear_board ||
            scene.walking().poses.at(pcb->pose)[13] < 1000.)
            throw std::runtime_error("Removing the " + pcb->label + " did not expose its own seat");
        const auto wrong = pcb->rear_board && seat_index < scene.inventory_parts.size() &&
            board->inventory_carried_here(seat_index) ? seat_index : cover_index;
        if (!board->equip_inventory_item(wrong) || board->use_inventory_part(index) != -8 ||
            !board->inventory_carried_here(wrong) || board->installed_panel_boards()[index])
            throw std::runtime_error("The " + pcb->label + " seat accepted an incompatible part");

        const auto output = std::find_if(scene.inventory_parts.begin(),scene.inventory_parts.end(),[&](const auto& part) {
            return part.output_item && part.fabrication_key == pcb->fabrication_key;
        });
        auto replacement = index;
        if (output != scene.inventory_parts.end()) {
            replacement = static_cast<std::size_t>(output-scene.inventory_parts.begin());
            collect_output(replacement);
        }
        if (!board->equip_inventory_item(replacement)) throw std::runtime_error("Could not equip the " + pcb->label);
        aim_at_bench_part(index);
        if (!scene.use_inventory_part() || board->installed_panel_boards()[index] != replacement+1 ||
            !board->tone_panel_connected(pcb->machine_owner) ||
            std::abs(scene.walking().poses.at(pcb->pose)[13]-bench_offset[1]) > 1e-5 ||
            (replacement != index && (!board->inventory_carried_here(index) || board->collect_fabricator_output(replacement))))
            throw std::runtime_error("The bench did not install the " + pcb->label + " at its matching seat");
        report << "Workbench removed and reseated the " << pcb->label << " at " << pcb->identity
               << ", rejecting an incompatible part";
        if (replacement != index) report << " and installing Fabricator output " << output->identity
                                        << " while the old PCB stayed in inventory";
        report << ".\n";
    };
    service_pcb(seat);
    service_pcb(rear);
    std::vector<std::size_t> cut_before_reassembly;
    std::optional<std::pair<std::size_t,std::size_t>> revised_rear;
    const auto install_draft = [&](auto pcb) {
        if (pcb == scene.inventory_parts.end() || !pcb->pcb_plate || !pcb->mount_variant ||
            pcb->mount_variant->revision == pcb->fabrication_key) return;
        const auto matches = [&](const auto& part) {
            return part.output_item && part.fabrication_key == pcb->mount_variant->revision;
        };
        auto alternate = std::find_if(scene.inventory_parts.begin(),scene.inventory_parts.end(),[&](const auto& part) {
            const auto index = static_cast<std::size_t>(&part-scene.inventory_parts.data());
            return part.pose < 0 && matches(part) && board->fabrication_output_ready(index);
        });
        if (alternate == scene.inventory_parts.end())
            alternate = std::find_if(scene.inventory_parts.begin(),scene.inventory_parts.end(),matches);
        if (alternate != scene.inventory_parts.end()) {
            const auto board_seat = static_cast<std::size_t>(pcb-scene.inventory_parts.begin());
            const auto pcb_index = static_cast<std::size_t>(alternate-scene.inventory_parts.begin());
            const auto plate_index = *pcb->pcb_plate;
            const auto& plate = scene.inventory_parts[plate_index];
            const auto cut = plate.mount_variant->plate;
            cut_before_reassembly.push_back(cut);
            const auto stock_board = static_cast<std::size_t>(board->installed_panel_boards()[board_seat]-1);
            cut_flat(cut);
            const auto& blank = scene.inventory_parts[cut];

            collect_output(pcb_index);
            const auto use_seat = [&](std::size_t index) {
                aim_at_bench_part(index);
                if (!scene.use_inventory_part()) throw std::runtime_error("Cannot service " + scene.inventory_parts[index].label);
            };
            const auto fit = [&](std::size_t index,std::size_t item) {
                if (!board->equip_inventory_item(item)) throw std::runtime_error("Cannot equip the part for its seat");
                use_seat(index);
                if (board->installed_panel_boards()[index] != item+1)
                    throw std::runtime_error("The plate and PCB did not accept their matching parts");
            };
            if (board->use_inventory_part(plate_index) != -10)
                throw std::runtime_error("The faceplate detached with its PCB still installed");
            use_seat(board_seat);
            use_seat(plate_index);
            if (!board->equip_inventory_item(pcb_index) || board->use_inventory_part(board_seat) != -9 ||
                !board->inventory_carried_here(pcb_index))
                throw std::runtime_error("The workbench allowed a PCB to mount without a faceplate");
            fit(plate_index,cut);
            if (!board->equip_inventory_item(stock_board) || board->use_inventory_part(board_seat) != -8 ||
                !board->inventory_carried_here(stock_board))
                throw std::runtime_error("The stock PCB fitted the revised plate");
            fit(board_seat,pcb_index);
            const auto& poses = scene.walking().poses;
            if (poses.at(plate.pose)[13] < 1000. || poses.at(pcb->pose)[13] < 1000. ||
                std::abs(poses.at(plate.mount_variant->pose)[13]-bench_offset[1]) > 1e-5 ||
                std::abs(poses.at(pcb->mount_variant->pose)[13]-bench_offset[1]) > 1e-5 ||
                board->fabrication_output_ready(cut) || board->fabrication_output_ready(pcb_index))
                throw std::runtime_error("The revised components did not take over the mounted geometry");
            for (const auto& fitting : plate.fittings) {
                const auto shifted = point(poses.at(fitting.pose),Vec{})-(bench_offset+fitting.offset);
                if (dot(shifted,shifted) > 1e-8) throw std::runtime_error("A fitting missed its edited bore");
            }
            report << "Workbench mounted the cut " << blank.output_recipe << " faceplate and its matching PCB " << alternate->identity
                   << ", moved its fittings, and rejected the stock PCB against the revised plate.\n";
            if (pcb->rear_board) {
                const auto prepared = std::any_of(chassis->release.begin(),chassis->release.end(),[&](auto index) {
                    const auto* route = scene.active_harness(scene.inventory_parts[index]);
                    return route && std::find(route->plates.begin(),route->plates.end(),std::pair{plate_index,true}) != route->plates.end();
                });
                if (prepared) revised_rear = {board_seat,pcb_index};
                else {
                    use_seat(board_seat);
                    use_seat(plate_index);
                    fit(plate_index,plate_index);
                    fit(board_seat,stock_board);
                }
            }
        }
    };
    install_draft(seat);
    install_draft(rear);
    std::optional<std::pair<std::size_t,std::size_t>> printed_seat;
    if (print_knob) {
        const auto knob = std::find_if(scene.inventory_parts.begin(),scene.inventory_parts.end(),[&](const auto& item) {
            return item.knob_mount && item.bench_parent == chassis_index && item.identity.ends_with(".knob_fine");
        });
        const auto carried_print = [&](std::string_view recipe) {
            const auto print = std::find_if(scene.inventory_parts.begin(),scene.inventory_parts.end(),[&](const auto& item) {
                return item.printed_from && scene.inventory_parts[*item.printed_from].output_recipe == recipe &&
                    board->inventory_carried_here(&item-scene.inventory_parts.data());
            });
            if (print == scene.inventory_parts.end()) throw std::runtime_error("Missing carried print " + std::string(recipe));
            return static_cast<std::size_t>(print-scene.inventory_parts.begin());
        };
        if (knob == scene.inventory_parts.end()) throw std::runtime_error("The fine control has no authored shaft seat");
        const auto index = static_cast<std::size_t>(knob-scene.inventory_parts.begin());
        const auto& mount = *knob->knob_mount;
        const auto printed = carried_print("knob"), bracket = carried_print("bracket");
        const auto& poses = scene.walking().poses;
        const auto center = mount.fitting ? point(poses.at(mount.fitting),knob->center) : knob->center+bench_offset;
        aim_point(center,knob->normal*.49);
        if (scene.aimed_inventory_part() != index || !scene.use_inventory_part() ||
            board->installed_panel_boards()[index] || !board->inventory_carried_here(index))
            throw std::runtime_error("Cannot remove the original fine knob at the workbench");
        if (!board->equip_inventory_item(bracket) || !scene.use_inventory_part() ||
            board->installed_panel_boards()[index] || !board->inventory_carried_here(bracket))
            throw std::runtime_error("The D shaft accepted an incompatible printed bracket");
        if (!board->equip_inventory_item(printed) || !scene.use_inventory_part() ||
            board->installed_panel_boards()[index] != printed+1 || board->inventory_carried_here(printed) ||
            !board->inventory_carried_here(index) || poses.at(mount.cap)[13] >= 1000. || poses.at(knob->pose)[13] < 1000. ||
            board->use_inventory_part(mount.board) != -13)
            throw std::runtime_error("The compatible print did not seat on its routed front PCB's D shaft");
        printed_seat = {index,printed};
        report << "The workbench transferred " << scene.inventory_parts[printed].identity
               << " onto the fine control's D shaft after its faceplate and PCB were fitted. The bracket was refused.\n";
    }
    if (!cut_before_reassembly.empty()) {
        const auto& output = scene.inventory_parts[cut_before_reassembly.front()];
        const auto cutter = std::string_view(output.output_producer).substr(0,output.output_producer.rfind('/'));
        for (int step = 0; step < 3 && board->sheet_status(cutter)->recipe != "cover"; ++step)
            press_sheet(cutter,"select");
    }
    const bool formed = workpiece != scene.inventory_parts.end();
    const auto installed_cover = formed ? static_cast<std::size_t>(workpiece-scene.inventory_parts.begin()) : cover_index;
    if (formed) {
        if (!cover->mount_variant || cover->mount_variant->plate != installed_cover)
            throw std::runtime_error("The brake's formed cover has no matching case seat");
        if (!board->equip_inventory_item(driver_index) || board->use_inventory_part(cover_index) != -8)
            throw std::runtime_error("The cover seat accepted the driver");
    }
    if (!board->equip_inventory_item(installed_cover))
        throw std::runtime_error("The case cover is missing from inventory");
    aim_at_bench_part(cover_index);
    const auto cover_pose = formed ? cover->mount_variant->pose : cover->pose;
    if (!scene.use_inventory_part() || board->installed_panel_boards()[cover_index] != installed_cover+1 ||
        board->inventory_carried_here(installed_cover) ||
        std::abs(scene.walking().poses.at(cover_pose)[13]-bench_offset[1]) > 1e-5 ||
        (formed && (!board->inventory_carried_here(cover_index) || board->fabrication_output_ready(installed_cover))))
        throw std::runtime_error("Cover installation did not restore the case geometry");
    if (!board->select_inventory_slot(1)) throw std::runtime_error("Cannot equip the reassembly driver");
    for (const auto i : cover->release) {
        aim_at_bench_part(i);
        if (!scene.use_inventory_part() || board->inventory_owners()[i])
            throw std::runtime_error("Cover screw did not return to its installed seat");
    }
    report << "Workbench case service removed and reinstalled the actual cover and " << cover->release.size()
           << " screws through the House Map Server inventory board.\n";

    const auto worker = std::find_if(scene.inventory_parts.begin(),scene.inventory_parts.end(),[](const auto& part) {
        return part.chassis && part.identity.ends_with("/gpu_worker_0/gpu_worker_0.front_panel");
    });
    if (worker == scene.inventory_parts.end()) return;
    const auto worker_index = static_cast<std::size_t>(worker-scene.inventory_parts.begin());
    const auto chassis_face = point(scene.walking().poses.at(chassis->pose),chassis->center);
    const auto right = unit(cross({0.,1.,0.},chassis->normal))*chassis->chassis_half[0];
    const auto up = cross(chassis->normal,unit(right))*chassis->chassis_half[1];
    for (const auto& offset : {Vec{},right*.65+up*.38,right*-.65+up*.38,right*.65-up*.38,right*-.65-up*.38}) {
        aim_point(chassis_face+offset,chassis->normal*.50);
        if (scene.aimed_inventory_part() == chassis_index) break;
    }
    if (scene.aimed_inventory_part() != chassis_index)
        throw std::runtime_error("Cannot aim at the reassembled workbench chassis clear of its controls");
    if (!scene.use_inventory_part() || !board->inventory_carried_here(chassis_index))
        throw std::runtime_error("Reassembled chassis did not leave the workbench: " + scene.inventory_feedback);
    const auto return_slots = board->inventory_slots();
    const auto return_slot = std::find(return_slots.begin(),return_slots.end(),chassis_index+1);
    if (return_slot == return_slots.end() ||
        !board->select_inventory_slot(static_cast<int>(return_slot-return_slots.begin()+1)))
        throw std::runtime_error("Cannot equip the reassembled instrument");
    aim_point(chassis->center,chassis->normal*.55);
    if (scene.aimed_inventory_part() != chassis_index || !scene.use_inventory_part() ||
        board->inventory_owners()[chassis_index] || scene.walking().poses.at(chassis->pose) != identity)
        throw std::runtime_error("The reassembled instrument did not seat in its original rack slot");
    if (!board->select_inventory_slot(1)) throw std::runtime_error("Cannot equip the rack driver");
    if (board->installed_panel_boards()[cover_index] != installed_cover+1 || scene.walking().poses.at(cover_pose) != identity)
        throw std::runtime_error("The case cover did not stay on the instrument while re-racking");
    if (formed) report << "Re-racked the instrument with formed cover " << workpiece->identity << " revision "
                       << workpiece->fabrication_key << " and retained the original cover in Living Map inventory.\n";
    if (printed_seat && board->installed_panel_boards()[printed_seat->first] != printed_seat->second+1)
        throw std::runtime_error("The printed knob did not stay installed while re-racking the instrument");
    int changed_leads = 0;
    for (const auto i : chassis->release) {
        const auto& piece = scene.inventory_parts[i];
        const auto* reroute = scene.active_harness(piece);
        for (const double reach : {.52,.35,.24}) {
            if (!reroute) aim_point(piece.center,piece.normal*reach);
            if (!reroute && scene.aimed_inventory_part() == i) break;
            for (const auto& grip : reroute ? reroute->grips : piece.grips) {
                aim_point(grip.center,grip.normal*reach);
                if (scene.aimed_inventory_part() == i) break;
            }
            if (scene.aimed_inventory_part() == i) break;
        }
        if (scene.aimed_inventory_part() != i || !scene.use_inventory_part() || board->inventory_owners()[i])
            throw std::runtime_error("Cannot reattach rack connection " + piece.identity);
        if (reroute) {
            if (scene.walking().poses.at(reroute->pose) != identity || scene.walking().poses.at(piece.pose)[13] < 1000.)
                throw std::runtime_error("The rear harness did not switch its jacket and plugs as one lead");
            ++changed_leads;
            report << "Reconnected " << piece.identity << " on the rerouted rear plug and cable pose.\n";
        }
        if (!piece.power_target.empty() && !board->tone_powered(piece.power_target))
            throw std::runtime_error("Reconnecting the instrument did not restore its power");
    }
    if (revised_rear) {
        const auto [index,pcb] = *revised_rear;
        const auto& seat = scene.inventory_parts[index];
        if (!changed_leads || board->installed_panel_boards()[index] != pcb+1 ||
            board->installed_panel_boards()[*seat.pcb_plate] != seat.mount_variant->plate+1)
            throw std::runtime_error("Rear reconnection disturbed the fitted PCB or its faceplate");
        report << "The revised rear faceplate and PCB stayed installed through harness reconnection.\n";
    }
    if (seat != scene.inventory_parts.end()) {
        const auto before = board->tone_frequency(seat->machine_owner);
        if (!before || !board->tone_panel_connected(seat->machine_owner) ||
            !board->tone_control(seat->machine_owner,"coarse",1) ||
            board->tone_frequency(seat->machine_owner) != *before+1.)
            throw std::runtime_error("The installed front PCB did not operate the repowered native tone board");
        if (seat->pcb_plate && seat->mount_variant &&
            board->installed_panel_boards()[*seat->pcb_plate] == seat->mount_variant->plate+1) {
            const auto& plate = scene.inventory_parts[*seat->pcb_plate];
            const auto fine = std::find_if(scene.face_controls.begin(),scene.face_controls.end(),[&](const auto& control) {
                return control.owner == seat->machine_owner && control.action == "fine" &&
                    std::any_of(plate.fittings.begin(),plate.fittings.end(),[&](const auto& fitting) {
                        return fitting.pose == control.pose;
                    });
            });
            if (fine != scene.face_controls.end()) {
                const auto center = point(scene.walking().poses.at(fine->pose),fine->center);
                const auto hz = board->tone_frequency(seat->machine_owner).value();
                aim_point(center,fine->normal*.50);
                if (scene.aimed_face_control() != &*fine || !scene.use_face_control(1) ||
                    std::abs(board->tone_frequency(seat->machine_owner).value()-hz-.01) > 1e-9)
                    throw std::runtime_error("The moved fine knob did not drive the repowered PCB");
                report << "The front draft stayed installed in the rack. Its " << (printed_seat ? "printed" : "moved")
                       << " fine knob changed native frequency by 0.01 Hz.\n";
            }
        }
    }
    report << "Rack reassembly reseated the instrument, restored its screws and cables, and repowered its tone board.\n";
    if (board->use_inventory_part(worker_index) != -2)
        throw std::runtime_error("Mounted GPU worker could leave before its connections were released");
    std::size_t fibers{};
    for (const auto i : worker->release) {
        const auto& piece = scene.inventory_parts[i];
        if (board->inventory_owners()[i]) continue;
        if (piece.label == "Optical fiber") ++fibers;
        for (const double reach : {.58,.33,.75}) {
            aim_at(piece,piece.normal*reach);
            if (scene.aimed_inventory_part() == i) break;
            for (const auto& grip : piece.grips) {
                aim_point(grip.center,grip.normal*reach);
                if (scene.aimed_inventory_part() == i) break;
            }
            if (scene.aimed_inventory_part() == i) break;
        }
        if (scene.aimed_inventory_part() != i || !scene.use_inventory_part() || !board->inventory_owners()[i])
            throw std::runtime_error("Cannot release GPU worker connection " + piece.identity);
    }
    if (!fibers) throw std::runtime_error("GPU worker rack service omitted its optical connections");
    aim_at(*worker,worker->normal*.50);
    if (scene.aimed_inventory_part() != worker_index || !scene.use_inventory_part() ||
        !board->inventory_carried_here(worker_index))
        throw std::runtime_error("GPU worker did not leave its open rack");
    const auto carrying = board->inventory_slots();
    const auto worker_slot = std::find(carrying.begin(),carrying.end(),worker_index+1);
    if (worker_slot == carrying.end() ||
        !board->select_inventory_slot(static_cast<int>(worker_slot-carrying.begin()+1)))
        throw std::runtime_error("GPU worker was displaced from the hotbar before bench transfer");
    aim_point(*scene.inventory_workbench,{-.34,.56,0.});
    if (!scene.place_inventory_part() || board->bench_inventory_part() != worker_index)
        throw std::runtime_error("GPU worker did not fit the same workbench");
    const auto assemblies = std::count_if(scene.inventory_parts.begin(),scene.inventory_parts.end(),
                                          [](const auto& part) { return part.chassis; });
    report << "Rack service generated " << assemblies << " mounted units. The open-rack GPU worker "
           << "used the same removal and workbench path, including " << fibers << " seated optical fibers.\n";

    for (const std::string_view recipe : {"front","rear"}) {
        const auto panel = std::find_if(scene.inventory_parts.begin(),scene.inventory_parts.end(),[&](const auto& part) {
            return part.workpiece && part.output_recipe == recipe;
        });
        if (panel == scene.inventory_parts.end()) continue;
        const auto index = static_cast<std::size_t>(panel-scene.inventory_parts.begin());
        if (std::find(cut_before_reassembly.begin(),cut_before_reassembly.end(),index) == cut_before_reassembly.end())
            cut_flat(index);
        if (workpiece != scene.inventory_parts.end() && !workpiece->output_producer.empty()) {
            const auto brake = std::string_view(workpiece->output_producer).substr(0,workpiece->output_producer.rfind('/'));
            press_sheet(brake,"start");
            if (board->sheet_status(brake)->started != 1.)
                throw std::runtime_error("The brake accepted a flat panel as a cover blank");
        }
    }

}

// Verification only: post a Fabricator Server request and run ordinary frames until it answers.
std::string await_stock_for_verification(MapMachine& map, const std::string& request) {
    return map.await_server_for_verification([&](MapMachine::Reply then) { map.stock_command(request,std::move(then)); });
}

// Verification only: run ordinary frames until a page's posted request has been answered.
void await_page_for_verification(MapMachine& map, const StockPage& page) {
    for (int frame = 0; frame < 120*60 && page.feedback() == StockPage::pending; ++frame) map.idle(1./120.);
    if (page.feedback() == StockPage::pending) throw std::runtime_error("The Fabricator Server did not answer the stock page");
}

void verify_notebook(Scene& scene, const std::filesystem::path& receipt) {
    auto* map = scene.map_machine.get();
    if (!map || !map->has_notebook()) return;
    for (const auto& part : scene.inventory_parts)
        if (part.output_item && part.programmer_socket && scene.walking().poses.at(part.pose)[13] < 1000.)
            throw std::runtime_error("An unused Programmer socket displayed a chip");
    if (!scene.workbench_notebook) throw std::runtime_error("The packaged notebook has no workbench placement");
    const auto aim = [&](Vec center, Vec offset) {
        const auto& walk = scene.walking();
        const auto direction = unit(offset*-1.);
        scene.place_for_verification(center+offset);
        scene.look((std::atan2(direction[2],direction[0])-walk.yaw)/walk.sensitivity,
                   (walk.pitch-std::asin(direction[1]))/walk.sensitivity);
    };
    aim(*scene.workbench_notebook,{-.34,.56,0.});
    if (!scene.aimed_notebook()) throw std::runtime_error("Cannot reach the workbench notebook");
    const auto source = map->notebook_source();
    NotebookPage page(*map);
    SDL_KeyboardEvent chord{};
    chord.mod = SDL_KMOD_CTRL;
    chord.scancode = SDL_SCANCODE_A;
    page.key(chord);
    const std::string marker = "\n# Sent from the workbench notebook.\n";
    page.insert(source.ends_with(marker) ? source : source+marker);
    chord.scancode = SDL_SCANCODE_S;
    page.key(chord);
    if (!map->notebook_source().ends_with(marker)) throw std::runtime_error("The notebook edit did not reach the drive");
    const auto program = std::find_if(scene.face_controls.begin(),scene.face_controls.end(),[&](const auto& contact) {
        return contact.action == "go" && map->programmer_owner(contact.owner);
    });
    if (program == scene.face_controls.end()) throw std::runtime_error("The Programmer has no wired PROGRAM button");
    const auto& pose = scene.walking().poses.at(program->pose);
    aim(point(pose,program->center),unit(direction(pose,program->normal))*.63);
    const auto count = [&] { return std::stoi(await_stock_for_verification(*map,"count programmable-blank")); };
    const auto press = [&] {
        if (scene.aimed_face_control() != &*program || !scene.use_face_control() ||
            !scene.inventory_feedback.starts_with("Blank IC seated."))
            throw std::runtime_error("The mapped PROGRAM button did not seat a target: "+scene.inventory_feedback);
    };
    const auto wait = [&] {
        const auto deadline = std::chrono::steady_clock::now()+std::chrono::seconds(110);
        for (;;) {
            map->idle(1./60.);
            const auto status = map->notebook_status();
            if (status.starts_with("Chip adopted") || status.starts_with("Job ")) {
                scene.move_doors(0.);
                return status;
            }
            if (status.starts_with("Chip Programmer stock:") || std::chrono::steady_clock::now() >= deadline)
                throw std::runtime_error("Workbench chip compilation did not settle: "+status);
            std::this_thread::sleep_for(std::chrono::milliseconds(16));
        }
    };
    const auto before = count();
    press();
    if (count() != before-1) throw std::runtime_error("The running Programmer did not reserve one blank IC");
    const auto adopted = wait();
    if (!adopted.starts_with("Chip adopted") || count() != before-1)
        throw std::runtime_error("The adopted program did not use exactly one IC: "+adopted);

    const auto saved = map->notebook_source();
    map->save_notebook("def envelope_row(:\n");
    try { press(); }
    catch (...) { map->save_notebook(saved); throw; }
    map->save_notebook(saved);
    if (count() != before-2) throw std::runtime_error("The refused program did not start with a seated IC");
    const auto refused = wait();
    if (!refused.starts_with("Job ") || count() != before-1)
        throw std::runtime_error("The refused program did not return its blank IC: "+refused);
    std::ofstream report(receipt,std::ios::app);
    report << "Workbench notebook saved an edit to the Fabricator drive. The physical PROGRAM button "
              "submitted the saved chip to the placed compiler. " << adopted << ".\n";
    report << "The Programmer's hopper supplied one IC for the adopted chip and recovered the blank after "
           << refused << '\n';
    for (std::size_t i = 1; i < map->notebook_count(); ++i) {
        chord.scancode = SDL_SCANCODE_PAGEDOWN;
        page.key(chord);
        if (map->math_notebook()) break;
        if (map->notebook_board().empty()) throw std::runtime_error("The next notebook has no placed board");
        const auto board_source = map->notebook_source();
        if (board_source == saved) throw std::runtime_error("Board selection reused the envelope document");
        chord.scancode = SDL_SCANCODE_A;
        page.key(chord);
        page.insert(board_source.ends_with(marker) ? board_source : board_source+marker);
        chord.scancode = SDL_SCANCODE_S;
        page.key(chord);
        if (!map->notebook_source().ends_with(marker)) throw std::runtime_error("The board notebook did not save");
        const auto blank = count();
        press();
        const auto result = wait();
        if (!result.starts_with("Chip adopted") || count() != blank-1)
            throw std::runtime_error("Programming " + std::string(map->notebook_label()) + " failed: " + result);
        report << "Workbench selected " << map->notebook_label() << " on " << map->notebook_board()
               << ", saved its own source, and used its compiler request on the physical PROGRAM button. " << result << ".\n";
    }
    if (map->notebook_count() > 1) {
        chord.scancode = SDL_SCANCODE_PAGEDOWN;
        page.key(chord);
        if (!map->notebook_board().empty() || map->notebook_source() != saved)
            throw std::runtime_error("Switching board notebooks changed the envelope document");
    }
}

void verify_math_workbench(Scene& scene,const std::filesystem::path& receipt) {
    auto& map = *scene.map_machine;
    if (!scene.workbench_notebook) throw std::runtime_error("Missing Workbench notebook");
    const auto target = *scene.workbench_notebook;
    const Vec offset{-.34,.56,0.};
    scene.place_for_verification(target+offset);
    const auto forward = unit(offset*-1.);
    const auto& world = scene.walking();
    scene.look((std::atan2(forward[2],forward[0])-world.yaw)/world.sensitivity,
               (world.pitch-std::asin(forward[1]))/world.sensitivity);
    if (!scene.aimed_notebook()) throw std::runtime_error("Cannot aim at the Workbench notebook");
    for (std::size_t i = 0; i < map.notebook_count() && !map.math_notebook(); ++i) map.cycle_notebook(-1);
    if (!map.math_notebook()) throw std::runtime_error("Missing math chip design notebook");
    NotebookPage page(map);
    SDL_KeyboardEvent edit{};
    edit.mod = SDL_KMOD_CTRL;
    edit.scancode = SDL_SCANCODE_A;
    page.key(edit);
    page.insert("# chip: bench_gain\n# input: samples f64 4\n# input: amount f64 4\n# output: scaled f64 4\n\n"
                "def bench_gain(samples, amount):\n    return samples * amount\n");
    const auto press = [&](float x) { page.click(x*.94f+30.72f,641*.94f+21.6f,1024,720); };
    press(290);
    const auto deadline = std::chrono::steady_clock::now()+std::chrono::seconds(110);
    std::string mapping;
    do {
        map.idle(1./60.);
        scene.move_doors(0.);
        mapping = map.math_notebook_mapping();
        if (!mapping.empty()) break;
        const auto status = map.notebook_status();
        if (status == "Ready" || status.starts_with("Job ") || status.starts_with("Chip adopted") ||
            std::chrono::steady_clock::now() >= deadline)
            throw std::runtime_error("The math chip did not lower: "+status);
        std::this_thread::sleep_for(std::chrono::milliseconds(16));
    } while (true);
    if (!mapping.starts_with("LLVM bench_gain") || mapping.find("OUTPUT scaled") == std::string::npos ||
        mapping.find("buffer 2") == std::string::npos)
        throw std::runtime_error("The Workbench did not report the mapped native buffers: "+mapping);
    const auto count = map.fabricator_completed();
    press(670);
    for (int i = 0; i < 300 && map.fabricator_completed() == count; ++i) {
        map.step_fabricator_for_verification(15.);
        scene.move_doors(0.);
    }
    const auto output = std::find_if(scene.inventory_parts.begin(),scene.inventory_parts.end(),[](const auto& part) {
        return part.output_item && part.label.starts_with("bench_gain-");
    });
    if (map.fabricator_completed() != count+1 || output == scene.inventory_parts.end())
        throw std::runtime_error("The math board did not reach the Fabricator drawer: "+map.fabricator_status());
    std::ofstream(receipt) << "Edited a pure math chip at the Workbench, lowered it through the placed Programmer, "
                             "read the LLVM mapping and queued the board with the Fabricate Card button. "
                             "The etcher and assembler delivered " << output->label << " to the Fabricator drawer.\n"
                          << mapping;
}

void verify_fabricator_terminal(Scene& scene,const std::filesystem::path& receipt) {
    auto& map = *scene.map_machine;
    if (!scene.fabricator_terminal || !map.printer_wifi_associated())
        throw std::runtime_error("The Fabricator terminal did not reach the bench printer through the paired cards");
    const auto console = await_stock_for_verification(map,"console jobs");
    if (console.empty()) throw std::runtime_error("The Fabricator terminal did not read the job spooler");
    std::ostringstream attach;
    attach << "printer attach " << std::quoted(scene.folder.generic_string());
    if (!await_stock_for_verification(map,attach.str()).starts_with("OK ")) throw std::runtime_error("The terminal did not attach its mesh library");
    const auto listing = await_stock_for_verification(map,"printer list machines 0 \"\"");
    if (listing.find('"') == std::string::npos) throw std::runtime_error("The terminal listed no machine meshes");
    const auto preview = await_stock_for_verification(map,"printer preview machines 0");
    if (preview.size() != 287 || preview.find('#') == std::string::npos)
        throw std::runtime_error("The terminal did not render a machine mesh thumbnail");
    const auto started = map.await_server_for_verification([&](auto then) { map.print_preset("knob",then); });
    if (!started.starts_with("Printing")) throw std::runtime_error("The terminal preset did not start: "+started);
    map.step_sheet_for_verification(1800.);
    scene.move_doors(0.);
    const auto* drive = std::getenv("NODUS_PROGRAMMER_DISK");
    if (!drive) throw std::runtime_error("The terminal has no server disk");
    const auto files = std::filesystem::u8path(drive)/"workbench"/"print-files";
    std::ofstream(files/"check-block.obj") <<
        "v 0 0 0\nv .008 0 0\nv .008 0 .008\nv 0 0 .008\n"
        "v 0 .004 0\nv .008 .004 0\nv .008 .004 .008\nv 0 .004 .008\n"
        "f 1 2 3 4\nf 8 7 6 5\nf 2 1 5 6\nf 3 2 6 7\nf 4 3 7 8\nf 1 4 8 5\n";
    if (await_stock_for_verification(map,"printer list disk 0 check").find("check-block.obj") == std::string::npos ||
        !map.await_server_for_verification([&](MapMachine::Reply then) {
            scene.print_mesh("disk","check-block.obj",std::move(then));
        }).starts_with("Printing"))
        throw std::runtime_error("The selected mesh did not start on the physical printer");
    for (int i = 0; i < 60; ++i) {
        map.step_sheet_for_verification(10.);
        scene.move_doors(0.);
        if (std::ranges::any_of(scene.inventory_parts,[](const auto& part) {
            return part.output_item && !part.print_template && part.label == "check-block";
        })) {
            std::ofstream(receipt,std::ios::app) << "Fabricator terminal listed the job spooler and a machine mesh preview. "
                "The paired radio cards started a preset and a disk OBJ on the placed Kpath board. "
                "The sliced OBJ reached the printed parts tray.\n";
            return;
        }
    }
    throw std::runtime_error("The custom print did not reach the tray");
}

void verify_office_paper_printer(Window& window,Scene& scene,const std::filesystem::path& receipt) {
    const auto sheet = std::ranges::find(scene.paper_sheets,true,&Scene::PaperSheet::construction);
    if (sheet == scene.paper_sheets.end())
        throw std::runtime_error("The office printer has no construction schematic");
    FabricatorTerminalPage terminal(scene,true);
    terminal.text("sheet "+std::to_string(sheet-scene.paper_sheets.begin()+1));
    SDL_KeyboardEvent enter{};
    enter.scancode = SDL_SCANCODE_RETURN;
    const auto index = scene.inventory_parts.size();
    terminal.key(enter);
    if (scene.inventory_parts.size()!=index+1 || scene.inventory_parts.back().paper_document!=sheet->document ||
        !scene.inventory_parts.back().pickup_bin || !scene.map_machine->fabrication_output_ready(index))
        throw std::runtime_error("The office laser did not release the selected paper schematic");
    const auto& tray = scene.inventory_parts.at(*scene.inventory_parts.back().pickup_bin);
    const auto offset = tray.normal*.52+Vec{0.,.38,0.};
    const auto tray_direction = unit(offset*-1.);
    scene.place_for_verification(tray.center+offset);
    const auto& walk = scene.walking();
    scene.look((std::atan2(tray_direction[2],tray_direction[0])-walk.yaw)/walk.sensitivity,
               (walk.pitch-std::asin(tray_direction[1]))/walk.sensitivity);
    if (!scene.take_fabricator_output(index) || !scene.map_machine->equip_inventory_item(index) ||
        !scene.map_machine->inventory_carried_here(index) || scene.take_fabricator_output(index))
        throw std::runtime_error("The office paper did not transfer exactly once to Living Map inventory");
    if (ConstructionGhost::selected(scene) != &*sheet)
        throw std::runtime_error("The equipped wall sheet did not select its placement preview");
    const Vec target{28.89,3.,1.65};
    const Vec offset_to_eye{-1.1,1.65,0.};
    scene.resume_after_wall_press(target+offset_to_eye,unit(offset_to_eye*-1.));
    if (!scene.construction_preview(sheet-scene.paper_sheets.begin()))
        throw std::runtime_error("Cannot aim the construction sheet at the clear garage floor");
    const auto& world = scene.walking();
    int width{},height{};
    if (!SDL_GetWindowSizeInPixels(window.window,&width,&height) || width<1 || height<1)
        throw std::runtime_error("No display surface for the construction preview");
    glClearColor(0,0,0,1);
    glClear(GL_COLOR_BUFFER_BIT);
    const auto background = read_camera(width,height,{});
    ConstructionGhost ghost;
    ghost.present(scene,*sheet,width,height);
    if (read_camera(width,height,{})==background)
        throw std::runtime_error("The equipped wall sheet did not draw a placement preview");
    std::ofstream(receipt) << "The Fabricator terminal sent " << sheet->label
                           << " through the Wi-Fi bridge and office laser board. The sheet was collected "
                              "from the office tray, equipped in Living Map inventory, and selected its "
                              "visible placement preview on the floor.\n";
    if (const auto* door = scene.paper_service_door()) {
        auto& printer = *scene.map_machine;
        using Result = MapMachine::PaperResult;
        const auto order = std::int64_t(sheet-scene.paper_sheets.begin()+1);
        // Verification runs ordinary game frames until the printer answers.
        const auto paper = [&](std::int64_t request) {
            std::optional<Result> answer;
            printer.office_paper_request(request,false,[&](Result reply) { answer = reply; });
            for (int frame=0; !answer && frame<2400; ++frame) printer.idle(1./120.);
            return answer.value_or(Result::offline);
        };
        const auto print_sheet = [&](std::size_t number) {
            return printer.await_server_for_verification([&](auto then) { scene.print_paper_sheet(number,then); });
        };
        auto result = Result::printed;
        for (int attempt=0; attempt<300 && result==Result::printed; ++attempt) result = paper(order);
        if (result != Result::jammed || !printer.office_paper_jammed() || paper(-1) != Result::jammed)
            throw std::runtime_error("The separator pad did not jam with its printer door interlock");
        const auto aim = [&](const Vec& target,const Vec& distance) {
            const auto direction = unit(distance*-1.);
            scene.place_for_verification(target+distance);
            scene.look((std::atan2(direction[2],direction[0])-world.yaw)/world.sensitivity,
                       (world.pitch-std::asin(direction[1]))/world.sensitivity);
        };
        const auto distance = door->normal*.58+Vec{0.,.22,0.};
        aim(door->threshold,distance);
        if (scene.service_paper_printer() || scene.use_and_wait() != door)
            throw std::runtime_error("The normal use action did not open the printer service door");
        for (int step=0; step<30; ++step) scene.move_doors(.05);
        if (!scene.service_paper_printer() || printer.office_paper_jammed() ||
            !print_sheet(std::size_t(order)).starts_with("Close the printer door"))
            throw std::runtime_error("The open paper path did not clear the jam and inhibit printing");
        aim(point(world.poses.at(door->pose),door->threshold),direction(world.poses.at(door->pose),door->normal)*.58);
        if (scene.use_and_wait() != door) throw std::runtime_error("Could not close the printer service door");
        for (int step=0; step<30; ++step) scene.move_doors(.05);
        if (!print_sheet(std::size_t(order)).starts_with("Printed "))
            throw std::runtime_error("Printing did not resume after the door latched");
        std::ofstream(receipt,std::ios::app) << "The worn separator jammed. The closed printer rejected recovery. "
            "The Use action opened the door and cleared the jam from the exposed paper path. "
            "Printing resumed after closing the door.\n";
    }
}

void verify_programmer_pickup(Scene& scene, const std::filesystem::path& receipt) {
    auto* map = scene.map_machine.get();
    if (!map || !map->has_notebook()) return;
    const auto sockets = std::count_if(scene.inventory_parts.begin(),scene.inventory_parts.end(),[](const auto& part) {
        return part.output_item && part.programmer_socket;
    });
    if (!sockets) return;
    std::ofstream report(receipt,std::ios::app);
    std::size_t collected{};
    for (const auto& profile : scene.inventory_parts) {
        if (!profile.output_item || !profile.programmer_socket) continue;
        const auto item = map->programmed_chip_in_socket(profile.programmer_socket);
        const auto& pose = scene.walking().poses.at(profile.pose);
        if (!item) {
            if (pose[13] < 1000.) throw std::runtime_error("An empty target socket displayed a chip");
            continue;
        }
        const auto* product = map->programmed_chip(*item);
        if (!product || !std::filesystem::is_regular_file(product->receipt) || !profile.pickup_bin || pose[13] > 1000.)
            throw std::runtime_error("The adopted chip did not appear with its compiler product");
        const auto& bin = scene.inventory_parts.at(*profile.pickup_bin);
        const auto forward = bin.normal*-1.;
        scene.place_for_verification(bin.center+bin.normal*.5);
        const auto& walk = scene.walking();
        scene.look((std::atan2(forward[2],forward[0])-walk.yaw)/walk.sensitivity,
                   (walk.pitch-std::asin(forward[1]))/walk.sensitivity);
        if (scene.aimed_inventory_part() != profile.pickup_bin || !scene.aimed_fabricator_output())
            throw std::runtime_error("Cannot reach the programmed chip in target " + std::to_string(profile.programmer_socket));
        RackPage pickup(scene);
        pickup.key(SDL_SCANCODE_RETURN);
        if (!map->inventory_carried_here(*item) || map->programmed_chip_in_socket(profile.programmer_socket) ||
            scene.walking().poses.at(profile.pose)[13] < 1000. || map->collect_fabricator_output(*item))
            throw std::runtime_error("The programmed chip did not transfer exactly once");
        ++collected;
        report << "Programmer target " << product->site << " transferred " << scene.inventory_parts[*item].identity
               << " with native receipt " << product->receipt.generic_string() << " to Living Map inventory.\n";
    }
    if (collected+1 != map->notebook_count()) throw std::runtime_error("The target sockets did not hold one chip per accepted job");
}

void verify_chip_installation(Scene& scene, const std::filesystem::path& receipt) {
    if (!scene.map_machine || !scene.inventory_workbench) return;
    auto& map = *scene.map_machine;
    const auto& parts = scene.inventory_parts;
    const auto seat = std::find_if(parts.begin(),parts.end(),[](const auto& part) { return part.chip_board.ends_with("/dimmer-pack.board"); });
    if (seat == parts.end()) return;
    const auto seat_index = static_cast<std::size_t>(seat-parts.begin());
    const auto chassis = *seat->bench_parent;
    const auto cover = *seat->panel_cover;
    const auto& chassis_part = parts.at(chassis);
    const auto driver = std::find_if(parts.begin(),parts.end(),[](const auto& part) { return part.tool; })-parts.begin();
    std::optional<std::size_t> chip, wrong;
    for (std::size_t i = 0; i < parts.size(); ++i) {
        const auto* product = map.programmed_chip(i);
        if (!product || !map.inventory_carried_here(i)) continue;
        if (product->board == seat->chip_board) chip = i;
        else wrong = i;
    }
    if (!chip || !wrong || map.dimmer_voltage(seat->chip_board,0))
        throw std::runtime_error("The dimmer needs a carried chip and an idle board before service");
    if (const auto previous = map.bench_inventory_part(); previous && map.use_inventory_part(*previous) != 1)
        throw std::runtime_error("Cannot clear the previous verification workpiece from the bench");
    const auto rack = seat->machine_owner.substr(0,seat->machine_owner.rfind('/'));
    const auto& doors = scene.walking().doors;
    const auto cabinet = std::find_if(doors.begin(),doors.end(),[&](const auto& door) {
        return door.cabinet_height > 0 && door.name.starts_with(rack);
    });
    if (cabinet != doors.end()) {
        scene.open_for_verification(cabinet-doors.begin());
        for (int i = 0; i < 140; ++i) scene.move_doors(1./120.);
    }
    const auto aim = [&](Vec center,Vec offset) {
        const auto forward = unit(offset*-1.);
        scene.place_for_verification(center+offset);
        const auto& walk = scene.walking();
        scene.look((std::atan2(forward[2],forward[0])-walk.yaw)/walk.sensitivity,
                   (walk.pitch-std::asin(forward[1]))/walk.sensitivity);
    };
    const auto service = [&](std::size_t index, Vec shift = {}) {
        const auto& part = parts.at(index);
        if (shift != Vec{}) {
            const auto above = part.normal[1] > .5 ? Vec{-.26,.12,0.} : Vec{0.,.2,0.};
            for (const auto& reach : {part.normal*.48+above,part.normal*.30,
                                     part.normal*.48+above+Vec{-.20,0.,0.},part.normal*.48+above+Vec{.20,0.,0.}}) {
                aim(part.center+shift,reach);
                if (scene.aimed_inventory_part() == index) return scene.use_inventory_part();
            }
        }
        for (const double distance : {.50,.34,.68}) {
            aim(part.center+shift,part.normal*distance);
            if (scene.aimed_inventory_part() == index) return scene.use_inventory_part();
            for (const auto& grip : part.grips) {
                aim(grip.center+shift,grip.normal*distance);
                if (scene.aimed_inventory_part() == index) return scene.use_inventory_part();
            }
        }
        throw std::runtime_error("Cannot service the dimmer part " + part.identity);
    };
    if (!map.equip_inventory_item(driver)) throw std::runtime_error("The dimmer needs the equipped driver");
    for (const auto index : chassis_part.release)
        if (!service(index) || !map.inventory_carried_here(index)) throw std::runtime_error("Dimmer rack disconnection failed");
    if (!service(chassis) || !map.inventory_carried_here(chassis) || !map.equip_inventory_item(chassis))
        throw std::runtime_error("The dimmer did not leave its rack");
    aim(*scene.inventory_workbench,{-.34,.56,0.});
    if (!scene.place_inventory_part() || map.bench_inventory_part() != chassis || map.use_inventory_part(seat_index) != -7)
        throw std::runtime_error("The workbench did not enforce the dimmer's case cover");
    const auto shift = *scene.inventory_workbench-chassis_part.rest_origin;
    if (!map.equip_inventory_item(driver)) throw std::runtime_error("Cannot equip the dimmer case driver");
    for (const auto index : parts[cover].release)
        if (!service(index,shift) || !map.inventory_carried_here(index)) throw std::runtime_error("Dimmer cover screw stayed installed");
    if (!service(cover,shift) || !map.inventory_carried_here(cover)) throw std::runtime_error("Dimmer cover did not open");
    if (!map.equip_inventory_item(*wrong) || map.use_inventory_part(seat_index) != -8 || !map.inventory_carried_here(*wrong))
        throw std::runtime_error("The dimmer accepted a chip programmed for another board");
    if (!map.equip_inventory_item(*chip) || !service(seat_index,shift) ||
        map.installed_panel_boards()[seat_index] != *chip+1 || map.inventory_carried_here(*chip) ||
        scene.walking().poses.at(seat->pose)[13] > 1000. || map.dimmer_voltage(seat->chip_board,0))
        throw std::runtime_error("The dimmer's programmed chip did not seat on the unpowered bench");
    if (!map.equip_inventory_item(cover) || !service(cover,shift) || !map.equip_inventory_item(driver))
        throw std::runtime_error("Cannot reassemble the dimmer cover");
    for (const auto index : parts[cover].release)
        if (!service(index,shift) || map.inventory_owners()[index]) throw std::runtime_error("Dimmer cover screw did not return");
    if (!service(chassis,shift) || !map.equip_inventory_item(chassis) || !service(chassis) || map.inventory_owners()[chassis])
        throw std::runtime_error("The programmed dimmer did not return to its rack");
    if (!map.equip_inventory_item(driver)) throw std::runtime_error("Cannot equip the dimmer rack driver");
    for (const auto index : chassis_part.release)
        if (!service(index) || map.inventory_owners()[index]) throw std::runtime_error("Dimmer rack reconnection failed");
    scene.move_doors(1./120.);
    const auto before = map.dimmer_voltage(seat->chip_board,0);
    if (!before || *before <= 1.) throw std::runtime_error("The racked dimmer did not execute its installed chip");
    const auto fader = std::find_if(scene.face_controls.begin(),scene.face_controls.end(),[&](const auto& control) {
        return control.owner == seat->machine_owner && control.action == "ch_1_level";
    });
    if (fader == scene.face_controls.end()) throw std::runtime_error("The dimmer is missing its wired channel fader");
    aim(point(scene.walking().poses.at(fader->pose),fader->center),fader->normal*.54);
    if (scene.aimed_face_control() != &*fader || !scene.use_face_control(-4))
        throw std::runtime_error("The installed dimmer chip did not receive its mapped fader input");
    scene.move_doors(1./120.);
    const auto after = map.dimmer_voltage(seat->chip_board,0);
    if (!after || *after >= *before-1.) throw std::runtime_error("The native dimmer output did not follow its fader");
    std::ofstream(receipt,std::ios::app) << "Workbench fitted " << parts[*chip].identity << " to " << seat->chip_board
        << ", refused an incompatible chip, and re-racked the dimmer. Its placed native board drove channel 1 from "
        << *before << " V to " << *after << " V through the mapped fader.\n";
}

void verify_panel_sketchbook(Scene& scene, const std::filesystem::path& receipt, bool different_sheet) {
    if (!scene.map_machine || !scene.panel_sketchbook) return;
    auto& map = *scene.map_machine;
    const auto& book = *scene.panel_sketchbook;
    const Vec offset{-.32,.53,0.};
    const auto direction = unit(offset*-1.);
    scene.place_for_verification(book.location+offset);
    const auto& walk = scene.walking();
    scene.look((std::atan2(direction[2],direction[0])-walk.yaw)/walk.sensitivity,
               (walk.pitch-std::asin(direction[1]))/walk.sensitivity);
    if (!scene.aimed_panel_sketchbook()) throw std::runtime_error("Cannot reach the panel sketchbook");
    PanelSketchPage page(scene,book);
    const auto press = [&](SDL_Scancode scan) {
        SDL_KeyboardEvent event{};
        event.scancode = scan;
        page.key(event);
    };
    PanelOffsets expected;
    for (const auto& face : book.faces) {
        if (!face.fittings.empty()) {
            const auto name = face.label == "Front" ? ".knob_fine" : ".ref_input";
            const auto fitting = std::find_if(face.fittings.begin(),face.fittings.end(),[&](const auto& item) {
                return item.identity.ends_with(name);
            });
            if (fitting != face.fittings.end()) {
                for (auto index = face.fittings.begin(); index != fitting; ++index) press(SDL_SCANCODE_PAGEDOWN);
                press(SDL_SCANCODE_DELETE);
                const int move_right = different_sheet ? 3 : 2;
                const int move_up = different_sheet ? 2 : 1;
                for (int i = 0; i < move_right; ++i) press(SDL_SCANCODE_RIGHT);
                for (int i = 0; i < move_up; ++i) press(SDL_SCANCODE_UP);
                expected.emplace(fitting->identity,Point2{double(move_right),double(move_up)});
            }
        }
        press(SDL_SCANCODE_TAB);
    }
    if (expected.empty() && book.machine != "geometry-filter-los") return;
    // Commit using the page's physical save button.
    constexpr int width = PageSurface::width, height = PageSurface::height;
    page.click(float(width*.03+100*.94),float(height*.03+604*.94),width,height);
    const auto saved = map.panel_draft_offsets(book.machine,{});
    for (const auto& [name,move] : expected)
        if (!saved.contains(name) || saved.at(name) != move)
            throw std::runtime_error("The workbench did not save the edited fitting " + name);
    PanelSketchPage reopened(scene,book);
    reopened.present(width,height);
    std::ofstream(receipt,std::ios::app) << "Opened the placed panel sketchbook and reopened the saved "
        << book.label << " Fabricator draft after changing " << expected.size() << " fitting offsets.\n";
    if (map.has_panel_order()) {
        reopened.click(float(width*.03+310*.94),float(height*.03+604*.94),width,height);
        const auto& result = reopened.order_feedback();
        const auto accepted = map.has_fabricator_jobs() ? " PCB jobs queued  " : " PCB jobs prepared  ";
        if (result.find(accepted) == std::string::npos)
            throw std::runtime_error("The placed Fabricator Server refused the sketchbook job: " + result);
        if (!scene.sheet_meshes.empty() && result.find("Cutter loaded") == std::string::npos)
            throw std::runtime_error("The running cutter refused the sketchbook sheet order: " + result);
        std::ofstream(receipt,std::ios::app) << "Sketchbook to the placed Fabricator Server's board and disk: " << result << '\n';
        if (map.has_fabricator_jobs()) {
            const int target = std::stoi(result);
            for (int turn = 0; turn < 800 && map.fabricator_completed() < target; ++turn)
                map.step_fabricator_for_verification(15.);
            if (map.fabricator_completed() != target)
                throw std::runtime_error("The Fabricator did not finish the submitted boards: " + map.fabricator_status());
            if (map.has_fabricator_pickups()) {
                for (int i = 0; i < target; ++i) {
                    scene.refresh_fabricator_pickup();
                    map.step_fabricator_for_verification(0.);
                }
            }
            std::ofstream(receipt,std::ios::app) << "Placed Fabricator finished " << target
                << " PCB workpieces on the etcher and assembler using the submitted sketchbook order.\n";
        }
    }
}

void verify_geometry_filter_retrofit(Scene& scene,const std::filesystem::path& receipt) {
    auto& map = *scene.map_machine;
    const auto find_part = [&](const auto& matches) {
        const auto found = std::find_if(scene.inventory_parts.begin(),scene.inventory_parts.end(),matches);
        if (found == scene.inventory_parts.end()) throw std::runtime_error("Missing Geometry Filter retrofit part");
        return static_cast<std::size_t>(found-scene.inventory_parts.begin());
    };
    const auto control = std::find_if(scene.face_controls.begin(),scene.face_controls.end(),[](const auto& item) {
        return item.action == "sampled_visibility" && item.required_part;
    });
    if (control == scene.face_controls.end() || scene.face_control_available(*control))
        throw std::runtime_error("The Geometry Filter needs an uninstalled LOS + 1 control");
    const auto knob = *control->required_part;
    const auto mount = *scene.inventory_parts[knob].knob_mount;
    const auto chassis = *scene.inventory_parts[knob].bench_parent;
    const auto plate = static_cast<std::size_t>(mount.plate);
    const auto cover = *scene.inventory_parts[plate].panel_cover;
    const auto blank = scene.inventory_parts[plate].mount_variant->plate;
    const auto driver = find_part([](const auto& item) { return item.tool && item.label == "Phillips driver"; });
    const auto board = find_part([&](const auto& item) {
        return item.output_item && item.fabrication_key == scene.inventory_parts[mount.board].mount_variant->revision;
    });
    const auto aim = [&](const Vec& point,const Vec& offset) {
        const auto direction = unit(offset*-1.);
        scene.place_for_verification(point+offset);
        const auto& walk = scene.walking();
        scene.look((std::atan2(direction[2],direction[0])-walk.yaw)/walk.sensitivity,
                   (walk.pitch-std::asin(direction[1]))/walk.sensitivity);
    };
    const auto use = [&](std::size_t item,int expected) {
        if (map.use_inventory_part(item) != expected)
            throw std::runtime_error("Unexpected service result for " + scene.inventory_parts[item].label);
    };
    const auto equip = [&](std::size_t item) {
        if (!map.equip_inventory_item(item)) throw std::runtime_error("Could not equip " + scene.inventory_parts[item].label);
    };
    const auto collect = [&](std::size_t item) {
        const auto& bin = scene.inventory_parts[*scene.inventory_parts[item].pickup_bin];
        aim(bin.center,bin.normal*.54+Vec{0.,.48,0.});
        if (!scene.take_fabricator_output(item)) throw std::runtime_error("Could not pick up " + scene.inventory_parts[item].label);
    };
    const auto run_recipe = [&](std::string_view owner,std::string_view recipe) {
        std::string feedback;
        for (int i = 0; i < 3 && map.sheet_status(owner)->recipe != recipe; ++i)
            map.sheet_control(owner,"select",feedback);
        if (map.sheet_status(owner)->recipe != recipe || !map.sheet_control(owner,"start",feedback))
            throw std::runtime_error("Could not start " + std::string(recipe) + ": " + feedback);
        for (int i = 0; i < 3 && map.sheet_status(owner)->phase; ++i)
            map.step_sheet_for_verification(map.sheet_status(owner)->duration+.125);
        if (!map.sheet_status(owner)->completed) throw std::runtime_error("Incomplete " + std::string(recipe));
        scene.move_doors(0.);
    };
    const auto machine = [](const InventoryPart& item) {
        return item.output_producer.substr(0,item.output_producer.rfind('/'));
    };
    run_recipe(machine(scene.inventory_parts[blank]),"front");
    const auto print_template = find_part([](const auto& item) { return item.print_template && item.output_recipe == "knob"; });
    run_recipe(machine(scene.inventory_parts[print_template]),"knob");
    scene.refresh_print_pickup();
    const auto cap = find_part([&](const auto& item) { return item.printed_from == print_template; });
    collect(board);
    collect(blank);
    collect(cap);
    use(driver,1);
    equip(driver);
    use(chassis,-2);
    for (const auto item : scene.inventory_parts[chassis].release) use(item,1);
    use(chassis,1);
    equip(chassis);
    aim(*scene.inventory_workbench,{-.34,.56,0.});
    if (!scene.place_inventory_part() || map.bench_inventory_part() != chassis)
        throw std::runtime_error("Could not put the Geometry Filter on the workbench");
    equip(driver);
    for (const auto item : scene.inventory_parts[cover].release) use(item,1);
    use(cover,1);
    use(knob,-12);
    use(plate,-10);
    use(mount.board,1);
    use(plate,1);
    equip(board);
    use(mount.board,-9);
    equip(blank);
    use(plate,2);
    equip(mount.board);
    use(mount.board,-8);
    equip(board);
    use(mount.board,2);
    if (scene.face_control_available(*control)) throw std::runtime_error("An empty LOS + 1 shaft accepted input");
    equip(cap);
    use(knob,2);
    equip(cover);
    use(cover,2);
    equip(driver);
    for (const auto item : scene.inventory_parts[cover].release) use(item,2);
    use(chassis,1);
    equip(chassis);
    use(chassis,2);
    equip(driver);
    for (const auto item : scene.inventory_parts[chassis].release) use(item,2);
    scene.move_doors(0.);
    aim(control->center,control->normal*.55);
    if (scene.aimed_face_control() != &*control || !scene.use_face_control(1) || !map.views()->sampled_visibility_enabled())
        throw std::runtime_error("The installed LOS + 1 control did not reach the Geometry Filter table");
    scene.use_face_control(-1);
    std::ofstream(receipt,std::ios::app)
        << "Geometry Filter accepted plate " << scene.inventory_parts[blank].fabrication_key << ", PCB "
        << scene.inventory_parts[board].fabrication_key << " and printed knob " << scene.inventory_parts[cap].identity
        << ". It refused the stock PCB on the new plate and enabled the selector after fitting the cap.\n";
}

void verify_circuit_sketchbook(Scene& scene, const std::filesystem::path& receipt) {
    if (!scene.map_machine || !scene.circuit_sketchbook || !scene.map_machine->has_circuit_editor()) return;
    auto& map = *scene.map_machine;
    const auto& book = *scene.circuit_sketchbook;
    const auto aim = [&](const Vec& target,const Vec& offset) {
        const auto direction = unit(offset*-1.);
        scene.place_for_verification(target+offset);
        const auto& walk = scene.walking();
        scene.look((std::atan2(direction[2],direction[0])-walk.yaw)/walk.sensitivity,
                   (walk.pitch-std::asin(direction[1]))/walk.sensitivity);
    };
    aim(book.location,{-.65,.68,0.});
    if (!scene.aimed_circuit_sketchbook()) throw std::runtime_error("Cannot reach the PCB layout sketchbook");
    map.save_circuit_draft(book.source);
    CircuitPage page(map,book);
    constexpr int width = PageSurface::width,height = PageSurface::height;
    const auto window_point = [](Point2 at) {
        return Point2{width*.03+at[0]*.94,height*.03+at[1]*.94};
    };
    const auto click = [&](Point2 at) {
        const auto p = window_point(at);
        page.click(float(p[0]),float(p[1]),width,height);
    };
    const auto board_pixel = [](Point2 at) {
        constexpr double scale = 460./45.;
        return Point2{47.+(644.-60.*scale)*.5+at[0]*scale,122.+(45.-at[1])*scale};
    };
    const auto enter = [&] {
        SDL_KeyboardEvent event{};
        event.scancode = SDL_SCANCODE_RETURN;
        page.key(event);
    };
    click(board_pixel({40.,23.}));
    const auto moved = window_point(board_pixel({43.,24.}));
    page.drag(float(moved[0]),float(moved[1]),width,height);
    page.release();
    click({750.,161.});
    click(board_pixel({30.,29.}));
    click(board_pixel({24.92,29.}));
    click({750.,380.});
    page.text("OUT");
    enter();
    click(board_pixel({35.08,29.}));
    click({750.,478.});
    page.text("2200");
    enter();
    page.present(width,height);
    const auto before = map.fabricator_completed();
    const auto before_status = map.fabricator_status();
    click({545.,619.});
    const auto bench = page.feedback();
    if (!bench.starts_with("1 V step at sample 64") || bench.find("vout") == std::string::npos ||
        map.fabricator_completed() != before || map.fabricator_status() != before_status)
        throw std::runtime_error("The PCB sketchbook could not measure its circuit at the bench: "+bench);
    std::ofstream(receipt,std::ios::app) << "Electrofluid checked the edited PCB in the sketchbook. " << bench << ".\n";
    click({290.,619.});
    const auto feedback = page.feedback();
    if (feedback.find("LLVM law ready") == std::string::npos)
        throw std::runtime_error("The PCB sketchbook could not compile and queue its circuit: "+feedback);
    const auto source = map.circuit_draft({});
    for (const auto record : {R"(part "C1" "C" "1e-7" 43 24 0)",R"(part "R2" "R" "2200" 30 29 0)",
                              R"(pin "R2" "1" "IN")",R"(pin "R2" "2" "OUT")"})
        if (source.find(record) == std::string::npos)
            throw std::runtime_error("The PCB sketchbook did not save the edited footprint, value or net");
    std::ofstream(receipt,std::ios::app) << "PCB sketchbook moved C1, placed and wired R2, and saved the revised layout. "
        << feedback << ".\n";
    for (int turn = 0; turn < 800 && map.fabricator_completed() == before; ++turn)
        map.step_fabricator_for_verification(15.);
    if (map.fabricator_completed() != before+1)
        throw std::runtime_error("The Fabricator did not make the authored board: "+map.fabricator_status());
    for (int item = 0; item < map.fabricator_completed(); ++item) {
        scene.refresh_fabricator_pickup();
        map.step_fabricator_for_verification(0.);
    }
    const auto prefix = feedback.substr(feedback.find("queued  ")+8,12);
    const auto built = std::find_if(scene.inventory_parts.begin(),scene.inventory_parts.end(),[&](const auto& item) {
        return item.output_item && item.fabrication_key.starts_with(prefix) && item.label == "bench-rc";
    });
    if (built == scene.inventory_parts.end())
        throw std::runtime_error("The Fabricator did not offer the same compiled PCB revision");
    std::ofstream(receipt,std::ios::app) << "The placed etcher and assembler made PCB " << built->fabrication_key
        << " and released it to the Fabricator output drawer.\n";
}

void verify_live_panel_mounts(Scene& scene, Renderer& renderer, const std::filesystem::path& receipt) {
    renderer.draw(320,200,true,0.,0,true,false);
    const auto& map = *scene.map_machine;
    const auto& installed = map.installed_panel_boards();
    const auto compare = [&](const Scene::MeshUpdate& mesh) {
        if (mesh.revision.empty() || mesh.vertices.empty())
            throw std::runtime_error("An installed assembly has no revised vertex range");
        std::vector<float> gpu(mesh.vertices.size());
        renderer.gl.BindBuffer(GL_ARRAY_BUFFER,renderer.mesh_buffer);
        renderer.gl.GetBufferSubData(GL_ARRAY_BUFFER,mesh.first*6*sizeof(float),gpu.size()*sizeof(float),gpu.data());
        if (gpu != mesh.vertices) throw std::runtime_error("The renderer did not upload the installed revision");
    };
    std::array<std::size_t,2> boards{};
    std::size_t routes{};
    for (std::size_t i = 0; i < scene.inventory_parts.size(); ++i) {
        const auto& part = scene.inventory_parts[i];
        if (part.pcb_plate && part.mount_variant && installed[i] && installed[i] != i+1 &&
            scene.inventory_parts.at(installed[i]-1).fabrication_key == part.mount_variant->revision) {
            for (const auto& mesh : scene.pcb_meshes.at(part.mount_variant->pose)) {
                if (mesh.revision != part.mount_variant->revision)
                    throw std::runtime_error("A fitted PCB has the wrong mesh revision");
                compare(mesh);
                ++boards[part.rear_board];
            }
        }
        if (!part.lead || map.inventory_owners()[i]) continue;
        if (const auto* route = scene.active_harness(part)) {
            if (scene.walking().poses.at(route->pose) != identity || scene.walking().poses.at(part.pose)[13] < 1000.)
                throw std::runtime_error("The connected cable did not switch to its relocated grips");
            for (const auto& mesh : scene.pcb_meshes.at(route->pose)) compare(mesh);
            ++routes;
        }
    }
    if (!boards[0] || !boards[1] || !routes)
        throw std::runtime_error("The re-racked machine did not keep both newly fitted boards and its routed lead");
    std::ofstream(receipt,std::ios::app) << "Verified " << boards[0] << " front and " << boards[1]
        << " rear PCB material ranges and " << routes << " reconnected cable routes in the running renderer.\n";
}

void verify_rack_manual(Window& window, Scene& scene, Renderer& renderer, const std::filesystem::path& folder) {
    if (scene.rack_binders.empty()) return;
    const auto& walk = scene.walking();
    auto aim_at = [&](const RackBinder& binder) {
        const auto& transform = walk.poses.at(binder.pose);
        const auto face = direction(transform,binder.normal);
        const auto forward = face*-1.;
        scene.place_for_verification(point(transform,binder.center)+face*.45);
        scene.look((std::atan2(forward[2],forward[0])-walk.yaw)/walk.sensitivity,
                   (walk.pitch-std::asin(forward[1]))/walk.sensitivity);
        if (scene.aimed_rack_binder() != &binder)
            throw std::runtime_error("Rack manual cannot be reached on " + binder.rack);
    };
    const RackBinder* scheduled = &scene.rack_binders.front();
    std::ofstream report(folder/"rack-manual.txt");
    for (const auto& binder : scene.rack_binders) {
        aim_at(binder);
        RackPage page(scene,&binder);
        for (const auto& machine : binder.machines)
            if (!page.lists_machine(machine.label))
                throw std::runtime_error("Rack manual omitted the placed machine "+machine.identity);
        report << binder.rack << ": " << binder.machines.size() << " mounted machines, "
            << page.reference_count() << " reference cards";
        if (scene.map_machine) report << ", " << scene.map_machine->rack_table_modes(binder.rack).size() << " live tables";
        report << ". All roster entries present.\n";
        if (scene.map_machine && !scene.map_machine->rack_table_modes(binder.rack).empty())
            scheduled = &binder;
    }
    const auto& binder = *scheduled;
    aim_at(binder);
    int width{}, height{};
    SDL_GetWindowSizeInPixels(window.window,&width,&height);
    renderer.draw(width,height,true,0.);
    read_camera(width,height,folder/"rack-manual-cover.bmp");
    RackPage manual(scene,&binder);
    const auto initial = scene.map_machine ? scene.map_machine->rack_table_modes(binder.rack) :
        std::vector<std::pair<std::string,int>>{};
    if (!initial.empty()) {
        manual.select(0);
        manual.key(SDL_SCANCODE_SPACE);
        if (scene.map_machine->rack_table_modes(binder.rack) != initial)
            throw std::runtime_error("The rack policy changed before Apply");
        manual.key(SDL_SCANCODE_RETURN);
        const auto applied = scene.map_machine->rack_table_modes(binder.rack);
        if (applied.size() != initial.size() || !std::ranges::all_of(applied,[&](const auto& row) {
                return row.second == applied.front().second;
            }) || applied == initial)
            throw std::runtime_error("Rack policy did not update all live tables");
        for (const auto& [table,mode] : initial)
            if (!scene.map_machine->set_rack_table_mode(binder.rack,table,mode))
                throw std::runtime_error("Cannot restore the original rack schedule");
        if (scene.map_machine->rack_table_modes(binder.rack) != initial)
            throw std::runtime_error("Rack schedule failed to restore");
        report << binder.rack << ": applied a policy to all " << initial.size()
               << " tables and restored the original individual settings.\n";
    }
    bool scrolled = false;
    for (const auto& item : scene.rack_binders) {
        if (item.front_image.empty()) continue;
        const auto image = scene.folder/"blueprint-library"/std::filesystem::u8path(item.front_image);
        if (!std::filesystem::is_regular_file(image))
            throw std::runtime_error("Missing prebaked rack face " + item.rack);
        if (scrolled) continue;
        RackPage face(scene,&item);
        face.key(SDL_SCANCODE_F);
        face.present(width,height);
        const auto top = read_camera(width,height,{});
        face.scroll(5);
        face.present(width,height);
        scrolled = top != read_camera(width,height,{});
    }
    if (std::ranges::any_of(scene.rack_binders,[](const auto& item) { return !item.front_image.empty(); }) && !scrolled)
        throw std::runtime_error("Fit-width rack face did not scroll");
    if (scrolled) report << "Prebaked rack face fit its viewport and scrolled vertically.\n";
    const auto target = std::find_if(initial.begin(),initial.end(),[](const auto& row) {
        return row.first != "Rack canvas";
    });
    if (target != initial.end()) {
        if (!manual.select_table(target->first)) throw std::runtime_error("Rack manual omitted a live Nodus table");
        const auto index = target-initial.begin();
        int mode = target->second;
        for (int cycle = 0; cycle < 5; ++cycle) {
            manual.key(SDL_SCANCODE_SPACE);
            if (scene.map_machine->rack_table_modes(binder.rack).at(index).second != mode)
                throw std::runtime_error("The binder changed Nodus before Apply");
            manual.key(SDL_SCANCODE_RETURN);
            mode = mode == 3 ? -1 : mode+1;
            auto expected = initial;
            expected[index].second = mode;
            if (scene.map_machine->rack_table_modes(binder.rack) != expected)
                throw std::runtime_error("The binder did not change the selected live Nodus table");
        }
    }
    manual.present(width,height);
    read_camera(width,height,folder/"rack-manual-schedule.bmp");
    manual.turn(1);
    manual.present(width,height);
    read_camera(width,height,folder/"rack-manual-inspection.bmp");
    report << binder.findings.size() << " inspection findings from the placed parts and PCB declarations.\n";
    if (target != initial.end())
        report << target->first << " passed all five modes through Nodus canvas UI actions. "
                  "Apply changed only the selected table.\n";
}

void verify_sampled_geometry(Window& window,Scene& scene,Renderer& renderer,
                            const std::filesystem::path& receipt) {
    auto* filter = scene.map_machine ? scene.map_machine->views() : nullptr;
    if (!filter || !filter->has_sampled_visibility()) return;
    const auto groups = filter->geometry_groups();
    std::size_t cables{};
    std::optional<std::size_t> first_cable;
    for (std::size_t i=0; i<groups.size(); ++i) {
        if (std::find(groups[i].labels.begin(),groups[i].labels.end(),"cable") == groups[i].labels.end()) continue;
        if (filter->geometry_group_enabled(i))
            throw std::runtime_error("Saved cable group remained in the Geometry Filter");
        if (!first_cable) first_cable = i;
        ++cables;
    }
    if (first_cable) {
        GeometryGroupsPage page(*filter);
        const int first = std::min(int(*first_cable),std::max(0,int(groups.size())-13));
        page.scroll(first);
        constexpr int test_width = PageSurface::width, test_height = PageSurface::height;
        const float x = .03f*test_width+.94f*894.f;
        const float y = .03f*test_height+.94f*(135.f+41.f*(int(*first_cable)-first));
        page.click(x,y,test_width,test_height);
        if (!filter->geometry_group_enabled(*first_cable))
            throw std::runtime_error("The group list did not include the chosen cable");
        page.click(x,y,test_width,test_height);
        if (filter->geometry_group_enabled(*first_cable))
            throw std::runtime_error("The group list did not restore the cable exclusion");
    }
    int width{},height{};
    SDL_GetWindowSizeInPixels(window.window,&width,&height);
    const auto sample = [&] {
        const auto poses = resolved_poses(scene,scene.map_machine->seek_turn());
        const auto deadline = SDL_GetTicksNS()+45'000'000'000ULL;
        for (;;) {
            const auto& plan = filter->update(scene.view_pose(),scene.fov,double(width)/height,0.,scene.lights.size(),poses,width,height);
            if ((plan.sampled && filter->guidance_current()) || SDL_GetTicksNS() >= deadline) return plan;
            SDL_Delay(3);
        }
    };
    filter->adjust_sampled_visibility(1);
    const auto start = SDL_GetTicksNS();
    const auto first = sample();
    const auto first_done = SDL_GetTicksNS();
    scene.look(.05/scene.walking().sensitivity,0.);
    const auto next = sample();
    scene.look(-.05/scene.walking().sensitivity,0.);
    filter->adjust_sampled_visibility(-1);
    const auto second_done = SDL_GetTicksNS();
    const auto visible = std::count(first.visible.begin(),first.visible.end(),1.);
    if (!first.sampled || !next.sampled || !visible || visible >= std::ptrdiff_t(scene.placements.size()))
        throw std::runtime_error("Player Camera did not receive a sampled Geometry Filter plan");
    const auto allowed = filter->geometry_group_mask();
    for (std::size_t i=0; i<allowed.size(); ++i)
        if (!allowed[i] && (first.visible[i] || next.visible[i]))
            throw std::runtime_error("Sampled Geometry Filter plan restored an excluded group");
    std::ofstream(receipt,std::ios::app)
        << "Geometry Filter sampled " << width << "x" << height << " Camera rays through the Blueprint mesh. "
        << visible << " / " << scene.placements.size() << " instances, " << cables << " cable groups excluded. "
        << "Cold " << (first_done-start)*1e-6 << " ms, moved camera " << (second_done-first_done)*1e-6 << " ms.\n";
}

void verify_live_fabricator_pickup(Scene& scene, const std::filesystem::path& receipt) {
    auto* map = scene.map_machine.get();
    if (!map || !map->has_fabricator_pickups() || !map->fabricator_completed()) return;
    const int completed = map->fabricator_completed();
    for (int i = 0; i < completed; ++i) {
        scene.refresh_fabricator_pickup();
        map->step_fabricator_for_verification(0.);
    }
    std::vector<std::size_t> workpieces;
    for (std::size_t i = 0; i < scene.inventory_parts.size(); ++i) {
        const auto& part = scene.inventory_parts[i];
        if (part.output_item && part.pose < 0 && part.pickup_bin && scene.inventory_parts.at(*part.pickup_bin).chassis &&
            map->fabrication_output_ready(i))
            workpieces.push_back(i);
    }
    if (workpieces.size() != static_cast<std::size_t>(completed))
        throw std::runtime_error("The Fabricator drawer did not register every finished board");
    for (const auto index : workpieces) {
        const auto& part = scene.inventory_parts[index];
        const auto& bin = scene.inventory_parts.at(*part.pickup_bin);
        const auto offset = bin.normal*.60;
        const auto forward = unit(offset*-1.);
        scene.place_for_verification(point(scene.walking().poses.at(bin.pose),bin.center)+offset);
        const auto& walk = scene.walking();
        scene.look((std::atan2(forward[2],forward[0])-walk.yaw)/walk.sensitivity,
                   (walk.pitch-std::asin(forward[1]))/walk.sensitivity);
        if (!scene.aimed_fabricator_output() || scene.aimed_inventory_part() != part.pickup_bin)
            throw std::runtime_error("Cannot reach the Fabricator drawer for live pickup");
        RackPage pickup(scene);
        for (std::size_t i = 0; i < index; ++i)
            if (scene.inventory_parts[i].pickup_bin == part.pickup_bin && map->fabrication_output_ready(i))
                pickup.key(SDL_SCANCODE_DOWN);
        const int before = map->fabricator_completed();
        pickup.key(SDL_SCANCODE_RETURN);
        if (!map->inventory_carried_here(index) || map->fabrication_output_ready(index) ||
            map->fabricator_completed() != before-1 || scene.take_fabricator_output(index))
            throw std::runtime_error("Live PCB custody did not transfer exactly once");
        std::ofstream(receipt,std::ios::app) << "Fabricator drawer transferred " << part.identity << ' '
            << part.label << " revision " << part.fabrication_key << " into Living Map inventory.\n";
    }
    map->step_fabricator_for_verification(0.);
}

void verify_manufactured_images(Scene& scene,PhongWorkerGraphics& worker,const std::filesystem::path& receipt) {
    verify_live_fabricator_pickup(scene,receipt);
    auto& map = *scene.map_machine;
    const auto printed = std::ranges::find_if(scene.inventory_parts,[](const InventoryPart& part) {
        return part.output_item && !part.print_template && part.label == "check-block";
    });
    const auto fabricated = std::ranges::find_if(scene.inventory_parts,[](const InventoryPart& part) {
        return part.output_item && part.label.starts_with("bench_gain-");
    });
    if (printed == scene.inventory_parts.end() || fabricated == scene.inventory_parts.end() || !printed->pickup_bin)
        throw std::runtime_error("Verification needs a finished PCB and disk print");
    const auto part_index = [&](auto part) { return std::size_t(part-scene.inventory_parts.begin()); };
    const auto& tray = scene.inventory_parts.at(*printed->pickup_bin);
    const auto reach = tray.normal*.57+Vec{0.,.44,0.};
    const auto aim = unit(reach*-1.);
    scene.place_for_verification(tray.center+reach);
    const auto& walk = scene.walking();
    scene.look((std::atan2(aim[2],aim[0])-walk.yaw)/walk.sensitivity,(walk.pitch-std::asin(aim[1]))/walk.sensitivity);
    if (!scene.take_fabricator_output(part_index(printed)))
        throw std::runtime_error("Could not collect the custom print from the tray");
    for (const auto part : {fabricated,printed}) {
        auto output = part->image_mesh;
        if (!map.inventory_carried_here(part_index(part)) || output.extension() != ".pim" ||
            !std::filesystem::is_regular_file(output))
            throw std::runtime_error("The finished workpiece has no carried image mesh: "+part->label);
        output.replace_extension(".bmp");
        worker.request_image(part_index(part));
        verify_phong_image(map,worker,output);
    }
    std::ofstream(receipt,std::ios::app) << "The PCB and custom print reached Living Map inventory with shaded "
                                          "Phong images rendered from their manufactured revisions.\n";
}

void verify_office_stock(Scene& scene,const std::filesystem::path& receipt) {
    if (!scene.office_stock || !scene.map_machine || !scene.map_machine->has_office_stock()) return;
    auto& map = *scene.map_machine;
    auto& office = *scene.office_stock;
    const auto aim = [&](Vec center,Vec offset) {
        const auto forward = unit(offset*-1.);
        scene.place_for_verification(center+offset);
        const auto& walk = scene.walking();
        scene.look((std::atan2(forward[2],forward[0])-walk.yaw)/walk.sensitivity,
                   (walk.pitch-std::asin(forward[1]))/walk.sensitivity);
    };
    const auto aim_at_desk = [&](Vec point,const auto& reached) {
        for (const auto offset : {Vec{0.,.68,-.56},Vec{0.,.68,.56},Vec{-.56,.68,0.},Vec{.56,.68,0.}}) {
            aim(point,offset);
            if (reached()) return true;
        }
        return false;
    };
    const auto pick_entry = [&](std::string_view key) -> const OfficeStock::Entry& {
        const auto it = std::find_if(office.entries.begin(),office.entries.end(),[&](const auto& entry) {
            return entry.key == key;
        });
        if (it == office.entries.end()) throw std::runtime_error("Missing catalogue entry " + std::string(key));
        return *it;
    };
    const auto count = [&](const auto& entry) { return std::stoi(await_stock_for_verification(map,"count " + entry.key)); };
    std::ofstream report(receipt,std::ios::app);
    for (const std::string_view key : {"programmable-blank","developer","resistor-axial"}) {
        const auto& entry = pick_entry(key);
        const auto before = count(entry);
        const bool computer = office.computer.has_value();
        if (computer) {
            aim(*office.computer,{0.,.22,.57});
            if (!scene.aimed_office_computer()) throw std::runtime_error("Cannot reach the office computer");
        } else if (!aim_at_desk(office.catalogue,[&] { return scene.aimed_office_catalogue(); })) {
            throw std::runtime_error("Cannot reach the office catalogue");
        }
        StockPage catalogue(scene,std::nullopt,computer);
        if (computer && std::getenv("NODUS_PLAY_RESTART_REQUEST")) {
            // At the sheet's original coordinates, with no window scaling.
            catalogue.click(722,606,1090,766);
            if (catalogue.restart_requested()) throw std::runtime_error("Restart skipped confirmation");
            catalogue.click(722,606,1090,766);
            if (!catalogue.restart_requested()) throw std::runtime_error("Office restart control did not confirm");
        }
        for (auto index = &office.entries.front(); index != &entry; ++index) catalogue.key(SDL_SCANCODE_DOWN);
        catalogue.key(SDL_SCANCODE_RIGHT);
        catalogue.key(SDL_SCANCODE_RETURN);
        await_page_for_verification(map,catalogue);
        if (catalogue.feedback().find("delivered") == std::string::npos || count(entry) != before)
            throw std::runtime_error("The office order did not arrive in mail custody");
        const auto& mailbox = scene.inventory_parts[office.mail];
        aim(mailbox.center,mailbox.normal*.55+Vec{0.,.24,0.});
        if (scene.aimed_inventory_part() != office.mail &&
            !aim_at_desk(mailbox.center,[&] { return scene.aimed_inventory_part() == office.mail; }))
            throw std::runtime_error("Cannot reach the parcel pickup");
        if (mailbox.label == "Street mailbox") report << "Parcel pickup is at the street mailbox.\n";
        const auto parcel = scene.inventory_parts.size();
        scene.refresh_office_mail();
        for (int frame = 0; frame < 120*60 && scene.office_mail_pending; ++frame) map.idle(1./120.);
        if (scene.office_mail_pending) throw std::runtime_error("The office mail tray did not finish answering");
        if (scene.inventory_parts.size() != parcel+1 || !map.fabrication_output_ready(parcel) ||
            scene.inventory_parts[parcel].label != "2 x " + entry.key)
            throw std::runtime_error("The office mail tray did not release the ordered parcel");
        RackPage pickup(scene);
        pickup.key(SDL_SCANCODE_RETURN);
        if (!map.inventory_carried_here(parcel) || map.fabrication_output_ready(parcel) || count(entry) != before ||
            !map.equip_inventory_item(parcel))
            throw std::runtime_error("Mailbox collection did not transfer the exact parcel to the player");
        const auto& chassis = scene.inventory_parts[entry.chassis];
        const auto& pose = scene.walking().poses.at(chassis.pose);
        for (double height : {.0,.19,.39}) {
            aim(point(pose,chassis.center),direction(pose,chassis.normal)*.60+Vec{0.,height,0.});
            if (scene.aimed_stock_rack() == entry.chassis) break;
        }
        if (scene.aimed_stock_rack() != entry.chassis)
            throw std::runtime_error("Cannot reach stock access on " + chassis.label);
        if (key == "developer") {
            const auto refusal = map.await_server_for_verification([&](MapMachine::Reply then) {
                scene.load_office_parcel(pick_entry("etchant"),std::move(then));
            });
            if (refusal.find("load at etcher:developer") == std::string::npos ||
                !map.inventory_carried_here(parcel) || count(entry) != before)
                throw std::runtime_error("The etcher took the wrong reservoir charge");
        }
        StockPage supply(scene,entry.chassis);
        for (const auto& other : office.entries) {
            if (&other == &entry) break;
            if (other.chassis == entry.chassis) supply.key(SDL_SCANCODE_DOWN);
        }
        supply.key(SDL_SCANCODE_RETURN);
        await_page_for_verification(map,supply);
        if (map.inventory_carried_here(parcel) || count(entry) != before+2 ||
            supply.feedback().find(entry.location) == std::string::npos ||
            map.load_stock_parcel(parcel,entry.location,[](const std::string&) {}))
            throw std::runtime_error("The assigned bin did not consume the carried parcel exactly once");
        report << (computer ? "Office computer" : "Office catalogue") << " and mail transferred two " << entry.key << " through Living Map inventory to "
               << entry.location << " on the placed Fabricator.\n";
    }
}

void verify_bench_printer(Scene& scene,const std::filesystem::path& receipt) {
    if (!scene.map_machine) return;
    const auto print = std::find_if(scene.face_controls.begin(),scene.face_controls.end(),[](const auto& contact) {
        return contact.machine == "fab_chips:printer_cycle" && contact.action == "start";
    });
    const bool has_templates = std::any_of(scene.inventory_parts.begin(),scene.inventory_parts.end(),[](const auto& item) {
        return item.print_template;
    });
    if (print == scene.face_controls.end()) {
        if (has_templates) throw std::runtime_error("The bench printer has no mapped START button");
        return;
    }
    auto& map = *scene.map_machine;
    const auto owner = print->owner;
    const auto aim = [&](Vec center,Vec offset) {
        const auto forward = unit(offset*-1.);
        scene.place_for_verification(center+offset);
        const auto& walking = scene.walking();
        scene.look((std::atan2(forward[2],forward[0])-walking.yaw)/walking.sensitivity,
                   (walking.pitch-std::asin(forward[1]))/walking.sensitivity);
    };
    const auto press = [&](std::string_view pin) {
        const auto contact = std::find_if(scene.face_controls.begin(),scene.face_controls.end(),[&](const auto& control) {
            return control.owner == owner && control.action == pin;
        });
        if (contact == scene.face_controls.end()) throw std::runtime_error("Missing printer control " + std::string(pin));
        const auto& pose = scene.walking().poses.at(contact->pose);
        aim(point(pose,contact->center),direction(pose,contact->normal)*.54+Vec{0.,.48,0.});
        if (scene.aimed_face_control() != &*contact || !scene.use_face_control())
            throw std::runtime_error("Cannot press the printer's " + std::string(pin) + " button");
    };
    std::ofstream report(receipt,std::ios::app);
    std::string first_identity;
    for (const std::string_view recipe : {"knob","bracket","knob"}) {
        std::set<std::string> visited;
        while (map.sheet_status(owner)->recipe != recipe) {
            if (!visited.emplace(map.sheet_status(owner)->recipe).second)
                throw std::runtime_error("Cannot select the printer recipe " + std::string(recipe));
            press("select");
        }
        const auto profile = std::find_if(scene.inventory_parts.begin(),scene.inventory_parts.end(),[&](const auto& item) {
            return item.print_template && item.output_recipe == recipe && item.output_producer.starts_with(owner+"/");
        });
        if (profile == scene.inventory_parts.end()) throw std::runtime_error("Missing printed part mesh");
        const auto template_id = static_cast<std::size_t>(profile-scene.inventory_parts.begin());
        const auto bin_id = *profile->pickup_bin;
        const auto template_pose = profile->pose;
        if (map.prints_in_tray(template_id) || scene.walking().poses.at(template_pose)[13] < 1000.)
            throw std::runtime_error("The printer exposed its output before printing");
        const auto before = map.printer_filament(owner).value();
        press("start");
        auto job = map.sheet_status(owner).value();
        const auto in_use = map.printer_filament(owner).value();
        if (!job.phase || job.stage != "extrude" || in_use >= before)
            throw std::runtime_error("The placed printer did not consume stock and start its extrusion tape");
        press("start");
        if (map.printer_filament(owner).value() != in_use)
            throw std::runtime_error("Pressing START twice spent filament twice");
        const auto duration = job.duration;
        map.step_sheet_for_verification(duration*.5);
        if (!map.sheet_status(owner)->phase || map.prints_in_tray(template_id))
            throw std::runtime_error("The printer released its part halfway through the tape");
        press("pause");
        const auto held = map.sheet_status(owner).value();
        map.step_sheet_for_verification(duration);
        if (!held.held || map.sheet_status(owner)->cursor != held.cursor)
            throw std::runtime_error("The paused printer advanced its head");
        press("pause");
        map.step_sheet_for_verification(duration+.1);
        scene.move_doors(0.);
        const auto& bin = scene.inventory_parts.at(bin_id);
        aim(bin.center,bin.normal*.57+Vec{0.,.44,0.});
        const auto finished = std::find_if(scene.inventory_parts.begin(),scene.inventory_parts.end(),[&](const auto& item) {
            return item.printed_from == template_id && map.fabrication_output_ready(&item-scene.inventory_parts.data());
        });
        if (finished == scene.inventory_parts.end() || map.prints_in_tray(template_id) != 1 ||
            scene.walking().poses.at(template_pose)[13] > 1e-6 || scene.aimed_inventory_part() != bin_id)
            throw std::runtime_error("The completed print did not reach its mesh and pickup tray");
        const auto item = static_cast<std::size_t>(finished-scene.inventory_parts.begin());
        RackPage pickup(scene);
        pickup.key(SDL_SCANCODE_RETURN);
        if (!map.inventory_carried_here(item) || map.prints_in_tray(template_id) ||
            map.collect_fabricator_output(item) || scene.walking().poses.at(template_pose)[13] < 1000.)
            throw std::runtime_error("The finished print did not transfer exactly once into Living Map inventory");
        if (!first_identity.empty() && finished->identity == first_identity)
            throw std::runtime_error("The repeat print reused an existing inventory identity");
        if (first_identity.empty()) first_identity = finished->identity;
        report << "Bench printer ran " << recipe << " for " << duration << " simulated seconds on its placed board, used "
               << before-in_use << " cubic millimetres of filament and transferred " << finished->identity
               << " from its mesh tray into Living Map inventory.\n";
    }
}

class CaptureJob final : public StudioStillJob {
public:
    CaptureJob(const Scene& scene, StudioHdrCapture shot)
        : shot_(std::move(shot)), map_(*scene.map_machine) {
        shot_.still_input = shot_.output;
        shot_.still_input.replace_extension(".shot");
        auto& map = *scene.map_machine;
        auto& rack = *map.views();
        const auto view = rack.still_camera(scene.view_pose(),scene.fov,double(shot_.width)/shot_.height);
        StillInput input;
        auto& settings = input.settings;
        settings.eye = view.eye;
        settings.direction = view.direction;
        settings.fov = view.fov;
        settings.optical = view.optics.has_value();
        if (view.optics) settings.optics = *view.optics;
        settings.panel = map.phong_panel();
        settings.budget = map.light_budget();
        const auto point_limit = studio_light_slots-(scene.wall_projection ? 2 : 1);
        const auto& sources = scene.light_sources(std::min(settings.budget.lights,settings.budget.exposures*point_limit));
        for (const auto& source : sources) {
            auto mix=map.light_mix(source.profile,source.group);
            mix.intensity*=source.intensity_gain;
            input.light_mix.push_back(mix);
        }
        if (const auto light = map.light_surface()) { settings.light = *light; settings.has_light = true; }
        settings.route = map.phong_renderer();
        settings.high_detail = rack.high_detail();
        settings.projector = map.blueprint() && map.blueprint()->wall_enabled();
        input.poses = resolved_poses(scene,map.seek_turn());
        for (std::size_t group=0; group<rack.geometry_groups().size(); ++group)
            input.groups.push_back(rack.geometry_group_enabled(group));
        for (const auto& mesh : scene.curtain_meshes)
            if (!mesh.revision.empty()) input.meshes.push_back(mesh);
        for (const auto& [pose,mesh] : scene.sheet_meshes)
            if (!mesh.revision.empty()) input.meshes.push_back(mesh);
        for (const auto& [pose,meshes] : scene.pcb_meshes)
            for (const auto& mesh : meshes) if (!mesh.revision.empty()) input.meshes.push_back(mesh);
        input.save(shot_.still_input);
    }

    ~CaptureJob() override {
        std::error_code ignored;
        for (const auto* ext : {".shot",".preview",".scale"}) {
            auto path = still_file(shot_,ext);
            std::filesystem::remove(path,ignored);
            path += ".writing";
            std::filesystem::remove(path,ignored);
        }
    }

    std::string request() const override {
        const auto output = shot_.output.u8string(), snapshot = shot_.still_input.u8string();
        std::ostringstream order;
        order << std::quoted(reinterpret_cast<const char*>(output.c_str())) << ' '
              << std::quoted(reinterpret_cast<const char*>(snapshot.c_str())) << ' '
              << shot_.width << ' ' << shot_.height << ' ' << shot_.tile << ' '
              << std::setprecision(17) << shot_.exposure << '\n';
        return order.str();
    }

    std::optional<Preview> preview() const override {
        const auto path = still_file(shot_,".preview");
        if (!std::filesystem::is_regular_file(path)) return std::nullopt;
        std::ifstream stream(path,std::ios::binary);
        std::array<double,2> meters{};
        read_still(stream,std::span(meters));
        Preview result;
        result.peak = meters[0];
        result.exposure = meters[1];
        result.pixels.resize(std::size_t(HdrMonitorFrame::width)*HdrMonitorFrame::height*3);
        read_still(stream,std::span(result.pixels));
        return result;
    }

    void normalized(HdrOutput result, std::uint64_t linear, std::uint64_t hdr) override {
        const StillNormalization reply{result,linear,hdr};
        write_still_file(still_file(shot_,".scale"),[&](auto& out) { write_still(out,std::span(&reply,1)); });
    }

    void complete(bool success) override {
        if (success) {
            map_.phong_profile({-1.,-1.,-1.,double(SDL_GetTicksNS()-started_)*1e-9,-1.,-1.});
            std::fprintf(stderr,"HDR still saved %s\n",shot_.output.string().c_str());
        }
        else std::fprintf(stderr,"HDR still failed. See %s\n",still_file(shot_,".capture.log").string().c_str());
    }

private:
    StudioHdrCapture shot_;
    MapMachine& map_;
    Uint64 started_{SDL_GetTicksNS()};
};

void verify_background_still(Window& window, Scene& scene, Renderer& renderer, PhongWorkerGraphics& worker,
                             const std::filesystem::path& receipt) {
    auto& map = *scene.map_machine;
    const auto modes = map.rack_table_modes("clinical_lab/resident_rack");
    const auto filter = std::find_if(modes.begin(),modes.end(),[](const auto& table) {
        return table.first.ends_with("geometry-filter.main");
    });
    if (filter == modes.end() || filter->second != 3) throw std::runtime_error("The Geometry Filter must start in Free");
    const auto linear_revision = map.hdr_monitor(0)->revision;
    const auto hdr_revision = map.hdr_monitor(1)->revision;
    press_hdr_capture_for_verification(scene);
    map.idle(1./120.);
    scene.reset();
    const auto before = scene.walking().position;
    const auto deadline = std::chrono::steady_clock::now()+std::chrono::seconds(150);
    auto report_path = receipt.parent_path()/"hdr-while-walking.txt";
    double distance{};
    int frames{}, iterations{};
    while (map.hdr_capture_status() >= 0 && map.hdr_capture_status() != 2 && std::chrono::steady_clock::now()<deadline) {
        scene.walk(1./120.,0.,iterations%60 < 30 ? -1. : 1.,false,false);
        const auto delta = scene.walking().position-before;
        distance = std::max(distance,std::sqrt(dot(delta,delta)));
        if (iterations++%5 == 0) {
            if (map.phong_renderer() == PhongRenderer::library) {
                worker.submit({320.,180.,1.,0.});
                worker.present(320,180);
            } else renderer.draw(320,180,false,0.);
            SDL_GL_SwapWindow(window.window);
            ++frames;
        }
        SDL_Delay(8);
    }
    if (map.hdr_capture_status() != 2 || !std::filesystem::is_regular_file(report_path) || frames < 30 || distance == 0.)
        throw std::runtime_error("Still and walking did not complete together");
    if (map.rack_table_modes("clinical_lab/resident_rack") != modes ||
        map.hdr_monitor(0)->revision <= linear_revision || map.hdr_monitor(1)->revision <= hdr_revision)
        throw std::runtime_error("The still did not reach both HDR monitors with the filter in Free");
    map.idle(1./120.);
    if (!(map.phong_digits()[17] & 128))
        throw std::runtime_error("The completed still did not update HDR SEC on the live Phong panel");
    std::ofstream report(receipt);
    report << "The HDR button sent a FIFO pulse to the placed machine. Its Nodus exec row ran the still.\n"
           << "The Geometry Filter remained in Free, and both rack monitors received their still.\n"
           << "Walked " << distance << " m and drew " << frames << " frames before the still completed.\n"
           << "The running Phong panel received the completed still duration.\n";
}

void verify_case_booklet(Scene& scene, Renderer& renderer, const std::filesystem::path& receipt) {
    auto& map = *scene.map_machine;
    const auto find_part = [&](auto matches) {
        const auto part = std::find_if(scene.inventory_parts.begin(),scene.inventory_parts.end(),matches);
        if (part == scene.inventory_parts.end()) throw std::runtime_error("Missing case booklet service part");
        return static_cast<std::size_t>(part-scene.inventory_parts.begin());
    };
    const auto index = find_part([](const auto& part) { return part.booklet && part.booklet->machine.ends_with("/compute_rack/hdr"); });
    const auto driver = find_part([](const auto& part) { return part.tool; });
    const auto& cover = scene.inventory_parts.at(index);
    const auto& book = *cover.booklet;
    const auto chassis = *cover.bench_parent;
    const auto use = [&](std::size_t item) {
        if (map.use_inventory_part(item) != 1) throw std::runtime_error("Cannot release " + scene.inventory_parts[item].identity);
    };
    const auto aim = [&](const Vec& target,const Vec& offset) {
        scene.place_for_verification(target+offset);
        const auto forward = unit(offset*-1.);
        const auto& walk = scene.walking();
        scene.look((std::atan2(forward[2],forward[0])-walk.yaw)/walk.sensitivity,
                   (walk.pitch-std::asin(forward[1]))/walk.sensitivity);
    };
    use(driver);
    if (!map.equip_inventory_item(driver)) throw std::runtime_error("Cannot equip Phillips driver");
    for (const auto fastener : scene.inventory_parts[chassis].release) use(fastener);
    use(chassis);
    if (!map.equip_inventory_item(chassis) || !scene.inventory_workbench)
        throw std::runtime_error("Cannot equip the released HDR chassis");
    aim(*scene.inventory_workbench,{-.34,.56,0.});
    if (!scene.place_inventory_part() || scene.case_booklet_open(index) || !map.equip_inventory_item(driver))
        throw std::runtime_error("The closed cover exposed its booklet or the chassis was not on the bench");
    const auto shift = *scene.inventory_workbench-scene.inventory_parts[chassis].rest_origin;
    const auto aim_service = [&](std::size_t item) {
        const auto& part = scene.inventory_parts[item];
        const Vec above = part.normal[1] > .5 ? Vec{-.26,.12,0.} : Vec{0.,.2,0.};
        for (const Vec reach : {part.normal*.48+above,part.normal*.30,part.normal*.68}) {
            aim(part.center+shift,reach);
            if (scene.aimed_inventory_part() == item) return;
        }
        throw std::runtime_error("Cannot aim at the HDR service part " + part.identity);
    };
    for (const auto fastener : cover.release) {
        aim_service(fastener);
        if (!scene.use_inventory_part() || !map.inventory_carried_here(fastener))
            throw std::runtime_error("HDR cover screw did not enter inventory");
    }
    aim_service(index);
    if (!scene.use_inventory_part() || !scene.case_booklet_open(index))
        throw std::runtime_error("HDR cover did not open on the bench");
    const auto aim_booklet = [&] {
        const auto& pose = scene.walking().poses.at(book.pose);
        aim(point(pose,book.center),direction(pose,book.normal)*.53+Vec{0.,.08,0.});
    };
    aim_booklet();
    if (scene.aimed_case_booklet() != &cover) throw std::runtime_error("Cannot aim at the opened case booklet");
    const auto modes = map.machine_table_modes(book.machine);
    const auto still = std::find_if(modes.begin(),modes.end(),[](const auto& table) { return table.first.ends_with("Still capture"); });
    if (modes.size() < 2 || still == modes.end()) throw std::runtime_error("The case booklet omitted the HDR machine's still table");

    map.suspend_walk_for_verification();
    scene.look(.001,0.);
    if (!scene.using_walk_recovery() || scene.map_machine.get() != &map)
        throw std::runtime_error("Walk recovery disconnected the live machine controls");
    aim_booklet();
    if (scene.aimed_case_booklet() != &cover) throw std::runtime_error("The booklet could not be reached with SDL walk recovery");
    RackPage page(scene,cover);
    for (const auto& [table,mode] : modes)
        if (!page.select_table(table)) throw std::runtime_error("Missing booklet table " + table);
    page.select_table(still->first);
    page.key(SDL_SCANCODE_SPACE);
    page.key(SDL_SCANCODE_RETURN);
    auto expected = modes;
    expected[still-modes.begin()].second = still->second == 3 ? -1 : still->second+1;
    if (map.machine_table_modes(book.machine) != expected ||
        !map.set_machine_table_mode(book.machine,still->first,still->second))
        throw std::runtime_error("Booklet did not update and restore the selected live Nodus table");
    renderer.draw_recovery(640,360,true,0.);
    if (!renderer.submitted_triangles || renderer.frame_has_camera)
        throw std::runtime_error("SDL recovery did not draw a local view for repair");
    std::ofstream report(receipt);
    report << "Opened the HDR case on the workbench and aimed at the booklet taped inside its cover.\n";
    for (const auto& [table,mode] : modes) report << "Table " << table << " (mode " << mode << ")\n";
    report << "Suspended Walk / Collide. SDL returned a repair view, and the booklet changed only its selected Nodus table.\n";
}

struct WalkFrame {
    const Renderer& renderer;
    bool library{}, recovery{};
};

WalkFrame present_walk_frame(Window& window, Scene& scene, PhongWorkerGraphics& worker,
                             std::unique_ptr<Renderer>& local, std::string& render_error,
                             int width, int height, bool changed, double exposure) {
    const auto* map = scene.map_machine.get();
    const auto route = map ? map->phong_renderer() : PhongRenderer::sdl;
    const bool missing_fiber = map && map->phong_renderer_requested() == PhongRenderer::library &&
                               !map->phong_render_cable_seated();
    const auto local_renderer = [&]() -> Renderer& {
        if (!local) local = std::make_unique<Renderer>(scene);
        return *local;
    };
    if (!missing_fiber && !scene.safety_mode()) try {
        if (route == PhongRenderer::library) {
            if (!worker.context) worker.attach(window,scene);
            const auto presented = [&] {
                worker.hold(width,height);
                worker.waiting_since = 0;
                scene.map_machine->phong_profile(worker.renderer->profile_sample);
                render_error.clear();
                return WalkFrame{*worker.renderer,true,false};
            };
            // The game's own frames have fallen behind only when an order has stayed with the worker past the
            // timeout, or no frame has come at all within it. Requests the timing card holds are not behind.
            constexpr std::uint64_t backup_timeout_ns = 1'000'000'000;
            const auto now = SDL_GetTicksNS();
            if (!scene.map_machine->phong_order_in_flight()) worker.in_flight_since = 0;
            else if (!worker.in_flight_since) worker.in_flight_since = now;
            const bool stalled = worker.in_flight_since && now-worker.in_flight_since > backup_timeout_ns;
            const auto hold_last = [&]() -> std::optional<WalkFrame> {
                if (!stalled && worker.renderer && worker.present_held(width,height)) {
                    render_error.clear();
                    return WalkFrame{*worker.renderer,true,false};
                }
                if (worker.renderer || stalled) return std::nullopt;
                // Before the first frame: a blank window until the timeout, then the local draw.
                if (!worker.waiting_since) worker.waiting_since = now;
                if (now-worker.waiting_since > backup_timeout_ns) return std::nullopt;
                glClearColor(0.f,0.f,0.f,1.f);
                glClear(GL_COLOR_BUFFER_BIT);
                render_error.clear();
                return WalkFrame{local_renderer(),true,false};
            };
            if (auto* matrix = scene.map_machine->video_matrix(); matrix && worker.buffered) {
                worker.poll_video(*matrix);
                if (worker.present_video(worker.window_frame,width,height,scene.map_machine.get())) return presented();
                if (const auto held = hold_last()) return *held;
            } else {
                // The order rides the house's next tick; show the newest finished frame meanwhile.
                worker.submit_live({double(width),double(height),changed ? 1. : 0.,exposure});
                if (worker.present_latest(width,height)) return presented();
                if (const auto held = hold_last()) return *held;
                local_renderer().draw(width,height,changed,exposure);
                render_error.clear();
                return {*local,false,false};
            }
        } else {
            local_renderer().draw(width,height,changed,exposure);
            render_error.clear();
            return {*local,false,false};
        }
    } catch (const std::exception& error) {
        if (render_error != error.what()) std::fprintf(stderr,"SDL render recovery: %s\n",error.what());
        render_error = error.what();
        window.restore_context();
        changed = true;
    }
    local_renderer().draw_recovery(width,height,changed,exposure);
    return {*local,false,true};
}

void verify_unplugged_render_fiber(Window& window, Scene& scene, PhongWorkerGraphics& worker,
                                  const std::filesystem::path& receipt) {
    auto& map = *scene.map_machine;
    const auto plug = map.phong_render_cable_part();
    if (!plug || !map.phong_worker_connected() || map.phong_renderer_requested() != PhongRenderer::library)
        throw std::runtime_error("The placed Library render fiber must start connected and selected");
    const auto& part = scene.inventory_parts.at(*plug);
    const auto aim_plug = [&] {
        const auto aim_grip = [&](const Vec& center,const Vec& normal) {
            for (const Vec reach : {normal*.38,normal*.57+Vec{0.,.12,0.},normal*.25+Vec{.12,.10,0.}}) {
                const auto target = unit(reach*-1.);
                scene.place_for_verification(center+reach);
                const auto& walk = scene.walking();
                scene.look((std::atan2(target[2],target[0])-walk.yaw)/walk.sensitivity,
                           (walk.pitch-std::asin(target[1]))/walk.sensitivity);
                if (scene.aimed_inventory_part() == plug) return true;
            }
            return false;
        };
        if (aim_grip(part.center,part.normal)) return;
        for (const auto& grip : part.grips) if (aim_grip(grip.center,grip.normal)) return;
        throw std::runtime_error("Cannot aim at the in-game Phong render plug " + part.identity);
    };
    std::unique_ptr<Renderer> local;
    std::string failure;
    const auto draw = [&](bool changed) {
        return present_walk_frame(window,scene,worker,local,failure,480,270,changed,0.);
    };
    if (!draw(true).library || !SDL_GL_SwapWindow(window.window)) throw std::runtime_error("The Library did not present its connected frame");
    const auto last_machine_receipt = worker.finished.load(std::memory_order_acquire);
    aim_plug();
    if (!scene.use_inventory_part() || !map.inventory_carried_here(*plug) || map.phong_render_cable_seated() ||
        map.phong_worker_connected()) throw std::runtime_error("The unplugged render fiber still exposes a Nodus FIFO");
    constexpr int frames = 24;
    double longest_ms{};
    for (int i=0; i<frames; ++i) {
        const auto start = SDL_GetTicksNS();
        const auto frame = draw(i == 0);
        if (frame.library || !frame.recovery || !frame.renderer.submitted_triangles ||
            !SDL_GL_SwapWindow(window.window)) throw std::runtime_error("SDL did not present with the render cable out");
        longest_ms = std::max(longest_ms,double(SDL_GetTicksNS()-start)*1e-6);
    }
    if (worker.finished.load(std::memory_order_acquire) != last_machine_receipt)
        throw std::runtime_error("The unplugged worker issued a presentation");
    aim_plug();
    if (!scene.use_inventory_part() || map.inventory_carried_here(*plug) || !map.phong_render_cable_seated() ||
        !map.phong_worker_connected() || !draw(true).library || !SDL_GL_SwapWindow(window.window) ||
        worker.finished.load(std::memory_order_acquire) <= last_machine_receipt)
        throw std::runtime_error("Reseating the render plug did not restore the Library presentation");
    std::ofstream report(receipt);
    report << "Pulled the in-game Phong-to-Library optical plug: " << part.identity << '\n'
           << "Nodus FIFO absent while unplugged. SDL presented " << frames << " frames without a machine receipt.\n"
           << "Longest fallback frame at 480x270: " << longest_ms << " ms.\n"
           << "Reseated the same plug in-game. A fresh FIFO carried a new Library presentation.\n";
    map.verify_initial_table_modes(report);
}

void verify_phong_panel(Window& window, Scene& scene, PhongWorkerGraphics& worker,
                        const std::filesystem::path& receipt) {
    auto& map = *scene.map_machine;
    // Give the tone source more than four frames to send before its four-slot FIFO can drain.
    map.idle(.12);
    const auto aim = [&](std::string_view action) {
        const auto control = std::find_if(scene.face_controls.begin(),scene.face_controls.end(),[&](const auto& part) {
            return part.is_phong() && part.action == action;
        });
        if (control == scene.face_controls.end()) throw std::runtime_error("Missing Phong knob " + std::string(action));
        const auto reach = control->normal*.60+control->up*.41;
        const auto heading = unit(reach*-1.);
        scene.place_for_verification(control->center+reach);
        const auto& walk = scene.walking();
        scene.look((std::atan2(heading[2],heading[0])-walk.yaw)/walk.sensitivity,
                   (walk.pitch-std::asin(heading[1]))/walk.sensitivity);
        if (scene.aimed_face_control() != &*control)
            throw std::runtime_error("Cannot aim at the Phong " + std::string(action) + " knob from the aisle");
    };
    const auto click = [&] {
        if (!scene.use_face_control(0,true)) throw std::runtime_error("Cannot grab the Phong knob");
        scene.release_face_control(true);
    };
    const auto original = map.phong_panel();
    aim("ev");
    click();
    aim("softness");
    if (!scene.use_face_control(0,true) || !scene.drag_face_control(-12.))
        throw std::runtime_error("Cannot drag the Phong shadow filter");
    scene.release_face_control(true);
    aim("coverage");
    click();
    aim("aa");
    if (!scene.use_face_control(-1)) throw std::runtime_error("Cannot scroll the Phong AA selector");
    const auto adjusted = map.phong_panel();
    if (adjusted.exposure_trim != original.exposure_trim+.25 || adjusted.shadow_radius != original.shadow_radius+.5 ||
        adjusted.full_shadows == original.full_shadows || adjusted.samples != 2)
        throw std::runtime_error("Phong did not retain its clicked, dragged and scrolled settings");
    // Restore Fast to test the normal walking workload.
    aim("coverage");
    click();
    std::unique_ptr<Renderer> local;
    std::string failure;
    std::ofstream report(receipt);
    const auto adapter = std::exchange(worker.adapter,"unavailable verification adapter");
    const auto recovered = present_walk_frame(window,scene,worker,local,failure,320,180,true,0.);
    worker.adapter = adapter;
    if (!recovered.recovery || failure.empty() || scene.safety_mode() ||
        !present_walk_frame(window,scene,worker,local,failure,320,180,true,0.).library ||
        !failure.empty() || map.phong_renderer() != PhongRenderer::library)
        throw std::runtime_error("A failed Library frame latched SDL recovery");
    report << "A full audio FIFO left the house running. One rejected Library frame used SDL and the next used the same Library route.\n";
    for (const auto mode : {PhongRenderer::library,PhongRenderer::sdl}) {
        if (map.phong_renderer() != mode) {
            aim("renderer");
            click();
        }
        if (map.phong_renderer() != mode) throw std::runtime_error("The Phong renderer selector did not change routes");
        map.phong_profile({0.,0.,0.,-1.,0.,-1.});
        map.idle(1./120.);
        for (int i=0; i<4; ++i) {
            const auto frame = present_walk_frame(window,scene,worker,local,failure,320,180,i==0,0.);
            if (!failure.empty() || frame.library != (mode == PhongRenderer::library) ||
                frame.renderer.panel_settings.samples != 2 || frame.renderer.panel_settings.exposure_trim != adjusted.exposure_trim)
                throw std::runtime_error("The selected renderer did not use the Phong board controls");
            SDL_GL_SwapWindow(window.window);
            map.idle(1./120.);
        }
        const auto digits = map.phong_digits();
        const auto nonzero = [&](int field) {
            const auto glyphs = std::span(digits).subspan(5*field,5);
            return std::any_of(glyphs.begin(),glyphs.end(),[](int mask) { return (mask & 127) && (mask & 127) != 63; });
        };
        if (!(digits[2] & 128) || !(digits[7] & 128) || !nonzero(0) || !nonzero(2) || !nonzero(4))
            throw std::runtime_error("The live route did not feed the GPU, shadow, triangle and light readouts");
        report << (mode == PhongRenderer::library ? "Tensor State Library" : "SDL")
               << " presented with live GPU, shadow, triangle and active-light readouts.\n";
    }
    scene.set_safety_mode(true);
    aim("ev");
    click();
    if (map.phong_panel().exposure_trim != adjusted.exposure_trim+.25)
        throw std::runtime_error("Cannot adjust the Phong setting while the render machines are paused");
    scene.set_safety_mode(false);
    if (map.phong_panel().exposure_trim != adjusted.exposure_trim+.25)
        throw std::runtime_error("The Phong safety-mode adjustment disappeared on resume");
    report << "Clicked exposure, shadows and renderer, dragged the shadow filter, scrolled antialiasing, "
              "and retained an exposure adjustment through SDL Safety and resume.\n";
}

void verify_live_video(Window& window,Scene& scene,PhongWorkerGraphics& worker,
                       const std::filesystem::path& receipt) {
    auto& map = *scene.map_machine;
    auto* matrix = map.video_matrix();
    if (!matrix || !worker.connected(scene)) throw std::runtime_error("The live video boards are missing");
    worker.buffered = true;
    const auto select = [&](int sink,int source) {
        const int steps = source-matrix->selected(sink);
        if (!steps) return;
        if (matrix->sources() > VideoMatrix::map_console_feed) {
            const auto action = sink == VideoMatrix::tv_sink ? "tv_source" :
                                sink == VideoMatrix::projector_sink ? "projector_source" : "shell_source";
            const auto dial = std::find_if(scene.face_controls.begin(),scene.face_controls.end(),[&](const auto& region) {
                return region.machine == "nodus.studio.video.matrix" && region.action == action &&
                       region.owner.ends_with("/video-mixer");
            });
            if (dial == scene.face_controls.end()) throw std::runtime_error("The mixer selector dial is missing");
            scene.place_for_verification(dial->center+dial->normal*.47);
            const auto forward = unit(dial->center-scene.walking().eye());
            const auto& walk = scene.walking();
            scene.look((std::atan2(forward[2],forward[0])-walk.yaw)/walk.sensitivity,
                       (walk.pitch-std::asin(forward[1]))/walk.sensitivity);
            if (scene.aimed_face_control() != &*dial || !scene.use_face_control(steps))
                throw std::runtime_error("Cannot turn the physical video mixer selector");
        } else if (!matrix->select(sink,steps)) throw std::runtime_error("Cannot enqueue the video selector");
        for (int tick=0; tick<24 && matrix->selected(sink)!=source; ++tick) map.idle(1./120.);
        if (matrix->selected(sink) != source) throw std::runtime_error("The mixer board did not select the dial's feed");
    };
    std::ofstream report(receipt);
    for (const auto& feeds : {std::array{0,1},std::array{1,0}}) {
        select(0,feeds[0]);
        select(1,feeds[1]);
        int presented = 0;
        uint64_t last{};
        bool projector_sampled = false;
        for (int tick=0; tick<120 && presented<4; ++tick) {
            map.idle(1./120.);
            worker.poll_video(*matrix);
            const auto shell = worker.window_frame, projector = scene.map_machine->phong_screen(MapMachine::projector_screen);
            if (shell.texture && projector.texture && shell.feed == unsigned(feeds[0]) &&
                projector.feed == unsigned(feeds[1]) && shell.texture != projector.texture &&
                shell.sequence != last && worker.present_video(shell,320,180)) {
                last = shell.sequence;
                ++presented;
                if (!SDL_GL_SwapWindow(window.window)) throw std::runtime_error(SDL_GetError());
            }
            worker.submit({320.,180.,0.,0.});
            projector_sampled = projector_sampled || (projector.texture && projector.feed == unsigned(feeds[1]) &&
                worker.renderer && worker.renderer->projected_video == projector.sequence);
            SDL_Delay(1);
        }
        if (presented != 4 || !projector_sampled)
            throw std::runtime_error("The video matrix did not deliver independent ready feeds");
        report << "SDL selected " << (feeds[0] ? "Studio" : "Player") << " while the wall sampled "
               << (feeds[1] ? "Studio" : "Player") << ". Presented four new ready frames through the output FIFO.\n";
    }
    if (matrix->sources() > VideoMatrix::map_console_feed) {
        constexpr auto console = VideoMatrix::map_console_feed;
        const auto await_frame = [&](int sink) {
            for (int tick=0; tick<240; ++tick) {
                map.idle(1./120.);
                worker.poll_video(*matrix);
                const auto frame = sink == 0 ? worker.window_frame : scene.map_machine->phong_screen(MapMachine::projector_screen);
                if (frame.texture && frame.feed == console &&
                    (sink == 0 || (worker.renderer && worker.renderer->projected_video == frame.sequence)))
                    return frame;
                worker.submit({320.,180.,0.,0.});
                SDL_Delay(1);
            }
            throw std::runtime_error("The Map Console did not reach the selected video output");
        };
        select(0,console);
        const auto frame = await_frame(0);
        if (frame.width != 1920 || frame.height != 1080 || !worker.present_video(frame,320,180) ||
            worker.renderer->last_people.size() < 2)
            throw std::runtime_error("Missing a ready 1080p Map Console feed with the live occupants");
        const Gl gl;
        GLuint read{};
        gl.GenFramebuffers(1,&read);
        gl.BindFramebuffer(GL_READ_FRAMEBUFFER,read);
        gl.FramebufferTexture2D(GL_READ_FRAMEBUFFER,GL_COLOR_ATTACHMENT0,GL_TEXTURE_2D,frame.texture,0);
        read_camera(frame.width,frame.height,receipt.parent_path()/"map-console-dvi.bmp");
        gl.BindFramebuffer(GL_READ_FRAMEBUFFER,0);
        gl.DeleteFramebuffers(1,&read);
        select(0,0);
        select(1,console);
        const auto projected = await_frame(1);
        if (projected.texture != frame.texture)
            throw std::runtime_error("The projector did not receive the same resident Map Console texture");
        report << "Physical Screen and Projector dials routed the live 1920x1080 Map Console DVI feed independently.\n";
    }
    if (matrix->sources()>VideoMatrix::slime_feed) {
        const auto aim_slime=[&](std::string_view action,int steps) {
            const auto control=std::ranges::find_if(scene.face_controls,[&](const auto& part) {
                return (part.machine=="nodus.studio.slime.panel" || part.machine=="nodus.studio.dt.panel") &&
                    part.action==action;
            });
            if (control==scene.face_controls.end()) throw std::runtime_error("Missing Slime Core faceplate control");
            scene.place_for_verification(control->center+control->normal*.43);
            const auto forward=unit(control->center-scene.walking().eye());
            const auto& walk=scene.walking();
            scene.look((std::atan2(forward[2],forward[0])-walk.yaw)/walk.sensitivity,
                       (walk.pitch-std::asin(forward[1]))/walk.sensitivity);
            if (scene.aimed_face_control()!=&*control || !scene.use_face_control(steps))
                throw std::runtime_error("Cannot operate Slime Core's "+std::string(action)+" control");
        };
        for (const auto& part:scene.inventory_parts) {
            if (part.override_interface!="slime.core" ||
                (!part.override_socket && part.fabrication_key!="slime-batch")) continue;
            scene.place_for_verification(part.center+part.normal*.43);
            const auto heading=unit(part.center-scene.walking().eye());
            const auto& walk=scene.walking();
            scene.look((std::atan2(heading[2],heading[0])-walk.yaw)/walk.sensitivity,
                       (walk.pitch-std::asin(heading[1]))/walk.sensitivity);
            if (scene.aimed_inventory_part()!=std::size_t(&part-scene.inventory_parts.data()))
                throw std::runtime_error("Cannot reach "+part.label+" on the Slime faceplate");
        }
        const auto has_timing_knobs=std::ranges::any_of(scene.face_controls,[](const auto& part) {
            return part.machine=="nodus.studio.dt.panel" && part.action=="dt_window";
        });
        if (has_timing_knobs) {
            for (const auto* action : {"dt_window","dt_max_step"}) {
                const auto start=map.slime_readout(action);
                aim_slime(action,1);
                if (map.slime_readout(action)==start)
                    throw std::runtime_error("Slime timing knob did not reach the dt board");
                aim_slime(action,-1);
            }
            report << "Both physical timing knobs changed and restored their dt board parameters.\n";
            if (std::ranges::any_of(scene.face_controls,[](const auto& part) {
                return part.machine=="nodus.studio.dt.panel" && part.action=="dt_delay";
            })) {
                const auto start=map.slime_readout("dt_delay");
                aim_slime("dt_delay",2);
                if (map.slime_readout("dt_delay")==start)
                    throw std::runtime_error("The physical Delay knob did not change the Nodus run ratio");
                aim_slime("dt_delay",-2);
                report << "The physical Delay knob changed and restored the native Nodus table run ratio.\n";
            }
        }
        aim_slime("initial_x",1);
        aim_slime("reset",0);
        map.verify_slime(report,aim_slime);
        auto* local=map.dt_video_matrix();
        const auto mixer_knob=std::ranges::find_if(scene.face_controls,[](const auto& part) {
            return part.machine=="nodus.studio.video.dt_matrix" && part.action=="dt_output_source";
        });
        if (!local || mixer_knob==scene.face_controls.end() || local->source_label(0)!="Slime")
            throw std::runtime_error("Missing the DT rack's video mixer and default Slime feed");
        scene.place_for_verification(mixer_knob->center+mixer_knob->normal*.43);
        const auto mixer_heading=unit(mixer_knob->center-scene.walking().eye());
        const auto& mixer_walk=scene.walking();
        scene.look((std::atan2(mixer_heading[2],mixer_heading[0])-mixer_walk.yaw)/mixer_walk.sensitivity,
                   (mixer_walk.pitch-std::asin(mixer_heading[1]))/mixer_walk.sensitivity);
        if (scene.aimed_face_control()!=&*mixer_knob || !scene.use_face_control(1))
            throw std::runtime_error("Cannot turn the DT video mixer's physical selector");
        for (int tick=0;tick<8 && local->source_label(0)!="Aux";++tick) map.idle(0.);
        if (local->source_label(0)!="Aux" || !scene.use_face_control(-1))
            throw std::runtime_error("The DT mixer did not select Aux and return to Slime");
        for (int tick=0;tick<8 && local->source_label(0)!="Slime";++tick) map.idle(0.);
        if (local->source_label(0)!="Slime") throw std::runtime_error("The DT mixer did not return to Slime");
        report << "Turned the DT rack mixer to Aux and back before feeding Slime into the house mixer.\n";
        select(0,VideoMatrix::slime_feed);
        select(1,VideoMatrix::slime_feed);
        std::uint64_t last{};
        int delivered{};
        VideoFrame frame{};
        for (int tick=0;tick<240 && delivered<4;++tick) {
            map.idle(1./120.);
            worker.poll_video(*matrix);
            frame=worker.window_frame;
            const auto projector=scene.map_machine->phong_screen(MapMachine::projector_screen);
            if (frame.feed==VideoMatrix::slime_feed && frame.texture && frame.sequence!=last &&
                projector.sequence==frame.sequence && worker.present_video(frame,320,180)) {
                last=frame.sequence;
                ++delivered;
                if (!SDL_GL_SwapWindow(window.window)) throw std::runtime_error(SDL_GetError());
            }
            worker.submit({320.,180.,0.,0.});
            SDL_Delay(1);
        }
        if (delivered!=4 || frame.width!=SlimeGeometry::width || frame.height!=SlimeGeometry::height)
            throw std::runtime_error("Slime Phong DVI did not deliver both mixer routes");
        const Gl gl;
        GLuint read{};
        gl.GenFramebuffers(1,&read);
        gl.BindFramebuffer(GL_READ_FRAMEBUFFER,read);
        gl.FramebufferTexture2D(GL_READ_FRAMEBUFFER,GL_COLOR_ATTACHMENT0,GL_TEXTURE_2D,frame.texture,0);
        const auto pixels=read_camera(frame.width,frame.height,receipt.parent_path()/"slime-dvi.bmp");
        gl.BindFramebuffer(GL_READ_FRAMEBUFFER,0);
        gl.DeleteFramebuffers(1,&read);
        const auto rgba=std::as_bytes(std::span(pixels));
        unsigned widest{};
        for (unsigned y=0;y<frame.height;++y) {
            unsigned lit{};
            for (unsigned x=0;x<frame.width;++x) {
                const auto pixel=4*(y*frame.width+x);
                const auto red=std::to_integer<int>(rgba[pixel]);
                const auto green=std::to_integer<int>(rgba[pixel+1]);
                if (green>70 && green>red+12) ++lit;
            }
            widest=std::max(widest,lit);
        }
        if (widest<16) throw std::runtime_error("Slime DVI rendered only "+std::to_string(widest)+" lit pixels across");
        report << "The lit Slime body spanned " << widest << " pixels across the DVI image.\n";
        if (!matrix->seat_slime_dvi(false)) throw std::runtime_error("Slime DVI did not disconnect");
        for (int tick=0;tick<8;++tick) {
            map.idle(1./120.);
            worker.poll_video(*matrix);
        }
        if (worker.window_frame.texture || scene.map_machine->phong_screen(MapMachine::projector_screen).texture || !matrix->seat_slime_dvi(true))
            throw std::runtime_error("An unplugged Slime DVI held a live signal");
        bool resumed=false;
        for (int tick=0;tick<32 && !resumed;++tick) {
            map.idle(1./120.);
            worker.poll_video(*matrix);
            worker.submit({320.,180.,0.,0.});
            const auto screen=worker.window_frame, projector=scene.map_machine->phong_screen(MapMachine::projector_screen);
            resumed=screen.texture && screen.feed==VideoMatrix::slime_feed && screen.sequence>frame.sequence &&
                screen.sequence==projector.sequence;
            SDL_Delay(1);
        }
        if (!resumed) throw std::runtime_error("Slime did not resume after reconnecting the mixer DVI");
        report << "Slime Geometry to Studio Phong to both physical mixer outputs, 640x360 DVI-D. "
                  "Unplugging cleared both outputs and reconnecting delivered a new frame.\n";
    }
    if (matrix->sink_count()>VideoMatrix::tv_sink && matrix->sources()>VideoMatrix::slime_feed) {
        constexpr auto tv=VideoMatrix::tv_sink;
        select(VideoMatrix::shell_sink,0);
        select(VideoMatrix::projector_sink,matrix->sources());
        select(tv,VideoMatrix::slime_feed);
        int received{};
        std::uint64_t last{};
        bool sampled=false;
        for (int tick=0;tick<240 && (received<4 || !sampled);++tick) {
            map.idle(1./120.);
            worker.poll_video(*matrix);
            const auto frame=scene.map_machine->phong_screen(MapMachine::lab_tv_screen);
            const auto player=worker.window_frame;
            if (player.texture && player.feed==0) worker.present_video(player,320,180);
            worker.submit({640.,360.,0.,0.});
            if (frame.feed==VideoMatrix::slime_feed && frame.texture) {
                if (frame.sequence!=last) {
                    last=frame.sequence;
                    ++received;
                }
                sampled=sampled || (worker.renderer && worker.renderer->televised_video==frame.sequence);
            }
            SDL_Delay(1);
        }
        if (received<4 || !sampled || worker.window_frame.feed!=0 ||
            scene.map_machine->phong_screen(MapMachine::projector_screen).sequence)
            throw std::runtime_error("The Lab TV did not show Slime independently of the Screen and Projector");
        if (!scene.lab_tv) throw std::runtime_error("The Lab TV has no physical display");
        const auto& screen=*scene.lab_tv;
        scene.place_for_verification(screen.center+screen.normal*.72);
        const auto heading=unit(screen.center-scene.walking().eye());
        const auto& walk=scene.walking();
        scene.look((std::atan2(heading[2],heading[0])-walk.yaw)/walk.sensitivity,
                   (walk.pitch-std::asin(heading[1]))/walk.sensitivity);
        const auto photograph = [&](const std::filesystem::path& path) {
            auto last_view=worker.window_frame.sequence;
            int views{};
            for (int tick=0;tick<100;++tick) {
                worker.submit({640.,360.,tick==0 ? 1. : 0.,0.});
                map.idle(1./120.);
                worker.poll_video(*matrix);
                const auto view=worker.window_frame;
                if (view.texture && view.feed==0 && view.sequence!=last_view && view.width==640 && view.height==360) {
                    last_view=view.sequence;
                    // The double buffer may still hold frames from before the camera moved or the cable changed.
                    if (++views<3) continue;
                    const Gl gl;
                    GLuint framebuffer{};
                    gl.GenFramebuffers(1,&framebuffer);
                    gl.BindFramebuffer(GL_READ_FRAMEBUFFER,framebuffer);
                    gl.FramebufferTexture2D(GL_READ_FRAMEBUFFER,GL_COLOR_ATTACHMENT0,GL_TEXTURE_2D,view.texture,0);
                    auto pixels=read_camera(view.width,view.height,path);
                    gl.BindFramebuffer(GL_READ_FRAMEBUFFER,0);
                    gl.DeleteFramebuffers(1,&framebuffer);
                    return pixels;
                }
                SDL_Delay(1);
            }
            throw std::runtime_error("The Player feed did not render the Lab TV");
        };
        const auto on=photograph(receipt.parent_path()/"lab-tv-slime.bmp");
        if (!matrix->seat_tv_dvi(false)) throw std::runtime_error("Cannot unplug the Lab TV's DVI");
        for (int tick=0;tick<60 && scene.map_machine->phong_screen(MapMachine::lab_tv_screen).texture;++tick)
            map.idle(1./120.);
        if (scene.map_machine->phong_screen(MapMachine::lab_tv_screen).texture)
            throw std::runtime_error("The Lab TV's unplugged DVI did not clear the screen");
        const auto off=photograph({});
        const auto on_bytes=std::as_bytes(std::span(on)), off_bytes=std::as_bytes(std::span(off));
        int widest_tv_row{};
        for (int y=100;y<260;++y) {
            int lit{};
            for (int x=220;x<420;++x) {
                const auto pixel=4*(y*640+x);
                const auto green=std::to_integer<int>(on_bytes[pixel+1]);
                const auto red=std::to_integer<int>(on_bytes[pixel]);
                const auto unplugged=std::to_integer<int>(off_bytes[pixel+1]);
                if (green>red+18 && green>unplugged+18) ++lit;
            }
            widest_tv_row=std::max(widest_tv_row,lit);
        }
        if (widest_tv_row<4 || !matrix->seat_tv_dvi(true))
            throw std::runtime_error("Slime lit only "+std::to_string(widest_tv_row)+" TV pixels across in the Player view");
        report << "The Lab TV selector routed four Slime frames to its physical screen while the player "
                  "and Blueprint projector stayed on their own feeds. Unplugging cleared the TV, including "
                  "in the rendered Player view, where the lit body spanned " << widest_tv_row << " pixels across.\n";
    }
    if (map.slime_position("particle_scene")) {
        select(VideoMatrix::shell_sink,VideoMatrix::slime_feed);
        const auto prior=worker.window_frame.sequence;
        if (!map.slime_control("particle_scene",1)) throw std::runtime_error("Cannot start Slime particles");
        VideoFrame particles{};
        for (int tick=0;tick<48 && !particles.sequence;++tick) {
            map.idle(1./120.);
            worker.submit({320.,180.,0.,0.});
            worker.poll_video(*matrix);
            const auto* scene_shape=map.slime_geometry();
            const auto sample=worker.window_frame;
            if (scene_shape && scene_shape->cloud.count==SLIME_PARTICLE_COUNT &&
                sample.texture && sample.feed==VideoMatrix::slime_feed &&
                sample.sequence>prior)
                particles=sample;
            SDL_Delay(1);
        }
        if (!particles.sequence) throw std::runtime_error("The Slime particle view did not produce a DVI frame");
        const Gl gl;
        GLuint framebuffer{};
        gl.GenFramebuffers(1,&framebuffer);
        gl.BindFramebuffer(GL_READ_FRAMEBUFFER,framebuffer);
        gl.FramebufferTexture2D(GL_READ_FRAMEBUFFER,GL_COLOR_ATTACHMENT0,GL_TEXTURE_2D,particles.texture,0);
        const auto pixels=read_camera(particles.width,particles.height,receipt.parent_path()/"slime-particles-dvi.bmp");
        gl.BindFramebuffer(GL_READ_FRAMEBUFFER,0);
        gl.DeleteFramebuffers(1,&framebuffer);
        const auto rgba=std::as_bytes(std::span(pixels));
        unsigned drawn{};
        for (std::size_t i=0;i<rgba.size();i+=4)
            if (std::to_integer<int>(rgba[i+1])>std::to_integer<int>(rgba[i])+18) ++drawn;
        if (drawn<500) throw std::runtime_error("The Slime particle frame has insufficient visible samples");
        report << "The 65,536 samples reached Phong by FIFO and rendered a live DVI frame with "
               << drawn << " lit pixels.\n";
    }
    report << "Both routes used resident GPU textures. The SDL blit used ready frames without a producer fence wait.\n";
}

void verify_lab_vcr(Scene& scene,PhongWorkerGraphics& worker,const std::filesystem::path& receipt) {
    auto& map=*scene.map_machine;
    auto* matrix=map.video_matrix();
    if (!matrix || !matrix->recorder() || !worker.connected(scene))
        throw std::runtime_error("The Lab VCR needs the placed Phong DVI output and a GPU worker");
    auto& vcr=*matrix->recorder();
    worker.buffered=true;
    const auto press=[&](std::string_view action,int steps=0) {
        const auto control=std::ranges::find_if(scene.face_controls,[&](const auto& part) {
            return part.machine=="nodus.studio.vcr" && part.action==action;
        });
        if (control==scene.face_controls.end()) throw std::runtime_error("Missing Lab VCR faceplate control");
        scene.place_for_verification(control->center+control->normal*.43);
        const auto forward=unit(control->center-scene.walking().eye());
        const auto& walk=scene.walking();
        scene.look((std::atan2(forward[2],forward[0])-walk.yaw)/walk.sensitivity,
                   (walk.pitch-std::asin(forward[1]))/walk.sensitivity);
        if (scene.aimed_face_control()!=&*control || !scene.use_face_control(steps))
            throw std::runtime_error("Cannot operate the Lab VCR "+std::string(action)+" control");
    };
    const auto dial=[&](std::string_view action,int steps=0) {
        if (!map.slime_control(action,steps))
            throw std::runtime_error("Cannot set Slime Core "+std::string(action));
    };
    const auto flush=[&] {
        for (int i=0;i<6;++i) map.idle(0.);
    };
    const auto capture=[&] {
        const auto before=vcr.frames();
        map.idle(.02);
        map.idle(.02);
        for (int attempt=0;attempt<60 && vcr.frames()==before;++attempt) {
            worker.submit({320.,180.,0.,0.});
            map.idle(0.);
            worker.poll_video(*matrix);
            SDL_Delay(1);
        }
        if (vcr.frames()==before)
            throw std::runtime_error("The Lab VCR stopped receiving the Phong DVI signal at frame " +
                                     std::to_string(before)+" · "+vcr.status());
    };
    const auto stop=[&] {
        press("stop");
        for (int i=0;i<3000 && vcr.encoding();++i) {
            SDL_Delay(10);
            vcr.poll();
        }
        if (vcr.encoding() || vcr.output().empty() || !std::filesystem::is_regular_file(vcr.output()))
            throw std::runtime_error("The Lab VCR could not finish its recording · "+vcr.status());
        return vcr.output();
    };
    for (int sink:{VideoMatrix::tv_sink,VideoMatrix::shell_sink}) {
        const int steps=VideoMatrix::slime_feed-matrix->selected(sink);
        if (steps && !matrix->select(sink,steps))
            throw std::runtime_error("Cannot monitor the Lab VCR's input");
    }
    dial("initial_x",-18);
    dial("length",-23);
    dial("size",-8);
    dial("pointer_x",16);
    dial("pointer_y",4);
    dial("reset");
    flush();
    press("record");
    if (!vcr.active()) throw std::runtime_error("Cannot start APNG recording · "+vcr.status());
    for (int i=0;i<124;++i) {
        if (i==15 || i==34 || i==51 || i==75) dial("hold");
        if (i==45) dial("pointer_x",-61);
        capture();
    }
    const auto apng=stop();
    const auto apng_frames=vcr.frames();
    if (apng.extension()!=".png" || scene.map_machine->phong_screen(MapMachine::lab_tv_screen).feed!=VideoMatrix::slime_feed)
        throw std::runtime_error("APNG recording did not run alongside the Lab TV");
    press("codec",1);
    if (!matrix->seat_slime_dvi(false)) throw std::runtime_error("Cannot isolate the recorder from the mixer");
    dial("reset");
    flush();
    press("record");
    for (int i=0;i<8;++i) capture();
    const auto mjpeg=stop();
    if (mjpeg.extension()!=".avi" || !matrix->seat_slime_dvi(true))
        throw std::runtime_error("The direct Phong DVI route did not produce an MJPEG AVI");
    press("codec",1);
    std::ofstream report(receipt);
    report << "Phong DVI to Lab VCR, selected and captured at the placed recorder; TV kept its Slime feed.\n"
           << "APNG " << apng_frames << " frames, " << VideoRecorder::frame_rate << " fps " << apng.string() << '\n'
           << "MJPEG with the mixer cable removed " << mjpeg.string() << '\n';
    if (!report) throw std::runtime_error("Cannot write the Lab VCR verification receipt");
}

void verify_light_profiles(Scene& scene, Renderer& renderer, const std::filesystem::path& receipt) {
    auto& map = *scene.map_machine;
    const auto run = [&](std::string_view action,int steps) {
        const auto control = std::find_if(scene.face_controls.begin(),scene.face_controls.end(),
            [&](const auto& item) { return item.machine == "nodus.studio.light.panel" && item.action == action; });
        if (control == scene.face_controls.end()) throw std::runtime_error("Missing Light panel " + std::string(action));
        const auto direction = control->normal * -1.;
        scene.place_for_verification(control->center+control->normal*.43);
        const auto& walk = scene.walking();
        scene.look((std::atan2(direction[2],direction[0])-walk.yaw)/walk.sensitivity,
                   (walk.pitch-std::asin(direction[1]))/walk.sensitivity);
        const auto revision = map.light_mix_revision();
        if (scene.aimed_face_control() != &*control || !scene.use_face_control(steps))
            throw std::runtime_error("Light's faceplate action missed " + std::string(action));
        for (int tick = 0; tick < 120 && map.light_mix_revision() == revision; ++tick) map.idle(1./120.);
        if (map.light_mix_revision() != revision+1)
            throw std::runtime_error("Light's DB-25 did not carry " + std::string(action));
    };
    const auto close = [](double a,double b) { return std::abs(a-b) < 1e-9; };
    if (!scene.light_profile_screen || map.light_mix_display().rows.size() < 3)
        throw std::runtime_error("Missing Light's installed profile LCD or source list");
    std::vector<double> falloff;
    falloff.reserve(scene.lights.size());
    for (const auto& light:scene.lights) {
        const auto value=map.light_mix(light.profile,light.group).falloff;
        if (!close(value,light.profile.starts_with("led-lens-") ? 6. : 2.))
            throw std::runtime_error("Light device started with the wrong profile falloff");
        falloff.push_back(value);
    }
    run("source_select",1);
    run("source_adjust",2);
    auto display = map.light_mix_display();
    for (const auto& row : display.rows) {
        if (!close(row.value.intensity,row.selected ? 1.1 : 1.))
            throw std::runtime_error("Light profile intensity changed outside the selected profile");
    }
    run("source_priority",0);
    run("source_adjust",3);
    display = map.light_mix_display();
    for (const auto& row : display.rows) {
        if (!close(row.value.priority,row.selected ? 3. : 0.))
            throw std::runtime_error("Light priority changed outside the selected profile");
    }
    run("source_group",0);
    run("source_all",0);
    run("source_falloff",-4);
    display = map.light_mix_display();
    if (!display.all || !display.grouped || !display.priority)
        throw std::runtime_error("Light profile panel did not retain the group and All controls");
    for (std::size_t index=0;index<scene.lights.size();++index) {
        const auto& light=scene.lights[index];
        if (!close(map.light_mix(light.profile,light.group).falloff,falloff[index]-.4))
            throw std::runtime_error("Light's All falloff missed a registered source");
    }
    renderer.draw(480,270,true,0.);
    std::ofstream report(receipt);
    report << "Light LCD on the placed control panel shows " << display.rows.size() << " source groups.\n"
           << "Faceplate Select, Adjust, Priority, Group, All and Falloff reached the Light board across its DB-25.\n"
           << "Selected-profile adjustment stayed local. All lowered each light's existing falloff by 0.4.\n";
}

void verify_route_trace(Scene& scene,const std::filesystem::path& receipt) {
    auto& map=*scene.map_machine;
    auto* root=map.house_graph();
    auto* video=map.video_matrix();
    if (!root || !video) throw std::runtime_error("Route trace needs the placed video matrix");

    NodusHeadlessGraph *mixer{},*player{},*console{};
    std::vector<NodusHeadlessGraph*> canvases{root};
    for (std::size_t i=0;i<canvases.size();++i) {
        auto* canvas=canvases[i];
        for (int module=0;module<nodus_headless_get_module_count(canvas);++module) {
            GP_CanvasModuleDesc desc{};
            if (!nodus_headless_get_module_desc(canvas,module,&desc)) continue;
            for (int row=0;row<nodus_headless_get_module_row_count(canvas,module);++row) {
                auto* child=nodus_headless_row_canvas(canvas,module,row);
                if (!child || std::ranges::find(canvases,child)!=canvases.end()) continue;
                canvases.push_back(child);
                const std::string_view label(desc.label);
                if (label.ends_with("video-mixer.main")) mixer=child;
                if (label.ends_with("video-mixer.buffer_player")) player=child;
                if (label.ends_with("video-mixer.buffer_map")) console=child;
            }
        }
    }
    if (!mixer || !player || !console || !video->map_dvi_seated())
        throw std::runtime_error("Route trace could not locate the video buffers and the Map Console DVI");
    std::ofstream report(receipt);
    const auto groups=[&] {
        return std::accumulate(canvases.begin(),canvases.end(),0,[](int sum,auto* graph) {
            return sum+nodus_headless_meta_count(graph);
        });
    };
    const auto original_groups=groups();
    {
        RouteTrace trace(root,player,0,true);
        if (groups()<=original_groups) throw std::runtime_error("No live meta observers on the trace");
        const auto shell=std::ranges::find_if(trace.hops(),[&](const auto& hop) {
            return hop.graph==mixer && hop.to.ends_with(" : shell_video") && hop.direction==1 && hop.via_tool;
        });
        if (trace.hops().size()<4 || shell==trace.hops().end())
            throw std::runtime_error("Video buffer trace did not reach the mixer and its shell output");
        bool displayed=false;
        for (std::uint64_t sequence=100;sequence<105;++sequence) {
            displayed=false;
            if (!video->publish({sequence,0,320,180,0}))
                throw std::runtime_error("Cannot publish the verification frame");
            for (int tick=0;tick<12;++tick) {
                map.idle(1./120.);
                std::size_t size{};
                for (VideoFrame frame{}; nodus_headless_canvas_port_consume(video->shell_canvas(),
                        video->shell_port(),&frame,sizeof(frame),&size);)
                    if (size==sizeof(frame) && frame.sequence==sequence) displayed=true;
            }
            if (!trace.sample()) throw std::runtime_error("The video trace lost an edge during verification");
        }
        if (!displayed || !shell->writes || *shell->writes<5 || !shell->writes_per_second ||
            *shell->writes_per_second<=0. || !shell->reads || *shell->reads!=*shell->writes)
            throw std::runtime_error("The video trace did not observe distinct samples on the live shell FIFO");
        report << "Player video crossed the buffer canvas boundary and mixer tool row. "
               << *shell->writes << " samples were written and read at the shell output.\n";
        for (const auto& hop : trace.hops()) {
            report << hop.direction << " " << hop.from << " > " << hop.to;
            if (hop.writes) report << " writes " << *hop.writes << " reads " << *hop.reads;
            report << '\n';
        }
    }
    if (groups()!=original_groups) throw std::runtime_error("The route trace left observers installed");
    const auto reaches_console=[](const RouteTrace& trace) {
        return std::ranges::any_of(trace.hops(),[](const auto& hop) {
            return hop.from.ends_with(" : console_dvi");
        });
    };
    {
        RouteTrace seated(root,console,0,true);
        if (!reaches_console(seated)) throw std::runtime_error("The seated Map Console DVI is missing from the trace");
    }
    if (!video->seat_map_dvi(false)) throw std::runtime_error("Cannot unplug the Map Console DVI");
    {
        RouteTrace unplugged(root,console,0,true);
        if (reaches_console(unplugged)) throw std::runtime_error("An unplugged video cable still appeared connected");
    }
    if (!video->seat_map_dvi(true) || groups()!=original_groups)
        throw std::runtime_error("Cannot restore the Map Console DVI and observer state");
    report << "Unplugging the Map Console DVI removed its upstream route. "
              "Closing the trace removed its meta observers.\n";
}

void verify_house_clock(Scene& scene, const std::filesystem::path& receipt) {
    const auto clock=std::find_if(scene.face_controls.begin(),scene.face_controls.end(),[](const auto& control) {
        return control.machine=="clock" && control.action=="open";
    });
    if (clock == scene.face_controls.end() || clock->normal[0] > -.9 ||
        std::abs(clock->half[0]-clock->half[1]) > .002)
        throw std::runtime_error("Missing the vestibule clock's room-facing dial");
    scene.place_for_verification(clock->center+clock->normal*.60);
    const auto direction=clock->normal*-1.;
    const auto& walk=scene.walking();
    scene.look((std::atan2(direction[2],direction[0])-walk.yaw)/walk.sensitivity,
               (walk.pitch-std::asin(direction[1]))/walk.sensitivity);
    if (scene.aimed_face_control() != &*clock)
        throw std::runtime_error("The vestibule clock could not be aimed at");
    auto* root=scene.map_machine->house_graph();
    HouseClockPage page(scene);
    if (page.canvas_count() < 3) throw std::runtime_error("House clock did not discover nested canvases");
    page.select(1);
    page.select(-1);
    page.rows();
    page.rows();
    int before{};
    if (!nodus_headless_get_module_exec_mode(root,0,&before)) throw std::runtime_error("Missing root table");
    const int mode=before == 1 ? 0 : 1;
    page.execution_mode(mode);
    int after{};
    if (!nodus_headless_get_module_exec_mode(root,0,&after) || after != mode)
        throw std::runtime_error("House clock did not change the actual root table");
    page.execution_mode(before);
    auto* canvas=nodus_headless_canvas_context(root);
    int skip{};
    if (!gp_canvas_get_module_exec_skip_count(canvas,0,&skip)) throw std::runtime_error("Missing root cadence");
    page.cadence(1);
    int adjusted{};
    if (!gp_canvas_get_module_exec_skip_count(canvas,0,&adjusted) || adjusted != skip+1)
        throw std::runtime_error("House clock did not change the actual root table cadence");
    page.cadence(-1);
    page.visual();
    page.cadence(1);
    if (!gp_canvas_get_module_exec_skip_count(canvas,0,&adjusted) || adjusted != skip+1)
        throw std::runtime_error("The timing graph did not change the selected table cadence");
    page.cadence(-1);
    page.trace();
    page.refresh(SDL_GetTicksNS());
    page.trace();
    page.visual();

    page.quartz();
    page.quartz();
    const bool slime_timing=page.find_slime();
    if (slime_timing) {
        if (!scene.map_machine->dt_local_clock() ||
            std::ranges::none_of(scene.timing_crystals,[](const auto& crystal) {
                return crystal.board.ends_with("/dt-system.main");
            }))
            throw std::runtime_error("The House Clock could not find the DT System's fitted crystal");
        auto& map=*scene.map_machine;
        const auto original_mode=page.selected_execution_mode();
        const auto original_dt=map.slime_readout("dt_window");
        const auto original_ratio=map.slime_readout("dt_delay");
        page.cadence(2);
        const auto adjusted_ratio=map.slime_readout("dt_delay");
        if (adjusted_ratio==original_ratio || !page.slime_command("dt_delay",-2) ||
            map.slime_readout("dt_delay")!=original_ratio)
            throw std::runtime_error("The clock and physical Delay action do not share the same Nodus run ratio");
        page.execution_mode(3);
        for (int tick=0;tick<4;++tick) map.idle(0.);
        if (!page.slime_command("dt_window",1)) throw std::runtime_error("The clock could not adjust the Slime dt board");
        for (int tick=0;tick<4;++tick) map.idle(0.);
        if (map.slime_readout("dt_window")==original_dt || !page.slime_command("dt_window",-1))
            throw std::runtime_error("The Slime dt board did not act on the clock's command");
        for (int tick=0;tick<4;++tick) map.idle(0.);
        if (map.slime_readout("dt_window")!=original_dt)
            throw std::runtime_error("The Slime dt setting did not restore");
        for (int tick=0;tick<12;++tick) map.idle(1./120.);
        page.execution_mode(original_mode);
        if (page.selected_execution_mode()!=original_mode)
            throw std::runtime_error("The clock did not restore Slime's execution mode");
    }
    const auto* meter=scene.house_power.control("meter");
    if (!meter || !scene.house_power.booted()) throw std::runtime_error("Missing the house utility meter");
    HousePowerPage meter_page(scene.house_power,*meter);
    meter_page.key(SDL_SCANCODE_G);
    meter_page.key(SDL_SCANCODE_DOWN);
    meter_page.key(SDL_SCANCODE_G);

    if (!scene.office_tower) throw std::runtime_error("Missing the placed office CPU tower");
    scene.place_for_verification(*scene.office_tower+Vec{0.,-.10,.60});
    const auto target=*scene.office_tower-scene.walking().eye();
    const auto& office_walk=scene.walking();
    scene.look((std::atan2(target[2],target[0])-office_walk.yaw)/office_walk.sensitivity,
               (office_walk.pitch-std::atan2(target[1],std::hypot(target[0],target[2])))/office_walk.sensitivity);
    if (!scene.aimed_office_tower() ||
        scene.map_machine->request_game_popup(popup_offer(GamePopup::office_profile))!=GamePopup::office_profile)
        throw std::runtime_error("The office CPU tower could not be opened");
    {
        HouseClockPage tower(scene,true);
        auto& map=*scene.map_machine;
        for (int i=0;i<8;++i) map.idle(1./120.);
        tower.refresh(SDL_GetTicksNS());
        for (int i=0;i<8;++i) map.idle(1./120.);
        tower.refresh(SDL_GetTicksNS());
        if (!tower.observed_work()) throw std::runtime_error("The office CPU tower did not observe Nodus wall time");
        for (std::size_t i=1;i<tower.canvas_count() && !tower.observed_memory();++i) tower.select(1);
        if (!tower.observed_memory()) throw std::runtime_error("The office CPU tower could not find retained board fields");
    }
    std::ofstream report(receipt);
    if (slime_timing)
        report << "The clock and physical Delay action edited the same native Slime run ratio. "
                  "The clock adjusted the managed window, exercised Free and restored the table settings.\n";
    report << "Opened the clock timing graph and utility-meter power graph. The placed office CPU tower "
              "opened through Game Events and displayed live table wall time and retained field bytes.\n";
    report << "Aimed at the vestibule clock. Opened the live house Nodus graph and "
           << page.canvas_count()-1 << " nested canvases. Changed and restored a root table's mode and cadence.\n";
}

void verify_room_clock_render(Scene& scene,Renderer& renderer,const std::filesystem::path& receipt) {
    auto& map=*scene.map_machine;
    std::ofstream report(receipt);
    map.verify_room_timing(report);
    const PhongView camera{{0.,0.,0.},{0.,0.,1.},60.,1.,0.};
    Light sample;
    sample.color={1.,1.,1.};
    sample.intensity=.1;
    sample.position={8.,0.,3.};
    if (!ViewRack::light_intersects_view(sample,{1.,0.,2.},camera,.001,.055,12.) ||
        ViewRack::light_intersects_view(sample,{1.,0.,6.},camera,.001,.055,12.))
        throw std::runtime_error("Light falloff did not change the cone influence test");
    sample.position={0.,0.,-8.};
    if (ViewRack::light_intersects_view(sample,{1.,0.,6.},camera,.001,.055,12.))
        throw std::runtime_error("Light influence behind the camera entered the view");
    report << "The same light crossed the view-cone threshold as its device falloff changed.\n";
    auto* views=map.views();
    auto moving_camera=camera;
    auto walking_view=scene.view_pose();
    std::array sources{sample,sample};
    sources[0].position={0.,0.,3.};
    const std::array settings{LightMixValue{1.,0.,6.},LightMixValue{1.,0.,6.}};
    for (int turn=0;turn<16;++turn) {
        (void)views->live_light_mask(sources,settings,moving_camera,.055,175.);
        (void)views->update(walking_view,scene.fov,1.,0.,scene.lights.size());
        map.idle(0.);
        moving_camera.eye[0]+=.005;
        walking_view.eye[0]+=.005;
    }
    if (!std::ranges::equal(views->live_light_mask(sources,settings,moving_camera,.055,175.),std::array{1.,0.}))
        throw std::runtime_error("The moving Camera did not receive the Geometry Filter's light mask");
    report << "Camera and Geometry Filter exchanged the influence mask while the view kept moving.\n";

    constexpr int width=640,height=360,frames=12,groups=2;
    struct Timing { double frame,render; };
    std::array<std::vector<Timing>,2> readings;
    std::array<std::uint64_t,2> steps{};
    renderer.hold_profile_digits=true;
    if (map.room_scheduling_enabled()) map.toggle_room_scheduling();
    if (map.room_priority_enabled()) map.toggle_room_priority();
    for (int group=0;group<groups;++group) {
        for (int leg=0;leg<2;++leg) {
            const int priority=(group+leg)%2;
            if (map.room_priority_enabled()!=bool(priority)) map.toggle_room_priority();
            if (map.room_scheduling_enabled()!=bool(priority)) map.toggle_room_scheduling();
            for (int n=0;n<3;++n) {
                map.idle(1./120.);
                renderer.draw(width,height,false,0.);
                glFinish();
            }
            const auto started=map.scheduled_toy_steps();
            for (int n=0;n<frames;++n) {
                const auto start=SDL_GetTicksNS();
                map.idle(1./120.);
                const auto draw=SDL_GetTicksNS();
                renderer.draw(width,height,false,0.);
                glFinish();
                const auto end=SDL_GetTicksNS();
                readings[priority].push_back({double(end-start)*1e-6,double(end-draw)*1e-6});
            }
            steps[priority]+=map.scheduled_toy_steps()-started;
        }
    }
    if (map.room_scheduling_enabled()) map.toggle_room_scheduling();
    if (map.room_priority_enabled()) map.toggle_room_priority();
    for (int setting=0;setting<2;++setting) {
        const auto median=[&](auto member) {
            std::vector<double> values;
            for (const auto& sample:readings[setting]) values.push_back(sample.*member);
            std::ranges::sort(values);
            return (values[values.size()/2]+values[(values.size()-1)/2])*.5;
        };
        report << (setting ? "Map-distance scheduling" : "Continuous toy") << ", "
               << readings[setting].size() << " frames, " << steps[setting] << " Slime windows, "
               << std::fixed << std::setprecision(2) << median(&Timing::frame) << " ms frame median, "
               << median(&Timing::render) << " ms draw-to-GPU-completion median.\n";
    }
}

void verify_generator(Scene& scene, const std::filesystem::path& receipt) {
    auto& power=scene.house_power;
    const auto* control=power.control("generator");
    if (!scene.map_machine || scene.safety_mode() || !scene.generator_pose || !control || !power.generator_available())
        throw std::runtime_error("Generator verification requires the full house and its Engine Sim card");
    scene.place_for_verification(control->center+control->normal*.55);
    const auto direction=control->normal*-1.;
    const auto& walk=scene.walking();
    scene.look((std::atan2(direction[2],direction[0])-walk.yaw)/walk.sensitivity,
               (walk.pitch-std::asin(direction[1]))/walk.sensitivity);
    if (power.aimed(scene.walking().position,scene.heading())!=control)
        throw std::runtime_error("The generator start selector could not be aimed at");
    HousePowerPage panel(power,*control);
    if (!power.utility_closed() || power.read("gen_rpm")!=0.)
        throw std::runtime_error("The generator check needs a new property save with utility service");
    while (power.read("gen_mode")!=1.) panel.key(SDL_SCANCODE_G);
    power.switch_utility();
    if (power.read("source")!=2.) throw std::runtime_error("The inverter did not cover engine startup");
    bool cranked=false;
    const auto update=[&] {
        scene.step_house_power(1./120.);
        scene.map_machine->idle(1./120.);   // the card runs on the house's own tick
        cranked|=power.read("gen_rpm")>0. && power.read("gen_rpm")<500.;
        SDL_Delay(8);
    };
    const auto started=SDL_GetTicks();
    while (!power.generator_ready() && SDL_GetTicks()-started<21000) update();
    if (!power.generator_ready()) throw std::runtime_error("The generator card gave no reading");
    const auto ready=SDL_GetTicks();
    while (power.read("source")!=1. && SDL_GetTicks()-ready<26000) update();
    const auto rpm=power.read("gen_rpm"), output=power.read("gen_output_w");
    if (!cranked || power.read("source")!=1. || rpm<3100. || output<=0. ||
        scene.generator_pose->angle==0. || scene.generator_pose->angle!=power.crank_angle()) {
        std::ostringstream failure;
        failure << "Engine Sim did not drive the installed crank and take the transfer load (" << rpm
                << " rpm, " << output << " W, source " << power.read("source") << ", crank " << cranked << ')';
        throw std::runtime_error(failure.str());
    }
    while (power.read("gen_mode")!=0.) panel.key(SDL_SCANCODE_G);
    const auto stopped=SDL_GetTicks();
    while (power.read("engine_running")>.5 && SDL_GetTicks()-stopped<3500) update();
    if (power.read("source")!=2. || power.read("engine_running")>.5)
        throw std::runtime_error("The generator did not stop and transfer back to the inverter");
    power.switch_utility();
    std::ofstream report(receipt);
    report << "Cold start, crank pose, shaft load, generator transfer and inverter return passed in the full property.\n"
           << "First Engine Sim reading after " << ready-started << " ms.\n"
           << "Loaded crank " << rpm << " rpm, head output " << output << " W.\n";
    if (!report) throw std::runtime_error("Could not write the generator verification receipt");
}

void verify_rack_power(Scene& scene, const std::filesystem::path& receipt) {
    constexpr std::string_view tone="lab_scope_cabinet/scope_cabinet/tone_ch1";
    constexpr std::string_view neighbor="lab_scope_cabinet/scope_cabinet/tone_ch2";
    auto& power=scene.house_power;
    auto* map=scene.map_machine.get();
    const auto cord=std::ranges::find(scene.inventory_parts,tone,&InventoryPart::power_target);
    if (!map || cord==scene.inventory_parts.end() || !power.utility_closed() ||
        power.rack_volts(tone).value_or(0.)<100. || power.rack_volts(neighbor).value_or(0.)<100.)
        throw std::runtime_error("The scope rack needs both supplied tone-generator cords");
    const auto piece=static_cast<std::size_t>(cord-scene.inventory_parts.begin());
    // Six of the house power machine's .25 s steps on its room's clock.
    const auto settle=[&] {
        const auto from=power.revision();
        for (int turn=0;turn<2400 && power.revision()<from+6;++turn) {
            map->idle(1./120.);
            scene.step_house_power(0.);
        }
    };
    settle();
    const auto loaded=power.read("utility_w");
    if (map->use_inventory_part(piece)!=1) throw std::runtime_error("Cannot disconnect the placed power cord");
    settle();
    const auto unplugged=power.read("utility_w");
    if (power.rack_volts(tone).value_or(-1.)!=0. || power.rack_volts(neighbor).value_or(0.)<100. ||
        loaded-unplugged<8.) throw std::runtime_error("Disconnected cord failed to unload the strip: "+
            std::to_string(loaded)+" W before, "+std::to_string(unplugged)+" W after, "+
            std::to_string(power.rack_volts(tone).value_or(-1.))+" V at the disconnected inlet");
    if (map->use_inventory_part(piece)!=2) throw std::runtime_error("Cannot reconnect the placed power cord");
    settle();
    if (power.rack_volts(tone).value_or(0.)<100.) throw std::runtime_error("Reconnected cord stayed unpowered");
    constexpr std::array<std::string_view,2> equipment{
        "equipment/contents/synth_rack/clock","equipment/contents/photo_cabinet/dimmer"};
    const bool equipment_wired=power.rack_volts(equipment.front()).has_value();
    if (equipment_wired) {
        const auto supplied=[&] {
            return std::ranges::all_of(equipment,[&](auto owner) { return power.rack_volts(owner).value_or(0.)>=100.; });
        };
        const auto* transformer=power.transformer_for("equipment");
        auto breakers=power.breakers("house-branch-panel");
        auto feed=std::ranges::find_if(breakers,[](const auto* branch) { return branch->id=="equipment-receptacles"; });
        if (!supplied() || !transformer || transformer->secondary_v<8. || feed==breakers.end())
            throw std::runtime_error("The equipment strips and analog rail need their installed breaker feed");
        power.switch_branch(**feed);
        if (std::ranges::any_of(equipment,[&](auto owner) { return power.rack_volts(owner).value_or(-1.)!=0.; }) ||
            transformer->secondary_v!=0. || power.rack_volts(tone).value_or(0.)<100.)
            throw std::runtime_error("The equipment breaker did not isolate the equipment strips and transformer");
        power.switch_branch(**feed);
        if (!supplied() || transformer->secondary_v<8.)
            throw std::runtime_error("The equipment breaker did not restore the strips and transformer");
    }
    power.switch_utility();
    if (power.rack_volts(tone).value_or(-1.)!=0. || power.volts_at("equipment-receptacles")<100.)
        throw std::runtime_error("The lab rack did not stay isolated from backup power");
    power.switch_utility();
    std::ofstream report(receipt);
    report << "Power arrived through the two installed scope rack cords. Unplugging one removed " << loaded-unplugged
           << " W at the utility meter. Reconnection restored the outlet. The lab rack lost supply during transfer.\n";
    if (equipment_wired)
        report << "The equipment breaker disconnected and restored both rack feeds and their 12 V analog supply.\n";
    if (!report) throw std::runtime_error("Could not write the rack verification receipt");
}

void verify_garden_soil(Scene& scene, const std::filesystem::path& receipt) {
    auto* map=scene.map_machine.get();
    const auto shovel=std::ranges::find(scene.inventory_parts,scene.garden_shovel,&InventoryPart::identity);
    if (!map || shovel==scene.inventory_parts.end() || scene.garden_blocks.empty())
        throw std::runtime_error("Soil verification needs the installed garden shed and shovel");
    const auto item=static_cast<std::size_t>(shovel-scene.inventory_parts.begin());
    if (map->use_inventory_part(item)!=1 || !map->equip_inventory_item(item))
        throw std::runtime_error("The shed shovel could not be equipped");
    const auto before=scene.garden_soil;
    const auto aim_at=[&](const Vec& point,const Vec& offset) {
        scene.place_for_verification(point+offset);
        const auto facing=unit(point-scene.walking().position);
        const auto& walk=scene.walking();
        scene.look((std::atan2(facing[2],facing[0])-walk.yaw)/walk.sensitivity,
                   (walk.pitch-std::asin(facing[1]))/walk.sensitivity);
    };
    for (const auto& block:scene.garden_blocks) {
        const Vec point{(block.left+block.right)*.5,block.base,(block.back+block.front)*.5};
        for (const auto offset:{Vec{.87,1.42,0.},Vec{-.87,1.42,0.},Vec{0.,1.42,.87},Vec{0.,1.42,-.87}}) {
            aim_at(point,offset);
            if (!scene.edit_garden_soil(-1) || scene.garden_soil<=before) continue;
            const auto edited=std::ranges::find(scene.garden_blocks,-1,&Scene::GardenBlock::layers);
            if (edited==scene.garden_blocks.end() || std::abs(scene.walking().poses.at(edited->pose)[13]+.15)>1e-5 ||
                std::ranges::find(scene.walking().surfaces,edited->pose,&Support::pose)==scene.walking().surfaces.end())
                throw std::runtime_error("Digging did not move the same visual and walk support");
            const Vec dug{(edited->left+edited->right)*.5,edited->base-.15,(edited->back+edited->front)*.5};
            aim_at(dug,offset);
            if (!scene.edit_garden_soil(1) || std::abs(scene.garden_soil-before)>1e-8 || edited->layers!=0)
                throw std::runtime_error("Filling did not restore the block and conserve soil");
            std::ofstream report(receipt);
            report << "Equipped the shed shovel. Digging moved the mesh and walk support. Filling restored the same block and soil volume.\n";
            if (scene.erosion_flux && !scene.erosion_edges.empty()) {
                const auto& edge=scene.erosion_edges.front();
                auto& mound=scene.garden_blocks[edge.a];
                const auto bed=mound.zone;
                mound.layers=3;
                scene.update_garden_block(mound);
                const auto volume=[&] {
                    double result{};
                    for (const auto& tile:scene.garden_blocks) if (tile.zone==bed)
                        result+=(tile.right-tile.left)*(tile.front-tile.back)*(.15*tile.layers+tile.eroded);
                    return result;
                };
                const auto soil_volume=volume();
                scene.erode_garden(bed);
                const auto& neighbor=scene.garden_blocks[edge.b];
                if (!(mound.eroded<0. && neighbor.eroded>0.) || std::abs(volume()-soil_volume)>1e-9 ||
                    std::abs(scene.walking().poses.at(mound.pose)[13]-(.45+mound.eroded))>1e-6)
                    throw std::runtime_error("Erosion did not move and conserve the bed's soil");
                const auto settled=mound.eroded;
                mound.eroded=0.;
                WalkWorld restored;
                restored.poses.resize(scene.walking().poses.size(),identity);
                scene.restore_garden_soil(restored);
                if (std::abs(settled-mound.eroded)>1e-10 ||
                    std::abs(restored.poses.at(mound.pose)[13]-(.45+settled))>1e-6)
                    throw std::runtime_error("Saved soil erosion did not restore its geometry");
                report << "Thermal erosion moved the mound into lower neighbors, conserved soil, and restored the moved block from disk.\n";
            }
            if (!report) throw std::runtime_error("Could not write the soil verification receipt");
            return;
        }
    }
    throw std::runtime_error("No garden block could be dug from the surrounding yard");
}

void verify_engine_shop(Scene& scene, const std::filesystem::path& receipt,bool restored) {
    const auto selector=std::ranges::find(scene.engine_shop,true,&Scene::ShopStation::selector);
    if (scene.engine_shop.size()!=6 || selector==scene.engine_shop.end() || scene.shop_recipes.size()!=2 ||
        scene.shop_recipes[0].engine!="genset-420cc-ohv-single" || scene.shop_recipes[1].engine!="25cc-two-stroke-trimmer")
        throw std::runtime_error("Engine shop verification needs the five garage tools and both recipes");
    const auto assembly=std::ranges::find(scene.engine_shop,"Engine assembly stand",&Scene::ShopStation::label);
    const auto visible=[&](std::size_t index) {
        return scene.walking().poses.at(scene.shop_recipes[index].pose)[13]==0.f;
    };
    const auto finished=[&](std::size_t index) {
        const auto& recipe=scene.shop_recipes[index];
        return recipe.parts.contains(recipe.output);
    };
    std::ofstream report(receipt);
    if (restored) {
        if (scene.active_shop_recipe!=1 || !finished(0) || !finished(1) || visible(0) || !visible(1))
            throw std::runtime_error("Restart lost the selected recipe, completion, or assembled engine display");
        report << "Restored both engine work orders and the selected two-stroke display from the shop save.\n";
        return;
    }
    if (assembly==scene.engine_shop.end() || !scene.shop_recipes[0].parts.empty() || !scene.shop_recipes[1].parts.empty())
        throw std::runtime_error("Engine shop verification needs a new save");
    const auto use=[&](const Scene::ShopStation& station) {
        scene.place_for_verification(station.position+station.normal*.55);
        const auto direction=station.normal*-1.;
        const auto& walk=scene.walking();
        scene.look((std::atan2(direction[2],direction[0])-walk.yaw)/walk.sensitivity,
                   (walk.pitch-std::asin(direction[1]))/walk.sensitivity);
        if (scene.aimed_engine_shop()!=&station || !scene.use_engine_shop())
            throw std::runtime_error("Cannot operate "+station.label+" from the garage aisle");
    };
    use(*assembly);
    if (finished(0) || visible(0))
        throw std::runtime_error("The assembly stand accepted missing parts");
    for (const auto& station:scene.engine_shop) if (!station.selector) use(station);
    if (!finished(0) || !visible(0) || visible(1))
        throw std::runtime_error("The completed generator work did not reveal its Engine Sim mesh");
    use(*selector);
    use(*assembly);
    if (!finished(0) || finished(1) || visible(0) || visible(1))
        throw std::runtime_error("The shop reused generator parts for the two-stroke engine");
    for (const auto& station:scene.engine_shop) if (!station.selector) use(station);
    if (!finished(1) || visible(0) || !visible(1))
        throw std::runtime_error("The completed two-stroke work did not reveal its Engine Sim mesh");
    use(*selector);
    if (!visible(0) || visible(1)) throw std::runtime_error("Switching recipes lost the assembled generator");
    use(*selector);
    report << "Operated the garage tools and assembly stand for both Engine Sim recipes.\n"
           << "Assembly rejected missing parts, kept the two work orders separate, and displayed the selected engine.\n";
    if (!report) throw std::runtime_error("Could not write the engine shop verification receipt");
}

std::pair<std::size_t,std::string> verify_fabricate_card(Scene& scene,std::string_view label);

void verify_irrigation(Scene& scene, const std::filesystem::path& receipt) {
    auto& water=scene.irrigation.value();
    if (water.slots.size()!=20 || water.regions.size()<=water.slots.size())
        throw std::runtime_error("Irrigation verification needs the twenty-slot layout");
    for (std::size_t i=0;i<scene.irrigation_controls.size();++i) {
        const auto position=scene.irrigation_controls[i];
        bool found=false;
        for (const auto heading:std::array<Vec,4>{Vec{1,0,0},Vec{-1,0,0},Vec{0,0,1},Vec{0,0,-1}}) {
            scene.place_for_verification(position-heading*.95);
            const auto& walk=scene.walking();
            scene.look((std::atan2(heading[2],heading[0])-walk.yaw)/walk.sensitivity,
                       walk.pitch/walk.sensitivity);
            if (scene.aimed_garden_control()==static_cast<Scene::GardenControl>(i)) { found=true; break; }
        }
        if (!found) throw std::runtime_error("Cannot reach "+std::string(IrrigationPage::label(static_cast<Scene::GardenControl>(i))));
    }
    for (std::size_t i=0;i<water.slots.size();++i)
        if (!scene.exchange_irrigation_card(i,static_cast<int>(i)+1))
            throw std::runtime_error("Could not install an authorized sprinkler card");
    scene.advance_irrigation(.25);
    if (!water.waiting || !(water.flow>0. && water.flow<=water.rating+1e-9))
        throw std::runtime_error("The irrigation meter did not limit the overloaded header");
    double applied{};
    for (const auto& [id,region]:water.regions) applied+=region.applied;
    if (std::abs(applied-water.total)>1e-8)
        throw std::runtime_error("Meter volume differed from delivered zone volume");
    // The machine keeps running while the swap is applied: the bed's state carries on rather than resetting.
    const auto watered=water.regions.at(1).applied;
    if (!scene.exchange_irrigation_card(1,1) || water.slots[0].region!=2 || water.slots[1].region!=1 ||
        water.regions.at(1).applied<watered)
        throw std::runtime_error("Swapping cards failed to preserve the beds' state");
    if (!scene.exchange_irrigation_card(2,0) || !scene.set_soil_card(0,1,"sand") ||
        scene.set_soil_card(1,1,"clay"))
        throw std::runtime_error("Soil card ownership did not follow the selected bed");
    const bool fabricated=!water.soil_cards[0].board.empty();
    if (fabricated) {
        const auto original=water.profile(2).capacity;
        scene.advance_irrigation(.5);
        if (water.profile(1).capacity!=original)
            throw std::runtime_error("The wheelbarrow changed soil without a fabricated card");
        const auto [card,board]=verify_fabricate_card(scene,"Soil profile card 1");
        const auto seat=std::ranges::find(scene.inventory_parts,board,&InventoryPart::chip_board);
        const auto item=static_cast<std::size_t>(seat-scene.inventory_parts.begin());
        if (seat==scene.inventory_parts.end() || board!=water.soil_cards[0].board ||
            !scene.map_machine->equip_inventory_item(card))
            throw std::runtime_error("The Fabricator returned the wrong soil card");
        const auto toward=seat->normal*-1.;
        scene.place_for_verification(seat->center-toward*.70);
        const auto& walk=scene.walking();
        scene.look((std::atan2(toward[2],toward[0])-walk.yaw)/walk.sensitivity,
                   (walk.pitch-std::asin(toward[1]))/walk.sensitivity);
        if (scene.aimed_garden_control() || scene.aimed_inventory_part()!=item ||
            !scene.use_inventory_part() || scene.map_machine->installed_panel_boards()[item]!=card+1)
            throw std::runtime_error("Could not fit the fabricated card into the wheelbarrow");
        scene.move_doors(1./120.);
        if (!scene.set_soil_card(0,1,"clay")) throw std::runtime_error("The soil selector did not save");
        scene.advance_irrigation(.5);
        if (std::abs(water.profile(1).capacity-17.)>1e-8 || water.profile(2).capacity!=original)
            throw std::runtime_error("The fabricated clay profile affected an unassigned bed");
        if (!scene.set_soil_card(0,1,"sand")) throw std::runtime_error("The soil selector did not save");
        scene.advance_irrigation(.5);
        if (std::abs(water.profile(1).capacity-6.)>1e-8 ||
            std::abs(water.profile(1).infiltration-.072)>1e-8 || std::abs(water.profile(1).drain-.041)>1e-8)
            throw std::runtime_error("The fabricated sand profile did not report its soil coefficients");
    }
    if (water.profile(1).capacity==water.profile(2).capacity)
        throw std::runtime_error("The wheelbarrow did not override the selected bed");
    const auto waiting=water.waiting;
    if (!scene.set_irrigation_open(false)) throw std::runtime_error("Could not close the irrigation meter");
    const auto closed_total=water.total;
    scene.advance_irrigation(.25);
    if (water.flow!=0. || std::abs(water.total-closed_total)>1e-8 || !scene.save_irrigation())
        throw std::runtime_error("The closed meter allowed flow or failed to save");
    const auto running=*scene.irrigation;
    scene.restore_irrigation();
    const auto& restored=*scene.irrigation;
    if (restored.open || restored.slots[0].region!=2 || restored.slots[2].region ||
        restored.soil_cards[0].region!=1 || running.profile(1).capacity==running.profile(2).capacity)
        throw std::runtime_error("Irrigation settings failed to restore");
    std::ofstream report(receipt);
    report << "Reached the sprinkler programmer, water meter, and soil wheelbarrow in the full property.\n"
           << "With twenty cards running, " << waiting << " zones waited for pressure and meter volume matched delivery.\n"
           << "Swapped cards without moving soil state, assigned the sand profile, isolated the meter, and restored the save.\n";
    if (fabricated) report << "Fabricated a wheelbarrow card, mounted it at the slot, and read clay and sand "
                             "coefficients only in the assigned bed.\n";
    if (!report) throw std::runtime_error("Could not write the irrigation verification receipt");
}

void verify_emissive_importance(Scene& scene, Renderer& renderer, const std::filesystem::path& receipt) {
    auto& map = *scene.map_machine;
    const auto groups = map.views()->geometry_groups();
    std::map<std::string_view,std::size_t> group_ids;
    for (std::size_t i=0; i<groups.size(); ++i) group_ids.emplace(groups[i].identity,i);
    std::ofstream report(receipt);
    std::vector<std::size_t> previous;
    if (!map.light_control("light_limit",-4)) throw std::runtime_error("Cannot set the live light budget for ranking");
    for (const auto eye : {Vec{15.71,4.644,-3.78},Vec{28.,1.65,10.5}}) {
        scene.place_for_verification(eye);
        const auto center = scene.walking().eye();
        std::set<std::size_t> expected;
        for (const auto& light : scene.lights) {
            const auto group = group_ids.find(light.group);
            if (group == group_ids.end() || light.intensity <= 0.) continue;
            const auto radius = 6.+std::sqrt(light.intensity/std::numbers::pi);
            const auto delta = light.position-center;
            if (dot(delta,delta) <= radius*radius) expected.insert(group->second);
        }
        renderer.draw(320,180,true,0.);
        std::vector<std::size_t> order;
        for (int tick=0; tick<120; ++tick) {
            map.idle(1./120.);
            order = map.phong_emissive_order();
            if (std::set(order.begin(),order.end()) == expected) break;
            SDL_Delay(1);
        }
        if (expected.empty() || order == previous || order.size() != expected.size() ||
            std::set(order.begin(),order.end()) != expected)
            throw std::runtime_error("The placed Phong board did not receive the expected emissive groups");
        renderer.draw(320,180,false,0.);
        if (renderer.preview_lights.size() != map.light_budget().lights)
            throw std::runtime_error("The ranked preview exceeded its live light budget");
        bool distant_seen = false;
        const auto fixed = scene.wall_projection ? 2u : 1u;
        for (const auto& source : std::span(renderer.preview_lights).subspan(fixed)) {
            const auto group = group_ids.find(source.group);
            if (group == group_ids.end() || !expected.contains(group->second)) distant_seen = true;
            else if (distant_seen) throw std::runtime_error("The live preview selected distant groups before local groups");
        }
        report << "Viewer " << center[0] << ' ' << center[1] << ' ' << center[2] << ": "
               << order.size() << " intersecting groups arrived at the Phong scene chip.\n";
        previous = std::move(order);
    }
    report << "Geometry Filter's compiled LLVM chip sent groups over Filter to Camera to Phong optical FIFOs.\n"
           << "The capped preview staged local groups before distant groups and retained both fixed lights.\n";
}

struct WallPressReload {
    std::filesystem::path path;
    Vec eye{}, heading{};
    MapMachine::InventoryReload inventory;
    std::vector<std::string> items;
    bool quit{}, memory_card{};
    std::int64_t work_seconds{},wear{};
};

void verify_custody_pickups(Scene& scene,const std::filesystem::path& receipt) {
    const auto selected=std::ranges::find(scene.paper_sheets,true,&Scene::PaperSheet::construction);
    if (!scene.map_machine || selected==scene.paper_sheets.end())
        throw std::runtime_error("Inventory custody verification needs an authored construction sheet");
    const auto sheet=scene.inventory_parts.size();
    if (!scene.map_machine->await_server_for_verification([&](auto then) {
            scene.print_paper_sheet(std::size_t(selected-scene.paper_sheets.begin())+1,then); }).starts_with("Printed ") ||
        scene.inventory_parts.size()!=sheet+1 || scene.map_machine->collect_fabricator_output(sheet)!=1)
        throw std::runtime_error("Could not collect the printed construction sheet for reload");
    verify_bench_printer(scene,receipt);
    auto& map=*scene.map_machine;
    if (!scene.circuit_sketchbook || !map.has_circuit_editor())
        throw std::runtime_error("Inventory custody verification needs the circuit sketchbook");
    map.save_circuit_draft(scene.circuit_sketchbook->source);
    const auto before=map.fabricator_completed();
    const auto order=map.await_server_for_verification([&](MapMachine::Reply then) {
        map.run_circuit_draft(false,std::move(then));
    });
    if (order.find("queued")==std::string::npos)
        throw std::runtime_error("Could not order a PCB for inventory custody verification: "+order);
    for (int tick=0; tick<800 && map.fabricator_completed()==before; ++tick)
        map.step_fabricator_for_verification(15.);
    if (map.fabricator_completed()!=before+1)
        throw std::runtime_error("The Fabricator did not finish the custody PCB: "+map.fabricator_status());
    verify_live_fabricator_pickup(scene,receipt);
}

WallPressReload wall_press_reload(Scene& scene,const std::filesystem::path& path,bool quit=false) {
    WallPressReload reload;
    reload.path=path;
    reload.eye=scene.walking().position;
    reload.eye[1]+=WalkWorld::eye_height-scene.walking().height();
    reload.heading=scene.heading();
    reload.quit=quit;
    if (scene.map_machine) reload.inventory=scene.map_machine->inventory_for_reload();
    if (scene.construction_building && scene.construction_site && !path.empty()) {
        std::ifstream job(path.parent_path()/"construction-work.txt");
        std::int64_t seconds{}, wear{};
        auto& total=reload.inventory.at("tool_wear").at(scene.construction_site->tool);
        if (!(job>>seconds>>wear) || seconds<0 || wear<0 || total>std::numeric_limits<std::int64_t>::max()-wear)
            throw std::runtime_error("Missing or invalid construction work receipt");
        total+=wear;
        reload.work_seconds=seconds;
        reload.wear=wear;
    }
    for (const auto& item:scene.inventory_parts) reload.items.push_back(item.identity);
    return reload;
}

std::filesystem::path wall_edition(const std::filesystem::path& editions,const std::filesystem::path& candidate) {
    const auto parent=std::filesystem::weakly_canonical(editions);
    const auto path=std::filesystem::weakly_canonical(candidate);
    const auto relative=path.lexically_relative(parent);
    if (relative.empty() || *relative.begin()==".." || path.filename()!="studio-property.sdl.txt" ||
        !std::filesystem::is_regular_file(path))
        throw std::runtime_error("Invalid wall press edition");
    return path;
}

void commit_wall_edition(const std::filesystem::path& editions,const std::filesystem::path& edition) {
    const auto marker=editions/"current", temporary=editions/"current.tmp";
    std::ofstream output(temporary);
    output << std::quoted(edition.lexically_relative(editions).string()) << '\n';
    output.close();
    if (!output) throw std::runtime_error("Could not save the active house plan");
    std::filesystem::rename(temporary,marker);
}

constexpr std::array game_state_files{
    "house-power-state.txt","engine-shop.txt","garden-soil.txt","garden-irrigation.txt",
    "basement-soil.txt","pond-state.txt","pond-terrain.txt","portable-items.txt","room-edit-card.txt","inventory-custody.txt",
    "game-io-receivers.txt","construction-state.txt","wall-press.txt"
};

void flush_game_state(Scene& scene) {
    scene.house_power.save();
    if (!scene.save_garden_soil() || !scene.save_irrigation() || !scene.save_excavations() || !scene.save_pond() ||
        !scene.save_inventory_custody() || !scene.save_construction(scene.folder) ||
        (scene.map_machine && !scene.map_machine->save_socketed_cards(scene.folder)))
        throw std::runtime_error("Could not save the game state");
}

void save_for_wall_reload(Scene& scene,const std::filesystem::path& target) {
    flush_game_state(scene);
    for (const auto* name:game_state_files) {
        const auto file=scene.folder/name;
        if (std::filesystem::is_regular_file(file))
            std::filesystem::copy_file(file,target.parent_path()/name,std::filesystem::copy_options::overwrite_existing);
    }
    if (scene.construction_building && !scene.save_construction(target.parent_path(),true))
        throw std::runtime_error("Could not save assembled wall material custody");
}

std::filesystem::path memory_bay(const std::filesystem::path& editions,int bay) {
    return editions.parent_path()/"memory-cards"/std::to_string(bay+1);
}

void show_memory_cards(Scene& scene,const std::filesystem::path& editions) {
    if (!scene.game_io || !scene.map_machine) return;
    for (std::size_t bay=0;bay<scene.game_io->cards.size();++bay) {
        auto pose=identity;
        if (std::filesystem::exists(memory_bay(editions,int(bay))/"ejected")) pose[13]=1024.f;
        scene.map_machine->set_inventory_pose(scene.game_io->cards[bay],pose);
    }
}

void write_memory_save(Scene& scene,const std::filesystem::path& editions,int bay) {
    if (scene.wall_press.active || scene.wall_press.process)
        throw std::runtime_error("Wait for the property edit to finish before saving");
    const auto card=memory_bay(editions,bay);
    if (std::filesystem::exists(card/"ejected")) throw std::runtime_error("Insert this memory card first");
    flush_game_state(scene);
    std::filesystem::create_directories(card);
    const auto now=std::chrono::system_clock::now().time_since_epoch().count();
    const auto label=std::to_string(now);
    const auto pending=card/(label+".tmp"),destination=card/label;
    std::filesystem::create_directory(pending);
    try {
        const auto state=wall_press_reload(scene,scene.folder/"studio-property.sdl.txt");
        std::ofstream output(pending/"state.txt");
        const auto origin=std::filesystem::weakly_canonical(editions.parent_path());
        const auto relative=std::filesystem::weakly_canonical(state.path).lexically_relative(origin);
        output << "studio-memory-card-v1\n" << std::quoted(relative.generic_string()) << '\n' << std::setprecision(17);
        for (const auto& vector:{state.eye,state.heading}) output<<vector[0]<<' '<<vector[1]<<' '<<vector[2]<<'\n';
        output << state.items.size() << '\n';
        for (const auto& item:state.items) output << std::quoted(item) << '\n';
        output << state.inventory.size() << '\n';
        for (const auto& [field,values]:state.inventory) {
            output << std::quoted(field) << ' ' << values.size();
            for (const auto value:values) output << ' ' << value;
            output << '\n';
        }
        output.close();
        if (!output) throw std::runtime_error("Could not write memory card");
        for (const auto* name:game_state_files)
            if (std::filesystem::is_regular_file(scene.folder/name))
                std::filesystem::copy_file(scene.folder/name,pending/name);
        std::uintmax_t used{};
        for (const auto& entry:std::filesystem::recursive_directory_iterator(card))
            if (entry.is_regular_file()) used+=entry.file_size();
        if (used>8*1024*1024) throw std::runtime_error("This 8 MB memory card is full");
        std::filesystem::rename(pending,destination);
    } catch (...) {
        std::filesystem::remove_all(pending);
        throw;
    }
}

WallPressReload read_memory_save(const std::filesystem::path& save,const std::filesystem::path& editions) {
    WallPressReload load;
    load.memory_card=true;
    std::ifstream input(save/"state.txt");
    std::string schema,edition;
    if (!(input>>schema>>std::quoted(edition)) || schema!="studio-memory-card-v1")
        throw std::runtime_error("Memory card save is unreadable");
    for (auto* vector:{&load.eye,&load.heading})
        for (auto& value:*vector) if (!(input>>value) || !std::isfinite(value)) throw std::runtime_error("Invalid save pose");
    std::size_t items{},fields{};
    if (!(input>>items) || items>100000) throw std::runtime_error("Invalid saved inventory size");
    load.items.resize(items);
    for (auto& item:load.items)
        if (!(input>>std::quoted(item))) throw std::runtime_error("Invalid saved inventory");
    if (!(input>>fields) || fields>12) throw std::runtime_error("Invalid saved inventory fields");
    for (std::size_t i=0;i<fields;++i) {
        std::size_t size{};
        std::string field;
        if (!(input>>std::quoted(field)>>size) || size>100000 || load.inventory.contains(field))
            throw std::runtime_error("Invalid memory card field");
        auto& values=load.inventory[field];
        values.resize(size);
        for (auto& value:values) if (!(input>>value)) throw std::runtime_error("Invalid memory card value");
    }
    const auto base=std::filesystem::weakly_canonical(editions.parent_path());
    const auto asset=std::filesystem::weakly_canonical(base/edition);
    const auto relative=asset.lexically_relative(base);
    if (relative.empty() || *relative.begin()==".." || asset.filename()!="studio-property.sdl.txt" ||
        !std::filesystem::is_regular_file(asset)) throw std::runtime_error("Saved property edition is unavailable");
    const auto root=editions/("card-"+std::to_string(SDL_GetTicksNS()))/"native";
    std::filesystem::create_directories(root);
    for (const auto& file:std::filesystem::directory_iterator(asset.parent_path())) {
        const auto name=file.path().filename();
        if (name=="wall-edits" || name=="memory-cards" || std::ranges::any_of(game_state_files,[&](const char* state) { return name==state; }))
            continue;
        std::filesystem::copy(file.path(),root/name,std::filesystem::copy_options::recursive);
    }
    for (const auto* name:game_state_files)
        if (std::filesystem::is_regular_file(save/name)) std::filesystem::copy_file(save/name,root/name);
    load.path=root/asset.filename();
    return load;
}

class MemoryCardPage {
public:
    MemoryCardPage(Scene& scene,const std::filesystem::path& editions):scene_(scene),editions_(editions) { scan(); }
    std::optional<WallPressReload> key(SDL_Scancode code) {
        try {
            if (code>=SDL_SCANCODE_1 && code<=SDL_SCANCODE_4) { bay_=code-SDL_SCANCODE_1; selected_=0; }
            if (code==SDL_SCANCODE_TAB) {
                auto path=memory_bay(editions_,bay_)/"ejected";
                if (std::filesystem::exists(path)) std::filesystem::remove(path);
                else {
                    std::filesystem::create_directories(path.parent_path());
                    if (!std::ofstream(path)) throw std::runtime_error("Could not eject the card");
                }
                show_memory_cards(scene_,editions_);
            }
            if (code==SDL_SCANCODE_UP && selected_>0) --selected_;
            if (code==SDL_SCANCODE_DOWN && selected_+1<saves_.size()) ++selected_;
            if (code==SDL_SCANCODE_SPACE) {
                write_memory_save(scene_,editions_,bay_);
                feedback_="Game saved to memory card";
                selected_=0;
            }
            if (code==SDL_SCANCODE_RETURN && !saves_.empty() &&
                !std::filesystem::exists(memory_bay(editions_,bay_)/"ejected"))
                return read_memory_save(saves_.at(selected_),editions_);
        } catch (const std::exception& error) {
            feedback_=error.what();
        }
        scan();
        return {};
    }
    void present(int width,int height) const { surface_.present(width,height); }
private:
    void scan() {
        saves_.clear();
        const auto card=memory_bay(editions_,bay_);
        const bool inserted=!std::filesystem::exists(card/"ejected");
        if (inserted && std::filesystem::is_directory(card)) for (const auto& file:std::filesystem::directory_iterator(card))
            if (file.is_directory() && file.path().extension()!=".tmp" && std::filesystem::is_regular_file(file.path()/"state.txt"))
                saves_.push_back(file.path());
        std::ranges::sort(saves_,std::greater{});
        selected_=saves_.empty()?0:std::min(selected_,saves_.size()-1);
        constexpr SDL_Color paper{231,236,237,255},ink{26,35,45,255},active{22,85,99,255};
        auto* canvas=surface_.canvas();
        color(canvas,paper);
        SDL_RenderClear(canvas);
        text_at(canvas,42,34,"Game I/O",3,ink);
        text_at(canvas,42,85,"Memory card "+std::to_string(bay_+1)+
                (inserted?"  ·  8 MB":"  ·  Ejected"),2,active);
        if (saves_.empty()) text_at(canvas,42,155,inserted?"Empty card":"Insert card with Tab",2,ink);
        const auto first=selected_>7?selected_-7:0;
        for (std::size_t i=first;i<std::min(first+8,saves_.size());++i)
            text_at(canvas,42,155+float(i-first)*45,"Save "+std::to_string(saves_.size()-i),2,
                    i==selected_?active:ink);
        text_at(canvas,42,570,feedback_,1.6f,active);
        text_at(canvas,42,626,"1–4 Bay     Tab Insert/eject     Space Save     Enter Load     Esc Close",1.6f,ink);
        surface_.upload();
    }
    Scene& scene_;
    std::filesystem::path editions_;
    PageSurface surface_;
    int bay_{};
    std::size_t selected_{};
    std::vector<std::filesystem::path> saves_;
    std::string feedback_;
};

std::pair<std::size_t,std::string> verify_fabricate_card(Scene& scene,std::string_view label) {
    auto* inventory=scene.inventory_machine();
    if (!inventory) throw std::runtime_error("Room editing needs the Living Map inventory");
    for (std::size_t i=0;i<inventory->notebook_count() && inventory->notebook_label()!=label;++i)
        inventory->cycle_notebook(1);
    if (inventory->notebook_label()!=label)
        throw std::runtime_error("Missing Fabricator notebook: "+std::string(label));
    const std::string board(inventory->notebook_board());
    std::string feedback;
    if (!inventory->program_notebook(feedback)) throw std::runtime_error(feedback);
    const auto start=SDL_GetTicks();
    std::optional<std::size_t> chip;
    while (!chip) {
        inventory->idle(1./60.);
        scene.move_doors(0.);
        for (std::size_t i=0;i<scene.inventory_parts.size();++i)
            if (const auto* product=inventory->programmed_chip(i); product && product->board==board) chip=i;
        if (chip) break;
        const auto status=inventory->notebook_status();
        if (status.starts_with("Job ") || status.starts_with("Chip Programmer stock:") || SDL_GetTicks()-start>240000)
            throw std::runtime_error("Card fabrication did not complete: "+status);
        SDL_Delay(16);
    }
    if (inventory->collect_fabricator_output(*chip)!=1)
        throw std::runtime_error("Could not pick up the fabricated card");
    return {*chip,board};
}

void verify_airlock(Scene& scene,const std::filesystem::path& receipt) {
    if (!scene.pond || !scene.pond_terrain || !scene.pond_terrain->aquarium ||
        !scene.pond_terrain->aquarium->installed || !scene.pond_terrain->aquarium->stack)
        throw std::runtime_error("Fit the stacked aquarium before the port test");
    std::ofstream report(receipt);
    auto& tank=*scene.pond_terrain->aquarium->stack;
    const auto total=[&]{return scene.pond->liters+tank.lock_l+tank.tank_l;};
    const double initial=total(), pond=scene.pond->liters;
    // The pond ground runs the airlock on its own clock; the pond's level reaches it, and its draws reach the
    // fountain, on wires one step apart, so the balance is checked when the water is still.
    const auto tick=[&]{
        scene.advance_ground(.125);
        if (tank.tank_l<0 || tank.lock_l<0 || tank.tank_l+1000.*tank.displacement()>tank.capacity()+1.e-6)
            throw std::runtime_error("Airlock volume balance failed");
    };
    const auto open=[&](int pose) {
        const auto& doors=scene.walking().doors;
        const auto found=std::ranges::find(doors,pose,&Door::pose);
        if (found==doors.end()) throw std::runtime_error("Missing pressure door");
        const auto i=found-doors.begin();
        scene.open_for_verification(i);
        for (int n=0;n<16;++n) scene.move_doors(.08);
        const auto& d=scene.walking().doors.at(i);
        if (d.value!=d.open) throw std::runtime_error("Pressure door stopped short");
        report<<"Opened "<<d.name<<" to "<<d.value<<" degrees"<<std::endl;
    };
    tick();
    if (scene.pond->liters!=pond || tank.lock_l!=0.) throw std::runtime_error("Sealed airlock leaks");
    open(tank.poses[0]);
    tick();
    if (tank.lock_l<=0. || scene.pond->liters>=pond) throw std::runtime_error("Upper port blocked");
    report<<"Upper port admitted "<<tank.lock_l<<" L"<<std::endl;
    const auto before=tank.tank_l;
    open(tank.poses[1]);
    tick();
    if (tank.tank_l<=before) throw std::runtime_error("Lower port blocked");
    report<<"Lower port and open grate passed "<<tank.tank_l-before<<" L"<<std::endl;
    for (int i=0;i<40;++i) tick();
    const auto button=[&](int i) {
        const auto face=tank.controls[i];
        const auto eye=face+Vec{0.,.12,.60};
        scene.resume_after_wall_press(eye,unit(face-eye));
        if (!scene.use_pond_timing()) throw std::runtime_error("Displacer control unreachable");
    };
    for (int n=0;n<6;++n) button(0);
    if (tank.target!=6.) throw std::runtime_error("Displacer did not accept six increments");
    // The grate throttles motion once the lower chamber fills. Wait for actual travel.
    const auto traverse=[&]{
        for (int n=1;n<=1200;++n) {
            tick();
            if (n==150 || std::abs(tank.target-tank.extension)<1.e-7)
                report<<"At "<<n*.125<<" s plunger "<<tank.extension<<" m, lock "<<tank.lock_l<<" L"<<std::endl;
            if (std::abs(tank.target-tank.extension)<1.e-7) return;
        }
        throw std::runtime_error("Hydraulic stroke stalled at "+std::to_string(tank.extension));
    };
    traverse();
    const auto lifted=tank.lock_l;
    if (lifted<=0.) throw std::runtime_error("Displacer did not lift water through the grate");
    report<<"Plunger "<<tank.extension<<" m, lock "<<lifted<<" L"<<std::endl;
    for (int n=0;n<6;++n) button(1);
    traverse();
    for (int n=0;n<30;++n) tick();
    if (std::abs(total()-initial)>1.e-6) throw std::runtime_error("Airlock volume balance failed");
    if (tank.extension!=0. || tank.lock_l>=lifted) throw std::runtime_error("Displacer did not lower water");
    report<<"Retracted to zero, lock "<<tank.lock_l<<" L, conservation error "<<total()-initial<<" L"<<std::endl;
}

// Verification only: runs game frames until the Room edit card has answered the action that asked it.
static bool settle_card(studio::Scene& scene,bool result) {
    for (int frame=0;frame<600 && scene.card_pending();++frame) {
        scene.map_machine->idle(1./120.);
        result=scene.retry_card_action();
    }
    return result;
}

static bool card_clearance(studio::MapMachine& map,double margin) {
    auto card=map.edit_clearance(margin);
    for (int frame=0;frame<600 && card==studio::MapMachine::Card::pending;++frame) {
        map.idle(1./120.);
        card=map.edit_clearance(margin);
    }
    return card==studio::MapMachine::Card::answered;
}

void verify_room_planner(Scene& scene,const std::filesystem::path& receipt) {
    std::ofstream report(receipt);
    auto& map=*scene.map_machine;
    if (!scene.pond_terrain || scene.proposals.size()!=2 || scene.pond_terrain->quadrants.size()!=16)
        throw std::runtime_error("Missing underground plans or quadrants");
    for (const auto* name:{"mail_entry","vehicle_entry"}) {
        const auto& doors=scene.walking().doors;
        const auto it=std::ranges::find(doors,name,&Door::name);
        if (it==doors.end() || it->pose<=0 || it->open==it->initial ||
            std::ranges::none_of(scene.walking().colliders,[&](const auto& box){return box.pose==it->pose;}))
            throw std::runtime_error(std::string("Missing gate or collision ")+name);
        report<<name<<" width "<<it->width<<" hinge "<<it->open<<" pose "<<it->pose<<std::endl;
    }
    auto& terrain=*scene.pond_terrain;
    report<<"Survey "<<terrain.cells.size()<<" cells, "<<terrain.quadrants.size()<<" quadrants"<<std::endl;
    const auto& desk=scene.planner_key;
    scene.resume_after_wall_press(desk+Vec{.1,.7,.6},unit(Vec{-.1,-.7,-.6}));
    if (!scene.aimed_planner()) throw std::runtime_error("Room planner key unreachable");
    auto& room=scene.proposals.front();
    std::array<double,4> status{};
    if (room.published) {
        if (!scene.proposal_status(room,status) || status!=std::array<double,4>{0,1,1,1} ||
            !scene.proposals.back().published || terrain.spoil<240.)
            throw std::runtime_error("Room orders, excavation or socket lost on reload");
        report<<"Reopened planner, excavation and three ready orders."<<std::endl;
        for (int i=0;i<3;++i) if (!scene.room_stock(room,true)) throw std::runtime_error(scene.inventory_feedback);
        report<<"Returned all three bundles."<<std::endl;
        return;
    }
    if (!map.socket_card_active(scene.planner_board)) {
        const auto [card,board]=verify_fabricate_card(scene,"Room planner card");
        auto seat=std::ranges::find(scene.inventory_parts,board,&InventoryPart::chip_board);
        if (board!=scene.planner_board || seat==scene.inventory_parts.end() || !map.equip_inventory_item(card) ||
            map.use_inventory_part(seat-scene.inventory_parts.begin())!=2) throw std::runtime_error("Cannot seat "+board);
        scene.move_doors(0.);
        if (!map.socket_card_active(board) || !map.save_socketed_cards(scene.folder))
            throw std::runtime_error("Inactive "+board);
        report<<"Programmed and seated "<<board<<std::endl;
    }
    for (auto& plan:scene.proposals) {
        if (!scene.plan_room(plan,0,1,false) || !scene.plan_room(plan,0,-1,false) || !scene.plan_room(plan,0,0,true) ||
            !scene.proposal_status(plan,status) || status!=std::array<double,4>{240,0,0,0})
            throw std::runtime_error("Cannot project "+plan.label+" "+scene.inventory_feedback+" soil "+std::to_string(status[0]));
        report<<plan.label<<" published in "<<status[0]<<" occupied cells"<<std::endl;
    }
    const auto equip=[&](auto item) {
        if (item==scene.inventory_parts.end()) throw std::runtime_error("Missing inventory item");
        const auto i=std::size_t(item-scene.inventory_parts.begin());
        if ((!map.inventory_carried_here(i) && map.use_inventory_part(i)!=1) || !map.equip_inventory_item(i))
            throw std::runtime_error("Cannot equip "+item->identity);
    };
    const auto aim=[&](const Vec& target) {
        const auto eye=target+Vec{.14,1.55,.04};
        scene.resume_after_wall_press(eye,unit(target-eye));
    };
    for (auto& job:room.jobs) {
        equip(std::ranges::find(scene.inventory_parts,job.material,&InventoryPart::construction_material));
        auto target=(room.low+room.high)*.5;
        target[1]=room.high[1];
        aim(target);
        if (!scene.stock_ghost() || job.stock.empty()) throw std::runtime_error("Ghost stock failed "+scene.inventory_feedback);
    }
    if (scene.plan_room(room,0,1,false) || !scene.proposal_status(room,status) || status[1]!=0.)
        throw std::runtime_error("Moved or released blocked job");
    report<<"Reserved kits, blocked premature assembly."<<std::endl;
    equip(std::ranges::find(scene.inventory_parts,scene.garden_shovel,&InventoryPart::identity));
    for (const auto fraction:{0.,.5,1.}) {
        std::array<double,2> result{};
        terrain.laws[2].evaluate(std::array{10000.,10000.,.3,1.,.1,fraction,0.,1.},result);
        if (std::abs(result[1]-fraction)>1.e-10 || std::abs(result[0]-100.*fraction*std::sqrt(19.62*.3))>1.e-6)
            throw std::runtime_error("Incorrect aperture permeability");
        report<<"Port "<<fraction<<" permeability "<<result[1]<<" transferred "<<result[0]<<" L"<<std::endl;
    }
    auto surface=terrain.cell_center(terrain.index(10,11,3));
    surface[1]=2.994;
    aim(surface);
    if (!settle_card(scene,scene.dig_excavation()) || terrain.open || !terrain.cuts.contains({10,3}))
        throw std::runtime_error("Could not dig through turf with the liner intact");
    report<<"Opened turf with the pond liner intact."<<std::endl;
    const auto cut=[&](std::size_t x,std::size_t y,std::size_t z,Vec from) {
        const auto i=terrain.index(x,y,z);
        const auto at=terrain.cell_center(i);
        if (terrain.cells[i].mass<=1e-6) return;
        scene.resume_after_wall_press(at+from,unit(from*(-1.)));
        if (!settle_card(scene,scene.dig_excavation()) || terrain.cells[i].mass>1e-6)
            throw std::runtime_error("Shovel blocked at "+std::to_string(i)+" spoil "+std::to_string(terrain.spoil));
    };
    cut(10,11,3,{.02,1.55,.04});
    for (int z=2;z>=0;--z) cut(10,11,z,{0.,0.,.6});
    for (int z=4;z<=5;++z) cut(10,11,z,{0.,0.,-.6});
    for (int z=0;z<=5;++z) {
        for (int x=9;x>=5;--x) cut(x,11,z,{.6,0.,0.});
        for (int x=11;x<=14;++x) cut(x,11,z,{-.6,0.,0.});
        for (int x=5;x<=14;++x) for (int y=10;y>=7;--y) cut(x,y,z,{.015,.6,.015});
    }
    if (!scene.proposal_status(room,status) || status!=std::array<double,4>{0,1,1,1})
        throw std::runtime_error("Excavation failed to release assembly orders");
    report<<"Shovel cleared "<<terrain.spoil<<" cells, three ready orders."<<std::endl;
}

void verify_room_edit_card(Scene& scene) {
    auto* inventory=scene.inventory_machine();
    if (inventory && inventory->room_edit_card_ready()) return;
    const auto [card_item,board]=verify_fabricate_card(scene,"Room edit card");
    const auto& parts=scene.inventory_parts;
    const auto seat=std::ranges::find(parts,board,&InventoryPart::chip_board);
    const auto driver=std::ranges::find(parts,true,&InventoryPart::tool);
    if (seat==parts.end() || driver==parts.end() || !seat->bench_parent || !seat->panel_cover)
        throw std::runtime_error("The rack machine did not expose its serviceable card socket");
    const auto driver_item=static_cast<std::size_t>(driver-parts.begin());
    if ((!inventory->inventory_carried_here(driver_item) && inventory->use_inventory_part(driver_item)!=1) ||
        !inventory->equip_inventory_item(driver_item))
        throw std::runtime_error("Could not equip a driver for the verified installation");
    const auto chassis=*seat->bench_parent, cover=*seat->panel_cover;
    const auto remove=[&](std::size_t item) {
        if (!inventory->inventory_carried_here(item) && inventory->use_inventory_part(item)!=1)
            throw std::runtime_error("Could not remove "+parts[item].identity);
    };
    for (const auto item:parts[chassis].release) remove(item);
    remove(chassis);
    if (!inventory->equip_inventory_item(chassis) || inventory->place_inventory_part()!=1 ||
        !inventory->equip_inventory_item(driver_item)) throw std::runtime_error("Room edit machine did not reach the bench");
    for (const auto item:parts[cover].release) remove(item);
    remove(cover);
    if (!inventory->equip_inventory_item(card_item) || inventory->use_inventory_part(seat-parts.begin())!=2)
        throw std::runtime_error("The fabricated Room edit card did not seat");
    if (!inventory->equip_inventory_item(cover) || inventory->use_inventory_part(cover)!=2 ||
        !inventory->equip_inventory_item(driver_item)) throw std::runtime_error("Could not close the Room edit machine");
    for (const auto item:parts[cover].release)
        if (inventory->use_inventory_part(item)!=2) throw std::runtime_error("Could not return the Room edit cover fasteners");
    remove(chassis);
    if (!inventory->equip_inventory_item(chassis) || inventory->use_inventory_part(chassis)!=2 ||
        !inventory->equip_inventory_item(driver_item)) throw std::runtime_error("Could not return the Room edit machine to its rack");
    for (const auto item:parts[chassis].release)
        if (inventory->use_inventory_part(item)!=2) throw std::runtime_error("Could not reconnect "+parts[item].identity);
    scene.move_doors(1./120.);
    if (!inventory->room_edit_card_ready() || card_clearance(*inventory,-.01) || !card_clearance(*inventory,.01))
        throw std::runtime_error("The fabricated card did not answer its Nodus FIFO work orders");
    if (!inventory->save_socketed_cards(scene.folder)) throw std::runtime_error("Could not persist the fabricated card");
}

void verify_wall_press(Scene& scene,const std::filesystem::path& receipt,const std::filesystem::path& editions,
                       WallPressReload& reload,std::string_view mode) {
    verify_room_edit_card(scene);
    const bool commit=mode=="commit";
    if (commit) {
        auto* inventory=scene.inventory_machine();
        const auto tool=std::ranges::find(scene.inventory_parts,"room",&InventoryPart::interaction_tool);
        if (!inventory || tool==scene.inventory_parts.end())
            throw std::runtime_error("Wall press reload check needs the room tool");
        const auto item=static_cast<std::size_t>(tool-scene.inventory_parts.begin());
        if (inventory->use_inventory_part(item)!=1 || !inventory->equip_inventory_item(item))
            throw std::runtime_error("Could not equip the room tool before the wall press");
    }
    const auto aim=[&](const Scene::WallPress::Target& target) {
        for (int side:{target.sign,-target.sign}) for (double fraction:{.5,.35,.65,.2,.8}) {
            auto eye=(target.low+target.high)*.5;
            eye[2-target.axis]=std::lerp(target.low[2-target.axis],target.high[2-target.axis],fraction);
            eye[1]=std::clamp(scene.wall_press.grade+.65,target.low[1]+.35,target.high[1]-.25);
            eye[target.axis]=target.plane+target.committed+side*.9;
            scene.place_for_verification(eye);
            Vec direction{};
            direction[target.axis]=-side;
            const auto& current=scene.walking();
            scene.look((std::atan2(direction[2],direction[0])-current.yaw)/current.sensitivity,
                       current.pitch/current.sensitivity);
            if (scene.aimed_wall_press()==&target) return true;
        }
        return false;
    };
    const auto wait=[&](const auto& complete,int direction,Uint64 timeout) {
        const auto start=SDL_GetTicks();
        while (!complete()) {
            if (SDL_GetTicks()-start>timeout) throw std::runtime_error("Timed out: "+scene.wall_press.feedback);
            scene.step_wall_press(.05,direction);
            scene.map_machine->idle(1./120.);   // the Room edit card answers in the house tick
            SDL_Delay(10);
        }
    };
    const auto blocked=std::ranges::find_if(scene.wall_press.targets,[&](const auto& target) {
        return target.forward<1e-7 && !target.members.empty() && aim(target);
    });
    if (blocked==scene.wall_press.targets.end()) throw std::runtime_error("Cannot aim at a blocked wall");
    for (int frame=0;frame<4;++frame) {   // asked on one frame, answered by the card on the next
        scene.step_wall_press(.05,1);
        scene.map_machine->idle(1./120.);
    }
    if (scene.wall_press.active || scene.wall_press.distance || blocked->committed ||
        scene.walking().poses.at(blocked->members.front().pose)[12+blocked->axis]!=0.f ||
        scene.wall_press.feedback!="Wall at its clearance limit")
        throw std::runtime_error("A wall moved through an obstruction");
    scene.step_wall_press(.05,0);
    const int direction=mode=="pull"?-1:1;
    const auto wall=std::ranges::find_if(scene.wall_press.targets,[&](const auto& target) {
        return target.low[1]<scene.wall_press.grade-.5 && !target.members.empty() &&
               (direction>0?target.forward:target.inward)>.1 && aim(target);
    });
    if (wall==scene.wall_press.targets.end()) throw std::runtime_error("Cannot aim at a clear below-grade wall");
    const auto rest=wall->committed;   // a press starts from where the wall was last released
    wait([&] { return direction*wall->sign*(scene.wall_press.distance-rest)>=.02; },direction,20000);
    const auto displacement=scene.wall_press.distance;
    const auto& world=scene.walking();
    const auto raised=std::ranges::any_of(scene.wall_press.tiles,[&](int tile) {
        const auto surface=std::ranges::find(world.surfaces,tile,&Support::pose);
        if (surface==world.surfaces.end()) return false;
        const auto top=point(world.poses.at(tile),surface->origin)[1];
        return top>scene.wall_press.grade && top<world.maximum[1];
    });
    if (std::abs(world.poses.at(wall->members.front().pose)[12+wall->axis]-displacement)>1e-6 ||
        (direction>0 && !raised))
        throw std::runtime_error("The held press did not move the wall and its affected ground");
    std::ofstream report(receipt);
    report << "An obstructed wall stopped at its clearance limit. "
           << (direction<0?"The held pull moved a below-grade wall inward.\n":
                          "The held press moved a below-grade wall and raised walkable ground before release.\n");
    report.flush();
    if (!report) throw std::runtime_error("Could not write the wall press receipt");
    if (!commit) return;
    // Release: the wall stays where the press left it and is saved, with no build worker and no reload.
    scene.step_wall_press(.05,0);
    const auto& press=scene.wall_press;
    const auto still_raised=[&] {
        return std::ranges::any_of(press.tiles,[&](int tile) { return scene.walking().poses.at(tile)[13]<512.f; });
    };
    if (press.active || press.process || !press.ready.empty() || !reload.path.empty())
        throw std::runtime_error("Releasing the wall started a rebuild: "+press.feedback);
    if (wall->committed!=displacement ||
        std::abs(scene.walking().poses.at(wall->members.front().pose)[12+wall->axis]-displacement)>1e-6 ||
        (direction>0 && !still_raised()))
        throw std::runtime_error("The released wall did not stay where the press left it: "+press.feedback);
    bool saved=false;
    {
        std::ifstream file(scene.folder/"wall-press.txt");
        std::string line,key;
        double distance{};
        while (std::getline(file,line)) {
            std::istringstream row(line);
            if (row>>std::quoted(key)>>distance && key==wall->key && std::abs(distance-displacement)<1e-12) saved=true;
        }
    }
    if (!saved) throw std::runtime_error("The released wall is missing from wall-press.txt");
    // Loading reads that file: on a copy of the poses with the wall put back, it gives the same poses.
    WalkWorld loaded;
    loaded.poses=scene.walking().poses;
    for (const auto& member:wall->members) loaded.poses.at(member.pose)=identity;
    scene.restore_wall_press(loaded);
    if (wall->committed!=displacement || std::ranges::any_of(wall->members,[&](const auto& member) {
            return loaded.poses.at(member.pose)!=scene.walking().poses.at(member.pose);
        }) || std::ranges::any_of(press.tiles,[&](int tile) {
            return loaded.poses.at(tile)!=scene.walking().poses.at(tile);
        }))
        throw std::runtime_error("Loading wall-press.txt did not put the wall back where it was released");
    if (!aim(*wall) || scene.equipped_edit_tool()!="room")
        throw std::runtime_error("The released wall can no longer be aimed at with the room tool");
    report << "Release kept the wall " << displacement << " m from its baked plane, saved it in wall-press.txt, "
           << "and started no rebuild. Loading that file gives the same wall, and the room tool still aims at it.\n";
    report.flush();
    if (!report) throw std::runtime_error("Could not write the wall press receipt");
}

class PlacementGimbal {
    struct Segment { Vec a,b; int axis; };
    static std::vector<Segment> segments(const Scene& scene,int width,int height) {
        std::vector<Segment> lines;
        if (!scene.placement_tool.hit || width<=0 || height<=0) return lines;
        const auto& preview=scene.placement_tool;
        const auto& part=scene.inventory_parts.at(*preview.item);
        const auto center=point(preview.transform,((*part.portable_bounds)[0]+(*part.portable_bounds)[1])*.5);
        const auto camera=scene.walking().eye();
        const auto transform=multiply(camera_projection(double(width)/height,scene.fov),eye_view(camera,scene.heading()));
        const auto project=[&](Vec world) -> std::optional<Vec> {
            const auto w=transform[3]*world[0]+transform[7]*world[1]+transform[11]*world[2]+transform[15];
            if (w<.055) return {};
            const auto projected=point(transform,world);
            return Vec{(1.+projected[0]/w)*width*.5,(1.-projected[1]/w)*height*.5,0.};
        };
        const auto radius=std::clamp(dot(center-camera,scene.heading())*.20,.14,.58);
        for (int axis=0;axis<3;++axis) {
            std::optional<Vec> previous;
            for (int i=0;i<=48;++i) {
                const auto angle=i*2.*std::numbers::pi/48.;
                auto world=center;
                world[(axis+1)%3]+=radius*std::cos(angle);
                world[(axis+2)%3]+=radius*std::sin(angle);
                const auto current=project(world);
                if (previous && current) lines.push_back({*previous,*current,axis});
                previous=current;
            }
        }
        return lines;
    }
public:
    int active=-1;
    Vec tangent{};
    bool grab(const Scene& scene,int width,int height,float x,float y) {
        active=-1;
        const Vec cursor{x,y,0.};
        double closest=12.*12.;
        for (const auto& segment:segments(scene,width,height)) {
            const auto line=segment.b-segment.a;
            const auto length=dot(line,line);
            if (length<.001) continue;
            const auto offset=cursor-segment.a-line*std::clamp(dot(cursor-segment.a,line)/length,0.,1.);
            if (const auto distance=dot(offset,offset); distance<closest) {
                closest=distance;
                active=segment.axis;
                tangent=line*(1./std::sqrt(length));
            }
        }
        return active>=0;
    }
    void drag(Scene& scene,float x,float y) const {
        if (active>=0) scene.rotate_placement(active,dot(tangent,Vec{x,y,0.})*.017);
    }
    void present(const Scene& scene,int width,int height) {
        const auto lines=segments(scene,width,height);
        if (lines.empty()) return;
        if (!graphics) graphics.emplace();
        auto& [gl,program,vao,vbo]=*graphics;
        glDisable(GL_DEPTH_TEST);
        glDisable(GL_BLEND);
        gl.UseProgram(program.id);
        gl.BindVertexArray(vao);
        gl.BindBuffer(GL_ARRAY_BUFFER,vbo);
        constexpr std::array<Vec,3> colors{Vec{.98,.31,.33},Vec{.35,.94,.43},Vec{.35,.67,1.}};
        for (int axis=0;axis<3;++axis) {
            const auto ink=colors[axis]*(active<0 || active==axis?1.:.65);
            std::vector<float> vertices;
            for (const auto& line:lines) if (line.axis==axis) for (const auto& p:{line.a,line.b}) {
                vertices.push_back(float(2.*p[0]/width-1.));
                vertices.push_back(float(1.-2.*p[1]/height));
            }
            gl.BufferData(GL_ARRAY_BUFFER,vertices.size()*sizeof(float),vertices.data(),GL_STREAM_DRAW);
            gl.Uniform3f(program.location("ink"),ink[0],ink[1],ink[2]);
            glDrawArrays(GL_LINES,0,GLsizei(vertices.size()/2));
        }
    }
private:
    struct Graphics {
        Gl gl;
        Program program{gl,
            "#version 430 core\nlayout(location=0) in vec2 position; void main(){gl_Position=vec4(position,0,1);}",
            "#version 430 core\nuniform vec3 ink; out vec4 color; void main(){color=vec4(ink,1);}"};
        GLuint vao{},vbo{};
        Graphics() {
            gl.GenVertexArrays(1,&vao);
            gl.BindVertexArray(vao);
            gl.GenBuffers(1,&vbo);
            gl.BindBuffer(GL_ARRAY_BUFFER,vbo);
            gl.VertexAttribPointer(0,2,GL_FLOAT,GL_FALSE,0,nullptr);
            gl.EnableVertexAttribArray(0);
        }
        ~Graphics() {
            gl.DeleteBuffers(1,&vbo);
            gl.DeleteVertexArrays(1,&vao);
            gl.DeleteProgram(program.id);
        }
    };
    std::optional<Graphics> graphics;
};

void verify_edit_tools(Scene& scene,const std::filesystem::path& receipt) {
    verify_room_edit_card(scene);
    auto* inventory=scene.inventory_machine();
    const auto tool=std::ranges::find(scene.inventory_parts,"placement",&InventoryPart::interaction_tool);
    const auto object=std::ranges::find(scene.inventory_parts,"Shop stool",&InventoryPart::label);
    if (!inventory || tool==scene.inventory_parts.end() || object==scene.inventory_parts.end() || !object->portable_bounds)
        throw std::runtime_error("Placement tool and its portable object did not load");
    const auto tool_item=static_cast<std::size_t>(tool-scene.inventory_parts.begin());
    const auto item=static_cast<std::size_t>(object-scene.inventory_parts.begin());
    if (inventory->use_inventory_part(tool_item)!=1 || !inventory->equip_inventory_item(tool_item) ||
        scene.equipped_edit_tool()!="placement")
        throw std::runtime_error("Could not equip the placement tool");
    const auto center=((*object->portable_bounds)[0]+(*object->portable_bounds)[1])*.5;
    const auto look_at=[&](const Vec& from,const Vec& to) {
        scene.place_for_verification(from);
        const auto& view=scene.walking();
        const auto ray=unit(to-view.eye());
        scene.look((std::atan2(ray[2],ray[0])-view.yaw)/view.sensitivity,
                   (view.pitch-std::asin(ray[1]))/view.sensitivity);
    };
    constexpr std::array<Vec,4> offsets{Vec{.75,0,0},Vec{-.75,0,0},Vec{0,0,.75},Vec{0,0,-.75}};
    bool lifted=false;
    for (const auto& offset:offsets) {
        look_at(center+offset,center);
        if (scene.aimed_inventory_part()==item && scene.target_placement_item()) { lifted=true; break; }
    }
    if (!lifted || !inventory->inventory_carried_here(item) || scene.equipped_edit_tool()!="placement")
        throw std::runtime_error("The placement tool did not pick up the object into the active inventory");
    if (card_clearance(*inventory,-.01) || !card_clearance(*inventory,.01))
        throw std::runtime_error("The Edit Clearance board did not admit and reject its test distances");
    bool found_surface=false;
    const auto surfaces=scene.walking().surfaces;
    for (const auto& surface:surfaces) {
        const auto floor=surface.origin+(surface.u+surface.v)*.3;
        if (floor[1]>scene.walking().maximum[1] || floor[1]<scene.walking().minimum[1]) continue;
        for (const auto& offset:offsets) {
            look_at(floor+offset+Vec{0,1.05,0},floor-Vec{0,.04,0});
            scene.placement_tool.locked=false;
            scene.placement_tool.rotation=identity;
            scene.aim_placement();
            if (!scene.placement_tool.hit) continue;
            scene.placement_tool.locked=true;
            scene.rotate_placement(1,.62);
            if (scene.placement_tool.valid) { found_surface=true; break; }
        }
        if (found_surface) break;
    }
    if (!found_surface) throw std::runtime_error("Could not find clear space for the rotated object");
    const auto pose=scene.placement_tool.transform;
    if (!settle_card(scene,scene.confirm_placement()))
        throw std::runtime_error("Placement confirmation denied: "+scene.inventory_feedback);
    if (inventory->inventory_carried_here(item))
        throw std::runtime_error("The placed object is still assigned to the player");
    if (scene.walking().poses.at(object->pose)!=pose || !std::filesystem::file_size(scene.folder/"portable-items.txt"))
        throw std::runtime_error("Rotated placement did not save its world pose");
    std::ofstream report(receipt);
    report << "The equipped standalone placement tool picked up a world object into inventory, tested the "
              "rack clearance board, rotated the object on a clear support and saved the placement.\n";
    const auto enclosure=std::ranges::find(scene.inventory_parts,"Garden junction case",&InventoryPart::label);
    if (enclosure!=scene.inventory_parts.end()) {
        if (!enclosure->portable_wall || !enclosure->portable_bounds)
            throw std::runtime_error("The portable case lacks its feet or wall bracket");
        const auto case_item=static_cast<std::size_t>(enclosure-scene.inventory_parts.begin());
        const auto original=((*enclosure->portable_bounds)[0]+(*enclosure->portable_bounds)[1])*.5;
        const auto lift=[&](const Vec& at) {
            for (auto offset:offsets) {
                look_at(at+offset+Vec{0,.18,0},at);
                if (scene.aimed_inventory_part()==case_item && scene.target_placement_item()) return true;
            }
            return false;
        };
        const auto floor=Vec{original[0],(*enclosure->portable_bounds)[0][1],original[2]};
        if (!lift(original)) throw std::runtime_error("Could not lift the garden case from its shelf");
        bool shelved=false;
        for (const auto& offset:offsets) {
            look_at(floor+offset+Vec{0,.60,0},floor-Vec{0,.015,0});
            scene.aim_placement();
            const auto& preview=scene.placement_tool;
            if (preview.valid && preview.normal[1]>.98 && std::abs(preview.center[1]-floor[1])<.035 &&
                settle_card(scene,scene.confirm_placement())) { shelved=true; break; }
        }
        if (!shelved || !lift(point(scene.walking().poses.at(enclosure->pose),original)))
            throw std::runtime_error("The garden case did not seat on the shelf and lift again");
        bool mounted=false;
        for (const auto& box:scene.walking().colliders) {
            if (!box.walk_support || box.pose || box.radius[1]<.35 ||
                std::abs(box.center[1]-floor[1])>2.5 || dot(box.center-floor,box.center-floor)>90.) continue;
            for (std::size_t axis=0;axis<3 && !mounted;++axis) {
                if (std::abs(box.axes[axis][1])>.05 || box.radius[axis]>.15) continue;
                for (const double side:{-1.,1.}) {
                    const auto normal=box.axes[axis]*side;
                    const auto face=box.center+normal*box.radius[axis];
                    look_at(face+normal*.72,face-normal*.02);
                    scene.aim_placement();
                    const auto& preview=scene.placement_tool;
                    if (preview.valid && dot(preview.normal,normal)>.98 && settle_card(scene,scene.confirm_placement())) {
                        mounted=true;
                        break;
                    }
                }
            }
            if (mounted) break;
        }
        if (!mounted) throw std::runtime_error("The garden case did not seat against a wall");
        const auto& transform=scene.walking().poses.at(enclosure->pose);
        if (inventory->inventory_carried_here(case_item) ||
            std::abs(dot(direction(transform,*enclosure->portable_wall),Vec{0,1,0}))>.05)
            throw std::runtime_error("The wall-mounted case did not retain its bracket orientation");
        report << "The outdoor case lifted from its shelf, sat back on its feet, and then mounted on its rear bracket.\n";
    }
    if (!report) throw std::runtime_error("Could not write the edit tools receipt");
}

void verify_basement(Scene& scene,const std::filesystem::path& receipt,bool restore) {
    if (restore) {
        const auto site=std::ranges::find(scene.excavations,true,&Scene::Excavation::open);
        if (site==scene.excavations.end() || site->mound<=0. ||
            !std::ranges::any_of(site->cells,[](const auto& cell) { return cell.mass==0.; }))
            throw std::runtime_error("Basement opening and dug soil did not reload");
        std::ofstream(receipt,std::ios::app) << "Restored the removed wall, soil cells and spoil in a new process.\n";
        return;
    }
    verify_room_edit_card(scene);
    auto* map=scene.inventory_machine();
    if (!map || !map->excavation_ready()) throw std::runtime_error("The fabricated card has no soil simulation");
    const auto equip=[&](auto match) {
        const auto part=std::ranges::find_if(scene.inventory_parts,match);
        if (part==scene.inventory_parts.end()) throw std::runtime_error("Missing an excavation tool");
        const auto item=std::size_t(part-scene.inventory_parts.begin());
        if ((!map->inventory_carried_here(item) && map->use_inventory_part(item)!=1) || !map->equip_inventory_item(item))
            throw std::runtime_error("Could not equip "+part->label);
    };
    equip([](const auto& part) { return part.interaction_tool=="room"; });
    const auto look_at=[&](Vec from,Vec to) {
        scene.place_for_verification(from);
        const auto& view=scene.walking();
        const auto direction=unit(to-view.eye());
        scene.look((std::atan2(direction[2],direction[0])-view.yaw)/view.sensitivity,
                   (view.pitch-std::asin(direction[1]))/view.sensitivity);
    };
    const Scene::WallPress::Target* wall=nullptr;
    Scene::Excavation* site=nullptr;
    Vec start{},direction{};
    std::size_t start_cell{};
    for (auto& candidate:scene.excavations) {
        const auto entry=std::ranges::find(scene.wall_press.targets,candidate.wall,&Scene::WallPress::Target::key);
        if (entry==scene.wall_press.targets.end()) continue;
        const auto axis=entry->axis;
        for (std::size_t column=candidate.layers;column<candidate.cells.size()/4-candidate.layers;
             column+=candidate.layers) {
            Vec front=candidate.cells[column].center;
            front[axis]=entry->plane;
            front[1]+=1.;
            Vec eye=front;
            eye[axis]-=entry->sign*.85;
            eye[1]=candidate.cells[column].center[1]-candidate.cells[column].size[1]*.5+WalkWorld::eye_height;
            look_at(eye,front);
            if (scene.aimed_wall_press()==&*entry && scene.open_excavation() && candidate.open) {
                wall=&*entry;
                site=&candidate;
                start=eye;
                direction[axis]=entry->sign;
                start_cell=column;
                break;
            }
        }
        if (site) break;
    }
    if (!site) throw std::runtime_error("Could not reach a removable basement wall: "+scene.inventory_feedback);
    equip([&](const auto& part) { return part.identity==scene.garden_shovel; });
    bool compacted=false;
    const auto dig_column=[&](Vec eye,std::size_t column) {
        for (std::size_t i=0;i<site->layers;++i) {
            const auto& lowest=site->cells[column];
            auto soil_face=lowest.center;
            soil_face[wall->axis]=wall->plane+wall->sign*.02;
            look_at(eye,soil_face);
            if (!settle_card(scene,scene.dig_excavation())) throw std::runtime_error("The shovel could not reach excavated soil");
            for (int tick=0;tick<240;++tick) scene.step_excavation(1./120.);
            compacted=compacted || (lowest.mass>0. && lowest.height<lowest.mass);
        }
        if (site->cells[column].mass>0.) throw std::runtime_error("The soil column did not clear");
    };
    const double side_step=site->cells[start_cell].size[2-wall->axis];
    for (int offset=-1;offset<=1;++offset) {
        auto eye=start;
        eye[2-wall->axis]+=offset*side_step;
        dig_column(eye,start_cell+offset*std::ptrdiff_t(site->layers));
    }
    if (!compacted) throw std::runtime_error("Fallen soil did not compact");
    look_at(start,start+direction);
    for (int i=0;i<110;++i) scene.walk(1./120.,1.,0.,false,false);
    if ((scene.walking().position[wall->axis]-wall->plane)*wall->sign<=.25 || site->mound<=0.)
        throw std::runtime_error("Digging did not leave walkable space and a spoil mound");
    std::ofstream(receipt) << "Fabricated the Nodus soil card, removed a basement wall, dug three soil columns "
                            "with falling and compacting soil, walked into the new space and saved its spoil mound.\n";
}

void verify_weather(Scene& scene,const std::filesystem::path& receipt,bool restored) {
    if (!scene.roof_weather || !scene.map_machine) throw std::runtime_error("The roof weather station did not load");
    auto& weather=*scene.roof_weather;
    auto& map=*scene.map_machine;
    // The sky is the heavens': run the house until its sky is taken, then the outdoor light must be its light.
    const auto settle=[&] {
        // A sky evaluated after the weather now on the port: two newer revisions than the one before.
        const double before=map.sky()?map.sky()->revision:0.;
        for (int turn=0;turn<64 && (!map.sky() || map.sky()->revision<before+2.);++turn) {
            scene.step_weather(.25);
            scene.move_doors(.25);
            scene.step_weather(0.);
        }
        const auto* sky=map.sky();
        if (!sky) throw std::runtime_error("The heavens gave no sky");
        for (int k=0;k<3;++k)
            if (std::abs(scene.sun_direction[k]-sky->light[k])>1e-9)
                throw std::runtime_error("The outdoor light is not the heavens' light");
        if (std::abs(std::hypot(sky->sun[0],sky->sun[1],sky->sun[2])-1.)>1e-9)
            throw std::runtime_error("The heavens' sun is not a direction");
        return sky;
    };
    if (restored) {
        settle();
        if (!std::ranges::all_of(weather.boards,[&](const auto& board) { return map.socket_card_active(board); }) ||
            weather.rain_mm_h<8.99)
            throw std::runtime_error("The roof conditions did not restore from installed cards");
        std::ofstream(receipt,std::ios::app) << "Reopened the property with all four installed roof cards and restored the sky.\n";
        return;
    }
    const auto aim=[&](const Vec& target) {
        const auto& walking=scene.walking();
        const auto ray=unit(target-walking.eye());
        scene.look((std::atan2(ray[2],ray[0])-walking.yaw)/walking.sensitivity,
                   (walking.pitch-std::asin(ray[1]))/walking.sensitivity);
    };
    scene.place_for_verification(weather.ground_eye);
    aim(weather.bottom);
    if (!scene.use_weather_control()) throw std::runtime_error("Cannot climb the roof weather ladder");
    if (std::abs(scene.walking().eye()[1]-weather.roof_eye[1])>.1)
        throw std::runtime_error("The ladder did not reach the weather landing");
    const auto roof_eye=scene.walking().eye();
    for (int frame=0;frame<24;++frame) scene.walk(1./120.,0.,0.,false,false);
    if (std::abs(scene.walking().eye()[1]-roof_eye[1])>.15)
        throw std::runtime_error("The weather landing has no walk support");
    const auto mount=[&](std::string_view title,std::size_t board_index) {
        const auto [item,board]=verify_fabricate_card(scene,title);
        const auto seat=std::ranges::find(scene.inventory_parts,board,&InventoryPart::chip_board);
        if (board!=weather.boards[board_index] || seat==scene.inventory_parts.end())
            throw std::runtime_error("The fabricated weather card has no matching roof socket");
        aim(seat->center);
        if (!map.equip_inventory_item(item) || scene.aimed_inventory_part()!=std::size_t(seat-scene.inventory_parts.begin()) ||
            !scene.use_inventory_part(true))
            throw std::runtime_error("Cannot install a fabricated weather card on the roof: "+scene.inventory_feedback);
        scene.move_doors(0.);
        if (!map.socket_card_active(board)) throw std::runtime_error("The roof socket did not run its installed card");
        return settle();
    };
    const auto* clouded=mount("Roof cloud card",0);
    if (weather.rain_mm_h<8.99 || clouded->cloud_cover<.9 || scene.lights.front().intensity>=.1)
        throw std::runtime_error("The cloud card did not dim sunlight and start rainfall");
    if (scene.irrigation && !scene.irrigation->regions.empty()) {
        const auto was_open=scene.irrigation->open;
        const auto number=scene.irrigation->regions.begin()->first;
        scene.set_irrigation_open(false);
        scene.advance_irrigation(.5);
        const auto water_in=[&] { const auto& r=scene.irrigation->regions.at(number); return r.soil+r.surface; };
        const double before=water_in();
        scene.advance_irrigation(.25);
        const bool rained=water_in()>before && scene.irrigation->flow==0.;
        scene.set_irrigation_open(was_open);
        if (!rained)
            throw std::runtime_error("Rain did not reach the beds independently of sprinkler flow");
    }
    // The sun, season and moon cards are fitted and run; the sky itself is the heavens' ephemeris.
    mount("Roof sun card",1);
    mount("Roof season card",2);
    const auto* sky=mount("Roof moon card",3);
    if (sky->sun_elevation_deg<=0. && scene.house_power.read("pv_available_a")!=0.)
        throw std::runtime_error("The solar array charged with the sun below the horizon");
    // The vane: turning the property a quarter turn turns the vane's cross with it and the sky the other way in the
    // house frame (a body at x, z lies at z, -x after the house turns 90 degrees clockwise).
    if (scene.weather_vane_face) {
        const auto original=scene.vane;
        const Vec before{sky->sun[0],sky->sun[1],sky->sun[2]};
        auto turned=original;
        turned[0]=std::fmod(original[0]+90.,360.);
        if (!scene.set_vane(turned)) throw std::runtime_error("Cannot save the weather vane's heading");
        const auto* after=settle();
        for (int turn=0;turn<64 && scene.walking().vane_pose>0 && scene.walking().vane_heading!=turned[0];++turn)
            scene.move_doors(.25);
        if (scene.walking().vane_pose>0 && scene.walking().vane_heading!=turned[0])
            throw std::runtime_error("The weather vane's cross did not turn to the heading");
        if (std::abs(after->sun[0]-before[2])>.01 || std::abs(after->sun[2]+before[0])>.01 ||
            std::abs(after->sun[1]-before[1])>.01)
            throw std::runtime_error("The sky did not turn with the property's heading");
        if (!scene.set_vane(original)) throw std::runtime_error("Cannot restore the weather vane");
        settle();
    }
    aim(weather.top);
    if (!scene.use_weather_control() || std::abs(scene.walking().eye()[1]-weather.ground_eye[1])>.1)
        throw std::runtime_error("Cannot descend from the weather landing");
    std::ofstream(receipt) << "Climbed the roof ladder and installed four Fabricator cards. Rain and cloud drove "
                             "the live property under the heavens' sun and moon.\n";
}

void verify_terrain_regions(Scene& scene,const std::filesystem::path& receipt,bool reopen) {
    std::ofstream report(receipt);
    auto& t=scene.pond_terrain.value();
    auto& map=*scene.map_machine;
    auto& pond=scene.pond.value();
    const bool shoring=std::getenv("NODUS_VERIFY_SHORING")!=nullptr;
    if (shoring && t.shores.empty()) throw std::runtime_error("No lumber on the woodshop shelves");
    const auto cell=[&](int x,int y,int z) {
        const auto i=t.find({x,y,z});
        if (i==t.absent) throw std::runtime_error("Unmaterialized terrain neighbor");
        return i;
    };
    // The pond ground sends one region a tick to the Geometry board; run the house until every receiver has them all.
    const auto delivered=[&] {
        for (const auto& r:t.regions) for (const auto role:
            {TerrainReceiver::pond,TerrainReceiver::soil,TerrainReceiver::irrigation}) {
            const auto* packet=map.terrain_geometry(role,r.packet.origin);
            if (!packet || packet->revision!=r.packet.revision || packet->solid!=r.packet.solid ||
                packet->sealed!=r.packet.sealed || packet->dimensions!=r.packet.dimensions) return false;
        }
        return true;
    };
    const auto settle=[&] {
        for (std::size_t n=0;n<t.regions.size()*12+240 && !(std::ranges::none_of(t.regions,&Scene::PondTerrain::Region::dirty)
                                                           && delivered());++n) {
            map.idle(1./120.);
            scene.take_ground();
        }
        if (!delivered()) throw std::runtime_error("A region snapshot was lost on its Geometry fiber");
    };
    // A changed fixture (doses, clocks) goes to the machine whole, as a restore.
    const auto push=[&] { scene.restore_ground(); scene.settle_ground(); };
    const auto step=[&] { scene.advance_ground(.125); };
    const auto balance=[&] {
        double water=pond.liters,dry=t.spoil;
        for (const auto& c:t.cells) { water+=c.pore+c.standing; dry+=c.mass; }
        report<<t.regions.size()<<" packets per receiver, "<<t.cells.size()<<" cells, water "<<water
              <<" L, dry + spoil "<<dry<<std::endl;
        if (std::abs(water-pond.initial)>1e-6 || std::abs(dry-t.cells.size())>1e-6)
            throw std::runtime_error("Cross-region material imbalance");
    };
    if (reopen) {
        settle();
        balance();
        if (t.open || !t.cuts.contains({-12,-8}) || t.cells[cell(-12,-1,-8)].standing<=0. ||
            !(t.cells[cell(10,11,-1)].mass<1.) || t.cells[cell(10,11,0)].mass<=0. ||
            !t.cells[cell(-12,-2,-8)].soil_pose || scene.walking().minimum[1]>=t.geometry.origin[1])
            throw std::runtime_error("Lost cross-region excavation, water, support, or slump");
        report<<"Reopened both seams, soil and water, with the liner intact."<<std::endl;
        if (shoring) {
            const auto& f=t.shores.front();
            if (f.span!=0 || !t.supported({-12,2,-9}) || map.inventory_owners()[f.item]!=-1 ||
                scene.walking().poses.at(f.poses[2])[13]>100.)
                throw std::runtime_error("Missing shoring or duplicate lumber after reopening");
            const auto cap=point(scene.walking().poses.at(f.poses[2]),{});
            scene.resume_after_wall_press(cap+Vec{.24,-.18,.54},unit(Vec{-.24,.18,-.54}));
            if (!settle_card(scene,scene.use_construction({})) || f.span!=-1 || !map.inventory_carried_here(f.item))
                throw std::runtime_error("Cannot reclaim installed pine: "+scene.inventory_feedback);
            scene.resume_after_wall_press(t.center+Vec{-2.6,1.65,0.},{1.,0.,0.});
            t.clocks[0].step=0.;
            push();
            for (int n=0;n<16 && t.cells[cell(-12,2,-9)].mass==0.;++n) step();
            if (t.cells[cell(-12,2,-9)].mass==0.) throw std::runtime_error("Unbraced roof stayed suspended");
            report<<"Reopened frame, reclaimed the same bundle, then observed the roof fall."<<std::endl;
            balance();
        }
        return;
    }
    if (t.open || !t.cuts.empty() || t.spoil!=0.) throw std::runtime_error("Requires a fresh terrain fixture");
    const auto shovel=std::ranges::find(scene.inventory_parts,scene.garden_shovel,&InventoryPart::identity);
    const auto index=std::size_t(shovel-scene.inventory_parts.begin());
    if (shovel==scene.inventory_parts.end() || map.use_inventory_part(index)!=1 || !map.equip_inventory_item(index))
        throw std::runtime_error("Cannot equip the shed shovel");
    const auto cut=[&](int x,int y,int z) {
        Vec target=t.geometry.origin+Vec{x+.5,y+.5,z+.5}*t.geometry.spacing;
        if (y==12) target[1]=2.994;
        const auto eye=target+Vec{.015,y==12?1.55:.6,.01};
        scene.resume_after_wall_press(eye,unit(target-eye));
        if (!settle_card(scene,scene.dig_excavation()) || t.open ||
            (y==12?!t.cuts.contains({x,z}):t.cells[cell(x,y,z)].mass>1e-6))
            throw std::runtime_error("Failed shovel cut at "+std::to_string(x)+"/"+std::to_string(y)+"/"+std::to_string(z));
    };
    const auto stand_clear=[&]{scene.resume_after_wall_press(t.center+Vec{-2.6,1.65,0.},{1.,0.,0.});};
    // Apply measured test volumes from the reservoir; only the compiled laws
    // transfer them across a face or entrain pores in a collapsing donor.
    const auto dose=[&](std::size_t i,double liters,bool pore) {
        scene.set_pond_level(pond.liters-liters);
        (pore?t.cells[i].pore:t.cells[i].standing)+=liters;
        t.expose(i);
        push();
        scene.refresh_terrain();
    };
    cut(10,12,0);
    cut(10,11,0);
    stand_clear();
    settle();
    const auto source=cell(10,11,0), donor=cell(10,11,-1);
    if (t.cells[source].region==t.cells[donor].region) throw std::runtime_error("Missing lateral seam");
    const auto clocks=t.clocks;
    t.clocks[0]={.125,.125,0.}; t.clocks[1]={.125,0.,0.};
    dose(source,30.,false);
    step();
    if (!(t.cells[donor].pore>0.)) throw std::runtime_error("No flow across the negative Z seam");
    report<<"Across Z into virgin soil: "<<t.cells[donor].pore<<" L"<<std::endl;
    dose(donor,88.,true);
    t.clocks[0].step=0.; t.clocks[1].step=.125;
    push();
    step();
    if (t.cells[donor].mass>=1. || t.cells[source].mass<=0. || t.cells[source].pore<=0.)
        throw std::runtime_error("Wet soil did not cross back into the excavation");
    report<<"Wet slump across Z: "<<t.cells[source].mass<<" cell, "<<t.cells[source].pore<<" L entrained"<<std::endl;
    for (int y=12;y>=-1;--y) cut(-12,y,-8);
    stand_clear();
    settle();
    const auto above=cell(-12,0,-8), below=cell(-12,-1,-8);
    if (t.cells[above].region==t.cells[below].region) throw std::runtime_error("Missing depth seam");
    t.clocks[0].step=.125; t.clocks[1].step=0.;
    dose(above,30.,false);
    step();
    if (!(t.cells[below].standing>0.)) throw std::runtime_error("No flow into next depth band");
    report<<"Across Y into a new depth band: "<<t.cells[below].standing<<" L"<<std::endl;
    const auto west=cell(-13,0,-8);
    if (t.cells[above].region==t.cells[west].region || !(t.cells[west].pore>0.))
        throw std::runtime_error("No lateral transfer between two generated regions");
    report<<"Across X between generated leaves: "<<t.cells[west].pore<<" L"<<std::endl;
    if (shoring) {
        const auto& f=t.shores.front();
        const auto center=scene.inventory_parts.at(f.item).center;
        scene.resume_after_wall_press(center-Vec{.83,0,0},{1,0,0});
        if (scene.aimed_inventory_part()!=f.item || !scene.use_inventory_part() || !map.equip_inventory_item(f.item))
            throw std::runtime_error("Cannot collect and equip woodshop pine");
        const auto eye=t.cell_center(cell(-12,-2,-8))+Vec{0,t.geometry.spacing*.5+WalkWorld::eye_height,0};
        scene.resume_after_wall_press(eye,unit(Vec{-.1,0.,-1.}));
        if (!settle_card(scene,scene.use_construction({})) || f.span!=0 || !t.supported({-12,2,-9}) ||
            !t.supported({-13,2,-9}) || map.inventory_owners()[f.item]!=-1)
            throw std::runtime_error("Cannot set the heading frame: "+scene.inventory_feedback);
        if (!map.equip_inventory_item(index)) throw std::runtime_error("Lost shovel");
        const auto cavity=cell(-12,2,-9);
        const auto roof=cell(-12,3,-9);
        const auto target=t.cell_center(cavity);
        scene.resume_after_wall_press(target+Vec{0.,0.,.6},{0.,0.,-1.});
        if (!settle_card(scene,scene.dig_excavation()) || t.cells[cavity].mass!=0.)
            throw std::runtime_error("Could not shovel below the cap");
        stand_clear();
        settle();
        t.clocks[0].step=0.;
        t.clocks[1].step=.125;
        push();
        for (int n=0;n<8;++n) step();
        if (t.cells[roof].mass!=1. || t.cells[cavity].mass!=0.)
            throw std::runtime_error("The installed frame failed to carry its roof");
        report<<"Woodshop pickup and hotbar placement passed. Cross-region frame held for eight soil steps."<<std::endl;
    }
    t.clocks=clocks;
    push();
    settle();
    balance();
    if (!scene.save_pond()) throw std::runtime_error("Cannot save underground regions");
}

void verify_pond_terrain(Scene& scene,const std::filesystem::path& receipt,bool restore) {
    if (!scene.pond || !scene.pond_terrain || !scene.map_machine)
        throw std::runtime_error("The pond terrain and Geometry fibers must be installed");
    auto& terrain=*scene.pond_terrain;
    auto& map=*scene.map_machine;
    if (restore) {
        const auto pore=std::accumulate(terrain.cells.begin(),terrain.cells.end(),0.,
            [](double sum,const auto& cell) { return sum+cell.pore; });
        const auto dry=std::accumulate(terrain.cells.begin(),terrain.cells.end(),terrain.spoil,
            [](double sum,const auto& cell) { return sum+cell.mass; });
        if (!terrain.open || terrain.spoil<=0. || pore<=0. || std::abs(dry-double(terrain.cells.size()))>1e-7 ||
            scene.walking().poses.at(terrain.floor_pose)[13]<1000.)
            throw std::runtime_error("The reopened pond lost its opening, spoil, or moisture");
        std::ofstream(receipt)<<"Reopened the pond with the liner removed, the wet soil and spoil intact, and "
                              <<scene.pond->liters<<" L remaining in the pond.\n";
        return;
    }
    // The pond ground sends its regions to the Geometry board, which passes them to the three placed receivers.
    const auto received=[&] {
        for (const auto role:{TerrainReceiver::pond,TerrainReceiver::soil,TerrainReceiver::irrigation})
            if (!map.terrain_geometry(role)) return false;
        return true;
    };
    for (int tick=0;tick<1200 && !received();++tick) { map.idle(1./120.); scene.take_ground(); }
    if (!received()) throw std::runtime_error("A placed terrain receiver got no frame from the pond ground");
    const auto shovel=std::ranges::find(scene.inventory_parts,scene.garden_shovel,&InventoryPart::identity);
    if (shovel==scene.inventory_parts.end()) throw std::runtime_error("The shed shovel is missing");
    const auto item=std::size_t(shovel-scene.inventory_parts.begin());
    if (map.use_inventory_part(item)!=1 || !map.equip_inventory_item(item))
        throw std::runtime_error("The shed shovel did not enter the selected inventory slot");
    const auto aim=[&](const Vec& at) {
        const auto eye=at+Vec{.40,1.55,.10};
        scene.resume_after_wall_press(eye,unit(at-eye));
    };
    aim(terrain.center);
    if (!settle_card(scene,scene.dig_excavation()) || !terrain.open) throw std::runtime_error("The equipped shovel did not open the pond liner");
    const auto [nx,ny,nz]=terrain.geometry.dimensions;
    const auto top=terrain.index(std::size_t((terrain.center[0]-terrain.geometry.origin[0])/terrain.geometry.spacing),
        ny-1,std::size_t((terrain.center[2]-terrain.geometry.origin[2])/terrain.geometry.spacing));
    aim(terrain.cell_center(top));
    if (!settle_card(scene,scene.dig_excavation()) || terrain.cells[top].mass>1e-6)
        throw std::runtime_error("The liner did not expose diggable soil");
    scene.set_pond_supply(false);
    scene.resume_after_wall_press(terrain.center+Vec{-2.6,1.65,0.},{1.,0.,0.});
    const auto water_before=scene.pond->liters;
    double peak_standing{}, slump{};
    for (int i=0;i<240;++i) {
        scene.advance_ground(.125);
        peak_standing=std::max(peak_standing,std::accumulate(terrain.cells.begin(),terrain.cells.end(),0.,
            [](double sum,const auto& cell) { return sum+cell.standing; }));
        slump=std::max(slump,terrain.cells[top].mass);
    }
    // Hold the spill so no water is between the ground and the fountain, then let both settle.
    {
        studio::machines::GroundOrder hold{};
        hold.kind=studio::machines::GroundOrder::spill;
        if (!scene.send_ground(hold)) throw std::runtime_error("The pond ground did not take the spill hold");
        scene.advance_ground(.5);
        scene.settle_pond();
    }
    double pore{}, standing{}, soil=terrain.spoil;
    std::size_t wet{};
    for (std::size_t i=0;i<terrain.cells.size();++i) {
        const auto& cell=terrain.cells[i];
        pore+=cell.pore;
        standing+=cell.standing;
        soil+=cell.mass;
        wet+=(cell.pore+cell.standing)>1e-6;
    }
    if (!(pore>0. && peak_standing>0. && wet>1 && slump>.01 && scene.pond->liters<water_before) ||
        std::abs(soil-double(terrain.cells.size()))>1e-7 ||
        std::abs(scene.pond->liters+pore+standing-water_before)>1e-6 || !scene.save_pond())
        throw std::runtime_error("Pond spill, moisture-driven cave-in, or conserved soil did not settle");
    std::ofstream proof(receipt);
    proof << "Three placed terrain receivers drained to the newest complete Geometry frame. The shovel opened the liner "
          << "and dug out soil. Water spread to " << wet << " cells with " << pore << " L in pores and a peak of "
          << peak_standing << " L standing. " << slump << " cell-equivalents of wet soil fell into the opening. "
          << "Water and dry soil plus dug spoil were conserved. State saved.\n";
}

void verify_pond_timing(Scene& scene,const std::filesystem::path& receipt,bool restore) {
    if (!scene.pond_terrain) throw std::runtime_error("The water and soil clocks were not installed");
    const auto& terrain=*scene.pond_terrain;
    const auto press=[&](const std::optional<Vec>& control,auto use) {
        if (!control) throw std::runtime_error("A pond terrain selector is missing");
        for (const auto& offset:std::array<Vec,4>{Vec{.55,0,0},Vec{-.55,0,0},Vec{0,0,.55},Vec{0,0,-.55}}) {
            scene.resume_after_wall_press(*control+offset,unit(Vec{}-offset));
            if ((scene.*use)()) return;
        }
        throw std::runtime_error("Could not reach a physical pond terrain selector");
    };
    const auto second=[](TerrainClock clock) {
        double simulation{};
        for (int tick=0;tick<8;++tick) simulation+=clock.advance(.125);
        return simulation;
    };
    const auto& [water,soil]=terrain.clocks;
    if (!restore) {
        press(terrain.timing_controls[0],&Scene::use_pond_timing);
        if (second(water)!=.5 || second(soil)!=1.)
            throw std::runtime_error("Changing the water policy altered the independent soil clock");
        press(terrain.timing_controls[1],&Scene::use_pond_timing);
        press(terrain.timing_controls[1],&Scene::use_pond_timing);
        press(terrain.spill_control,&Scene::use_pond_control);
        if (terrain.spill_steps!=0) throw std::runtime_error("The physical Spill selector did not hold discharge");
        press(terrain.spill_control,&Scene::use_pond_control);
    }
    if (water.interval!=.25 || water.step!=.125 || soil.interval!=.5 || soil.step!=.25 || terrain.spill_steps!=8)
        throw std::runtime_error("The terrain controllers lost their independent timing or spill limit");
    std::ofstream proof(receipt);
    if (restore) proof<<"Reopened the property with separate saved water and soil DT policies and the limited spill setting.\n";
    else proof<<"Operated the physical WATER DT and SOIL DT buttons and checked independent simulation clocks. "
                 "Water advances 0.125 s every 0.25 s and soil advances 0.25 s every 0.5 s. "
                 "The SPILL selector held and then limited water discharge.\n";
}

void verify_pond(Scene& scene,const std::filesystem::path& receipt) {
    if (!scene.pond) throw std::runtime_error("The pond is missing its city-water service");
    auto& pond=*scene.pond;
    const auto start=pond.liters;
    scene.set_pond_supply(true);
    scene.advance_pond(2.5);
    if (!(pond.flow>0. && pond.liters>start)) throw std::runtime_error("The factory pond pipe did not deliver water");
    if (pond.float_pose) {
        // The coil follows the float a step later: two steps at each level.
        scene.set_pond_level(pond.fill_low-1.);
        scene.advance_pond(.25);
        if (!(pond.float_contact && pond.fill_flow>0.))
            throw std::runtime_error("The low pond float did not energize the fill coil");
        scene.set_pond_level(pond.fill_high+1.);
        scene.advance_pond(.25);
        if (pond.float_contact || pond.fill_flow!=0. || pond.flow<=0.)
            throw std::runtime_error("The high pond float did not close the dedicated fill valve independently");
        scene.set_pond_level(start);
    }
    scene.set_pond_supply(false);
    scene.advance_pond(.125);
    const auto isolated=pond.liters;
    scene.advance_pond(1.25);
    if (pond.flow!=0. || std::abs(pond.liters-isolated)>1e-9 || !scene.save_pond())
        throw std::runtime_error("The pond city shutoff did not stop water");
    const auto seats=std::ranges::count_if(scene.inventory_parts,[](const auto& part) {
        return part.chip_board.find("garden.pond.")!=std::string::npos && !part.panel_cover;
    });
    if (seats!=3) throw std::runtime_error("The pond does not have three accessible card slots");
    auto* map=scene.inventory_machine();
    if (pond.clock_contact) {
        const auto position=*pond.clock_contact+Vec{0.,.42,.85};
        scene.resume_after_wall_press(position,unit(*pond.clock_contact-position));
        if (!scene.aimed_pond_clock()) throw std::runtime_error("Cannot reach the pond's Clock In contact");
        pond.clock_source.clear();
        std::optional<double> clock;
        do {
            if (!scene.use_pond_control()) throw std::runtime_error("The pond clock contact did not accept a patch");
            clock=map->pond_clock_hz(pond.clock_source);
        } while (!pond.clock_source.empty() && !clock);
        if (!clock) throw std::runtime_error("The pond did not receive a clock from any patchable source");
        const auto source=pond.clock_source;
        scene.advance_pond(.125);   // the patch has reached the fountain
        const auto phase=pond.phase;
        const auto from=pond.state->clock;
        scene.advance_pond(.125);
        const auto expected=std::fmod(phase+2.*std::numbers::pi*std::clamp(*clock/880.,.125,3.)*(pond.state->clock-from),
                                      2.*std::numbers::pi);
        if (std::abs(pond.phase-expected)>1e-8 || !scene.save_pond())
            throw std::runtime_error("The valve sequencer did not follow the patched clock");
        pond.clock_source.clear();
        scene.restore_pond_settings();
        if (pond.clock_source!=source || map->pond_clock_hz(source)!=clock)
            throw std::runtime_error("The pond did not restore the saved clock patch");
        pond.clock_source="unavailable-clock-for-verification";
        scene.advance_pond(.125);   // the silent patch has reached the fountain
        const auto paused=pond.phase;
        scene.advance_pond(.125);
        if (pond.phase!=paused) throw std::runtime_error("An unavailable patch switched to another pond clock");
        while (!pond.clock_source.empty()) {
            if (!scene.use_pond_control()) throw std::runtime_error("The pond patch could not return to local clock");
        }
        scene.advance_pond(.25);
        if (pond.phase==paused) throw std::runtime_error("The unpatched pond clock did not resume");
        if (!scene.save_pond()) throw std::runtime_error("Could not save the unpatched pond clock");
    }
    const auto [card,board]=verify_fabricate_card(scene,"Pond valve card");
    const auto seat=std::ranges::find(scene.inventory_parts,board,&InventoryPart::chip_board);
    if (seat==scene.inventory_parts.end() || !map->equip_inventory_item(card) ||
        map->use_inventory_part(seat-scene.inventory_parts.begin())!=2)
        throw std::runtime_error("The pond did not accept its fabricated valve card");
    scene.move_doors(1./120.);
    // The fitted card is asked each step and its answer replaces the factory aperture law on the next.
    scene.advance_pond(.5);
    const auto& fountain=*pond.state;
    if (!fountain.card_used[0] || std::abs(fountain.answered_aperture-fountain.answered_question[0])>1e-7 ||
        !map->save_socketed_cards(scene.folder))
        throw std::runtime_error("The fabricated valve card did not replace the factory aperture law");
    std::ofstream report(receipt);
    report << "The pond filled from its direct city branch, stopped at its shutoff, and ran a fabricated "
              "valve card in its own slot.\n";
    if (pond.float_pose)
        report << "Low water energized the separate fill coil through the float's signal FIFO. "
                  "High water closed that valve while the fountain kept running.\n";
    if (pond.clock_contact)
        report << "The labeled Clock In contact patched a studio tone through a Nodus FIFO, restored its saved "
                  "source, waited when the source was unavailable, and returned to the local clock.\n";
}

void verify_aquarium_commission(Scene& scene,const std::filesystem::path& receipt,
                                 const std::filesystem::path& editions,WallPressReload& reload) {
    if (!scene.pond_terrain || !scene.pond_terrain->aquarium || scene.pond_terrain->open ||
        scene.pond_terrain->aquarium->installed || !scene.map_machine)
        throw std::runtime_error("Commissioning requires an untouched pond and empty chamber");
    auto& terrain=*scene.pond_terrain;
    auto& map=*scene.map_machine;
    std::ofstream report(receipt);
    const auto equip=[&](auto item) {
        if (item==scene.inventory_parts.end()) throw std::runtime_error("Missing excavation tool");
        const auto index=std::size_t(item-scene.inventory_parts.begin());
        if ((!map.inventory_carried_here(index) && map.use_inventory_part(index)!=1) || !map.equip_inventory_item(index))
            throw std::runtime_error("Cannot equip "+item->identity);
    };
    equip(std::ranges::find(scene.inventory_parts,scene.garden_shovel,&InventoryPart::identity));
    const auto aim=[&](const Vec& target) {
        const auto eye=target+Vec{.14,1.55,.04};
        scene.resume_after_wall_press(eye,unit(target-eye));
    };
    aim(terrain.center);
    if (!settle_card(scene,scene.dig_excavation()) || !terrain.open) throw std::runtime_error("Cannot open the pond liner");
    report<<"Opened fresh pond liner with the equipped shovel."<<std::endl;
    const auto [nx,ny,nz]=terrain.geometry.dimensions;
    std::size_t dug{};
    for (auto y=ny;y-->0;) for (std::size_t z=0;z<nz;++z) for (std::size_t x=0;x<nx;++x) {
        const auto index=terrain.index(x,y,z);
        const auto at=terrain.cell_center(index);
        if (!terrain.aquarium->intersects(at,terrain.geometry.spacing*.5) || terrain.cells[index].mass<=1e-6) continue;
        aim(at);
        if (!settle_card(scene,scene.dig_excavation()) || terrain.cells[index].mass>1e-6)
            throw std::runtime_error("Shovel cannot clear pond cell "+std::to_string(index)+" after "+std::to_string(dug));
        ++dug;
    }
    if (!dug || std::abs(terrain.spoil-double(dug))>1e-6) throw std::runtime_error("Incorrect chamber spoil");
    report<<"Excavated "<<dug<<" cells through shovel actions, spoil "<<terrain.spoil<<std::endl;
    verify_room_edit_card(scene);
    report<<"Installed Room Edit."<<std::endl;
    for (const auto* label:{"Structural integrity card","Breakage card"}) {
        const auto [card,board]=verify_fabricate_card(scene,label);
        auto seat=std::ranges::find(scene.inventory_parts,board,&InventoryPart::chip_board);
        if (seat==scene.inventory_parts.end() || !map.equip_inventory_item(card) ||
            map.use_inventory_part(seat-scene.inventory_parts.begin())!=2)
            throw std::runtime_error("Cannot seat "+board);
        scene.move_doors(0.);
        if (!map.socket_card_active(board)) throw std::runtime_error("Inactive "+board);
        report<<"Programmed and seated "<<board<<std::endl;
    }
    equip(std::ranges::find(scene.inventory_parts,"room",&InventoryPart::interaction_tool));
    aim(terrain.center);
    if (!scene.build_pond_aquarium(editions)) throw std::runtime_error("Room tool rejected the aquarium: "+scene.inventory_feedback);
    for (int tick=0;tick<2400 && terrain.aquarium_ask;++tick) { map.idle(1./120.); scene.take_ground(); }
    if (!scene.wall_press.process)
        throw std::runtime_error("Room tool rejected the aquarium: "+scene.inventory_feedback+" "+scene.wall_press.feedback);
    report<<"Room tool accepted the clearances and structural load."<<std::endl;
    const auto start=SDL_GetTicks();
    while (scene.wall_press.process && scene.wall_press.ready.empty() && SDL_GetTicks()-start<900000) {
        scene.step_wall_press(.01,0);
        SDL_Delay(25);
    }
    if (scene.wall_press.ready.empty()) throw std::runtime_error("Commissioning failed: "+scene.wall_press.feedback);
    const auto target=wall_edition(editions,scene.wall_press.ready);
    save_for_wall_reload(scene,target);
    reload=wall_press_reload(scene,target,true);
}

void verify_installed_aquarium(Scene& scene,const std::filesystem::path& receipt) {
    if (!scene.pond_terrain || !scene.pond_terrain->aquarium || !scene.pond_terrain->aquarium->installed)
        throw std::runtime_error("The installed aquarium was missing from the reopened property");
    auto& terrain=*scene.pond_terrain;
    const auto& aquarium=*terrain.aquarium;
    const auto& doors=scene.walking().doors;
    const auto hatch=std::ranges::find(doors,aquarium.hatch_pose,&Door::pose);
    if (hatch==doors.end() || !std::ranges::any_of(terrain.geometry.sealed,[](auto word) { return word!=0; }))
        throw std::runtime_error("The aquarium needs its physical hatch and sealed terrain cells");
    const auto forward=unit(Vec{aquarium.anchor[0]-aquarium.approach[0],0.,aquarium.anchor[2]-aquarium.approach[2]});
    scene.resume_after_wall_press(aquarium.approach+Vec{0,WalkWorld::eye_height,0},forward);
    for (int frame=0;frame<620;++frame) scene.walk(1./120.,1.,0.,false,false);
    const auto position=scene.walking().position;
    const auto delta=hatch->threshold-position;
    const auto advance=dot(delta,forward);
    if (advance<-.06 || advance>1.25 || position[1]>aquarium.anchor[1]+WalkWorld::eye_height+.42)
        throw std::runtime_error("The stairs did not reach the closed pressure hatch");
    scene.resume_after_wall_press(position,unit(hatch->threshold+Vec{0,1.1,0}-position));
    if (scene.use_and_wait()!=&*hatch) throw std::runtime_error("The player could not open the physical porthole hatch");
    for (int frame=0;frame<120;++frame) scene.move_doors(1./120.);
    scene.resume_after_wall_press(position,forward);
    for (int frame=0;frame<170;++frame) {
        scene.walk(1./120.,1.,0.,false,false);
        const auto offset=scene.walking().position-aquarium.anchor;
        if (std::hypot(offset[0],offset[2])<.65) {
            std::ofstream(receipt,std::getenv("NODUS_VERIFY_COMMISSION_AQUARIUM")?std::ios::app:std::ios::trunc)<<"Reopened the installed first aquarium section, walked down from the courtyard, "
                                     "stopped at the closed porthole hatch and entered after opening it. "
                                     "The shell excluded water from its sealed terrain cells.\n";
            return;
        }
    }
    throw std::runtime_error("Walk / Collide did not cross the opened porthole hatch");
}

void verify_controller_receivers(Scene& scene) {
    auto& map=*scene.map_machine;
    const auto resident_feet=[&] {
        const auto people=map.occupants();
        const auto resident=std::ranges::find(people,"Resident",&MapOccupant::identity);
        if (resident==people.end()) throw std::runtime_error("Game I/O has no independent Resident");
        return resident->feet;
    };
    const auto player_origin=scene.walking().position,player_heading=scene.heading();
    const auto swap=[&] {
        for (const auto& receiver:scene.game_io->receivers)
            for (const auto& offset:std::array<Vec,4>{Vec{.65,0,0},Vec{-.65,0,0},Vec{0,0,.65},Vec{0,0,-.65}}) {
                scene.resume_after_wall_press(receiver.at+offset,unit(Vec{}-offset));
                if (scene.aimed_game_receiver() && scene.swap_game_receivers()) return;
            }
        throw std::runtime_error("Could not reach the physical Game I/O receiver plugs");
    };
    if (scene.game_io->swapped) swap();
    scene.resume_after_wall_press(player_origin,player_heading);
    const auto before=resident_feet();
    const auto local_pose=scene.view_pose();
    if (!map.submit_ai_walk({WalkOperation::look,{12.,0.}}))
        throw std::runtime_error("The Game I/O AI receiver rejected a Resident look command");
    for (const auto& input:std::array<Vec,4>{Vec{1,0,0},Vec{-1,0,0},Vec{0,1,0},Vec{0,-1,0}}) {
        for (int step=0;step<8;++step)
            if (!map.submit_ai_walk({WalkOperation::walk,{1./30.,input[0],input[1],0.}}))
                throw std::runtime_error("The Game I/O AI receiver rejected a Resident movement command");
        if (dot(resident_feet()-before,resident_feet()-before)>1e-5) break;
    }
    scene.move_doors(1./120.);
    const auto after=resident_feet();
    const auto reply=map.resident_receipt();
    const auto& avatar=scene.walking().poses.at(map.resident_avatar_pose());
    if (dot(after-before,after-before)<=1e-5 || scene.view_pose()!=local_pose || !reply ||
        std::abs(avatar[12]-after[0])>1e-4 || std::abs(avatar[13]-after[1])>1e-4 ||
        std::abs(avatar[14]-after[2])>1e-4)
        throw std::runtime_error("Default AI routing failed to move the Resident and avatar while holding the Player still");
    for (std::size_t i=0;i<2;++i) {
        const auto& receiver=scene.game_io->receivers[i];
        if (point(scene.walking().poses.at(receiver.pose),receiver.at)!=receiver.at)
            throw std::runtime_error("The default receivers were not seated in their authored plugs");
    }
    swap();
    if (!scene.game_io->swapped) throw std::runtime_error("The receiver plugs did not swap");
    for (std::size_t i=0;i<2;++i) {
        const auto& receiver=scene.game_io->receivers[i];
        const auto delta=point(scene.walking().poses.at(receiver.pose),receiver.at)-scene.game_io->receivers[1-i].at;
        if (dot(delta,delta)>1e-10) throw std::runtime_error("A physical receiver plug did not move to the other seat");
    }
    const auto player_yaw=scene.walking().yaw;
    if (!map.submit_ai_walk({WalkOperation::look,{12.,0.}}) || scene.walking().yaw==player_yaw ||
        resident_feet()!=after || map.submit_ai_walk({WalkOperation::place,{0.,0.,0.}}))
        throw std::runtime_error("The swapped AI receiver did not target only the Player");
    const auto after_ai=scene.view_pose();
    for (const auto& input:std::array<Vec,4>{Vec{1,0,0},Vec{-1,0,0},Vec{0,1,0},Vec{0,-1,0}}) {
        for (int step=0;step<8;++step) scene.walk(1./30.,input[0],input[1],false,false);
        if (dot(resident_feet()-after,resident_feet()-after)>1e-5) break;
    }
    if (scene.view_pose()!=after_ai || dot(resident_feet()-after,resident_feet()-after)<=1e-5)
        throw std::runtime_error("The swapped human receiver did not move only the Resident");
    swap();
    scene.resume_after_wall_press(player_origin,player_heading);
}

void verify_power_controls(Scene& scene,std::ostream& report) {
    HousePowerPage guide(scene.house_power,*scene.house_power.control("branch-transfer"));
    guide.key(SDL_SCANCODE_W);
    guide.key(SDL_SCANCODE_B);
    guide.key(SDL_SCANCODE_W);
    auto& power=scene.house_power;
    const auto switched=std::ranges::count_if(power.feeders(),&HousePower::Feeder::switched);
    if (power.panels().contains("branch-transfer") || switched==0 || scene.transfer_throws.size()!=3*size_t(switched) || !power.breakers("branch-transfer").empty())
        throw std::runtime_error("Transfer handles do not match the panel mains");
    guide.key(SDL_SCANCODE_B);
    for (const auto& branch:power.branches())
        if (branch.panel=="clinical-panel" ? branch.volts<100. : branch.volts!=0.)
            throw std::runtime_error("Master isolation failed for "+branch.id);
    if (power.volts_at("clinical_lab-receptacles")<100. || !power.panels().at("clinical-panel").service_only)
        throw std::runtime_error("Clinical service-only feed absent");
    guide.key(SDL_SCANCODE_B);
    HousePowerPage meter_page(power,*power.control("meter"));
    meter_page.key(SDL_SCANCODE_EQUALS);
    meter_page.key(SDL_SCANCODE_N);
    if (power.read("contract_active")==0. || power.read("contract_rate")!=.01)
        throw std::runtime_error("Meter contract control failed");
    meter_page.key(SDL_SCANCODE_U);
    if (power.volts_at("clinical_lab-receptacles")!=0. || power.read("export_w")!=0.)
        throw std::runtime_error("Clinical lab backfeed or islanded export");
    meter_page.key(SDL_SCANCODE_U);
    meter_page.key(SDL_SCANCODE_N);
    meter_page.key(SDL_SCANCODE_MINUS);
    report<<switched<<" paired switches. Transfer master isolated its destinations. Clinical lab stayed on service."
          <<" Utility loss disconnected clinical supply and export."<<std::endl;
    const auto meter=std::ranges::find(scene.inventory_parts,"multimeter",&InventoryPart::interaction_tool);
    if (meter==scene.inventory_parts.end()) throw std::runtime_error("Portable meter absent");
    auto* inventory=scene.inventory_machine();
    const auto index=static_cast<size_t>(meter-scene.inventory_parts.begin());
    if (!inventory || inventory->use_inventory_part(index)!=1 || !inventory->equip_inventory_item(index) ||
        scene.equipped_edit_tool()!="multimeter") throw std::runtime_error("Meter pickup/equip failed");
    report<<"Equipped "<<meter->identity<<std::endl;
    for (const auto& [panel_id,panel]:power.panels()) {
        HousePowerPage page(power,*power.control(panel_id));
        for (int mode=0;mode<5;++mode) page.key(SDL_SCANCODE_M);
    }
    // A panel fed from its own transformer carries load over a real cable.
    for (const auto& f:power.feeders()) {
        if (!f.switched) {
            if (f.gauge.empty() || f.length_m<=0. || f.loop_ohm<=0. || f.amps<=0. || f.drop_v<=0.)
                throw std::runtime_error("Unloaded transformer secondary "+f.id);
            report<<f.label<<" "<<power.panels().at(f.panel).rating<<" A, "<<f.gauge<<" Cu, length "<<f.length_m
                  <<" m, "<<f.amps<<" A, drop "<<f.drop_v<<" V"<<std::endl;
        }
    }
    for (const auto& id:{"barn-panel","outlet/kitchen-receptacles"}) {
        const auto* control=power.control(id);
        const auto rows=power.breakers(id);
        if (!control || rows.size()!=1) throw std::runtime_error("Missing protected circuit "+std::string(id));
        auto& b=*rows.front();
        const bool outlet=b.protection==HousePower::Protection::outlet;
        HousePowerPage page(power,*control,true);
        page.key(SDL_SCANCODE_PERIOD);
        page.key(SDL_SCANCODE_M);
        if (!b.card_installed) power.swap_card(b);
        power.adjust_card(b,100.);
        power.adjust_reactive(b,50.);
        const auto reading=power.measure(b,outlet);
        if (reading.watts<99. || reading.vars<49. || reading.ohms<=0. ||
            power.measure(b,outlet,1.).amps>=reading.amps) throw std::runtime_error("Meter pickup law failed");
        page.key(SDL_SCANCODE_T);
        if (!b.ground_open || b.outlet_v()!=0. || (b.volts>0.)!=outlet)
            throw std::runtime_error("GFCI opened wrong load "+b.id);
        power.select_supply(b.feeder,HousePower::Supply::off);
        page.key(SDL_SCANCODE_R);
        if (!b.ground_open) throw std::runtime_error("Unpowered GFCI reset");
        power.select_supply(b.feeder,HousePower::Supply::utility);
        page.key(SDL_SCANCODE_R);
        if (b.outlet_v()<=0.) throw std::runtime_error("GFCI did not reset");
        power.set_leakage(b,.004);
        if (b.ground_open) throw std::runtime_error("Early GFCI trip");
        power.set_leakage(b,.006);
        page.key(SDL_SCANCODE_R);
        if (!b.ground_open) throw std::runtime_error("Reset into live leakage");
        power.set_leakage(b,0.);
        page.key(SDL_SCANCODE_R);
        if (b.outlet_v()<=0.) throw std::runtime_error("GFCI failed to restore service");
        report<<id<<" TEST, source loss, reset lockout, 4/6 mA, recovery passed"<<std::endl;
    }
}

void verify_hal_controls(Scene& scene,std::ostream& report) {
    auto& map=*scene.map_machine;
    const auto press=[&](const std::string& key) {
        const auto at=scene.learning_controls.at(key);
        for (const double step:{.88,1.14,1.36}) {
            const Vec eye{at[0],key.starts_with("shop.")?4.55:WalkWorld::crouch_eye_height,at[2]+step};
            scene.resume_after_wall_press(eye,unit(at-eye));
            if (scene.aimed_learning()==key) break;
        }
        if (scene.aimed_learning()!=key || !scene.use_learning())
            throw std::runtime_error("Cannot reach panel button "+key);
        for(int i=0;i<3;++i) map.idle(.016);
    };
    for (std::string key:{"video","control","geometry","ethernet","fiber","mode"}) {
        press("hal."+key);
        if (!map.hal_active(key)) throw std::runtime_error("Unlit HAL button "+key);
    }
    press("hal.clear");
    report<<"Aimed and pressed all seven rack buttons through the walk camera"<<std::endl;
    press("shop.frame");
    press("shop.frame");
    press("shop.glue");
    press("shop.clamp");
    if (!scene.shop_reverse || !scene.shop_glue || !scene.shop_clamp || !ConstructionGhost::selected(scene))
        throw std::runtime_error("Woodshop projector or joinery controls failed");
    report<<scene.shop_status()<<std::endl;

}

void verify_learning(Scene& scene,const std::filesystem::path& receipt) {
    auto& map=*scene.map_machine;
    const auto& rack=map.learning_state();
    const auto initial=rack.weights;
    const auto aim=[&](Vec at) {
        // Approach from the lab floor at the walk controller's normal kneeling height.
        const Vec eye{at[0],WalkWorld::crouch_eye_height,at[2]+.91};
        scene.resume_after_wall_press(eye,unit(at-eye));
    };
    const auto press=[&](const std::string& action) {
        aim(scene.learning_controls.at(action));
        if (!scene.use_learning()) throw std::runtime_error("Cannot reach "+action);
    };
    press("learn");
    if (rack.enabled || rack.seats.size()!=4) throw std::runtime_error("Invalid learning interlock");
    std::ofstream report(receipt);
    for (const auto& [name,seat]:rack.seats) {
        auto& items=scene.inventory_parts;
        const auto card=std::ranges::find_if(items,[&](const auto& item) {
            return item.override_card && item.override_interface=="nn."+name;
        });
        if (card==items.end()) throw std::runtime_error("Missing loose "+name);
        const auto index=std::size_t(card-items.begin());
        aim(card->center);
        if (scene.aimed_inventory_part()!=index || !scene.use_inventory_part(true) ||
            !map.equip_inventory_item(index)) throw std::runtime_error("Cannot pick up "+name+": "+scene.inventory_feedback);
        aim(items[seat].center);
        if (scene.aimed_inventory_part()!=seat || !scene.use_inventory_part(true) ||
            map.installed_panel_boards()[seat]!=index+1) throw std::runtime_error("Cannot fit "+name+": "+scene.inventory_feedback);
        report<<"Seated "<<card->identity<<" in "<<items[seat].identity<<std::endl;
    }
    press("load");
    if (!rack.loaded) throw std::runtime_error("Dataset load failed: "+scene.inventory_feedback);
    for (int i=0;i<20 && !rack.inferences;++i) map.idle(.016);
    if (!rack.inferences || rack.weights!=initial || rack.updates) throw std::runtime_error("Cold inference failed");
    report<<"Drive loaded, cold inference "<<rack.prediction[0]<<", weight "<<initial[0]<<std::endl;
    press("learn");
    for (int i=0;i<20 && rack.updates<2;++i) map.idle(.016);
    if (rack.updates<2 || rack.weights==initial) throw std::runtime_error("No native weight changes: "+rack.status);
    press("learn");
    const auto trained=rack.weights;
    for (int i=0;i<5;++i) map.idle(.016);
    press("load");
    for (int i=0;i<20 && rack.inferences<2;++i) map.idle(.016);
    if (rack.enabled || rack.inferences!=2 || rack.weights!=trained) throw std::runtime_error("Learning did not stop");
    report<<rack.updates<<" training replies, weight "<<trained[0]<<", bias "<<rack.bias[0]<<std::endl;
    aim(scene.inventory_parts.at(rack.seats.at("loss")).center);
    if (!scene.use_inventory_part(true) || map.learning_ready()) throw std::runtime_error("Loss card removal failed");
    press("learn");
    if (rack.enabled) throw std::runtime_error("Accepted training without loss card");
    report<<"Switch off held weights. Unseated loss card inhibited training."<<std::endl;
}

void verify_wall_construction(Scene& scene,const std::filesystem::path& receipt,
                              const std::filesystem::path& editions,WallPressReload& reload) {
    verify_room_edit_card(scene);
    verify_custody_pickups(scene,receipt);
    auto& map=*scene.map_machine;
    const auto recipe=std::ranges::find(scene.paper_sheets,true,&Scene::PaperSheet::construction);
    const auto paper=std::ranges::find(scene.inventory_parts,recipe->document,&InventoryPart::paper_document);
    if (paper==scene.inventory_parts.end() || !map.equip_inventory_item(paper-scene.inventory_parts.begin()))
        throw std::runtime_error("The wall sheet did not enter the active inventory");
    double width{};
    for (const auto& [center,half]:recipe->boxes) width=std::max(width,center[0]+half[0]);
    const Vec origin{28.89,3.,3.33},target=origin-Vec{0,0,width*.5};
    const Vec eye=target+Vec{-1.1,1.65,0};
    scene.resume_after_wall_press(eye,unit(target-eye));
    if (!settle_card(scene,scene.use_construction(editions)) || !scene.construction_site ||
        dot(scene.construction_site->origin-origin,scene.construction_site->origin-origin)>1e-5)
        throw std::runtime_error("The authored wall preview could not mark its garage site: "+scene.inventory_feedback);
    const Vec material_target=target+Vec{0,.65,0};
    scene.resume_after_wall_press(eye,unit(material_target-eye));
    for (const auto& [material,quantity]:recipe->materials) {
        const auto bundle=std::ranges::find_if(scene.inventory_parts,[&](const auto& item) {
            return item.construction_material==material && item.construction_quantity==quantity;
        });
        if (bundle==scene.inventory_parts.end()) throw std::runtime_error("Construction stock is missing: "+material);
        const auto index=std::size_t(bundle-scene.inventory_parts.begin());
        if (map.use_inventory_part(index)!=1 || !map.equip_inventory_item(index) ||
            !settle_card(scene,scene.use_construction(editions)) || map.inventory_carried_here(index) ||
            map.inventory_owners()[index]!=-1)
            throw std::runtime_error("Could not deposit real wall stock: "+material+" "+scene.inventory_feedback);
    }
    if (!map.equip_inventory_item(paper-scene.inventory_parts.begin()) ||
        !settle_card(scene,scene.use_construction(editions)) || scene.wall_press.process)
        throw std::runtime_error("Assembly accepted the wall sheet in place of a screwdriver");
    const auto driver=std::ranges::find(scene.inventory_parts,true,&InventoryPart::tool);
    if (driver==scene.inventory_parts.end()) throw std::runtime_error("The construction check needs a Phillips driver");
    const auto driver_id=std::size_t(driver-scene.inventory_parts.begin());
    if ((!map.inventory_carried_here(driver_id) && map.use_inventory_part(driver_id)!=1) || !map.equip_inventory_item(driver_id))
        throw std::runtime_error("Could not pick up and equip the Phillips driver");
    if (!settle_card(scene,scene.use_construction(editions)) || !scene.construction_building)
        throw std::runtime_error("The equipped screwdriver did not start an ordinary wall rebuild: "+scene.inventory_feedback);
    const auto deadline=SDL_GetTicks()+900000;
    while (scene.wall_press.process && scene.wall_press.ready.empty() && SDL_GetTicks()<deadline) {
        scene.step_wall_press(.01,0);
        SDL_Delay(25);
    }
    if (scene.wall_press.ready.empty()) throw std::runtime_error(scene.wall_press.feedback);
    const auto destination=wall_edition(editions,scene.wall_press.ready);
    save_for_wall_reload(scene,destination);
    reload=wall_press_reload(scene,destination,true);
    std::ofstream(receipt,std::ios::app) << "Placed the printed wall sheet, deposited each real inventory bundle, "
        "and authorized the native wall rebuild with the equipped screwdriver.\n";
}

void verify_constructed_wall(Scene& scene,const std::filesystem::path& receipt) {
    if (scene.construction_site || scene.construction_serial!=1 || scene.construction_spent.size()!=3)
        throw std::runtime_error("Assembly material custody did not survive the edition rebuild");
    bool paper=false, printed=false;
    for (std::size_t i=0;i<scene.inventory_parts.size();++i) {
        const auto& item=scene.inventory_parts[i];
        if (!scene.map_machine->inventory_carried_here(i)) continue;
        paper|=!item.paper_document.empty() && std::filesystem::is_regular_file(item.paper_document);
        printed|=item.printed_from.has_value() && std::filesystem::is_regular_file(item.image_mesh);
    }
    if (!paper || !printed) throw std::runtime_error("A carried construction sheet or Fabricator part was lost");
    const auto across=[&](double z) {
        scene.resume_after_wall_press({28.22,3.+WalkWorld::eye_height,z},{1.,0.,0.});
        for (int i=0;i<80;++i) scene.walk(1./120.,1.,0.,false,false);
        return scene.walking().position[0];
    };
    if (across(2.75)>28.84 || across(1.55)<29.1)
        throw std::runtime_error("The rebuilt wall did not stop a solid approach and admit its opening");
    std::ofstream(receipt,std::ios::app) << "Reopened the built edition with the carried sheet and Fabricator part. "
        "Walk / Collide stopped at its solid panel and passed through its opening.\n";
}

void verify_game_io(Scene& scene,const std::filesystem::path& receipt,
                    const std::filesystem::path& editions,WallPressReload& reload) {
    if (!scene.game_io || !scene.map_machine) throw std::runtime_error("The game I/O rack did not load");
    SDL_Event event{};
    event.type=SDL_EVENT_KEY_DOWN;
    event.key.scancode=SDL_SCANCODE_W;
    if (!scene.map_machine->route_game_event(&event,sizeof(event)) || event.type!=SDL_EVENT_KEY_DOWN ||
        event.key.scancode!=SDL_SCANCODE_W)
        throw std::runtime_error("The controller event did not cross the game event FIFO");
    const auto offers=popup_offer(GamePopup::clock)|popup_offer(GamePopup::memory)|popup_offer(GamePopup::inventory);
    if (scene.map_machine->request_game_popup(offers)!=GamePopup::memory ||
        scene.map_machine->request_game_popup(popup_offer(GamePopup::geometry))!=GamePopup::geometry ||
        scene.map_machine->request_game_popup(0)!=GamePopup::none)
        throw std::runtime_error("Game Events did not resolve the available popup contexts");
    const auto before=scene.walking().yaw;
    scene.look(10.,0.);
    if (scene.walking().yaw==before) throw std::runtime_error("The routed event did not reach Walk / Collide");
    const auto human_heading=scene.walking().yaw;
    if (scene.map_machine->has_ai_receivers()) verify_controller_receivers(scene);
    else if (scene.map_machine->has_ai_walk() &&
        (!scene.map_machine->submit_ai_walk({WalkOperation::look,{10.,0.}}) ||
         scene.walking().yaw==human_heading ||
         scene.map_machine->submit_ai_walk({WalkOperation::place,{0.,0.,0.}})))
        throw std::runtime_error("The AI fiber did not deliver its limited control frame to Walk / Collide");
    const auto pose=scene.view_pose();
    if (scene.map_machine->event_view_pose()!=pose || pose.eye!=scene.walking().eye() ||
        pose.heading!=scene.walking().heading())
        throw std::runtime_error("The Game Events pose did not match the validated player pose");
    if (auto* views=scene.map_machine->views()) {
        const auto& plan=views->update(pose,scene.fov,1.5,.5,scene.lights.size());
        if (plan.eye!=pose.eye || plan.direction!=pose.heading)
            throw std::runtime_error("The view rack did not consume the Game Events pose");
    }
    if (std::getenv("NODUS_VERIFY_INVENTORY_CUSTODY")) verify_custody_pickups(scene,receipt);
    write_memory_save(scene,editions,0);
    const auto directory=memory_bay(editions,0);
    std::filesystem::path record;
    for (const auto& entry:std::filesystem::directory_iterator(directory))
        if (entry.is_directory() && std::filesystem::is_regular_file(entry.path()/"state.txt") && entry.path()>record)
            record=entry.path();
    reload=read_memory_save(record,editions);
    if (reload.inventory!=scene.map_machine->inventory_for_reload() || !std::filesystem::is_regular_file(reload.path))
        throw std::runtime_error("The memory card did not restore the captured state and edition");
    std::ofstream report(receipt);
    report << "The controller packet crossed the event FIFO, Look changed the walk pose, "
              "and memory bay 1 saved the game state.\n";
    report << "The view rack consumed the camera pose returned through the Game Events machine.\n";
    report << "Game Events selected the memory panel over competing popups and resolved the Geometry panel.\n";
    if (scene.map_machine->has_ai_receivers())
        report << "AI moved the Resident and Avatar Projector over the Game I/O board while the Player stayed fixed. "
                  "Swapping both physical plugs routed AI to the Player and human motion to the Resident.\n";
    else if (scene.map_machine->has_ai_walk())
        report << "The resident AI used its fiber to turn through Walk / Collide. The input rejected direct placement.\n";
}

void interact(Window& window, Scene& scene, PhongWorkerGraphics& worker,
              const std::filesystem::path& editions, WallPressReload& reload, bool resume) {
    worker.buffered = scene.map_machine && scene.map_machine->video_matrix();
    if (worker.buffered) worker.recorder = scene.map_machine->video_matrix()->recorder();
    if (const auto lit = scene.map_machine ? scene.map_machine->light_reading() : std::nullopt; lit && lit->sources) {
        worker.light_sources = *lit->sources;
        worker.light_source_lists = *lit->source_lists;
    }
    if (const auto* views = scene.map_machine ? scene.map_machine->views() : nullptr) worker.camera_stops = views->camera_stops();
    std::unique_ptr<Renderer> local;
    std::unique_ptr<RackPage> manual;
    std::unique_ptr<NotebookPage> notebook;
    std::unique_ptr<FabricatorTerminalPage> terminal;
    std::unique_ptr<PanelSketchPage> sketchbook;
    std::unique_ptr<CircuitPage> circuit;
    std::unique_ptr<StockPage> stock;
    std::unique_ptr<BulletinPage> bulletin;
    std::unique_ptr<EnergyPage> energy;
    std::unique_ptr<VanePage> vane_page;
    std::unique_ptr<GeometryGroupsPage> geometry_groups;
    std::unique_ptr<HouseClockPage> house_clock;
    std::unique_ptr<RoomPlanPage> room_plans;
    std::unique_ptr<HousePowerPage> house_power;
    std::unique_ptr<IrrigationPage> irrigation;
    std::unique_ptr<MemoryCardPage> memory_cards;
    show_memory_cards(scene,editions);
    std::optional<HotbarOverlay> hotbar;
    PlacementGimbal gimbal;
    std::optional<ConstructionGhost> construction_ghost;
    bool running = true, captured = false, dirty = true, jump = false, respawn = false, quit_after_press = false;
    bool video_dirty = true;
    bool rebuild_on_exit = false;
    bool resume_after_manual = true;
    bool render_status = false;
    std::array<double,120> present_intervals{};
    std::size_t present_count{}, changed_views{};
    Uint64 previous_present{};
    Vec previous_eye{}, previous_heading{};
    std::string_view previous_path;
    Uint64 fps_window_started{};
    std::size_t fps_frames{};
    std::string_view fps_renderer;
    std::string render_error;
    std::string last_title;
    constexpr auto walk_title = "Marble Studio | WASD · C bend · Ctrl crouch · E use";
    constexpr auto idle_title = "Marble Studio property | Click to walk · F3 render path · F8 SDL safety";
    const auto capture = [&](bool active) {
        if (SDL_SetWindowRelativeMouseMode(window.window, active)) captured = active;
        if (!active) { scene.placement_tool.locked=false; gimbal.active=-1; jump = false; respawn = false; scene.release_face_control(); scene.end_map_dial_drag(); scene.stop(); }
    };
    if (resume) capture(true);
    const auto quit=[&] {
        if (scene.wall_press.active || scene.wall_press.process) {
            quit_after_press=true;
            capture(false);
        } else running=false;
    };
    const SDL_WindowID id = SDL_GetWindowID(window.window);
    std::array<SDL_Gamepad*,2> pads{};
    const auto close_pad=[&] { for (auto*& pad:pads) if (pad) SDL_CloseGamepad(std::exchange(pad,nullptr)); };
    const auto connect_pad=[&] {
        int count=0;
        SDL_JoystickID* ids=SDL_GetGamepads(&count);
        for (int i=0;i<count;++i) {
            const auto empty=std::ranges::find(pads,nullptr);
            if (empty==pads.end()) break;
            if (std::ranges::none_of(pads,[&](auto* pad) { return pad && SDL_GetGamepadID(pad)==ids[i]; }))
                *empty=SDL_OpenGamepad(ids[i]);
        }
        SDL_free(ids);
    };
    connect_pad();
    const auto axis=[&](SDL_GamepadAxis index) {
        double value{};
        for (auto* pad:pads) if (pad) {
            const auto sample=SDL_GetGamepadAxis(pad,index)/32768.0;
            if (std::abs(sample)>std::abs(value)) value=sample;
        }
        return std::abs(value)<.12?0.:value;
    };
    bool pad_respawn = false;
    // Mouse motion for the SDL dump, collected from this thread's events between dumps.
    static_assert(SDL_SCANCODE_A==signals::key_a && SDL_SCANCODE_C==signals::key_c && SDL_SCANCODE_D==signals::key_d &&
                  SDL_SCANCODE_S==signals::key_s && SDL_SCANCODE_W==signals::key_w &&
                  SDL_SCANCODE_SPACE==signals::key_space && SDL_SCANCODE_LCTRL==signals::key_lctrl &&
                  SDL_SCANCODE_LSHIFT==signals::key_lshift && SDL_SCANCODE_RCTRL==signals::key_rctrl &&
                  SDL_SCANCODE_RSHIFT==signals::key_rshift);
    static_assert(SDL_GAMEPAD_AXIS_LEFTX+1==signals::pad_left_x && SDL_GAMEPAD_AXIS_LEFTY+1==signals::pad_left_y &&
                  SDL_GAMEPAD_AXIS_RIGHTX+1==signals::pad_right_x && SDL_GAMEPAD_AXIS_RIGHTY+1==signals::pad_right_y &&
                  SDL_GAMEPAD_BUTTON_SOUTH==signals::pad_button_south &&
                  SDL_GAMEPAD_BUTTON_LEFT_STICK==signals::pad_button_left_stick);
    double hand_dx{}, hand_dy{};
    const auto machines_move=[&] {
        return scene.map_machine && scene.map_machine->player_on_machines() && !scene.using_walk_recovery();
    };
    const auto face_popup = [&] {
        const auto* control = scene.aimed_face_control();
        if (!control || !scene.map_machine) return GamePopupOffers{};
        if (control->machine=="clock" && control->action=="open") return popup_offer(GamePopup::clock);
        const auto* rack=scene.map_machine->views();
        if (rack && !rack->geometry_groups().empty() && control->machine=="nodus.studio.geometry.filter" &&
            (control->action=="groups" || control->action=="group_scroll")) return popup_offer(GamePopup::geometry);
        return GamePopupOffers{};
    };
    const auto choose_popup = [&](GamePopupOffers offered) {
        return scene.map_machine ? scene.map_machine->request_game_popup(offered) : preferred_popup(offered);
    };
    const auto open_face_popup = [&](GamePopup popup) {
        if (popup==GamePopup::clock) {
            capture(false);
            house_clock=std::make_unique<HouseClockPage>(scene);
            return true;
        }
        if (popup==GamePopup::geometry) {
            capture(false);
            geometry_groups=std::make_unique<GeometryGroupsPage>(*scene.map_machine->views());
            return true;
        }
        return false;
    };
    const auto use_context = [&] {
        if (scene.aimed_planner()) {
            capture(false);
            room_plans=std::make_unique<RoomPlanPage>(scene);
            return;
        }
        if (scene.use_learning() || scene.swap_game_receivers() || scene.stock_ghost() || scene.use_construction(editions) || scene.use_pond_timing() ||
            scene.build_pond_aquarium(editions)) {
            dirty=true;
            return;
        }
        const auto garden=scene.aimed_garden_control();
        const auto* power=scene.house_power.aimed(scene.walking().position,scene.heading());
        const auto* cover=scene.aimed_case_booklet();
        const auto chassis=scene.aimed_stock_rack();
        auto offered=face_popup();
        if (scene.aimed_game_io()) offered|=popup_offer(GamePopup::memory);
        if (garden) offered|=popup_offer(GamePopup::irrigation);
        if (power) offered|=popup_offer(GamePopup::power);
        if (cover) offered|=popup_offer(GamePopup::booklet);
        if (scene.aimed_fabricator_output()) offered|=popup_offer(GamePopup::output);
        const bool office_computer = scene.aimed_office_computer();
        if (scene.aimed_office_tower()) offered|=popup_offer(GamePopup::office_profile);
        if (scene.aimed_office_bulletin()) offered|=popup_offer(GamePopup::bulletin);
        if (scene.map_machine && scene.aimed_energy_controller()) offered|=popup_offer(GamePopup::energy);
        if (scene.map_machine && scene.aimed_weather_vane()) offered|=popup_offer(GamePopup::vane);
        if (office_computer || scene.aimed_office_catalogue()) offered|=popup_offer(GamePopup::catalogue);
        if (chassis) offered|=popup_offer(GamePopup::rack_stock);
        if (scene.map_machine && scene.map_machine->has_circuit_editor() && scene.aimed_circuit_sketchbook())
            offered|=popup_offer(GamePopup::circuit);
        if (scene.map_machine && scene.aimed_panel_sketchbook()) offered|=popup_offer(GamePopup::sketchbook);
        const auto popup=choose_popup(offered);
        switch (popup) {
        case GamePopup::memory:
            capture(false);
            memory_cards=std::make_unique<MemoryCardPage>(scene,editions);
            return;
        case GamePopup::irrigation:
            capture(false);
            irrigation=std::make_unique<IrrigationPage>(scene,*garden);
            return;
        case GamePopup::power:
            capture(false);
            house_power=std::make_unique<HousePowerPage>(scene.house_power,*power,scene.equipped_edit_tool()=="multimeter");
            return;
        case GamePopup::booklet:
            capture(false);
            manual=std::make_unique<RackPage>(scene,*cover);
            return;
        case GamePopup::office_profile:
            capture(false);
            house_clock=std::make_unique<HouseClockPage>(scene,true);
            return;
        case GamePopup::bulletin:
            capture(false);
            bulletin=std::make_unique<BulletinPage>(scene.office_bulletin_env);
            return;
        case GamePopup::energy:
            capture(false);
            energy=std::make_unique<EnergyPage>(*scene.map_machine);
            return;
        case GamePopup::vane:
            capture(false);
            vane_page=std::make_unique<VanePage>(scene);
            return;
        case GamePopup::clock:
        case GamePopup::geometry:
            open_face_popup(popup);
            return;
        case GamePopup::output:
            if (scene.office_stock && scene.aimed_inventory_part()==scene.office_stock->mail)
                scene.refresh_office_mail();
            capture(false);
            manual=std::make_unique<RackPage>(scene);
            return;
        case GamePopup::catalogue:
        case GamePopup::rack_stock:
            capture(false);
            stock=popup==GamePopup::catalogue ? std::make_unique<StockPage>(scene,std::nullopt,office_computer) :
                                               std::make_unique<StockPage>(scene,chassis);
            return;
        case GamePopup::circuit: {
            auto page=std::make_unique<CircuitPage>(*scene.map_machine,*scene.circuit_sketchbook);
            if (!SDL_StartTextInput(window.window)) throw std::runtime_error(SDL_GetError());
            capture(false);
            circuit=std::move(page);
            return;
        }
        case GamePopup::sketchbook:
            try {
                sketchbook=std::make_unique<PanelSketchPage>(scene,*scene.panel_sketchbook);
                capture(false);
            } catch (const std::exception& error) {
                scene.inventory_feedback=error.what();
            }
            return;
        default: break;
        }
        if (scene.dig_excavation() || scene.use_weather_control() || scene.use_pond_control() ||
            scene.service_paper_printer() || scene.use_engine_shop() || scene.edit_garden_soil(-1) ||
            scene.place_inventory_part() || scene.use_inventory_part()) {
            dirty=true;
            return;
        }
        if (const auto* binder=scene.aimed_rack_binder(); binder && choose_popup(popup_offer(GamePopup::binder))==GamePopup::binder) {
            capture(false);
            manual=std::make_unique<RackPage>(scene,binder);
            return;
        }
        if (scene.map_machine && scene.map_machine->has_notebook() && scene.aimed_notebook() &&
            choose_popup(popup_offer(GamePopup::notebook))==GamePopup::notebook) {
            auto page=std::make_unique<NotebookPage>(*scene.map_machine);
            if (!SDL_StartTextInput(window.window)) throw std::runtime_error(SDL_GetError());
            capture(false);
            notebook=std::move(page);
            return;
        }
        const bool used=scene.face_controls.empty() ? scene.use_blueprint() || scene.use_map_console() :
                                                     scene.use_face_control();
        if (!used) scene.use();
    };
    double exposure = 0, pending = 0;
    Uint64 last = SDL_GetTicksNS();
    while (running) try {
        if (!scene.safety_mode() && scene.using_walk_recovery()) scene.retry_machine_walk();
        SDL_Event e;
        while (SDL_PollEvent(&e)) {
            const bool controller_event=(e.type>=SDL_EVENT_KEY_DOWN && e.type<=SDL_EVENT_TEXT_EDITING) ||
                (e.type>=SDL_EVENT_MOUSE_MOTION && e.type<=SDL_EVENT_MOUSE_WHEEL) ||
                (e.type>=SDL_EVENT_GAMEPAD_AXIS_MOTION && e.type<=SDL_EVENT_GAMEPAD_BUTTON_UP);
            if (controller_event && scene.map_machine && !scene.map_machine->route_game_event(&e,sizeof(e))) continue;
            if (e.type==SDL_EVENT_GAMEPAD_BUTTON_DOWN && std::ranges::any_of(pads,[&](auto* pad) {
                    return pad && SDL_GetGamepadID(pad)==e.gbutton.which;
                })) {
                const bool popup=room_plans || memory_cards || irrigation || house_power || house_clock || geometry_groups ||
                                 manual || stock || bulletin || energy || vane_page || circuit || sketchbook || notebook;
                const auto key=e.gbutton.button==SDL_GAMEPAD_BUTTON_WEST && captured && !popup ? SDL_SCANCODE_E :
                               e.gbutton.button==SDL_GAMEPAD_BUTTON_EAST && popup ? SDL_SCANCODE_ESCAPE :
                               e.gbutton.button==SDL_GAMEPAD_BUTTON_START && !popup ? SDL_SCANCODE_I :
                               SDL_SCANCODE_UNKNOWN;
                if (key!=SDL_SCANCODE_UNKNOWN) {
                    e={};
                    e.type=SDL_EVENT_KEY_DOWN;
                    e.key.windowID=id;
                    e.key.scancode=key;
                }
            }
            if (e.type == SDL_EVENT_QUIT || (e.type == SDL_EVENT_WINDOW_CLOSE_REQUESTED && e.window.windowID == id)) {
                if ((!notebook || notebook->save()) && (!sketchbook || sketchbook->save()) &&
                    (!circuit || circuit->save())) quit();
            }
            else if (e.type == SDL_EVENT_WINDOW_FOCUS_LOST && e.window.windowID == id) {
                if (sketchbook) sketchbook->release();
                if (circuit) circuit->release();
                capture(false);
            }
            else if (memory_cards) {
                if (e.type==SDL_EVENT_KEY_DOWN && e.key.windowID==id && !e.key.repeat) {
                    if (e.key.scancode==SDL_SCANCODE_ESCAPE) {
                        memory_cards.reset();
                        capture(true);
                    } else if (auto state=memory_cards->key(e.key.scancode)) {
                        reload=std::move(*state);
                        running=false;
                    }
                }
            }
            else if (circuit) {
                if (e.type == SDL_EVENT_TEXT_INPUT && e.text.windowID == id) circuit->text(e.text.text);
                else if (e.type == SDL_EVENT_KEY_DOWN && e.key.windowID == id) {
                    if (e.key.scancode == SDL_SCANCODE_ESCAPE) {
                        if (!e.key.repeat && circuit->save()) {
                            SDL_StopTextInput(window.window);
                            circuit.reset();
                            capture(true);
                        }
                    } else circuit->key(e.key);
                } else if (e.type == SDL_EVENT_MOUSE_BUTTON_DOWN && e.button.windowID == id &&
                           (e.button.button == SDL_BUTTON_LEFT || e.button.button == SDL_BUTTON_RIGHT)) {
                    int width{},height{};
                    SDL_GetWindowSize(window.window,&width,&height);
                    circuit->click(e.button.x,e.button.y,width,height,e.button.button == SDL_BUTTON_RIGHT);
                } else if (e.type == SDL_EVENT_MOUSE_MOTION && e.motion.windowID == id) {
                    int width{},height{};
                    SDL_GetWindowSize(window.window,&width,&height);
                    circuit->drag(e.motion.x,e.motion.y,width,height);
                } else if (e.type == SDL_EVENT_MOUSE_BUTTON_UP && e.button.windowID == id) circuit->release();
            }
            else if (terminal) {
                if (e.type == SDL_EVENT_TEXT_INPUT && e.text.windowID == id) terminal->text(e.text.text);
                else if (e.type == SDL_EVENT_KEY_DOWN && e.key.windowID == id) {
                    if (e.key.scancode == SDL_SCANCODE_ESCAPE && !e.key.repeat) {
                        SDL_StopTextInput(window.window);
                        terminal.reset();
                        capture(true);
                    } else terminal->key(e.key);
                } else if (e.type == SDL_EVENT_MOUSE_BUTTON_DOWN && e.button.windowID == id && e.button.button == SDL_BUTTON_LEFT) {
                    int width{},height{};
                    SDL_GetWindowSize(window.window,&width,&height);
                    if (terminal->click(e.button.x,e.button.y,width,height)) {
                        terminal.reset();
                        notebook = std::make_unique<NotebookPage>(*scene.map_machine);
                    }
                }
            }
            else if (notebook) {
                if (e.type == SDL_EVENT_TEXT_INPUT && e.text.windowID == id) notebook->insert(e.text.text);
                else if (e.type == SDL_EVENT_KEY_DOWN && e.key.windowID == id) {
                    if (e.key.scancode == SDL_SCANCODE_ESCAPE) {
                        if (!e.key.repeat && notebook->save()) {
                            SDL_StopTextInput(window.window);
                            notebook.reset();
                            capture(true);
                        }
                    } else notebook->key(e.key);
                } else if (e.type == SDL_EVENT_MOUSE_BUTTON_DOWN && e.button.windowID == id && e.button.button == SDL_BUTTON_LEFT) {
                    int width{},height{};
                    SDL_GetWindowSize(window.window,&width,&height);
                    notebook->click(e.button.x,e.button.y,width,height);
                }
            }
            else if (sketchbook) {
                if (e.type == SDL_EVENT_KEY_DOWN && e.key.windowID == id) {
                    if (e.key.scancode == SDL_SCANCODE_ESCAPE) {
                        if (!e.key.repeat && sketchbook->save()) {
                            sketchbook.reset();
                            capture(true);
                        }
                    } else sketchbook->key(e.key);
                } else if (e.type == SDL_EVENT_MOUSE_BUTTON_DOWN && e.button.windowID == id &&
                           e.button.button == SDL_BUTTON_LEFT) {
                    int width{}, height{};
                    SDL_GetWindowSize(window.window,&width,&height);
                    sketchbook->click(e.button.x,e.button.y,width,height);
                } else if (e.type == SDL_EVENT_MOUSE_MOTION && e.motion.windowID == id) {
                    int width{}, height{};
                    SDL_GetWindowSize(window.window,&width,&height);
                    sketchbook->drag(e.motion.x,e.motion.y,width,height);
                } else if (e.type == SDL_EVENT_MOUSE_BUTTON_UP && e.button.windowID == id &&
                           e.button.button == SDL_BUTTON_LEFT) sketchbook->release();
            }
            else if (irrigation) {
                if (e.type==SDL_EVENT_KEY_DOWN && e.key.windowID==id && !e.key.repeat) {
                    if (e.key.scancode==SDL_SCANCODE_ESCAPE || e.key.scancode==SDL_SCANCODE_E) {
                        irrigation.reset();
                        capture(true);
                    } else {
                        irrigation->key(e.key.scancode);
                        dirty=true;
                    }
                }
            }
            else if (house_power) {
                if (e.type==SDL_EVENT_KEY_DOWN && e.key.windowID==id && !e.key.repeat) {
                    if (e.key.scancode==SDL_SCANCODE_ESCAPE || e.key.scancode==SDL_SCANCODE_E) {
                        house_power.reset();
                        capture(true);
                    } else {
                        house_power->key(e.key.scancode);
                        dirty=scene.step_house_power(0.) || dirty;
                    }
                }
            }
            else if (room_plans) {
                if (e.type==SDL_EVENT_KEY_DOWN && e.key.windowID==id && !e.key.repeat) {
                    if (e.key.scancode==SDL_SCANCODE_ESCAPE) {
                        room_plans.reset();
                        capture(true);
                    } else room_plans->key(e.key.scancode);
                    dirty=true;
                }
            }
            else if (house_clock) {
                if (e.type == SDL_EVENT_KEY_DOWN && e.key.windowID == id) {
                    if (e.key.scancode == SDL_SCANCODE_ESCAPE) {
                        house_clock.reset();
                        capture(true);
                    } else if (house_clock->room_key(e.key.scancode)) {}
                    else if (e.key.scancode == SDL_SCANCODE_PAGEUP) house_clock->select(-1);
                    else if (e.key.scancode == SDL_SCANCODE_PAGEDOWN) house_clock->select(1);
                    else if (e.key.scancode == SDL_SCANCODE_UP) house_clock->table(-1);
                    else if (e.key.scancode == SDL_SCANCODE_DOWN) house_clock->table(1);
                    else if (e.key.scancode == SDL_SCANCODE_0) house_clock->execution_mode(-1);
                    else if (e.key.scancode >= SDL_SCANCODE_1 && e.key.scancode <= SDL_SCANCODE_4)
                        house_clock->execution_mode(e.key.scancode-SDL_SCANCODE_1);
                    else if (e.key.scancode == SDL_SCANCODE_MINUS || e.key.scancode == SDL_SCANCODE_KP_MINUS)
                        house_clock->cadence(-1);
                    else if (e.key.scancode == SDL_SCANCODE_EQUALS || e.key.scancode == SDL_SCANCODE_KP_PLUS)
                        house_clock->cadence(1);
                    else if (e.key.scancode == SDL_SCANCODE_R) house_clock->rows();
                    else if (!e.key.repeat && e.key.scancode == SDL_SCANCODE_V) house_clock->visual();
                    else if (!e.key.repeat && e.key.scancode == SDL_SCANCODE_Q) house_clock->quartz();
                    else if (!e.key.repeat && e.key.scancode == SDL_SCANCODE_S) house_clock->find_slime();
                    else if (!e.key.repeat && e.key.scancode == SDL_SCANCODE_SPACE) house_clock->slime_command("run",0);
                    else if (!e.key.repeat && e.key.scancode == SDL_SCANCODE_PERIOD) house_clock->slime_command("step",0);
                    else if (e.key.scancode == SDL_SCANCODE_LEFTBRACKET) house_clock->slime_command("dt_window",-1);
                    else if (e.key.scancode == SDL_SCANCODE_RIGHTBRACKET) house_clock->slime_command("dt_window",1);
                    else if (e.key.scancode == SDL_SCANCODE_J) house_clock->slime_command("dt_max_step",-1);
                    else if (e.key.scancode == SDL_SCANCODE_K) house_clock->slime_command("dt_max_step",1);
                    else if (!e.key.repeat && e.key.scancode == SDL_SCANCODE_E) house_clock->edges();
                    else if (!e.key.repeat && (e.key.scancode == SDL_SCANCODE_T || e.key.scancode == SDL_SCANCODE_RETURN))
                        house_clock->trace();
                } else if ((e.type == SDL_EVENT_MOUSE_WHEEL && e.wheel.windowID == id) ||
                           (e.type == SDL_EVENT_MOUSE_BUTTON_UP && e.button.windowID == id)) {
                    int width{},height{};
                    SDL_GetWindowSize(window.window,&width,&height);
                    house_clock->mouse(e,width,height);
                }
            }
            else if (geometry_groups) {
                if (e.type == SDL_EVENT_KEY_DOWN && e.key.windowID == id && !e.key.repeat) {
                    if (e.key.scancode == SDL_SCANCODE_ESCAPE || e.key.scancode == SDL_SCANCODE_E) {
                        geometry_groups.reset();
                        capture(true);
                    } else if (e.key.scancode == SDL_SCANCODE_UP) geometry_groups->scroll(-1);
                    else if (e.key.scancode == SDL_SCANCODE_DOWN) geometry_groups->scroll(1);
                } else if (e.type == SDL_EVENT_MOUSE_WHEEL && e.wheel.windowID == id) {
                    const int wheel = int(std::round(e.wheel.y));
                    geometry_groups->scroll(e.wheel.direction == SDL_MOUSEWHEEL_FLIPPED ? wheel : -wheel);
                } else if (e.type == SDL_EVENT_MOUSE_BUTTON_DOWN && e.button.windowID == id &&
                           e.button.button == SDL_BUTTON_LEFT) {
                    int width{},height{};
                    SDL_GetWindowSize(window.window,&width,&height);
                    geometry_groups->click(e.button.x,e.button.y,width,height);
                }
            }
            else if (manual) {
                if (e.type == SDL_EVENT_KEY_DOWN && e.key.windowID == id && !e.key.repeat) {
                    if (e.key.scancode == SDL_SCANCODE_ESCAPE || e.key.scancode == SDL_SCANCODE_E ||
                        e.key.scancode == SDL_SCANCODE_I) {
                        manual.reset();
                        capture(resume_after_manual);
                        resume_after_manual = true;
                        dirty = true;
                    } else manual->key(e.key.scancode);
                } else if (e.type == SDL_EVENT_MOUSE_BUTTON_DOWN && e.button.windowID == id &&
                           e.button.button == SDL_BUTTON_LEFT) {
                    int width{}, height{};
                    SDL_GetWindowSize(window.window,&width,&height);
                    manual->click(e.button.x,e.button.y,width,height);
                } else if (e.type == SDL_EVENT_MOUSE_WHEEL && e.wheel.windowID == id) {
                    const int wheel = int(std::round(e.wheel.y));
                    manual->scroll(e.wheel.direction == SDL_MOUSEWHEEL_FLIPPED ? wheel : -wheel);
                }
            }
            else if (energy) {
                if (e.type == SDL_EVENT_KEY_DOWN && e.key.windowID == id && !e.key.repeat &&
                    (e.key.scancode == SDL_SCANCODE_ESCAPE || e.key.scancode == SDL_SCANCODE_E)) {
                    energy.reset();
                    capture(true);
                }
            }
            else if (vane_page) {
                if (e.type == SDL_EVENT_KEY_DOWN && e.key.windowID == id) {
                    if (!e.key.repeat && (e.key.scancode == SDL_SCANCODE_ESCAPE || e.key.scancode == SDL_SCANCODE_E)) {
                        vane_page.reset();
                        capture(true);
                    } else vane_page->key(e.key.scancode,(e.key.mod & SDL_KMOD_SHIFT)!=0);
                }
            }
            else if (bulletin) {
                if (e.type == SDL_EVENT_KEY_DOWN && e.key.windowID == id) {
                    if (!e.key.repeat && (e.key.scancode == SDL_SCANCODE_ESCAPE || e.key.scancode == SDL_SCANCODE_E)) {
                        bulletin.reset();
                        capture(true);
                    } else bulletin->key(e.key.scancode);
                } else if (e.type == SDL_EVENT_MOUSE_BUTTON_DOWN && e.button.windowID == id &&
                           e.button.button == SDL_BUTTON_LEFT) {
                    int width{},height{};
                    SDL_GetWindowSize(window.window,&width,&height);
                    bulletin->click(e.button.x,e.button.y,width,height);
                } else if (e.type == SDL_EVENT_MOUSE_WHEEL && e.wheel.windowID == id) {
                    const int wheel = int(std::round(e.wheel.y));
                    bulletin->scroll(e.wheel.direction == SDL_MOUSEWHEEL_FLIPPED ? 3*wheel : -3*wheel);
                }
            }
            else if (stock) {
                if (e.type == SDL_EVENT_KEY_DOWN && e.key.windowID == id && !e.key.repeat) {
                    if (e.key.scancode == SDL_SCANCODE_ESCAPE || e.key.scancode == SDL_SCANCODE_E) {
                        stock.reset();
                        capture(true);
                    } else stock->key(e.key.scancode);
                } else if (e.type == SDL_EVENT_MOUSE_BUTTON_DOWN && e.button.windowID == id &&
                           e.button.button == SDL_BUTTON_LEFT) {
                    int width{},height{};
                    SDL_GetWindowSize(window.window,&width,&height);
                    stock->click(e.button.x,e.button.y,width,height);
                    if (stock->restart_requested()) {
                        rebuild_on_exit = true;
                        running = false;
                    }
                }
            }
            else if (e.type == SDL_EVENT_MOUSE_BUTTON_DOWN && e.button.windowID == id && captured &&
                     scene.equipped_edit_tool()=="placement" &&
                     (e.button.button==SDL_BUTTON_LEFT || e.button.button==SDL_BUTTON_RIGHT)) {
                auto& preview=scene.placement_tool;
                if (e.button.button==SDL_BUTTON_RIGHT) {
                    if (preview.hit && SDL_SetWindowRelativeMouseMode(window.window,preview.locked)) {
                        preview.locked=!preview.locked;
                        gimbal.active=-1;
                    }
                } else if (preview.locked) {
                    int width{},height{};
                    SDL_GetWindowSize(window.window,&width,&height);
                    if (!gimbal.grab(scene,width,height,e.button.x,e.button.y))
                        scene.inventory_feedback="Drag a colored ring, or press Enter to place";
                } else if (!scene.target_placement_item()) {
                    scene.confirm_placement();
                }
                dirty=true;
            }
            else if (e.type == SDL_EVENT_MOUSE_BUTTON_DOWN && e.button.windowID == id && captured &&
                     scene.equipped_edit_tool()=="room" && e.button.button==SDL_BUTTON_LEFT) {
                // The simulation consumes the held button on each wall-press step.
            }
            else if (e.type == SDL_EVENT_MOUSE_BUTTON_DOWN && e.button.windowID == id && e.button.button == SDL_BUTTON_LEFT) {
                if (captured) {
                    if (scene.aimed_planner()) { use_context(); continue; }
                    if (const int target = scene.aimed_fabricator_terminal()) {
                        terminal = std::make_unique<FabricatorTerminalPage>(scene,target==1);
                        if (!SDL_StartTextInput(window.window)) throw std::runtime_error(SDL_GetError());
                        capture(false);
                        continue;
                    }
                    if (open_face_popup(choose_popup(face_popup()))) continue;
                    if (const auto* sheet=scene.aimed_case_booklet(); sheet && !sheet->open_schedule.empty()) {
                        capture(false);
                        manual=std::make_unique<RackPage>(scene,*sheet);
                        continue;
                    }
                    if (scene.use_learning() || scene.use_inventory_part(true)) {
                        dirty = true;
                        continue;
                    }
                    const bool used = scene.face_controls.empty() ?
                        scene.use_blueprint() || scene.begin_map_dial_drag() || scene.use_map_console() :
                        scene.use_face_control(0,true);
                    if (!used)
                        scene.touch_map_console();
                } else capture(true);
            } else if (e.type == SDL_EVENT_MOUSE_BUTTON_UP && e.button.windowID == id && e.button.button == SDL_BUTTON_LEFT) {
                gimbal.active=-1;
                scene.end_map_dial_drag();
                scene.release_face_control(true);
            } else if (e.type == SDL_EVENT_MOUSE_WHEEL && e.wheel.windowID == id && captured) {
                const auto wheel = int(std::round(e.wheel.y));
                if (wheel) {
                    const auto steps = e.wheel.direction == SDL_MOUSEWHEEL_FLIPPED ? wheel : -wheel;
                    if (scene.equipped_edit_tool()=="placement") {
                        scene.cycle_placement_item(steps);
                        SDL_SetWindowRelativeMouseMode(window.window,true);
                        scene.placement_tool.locked=false;
                        gimbal.active=-1;
                        dirty=true;
                    } else if (scene.face_controls.empty() || !scene.use_face_control(steps)) {
                        if (!scene.use_map_console(steps)) {
                            auto* camera = scene.map_machine ? scene.map_machine->views() : nullptr;
                            if (camera && camera->camera_optics()) camera->adjust_camera("lens",steps);
                        }
                    }
                }
            }
            else if (e.type == SDL_EVENT_MOUSE_MOTION && e.motion.windowID == id && captured) {
                if (scene.placement_tool.locked) {
                    gimbal.drag(scene,e.motion.xrel,e.motion.yrel);
                    dirty=true;
                } else if (!scene.drag_face_control(e.motion.yrel,e.motion.xrel) && !scene.drag_map_dial(e.motion.yrel)) {
                    if (machines_move()) {
                        hand_dx+=e.motion.xrel;
                        hand_dy+=e.motion.yrel;
                    } else scene.look(e.motion.xrel,e.motion.yrel);
                }
            }
            else if (e.type==SDL_EVENT_GAMEPAD_ADDED) connect_pad();
            else if (e.type==SDL_EVENT_GAMEPAD_REMOVED) {
                for (auto*& pad:pads) if (pad && e.gdevice.which==SDL_GetGamepadID(pad))
                    SDL_CloseGamepad(std::exchange(pad,nullptr));
                connect_pad();
            } else if (e.type == SDL_EVENT_KEY_DOWN && e.key.windowID == id && !e.key.repeat) {
                if (e.key.scancode == SDL_SCANCODE_ESCAPE) {
                    if (captured) capture(false);
                    else quit();
                } else if (e.key.scancode == SDL_SCANCODE_EQUALS) exposure = std::min(6.0, exposure+.25);
                else if (e.key.scancode == SDL_SCANCODE_MINUS) exposure = std::max(-6.0, exposure-.25);
                else if (e.key.scancode == SDL_SCANCODE_F3) {
                    render_status = !render_status;
                    previous_present = 0;
                    present_count = changed_views = 0;
                }
                else if (e.key.scancode == SDL_SCANCODE_F9 || e.key.scancode == SDL_SCANCODE_F10) {
                    if (auto* matrix = scene.map_machine ? scene.map_machine->video_matrix() : nullptr)
                        matrix->select(e.key.scancode == SDL_SCANCODE_F9 ? 0 : 1,1);
                }
                else if (e.key.scancode == SDL_SCANCODE_F8) {
                    try {
                        scene.set_safety_mode(!scene.safety_mode());
                        if (!scene.safety_mode()) scene.retry_machine_walk();
                        capture(false);
                        exposure = pending = 0.;
                        dirty = true;
                    } catch (const std::exception& error) {
                        if (!scene.safety_mode()) throw;
                        std::fprintf(stderr,"SDL safety resume: %s\n",error.what());
                    }
                }
                else if (captured && e.key.scancode==SDL_SCANCODE_RETURN && scene.equipped_edit_tool()=="placement") {
                    if (scene.confirm_placement()) {
                        gimbal.active=-1;
                        SDL_SetWindowRelativeMouseMode(window.window,true);
                    }
                    dirty=true;
                }
                else if (captured && e.key.scancode == SDL_SCANCODE_V) {
                    if (auto* camera = scene.map_machine ? scene.map_machine->views() : nullptr)
                        camera->adjust_camera("finder",0);
                } else if (captured && (e.key.scancode == SDL_SCANCODE_LEFTBRACKET ||
                                        e.key.scancode == SDL_SCANCODE_RIGHTBRACKET ||
                                        e.key.scancode == SDL_SCANCODE_COMMA || e.key.scancode == SDL_SCANCODE_PERIOD)) {
                    if (auto* camera = scene.map_machine ? scene.map_machine->views() : nullptr;
                        camera && camera->camera_optics()) {
                        const auto key = e.key.scancode;
                        const bool focus = key == SDL_SCANCODE_LEFTBRACKET || key == SDL_SCANCODE_RIGHTBRACKET;
                        camera->adjust_camera(focus ? "focus" : "iris",
                            key == SDL_SCANCODE_LEFTBRACKET || key == SDL_SCANCODE_COMMA ? -1 : 1);
                    }
                }
                else if (e.key.scancode == SDL_SCANCODE_F12) {
                    if (scene.map_machine) scene.map_machine->hdr_control("capture",0);
                } else if (captured && scene.map_machine && e.key.scancode >= SDL_SCANCODE_1 &&
                           e.key.scancode <= SDL_SCANCODE_0) {
                    const int number = e.key.scancode - SDL_SCANCODE_1 + 1;
                    if (scene.map_machine->select_inventory_slot(number)) {
                        scene.inventory_feedback.clear();
                        const auto item = scene.map_machine->inventory_slots()[number-1];
                        if (item && scene.inventory_parts.at(item-1).chassis)
                            scene.inventory_feedback = "Aim at the bench or the original rack slot and press E";
                        if (item && scene.inventory_parts.at(item-1).cover)
                            scene.inventory_feedback = "Aim at the top of the case and press E";
                    }
                } else if (e.key.scancode == SDL_SCANCODE_I && scene.map_machine &&
                           !scene.map_machine->inventory_slots().empty() &&
                           choose_popup(popup_offer(GamePopup::inventory))==GamePopup::inventory) {
                    resume_after_manual = captured;
                    capture(false);
                    manual = std::make_unique<RackPage>(scene,nullptr,true);
                } else if (captured && e.key.scancode==SDL_SCANCODE_O && scene.equipped_edit_tool()=="room") {
                    auto& settings=scene.opening_settings;
                    const auto choice=(e.key.mod&SDL_KMOD_CTRL)?2:(e.key.mod&SDL_KMOD_SHIFT)?1:0;
                    settings[choice]=(settings[choice]+1)%3;
                    scene.inventory_feedback=scene.opening_hint();
                    dirty=true;
                } else if (captured && (e.key.scancode==SDL_SCANCODE_P || e.key.scancode==SDL_SCANCODE_DELETE)
                           && scene.equipped_edit_tool()=="room") {
                    dirty=scene.edit_wall_opening(e.key.scancode==SDL_SCANCODE_DELETE,editions) || dirty;
                } else if (captured && e.key.scancode==SDL_SCANCODE_DELETE && scene.construction_site) {
                    dirty=scene.cancel_construction() || dirty;
                } else if (captured && e.key.scancode==SDL_SCANCODE_BACKSPACE &&
                           scene.equipped_edit_tool()=="room") {
                    dirty=scene.open_excavation() || dirty;
                } else if (captured && e.key.scancode == SDL_SCANCODE_F) {
                    dirty=scene.edit_garden_soil((e.key.mod&SDL_KMOD_SHIFT)?0:1) || dirty;
                } else if (captured && e.key.scancode == SDL_SCANCODE_E) {
                    use_context();
                }
                else if (captured && e.key.scancode == SDL_SCANCODE_R) respawn = true;
                else if (captured && e.key.scancode == SDL_SCANCODE_SPACE) jump = true;
            }
        }
        if (!running) break;
        if (worker.buffered && worker.connected(scene) &&
            scene.map_machine->phong_renderer() == PhongRenderer::library) {
            worker.poll_video(*scene.map_machine->video_matrix());
        }
        const Uint64 now = SDL_GetTicksNS();
        // One house tick per presented frame, carrying the frame's own elapsed time.
        // The shell never runs catch-up sub-steps: how often a table runs is nodus's scheduling, not ours.
        const double dt = std::clamp(double(now-last)*1e-9, 1e-4, .10);
        pending = dt;
        last = now;
        const bool* keys = SDL_GetKeyboardState(nullptr);
        const bool reset_button=captured && std::ranges::any_of(pads,[](auto* pad) {
            return pad && SDL_GetGamepadButton(pad,SDL_GAMEPAD_BUTTON_NORTH);
        });
        if (reset_button && !pad_respawn) respawn = true;
        pad_respawn = reset_button;
        const auto edit_tool=captured && !scene.safety_mode()?scene.equipped_edit_tool():std::string_view{};
        if (edit_tool!="placement" && scene.placement_tool.locked) {
            scene.placement_tool.locked=false;
            gimbal.active=-1;
            if (captured) SDL_SetWindowRelativeMouseMode(window.window,true);
        }
        if (edit_tool=="placement") {
            if (!scene.placement_tool.item) scene.cycle_placement_item(0);
            scene.aim_placement();
            dirty=dirty || scene.placement_tool.hit;
        }
        const auto buttons=SDL_GetMouseState(nullptr,nullptr);
        if (pending > 0.) {
            // The Game I/O reads the keyboard and the Joystick Reader the pads in this frame's house tick.
            if (machines_move()) {
                // The system-call bridge: one SDL dump a frame onto the house's boundary port, the devices as SDL
                // reports them. The house's SDL Input node takes it apart; no machine reads SDL.
                signals::SdlDump dump{};
                int key_count=0;
                const bool* held=SDL_GetKeyboardState(&key_count);
                for (int code=0;held && code<std::min(key_count,512);++code)
                    if (held[code]) dump.keys[std::size_t(code>>6)]|=uint64_t(1)<<(code&63);
                dump.mouse={hand_dx,hand_dy,captured?1.:0.};
                for (std::size_t i=0;i<pads.size();++i) if (auto* pad=pads[i]) {
                    auto& state=dump.pads[i];
                    state[0]=1.;
                    for (int axis_index=0;axis_index<6;++axis_index)
                        state[std::size_t(1+axis_index)]=SDL_GetGamepadAxis(pad,SDL_GamepadAxis(axis_index))/32768.;
                    int64_t buttons{};
                    for (int button=0;button<SDL_GAMEPAD_BUTTON_COUNT && button<53;++button)
                        if (SDL_GetGamepadButton(pad,SDL_GamepadButton(button))) buttons|=int64_t(1)<<button;
                    state[7]=double(buttons);
                }
                if (scene.map_machine->sdl_dump(dump)) hand_dx=hand_dy=0.;
            }
            dirty = scene.move_doors(dt) || dirty;
            dirty = scene.step_weather(dt) || dirty;
            dirty = scene.step_house_power(dt) || dirty;
            scene.take_irrigation();
            dirty=scene.step_pond(dt) || dirty;
            if (scene.card_pending()) {   // an action that asked the Room edit card reads its answer
                const bool placing=bool(scene.placement_tool.item);
                dirty=scene.retry_card_action() || dirty;
                if (placing && !scene.placement_tool.item) {
                    gimbal.active=-1;
                    SDL_SetWindowRelativeMouseMode(window.window,true);
                    dirty=true;
                }
            }
            dirty=scene.step_excavation(dt) || dirty;
            const int press=edit_tool=="room"?int(bool(buttons&SDL_BUTTON_LMASK))-int(bool(buttons&SDL_BUTTON_RMASK)):0;
            dirty=scene.step_wall_press(dt,press) || dirty;
            if (!scene.wall_press.ready.empty()) {
                const auto edition=wall_edition(editions,scene.wall_press.ready);
                reload=wall_press_reload(scene,edition,quit_after_press);
                running=false;
                break;
            }
            if (quit_after_press && !scene.wall_press.active) {
                running=false;
                break;
            }
            if (captured) {
                if (respawn) scene.reset();
                if (!machines_move()) {
                    scene.look(axis(SDL_GAMEPAD_AXIS_RIGHTX)*dt*2.4/scene.walking().sensitivity,
                               axis(SDL_GAMEPAD_AXIS_RIGHTY)*dt*2.4/scene.walking().sensitivity);
                    const double forward = std::clamp(keys[SDL_SCANCODE_W]-keys[SDL_SCANCODE_S]-axis(SDL_GAMEPAD_AXIS_LEFTY), -1.0, 1.0);
                    const double strafe = std::clamp(keys[SDL_SCANCODE_D]-keys[SDL_SCANCODE_A]+axis(SDL_GAMEPAD_AXIS_LEFTX), -1.0, 1.0);
                    const auto stance = keys[SDL_SCANCODE_LCTRL] || keys[SDL_SCANCODE_RCTRL] ? WalkStance::crouch :
                                        keys[SDL_SCANCODE_C] ? WalkStance::bend : WalkStance::standing;
                    scene.walk(dt, forward, strafe, keys[SDL_SCANCODE_LSHIFT] || keys[SDL_SCANCODE_RSHIFT], jump, stance);
                }
                jump = respawn = false;
            } else if (scene.map_machine && !scene.machine_walking()) scene.map_machine->idle(dt);
            pending = 0.;
        }
        if (!running) break;
        int width{}, height{};
        SDL_GetWindowSizeInPixels(window.window, &width, &height);
        if (width < 1 || height < 1 || (SDL_GetWindowFlags(window.window) & SDL_WINDOW_MINIMIZED)) {
            previous_present = 0;
            present_count = changed_views = 0;
            fps_window_started = 0;
            fps_frames = 0;
            SDL_Delay(30);
            continue;
        }
        const auto frame = present_walk_frame(window,scene,worker,local,render_error,width,height,dirty,exposure);
        const auto& renderer = frame.renderer;
        const std::string_view render_path = frame.library ? "Tensor State Library" : "SDL";
        const auto* aimed = captured ? scene.aimed_face_control() : nullptr;
        const auto inventory_target = captured ? scene.aimed_inventory_part() : std::nullopt;
        std::string title = captured && scene.aimed_rack_binder() ? "Marble Studio | Rack manual · E open" :
            aimed ? ("Marble Studio | "+aimed->label+
            (aimed->machine.empty() ? " · mapped" : aimed->drag ? " · drag or wheel" : " · click")) :
            captured ? walk_title : idle_title;
        if (aimed && aimed->machine=="nodus.studio.video.matrix" && scene.map_machine) {
            if (const auto* matrix = scene.map_machine->video_matrix()) {
                const auto sink = aimed->action=="tv_source" ? VideoMatrix::tv_sink :
                                  aimed->action=="projector_source" ? VideoMatrix::projector_sink : VideoMatrix::shell_sink;
                if (sink<matrix->sink_count())
                    title="Marble Studio | "+aimed->label+" · "+std::string(matrix->source_label(sink))+" · drag or wheel";
            }
        }
        if (aimed && aimed->machine=="nodus.studio.vcr" && scene.map_machine)
            if (const auto* matrix=scene.map_machine->video_matrix(); matrix && matrix->recorder())
                title="Marble Studio | Lab VCR · "+aimed->label+" · "+matrix->recorder()->status();
        if (aimed && (aimed->machine=="nodus.studio.slime.panel" || aimed->machine=="nodus.studio.dt.panel") &&
            scene.map_machine) {
            const auto value=scene.map_machine->slime_readout(aimed->action);
            if (!value.empty())
                title="Marble Studio | Slime Core · "+aimed->label+" · "+value+
                    (aimed->drag ? " · drag or wheel" : " · click");
        }
        if (aimed && aimed->is_phong()) {
            if (const auto* map = scene.inventory_machine()) {
                const auto panel = map->phong_selected_lane();
                constexpr const char* lanes[]{"Player","Studio","Map","Slime"};
                std::ostringstream value;
                value << std::fixed << std::setprecision(2);
                if (aimed->action == "ev") value << panel.exposure_trim << " EV";
                else if (aimed->action == "softness") value << panel.shadow_radius;
                else if (aimed->action == "coverage") value << (panel.full_shadows ? "Full" : "Fast");
                else if (aimed->action == "aa") {
                    if (panel.samples) value << panel.samples << 'x';
                    else value << "Off";
                } else if (aimed->action == "lane") value << lanes[map->phong_lane()];
                else if (aimed->action == "renderer") {
                    constexpr const char* names[]{"SDL","Tensor State Library"};
                    value << names[static_cast<int>(map->phong_renderer_requested())];
                }
                title = "Marble Studio | "+aimed->label+" · "+value.str()+
                        (aimed->action == "lane" || aimed->action == "renderer" ? std::string{}
                         : std::string(" (")+lanes[map->phong_lane()]+" feed)")+" · click, drag or wheel";
                if (scene.safety_mode()) title += " · applies on resume";
            }
        }
        if (inventory_target && !(aimed && aimed->is_phong())) {
            const auto& item = scene.inventory_parts.at(*inventory_target);
            if (item.output_bin && scene.aimed_fabricator_output()) title = "Marble Studio | " + item.label + " · E open";
            else if (item.panel_cover) title = "Marble Studio | " + item.label +
                (scene.map_machine->installed_panel_boards()[*inventory_target] ? " · E remove" : " seat · E install");
            else if (item.knob_mount) title = "Marble Studio | " + item.label +
                (scene.map_machine->installed_panel_boards()[*inventory_target] ? " · E remove" : " shaft · E fit knob");
            else if (item.override_socket) title = "Marble Studio | " + item.label +
                (scene.map_machine->installed_panel_boards()[*inventory_target] ? " · E remove card" : " · E seat selected card");
            else if (item.override_card || !item.construction_material.empty())
                title = "Marble Studio | " + item.label + " · E pick up";
            else if (item.chassis && aimed) title += " · E lift " + item.label;
            else title = "Marble Studio | " + item.label +
                (scene.map_machine->inventory_carried_here(*inventory_target) ? " · E install" :
                 item.lead ? " · E disconnect" : item.tool || item.chassis || item.cover || item.workpiece ? " · E pick up" :
                 " · E or click to unscrew");
        }
        if (captured && scene.map_machine && scene.map_machine->has_circuit_editor() && scene.aimed_circuit_sketchbook())
            title = "Marble Studio | E open PCB layout";
        else if (captured && scene.map_machine && scene.aimed_panel_sketchbook())
            title = "Marble Studio | E open panel sketchbook";
        else if (!inventory_target && captured && scene.map_machine && scene.map_machine->has_notebook() && scene.aimed_notebook())
            title = "Marble Studio | E open workbench notebook";
        if (captured) if (const auto action=scene.aimed_learning(); !action.empty()) {
            const auto& rack=scene.map_machine->learning_state();
            std::ostringstream status;
            status<<"Marble Studio | "<<(action=="load"?"DATASET · E load drive":"LEARN · E switch")
                  <<" · "<<(rack.enabled?"ON":"OFF")<<" · "<<rack.updates<<" updates · W[0] "
                  <<std::setprecision(7)<<rack.weights[0];
            if (!rack.loaded) status<<" · "<<(rack.status.empty()?"No dataset":rack.status);
            title=status.str();
            if (action.starts_with("hal.")) title="Marble Studio | E "+std::string(action.substr(4))+" | "+scene.map_machine->hal_status();
            if (action.starts_with("shop.")) title=scene.shop_status()+" | E "+std::string(action.substr(5))+" | "+scene.inventory_feedback;
            if (action.starts_with("feed.")) for (const auto& feed:scene.house_power.feeders())
                if (feed.id==action.substr(5)) title=feed.label+" | "+
                    scene.house_power.supply_label(feed.id)+" | Click to change feeder";
        }
        if (captured && scene.aimed_office_computer()) title = "Marble Studio | E use office computer";
        if (captured && scene.aimed_office_tower()) title = "Marble Studio | E inspect processor and memory";
        else if (captured && scene.aimed_office_catalogue()) title = "Marble Studio | E open parts catalogue";
        if (captured && scene.aimed_office_bulletin()) title = "Marble Studio | E read the bulletin board";
        if (captured && scene.aimed_energy_controller()) title = "Marble Studio | E read the energy controller";
        if (captured && scene.aimed_weather_vane()) title = "Marble Studio | E set the weather vane";
        if (captured && scene.aimed_stock_rack()) title = "Marble Studio | E load rack stock";
        if (captured && scene.aimed_game_io()) title="Marble Studio | Game I/O · E open memory cards";
        if (captured && scene.aimed_game_receiver()) title="Marble Studio | Game I/O · E swap Resident and Player receivers";
        if (captured && scene.aimed_weather_ladder()) title="Marble Studio | Roof weather ladder · E climb";
        if (captured && scene.aimed_case_booklet()) title = "Marble Studio | Table booklet · E open";
        if (captured && scene.aimed_pond_clock()) {
            const auto& source=scene.pond->clock_source;
            title="Marble Studio | Pond clock · "+(source.empty()?std::string("Local"):source)+" · E change source";
        }
        if (captured) if (const auto target=scene.aimed_garden_control())
            title="Marble Studio | "+std::string(IrrigationPage::label(*target))+" · E open";
        if (captured && !scene.shop_recipes.empty()) if (const auto* station=scene.aimed_engine_shop())
            title="Marble Studio | "+scene.shop_recipes[scene.active_shop_recipe].label+" · E "+station->label;
        if (captured) if (const auto* control=scene.house_power.aimed(scene.walking().position,scene.heading()))
            title="Marble Studio | "+control->label+" · E open";
        std::string_view wall_hint;
        std::string opening_controls;
        if (scene.wall_press.active || scene.construction_building) {
            title="Marble Studio | "+(scene.wall_press.active?scene.wall_press.active->label:"Wall construction")+
                " · "+scene.wall_press.feedback;
            wall_hint=scene.wall_press.feedback;
        } else if (edit_tool=="room") {
            wall_hint="Aim at a wall · Hold left to push or right to pull";
            if (const auto* target=scene.aimed_wall_press()) {
                title="Marble Studio | "+target->label;
                opening_controls=scene.opening_hint();
                wall_hint=opening_controls;
                const auto site=std::ranges::find(scene.excavations,target->key,&Scene::Excavation::wall);
                if (site!=scene.excavations.end() && !site->open && !target->has_opening)
                    wall_hint="Backspace remove wall · Hold left to push or right to pull";
            }
        } else if (edit_tool=="placement") {
            const auto& preview=scene.placement_tool;
            if (preview.item) title="Marble Studio | Place "+scene.inventory_parts[*preview.item].label;
            wall_hint=preview.locked?"Drag a colored ring · Enter place · Right click unlock":
                preview.item?"Left click place · Right click rotate · Wheel changes item":"Left click a portable object to pick it up";
            if (scene.map_machine && !scene.map_machine->room_edit_card_ready())
                wall_hint="Program and install the Room edit card in the game-system rack";
            if (preview.hit && !preview.valid) title+=" · Blocked";
        }
        if (captured) {
            const int target = scene.aimed_fabricator_terminal();
            if (target) title = target == 1 ? "Fabricator terminal | Click keyboard to type" : "Fabricator terminal | Click monitor to open";
        }
        if (aimed && scene.map_machine && aimed->action == "go" && scene.map_machine->programmer_owner(aimed->owner))
            title += " · " + scene.map_machine->notebook_status();
        if (aimed && scene.map_machine && aimed->machine == "crt_tone_source.oscillator") {
            if (const auto hz = scene.map_machine->tone_frequency(aimed->owner)) {
                std::ostringstream display;
                display << " · " << std::fixed << std::setprecision(2) << *hz << " Hz";
                title += display.str();
            }
        }
        if (aimed && scene.map_machine && (aimed->machine == "fab_chips:sheet_cycle" ||
                                           aimed->machine == "fab_chips:sheet_cutter_cycle" ||
                                           aimed->machine == "fab_chips:printer_cycle")) {
            if (const auto job = scene.map_machine->sheet_status(aimed->owner)) {
                title += " · " + std::string(job->job);
                if (job->held) title += " · Held";
                else if (job->stage == "spindle") title += " · Drilling";
                else if (job->stage == "laser") title += " · Laser cutting";
                else if (job->stage == "fold") title += " · Folding";
                else if (job->stage == "extrude") title += " · Printing";
                else if (aimed->machine == "fab_chips:printer_cycle") title += " · " + std::string(job->job);
                else if (job->completed) title += job->source.empty() ? " · Blank cut" : " · Folding complete";
            }
            if (const auto filament = scene.map_machine->printer_filament(aimed->owner))
                title += " · Filament " + std::to_string(*filament) + " mm3";
        }
        if (captured && scene.map_machine && scene.map_machine->views()) {
            if (const auto optics = scene.map_machine->views()->camera_optics()) {
                std::ostringstream lens;
                lens << " | " << optics->focal_mm << " mm f/" << optics->f_number
                     << " · Focus " << optics->focus_m << " m";
                title += lens.str();
            }
        }
        if (render_status) {
            title += renderer.high_detail ? " | High" : " | Standard";
            title += " · "+std::to_string(renderer.submitted_triangles)+" triangles";
            title += renderer.frame_filtered ? " · Geometry Filter" :
                     renderer.frame_has_camera ? " · Blueprint backup" : " · SDL geometry";
            if (renderer.frame_filtered) title += " · "+std::to_string(renderer.scene_occluded)+" occluded";
            title += " · ";
            title += render_path;
            title += renderer.panel_settings.full_shadows ? " · Full shadows" : " · Fast shadows";
        }
        if (scene.safety_mode()) title += scene.can_resume_machines() ?
            " · SDL SAFETY · F8 resume machines" : " · SDL SAFETY";
        else if (!render_error.empty() || scene.using_walk_recovery())
            title += !render_error.empty() && scene.using_walk_recovery() ? " · SDL render and walk recovery" :
                     !render_error.empty() ? " · SDL render recovery" : " · SDL walk recovery";
        else if (frame.recovery) title += scene.map_machine->phong_worker_connected() && worker.buffered
            ? " · awaiting video" : " · SDL render recovery · reseat render fiber";
        if (const auto* matrix = scene.map_machine ? scene.map_machine->video_matrix() : nullptr;
            matrix && render_status) {
            title += " · Video Mixer Screen ";
            title += matrix->source_label(0);
            title += " · Projector ";
            title += matrix->source_label(1);
        }
        if (captured && scene.aimed_planner()) title+="   [E] Room plans";
        if (title != last_title) {
            SDL_SetWindowTitle(window.window,title.c_str());
            last_title = std::move(title);
        }
        if (captured) {
            if (std::ranges::any_of(scene.proposals,&Scene::RoomProposal::published)) {
                if (!construction_ghost) construction_ghost.emplace();
                construction_ghost->present_plans(scene,width,height);
            }
            if (const auto* paper = ConstructionGhost::selected(scene)) {
                if (!construction_ghost) construction_ghost.emplace();
                construction_ghost->present(scene,*paper,width,height);
            }
            glEnable(GL_SCISSOR_TEST);
            glScissor(width/2-2,height/2-2,5,5);
            glClearColor(.04f,.06f,.07f,1.f);
            glClear(GL_COLOR_BUFFER_BIT);
            glScissor(width/2-1,height/2-1,3,3);
            glClearColor(aimed ? .44f : .92f,aimed ? .86f : .92f,.91f,1.f);
            glClear(GL_COLOR_BUFFER_BIT);
            glDisable(GL_SCISSOR_TEST);
        }
        // A change waits for the next video order the worker accepts: an order is refused while one is in flight.
        video_dirty = std::exchange(dirty,false) || video_dirty;
        if (notebook) notebook->present(width,height);
        if (terminal) terminal->present(width,height);
        else if (circuit) circuit->present(width,height);
        else if (sketchbook) sketchbook->present(width,height);
        else if (memory_cards) memory_cards->present(width,height);
        else if (irrigation) irrigation->present(width,height);
        else if (house_power) house_power->present(width,height);
        else if (room_plans) room_plans->present(width,height);
        else if (house_clock) house_clock->present(width,height);
        else if (geometry_groups) geometry_groups->present(width,height);
        else if (manual) manual->present(width,height,&worker);
        else if (stock) stock->present(width,height);
        else if (bulletin) bulletin->present(width,height);
        else if (energy) energy->present(width,height);
        else if (vane_page) vane_page->present(width,height);
        else if (scene.map_machine && !scene.map_machine->inventory_slots().empty()) {
            if (!hotbar) hotbar.emplace();
            hotbar->present(scene,width,height,wall_hint,&worker);
        }
        if (edit_tool=="placement" && scene.placement_tool.locked) gimbal.present(scene,width,height);
        const bool swapped = SDL_GL_SwapWindow(window.window);
        if (swapped && worker.buffered && scene.map_machine && worker.connected(scene) &&
            scene.map_machine->phong_renderer() == PhongRenderer::library) {
            try {
                // One order in flight, never waited on: the house is not stepped to wait for a render, and
                // the window keeps presenting the newest published feed frame meanwhile.
                if (worker.submit_live({double(width),double(height),video_dirty ? 1. : 0.,exposure}))
                    video_dirty = false;
            } catch (const std::exception& error) {
                if (render_error != error.what()) std::fprintf(stderr,"Live video order: %s\n",error.what());
                render_error = error.what();
                window.restore_context();
            }
        }
        if (swapped && !scene.safety_mode()) worker.service_images();
        if (swapped) {
            // Step census: how often this shell (or content inside the graph) stepped nodus, per presented frame.
            // The target is zero: nodus schedules itself. Printed once a second while the house runs.
            static std::uint64_t census_frames{}, census_started{};
            static NodusHeadlessStepCensus census_base{};
            const auto now = SDL_GetTicksNS();
            if (!census_started) { census_started = now; nodus_headless_step_census(&census_base); }
            ++census_frames;
            if (now - census_started >= 1'000'000'000ull) {
                NodusHeadlessStepCensus census{};
                nodus_headless_step_census(&census);
                const double seconds = double(now - census_started) * 1e-9;
                const double frames = double(census_frames);
                std::fprintf(stderr,"[step census] %.1f fps | %.2f steps/frame | %.4f dt injected/frame "
                             "(%.3f per wall second) | %.2f in-row steps/frame | %llu nodus runtimes live\n",
                             frames/seconds,double(census.calls-census_base.calls)/frames,
                             (census.dt_sum-census_base.dt_sum)/frames,(census.dt_sum-census_base.dt_sum)/seconds,
                             double(census.in_rows-census_base.in_rows)/frames,
                             static_cast<unsigned long long>(census.runtimes_live));
                census_base = census;
                census_started = now;
                census_frames = 0;
            }
        }
        if (swapped && scene.map_machine) {
            const auto now = SDL_GetTicksNS();
            if (!fps_window_started || fps_renderer != render_path) {
                fps_window_started = now;
                fps_frames = 0;
                fps_renderer = render_path;
            } else {
                ++fps_frames;
                if (const auto elapsed = now-fps_window_started; elapsed >= 400'000'000) {
                    scene.map_machine->phong_profile({-1.,-1.,-1.,-1.,-1.,double(fps_frames)*1e9/elapsed});
                    fps_window_started = now;
                    fps_frames = 0;
                }
            }
        } else {
            fps_window_started = 0;
            fps_frames = 0;
        }
        if (render_status && swapped) {
            const auto now = SDL_GetTicksNS();
            const auto [eye,heading] = scene.view_pose();
            if (previous_path != render_path) {
                previous_present = 0;
                present_count = changed_views = 0;
            }
            if (previous_present) {
                present_intervals[present_count++] = double(now-previous_present)*1e-6;
                changed_views += eye != previous_eye || heading != previous_heading;
                if (present_count == present_intervals.size()) {
                    const auto mean = std::accumulate(present_intervals.begin(),present_intervals.end(),0.)/present_count;
                    std::sort(present_intervals.begin(),present_intervals.end());
                    const auto median = (present_intervals[present_count/2-1]+present_intervals[present_count/2])*.5;
                    std::fprintf(stderr,"Studio live %.*s | %dx%d | %zu presents | %zu changed views | "
                                 "%.2f FPS | median %.2f ms | p95 %.2f ms\n",
                                 int(render_path.size()),render_path.data(),width,height,present_count,changed_views,
                                 1000./mean,median,present_intervals[113]);
                    present_count = changed_views = 0;
                }
            }
            previous_path = render_path;
            previous_present = now;
            previous_eye = eye;
            previous_heading = heading;
        }
    } catch (const std::exception& error) {
        if (!scene.map_machine) throw;
        std::fprintf(stderr,"SDL safety took over: %s\n",error.what());
        scene.set_safety_mode(true);
        capture(false);
        exposure = pending = 0.;
        dirty = true;
    }
    close_pad();
    if (rebuild_on_exit) {
        scene.house_power.save();
        if (!scene.save_irrigation() || !scene.save_pond() || !scene.save_inventory_custody())
            throw std::runtime_error("Cannot save the game for rebuild");
        if (const auto* path = std::getenv("NODUS_PLAY_RESTART_REQUEST")) {
            std::ofstream request(std::filesystem::u8path(path),std::ios::binary|std::ios::trunc);
            const auto folder = scene.folder.generic_u8string();
            request.write(reinterpret_cast<const char*>(folder.data()),std::streamsize(folder.size()));
            if (!request) throw std::runtime_error("Cannot request a Play rebuild");
        }
    }
    if (!reload.path.empty()) save_for_wall_reload(scene,reload.path);
    else {
        scene.house_power.save();
        scene.save_irrigation();
    }
}
} // namespace
} // namespace studio

static int run_studio_edition(const std::filesystem::path& property, const std::filesystem::path& receipt,
                        const StudioHdrCapture& hdr, bool benchmark_cull, bool safety, bool benchmark_render,
                        bool benchmark_live,const std::filesystem::path& editions,
                        const std::optional<studio::WallPressReload>& resume,studio::WallPressReload& reload) {
    try {
        std::optional<studio::Window> window;
        studio::PhongWorkerGraphics worker;
        studio::Scene* resident = nullptr;
        studio::Scene scene(property,safety,[&](studio::MapMachine& map) {
            map.install_phong_worker([&](auto& library,std::size_t device,std::uint64_t job) {
                return std::make_unique<studio::PhongShaderJob>(worker,library,device,job);
            });
            if (hdr.output.empty() && (receipt.empty() || std::getenv("NODUS_VERIFY_HDR_CAPTURE_BUTTON") ||
                                       std::getenv("NODUS_VERIFY_CASE_BOOKLET"))) {
                map.install_still_source([&]() -> std::unique_ptr<studio::StudioStillJob> {
                    if (!resident) return {};
                    StudioHdrCapture shot;
                    if (receipt.empty()) {
                        const auto stamp = std::chrono::system_clock::now().time_since_epoch().count();
                        shot.output = resident->folder/("studio-hdr-"+std::to_string(stamp)+".bmp");
                    } else {
                        shot.output = std::filesystem::absolute(receipt.parent_path()/"hdr-while-walking.bmp");
                        const auto* test_size = std::getenv("NODUS_VERIFY_HDR_CAPTURE_BUTTON");
                        if (test_size && std::string_view(test_size) == "small") {
                            shot.width = 640;
                            shot.height = 360;
                            shot.tile = 320;
                        }
                    }
                    return std::make_unique<studio::CaptureJob>(*resident,std::move(shot));
                });
            }
        },!hdr.still_input.empty());
        resident = &scene;
        window.emplace(!receipt.empty() || !hdr.output.empty());
        // The property crosses the house's Blueprint fiber on the house's own frame ticks. The shell
        // presents a frame, runs the house's one tick for it, and finishes loading the frame it arrives.
        for (std::size_t frame = 0; !scene.receive_property(); ++frame) {
            for (SDL_Event e; SDL_PollEvent(&e);) if (e.type == SDL_EVENT_QUIT) return 0;
            glClearColor(0.f,0.f,0.f,1.f);
            glClear(GL_COLOR_BUFFER_BIT);
            SDL_GL_SwapWindow(window->window);
            if (frame >= 4000) throw std::runtime_error("Walk / Collide did not receive the Blueprint map, geometry and slide");
            scene.map_machine->idle(1./120.);
        }
        if (scene.map_machine && scene.map_machine->phong_worker_connected()) worker.attach(*window,scene);
        const auto* verify_press=receipt.empty()?nullptr:std::getenv("NODUS_VERIFY_WALL_PRESS");
        const bool commissioning=!receipt.empty() && std::getenv("NODUS_VERIFY_COMMISSION_AQUARIUM");
        const bool verify_construction=!receipt.empty() && std::getenv("NODUS_VERIFY_CONSTRUCTION");
        const bool verify_custody=!receipt.empty() && std::getenv("NODUS_VERIFY_INVENTORY_CUSTODY");
        const bool verify_memory=!receipt.empty() && (std::getenv("NODUS_VERIFY_GAME_IO") || verify_custody);
        if ((receipt.empty() && hdr.output.empty()) || verify_press || verify_memory || verify_construction || commissioning) {
            if (resume) {
                std::vector<std::string> items;
                for (const auto& item:scene.inventory_parts) items.push_back(item.identity);
                if (items!=resume->items) throw std::runtime_error("The rebuilt house changed the inventory layout");
                if (scene.map_machine) {
                    scene.map_machine->restore_inventory_for_reload(resume->inventory);
                    if (scene.map_machine->inventory_for_reload()!=resume->inventory)
                        throw std::runtime_error("The rebuilt property did not restore the inventory board");
                }
                scene.resume_after_wall_press(resume->eye,resume->heading);
                if (!resume->path.empty()) {
                    if (resume->work_seconds && !scene.save_inventory_custody())
                        throw std::runtime_error("Cannot persist construction tool wear");
                    studio::commit_wall_edition(editions,property);
                    scene.inventory_feedback=resume->memory_card?"Loaded game from memory card":
                        "House saved. Plumbing and wiring rebuilt.";
                } else scene.inventory_feedback="Could not open the rebuilt house. The previous layout was restored.";
                if (resume->work_seconds) scene.inventory_feedback="Wall built in "+std::to_string(resume->work_seconds)
                    +" game seconds. Tool wear +"+std::to_string(resume->wear);
                if (commissioning) {
                    if (resume->path.empty()) return 1;
                    studio::verify_installed_aquarium(scene,receipt);
                    return 0;
                }
                if (verify_construction) {
                    if (resume->path.empty()) return 1;
                    studio::verify_constructed_wall(scene,receipt);
                    return 0;
                }
                if (verify_memory) {
                    if (resume->path.empty()) return 1;
                    std::ofstream report(receipt,std::ios::app);
                    report << "Loaded the staged property and restored inventory and pose from the memory card.\n";
                    if (verify_custody) {
                        const auto restored=[&](auto predicate) {
                            for (std::size_t item=0; item<scene.inventory_parts.size(); ++item)
                                if (scene.map_machine->inventory_carried_here(item) && predicate(scene.inventory_parts[item]))
                                    return true;
                            return false;
                        };
                        if (!restored([](const auto& item) { return !item.paper_document.empty() &&
                                                                  std::filesystem::is_regular_file(item.paper_document); }) ||
                            !restored([](const auto& item) { return item.printed_from.has_value() &&
                                                                  std::filesystem::is_regular_file(item.image_mesh); }) ||
                            !restored([](const auto& item) { return item.identity.starts_with("fabricator/output/") &&
                                                                  std::filesystem::is_regular_file(item.image_mesh); }))
                            throw std::runtime_error("Reload lost a collected sheet, print, PCB or original preview asset");
                        report << "Restored the collected construction sheet, printed part, fabricated PCB, and their original assets.\n";
                    }
                    return report?0:1;
                }
                if (resume->quit) return 0;
            }
            if (commissioning) {
                const std::string_view check=std::getenv("NODUS_VERIFY_COMMISSION_AQUARIUM");
                if (check.starts_with("reopen=")) {
                    // Recheck teardown and handover independently after a completed authoring job.
                    const auto target=studio::wall_edition(editions,editions/std::filesystem::u8path(check.substr(7)));
                    if (!scene.pond_terrain || !scene.pond_terrain->open || scene.pond_terrain->spoil<=0. ||
                        !scene.map_machine || !scene.map_machine->room_edit_card_ready() ||
                        !std::ranges::all_of(scene.pond_structure_cards,[&](const auto& board) {
                            return scene.map_machine->socket_card_active(board);
                        })) throw std::runtime_error("The previous scene lost excavation work or commissioned cards");
                    std::ofstream(receipt)<<"Reopening a generated edition from the excavated scene with all three cards.\n";
                    reload=studio::wall_press_reload(scene,target,true);
                } else studio::verify_aquarium_commission(scene,receipt,editions,reload);
                return 0;
            }
            if (verify_press) {
                studio::verify_wall_press(scene,receipt,editions,reload,verify_press);
                return 0;
            }
            if (verify_memory) {
                studio::verify_game_io(scene,receipt,editions,reload);
                return 0;
            }
            if (verify_construction) {
                studio::verify_wall_construction(scene,receipt,editions,reload);
                return 0;
            }
            studio::interact(*window,scene,worker,editions,reload,resume.has_value());
            return 0;
        }
        if (!hdr.still_input.empty()) {
            studio::StillSettings settings{};
            std::ifstream state(hdr.still_input,std::ios::binary);
            studio::read_still(state,std::span(&settings,1));
            if (settings.route == studio::PhongRenderer::library) {
                if (!worker.connected(scene)) throw std::runtime_error("The selected still needs the Tensor State Library GPU worker");
                worker.capture(hdr);
            } else {
                studio::Renderer renderer(scene);
                studio::capture_still(renderer,hdr,studio::CapturePath::sdl);
            }
            return 0;
        }
        if (receipt.empty() && worker.connected(scene)) {
            worker.capture(hdr);
            return 0;
        }
        studio::Renderer renderer(scene);
        renderer.sample_geometry = false;
        worker.sample_geometry = false;
        if (benchmark_live) {
            studio::benchmark_live_paths(*window,scene,renderer,worker,hdr,receipt);
            return 0;
        }
        if (benchmark_render) {
            studio::benchmark_render_paths(renderer,worker,hdr,receipt);
            return 0;
        }
        if (benchmark_cull) {
            if (!receipt.parent_path().empty()) std::filesystem::create_directories(receipt.parent_path());
            studio::verify_camera_lens(scene,renderer,receipt.parent_path(),receipt);
            studio::verify_sampled_geometry(*window,scene,renderer,receipt);
            return 0;
        }
        if (!receipt.empty() && std::getenv("NODUS_VERIFY_FILTER_RETROFIT")) {
            if (!scene.map_machine || !scene.panel_sketchbook || scene.panel_sketchbook->machine != "geometry-filter-los")
                throw std::runtime_error("The Geometry Filter retrofit verification requires its panel draft");
            studio::verify_panel_sketchbook(scene,receipt,false);
            studio::verify_geometry_filter_retrofit(scene,receipt);
            studio::verify_sampled_geometry(*window,scene,renderer,receipt);
            return 0;
        }
        if (!receipt.empty()) {
            // The verifications check each power action's result right after it: the fixture runs the house until
            // the house power machine has applied the order. Play never does this.
            scene.house_power.fixture_settle=[&scene] { scene.settle_house_power(); };
            scene.irrigation_fixture_settle=[&scene] { scene.settle_irrigation(); };
            scene.pond_fixture_settle=[&scene] { scene.settle_pond(); };
            scene.ground_fixture_settle=[&scene] { scene.settle_ground(); };
            if (std::getenv("NODUS_VERIFY_PAPER_PRINTER")) {
                studio::verify_office_paper_printer(*window,scene,receipt);
                return 0;
            }
            if (std::getenv("NODUS_VERIFY_MATH_WORKBENCH")) {
                studio::verify_math_workbench(scene,receipt);
                studio::verify_fabricator_terminal(scene,receipt);
                if (std::getenv("NODUS_VERIFY_PHONG_IMAGES"))
                    studio::verify_manufactured_images(scene,worker,receipt);
                return 0;
            }
            if (std::getenv("NODUS_VERIFY_OFFICE_STUDIO_DOOR")) {
                studio::verify_office_studio_door(scene,renderer,receipt);
                return 0;
            }
            const bool resident_rack = std::getenv("NODUS_VERIFY_RESIDENT_RACK") != nullptr;
            if (std::getenv("NODUS_VERIFY_LAB_VCR")) {
                studio::verify_lab_vcr(scene,worker,receipt);
                return 0;
            }
            const bool live_video = std::getenv("NODUS_VERIFY_LIVE_VIDEO") != nullptr;
            if (live_video && !resident_rack) {
                studio::verify_live_video(*window,scene,worker,receipt);
                return 0;
            }
            if (std::getenv("NODUS_VERIFY_VIDEO_BUFFER")) {
                if (!scene.map_machine || !scene.map_machine->blueprint())
                    throw std::runtime_error("The video buffer verification needs the placed Blueprint and projector");
                std::ofstream report(receipt);
                scene.map_machine->blueprint()->verify_video_buffer(report);
                return 0;
            }
            if (std::getenv("NODUS_VERIFY_PHONG_PANEL")) {
                studio::verify_phong_panel(*window,scene,worker,receipt);
                return 0;
            }
            if (std::getenv("NODUS_VERIFY_EMISSIVE_IMPORTANCE")) {
                studio::verify_emissive_importance(scene,renderer,receipt);
                return 0;
            }
            if (std::getenv("NODUS_VERIFY_ROUTE_TRACE")) {
                studio::verify_route_trace(scene,receipt);
                return 0;
            }
            if (std::getenv("NODUS_VERIFY_HOUSE_CLOCK")) {
                studio::verify_house_clock(scene,receipt);
                return 0;
            }
            if (std::getenv("NODUS_VERIFY_ROOM_TIMING")) {
                studio::verify_room_clock_render(scene,renderer,receipt);
                return 0;
            }
            if (std::getenv("NODUS_VERIFY_GENERATOR")) {
                studio::verify_generator(scene,receipt);
                return 0;
            }
            if (std::getenv("NODUS_VERIFY_RACK_POWER")) {
                studio::verify_rack_power(scene,receipt);
                return 0;
            }
            if (std::getenv("NODUS_VERIFY_GARDEN_SOIL")) {
                studio::verify_garden_soil(scene,receipt);
                return 0;
            }
            if (const auto* shop=std::getenv("NODUS_VERIFY_ENGINE_SHOP")) {
                studio::verify_engine_shop(scene,receipt,std::string_view(shop)=="restore");
                return 0;
            }
            if (std::getenv("NODUS_VERIFY_IRRIGATION")) {
                studio::verify_irrigation(scene,receipt);
                return 0;
            }
            if (const auto* weather=std::getenv("NODUS_VERIFY_WEATHER")) {
                studio::verify_weather(scene,receipt,std::string_view(weather)=="restore");
                return 0;
            }
            if (std::getenv("NODUS_VERIFY_POND")) {
                studio::verify_pond(scene,receipt);
                return 0;
            }
            if (const auto* regions=std::getenv("NODUS_VERIFY_TERRAIN_REGIONS")) {
                studio::verify_terrain_regions(scene,receipt,std::string_view(regions)=="restore");
                return 0;
            }
            if (const auto* terrain=std::getenv("NODUS_VERIFY_POND_TERRAIN")) {
                studio::verify_pond_terrain(scene,receipt,std::string_view(terrain)=="restore");
                return 0;
            }
            if (const auto* timing=std::getenv("NODUS_VERIFY_POND_TIMING")) {
                studio::verify_pond_timing(scene,receipt,std::string_view(timing)=="restore");
                return 0;
            }
            if (std::getenv("NODUS_VERIFY_AQUARIUM_STACK")) {
                studio::verify_airlock(scene,receipt);
                return 0;
            }
            if (std::getenv("NODUS_VERIFY_ROOM_PLANS")) {
                studio::verify_room_planner(scene,receipt);
                return 0;
            }
            if (std::getenv("NODUS_VERIFY_HAL_PANEL")) {
                std::ofstream report(receipt);
                scene.map_machine->verify_hal(report);
                studio::verify_hal_controls(scene,report);
                studio::verify_power_controls(scene,report);
                return 0;
            }
            if (std::getenv("NODUS_VERIFY_LEARNING")) {
                studio::verify_learning(scene,receipt);
                return 0;
            }
            if (std::getenv("NODUS_VERIFY_AQUARIUM")) {
                studio::verify_installed_aquarium(scene,receipt);
                return 0;
            }
            if (const auto* basement=std::getenv("NODUS_VERIFY_BASEMENT")) {
                studio::verify_basement(scene,receipt,std::string_view(basement)=="restore");
                return 0;
            }
            if (std::getenv("NODUS_VERIFY_EDIT_TOOLS")) {
                studio::verify_edit_tools(scene,receipt);
                return 0;
            }
            if (std::getenv("NODUS_VERIFY_INVENTORY_UI")) {
                studio::verify_inventory_hud(*window,scene,receipt,
                    std::getenv("NODUS_VERIFY_PHONG_IMAGES") ? &worker : nullptr);
                return 0;
            }
            if (std::getenv("NODUS_VERIFY_LIGHT_PROFILES")) {
                studio::verify_light_profiles(scene,renderer,receipt);
                return 0;
            }
            if (std::getenv("NODUS_VERIFY_VIEW_FIBERS")) {
                studio::verify_view_fibers(scene,renderer,receipt);
                return 0;
            }
            if (std::getenv("NODUS_VERIFY_RENDER_FIBER")) {
                studio::verify_unplugged_render_fiber(*window,scene,worker,receipt);
                return 0;
            }
            if (std::getenv("NODUS_VERIFY_RACK_MANUAL")) {
                studio::verify_rack_manual(*window,scene,renderer,receipt.parent_path());
                studio::verify_office_stock(scene,receipt);
                return 0;
            }
            if (std::getenv("NODUS_VERIFY_CASE_BOOKLET")) {
                studio::verify_case_booklet(scene,renderer,receipt);
                return 0;
            }
            if (std::getenv("NODUS_VERIFY_HDR_CAPTURE_BUTTON")) {
                studio::verify_background_still(*window,scene,renderer,worker,receipt);
                return 0;
            }
            const int result = studio::verify(*window, scene, renderer, receipt);
            if (result) return result;
            if (resident_rack) {
                if (live_video) studio::verify_live_video(*window,scene,worker,receipt.parent_path()/"live-video-verification.txt");
                return 0;
            }
            if (hdr.output.empty()) {
                studio::verify_sampled_geometry(*window,scene,renderer,receipt);
                studio::verify_camera_lens(scene,renderer,receipt.parent_path());
                studio::verify_cabinet_access(scene,receipt.parent_path());
                studio::verify_rack_manual(*window,scene,renderer,receipt.parent_path());
                studio::verify_notebook(scene,receipt);
                const bool edited_sheets = std::getenv("NODUS_VERIFY_EDITED_SHEETS") != nullptr;
                studio::verify_panel_sketchbook(scene,receipt,edited_sheets);
                if (edited_sheets) {
                    studio::verify_inventory(scene,receipt);
                    studio::verify_live_panel_mounts(scene,renderer,receipt);
                    studio::verify_programmer_pickup(scene,receipt);
                    return 0;
                }
                studio::verify_circuit_sketchbook(scene,receipt);
                studio::verify_inventory(scene,receipt,true);
                studio::verify_live_fabricator_pickup(scene,receipt);
                studio::verify_office_stock(scene,receipt);
                studio::verify_programmer_pickup(scene,receipt);
                studio::verify_chip_installation(scene,receipt);
                if (worker.connected(scene)) {
                    worker.submit({320.,200.,1.,0.});
                    worker.present(320,200);
                    const auto pixels = studio::read_camera(320,200,{});
                    const auto pose_bytes = worker.renderer->pose_bytes_updated;
                    worker.submit({320.,200.,1.,0.});
                    if (worker.renderer->pose_bytes_updated != pose_bytes)
                        throw std::runtime_error("A stationary frame reuploaded resident pose data");
                    std::size_t seek_bytes{};
                    if (scene.monitor_knob_pose) {
                        if (!scene.map_machine->console_action(studio::MapConsoleAction::seek,1))
                            throw std::runtime_error("Cannot exercise a resident pose delta");
                        worker.submit({320.,200.,1.,0.});
                        seek_bytes = worker.renderer->pose_bytes_updated-pose_bytes;
                        if (seek_bytes != sizeof(studio::Mat))
                            throw std::runtime_error("Seek did not update exactly one resident pose");
                    }
                    if (!worker.renderer->submitted_triangles ||
                        std::all_of(pixels.begin(),pixels.end(),[&](Uint32 pixel){return pixel==pixels.front();}))
                        throw std::runtime_error("The plugged-in Phong worker did not render independently");
                    std::ofstream(receipt,std::ios::app) << "Phong fiber rendered " << worker.renderer->submitted_triangles
                        << " triangles from resident Library buffers. SDL presented the shared GPU texture.\n"
                        << "Unchanged frame transferred 0 pose bytes. Seek transferred " << seek_bytes << " pose bytes.\n";
                    const auto selector = std::find_if(scene.face_controls.begin(),scene.face_controls.end(),
                        [](const auto& control) {
                            return (control.machine=="phong" || control.machine=="nodus.studio.phong.panel") &&
                                   control.action=="renderer";
                        });
                    if (selector != scene.face_controls.end()) {
                        auto& map = *scene.map_machine;
                        scene.place_for_verification(studio::operator+(selector->center,studio::operator*(selector->normal,.58)));
                        const auto aim = studio::operator*(selector->normal,-1.);
                        const auto& walk = scene.walking();
                        scene.look((std::atan2(aim[2],aim[0])-walk.yaw)/walk.sensitivity,
                                   (walk.pitch-std::asin(aim[1]))/walk.sensitivity);
                        if (!scene.use_face_control(-1) || map.phong_renderer()!=studio::PhongRenderer::sdl)
                            throw std::runtime_error("Phong selector did not reach SDL");
                        renderer.draw(320,200,true,0.);
                        if (!scene.use_face_control(1) || map.phong_renderer()!=studio::PhongRenderer::library)
                            throw std::runtime_error("Phong selector did not return to Library mode");
                        worker.submit({320.,200.,true,0.});
                        map.phong_profile({-1.,-1.,-1.,-1.,-1.,59.75});
                        map.idle(1./120.);
                        const auto digits = map.phong_digits();
                        if (digits[25] || !digits[26] || !(digits[27]&128) || digits[26]!=digits[29] || !digits[28])
                            throw std::runtime_error("The FPS display did not show 59.75");
                        std::ofstream(receipt,std::ios::app)
                            << "Physical renderer selector exercised SDL and Library paths. FPS field displayed 59.75.\n";
                    }
                }
                return 0;
            }
        }
        if (!hdr.output.empty()) {
            try {
                if (worker.connected(scene)) worker.capture(hdr);
                else studio::capture_still(renderer,hdr);
            }
            catch (const std::exception& error) {
                std::fprintf(stderr,"machine_shell: Phong capture: %s\n",error.what());
                std::fflush(stderr);
                return 1;
            }
            if (!receipt.empty() && scene.phong_led >= 0) {
                const auto panel = studio::capture_target(renderer,1920,1080);
                for (int i = 0; i < 5; ++i) renderer.draw(1920,1080,true,0,panel);
                studio::read_camera(1920,1080,receipt.parent_path()/"phong-profile-panel.bmp");
            }
            if (!receipt.empty() && scene.map_machine->has_hdr())
                studio::verify_exposure_rack(scene,renderer,receipt.parent_path());
            if (!receipt.empty()) studio::verify_camera_lens(scene,renderer,receipt.parent_path());
            if (!receipt.empty()) studio::verify_cabinet_access(scene,receipt.parent_path());
            return 0;
        }
        throw std::runtime_error("Incomplete Studio render request");
    } catch (const std::exception& error) {
        std::fprintf(stderr, "machine_shell: Studio property: %s\n", error.what());
        return 1;
    }
}

int run_studio_property(const std::filesystem::path& property,const std::filesystem::path& receipt,
                        const StudioHdrCapture& hdr,bool benchmark_cull,bool safety,bool benchmark_render,
                        bool benchmark_live) {
    studio::WallPressReload reload;
    if ((!receipt.empty() || !hdr.output.empty()) && !std::getenv("NODUS_VERIFY_WALL_PRESS") &&
        !std::getenv("NODUS_VERIFY_GAME_IO") && !std::getenv("NODUS_VERIFY_INVENTORY_CUSTODY") &&
        !std::getenv("NODUS_VERIFY_CONSTRUCTION") && !std::getenv("NODUS_VERIFY_COMMISSION_AQUARIUM"))
        return run_studio_edition(property,receipt,hdr,benchmark_cull,safety,benchmark_render,benchmark_live,{},{},reload);
    const auto origin=std::filesystem::weakly_canonical(property);
    const auto editions=origin.parent_path()/"wall-edits";
    std::optional<studio::WallPressReload> resume;
    auto current=origin, previous=origin;
    try {
        std::ifstream marker(editions/"current");
        std::string edition;
        if (receipt.empty() && marker>>std::quoted(edition)) current=studio::wall_edition(editions,editions/edition);
    } catch (const std::exception& error) {
        std::fprintf(stderr,"Wall press restore: %s\n",error.what());
    }
    while (true) {
        reload={};
        const auto code=run_studio_edition(current,receipt,hdr,benchmark_cull,safety,benchmark_render,benchmark_live,
                                           editions,resume,reload);
        if (code && resume && !resume->path.empty()) {
            current=previous;
            if (resume->memory_card) resume.reset();
            else resume->path.clear();
            continue;
        }
        if (code && !resume && current!=origin) {
            current=origin;
            continue;
        }
        if (code || reload.path.empty()) return code;
        previous=current;
        current=reload.path;
        resume=std::move(reload);
    }
}

int run_studio_still_job(const std::filesystem::path& property) {
    std::string line, output, snapshot;
    if (!std::getline(std::cin,line) || line.size() > 32768) return 2;
    std::istringstream order(line);
    StudioHdrCapture shot;
    if (!(order >> std::quoted(output) >> std::quoted(snapshot) >> shot.width >> shot.height >> shot.tile >> shot.exposure))
        return 2;
    shot.output = std::filesystem::u8path(output);
    shot.still_input = std::filesystem::u8path(snapshot);
    shot.rack_output = true;
    auto expected = shot.output;
    expected.replace_extension(".shot");
    if (!shot.output.is_absolute() || shot.output.extension() != ".bmp" || shot.still_input != expected) return 2;
    const auto log = studio::still_file(shot,".capture.log");
#ifdef _WIN32
    if (!_wfreopen(log.c_str(),L"wb",stderr)) return 2;
#else
    if (!std::freopen(log.c_str(),"wb",stderr)) return 2;
#endif
    const auto result = run_studio_property(property,{},shot);
    if (!result) {
        const auto success = studio::StudioStillJob::success;
        std::fwrite(success.data(),1,success.size(),stdout);
        std::fflush(stdout);
    }
    return result;
}
