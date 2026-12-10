// The machine product's desktop shell (docs/MACHINE_PRODUCT_CONTRACT.md, the desktop target): our program, with Nodus
// linked in. The shell owns the window, input, the photographed view, audio and files; Nodus runs the bench's canvas
// (include/machine_table.h: every machine one stateful table, every cable a lossless edge) and the media decoder (the
// host-declared exec rows, FFmpeg). Everything the shell exchanges with the bench goes through the canvas's ports or
// the machines' own fields:
//
//   settings   a control's turn writes every element of the machine's field for that column (the table's object);
//   media      a file's bytes go into a decoder table's input port; its raw float32 output comes back from the
//              table's output port, is shaped (an image [lines, pixels], a sound [channels, samples]) and its handle
//              written into the machine's medium field (a sound also sets the field its loading sets: `length`);
//   silence    every input no cable reaches is fed a frame of zeros, as the web feeds it;
//   audio      the speakers' "audio.<column>" output ports, played through SDL at the bench's rate; the shell runs the
//              bench only as far ahead of the sound card as `ahead` frames, so the sound paces everything;
//   screen     the scope's "screen.<column>" landings are pulled and dropped: the phosphor's desktop draw is the
//              contract's open item, and the photograph shows in its place.
//
// usage: machine_shell <desktop file> [--frames=N]   (--frames: no window or sound card; run N frames and report)
// The desktop file (nodus.machine-desktop.v1, written by turing src/compiler/machine_desktop_target.py):
//   bench <machine bench file>
//   rate <samples per second>
//   exec <host exec-row declarations file>        exec.media.image, exec.media.sound, exec.media.rgba
//   core <path>                                   a core root the exec rows may not work in (NODUS_EXEC_CORE_ROOTS)
//   view <name> <width> <height> <image file>
//   region <view> <role> <x0> <y0> <x1> <y1> <placement> <column or -> <step> <multiplicative 0|1> <positions> <id>
//   media <placement> <sound field or -> <picture field or -> <image lines> <image pixels>
//   sets <placement> <field> duration             a field a sound's loading sets: its length in seconds
#include "machine_table.h"
#include "exec_row_registry.h"
#include "nodus_headless_abi.h"
#include "tool_registry.h"

#include <SDL3/SDL.h>
#include <SDL3/SDL_opengl.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

namespace {

struct Region {
    std::string view, role, placement, column, id;
    float x0 = 0, y0 = 0, x1 = 0, y1 = 0;
    double step = 1.0;
    bool multiplicative = false;
    int positions = 0;
};
struct View { std::string name, image; int width = 0, height = 0; GLuint texture = 0; };
struct Drive { std::string placement, sound, picture; std::uint64_t lines = 0, pixels = 0; };
struct Desktop {
    std::string bench, exec;
    std::vector<std::string> core;
    double rate = 48000.0;
    std::vector<View> views;
    std::vector<Region> regions;
    std::map<std::string, Drive> drives;                          // placement -> its drive
    std::map<std::string, std::string> duration_sets;             // placement -> the field a sound's length sets
};

int fail(const std::string& what) {
    std::fprintf(stderr, "machine_shell: %s\n", what.c_str());
    return 1;
}

bool read_desktop(const std::string& path, Desktop& d, std::string& why) {
    std::ifstream in(path);
    std::string line;
    if (!std::getline(in, line) || line.rfind("nodus.machine-desktop.v1", 0) != 0) {
        why = "not a machine desktop file: " + path;
        return false;
    }
    while (std::getline(in, line)) {
        std::istringstream s(line);
        std::string key;
        if (!(s >> key)) continue;
        if (key == "bench") std::getline(s >> std::ws, d.bench);
        else if (key == "rate") s >> d.rate;
        else if (key == "exec") std::getline(s >> std::ws, d.exec);
        else if (key == "core") { std::string c; std::getline(s >> std::ws, c); d.core.push_back(c); }
        else if (key == "view") {
            View v;
            s >> v.name >> v.width >> v.height;
            std::getline(s >> std::ws, v.image);
            d.views.push_back(v);
        } else if (key == "region") {
            Region r;
            int mult = 0;
            s >> r.view >> r.role >> r.x0 >> r.y0 >> r.x1 >> r.y1 >> r.placement >> r.column >> r.step >> mult >>
                r.positions >> r.id;
            r.multiplicative = mult != 0;
            d.regions.push_back(r);
        } else if (key == "media") {
            Drive m;
            s >> m.placement >> m.sound >> m.picture >> m.lines >> m.pixels;
            d.drives[m.placement] = m;
        } else if (key == "sets") {
            std::string placement, field, what;
            s >> placement >> field >> what;
            if (what == "duration") d.duration_sets[placement] = field;
        }
    }
    if (d.bench.empty()) { why = path + ": no bench"; return false; }
    return true;
}

std::vector<std::uint8_t> file_bytes(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    return std::vector<std::uint8_t>((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

// ---- the bench: Nodus inside the shell
struct Bench {
    NodusHeadlessGraph* graph = nullptr;
    nodus::machine::MachineBench bench;
    nodus::machine::BenchGraph made;
    std::vector<std::string> speakers;          // the speakers' audio ports, left then right
    std::vector<std::string> drained;           // every other output port: pulled and dropped
    std::map<std::string, int32_t> decoder;     // decoder kind -> its table ("image", "sound", "rgba")
    std::deque<std::uint64_t> retired;          // medium tensors replaced, kept until the bench has moved on
    std::map<std::string, std::deque<std::vector<double>>> heard;   // each speaker port's frames not yet played
    std::uint64_t frame = 0;
};

NodusHeadlessFifoConfig tensor_fifo(int32_t slots) {
    NodusHeadlessFifoConfig f{8, slots, 0, nodus_headless_abstract_tensor_type_id(), 2, 16, 0};
    return f;
}

// One decoder table: Input -> the declared exec row -> Output, its ports "decode.<kind>" in and out.
bool add_decoder(Bench& b, const std::string& kind, std::string& why) {
    GP_CanvasModuleDesc desc{};
    desc.w = 320;
    desc.h = 200;
    std::snprintf(desc.label, sizeof(desc.label), "decode %s", kind.c_str());
    const int32_t t = nodus_headless_add_module(b.graph, &desc);
    const std::string id = "exec.media." + kind;
    GP_CanvasModuleRowDesc rows[3] = {{0, 0, 1, 0, nullptr}, {1, 0, 0, 1, id.c_str()}, {2, 0, 1, 0, nullptr}};
    // Its stack carries tensor handles (the file's bytes in, the decoded values out), as a machine table's does.
    if (t < 0 || !nodus_headless_set_module_rows(b.graph, t, rows, 3) || !nodus_headless_set_module_stack_contract(b.graph, t, 1)) {
        why = "the decoder table " + kind;
        return false;
    }
    const auto fifo = tensor_fifo(4);
    const std::string in = "decode." + kind + ".in", out = "decode." + kind + ".out";
    if (!nodus_headless_declare_input_port_ex(b.graph, in.c_str(), t, 0, &fifo) ||
        !nodus_headless_declare_output_port_ex(b.graph, out.c_str(), t, 1, &fifo, 1)) {
        why = "the decoder ports " + kind;
        return false;
    }
    b.decoder[kind] = t;
    return true;
}

bool open_bench(Bench& b, const Desktop& d, std::string& why) {
    // the media decoder: the exec rows this host declares (FFmpeg, reading stdin, writing raw float32 or RGBA). The
    // host declares the core roots its rows may not work in, in the process environment the rows read.
    std::string core;
    for (const auto& c : d.core) core += (core.empty() ? "" : ";") + c;
#if defined(_WIN32)
    SetEnvironmentVariableA("NODUS_EXEC_CORE_ROOTS", core.c_str());
#else
    setenv("NODUS_EXEC_CORE_ROOTS", core.c_str(), 1);
#endif
    std::string report;
    if (nodus::exec::register_declared_rows(d.exec, tool_registry_global(), report) < 3) {
        why = "the decoder rows: " + report;
        return false;
    }
    if (!nodus::machine::read_machine_bench(d.bench, b.bench, &why)) return false;
    b.graph = nodus_headless_create();
    if (!b.graph || !nodus_headless_set_scheduler_mode(b.graph, 1)) { why = "the graph"; return false; }
    if (!nodus::machine::add_machine_bench(b.graph, b.bench, 3 /* Free: every machine its own thread */, 9, b.made, &why))
        return false;
    for (const char* kind : {"image", "sound", "rgba"})
        if (!add_decoder(b, kind, why)) return false;
    for (const char* side : {"speaker_left", "speaker_right"})
        for (const auto& o : b.made.outputs)
            if (o.rfind(std::string(side) + "/audio.", 0) == 0) b.speakers.push_back(o);
    for (const auto& o : b.made.outputs)
        if (std::find(b.speakers.begin(), b.speakers.end(), o) == b.speakers.end()) b.drained.push_back(o);
    return true;
}

// A frame of silence into every input no cable reaches.
bool feed_silence(Bench& b) {
    const std::uint64_t S = b.bench.frame;
    for (const auto& name : b.made.inputs) {
        const std::uint64_t shape[1] = {S};
        const auto h = nodus_tensor_create(NODUS_DTYPE_F64, 1, shape);
        nodus_tensor_zero(h, 0, 0);
        NodusHeadlessPublishResult res{};
        if (!nodus_headless_push_token_ex(b.graph, name.c_str(), &h, sizeof(h), &res) || !res.accepted) {
            nodus_tensor_destroy(h);
            return false;
        }
    }
    ++b.frame;
    return true;
}

std::vector<double> pull_frame(Bench& b, const std::string& port) {
    std::uint64_t h = 0;
    std::size_t n = 0;
    if (!nodus_headless_pull_token(b.graph, port.c_str(), &h, sizeof(h), &n) || n != 8) return {};
    NodusTensorDesc desc{};
    std::vector<double> v;
    if (nodus_tensor_describe(h, &desc) == NODUS_OK) {
        v.resize(desc.total_bytes / sizeof(double));
        nodus_tensor_read(h, 0, v.data(), v.size() * sizeof(double));
    }
    nodus_tensor_destroy(h);
    return v;
}

// Everything the bench put out since the last look: the speakers' frames are kept per port (the two sides arrive on
// their own ticks), every other port's are dropped so no port fills.
void collect_outputs(Bench& b) {
    for (const auto& port : b.drained)
        while (!pull_frame(b, port).empty()) {}
    for (const auto& port : b.speakers)
        for (auto v = pull_frame(b, port); !v.empty(); v = pull_frame(b, port)) b.heard[port].push_back(std::move(v));
}

// One frame of both sides, when both have one.
bool take_speakers(Bench& b, std::vector<double>& left, std::vector<double>& right) {
    if (b.speakers.size() != 2) return false;
    auto& l = b.heard[b.speakers[0]];
    auto& r = b.heard[b.speakers[1]];
    if (l.empty() || r.empty()) return false;
    left = std::move(l.front());
    right = std::move(r.front());
    l.pop_front();
    r.pop_front();
    return true;
}

// A setting: every element of the machine's field (a parameter a frame stage reads holds one per sample).
bool write_setting(Bench& b, const std::string& placement, const std::string& column, double value) {
    const auto it = b.made.module.find(placement);
    if (it == b.made.module.end()) return false;
    unsigned long long count = 0;
    const char* storage = nullptr;
    auto* field = nodus_headless_module_object_field(b.graph, it->second, column.c_str(), &count, &storage);
    if (!field || !storage || std::string(storage) != "float64") return false;
    std::fill_n(static_cast<double*>(field), count, value);
    return true;
}

bool read_setting(Bench& b, const std::string& placement, const std::string& column, double& value) {
    const auto it = b.made.module.find(placement);
    if (it == b.made.module.end()) return false;
    unsigned long long count = 0;
    const char* storage = nullptr;
    auto* field = nodus_headless_module_object_field(b.graph, it->second, column.c_str(), &count, &storage);
    if (!field || !storage || std::string(storage) != "float64" || count == 0) return false;
    value = *static_cast<double*>(field);
    return true;
}

// A medium: its tensor's handle into the machine's field; the tensor it replaces is kept until the bench has run on.
bool install_medium(Bench& b, const std::string& placement, const std::string& field, std::uint64_t handle) {
    const auto it = b.made.module.find(placement);
    if (it == b.made.module.end()) return false;
    unsigned long long count = 0;
    const char* storage = nullptr;
    auto* slot = static_cast<std::uint64_t*>(
        nodus_headless_module_object_field(b.graph, it->second, field.c_str(), &count, &storage));
    if (!slot || !storage || std::string(storage) != "uint64") return false;
    if (*slot) b.retired.push_back(*slot);
    *slot = handle;
    while (b.retired.size() > 8) {
        nodus_tensor_destroy(b.retired.front());
        b.retired.pop_front();
    }
    return true;
}

// ---- the decoder: a file's bytes through a decoder table, back as raw values
struct Decoding {
    std::string kind, placement, field;
    std::uint64_t rows = 0, cols = 0;       // an image's shape; a sound's is its channels by what came back
    std::string view;                       // an RGBA decode for a view's photograph
};

bool push_file(Bench& b, const std::string& kind, const std::vector<std::uint8_t>& bytes) {
    const std::uint64_t shape[1] = {bytes.size()};
    const auto h = nodus_tensor_create(NODUS_DTYPE_U8, 1, shape);
    nodus_tensor_write(h, 0, bytes.data(), bytes.size());
    NodusHeadlessPublishResult res{};
    const std::string port = "decode." + kind + ".in";
    if (!nodus_headless_push_token_ex(b.graph, port.c_str(), &h, sizeof(h), &res) || !res.accepted) {
        nodus_tensor_destroy(h);
        return false;
    }
    return true;
}

std::vector<std::uint8_t> pull_decoded(Bench& b, const std::string& kind) {
    std::uint64_t h = 0;
    std::size_t n = 0;
    const std::string port = "decode." + kind + ".out";
    if (!nodus_headless_pull_token(b.graph, port.c_str(), &h, sizeof(h), &n) || n != 8) return {};
    NodusTensorDesc desc{};
    std::vector<std::uint8_t> v;
    if (nodus_tensor_describe(h, &desc) == NODUS_OK) {
        v.resize(desc.total_bytes);
        nodus_tensor_read(h, 0, v.data(), v.size());
    }
    nodus_tensor_destroy(h);
    return v;
}

// Run the canvas until a decode comes back (the exec row runs its child off the tick), or give up.
std::vector<std::uint8_t> decode(Bench& b, const std::string& kind, const std::vector<std::uint8_t>& bytes) {
    if (!push_file(b, kind, bytes)) {
        std::fprintf(stderr, "machine_shell: the %s decoder refused the file's bytes\n", kind.c_str());
        return {};
    }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while (std::chrono::steady_clock::now() < deadline) {
        nodus_headless_step(b.graph, 1.0 / 60.0);
        auto v = pull_decoded(b, kind);
        if (!v.empty()) return v;
        SDL_Delay(2);
    }
    std::fprintf(stderr, "machine_shell: the %s decoder returned nothing in 30 s\n", kind.c_str());
    return {};
}

std::string lower_extension(const std::string& path) {
    std::string e = std::filesystem::path(path).extension().string();
    std::transform(e.begin(), e.end(), e.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return e;
}

// A picture: decoded to its channels R, G, B and alpha, [4, lines, pixels], and its handle into the machine's
// picture field. FFmpeg's planar float RGBA comes in its own plane order, G, B, R, A.
std::string load_picture(Bench& b, const std::string& placement, const std::string& field, std::uint64_t lines,
                         std::uint64_t pixels, const std::vector<std::uint8_t>& bytes) {
    const auto raw = decode(b, "image", bytes);
    const std::uint64_t plane = lines * pixels * sizeof(float);
    if (raw.size() != 4 * plane)
        return "the picture did not decode (" + std::to_string(raw.size()) + " bytes, wanted " + std::to_string(4 * plane) + ")";
    std::vector<std::uint8_t> rgba(raw.size());
    const int from[4] = {2, 0, 1, 3};   // R, G, B, A from FFmpeg's G, B, R, A
    for (int c = 0; c < 4; ++c) std::memcpy(rgba.data() + c * plane, raw.data() + from[c] * plane, plane);
    const std::uint64_t shape[3] = {4, lines, pixels};
    const auto h = nodus_tensor_create(NODUS_DTYPE_F32, 3, shape);
    nodus_tensor_write(h, 0, rgba.data(), rgba.size());
    if (!install_medium(b, placement, field, h)) return "no picture field " + field;
    return {};
}

// A sound: decoded to stereo at the bench's rate, [channels, samples] into the sound field; its rate field, and the
// field its loading sets (the sound's length), written as the web's loading writes them.
std::string load_sound(Bench& b, const Desktop& d, const std::string& placement, const std::string& field,
                       const std::vector<std::uint8_t>& bytes) {
    const auto raw = decode(b, "sound", bytes);
    const std::uint64_t frames = raw.size() / (2 * sizeof(float));
    if (frames == 0) return "the sound did not decode";
    // FFmpeg's interleaved stereo into the lookup's [channels, samples]
    std::vector<float> planar(2 * frames);
    const float* in = reinterpret_cast<const float*>(raw.data());
    for (std::uint64_t k = 0; k < frames; ++k) {
        planar[k] = in[2 * k];
        planar[frames + k] = in[2 * k + 1];
    }
    const std::uint64_t shape[2] = {2, frames};
    const auto h = nodus_tensor_create(NODUS_DTYPE_F32, 2, shape);
    nodus_tensor_write(h, 0, planar.data(), planar.size() * sizeof(float));
    if (!install_medium(b, placement, field, h)) return "no sound field " + field;
    write_setting(b, placement, field + "_rate", b.bench.rate);   // the decoder wrote it at the bench's rate
    const auto set = d.duration_sets.find(placement);
    if (set != d.duration_sets.end()) write_setting(b, placement, set->second, double(frames) / b.bench.rate);
    return {};
}

// A file onto a drive: a sound into its sound field, a picture (or a video's first frame) into its picture field.
std::string load_file(Bench& b, const Desktop& d, const std::string& placement, const std::string& path) {
    const auto it = d.drives.find(placement);
    if (it == d.drives.end()) return "no drive on " + placement;
    const Drive& drive = it->second;
    const auto bytes = file_bytes(path);
    if (bytes.empty()) return path + ": nothing read";
    const std::string ext = lower_extension(path);
    const bool image = ext == ".png" || ext == ".jpg" || ext == ".jpeg" || ext == ".bmp" || ext == ".gif" || ext == ".webp";
    const bool video = ext == ".mp4" || ext == ".mov" || ext == ".mkv" || ext == ".webm" || ext == ".avi";
    std::string said, why;
    if ((image || video) && drive.picture != "-") {
        why = load_picture(b, placement, drive.picture, drive.lines, drive.pixels, bytes);
        if (why.empty()) said += " picture";
    }
    if (!image && drive.sound != "-") {
        const std::string w = load_sound(b, d, placement, drive.sound, bytes);
        if (w.empty()) said += " sound";
        else why = w;
    }
    const std::string name = std::filesystem::path(path).filename().string();
    return name + ":" + (said.empty() ? " " + (why.empty() ? std::string("nothing for this drive") : why) : said);
}

// The media the bench starts with (its "medium" lines), through the same decoder.
bool load_start_media(Bench& b, const Desktop& d, std::string& why) {
    for (const auto& m : b.bench.media) {
        const auto bytes = file_bytes(m.path);
        const auto drive = d.drives.find(m.placement);
        const std::uint64_t lines = drive != d.drives.end() ? drive->second.lines : 192;
        const std::uint64_t pixels = drive != d.drives.end() ? drive->second.pixels : 256;
        why = m.kind == "image" ? load_picture(b, m.placement, m.field, lines, pixels, bytes)
                                : load_sound(b, d, m.placement, m.field, bytes);
        if (!why.empty()) { why = m.placement + "/" + m.field + ": " + why; return false; }
    }
    return true;
}

// ---- the window: the photographed view, its regions the click routes
struct Window {
    SDL_Window* window = nullptr;
    SDL_GLContext gl = nullptr;
    SDL_AudioStream* audio = nullptr;
};

GLuint upload_rgba(const std::vector<std::uint8_t>& rgba, int w, int h) {
    GLuint t = 0;
    glGenTextures(1, &t);
    glBindTexture(GL_TEXTURE_2D, t);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, rgba.data());
    return t;
}

// Where the view lands in the window: letterboxed, its scale and offset.
struct Fit { float scale = 1, x = 0, y = 0; };
Fit fit(const View& v, int ww, int wh) {
    Fit f;
    f.scale = std::min(float(ww) / v.width, float(wh) / v.height);
    f.x = 0.5f * (ww - f.scale * v.width);
    f.y = 0.5f * (wh - f.scale * v.height);
    return f;
}

void draw(const View& v, const Fit& f, int ww, int wh, const Region* hover) {
    glViewport(0, 0, ww, wh);
    glClearColor(0.08f, 0.08f, 0.09f, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();
    glOrtho(0, ww, wh, 0, -1, 1);
    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();
    if (v.texture) {
        glEnable(GL_TEXTURE_2D);
        glBindTexture(GL_TEXTURE_2D, v.texture);
        glColor3f(1, 1, 1);
        glBegin(GL_QUADS);
        glTexCoord2f(0, 0); glVertex2f(f.x, f.y);
        glTexCoord2f(1, 0); glVertex2f(f.x + f.scale * v.width, f.y);
        glTexCoord2f(1, 1); glVertex2f(f.x + f.scale * v.width, f.y + f.scale * v.height);
        glTexCoord2f(0, 1); glVertex2f(f.x, f.y + f.scale * v.height);
        glEnd();
        glDisable(GL_TEXTURE_2D);
    }
    if (hover) {
        glColor3f(1.0f, 0.75f, 0.2f);
        glBegin(GL_LINE_LOOP);
        glVertex2f(f.x + f.scale * hover->x0, f.y + f.scale * hover->y0);
        glVertex2f(f.x + f.scale * hover->x1, f.y + f.scale * hover->y0);
        glVertex2f(f.x + f.scale * hover->x1, f.y + f.scale * hover->y1);
        glVertex2f(f.x + f.scale * hover->x0, f.y + f.scale * hover->y1);
        glEnd();
    }
}

const Region* region_at(const Desktop& d, const View& v, const Fit& f, float mx, float my) {
    const float x = (mx - f.x) / f.scale, y = (my - f.y) / f.scale;
    const Region* best = nullptr;
    for (const auto& r : d.regions)
        if (r.view == v.name && (r.role == "control" || r.role == "media") && x >= r.x0 && x <= r.x1 && y >= r.y0 &&
            y <= r.y1)
            if (!best || (r.x1 - r.x0) * (r.y1 - r.y0) < (best->x1 - best->x0) * (best->y1 - best->y0)) best = &r;
    return best;
}

// A control's turn, the page's own rule (abstract_ui_machine_page bench.apply): a knob adds or multiplies by its step
// per detent; a switch steps through its positions.
void turn(Bench& b, const Region& r, int detents) {
    double v = 0;
    if (!read_setting(b, r.placement, r.column, v)) return;
    if (r.positions > 0) v = std::clamp(std::round(v) + detents, 0.0, double(r.positions - 1));
    else if (r.multiplicative) v *= std::pow(r.step, detents);
    else v += r.step * detents;
    write_setting(b, r.placement, r.column, v);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2)
        return fail("usage: machine_shell <desktop file> [--frames=N] [--drop=<placement>,<file>]... "
                    "[--set=<placement>/<column>=<value>]...");
    int headless_frames = 0;
    // --drop: a file dropped on a placement's drive, as the window's drop does; --set: a setting written, as a
    // control turned writes it. Both happen before the first frame, in the order given.
    std::vector<std::pair<std::string, std::string>> drops, sets;
    for (int k = 2; k < argc; ++k) {
        const std::string a = argv[k];
        if (a.rfind("--frames=", 0) == 0) headless_frames = std::atoi(a.c_str() + 9);
        else if (a.rfind("--drop=", 0) == 0 && a.find(',') != std::string::npos)
            drops.push_back({a.substr(7, a.find(',') - 7), a.substr(a.find(',') + 1)});
        else if (a.rfind("--set=", 0) == 0 && a.find('=', 6) != std::string::npos)
            sets.push_back({a.substr(6, a.find('=', 6) - 6), a.substr(a.find('=', 6) + 1)});
        else return fail("unknown argument " + a);
    }
    Desktop d;
    std::string why;
    if (!read_desktop(argv[1], d, why)) return fail(why);
    Bench b;
    if (!open_bench(b, d, why)) return fail(why);
    if (!load_start_media(b, d, why)) return fail(why);
    std::printf("%s: %zu machines, %zu cables, %zu silent inputs, speakers %zu, decoders %zu\n", b.bench.identity.c_str(),
                b.bench.machines.size(), b.bench.cables.size(), b.made.inputs.size(), b.speakers.size(), b.decoder.size());
    const std::uint64_t S = b.bench.frame;
    for (const auto& [placement, path] : drops)
        std::printf("drop on %s: %s\n", placement.c_str(), load_file(b, d, placement, path).c_str());
    for (const auto& [name, value] : sets) {
        const auto slash = name.find('/');
        if (slash == std::string::npos) return fail("--set wants <placement>/<column>: " + name);
        if (!write_setting(b, name.substr(0, slash), name.substr(slash + 1), std::strtod(value.c_str(), nullptr)))
            return fail("no setting " + name);
    }

    if (headless_frames > 0) {
        // the connections without a window: run N frames as the sound card would pull them, and report the sound
        double peak[2] = {0, 0};
        int got = 0;
        std::uint64_t asked = 0;
        const auto t0 = std::chrono::steady_clock::now();
        while (got < headless_frames) {
            while (asked < std::uint64_t(headless_frames) && asked < std::uint64_t(got) + 4) {
                if (!feed_silence(b)) return fail("feed silence");
                ++asked;
            }
            if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(120))
                return fail("the bench's speakers stopped after " + std::to_string(got) + " frames");
            nodus_headless_step(b.graph, 1.0 / 60.0);
            collect_outputs(b);
            std::vector<double> left, right;
            while (take_speakers(b, left, right)) {
                for (double x : left) peak[0] = std::max(peak[0], std::fabs(x));
                for (double x : right) peak[1] = std::max(peak[1], std::fabs(x));
                ++got;
            }
        }
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("%d frames in %.3f s (%.1fx real time); speaker peaks %.4f %.4f\n", got, s,
                    got * double(S) / b.bench.rate / s, peak[0], peak[1]);
        nodus_headless_destroy(b.graph);
        for (const auto h : b.made.primed) nodus_tensor_destroy(h);
        return 0;
    }

    if (!SDL_Init(SDL_INIT_VIDEO | SDL_INIT_AUDIO)) return fail(SDL_GetError());
    Window w;
    w.window = SDL_CreateWindow(b.bench.identity.c_str(), 1280, 820, SDL_WINDOW_OPENGL | SDL_WINDOW_RESIZABLE);
    if (!w.window) return fail(SDL_GetError());
    w.gl = SDL_GL_CreateContext(w.window);
    SDL_GL_SetSwapInterval(1);
    // the views' photographs, decoded by the same decoder as every medium
    for (auto& v : d.views) {
        const auto rgba = decode(b, "rgba", file_bytes(v.image));
        if (rgba.size() == std::size_t(v.width) * v.height * 4) v.texture = upload_rgba(rgba, v.width, v.height);
        else std::fprintf(stderr, "machine_shell: the %s view's photograph did not decode\n", v.name.c_str());
    }
    std::size_t shown = 0;
    SDL_AudioSpec spec{SDL_AUDIO_F32, 2, int(b.bench.rate)};
    w.audio = SDL_OpenAudioDeviceStream(SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK, &spec, nullptr, nullptr);
    if (w.audio) SDL_ResumeAudioStreamDevice(w.audio);
    else std::fprintf(stderr, "machine_shell: no sound card: %s\n", SDL_GetError());

    const int ahead = 4;
    std::uint64_t played = 0;
    std::string status;
    bool running = true;
    const Region* hover = nullptr;
    while (running) {
        int ww = 0, wh = 0;
        SDL_GetWindowSizeInPixels(w.window, &ww, &wh);
        View& view = d.views[shown % d.views.size()];
        const Fit f = fit(view, ww, wh);
        SDL_Event e;
        while (SDL_PollEvent(&e)) {
            if (e.type == SDL_EVENT_QUIT) running = false;
            else if (e.type == SDL_EVENT_MOUSE_MOTION) hover = region_at(d, view, f, e.motion.x, e.motion.y);
            else if (e.type == SDL_EVENT_MOUSE_WHEEL && hover && hover->role == "control")
                turn(b, *hover, e.wheel.y > 0 ? 1 : -1);
            else if (e.type == SDL_EVENT_MOUSE_BUTTON_DOWN && hover && hover->role == "control")
                turn(b, *hover, e.button.button == SDL_BUTTON_RIGHT ? -1 : 1);
            else if (e.type == SDL_EVENT_KEY_DOWN && e.key.key == SDLK_TAB) { ++shown; hover = nullptr; }
            else if (e.type == SDL_EVENT_DROP_FILE && e.drop.data) {
                // a dropped file goes to the drive under the pointer, else the first drive
                std::string placement = hover && hover->role == "media" ? hover->placement
                                        : (d.drives.empty() ? "" : d.drives.begin()->first);
                status = load_file(b, d, placement, e.drop.data);
            }
        }
        // run the bench as far ahead of the sound card as `ahead` frames
        const int queued = w.audio ? SDL_GetAudioStreamQueued(w.audio) / int(2 * sizeof(float) * S) : 0;
        while (b.frame < played + ahead && (w.audio ? queued + (b.frame - played) < std::uint64_t(ahead) + 1 : true))
            if (!feed_silence(b)) break;
        nodus_headless_step(b.graph, 1.0 / 60.0);
        collect_outputs(b);
        std::vector<double> left, right;
        while (take_speakers(b, left, right)) {
            std::vector<float> out(2 * S);
            for (std::uint64_t k = 0; k < S; ++k) {
                out[2 * k] = float(left[k]);
                out[2 * k + 1] = float(right[k]);
            }
            if (w.audio) SDL_PutAudioStreamData(w.audio, out.data(), int(out.size() * sizeof(float)));
            ++played;
        }
        std::string title = b.bench.identity + " - " + view.name + " (Tab: other side)";
        if (hover) {
            double v = 0;
            title += " - " + hover->id;
            if (hover->role == "control" && read_setting(b, hover->placement, hover->column, v))
                title += " = " + std::to_string(v);
        }
        if (!status.empty()) title += " - " + status;
        SDL_SetWindowTitle(w.window, title.c_str());
        draw(view, f, ww, wh, hover);
        SDL_GL_SwapWindow(w.window);
    }
    if (w.audio) SDL_DestroyAudioStream(w.audio);
    SDL_GL_DestroyContext(w.gl);
    SDL_DestroyWindow(w.window);
    SDL_Quit();
    nodus_headless_destroy(b.graph);
    for (const auto h : b.made.primed) nodus_tensor_destroy(h);
    return 0;
}
