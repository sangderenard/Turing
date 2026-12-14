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
// The presentation is the machine document (turing src/compiler/machine_document.py): the same page model the web
// page embeds, arranged as an owner tree (the bench, then each machine, each with controls, actions, shaders, inputs
// and outputs). The shell routes input through it and applies an action with the document's rules (apply_action, the
// web's applyMachineAction in C++), then draws the shaders over the photograph as the web page draws its nodes. The
// diagnostic overlay (` toggles it, as on the web) holds the inspector, the cables and the action edges. Text is drawn
// from an ascii_diff stream atlas the desktop target bakes (machine_text_atlas.py).
//
// usage: machine_shell <desktop file> [--frames=N] [--actions=<file>]
//   --frames: no window or sound card; run N frames and report
//   --actions: no window; replay an action script through the document's rules and print the page state (JSON), the
//              parity check against the web page's rules
// The desktop file (nodus.machine-desktop.v1, written by turing src/compiler/machine_desktop_target.py):
//   bench <machine bench file>
//   rate <samples per second>
//   exec <host exec-row declarations file>        exec.media.image, exec.media.sound, exec.media.rgba
//   core <path>                                   a core root the exec rows may not work in (NODUS_EXEC_CORE_ROOTS)
//   document <machine document file>
//   text <text atlas description>                 the ascii_diff stream atlas the shell draws its text from
//   media <placement> <sound field or -> <picture field or -> <image lines> <image pixels>
//   sets <placement> <field> duration             a field a sound's loading sets: its length in seconds
#include "machine_table.h"
#include "exec_row_registry.h"
#include "nodus_headless_abi.h"
#include "tool_registry.h"
#include "studio_property_view.h"

#include <SDL3/SDL.h>
#include <SDL3/SDL_opengl.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <charconv>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

namespace {

struct Drive { std::string placement, sound, picture; std::uint64_t lines = 0, pixels = 0; };
// A column one canvas writes and another reads (the receiver's lamp: its winding's load into the power canvas, the
// winding's volts back): the shell carries its latest value across, as it sets a setting.
struct Crossing { std::string placement, column, from, to; };
struct Desktop {
    std::string bench, exec;
    std::map<std::string, std::string> canvases;   // every other canvas (the rack's power) -> its bench file
    std::vector<Crossing> crossings;
    std::vector<std::string> core;
    double rate = 48000.0;
    std::string document;
    std::string text;          // the text atlas's description (machine_text_atlas.py)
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
        else if (key == "canvas") { std::string name, path; s >> name; std::getline(s >> std::ws, path); d.canvases[name] = path; }
        else if (key == "crossing") { Crossing c; s >> c.placement >> c.column >> c.from >> c.to; d.crossings.push_back(c); }
        else if (key == "rate") s >> d.rate;
        else if (key == "exec") std::getline(s >> std::ws, d.exec);
        else if (key == "core") { std::string c; std::getline(s >> std::ws, c); d.core.push_back(c); }
        else if (key == "document") std::getline(s >> std::ws, d.document);
        else if (key == "text") std::getline(s >> std::ws, d.text);
        else if (key == "media") {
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
    if (d.document.empty()) { why = path + ": no document"; return false; }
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
    // Every other canvas (the rack's power), united into this graph: its tables run beside the bench's, at its own
    // rate (its frame a tick), its inputs fed and its outputs drained each step.
    struct United { std::string name; std::uint64_t frame = 1; nodus::machine::BenchGraph made; };
    std::vector<United> united;
    std::vector<Crossing> crossings;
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
#if defined(_WIN32)
    // the media decoder: the exec rows this host declares (FFmpeg, reading stdin, writing raw float32 or RGBA). The
    // host declares the core roots its rows may not work in, in the process environment the rows read.
    std::string core;
    for (const auto& c : d.core) core += (core.empty() ? "" : ";") + c;
    SetEnvironmentVariableA("NODUS_EXEC_CORE_ROOTS", core.c_str());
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
#else
    why = "The media bench requires the Windows exec-row decoder";
    return false;
#endif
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

// A machine's float64 field on a graph: every element (a parameter a frame stage reads holds one per sample).
double* field_of(NodusHeadlessGraph* graph, const nodus::machine::BenchGraph& made, const std::string& placement,
                 const std::string& column, std::uint64_t& count) {
    const auto it = made.module.find(placement);
    if (it == made.module.end()) return nullptr;
    const char* storage = nullptr;
    auto* field = nodus_headless_module_object_field(graph, it->second, column.c_str(), &count, &storage);
    if (!field || !storage || std::string(storage) != "float64" || count == 0) return nullptr;
    return static_cast<double*>(field);
}

// A setting: every element of the machine's field.
bool write_setting(Bench& b, const std::string& placement, const std::string& column, double value) {
    std::uint64_t count = 0;
    double* field = field_of(b.graph, b.made, placement, column, count);
    if (!field) return false;
    std::fill_n(field, count, value);
    return true;
}

bool read_setting(Bench& b, const std::string& placement, const std::string& column, double& value) {
    std::uint64_t count = 0;
    const double* field = field_of(b.graph, b.made, placement, column, count);
    if (!field) return false;
    value = *field;
    return true;
}

// ---- another canvas (the rack's power): built alone, saved as a Nodus canvas file, united into the bench's graph
bool unite_canvas(Bench& b, const std::string& name, const std::string& path, std::string& why) {
    nodus::machine::MachineBench other;
    if (!nodus::machine::read_machine_bench(path, other, &why)) return false;
    auto* alone = nodus_headless_create();
    Bench::United u;
    u.name = name;
    u.frame = other.frame;
    if (!alone || !nodus::machine::add_machine_bench(alone, other, 3 /* Free */, 9, u.made, &why)) return false;
    const std::string file = path + ".united.canvas";
    const bool saved = nodus_headless_save_file(alone, file.c_str()) != 0;
    nodus_headless_destroy(alone);
    if (!saved) { why = "save " + file; return false; }
    const int32_t base = nodus_headless_get_module_count(b.graph);
    if (!nodus_headless_union_file(b.graph, file.c_str())) { why = "unite " + file; return false; }
    for (auto& [placement, module] : u.made.module) module += base;
    // the run's start, which the canvas file does not carry: the values, and each delayed cable's silence
    for (const auto h : u.made.primed) nodus_tensor_destroy(h);
    u.made.primed.clear();
    if (!nodus::machine::start_machine_bench(b.graph, other, u.made, &why)) return false;
    b.united.push_back(std::move(u));
    return true;
}

// The crossings between the bench and every other canvas: each column's latest value, from the canvas that writes
// it into the one that reads it (both in this one graph).
void carry_crossings(Bench& b) {
    auto made = [&](const std::string& name) -> const nodus::machine::BenchGraph* {
        if (name == "bench") return &b.made;
        for (const auto& u : b.united)
            if (u.name == name) return &u.made;
        return nullptr;
    };
    for (const auto& x : b.crossings) {
        const auto* mf = made(x.from);
        const auto* mt = made(x.to);
        if (!mf || !mt) continue;
        std::uint64_t nf = 0, nt = 0;
        const double* from = field_of(b.graph, *mf, x.placement, x.column, nf);
        double* to = field_of(b.graph, *mt, x.placement, x.column, nt);
        if (from && to) std::fill_n(to, nt, from[nf - 1]);
    }
}

// One step of the whole graph: every united canvas's inputs fed a packet of silence (where there is room), the
// crossings carried, a step, and every united output drained.
void step_bench(Bench& b) {
    for (const auto& u : b.united)
        for (const auto& name : u.made.inputs) {
            const std::uint64_t shape[1] = {u.frame};
            const auto h = nodus_tensor_create(NODUS_DTYPE_F64, 1, shape);
            nodus_tensor_zero(h, 0, 0);
            NodusHeadlessPublishResult res{};
            if (!nodus_headless_push_token_ex(b.graph, name.c_str(), &h, sizeof(h), &res) || !res.accepted)
                nodus_tensor_destroy(h);
        }
    carry_crossings(b);
    nodus_headless_step(b.graph, 1.0 / 60.0);
    for (const auto& u : b.united)
        for (const auto& port : u.made.outputs)
            for (;;) {
                std::uint64_t h = 0;
                std::size_t n = 0;
                if (!nodus_headless_pull_token(b.graph, port.c_str(), &h, sizeof(h), &n) || n != 8) break;
                nodus_tensor_destroy(h);
            }
}

// A medium: its tensor's handle into the machine's field; the tensor it replaces is kept until the bench has run on.
bool install_medium(Bench& b, const std::string& placement, const std::string& field, std::uint64_t handle) {
    const auto it = b.made.module.find(placement);
    if (it == b.made.module.end()) return false;
    std::uint64_t count = 0;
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

// One answer from the decoder, or nothing when none has come yet. An answer may be empty: the exec row answers a
// file its program failed on with an empty span, in its place (nodus exec_row.cpp), and the reason is in the log.
std::optional<std::vector<std::uint8_t>> pull_decoded(Bench& b, const std::string& kind) {
    std::uint64_t h = 0;
    std::size_t n = 0;
    const std::string port = "decode." + kind + ".out";
    if (!nodus_headless_pull_token(b.graph, port.c_str(), &h, sizeof(h), &n) || n != 8) return std::nullopt;
    NodusTensorDesc desc{};
    std::vector<std::uint8_t> v;
    if (nodus_tensor_describe(h, &desc) == NODUS_OK) {
        v.resize(desc.total_bytes);
        nodus_tensor_read(h, 0, v.data(), v.size());
    }
    nodus_tensor_destroy(h);
    return v;
}

// Run the canvas until the decoder answers (the exec row runs its child off the tick), or give up after 30 s. An
// empty answer is the decoder's failure: stop there and do not wait out the deadline.
std::vector<std::uint8_t> decode(Bench& b, const std::string& kind, const std::vector<std::uint8_t>& bytes) {
    if (!push_file(b, kind, bytes)) {
        std::fprintf(stderr, "machine_shell: the %s decoder refused the file's bytes\n", kind.c_str());
        return {};
    }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while (std::chrono::steady_clock::now() < deadline) {
        step_bench(b);
        auto v = pull_decoded(b, kind);
        if (v) {
            if (v->empty())
                std::fprintf(stderr, "machine_shell: the %s decoder could not read the file (its answer is empty)\n",
                             kind.c_str());
            return std::move(*v);
        }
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
// `loaded`, when given, says whether the file landed (as a picture, a sound or both); the text says what happened.
std::string load_file(Bench& b, const Desktop& d, const std::string& placement, const std::string& path,
                      bool* loaded = nullptr) {
    if (loaded) *loaded = false;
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
    if (loaded) *loaded = !said.empty();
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

// ---- the machine document (turing src/compiler/machine_document.py, its text form)
std::string unescape(const std::string& t) {
    if (t == "%") return {};
    std::string out;
    for (std::size_t k = 0; k < t.size(); ++k) {
        if (t[k] == '%' && k + 2 < t.size()) {
            out += static_cast<char>(std::stoi(t.substr(k + 1, 2), nullptr, 16));
            k += 2;
        } else out += t[k];
    }
    return out;
}

std::vector<std::string> split_commas(const std::string& t) {
    std::vector<std::string> out;
    if (t == "%") return out;
    std::string part;
    std::istringstream s(t);
    while (std::getline(s, part, ',')) out.push_back(unescape(part));
    return out;
}

// a view: a photograph and its nodes; a scrolled one (a rack's interior) is fitted to the window's width and
// scrolled through its height
struct DocView { std::string name, identity, image; int width = 0, height = 0; bool scroll = false; GLuint texture = 0; };

// A node of the document: a control (knob, switch, drive), a socket, or a shader (what is drawn over the photograph).
struct DocNode {
    std::string owner, id, view, role, axis;          // role: control, media, connector, jack; or a shader's kind
    int order = -1;                                     // its place in its view's node order (the routing order)
    float x0 = 0, y0 = 0, x1 = 0, y1 = 0;
    std::string type, destination, label;               // the interaction it issues, where, and its printed name
    double step = 1, sweep = 0;
    bool multiplicative = false;
    std::vector<std::string> positions, accepts;
    std::string flow, connector, carries, closure;      // a socket's
    std::string of, unit, channel, shape;               // a shader's
    int integer_digits = 0, decimal_digits = 0;
    float cx() const { return 0.5f * (x0 + x1); }
    float cy() const { return 0.5f * (y0 + y1); }
    bool holds(float x, float y) const { return x >= x0 && x <= x1 && y >= y0 && y <= y1; }
};

struct Cable { std::string identity, from, to, carries; };
struct ActionEdge { std::string owner, source, type, destination; int count = 0; double last = -1e9; };

struct Document {
    std::string label;
    std::vector<DocView> views;
    std::map<std::string, double> settings;            // the numeric settings
    std::map<std::string, std::string> media;          // a drive's setting -> the name of the medium loaded
    std::vector<Cable> cables;
    std::map<std::string, double> quantum;
    std::map<std::string, std::pair<double, double>> limits;
    std::vector<DocNode> nodes;                         // controls and sockets: what a user acts on
    std::vector<DocNode> shaders;
    std::vector<ActionEdge> actions;
    std::map<std::string, std::size_t> index;           // a control's or socket's id -> nodes
};

bool read_document(const std::string& path, Document& doc, std::string& why) {
    std::ifstream in(path);
    std::string line;
    if (!std::getline(in, line) || line.rfind("machine-document.v1", 0) != 0) {
        why = "not a machine document: " + path;
        return false;
    }
    auto f = [](std::istringstream& s) { std::string t; s >> t; return unescape(t); };
    while (std::getline(in, line)) {
        std::istringstream s(line);
        std::string key;
        if (!(s >> key)) continue;
        if (key == "label") doc.label = f(s);
        else if (key == "view") {
            DocView v;
            v.name = f(s); v.identity = f(s);
            s >> v.width >> v.height;
            v.image = f(s);
            std::string mode;
            v.scroll = (s >> mode) && mode == "scroll";
            doc.views.push_back(v);
        } else if (key == "setting") {
            const std::string name = f(s);
            std::string v; s >> v;
            if (v == "%") doc.media[name] = "";
            else doc.settings[name] = std::strtod(v.c_str(), nullptr);
        } else if (key == "cable") {
            Cable c;
            c.identity = f(s); c.from = f(s); c.to = f(s); c.carries = f(s);
            doc.cables.push_back(c);
        } else if (key == "quantum") {
            const std::string d = f(s);
            s >> doc.quantum[d];
        } else if (key == "limit") {
            const std::string d = f(s);
            double lo = 0, hi = 0;
            s >> lo >> hi;
            doc.limits[d] = {lo, hi};
        } else if (key == "control") {
            DocNode n;
            std::string type, mult, positions;
            n.owner = f(s); n.id = f(s); n.view = f(s);
            s >> n.order >> n.x0 >> n.y0 >> n.x1 >> n.y1 >> type;
            n.type = type;
            n.destination = f(s);
            s >> n.step >> mult >> n.sweep >> positions;
            n.multiplicative = mult == "1";
            n.positions = split_commas(positions);
            n.label = f(s);
            std::string accepts; s >> accepts;
            for (std::string part, all = unescape(accepts); !all.empty();) {   // "audio,image,video", escaped whole
                const auto comma = all.find(',');
                n.accepts.push_back(all.substr(0, comma));
                all = comma == std::string::npos ? std::string() : all.substr(comma + 1);
            }
            // the node's role: a control, a medium, a cabinet's door or its pull
            s >> n.role;
            doc.index[n.id] = doc.nodes.size();
            doc.nodes.push_back(n);
        } else if (key == "socket") {
            DocNode n;
            n.owner = f(s);
            s >> n.axis;
            n.id = f(s); n.view = f(s);
            s >> n.order >> n.x0 >> n.y0 >> n.x1 >> n.y1 >> n.role;
            n.flow = f(s); n.connector = f(s); n.carries = f(s); n.closure = f(s); n.label = f(s);
            n.type = "patch";
            n.destination = n.id;
            doc.index[n.id] = doc.nodes.size();
            doc.nodes.push_back(n);
        } else if (key == "shader") {
            DocNode n;
            n.owner = f(s);
            s >> n.role;
            if (n.role == "cables") { doc.shaders.push_back(n); continue; }
            n.id = f(s); n.view = f(s);
            s >> n.x0 >> n.y0 >> n.x1 >> n.y1;
            if (n.role == "label" || n.role == "switch" || n.role == "medium") n.of = f(s);
            else if (n.role == "readout") { n.destination = f(s); s >> n.integer_digits >> n.decimal_digits; n.unit = f(s); }
            else if (n.role == "driver") { n.destination = f(s); n.channel = f(s); }
            else if (n.role == "screen") n.shape = f(s);
            doc.shaders.push_back(n);
        } else if (key == "action") {
            ActionEdge a;
            a.owner = f(s); a.source = f(s);
            s >> a.type;
            a.destination = f(s);
            doc.actions.push_back(a);
        }
    }
    if (doc.views.empty()) { why = path + ": no views"; return false; }
    return true;
}

const DocNode* node_of(const Document& doc, const std::string& id) {
    const auto it = doc.index.find(id);
    return it == doc.index.end() ? nullptr : &doc.nodes[it->second];
}

// ---- the page state and the document's rules (MACHINE_DOCUMENT_RULES_JS, applyMachineAction), in C++
struct PageState {
    std::map<std::string, double> settings;
    std::map<std::string, std::string> media;
    std::vector<Cable> cables;
    std::string view, pending;
    int serial = 0;
    std::map<std::string, std::string> doors;           // a door's id -> its cabinet's setting (closed when not 0)
    bool closed(const std::string& door) const {
        const auto d = doors.find(door);
        if (d == doors.end()) return false;
        const auto v = settings.find(d->second);
        return v != settings.end() && v->second != 0.0;
    }
};

struct Action { std::string source, type, destination; int delta = 0; bool cycle = false; std::string name; };

// JavaScript's Number(x.toPrecision(12)) and Math.round (halves toward +infinity)
double to_precision_12(double x) {
    if (!std::isfinite(x)) return x;
    char t[64];
    std::snprintf(t, sizeof t, "%.11e", x);
    return std::strtod(t, nullptr);
}
double js_round(double x) { return std::floor(x + 0.5); }

// A whole finite number, nothing after it: "on", "", "1x" and "nan" are not settings.
bool parse_setting_value(const std::string& t, double& out) {
    if (t.empty()) return false;
    char* end = nullptr;
    const double v = std::strtod(t.c_str(), &end);
    if (end == t.c_str() || *end != '\0' || !std::isfinite(v)) return false;
    out = v;
    return true;
}

std::string can_patch(const DocNode& a, const DocNode& b) {
    const bool ga = a.carries == "ground", gb = b.carries == "ground";
    if (ga || gb) return ga && gb ? std::string() : "ground posts join only ground posts";
    if (a.connector != b.connector) return a.connector + " does not mate with " + b.connector;
    auto flow = [](const DocNode& n) { return n.role == "jack" ? std::string("in") : n.flow; };
    if (flow(a) == flow(b))
        return "both are " + (flow(a).empty() ? std::string("unmarked") : flow(a)) +
               ": a cable runs from an output to an input";
    return {};
}

// the closed door a node lies behind (its centre inside the door's region, in its view), if any
const DocNode* sealed_by(const PageState& st, const Document& doc, const std::string& id) {
    const DocNode* n = node_of(doc, id);
    if (!n) return nullptr;
    for (const auto& [door, setting] : st.doors) {
        const DocNode* d = node_of(doc, door);
        if (st.closed(door) && d && door != id && d->view == n->view && d->holds(n->cx(), n->cy())) return d;
    }
    return nullptr;
}

void apply_action(PageState& st, const Document& doc, const Action& a, std::string& said) {
    if (a.type == "door") {
        // the glass opens a closed door, the pull closes an open one; from the other side the action is refused
        const DocNode* n = node_of(doc, a.source);
        double& v = st.settings[a.destination];
        const bool closed = v != 0.0;
        if (n && ((n->role == "door" && !closed) || (n->role == "door-handle" && closed))) {
            said = closed ? "the cabinet door is already closed" : "the cabinet door is already open";
            return;
        }
        v = closed ? 0.0 : 1.0;
        st.pending.clear();
        return;
    }
    if (a.type != "show" && sealed_by(st, doc, a.source)) { said = "the cabinet door is closed"; return; }
    if (a.type == "adjust") {
        const DocNode* n = node_of(doc, a.source);
        const double v = st.settings[a.destination];
        double next = n->multiplicative ? v * std::pow(n->step, double(a.delta)) : v + n->step * a.delta;
        const auto q = doc.quantum.find(a.destination);
        if (!n->multiplicative && q != doc.quantum.end() && q->second != 0) next = js_round(next / q->second) * q->second;
        double lo = -INFINITY, hi = INFINITY;
        const auto l = doc.limits.find(a.destination);
        if (l != doc.limits.end()) { lo = l->second.first; hi = l->second.second; }
        st.settings[a.destination] = std::min(hi, std::max(lo, to_precision_12(next)));
    } else if (a.type == "select") {
        const DocNode* n = node_of(doc, a.source);
        const int count = int(n->positions.size());
        const int at = int(js_round(st.settings[a.destination]));
        st.settings[a.destination] = a.cycle ? (at + 1) % count : std::min(count - 1, std::max(0, at + a.delta));
    } else if (a.type == "load") {
        st.media[a.destination] = a.name;
    } else if (a.type == "show") {
        st.view = a.destination;
    } else if (a.type == "patch") {
        const std::string& socket = a.destination;
        auto cable = std::find_if(st.cables.begin(), st.cables.end(),
                                  [&](const Cable& c) { return c.from == socket || c.to == socket; });
        if (st.pending.empty()) {
            if (cable != st.cables.end()) st.cables.erase(cable);   // unplug
            else st.pending = socket;
        } else if (st.pending == socket) {
            st.pending.clear();
        } else if (cable != st.cables.end()) {
            const DocNode* n = node_of(doc, socket);
            said = (n && !n->label.empty() ? n->label : socket) + " already has a cable";
            st.pending.clear();
        } else {
            const DocNode* pa = node_of(doc, st.pending);
            const DocNode* pb = node_of(doc, socket);
            const std::string refused = can_patch(*pa, *pb);
            if (refused.empty()) {
                const bool a_in = pa->flow == "in" || pa->role == "jack";
                const DocNode* from = a_in ? pb : pa;
                const DocNode* to = a_in ? pa : pb;
                st.serial += 1;
                st.cables.push_back({"patch_" + std::to_string(st.serial), from->id, to->id, from->carries});
            } else said = refused;
            st.pending.clear();
        }
    }
}

PageState starting_state(const Document& doc) {
    PageState st;
    st.settings = doc.settings;
    st.media = doc.media;
    st.cables = doc.cables;
    st.view = doc.views.front().identity;
    for (const auto& n : doc.nodes)
        if (n.role == "door") st.doors[n.id] = n.destination;   // its cabinet's setting: the bench's value
    return st;
}

// The page state as JSON: settings, media, cables (from, to), view, pending; the parity check reads it.
std::string json_escape(const std::string& t) {
    std::string out;
    for (char c : t) {
        if (c == '"' || c == '\\') { out += '\\'; out += c; }
        else if (static_cast<unsigned char>(c) < 0x20) { char u[8]; std::snprintf(u, sizeof u, "\\u%04x", c); out += u; }
        else out += c;
    }
    return out;
}
std::string state_json(const PageState& st) {
    std::ostringstream o;
    o.precision(17);
    o << "{\"settings\":{";
    bool first = true;
    for (const auto& [k, v] : st.settings) { o << (first ? "" : ",") << '"' << json_escape(k) << "\":" << v; first = false; }
    o << "},\"media\":{";
    first = true;
    for (const auto& [k, v] : st.media) { o << (first ? "" : ",") << '"' << json_escape(k) << "\":\"" << json_escape(v) << '"'; first = false; }
    o << "},\"cables\":[";
    first = true;
    for (const auto& c : st.cables) {
        o << (first ? "" : ",") << "[\"" << json_escape(c.from) << "\",\"" << json_escape(c.to) << "\"]";
        first = false;
    }
    o << "],\"view\":\"" << json_escape(st.view) << "\",\"pending\":\"" << json_escape(st.pending) << "\",\"doors\":{";
    first = true;
    for (const auto& [door, setting] : st.doors) {
        o << (first ? "" : ",") << "\"" << json_escape(door) << "\":\"" << json_escape(setting) << "\"";
        first = false;
    }
    o << "}}";
    return o.str();
}

// An action script line: <type> <source id> [<delta> | cycle | <medium name>]; a show names the view's identity.
bool read_action(const Document& doc, const std::string& line, Action& a, std::string& why) {
    std::istringstream s(line);
    std::string arg;
    if (!(s >> a.type >> a.source)) return false;
    s >> arg;
    if (a.type == "show") { a.destination = a.source; return true; }
    const DocNode* n = node_of(doc, a.source);
    if (!n) { why = "no control or socket " + a.source; return false; }
    if (n->type != a.type) { why = a.source + " issues " + n->type + ", not " + a.type; return false; }
    a.destination = n->destination;
    if (a.type == "select" && arg == "cycle") a.cycle = true;
    else if (a.type == "adjust" || a.type == "select") a.delta = std::atoi(arg.c_str());
    else if (a.type == "load") a.name = arg;
    return true;
}

// ---- text: an ascii_diff stream atlas baked by the desktop target (machine_text_atlas.py). Its rows are the glyphs'
// cells flattened, so the bytes are also a cell_w x (cell_h * count) image, one glyph under the next; each glyph is
// a quad onto its cell, scaled from the atlas's size to the size the text is drawn at.
struct Fonts {
    GLuint texture = 0;
    int cell_w = 0, cell_h = 0, ascent = 0, size = 0, count = 0;
    std::map<char32_t, int> rows;
};

bool open_fonts(Fonts& fonts, const std::string& description, std::string& why) {
    std::ifstream in(description);
    if (!in) { why = "no text atlas " + description; return false; }
    std::string line, rows_file;
    while (std::getline(in, line)) {
        std::istringstream f(line);
        std::string key;
        f >> key;
        if (key == "cell") f >> fonts.cell_w >> fonts.cell_h;
        else if (key == "ascent") f >> fonts.ascent;
        else if (key == "size") f >> fonts.size;
        else if (key == "rows") std::getline(f >> std::ws, rows_file);
        else if (key == "glyph") { std::uint32_t c = 0; int row = 0; f >> c >> row; fonts.rows[char32_t(c)] = row; }
    }
    const auto bytes = file_bytes(rows_file);
    if (fonts.cell_w <= 0 || fonts.cell_h <= 0 || fonts.size <= 0 || bytes.empty() ||
        bytes.size() % (std::size_t(fonts.cell_w) * fonts.cell_h)) { why = "the text atlas " + rows_file + " does not match its description"; return false; }
    fonts.count = int(bytes.size() / (std::size_t(fonts.cell_w) * fonts.cell_h));
    glGenTextures(1, &fonts.texture);
    glBindTexture(GL_TEXTURE_2D, fonts.texture);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    // a few mip levels for text drawn smaller than the atlas; the cells' empty margins keep them from bleeding
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, 2);
    glTexParameteri(GL_TEXTURE_2D, GL_GENERATE_MIPMAP, GL_TRUE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_ALPHA, fonts.cell_w, fonts.cell_h * fonts.count, 0, GL_ALPHA, GL_UNSIGNED_BYTE,
                 reinterpret_cast<const void*>(bytes.data()));
    return true;
}

std::u32string utf32(const std::string& t) {
    std::u32string out;
    for (std::size_t k = 0; k < t.size();) {
        const unsigned char c = t[k];
        const int n = c < 0x80 ? 1 : c < 0xE0 ? 2 : c < 0xF0 ? 3 : 4;
        char32_t v = n == 1 ? c : n == 2 ? c & 0x1F : n == 3 ? c & 0x0F : c & 0x07;
        for (int j = 1; j < n && k + j < t.size(); ++j) v = (v << 6) | (t[k + j] & 0x3F);
        out += v;
        k += n;
    }
    return out;
}

// every glyph advances one cell; `family` is kept for the callers (the atlas has the one monospace face)
float text_width(Fonts& fonts, int, int pixels, const std::u32string& t) {
    return fonts.size ? float(t.size()) * fonts.cell_w * float(pixels) / fonts.size : 0.0f;
}

// Text with its baseline at y; `fit` > 0 cuts it with an ellipsis to that width, as the page's labels do.
void draw_text(Fonts& fonts, int family, int pixels, float x, float y, std::string text, const float rgba[4],
               float fit = 0) {
    if (pixels < 4 || !fonts.texture) return;
    std::u32string t = utf32(text);
    if (fit > 0 && text_width(fonts, family, pixels, t) > fit) {
        const std::u32string dots = U"\u2026";
        while (!t.empty() && text_width(fonts, family, pixels, t + dots) > fit) t.pop_back();
        t += dots;
    }
    const float s = float(pixels) / fonts.size, w = fonts.cell_w * s, h = fonts.cell_h * s;
    const float top = std::round(y - fonts.ascent * s);
    glEnable(GL_TEXTURE_2D);
    glBindTexture(GL_TEXTURE_2D, fonts.texture);
    glColor4fv(rgba);
    glBegin(GL_QUADS);
    for (std::size_t k = 0; k < t.size(); ++k) {
        const auto it = fonts.rows.find(t[k]);
        if (it == fonts.rows.end()) continue;
        const float v0 = float(it->second) / fonts.count, v1 = float(it->second + 1) / fonts.count;
        const float gx = std::round(x + k * w);
        glTexCoord2f(0, v0); glVertex2f(gx, top);
        glTexCoord2f(1, v0); glVertex2f(gx + w, top);
        glTexCoord2f(1, v1); glVertex2f(gx + w, top + h);
        glTexCoord2f(0, v1); glVertex2f(gx, top + h);
    }
    glEnd();
    glDisable(GL_TEXTURE_2D);
}

// ---- the window: the bar (title, view tabs, status) over the photographed view; the shaders drawn on it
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

// The page's colours (abstract_ui_machine_page MACHINE_PAGE_CSS)
const float ACCENT[4] = {1.0f, 0.702f, 0.251f, 1}, FLOW_IN[4] = {0.310f, 0.765f, 1.0f, 1},
            FLOW_OUT[4] = {1.0f, 0.824f, 0.310f, 1}, GROUND[4] = {0.608f, 0.886f, 0.478f, 1},
            INK[4] = {0.925f, 0.902f, 0.863f, 1}, LABEL[4] = {0.949f, 0.933f, 0.902f, 1},
            DIM[4] = {0.725f, 0.690f, 0.635f, 1}, DARK[4] = {0.078f, 0.078f, 0.078f, 1},
            BAR[4] = {0.149f, 0.137f, 0.122f, 1}, PAGE[4] = {0.114f, 0.106f, 0.094f, 1},
            TAB[4] = {0.208f, 0.188f, 0.157f, 1}, TAB_EDGE[4] = {0.290f, 0.267f, 0.227f, 1},
            PAGE_INK[4] = {0.114f, 0.106f, 0.094f, 1}, LCD_TOP[4] = {0.663f, 0.706f, 0.604f, 1},
            LCD_BOTTOM[4] = {0.592f, 0.639f, 0.529f, 1}, LCD_INK[4] = {0.118f, 0.141f, 0.102f, 1},
            MEDIUM_INK[4] = {0.165f, 0.149f, 0.125f, 1}, RECENT[4] = {1.0f, 0.702f, 0.251f, 0.25f},
            DOOR_SHADE[4] = {0.031f, 0.039f, 0.047f, 0.62f};      // a closed cabinet door's smoked glass
constexpr float PI_F = 3.14159265358979f;

void fill_rect(float x0, float y0, float x1, float y1, const float c[4]) {
    glColor4fv(c);
    glBegin(GL_QUADS);
    glVertex2f(x0, y0); glVertex2f(x1, y0); glVertex2f(x1, y1); glVertex2f(x0, y1);
    glEnd();
}
void rect_ring(float x0, float y0, float x1, float y1, float width, const float c[4]) {
    fill_rect(x0 - width, y0 - width, x1 + width, y0, c);
    fill_rect(x0 - width, y1, x1 + width, y1 + width, c);
    fill_rect(x0 - width, y0, x0, y1, c);
    fill_rect(x1, y0, x1 + width, y1, c);
}
// an ellipse ring from radius (rx, ry) outward by `width`; `dashed` leaves every other arc out
void ellipse_ring(float cx, float cy, float rx, float ry, float width, const float c[4], bool dashed = false) {
    const int n = 64;
    glColor4fv(c);
    glBegin(GL_QUADS);
    for (int k = 0; k < n; ++k) {
        if (dashed && (k / 2) % 2) continue;
        const float a0 = 2 * PI_F * k / n, a1 = 2 * PI_F * (k + 1) / n;
        glVertex2f(cx + rx * std::cos(a0), cy + ry * std::sin(a0));
        glVertex2f(cx + (rx + width) * std::cos(a0), cy + (ry + width) * std::sin(a0));
        glVertex2f(cx + (rx + width) * std::cos(a1), cy + (ry + width) * std::sin(a1));
        glVertex2f(cx + rx * std::cos(a1), cy + ry * std::sin(a1));
    }
    glEnd();
}
void fill_ellipse(float cx, float cy, float rx, float ry, const float c[4]) {
    glColor4fv(c);
    glBegin(GL_TRIANGLE_FAN);
    glVertex2f(cx, cy);
    for (int k = 0; k <= 48; ++k) {
        const float a = 2 * PI_F * k / 48;
        glVertex2f(cx + rx * std::cos(a), cy + ry * std::sin(a));
    }
    glEnd();
}
// a pill: a rectangle with round ends
void fill_pill(float x0, float y0, float x1, float y1, const float c[4]) {
    const float r = 0.5f * (y1 - y0);
    fill_rect(x0 + r, y0, x1 - r, y1, c);
    fill_ellipse(x0 + r, y0 + r, r, r, c);
    fill_ellipse(x1 - r, y0 + r, r, r, c);
}
// a stroked cubic Bezier with round ends, as the page's SVG cables
void stroke_cubic(const float p[8], float width, const float c[4]) {
    const int n = 40;
    float pts[2 * (n + 1)];
    for (int k = 0; k <= n; ++k) {
        const float t = float(k) / n, u = 1 - t;
        const float a = u * u * u, b = 3 * u * u * t, cc = 3 * u * t * t, d = t * t * t;
        pts[2 * k] = a * p[0] + b * p[2] + cc * p[4] + d * p[6];
        pts[2 * k + 1] = a * p[1] + b * p[3] + cc * p[5] + d * p[7];
    }
    glColor4fv(c);
    glBegin(GL_QUADS);
    for (int k = 0; k < n; ++k) {
        float dx = pts[2 * k + 2] - pts[2 * k], dy = pts[2 * k + 3] - pts[2 * k + 1];
        const float len = std::hypot(dx, dy);
        if (len < 1e-6f) continue;
        dx *= 0.5f * width / len; dy *= 0.5f * width / len;
        glVertex2f(pts[2 * k] - dy, pts[2 * k + 1] + dx);
        glVertex2f(pts[2 * k + 2] - dy, pts[2 * k + 3] + dx);
        glVertex2f(pts[2 * k + 2] + dy, pts[2 * k + 3] - dx);
        glVertex2f(pts[2 * k] + dy, pts[2 * k + 1] - dx);
    }
    glEnd();
    for (int k = 0; k <= n; k += n) fill_ellipse(pts[2 * k], pts[2 * k + 1], 0.5f * width, 0.5f * width, c);
}

// Where the view lands: under the bar, letterboxed with the page's 16 px margin.
struct Fit { float scale = 1, x = 0, y = 0, unit = 1; };   // unit: pixels per window point (a CSS pixel's analogue)
// The view in the window: whole, or (scrolled) at the window's width from `offset` (clamped to its height)
Fit fit(const DocView& v, int ww, int wh, float unit, float bar, float* offset = nullptr) {
    Fit f;
    f.unit = unit;
    const float pad = 16 * unit, top = bar + pad;
    if (v.scroll && offset) {
        f.scale = std::max((ww - 2 * pad) / v.width, 0.01f);
        const float room = (wh - top - pad) / f.scale;
        *offset = std::clamp(*offset, 0.0f, std::max(0.0f, v.height - room));
        f.x = 0.5f * (ww - f.scale * v.width);
        f.y = top - f.scale * *offset;
        return f;
    }
    f.scale = std::max(std::min((ww - 2 * pad) / v.width, (wh - top - pad) / v.height), 0.01f);
    f.x = 0.5f * (ww - f.scale * v.width);
    f.y = top + 0.5f * (wh - top - pad - f.scale * v.height);
    return f;
}

// The turn pad over a dial: four buttons each the dial's size (fast left, left, right, fast right), above the dial,
// below it when above would leave the photograph, never past the photograph's sides.
struct PadButton { float x0, y0, x1, y1; int delta; const char* glyph; };
std::vector<PadButton> pad_buttons(const DocNode& n, const DocView& v) {
    const float w = n.x1 - n.x0, h = n.y1 - n.y0;
    float left = n.cx() - 2 * w, top = n.y0 - h;
    if (top < 0) top = n.y1;
    left += std::max(0.0f - left, 0.0f) + std::min(float(v.width) - (left + 4 * w), 0.0f);
    const int deltas[4] = {-10, -1, 1, 10};
    const char* glyphs[4] = {"\xC2\xAB", "\xE2\x80\xB9", "\xE2\x80\xBA", "\xC2\xBB"};
    std::vector<PadButton> out;
    for (int k = 0; k < 4; ++k) out.push_back({left + k * w, top, left + (k + 1) * w, top + h, deltas[k], glyphs[k]});
    return out;
}

std::string position_name(const DocNode& n, double value) {
    const int at = int(js_round(value));
    return at >= 0 && at < int(n.positions.size()) ? n.positions[std::size_t(at)] : std::string();
}

std::string fmt_value(double v) {
    char t[64];
    if (std::fabs(v) >= 1e4 || (std::fabs(v) < 1e-2 && v != 0)) std::snprintf(t, sizeof t, "%.3e", v);
    else std::snprintf(t, sizeof t, "%.6g", v);
    return t;
}

struct Ui {
    Document doc;
    PageState st;
    Fonts fonts;
    std::string hover, focus, pad, notice, diagnostic;
    double notice_until = 0;
    bool diagnostics = false;
    std::string drag;                        // a knob being dragged, and the pointer's height when it last turned
    float drag_y = 0;
    int held = 0;                            // a held pad button's turn, and when it next repeats
    double next_repeat = 0;
    std::string pressed;                     // what the button went down on: a click needs the same target
    std::map<std::string, double> live;      // values the bench shows (a speaker cone's travel), read each frame
    std::string zoomed;                      // the control the zoom shows, until zoom_until once nothing is in use
    double zoom_until = 0;
    std::map<std::string, float> scrolled;   // a scrolled view's offset, in its pixels from its top
};

const DocView& shown_view(const Ui& ui) {
    for (const auto& v : ui.doc.views) if (v.identity == ui.st.view) return v;
    return ui.doc.views.front();
}

// The route at a point (view coordinates): the last interactive node of the view, in its node order, that holds it.
const DocNode* route_at(const Ui& ui, const DocView& v, float x, float y) {
    const DocNode* best = nullptr;
    for (const auto& n : ui.doc.nodes) {
        if (n.view != v.name || !n.holds(x, y)) continue;
        const bool shut = (n.role == "door" || n.role == "door-handle") && ui.st.settings.count(n.destination) &&
                          ui.st.settings.at(n.destination) != 0.0;
        if (n.role == "door" && !shut) continue;                            // an open door covers nothing
        if (n.role == "door-handle" && shut) continue;                     // closed: no pull out
        if (!best || n.order >= best->order) best = &n;
    }
    // a closed door takes every point it covers
    for (const auto& n : ui.doc.nodes)
        if (n.view == v.name && n.role == "door" && ui.st.closed(n.id) && n.holds(x, y)) return &n;
    return best;
}

void draw_view(Ui& ui, const DocView& v, const Fit& f, const std::vector<PadButton>& pad) {
    auto X = [&](float x) { return f.x + f.scale * x; };
    auto Y = [&](float y) { return f.y + f.scale * y; };
    if (v.texture) {
        glEnable(GL_TEXTURE_2D);
        glBindTexture(GL_TEXTURE_2D, v.texture);
        glColor4f(1, 1, 1, 1);
        glBegin(GL_QUADS);
        glTexCoord2f(0, 0); glVertex2f(X(0), Y(0));
        glTexCoord2f(1, 0); glVertex2f(X(float(v.width)), Y(0));
        glTexCoord2f(1, 1); glVertex2f(X(float(v.width)), Y(float(v.height)));
        glTexCoord2f(0, 1); glVertex2f(X(0), Y(float(v.height)));
        glEnd();
        glDisable(GL_TEXTURE_2D);
    }
    const PageState& st = ui.st;
    const float px = f.unit;          // one CSS pixel
    auto setting = [&](const std::string& d) {
        const auto it = st.settings.find(d);
        return it == st.settings.end() ? 0.0 : it->second;
    };
    // the shaders, each machine's in document order
    for (const auto& sh : ui.doc.shaders) {
        if (sh.view != v.name) continue;
        const float x0 = X(sh.x0), y0 = Y(sh.y0), x1 = X(sh.x1), y1 = Y(sh.y1), h = y1 - y0, w = x1 - x0;
        if (sh.role == "label") {
            const DocNode* of = node_of(ui.doc, sh.of);
            if (!of) continue;
            std::string text = of->label;
            if (!of->positions.empty()) text += " \xC2\xB7 " + position_name(*of, setting(of->destination));
            const int size = int(0.72f * h);
            const float tw = std::min(text_width(ui.fonts, 0, size, utf32(text)), w);
            draw_text(ui.fonts, 0, size, 0.5f * (x0 + x1) - 0.5f * tw, 0.5f * (y0 + y1) + 0.36f * size, text, LABEL, w);
        } else if (sh.role == "switch") {
            const DocNode* of = node_of(ui.doc, sh.of);
            if (!of) continue;
            const int n = int(of->positions.size());
            const int at = int(js_round(setting(of->destination)));
            const float deg = float(-of->sweep / 2 + (n > 1 ? at * of->sweep / (n - 1) : 0));
            const float a = deg * PI_F / 180, len = 0.42f * h, cx = 0.5f * (x0 + x1), cy = 0.5f * (y0 + y1);
            const float dx = std::sin(a), dy = -std::cos(a), half = 1.5f * px;
            glColor4fv(ACCENT);
            glBegin(GL_QUADS);
            glVertex2f(cx - dy * half, cy + dx * half);
            glVertex2f(cx + dx * len - dy * half, cy + dy * len + dx * half);
            glVertex2f(cx + dx * len + dy * half, cy + dy * len - dx * half);
            glVertex2f(cx + dy * half, cy - dx * half);
            glEnd();
        } else if (sh.role == "readout") {
            glBegin(GL_QUADS);
            glColor4fv(LCD_TOP); glVertex2f(x0, y0); glVertex2f(x1, y0);
            glColor4fv(LCD_BOTTOM); glVertex2f(x1, y1); glVertex2f(x0, y1);
            glEnd();
            const int cells = sh.integer_digits + sh.decimal_digits + 1 + 2;
            const float fitf = std::min(0.62f, 0.84f * (w / h) / (cells * 0.62f));
            const int big = int(fitf * h), small = int(fitf * 0.4f * h);
            char t[64];
            std::snprintf(t, sizeof t, "%*.*f", sh.integer_digits + sh.decimal_digits + 1, sh.decimal_digits,
                          setting(sh.destination));
            const float uw = text_width(ui.fonts, 0, small, utf32(sh.unit));
            const float right = x1 - 0.06f * w;
            draw_text(ui.fonts, 0, small, right - uw, y1 - 0.14f * h, sh.unit, LCD_INK);
            const float vw = text_width(ui.fonts, 1, big, utf32(t));
            draw_text(ui.fonts, 1, big, right - uw - 0.3f * big - vw, 0.5f * (y0 + y1) + 0.36f * big, t, LCD_INK);
        } else if (sh.role == "medium") {
            const DocNode* of = node_of(ui.doc, sh.of);
            const auto it = st.media.find(of ? of->destination : std::string());
            if (it == st.media.end() || it->second.empty()) continue;
            draw_text(ui.fonts, 0, int(0.22f * h), x0 + 0.08f * w, y1 - 0.08f * h, "\xE2\x96\xA3 " + it->second,
                      MEDIUM_INK, 0.84f * w);
        } else if (sh.role == "driver" && !sh.channel.empty()) {
            // the cone moves out with its band's envelope; its channel's badge rides on it
            const auto it = ui.live.find(sh.destination);
            const float travel = std::clamp(float(it == ui.live.end() ? 0.0 : it->second), 0.0f, 1.0f);
            const float k = 1 + 0.06f * travel, cx = 0.5f * (x0 + x1), cy = 0.5f * (y0 + y1);
            const float bx1 = cx + k * (x1 - cx) + 0.04f * w, by0 = cy + k * (y0 - cy) - 0.04f * h;
            const int size = int(std::max(10.0f * px, 0.09f * h));
            const std::string text = std::string("\xE2\x99\xAA ") + (sh.channel == "left" ? "L" : "R");
            const float tw = text_width(ui.fonts, 0, size, utf32(text));
            const float padx = 0.5f * size, pady = 0.25f * size;
            fill_pill(bx1 - tw - 2 * padx, by0, bx1, by0 + size + 2 * pady, FLOW_OUT);
            draw_text(ui.fonts, 0, size, bx1 - tw - padx, by0 + pady + 0.85f * size, text, DARK);
        }
    }
    // the sockets' states: plugged, waiting for its other end, or normalled (reading its closure when unplugged)
    for (const auto& n : ui.doc.nodes) {
        if (n.view != v.name || n.type != "patch") continue;
        const float* colour = n.carries == "ground" ? GROUND : (n.role == "jack" || n.flow == "in") ? FLOW_IN : FLOW_OUT;
        const float cx = X(n.cx()), cy = Y(n.cy()), rx = 0.5f * f.scale * (n.x1 - n.x0), ry = 0.5f * f.scale * (n.y1 - n.y0);
        auto has = [&](bool any_end) {
            return std::any_of(st.cables.begin(), st.cables.end(),
                               [&](const Cable& c) { return c.to == n.id || (any_end && c.from == n.id); });
        };
        if (has(true)) ellipse_ring(cx, cy, 0.64f * rx - 2 * px, 0.64f * ry - 2 * px, 2 * px, colour);
        if (st.pending == n.id) ellipse_ring(cx, cy, rx, ry, 3 * px, ACCENT);
        if (!n.closure.empty() && !has(false)) {
            ellipse_ring(cx, cy, rx, ry, 1 * px, colour);
            ellipse_ring(cx, cy, rx + 3 * px, ry + 3 * px, 1 * px, colour, true);
        }
    }
    // the cables: hanging between two sockets of this view, or leaving it over the case edge nearest
    for (const auto& c : st.cables) {
        const DocNode* a = node_of(ui.doc, c.from);
        const DocNode* b = node_of(ui.doc, c.to);
        if (!a || !b || (a->view != v.name && b->view != v.name)) continue;
        const float* core = c.carries == "ground" ? GROUND : FLOW_OUT;
        if (a->view != b->view) {
            const DocNode* here = a->view == v.name ? a : b;
            const DocNode* there = here == a ? b : a;
            const float x0 = here->cx(), y0 = here->cy();
            const bool right = x0 > v.width / 2.0f;
            const float xe = right ? v.width + 6.0f : -6.0f;
            const float p[8] = {X(x0), Y(y0), X(x0), Y(y0 + 60), X(xe), Y(y0 + 40), X(xe), Y(y0 - 10)};
            stroke_cubic(p, 5 * f.scale, DARK);
            stroke_cubic(p, 1.5f * f.scale, core);
            const std::string tail = there->id.substr(there->id.rfind('.') + 1);
            const std::string tag = std::string(here == a ? "to " : "from ") + there->view + ": " +
                                    (there->label.empty() ? tail : there->label);
            const int size = std::max(6, int(13 * f.scale));
            const float tw = text_width(ui.fonts, 0, size, utf32(tag));
            const float tx = right ? X(v.width - 10.0f) - tw : X(10.0f), ty = Y(y0 + 70);
            for (int dx = -1; dx <= 1; ++dx)
                for (int dy = -1; dy <= 1; ++dy)
                    if (dx || dy) draw_text(ui.fonts, 0, size, tx + 1.5f * dx * f.scale, ty + 1.5f * dy * f.scale, tag, DARK);
            draw_text(ui.fonts, 0, size, tx, ty, tag, FLOW_OUT);
            continue;
        }
        const float x0 = a->cx(), y0 = a->cy(), x1 = b->cx(), y1 = b->cy();
        const float sag = 0.18f * std::hypot(x1 - x0, y1 - y0) + 30, my = std::max(y0, y1) + sag;
        const float p[8] = {X(x0), Y(y0), X(x0), Y(my), X(x1), Y(my), X(x1), Y(y1)};
        stroke_cubic(p, 5 * f.scale, DARK);
        stroke_cubic(p, 1.5f * f.scale, core);
    }
    // closed doors: darkness over what they cover, the cables behind them included
    for (const auto& n : ui.doc.nodes) {
        if (n.view != v.name || n.role != "door" || !st.closed(n.id)) continue;
        fill_rect(X(n.x0), Y(n.y0), X(n.x1), Y(n.y1), DOOR_SHADE);
    }
    // what the pointer or the keyboard is on, and the dial being turned
    for (const std::string* id : {&ui.hover, &ui.focus, &ui.pad}) {
        const DocNode* n = node_of(ui.doc, *id);
        if (!n || n->view != v.name) continue;
        if (n->role == "control" || n->type == "patch")
            ellipse_ring(X(n->cx()), Y(n->cy()), 0.5f * f.scale * (n->x1 - n->x0), 0.5f * f.scale * (n->y1 - n->y0), 2 * px, ACCENT);
        else rect_ring(X(n->x0), Y(n->y0), X(n->x1), Y(n->y1), 2 * px, ACCENT);
    }
    for (const auto& b : pad) {
        const float cx = X(0.5f * (b.x0 + b.x1)), cy = Y(0.5f * (b.y0 + b.y1));
        const float rx = 0.5f * f.scale * (b.x1 - b.x0), ry = 0.5f * f.scale * (b.y1 - b.y0);
        fill_ellipse(cx, cy, rx, ry, PAGE_INK);
        fill_ellipse(cx, cy, rx - px, ry - px, ACCENT);
        const int size = int(0.7f * 2 * ry);
        const float tw = text_width(ui.fonts, 0, size, utf32(b.glyph));
        draw_text(ui.fonts, 0, size, cx - 0.5f * tw, cy + 0.36f * size, b.glyph, PAGE_INK);
    }
}

using TabRects = std::vector<std::pair<std::string, std::array<float, 4>>>;

// The bar: the bench's name, the view tabs, the status line (a notice for 8 s). Returns the title and the tabs, for
// routing.
// The zoom, as the web page's: while a control is in use (dragged, its pad open, hovered or focused) a large live copy
// of its view framed on the control and what names or shows its state, in the bottom corner away from it. The copy is
// draw_view at the zoom's scale, clipped to the panel; its picture is the view's photograph.
void track_zoom(Ui& ui, double now) {
    for (const std::string* id : {&ui.drag, &ui.pad, &ui.hover, &ui.focus}) {
        const DocNode* n = node_of(ui.doc, *id);
        if (n && !n->type.empty() && n->type != "show") { ui.zoomed = n->id; ui.zoom_until = now + 1.2; return; }
    }
    if (now > ui.zoom_until) ui.zoomed.clear();
}

void draw_zoom(Ui& ui, const DocView& v, int ww, int wh, float unit) {
    const DocNode* n = node_of(ui.doc, ui.zoomed);
    if (!n || n->view != v.name) return;
    float x0 = n->x0, y0 = n->y0, x1 = n->x1, y1 = n->y1;
    for (const auto& s : ui.doc.shaders)
        if (s.of == n->id && s.view == v.name) {
            x0 = std::min(x0, s.x0); y0 = std::min(y0, s.y0); x1 = std::max(x1, s.x1); y1 = std::max(y1, s.y1);
        }
    const float margin = 12 * unit, W = std::min(0.24f * ww, 280 * unit), H = 0.75f * W;
    const float px = 0.5f * (x0 + x1) > 0.5f * v.width ? margin : ww - margin - W, py = wh - margin - H;
    const float rw = std::max(x1 - x0, 1.0f) * 1.8f, rh = std::max(y1 - y0, 1.0f) * 1.8f;
    Fit z;
    z.unit = unit;
    z.scale = std::min(W / rw, H / rh);
    z.x = px + 0.5f * W - 0.5f * (x0 + x1) * z.scale;
    z.y = py + 0.5f * H - 0.5f * (y0 + y1) * z.scale;
    const float back[4] = {0.08f, 0.08f, 0.08f, 1};
    fill_rect(px, py, px + W, py + H, back);
    glEnable(GL_SCISSOR_TEST);
    glScissor(GLint(px), GLint(wh - (py + H)), GLsizei(W), GLsizei(H));   // GL counts rows from the bottom
    draw_view(ui, v, z, {});
    glDisable(GL_SCISSOR_TEST);
    rect_ring(px, py, px + W, py + H, 2 * unit, ACCENT);
}

TabRects draw_bar(Ui& ui, int ww, float unit, double now) {
    const float h = 44 * unit;
    fill_rect(0, 0, float(ww), h, BAR);
    fill_rect(0, h - unit, float(ww), h, TAB_EDGE);
    const int title = int(16 * unit), small = int(12 * unit), tab = int(14 * unit);
    draw_text(ui.fonts, 0, title, 16 * unit, 0.5f * h + 0.36f * title, ui.doc.label, INK);
    float x = 16 * unit + text_width(ui.fonts, 0, title, utf32(ui.doc.label)) + 16 * unit;
    TabRects tabs;
    tabs.push_back({"#title", {16 * unit, 0, x - 16 * unit, h}});   // a click on the title toggles the diagnostics
    for (const auto& v : ui.doc.views) {
        const float tw = text_width(ui.fonts, 0, tab, utf32(v.name)), x1 = x + tw + 24 * unit;
        const float y0 = 0.5f * h - 13 * unit, y1 = 0.5f * h + 13 * unit;
        const bool on = v.identity == ui.st.view;
        fill_rect(x, y0, x1, y1, on ? ACCENT : TAB_EDGE);
        if (!on) fill_rect(x + unit, y0 + unit, x1 - unit, y1 - unit, TAB);
        if (ui.focus == v.identity) rect_ring(x, y0, x1, y1, 2 * unit, ACCENT);
        draw_text(ui.fonts, 0, tab, x + 12 * unit, 0.5f * h + 0.36f * tab, v.name, on ? PAGE_INK : INK);
        tabs.push_back({v.identity, {x, y0, x1, y1}});
        x = x1 + 6 * unit;
    }
    if (now < ui.notice_until && !ui.notice.empty()) {
        const float tw = text_width(ui.fonts, 0, small, utf32(ui.notice));
        draw_text(ui.fonts, 0, small, ww - 16 * unit - tw, 0.5f * h + 0.36f * small, ui.notice, DIM);
    }
    return tabs;
}

// The diagnostic overlay (` toggles it, as on the web): the run's figures, the inspector, the cables, the action edges.
void draw_diagnostics(Ui& ui, int ww, int wh, float unit, double now) {
    const float w = 300 * unit, x0 = ww - w - 12 * unit, y0 = 56 * unit;
    const float panel[4] = {0.149f, 0.137f, 0.122f, 0.94f};
    fill_rect(x0, y0, x0 + w, float(wh) - 12 * unit, panel);
    const int size = int(12 * unit), head = int(14 * unit);
    float y = y0 + 20 * unit;
    auto line = [&](const std::string& t, const float c[4], int s = 0) {
        if (y > wh - 20 * unit) return;
        draw_text(ui.fonts, 0, s ? s : size, x0 + 12 * unit, y, t, c, w - 24 * unit);
        y += (s ? s : size) * 1.4f;
    };
    line(ui.diagnostic, DIM);
    y += 6 * unit;
    const DocNode* n = node_of(ui.doc, ui.hover.empty() ? ui.focus : ui.hover);
    if (n) {
        line(n->label.empty() ? n->id.substr(n->id.rfind('/') + 1) : n->label, INK, head);
        line("identity  " + n->id, INK);
        line("role  " + n->role, INK);
        line("interaction  " + n->type + " \xE2\x86\x92 " + n->destination, INK);
        const auto s = ui.st.settings.find(n->destination);
        if (s != ui.st.settings.end()) line("value  " + fmt_value(s->second), INK);
        const auto m = ui.st.media.find(n->destination);
        if (m != ui.st.media.end()) line("value  " + (m->second.empty() ? std::string("(empty)") : m->second), INK);
        if (!n->carries.empty()) line("carries  " + n->carries, INK);
        if (!n->flow.empty()) line("flow  " + n->flow, INK);
        if (!n->connector.empty()) line("connector  " + n->connector, INK);
        if (n->role == "control" && n->positions.empty()) line("control_step  " + fmt_value(n->step), INK);
        if (!n->positions.empty()) {
            std::string all;
            for (const auto& p : n->positions) all += (all.empty() ? "" : ", ") + p;
            line("control_positions  " + all, INK);
        }
        for (const auto& c : ui.st.cables)
            if (c.from == n->id || c.to == n->id) line("cable  " + c.from + " \xE2\x86\x92 " + c.to, INK);
    } else line("Point at a control, socket or drive.", DIM);
    y += 8 * unit;
    line("Cables", INK, head);
    for (const auto& c : ui.st.cables) {
        const DocNode* a = node_of(ui.doc, c.from);
        const DocNode* b = node_of(ui.doc, c.to);
        line((a && !a->label.empty() ? a->label : c.from) + " \xE2\x86\x92 " + (b && !b->label.empty() ? b->label : c.to), INK);
    }
    y += 8 * unit;
    line("Registered actions", INK, head);
    for (const auto& e : ui.doc.actions) {
        if (!e.count) continue;
        if (now - e.last <= 1.0) fill_rect(x0 + 8 * unit, y - size, x0 + w - 8 * unit, y + 0.3f * size, RECENT);
        line(e.source.substr(e.source.rfind('/') + 1) + " \xC2\xB7 " + e.type + " \xE2\x86\x92 " + e.destination +
             "   " + std::to_string(e.count), INK);
    }
}

// ---- input: every mechanic resolves to an action on the document (the web page's one event host)
struct Shell {
    Bench* b = nullptr;
    const Desktop* d = nullptr;
    Window* w = nullptr;
    std::mutex chosen_lock;
    std::vector<std::pair<std::string, std::string>> chosen;   // files picked in the dialog: (drive, path)
};

void say(Ui& ui, const std::string& t, double now) { ui.notice = t; ui.notice_until = now + 8; }

void issue(Ui& ui, Shell& sh, const Action& a, double now) {
    for (auto& e : ui.doc.actions)
        if (e.source == a.source && e.type == a.type && e.destination == a.destination) { ++e.count; e.last = now; }
    std::string said;
    apply_action(ui.st, ui.doc, a, said);
    if (!said.empty()) say(ui, said, now);
    if ((a.type == "adjust" || a.type == "select") && sh.b) {
        // the setting into the machine's field, as the web posts it to the machine's thread
        const auto slash = a.destination.find('/');
        write_setting(*sh.b, a.destination.substr(0, slash), a.destination.substr(slash + 1), ui.st.settings[a.destination]);
    } else if (a.type == "patch" && sh.b && said.empty()) {
        say(ui, "patched on the panel; the running bench keeps the cables it was loaded with", now);
    }
}

void issue_on(Ui& ui, Shell& sh, const DocNode& n, int delta, bool cycle, double now) {
    Action a;
    a.source = n.id; a.type = n.type; a.destination = n.destination; a.delta = delta; a.cycle = cycle;
    issue(ui, sh, a, now);
}

void SDLCALL file_chosen(void* user, const char* const* files, int) {
    auto* pick = static_cast<std::pair<Shell*, std::string>*>(user);
    if (files && files[0]) {
        std::lock_guard<std::mutex> hold(pick->first->chosen_lock);
        pick->first->chosen.push_back({pick->second, files[0]});
    }
    delete pick;
}

// A drive asks for a file: the platform's open dialog, filtered to what the drive accepts.
void pick_medium(Shell& sh, const DocNode& drive) {
    static std::vector<std::string> patterns;
    static std::vector<SDL_DialogFileFilter> filters;
    patterns.clear();
    filters.clear();
    for (const auto& kind : drive.accepts)
        patterns.push_back(kind == "audio" ? "wav;mp3;ogg;flac;m4a;aac"
                           : kind == "image" ? "png;jpg;jpeg;bmp;gif;webp" : "mp4;mov;mkv;webm;avi");
    for (std::size_t k = 0; k < patterns.size(); ++k) filters.push_back({drive.accepts[k].c_str(), patterns[k].c_str()});
    SDL_ShowOpenFileDialog(file_chosen, new std::pair<Shell*, std::string>(&sh, drive.id), sh.w->window, filters.data(),
                           int(filters.size()), nullptr, false);
}

// A click on a target: a dial gets the turn pad; a switch steps on; a socket patches; a drive asks for a file.
void click(Ui& ui, Shell& sh, const DocNode* n, double now) {
    if (!n || (n->type != "adjust" && n->type != "select")) ui.pad.clear();
    if (!n) return;
    ui.focus = n->id;
    if (n->type == "adjust" || n->type == "select") ui.pad = n->id;
    if (n->type == "select") issue_on(ui, sh, *n, 0, true, now);
    else if (n->type == "patch" || n->type == "door") issue_on(ui, sh, *n, 0, false, now);
    else if (n->type == "load") pick_medium(sh, *n);
}

void show(Ui& ui, Shell& sh, const std::string& view, double now) {
    ui.pad.clear();
    ui.hover.clear();
    Action a;
    a.source = view; a.type = "show"; a.destination = view;
    issue(ui, sh, a, now);
}

// Tab order, as a browser's: the view tabs, then the shown view's interactive nodes in their node order.
std::vector<std::string> focus_order(const Ui& ui) {
    std::vector<std::string> ids;
    for (const auto& v : ui.doc.views) ids.push_back(v.identity);
    std::vector<const DocNode*> nodes;
    for (const auto& n : ui.doc.nodes) if (n.view == shown_view(ui).name) nodes.push_back(&n);
    std::sort(nodes.begin(), nodes.end(), [](const DocNode* a, const DocNode* b) { return a->order < b->order; });
    for (const auto* n : nodes) ids.push_back(n->id);
    return ids;
}

void load_action(Ui& ui, Shell& sh, const std::string& placement, const std::string& path, double now) {
    for (const auto& dn : ui.doc.nodes)
        if (dn.type == "load" && dn.owner == placement) {
            Action a;
            a.source = dn.id; a.type = "load"; a.destination = dn.destination;
            a.name = std::filesystem::path(path).filename().string();
            issue(ui, sh, a, now);
        }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 3 && std::string_view(argv[1]) == "--studio-still-job")
        return run_studio_still_job(std::filesystem::u8path(argv[2]));
    if (argc >= 2 && std::string(argv[1]) == "--studio-property") {
        if (argc < 3) return fail("usage: machine_shell --studio-property <SDL property> [--safe-mode] "
            "[--verify=<receipt> [--benchmark-cull|--benchmark-render|--benchmark-live]] "
            "[--hdr=<image.bmp> --size=3840x2160 --tile=1024 --ev=0 --hdr-check-tiles]");
        const auto number = [](std::string_view input, auto& value) {
            const auto end = input.data()+input.size();
            const auto parsed = std::from_chars(input.data(),end,value);
            return parsed.ec == std::errc{} && parsed.ptr == end;
        };
        std::filesystem::path receipt;
        StudioHdrCapture hdr;
        bool hdr_options{}, benchmark_cull{}, safety{}, benchmark_render{}, benchmark_live{};
        bool custom_size{}, custom_tile{};
        for (int i = 3; i < argc; ++i) {
            const std::string_view argument(argv[i]);
            if (argument.starts_with("--verify=") && argument.size() > 9)
                receipt = std::filesystem::u8path(argument.substr(9));
            else if (argument == "--benchmark-cull") benchmark_cull = true;
            else if (argument == "--benchmark-render") benchmark_render = true;
            else if (argument == "--benchmark-live") benchmark_live = true;
            else if (argument == "--safe-mode") safety = true;
            else if (argument.starts_with("--hdr=") && argument.size() > 6)
                hdr.output = std::filesystem::u8path(argument.substr(6));
            else if (argument.starts_with("--size=")) {
                const auto size = argument.substr(7);
                const auto separator = size.find('x');
                if (separator == size.npos || !number(size.substr(0,separator),hdr.width) ||
                    !number(size.substr(separator+1),hdr.height)) return fail("use --size=WIDTHxHEIGHT");
                custom_size = hdr_options = true;
            } else if (argument.starts_with("--tile=") && number(argument.substr(7),hdr.tile)) custom_tile = hdr_options = true;
            else if (argument.starts_with("--ev=") && number(argument.substr(5),hdr.exposure)) hdr_options = true;
            else if (argument == "--hdr-check-tiles") hdr.check_tiles = hdr_options = true;
            else return fail("invalid Studio property option");
        }
        if (hdr_options && hdr.output.empty() && !benchmark_render && !benchmark_live)
            return fail("specify --hdr=<image.bmp> with HDR options");
        if (benchmark_cull && (receipt.empty() || !hdr.output.empty()))
            return fail("--benchmark-cull requires --verify=<receipt> on its own");
        if (safety && (benchmark_cull || !hdr.output.empty()))
            return fail("HDR capture and the cull benchmark require the Camera board");
        if (benchmark_render && (receipt.empty() || benchmark_cull || safety || !hdr.output.empty() ||
                                 hdr.check_tiles))
            return fail("--benchmark-render requires --verify=<receipt> with optional size, tile and EV");
        if (benchmark_live) {
            if (receipt.empty() || benchmark_cull || benchmark_render || safety || !hdr.output.empty() ||
                custom_tile || hdr.check_tiles)
                return fail("--benchmark-live requires --verify=<receipt> with optional size and EV");
            if (!custom_size) { hdr.width=1280; hdr.height=800; }
        }
        return run_studio_property(std::filesystem::u8path(argv[2]),receipt,hdr,benchmark_cull,safety,
                                   benchmark_render,benchmark_live);
    }
    if (argc < 2)
        return fail("usage: machine_shell <desktop file> [--frames=N] [--actions=<file>] [--drop=<placement>,<file>]... "
                    "[--set=<placement>/<column>=<value>]...");
    int headless_frames = 0;
    std::string actions_file;
    // --drop: a file dropped on a placement's drive, as the window's drop does; --set: a setting written, as a
    // control turned writes it. Both happen before the first frame, in the order given.
    std::vector<std::pair<std::string, std::string>> drops, sets;
    for (int k = 2; k < argc; ++k) {
        const std::string a = argv[k];
        if (a.rfind("--frames=", 0) == 0) headless_frames = std::atoi(a.c_str() + 9);
        else if (a.rfind("--actions=", 0) == 0) actions_file = a.substr(10);
        else if (a.rfind("--drop=", 0) == 0 && a.find(',') != std::string::npos)
            drops.push_back({a.substr(7, a.find(',') - 7), a.substr(a.find(',') + 1)});
        else if (a.rfind("--set=", 0) == 0 && a.find('=', 6) != std::string::npos)
            sets.push_back({a.substr(6, a.find('=', 6) - 6), a.substr(a.find('=', 6) + 1)});
        else return fail("unknown argument " + a);
    }
    Desktop d;
    std::string why;
    if (!read_desktop(argv[1], d, why)) return fail(why);
    Ui ui;
    if (!read_document(d.document, ui.doc, why)) return fail(why);
    ui.st = starting_state(ui.doc);

    if (!actions_file.empty()) {
        // the parity check: an action script through the document's rules, and the page state it leaves
        std::ifstream in(actions_file);
        if (!in) return fail("no action script " + actions_file);
        std::string line;
        Shell none;
        while (std::getline(in, line)) {
            if (line.empty() || line[0] == '#') continue;
            Action a;
            if (!read_action(ui.doc, line, a, why)) return fail("action \"" + line + "\": " + why);
            issue(ui, none, a, 0);
        }
        std::printf("%s\n", state_json(ui.st).c_str());
        return 0;
    }

    Bench b;
    if (!open_bench(b, d, why)) return fail(why);
    // every other canvas (the rack's power): united into the bench's graph, running beside it at its own rate
    b.crossings = d.crossings;
    for (const auto& [name, path] : d.canvases) {
        if (!unite_canvas(b, name, path, why)) return fail("canvas " + name + ": " + why);
        std::printf("canvas %s: united, %zu machines\n", name.c_str(), b.united.back().made.module.size());
    }
    if (!load_start_media(b, d, why)) return fail(why);
    std::printf("%s: %zu machines, %zu cables, %zu silent inputs, speakers %zu, decoders %zu\n", b.bench.identity.c_str(),
                b.bench.machines.size(), b.bench.cables.size(), b.made.inputs.size(), b.speakers.size(), b.decoder.size());
    const std::uint64_t S = b.bench.frame;
    for (const auto& [placement, path] : drops) {
        bool loaded = false;
        const std::string said = load_file(b, d, placement, path, &loaded);
        std::printf("drop on %s: %s\n", placement.c_str(), said.c_str());
        if (!loaded) return fail("--drop on " + placement + " loaded nothing: " + said);
    }
    for (const auto& [name, value] : sets) {
        const auto slash = name.find('/');
        if (slash == std::string::npos) return fail("--set wants <placement>/<column>: " + name);
        double number = 0;
        if (!parse_setting_value(value, number)) return fail("--set " + name + " wants a number, not \"" + value + "\"");
        if (!write_setting(b, name.substr(0, slash), name.substr(slash + 1), number))
            return fail("no setting " + name);
        ui.st.settings[name] = number;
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
            step_bench(b);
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
        for (const auto& u : b.united)
            for (const auto h : u.made.primed) nodus_tensor_destroy(h);
        return 0;
    }

    if (!SDL_Init(SDL_INIT_VIDEO | SDL_INIT_AUDIO)) return fail(SDL_GetError());
    Window w;
    w.window = SDL_CreateWindow(ui.doc.label.c_str(), 1280, 820,
                                SDL_WINDOW_OPENGL | SDL_WINDOW_RESIZABLE | SDL_WINDOW_HIGH_PIXEL_DENSITY);
    if (!w.window) return fail(SDL_GetError());
    w.gl = SDL_GL_CreateContext(w.window);
    SDL_GL_SetSwapInterval(1);
    if (!open_fonts(ui.fonts, d.text, why)) return fail(why);
    // the views' photographs, decoded by the same decoder as every medium
    for (auto& v : ui.doc.views) {
        const auto rgba = decode(b, "rgba", file_bytes(v.image));
        if (rgba.size() == std::size_t(v.width) * v.height * 4) v.texture = upload_rgba(rgba, v.width, v.height);
        else std::fprintf(stderr, "machine_shell: the %s view's photograph did not decode\n", v.name.c_str());
    }
    SDL_AudioSpec spec{SDL_AUDIO_F32, 2, int(b.bench.rate)};
    w.audio = SDL_OpenAudioDeviceStream(SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK, &spec, nullptr, nullptr);
    if (w.audio) SDL_ResumeAudioStreamDevice(w.audio);
    else std::fprintf(stderr, "machine_shell: no sound card: %s\n", SDL_GetError());
    Shell sh;
    sh.b = &b; sh.d = &d; sh.w = &w;

    const int ahead = 4;
    std::uint64_t played = 0;
    bool running = true;
    const auto t0 = std::chrono::steady_clock::now();
    TabRects tabs;
    while (running) {
        const double now = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        int ww = 0, wh = 0;
        SDL_GetWindowSizeInPixels(w.window, &ww, &wh);
        const float unit = SDL_GetWindowPixelDensity(w.window);   // pixels per window point
        const DocView& view = shown_view(ui);
        const Fit f = fit(view, ww, wh, unit, 44 * unit, &ui.scrolled[view.identity]);
        const DocNode* padded = node_of(ui.doc, ui.pad);
        const auto pad = padded && padded->view == view.name ? pad_buttons(*padded, view) : std::vector<PadButton>{};
        // pointer positions arrive in window points; the view and the bar are laid out in pixels
        auto to_view = [&](float mx, float my) {
            return std::make_pair((mx * unit - f.x) / f.scale, (my * unit - f.y) / f.scale);
        };
        auto pad_at = [&](float vx, float vy) -> const PadButton* {
            for (const auto& p : pad) if (vx >= p.x0 && vx <= p.x1 && vy >= p.y0 && vy <= p.y1) return &p;
            return nullptr;
        };
        auto tab_at = [&](float mx, float my) -> std::string {
            for (const auto& [id, r] : tabs)
                if (mx * unit >= r[0] && mx * unit <= r[2] && my * unit >= r[1] && my * unit <= r[3]) return id;
            return {};
        };
        SDL_Event e;
        while (SDL_PollEvent(&e)) {
            if (e.type == SDL_EVENT_QUIT) running = false;
            else if (e.type == SDL_EVENT_MOUSE_MOTION) {
                const auto [vx, vy] = to_view(e.motion.x, e.motion.y);
                const DocNode* n = pad_at(vx, vy) ? nullptr : route_at(ui, view, vx, vy);
                ui.hover = n ? n->id : std::string();
                if (!ui.drag.empty()) {
                    // a drag up turns a knob on, a detent each 6 points
                    const int steps = int((ui.drag_y - e.motion.y) / 6);
                    if (steps) {
                        ui.drag_y -= steps * 6.0f;
                        if (const DocNode* dn = node_of(ui.doc, ui.drag)) issue_on(ui, sh, *dn, steps, false, now);
                    }
                }
            } else if (e.type == SDL_EVENT_MOUSE_BUTTON_DOWN && e.button.button == SDL_BUTTON_LEFT) {
                const auto [vx, vy] = to_view(e.button.x, e.button.y);
                if (const PadButton* p = pad_at(vx, vy)) {
                    // a pad button turns once, then again every 90 ms after the first 400 while held
                    if (const DocNode* pn = node_of(ui.doc, ui.pad)) issue_on(ui, sh, *pn, p->delta, false, now);
                    ui.held = p->delta;
                    ui.next_repeat = now + 0.4;
                    ui.pressed.clear();
                    continue;
                }
                const std::string t = tab_at(e.button.x, e.button.y);
                if (!t.empty()) { ui.pressed = "tab:" + t; continue; }
                const DocNode* n = route_at(ui, view, vx, vy);
                ui.pressed = n ? n->id : std::string();
                if (n && n->type == "adjust" && ui.drag.empty()) { ui.drag = n->id; ui.drag_y = e.button.y; }
            } else if (e.type == SDL_EVENT_MOUSE_BUTTON_UP && e.button.button == SDL_BUTTON_LEFT) {
                ui.drag.clear();
                if (ui.held) { ui.held = 0; continue; }
                const auto [vx, vy] = to_view(e.button.x, e.button.y);
                const std::string t = tab_at(e.button.x, e.button.y);
                if (t == "#title") { if (ui.pressed == "tab:" + t) ui.diagnostics = !ui.diagnostics; continue; }
                if (!t.empty()) { if (ui.pressed == "tab:" + t) show(ui, sh, t, now); continue; }
                const DocNode* n = route_at(ui, view, vx, vy);
                if ((n ? n->id : std::string()) == ui.pressed) click(ui, sh, n, now);
            } else if (e.type == SDL_EVENT_MOUSE_WHEEL) {
                const DocNode* n = node_of(ui.doc, ui.hover);
                if (n && (n->type == "adjust" || n->type == "select")) {
                    const bool shift = (SDL_GetModState() & SDL_KMOD_SHIFT) != 0;
                    issue_on(ui, sh, *n, (e.wheel.y > 0 ? 1 : -1) * (shift ? 10 : 1), false, now);
                } else if (view.scroll) {
                    ui.scrolled[view.identity] -= 60.0f * unit * e.wheel.y / f.scale;   // clamped by fit
                }
            } else if (e.type == SDL_EVENT_KEY_DOWN) {
                const bool shift = (e.key.mod & SDL_KMOD_SHIFT) != 0;
                if (e.key.key == SDLK_ESCAPE) ui.pad.clear();
                else if (e.key.key == SDLK_GRAVE) ui.diagnostics = !ui.diagnostics;
                else if (e.key.key == SDLK_TAB) {
                    const auto order = focus_order(ui);
                    const auto it = std::find(order.begin(), order.end(), ui.focus);
                    const std::ptrdiff_t count = std::ptrdiff_t(order.size());
                    std::ptrdiff_t k = it == order.end() ? -1 : it - order.begin();
                    k = shift ? (k <= 0 ? count - 1 : k - 1) : (k + 1) % count;
                    ui.focus = order[std::size_t(k)];
                } else {
                    const int delta = e.key.key == SDLK_UP || e.key.key == SDLK_RIGHT ? 1
                                      : e.key.key == SDLK_DOWN || e.key.key == SDLK_LEFT ? -1 : 0;
                    const DocNode* n = node_of(ui.doc, ui.focus);
                    if (delta && n && (n->type == "adjust" || n->type == "select"))
                        issue_on(ui, sh, *n, delta * (shift ? 10 : 1), false, now);
                    else if (e.key.key == SDLK_RETURN || e.key.key == SDLK_SPACE) {
                        bool tab = false;
                        for (const auto& v : ui.doc.views) if (v.identity == ui.focus) tab = true;
                        if (tab) show(ui, sh, ui.focus, now);
                        else click(ui, sh, n, now);
                    }
                }
            } else if (e.type == SDL_EVENT_DROP_FILE && e.drop.data) {
                // a dropped file goes to the drive under the pointer, else the first drive
                const DocNode* n = node_of(ui.doc, ui.hover);
                const std::string placement =
                    n && n->type == "load" ? n->owner : (d.drives.empty() ? std::string() : d.drives.begin()->first);
                say(ui, load_file(b, d, placement, e.drop.data), now);
                load_action(ui, sh, placement, e.drop.data, now);
            }
        }
        if (ui.held && now >= ui.next_repeat) {
            if (const DocNode* pn = node_of(ui.doc, ui.pad)) issue_on(ui, sh, *pn, ui.held, false, now);
            ui.next_repeat = now + 0.09;
        }
        // files the dialog chose: into their drive, as a load action
        std::vector<std::pair<std::string, std::string>> chosen;
        {
            std::lock_guard<std::mutex> hold(sh.chosen_lock);
            chosen.swap(sh.chosen);
        }
        for (const auto& [drive, path] : chosen)
            if (const DocNode* dn = node_of(ui.doc, drive)) {
                say(ui, load_file(b, d, dn->owner, path), now);
                load_action(ui, sh, dn->owner, path, now);
            }
        // run the bench as far ahead of the sound card as `ahead` frames
        const int queued = w.audio ? SDL_GetAudioStreamQueued(w.audio) / int(2 * sizeof(float) * S) : 0;
        while (b.frame < played + ahead && (w.audio ? queued + (b.frame - played) < std::uint64_t(ahead) + 1 : true))
            if (!feed_silence(b)) break;
        step_bench(b);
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
        // what the bench shows: each speaker cone's travel, from its machine's field
        for (const auto& s : ui.doc.shaders)
            if (s.role == "driver") {
                const auto slash = s.destination.find('/');
                double v = 0;
                if (read_setting(b, s.destination.substr(0, slash), s.destination.substr(slash + 1), v))
                    ui.live[s.destination] = v;
            }
        {
            char t[200];
            std::snprintf(t, sizeof t, "%zu machines \xC2\xB7 laws %.0f%% of real time \xC2\xB7 %d frames queued for the sound card",
                          b.bench.machines.size(), now > 0 ? 100.0 * double(played) * double(S) / b.bench.rate / now : 0.0,
                          queued);
            ui.diagnostic = t;
        }
        glViewport(0, 0, ww, wh);
        glClearColor(PAGE[0], PAGE[1], PAGE[2], 1);
        glClear(GL_COLOR_BUFFER_BIT);
        glMatrixMode(GL_PROJECTION);
        glLoadIdentity();
        glOrtho(0, ww, wh, 0, -1, 1);
        glMatrixMode(GL_MODELVIEW);
        glLoadIdentity();
        glEnable(GL_BLEND);
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
        glTexEnvi(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, GL_MODULATE);
        draw_view(ui, view, f, pad);
        track_zoom(ui, now);
        draw_zoom(ui, view, ww, wh, unit);
        tabs = draw_bar(ui, ww, unit, now);
        if (ui.diagnostics) draw_diagnostics(ui, ww, wh, unit, now);
        SDL_GL_SwapWindow(w.window);
    }
    if (w.audio) SDL_DestroyAudioStream(w.audio);
    SDL_GL_DestroyContext(w.gl);
    SDL_DestroyWindow(w.window);
    SDL_Quit();
    nodus_headless_destroy(b.graph);
    for (const auto h : b.made.primed) nodus_tensor_destroy(h);
    for (const auto& u : b.united)
        for (const auto h : u.made.primed) nodus_tensor_destroy(h);
    return 0;
}
