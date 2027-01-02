// The game's shell: a system-access proxy and nothing else (nodus/include/nodus_shell_contract.h).
//
// The house is a Nodus canvas file, written once by nodus_house_build and carried by the game from then on. The shell
// loads it, lets the graph run on Nodus's own clock (nodus_headless_run_start), and moves bytes between the operating
// system and the canvas ports the house declares:
//
//   shell.input         IN   the keyboard, the mouse and two gamepads, once a frame (NodusShellInput)
//   shell.display_info  IN   the window: drawable size, focus, visibility, refresh (NodusShellDisplayInfo)
//   shell.clock         IN   the wall clock, once a frame (NodusShellClock)
//   shell.gpu           IN   the adapter the shell opened, once (NodusShellGpu)
//   shell.display       OUT  8-byte handles of U8 [h, w, 4] RGBA tensors: the newest is presented, every one pulled
//                            is destroyed (a handle the shell pulled is the shell's)
//   shell.pointer       OUT  optional centered pointer color for the captured system pointer
//   shell.audio         OUT  8-byte handles of F32 [frames, 2] tensors (left, right interleaved), 48000 Hz: each is played
//                            in order and destroyed. The sound card's queue is kept to a few blocks: a block that would
//                            lengthen it past that is dropped, as the old shell kept the bench only a few frames ahead.
//   shell.link          OUT  whether the house a device peer shows is connected: while it is not, the last picture stays
//                            up, dimmed, with a note, and no input is offered; the peer's streams reconnect by themselves
//   shell.timing        IN   declared by no house today: skipped, as the contract says of a port nobody declared
//   the exec rows       the system calls the host declares (NODUS_EXEC_ROWS): the HDR still save, whose program the
//                       Nodus build makes (nodus_still_save). The row starts the program; the shell only declares it.
//
// The shell never steps the graph, never waits on it, never reads or writes a machine and holds no scene, no
// simulation and no row. It puts input on ports, takes output off ports and presents the frame it is given; until a
// new frame arrives it shows the last one.
//
// usage: studio_shell [--game=<canvas file>] [--hz=<graph tick rate>]
//   the canvas defaults to <folder of the executable>/game/studio-house.canvas; the rate to 60.
#include "nodus_headless_abi.h"
#include "nodus_shell_contract.h"
#include "nodus_video_frame_key.h"
#include "house/video_profile.h"
#include "common/tensors/abstraction/tensor_abi.h"
#include "house/hdr_board.h"
#include "stb_easy_font.h"

#include <SDL3/SDL.h>
#include <SDL3/SDL_opengl.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <system_error>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace fs = std::filesystem;

namespace {

int fail(const std::string& what) {
    std::fprintf(stderr, "studio_shell: %s\n", what.c_str());
    return 1;
}

void set_process_environment(const char* name, const std::string& value) {
#if defined(_WIN32)
    SetEnvironmentVariableA(name, value.c_str());
#else
    setenv(name, value.c_str(), 1);
#endif
}

fs::path executable_folder() {
    const char* base = SDL_GetBasePath();
    return base ? fs::path(base) : fs::current_path();
}

// A port of the contract and the canvas of the tree that declares it (null canvas when nobody declared it).
struct Port {
    const char* name;
    NodusHeadlessGraph* canvas = nullptr;
};

// The window's frame as the texture the shell last presented.
struct Screen {
    GLuint texture = 0;
    int width = 0, height = 0;
};

void upload(Screen& screen, const std::vector<std::uint8_t>& rgba, int width, int height) {
    if (!screen.texture) glGenTextures(1, &screen.texture);
    glBindTexture(GL_TEXTURE_2D, screen.texture);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, width, height, 0, GL_RGBA, GL_UNSIGNED_BYTE, rgba.data());
    screen.width = width;
    screen.height = height;
}

// Takes every frame waiting on the display port; the newest is uploaded, each handle taken is destroyed.
std::uint64_t take_frames(const Port& display, Screen& screen) {
    if (!display.canvas) return 0;
    std::uint64_t newest = 0, handle = 0;
    std::size_t written = 0;
    while (nodus_headless_canvas_port_consume(display.canvas, display.name, &handle, sizeof(handle), &written)) {
        if (written != sizeof(handle) || !handle) continue;
        if (newest) nodus_tensor_destroy(newest);
        newest = handle;
        handle = 0;
    }
    if (!newest) return 0;
    std::uint64_t timing_key = 0;
    NodusTensorDesc desc{};
    if (nodus_tensor_describe(newest, &desc) == NODUS_OK && desc.dtype == NODUS_DTYPE_U8 && desc.rank == 3 &&
        desc.shape[0] && desc.shape[1] && desc.shape[2] == 4) {
        std::vector<std::uint8_t> rgba(std::size_t(desc.total_bytes));
        if (nodus_tensor_read(newest, 0, rgba.data(), rgba.size()) == std::int64_t(rgba.size())) {
            if (nodus::video_profile::enabled()) {
                timing_key = nodus::video_profile::frame_key(rgba,int(desc.shape[1]),int(desc.shape[0]));
                nodus::video_profile::mark("head_take",timing_key,newest);
            }
            upload(screen, rgba, int(desc.shape[1]), int(desc.shape[0]));
        }
    }
    nodus_tensor_destroy(newest);
    return timing_key;
}

// The sound card: one playback stream in the contract's format.
struct Sound {
    SDL_AudioStream* stream = nullptr;
};

// The longest the card's queue may grow: a tenth of a second (the old shell held the card four blocks ahead).
constexpr int kMaxQueuedBytes = int(nodus_shell_audio_rate_hz / 10) * 2 * int(sizeof(float));

// Takes every block waiting on the audio port and plays it in order; a block that would grow the card's queue past the
// bound, or any block when there is no card, is dropped. Each handle taken is destroyed.
void play_blocks(const Port& audio, Sound& sound) {
    if (!audio.canvas) return;
    std::uint64_t handle = 0;
    std::size_t written = 0;
    std::vector<float> samples;
    while (nodus_headless_canvas_port_consume(audio.canvas, audio.name, &handle, sizeof(handle), &written)) {
        if (written != sizeof(handle) || !handle) continue;
        NodusTensorDesc desc{};
        if (sound.stream && nodus_tensor_describe(handle, &desc) == NODUS_OK && desc.dtype == NODUS_DTYPE_F32 &&
            desc.rank == 2 && desc.shape[0] && desc.shape[1] == nodus_shell_audio_channels &&
            SDL_GetAudioStreamQueued(sound.stream) < kMaxQueuedBytes) {
            samples.resize(std::size_t(desc.total_bytes / sizeof(float)));
            if (nodus_tensor_read(handle, 0, samples.data(), samples.size() * sizeof(float)) ==
                std::int64_t(samples.size() * sizeof(float)))
                SDL_PutAudioStreamData(sound.stream, samples.data(), int(samples.size() * sizeof(float)));
        }
        nodus_tensor_destroy(handle);
        handle = 0;
    }
}

void present(const Screen& screen, int window_width, int window_height) {
    glViewport(0, 0, window_width, window_height);
    glClearColor(0.f, 0.f, 0.f, 1.f);
    glClear(GL_COLOR_BUFFER_BIT);
    if (!screen.texture || !screen.width || !screen.height || !window_width || !window_height) return;
    // the frame fills the window as far as its own proportions allow
    const float fit = std::min(float(window_width) / float(screen.width), float(window_height) / float(screen.height));
    const float sx = fit * float(screen.width) / float(window_width), sy = fit * float(screen.height) / float(window_height);
    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();
    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();
    glEnable(GL_TEXTURE_2D);
    glBindTexture(GL_TEXTURE_2D, screen.texture);
    glColor4f(1.f, 1.f, 1.f, 1.f);
    glBegin(GL_QUADS);
    glTexCoord2f(0.f, 0.f); glVertex2f(-sx, sy);
    glTexCoord2f(1.f, 0.f); glVertex2f(sx, sy);
    glTexCoord2f(1.f, 1.f); glVertex2f(sx, -sy);
    glTexCoord2f(0.f, 1.f); glVertex2f(-sx, -sy);
    glEnd();
    glDisable(GL_TEXTURE_2D);
}

// Present the graph's pointer color as a small dot. No targeting or interaction state is determined here.
void present_pointer(const NodusShellPointer& pointer) {
    if (!pointer.rgba[3]) return;
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    glEnable(GL_POINT_SMOOTH);
    glPointSize(5.f);
    glColor4ubv(pointer.rgba);
    glBegin(GL_POINTS);
    glVertex2f(0.f, 0.f);
    glEnd();
    glDisable(GL_POINT_SMOOTH);
    glDisable(GL_BLEND);
}

// The last picture dimmed, with a line saying why it stands still.
void present_waiting(const char* text, int window_width, int window_height) {
    if (!window_width || !window_height) return;
    static float quads[4096 * 4];
    unsigned char white[4] = {235, 240, 245, 255};
    std::string line = text;
    const int count = stb_easy_font_print(0.f, 0.f, line.data(), white, quads, sizeof(quads));
    const float scale = std::max(1.f, float(window_height) / 240.f);
    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();
    glOrtho(0., window_width, window_height, 0., -1., 1.);
    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    glColor4f(0.f, 0.f, 0.f, 0.55f);
    glRectf(0.f, 0.f, float(window_width), float(window_height));
    glDisable(GL_BLEND);
    glTranslatef((float(window_width) - scale * float(stb_easy_font_width(line.data()))) * .5f, float(window_height) * .5f - scale * 4.f, 0.f);
    glScalef(scale, scale, 1.f);
    glEnableClientState(GL_VERTEX_ARRAY);
    glEnableClientState(GL_COLOR_ARRAY);
    glVertexPointer(3, GL_FLOAT, 16, quads);
    glColorPointer(4, GL_UNSIGNED_BYTE, 16, reinterpret_cast<const unsigned char*>(quads) + 12);
    glDrawArrays(GL_QUADS, 0, count * 4);
    glDisableClientState(GL_COLOR_ARRAY);
    glDisableClientState(GL_VERTEX_ARRAY);
    glLoadIdentity();
}

double axis_of(SDL_Gamepad* pad, SDL_GamepadAxis axis) {
    return std::clamp(double(SDL_GetGamepadAxis(pad, axis)) / 32767.0, -1.0, 1.0);
}

// The first two gamepads the system has, kept open.
struct Pads {
    SDL_Gamepad* open[2]{};
    SDL_JoystickID id[2]{};
    void refresh() {
        int count = 0;
        SDL_JoystickID* ids = SDL_GetGamepads(&count);
        for (int slot = 0; slot < 2; ++slot) {
            if (open[slot] && !SDL_GamepadConnected(open[slot])) { SDL_CloseGamepad(open[slot]); open[slot] = nullptr; }
        }
        for (int i = 0; ids && i < count; ++i) {
            bool held = false;
            for (int slot = 0; slot < 2; ++slot) held = held || (open[slot] && id[slot] == ids[i]);
            if (held) continue;
            for (int slot = 0; slot < 2; ++slot)
                if (!open[slot]) { open[slot] = SDL_OpenGamepad(ids[i]); id[slot] = ids[i]; break; }
        }
        SDL_free(ids);
    }
    void close() {
        for (auto*& pad : open) { if (pad) SDL_CloseGamepad(pad); pad = nullptr; }
    }
};

}  // namespace

int main(int argc, char** argv) {
    fs::path canvas_file = executable_folder() / "game" / "studio-house.canvas";
    double hz = 60.0;
    for (int k = 1; k < argc; ++k) {
        const std::string a = argv[k];
        if (a.rfind("--game=", 0) == 0) canvas_file = fs::path(a.substr(7));
        else if (a.rfind("--hz=", 0) == 0) hz = std::atof(a.c_str() + 5);
        else return fail("usage: studio_shell [--game=<canvas file>] [--hz=<graph tick rate>]");
    }
    if (!(hz > 0.0)) return fail("the tick rate must be positive");
    // First use: the canvas is written by nodus_house_build, not by the shell.
    std::error_code error;
    if (!fs::is_regular_file(canvas_file, error))
        return fail("there is no house canvas at " + canvas_file.string() +
                    ". The canvas is written by nodus_house_build (nodus/tools/house_build); the shell does not make one.");

    // ---- the system calls the host declares: the exec rows -------------------------------------------------------
    // The HDR still save: its program, the folder it saves into, and the roots exec rows may not work in. The
    // declaration is the one hdr_board.h defines; the rows are registered before the canvas that names them loads.
    const fs::path install = executable_folder();
    const fs::path stills = install / "stills";
    fs::create_directories(stills, error);
    const fs::path program = install / ("nodus_still_save"
#if defined(_WIN32)
                                        ".exe"
#endif
    );
    const fs::path declared = canvas_file.parent_path() / "exec-rows.txt";
    if (fs::is_regular_file(program, error)) {
        std::ofstream out(declared, std::ios::binary | std::ios::trunc);
        out << studio::machines::still_save_declaration(program.generic_string(), stills.generic_string());
        out.close();
        if (!out) return fail("cannot write the exec row declaration " + declared.string());
        // Nodus (nodus_headless.dll, loaded at the shell's first Nodus call) registers the rows its host declared
        // in NODUS_EXEC_ROWS when it loads, so the declaration is in place before then.
        set_process_environment("NODUS_EXEC_ROWS", declared.string());
        set_process_environment("NODUS_EXEC_CORE_ROOTS", canvas_file.parent_path().string());
        set_process_environment("NODUS_EXEC_WORK_ROOTS", stills.string());
    } else {
        std::fprintf(stderr, "studio_shell: %s is missing: the HDR still save row (%s) is not declared\n",
                     program.string().c_str(), studio::machines::still_save_row);
    }

    // ---- the house ---------------------------------------------------------------------------------------------
    NodusHeadlessGraph* house = nodus_headless_create();
    if (!house) return fail("cannot create a graph");
    // Optional system diagnostics belong to the runtime. The shell supplies the file and launch
    // identity before loading, and reports whether it left normally; it never reads live graph tables.
    bool graph_report = false;
    if (const char* path = std::getenv("HOUSE_RUN_GRAPH"); path && *path) {
        graph_report = nodus_headless_graph_report_begin(house, path, std::getenv("HOUSE_RUN_ID"),
                                                       std::getenv("HOUSE_RUN_LABEL")) != 0;
        if (!graph_report) std::fprintf(stderr, "studio_shell: cannot start graph report for %s\n", path);
    }
    if (!nodus_headless_load_file(house, canvas_file.string().c_str())) {
        nodus_headless_destroy(house);
        return fail("cannot load " + canvas_file.string());
    }

    // The contract's ports wherever the tree declares them. Found before the clock starts: finding a port hands out
    // the nested canvases, which is done at a quiescent boundary.
    Port input{nodus_shell_input}, display_info{nodus_shell_display_info}, display{nodus_shell_display},
        clock{nodus_shell_clock}, gpu{nodus_shell_gpu}, timing{nodus_shell_timing}, audio{nodus_shell_audio},
        focus{nodus_shell_keyboard_focus},pointer{nodus_shell_pointer},wheel{nodus_shell_wheel},input_v2{nodus_shell_input_v2},link{nodus_shell_link};
    for (Port* p : {&input, &display_info, &display, &clock, &gpu, &timing, &audio, &pointer,&wheel,&input_v2,&link,&focus})
        p->canvas = nodus::shell::find_port(house, p->name);

    // ---- the window ----------------------------------------------------------------------------------------------
    if (!SDL_Init(SDL_INIT_VIDEO | SDL_INIT_GAMEPAD | SDL_INIT_AUDIO)) {
        nodus_headless_destroy(house);
        return fail(SDL_GetError());
    }
    SDL_Window* window = SDL_CreateWindow("Studio", 1280, 720,
                                          SDL_WINDOW_OPENGL | SDL_WINDOW_RESIZABLE | SDL_WINDOW_HIGH_PIXEL_DENSITY);
    if (!window) { const int r = fail(SDL_GetError()); nodus_headless_destroy(house); SDL_Quit(); return r; }
    SDL_GLContext gl = SDL_GL_CreateContext(window);
    if (!gl) { const int r = fail(SDL_GetError()); SDL_DestroyWindow(window); nodus_headless_destroy(house); SDL_Quit(); return r; }
    SDL_GL_SetSwapInterval(1);

    // The adapter the shell opened, offered once.
    bool gpu_sent = !gpu.canvas;
    NodusShellGpu adapter{};
    if (const auto* name = reinterpret_cast<const char*>(glGetString(GL_RENDERER)))
        std::snprintf(adapter.adapter, sizeof(adapter.adapter), "%s", name);

    // The graph ticks itself from here; the shell only puts input on ports and takes output off them.
    if (!nodus_headless_run_start(house, hz)) {
        SDL_GL_DestroyContext(gl);
        SDL_DestroyWindow(window);
        nodus_headless_destroy(house);
        SDL_Quit();
        return fail("the graph would not start its clock");
    }

    // The sound card, only when the house declared the audio port.
    Sound sound;
    if (audio.canvas) {
        const SDL_AudioSpec spec{SDL_AUDIO_F32, int(nodus_shell_audio_channels), int(nodus_shell_audio_rate_hz)};
        sound.stream = SDL_OpenAudioDeviceStream(SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK, &spec, nullptr, nullptr);
        if (sound.stream) SDL_ResumeAudioStreamDevice(sound.stream);
        else std::fprintf(stderr, "studio_shell: no sound card: %s\n", SDL_GetError());
    }

    Screen screen;
    NodusShellPointer pointer_color{};
    Pads pads;
    double mouse_dx = 0.0, mouse_dy = 0.0, wheel_y=0.0;
    std::uint64_t mouse_presses[5]{};
    std::uint64_t key_downs[8]{};                     // keys pressed since the last sample, held or not
    const auto input_period = std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double>(1.0 / hz));
    auto next_input = std::chrono::steady_clock::now();
    bool captured = false, quit = false;
    std::int32_t connected = link.canvas ? 0 : 1;   // a house in this program is always there
    bool was_connected = false;                     // it has been, so it is expected back
    const auto title = [&] { SDL_SetWindowTitle(window, connected ? "Studio" : was_connected ? "Studio - the house is restarting" : "Studio - waiting for the house"); };
    if (!connected) title();
    const auto start = std::chrono::steady_clock::now();
    bool application_focus=false;
    const auto input_trace=[] { return SDL_getenv("NODUS_HOUSE_PHOTO_TRACE")!=nullptr; }();
    const auto pointer_state=[&](const char* cause) {
        if(input_trace) SDL_Log("[pointer] %s focus=%d captured=%d relative=%d grab=%d visible=%d",cause,
            int(application_focus),int(captured),int(SDL_GetWindowRelativeMouseMode(window)),
            int(SDL_GetWindowMouseGrab(window)),int(SDL_CursorVisible()));
    };
    const auto release_pointer=[&] {
        if (captured) SDL_SetWindowRelativeMouseMode(window,false);
        captured=false;
        mouse_dx=mouse_dy=wheel_y=0.;
        std::fill(std::begin(mouse_presses),std::end(mouse_presses),0);
        std::fill(std::begin(key_downs),std::end(key_downs),0);
    };
    while (!quit) {
        if (focus.canvas) {
            std::int32_t owned{};
            std::size_t bytes{};
            while (nodus_headless_canvas_port_consume(focus.canvas,focus.name,&owned,sizeof(owned),&bytes)) {
                if (bytes!=sizeof(owned)) continue;
                if (application_focus && !owned) release_pointer();
                application_focus=owned!=0;
                pointer_state(owned ? "terminal" : "room");
            }
        }
        SDL_Event e;
        while (SDL_PollEvent(&e)) {
            if (e.type == SDL_EVENT_KEY_DOWN && int(e.key.scancode) < 512) key_downs[e.key.scancode >> 6] |= std::uint64_t(1) << (e.key.scancode & 63);
            if (e.type == SDL_EVENT_QUIT || e.type == SDL_EVENT_WINDOW_CLOSE_REQUESTED) quit = true;
            else if (e.type == SDL_EVENT_MOUSE_MOTION && captured) { mouse_dx += e.motion.xrel; mouse_dy += e.motion.yrel; }
            else if (e.type == SDL_EVENT_MOUSE_WHEEL && captured)
                wheel_y+=(e.wheel.direction==SDL_MOUSEWHEEL_FLIPPED?-1.:1.)*e.wheel.y;
            else if (e.type == SDL_EVENT_MOUSE_BUTTON_DOWN && !captured) {
                captured = SDL_SetWindowRelativeMouseMode(window, true);
                pointer_state("click");
            } else if (captured && e.type==SDL_EVENT_MOUSE_BUTTON_DOWN && e.button.button>=1 && e.button.button<=5) {
                ++mouse_presses[e.button.button-1];
            } else if (e.type == SDL_EVENT_KEY_DOWN && e.key.scancode == SDL_SCANCODE_ESCAPE && captured && !application_focus) {
                release_pointer();
            } else if (application_focus && captured && e.type==SDL_EVENT_KEY_DOWN &&
                       e.key.scancode==SDL_SCANCODE_Q && (e.key.mod&SDL_KMOD_CTRL)) {
                // The peer still gets the full key sample. Return the pointer
                // immediately, even when the peer is waiting for a full cable.
                const auto ctrl=(e.key.mod&SDL_KMOD_LCTRL) ? SDL_SCANCODE_LCTRL : SDL_SCANCODE_RCTRL;
                key_downs[ctrl>>6]|=std::uint64_t(1)<<(ctrl&63);
                SDL_SetWindowRelativeMouseMode(window,false);
                captured=false;
                pointer_state("Ctrl+Q");
            } else if (e.type == SDL_EVENT_WINDOW_FOCUS_LOST) {
                release_pointer();
                pointer_state("blur");
            } else if (e.type == SDL_EVENT_GAMEPAD_ADDED || e.type == SDL_EVENT_GAMEPAD_REMOVED) pads.refresh();
        }
        if (link.canvas) {
            std::int32_t now = 0;
            std::size_t written = 0;
            while (nodus_headless_canvas_port_consume(link.canvas, link.name, &now, sizeof(now), &written)) {
                if (written != sizeof(now) || now == connected) continue;
                if (!now) { release_pointer(); application_focus=false; }
                connected = now;
                was_connected = was_connected || connected;
                title();
            }
            if (!connected) {   // what the hands do meanwhile is for nobody: it must not arrive all at once later
                mouse_dx = mouse_dy = wheel_y = 0.;
                std::fill(std::begin(mouse_presses), std::end(mouse_presses), 0);
                std::fill(std::begin(key_downs), std::end(key_downs), 0);
            }
        }
        if(wheel.canvas && wheel_y!=0. && nodus_headless_canvas_port_publish(wheel.canvas,wheel.name,&wheel_y,sizeof(wheel_y)))
            wheel_y=0.;
        if (!pads.open[0] && !pads.open[1]) pads.refresh();

        // shell.input: what the devices are now, once a tick however fast the screen refreshes: motion, presses and keys
        // since the last sample go with the record the port accepts.
        const auto input_now = std::chrono::steady_clock::now();
        if (connected && (input.canvas || input_v2.canvas) && input_now >= next_input) {
            next_input = std::max(next_input + input_period, input_now - input_period);
            NodusShellInput record{};
            int key_count = 0;
            const bool* held = SDL_GetKeyboardState(&key_count);
            for (int scancode = 0; held && scancode < std::min(key_count, 512); ++scancode)
                if (held[scancode]) record.keys[scancode >> 6] |= std::uint64_t(1) << (scancode & 63);
            for (int word = 0; word < 8; ++word) record.keys[word] |= key_downs[word];
            record.mouse_dx = mouse_dx;
            record.mouse_dy = mouse_dy;
            record.mouse_captured = !captured ? 0.0 : (SDL_GetMouseState(nullptr,nullptr)&SDL_BUTTON_LMASK)
                                     ? nodus::shell::captured_with_primary : 1.0;
            for (int slot = 0; slot < 2; ++slot) {
                SDL_Gamepad* pad = pads.open[slot];
                if (!pad) continue;
                auto& out = record.pads[slot];
                out.present = 1.0;
                out.left_x = axis_of(pad, SDL_GAMEPAD_AXIS_LEFTX);
                out.left_y = axis_of(pad, SDL_GAMEPAD_AXIS_LEFTY);
                out.right_x = axis_of(pad, SDL_GAMEPAD_AXIS_RIGHTX);
                out.right_y = axis_of(pad, SDL_GAMEPAD_AXIS_RIGHTY);
                out.left_trigger = std::clamp(axis_of(pad, SDL_GAMEPAD_AXIS_LEFT_TRIGGER), 0.0, 1.0);
                out.right_trigger = std::clamp(axis_of(pad, SDL_GAMEPAD_AXIS_RIGHT_TRIGGER), 0.0, 1.0);
                std::uint64_t buttons = 0;
                for (int b = 0; b < SDL_GAMEPAD_BUTTON_COUNT && b < 53; ++b)
                    if (SDL_GetGamepadButton(pad, SDL_GamepadButton(b))) buttons |= std::uint64_t(1) << b;
                out.buttons = double(buttons);
            }
            bool accepted=false;
            if(input_v2.canvas) {
                NodusShellInputV2 sample{record,{}};
                std::copy(std::begin(mouse_presses),std::end(mouse_presses),sample.mouse_presses);
                accepted=nodus_headless_canvas_port_publish(input_v2.canvas,input_v2.name,&sample,sizeof(sample))!=0;
            } else accepted=nodus_headless_canvas_port_publish(input.canvas,input.name,&record,sizeof(record))!=0;
            if(accepted) {
                mouse_dx=mouse_dy=0.;
                std::fill(std::begin(mouse_presses),std::end(mouse_presses),0);
                std::fill(std::begin(key_downs),std::end(key_downs),0);
            }
        }

        // shell.display_info
        int width = 0, height = 0;
        SDL_GetWindowSizeInPixels(window, &width, &height);
        if (display_info.canvas) {
            NodusShellDisplayInfo info{};
            const auto flags = SDL_GetWindowFlags(window);
            info.width = std::uint32_t(width);
            info.height = std::uint32_t(height);
            info.focused = (flags & SDL_WINDOW_INPUT_FOCUS) ? 1u : 0u;
            info.visible = (flags & (SDL_WINDOW_MINIMIZED | SDL_WINDOW_HIDDEN)) ? 0u : 1u;
            if (const auto* mode = SDL_GetCurrentDisplayMode(SDL_GetDisplayForWindow(window))) info.refresh_hz = mode->refresh_rate;
            nodus_headless_canvas_port_publish(display_info.canvas, display_info.name, &info, sizeof(info));
        }

        // shell.clock
        if (clock.canvas) {
            NodusShellClock now{};
            now.unix_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
            now.monotonic_ns = std::uint64_t(
                std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count());
            nodus_headless_canvas_port_publish(clock.canvas, clock.name, &now, sizeof(now));
        }

        // shell.gpu, once
        if (!gpu_sent) gpu_sent = nodus_headless_canvas_port_publish(gpu.canvas, gpu.name, &adapter, sizeof(adapter)) != 0;

        // shell.audio: the blocks the graph made, played in order
        play_blocks(audio, sound);

        // shell.display: the newest frame, or the last one again
        const auto timing_key = take_frames(display, screen);
        present(screen, width, height);
        if (pointer.canvas) {
            NodusShellPointer latest{};
            std::size_t written{};
            while (nodus_headless_canvas_port_consume(pointer.canvas, pointer.name, &latest, sizeof(latest), &written))
                if (written==sizeof(latest)) pointer_color=latest;
            if (captured && screen.texture && connected) present_pointer(pointer_color);
        }
        if (!connected) present_waiting(was_connected ? "The house is restarting" : "Waiting for the house", width, height);
        if (SDL_GL_SwapWindow(window) && timing_key)
            nodus::video_profile::mark("head_present",timing_key);
    }

    // ---- leaving: the graph stops, the house is saved with its state, and everything is let go -------------------
    if (captured) SDL_SetWindowRelativeMouseMode(window, false);
    nodus_headless_run_stop(house);
    int code = 0;
    if (!nodus_headless_save_file(house, canvas_file.string().c_str())) code = fail("cannot save " + canvas_file.string());
    take_frames(display, screen);   // the frames left on the port are ours to destroy
    play_blocks(audio, sound);      // so are the sound blocks
    if (sound.stream) SDL_DestroyAudioStream(sound.stream);
    pads.close();
    if (screen.texture) glDeleteTextures(1, &screen.texture);
    SDL_GL_DestroyContext(gl);
    SDL_DestroyWindow(window);
    SDL_Quit();
    if (graph_report) nodus_headless_graph_report_finish(house, code == 0 ? 1 : 0);
    nodus_headless_destroy(house);
    return code;
}
