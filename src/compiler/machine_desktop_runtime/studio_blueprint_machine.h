#pragma once
#ifdef STUDIO_MACHINE_ROW
#error "Machine code cannot include studio_blueprint_machine.h: a machine reads its pins, its own table and the system calls it drives, never the shell."
#endif

#include "machines/blueprint_rows.h"
#include <deque>
#include "studio_property_scene.h"
#include "nodus_headless_abi.h"
#include "machines/video_switch.h"
#include "machines/phong_board.h"

#include <atomic>
#include <cstdint>
#include <fstream>
#include <mutex>
#include <span>

namespace studio {
struct VideoFrame {
    std::uint64_t sequence{};
    std::uint32_t texture{}, width{}, height{}, feed{};
};

// The Phong worker appends frames on its own thread; the panel, the house tick and the shell read and control it.
class VideoRecorder {
public:
    static constexpr int frame_rate = 25;
    explicit VideoRecorder(std::filesystem::path directory);
    ~VideoRecorder();
    bool control(std::string_view action,int steps);
    bool active() const { std::lock_guard hold(lock_); return raw_.is_open(); }
    bool encoding() const { std::lock_guard hold(lock_); return encoder_ != nullptr; }
    bool due() const { std::lock_guard hold(lock_); return active() && elapsed_*frame_rate+1.e-8>=frames_; }
    void advance(double dt) { std::lock_guard hold(lock_); if (active()) elapsed_+=dt; }
    void append(VideoFrame frame,std::span<const std::byte> rgba);
    void poll();
    std::filesystem::path output() const { std::lock_guard hold(lock_); return output_; }
    std::size_t frames() const { std::lock_guard hold(lock_); return frames_; }
    double codec_position() const { std::lock_guard hold(lock_); return mjpeg_ ? 1. : 0.; }
    std::string status() const;

private:
    mutable std::recursive_mutex lock_;
    bool start();
    bool stop();
    void finish(bool wait);
    std::filesystem::path directory_, take_, output_;
    std::ofstream raw_;
    SDL_Process* encoder_{};
    std::string state_;
    double elapsed_{};
    std::size_t frames_{};
    unsigned width_{}, height_{};
    bool mjpeg_{};
};

class VideoMatrix {
public:
    static constexpr int map_console_feed = 2, slime_feed = 3, max_sources = 4;
    static constexpr int shell_sink = 0, projector_sink = 1, tv_sink = 2;
    ~VideoMatrix();
    void boot(NodusHeadlessGraph* canvas, const std::array<NodusHeadlessGraph*,max_sources>& buffers,
              const std::array<int,max_sources>& holders, const std::array<int,max_sources>& rows,
              int slots, bool tv = false, bool dt_relay = false);
    bool publish(VideoFrame frame);
    void receive();
    void attach_projector(NodusHeadlessGraph* projector) { projector_ = projector; }
    void attach_map_console(NodusHeadlessGraph* map_console) { map_console_ = map_console; }
    bool map_dvi_seated() const;
    bool seat_map_dvi(bool seated);
    // The slime DVI cable: a direct wire from the DT mixer to the Phong board's DVI receiver.
    void attach_slime_dvi(NodusHeadlessGraph* tree, int wire, NodusHeadlessGraph* producer, const VideoMatrix& relay);
    int slime_input_contact() const { return slime_input_contact_; }
    int output_contact(int sink) const { return output_contacts_.at(sink); }
    // The Lab TV receiver board's pin its frames leave on, for the wire to the Phong board's Lab TV input.
    int tv_output_contact() const { return tv_output_contact_; }
    bool slime_dvi_seated() const;
    bool slime_routed() const { return slime_dvi_seated(); }
    void attach_vcr(NodusHeadlessGraph* rack,GP_CanvasEdgeDesc source,NodusHeadlessGraph* receiver,
                    int holder,int row,std::filesystem::path directory);
    bool seat_vcr_dvi(bool seated);
    VideoRecorder* recorder() const { return vcr_.get(); }
    // The VCR's DVI is plugged in and it is recording: the Phong worker reads back the slime frames it draws for it.
    bool vcr_recording() const { return vcr_ && vcr_connected_ && vcr_->active(); }
    bool seat_slime_dvi(bool seated);
    int selected(int sink) const { return int(status_.selection.at(sink)); }
    int sources() const { return sources_; }
    int map_input_contact() const { return map_input_contact_; }
    int sink_count() const { return sink_count_; }
    int source_positions(int sink) const { return sources_+(dt_relay_ || sink!=shell_sink); }
    bool needs_feed(int feed) const;
    void attach_tv(NodusHeadlessGraph* rack,int matrix_holder,int matrix_row,
                   NodusHeadlessGraph* receiver,int tv_holder,int tv_row);
    bool seat_tv_dvi(bool seated);
    bool select(int sink,int steps);
    std::string_view source_label(int sink) const;
    // The window's video leaves the house on this canvas port, a FIFO the window drains itself; the matrix never
    // collects the window's frames.
    // Where the window drains its video: the mixer's own shell_video port, or, once the Antenna Driver carries the
    // window wire, the transmitter's sdl_video port.
    const char* shell_port() const { return window_port_; }
    NodusHeadlessGraph* shell_canvas() const { return window_canvas_ ? window_canvas_ : canvas_; }
    void route_window(NodusHeadlessGraph* canvas,const char* port) { window_canvas_ = canvas; window_port_ = port; }
    bool retains(VideoFrame frame) const;
    // The routing the Phong draw reads, sent to the Phong board when it changes.
    studio::machines::PhongRouting routing() const;

private:
    void cable(studio::machines::VideoCableOrder order);
    NodusHeadlessGraph* canvas_{};
    NodusHeadlessGraph* projector_{};
    NodusHeadlessGraph* window_canvas_{};
    const char* window_port_{"shell_video"};
    int tv_output_contact_{-1};
    NodusHeadlessGraph* map_console_{};
    NodusHeadlessGraph* map_link_{};
    int map_wire_{-1};
    int sources_{2};
    int slime_input_contact_{-1};
    NodusHeadlessGraph* slime_rack_{};
    NodusHeadlessGraph* slime_producer_{};
    const VideoMatrix* slime_relay_{};
    int slime_wire_{-1};
    int map_input_contact_{-1};
    NodusHeadlessGraph* tv_rack_{}, *tv_{};
    GP_CanvasEdgeDesc tv_edge_{};
    bool tv_connected_{};
    NodusHeadlessGraph* vcr_rack_{}, *vcr_receiver_{};
    GP_CanvasEdgeDesc vcr_edge_{};
    std::atomic<bool> vcr_connected_{};
    std::unique_ptr<VideoRecorder> vcr_;
    std::uint64_t vcr_seen_{};
    bool registered_{}, dt_relay_{};
    int sink_count_{2};
    std::array<int,3> output_contacts_{};
    studio::machines::VideoSwitchStatus status_{};   // what the switch says on its status wire
    std::uint64_t slime_published_{}, slime_mixer_connected_after_{};
    friend class BlueprintMachine;
};

class BlueprintMachine {
public:
    struct Endpoint {
        NodusHeadlessGraph* canvas{};
        int holder{-1}, row{-1};
    };
    struct Spawn { std::string identity, room; Vec eye; bool local{}; };
    struct Card { std::string title, identity, room, drawing; std::vector<std::string> details; };

    explicit BlueprintMachine(std::string board);
    ~BlueprintMachine();
    const std::string& identity() const { return board_; }
    void boot(NodusHeadlessGraph* root, NodusHeadlessGraph* house, Endpoint source, Endpoint sink,
              const std::filesystem::path& folder, Endpoint video, const std::string& video_board,
              Endpoint buffer, int buffer_slots);
    // Returns the projector board's pin its frames leave on, for the wire to the Phong board's projector input.
    static int wire_live_projector(NodusHeadlessGraph* house,Endpoint compute,Endpoint matrix,
                                    Endpoint projector,VideoMatrix& router);
    static void wire_map_console(NodusHeadlessGraph* house,Endpoint map,Endpoint compute,Endpoint matrix,
                                 VideoMatrix& router);
    // boot() wires the circuits and returns. It does not step the graph, so the
    // map packet has not arrived when it returns: the map, the geometry and the
    // slide cross the fiber on the house's own frame ticks.
    // delivered() is true once all three have fully arrived. Until then
    // spawns(), map_identity() and collision() hold whatever the last map
    // packet delivered (empty before the first), and take_geometry() and
    // take_slide() return empty. Each of these six throws the transmitter's or
    // receiver's error once one is set; boot() used to throw it.
    bool delivered() const;
    const std::vector<Spawn>& spawns() const;
    const std::string& map_identity() const;
    const std::string& collision() const;
    std::vector<float> take_geometry();
    std::vector<uint8_t> take_slide();
    int channel() const;
    std::size_t reference() const;
    const Card& card() const { return cards_.at(reference()); }
    const std::vector<Card>& reference_cards() const { return cards_; }
    std::size_t card_count() const { return cards_.size(); }
    bool wall_enabled() const;
    const std::vector<uint8_t>& send_video(std::vector<uint8_t> pixels);
    void control(int command);
    // `frame` is the house's own tick for one frame; the new map revision crosses the fiber on it.
    void verify(std::ostream& receipt, const std::function<void()>& frame);
    void verify_video_buffer(std::ostream& receipt);

private:
    struct Transport;
    std::unique_ptr<Transport> packet_;
    std::string board_;
    std::vector<Card> cards_;
    NodusHeadlessGraph* root_{}, *canvas_{};
    int table_{-1};
    bool publisher_registered_{}, receiver_registered_{};
    bool video_tx_registered_{}, video_rx_registered_{};
    NodusHeadlessGraph* video_buffer_{};
    int video_buffer_edge_{-1};
    NodusHeadlessGraph* sink_{}, *video_{};
    mutable machines::BlueprintStatus status_{};
public:
    // Drains the Blueprint's status, deliveries and projector picture into the shell's view.
    void receive() const;
};
} // namespace studio
