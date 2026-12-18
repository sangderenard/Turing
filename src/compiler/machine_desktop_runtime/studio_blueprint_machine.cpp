#include "studio_blueprint_machine.h"
#include "studio_direct_wire.h"
#include "machines/blueprint_rows.h"

#include "tool_registry.h"
#include "common/tensors/abstraction/tensor_abi.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace studio {
namespace {
using machines::blueprint_publish_tool, machines::blueprint_receive_tool, machines::blueprint_video_tx_tool,
      machines::blueprint_video_rx_tool;
constexpr const char* publish_id = blueprint_publish_tool;
constexpr const char* receive_id = blueprint_receive_tool;
constexpr const char* video_tx_id = blueprint_video_tx_tool;
constexpr const char* video_rx_id = blueprint_video_rx_tool;
constexpr char state_schema[] =
    "nodus.table-class.v1\nclass BlueprintState\n"
    "field channel int64 1\nfield reference int64 1\nfield cards int64 1\n"
    "field control int64 1\nfield revision int64 1\nfield published int64 1\nfield wall int64 1\n";
constexpr std::size_t block_bytes = 4 * 1024 * 1024;
constexpr uint64_t maximum_mesh_bytes = 1ull << 31;

int module(NodusHeadlessGraph* graph, const std::string& name) {
    GP_CanvasModuleDesc desc{};
    desc.w = 470;
    desc.h = 220;
    std::snprintf(desc.label, sizeof(desc.label), "%s", name.c_str());
    return nodus_headless_add_module(graph, &desc);
}

int connect_fifo(NodusHeadlessGraph* graph,int from,int output,int to,int input,NodusHeadlessFifoConfig fifo) {
    GP_CanvasEdgeDesc edge{from, output, to, input};
    const int i = nodus_headless_add_edge(graph, &edge, 0);
    if (i < 0 || !nodus_headless_configure_edge_fifo(graph, i, &fifo))
        throw std::runtime_error("Cannot connect the signal FIFO from " + std::to_string(from) + "." +
            std::to_string(output) + " to " + std::to_string(to) + "." + std::to_string(input));
    return i;
}

NodusHeadlessFifoConfig signal_fifo(int slots = 4) {
    return {8,slots,0,nodus_headless_abstract_tensor_type_id(),2,16,0};
}

int join(NodusHeadlessGraph* graph,int from,int output,int to,int input,int slots = 4) {
    return connect_fifo(graph,from,output,to,input,signal_fifo(slots));
}

int port(int row, int index = 0) {
    return GP_CANVAS_ROW_PORT_CONTACT_BASE + row * GP_CANVAS_ROW_PORT_STRIDE + index;
}

std::unique_ptr<ITool, std::function<void(ITool*)>> row(ITool* tool) {
    return {tool, [](ITool* ptr) { delete ptr; }};
}

struct Tensor {
    uint64_t id{};
    ~Tensor() { if (id) nodus_tensor_destroy(id); }
    void send(const ToolRowPortAccess& fiber, const std::vector<uint8_t>& bytes) {
        if (!id) {
            const uint64_t shape[]{bytes.size()};
            id = nodus_tensor_create(NODUS_DTYPE_U8, 1, shape);
            if (!id || nodus_tensor_write(id, 0, bytes.data(), bytes.size()) != int64_t(bytes.size()))
                throw std::runtime_error("Cannot packetize Blueprint fiber data");
        }
        if (fiber.publish(fiber.host, 0, &id, sizeof(id))) id = 0;
    }
};

} // namespace

VideoRecorder::VideoRecorder(std::filesystem::path directory) : directory_(std::move(directory)) {}

VideoRecorder::~VideoRecorder() {
    std::lock_guard hold(lock_);
    if (active()) stop();
    finish(true);
}

std::string VideoRecorder::status() const {
    std::lock_guard hold(lock_);
    const auto format=mjpeg_ ? "MJPEG" : "APNG";
    if (active()) return std::string(format)+" · Recording "+std::to_string(frames_)+" frames";
    if (encoding()) return std::string(format)+" · Encoding "+std::to_string(frames_)+" frames";
    if (!state_.empty()) return std::string(format)+" · "+state_;
    return format;
}

bool VideoRecorder::control(std::string_view action,int steps) {
    std::lock_guard hold(lock_);
    poll();
    if (action=="codec") {
        if (!active() && !encoding() && (steps==0 || steps%2!=0)) {
            mjpeg_=!mjpeg_;
            state_.clear();
        }
        return true;
    }
    if (steps) return false;
    if (action=="record") return start();
    if (action=="stop") return stop();
    return false;
}

bool VideoRecorder::start() {
    if (active() || encoding()) return true;
    std::error_code error;
    auto now=SDL_GetTicksNS();
    std::filesystem::create_directories(directory_,error);
    if (!error) {
        do {
            take_=directory_/("take-"+std::to_string(now++));
        } while (!std::filesystem::create_directory(take_,error) && !error);
    }
    if (!error) raw_.open(take_/"frames.rgba",std::ios::binary);
    if (!raw_.is_open()) {
        state_="Cannot open the recording directory";
        raw_.clear();
        return true;
    }
    output_.clear();
    state_.clear();
    frames_=0;
    elapsed_=0.;
    width_=height_=0;
    return true;
}

void VideoRecorder::append(VideoFrame frame,std::span<const std::byte> rgba) {
    std::lock_guard hold(lock_);
    if (!active()) return;
    if (!frames_) {
        width_=frame.width;
        height_=frame.height;
    }
    if (frame.width!=width_ || frame.height!=height_ || rgba.size()!=std::size_t(width_)*height_*4) {
        stop();
        return;
    }
    raw_.write(reinterpret_cast<const char*>(rgba.data()),std::streamsize(rgba.size()));
    if (!raw_) {
        raw_.close();
        state_="Recording write failed. The frames are in "+take_.filename().string();
        return;
    }
    ++frames_;
}

bool VideoRecorder::stop() {
    if (!active()) return true;
    raw_.close();
    if (!raw_ || !frames_) {
        state_=frames_ ? "Recording write failed" : "No DVI frames received";
        if (!frames_) {
            std::error_code error;
            std::filesystem::remove(take_/"frames.rgba",error);
            std::filesystem::remove(take_,error);
        }
        return true;
    }
    const auto size=std::to_string(width_)+"x"+std::to_string(height_);
    const auto rate=std::to_string(frame_rate);
    const auto input=(take_/"frames.rgba").u8string();
    const auto temporary=(take_/"encoding.part").u8string();
    const auto* ffmpeg=std::getenv("NODUS_VIDEO_ENCODER");
    // DVI is opaque. Encoding APNG as RGB avoids alpha-blended frame deltas.
    const std::array argv{ffmpeg && *ffmpeg ? ffmpeg : "ffmpeg", "-nostdin", "-loglevel", "error",
        "-f", "rawvideo", "-pixel_format", "rgba", "-video_size", size.c_str(), "-framerate", rate.c_str(),
        "-i", reinterpret_cast<const char*>(input.c_str()), "-an", "-threads", "1", "-c:v", mjpeg_ ? "mjpeg" : "apng",
        "-pix_fmt", mjpeg_ ? "yuvj444p" : "rgb24",
        mjpeg_ ? "-q:v" : "-plays", mjpeg_ ? "3" : "0", "-f", mjpeg_ ? "avi" : "apng",
        reinterpret_cast<const char*>(temporary.c_str()), static_cast<const char*>(nullptr)};
    encoder_=SDL_CreateProcess(argv.data(),false);
    if (!encoder_) state_="Cannot start FFmpeg. The frames are in "+take_.filename().string();
    return true;
}

void VideoRecorder::poll() {
    std::lock_guard hold(lock_);
    finish(false);
}

void VideoRecorder::finish(bool wait) {
    int code{};
    if (!encoder_ || !SDL_WaitProcess(encoder_,wait,&code)) return;
    SDL_DestroyProcess(std::exchange(encoder_,nullptr));
    std::error_code error;
    if (!code) {
        const auto destination=take_/(mjpeg_ ? "recording.avi" : "recording.png");
        std::filesystem::rename(take_/"encoding.part",destination,error);
        if (!error) {
            output_=destination;
            std::filesystem::remove(take_/"frames.rgba",error);
            state_="Saved "+take_.filename().string()+"/"+destination.filename().string();
            return;
        }
    }
    state_="Encoding failed. The frames are in "+take_.filename().string();
}

namespace {
constexpr char video_matrix_tool[] = "nodus.studio.video.matrix";
constexpr char dt_matrix_tool[] = "nodus.studio.video.dt_matrix";
constexpr const char* video_inputs[]{"player_video","studio_video","map_video","slime_video"};
constexpr const char* video_outputs[]{"shell_video","projector_video","tv_video"};
constexpr const char* video_routes[]{"shell_source","projector_source","tv_source"};
constexpr const char* video_controls[]{"shell_selector","projector_selector","tv_selector"};
constexpr NodusHeadlessFifoConfig video_fifo{sizeof(VideoFrame),2,0,-1,2,0,0};
constexpr NodusHeadlessFifoConfig selector_fifo{sizeof(int64_t),4,0,-1,2,0,0};
}

VideoMatrix::~VideoMatrix() {
    if (registered_) tool_registry_global().unregister_tool(dt_relay_ ? dt_matrix_tool : video_matrix_tool);
}

void VideoMatrix::boot(NodusHeadlessGraph* canvas,const std::array<NodusHeadlessGraph*,max_sources>& buffers,
                       const std::array<int,max_sources>& holders,const std::array<int,max_sources>& rows,
                       int slots,bool tv,bool dt_relay) {
    canvas_ = canvas;
    dt_relay_ = dt_relay;
    sink_count_ = dt_relay_ ? 1 : tv ? 3 : 2;
    sources_ = buffers[slime_feed] ? max_sources : buffers[map_console_feed] ? 3 : 2;
    if (std::any_of(buffers.begin(),buffers.begin()+sources_,[](auto* buffer) { return !buffer; }))
        throw std::runtime_error("Missing intermediate video matrix input");
    const auto* tool=dt_relay_ ? dt_matrix_tool : video_matrix_tool;
    studio::machines::VideoSwitchConfig config{sources_,sink_count_,dt_relay_,{}};
    for (int sink=1;sink<sink_count_;++sink) config.selection[sink] = sources_; // Blueprint or TV off.
    status_.selection = config.selection;
    registered_ = tool_registry_global().register_tool({tool,"Video matrix switch",ToolCaps::None,{},
        [tool,config] { return row(studio::machines::make_video_switch(tool,config)); }});
    const auto table = module(canvas_,"Video matrix board");
    const auto chip = table < 0 ? -1 : nodus_headless_bind_plugin_tool(canvas_,table,tool);
    if (!registered_ || chip < 0) throw std::runtime_error("Cannot mount the video matrix board");
    auto fifo = video_fifo;
    fifo.slots = slots;
    for (int feed=0; feed<sources_; ++feed) {
        auto* buffer = buffers[feed];
        if (feed == map_console_feed) map_input_contact_ = nodus_headless_canvas_port_count(canvas_);
        if (feed == slime_feed) slime_input_contact_ = nodus_headless_canvas_port_count(canvas_);
        const auto input = nodus_headless_declare_canvas_port(canvas_,video_inputs[feed],1,1);
        const auto in = nodus_headless_declare_canvas_port(buffer,"frame_in",1,1);
        const auto out = nodus_headless_declare_canvas_port(buffer,"frame_out",0,1);
        const auto boundary = nodus_headless_canvas_root_module(buffer);
        const auto root = nodus_headless_canvas_root_module(canvas_);
        if (input < 0 || in < 0 || out < 0 ||
            !nodus_headless_row_canvas(canvas_,holders[feed],rows[feed]))
            throw std::runtime_error("Cannot seat the live video buffer");
        connect_fifo(buffer,boundary,in,boundary,out,fifo);
        connect_fifo(canvas_,root,input,holders[feed],port(rows[feed]),video_fifo);
        connect_fifo(canvas_,holders[feed],port(rows[feed],1),table,port(chip,feed),video_fifo);
    }
    const auto root = nodus_headless_canvas_root_module(canvas_);
    for (int sink=0; sink<sink_count_; ++sink) {
        output_contacts_[sink] = nodus_headless_canvas_port_count(canvas_);
        const auto output = nodus_headless_declare_canvas_port(canvas_,video_outputs[sink],0,1);
        if (output < 0) throw std::runtime_error("Cannot connect the video mixer output");
        connect_fifo(canvas_,table,port(chip,sink+sources_),root,output,video_fifo);
    }
    for (int sink=0; sink<sink_count_; ++sink) {
        const auto input = nodus_headless_declare_canvas_port(canvas_,video_controls[sink],1,1);
        if (input < 0) throw std::runtime_error("Cannot connect the video selector");
        connect_fifo(canvas_,nodus_headless_canvas_root_module(canvas_),input,table,port(chip,sources_+sink_count_+sink),
                     selector_fifo);
    }
    // The TV's DVI seat and the cables' orders come in on the switch's wires; its status goes out on its own.
    const auto controls = sources_+2*sink_count_;
    const auto tv_seat = nodus_headless_declare_canvas_port(canvas_,"tv_dvi_seated",1,1);
    const auto cables = nodus_headless_declare_canvas_port(canvas_,"video_cables",1,1);
    const auto status = nodus_headless_declare_canvas_port(canvas_,"video_status",0,1);
    if (tv_seat < 0 || cables < 0 || status < 0) throw std::runtime_error("Cannot connect the video matrix's controls");
    connect_fifo(canvas_,root,tv_seat,table,port(chip,controls),NodusHeadlessFifoConfig{1,4,0,-1,2,0,0});
    connect_fifo(canvas_,root,cables,table,port(chip,controls+1),
                 NodusHeadlessFifoConfig{sizeof(studio::machines::VideoCableOrder),8,0,-1,2,0,0});
    connect_fifo(canvas_,table,port(chip,controls+2),root,status,
                 NodusHeadlessFifoConfig{sizeof(studio::machines::VideoSwitchStatus),1,1,-1,2,0,0});
}

void VideoMatrix::cable(studio::machines::VideoCableOrder order) {
    nodus_headless_canvas_port_publish(canvas_,"video_cables",&order,sizeof(order));
}

bool VideoMatrix::select(int sink,int steps) {
    if (sink < 0 || sink >= sink_count_) return false;
    const int64_t value = steps ? steps : 1;
    return nodus_headless_canvas_port_publish(canvas_,video_controls[sink],&value,sizeof(value));
}

std::string_view VideoMatrix::source_label(int sink) const {
    const auto index = selected(sink);
    if (index == sources_) return sink == projector_sink ? "Blueprint" : "Off";
    if (dt_relay_) return index==0 ? "Slime" : "Aux";
    constexpr std::string_view labels[]{"Player","Studio","Map","Slime"};
    return labels[index];
}

bool VideoMatrix::publish(VideoFrame frame) {
    if (frame.feed == map_console_feed)
        return map_dvi_seated() &&
            nodus_headless_canvas_port_publish(map_console_,"console_frame",&frame,sizeof(frame));
    if (frame.feed == slime_feed) {
        if (!slime_routed() ||
            !nodus_headless_canvas_port_publish(slime_producer_,"slime_frame",&frame,sizeof(frame)))
            return false;
        slime_published_=frame.sequence;
        return true;
    }
    return frame.feed < unsigned(sources_) &&
        nodus_headless_canvas_port_publish(canvas_,video_inputs[frame.feed],&frame,sizeof(frame));
}

void BlueprintMachine::wire_map_console(NodusHeadlessGraph* house,Endpoint map,Endpoint compute,Endpoint matrix,
                                       VideoMatrix& router) {
    const auto map_pin = nodus_headless_canvas_port_count(map.canvas)+1;
    const auto generated = nodus_headless_declare_canvas_port(map.canvas,"console_frame",1,1);
    const auto dvi = nodus_headless_declare_canvas_port(map.canvas,"console_dvi",0,1);
    if (generated < 0 || dvi < 0 ||
        !nodus_headless_row_canvas(house,map.holder,map.row) ||
        !nodus_headless_row_canvas(house,compute.holder,compute.row) ||
        !nodus_headless_row_canvas(compute.canvas,matrix.holder,matrix.row))
        throw std::runtime_error("Cannot expose the Map Console DVI contacts");
    const auto map_boundary = nodus_headless_canvas_root_module(map.canvas);
    connect_fifo(map.canvas,map_boundary,generated,map_boundary,dvi,video_fifo);
    // The Map Console's DVI cable straight into the matrix's map input.
    router.map_link_ = house;
    router.map_wire_ = direct_wire(house,map.holder,port(map.row,map_pin),compute.canvas,matrix.holder,
                                   port(matrix.row,router.map_input_contact()),video_fifo,"map console DVI");
    router.attach_map_console(map.canvas);
}

bool VideoMatrix::map_dvi_seated() const { return direct_wire_seated(map_link_,map_wire_); }

bool VideoMatrix::seat_map_dvi(bool seated) {
    if (!map_link_) return false;
    if (seated == map_dvi_seated()) return true;
    if (!seated) cable({studio::machines::VideoCableOrder::clear,map_console_feed});
    seat_direct_wire(map_link_,map_wire_,seated,"the Map Console DVI cable");
    return true;
}

void VideoMatrix::attach_slime_dvi(NodusHeadlessGraph* tree,int wire,NodusHeadlessGraph* producer,
                                    const VideoMatrix& relay) {
    slime_rack_ = tree;
    slime_producer_ = producer;
    slime_relay_ = &relay;
    slime_wire_ = wire;
    seat_slime_dvi(true);
}

bool VideoMatrix::slime_dvi_seated() const { return direct_wire_seated(slime_rack_,slime_wire_); }

bool VideoMatrix::seat_slime_dvi(bool seated) {
    if (!slime_rack_) return false;
    if (seated == slime_dvi_seated()) return true;
    if (seated) {
        seat_direct_wire(slime_rack_,slime_wire_,true,"the slime DVI cable");
        // The reseated wire starts empty: it only owes the texture producer new frames.
        // Earlier packets may still reach the VCR on its separate link.
        slime_mixer_connected_after_=slime_published_;
        cable({studio::machines::VideoCableOrder::cutoff,slime_feed,slime_published_});
        return true;
    }
    cable({studio::machines::VideoCableOrder::clear,slime_feed});
    seat_direct_wire(slime_rack_,slime_wire_,false,"the slime DVI cable");
    return true;
}

bool VideoMatrix::needs_feed(int feed) const {
    if (feed==slime_feed) {
        if (!slime_dvi_seated() || (slime_relay_ && slime_relay_->selected(shell_sink)!=0)) return false;
        if (vcr_connected_ && vcr_->active()) return true;
    }
    for (int sink=0;sink<sink_count_;++sink)
        if ((sink!=tv_sink || tv_connected_) && selected(sink)==feed) return true;
    return false;
}

void VideoMatrix::attach_tv(NodusHeadlessGraph* rack,int matrix_holder,int matrix_row,
                            NodusHeadlessGraph* receiver,int tv_holder,int tv_row) {
    tv_rack_ = rack;
    tv_ = receiver;
    const auto receiver_pin = nodus_headless_canvas_port_count(tv_);
    const auto input = nodus_headless_declare_canvas_port(tv_,"tv_dvi",1,1);
    const auto output = nodus_headless_declare_canvas_port(tv_,"tv_frame",0,1);
    if (input < 0 || output < 0) throw std::runtime_error("Cannot connect the Lab TV receiver");
    const auto root = nodus_headless_canvas_root_module(tv_);
    connect_fifo(tv_,root,input,root,output,video_fifo);
    tv_edge_ = {matrix_holder,port(matrix_row,output_contacts_[tv_sink]),tv_holder,port(tv_row,receiver_pin)};
    tv_output_contact_ = receiver_pin+1;
    seat_tv_dvi(true);
}

bool VideoMatrix::seat_tv_dvi(bool seated) {
    if (!tv_) return false;
    if (seated == tv_connected_) return true;
    if (seated) {
        connect_fifo(tv_rack_,tv_edge_.a_module,tv_edge_.a_contact_idx,tv_edge_.b_module,tv_edge_.b_contact_idx,video_fifo);
    } else {
        const auto edge = gp_canvas_find_edge(nodus_headless_canvas_context(tv_rack_),&tv_edge_);
        if (edge < 0 || !nodus_headless_remove_edge(tv_rack_,edge)) return false;
        // An unplugged DVI is no signal: an empty frame goes down the receiver's wire to the screen.
        const VideoFrame none{};
        nodus_headless_canvas_port_publish(tv_,"tv_dvi",&none,sizeof(none));
    }
    tv_connected_ = seated;
    const std::uint8_t seat = seated;
    nodus_headless_canvas_port_publish(canvas_,"tv_dvi_seated",&seat,sizeof(seat));
    return true;
}

void VideoMatrix::attach_vcr(NodusHeadlessGraph* rack,GP_CanvasEdgeDesc source,NodusHeadlessGraph* receiver,
                             int holder,int row,std::filesystem::path directory) {
    vcr_rack_=rack;
    vcr_receiver_=receiver;
    vcr_=std::make_unique<VideoRecorder>(std::move(directory));
    const auto receiver_pin=nodus_headless_canvas_port_count(vcr_receiver_);
    const auto input=nodus_headless_declare_canvas_port(vcr_receiver_,"vcr_dvi",1,1);
    const auto output=nodus_headless_declare_canvas_port(vcr_receiver_,"vcr_frame",0,1);
    if (input<0 || output<0) throw std::runtime_error("Cannot expose the Lab VCR DVI receiver");
    const auto root=nodus_headless_canvas_root_module(vcr_receiver_);
    auto latest=video_fifo;
    latest.top_k=latest.slots;
    connect_fifo(vcr_receiver_,root,input,root,output,latest);
    vcr_edge_={source.a_module,source.a_contact_idx,holder,port(row,receiver_pin)};
    seat_vcr_dvi(true);
}

bool VideoMatrix::seat_vcr_dvi(bool seated) {
    if (!vcr_) return false;
    if (seated==vcr_connected_) return true;
    if (seated) {
        auto latest=video_fifo;
        latest.top_k=latest.slots;
        connect_fifo(vcr_rack_,vcr_edge_.a_module,vcr_edge_.a_contact_idx,vcr_edge_.b_module,vcr_edge_.b_contact_idx,latest);
    } else {
        const auto edge=gp_canvas_find_edge(nodus_headless_canvas_context(vcr_rack_),&vcr_edge_);
        if (edge<0 || !nodus_headless_remove_edge(vcr_rack_,edge)) return false;
        receive();
    }
    vcr_connected_=seated;
    return true;
}

void VideoMatrix::receive() {
    if (vcr_) {
        vcr_->poll();
        VideoFrame frame{};
        std::size_t size{};
        while (nodus_headless_canvas_port_consume(vcr_receiver_,"vcr_frame",&frame,sizeof(frame),&size)) {
            if (size!=sizeof(frame) || frame.feed!=slime_feed)
                throw std::runtime_error("Invalid Lab VCR DVI frame");
            vcr_seen_=frame.sequence;
        }
    }
    // No sink is drained here: the window drains its own FIFO, the screens' frames go on wires to the Phong board.
    // The switch's newest word on its status wire.
    std::size_t size{};
    for (studio::machines::VideoSwitchStatus status; canvas_ &&
         nodus_headless_canvas_port_consume(canvas_,"video_status",&status,sizeof(status),&size);)
        if (size == sizeof(status)) status_ = status;
}

studio::machines::PhongRouting VideoMatrix::routing() const {
    studio::machines::PhongRouting r{};
    r.present = 1;
    r.sources = std::uint32_t(sources_);
    for (int feed = 0; feed < sources_ && feed < int(r.needs.size()); ++feed) r.needs[feed] = needs_feed(feed);
    r.map_dvi = map_dvi_seated();
    r.slime_dvi = slime_dvi_seated();
    r.slime_mixed = slime_dvi_seated() && (!slime_relay_ || slime_relay_->selected(shell_sink)==0);
    r.vcr_connected = vcr_connected_;
    r.vcr_recording = vcr_recording();
    r.inputs = status_.inputs;
    r.delivered = status_.delivered;
    r.slime_mixer_after = slime_mixer_connected_after_;
    r.vcr_seen = vcr_seen_;
    r.sinks = std::uint32_t(sink_count_);
    for (int sink = 0; sink < sink_count_ && sink < int(r.selection.size()); ++sink) {
        r.selection[std::size_t(sink)] = selected(sink);
        r.positions[std::size_t(sink)] = source_positions(sink);
    }
    return r;
}

bool VideoMatrix::retains(VideoFrame frame) const {
    return studio::machines::phong_retains(routing(),frame.feed,frame.sequence);
}

int BlueprintMachine::wire_live_projector(NodusHeadlessGraph* house,Endpoint compute,Endpoint matrix,
                                           Endpoint projector,VideoMatrix& router) {
    const auto projector_pin = nodus_headless_canvas_port_count(projector.canvas);
    const auto input = nodus_headless_declare_canvas_port(projector.canvas,"live_video",1,1);
    const auto output = nodus_headless_declare_canvas_port(projector.canvas,"live_frame",0,1);
    if (input < 0 || output < 0 ||
        !nodus_headless_row_canvas(compute.canvas,matrix.holder,matrix.row) ||
        !nodus_headless_row_canvas(house,compute.holder,compute.row) ||
        !nodus_headless_row_canvas(house,projector.holder,projector.row))
        throw std::runtime_error("Cannot wire the matrix to the projector video input board");
    const auto lens = nodus_headless_canvas_root_module(projector.canvas);
    // The matrix's projector output straight to the projector's video input.
    direct_wire(compute.canvas,matrix.holder,port(matrix.row,router.output_contacts_[VideoMatrix::projector_sink]),
                house,projector.holder,port(projector.row,projector_pin),video_fifo,"projector video");
    connect_fifo(projector.canvas,lens,input,lens,output,video_fifo);
    router.attach_projector(projector.canvas);
    return projector_pin+1;
}

struct BlueprintMachine::Transport {
    std::filesystem::path folder;
    std::string map, walk, send_error, receive_error;
    std::vector<Spawn> spawns;
    std::vector<float> geometry;
    std::vector<uint8_t> slide;
    uint64_t mesh_bytes{}, received{}, slide_bytes{}, slide_received{}, revision{};
    std::vector<uint8_t> video_source, video_sink;
    uint64_t video_frames{};

    void metadata(std::string_view bytes);
    // The packet crosses the fiber on the house's own ticks, so every reader
    // may find it not delivered yet. A transmitter or receiver failure is
    // reported to whoever reads the packet next.
    bool complete() const { return revision && received == mesh_bytes && slide_received == slide_bytes; }
    void check() const {
        if (!send_error.empty()) throw std::runtime_error(send_error);
        if (!receive_error.empty()) throw std::runtime_error(receive_error);
    }
    // One packet from the receiver's delivery wire: the manifest, a mesh or slide block, or the receiver's error.
    void take(uint64_t id);
};

void BlueprintMachine::Transport::take(uint64_t id) {
    Tensor token{id};
    NodusTensorDesc desc{};
    uint8_t kind{};
    if (nodus_tensor_describe(token.id, &desc) != NODUS_OK || desc.dtype != NODUS_DTYPE_U8 || desc.rank != 1 ||
        desc.shape[0] < 2 || nodus_tensor_read(token.id, 0, &kind, 1) != 1)
        throw std::runtime_error("Invalid Blueprint delivery");
    const auto payload = desc.shape[0]-1;
    if (kind == 'E') {
        receive_error.assign(payload, '\0');
        nodus_tensor_read(token.id, 1, receive_error.data(), payload);
    } else if (kind == 'M') {
        std::string message(payload, '\0');
        if (nodus_tensor_read(token.id, 1, message.data(), payload) != int64_t(payload))
            throw std::runtime_error("Incomplete Blueprint map packet");
        metadata(message);
        received = slide_received = 0;
    } else if (kind == 'G' && received <= mesh_bytes && payload <= mesh_bytes-received) {
        if (geometry.size()*sizeof(float) != mesh_bytes) geometry.resize(mesh_bytes/sizeof(float));
        auto* target = reinterpret_cast<uint8_t*>(geometry.data()) + received;
        if (nodus_tensor_read(token.id, 1, target, payload) != int64_t(payload))
            throw std::runtime_error("Incomplete Blueprint mesh block");
        received += payload;
    } else if (kind == 'S' && slide_received <= slide_bytes && payload <= slide_bytes-slide_received) {
        if (slide.size() != slide_bytes) slide.resize(slide_bytes);
        if (nodus_tensor_read(token.id, 1, slide.data()+slide_received, payload) != int64_t(payload))
            throw std::runtime_error("Incomplete Blueprint slide block");
        slide_received += payload;
    } else receive_error = "Unexpected Blueprint fiber payload";
}

void BlueprintMachine::Transport::metadata(std::string_view bytes) {
    std::istringstream input{std::string(bytes)};
    std::string header, key, identity;
    uint64_t next_revision{}, size{}, image_size{};
    if (!std::getline(input, header) || header != "nodus.blueprint.map.v1" ||
        !(input >> next_revision >> std::quoted(identity) >> size >> image_size) ||
        next_revision <= revision || size == 0 || size > maximum_mesh_bytes || size % (6*sizeof(float)) ||
        image_size == 0 || image_size > (1ull << 28) ||
        (revision && (identity != map || size != mesh_bytes || image_size != slide_bytes)))
        throw std::runtime_error("Blueprint supplied an incompatible map revision");
    std::vector<Spawn> points;
    while (input >> key && key == "spawn") {
        auto& spawn = points.emplace_back();
        if (!(input >> std::quoted(spawn.identity) >> std::quoted(spawn.room) >> spawn.local
                  >> spawn.eye[0] >> spawn.eye[1] >> spawn.eye[2]))
            throw std::runtime_error("Invalid Blueprint spawn point");
    }
    if (key != "collision" || points.empty() ||
        std::count_if(points.begin(), points.end(), [](const Spawn& s) { return s.local; }) != 1)
        throw std::runtime_error("Blueprint map is missing its spawn points or collision geometry");
    input.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
    walk.assign(std::istreambuf_iterator<char>(input), {});
    if (walk.empty()) throw std::runtime_error("Blueprint map has empty collision geometry");
    if (!revision) {
        geometry.resize(size/sizeof(float));
        slide.resize(image_size);
    }
    spawns = std::move(points);
    map = std::move(identity);
    mesh_bytes = size;
    slide_bytes = image_size;
    revision = next_revision;
}

BlueprintMachine::BlueprintMachine(std::string board) : packet_(std::make_unique<Transport>()), board_(std::move(board)) {}

BlueprintMachine::~BlueprintMachine() {
    if (publisher_registered_) tool_registry_global().unregister_tool(publish_id);
    if (receiver_registered_) tool_registry_global().unregister_tool(receive_id);
    if (video_tx_registered_) tool_registry_global().unregister_tool(video_tx_id);
    if (video_rx_registered_) tool_registry_global().unregister_tool(video_rx_id);
}

// What the Blueprint's boards sent the shell's view: the transmitter's panel, the fiber's packets, the projector's picture.
void BlueprintMachine::receive() const {
    std::size_t size{};
    for (machines::BlueprintStatus status{}; canvas_ &&
         nodus_headless_canvas_port_consume(canvas_,"blueprint_status",&status,sizeof(status),&size);)
        if (size == sizeof(status)) status_ = status;
    for (uint64_t id{}; sink_ && nodus_headless_canvas_port_consume(sink_,"blueprint_delivery",&id,sizeof(id),&size);)
        if (size == sizeof(id) && id) packet_->take(id);
    for (uint64_t id{}; video_ && nodus_headless_canvas_port_consume(video_,"projector_picture",&id,sizeof(id),&size);) {
        Tensor frame{id};
        NodusTensorDesc desc{};
        if (size != sizeof(id) || nodus_tensor_describe(frame.id,&desc) != NODUS_OK) continue;
        packet_->video_sink.resize(desc.shape[0]);
        if (nodus_tensor_read(frame.id,0,packet_->video_sink.data(),desc.shape[0]) == int64_t(desc.shape[0]))
            ++packet_->video_frames;
    }
}

void BlueprintMachine::boot(NodusHeadlessGraph* root, NodusHeadlessGraph* house, Endpoint source, Endpoint sink,
                            const std::filesystem::path& folder, Endpoint video, const std::string& video_board,
                            Endpoint buffer, int buffer_slots) {
    packet_->folder = folder;
    root_ = root;
    canvas_ = source.canvas;
    std::ifstream library(folder/"blueprint-library/cards.txt");
    std::string line;
    while (std::getline(library, line)) {
        std::istringstream input(line);
        auto& card = cards_.emplace_back();
        if (!(input >> std::quoted(card.title) >> std::quoted(card.identity) >> std::quoted(card.room)
                    >> std::quoted(card.drawing))) throw std::runtime_error("Invalid Blueprint reference card");
        std::string detail;
        while (input >> std::quoted(detail)) card.details.push_back(detail);
    }
    if (cards_.empty()) throw std::runtime_error("Empty Blueprint reference library");
    // The map's files are read once, here; the transmitter sends them from its own copy.
    auto assets = std::make_shared<machines::BlueprintAssets>();
    const auto read = [&](const char* asset) {
        std::ifstream input(folder/asset, std::ios::binary);
        if (!input) throw std::runtime_error(std::string("Cannot open Blueprint fiber asset ")+asset);
        return std::vector<uint8_t>(std::istreambuf_iterator<char>(input), {});
    };
    assets->manifest = read("blueprint-map.txt");
    if (assets->manifest.size() > machines::blueprint_block_bytes)
        throw std::runtime_error("Blueprint map manifest exceeds one fiber packet");
    assets->mesh = read("geometry.f32");
    assets->slide = read("blueprint-projection.bmp");
    auto& registry = tool_registry_global();
    const auto cards = int64_t(cards_.size());
    publisher_registered_ = registry.register_tool({publish_id, "Blueprint LC transmitter", ToolCaps::None, {},
        [assets,cards] { return row(machines::make_blueprint_publisher(assets,cards)); }});
    receiver_registered_ = registry.register_tool({receive_id, "Walk / Collide LC receiver", ToolCaps::None, {},
        [] { return row(machines::make_blueprint_receiver()); }});
    if (!publisher_registered_ || !receiver_registered_) throw std::runtime_error("Cannot register Blueprint circuit");
    table_ = module(canvas_, board_);
    const int receiver = module(sink.canvas, "Walk / Collide LC receiver");
    if (table_ < 0 || receiver < 0 ||
        !nodus_headless_set_module_class(canvas_, table_, state_schema))
        throw std::runtime_error("Cannot mount Blueprint circuits");
    const int tx = nodus_headless_bind_plugin_tool(canvas_, table_, publish_id);
    const int rx = nodus_headless_bind_plugin_tool(sink.canvas, receiver, receive_id);
    if (tx < 0 || rx < 0) throw std::runtime_error("Cannot wire Blueprint ports");
    nodus_headless_row_canvas(house, source.holder, source.row);
    nodus_headless_row_canvas(house, sink.holder, sink.row);
    // The Blueprint fiber straight from the publisher to the Walk / Collide LC receiver.
    direct_wire(canvas_, table_, port(tx), sink.canvas, receiver, port(rx), signal_fifo(), "Blueprint fiber");
    // The panel's presses in and its status out; the fiber's deliveries out to Walk / Collide's view.
    sink_ = sink.canvas;
    const auto boundary = [](NodusHeadlessGraph* g) { return nodus_headless_canvas_root_module(g); };
    const auto presses = nodus_headless_declare_canvas_port(canvas_,"blueprint_press",1,1);
    const auto status = nodus_headless_declare_canvas_port(canvas_,"blueprint_status",0,1);
    const auto delivery = nodus_headless_declare_canvas_port(sink.canvas,"blueprint_delivery",0,1);
    if (presses < 0 || status < 0 || delivery < 0) throw std::runtime_error("Cannot declare the Blueprint's ports");
    connect_fifo(canvas_,boundary(canvas_),presses,table_,port(tx,1),{8,32,0,-1,2,0,0});
    connect_fifo(canvas_,table_,port(tx,2),boundary(canvas_),status,
                 {int32_t(sizeof(machines::BlueprintStatus)),2,2,-1,2,0,0});
    join(sink.canvas,receiver,port(rx,1),boundary(sink.canvas),delivery,8);
    if (video.canvas) {
        video_tx_registered_ = registry.register_tool({video_tx_id, "Blueprint DVI-D output", ToolCaps::None, {},
            [] { return row(machines::make_blueprint_video_out()); }});
        video_rx_registered_ = registry.register_tool({video_rx_id, "Ceiling projector DVI-D input", ToolCaps::None, {},
            [] { return row(machines::make_blueprint_video_in()); }});
        if (!video_tx_registered_ || !video_rx_registered_) throw std::runtime_error("Cannot register DVI-D circuit");
        const int projector = module(video.canvas, video_board);
        if (projector < 0) throw std::runtime_error("Cannot mount ceiling projector input board");
        const int video_tx = nodus_headless_bind_plugin_tool(canvas_, table_, video_tx_id);
        const int video_rx = nodus_headless_bind_plugin_tool(video.canvas, projector, video_rx_id);
        if (video_tx < 0 || video_rx < 0) throw std::runtime_error("Cannot wire DVI-D ports");
        // The shell's picture for the Blueprint's screen in; the projector's picture out to the shell's view.
        video_ = video.canvas;
        const auto picture_in = nodus_headless_declare_canvas_port(canvas_,"blueprint_video",1,1);
        const auto picture_out = nodus_headless_declare_canvas_port(video.canvas,"projector_picture",0,1);
        if (picture_in < 0 || picture_out < 0) throw std::runtime_error("Cannot declare the DVI-D ports");
        join(canvas_,nodus_headless_canvas_root_module(canvas_),picture_in,table_,port(video_tx,1),2);
        join(video.canvas,projector,port(video_rx,1),nodus_headless_canvas_root_module(video.canvas),picture_out,2);
        nodus_headless_row_canvas(house, video.holder, video.row);
        if (buffer.canvas) {
            const auto frame_in = nodus_headless_declare_canvas_port(buffer.canvas,"frame_in",1,1);
            const auto frame_out = nodus_headless_declare_canvas_port(buffer.canvas,"frame_out",0,1);
            const auto root_port = nodus_headless_canvas_root_module(buffer.canvas);
            if (frame_in < 0 || frame_out < 0 || !nodus_headless_row_canvas(video.canvas,buffer.holder,buffer.row))
                throw std::runtime_error("Cannot mount the projector's video buffer board");
            video_buffer_edge_ = join(buffer.canvas,root_port,frame_in,root_port,frame_out,buffer_slots);
            video_buffer_ = buffer.canvas;
            // The DVI-D cable straight into the projector's video buffer.
            direct_wire(canvas_, table_, port(video_tx), video.canvas, buffer.holder, port(buffer.row), signal_fifo(),
                        "Blueprint DVI-D");
            join(video.canvas,buffer.holder,port(buffer.row,1),projector,port(video_rx));
        } else {
            direct_wire(canvas_, table_, port(video_tx), video.canvas, projector, port(video_rx), signal_fifo(),
                        "Blueprint DVI-D");
        }
    }
    // Boot only wires. The map, the geometry and the slide cross the fiber on
    // the house's ordinary frame ticks; delivered() says when they have all arrived.
}

bool BlueprintMachine::delivered() const {
    receive();
    packet_->check();
    return packet_->complete();
}

const std::vector<BlueprintMachine::Spawn>& BlueprintMachine::spawns() const {
    packet_->check();
    return packet_->spawns;
}

const std::string& BlueprintMachine::map_identity() const {
    packet_->check();
    return packet_->map;
}

const std::string& BlueprintMachine::collision() const {
    packet_->check();
    return packet_->walk;
}

// The receiver is still writing into these buffers until the packet is
// complete, so nothing is handed over before then.
std::vector<float> BlueprintMachine::take_geometry() {
    packet_->check();
    if (!packet_->complete()) return {};
    return std::move(packet_->geometry);
}

std::vector<uint8_t> BlueprintMachine::take_slide() {
    packet_->check();
    if (!packet_->complete()) return {};
    return std::move(packet_->slide);
}
int BlueprintMachine::channel() const { receive(); return static_cast<int>(status_.channel); }
std::size_t BlueprintMachine::reference() const { receive(); return static_cast<std::size_t>(status_.reference); }
bool BlueprintMachine::wall_enabled() const { receive(); return status_.wall != 0; }

void BlueprintMachine::verify_video_buffer(std::ostream& receipt) {
    NodusHeadlessFifoConfig fifo{};
    if (!video_buffer_ || !nodus_headless_get_edge_fifo_config(video_buffer_,video_buffer_edge_,&fifo) ||
        fifo.slots != 2 || fifo.top_k != 0)
        throw std::runtime_error("Missing the placed two-slot Nodus buffer edge");
    const auto make_frame = [](uint8_t value) {
        const uint64_t shape[] = {1};
        Tensor frame{nodus_tensor_create(NODUS_DTYPE_U8,1,shape)};
        if (!frame.id || nodus_tensor_write(frame.id,0,&value,1) != 1)
            throw std::runtime_error("Cannot allocate the verification frame");
        return std::exchange(frame.id,0);
    };
    Tensor first{make_frame(1)}, second{make_frame(2)}, refused{make_frame(3)};
    auto write = [&](Tensor& frame) {
        if (!nodus_headless_canvas_port_publish(video_buffer_,"frame_in",&frame.id,sizeof(frame.id))) return false;
        frame.id = 0;
        return true;
    };
    if (!write(first) || !write(second) || write(refused))
        throw std::runtime_error("The configured video edge did not apply backpressure at two frames");
    for (const uint8_t expected : {1, 2}) {
        Tensor frame;
        std::size_t size{};
        uint8_t value{};
        if (!nodus_headless_canvas_port_consume(video_buffer_,"frame_out",&frame.id,sizeof(frame.id),&size) ||
            size != sizeof(frame.id) || nodus_tensor_read(frame.id,0,&value,1) != 1 || value != expected)
            throw std::runtime_error("The video FIFO changed frame order");
    }
    const std::vector<uint8_t> source{90,110,130};
    if (send_video(source) != source) throw std::runtime_error("The projector received a different DVI frame");
    receipt << "The projector's buffer board used one native two-slot edge. The third write met backpressure.\n"
            << "The edge released frames in order, and the existing DVI transmitter reached the projector through the board.\n";
}

const std::vector<uint8_t>& BlueprintMachine::send_video(std::vector<uint8_t> pixels) {
    if (!video_tx_registered_ || pixels.empty()) throw std::runtime_error("Ceiling projector has no DVI-D signal");
    // The DVI transmitter carries the frame on the house's own ticks; the
    // projector shows whatever frame last arrived.
    const auto size = pixels.size();
    const uint64_t shape[]{size};
    Tensor frame{nodus_tensor_create(NODUS_DTYPE_U8,1,shape)};
    if (frame.id && nodus_tensor_write(frame.id,0,pixels.data(),size) == int64_t(size) &&
        nodus_headless_canvas_port_publish(canvas_,"blueprint_video",&frame.id,sizeof(frame.id))) frame.id = 0;
    receive();
    if (packet_->video_sink.size() != size) packet_->video_sink.assign(size,0);
    return packet_->video_sink;
}

void BlueprintMachine::control(int command) {
    // The press goes on the panel's wire; the transmitter takes it on its next run.
    const int64_t press = command;
    nodus_headless_canvas_port_publish(canvas_,"blueprint_press",&press,sizeof(press));
}

void BlueprintMachine::verify(std::ostream& receipt, const std::function<void()>& frame) {
    // Each press crosses the panel's wire on the house's own ticks.
    const auto press = [&](int command, const std::function<bool()>& applied) {
        control(command);
        for (int i = 0; i < 24 && !applied(); ++i) frame();
        return applied();
    };
    if (!press(2,[&] { return channel() == 1; })) throw std::runtime_error("Blueprint reference channel did not switch");
    const auto selected = reference();
    if (!press(4,[&] { return reference() == (selected+1)%card_count(); }))
        throw std::runtime_error("Blueprint did not advance to the next reference card");
    if (!press(3,[&] { return reference() == selected; }))
        throw std::runtime_error("Blueprint did not return to the selected reference card");
    press(1,[&] { return channel() == 0; });
    const auto previous = packet_->revision;
    control(5);
    for (int i = 0; i < 24 && (receive(), packet_->revision == previous); ++i) frame();
    if (channel() != 0 || packet_->revision != previous + 1)
        throw std::runtime_error("Blueprint map revision did not cross the fiber");
    receipt << "Blueprint " << board_ << ", LC map " << packet_->map << ", revision " << packet_->revision
            << ", delivered spawns " << packet_->spawns.size() << ", mesh bytes " << packet_->received
            << ", slide bytes " << packet_->slide_received << ", Reference cards " << cards_.size() << '\n';
}
} // namespace studio
