#include "studio_blueprint_machine.h"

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
constexpr char publish_id[] = "nodus.studio.blueprint.publish";
constexpr char receive_id[] = "nodus.studio.blueprint.receive";
constexpr char video_tx_id[] = "nodus.studio.blueprint.video_tx";
constexpr char video_rx_id[] = "nodus.studio.blueprint.video_rx";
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

int join(NodusHeadlessGraph* graph,int from,int output,int to,int input,int slots = 4) {
    return connect_fifo(graph,from,output,to,input,{8,slots,0,nodus_headless_abstract_tensor_type_id(),2,16,0});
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

struct FiberTool : ITool {
    void initialize(const ToolInitContext&) override {}
    void shutdown() override {}
    void tick(double, HostAPI&) override {}
    void render(RenderContext&) override {}
    int32_t row_port_count() const override { return 1; }
};
} // namespace

VideoRecorder::VideoRecorder(std::filesystem::path directory) : directory_(std::move(directory)) {}

VideoRecorder::~VideoRecorder() {
    if (active()) stop();
    finish(true);
}

std::string VideoRecorder::status() const {
    const auto format=mjpeg_ ? "MJPEG" : "APNG";
    if (active()) return std::string(format)+" · Recording "+std::to_string(frames_)+" frames";
    if (encoding()) return std::string(format)+" · Encoding "+std::to_string(frames_)+" frames";
    if (!state_.empty()) return std::string(format)+" · "+state_;
    return format;
}

bool VideoRecorder::control(std::string_view action,int steps) {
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

struct VideoMatrix::Switch final : FiberTool {
    explicit Switch(VideoMatrix& matrix) : matrix_(matrix) {}
    const char* id_cstr() const noexcept override { return matrix_.dt_relay_ ? dt_matrix_tool : video_matrix_tool; }
    const char* name_cstr() const noexcept override { return "Video matrix switch"; }
    int32_t row_port_count() const override { return matrix_.sources_+2*matrix_.sink_count_; }
    ToolRowPort row_port(int32_t pin) const override {
        const int sources = matrix_.sources_;
        const auto output_end = sources+matrix_.sink_count_;
        const bool selector = pin >= output_end;
        const bool in = pin < sources || selector;
        return {in ? ToolPortKind::Argument : ToolPortKind::Return,in ? 0.f : 1.f,
                .1f+.8f*pin/(row_port_count()-1), selector ? video_controls[pin-output_end] :
                    in ? video_inputs[pin] : video_outputs[pin-sources],
                static_cast<uint32_t>(selector ? sizeof(int64_t) : sizeof(VideoFrame))};
    }
    void execute_stack(ToolStackContext& context) override {
        context.succeeded = true;
        if (!context.row_ports) return;
        const auto& ports = *context.row_ports;
        const int sources = matrix_.sources_;
        for (int feed=0; feed<sources; ++feed) {
            VideoFrame frame{};
            std::size_t size{};
            while (ports.consume(ports.host,feed,&frame,sizeof(frame),&size)) {
                if (size != sizeof(frame) || frame.feed != unsigned(feed)) {
                    context.succeeded = false;
                    return;
                }
                if (feed==slime_feed && frame.sequence && frame.sequence<=matrix_.slime_mixer_connected_after_) continue;
                matrix_.inputs_[feed] = frame;
            }
        }
        for (int sink=0; sink<matrix_.sink_count_; ++sink) {
            size_t size{};
            int64_t steps{};
            const auto selector = sources+matrix_.sink_count_+sink;
            while (ports.consume(ports.host,selector,&steps,sizeof(steps),&size)) {
                if (size != sizeof(steps)) { context.succeeded = false; return; }
                auto& state = *matrix_.selection_[sink];
                const auto positions = matrix_.source_positions(sink);
                state = (state+steps%positions+positions)%positions;
            }
            if (sink == VideoMatrix::tv_sink && !matrix_.tv_connected_) continue;
            const auto source = matrix_.selected(sink);
            auto frame = source < sources ? matrix_.inputs_.at(source) : VideoFrame{};
            if (matrix_.dt_relay_) frame.feed=slime_feed;
            if (frame.sequence == matrix_.delivered_[sink] && source == matrix_.routes_[sink]) continue;
            if (ports.can_publish(ports.host,sink+sources,1) && ports.publish(ports.host,sink+sources,&frame,sizeof(frame))) {
                matrix_.routes_[sink] = source;
                matrix_.delivered_[sink] = frame.sequence;
            }
        }
    }
    VideoMatrix& matrix_;
};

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
    registered_ = tool_registry_global().register_tool({tool,"Video matrix switch",ToolCaps::None,{},
        [this] { return row(new Switch(*this)); }});
    const auto table = module(canvas_,"Video matrix board");
    constexpr auto schema = "nodus.table-class.v1\nclass VideoMatrix\nfield shell_source int64 1\n"
                            "field projector_source int64 1\nfield tv_source int64 1\n";
    const auto chip = table < 0 ? -1 : nodus_headless_bind_plugin_tool(canvas_,table,tool);
    constexpr auto relay_schema="nodus.table-class.v1\nclass DtVideoMatrix\nfield dt_output_source int64 1\n";
    if (!registered_ || chip < 0 || !nodus_headless_set_module_class(canvas_,table,dt_relay_ ? relay_schema : schema))
        throw std::runtime_error("Cannot mount the video matrix board");
    for (int sink=0; sink<sink_count_; ++sink) {
        uint64_t count{};
        const char* type{};
        selection_[sink] = static_cast<int64_t*>(nodus_headless_module_object_field(
            canvas_,table,dt_relay_ ? "dt_output_source" : video_routes[sink],&count,&type));
        if (!selection_[sink] || count != 1 || !type || std::string_view(type) != "int64")
            throw std::runtime_error("Missing video matrix selector");
    }
    for (int sink=1;sink<sink_count_;++sink) *selection_[sink] = sources_; // Blueprint or TV off.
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
    const auto rack_pin = nodus_headless_canvas_port_count(compute.canvas);
    const auto generated = nodus_headless_declare_canvas_port(map.canvas,"console_frame",1,1);
    const auto dvi = nodus_headless_declare_canvas_port(map.canvas,"console_dvi",0,1);
    const auto receive = nodus_headless_declare_canvas_port(compute.canvas,"map_dvi",1,1);
    if (generated < 0 || dvi < 0 || receive < 0 ||
        !nodus_headless_row_canvas(house,map.holder,map.row) ||
        !nodus_headless_row_canvas(house,compute.holder,compute.row) ||
        !nodus_headless_row_canvas(compute.canvas,matrix.holder,matrix.row))
        throw std::runtime_error("Cannot expose the Map Console DVI contacts");
    const auto map_boundary = nodus_headless_canvas_root_module(map.canvas);
    connect_fifo(map.canvas,map_boundary,generated,map_boundary,dvi,video_fifo);
    router.map_link_ = house;
    router.map_edge_ = {map.holder,port(map.row,map_pin),compute.holder,port(compute.row,rack_pin)};
    connect_fifo(house,map.holder,port(map.row,map_pin),compute.holder,port(compute.row,rack_pin),video_fifo);
    connect_fifo(compute.canvas,nodus_headless_canvas_root_module(compute.canvas),receive,
                 matrix.holder,port(matrix.row,router.map_input_contact()),video_fifo);
    router.attach_map_console(map.canvas);
}

bool VideoMatrix::map_dvi_seated() const {
    return map_link_ && gp_canvas_find_edge(nodus_headless_canvas_context(map_link_),&map_edge_) >= 0;
}

bool VideoMatrix::seat_map_dvi(bool seated) {
    if (!map_link_) return false;
    const auto edge = gp_canvas_find_edge(nodus_headless_canvas_context(map_link_),&map_edge_);
    if (seated && edge < 0)
        connect_fifo(map_link_,map_edge_.a_module,map_edge_.a_contact_idx,
                     map_edge_.b_module,map_edge_.b_contact_idx,video_fifo);
    if (!seated && edge >= 0) {
        inputs_[map_console_feed] = {};
        return nodus_headless_remove_edge(map_link_,edge) != 0;
    }
    return true;
}
void VideoMatrix::attach_slime_dvi(NodusHeadlessGraph* graph,GP_CanvasEdgeDesc edge,
                                    NodusHeadlessGraph* producer,const VideoMatrix& relay) {
    slime_rack_ = graph;
    slime_producer_ = producer;
    slime_relay_ = &relay;
    slime_edge_ = edge;
    seat_slime_dvi(true);
}

bool VideoMatrix::slime_dvi_seated() const {
    return slime_rack_ && gp_canvas_find_edge(nodus_headless_canvas_context(slime_rack_),&slime_edge_) >= 0;
}

bool VideoMatrix::seat_slime_dvi(bool seated) {
    if (!slime_rack_) return false;
    const auto edge = gp_canvas_find_edge(nodus_headless_canvas_context(slime_rack_),&slime_edge_);
    if (seated && edge < 0) {
        connect_fifo(slime_rack_,slime_edge_.a_module,slime_edge_.a_contact_idx,
                     slime_edge_.b_module,slime_edge_.b_contact_idx,video_fifo);
        // The replacement FIFO only owes the texture producer new frames.
        // Earlier packets may still reach the VCR on its separate link.
        slime_mixer_connected_after_=slime_published_;
    }
    if (!seated && edge >= 0) {
        inputs_[slime_feed] = {};
        return nodus_headless_remove_edge(slime_rack_,edge) != 0;
    }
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
    seat_tv_dvi(true);
}

bool VideoMatrix::seat_tv_dvi(bool seated) {
    if (!tv_) return false;
    if (seated == tv_connected_) return true;
    if (seated) {
        connect_fifo(tv_rack_,tv_edge_.a_module,tv_edge_.a_contact_idx,tv_edge_.b_module,tv_edge_.b_contact_idx,video_fifo);
        routes_[tv_sink] = -1;
    } else {
        const auto edge = gp_canvas_find_edge(nodus_headless_canvas_context(tv_rack_),&tv_edge_);
        if (edge < 0 || !nodus_headless_remove_edge(tv_rack_,edge)) return false;
        receive();
        outputs_[tv_sink] = {};
    }
    tv_connected_ = seated;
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
        vcr_frame_={};
    }
    vcr_connected_=seated;
    return true;
}

VideoFrame VideoMatrix::take_vcr_frame() {
    if (vcr_connected_ && vcr_->due()) return std::exchange(vcr_frame_,{});
    return {};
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
            if (vcr_connected_ && vcr_->active()) vcr_frame_=frame;
        }
        if (!vcr_->active()) vcr_frame_={};
    }
    for (int sink=0; sink<sink_count_; ++sink) {
        VideoFrame frame{};
        std::size_t size{};
        if (sink == tv_sink && !tv_connected_) continue;
        auto* input = canvas_;
        const auto* port = video_outputs[sink];
        if (sink == projector_sink && projector_) {
            input = projector_;
            port = "live_frame";
        } else if (sink == tv_sink) {
            input = tv_;
            port = "tv_frame";
        }
        while (nodus_headless_canvas_port_consume(input,port,&frame,sizeof(frame),&size)) {
            if (size != sizeof(frame)) throw std::runtime_error("Invalid video matrix output packet");
            outputs_[sink] = frame;
        }
    }
}

bool VideoMatrix::retains(VideoFrame frame) const {
    const auto same = [frame](VideoFrame current) { return current.sequence == frame.sequence; };
    const bool mixer_pending=(frame.feed!=slime_feed ||
        (slime_dvi_seated() && (!slime_relay_ || slime_relay_->selected(shell_sink)==0) &&
         frame.sequence>slime_mixer_connected_after_)) &&
        inputs_.at(frame.feed).sequence<=frame.sequence;
    const bool vcr_pending=frame.feed==slime_feed && vcr_connected_ && slime_dvi_seated() &&
        (!slime_relay_ || slime_relay_->selected(shell_sink)==0) && vcr_seen_<frame.sequence;
    return frame.sequence && (mixer_pending || vcr_pending ||
        same(vcr_frame_) || std::any_of(outputs_.begin(),outputs_.end(),same) ||
        std::find(delivered_.begin(),delivered_.end(),frame.sequence) != delivered_.end());
}

void BlueprintMachine::wire_live_projector(NodusHeadlessGraph* house,Endpoint compute,Endpoint matrix,
                                           Endpoint projector,VideoMatrix& router) {
    const auto compute_pin = nodus_headless_canvas_port_count(compute.canvas);
    const auto projector_pin = nodus_headless_canvas_port_count(projector.canvas);
    const auto transmit = nodus_headless_declare_canvas_port(compute.canvas,"live_projector",0,1);
    const auto input = nodus_headless_declare_canvas_port(projector.canvas,"live_video",1,1);
    const auto output = nodus_headless_declare_canvas_port(projector.canvas,"live_frame",0,1);
    if (transmit < 0 || input < 0 || output < 0 ||
        !nodus_headless_row_canvas(compute.canvas,matrix.holder,matrix.row) ||
        !nodus_headless_row_canvas(house,compute.holder,compute.row) ||
        !nodus_headless_row_canvas(house,projector.holder,projector.row))
        throw std::runtime_error("Cannot wire the matrix to the projector video input board");
    const auto lens = nodus_headless_canvas_root_module(projector.canvas);
    connect_fifo(compute.canvas,matrix.holder,port(matrix.row,router.output_contacts_[VideoMatrix::projector_sink]),
                 nodus_headless_canvas_root_module(compute.canvas),transmit,video_fifo);
    connect_fifo(house,compute.holder,port(compute.row,compute_pin),
                 projector.holder,port(projector.row,projector_pin),video_fifo);
    connect_fifo(projector.canvas,lens,input,lens,output,video_fifo);
    router.attach_projector(projector.canvas);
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
    struct Publisher;
    struct Receiver;
    struct VideoOut;
    struct VideoIn;
};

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

struct BlueprintMachine::Transport::Publisher final : FiberTool {
    explicit Publisher(Transport& t) : data(t) {}
    const char* id_cstr() const noexcept override { return publish_id; }
    const char* name_cstr() const noexcept override { return "Blueprint LC transmitter"; }
    ToolRowPort row_port(int32_t) const override { return {ToolPortKind::Return, 1.f, .5f, "fiber", 8}; }
    void execute_stack(ToolStackContext& context) override {
        try { execute(context); }
        catch (const std::exception& e) { data.send_error = e.what(); context.succeeded = false; }
    }
    void execute(ToolStackContext& context) {
        if (!context.object || !context.row_ports || !data.send_error.empty()) return;
        const auto scalar = [&](const char* key) -> int64_t& {
            uint64_t n{}; const char* storage{};
            return *static_cast<int64_t*>(context.object->field(context.object->host, key, &n, &storage));
        };
        // The control slot is a mailbox of up to eight presses, one per byte, in order; all are taken each run.
        auto& presses = scalar("control");
        auto& revision = scalar("revision");
        for (auto box = static_cast<uint64_t>(presses); box; box >>= 8) {
            const auto command = static_cast<int>(box & 0xff);
            if (command == 1 || command == 2) scalar("channel") = command-1;
            if (command == 3 || command == 4) {
                auto& selected = scalar("reference");
                const auto count = scalar("cards");
                if (count) selected = (selected + (command == 4 ? 1 : count-1)) % count;
            }
            if (command == 5) ++revision;
            if (command == 6) scalar("wall") = !scalar("wall");
        }
        presses = 0;
        const auto& fiber = *context.row_ports;
        // Send for as long as the fiber accepts packets. A refused packet stays pending for the next run.
        while (fiber.can_publish && fiber.can_publish(fiber.host, 0, 1)) {
            if (pending.id) pending.send(fiber, bytes);
            else if (scalar("published") != revision) {
                std::ifstream input(data.folder/"blueprint-map.txt", std::ios::binary);
                if (!input) throw std::runtime_error("Cannot open Blueprint map data");
                const std::string text{std::istreambuf_iterator<char>(input), {}};
                if (text.size() > block_bytes) throw std::runtime_error("Blueprint map manifest exceeds one fiber packet");
                const auto header = "nodus.blueprint.map.v1\n" + std::to_string(revision) + " ";
                bytes.assign(1, 'M');
                bytes.insert(bytes.end(), header.begin(), header.end());
                bytes.insert(bytes.end(), text.begin(), text.end());
                pending.send(fiber, bytes);
                scalar("published") = revision;
            } else if (block(mesh, "geometry.f32", 'G') || block(slide, "blueprint-projection.bmp", 'S'))
                pending.send(fiber, bytes);
            else return;
            if (pending.id) return;
        }
    }
    bool block(std::ifstream& file, const char* asset, uint8_t kind) {
        if (!file.is_open()) {
            file.open(data.folder/asset, std::ios::binary);
            if (!file) throw std::runtime_error("Cannot open Blueprint fiber asset");
        }
        if (file.eof()) return false;
        bytes.resize(1+block_bytes);
        bytes.front() = kind;
        file.read(reinterpret_cast<char*>(bytes.data()+1), block_bytes);
        const auto n = file.gcount();
        if (file.bad()) throw std::runtime_error("Cannot read Blueprint fiber asset");
        bytes.resize(1+n);
        return n > 0;
    }
    Transport& data;
    Tensor pending;
    std::vector<uint8_t> bytes;
    std::ifstream mesh, slide;
};

struct BlueprintMachine::Transport::Receiver final : FiberTool {
    explicit Receiver(Transport& t) : data(t) {}
    const char* id_cstr() const noexcept override { return receive_id; }
    const char* name_cstr() const noexcept override { return "Walk / Collide LC receiver"; }
    ToolRowPort row_port(int32_t) const override { return {ToolPortKind::Argument, 0.f, .5f, "fiber", 8}; }
    void execute_stack(ToolStackContext& context) override {
        try { execute(context); }
        catch (const std::exception& e) { data.receive_error = e.what(); context.succeeded = false; }
    }
    void execute(ToolStackContext& context) {
        if (!context.row_ports || !data.receive_error.empty()) return;
        const auto& fiber = *context.row_ports;
        // Take every packet the fiber holds, in order.
        for (;;) {
            Tensor token;
            std::size_t n{};
            if (!fiber.consume(fiber.host, 0, &token.id, sizeof(token.id), &n)) return;
            NodusTensorDesc desc{};
            uint8_t kind{};
            if (n != sizeof(token.id) || nodus_tensor_describe(token.id, &desc) != NODUS_OK ||
                desc.dtype != NODUS_DTYPE_U8 || desc.rank != 1 || desc.shape[0] < 2 || desc.shape[0] > 1+block_bytes ||
                nodus_tensor_read(token.id, 0, &kind, 1) != 1)
                throw std::runtime_error("Invalid Blueprint fiber packet");
            const auto payload = desc.shape[0]-1;
            if (kind == 'M') {
                std::string message(payload, '\0');
                if (nodus_tensor_read(token.id, 1, message.data(), payload) != int64_t(payload))
                    throw std::runtime_error("Incomplete Blueprint map packet");
                data.metadata(message);
            } else if (kind == 'G' && data.received <= data.mesh_bytes && payload <= data.mesh_bytes-data.received) {
                auto* target = reinterpret_cast<uint8_t*>(data.geometry.data()) + data.received;
                if (nodus_tensor_read(token.id, 1, target, payload) != int64_t(payload))
                    throw std::runtime_error("Incomplete Blueprint mesh block");
                data.received += payload;
            } else if (kind == 'S' && data.slide_received <= data.slide_bytes &&
                       payload <= data.slide_bytes-data.slide_received) {
                if (nodus_tensor_read(token.id, 1, data.slide.data()+data.slide_received, payload) != int64_t(payload))
                    throw std::runtime_error("Incomplete Blueprint slide block");
                data.slide_received += payload;
            } else throw std::runtime_error("Unexpected Blueprint fiber payload");
        }
    }
    Transport& data;
};

struct BlueprintMachine::Transport::VideoOut final : FiberTool {
    explicit VideoOut(Transport& t) : data(t) {}
    const char* id_cstr() const noexcept override { return video_tx_id; }
    const char* name_cstr() const noexcept override { return "Blueprint DVI-D output"; }
    ToolRowPort row_port(int32_t) const override { return {ToolPortKind::Return, 1.f, .5f, "frame", 8}; }
    void execute_stack(ToolStackContext& context) override {
        if (!context.row_ports || data.video_source.empty()) return;
        const auto& cable = *context.row_ports;
        if (!cable.can_publish(cable.host, 0, 1)) return;
        pending.send(cable, data.video_source);
        if (!pending.id) data.video_source.clear();
    }
    Transport& data;
    Tensor pending;
};

struct BlueprintMachine::Transport::VideoIn final : FiberTool {
    explicit VideoIn(Transport& t) : data(t) {}
    const char* id_cstr() const noexcept override { return video_rx_id; }
    const char* name_cstr() const noexcept override { return "Ceiling projector DVI-D input"; }
    ToolRowPort row_port(int32_t) const override { return {ToolPortKind::Argument, 0.f, .5f, "frame", 8}; }
    void execute_stack(ToolStackContext& context) override {
        if (!context.row_ports) return;
        const auto& cable = *context.row_ports;
        Tensor frame;
        std::size_t n{};
        if (!cable.consume(cable.host, 0, &frame.id, sizeof(frame.id), &n)) return;
        NodusTensorDesc desc{};
        if (n != sizeof(frame.id) || nodus_tensor_describe(frame.id, &desc) != NODUS_OK ||
            desc.dtype != NODUS_DTYPE_U8 || desc.rank != 1 || !desc.shape[0] || desc.shape[0] > 64*1024*1024)
            throw std::runtime_error("Invalid DVI-D frame");
        data.video_sink.resize(desc.shape[0]);
        if (nodus_tensor_read(frame.id, 0, data.video_sink.data(), desc.shape[0]) != int64_t(desc.shape[0]))
            throw std::runtime_error("Incomplete DVI-D frame");
        ++data.video_frames;
    }
    Transport& data;
};

BlueprintMachine::BlueprintMachine(std::string board) : packet_(std::make_unique<Transport>()), board_(std::move(board)) {}

BlueprintMachine::~BlueprintMachine() {
    if (publisher_registered_) tool_registry_global().unregister_tool(publish_id);
    if (receiver_registered_) tool_registry_global().unregister_tool(receive_id);
    if (video_tx_registered_) tool_registry_global().unregister_tool(video_tx_id);
    if (video_rx_registered_) tool_registry_global().unregister_tool(video_rx_id);
}

int64_t& BlueprintMachine::field(const char* name) const {
    uint64_t count{};
    const char* type{};
    auto* value = nodus_headless_module_object_field(canvas_, table_, name, &count, &type);
    if (!value || count != 1 || !type || std::string_view(type) != "int64")
        throw std::runtime_error("Blueprint state field unavailable");
    return *static_cast<int64_t*>(value);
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
    auto& registry = tool_registry_global();
    publisher_registered_ = registry.register_tool({publish_id, "Blueprint LC transmitter", ToolCaps::None, {},
        [this] { return row(new Transport::Publisher(*packet_)); }});
    receiver_registered_ = registry.register_tool({receive_id, "Walk / Collide LC receiver", ToolCaps::None, {},
        [this] { return row(new Transport::Receiver(*packet_)); }});
    if (!publisher_registered_ || !receiver_registered_) throw std::runtime_error("Cannot register Blueprint circuit");
    table_ = module(canvas_, board_);
    const int receiver = module(sink.canvas, "Walk / Collide LC receiver");
    if (table_ < 0 || receiver < 0 ||
        !nodus_headless_set_module_class(canvas_, table_, state_schema))
        throw std::runtime_error("Cannot mount Blueprint circuits");
    const int tx = nodus_headless_bind_plugin_tool(canvas_, table_, publish_id);
    const int rx = nodus_headless_bind_plugin_tool(sink.canvas, receiver, receive_id);
    const int output = nodus_headless_declare_canvas_port(canvas_, "fiber", 0, 1);
    const int input = nodus_headless_declare_canvas_port(sink.canvas, "blueprint", 1, 1);
    if (tx < 0 || rx < 0 || output < 0 || input < 0) throw std::runtime_error("Cannot wire Blueprint ports");
    join(canvas_, table_, port(tx), nodus_headless_canvas_root_module(canvas_), output);
    join(sink.canvas, nodus_headless_canvas_root_module(sink.canvas), input, receiver, port(rx));
    if (video.canvas) {
        video_tx_registered_ = registry.register_tool({video_tx_id, "Blueprint DVI-D output", ToolCaps::None, {},
            [this] { return row(new Transport::VideoOut(*packet_)); }});
        video_rx_registered_ = registry.register_tool({video_rx_id, "Ceiling projector DVI-D input", ToolCaps::None, {},
            [this] { return row(new Transport::VideoIn(*packet_)); }});
        if (!video_tx_registered_ || !video_rx_registered_) throw std::runtime_error("Cannot register DVI-D circuit");
        const int projector = module(video.canvas, video_board);
        if (projector < 0) throw std::runtime_error("Cannot mount ceiling projector input board");
        const int video_tx = nodus_headless_bind_plugin_tool(canvas_, table_, video_tx_id);
        const int video_rx = nodus_headless_bind_plugin_tool(video.canvas, projector, video_rx_id);
        const int dvi_out = nodus_headless_declare_canvas_port(canvas_, "dvi", 0, 1);
        const int dvi_in = nodus_headless_declare_canvas_port(video.canvas, "dvi", 1, 1);
        if (video_tx < 0 || video_rx < 0 || dvi_out < 0 || dvi_in < 0)
            throw std::runtime_error("Cannot wire DVI-D ports");
        join(canvas_, table_, port(video_tx), nodus_headless_canvas_root_module(canvas_), dvi_out);
        const int video_root = nodus_headless_canvas_root_module(video.canvas);
        if (buffer.canvas) {
            const auto frame_in = nodus_headless_declare_canvas_port(buffer.canvas,"frame_in",1,1);
            const auto frame_out = nodus_headless_declare_canvas_port(buffer.canvas,"frame_out",0,1);
            const auto root_port = nodus_headless_canvas_root_module(buffer.canvas);
            if (frame_in < 0 || frame_out < 0 || !nodus_headless_row_canvas(video.canvas,buffer.holder,buffer.row))
                throw std::runtime_error("Cannot mount the projector's video buffer board");
            video_buffer_edge_ = join(buffer.canvas,root_port,frame_in,root_port,frame_out,buffer_slots);
            video_buffer_ = buffer.canvas;
            join(video.canvas,video_root,dvi_in,buffer.holder,port(buffer.row));
            join(video.canvas,buffer.holder,port(buffer.row,1),projector,port(video_rx));
        } else {
            join(video.canvas,video_root,dvi_in,projector,port(video_rx));
        }
        nodus_headless_row_canvas(house, video.holder, video.row);
        join(house, source.holder, port(source.row, 1), video.holder, port(video.row));
    }
    nodus_headless_row_canvas(house, source.holder, source.row);
    nodus_headless_row_canvas(house, sink.holder, sink.row);
    join(house, source.holder, port(source.row), sink.holder, port(sink.row));
    field("cards") = cards_.size();
    field("revision") = 1;
    // Boot only wires. The map, the geometry and the slide cross the fiber on
    // the house's ordinary frame ticks; delivered() says when they have all arrived.
}

bool BlueprintMachine::delivered() const {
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
int BlueprintMachine::channel() const { return static_cast<int>(field("channel")); }
std::size_t BlueprintMachine::reference() const { return static_cast<std::size_t>(field("reference")); }
bool BlueprintMachine::wall_enabled() const { return field("wall") != 0; }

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
    packet_->video_source = std::move(pixels);
    if (packet_->video_sink.size() != size) packet_->video_sink.assign(size,0);
    return packet_->video_sink;
}

void BlueprintMachine::control(int command) {
    // Append the press to the control mailbox; the transmitter takes every press in its next run.
    auto& box = field("control");
    for (int shift = 0; shift < 64; shift += 8)
        if (!((static_cast<uint64_t>(box) >> shift) & 0xff)) {
            box = static_cast<int64_t>(static_cast<uint64_t>(box) | (static_cast<uint64_t>(command & 0xff) << shift));
            return;
        }
}

void BlueprintMachine::verify(std::ostream& receipt, const std::function<void()>& frame) {
    control(2);
    if (channel() != 1) throw std::runtime_error("Blueprint reference channel did not switch");
    const auto selected = reference();
    control(4);
    if (reference() != (selected+1)%card_count())
        throw std::runtime_error("Blueprint did not advance to the next reference card");
    control(3);
    if (reference() != selected) throw std::runtime_error("Blueprint did not return to the selected reference card");
    control(1);
    const auto previous = packet_->revision;
    control(5);
    for (int i = 0; i < 24 && packet_->revision == previous; ++i) frame();
    if (channel() != 0 || packet_->revision != previous + 1)
        throw std::runtime_error("Blueprint map revision did not cross the fiber");
    receipt << "Blueprint " << board_ << ", LC map " << packet_->map << ", revision " << packet_->revision
            << ", delivered spawns " << packet_->spawns.size() << ", mesh bytes " << packet_->received
            << ", slide bytes " << packet_->slide_received << ", Reference cards " << cards_.size() << '\n';
}
} // namespace studio
