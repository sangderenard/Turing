#include "studio_view_rack.h"
#include "studio_map_machine.h"

#include "tool_registry.h"
#include "python_row_tool.h"
#include "turing_product_adopter.h"
#include "common/tensors/abstraction/tensor_abi.h"

#include <algorithm>
#include <deque>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <limits>
#include <numbers>
#include <span>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace studio {
namespace {
constexpr const char* names[]{"nodus.studio.geometry.bounds", "nodus.studio.geometry.pose",
                             "nodus.studio.geometry.camera", "nodus.studio.geometry.filter",
                             "nodus.studio.geometry.emissive_input", "nodus.studio.geometry.emissive_output"};
constexpr std::array<int,6> board_ports{2,4,13,12,1,1};
// The Player Camera's display pin: window width, height, and the player's exposure.
using CameraDisplay = std::array<double,3>;
constexpr std::size_t emissive_batch = 512;
constexpr std::array<const char*,6> importance_fields{
    "delta_x","delta_y","delta_z","light_radius","viewer_radius","overlap_margin_m2"};
constexpr char camera_schema[] = "nodus.table-class.v1\nclass PlayerCamera\n"
    "field fov float64 1\nfield aspect float64 1\nfield exposure float64 1\n"
    "field tile_x float64 1\nfield tile_y float64 1\nfield light float64 1\n"
    "field lens int64 1\nfield focus int64 1\nfield iris int64 1\nfield back int64 1\n"
    "field finder int64 1\n";
constexpr char filter_schema[] = "nodus.table-class.v1\nclass GeometryFilter\nfield mesh_detail int64 1\n"
    "field sampled_visibility int64 1\n";
constexpr char head_tool[] = "nodus.studio.camera.head";
constexpr char head_schema[] = "nodus.table-class.v1\nclass StudioCameraHead\n"
    "field pose float64 7\nfield view int64 1\n"
    "field lens int64 1\nfield focus int64 1\nfield iris int64 1\nfield back int64 1\n";
constexpr std::array<std::string_view,5> camera_controls{"lens","focus","iris","back","finder"};

std::size_t camera_control_index(std::string_view action) {
    return std::size_t(std::find(camera_controls.begin(),camera_controls.end(),action)-camera_controls.begin());
}

int add_table(NodusHeadlessGraph* canvas, const std::string& identity) {
    GP_CanvasModuleDesc module{};
    module.w = 420;
    module.h = 220;
    std::snprintf(module.label, sizeof(module.label), "%s", identity.c_str());
    const auto table = nodus_headless_add_module(canvas, &module);
    if (table < 0) throw std::runtime_error("Cannot mount view rack board " + identity);
    return table;
}

int contact(int row, int ordinal) {
    return GP_CANVAS_ROW_PORT_CONTACT_BASE + row*GP_CANVAS_ROW_PORT_STRIDE + ordinal;
}

int connect(NodusHeadlessGraph* canvas, int from, int output, int to, int input,
            const ViewRack::Fiber& policy = {"",4,0}, bool on_change = false) {
    GP_CanvasEdgeDesc edge{from,output,to,input};
    const NodusHeadlessFifoConfig fifo{8,policy.slots,policy.keep,nodus_headless_abstract_tensor_type_id(),2,16,0};
    const auto link = nodus_headless_add_edge(canvas, &edge, 0);
    if (link < 0 || !nodus_headless_configure_edge_fifo(canvas, link, &fifo))
        throw std::runtime_error("Cannot wire a view rack optical FIFO");
    NodusHeadlessFifoConfig actual{};
    if (!nodus_headless_get_edge_fifo_config(canvas,link,&actual) ||
        actual.slots != policy.slots || actual.top_k != policy.keep)
        throw std::runtime_error("View FIFO contract mismatch for " + policy.plug);
    if (on_change && !nodus_headless_set_edge_on_change(canvas,link,1))
        throw std::runtime_error("Cannot set " + policy.plug + " to advance on change");
    return link;
}

struct Port {
    BlueprintMachine::Endpoint endpoint;
    int table, row, pin;
    int expose(const char* name, bool input, const ViewRack::Fiber& policy, bool on_change = false) const {
        auto* graph = endpoint.canvas;
        const auto ordinal = nodus_headless_canvas_port_count(graph);
        const auto link = nodus_headless_declare_canvas_port(graph, name, input ? 1 : 0, 1);
        const auto root = nodus_headless_canvas_root_module(graph);
        if (link < 0) throw std::runtime_error("Cannot expose a view rack optical port");
        if (input) connect(graph, root, link, table, contact(row,pin),policy,on_change);
        else connect(graph, table, contact(row,pin), root, link,policy,on_change);
        return contact(endpoint.row, ordinal);
    }
};

struct Tensor {
    uint64_t id{};
    ~Tensor() { if (id) nodus_tensor_destroy(id); }
};

bool publish(const ToolRowPortAccess& cable, int pin, std::span<const double> values) {
    if (!cable.can_publish(cable.host, pin, 1)) return false;
    Tensor packet;
    const uint64_t shape[]{values.size()};
    const auto size = values.size()*sizeof(double);
    packet.id = nodus_tensor_create(NODUS_DTYPE_F64, 1, shape);
    if (!packet.id || nodus_tensor_write(packet.id, 0, values.data(), size) != int64_t(size))
        throw std::runtime_error("Cannot write view rack optical tensor");
    if (!cable.publish(cable.host, pin, &packet.id, sizeof(packet.id))) return false;
    packet.id = 0;
    return true;
}

bool receive(const ToolRowPortAccess& cable, int pin, std::vector<double>& values) {
    Tensor packet;
    std::size_t bytes{};
    if (!cable.consume(cable.host, pin, &packet.id, sizeof(packet.id), &bytes)) return false;
    NodusTensorDesc shape{};
    if (bytes != sizeof(packet.id) || nodus_tensor_describe(packet.id, &shape) != NODUS_OK ||
        shape.dtype != NODUS_DTYPE_F64 || shape.rank != 1 || !shape.shape[0] || shape.shape[0] > (1u<<24))
        throw std::runtime_error("Invalid view rack optical tensor");
    values.resize(shape.shape[0]);
    const auto size = values.size()*sizeof(double);
    if (nodus_tensor_read(packet.id, 0, values.data(), size) != int64_t(size))
        throw std::runtime_error("Incomplete view rack optical tensor");
    return true;
}

class BoardRow final : public ITool {
public:
    using Step = std::function<void(const ToolRowPortAccess&)>;
    BoardRow(int kind, Step step, std::string& error) : kind_(kind), step_(std::move(step)), error_(error) {}
    const char* id_cstr() const noexcept override { return names[kind_]; }
    const char* name_cstr() const noexcept override { return names[kind_]; }
    void initialize(const ToolInitContext&) override {}
    void shutdown() override {}
    void tick(double, HostAPI&) override {}
    void render(RenderContext&) override {}
    int32_t row_port_count() const override { return board_ports[kind_]; }
    ToolRowPort row_port(int32_t pin) const override {
        static constexpr const char* ports[][13]{{"bounds","backup"},{"pose","override","camera_pose","walker_override"},
            {"view","plan","backup","phong","head_pose","groups","shadow_views","shadow_masks","importance","phong_importance",
             "display","walker","geometry_pose"},
            {"bounds","pose","view","plan","override","emissive_result","emissive_view",
             "group_mask","shadow_views","shadow_masks","importance","room_proximity"},
            {"emissive_view"},{"emissive_result"}};
        if (kind_ == 2 && pin == 10) return {ToolPortKind::Argument,0.f,.95f,"display",sizeof(CameraDisplay)};
        if (kind_ == 2 && pin == 11) return {ToolPortKind::Argument,0.f,.05f,"walker",8};
        const bool input = (kind_ == 1 && (pin == 1 || pin == 2)) || (kind_ == 2 && (pin == 1 || pin == 2 || pin == 4 || pin == 7 || pin == 8)) ||
                           (kind_ == 3 && (pin < 3 || pin == 5 || pin == 7 || pin == 8 || pin == 11)) || kind_ == 4;
        return {input ? ToolPortKind::Argument : ToolPortKind::Return, input ? 0.f : 1.f, .1f+.8f*pin/board_ports[kind_],
                ports[kind_][pin], 8};
    }
    void execute_stack(ToolStackContext& context) override {
        if (!context.row_ports || !error_.empty()) return;
        try { step_(*context.row_ports); }
        catch (const std::exception& error) { error_ = error.what(); context.succeeded = false; }
    }
private:
    int kind_;
    Step step_;
    std::string& error_;
};

class CameraHeadRow final : public ITool {
public:
    const char* id_cstr() const noexcept override { return head_tool; }
    const char* name_cstr() const noexcept override { return "Studio camera head"; }
    void initialize(const ToolInitContext&) override {}
    void shutdown() override {}
    void tick(double,HostAPI&) override {}
    void render(RenderContext&) override {}
    int32_t row_port_count() const override { return 1; }
    ToolRowPort row_port(int32_t) const override { return {ToolPortKind::Return,1.f,.5f,"pose",8}; }
    void execute_stack(ToolStackContext& context) override {
        if (!context.row_ports || !context.object) return;
        const auto& object = *context.object;
        uint64_t count{};
        const char* storage{};
        auto* requested = static_cast<int64_t*>(object.field(object.host,"view",&count,&storage));
        if (!requested || !*requested) return;
        const auto* pose = static_cast<double*>(object.field(object.host,"pose",&count,&storage));
        if (!pose || count != 7) { context.succeeded = false; return; }
        if (publish(*context.row_ports,0,std::vector<double>(pose,pose+count))) *requested = 0;
    }
};

constexpr double near_plane = .055, far_plane = 175.; // Studio camera clip planes.
constexpr std::size_t box_values = 12;
// Negative tags distinguish layout and pose payloads on their ordered fibers
// and validate the dedicated shadow and group snapshot inputs.
constexpr double shadow_packet = -1.;
constexpr double layout_packet = -2.;
constexpr double rendered_poses_packet = -3.;
constexpr double group_packet = -4.;
constexpr double light_influence_packet = -6.;
constexpr double view_with_light_packet = -7.;
constexpr double light_influence_threshold = 1e-5;
constexpr std::size_t light_view_header = 10;

bool publish_view(const ToolRowPortAccess& ports,int pin,std::span<const double> view,
                  std::vector<double>& light) {
    if (light.empty()) return !view.empty() && publish(ports,pin,view);
    if (view.empty()) {
        if (!publish(ports,pin,light)) return false;
    } else {
        std::vector<double> packet(view.begin(),view.end());
        packet.insert(packet.end(),light.begin(),light.end());
        packet.insert(packet.end(),{double(view.size()),view_with_light_packet});
        if (!publish(ports,pin,packet)) return false;
    }
    light.clear();
    return true;
}

std::vector<double> split_light_view(std::vector<double>& view) {
    if (view.back()==light_influence_packet) return std::exchange(view,{});
    if (view.back()!=view_with_light_packet) return {};
    if (view.size()<5) throw std::runtime_error("Incomplete camera and light packet");
    const auto width=view[view.size()-2];
    if (width<1. || width>double(view.size()-4) || width!=std::floor(width) ||
        view[view.size()-3]!=light_influence_packet)
        throw std::runtime_error("Invalid camera and light packet");
    std::vector<double> light(view.begin()+std::size_t(width),view.end()-2);
    view.resize(std::size_t(width));
    return light;
}

class VisibilityChip {
public:
    explicit VisibilityChip(const std::filesystem::path& folder)
        : folder_(folder.generic_u8string()), interpreter_(descriptor(folder)) {}

    std::vector<double> run(std::span<const float> mesh,std::span<const double> layout,std::span<const Mat> poses,
                            std::span<const double> view,std::span<const double> allowed,std::size_t count) {
        const std::array<std::byte,1> retained{};
        std::vector<std::uint8_t> enabled(allowed.size());
        std::transform(allowed.begin(),allowed.end(),enabled.begin(),[](double value) { return value != 0.; });
        const std::array<std::span<const std::byte>,6> values{
            std::as_bytes(std::span(folder_)), loaded_ ? std::span<const std::byte>(retained) : std::as_bytes(mesh),
            loaded_ ? std::span<const std::byte>(retained) : std::as_bytes(layout),
            std::as_bytes(poses),std::as_bytes(view),std::as_bytes(std::span(enabled))
        };
        std::unique_ptr<RawStackFrame,decltype(&raw_stack_destroy_frame)> stack(new RawStackFrame{},raw_stack_destroy_frame);
        if (!raw_stack_init_frame(*stack,128))
            throw std::runtime_error("Cannot initialize the Geometry Filter chip stack");
        std::array<Tensor,6> inputs;
        for (std::size_t i=0; i<values.size(); ++i) {
            const auto bytes = values[i];
            const std::uint64_t size[]{bytes.size()};
            inputs[i].id = nodus_tensor_create(NODUS_DTYPE_U8,1,size);
            if (!inputs[i].id || nodus_tensor_write(inputs[i].id,0,bytes.data(),bytes.size()) != int64_t(bytes.size()) ||
                !raw_stack_push_abstract_tensor(*stack,{inputs[i].id}))
                throw std::runtime_error("Cannot send the Camera sample to the Geometry Filter chip");
        }
        std::string error;
        if (!interpreter_.execute_tensor_stack(*stack,&error))
            throw std::runtime_error("Geometry Filter chip: "+error);
        nodus::tensors::AbstractTensorHandle output{};
        if (!raw_stack_pop_abstract_tensor(*stack,output))
            throw std::runtime_error("Geometry Filter chip returned no visibility mask");
        Tensor owned{output.id};
        NodusTensorDesc desc{};
        std::vector<std::uint8_t> bytes(count);
        if (nodus_tensor_describe(owned.id,&desc) != NODUS_OK || desc.dtype != NODUS_DTYPE_U8 ||
            desc.element_count != count || nodus_tensor_read(owned.id,0,bytes.data(),count) != int64_t(count))
            throw std::runtime_error("Geometry Filter chip returned a mask for a different scene");
        loaded_ = true;
        return {bytes.begin(),bytes.end()};
    }

private:
    static nodus::python_row::Descriptor descriptor(const std::filesystem::path& folder) {
        using namespace nodus::python_row;
        Descriptor d;
        d.tool_id = "nodus.studio.geometry.sampled_visibility";
        d.tool_name = "Geometry Filter visibility chip";
        d.source_path = (folder/"studio_sampled_visibility.py").generic_string();
        d.module_name = "_nodus_studio_sampled_visibility";
        d.callable_name = "sample";
        for (const auto name : {"folder","mesh","layout","poses","view","allowed"})
            d.inputs.push_back({name,PrimitiveType::Bytes});
        d.outputs.push_back({"mask",PrimitiveType::Bytes});
        return d;
    }
    std::u8string folder_;
    nodus::python_row::Interpreter interpreter_;
    bool loaded_{};
};

Vec instance_center(std::span<const double> bound,const std::map<int,Vec>& translations) {
    Vec center{bound[0],bound[1],bound[2]};
    if (bound[4] < 0.) {
        if (const auto pose = translations.find(int(-bound[4])); pose != translations.end())
            center = center+pose->second;
    }
    return center;
}

std::vector<double> visible_instances(std::span<const double> bounds, const std::vector<double>& pose,
                                      const std::vector<double>& lens,const std::map<int,Vec>& translations) {
    const Vec eye{pose[0],pose[1],pose[2]}, forward{pose[3],pose[4],pose[5]};
    const Vec right = unit(cross(forward, {0,1,0})), up = cross(right, forward);
    const double ty = std::tan(lens[0]*std::numbers::pi/360.), tx = ty*lens[1];
    const double edge_x = std::hypot(1.,tx), edge_y = std::hypot(1.,ty);
    std::vector<double> mask(bounds.size()/5);
    for (std::size_t i = 0; i < mask.size(); ++i) {
        const auto instance = bounds.subspan(5*i,5);
        const Vec delta = instance_center(instance,translations)-eye;
        const double radius = instance[3], z = dot(delta, forward);
        mask[i] = instance[4] > 0. || (z+radius >= near_plane && z-radius <= far_plane &&
            std::abs(dot(delta,right)) <= z*tx+radius*edge_x && std::abs(dot(delta,up)) <= z*ty+radius*edge_y);
    }
    return mask;
}

std::vector<double> shadow_masks(std::span<const double> bounds, std::span<const double> views,
                                 const std::map<int,Vec>& translations,std::span<const double> allowed) {
    const auto count = bounds.size()/5;
    const auto words = (count+31)/32;
    std::vector<Vec> centers;
    centers.reserve(count);
    for (std::size_t i = 0; i < count; ++i)
        centers.push_back(instance_center(bounds.subspan(5*i,5),translations));
    std::vector<double> reply;
    reply.reserve((views.size()/16)*words+1);
    for (std::size_t offset = 0; offset < views.size(); offset += 16) {
        const auto m = views.subspan(offset,16);
        std::array<std::array<double,4>,6> planes;
        for (int p = 0; p < 6; ++p) {
            auto& plane = planes[p];
            const double sign = p%2 ? -1. : 1.;
            for (int j = 0; j < 4; ++j) plane[j] = m[4*j+3]+sign*m[4*j+p/2];
            const double length = std::hypot(plane[0],plane[1],plane[2]);
            for (auto& value : plane) value /= length;
        }
        for (std::size_t first = 0; first < count; first += 32) {
            std::uint32_t word{};
            for (std::size_t i = first; i < std::min(first+32,count); ++i) {
                if (!allowed[i]) continue;
                const auto& center = centers[i];
                const double radius = bounds[5*i+3];
                if (bounds[5*i+4] > 0. || std::none_of(planes.begin(),planes.end(),[&](const auto& plane) {
                    return plane[0]*center[0]+plane[1]*center[1]+plane[2]*center[2]+plane[3] < -radius-.001;
                })) word |= std::uint32_t{1} << (i-first);
            }
            reply.push_back(word);
        }
    }
    return reply;
}

std::vector<std::size_t> occluded_instances(std::span<const double> bounds, std::span<const double> boxes,
                                           const std::vector<double>& pose, std::span<const double> visible,
                                           const std::map<int,Vec>& translations) {
    struct Face {
        Vec outward;
        double depth;
        std::array<Vec,4> sides;
    };
    // Keep a margin for the GPU's float transforms and depth tests.
    constexpr double margin = .001;
    const Vec eye{pose[0],pose[1],pose[2]}, forward{pose[3],pose[4],pose[5]};
    std::vector<Face> faces;
    for (std::size_t offset=0; offset<boxes.size(); offset+=box_values) {
        const auto box = boxes.subspan(offset,box_values);
        const auto center = Vec{box[0],box[1],box[2]}-eye;
        const Vec axes[]{{box[3],box[4],box[5]}, {box[6],box[7],box[8]}, {box[9],box[10],box[11]}};
        for (int axis=0; axis<3; ++axis) for (double sign : {-1.,1.}) {
            const auto normal = unit(axes[axis]*sign);
            const auto face = center+axes[axis]*sign;
            const auto depth = -dot(normal,face);
            if (depth <= margin) continue;
            const auto& u = axes[(axis+1)%3];
            const auto& v = axes[(axis+2)%3];
            const std::array<Vec,4> corners{face-u-v,face+u-v,face+u+v,face-u+v};
            if (std::any_of(corners.begin(),corners.end(),[&](const Vec& corner) {
                const auto distance = dot(corner,forward);
                return distance < near_plane+margin || distance > far_plane-margin;
            })) continue;
            Face planes{normal,depth,{}};
            for (std::size_t edge=0; edge<corners.size(); ++edge) {
                const auto side = unit(cross(corners[edge],corners[(edge+1)%4]));
                planes.sides[edge] = dot(side,face) < 0 ? side*-1. : side;
            }
            faces.push_back(planes);
        }
    }
    std::vector<std::size_t> hidden;
    for (std::size_t i=0; i<visible.size(); ++i) {
        const auto instance = bounds.subspan(5*i,5);
        if (!visible[i] || instance[4] > 0.) continue;
        const auto center = instance_center(instance,translations)-eye;
        const auto radius = instance[3]+margin;
        if (std::any_of(faces.begin(),faces.end(),[&](const Face& face) {
            return dot(face.outward,center) <= -face.depth-radius &&
                   std::all_of(face.sides.begin(),face.sides.end(),
                               [&](const Vec& side) { return dot(side,center) >= radius; });
        })) hidden.push_back(i);
    }
    return hidden;
}
} // namespace

struct ViewRack::Circuit {
    NodusHeadlessGraph* root{};
    NodusHeadlessGraph* house{};
    struct Link { GP_CanvasEdgeDesc ends; Fiber policy; bool seated{}; };
    std::map<std::string,Link> links;
    bool guidance_connected() const {
        for (const auto* name : {"geometry_bounds","geometry_pose","camera_view","camera_groups","camera_plan"})
            if (!links.at(name).seated) return false;
        return true;
    }
    uint64_t minimum_plan{}, filter_revision{}, shadow_serial{}, shadow_received{}, shadow_groups{};
    std::vector<double> shadow_key;
    bool filtered_shadow{};
    uint64_t filter_groups{}, view_groups{};
    std::vector<double> shadow_input;
    std::vector<double> light_key,light_request,light_reply,light_mask;
    uint64_t light_serial{},light_received{},light_first_current{};

    NodusHeadlessGraph* camera{};
    NodusHeadlessGraph* geometry_filter{};
    BlueprintMachine::Endpoint filter_endpoint, camera_endpoint;
    int filter_row{-1};
    std::vector<double> room_proximity;
    std::vector<int> group_rooms;
    std::map<std::string,std::string,std::less<>> authored_rooms;
    int camera_table{};
    int filter_table{};
    std::array<bool,6> registered{};
    std::string error, filter_error;
    std::vector<double> bounds_source, bounds, pose_source, pose, view_source, view, plan_frame;
    std::vector<double> backup, walk_override;
    std::vector<double> shadow_request, shadow_reply, shadow_frame, sampled_reply;
    std::vector<double> layout_source, layout, rendered_poses_source;
    std::vector<Mat> rendered_poses, last_rendered_poses;
    std::uint64_t rendered_poses_revision{};
    std::unique_ptr<VisibilityChip> visibility_chip;
    std::shared_ptr<const std::vector<float>> blueprint_mesh;
    std::vector<GeometryGroup> groups;
    std::vector<std::size_t> group_members;
    std::vector<double> group_mask, group_source, allowed_groups;
    std::vector<bool> group_defaults;
    std::int64_t* group_overrides{};
    std::int64_t* sampled_visibility{};
    std::uint64_t group_revision{}, last_group_revision{};
    std::vector<double> phong_view;
    // The camera's own views: the direct view and the two video feeds (the walker's eye, the selected head),
    // built in its tick from the display input and the walker's world; one filter request a tick, in turn.
    CameraDisplay display{};
    bool display_live{};
    std::uint64_t phong_sequence{};
    // Load-time lens and house settings, and what the walker wire last carried: eye, heading, part poses.
    double lens_fov{};
    std::size_t lamps{};
    bool buffered{};
    std::optional<ViewPose> walker;
    std::vector<Mat> walker_poses;
    int camera_row{-1};
    // The pose board's own state: the camera's geometry poses waiting to go on to the filter, the newest
    // request and plan floor the camera announced with them, and a pending clear of the walker's override.
    std::deque<std::vector<double>> pose_relay;
    double pose_request{}, pose_floor{};
    bool clear_override{};
    int pose_table{-1}, pose_row{-1};
    std::optional<Plan> direct_plan;
    std::array<std::optional<StillCamera>,2> feed_views;
    std::array<std::optional<Plan>,2> feed_plans;
    int next_feed{};
    std::vector<double> importance_view, importance_result, importance_relay, importance_phong;
    std::array<double*,importance_fields.size()> importance_columns{};
    std::filesystem::path importance_receipt;
    int importance_table{-1};
    struct Emitter { Vec position; std::size_t group; double radius; };
    std::vector<Emitter> emitters;
    std::optional<Vec> last_importance_eye;
    std::vector<std::size_t> importance_order;
    std::size_t importance_offset{};
    std::map<std::size_t,double> importance_scores;
    Vec importance_eye{};
    double importance_revision{};
    bool importance_batch_ready{};
    bool has_phong{};
    std::vector<double> last_pose, last_view;
    std::map<int,Vec> pending_geometry, geometry_translations, current_geometry;
    std::size_t instances{};
    uint64_t revision{}, request{}, walk_revision{}, rendered_revision{};
    bool desk_sent{}, backup_sent{};
    bool dirty{}, guidance_enabled = true;
    bool scene_occlusion_enabled = true;
    bool view_guidance{}, view_occlusion{}, view_high{};
    Plan plan;
    std::array<int,4> optics_shape{};
    std::vector<Optics> optics_profiles;
    struct Head {
        std::string owner;
        int64_t* requested{};
        const double* pose{};
        std::array<int64_t*,4> detents{};
    };
    std::vector<Head> heads;
    std::optional<std::size_t> selected_head;
    std::vector<double> head_pose;
    bool head_registered{};
    // A shot order. capture() posts it and returns; the camera row writes the
    // whole exposure schedule on a house tick; a later capture() reads it.
    struct Shot {
        int width, height, tile;
        int group_size;
        int x{}, y{};
        std::size_t pass{};
        std::vector<unsigned> passes;   // the light plan the schedule was issued for
        std::vector<Exposure> issued;
        bool scheduled{};
    };
    static constexpr std::size_t shot_orders = 4;   // orders kept; the oldest gives way
    std::vector<Shot> shots;

    bool group_enabled(std::size_t index) const {
        return group_overrides[index] < 0 ? group_defaults[index] : group_overrides[index] != 0;
    }

    void refresh_groups() {
        group_mask.assign(instances,1.);
        for (std::size_t i=0; i<group_members.size(); ++i) group_mask[i] = group_enabled(group_members[i]);
        ++group_revision;
        group_source = group_mask;
        group_source.insert(group_source.end(),{double(group_revision),group_packet});
    }

    void load_groups(const std::filesystem::path& folder) {
        std::ifstream index(folder/"blueprint-geometry-groups.txt");
        if (!index) { refresh_groups(); return; }
        std::ifstream settings(folder/"blueprint-geometry-excluded-labels.txt");
        std::vector<std::string> excluded;
        for (std::string label; settings >> std::quoted(label);) excluded.push_back(std::move(label));
        for (std::string line; std::getline(index,line);) {
            std::istringstream row(line);
            GeometryGroup group;
            if (!(row >> std::quoted(group.identity))) throw std::runtime_error("Invalid Blueprint geometry group");
            for (std::string label; row >> std::quoted(label);) group.labels.push_back(std::move(label));
            group_defaults.push_back(std::none_of(group.labels.begin(),group.labels.end(),[&](const auto& label) {
                return std::find(excluded.begin(),excluded.end(),label) != excluded.end();
            }));
            groups.push_back(std::move(group));
        }
        std::vector<double> members(instances);
        std::ifstream data(folder/"blueprint-geometry-group-members.f64",std::ios::binary);
        if (groups.empty() || !data.read(reinterpret_cast<char*>(members.data()),members.size()*sizeof(double)) ||
            data.peek() != EOF) throw std::runtime_error("Invalid Blueprint geometry group membership");
        for (double value : members) {
            if (!std::isfinite(value) || value < 0 || value >= double(groups.size()) || std::floor(value) != value)
                throw std::runtime_error("Geometry group membership addresses an unknown group");
            group_members.push_back(static_cast<std::size_t>(value));
        }
    }

    void prepare_importance(const ToolRowPortAccess& port) {
        std::vector<double> view_packet;
        if ((!importance_revision || importance_offset >= emitters.size()) &&
            importance_result.empty() && receive(port,0,view_packet)) {
            if (view_packet.size() != 4) throw std::runtime_error("Invalid Geometry Filter emissive view");
            importance_eye = {view_packet[0],view_packet[1],view_packet[2]};
            importance_revision = view_packet[3];
            importance_offset = 0;
            importance_scores.clear();
            importance_result.clear();
        }
        importance_batch_ready = importance_revision > 0. && importance_offset < emitters.size();
        if (!importance_batch_ready) return;
        const auto count = std::min(emissive_batch,emitters.size()-importance_offset);
        for (std::size_t i=0; i<count; ++i) {
            const auto& emitter = emitters[importance_offset+i];
            const auto delta = emitter.position-importance_eye;
            for (std::size_t axis=0; axis<3; ++axis) importance_columns[axis][i] = delta[axis];
            importance_columns[3][i] = emitter.radius;
            importance_columns[4][i] = 6.; // The current live-view sphere, in world metres.
        }
    }

    void finish_importance(const ToolRowPortAccess& port) {
        if (importance_batch_ready) {
            const auto count = std::min(emissive_batch, emitters.size()-importance_offset);
            for (std::size_t i=0; i<count; ++i) {
                const double score = importance_columns[5][i];
                if (!std::isfinite(score)) throw std::runtime_error("Emissive chip returned a non-finite margin");
                if (score < 0.) continue;
                auto& group = importance_scores[emitters[importance_offset+i].group];
                group = std::max(group,score);
            }
            importance_offset += count;
            importance_batch_ready = false;
            if (importance_offset == emitters.size()) {
                importance_order.clear();
                for (const auto& item : importance_scores) importance_order.push_back(item.first);
                std::stable_sort(importance_order.begin(),importance_order.end(),[&](auto a,auto b) {
                    const auto distance=[&](std::size_t group) {
                        if (group>=group_rooms.size()) return std::numeric_limits<double>::infinity();
                        const int room=group_rooms[group];
                        if (room<0 || std::size_t(room)>=room_proximity.size() || room_proximity[room]<0.)
                            return std::numeric_limits<double>::infinity();
                        return room_proximity[room];
                    };
                    const auto da=distance(a), db=distance(b);
                    if (da!=db) return da<db;
                    return importance_scores.at(a) > importance_scores.at(b);
                });
                importance_result.reserve(importance_order.size()+2);
                for (const auto group : importance_order) importance_result.push_back(double(group));
                importance_result.insert(importance_result.end(),{importance_revision,emissive_importance_packet});
            }
        }
        if (!importance_result.empty() && publish(port,0,importance_result)) importance_result.clear();
    }

    void filter(const ToolRowPortAccess& ports) {
        std::vector<double> incoming;
        receive(ports,11,room_proximity);
        bool geometry = false, movement = false;
        if (receive(ports,0,incoming)) {
            if (incoming.back() == layout_packet) {
                incoming.pop_back();
                if (incoming.size() != instances*18) throw std::runtime_error("Invalid Blueprint mesh layout");
                layout = std::move(incoming);
            } else {
                bounds = std::move(incoming);
                geometry = true;
            }
        }
        if (receive(ports,1,incoming)) {
            if (incoming.back() == rendered_poses_packet) {
                if (incoming.size() < 2 || (incoming.size()-2)%16)
                    throw std::runtime_error("Invalid rendered poses on the Geometry Filter fiber");
                rendered_poses_revision = std::uint64_t(incoming[incoming.size()-2]);
                if (incoming.size() > 2) {
                    rendered_poses.resize((incoming.size()-2)/16);
                    for (std::size_t i=0; i<rendered_poses.size(); ++i)
                        std::transform(incoming.begin()+16*i,incoming.begin()+16*(i+1),rendered_poses[i].begin(),
                                       [](double value) { return static_cast<float>(value); });
                }
            } else {
                pose = std::move(incoming);
                movement = true;
            }
        }
        bool settings = false;
        if (receive(ports,7,incoming)) {
            if (incoming.size() != instances+2 || incoming.back() != group_packet)
                throw std::runtime_error("Invalid Geometry Filter group mask");
            filter_groups = uint64_t(incoming[instances]);
            incoming.resize(instances);
            allowed_groups = std::move(incoming);
            dirty = true;
        }
        while (receive(ports,8,shadow_input)) {}   // drain: the newest shadow request is the one answered
        if (receive(ports,2,incoming)) {
            const auto light=split_light_view(incoming);
            if (!light.empty()) {
                constexpr std::size_t record=9;
                if (light.size()<light_view_header+2 || (light.size()-light_view_header-2)%record)
                    throw std::runtime_error("Invalid light influence view");
                const PhongView camera{{light[0],light[1],light[2]},
                    {light[3],light[4],light[5]},light[6],light[7],0.};
                light_reply.clear();
                for (std::size_t i=light_view_header;i+record<=light.size()-2;i+=record) {
                    const Light source{{light[i],light[i+1],light[i+2]},
                        {light[i+3],light[i+4],light[i+5]},{},light[i+6],{}, {}, {},light[i+7]};
                    light_reply.push_back(ViewRack::light_intersects_view(source,{1.,0.,light[i+8]},
                        camera,light_influence_threshold,light[8],light[9]));
                }
                light_reply.insert(light_reply.end(),light.end()-2,light.end());
            }
            if (!incoming.empty()) {
                if (incoming.size() < 8) throw std::runtime_error("Incomplete Camera view request");
                const auto revision = incoming.back();
                view_groups = uint64_t(incoming[incoming.size()-4]);
                view_high = incoming[incoming.size()-3] != 0.;
                const int flags = int(incoming[incoming.size()-2]);
                view_guidance = flags & 1;
                view_occlusion = flags & 2;
                incoming.resize(incoming.size()-4);
                incoming.push_back(revision);
                view = std::move(incoming);
                settings = true;
            }
        }
        if (movement) {
            if (pose.size() < 7 || (pose.size()-7)%4)
                throw std::runtime_error("Invalid Walk / Collide geometry pose");
            for (std::size_t i=6; i+4<pose.size(); i+=4) {
                const auto id = int(pose[i]);
                geometry_translations[id] = {pose[i+1],pose[i+2],pose[i+3]};
            }
        }
        if (!shadow_input.empty() && bounds.size() >= instances*5 && !allowed_groups.empty()) {
            const auto n = shadow_input.size();
            if (n < 19 || (n-3)%16 || shadow_input.back() != shadow_packet)
                throw std::runtime_error("Geometry Filter received an invalid shadow view");
            if (shadow_input[n-3] == double(filter_groups)) {
                shadow_reply = shadow_masks(std::span(bounds).first(instances*5),
                    std::span(shadow_input).first(n-3),geometry_translations,allowed_groups);
                shadow_reply.push_back(shadow_input[n-2]);
                shadow_input.clear();
            } else if (shadow_input[n-3] < double(filter_groups)) shadow_input.clear();
        }
        if (!shadow_reply.empty() && publish(ports,9,shadow_reply)) shadow_reply.clear();
        if (!emitters.empty()) {
            if (movement) {
                const Vec eye{pose[0],pose[1],pose[2]};
                if (last_importance_eye != eye) {
                    last_importance_eye = eye;
                    importance_view = {eye[0],eye[1],eye[2],pose.back()};
                }
            }
            if (!importance_view.empty() && publish(ports,6,importance_view)) importance_view.clear();
            receive(ports,5,importance_relay);
            if (!importance_relay.empty() && publish(ports,10,importance_relay)) importance_relay.clear();
        }
        dirty = dirty || geometry || movement || settings;
        if (!sampled_reply.empty()) {
            const auto had_light=!light_reply.empty();
            if (!publish_view(ports,3,sampled_reply,light_reply)) return;
            sampled_reply.clear();
            if (had_light) return;
        }
        if (!view_guidance || !dirty || bounds.empty() || allowed_groups.empty() || pose.empty() || view.empty() ||
            !ports.can_publish(ports.host, 3, 1)) {
            if (!light_reply.empty()) publish_view(ports,3,{},light_reply);
            return;
        }
        const bool sampled = view.size() == 7 || view.size() == 13;
        const bool mounted = view.size() == 11 || view.size() == 13;
        const auto instance_values = instances*5;
        if (bounds.size() < instance_values || (bounds.size()-instance_values)%box_values ||
            (!mounted && !sampled && view.size() != 5) ||
            view[3] < 1 || view[3] > LightBudget::max_sources)
            throw std::runtime_error("Geometry Filter inputs disagree with the installed camera and map");
        if (pose.back() != view.back() || filter_groups != view_groups ||
            (sampled && (layout.empty() || rendered_poses_revision != std::uint64_t(view.back())))) {
            if (!light_reply.empty()) publish_view(ports,3,{},light_reply);
            return;
        }
        const auto active_pose = mounted ? std::vector<double>(view.begin()+4,view.begin()+10) : pose;
        const auto instance_bounds = std::span(bounds).first(instance_values);
        auto data = visible_instances(instance_bounds,active_pose,view,geometry_translations);
        const auto hidden = view_occlusion
            ? occluded_instances(instance_bounds,std::span(bounds).subspan(instance_values),active_pose,data,
                                 geometry_translations)
            : std::vector<std::size_t>{};
        for (const auto index : hidden) data[index] = 0.;
        data.insert(data.end(),active_pose.begin(),active_pose.begin()+6);
        data.insert(data.end(), view.begin(), view.begin()+3);
        data.push_back(double(view_high));
        data.push_back(double(hidden.size()));
        data.push_back(0.);
        // Each light contributes a full linear exposure. Resolve and normalize once after accumulation.
        for (unsigned i = 0; i < unsigned(view[3]); ++i) data.push_back(i);
        data.push_back(view.back());
        auto walk_data = data;
        for (std::size_t i=0; i<instances; ++i)
            if (!allowed_groups[i]) data[i] = 0.;
        if (!publish_view(ports,3,data,light_reply)) return;
        // The camera's occlusion result does not remove solids from walking.
        if (mounted) std::fill_n(walk_data.begin(),instances,1.);
        else for (const auto index : hidden) walk_data[index] = 1.;
        publish(ports,4,walk_data);
        dirty = false;
        if (sampled) {
            try {
                std::vector<double> rays(active_pose.begin(),active_pose.begin()+6);
                rays.insert(rays.end(),{view[0],view[view.size()-3],view[view.size()-2],double(view_high)});
                if (!blueprint_mesh) throw std::runtime_error("Geometry Filter chip has no Blueprint fiber mesh");
                const auto mask = visibility_chip->run(*blueprint_mesh,layout,rendered_poses,rays,allowed_groups,instances);
                std::copy(mask.begin(),mask.end(),data.begin());
                data[instances+10] = 0.;
                data[instances+11] = 1.;
                sampled_reply = std::move(data);
            } catch (const std::exception& failure) {
                std::fprintf(stderr,"Geometry Filter sample: %s\n",failure.what());
            }
        }
    }

    void collect(const ToolRowPortAccess& ports) {
        std::vector<double> incoming_pose;
        if (receive(ports,4,incoming_pose)) {
            if (incoming_pose.size() != 7) throw std::runtime_error("Invalid Studio camera head pose");
            if (selected_head && incoming_pose.back() == double(*selected_head))
                head_pose = std::move(incoming_pose);
        }
        if (!phong_view.empty() && publish(ports,3,phong_view)) phong_view.clear();
        if (receive(ports,8,importance_phong) && importance_phong.back() != emissive_importance_packet)
            throw std::runtime_error("Invalid emissive importance on Camera fiber");
        if (has_phong && !importance_phong.empty() && publish(ports,9,importance_phong)) importance_phong.clear();
        if (!group_source.empty() && publish(ports,5,group_source)) group_source.clear();
        if (publish_view(ports,0,view_source,light_request)) view_source.clear();
        if (!shadow_request.empty() && publish(ports,6,shadow_request)) shadow_request.clear();
        // Drain the reply fiber: answers to superseded requests never hold back the current one.
        std::vector<double> masks;
        while (receive(ports,7,masks)) {
            if (masks.back() != double(shadow_serial)) continue;
            masks.pop_back();
            shadow_frame = std::move(masks);
            shadow_received = shadow_serial;
        }
        if (receive(ports, 2, backup) && backup.size() != instances*5)
            throw std::runtime_error("Blueprint backup geometry differs from the loaded scene");
        // Every posted shot order gets its whole exposure schedule on this tick.
        // The order is not a queue that releases one tile per tick.
        for (auto& s : shots) {
            if (s.scheduled || plan.linear_passes.empty()) continue;
            while (s.y < s.height) {
                const int first = s.pass ? int(s.pass-1) : -1;
                const int remaining = int(plan.linear_passes.size())-first;
                const int count = first < 0 ? 0 : std::min(s.group_size,remaining);
                const Exposure exposure{s.x, s.y, std::min(s.tile,s.width-s.x), std::min(s.tile,s.height-s.y),
                    first < 0 ? -1 : int(plan.linear_passes[first]),count,first >= 0 && count == remaining};
                s.issued.push_back(exposure);
                if (exposure.last) {
                    s.pass = 0;
                    s.x += exposure.width;
                    if (s.x == s.width) {
                        s.x = 0;
                        s.y += exposure.height;
                    }
                } else s.pass += first < 0 ? 1 : count;
            }
            camera_field("tile_x") = s.issued.back().x;
            camera_field("tile_y") = s.issued.back().y;
            camera_field("light") = s.issued.back().light;
            s.passes = plan.linear_passes;
            s.scheduled = true;
        }
        if (!receive(ports, 1, plan_frame)) return;
        if (auto light=split_light_view(plan_frame); !light.empty()) {
            if (light.size()<3) throw std::runtime_error("Invalid light influence response");
            light_received=uint64_t(light[light.size()-2]);
            light.resize(light.size()-2);
            light_mask=std::move(light);
        }
        if (plan_frame.empty()) return;
        constexpr std::size_t camera_values = 12;
        const auto first_light = instances+camera_values;
        if (plan_frame.size() <= first_light+1 || plan_frame.size() > first_light+LightBudget::max_sources+1 ||
            plan_frame.back() > double(request))
            throw std::runtime_error("Player Camera received an invalid geometry and exposure plan");
        if (!guidance_enabled || !guidance_connected() || plan_frame.back() < double(minimum_plan) ||
            plan_frame.back() < double(filter_revision)) return;
        filter_revision = uint64_t(plan_frame.back());
        plan.visible.assign(plan_frame.begin(), plan_frame.begin()+instances);
        auto camera = plan_frame.begin()+instances;
        // Late guidance changes visibility only. Never rewind a moving player's camera.
        if (camera[9] != 0. && camera[9] != 1.)
            throw std::runtime_error("Player Camera received an invalid mesh detail detent");

        if (!std::isfinite(camera[10]) || camera[10] < 0 || camera[10] > double(instances) ||
            std::floor(camera[10]) != camera[10])
            throw std::runtime_error("Player Camera received an invalid scene cull count");
        plan.scene_occluded = static_cast<std::size_t>(camera[10]);
        plan.from_filter = true;
        plan.sampled = camera[11] != 0.;
        std::vector<unsigned> passes;
        for (auto it = plan_frame.begin()+first_light; it != plan_frame.end()-1; ++it) {
            if (!std::isfinite(*it) || *it < 0 || *it >= LightBudget::max_sources || std::floor(*it) != *it)
                throw std::runtime_error("Player Camera received an invalid light index");
            passes.push_back(static_cast<unsigned>(*it));
        }
        if (filter_revision == request) plan.linear_passes = std::move(passes);
        ++rendered_revision;
    }

    double& camera_field(const char* name) const {
        uint64_t count{};
        const char* kind{};
        auto* data = nodus_headless_module_object_field(camera, camera_table, name, &count, &kind);
        if (!data || count != 1 || !kind || std::string_view(kind) != "float64")
            throw std::runtime_error("Player Camera table is missing its view fields");
        return *static_cast<double*>(data);
    }

    std::int64_t& camera_detent(std::size_t control) const {
        if (selected_head && control < optics_shape.size())
            return *heads.at(*selected_head).detents[control];
        uint64_t count{};
        const char* kind{};
        auto* data = nodus_headless_module_object_field(camera,camera_table,camera_controls.at(control).data(),
                                                        &count,&kind);
        if (!data || count != 1 || !kind || std::string_view(kind) != "int64")
            throw std::runtime_error("Player Camera table is missing its optical selector");
        return *static_cast<std::int64_t*>(data);
    }

    void load_optics(const std::filesystem::path& path) {
        if (!std::filesystem::exists(path)) return;
        std::ifstream input(path);
        std::string header;
        input >> header;
        if (header != "studio-camera-optics-v1") throw std::runtime_error("Invalid Studio camera optics package");
        std::size_t profiles = 1;
        for (int& extent : optics_shape) {
            if (!(input >> extent) || extent < 2 || extent > 32)
                throw std::runtime_error("Invalid installed camera selector range");
            profiles *= extent;
        }
        optics_profiles.resize(profiles);
        for (auto& row : optics_profiles) {
            if (!(input >> row.focal_mm >> row.focus_m >> row.f_number >> row.gate_width >> row.gate_height >>
                           row.image_distance >> row.pupil_radius >> row.film_irradiance) ||
                row.focus_m <= 0 || row.gate_width <= 0 || row.gate_height <= 0 || row.image_distance <= 0 ||
                row.pupil_radius <= 0 || row.film_irradiance <= 0)
                throw std::runtime_error("Invalid installed Studio lens and back profile");
        }
        camera_detent(0) = 0;
        camera_detent(1) = optics_shape[1]/2;
        camera_detent(2) = 0;
        camera_detent(3) = optics_shape[3]/2;
    }

    void load_heads(const std::filesystem::path& path, int camera_row) {
        if (!std::filesystem::exists(path)) return;
        std::ifstream input(path);
        head_registered = tool_registry_global().register_tool({head_tool,head_tool,ToolCaps::None,{},
            [] { return ToolRegistry::Factory::result_type(new CameraHeadRow,[](ITool* row) { delete row; }); }});
        if (!head_registered) throw std::runtime_error("Cannot register Studio camera head firmware");
        for (std::string owner, board; input >> std::quoted(owner) >> std::quoted(board);) {
            Vec eye, forward;
            if (!(input >> eye[0] >> eye[1] >> eye[2] >> forward[0] >> forward[1] >> forward[2]) ||
                std::abs(dot(forward,forward)-1.) > 1e-4 || std::abs(forward[1]) > .999)
                throw std::runtime_error("Invalid placed Studio camera head");
            const auto table = add_table(camera,board);
            if (!nodus_headless_set_module_class(camera,table,head_schema))
                throw std::runtime_error("Cannot configure Studio camera head table");
            uint64_t count{};
            const char* storage{};
            auto* pose_field = static_cast<double*>(nodus_headless_module_object_field(camera,table,"pose",&count,&storage));
            if (!pose_field || count != 7) throw std::runtime_error("Missing camera head pose storage");
            std::copy(eye.begin(),eye.end(),pose_field);
            std::copy(forward.begin(),forward.end(),pose_field+3);
            pose_field[6] = double(heads.size());
            auto* request_field = static_cast<int64_t*>(nodus_headless_module_object_field(camera,table,"view",&count,&storage));
            if (!request_field || count != 1) throw std::runtime_error("Missing camera head request storage");
            const auto row = nodus_headless_bind_plugin_tool(camera,table,head_tool);
            if (row < 0) throw std::runtime_error("Cannot bind posed Studio camera head board");
            connect(camera,table,contact(row,0),camera_table,contact(camera_row,4));
            Head head{std::move(owner),request_field,pose_field};
            for (std::size_t control = 0; control < head.detents.size(); ++control) {
                auto* value = static_cast<int64_t*>(nodus_headless_module_object_field(
                    camera,table,camera_controls[control].data(),&count,&storage));
                if (!value || count != 1) throw std::runtime_error("Missing camera head lens selector");
                *value = camera_detent(control);
                head.detents[control] = value;
            }
            heads.push_back(std::move(head));
        }
    }

    std::int64_t& detail() const {
        uint64_t count{};
        const char* kind{};
        auto* data = nodus_headless_module_object_field(geometry_filter,filter_table,"mesh_detail",&count,&kind);
        if (!data || count != 1 || !kind || std::string_view(kind) != "int64")
            throw std::runtime_error("Geometry Filter table is missing mesh detail");
        return *static_cast<std::int64_t*>(data);
    }
};

double ViewRack::Optics::field(double aspect) const {
    const double height = std::min(gate_height,gate_width/aspect);
    return 2.*std::atan(height/(2.*image_distance))*180./std::numbers::pi;
}

ViewRack::ViewRack() : circuit_(std::make_unique<Circuit>()) {}
ViewRack::~ViewRack() {
    if (circuit_->head_registered) tool_registry_global().unregister_tool(head_tool);
    for (unsigned i = 0; i < circuit_->registered.size(); ++i)
        if (circuit_->registered[i]) tool_registry_global().unregister_tool(names[i]);
}

void ViewRack::boot(NodusHeadlessGraph* root, NodusHeadlessGraph* house, BlueprintMachine::Endpoint desk,
                    BlueprintMachine::Endpoint walk, BlueprintMachine::Endpoint camera, BlueprintMachine::Endpoint filter,
                    const std::filesystem::path& folder, const std::string& camera_board, const std::string& filter_board,
                    BlueprintMachine::Endpoint phong, int phong_table, int scene_row, const Fibers& fibers) {
    auto& c = *circuit_;
    c.root = root;
    c.house = house;
    c.camera = camera.canvas;
    c.geometry_filter = filter.canvas;
    c.filter_endpoint = filter;
    c.camera_endpoint = camera;
    if (std::ifstream source(folder/"blueprint-geometry-rooms.txt"); source) {
        std::string group,room;
        while (source >> std::quoted(group) >> std::quoted(room)) c.authored_rooms.emplace(group,room);
    }
    std::ifstream file(folder/"blueprint-geometry-bounds.f64", std::ios::binary | std::ios::ate);
    const auto bytes = file ? static_cast<std::streamoff>(file.tellg()) : 0;
    if (bytes <= 0 || bytes % (5*sizeof(double)) || bytes > (1u<<27))
        throw std::runtime_error("Blueprint geometry index is missing or invalid");
    c.bounds_source.resize(bytes/sizeof(double));
    c.instances = c.bounds_source.size()/5;
    c.load_groups(folder);
    file.seekg(0);
    if (!file.read(reinterpret_cast<char*>(c.bounds_source.data()), bytes))
        throw std::runtime_error("Cannot read Blueprint geometry index");
    if (std::ifstream layout(folder/"blueprint-geometry-layout.f64",std::ios::binary); layout) {
        c.layout_source.resize(c.instances*18);
        if (!layout.read(reinterpret_cast<char*>(c.layout_source.data()),
                         c.layout_source.size()*sizeof(double)) || layout.peek() != EOF)
            throw std::runtime_error("Blueprint mesh layout differs from the geometry index");
        c.layout_source.push_back(layout_packet);
        c.visibility_chip = std::make_unique<VisibilityChip>(folder);
    }
    if (std::ifstream solid(folder/"blueprint-geometry-occluders.f64",std::ios::binary|std::ios::ate); solid) {
        const auto length = static_cast<std::streamoff>(solid.tellg());
        if (length < 0 || length % (box_values*sizeof(double)) || length > (1u<<24))
            throw std::runtime_error("Invalid Blueprint solid faces");
        const auto offset = c.bounds_source.size();
        c.bounds_source.resize(offset+length/sizeof(double));
        solid.seekg(0);
        if (length && !solid.read(reinterpret_cast<char*>(c.bounds_source.data()+offset),length))
            throw std::runtime_error("Cannot read Blueprint solid faces");
    }

    const BlueprintMachine::Endpoint endpoints[]{desk,walk,camera,filter};
    const std::string boards[]{"Blueprint geometry index", "Walk / Collide pose output", camera_board, filter_board};
    const BoardRow::Step operations[]{
        [&c](const ToolRowPortAccess& p) {
            if (!c.desk_sent) c.desk_sent = publish(p,0,c.bounds_source);
            if (!c.backup_sent) c.backup_sent = publish(p,1,std::span(c.bounds_source).first(c.instances*5));
            if (c.desk_sent && c.backup_sent) c.bounds_source.clear();
            if (c.desk_sent && !c.layout_source.empty() && publish(p,0,c.layout_source)) c.layout_source.clear();
        },
        [&c](const ToolRowPortAccess& p) {
            // From the camera: its plan floor, then a geometry pose (or rendered poses) for the filter.
            for (std::vector<double> signal; receive(p,2,signal);) {
                if (signal.size() < 2) throw std::runtime_error("Walk / Collide pose output received an invalid pose");
                c.pose_floor = signal.front();
                signal.erase(signal.begin());
                if (signal.back() != rendered_poses_packet) c.pose_request = signal.back();
                c.pose_relay.push_back(std::move(signal));
            }
            while (!c.pose_relay.empty() && publish(p,0,c.pose_relay.front())) c.pose_relay.pop_front();
            // To Walk / Collide: the filter's override, or an empty one that clears it; revision last.
            if (c.clear_override && publish(p,3,std::array{0.})) {
                c.clear_override = false;
                c.walk_revision = 0;
            }
            if (receive(p,1,c.walk_override) && c.links.at("walk_override").seated) {
                if (c.walk_override.size() <= c.instances+10 || c.walk_override.back() > c.pose_request)
                    throw std::runtime_error("Walk / Collide received an invalid geometry override");
                if (c.walk_override.back() < c.pose_floor) return;
                std::vector<double> override(c.walk_override.begin(),c.walk_override.begin()+c.instances);
                override.push_back(c.walk_override.back());
                if (publish(p,3,override)) c.walk_revision = static_cast<uint64_t>(c.walk_override.back());
            }
        },
        [this,&c](const ToolRowPortAccess& p) {
            CameraDisplay shown{};
            std::size_t used{};
            while (p.consume(p.host,10,&shown,sizeof(shown),&used))
                if (used == sizeof(shown) && shown[0] > 0 && shown[1] > 0) {
                    c.display = shown;
                    c.display_live = true;
                }
            // The walker wire: eye, heading, then every part pose (16 values each).
            for (std::vector<double> signal; receive(p,11,signal);) {
                if (signal.size() < 6 || (signal.size()-6) % 16)
                    throw std::runtime_error("Player Camera received an invalid walker signal");
                c.walker = ViewPose{{signal[0],signal[1],signal[2]},{signal[3],signal[4],signal[5]}};
                c.walker_poses.resize((signal.size()-6)/16);
                for (std::size_t i = 0; i < c.walker_poses.size(); ++i)
                    std::copy_n(signal.begin()+6+std::ptrdiff_t(16*i),16,c.walker_poses[i].begin());
            }
            if (c.display_live && c.walker && c.lens_fov > 0) {
                const auto walk = *c.walker;
                const auto [width,height,exposure] = c.display;
                const auto fov = c.lens_fov;
                const bool buffered = c.buffered;
                const double aspect = width/height;
                const auto poses = sampled_visibility_enabled() ? std::span<const Mat>(c.walker_poses) : std::span<const Mat>{};
                const auto lights = c.lamps;
                int planned = -1;
                if (!buffered) c.direct_plan = update(walk,fov,aspect,exposure,lights,poses,int(width),int(height));
                else {
                    for (int feed = 0; feed < 2; ++feed) c.feed_views[feed] = video_camera(walk,fov,aspect,feed);
                    planned = c.feed_views[c.next_feed] ? c.next_feed : 0;
                    c.next_feed = c.feed_views[1] ? 1-planned : 0;
                    c.feed_plans[planned] = update(walk,fov,aspect,exposure,lights,poses,int(width),int(height),
                                                   &*c.feed_views[planned]);
                }
                // The view just planned goes to the Phong board on this tick's phong_view token.
                const auto& sent = planned < 0 ? *c.direct_plan : *c.feed_plans[planned];
                if (c.has_phong) c.phong_view = encode_phong_view(planned,sent,c.rendered_revision,++c.phong_sequence);
            }
            // The camera's geometry poses go to the Walk / Collide pose output board, its plan floor first.
            const auto send_pose = [&](std::vector<double>& source) {
                if (source.empty()) return false;
                std::vector<double> signal{double(c.minimum_plan)};
                signal.insert(signal.end(),source.begin(),source.end());
                if (!publish(p,12,signal)) return false;
                source.clear();
                return true;
            };
            if (send_pose(c.pose_source)) c.pending_geometry.clear();
            if (c.pose_source.empty()) send_pose(c.rendered_poses_source);
            c.collect(p);
        },
        [&c](const ToolRowPortAccess& p) { c.filter(p); }
    };
    int tables[4], rows[4];
    for (int i = 0; i < 4; ++i) {
        c.registered[i] = tool_registry_global().register_tool({names[i], names[i], ToolCaps::None, {},
            [this,i,operation=operations[i]] {
                return std::unique_ptr<ITool,std::function<void(ITool*)>>(
                    new BoardRow(i,operation,i == 3 ? circuit_->filter_error : circuit_->error),
                    [](ITool* tool) { delete tool; });
            }});
        if (!c.registered[i]) throw std::runtime_error("Cannot register view rack board tool");
        tables[i] = add_table(endpoints[i].canvas, boards[i]);
        if (i == 2 && !nodus_headless_set_module_class(camera.canvas, tables[i], camera_schema))
            throw std::runtime_error("Cannot configure the Player Camera table");
        if (i == 3) {
            std::string schema = filter_schema;
            if (!c.groups.empty()) schema += "field group_override int64 "+std::to_string(c.groups.size())+"\n";
            if (!nodus_headless_set_module_class(filter.canvas,tables[i],schema.c_str()))
                throw std::runtime_error("Cannot configure the Geometry Filter table");
            std::size_t mode_count{};
            const char* mode_kind{};
            c.sampled_visibility = static_cast<std::int64_t*>(nodus_headless_module_object_field(
                filter.canvas,tables[i],"sampled_visibility",&mode_count,&mode_kind));
            if (!c.sampled_visibility || mode_count != 1 || !mode_kind || std::string_view(mode_kind) != "int64")
                throw std::runtime_error("Geometry Filter table is missing its sampled visibility selector");
            if (!c.groups.empty()) {
                std::size_t count{};
                const char* kind{};
                c.group_overrides = static_cast<std::int64_t*>(nodus_headless_module_object_field(
                    filter.canvas,tables[i],"group_override",&count,&kind));
                if (!c.group_overrides || count != c.groups.size() || !kind || std::string_view(kind) != "int64")
                    throw std::runtime_error("Geometry Filter table is missing its group overrides");
                std::fill_n(c.group_overrides,count,-1);
            }
            c.refresh_groups();
        }
        rows[i] = nodus_headless_bind_plugin_tool(endpoints[i].canvas, tables[i], names[i]);
        if (rows[i] < 0) throw std::runtime_error("Cannot bind view rack firmware");
    }
    c.camera_table = tables[2];
    c.camera_row = rows[2];
    c.pose_table = tables[1];
    c.pose_row = rows[1];
    c.filter_table = tables[3];
    c.filter_row = rows[3];
    const auto importance_product = folder/"emissive-importance";
    const auto importance_receipt = importance_product/"nodus-row-tool-product.receipt";
    if (std::filesystem::exists(importance_receipt)) {
        char tool[512]{}, source[4096]{};
        GP_TuringProductAdoptionReport adoption{};
        const auto receipt = importance_receipt.string();
        if (!gp_turing_product_loaded_tool(receipt.c_str(),tool,sizeof(tool)) &&
            !gp_turing_product_adopt_and_load(receipt.c_str(),NODUS_REPO_ROOT,importance_product.string().c_str(),
                                             &adoption,tool,sizeof(tool),source,sizeof(source)))
            throw std::runtime_error("Cannot adopt the Geometry Filter's emissive sphere chip");
        const auto table = add_table(filter.canvas,"Emissive importance");
        c.importance_receipt = importance_receipt;
        c.importance_table = table;
        auto schema = std::string("nodus.table-class.v1\nclass EmissiveImportance\n");
        for (const auto* field : importance_fields)
            schema += std::string("field ") + field + " float64 " + std::to_string(emissive_batch) + "\n";
        if (!nodus_headless_set_module_class(filter.canvas,table,schema.c_str()))
            throw std::runtime_error("Cannot configure the emissive sphere chip columns");
        for (std::size_t i=0; i<importance_fields.size(); ++i) {
            uint64_t count{};
            const char* storage{};
            c.importance_columns[i] = static_cast<double*>(nodus_headless_module_object_field(
                filter.canvas,table,importance_fields[i],&count,&storage));
            if (!c.importance_columns[i] || count != emissive_batch || !storage || std::string_view(storage) != "float64")
                throw std::runtime_error("Geometry Filter emissive column does not match the chip contract");
        }
        const auto bind = [&](int kind,BoardRow::Step step) {
            c.registered[kind] = tool_registry_global().register_tool({names[kind],names[kind],ToolCaps::None,{},
                [&c,kind,step=std::move(step)] {
                    return std::unique_ptr<ITool,std::function<void(ITool*)>>(
                        new BoardRow(kind,step,c.filter_error),[](ITool* tool){ delete tool; });
                }});
            return c.registered[kind] ? nodus_headless_bind_plugin_tool(filter.canvas,table,names[kind]) : -1;
        };
        const auto input = bind(4,[&c](const ToolRowPortAccess& port) { c.prepare_importance(port); });
        const auto chip = nodus_headless_bind_plugin_tool(filter.canvas,table,tool);
        const auto output = bind(5,[&c](const ToolRowPortAccess& port) { c.finish_importance(port); });
        if (input < 0 || chip < 0 || output < 0)
            throw std::runtime_error("Cannot mount the emissive importance rows");
        connect(filter.canvas,tables[3],contact(rows[3],6),table,contact(input,0));
        const auto reply = connect(filter.canvas,table,contact(output,0),tables[3],contact(rows[3],5));
        if (!nodus_headless_set_edge_delay(filter.canvas,reply,1))
            throw std::runtime_error("Cannot configure the emissive chip's return FIFO");
    }
    c.detail() = 1;
    c.load_optics(folder/"camera-optics.txt");
    c.load_heads(folder/"camera-heads.txt",rows[2]);
    const auto patch = [&](Port tx, Port rx, const char* name) {
        const auto& policy = fibers.at(name);
        const auto output = tx.expose(name,false,policy);
        const auto input = rx.expose(name,true,policy);
        for (auto lane : {tx.endpoint,rx.endpoint}) nodus_headless_row_canvas(house,lane.holder,lane.row);
        connect(house,tx.endpoint.holder,output,rx.endpoint.holder,input,policy);
        c.links.emplace(name,Circuit::Link{{tx.endpoint.holder,output,rx.endpoint.holder,input},policy,true});
    };
    const auto wire = [&](int source, int out, int sink, int in, const char* name) {
        patch({endpoints[source],tables[source],rows[source],out},
              {endpoints[sink],tables[sink],rows[sink],in},name);
    };
    wire(0,0,3,0,"geometry_bounds");
    wire(1,0,3,1,"geometry_pose");
    wire(2,0,3,2,"camera_view");
    wire(3,3,2,1,"camera_plan");
    wire(0,1,2,2,"camera_backup");
    wire(3,4,1,1,"walk_override");
    wire(2,5,3,7,"camera_groups");
    wire(2,6,3,8,"shadow_views");
    wire(3,9,2,7,"shadow_masks");
    wire(3,10,2,8,"emissive_importance");
    {
        // Camera geometry_pose -> Walk / Collide pose output camera_pose: the poses the filter answers.
        const ViewRack::Fiber policy{"camera_pose",8,0};
        const Port tx{endpoints[2],tables[2],rows[2],12}, rx{endpoints[1],tables[1],rows[1],2};
        const auto output = tx.expose("camera_pose",false,policy), input = rx.expose("camera_pose",true,policy);
        for (auto lane : {tx.endpoint,rx.endpoint}) nodus_headless_row_canvas(house,lane.holder,lane.row);
        connect(house,tx.endpoint.holder,output,rx.endpoint.holder,input,policy);
    }
    if (c.visibility_chip && !nodus_headless_set_module_exec_mode(filter.canvas,tables[3],3))
        throw std::runtime_error("Cannot set the placed Geometry Filter table to Free");
    {
        const auto link = nodus_headless_declare_canvas_port(camera.canvas,"camera_display",1,1);
        const GP_CanvasEdgeDesc edge{nodus_headless_canvas_root_module(camera.canvas),link,tables[2],contact(rows[2],10)};
        const NodusHeadlessFifoConfig fifo{int32_t(sizeof(CameraDisplay)),1,1,-1,2,0,0};
        const auto display = link < 0 ? -1 : nodus_headless_add_edge(camera.canvas,&edge,0);
        if (display < 0 || !nodus_headless_configure_edge_fifo(camera.canvas,display,&fifo) ||
            !nodus_headless_set_edge_on_change(camera.canvas,display,1))
            throw std::runtime_error("Cannot wire the Player Camera's display input");
    }
    if (phong.canvas && scene_row >= 0) {
        patch({camera,tables[2],rows[2],3},{phong,phong_table,scene_row,0},"phong_view");
        patch({camera,tables[2],rows[2],9},{phong,phong_table,scene_row,1},"phong_importance");
        c.has_phong = true;
    }
}

bool ViewRack::connected(const std::string& name) const {
    const auto& c = *circuit_;
    const auto found = c.links.find(name);
    return found != c.links.end() && found->second.seated;
}

void ViewRack::seat_fiber(const std::string& name, bool seated) {
    auto& c = *circuit_;
    auto& link = c.links.at(name);
    const auto& e = link.ends;
    auto* canvas = nodus_headless_canvas_context(c.house);
    const int edge = gp_canvas_find_edge(canvas,&e);
    if ((edge >= 0) == seated) return;
    if (seated) connect(c.house,e.a_module,e.a_contact_idx,e.b_module,e.b_contact_idx,link.policy);
    else if (!nodus_headless_remove_edge(c.house,edge))
        throw std::runtime_error("Cannot unplug " + name);
    if ((gp_canvas_find_edge(canvas,&e) >= 0) != seated)
        throw std::runtime_error("Camera fiber state disagrees with its canvas edge");
    link.seated = seated;
    if (name == "walk_override" && !seated) c.clear_override = true;   // the pose board clears the walker
    if (name == "shadow_views" || name == "shadow_masks" || name == "camera_groups" ||
        name == "geometry_bounds" || name == "geometry_pose") {
        c.shadow_key.clear();
        c.shadow_request.clear();
        c.filtered_shadow = false;
    }
    if (name == "camera_groups" && seated) {
        c.group_source = c.group_mask;
        c.group_source.insert(c.group_source.end(),{double(c.group_revision),group_packet});
    }
    if (name == "geometry_pose" && seated) {
        c.pending_geometry = c.current_geometry;
        c.last_rendered_poses.clear();
    }
    if (name == "camera_view" || name == "camera_plan") {
        c.light_key.clear();
        c.light_mask.clear();
        c.light_request.clear();
        c.light_reply.clear();
    }
    if (name == "camera_plan" || name == "camera_groups" || name == "geometry_bounds" ||
        name == "geometry_pose" || name == "camera_view" || name == "walk_override") {
        c.last_view.clear();
        c.minimum_plan = c.request+1;
    }
}

bool ViewRack::shadow_filtered() const { return circuit_->filtered_shadow; }
bool ViewRack::guidance_current() const {
    return circuit_->plan.from_filter && circuit_->filter_revision == circuit_->request;
}

bool ViewRack::has_sampled_visibility() const { return bool(circuit_->visibility_chip); }
void ViewRack::wire_room_proximity(int clock_table,int clock_contact,std::span<const std::string> rooms) {
    auto& c=*circuit_;
    c.group_rooms.assign(c.groups.size(),-1);
    for (std::size_t index=0;index<c.groups.size();++index) {
        const auto owner=c.authored_rooms.find(c.groups[index].identity);
        if (owner==c.authored_rooms.end()) continue;
        const auto room=std::ranges::find(rooms,owner->second);
        if (room!=rooms.end()) c.group_rooms[index]=int(room-rooms.begin());
    }
    const Fiber policy{"",4,0};
    const auto input=Port{c.filter_endpoint,c.filter_table,c.filter_row,11}.expose("room_proximity",true,policy);
    connect(c.house,clock_table,clock_contact,c.filter_endpoint.holder,input,policy);
}

bool ViewRack::room_proximity_received() const { return !circuit_->room_proximity.empty(); }

std::span<const double> ViewRack::live_light_mask(std::span<const Light> sources,
        std::span<const LightMixValue> settings,const PhongView& view,double near_plane,double far_plane) {
    auto& c=*circuit_;
    if (!c.guidance_enabled || !c.guidance_connected() || sources.empty() || sources.size()!=settings.size())
        return {};
    std::vector<double> key{view.eye[0],view.eye[1],view.eye[2],view.direction[0],view.direction[1],
                            view.direction[2],view.fov,view.aspect,near_plane,far_plane};
    key.reserve(key.size()+sources.size()*9);
    for (std::size_t i=0;i<sources.size();++i) {
        const auto& light=sources[i];
        const auto& mix=settings[i];
        key.insert(key.end(),{light.position[0],light.position[1],light.position[2],
            light.color[0],light.color[1],light.color[2],light.intensity,light.intensity_gain*mix.intensity,mix.falloff});
    }
    if (key!=c.light_key) {
        const auto changed_emitters=c.light_key.size()!=key.size() ||
            !std::equal(key.begin()+light_view_header,key.end(),c.light_key.begin()+light_view_header);
        c.light_key=std::move(key);
        c.light_request=c.light_key;
        ++c.light_serial;
        if (changed_emitters) c.light_first_current=c.light_serial;
        c.light_request.insert(c.light_request.end(),{double(c.light_serial),light_influence_packet});
    }
    if (c.light_received<c.light_first_current || c.light_mask.size()!=sources.size()) return {};
    return c.light_mask;
}

bool ViewRack::light_intersects_view(const Light& light,const LightMixValue& mix,const PhongView& view,
                                    double threshold,double near_plane,double far_plane) {
    const auto strength=light.intensity*light.intensity_gain*mix.intensity*
        std::max({light.color[0],light.color[1],light.color[2]});
    if (strength<=0.) return false;
    if (!(threshold>0. && mix.falloff>=0. && near_plane>=0. && far_plane>near_plane)) return true;
    if (mix.falloff==0.) return strength>=threshold;
    const auto emitter_r2=light.intensity/(4.*std::numbers::pi);
    if (strength/std::pow(std::max(emitter_r2,1e-8),.5*mix.falloff)<threshold) return false;
    const auto radius_sq=std::pow(strength/threshold,2./mix.falloff)-emitter_r2;
    if (radius_sq<0.) return false;
    const auto axis=unit(view.direction);
    const auto offset=light.position-view.eye;
    const auto depth=dot(offset,axis);
    const auto radial=std::sqrt(std::max(0.,dot(offset,offset)-depth*depth));
    const auto slope=std::tan(view.fov*std::numbers::pi/360.)*std::hypot(1.,view.aspect);
    if (!(slope>=0. && std::isfinite(slope))) return true;
    if (depth>=near_plane && depth<=far_plane && radial<=depth*slope) return true;
    const auto segment=[&](double z0,double r0,double z1,double r1) {
        const auto dz=z1-z0, dr=r1-r0;
        const auto length=dz*dz+dr*dr;
        const auto t=length>0. ? std::clamp(((depth-z0)*dz+(radial-r0)*dr)/length,0.,1.) : 0.;
        const auto z=depth-z0-t*dz, r=radial-r0-t*dr;
        return z*z+r*r;
    };
    return std::min({segment(near_plane,0.,near_plane,near_plane*slope),
        segment(near_plane,near_plane*slope,far_plane,far_plane*slope),
        segment(far_plane,far_plane*slope,far_plane,0.)})<=radius_sq;
}

void ViewRack::attach_emitters(std::span<const Light> lamps) {
    auto& c = *circuit_;
    if (!c.importance_columns[0]) return;
    std::map<std::string_view,std::size_t> groups;
    for (std::size_t i=0; i<c.groups.size(); ++i) groups.emplace(c.groups[i].identity,i);
    for (const auto& lamp : lamps) {
        const auto group = groups.find(lamp.group);
        if (group == groups.end() || lamp.intensity <= 0.) continue;
        c.emitters.push_back({lamp.position,group->second,std::sqrt(lamp.intensity/std::numbers::pi)});
    }
}

std::filesystem::path ViewRack::table_product(const NodusHeadlessGraph* graph,int module) const {
    const auto& c = *circuit_;
    return graph == c.geometry_filter && module == c.importance_table ? c.importance_receipt : std::filesystem::path{};
}
bool ViewRack::sampled_visibility_enabled() const {
    return has_sampled_visibility() && *circuit_->sampled_visibility != 0;
}

bool ViewRack::adjust_sampled_visibility(int steps) {
    if (!has_sampled_visibility()) return false;
    *circuit_->sampled_visibility = steps ? steps > 0 : !sampled_visibility_enabled();
    return true;
}

void ViewRack::attach_geometry(std::shared_ptr<const std::vector<float>> geometry) {
    circuit_->blueprint_mesh = std::move(geometry);
}

std::span<const ViewRack::GeometryGroup> ViewRack::geometry_groups() const { return circuit_->groups; }
bool ViewRack::geometry_group_enabled(std::size_t index) const { return circuit_->group_enabled(index); }

void ViewRack::toggle_geometry_group(std::size_t index) {
    auto& c = *circuit_;
    if (index >= c.groups.size()) return;
    const bool enabled = !c.group_enabled(index);
    c.group_overrides[index] = enabled == c.group_defaults[index] ? -1 : int(enabled);
    c.refresh_groups();
}

std::span<const double> ViewRack::geometry_group_mask() const { return circuit_->group_mask; }
std::uint64_t ViewRack::geometry_group_revision() const { return circuit_->group_revision; }

ViewRack::StillCamera ViewRack::still_camera(const ViewPose& walk, double fov, double aspect) const {
    const auto& c = *circuit_;
    const auto optics = camera_optics();
    const bool mounted = c.selected_head && c.head_pose.size() == 7;
    return {mounted ? Vec{c.head_pose[0],c.head_pose[1],c.head_pose[2]} : walk.eye,
            mounted ? Vec{c.head_pose[3],c.head_pose[4],c.head_pose[5]} : walk.heading,
            optics ? optics->field(aspect) : fov,optics};
}

std::optional<ViewRack::StillCamera> ViewRack::video_camera(const ViewPose& walk,double fov,double aspect,int feed) const {
    const auto optics = camera_optics();
    if (optics) fov = optics->field(aspect);
    if (!feed) return StillCamera{walk.eye,walk.heading,fov,optics};
    const auto& c = *circuit_;
    if (c.heads.empty()) return {};
    const auto* pose = c.heads.at(c.selected_head.value_or(0)).pose;
    return StillCamera{{pose[0],pose[1],pose[2]},{pose[3],pose[4],pose[5]},fov,optics};
}

const ViewRack::Plan& ViewRack::update(const ViewPose& walk, double fov, double aspect, double exposure,
                                     std::size_t lights,std::span<const Mat> poses,int width,int height,
                                     const StillCamera* still) {
    auto& c = *circuit_;
    const auto optics = still ? still->optics : camera_optics();
    if (still) fov = still->fov;
    if (optics) fov = optics->field(aspect);
    const auto heading = still ? still->direction : walk.heading;
    const auto eye = still ? still->eye : walk.eye;
    // Until the selected head's pose arrives, the view stays on the walker's eye.
    const bool mounted = !still && c.selected_head.has_value() && c.head_pose.size() == 7;
    const std::vector<double> pose{eye[0],eye[1],eye[2],heading[0],heading[1],heading[2]};
    std::vector<double> view{fov,aspect,exposure,double(lights)};
    if (mounted) {
        view.insert(view.end(),c.head_pose.begin(),c.head_pose.begin()+6);
    }
    const bool sampled = c.visibility_chip && c.guidance_enabled && !poses.empty() && width>0 && height>0;
    const bool changed_poses = sampled && !std::equal(poses.begin(),poses.end(),
        c.last_rendered_poses.begin(),c.last_rendered_poses.end());
    if (sampled) view.insert(view.end(),{double(width),double(height)});
    if (pose == c.last_pose && view == c.last_view && c.pending_geometry.empty() && !changed_poses &&
        c.last_group_revision == c.group_revision) {
        // Replies arrive on the house's own ticks; the camera never steps the graph.
        if (!c.error.empty()) throw std::runtime_error(c.error);
        return c.plan;
    }
    if (c.last_group_revision != c.group_revision || c.last_view.empty() || c.last_view.size() != view.size())
        c.minimum_plan = c.request+1;
    c.last_group_revision = c.group_revision;
    c.plan.optics = optics;
    c.last_pose = c.pose_source = pose;
    for (const auto& [id,translation] : c.pending_geometry)
        c.pose_source.insert(c.pose_source.end(),{double(id),translation[0],translation[1],translation[2]});
    c.pose_source.push_back(double(++c.request));
    if (sampled) {
        if (!c.rendered_poses_source.empty()) c.rendered_poses_source.resize(c.rendered_poses_source.size()-2);
        if (changed_poses) {
            c.rendered_poses_source.clear();
            c.last_rendered_poses.assign(poses.begin(),poses.end());
            for (const auto& matrix : poses)
                c.rendered_poses_source.insert(c.rendered_poses_source.end(),matrix.begin(),matrix.end());
        }
        c.rendered_poses_source.insert(c.rendered_poses_source.end(),{double(c.request),rendered_poses_packet});
    }
    c.camera_field("fov") = fov;
    c.camera_field("aspect") = aspect;
    c.camera_field("exposure") = exposure;
    c.last_view = view;
    c.view_source = view;
    c.view_source.push_back(double(c.group_revision));
    c.view_source.push_back(double(c.detail()));
    c.view_source.push_back((c.guidance_enabled ? 1. : 0.)+(c.scene_occlusion_enabled ? 2. : 0.));
    c.view_source.push_back(double(c.request));
    c.plan.eye = mounted ? Vec{c.head_pose[0],c.head_pose[1],c.head_pose[2]} : eye;
    c.plan.direction = mounted ? Vec{c.head_pose[3],c.head_pose[4],c.head_pose[5]} : heading;
    c.plan.fov = fov;
    c.plan.aspect = aspect;
    c.plan.exposure = exposure;
    c.plan.high_detail = c.detail() != 0;
    if (still || !c.guidance_enabled || !c.guidance_connected() || c.filter_revision < c.minimum_plan) {
        c.plan.from_filter = false;
        c.plan.sampled = false;
        c.plan.scene_occluded = 0;
        c.plan.visible = c.group_mask;
    }
    if (c.plan.linear_passes.size() != lights) {
        c.plan.linear_passes.clear();
        for (unsigned i = 0; i < lights; ++i) c.plan.linear_passes.push_back(i);
    }
    c.revision = c.request;
    ++c.rendered_revision;
    // The Phong board's view comes from the camera's own tick, not from this call.
    if (!c.error.empty()) throw std::runtime_error(c.error);
    return c.plan;
}

void ViewRack::invalidate_view() {
    // A discontinuous placement is a different view. Never reuse the mask of
    // the room we left, even if its reply arrives after the teleport.
    auto& c = *circuit_;
    c.last_view.clear();
    c.minimum_plan = c.request+1;
    c.clear_override = true;   // the pose board clears the walker's override on its next tick
}

void ViewRack::translate_geometry(int pose,const Vec& translation) {
    circuit_->current_geometry[pose] = circuit_->pending_geometry[pose] = translation;
}

std::vector<std::uint32_t> ViewRack::shadow_casters(std::span<const Mat> views, bool standalone_still) {
    if (views.empty()) return {};
    auto& c = *circuit_;
    c.filtered_shadow = false;
    const auto stride = (c.instances+31)/32;
    const auto words = views.size()*stride;
    if (connected("shadow_views") && connected("shadow_masks") && connected("geometry_bounds") &&
        connected("geometry_pose") && connected("camera_groups")) {
        std::vector<double> key;
        key.reserve(views.size()*16);
        for (const auto& view : views) key.insert(key.end(),view.begin(),view.end());
        if (c.shadow_key != key || c.shadow_groups != c.group_revision) {
            c.shadow_key = std::move(key);
            c.shadow_groups = c.group_revision;
            c.shadow_request = c.shadow_key;
            c.shadow_request.insert(c.shadow_request.end(),{double(c.shadow_groups),double(++c.shadow_serial),shadow_packet});
        }
        // Request now, read later. The request above is posted once per set of
        // views; the camera row sends it and keeps the reply on the house's own
        // ticks. Nobody waits here, an offline still included: until the reply
        // for exactly these views has arrived the Desk fallback below is
        // returned and shadow_filtered() stays false, so a caller that needs the
        // exact masks calls again after a later frame. A still is told why its
        // reply will never come.
        if (standalone_still && !c.error.empty()) throw std::runtime_error(c.error);
        if (c.shadow_received == c.shadow_serial) {
            if (c.shadow_frame.size() != words) throw std::runtime_error("Invalid shadow mask length");
            c.filtered_shadow = true;
            std::vector<std::uint32_t> masks;
            masks.reserve(words);
            for (double word : c.shadow_frame) masks.push_back(static_cast<std::uint32_t>(word));
            return masks;
        }
    }
    // Never apply a stale cube face to another light. The Desk supplies all eligible casters.
    if (!connected("camera_backup") || c.backup.size() != c.instances*5) return {};
    std::vector<std::uint32_t> masks(words);
    for (std::size_t i=0; i<c.instances; ++i)
        if (c.group_mask[i]) masks[i/32] |= std::uint32_t{1} << (i%32);
    for (std::size_t i=1; i<views.size(); ++i)
        std::copy_n(masks.begin(),stride,masks.begin()+i*stride);
    return masks;
}

bool ViewRack::high_detail() const { return circuit_->detail() != 0; }

void ViewRack::adjust_detail(int steps) {
    auto& selected = circuit_->detail();
    selected = steps ? steps > 0 : !selected;
    circuit_->last_view.clear();
}

std::optional<ViewRack::Optics> ViewRack::camera_optics() const {
    const auto& c = *circuit_;
    if (c.optics_profiles.empty() || c.camera_detent(4) == 0) return std::nullopt;
    std::size_t row = 0;
    for (std::size_t axis = 0; axis < c.optics_shape.size(); ++axis)
        row = row*c.optics_shape[axis]+std::size_t(c.camera_detent(axis));
    return c.optics_profiles.at(row);
}

bool ViewRack::adjust_camera(std::string_view action, int steps) {
    auto& c = *circuit_;
    const auto index = camera_control_index(action);
    if (c.optics_profiles.empty() || index >= camera_controls.size()) return false;
    auto& value = c.camera_detent(index);
    const int stops = index < c.optics_shape.size() ? c.optics_shape[index] : 2;
    if (index == 4 && !steps) value = !value;
    else value = std::clamp<std::int64_t>(value+(steps ? steps : 1),0,stops-1);
    if (index == 4 && !value) {
        c.selected_head.reset();
        c.head_pose.clear();
    }
    c.last_view.clear();
    return true;
}

bool ViewRack::select_camera_head(std::string_view owner) {
    auto& c = *circuit_;
    const auto head = std::find_if(c.heads.begin(),c.heads.end(),[&](const auto& item) { return item.owner == owner; });
    if (head == c.heads.end()) return false;
    const auto selected = std::size_t(head-c.heads.begin());
    if (c.selected_head == selected) return adjust_camera("finder",-1);
    c.selected_head = selected;
    c.head_pose.clear();
    *head->requested = 1;   // the head publishes its pose on the house's next tick
    if (!c.error.empty()) throw std::runtime_error(c.error);
    c.camera_detent(4) = 1;
    c.last_view.clear();
    return true;
}

bool ViewRack::mounted_camera() const { return circuit_->selected_head.has_value(); }

std::optional<double> ViewRack::camera_position(std::string_view action) const {
    const auto& c = *circuit_;
    const auto index = camera_control_index(action);
    if (c.optics_profiles.empty() || index >= camera_controls.size()) return std::nullopt;
    const int stops = index < c.optics_shape.size() ? c.optics_shape[index] : 2;
    return double(c.camera_detent(index))/(stops-1);
}


bool ViewRack::publish_display(int width, int height, double exposure) {
    const CameraDisplay display{double(width),double(height),exposure};
    return circuit_->camera &&
        nodus_headless_canvas_port_publish(circuit_->camera,"camera_display",&display,sizeof(display));
}

void ViewRack::attach_lens(double fov, std::size_t lamps) {
    circuit_->lens_fov = fov;
    circuit_->lamps = lamps;
}

void ViewRack::attach_video_matrix(bool buffered) { circuit_->buffered = buffered; }

std::size_t ViewRack::view_signal_values() const {
    const auto& c = *circuit_;
    return c.lamps ? phong_view_header+c.instances+c.lamps+1 : 0;
}

void ViewRack::wire_walker(BlueprintMachine::Endpoint walk, int walk_table, int walk_row) {
    auto& c = *circuit_;
    if (!c.camera || c.camera_row < 0) return;
    const ViewRack::Fiber policy{"walker",4,0};
    const Port tx{walk,walk_table,walk_row,7}, rx{c.camera_endpoint,c.camera_table,c.camera_row,11};
    // Walk / Collide sends its walker every tick; the wire advances only when the walker moved.
    const auto output = tx.expose("walker",false,policy,true);
    const auto input = rx.expose("walker",true,policy,true);
    for (auto lane : {tx.endpoint,rx.endpoint}) nodus_headless_row_canvas(c.house,lane.holder,lane.row);
    connect(c.house,tx.endpoint.holder,output,rx.endpoint.holder,input,policy,true);
    // Walk / Collide pose output walker_override -> Walk / Collide geometry override, on the walker's canvas.
    connect(walk.canvas,c.pose_table,contact(c.pose_row,3),walk_table,contact(walk_row,8),ViewRack::Fiber{"walker_override",4,0});
    c.links.emplace("walker",Circuit::Link{{tx.endpoint.holder,output,rx.endpoint.holder,input},policy,true});
}



void ViewRack::enable_guidance(bool enabled) {
    circuit_->guidance_enabled = enabled;
    circuit_->last_view.clear();
}

void ViewRack::scene_occlusion_for_verification(bool enabled) {
    circuit_->scene_occlusion_enabled = enabled;
    circuit_->last_view.clear();
}

std::size_t ViewRack::capture(int width, int height, int tile, const std::function<void(const Exposure&)>& expose,
                             int exposure_limit) {
    auto& c = *circuit_;
    if (!c.revision || c.plan.linear_passes.empty() || width < 1 || height < 1 || tile < 1 || exposure_limit < 1) {
        c.shots.clear();
        throw std::runtime_error("Player Camera cannot start this exposure");
    }
    if (!c.error.empty()) {
        c.shots.clear();
        throw std::runtime_error(c.error);
    }
    const int group_size = (int(c.plan.linear_passes.size())+exposure_limit-1)/exposure_limit;
    const auto order = std::find_if(c.shots.begin(),c.shots.end(),[&](const Circuit::Shot& s) {
        return s.width == width && s.height == height && s.tile == tile && s.group_size == group_size;
    });
    // Request now, read later. Post the order and return 0, "not issued yet".
    // The camera row schedules it on the house's own tick; the same call on a
    // later frame reads the schedule. The camera never steps the graph.
    if (order == c.shots.end()) {
        if (c.shots.size() == Circuit::shot_orders) c.shots.erase(c.shots.begin());
        c.shots.push_back(Circuit::Shot{width,height,tile,group_size});
        return 0;
    }
    if (!order->scheduled) return 0;
    if (order->passes != c.plan.linear_passes) {
        // Issued for a light plan that has since changed. Order it again.
        *order = Circuit::Shot{width,height,tile,group_size};
        return 0;
    }
    // The issued schedule stays the board's latest output: the same order reads it again.
    const auto schedule = order->issued;
    for (const auto& exposure : schedule) expose(exposure);
    return schedule.size();
}

std::uint64_t ViewRack::revision() const { return circuit_->revision; }
std::uint64_t ViewRack::render_revision() const { return circuit_->rendered_revision; }

std::vector<double> encode_phong_view(int feed, const ViewRack::Plan& plan, std::uint64_t render_revision,
                                      std::uint64_t sequence) {
    const auto& o = plan.optics.value_or(ViewRack::Optics{});
    std::vector<double> packet{double(feed),plan.eye[0],plan.eye[1],plan.eye[2],
        plan.direction[0],plan.direction[1],plan.direction[2],plan.fov,plan.aspect,plan.exposure,
        plan.high_detail ? 1. : 0.,plan.from_filter ? 1. : 0.,double(plan.scene_occluded),plan.optics ? 1. : 0.,
        o.focal_mm,o.focus_m,o.f_number,o.gate_width,o.gate_height,o.image_distance,o.pupil_radius,o.film_irradiance,
        plan.sampled ? 1. : 0.,double(render_revision),double(plan.visible.size()),double(plan.linear_passes.size())};
    packet.insert(packet.end(),plan.visible.begin(),plan.visible.end());
    packet.insert(packet.end(),plan.linear_passes.begin(),plan.linear_passes.end());
    packet.push_back(double(sequence));
    return packet;
}

std::optional<PhongViewContext> decode_phong_view(std::span<const double> p) {
    if (p.size() < phong_view_header+1 || !std::all_of(p.begin(),p.end(),[](double v) { return std::isfinite(v); }))
        return std::nullopt;
    const auto feed = p[0];
    const auto visible = p[24], passes = p[25];
    if ((feed != -1. && feed != 0. && feed != 1.) || visible < 0 || passes < 0 ||
        p.size() != phong_view_header+std::size_t(visible)+std::size_t(passes)+1)
        return std::nullopt;
    PhongViewContext view{int(feed)};
    auto& plan = view.plan;
    plan.eye = {p[1],p[2],p[3]};
    plan.direction = {p[4],p[5],p[6]};
    plan.fov = p[7];
    plan.aspect = p[8];
    plan.exposure = p[9];
    plan.high_detail = p[10] != 0.;
    plan.from_filter = p[11] != 0.;
    plan.scene_occluded = static_cast<std::size_t>(p[12]);
    if (p[13] != 0.) plan.optics = ViewRack::Optics{p[14],p[15],p[16],p[17],p[18],p[19],p[20],p[21]};
    plan.sampled = p[22] != 0.;
    view.render_revision = static_cast<std::uint64_t>(p[23]);
    const auto mask = p.begin()+phong_view_header;
    plan.visible.assign(mask,mask+std::ptrdiff_t(visible));
    for (auto it = mask+std::ptrdiff_t(visible); it != p.end()-1; ++it)
        plan.linear_passes.push_back(static_cast<unsigned>(*it));
    return view;
}
std::uint64_t ViewRack::override_revision() const { return circuit_->walk_revision; }
} // namespace studio
