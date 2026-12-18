#include "nodus_shell_contract.h"
#include "studio_view_rack.h"
#include "studio_map_machine.h"
#include "studio_direct_wire.h"
#include "machines/phong_board.h"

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
};

NodusHeadlessFifoConfig optical_fifo(const ViewRack::Fiber& policy) {
    return {8,policy.slots,policy.keep,nodus_headless_abstract_tensor_type_id(),2,16,0};
}

// One optical fiber straight from a board's output to another board's input, wherever their canvases sit in the house.
int optical_fiber(NodusHeadlessGraph* house, const Port& tx, const Port& rx, const ViewRack::Fiber& policy,
                  const std::string& name, bool on_change = false) {
    for (auto lane : {tx.endpoint,rx.endpoint}) nodus_headless_row_canvas(house,lane.holder,lane.row);
    return direct_wire(tx.endpoint.canvas,tx.table,contact(tx.row,tx.pin),rx.endpoint.canvas,rx.table,
                       contact(rx.row,rx.pin),optical_fifo(policy),name,on_change);
}

struct Tensor {
    uint64_t id{};
    ~Tensor() { if (id) nodus_tensor_destroy(id); }
};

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


constexpr std::size_t box_values = 12;
constexpr double layout_packet = -2.;
constexpr char camera_schema[] = "nodus.table-class.v1\nclass PlayerCamera\n"
    "field fov float64 1\nfield aspect float64 1\nfield exposure float64 1\n"
    "field tile_x float64 1\nfield tile_y float64 1\nfield light float64 1\n";
constexpr char head_schema[] = "nodus.table-class.v1\nclass StudioCameraHead\nfield pose float64 7\n";
constexpr std::array<std::string_view,5> camera_controls{"lens","focus","iris","back","finder"};
constexpr const char* fault_ports[6]{"rack_fault_desk","rack_fault_pose","rack_fault_camera","rack_fault_filter",
                                     "rack_fault_importance_in","rack_fault_importance_out"};

std::size_t camera_control_index(std::string_view action) {
    return std::size_t(std::find(camera_controls.begin(),camera_controls.end(),action)-camera_controls.begin());
}

int rack_link_index(const std::string& name) {
    static const std::map<std::string,int,std::less<>> links{
        {"geometry_bounds",machines::rack_link::geometry_bounds},{"geometry_pose",machines::rack_link::geometry_pose},
        {"camera_view",machines::rack_link::camera_view},{"camera_plan",machines::rack_link::camera_plan},
        {"camera_backup",machines::rack_link::camera_backup},{"walk_override",machines::rack_link::walk_override},
        {"camera_groups",machines::rack_link::camera_groups},{"shadow_views",machines::rack_link::shadow_views},
        {"shadow_masks",machines::rack_link::shadow_masks},
        {"emissive_importance",machines::rack_link::emissive_importance},
        {"phong_view",machines::rack_link::phong_view},{"phong_importance",machines::rack_link::phong_importance},
        {"walker",machines::rack_link::walker}};
    const auto found = links.find(name);
    return found == links.end() ? -1 : found->second;
}

NodusHeadlessFifoConfig tensor_fifo(int slots) {
    return {8,slots,0,nodus_headless_abstract_tensor_type_id(),2,16,0};
}

// A canvas port wired to one pin of a board, in or out.
void board_port(NodusHeadlessGraph* canvas, const char* name, bool input, int table, int row, int pin,
                NodusHeadlessFifoConfig fifo) {
    const auto link = nodus_headless_declare_canvas_port(canvas,name,input ? 1 : 0,1);
    const auto boundary = nodus_headless_canvas_root_module(canvas);
    const GP_CanvasEdgeDesc edge = input ? GP_CanvasEdgeDesc{boundary,link,table,contact(row,pin)}
                                         : GP_CanvasEdgeDesc{table,contact(row,pin),boundary,link};
    const auto wire = link < 0 ? -1 : nodus_headless_add_edge(canvas,&edge,0);
    if (wire < 0 || !nodus_headless_configure_edge_fifo(canvas,wire,&fifo))
        throw std::runtime_error(std::string("Cannot wire the camera rack's ") + name + " port");
}

bool post_values(NodusHeadlessGraph* canvas, const char* port, std::span<const double> values) {
    Tensor packet;
    const uint64_t shape[]{values.size()};
    const auto size = values.size()*sizeof(double);
    packet.id = nodus_tensor_create(NODUS_DTYPE_F64,1,shape);
    if (!packet.id || nodus_tensor_write(packet.id,0,values.data(),size) != int64_t(size)) return false;
    if (!nodus_headless_canvas_port_publish(canvas,port,&packet.id,sizeof(packet.id))) return false;
    packet.id = 0;
    return true;
}

bool take_values(NodusHeadlessGraph* canvas, const char* port, std::vector<double>& values) {
    Tensor packet;
    std::size_t bytes{};
    if (!canvas || !nodus_headless_canvas_port_consume(canvas,port,&packet.id,sizeof(packet.id),&bytes)) return false;
    NodusTensorDesc shape{};
    if (bytes != sizeof(packet.id) || nodus_tensor_describe(packet.id,&shape) != NODUS_OK ||
        shape.dtype != NODUS_DTYPE_F64 || shape.rank != 1 || !shape.shape[0])
        throw std::runtime_error(std::string("Invalid camera rack signal on ") + port);
    values.resize(shape.shape[0]);
    const auto size = values.size()*sizeof(double);
    if (nodus_tensor_read(packet.id,0,values.data(),size) != int64_t(size))
        throw std::runtime_error(std::string("Incomplete camera rack signal on ") + port);
    return true;
}
} // namespace

// The shell's view of the rack: how it was wired, and the latest of what its boards sent. Nothing here is read or
// written by a board; the shell talks to them on their ports.
struct ViewRack::Circuit {
    NodusHeadlessGraph* root{};
    NodusHeadlessGraph* house{};
    struct Link { int wire{-1}; Fiber policy; bool seated{}; };
    std::map<std::string,Link> links;
    NodusHeadlessGraph* camera{};
    NodusHeadlessGraph* geometry_filter{};
    std::array<NodusHeadlessGraph*,6> board_canvas{};
    BlueprintMachine::Endpoint filter_endpoint, camera_endpoint;
    int camera_table{-1}, camera_row{-1}, pose_table{-1}, pose_row{-1}, filter_table{-1}, filter_row{-1};
    std::array<bool,6> registered{};
    bool head_registered{};
    std::filesystem::path importance_receipt;
    int importance_table{-1};
    std::size_t instances{}, lamps{};
    bool has_chip{}, has_importance{}, guidance_enabled = true;
    std::vector<GeometryGroup> groups;
    std::map<std::string,std::string,std::less<>> authored_rooms;
    std::shared_ptr<machines::CameraRackSetup> setup = std::make_shared<machines::CameraRackSetup>();
    std::vector<std::string> head_owners;
    // The latest of what the boards sent.
    std::uint64_t request{}, filter_revision{}, rendered_revision{}, group_revision{}, walk_revision{};
    bool from_filter{}, sampled{}, mounted{}, proximity_received{};
    std::int64_t detail = 1, selected_head = -1;
    std::array<std::int64_t,5> detents{};
    std::vector<double> group_mask;
    std::vector<std::int64_t> overrides;
    std::map<int,Plan> plans;   // the newest planned view of each feed (-1 the direct view)
    int newest_feed{-1};
    Plan provisional;
    std::string error;
    // Shadow and light requests: what was asked, under which serial, and the newest answer.
    std::vector<double> shadow_key, shadow_frame, light_key, light_mask;
    std::uint64_t shadow_groups{}, shadow_serial{}, shadow_received{}, light_serial{}, light_first{}, light_received{};
    bool filtered_shadow{};
    struct ShotKey {
        int width, height, tile, group_size;
        auto operator<=>(const ShotKey&) const = default;
    };
    std::map<ShotKey,std::vector<Exposure>> shots;
    std::vector<ShotKey> posted;

    bool group_enabled(std::size_t index) const {
        if (index < overrides.size() && overrides[index] >= 0) return overrides[index] != 0;
        return index < setup->group_defaults.size() && setup->group_defaults[index];
    }
    bool order(std::initializer_list<double> values) { return order(std::vector<double>(values)); }
    bool order(const std::vector<double>& values) {
        return camera && post_values(camera,"rack_camera_order",values);
    }

    void load_groups(const std::filesystem::path& folder) {
        std::ifstream index(folder/"blueprint-geometry-groups.txt");
        if (!index) return;
        std::ifstream settings(folder/"blueprint-geometry-excluded-labels.txt");
        std::vector<std::string> excluded;
        for (std::string label; settings >> std::quoted(label);) excluded.push_back(std::move(label));
        for (std::string line; std::getline(index,line);) {
            std::istringstream row(line);
            GeometryGroup group;
            if (!(row >> std::quoted(group.identity))) throw std::runtime_error("Invalid Blueprint geometry group");
            for (std::string label; row >> std::quoted(label);) group.labels.push_back(std::move(label));
            setup->group_defaults.push_back(std::none_of(group.labels.begin(),group.labels.end(),[&](const auto& label) {
                return std::find(excluded.begin(),excluded.end(),label) != excluded.end();
            }));
            groups.push_back(std::move(group));
        }
        std::vector<double> members(instances);
        std::ifstream data(folder/"blueprint-geometry-group-members.f64",std::ios::binary);
        if (groups.empty() || !data.read(reinterpret_cast<char*>(members.data()),std::streamsize(members.size()*sizeof(double))) ||
            data.peek() != EOF) throw std::runtime_error("Invalid Blueprint geometry group membership");
        for (double value : members) {
            if (!std::isfinite(value) || value < 0 || value >= double(groups.size()) || std::floor(value) != value)
                throw std::runtime_error("Geometry group membership addresses an unknown group");
            setup->group_members.push_back(static_cast<std::size_t>(value));
        }
    }

    void load_optics(const std::filesystem::path& path) {
        if (!std::filesystem::exists(path)) return;
        std::ifstream input(path);
        std::string header;
        input >> header;
        if (header != "studio-camera-optics-v1") throw std::runtime_error("Invalid Studio camera optics package");
        std::size_t profiles = 1;
        for (int& extent : setup->optics_shape) {
            if (!(input >> extent) || extent < 2 || extent > 32)
                throw std::runtime_error("Invalid installed camera selector range");
            profiles *= std::size_t(extent);
        }
        setup->optics_profiles.resize(profiles);
        for (auto& row : setup->optics_profiles) {
            if (!(input >> row.focal_mm >> row.focus_m >> row.f_number >> row.gate_width >> row.gate_height >>
                           row.image_distance >> row.pupil_radius >> row.film_irradiance) ||
                row.focus_m <= 0 || row.gate_width <= 0 || row.gate_height <= 0 || row.image_distance <= 0 ||
                row.pupil_radius <= 0 || row.film_irradiance <= 0)
                throw std::runtime_error("Invalid installed Studio lens and back profile");
        }
        detents = {0,setup->optics_shape[1]/2,0,setup->optics_shape[3]/2,0};
    }

    void load_heads(const std::filesystem::path& path) {
        if (!std::filesystem::exists(path)) return;
        std::ifstream input(path);
        for (std::string owner, board; input >> std::quoted(owner) >> std::quoted(board);) {
            Vec eye, forward;
            if (!(input >> eye[0] >> eye[1] >> eye[2] >> forward[0] >> forward[1] >> forward[2]) ||
                std::abs(dot(forward,forward)-1.) > 1e-4 || std::abs(forward[1]) > .999)
                throw std::runtime_error("Invalid placed Studio camera head");
            setup->heads.push_back({eye[0],eye[1],eye[2],forward[0],forward[1],forward[2]});
            head_owners.push_back(std::move(owner));
            head_boards.push_back(std::move(board));
        }
    }
    std::vector<std::string> head_boards;

    // The heads' boards on the camera's canvas: each sends its placed pose to the Player Camera.
    void mount_heads() {
        if (setup->heads.empty()) return;
        head_registered = tool_registry_global().register_tool({machines::camera_head_tool,machines::camera_head_tool,
            ToolCaps::None,{},[] { return ToolRegistry::Factory::result_type(machines::make_camera_head(),
                                                                              [](ITool* row) { delete row; }); }});
        if (!head_registered) throw std::runtime_error("Cannot register Studio camera head firmware");
        for (std::size_t i = 0; i < setup->heads.size(); ++i) {
            const auto table = add_table(camera,head_boards[i]);
            if (!nodus_headless_set_module_class(camera,table,head_schema))
                throw std::runtime_error("Cannot configure Studio camera head table");
            uint64_t count{};
            const char* storage{};
            auto* pose = static_cast<double*>(nodus_headless_module_object_field(camera,table,"pose",&count,&storage));
            if (!pose || count != 7) throw std::runtime_error("Missing camera head pose storage");
            std::copy(setup->heads[i].begin(),setup->heads[i].end(),pose);
            pose[6] = double(i);
            const auto row = nodus_headless_bind_plugin_tool(camera,table,machines::camera_head_tool);
            if (row < 0) throw std::runtime_error("Cannot bind posed Studio camera head board");
            connect(camera,table,contact(row,0),camera_table,contact(camera_row,4));
        }
    }

    void receive() {
        std::vector<double> values;
        while (take_values(camera,"rack_camera_status",values)) {
            namespace s = machines::camera_status;
            if (values.size() < s::header || values.size() < s::header+std::size_t(values[s::instances])+1)
                throw std::runtime_error("Invalid Player Camera status");
            request = uint64_t(values[s::request]);
            filter_revision = uint64_t(values[s::filter_revision]);
            rendered_revision = uint64_t(values[s::rendered_revision]);
            from_filter = values[s::from_filter] != 0.;
            group_revision = uint64_t(values[s::group_revision]);
            detail = std::int64_t(values[s::detail]);
            sampled = values[s::sampled] != 0.;
            selected_head = std::int64_t(values[s::selected_head]);
            mounted = values[s::mounted] != 0.;
            for (std::size_t i = 0; i < detents.size(); ++i) detents[i] = std::int64_t(values[s::detents+i]);
            const auto count = std::size_t(values[s::instances]);
            const auto mask = values.begin()+std::ptrdiff_t(s::header);
            group_mask.assign(mask,mask+std::ptrdiff_t(count));
            const auto groups_at = s::header+count;
            const auto group_count = std::size_t(values[groups_at]);
            if (values.size() != groups_at+1+group_count) throw std::runtime_error("Invalid Player Camera group status");
            overrides.assign(values.begin()+std::ptrdiff_t(groups_at+1),values.end());
        }
        while (take_values(camera,"rack_camera_planned",values))
            if (auto view = decode_phong_view(values)) {
                newest_feed = view->feed;
                plans[view->feed] = std::move(view->plan);
            }
        while (take_values(camera,"rack_camera_replies",values)) {
            const auto tag = values.back();
            values.pop_back();
            if (tag == machines::shadow_reply_packet && !values.empty()) {
                shadow_received = uint64_t(values.back());
                values.pop_back();
                shadow_frame = std::move(values);
            } else if (tag == machines::light_reply_packet && !values.empty()) {
                light_received = uint64_t(values.back());
                values.pop_back();
                light_mask = std::move(values);
            } else if (tag == machines::shot_reply_packet && values.size() >= 4 && (values.size()-4)%7 == 0) {
                const ShotKey key{int(values[0]),int(values[1]),int(values[2]),int(values[3])};
                auto& schedule = shots[key];
                schedule.clear();
                for (std::size_t i = 4; i < values.size(); i += 7)
                    schedule.push_back({int(values[i]),int(values[i+1]),int(values[i+2]),int(values[i+3]),
                                        int(values[i+4]),int(values[i+5]),values[i+6] != 0.});
            }
        }
        std::size_t size{};
        for (std::uint64_t revision{}; board_canvas[1] &&
             nodus_headless_canvas_port_consume(board_canvas[1],"rack_pose_revision",&revision,sizeof(revision),&size);)
            if (size == sizeof(revision)) walk_revision = revision;
        while (take_values(geometry_filter,"rack_filter_status",values)) proximity_received = values[0] != 0.;
        for (std::size_t board = 0; board < board_canvas.size(); ++board) {
            Tensor text;
            if (!board_canvas[board] ||
                !nodus_headless_canvas_port_consume(board_canvas[board],fault_ports[board],&text.id,sizeof(text.id),&size))
                continue;
            NodusTensorDesc desc{};
            if (size != sizeof(text.id) || nodus_tensor_describe(text.id,&desc) != NODUS_OK) continue;
            std::string reason(desc.shape[0],'\0');
            nodus_tensor_read(text.id,0,reason.data(),reason.size());
            if (error.empty()) error = std::string(machines::camera_rack_tools[board]) + ": " + reason;
        }
    }
};

ViewRack::ViewRack() : circuit_(std::make_unique<Circuit>()) {}
ViewRack::~ViewRack() {
    if (circuit_->head_registered) tool_registry_global().unregister_tool(machines::camera_head_tool);
    for (unsigned i = 0; i < circuit_->registered.size(); ++i)
        if (circuit_->registered[i]) tool_registry_global().unregister_tool(machines::camera_rack_tools[i]);
}

void ViewRack::receive() const { circuit_->receive(); }

void ViewRack::boot(NodusHeadlessGraph* root, NodusHeadlessGraph* house, BlueprintMachine::Endpoint desk,
                    BlueprintMachine::Endpoint walk, BlueprintMachine::Endpoint camera, BlueprintMachine::Endpoint filter,
                    const std::filesystem::path& folder, const std::string& camera_board, const std::string& filter_board,
                    BlueprintMachine::Endpoint phong, int phong_table, int scene_row, int phong_work_row,
                    const Fibers& fibers) {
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
    // Everything the boards are built with is read here, at load.
    std::ifstream file(folder/"blueprint-geometry-bounds.f64", std::ios::binary | std::ios::ate);
    const auto bytes = file ? static_cast<std::streamoff>(file.tellg()) : 0;
    if (bytes <= 0 || bytes % (5*sizeof(double)) || bytes > (1u<<27))
        throw std::runtime_error("Blueprint geometry index is missing or invalid");
    std::vector<double> bounds(std::size_t(bytes)/sizeof(double)), layout;
    c.instances = bounds.size()/5;
    c.setup->instances = c.instances;
    c.load_groups(folder);
    file.seekg(0);
    if (!file.read(reinterpret_cast<char*>(bounds.data()), bytes))
        throw std::runtime_error("Cannot read Blueprint geometry index");
    std::shared_ptr<VisibilityChip> chip;
    if (std::ifstream source(folder/"blueprint-geometry-layout.f64",std::ios::binary); source) {
        layout.resize(c.instances*18);
        if (!source.read(reinterpret_cast<char*>(layout.data()),std::streamsize(layout.size()*sizeof(double))) ||
            source.peek() != EOF)
            throw std::runtime_error("Blueprint mesh layout differs from the geometry index");
        layout.push_back(layout_packet);
        chip = std::make_shared<VisibilityChip>(folder);
        c.has_chip = true;
    }
    if (std::ifstream solid(folder/"blueprint-geometry-occluders.f64",std::ios::binary|std::ios::ate); solid) {
        const auto length = static_cast<std::streamoff>(solid.tellg());
        if (length < 0 || length % (box_values*sizeof(double)) || length > (1u<<24))
            throw std::runtime_error("Invalid Blueprint solid faces");
        const auto offset = bounds.size();
        bounds.resize(offset+std::size_t(length)/sizeof(double));
        solid.seekg(0);
        if (length && !solid.read(reinterpret_cast<char*>(bounds.data()+offset),length))
            throw std::runtime_error("Cannot read Blueprint solid faces");
    }
    c.load_optics(folder/"camera-optics.txt");
    c.load_heads(folder/"camera-heads.txt");
    c.setup->sampled_visibility = c.has_chip;
    c.setup->has_phong = phong.canvas && scene_row >= 0;
    c.group_mask.assign(c.instances,1.);
    for (std::size_t i = 0; i < c.setup->group_members.size(); ++i) c.group_mask[i] = c.group_enabled(c.setup->group_members[i]);
    const std::shared_ptr<const machines::CameraRackSetup> setup = c.setup;
    machines::VisibilitySampler sampler;
    if (chip) sampler = [chip](std::span<const float> mesh, std::span<const double> layout, std::span<const Mat> poses,
                               std::span<const double> view, std::span<const double> allowed, std::size_t count) {
        return chip->run(mesh,layout,poses,view,allowed,count);
    };
    const auto instances = c.instances;
    using Factory = std::function<ITool*()>;
    const Factory factories[6]{
        [bounds,layout,instances] { return machines::make_rack_desk(bounds,layout,instances); },
        [instances] { return machines::make_rack_pose(instances); },
        [setup] { return machines::make_rack_camera(setup); },
        [instances,sampler] { return machines::make_rack_filter(instances,sampler); },
        [] { return machines::make_rack_importance_in(); },
        [] { return machines::make_rack_importance_out(); }};
    const auto enrol = [&](int kind) {
        c.registered[kind] = tool_registry_global().register_tool({machines::camera_rack_tools[kind],
            machines::camera_rack_tools[kind],ToolCaps::None,{},[make=factories[kind]] {
                return std::unique_ptr<ITool,std::function<void(ITool*)>>(make(),[](ITool* tool) { delete tool; });
            }});
        if (!c.registered[kind]) throw std::runtime_error("Cannot register view rack board tool");
    };

    const BlueprintMachine::Endpoint endpoints[]{desk,walk,camera,filter};
    const std::string boards[]{"Blueprint geometry index", "Walk / Collide pose output", camera_board, filter_board};
    int tables[4], rows[4];
    for (int i = 0; i < 4; ++i) {
        enrol(i);
        tables[i] = add_table(endpoints[i].canvas, boards[i]);
        if (i == 2 && !nodus_headless_set_module_class(camera.canvas, tables[i], camera_schema))
            throw std::runtime_error("Cannot configure the Player Camera table");
        rows[i] = nodus_headless_bind_plugin_tool(endpoints[i].canvas, tables[i], machines::camera_rack_tools[i]);
        if (rows[i] < 0) throw std::runtime_error("Cannot bind view rack firmware");
        c.board_canvas[i] = endpoints[i].canvas;
        board_port(endpoints[i].canvas,fault_ports[i],false,tables[i],rows[i],i == 0 ? 2 : i == 1 ? 5 : i == 2 ? 19 : 16,
                   tensor_fifo(2));
    }
    c.camera_table = tables[2];
    c.camera_row = rows[2];
    c.pose_table = tables[1];
    c.pose_row = rows[1];
    c.filter_table = tables[3];
    c.filter_row = rows[3];
    // The shell's ports: orders to the Player Camera, its status, views and replies, the pose output's walk
    // revision, the filter's orders, mesh and status.
    board_port(camera.canvas,"rack_camera_order",true,tables[2],rows[2],13,tensor_fifo(64));
    board_port(camera.canvas,"rack_camera_status",false,tables[2],rows[2],14,tensor_fifo(8));
    board_port(camera.canvas,"rack_camera_planned",false,tables[2],rows[2],15,tensor_fifo(8));
    board_port(camera.canvas,"rack_camera_replies",false,tables[2],rows[2],16,tensor_fifo(16));
    board_port(walk.canvas,"rack_pose_revision",false,tables[1],rows[1],4,{int32_t(sizeof(uint64_t)),8,0,-1,2,0,0});
    board_port(filter.canvas,"rack_filter_order",true,tables[3],rows[3],12,tensor_fifo(16));
    board_port(filter.canvas,"rack_filter_mesh",true,tables[3],rows[3],13,tensor_fifo(2));
    board_port(filter.canvas,"rack_filter_status",false,tables[3],rows[3],15,tensor_fifo(4));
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
        for (const auto* field : machines::importance_fields)
            schema += std::string("field ") + field + " float64 " + std::to_string(machines::emissive_batch) + "\n";
        schema += machines::importance_batch_fields;
        if (!nodus_headless_set_module_class(filter.canvas,table,schema.c_str()))
            throw std::runtime_error("Cannot configure the emissive sphere chip columns");
        enrol(4);
        enrol(5);
        const auto input = nodus_headless_bind_plugin_tool(filter.canvas,table,machines::camera_rack_tools[4]);
        const auto chip_row = nodus_headless_bind_plugin_tool(filter.canvas,table,tool);
        const auto output = nodus_headless_bind_plugin_tool(filter.canvas,table,machines::camera_rack_tools[5]);
        if (input < 0 || chip_row < 0 || output < 0)
            throw std::runtime_error("Cannot mount the emissive importance rows");
        connect(filter.canvas,tables[3],contact(rows[3],6),table,contact(input,0));
        const auto reply = connect(filter.canvas,table,contact(output,0),tables[3],contact(rows[3],5));
        if (!nodus_headless_set_edge_delay(filter.canvas,reply,1))
            throw std::runtime_error("Cannot configure the emissive chip's return FIFO");
        connect(filter.canvas,tables[3],contact(rows[3],14),table,contact(output,1));
        board_port(filter.canvas,"rack_importance_emitters",true,table,input,1,tensor_fifo(2));
        board_port(filter.canvas,fault_ports[4],false,table,input,2,tensor_fifo(2));
        board_port(filter.canvas,fault_ports[5],false,table,output,2,tensor_fifo(2));
        c.board_canvas[4] = c.board_canvas[5] = filter.canvas;
        c.has_importance = true;
    }
    c.mount_heads();
    const auto patch = [&](Port tx, Port rx, const char* name) {
        const auto& policy = fibers.at(name);
        c.links.emplace(name,Circuit::Link{optical_fiber(house,tx,rx,policy,name),policy,true});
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
        optical_fiber(house,tx,rx,policy,"camera_pose");
    }
    if (c.has_chip && !nodus_headless_set_module_exec_mode(filter.canvas,tables[3],3))
        throw std::runtime_error("Cannot set the placed Geometry Filter table to Free");
    {
        // The window the camera serves: the shell contract's display info (nodus_shell_contract.h).
        const auto link = nodus_headless_declare_canvas_port(camera.canvas,nodus_shell_display_info,1,1);
        const GP_CanvasEdgeDesc edge{nodus_headless_canvas_root_module(camera.canvas),link,tables[2],contact(rows[2],10)};
        const NodusHeadlessFifoConfig fifo{int32_t(sizeof(NodusShellDisplayInfo)),1,1,-1,2,0,0};
        const auto display = link < 0 ? -1 : nodus_headless_add_edge(camera.canvas,&edge,0);
        if (display < 0 || !nodus_headless_configure_edge_fifo(camera.canvas,display,&fifo) ||
            !nodus_headless_set_edge_on_change(camera.canvas,display,1))
            throw std::runtime_error("Cannot wire the Player Camera's display input");
    }
    if (c.setup->has_phong) {
        patch({camera,tables[2],rows[2],3},{phong,phong_table,scene_row,0},"phong_view");
        patch({camera,tables[2],rows[2],9},{phong,phong_table,scene_row,1},"phong_importance");
        if (phong_work_row < 0) throw std::runtime_error("The Phong board has no resolve chip for the camera's status");
        // The camera's status to the Phong board's camera input: the draw's groups and detail, from the library.
        direct_wire(camera.canvas,tables[2],contact(rows[2],17),phong.canvas,phong_table,
                    contact(phong_work_row,studio::machines::phong_state_pin+studio::machines::phong_state_camera),
                    tensor_fifo(2),"camera status to Phong");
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
    if (direct_wire_seated(c.house,link.wire) == seated) return;
    seat_direct_wire(c.house,link.wire,seated,name);
    link.seated = seated;
    if (name == "shadow_views" || name == "shadow_masks" || name == "camera_groups" ||
        name == "geometry_bounds" || name == "geometry_pose") {
        c.shadow_key.clear();
        c.filtered_shadow = false;
    }
    if (name == "camera_view" || name == "camera_plan") {
        c.light_key.clear();
        c.light_mask.clear();
    }
    // The Player Camera learns which of its fibers are seated by order; the cable itself is the graph's.
    if (const auto index = rack_link_index(name); index >= 0) c.order({machines::camera_order::seat,double(index),seated ? 1. : 0.});
}

bool ViewRack::shadow_filtered() const { return circuit_->filtered_shadow; }
bool ViewRack::guidance_current() const {
    receive();
    return circuit_->from_filter && circuit_->filter_revision == circuit_->request;
}

const ViewRack::Plan& ViewRack::update(const ViewPose& walk, double fov, double aspect, double exposure,
                                     std::size_t lights,std::span<const Mat>,int,int,const StillCamera* still) {
    auto& c = *circuit_;
    receive();
    if (!c.error.empty()) throw std::runtime_error(c.error);
    // The live view is what the Player Camera planned in its own tick, read here. A still, or a view before the
    // camera's first plan, is the walker's or the still's view over the enabled geometry groups.
    if (!still) {
        const auto found = c.plans.find(-1);
        if (found != c.plans.end()) return found->second;
        if (const auto newest = c.plans.find(c.newest_feed); newest != c.plans.end()) return newest->second;
    }
    auto& plan = c.provisional;
    plan.optics = still ? still->optics : camera_optics();
    if (still) fov = still->fov;
    if (plan.optics) fov = plan.optics->field(aspect);
    plan.eye = still ? still->eye : walk.eye;
    plan.direction = still ? still->direction : walk.heading;
    plan.fov = fov;
    plan.aspect = aspect;
    plan.exposure = exposure;
    plan.high_detail = c.detail != 0;
    plan.from_filter = false;
    plan.sampled = false;
    plan.scene_occluded = 0;
    plan.visible = c.group_mask;
    plan.linear_passes.clear();
    for (unsigned i = 0; i < lights; ++i) plan.linear_passes.push_back(i);
    return plan;
}

ViewRack::StillCamera ViewRack::still_camera(const ViewPose& walk, double fov, double aspect) const {
    const auto& c = *circuit_;
    receive();
    const auto optics = camera_optics();
    const bool mounted = c.mounted && c.selected_head >= 0 && std::size_t(c.selected_head) < c.setup->heads.size();
    const auto* head = mounted ? c.setup->heads[std::size_t(c.selected_head)].data() : nullptr;
    return {head ? Vec{head[0],head[1],head[2]} : walk.eye, head ? Vec{head[3],head[4],head[5]} : walk.heading,
            optics ? optics->field(aspect) : fov,optics};
}

bool ViewRack::has_sampled_visibility() const { return circuit_->has_chip; }

void ViewRack::wire_room_proximity(int clock_table,int clock_contact,std::span<const std::string> rooms) {
    auto& c=*circuit_;
    std::vector<double> order{2.,double(c.groups.size())};
    for (std::size_t index=0;index<c.groups.size();++index) {
        int room_index = -1;
        if (const auto owner=c.authored_rooms.find(c.groups[index].identity); owner!=c.authored_rooms.end())
            if (const auto room=std::ranges::find(rooms,owner->second); room!=rooms.end()) room_index=int(room-rooms.begin());
        order.push_back(room_index);
    }
    post_values(c.geometry_filter,"rack_filter_order",order);
    const Fiber policy{"",4,0};
    nodus_headless_row_canvas(c.house,c.filter_endpoint.holder,c.filter_endpoint.row);
    direct_wire(c.house,clock_table,clock_contact,c.filter_endpoint.canvas,c.filter_table,contact(c.filter_row,11),
                optical_fifo(policy),"room_proximity");
}

bool ViewRack::room_proximity_received() const {
    receive();
    return circuit_->proximity_received;
}

std::span<const double> ViewRack::live_light_mask(std::span<const Light> sources,
        std::span<const LightMixValue> settings,const PhongView& view,double near_plane,double far_plane) {
    auto& c=*circuit_;
    receive();
    if (!c.guidance_enabled || !connected("geometry_bounds") || !connected("geometry_pose") ||
        !connected("camera_view") || !connected("camera_groups") || !connected("camera_plan") ||
        sources.empty() || sources.size()!=settings.size())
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
        constexpr std::size_t header = 10;
        const auto changed_emitters=c.light_key.size()!=key.size() ||
            !std::equal(key.begin()+header,key.end(),c.light_key.begin()+header);
        c.light_key=std::move(key);
        ++c.light_serial;
        if (changed_emitters) c.light_first=c.light_serial;
        std::vector<double> order{double(machines::camera_order::light),double(c.light_serial)};
        order.insert(order.end(),c.light_key.begin(),c.light_key.end());
        c.order(order);
    }
    if (c.light_received<c.light_first || c.light_mask.size()!=sources.size()) return {};
    return c.light_mask;
}

bool ViewRack::light_intersects_view(const Light& light,const LightMixValue& mix,const PhongView& view,
                                    double threshold,double near_plane,double far_plane) {
    return machines::light_reaches_view(light.position,std::max({light.color[0],light.color[1],light.color[2]}),
        light.intensity,light.intensity_gain*mix.intensity,mix.falloff,view.eye,view.direction,view.fov,view.aspect,
        threshold,near_plane,far_plane);
}

void ViewRack::attach_emitters(std::span<const Light> lamps) {
    auto& c = *circuit_;
    if (!c.has_importance) return;
    std::map<std::string_view,std::size_t> groups;
    for (std::size_t i=0; i<c.groups.size(); ++i) groups.emplace(c.groups[i].identity,i);
    std::vector<double> emitters;
    for (const auto& lamp : lamps) {
        const auto group = groups.find(lamp.group);
        if (group == groups.end() || lamp.intensity <= 0.) continue;
        emitters.insert(emitters.end(),{lamp.position[0],lamp.position[1],lamp.position[2],double(group->second),
                                        std::sqrt(lamp.intensity/std::numbers::pi)});
    }
    if (!emitters.empty()) post_values(c.geometry_filter,"rack_importance_emitters",emitters);
    post_values(c.geometry_filter,"rack_filter_order",std::array{1.,emitters.empty() ? 0. : 1.});
}

std::filesystem::path ViewRack::table_product(const NodusHeadlessGraph* graph,int module) const {
    const auto& c = *circuit_;
    return graph == c.geometry_filter && module == c.importance_table ? c.importance_receipt : std::filesystem::path{};
}

bool ViewRack::sampled_visibility_enabled() const {
    receive();
    return has_sampled_visibility() && circuit_->sampled;
}

bool ViewRack::adjust_sampled_visibility(int steps) {
    if (!has_sampled_visibility()) return false;
    return circuit_->order({machines::camera_order::sampled,double(steps)});
}

void ViewRack::attach_geometry(std::shared_ptr<const std::vector<float>> geometry) {
    auto& c = *circuit_;
    if (!geometry || !c.has_chip) return;
    // The Blueprint fiber's mesh goes to the Geometry Filter on its mesh port; the board keeps its own copy.
    Tensor mesh;
    const uint64_t shape[]{geometry->size()};
    const auto size = geometry->size()*sizeof(float);
    mesh.id = nodus_tensor_create(NODUS_DTYPE_F32,1,shape);
    if (!mesh.id || nodus_tensor_write(mesh.id,0,geometry->data(),size) != int64_t(size) ||
        !nodus_headless_canvas_port_publish(c.geometry_filter,"rack_filter_mesh",&mesh.id,sizeof(mesh.id)))
        throw std::runtime_error("Cannot send the Blueprint mesh to the Geometry Filter");
    mesh.id = 0;
}

std::span<const ViewRack::GeometryGroup> ViewRack::geometry_groups() const { return circuit_->groups; }
bool ViewRack::geometry_group_enabled(std::size_t index) const {
    receive();
    return circuit_->group_enabled(index);
}

void ViewRack::toggle_geometry_group(std::size_t index) {
    if (index < circuit_->groups.size()) circuit_->order({machines::camera_order::group,double(index)});
}

std::span<const double> ViewRack::geometry_group_mask() const {
    receive();
    return circuit_->group_mask;
}
std::uint64_t ViewRack::geometry_group_revision() const {
    receive();
    return circuit_->group_revision;
}

void ViewRack::invalidate_view() { circuit_->order({machines::camera_order::invalidate}); }

void ViewRack::translate_geometry(int pose,const Vec& translation) {
    circuit_->order({machines::camera_order::translate,double(pose),translation[0],translation[1],translation[2]});
}

std::vector<std::uint32_t> ViewRack::shadow_casters(std::span<const Mat> views, bool standalone_still) {
    if (views.empty()) return {};
    auto& c = *circuit_;
    receive();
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
            std::vector<double> order{double(machines::camera_order::shadow),double(++c.shadow_serial)};
            order.insert(order.end(),c.shadow_key.begin(),c.shadow_key.end());
            c.order(order);
        }
        // Request now, read later. The request above is posted once per set of views; the Player Camera sends it
        // and its reply comes back on the replies port. Until the reply for exactly these views has arrived the
        // Desk fallback below is returned and shadow_filtered() stays false.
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
    if (!connected("camera_backup") || c.group_mask.size() != c.instances) return {};
    std::vector<std::uint32_t> masks(words);
    for (std::size_t i=0; i<c.instances; ++i)
        if (c.group_mask[i]) masks[i/32] |= std::uint32_t{1} << (i%32);
    for (std::size_t i=1; i<views.size(); ++i)
        std::copy_n(masks.begin(),stride,masks.begin()+std::ptrdiff_t(i*stride));
    return masks;
}

bool ViewRack::high_detail() const {
    receive();
    return circuit_->detail != 0;
}

void ViewRack::adjust_detail(int steps) { circuit_->order({machines::camera_order::detail,double(steps)}); }

std::optional<ViewRack::Optics> ViewRack::camera_optics() const {
    const auto& c = *circuit_;
    receive();
    const auto& s = *c.setup;
    if (s.optics_profiles.empty() || c.detents[4] == 0) return std::nullopt;
    std::size_t row = 0;
    for (std::size_t axis = 0; axis < s.optics_shape.size(); ++axis)
        row = row*std::size_t(s.optics_shape[axis])+std::size_t(c.detents[axis]);
    return s.optics_profiles.at(row);
}

bool ViewRack::adjust_camera(std::string_view action, int steps) {
    const auto index = camera_control_index(action);
    if (circuit_->setup->optics_profiles.empty() || index >= camera_controls.size()) return false;
    return circuit_->order({machines::camera_order::detent,double(index),double(steps)});
}

bool ViewRack::select_camera_head(std::string_view owner) {
    auto& c = *circuit_;
    receive();
    const auto head = std::find(c.head_owners.begin(),c.head_owners.end(),owner);
    if (head == c.head_owners.end()) return false;
    if (!c.error.empty()) throw std::runtime_error(c.error);
    return c.order({machines::camera_order::head,double(head-c.head_owners.begin())});
}

bool ViewRack::mounted_camera() const {
    receive();
    return circuit_->selected_head >= 0;
}

std::optional<double> ViewRack::camera_position(std::string_view action) const {
    const auto& c = *circuit_;
    receive();
    const auto index = camera_control_index(action);
    if (c.setup->optics_profiles.empty() || index >= camera_controls.size()) return std::nullopt;
    const int stops = index < c.setup->optics_shape.size() ? c.setup->optics_shape[index] : 2;
    return double(c.detents[index])/(stops-1);
}

void ViewRack::wire_frame_orders(NodusHeadlessGraph* canvas, int table, int contact_index) {
    const auto& c = *circuit_;
    if (!c.camera || c.camera_row < 0 || !canvas || table < 0 || contact_index < 0) return;
    // The camera's frame orders (pin 18) to the render timing card, or straight to the Phong board's frame pin.
    direct_wire(c.camera,c.camera_table,contact(c.camera_row,18),canvas,table,contact_index,
                {int32_t(sizeof(machines::FrameOrder)),4,0,-1,2,0,0},"camera frame orders");
}

void ViewRack::attach_lens(double fov, std::size_t lamps) {
    circuit_->lamps = lamps;
    circuit_->order({machines::camera_order::lens,fov,double(lamps)});
}

void ViewRack::attach_video_matrix(bool buffered) {
    circuit_->order({machines::camera_order::buffered,buffered ? 1. : 0.});
}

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
    const auto wire = optical_fiber(c.house,tx,rx,policy,"walker",true);
    // Walk / Collide pose output walker_override -> Walk / Collide geometry override, on the walker's canvas.
    connect(walk.canvas,c.pose_table,contact(c.pose_row,3),walk_table,contact(walk_row,8),ViewRack::Fiber{"walker_override",4,0});
    c.links.emplace("walker",Circuit::Link{wire,policy,true});
}

void ViewRack::enable_guidance(bool enabled) {
    circuit_->guidance_enabled = enabled;
    circuit_->order({machines::camera_order::guidance,enabled ? 1. : 0.});
}

void ViewRack::scene_occlusion_for_verification(bool enabled) {
    circuit_->order({machines::camera_order::occlusion,enabled ? 1. : 0.});
}

std::size_t ViewRack::capture(int width, int height, int tile, const std::function<void(const Exposure&)>& expose,
                             int exposure_limit) {
    auto& c = *circuit_;
    receive();
    const auto plan = c.plans.find(c.newest_feed);
    if (!c.request || plan == c.plans.end() || plan->second.linear_passes.empty() || width < 1 || height < 1 ||
        tile < 1 || exposure_limit < 1)
        throw std::runtime_error("Player Camera cannot start this exposure");
    if (!c.error.empty()) throw std::runtime_error(c.error);
    const int group_size = (int(plan->second.linear_passes.size())+exposure_limit-1)/exposure_limit;
    const Circuit::ShotKey key{width,height,tile,group_size};
    // Request now, read later. Post the order and return 0, "not issued yet". The Player Camera schedules it on
    // its own tick and sends the schedule back; the same call on a later frame reads it.
    const auto schedule = c.shots.find(key);
    if (schedule == c.shots.end()) {
        if (std::find(c.posted.begin(),c.posted.end(),key) == c.posted.end() &&
            c.order({machines::camera_order::shot,double(width),double(height),double(tile),double(group_size)})) {
            if (c.posted.size() == 4) c.posted.erase(c.posted.begin());
            c.posted.push_back(key);
        }
        return 0;
    }
    for (const auto& exposure : schedule->second) expose(exposure);
    return schedule->second.size();
}

std::uint64_t ViewRack::revision() const {
    receive();
    return circuit_->request;
}
std::uint64_t ViewRack::render_revision() const {
    receive();
    return circuit_->rendered_revision;
}
std::uint64_t ViewRack::override_revision() const {
    receive();
    return circuit_->walk_revision;
}
} // namespace studio
