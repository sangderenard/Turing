#include "studio_map_machine.h"
#include "table_abi.h"
#include "studio_blueprint_machine.h"
#include "studio_view_rack.h"
#include "studio_direct_wire.h"
#include "machines/board_timing_card.h"
#include "machines/tone_sample_clock.h"
#include "machines/estate_backbone.h"
#include "machines/house_power_core.h"
#include "machines/plant_coupling.h"
#include "machines/energy_link.h"
#include "machines/game_io_rows.h"
#include "machines/card_asker.h"
#include "machines/board_controls.h"
#include "machines/generator_link.h"
#include "machines/field_mail.h"

#include "canvas_row_tool.h"
#include "contract_negotiator_registry.h"
#include "flow_row.h"
#include "kernel_library_session.h"
#include "machine_table.h"
#include "plugin_manager.h"
#include "python_row_tool.h"
#include "tool_registry.h"
#include "turing_compile_host_tool.h"
#include "turing_product_adopter.h"

#include <algorithm>
#include <bit>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <deque>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <limits>
#include <numbers>
#include <locale>
#include <cstdlib>
#include <set>
#include <span>
#include <stdexcept>
#include <thread>
#include <tuple>
#include <type_traits>
#include <utility>

namespace studio {
namespace {
std::filesystem::path packaged_file(const std::filesystem::path& folder, const std::string& name) {
    const auto path = std::filesystem::u8path(name);
    if (path.empty() || path.has_root_path() ||
        std::any_of(path.begin(), path.end(), [](const auto& part) { return part == ".."; }))
        throw std::runtime_error("Invalid map machine package path");
    return folder / path;
}

std::string read_file(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("Cannot read map machine file " + path.string());
    return {std::istreambuf_iterator<char>(input), {}};
}

bool load_packaged_tool(const std::filesystem::path& library, const std::string& name, char* id, int capacity) {
#ifdef _WIN32
    const auto filename = name + ".dll";
#elif defined(__APPLE__)
    const auto filename = "lib" + name + ".dylib";
#else
    const auto filename = "lib" + name + ".so";
#endif
    const auto binary = library / "bin" / filename;
    return std::filesystem::is_regular_file(binary) && gp_plugin_load_from_path(binary.string().c_str(),id,capacity);
}

void write_notebook_file(const std::filesystem::path& path, std::string_view contents) {
    auto temporary = path;
    temporary += ".tmp";
    std::ofstream output(temporary,std::ios::binary|std::ios::trunc);
    output.write(contents.data(),static_cast<std::streamsize>(contents.size()));
    output.close();
    if (!output) throw std::runtime_error("Cannot save " + path.filename().string());
    std::filesystem::rename(temporary,path);
}

std::filesystem::path panel_draft_file(std::string_view machine) {
    if (machine.empty() || machine.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_") !=
                           std::string_view::npos)
        throw std::runtime_error("Invalid draft machine identity");
    const char* disk = std::getenv("NODUS_PROGRAMMER_DISK");
    if (!disk || !*disk) throw std::runtime_error("The Fabricator drive is unavailable");
    return std::filesystem::u8path(disk)/"workbench"/"panel-drafts"/(std::string(machine)+".json");
}

constexpr std::uint64_t notebook_engine = 8;

bool compiler_adopted(std::uint64_t payload) {
    using nodus::contracts::CompileStatus;
    const auto status = static_cast<CompileStatus>(payload);
    return status == CompileStatus::Adopted || status == CompileStatus::ExistingProduct;
}

int add_table(NodusHeadlessGraph* graph, const std::string& name) {
    GP_CanvasModuleDesc desc{};
    const auto index = nodus_headless_get_module_count(graph);
    desc.x = 28+450*(index%2);
    desc.y = 112+350*(index/2);
    desc.w = 420;
    desc.h = 320;
    std::snprintf(desc.label, sizeof(desc.label), "%s", name.c_str());
    return nodus_headless_add_module(graph, &desc);
}

NodusHeadlessGraph* add_canvas(NodusHeadlessGraph* parent, const std::string& name, const std::string& contents,
                              BlueprintMachine::Endpoint* endpoint = nullptr) {
    const int holder = add_table(parent, name);
    const int row = holder < 0 ? -1 : nodus_headless_bind_plugin_tool(parent, holder, nodus::canvas_row::kCanvasRowToolId);
    MemoryOutputArchive archive;
    const uint32_t header[] = {0x3152434E, 1};
    const uint64_t bytes = contents.size();
    if (row < 0 || !archive.write(header, sizeof(header)) || !archive.write(&bytes, sizeof(bytes)) ||
        !archive.write(contents.data(), contents.size()) ||
        !nodus_headless_set_row_state(parent, holder, row, archive.bytes.data(), archive.bytes.size()))
        throw std::runtime_error("Cannot instantiate canvas " + name);
    auto* child = nodus_headless_row_canvas(parent, holder, row);
    if (!child) throw std::runtime_error("Missing canvas " + name);
    if (endpoint) *endpoint = {child, holder, row};
    return child;
}

constexpr char empty_canvas[] = "CANVAS V4\n1280 720 48\nOFFSET 0 0\n";

void visit_execution_tables(NodusHeadlessGraph* graph,
                            const std::function<void(NodusHeadlessGraph*,int,std::string_view,std::string_view,int)>& visit,
                            std::string_view parent = {}) {
    const auto count = nodus_headless_get_module_count(graph);
    for (int module = 0; module < count; ++module) {
        const auto rows = nodus_headless_get_module_row_count(graph,module);
        if (rows <= 0) continue;
        GP_CanvasModuleDesc desc{};
        int mode{-1};
        if (!nodus_headless_get_module_desc(graph,module,&desc) ||
            !nodus_headless_get_module_exec_mode(graph,module,&mode)) continue;
        const auto name = std::string(parent) + desc.label;
        visit(graph,module,name,desc.label,mode);
        for (int row = 0; row < rows; ++row)
            if (auto* nested = nodus_headless_row_canvas(graph,module,row))
                visit_execution_tables(nested,visit,name + " > ");
    }
}

void report_execution_modes(NodusHeadlessGraph* graph, std::ostream& receipt,std::string_view parent = {}) {
    constexpr std::array modes{"Sequential", "Pooled", "Slip", "Free"};
    visit_execution_tables(graph,[&](auto*,int,std::string_view name,std::string_view,int mode) {
        const auto* policy = mode >= 0 && mode < static_cast<int>(modes.size()) ? modes[mode] : "Unrecognized";
        receipt << "Nodus execution " << name << ": " << (mode == -1 ? "Inherit canvas" : policy)
                << " (" << mode << ")\n";
    },parent);
}

std::string rack_table_name(std::string_view rack,std::string_view path,std::string_view label,
                            std::string_view map_canvas,std::string_view map_board) {
    const std::string prefix = std::string(rack)+"/";
    if (label == rack) return "Rack canvas";
    if (label.starts_with(prefix)) return std::string(label.substr(prefix.size()));
    const std::string nested = std::string(rack)+" > ";
    auto where = path.find(nested);
    if (where != path.npos && (where == 0 || path.substr(0,where).ends_with(" > ")))
        return std::string(path.substr(where+nested.size()));
    const auto qualified = path.find(prefix);
    if (qualified != path.npos && (qualified == 0 || path.substr(0,qualified).ends_with(" > ")))
        return std::string(path.substr(qualified+prefix.size()));
    if (map_board.starts_with(prefix)) {
        const auto owner = map_board.substr(prefix.size(),map_board.rfind('/')-prefix.size());
        const auto section = " > "+std::string(map_canvas);
        const auto at = path.find(section);
        if (at != path.npos) {
            const auto tail = path.substr(at+section.size());
            if (tail.empty()) return std::string(owner)+" > Canvas";
            if (tail.starts_with(" > ")) return std::string(owner)+std::string(tail);
        }
    }
    return {};
}

bool request_execution_mode(NodusHeadlessGraph* graph,int table,int mode) {
    constexpr std::array actions{GP_CANVAS_ACTION_MODULE_EXEC_SEQUENTIAL, GP_CANVAS_ACTION_MODULE_EXEC_POOLED,
                                 GP_CANVAS_ACTION_MODULE_EXEC_SLIP, GP_CANVAS_ACTION_MODULE_EXEC_FREE};
    int current{};
    if (mode < -1 || mode >= static_cast<int>(actions.size()) ||
        !nodus_headless_get_module_exec_mode(graph,table,&current))
        return false;
    if (mode == current) return true;
    if (mode == -1 && (current < 0 || current >= static_cast<int>(actions.size()))) return false;
    const auto action = actions.at(mode == -1 ? current : mode);
    return nodus_headless_module_action(graph,table,action) == table &&
        nodus_headless_get_module_exec_mode(graph,table,&current) && current == mode;
}

constexpr uint64_t spring_program = 1, spring_batch = 64, spring_card = 7;
constexpr uint64_t ray_bvh_program = 0xc4c823b095706d0cull;
constexpr uint64_t phong_program = 0x50484f4e475f474cull;
constexpr std::array<std::size_t, 9> ray_bvh_words{86, 93, 24, 10, 1, 16, 32 * 12, 2, 8};

std::vector<uint32_t> read_spirv(const std::filesystem::path& file) {
    const auto bytes = read_file(file);
    if (bytes.empty() || bytes.size() % sizeof(uint32_t)) throw std::runtime_error("Malformed compute SPIR-V");
    std::vector<uint32_t> words(bytes.size() / sizeof(uint32_t));
    std::memcpy(words.data(), bytes.data(), bytes.size());
    return words;
}

template<class Values>
uint64_t tensor(int dtype, const Values& values) {
    const uint64_t shape[] = {values.size()};
    const auto bytes = values.size() * sizeof(typename Values::value_type);
    const auto handle = nodus_tensor_create(dtype, 1, shape);
    if (!handle || nodus_tensor_write(handle, 0, values.data(), bytes) != bytes) {
        if (handle) nodus_tensor_destroy(handle);
        throw std::runtime_error("Cannot create the compute tensor");
    }
    return handle;
}

void library_request(ITool& library, const std::array<uint64_t, 12>& request, uint64_t payload) {
    RawStackFrame stack{};
    if (!raw_stack_init_frame(stack, 4096)) throw std::runtime_error("Cannot open tensor library request stack");
    const auto control = tensor(NODUS_DTYPE_U64, request);
    raw_stack_push_abstract_tensor(stack, {control});
    raw_stack_push_abstract_tensor(stack, {payload});
    ToolStackContext context{};
    context.stack.raw = &stack;
    library.execute_stack(context);
    nodus::tensors::AbstractTensorHandle receipt{};
    uint64_t status = UINT64_MAX;
    if (context.succeeded && raw_stack_pop_abstract_tensor(stack, receipt)) {
        nodus_tensor_read(receipt.id, 0, &status, sizeof(status));
        nodus_tensor_destroy(receipt.id);
    }
    nodus_tensor_destroy(control);
    raw_stack_free_mask(stack);
    if (stack.backend) gp_mem_backend_release(stack.backend);
    if (status) throw std::runtime_error("Tensor library operation " + std::to_string(request[0]) +
        " on card " + std::to_string(request[1]) + " returned " + std::to_string(status));
}

constexpr char walk_schema[] =
    "nodus.table-class.v1\nclass WalkCollide\n"
    "field operation int64 1\nfield parameters float64 4\nfield result int64 1\nfield ai_sequence int64 1\n";
constexpr char ai_motion_port[]="ai_motion";
constexpr char ai_motion_tool[]="nodus.studio.ai.control";
constexpr char ai_receiver_tool[]="nodus.studio.game.ai_receiver";
constexpr auto ai_motion_bytes=sizeof(WalkCommand);
static_assert(ai_motion_bytes==5*sizeof(int64_t));
struct AiMotion {
    WalkCommand command;
    int64_t resident;
};
using PlayerControl = MapMachine::PlayerControl;
using signals::MouseHand;
using signals::merge_control;
using signals::player_sprint, signals::player_jump, signals::player_crouch, signals::player_bend;
using machines::sdl_input_tool, machines::sdl_transmitter_tool, machines::joystick_reader_tool, machines::game_controller_tool, machines::joystick_schema;
// The house's one boundary port for devices: the system-call bridge puts the SDL dump here.
constexpr char sdl_dump_port[]="sdl_dump";

static_assert(sizeof(AiMotion)==6*sizeof(int64_t));

class InventoryTool final : public ITool {
public:
    struct Mount {
        std::vector<std::size_t> boards;
        std::optional<std::size_t> plate;
        InventoryPart::MountVariant variant;
        std::shared_ptr<std::string> revision;
    };
    InventoryTool(std::size_t width, std::size_t actors,
                  std::map<std::size_t,std::vector<std::size_t>> release,
                  std::map<std::size_t,std::size_t> bench_parent,
                  std::map<std::size_t,std::size_t> cover_of_fastener,
                  std::map<std::size_t,std::vector<std::size_t>> rack_mounts,
                  std::shared_ptr<const std::vector<std::string>> fabrication_keys,std::map<std::size_t,std::size_t> panel_cover,
                  std::vector<bool> output_items,std::vector<bool> workpieces,std::vector<bool> fixed_bins,
                  std::vector<bool> portable,
                  std::map<std::size_t,Mount> mounts,std::map<std::size_t,std::vector<std::size_t>> harness_plates,
                  std::map<std::size_t,InventoryPart::KnobMount> knobs,
                  std::map<std::size_t,std::optional<std::size_t>> covers,
                  std::map<std::size_t,std::string> override_sockets,std::map<std::size_t,std::string> override_cards)
        : width_(width), actors_(actors), release_(std::move(release)),
          bench_parent_(std::move(bench_parent)), cover_of_fastener_(std::move(cover_of_fastener)),
          rack_mounts_(std::move(rack_mounts)), fabrication_keys_(std::move(fabrication_keys)),
          panel_cover_(std::move(panel_cover)), output_items_(std::move(output_items)), workpieces_(std::move(workpieces)),
          fixed_bins_(std::move(fixed_bins)), portable_(std::move(portable)), mounts_(std::move(mounts)), harness_plates_(std::move(harness_plates)),
          knobs_(std::move(knobs)), covers_(std::move(covers)), override_sockets_(std::move(override_sockets)),
          override_cards_(std::move(override_cards)) {}
    const char* id_cstr() const noexcept override { return "nodus.studio.inventory"; }
    const char* name_cstr() const noexcept override { return "Living Map inventory"; }
    void initialize(const ToolInitContext&) override {}
    void shutdown() override {}
    void tick(double, HostAPI&) override {}
    void render(RenderContext&) override {}
    // Orders arrive on an edge and every queued order is consumed each run; each
    // gets a receipt on the outlet edge. The table's `result` holds the last one.
    struct Order { int64_t ticket{}, actor{}, action{}, target{}; };
    struct Receipt { int64_t ticket{}, result{}; };
    int32_t row_port_count() const override { return 2; }
    ToolRowPort row_port(int32_t pin) const override {
        return pin ? ToolRowPort{ToolPortKind::Return,1.f,.5f,"inventory_receipt",sizeof(Receipt)}
                   : ToolRowPort{ToolPortKind::Argument,0.f,.5f,"inventory_order",sizeof(Order)};
    }
    void execute_stack(ToolStackContext& context) override {
        if (!context.object || !context.row_ports) return;
        const auto& ports = *context.row_ports;
        Order order{};
        std::size_t size{};
        while (ports.can_publish(ports.host,1,1) && ports.consume(ports.host,0,&order,sizeof(order),&size)) {
            if (size != sizeof(order)) throw std::runtime_error("Invalid inventory order");
            context.succeeded = true;
            const Receipt receipt{order.ticket,apply(*context.object,order.actor,order.action,order.target)};
            if (!ports.publish(ports.host,1,&receipt,sizeof(receipt)))
                throw std::runtime_error("Cannot publish the inventory receipt");
        }
    }
private:
    int64_t apply(const ToolTableObject& object, int64_t actor, int64_t action, int64_t target) {
        auto field = [&](const char* name, std::size_t size) -> std::span<int64_t> {
            uint64_t count{};
            const char* storage{};
            auto* value = static_cast<int64_t*>(object.field(object.host,name,&count,&storage));
            if (!value || count != size || !storage || std::string_view(storage) != "int64")
                throw std::runtime_error(std::string("Invalid inventory field ") + name);
            return {value,size};
        };
        auto result = field("result",1);
        result[0] = 0;
        resolve(field,result,actor,action,target);
        return result[0];
    }
    template <class Field>
    void resolve(Field& field, std::span<int64_t> result, int64_t actor, int64_t action, int64_t target) {
        if (actor < 0 || static_cast<std::size_t>(actor) >= actors_ || target < 0) return;
        auto& selected = field("selected",actors_)[actor];
        auto slots = field("slots",width_*actors_).subspan(actor*width_,width_);
        if (action == 2) {
            if (static_cast<std::size_t>(target) >= width_) return;
            selected = target + 1;
            result[0] = 1;
            return;
        }
        const auto items = fabrication_keys_->size();
        const auto is_workpiece = [&](std::size_t index) { return index < workpieces_.size() && workpieces_[index]; };
        auto owners = field("held_by",items);
        auto installed = field("installed",items);
        const auto equipped = selected ? slots[selected-1] : 0;
        auto& workbench = field("workbench",1)[0];
        if (action==8 || action==9) {
            if (static_cast<std::size_t>(target)>=items || installed[target] || workbench==target+1) return;
            if (action==8 && owners[target]==actor+1) {
                owners[target]=-1;
                for (auto& slot:slots) if (slot==target+1) slot=0;
                if (equipped==target+1) selected=0;
                result[0]=1;
            } else if (action==9 && owners[target]==-1) {
                owners[target]=actor+1;
                if (const auto free=std::ranges::find(slots,0); free!=slots.end()) *free=target+1;
                result[0]=1;
            }
            return;
        }
        if (action == 7) {
            if (static_cast<std::size_t>(target)>=portable_.size() || !portable_[target] ||
                owners[target]!=actor+1 || installed[target] || workbench==target+1) return;
            owners[target]=0;
            for (auto& slot:slots) if (slot==target+1) slot=0;
            if (equipped==target+1) selected=0;
            result[0]=1;
            return;
        }
        if (action == 3) {
            if (!equipped || owners[equipped-1] != actor+1 ||
                !(is_workpiece(equipped-1) || (release_.contains(equipped-1) && !bench_parent_.contains(equipped-1)))) return;
            if (workbench) {
                result[0] = -3;
                return;
            }
            workbench = equipped;
            owners[equipped-1] = 0;
            slots[selected-1] = 0;
            selected = 0;
            result[0] = 1;
            return;
        }
        if ((action != 1 && action != 4 && action != 5 && action != 6) ||
            static_cast<std::size_t>(target) >= items) return;
        const auto kind = field("tool",items);
        const bool live = static_cast<std::size_t>(target) >= output_items_.size();
        const bool output = live || output_items_[target];
        const auto hotbar_slot = [&](bool make_room) {
            auto slot = std::find(slots.begin(),slots.end(),0);
            if (slot != slots.end() || !make_room) return slot;
            const auto spare = std::find_if(slots.rbegin(),slots.rend(),[&](int64_t item) {
                return item != equipped && !kind[item-1];
            });
            return spare == slots.rend() ? slots.end()-1 : spare.base()-1;
        };
        if (action == 5) {
            if (owners[target] != actor+1) return;
            auto slot = std::find(slots.begin(),slots.end(),target+1);
            if (slot == slots.end()) slot = hotbar_slot(true);
            *slot = target+1;
            selected = slot-slots.begin()+1;
            result[0] = 1;
            return;
        }
        if (action == 6) {
            if (!live || owners[target] != actor+1 || equipped != target+1) return;
            owners[target] = 0;
            slots[selected-1] = 0;
            selected = 0;
            result[0] = 1;
            return;
        }
        if (action == 4) {
            if (!output || !field("output_released",items)[target] ||
                owners[target] || workbench == target+1 ||
                std::find(installed.begin(),installed.end(),target+1) != installed.end()) return;
            owners[target] = actor+1;
            *hotbar_slot(true) = target+1;
            result[0] = 1;
            return;
        }
        if (!live && fixed_bins_[target]) return;
        if (output) {
            if (is_workpiece(target) && workbench == target+1) {
                workbench = 0;
                owners[target] = actor+1;
                *hotbar_slot(true) = target+1;
                result[0] = 1;
            }
            return;
        }
        const auto parent = bench_parent_.find(target);
        const bool needs_driver = field("requires_tool",items)[target];
        if (parent != bench_parent_.end() && workbench != parent->second+1) return;
        const auto service_mount = [&](const auto& fits) {
            auto& mounted = installed[target];
            if (mounted) {
                owners[mounted-1] = actor+1;
                *hotbar_slot(true) = std::exchange(mounted,0);
                result[0] = 1;
            } else if (equipped && owners[equipped-1] == actor+1 && fits(equipped-1)) {
                mounted = equipped;
                owners[equipped-1] = 0;
                slots[selected-1] = 0;
                selected = 0;
                result[0] = 2;
            } else result[0] = -8;
        };
        if (const auto socket = override_sockets_.find(target); socket != override_sockets_.end()) {
            service_mount([&](std::size_t item) {
                const auto card = override_cards_.find(item);
                return card != override_cards_.end() && card->second == socket->second;
            });
            return;
        }
        if (const auto cover = covers_.find(target); cover != covers_.end()) {
            const auto& screws = release_.at(target);
            if (installed[target] && std::any_of(screws.begin(),screws.end(),[&](auto screw) { return !owners[screw]; })) {
                result[0] = -2;
                return;
            }
            service_mount([&](std::size_t item) { return item == cover->first || item == cover->second; });
            return;
        }
        if (const auto knob = knobs_.find(target); knob != knobs_.end()) {
            const auto& mount = knob->second;
            if (!installed[mount.board] || (mount.plate >= 0 && !installed[mount.plate]) ||
                (mount.requires_revised_plate && installed[mount.plate] != mounts_.at(mount.plate).variant.plate+1)) {
                result[0] = -12;
                return;
            }
            service_mount([&](std::size_t item) {
                return item == static_cast<std::size_t>(target) || fabrication_keys_->at(item) == mount.revision;
            });
            return;
        }
        if (const auto cover = panel_cover_.find(target); cover != panel_cover_.end()) {
            if (cover->second!=static_cast<std::size_t>(target) && installed[cover->second]) {
                result[0] = -7;
                return;
            }
            if (installed[target] && std::any_of(knobs_.begin(),knobs_.end(),[&](const auto& knob) {
                    const auto& [seat,mount] = knob;
                    return mount.board == static_cast<std::size_t>(target) && installed[seat] && installed[seat] != seat+1;
                })) {
                result[0] = -13;
                return;
            }
            const auto option = mounts_.find(target);
            if (option != mounts_.end()) {
                const auto& mount = option->second;
                if (std::any_of(mount.boards.begin(),mount.boards.end(),[&](auto board) { return installed[board]; })) {
                    result[0] = -10;
                    return;
                }
                if (mount.plate && !installed[*mount.plate]) {
                    result[0] = -9;
                    return;
                }
            }
            service_mount([&](std::size_t item) {
                if (option == mounts_.end()) return fabrication_keys_->at(item) == fabrication_keys_->at(target);
                const auto& mount = option->second;
                if (!mount.plate)
                    return item == static_cast<std::size_t>(target) || (item == mount.variant.plate &&
                        fabrication_keys_->at(item) == *mount.revision);
                const auto& revision = installed[*mount.plate] == mount.variant.plate+1
                    ? *mount.revision : fabrication_keys_->at(target);
                return fabrication_keys_->at(item) == revision;
            });
            return;
        }
        if (owners[target]) {
            if (owners[target] != actor+1) return;
            if (const auto harness = harness_plates_.find(target); harness != harness_plates_.end() &&
                std::any_of(harness->second.begin(),harness->second.end(),[&](auto plate) { return !installed[plate]; })) {
                result[0] = -11;
                return;
            }
            const bool is_chassis = parent == bench_parent_.end() && release_.contains(target);
            const auto mount = rack_mounts_.find(target);
            if (parent == bench_parent_.end() && !is_chassis && mount == rack_mounts_.end()) return;
            if (mount != rack_mounts_.end() &&
                std::any_of(mount->second.begin(),mount->second.end(),[&](std::size_t chassis) {
                    return owners[chassis] || workbench == chassis+1;
                })) {
                result[0] = -6;
                return;
            }
            if (needs_driver && (!equipped || kind[equipped-1]!=1)) {
                result[0] = -1;
                return;
            }
            if (const auto cover = cover_of_fastener_.find(target);
                cover != cover_of_fastener_.end() && !installed[cover->second]) {
                result[0] = -4;
                return;
            }
            if (!needs_driver && mount == rack_mounts_.end() && equipped != target+1) return;
            owners[target] = 0;
            if (const auto slot = std::find(slots.begin(),slots.end(),target+1); slot != slots.end())
                *slot = 0;
            if (equipped == target+1) selected = 0;
            result[0] = 2;
            return;
        }
        if (workbench == target+1 && std::any_of(bench_parent_.begin(),bench_parent_.end(),[&](const auto& part) {
                if (part.second != target || panel_cover_.contains(part.first) || knobs_.contains(part.first)) return false;
                return covers_.contains(part.first) ? !installed[part.first] : owners[part.first] != 0;
            })) {
            result[0] = -5;
            return;
        }
        auto slot = hotbar_slot(false);
        if (const auto unit = release_.find(target); unit != release_.end()) {
            if (workbench != target+1 && std::any_of(unit->second.begin(),unit->second.end(),
                                                    [&](std::size_t part) { return !owners[part]; })) {
                result[0] = -2;
                return;
            }
            // Keep the machine selectable even when its loose hardware filled the hotbar.
            // The displaced item stays in the same player's inventory.
            if (slot == slots.end()) slot = hotbar_slot(true);
        }
        if (needs_driver && (!equipped || kind[equipped-1]!=1)) {
            result[0] = -1;
            return;
        }
        owners[target] = actor + 1;
        if (workbench == target+1) workbench = 0;
        // The hotbar is a view of inventory. Items remain carried after its ten slots fill.
        if (slot != slots.end()) *slot = target + 1;
        result[0] = 1;
    }
    std::size_t width_, actors_;
    const std::map<std::size_t,std::vector<std::size_t>> release_;
    const std::map<std::size_t,std::size_t> bench_parent_, cover_of_fastener_;
    const std::map<std::size_t,std::vector<std::size_t>> rack_mounts_;
    const std::shared_ptr<const std::vector<std::string>> fabrication_keys_;
    const std::map<std::size_t,std::size_t> panel_cover_;
    const std::vector<bool> output_items_;
    const std::vector<bool> workpieces_;
    const std::vector<bool> fixed_bins_;
    const std::vector<bool> portable_;
    const std::map<std::size_t,Mount> mounts_;
    const std::map<std::size_t,std::vector<std::size_t>> harness_plates_;
    const std::map<std::size_t,InventoryPart::KnobMount> knobs_;
    const std::map<std::size_t,std::optional<std::size_t>> covers_;
    const std::map<std::size_t,std::string> override_sockets_, override_cards_;
};

class WalkCollideTool final : public ITool {
public:
    using Order = std::array<double,6>;
    using Receipt = std::array<double,8>;
    using Resident = std::function<Receipt(const Order&)>;
    using Player = std::function<void(const PlayerControl&,double)>;
    struct WalkOrder { int64_t ticket{}; WalkCommand command{}; };
    // A curtain card fitted in or pulled from its slot: the hand's order to the walker, which drives the card.
    struct CurtainSeat { int32_t curtain{}, seated{}; };
    // The curtains Walk / Collide drives through their spring fabric cards: one cable out with each command and one
    // back with each answer. Its own record of where each card is in its setup.
    struct CurtainDrive {
        std::size_t curtain{};
        std::uint64_t pending{};
        int phase{};
        double rail_frame{-1.};
        bool seated{}, discard{};
    };
    struct WalkReceipt { int64_t ticket{}, result{}; };
    WalkCollideTool(std::weak_ptr<WalkWorld> world, Resident resident, Resident controller, Player player={},
                    std::vector<std::size_t> curtains={})
        : world_(std::move(world)), resident_(std::move(resident)), controller_(std::move(controller)),
          player_(std::move(player)) {
        for (const auto curtain : curtains) drives_.push_back({curtain});
    }
    ~WalkCollideTool() override { for (auto& drive : drives_) if (drive.pending) nodus_tensor_destroy(drive.pending); }
    const char* id_cstr() const noexcept override { return "nodus.studio.walk_collide"; }
    const char* name_cstr() const noexcept override { return "Walk / Collide"; }
    void initialize(const ToolInitContext&) override {}
    void shutdown() override {}
    void tick(double, HostAPI&) override {}
    void render(RenderContext&) override {}
    static constexpr int32_t first_drive=14;
    int32_t row_port_count() const override { return first_drive+2*int32_t(drives_.size()); }
    ToolRowPort row_port(int32_t pin) const override {
        if (pin>=first_drive) {
            const bool answer=(pin-first_drive)%2==1;
            return {answer?ToolPortKind::Argument:ToolPortKind::Return,answer?0.f:1.f,.95f,
                    answer?"curtain answer":"curtain command",sizeof(uint64_t)};
        }
        if (pin==13) return {ToolPortKind::Return,1.f,.02f,"door openings",sizeof(uint64_t)};
        if (pin==12) return {ToolPortKind::Return,1.f,.03f,"walker place",sizeof(studio::machines::WalkerPlace)};
        if (pin==11) return {ToolPortKind::Argument,0.f,.03f,"door to open",sizeof(int32_t)};
        if (pin==10) return {ToolPortKind::Argument,0.f,.02f,"curtain seat",sizeof(CurtainSeat)};
        if (pin==9) return {ToolPortKind::Argument,0.f,.05f,"vane heading",sizeof(double)};
        if (pin==8) return {ToolPortKind::Argument,0.f,.1f,"geometry override",sizeof(uint64_t)};
        if (pin==7) return {ToolPortKind::Return,1.f,.1f,"walker",sizeof(uint64_t)};
        if (pin==6) return {ToolPortKind::Argument,0.f,.5f,"player control",sizeof(PlayerControl)};
        if (pin==3) return {ToolPortKind::Argument,0.f,.7f,"AI motion",sizeof(AiMotion)};
        if (pin==4) return {ToolPortKind::Argument,0.f,.9f,"walk_order",sizeof(WalkOrder)};
        if (pin==5) return {ToolPortKind::Return,1.f,.9f,"walk_receipt",sizeof(WalkReceipt)};
        constexpr const char* names[]{"resident_order","resident_receipt","avatar_pose"};
        return {pin ? ToolPortKind::Return : ToolPortKind::Argument, pin ? 1.f : 0.f,
                pin == 2 ? .7f : .3f, names[pin], pin ? sizeof(Receipt) : sizeof(Order)};
    }
    void execute_stack(ToolStackContext& context) override {
        const auto world = world_.lock();
        if (!world || !context.object) return;
        if (resident_ && context.row_ports) {
            const auto& ports = *context.row_ports;
            Order order{};
            std::size_t size{};
            if (ports.can_publish(ports.host,1,1) && ports.can_publish(ports.host,2,1) &&
                ports.consume(ports.host,0,&order,sizeof(order),&size)) {
                if (size != sizeof(order)) throw std::runtime_error("Invalid Resident walk order");
                const auto receipt = resident_(order);
                if (!ports.publish(ports.host,1,&receipt,sizeof(receipt)) ||
                    !ports.publish(ports.host,2,&receipt,sizeof(receipt)))
                    throw std::runtime_error("Cannot publish the Resident walk receipt");
            }
        }
        const auto& object = *context.object;
        uint64_t count{};
        const char* storage{};
        // Every walk order on the edge is applied in order, each answered on the receipt edge.
        if (const auto* ports = context.row_ports) {
            WalkOrder order{};
            std::size_t used{};
            while (ports->can_publish(ports->host,5,1) && ports->consume(ports->host,4,&order,sizeof(order),&used)) {
                if (used != sizeof(order)) throw std::runtime_error("Invalid walk order");
                const WalkReceipt receipt{order.ticket,world->apply(order.command)};
                if (!ports->publish(ports->host,5,&receipt,sizeof(receipt)))
                    throw std::runtime_error("Cannot publish the walk receipt");
            }
        }
        // The Game I/O's control frames for this tick: the latest movement, every look added.
        if (const auto* ports=context.row_ports; ports && player_) {
            PlayerControl control{};
            std::size_t used{};
            for (PlayerControl frame{}; ports->consume(ports->host,6,&frame,sizeof(frame),&used);) {
                if (used!=sizeof(frame)) throw std::runtime_error("Invalid player control frame");
                control=merge_control(control,frame);
            }
            if (control[7]!=0.) player_(control,context.dt);
        }
        // The doors and curtains move in the walker's own tick, by the time it is given.
        if (context.dt>0.) world->move_doors(context.dt);
        if (const auto* ports=context.row_ports) {
            drive_curtains(*world,*ports,context.dt);
            // A door another machine opens (the pond ground's failed aquarium hatch).
            std::size_t used{};
            for (int32_t door{};ports->consume(ports->host,11,&door,sizeof(door),&used);)
                if (used==sizeof(door) && door>=0) world->apply({WalkOperation::open_door,{double(door)}});
            // The walker's place and the doors' openings, when they change, to the machines that need them.
            const studio::machines::WalkerPlace place{world->position[0],world->position[1],world->position[2],
                                                      world->height()};
            if (std::memcmp(&place,&place_,sizeof(place)) && ports->can_publish(ports->host,12,1) &&
                ports->publish(ports->host,12,&place,sizeof(place))) place_=place;
            std::vector<double> openings;
            for (const auto& door:world->doors)
                openings.push_back(door.open==door.initial?0.:std::clamp((door.value-door.initial)/(door.open-door.initial),0.,1.));
            if (openings!=openings_ && ports->can_publish(ports->host,13,1)) {
                auto signal=tensor(NODUS_DTYPE_F64,openings);
                if (ports->publish(ports->host,13,&signal,sizeof(signal))) openings_=std::move(openings);
                else nodus_tensor_destroy(signal);
            }
        }
        // The weather vane turns to the heading the heavens send.
        if (const auto* ports=context.row_ports) {
            std::size_t used{};
            for (double heading{};ports->consume(ports->host,9,&heading,sizeof(heading),&used);)
                if (used==sizeof(heading) && std::isfinite(heading)) world->turn_vane(heading);
        }
        {
            AiMotion motion{};
            const auto* ports=context.row_ports;
            std::size_t used{};
            if (ports && (!controller_ || ports->can_publish(ports->host,2,1)) &&
                ports->consume(ports->host,3,&motion,sizeof(motion),&used) && used==sizeof(motion)) {
                if (motion.resident && controller_) {
                    Order order{0.,static_cast<double>(motion.command.operation)};
                    std::copy(motion.command.parameters.begin(),motion.command.parameters.end(),order.begin()+2);
                    const auto receipt=controller_(order);
                    if (!ports->publish(ports->host,2,&receipt,sizeof(receipt)))
                        throw std::runtime_error("Cannot update the Resident Avatar Projector");
                } else if (!motion.resident) world->apply(motion.command);
                if (auto* sequence=static_cast<int64_t*>(object.field(object.host,"ai_sequence",&count,&storage)))
                    ++*sequence;
            }
            context.succeeded=true;
        }
        // The Geometry Filter's override, through the pose output board: one value per instance, revision last;
        // a revision alone clears it.
        if (const auto* ports=context.row_ports) {
            uint64_t signal{};
            std::size_t used{};
            while (ports->consume(ports->host,8,&signal,sizeof(signal),&used)) {
                NodusTensorDesc desc{};
                std::vector<double> override;
                if (used==sizeof(signal) && nodus_tensor_describe(signal,&desc)==NODUS_OK &&
                    desc.dtype==NODUS_DTYPE_F64 && desc.rank==1 && desc.shape[0]) {
                    override.resize(desc.shape[0]);
                    const auto bytes=int64_t(override.size()*sizeof(double));
                    if (nodus_tensor_read(signal,0,override.data(),bytes)!=bytes) override.clear();
                }
                if (used==sizeof(signal)) nodus_tensor_destroy(signal);
                if (override.empty()) throw std::runtime_error("Walk / Collide received an invalid geometry override");
                world->geometry_override_revision=static_cast<uint64_t>(override.back());
                override.pop_back();
                world->geometry_override.assign(override.begin(),override.end());
            }
        }
        // The walker wire: eye, heading, then every part pose, to the Player Camera.
        if (const auto* ports=context.row_ports; ports && ports->can_publish(ports->host,7,1)) {
            const auto eye=world->eye(), heading=world->heading();
            std::vector<double> walker{eye[0],eye[1],eye[2],heading[0],heading[1],heading[2]};
            walker.reserve(6+16*world->poses.size());
            for (const auto& pose : world->poses) walker.insert(walker.end(),pose.begin(),pose.end());
            auto signal=tensor(NODUS_DTYPE_F64,walker);
            if (!ports->publish(ports->host,7,&signal,sizeof(signal))) nodus_tensor_destroy(signal);
        }
    }
private:
    // Each curtain's spring fabric card: its configuration once fitted, its substeps, then a tick per walker tick
    // carrying the rails where the curtain's track has moved them. One command in flight per card; its answer is the
    // card's fabric positions, which become the curtain's cloth.
    void drive_curtains(WalkWorld& world,const ToolRowPortAccess& ports,double dt) {
        using namespace nodus::gpu;
        std::size_t used{};
        for (CurtainSeat seat{}; ports.consume(ports.host,10,&seat,sizeof(seat),&used);) {
            if (used!=sizeof(seat)) continue;
            for (auto& drive : drives_) if (int32_t(drive.curtain)==seat.curtain && drive.seated!=(seat.seated!=0)) {
                drive.seated=seat.seated!=0;
                drive.phase=0;
                drive.rail_frame=-1.;
                drive.discard=drive.pending!=0;   // a command still with the card: its answer is dropped
                world.curtains[drive.curtain].positions.clear();
            }
        }
        for (std::size_t k=0;k<drives_.size();++k) {
            auto& drive=drives_[k];
            auto& motion=world.curtains[drive.curtain];
            const int out=first_drive+2*int(k), in=out+1;
            for (uint64_t reply{}; drive.pending && ports.consume(ports.host,in,&reply,sizeof(reply),&used);) {
                nodus_tensor_destroy(std::exchange(drive.pending,0));
                std::vector<double> positions(kFabricBatch);
                const auto bytes=int64_t(positions.size()*sizeof(double));
                const bool valid=used==sizeof(reply) && reply && nodus_tensor_read(reply,0,positions.data(),bytes)==bytes &&
                    std::ranges::all_of(positions,[](double v) { return std::isfinite(v); });
                if (reply) nodus_tensor_destroy(reply);
                if (std::exchange(drive.discard,false) || !drive.seated) continue;
                if (!valid) throw std::runtime_error("The curtain card published an invalid fabric position tensor");
                if (drive.phase<2) ++drive.phase;
                else {
                    motion.positions=std::move(positions);
                    ++motion.live_revision;
                }
            }
            if (!drive.seated || drive.pending || dt<=0. || !ports.can_publish(ports.host,out,1)) continue;
            const auto count=motion.nodes_per_leaf*2;
            const auto frame=static_cast<std::size_t>(motion.frame);
            const auto next=std::min(frame+1,static_cast<std::size_t>(motion.close_frame));
            const auto point_at=[&](std::size_t node,int coordinate) {
                return std::lerp(motion.rails[(frame*count+node)*6+coordinate],
                                 motion.rails[(next*count+node)*6+coordinate],motion.frame-frame);
            };
            const auto each_node=[&](auto write) {
                for (std::size_t index=0;index<count;++index) {
                    const auto leaf=index/motion.nodes_per_leaf;
                    const auto slot=leaf*kFabricNodes+index%motion.nodes_per_leaf;
                    write(index,slot,leaf*motion.nodes_per_leaf);
                }
            };
            const auto rail_value=[&](std::size_t index,std::size_t slot,std::size_t leaf,int binding,int axis) {
                if (binding==0) return point_at(index,axis);
                const auto neighbor=static_cast<std::size_t>(motion.configuration[slot*kFabricFields+17+binding-18]);
                return point_at(leaf+neighbor,axis)-point_at(index,axis);
            };
            std::vector<std::uint64_t> shape;
            std::vector<double> value;
            if (drive.phase==0) {
                shape={kFabricNetworks,kFabricNodes,kFabricFields};
                value=motion.configuration;
                each_node([&](auto index,auto slot,auto leaf) {
                    auto* row=value.data()+slot*kFabricFields;
                    for (int axis=0;axis<3;++axis) {
                        row[axis]=point_at(index,axis+3);
                        row[8+axis]=rail_value(index,slot,leaf,0,axis);
                        for (int direction=0;direction<4;++direction)
                            if (row[33+direction])
                                row[21+direction*3+axis]=rail_value(index,slot,leaf,18+direction,axis);
                    }
                });
            } else if (drive.phase==1) {
                shape={2};
                value={3.,8.};
            } else if (drive.rail_frame!=motion.frame) {
                // The tick with the track's rails: dt, then the anchor and the four rest offsets, NaN where unchanged.
                shape={6,std::uint64_t(kFabricBatch)};
                value.assign(std::size_t(6)*kFabricBatch,std::numeric_limits<double>::quiet_NaN());
                value[0]=dt;
                constexpr int bindings[5]{0,18,19,20,21};
                for (int row=0;row<5;++row) {
                    auto* column=value.data()+std::size_t(row+1)*kFabricBatch;
                    each_node([&](auto index,auto slot,auto leaf) {
                        if (bindings[row]!=0 && !motion.configuration[slot*kFabricFields+33+bindings[row]-18]) return;
                        for (int axis=0;axis<3;++axis)
                            column[slot*3+axis]=rail_value(index,slot,leaf,bindings[row],axis);
                    });
                }
            } else value={dt};
            const auto command=nodus_tensor_create(NODUS_DTYPE_F64,int(shape.size()),shape.data());
            const auto bytes=int64_t(value.size()*sizeof(double));
            if (!command || nodus_tensor_write(command,0,value.data(),bytes)!=bytes ||
                !ports.publish(ports.host,out,&command,sizeof(command))) {
                if (command) nodus_tensor_destroy(command);
                continue;
            }
            drive.pending=command;
            if (drive.phase!=1) drive.rail_frame=motion.frame;
        }
    }

    std::weak_ptr<WalkWorld> world_;
    Resident resident_;
    Resident controller_;
    Player player_;
    std::vector<CurtainDrive> drives_;
    studio::machines::WalkerPlace place_{std::nan(""),0.,0.,0.};
    std::vector<double> openings_;
};

constexpr char avatar_projector_tool[] = "nodus.studio.avatar_projector";

class AvatarProjectorTool final : public ITool {
public:
    explicit AvatarProjectorTool(std::function<void(const WalkCollideTool::Receipt&)> project)
        : project_(std::move(project)) {}
    const char* id_cstr() const noexcept override { return avatar_projector_tool; }
    const char* name_cstr() const noexcept override { return "Avatar Projector"; }
    void initialize(const ToolInitContext&) override {}
    void shutdown() override {}
    void tick(double,HostAPI&) override {}
    void render(RenderContext&) override {}
    int32_t row_port_count() const override { return 1; }
    ToolRowPort row_port(int32_t) const override {
        return {ToolPortKind::Argument,0.f,.5f,"pose",sizeof(WalkCollideTool::Receipt)};
    }
    void execute_stack(ToolStackContext& context) override {
        if (!context.row_ports) return;
        const auto& ports = *context.row_ports;
        WalkCollideTool::Receipt pose{};
        std::size_t size{};
        while (ports.consume(ports.host,0,&pose,sizeof(pose),&size)) {
            if (size != sizeof(pose)) throw std::runtime_error("Invalid Avatar Projector input");
            project_(pose);
        }
        context.succeeded = true;
    }
private:
    std::function<void(const WalkCollideTool::Receipt&)> project_;
};

constexpr std::array<const char*, 12> map_console_pins{
    "seek", "freeze", "mute", "ban", "teleport", "floor", "follow", "zoom",
    "pan_left", "pan_right", "pan_up", "pan_down"};
static_assert(map_console_pins.size() == static_cast<int64_t>(MapConsoleAction::pan_down));

class MapConsoleTool final : public ITool {
public:
    explicit MapConsoleTool(int64_t player_slot) : local_(player_slot) {}
    const char* id_cstr() const noexcept override { return "nodus.studio.map_console"; }
    const char* name_cstr() const noexcept override { return "Map console controls"; }
    void initialize(const ToolInitContext&) override {}
    void shutdown() override {}
    void tick(double, HostAPI&) override {}
    void render(RenderContext&) override {}
    int32_t row_port_count() const override { return static_cast<int32_t>(map_console_pins.size()); }
    ToolRowPort row_port(int32_t pin) const override {
        return {ToolPortKind::Argument,0.f,.5f,map_console_pins.at(pin),sizeof(int64_t)};
    }
    void execute_stack(ToolStackContext& context) override {
        if (!context.object) return;
        const auto& object = *context.object;
        auto& command = *column<int64_t>(object, "panel_command");
        auto& value = *column<int64_t>(object, "panel_value");
        if (!command && context.row_ports) {
            const auto& ports = *context.row_ports;
            for (int pin = 0; pin < row_port_count(); ++pin) {
                int64_t input{};
                std::size_t size{};
                if (ports.consume(ports.host,pin,&input,sizeof(input),&size) && size == sizeof(input)) {
                    command = pin + 1;
                    value = input;
                    break;
                }
            }
        }
        if (!command) return;
        *column<int64_t>(object, "panel_result") = execute(object,static_cast<MapConsoleAction>(command),value);
        command = 0;
    }
private:
    template<class T>
    static T* column(const ToolTableObject& object, const char* name) {
        uint64_t count{};
        const char* storage{};
        return static_cast<T*>(object.field(object.host, name, &count, &storage));
    }
    bool execute(const ToolTableObject& object, MapConsoleAction action, int64_t value) const;
    int64_t local_;
};

bool MapConsoleTool::execute(const ToolTableObject& o, MapConsoleAction action, int64_t value) const {
    auto& selected = *column<int64_t>(o, "occupant_selected");
    const auto count = *column<int64_t>(o, "occupant_count");
    auto* flags = column<int64_t>(o, "occupant_flags");
    const auto active = [&](int64_t slot) {
        return slot >= 0 && slot < count && !(flags[slot] & MapOccupant::banned);
    };
    auto& follow = *column<int64_t>(o, "monitor_follow");
    auto& zoom = *column<int64_t>(o, "monitor_zoom");
    auto& pan_x = *column<int64_t>(o, "monitor_pan_x");
    auto& pan_y = *column<int64_t>(o, "monitor_pan_y");
    switch (action) {
    case MapConsoleAction::seek: {
        std::vector<int64_t> entries;
        for (int64_t i = 0; i < count; ++i) if (active(i)) entries.push_back(i);
        if (entries.empty() || !value) return false;
        const int64_t size = static_cast<int64_t>(entries.size());
        const auto current = std::find(entries.begin(), entries.end(), selected);
        const int64_t index = current == entries.end() ? (value > 0 ? -1 : 0) : current - entries.begin();
        selected = entries[(index + value % size + size) % size];
        auto& angle = *column<int64_t>(o, "occupant_seek");
        angle = (angle + value % 24) % 24;
        return true;
    }
    case MapConsoleAction::select:
        if (!active(value)) return false;
        selected = value;
        return true;
    case MapConsoleAction::floor: {
        const int64_t n = *column<int64_t>(o, "monitor_floors") + 1;
        auto& floor = *column<int64_t>(o, "monitor_floor");
        floor = (floor + 1 + value % n + n) % n - 1;
        follow = pan_x = pan_y = 0;
        return true;
    }
    case MapConsoleAction::follow:
        follow = value == 0 ? !follow : value > 0;
        return true;
    case MapConsoleAction::zoom:
        zoom = std::clamp(zoom + std::clamp<int64_t>(value, -8, 8), int64_t{0}, int64_t{8});
        if (!zoom) pan_x = pan_y = 0;
        return true;
    case MapConsoleAction::pan_left:
    case MapConsoleAction::pan_right:
    case MapConsoleAction::pan_up:
    case MapConsoleAction::pan_down:
        if (follow) zoom = std::max<int64_t>(zoom, 2);
        follow = 0;
        if (!zoom) zoom = 1;
        if (action == MapConsoleAction::pan_left) pan_x = std::max<int64_t>(pan_x - 1, -12);
        if (action == MapConsoleAction::pan_right) pan_x = std::min<int64_t>(pan_x + 1, 12);
        if (action == MapConsoleAction::pan_up) pan_y = std::max<int64_t>(pan_y - 1, -12);
        if (action == MapConsoleAction::pan_down) pan_y = std::min<int64_t>(pan_y + 1, 12);
        return true;
    default: break;
    }
    if (!active(selected)) return false;
    switch (action) {
    case MapConsoleAction::freeze: flags[selected] ^= MapOccupant::frozen; return true;
    case MapConsoleAction::mute: flags[selected] ^= MapOccupant::muted; return true;
    case MapConsoleAction::ban:
        if (selected == local_) return false;
        flags[selected] |= MapOccupant::banned;
        selected = local_;
        return true;
    case MapConsoleAction::teleport: {
        if (!active(local_) || selected == local_) return false;
        auto* feet = column<double>(o, "occupant_feet");
        std::copy_n(feet + 3*local_, 3, feet + 3*selected);
        auto* rooms = column<int64_t>(o, "occupant_room");
        rooms[selected] = rooms[local_];
        return true;
    }
    default: return false;
    }
}
} // namespace

namespace {
constexpr char phong_schema[] = "nodus.table-class.v1\nclass PhongStack\n"
    "field powered int64 1\nfield camera_revision int64 1\nfield frames int64 1\nfield view float64 9\n"
    "field profile float64 6\nfield digit_mask int64 30\n"
    "field ev float64 1\nfield coverage int64 1\nfield softness float64 1\nfield aa int64 1\n"
    "field renderer int64 1\nfield redraw int64 1\n";
constexpr double phong_ev_limit = 6., phong_filter_limit = 3.;
constexpr int phong_sample_counts[]{0,2,4,8};
constexpr const char* phong_chips[]{"nodus.studio.phong.scene","nodus.studio.phong.raster",
                                   "nodus.studio.phong.exposure","nodus.studio.phong.panel"};

// A frame request: width, height, redraw, exposure, then the request's sequence number. A timing card may merge
// requests; the board records the newest sequence it ordered, so a waiting caller knows its request was taken.
using PhongRequest = std::array<double,5>;

struct PhongCircuit {
    NodusHeadlessGraph* canvas{};
    int table{-1}, scene_row{-1}, work_row{-1};
    std::array<int,10> glyphs{};
    std::array<bool,4> installed{};
    uint64_t work{};
    std::array<GP_CanvasEdgeDesc,2> image_in{};
    // The board's own order outlet: frame and image requests on its ports become
    // worker orders on the house tick, one in flight. The shell only requests.
    GP_CanvasEdgeDesc frame_in{};
    std::atomic<nodus::gpu::TensorStateLibraryTool*> library{};
    std::atomic<uint64_t> device{}, program{};
    std::atomic<const std::atomic<uint64_t>*> finished{};
    // requested: the newest request sequence put on the frame port; issued: the newest the board has ordered.
    std::atomic<uint64_t> generation{}, requested{}, issued{};
    std::atomic<std::size_t> queued_images{};
    bool image_next{};
    // The slime's auxiliary input: the newest slime revision announced, and the newest ordered.
    uint64_t slime_seen{}, slime_ordered{};
    bool paint{};
    mutable std::mutex importance_lock;
    std::vector<std::size_t> emissive_order;
    // The values each of the resolve chip's view inputs holds (0 until the render job's slots exist).
    std::atomic<std::size_t> view_values{};

    ~PhongCircuit() {
        if (work) nodus_tensor_destroy(work);
        for (int i = 0; i < 4; ++i)
            if (installed[i]) tool_registry_global().unregister_tool(phong_chips[i]);
    }
    template<class T> T* columns(const char* name, std::size_t n) const {
        uint64_t count{};
        const char* type{};
        auto* storage = nodus_headless_module_object_field(canvas,table,name,&count,&type);
        const std::string_view expected = std::is_same_v<T,double> ? "float64" : "int64";
        if (!storage || count != n || !type || type != expected)
            throw std::runtime_error("Invalid Phong board field " + std::string(name));
        return static_cast<T*>(storage);
    }
    int64_t& scalar(const char* name) const { return *columns<int64_t>(name,1); }
    void panel() {
        if (!paint) return;
        const auto* samples = columns<double>("profile",6);
        auto* display = columns<int64_t>("digit_mask",30);
        for (int field = 0; field < 6; ++field) {
            if (!std::isfinite(samples[field]) || samples[field] < 0.) continue;
            const bool decimal = field == 0 || field == 1 || field == 3 || field == 5;
            const auto value = std::llround(std::clamp(samples[field]*(decimal ? 100. : 1.),0.,99999.));
            auto digits = value;
            for (int slot = 4; slot >= 0; --slot) {
                display[5*field+slot] = (digits || slot == 4 || (decimal && slot >= 2)) ? glyphs[digits%10] : 0;
                if (decimal && slot == 2) display[5*field+slot] |= 128;
                digits /= 10;
            }
        }
        paint = false;
    }
};

class PhongChip final : public ITool {
public:
    PhongChip(PhongCircuit& circuit, int chip) : circuit_(circuit), chip_(chip) {}
    const char* id_cstr() const noexcept override { return phong_chips[chip_]; }
    const char* name_cstr() const noexcept override { return id_cstr(); }
    void initialize(const ToolInitContext&) override {}
    void shutdown() override {}
    void tick(double,HostAPI&) override {}
    void render(RenderContext&) override {}
    // Board traces: scene "context" (pin 2) -> shade "context" (pin 0); shade "linear" (pin 1) -> resolve
    // "linear" (pin 5). Each carries the view signal the Player Camera sent.
    int32_t row_port_count() const override { return chip_ == 0 ? 3 : chip_ == 1 ? 2 : chip_ == 2 ? 8 : 0; }
    ToolRowPort row_port(int32_t index) const override {
        if (chip_ == 0 && index == 2) return {ToolPortKind::Return,1.f,.5f,"context",8};
        if (chip_ == 1) return index == 0 ? ToolRowPort{ToolPortKind::Argument,0.f,.5f,"context",8}
                                          : ToolRowPort{ToolPortKind::Return,1.f,.5f,"linear",8};
        if (chip_ == 2 && index == 5) return {ToolPortKind::Argument,0.f,.6f,"linear",8};
        if (chip_ == 2 && index >= 6)
            return {ToolPortKind::Argument,0.f,index == 6 ? .15f : .3f,index == 6 ? "projector" : "lab tv",
                    sizeof(VideoFrame)};
        if (chip_ == 0 && index == 1) return {ToolPortKind::Argument,0.f,.7f,"importance",8};
        if (chip_ == 2 && index == 3) return {ToolPortKind::Argument,0.f,.9f,"frame",sizeof(PhongRequest)};
        if (chip_ == 2 && index == 4) return {ToolPortKind::Argument,0.f,.75f,"slime",sizeof(uint64_t)};
        if (index > 0) return {ToolPortKind::Argument,0.f,index*.3f,index == 1 ? "image 2" : "image 3",8};
        return chip_ == 0 ? ToolRowPort{ToolPortKind::Argument,0.f,.5f,"view",8}
                          : ToolRowPort{ToolPortKind::Return,1.f,.5f,"gpu_work",8};
    }
    void execute_stack(ToolStackContext& context) override {
        try {
            if (chip_ == 0 && context.row_ports) {
                const auto& port = *context.row_ports;
                uint64_t handle{};
                std::size_t size{};
                for (int pin : {0,1}) {
                    if (!port.consume(port.host,pin,&handle,sizeof(handle),&size)) continue;
                    NodusTensorDesc desc{};
                    const bool shape_valid = size == sizeof(handle) && nodus_tensor_describe(handle,&desc) == NODUS_OK &&
                        desc.dtype == NODUS_DTYPE_F64 && desc.rank == 1 && desc.shape[0] >= 2 && desc.shape[0] <= (1u<<20);
                    double tag{};
                    const bool valid = shape_valid && nodus_tensor_read(handle,(desc.shape[0]-1)*sizeof(tag),
                                                                       &tag,sizeof(tag)) == sizeof(tag);
                    if (pin == 1 && valid && tag == emissive_importance_packet) {
                        std::vector<double> packet(desc.shape[0]);
                        const auto bytes = packet.size()*sizeof(double);
                        const bool complete = nodus_tensor_read(handle,0,packet.data(),bytes) == int64_t(bytes);
                        nodus_tensor_destroy(handle);
                        if (!complete || !std::isfinite(packet[packet.size()-2]) || packet[packet.size()-2] < 1.)
                            throw std::runtime_error("Phong scene chip rejected emissive importance");
                        std::vector<std::size_t> groups;
                        for (const auto value : std::span(packet).first(packet.size()-2)) {
                            if (!std::isfinite(value) || value < 0 || value >= (1u<<20) || value != std::floor(value))
                                throw std::runtime_error("Phong scene chip rejected an emissive group identity");
                            groups.push_back(static_cast<std::size_t>(value));
                        }
                        const std::lock_guard lock(circuit_.importance_lock);
                        circuit_.emissive_order = std::move(groups);
                        return;
                    }
                    std::vector<double> packet(pin == 0 && valid ? desc.shape[0] : 0);
                    const auto bytes = int64_t(packet.size()*sizeof(double));
                    const bool read = !packet.empty() && nodus_tensor_read(handle,0,packet.data(),bytes) == bytes;
                    nodus_tensor_destroy(handle);
                    const auto view = read ? decode_phong_view(packet) : std::nullopt;
                    if (!view) throw std::runtime_error("Phong scene chip rejected the Camera view");
                    const auto& plan = view->plan;
                    const std::array<double,9> columns{plan.eye[0],plan.eye[1],plan.eye[2],plan.direction[0],
                        plan.direction[1],plan.direction[2],plan.fov,plan.aspect,plan.exposure};
                    std::copy(columns.begin(),columns.end(),circuit_.columns<double>("view",9));
                    circuit_.scalar("camera_revision") = static_cast<int64_t>(packet.back());
                    // The view goes on along the board trace to the shade chip.
                    auto context_signal = tensor(NODUS_DTYPE_F64,packet);
                    if (!port.publish(port.host,2,&context_signal,sizeof(context_signal)))
                        nodus_tensor_destroy(context_signal);
                }
            } else if (chip_ == 1 && context.row_ports) {
                // Shade: the view the scene chip set up, on to the resolve chip.
                const auto& port = *context.row_ports;
                uint64_t signal{};
                std::size_t size{};
                while (port.can_publish(port.host,1,1) && port.consume(port.host,0,&signal,sizeof(signal),&size)) {
                    if (size != sizeof(signal) || !port.publish(port.host,1,&signal,sizeof(signal)))
                        nodus_tensor_destroy(signal);
                }
            } else if (chip_ == 2 && context.row_ports) {
                const auto& port = *context.row_ports;
                resolve_views(port);
                resolve_screens(port);
                if (!circuit_.work) circuit_.work = order(port);
                if (circuit_.work && port.can_publish(port.host,0,1) &&
                    port.publish(port.host,0,&circuit_.work,sizeof(circuit_.work)))
                    circuit_.work = 0;
            } else if (chip_ == 3) circuit_.panel();
        } catch (...) {
            context.succeeded = false;
        }
    }
private:
    // Turn the next request into a worker order once the last one has finished.
    // Frames and images take alternate turns when both wait; a frame request
    // drains to the newest, keeping any redraw it carried.
    // Each view arriving on the linear trace becomes the render job's view input for its feed.
    void resolve_views(const ToolRowPortAccess& port) {
        auto* library = circuit_.library.load(std::memory_order_acquire);
        const auto capacity = circuit_.view_values.load(std::memory_order_acquire);
        uint64_t handle{};
        std::size_t size{};
        while (port.consume(port.host,5,&handle,sizeof(handle),&size)) {
            NodusTensorDesc desc{};
            std::vector<double> packet;
            if (size == sizeof(handle) && nodus_tensor_describe(handle,&desc) == NODUS_OK &&
                desc.dtype == NODUS_DTYPE_F64 && desc.rank == 1) {
                packet.resize(desc.shape[0]);
                const auto bytes = int64_t(packet.size()*sizeof(double));
                if (nodus_tensor_read(handle,0,packet.data(),bytes) != bytes) packet.clear();
            }
            if (size == sizeof(handle)) nodus_tensor_destroy(handle);
            const auto view = decode_phong_view(packet);
            if (!view) throw std::runtime_error("Phong resolve chip rejected a view");
            if (!library || !capacity) continue;   // no render job yet: the next view is current when it starts
            if (packet.size() > capacity) throw std::runtime_error("A view exceeds the Phong render job's input");
            auto state = library->borrow_cpu(MapMachine::phong_card,MapMachine::phong_view+std::uint64_t(view->feed+1),true);
            if (!state || state.bytes() != (capacity+1)*sizeof(double))
                throw std::runtime_error("Cannot update the Phong view input");
            auto* slot = static_cast<double*>(state.data());
            slot[0] = double(packet.size());
            std::copy(packet.begin(),packet.end(),slot+1);
        }
    }

    // The newest frame on each screen's wire becomes the render job's screen input; the draw reads only that.
    void resolve_screens(const ToolRowPortAccess& port) {
        auto* library = circuit_.library.load(std::memory_order_acquire);
        for (int screen : {MapMachine::projector_screen,MapMachine::lab_tv_screen}) {
            VideoFrame frame{};
            std::size_t size{};
            bool arrived{};
            for (VideoFrame next{}; port.consume(port.host,6+screen,&next,sizeof(next),&size);) {
                if (size != sizeof(next)) throw std::runtime_error("Phong resolve chip rejected a screen frame");
                frame = next;
                arrived = true;
            }
            if (!arrived || !library) continue;
            auto state = library->borrow_cpu(MapMachine::phong_card,MapMachine::phong_screens+std::uint64_t(screen),true);
            if (!state || state.bytes() != sizeof(frame)) throw std::runtime_error("Cannot update a Phong screen input");
            std::memcpy(state.data(),&frame,sizeof(frame));
        }
    }

    uint64_t order(const ToolRowPortAccess& port) {
        {
            uint64_t revision{};
            std::size_t bytes{};
            while (port.consume(port.host,4,&revision,sizeof(revision),&bytes))
                if (bytes == sizeof(revision)) circuit_.slime_seen = std::max(circuit_.slime_seen,revision);
        }
        auto* library = circuit_.library.load(std::memory_order_acquire);
        const auto* finished = circuit_.finished.load(std::memory_order_acquire);
        const auto device = circuit_.device.load(std::memory_order_acquire);
        if (!library || !finished || !device ||
            finished->load(std::memory_order_acquire) < circuit_.generation.load(std::memory_order_acquire)) return 0;
        const bool images = circuit_.queued_images.load(std::memory_order_acquire) && circuit_.scalar("powered");
        std::uint64_t address{};
        if (!(images && circuit_.image_next)) {
            PhongRequest request{}, frame{};
            std::size_t bytes{};
            bool taken{};
            while (port.consume(port.host,3,request.data(),sizeof(request),&bytes)) {
                if (bytes != sizeof(request)) continue;
                const double redraw = std::max(frame[2],request[2]);
                frame = request;
                frame[2] = redraw;
                taken = true;
            }
            if (taken) {
                std::array<double,4> context{};
                std::copy_n(frame.begin(),context.size(),context.begin());
                auto state = library->borrow_cpu(MapMachine::phong_card,MapMachine::phong_frame,true);
                if (!state || state.bytes() != sizeof(context)) throw std::runtime_error("Cannot update the Phong work context");
                std::memcpy(state.data(),context.data(),sizeof(context));
                circuit_.issued.store(static_cast<uint64_t>(frame[4]),std::memory_order_release);
                address = MapMachine::phong_frame;
            }
        }
        // The slime's frames are their own orders at the slime's pace, behind the player's view.
        if (!address && circuit_.slime_seen > circuit_.slime_ordered) {
            auto state = library->borrow_cpu(MapMachine::phong_card,MapMachine::phong_slime,true);
            if (!state || state.bytes() != sizeof(circuit_.slime_seen))
                throw std::runtime_error("Cannot update the Phong slime context");
            std::memcpy(state.data(),&circuit_.slime_seen,sizeof(circuit_.slime_seen));
            circuit_.slime_ordered = circuit_.slime_seen;
            address = MapMachine::phong_slime;
        }
        if (!address && images) {
            uint64_t image{};
            std::size_t bytes{};
            // Local image work takes precedence over the Ethernet spool.
            if ((port.consume(port.host,1,&image,sizeof(image),&bytes) ||
                 port.consume(port.host,2,&image,sizeof(image),&bytes)) && bytes == sizeof(image) && image) {
                auto state = library->borrow_cpu(MapMachine::phong_card,MapMachine::phong_image,true);
                if (!state || state.bytes() != sizeof(image)) throw std::runtime_error("Cannot update the Phong image context");
                std::memcpy(state.data(),&image,sizeof(image));
                circuit_.queued_images.fetch_sub(1,std::memory_order_acq_rel);
                address = MapMachine::phong_image;
            }
        }
        if (images) circuit_.image_next = !circuit_.image_next;
        if (!address) return 0;
        const auto generation = circuit_.generation.load(std::memory_order_acquire)+1;
        const auto ticket = tensor(NODUS_DTYPE_U64,std::array<uint64_t,7>{
            MapMachine::phong_card,address,1,generation,0,device,circuit_.program.load(std::memory_order_acquire)});
        circuit_.generation.store(generation,std::memory_order_release);
        return ticket;
    }
    PhongCircuit& circuit_;
    int chip_;
};

void compute_wire(NodusHeadlessGraph* canvas, int source, int output, int sink, int input, int slots) {
    const GP_CanvasEdgeDesc link{source,output,sink,input};
    const auto edge = nodus_headless_add_edge(canvas,&link,0);
    const NodusHeadlessFifoConfig fifo{8,slots,0,nodus_headless_abstract_tensor_type_id(),2,16,0};
    if (edge < 0 || !nodus_headless_configure_edge_fifo(canvas,edge,&fifo))
        throw std::runtime_error("Cannot connect the Phong rack's tensor FIFO");
}
constexpr int board_port(int row, int pin = 0) {
    return GP_CANVAS_ROW_PORT_CONTACT_BASE + row*GP_CANVAS_ROW_PORT_STRIDE + pin;
}

constexpr char controller_input[]="nodus.studio.game.controllers";
constexpr char event_dispatch[]="nodus.studio.game.events";
constexpr char float_contact[]="nodus.studio.pond.float";
constexpr char fill_coil[]="nodus.studio.pond.fill";
constexpr char music_clock_out[]="nodus.studio.pond.music_clock_out";
constexpr char pond_clock_in[]="nodus.studio.pond.clock_in";
enum class SignalKind : unsigned char { contact, controller, pose, popup, clock };
constexpr std::size_t signal_header_bytes=8;
using GamePacket=std::array<std::byte,signal_header_bytes+sizeof(SDL_Event)>;
using SignalSink=std::function<void(GamePacket&)>;

class GameEventTool final : public ITool {
public:
    explicit GameEventTool(const char* name,uint32_t size=sizeof(GamePacket),SignalSink sink={},
                           uint32_t output_size=0)
        : name_(name),size_(size),output_size_(output_size?output_size:size),sink_(std::move(sink)) {}
    const char* id_cstr() const noexcept override { return name_; }
    const char* name_cstr() const noexcept override { return name_; }
    void initialize(const ToolInitContext&) override {}
    void shutdown() override {}
    void tick(double,HostAPI&) override {}
    void render(RenderContext&) override {}
    int32_t row_port_count() const override { return 2; }
    ToolRowPort row_port(int32_t port) const override {
        return {port?ToolPortKind::Return:ToolPortKind::Argument,float(port),.5f,
                port?"event out":"event in",port?output_size_:size_};
    }
    void execute_stack(ToolStackContext& context) override {
        if (!context.row_ports) return;
        const auto& port=*context.row_ports;
        if (port.can_publish(port.host,1,1)) {
            GamePacket bytes{};
            std::size_t used{};
            if (!pending_ && port.consume(port.host,0,&bytes,size_,&used) && used==size_) {
                if (sink_) sink_(bytes);
                pending_=bytes;
            }
            if (pending_ && port.publish(port.host,1,&*pending_,output_size_)) pending_.reset();
        }
        context.succeeded=true;
    }
private:
    const char* name_;
    uint32_t size_;
    uint32_t output_size_;
    SignalSink sink_;
    std::optional<GamePacket> pending_;
};

class TerrainGeometryTool final : public ITool {
public:
    using Receive=std::function<void(const TerrainGeometry&)>;
    TerrainGeometryTool(const char* name,Receive receive,bool forward=false)
        :name_(name),receive_(std::move(receive)),forward_(forward) {}
    const char* id_cstr() const noexcept override { return name_; }
    const char* name_cstr() const noexcept override { return "Terrain geometry"; }
    void initialize(const ToolInitContext&) override {}
    void shutdown() override {}
    void tick(double,HostAPI&) override {}
    void render(RenderContext&) override {}
    int32_t row_port_count() const override { return receive_?(forward_?2:1):4; }
    ToolRowPort row_port(int32_t pin) const override {
        if (receive_ && pin==1) return {ToolPortKind::Return,1.f,.5f,"Ground",sizeof(TerrainGeometry)};
        constexpr const char* names[]{"Topology in","Pond","Irrigation","Soil"};
        return {pin?ToolPortKind::Return:ToolPortKind::Argument,float(pin),.5f,
                names[pin],sizeof(TerrainGeometry)};
    }
    void execute_stack(ToolStackContext& context) override {
        if (!context.row_ports) return;
        const auto& ports=*context.row_ports;
        TerrainGeometry packet{}, newest{};
        std::size_t size{};
        while (ports.consume(ports.host,0,&packet,sizeof(packet),&size)) {
            if (size!=sizeof(packet)) throw std::runtime_error("Invalid terrain geometry frame");
            if (packet.revision>newest.revision) newest=packet;
        }
        if (newest.revision) {
            if (receive_) {
                receive_(newest);
                // A receiver forwards each delivery to the machine it serves (the pond ground).
                if (forward_ && ports.can_publish(ports.host,1,1)) ports.publish(ports.host,1,&newest,sizeof(newest));
            } else for (int pin=1;pin<row_port_count();++pin) {
                if (!ports.publish(ports.host,pin,&newest,sizeof(newest)))
                    throw std::runtime_error("The terrain fiber rejected its latest geometry frame");
            }
        }
        context.succeeded=true;
    }
private:
    const char* name_;
    Receive receive_;
    bool forward_{};
};

bool wire_signal_pair(NodusHeadlessGraph* graph,
                      const char* source_tool,const char* target_tool,
                      const std::string& source_name,const std::string& target_name,SignalSink sink={}) {
    if (!nodus_headless_set_scheduler_mode(graph,1)) return false;
    auto& registry=tool_registry_global();
    for (const auto* id:{source_tool,target_tool})
        if (!registry.find(id) && !registry.register_tool({id,id,ToolCaps::None,{},[id,receive=id==target_tool?sink:SignalSink{}] {
            return ToolRegistry::Factory::result_type(new GameEventTool(id,sizeof(GamePacket),receive),
                                                      [](ITool* t) { delete t; });
        }})) return false;
    const auto source=add_table(graph,source_name), target=add_table(graph,target_name);
    const auto input=nodus_headless_bind_plugin_tool(graph,source,source_tool);
    const auto dispatch=nodus_headless_bind_plugin_tool(graph,target,target_tool);
    if (input<0 || dispatch<0) return false;
    const auto request=nodus_headless_declare_canvas_port(graph,"source",1,1);
    const auto reply=nodus_headless_declare_canvas_port(graph,"target",0,1);
    const auto root=nodus_headless_canvas_root_module(graph);
    const NodusHeadlessFifoConfig fifo{sizeof(GamePacket),4,0,-1,2,0,0};
    if (request<0 || reply<0) return false;
    for (const auto& connection:std::array<GP_CanvasEdgeDesc,3>{{
        {root,request,source,board_port(input,0)},
        {source,board_port(input,1),target,board_port(dispatch,0)},
        {target,board_port(dispatch,1),root,reply}}}) {
        const auto edge=nodus_headless_add_edge(graph,&connection,0);
        if (edge<0 || !nodus_headless_configure_edge_fifo(graph,edge,&fifo)) return false;
    }
    return true;
}

// A signal goes onto the pair's input FIFO; the pair runs in the house tick and its reply is drained after.
bool post_signal(NodusHeadlessGraph* graph,const void* payload,std::size_t size,SignalKind kind=SignalKind::contact) {
    if (!graph || size>GamePacket{}.size()-signal_header_bytes) return false;
    GamePacket bytes{};
    bytes[0]=static_cast<std::byte>(kind);
    std::memcpy(bytes.data()+signal_header_bytes,payload,size);
    return nodus_headless_canvas_port_publish(graph,"source",&bytes,sizeof(bytes));
}

void wire_control_input(NodusHeadlessGraph* canvas, int table, int row, int pin,
                        const char* name, int32_t bytes) {
    const auto contact = nodus_headless_declare_canvas_port(canvas,name,1,1);
    const GP_CanvasEdgeDesc wire{nodus_headless_canvas_root_module(canvas),contact,table,board_port(row,pin)};
    const auto edge = contact < 0 ? -1 : nodus_headless_add_edge(canvas,&wire,0);
    const NodusHeadlessFifoConfig fifo{bytes,2,0,-1,2,0,0};
    if (edge < 0 || !nodus_headless_configure_edge_fifo(canvas,edge,&fifo))
        throw std::runtime_error("Cannot wire panel contact " + std::string(name));
}

// Work order: correlation, IPv4 address, service port.
// Reply: same correlation, local service port (zero on miss), offered actions.
using RestOrder = std::array<int64_t,3>;
constexpr char bridge_io_tool[] = "nodus.studio.speaktome_bridge.fiber";
constexpr std::size_t bridge_request_bytes = 8192, bridge_reply_bytes = 196608;

class SpeakToMeBridgeIo final : public ITool {
public:
    SpeakToMeBridgeIo(int64_t ip,int port) : ip_(ip), port_(port) {}
    const char* id_cstr() const noexcept override { return bridge_io_tool; }
    const char* name_cstr() const noexcept override { return "SpeakToMe Bridge I/O"; }
    void initialize(const ToolInitContext&) override {}
    void shutdown() override {}
    void tick(double,HostAPI&) override {}
    void render(RenderContext&) override {}
    int32_t row_port_count() const override { return 4; }
    ToolFlow flow_role() const override { return ToolFlow::If; }
    ToolRowPort row_port(int32_t pin) const override {
        constexpr const char* names[]{"request","response","route_request","route_reply"};
        constexpr uint32_t bytes[]{sizeof(uint64_t),sizeof(uint64_t),sizeof(RestOrder),sizeof(RestOrder)};
        const bool output = pin == 1 || pin == 2;
        return {output ? ToolPortKind::Return : ToolPortKind::Argument,output ? 1.f : 0.f,
                pin < 2 ? .3f : .7f,names[pin],bytes[pin]};
    }
    void execute_stack(ToolStackContext& context) override {
        context.flow_taken = false;
        if (!context.row_ports || !context.object) return;
        const auto& ports = *context.row_ports;
        const auto& object = *context.object;
        const auto field = [&](const char* name,uint64_t length,std::string_view storage) {
            uint64_t count{};
            const char* type{};
            auto* value = object.field(object.host,name,&count,&type);
            if (!value || count != length || !type || type != storage)
                throw std::runtime_error(std::string("Invalid SpeakToMe board field ")+name);
            return value;
        };
        auto& serial = *static_cast<int64_t*>(field("serial",1,"int64"));
        auto& completed = *static_cast<int64_t*>(field("completed",1,"int64"));
        if (serial != completed) {
            context.flow_taken = true;
            return;
        }
        auto* response = static_cast<char*>(field("response",bridge_reply_bytes,"uint8"));
        if (completed != delivered_) {
            if (!ports.can_publish(ports.host,1,1)) return;
            const auto handle = tensor(NODUS_DTYPE_U8,std::span(response,bridge_reply_bytes));
            if (!ports.publish(ports.host,1,&handle,sizeof(handle))) {
                nodus_tensor_destroy(handle);
                return;
            }
            delivered_ = completed;
        }
        std::size_t bytes{};
        if (waiting_) {
            RestOrder route{};
            if (!ports.consume(ports.host,3,&route,sizeof(route),&bytes)) return;
            waiting_ = false;
            if (bytes == sizeof(route) && route[0] == serial+1 && route[1] == port_) {
                ++serial;
                context.flow_taken = true;
            }
            else {
                std::fill_n(response,bridge_reply_bytes,'\0');
                constexpr std::string_view error = R"({"error":"SpeakToMe Bridge route unavailable"})";
                std::copy(error.begin(),error.end(),response);
                completed = ++serial;
            }
            return;
        }
        if (!ports.can_publish(ports.host,2,1)) return;
        auto* request = field("request",bridge_request_bytes,"uint8");
        uint64_t handle{};
        if (!ports.consume(ports.host,0,&handle,sizeof(handle),&bytes)) return;
        const auto received = bytes == sizeof(handle) && handle &&
            nodus_tensor_read(handle,0,request,bridge_request_bytes) == bridge_request_bytes;
        if (handle) nodus_tensor_destroy(handle);
        if (!received) throw std::runtime_error("Invalid SpeakToMe work order tensor");
        const RestOrder lookup{serial+1,ip_,80};
        waiting_ = ports.publish(ports.host,2,&lookup,sizeof(lookup));
    }
private:
    int64_t ip_, delivered_{};
    int port_;
    bool waiting_{};
};
using NativeRestLookup = void (*)(int32_t,const int64_t*,const int64_t*,const int64_t*,int64_t,int64_t,int64_t*);
constexpr char rest_card_tool[] = "nodus.studio.ethernet.route_orders";
constexpr char rest_service_tool[] = "nodus.studio.rest_route.dispatch";

bool take_order(const ToolRowPortAccess& port, int index, RestOrder& order) {
    std::size_t size{};
    return port.consume(port.host,index,&order,sizeof(order),&size) && size == sizeof(order);
}

class EthernetOrders final : public ITool {
public:
    const char* id_cstr() const noexcept override { return rest_card_tool; }
    const char* name_cstr() const noexcept override { return "Ethernet route orders"; }
    void initialize(const ToolInitContext&) override {}
    void shutdown() override {}
    void tick(double,HostAPI&) override {}
    void render(RenderContext&) override {}
    int32_t row_port_count() const override { return 4; }
    ToolRowPort row_port(int32_t i) const override {
        constexpr const char* names[]{"orders","request","reply","results"};
        const bool transmit = i == 1 || i == 3;
        return {transmit ? ToolPortKind::Return : ToolPortKind::Argument,transmit ? 1.f : 0.f,
                i < 2 ? .33f : .67f,names[i],sizeof(RestOrder)};
    }
    void execute_stack(ToolStackContext& context) override {
        if (!context.row_ports) return;
        const auto& ports = *context.row_ports;
        for (int lane = 0; lane < 2; ++lane) {
            const int input = 2*lane, output = input+1;
            if (!ports.can_publish(ports.host,output,1)) continue;
            RestOrder order{};
            if (!pending[lane] && take_order(ports,input,order)) pending[lane] = order;
            if (pending[lane] && ports.publish(ports.host,output,&*pending[lane],sizeof(order)))
                pending[lane].reset();
        }
        context.succeeded = true;
    }

private:
    std::array<std::optional<RestOrder>,2> pending;
};

class RestDispatch final : public ITool {
public:
    RestDispatch(std::size_t cards, std::size_t routes, NativeRestLookup resolve, NativeRestLookup actions)
        : routes(routes), resolve(resolve), actions(actions), pending(cards) {
        for (std::size_t i = 0; i < cards; ++i) {
            names.push_back("request_"+std::to_string(i));
            names.push_back("reply_"+std::to_string(i));
        }
    }
    const char* id_cstr() const noexcept override { return rest_service_tool; }
    const char* name_cstr() const noexcept override { return "RestRoute work orders"; }
    void initialize(const ToolInitContext&) override {}
    void shutdown() override {}
    void tick(double,HostAPI&) override {}
    void render(RenderContext&) override {}
    int32_t row_port_count() const override { return static_cast<int32_t>(names.size()); }
    ToolRowPort row_port(int32_t i) const override {
        const bool transmit = i%2;
        return {transmit ? ToolPortKind::Return : ToolPortKind::Argument,transmit ? 1.f : 0.f,
                float(i/2+1)/float(pending.size()+1),names[i].c_str(),sizeof(RestOrder)};
    }
    void execute_stack(ToolStackContext& context) override {
        if (!context.row_ports || !context.object) return;
        const auto& ports = *context.row_ports;
        const auto& state = *context.object;
        const auto field = [&](const char* name) {
            uint64_t count{};
            const char* type{};
            const auto* data = static_cast<const int64_t*>(state.field(state.host,name,&count,&type));
            return count >= routes && type && std::string_view(type) == "int64" ? data : nullptr;
        };
        const auto* ip = field("game_ip");
        const auto* port = field("game_port");
        const auto* local = field("local_port");
        const auto* count = field("action_count");
        if (!ip || !port || !local || !count) return;
        for (std::size_t i = 0; i < pending.size(); ++i) {
            const auto input = static_cast<int32_t>(2*i), output = input+1;
            if (!ports.can_publish(ports.host,output,1)) continue;
            RestOrder query{};
            if (!pending[i] && take_order(ports,input,query)) {
                RestOrder answer{query[0],0,0};
                const auto [first,last] = std::equal_range(ip,ip+routes,query[1]);
                for (auto it = first; it != last; ++it) {
                    const auto k = it-ip;
                    if (port[k] != query[2]) continue;
                    if (resolve && actions) {
                        resolve(1,it,port+k,local+k,query[1],query[2],&answer[1]);
                        actions(1,it,port+k,count+k,query[1],query[2],&answer[2]);
                    } else {
                        answer[1]=local[k];
                        answer[2]=count[k];
                    }
                    break;
                }
                pending[i] = answer;
            }
            if (pending[i] && ports.publish(ports.host,output,&*pending[i],sizeof(query)))
                pending[i].reset();
        }
        context.succeeded = true;
    }

private:
    std::size_t routes;
    NativeRestLookup resolve, actions;
    std::vector<std::optional<RestOrder>> pending;
    std::vector<std::string> names;
};
} // namespace

class RestRouteService {
public:
    void record(const std::string& key, std::istream& row) {
        if (key == "map_rest_service") row >> std::quoted(identity) >> std::quoted(topology) >> std::quoted(library);
        else if (key == "map_rest_route") {
            auto& route = routes.emplace_back();
            row >> route.ip >> route.port >> route.local >> route.actions;
        } else if (key == "map_rest_wire") {
            std::string card, direction;
            int slots{};
            row >> std::quoted(card) >> direction >> slots;
            auto& link = cards[card];
            if ((direction != "request" && direction != "reply") || slots < 1)
                throw std::runtime_error("Invalid RestRoute FIFO");
            auto& capacity = direction == "request" ? link.request_slots : link.reply_slots;
            if (capacity) throw std::runtime_error("Duplicate RestRoute FIFO for "+card);
            capacity = slots;
        } else throw std::runtime_error("Unknown RestRoute record "+key);
        if (!row) throw std::runtime_error("Malformed RestRoute record "+key);
    }

    void boot(NodusHeadlessGraph* parent, const std::filesystem::path& folder) {
        if (identity.empty() || cards.empty() || cards.size()*2 > GP_CANVAS_ROW_PORT_STRIDE || routes.empty())
            throw std::runtime_error("Incomplete RestRoute service or too many Ethernet cards for one row");
        const auto stored = read_file(packaged_file(folder,topology));
        NativeRestLookup lookup{}, actions{};
        if (!library.empty()) {
            const auto path = packaged_file(folder,library).u8string();
            native.reset(SDL_LoadObject(reinterpret_cast<const char*>(path.c_str())));
            if (!native) throw std::runtime_error(SDL_GetError());
            lookup = reinterpret_cast<NativeRestLookup>(SDL_LoadFunction(native.get(),"RestRoute__resolve"));
            actions = reinterpret_cast<NativeRestLookup>(SDL_LoadFunction(native.get(),"RestRoute__offered_actions"));
            if (!lookup || !actions) throw std::runtime_error("The native RestRoute methods are missing");
        }
        std::sort(routes.begin(),routes.end(),[](const Route& a,const Route& b) {
            return std::tie(a.ip,a.port) < std::tie(b.ip,b.port);
        });
        for (std::size_t i=1; i<routes.size(); ++i)
            if (std::tie(routes[i-1].ip,routes[i-1].port) == std::tie(routes[i].ip,routes[i].port))
                throw std::runtime_error("Duplicate RestRoute address");
        auto& registry = tool_registry_global();
        card_registered = registry.register_tool({rest_card_tool,"Ethernet route orders",ToolCaps::None,{},[] {
            return ToolRegistry::Factory::result_type(new EthernetOrders,[](ITool* tool) { delete tool; });
        }});
        service_registered = registry.register_tool({rest_service_tool,"RestRoute work orders",ToolCaps::None,{},
            [size=cards.size(),count=routes.size(),lookup,actions] {
                return ToolRegistry::Factory::result_type(new RestDispatch(size,count,lookup,actions),
                                                          [](ITool* tool) { delete tool; });
            }});
        if (!card_registered || !service_registered) throw std::runtime_error("Cannot register the coax service chips");
        canvas = add_canvas(parent,identity,stored,&endpoint);
        if (nodus_headless_get_module_count(canvas) != 1 || !nodus_headless_set_scheduler_mode(canvas,1))
            throw std::runtime_error("Expected the saved RestRoute table");
        constexpr const char* fields[]{"game_ip","game_port","local_port","action_count"};
        std::string schema = "nodus.table-class.v1\nclass RestRoute\n";
        for (const auto field : fields) schema += std::string("field ")+field+" int64 "+std::to_string(routes.size())+'\n';
        if (!nodus_headless_set_module_class(canvas,0,schema.c_str()))
            throw std::runtime_error("Cannot seed the RestRoute table");
        std::array<int64_t*,4> columns{};
        for (std::size_t i=0; i<columns.size(); ++i) {
            uint64_t count{};
            const char* type{};
            columns[i] = static_cast<int64_t*>(nodus_headless_module_object_field(canvas,0,fields[i],&count,&type));
            if (!columns[i] || count != routes.size() || !type || std::string_view(type) != "int64")
                throw std::runtime_error("Invalid RestRoute table column");
        }
        for (std::size_t i=0; i<routes.size(); ++i) {
            const auto& r = routes[i];
            columns[0][i]=r.ip; columns[1][i]=r.port; columns[2][i]=r.local; columns[3][i]=r.actions;
        }
        const int service = nodus_headless_bind_plugin_tool(canvas,0,rest_service_tool);
        if (service < 0) throw std::runtime_error("Cannot mount the RestRoute dispatch row");
        int index{};
        for (auto& [card,link] : cards) {
            if (!link.request_slots || !link.reply_slots) throw std::runtime_error("Missing RestRoute FIFO for "+card);
            const auto table = add_table(canvas,card);
            const auto row = nodus_headless_bind_plugin_tool(canvas,table,rest_card_tool);
            if (table < 0 || row < 0) throw std::runtime_error("Cannot mount Ethernet route orders for "+card);
            const auto suffix = std::to_string(index)+"_"+card.substr(card.rfind('/')+1,40);
            link.orders = "orders_"+suffix;
            link.results = "replies_"+suffix;
            const NodusHeadlessFifoConfig work{sizeof(RestOrder),link.request_slots,0,-1,2,0,0};
            const NodusHeadlessFifoConfig reply{sizeof(RestOrder),link.reply_slots,0,-1,2,0,0};
            wire(table,board_port(row,1),0,board_port(service,2*index),work);
            wire(0,board_port(service,2*index+1),table,board_port(row,2),reply);
            link.order_contact = nodus_headless_canvas_port_count(canvas);
            const auto input = nodus_headless_declare_canvas_port(canvas,link.orders.c_str(),1,1);
            link.reply_contact = nodus_headless_canvas_port_count(canvas);
            const auto output = nodus_headless_declare_canvas_port(canvas,link.results.c_str(),0,1);
            if (input < 0 || output < 0)
                throw std::runtime_error("Cannot expose Ethernet route queues for "+card);
            const auto root = nodus_headless_canvas_root_module(canvas);
            wire(root,input,table,board_port(row,0),work);
            wire(table,board_port(row,3),root,output,reply);
            ++index;
        }
    }

    // A board inside another machine wired straight to its card's order and reply ports on the RestRoute.
    void connect_board(NodusHeadlessGraph* parent, NodusHeadlessGraph* board_canvas, int table, int order_contact,
                       int reply_contact, const std::string& identity) const {
        const auto& card = cards.at(identity);
        if (!nodus_headless_row_canvas(parent,endpoint.holder,endpoint.row))
            throw std::runtime_error("Cannot reach the RestRoute card ports");
        direct_wire(board_canvas,table,order_contact,parent,endpoint.holder,board_port(endpoint.row,card.order_contact),
                    {int32_t(sizeof(RestOrder)),card.request_slots,0,-1,2,0,0},identity+" orders");
        direct_wire(parent,endpoint.holder,board_port(endpoint.row,card.reply_contact),board_canvas,table,reply_contact,
                    {int32_t(sizeof(RestOrder)),card.reply_slots,0,-1,2,0,0},identity+" replies");
    }

    void connect_card(NodusHeadlessGraph* parent, const BlueprintMachine::Endpoint& device,
                       const std::string& identity, int order, int reply) const {
        const auto& card = cards.at(identity);
        if (!nodus_headless_row_canvas(parent,device.holder,device.row) ||
            !nodus_headless_row_canvas(parent,endpoint.holder,endpoint.row))
            throw std::runtime_error("Cannot expose the child canvas REST contacts");
        const auto connect = [parent](const GP_CanvasEdgeDesc& desc, int slots) {
            const auto edge = nodus_headless_add_edge(parent,&desc,0);
            const NodusHeadlessFifoConfig fifo{sizeof(RestOrder),slots,0,-1,2,0,0};
            if (edge < 0 || !nodus_headless_configure_edge_fifo(parent,edge,&fifo))
                throw std::runtime_error("Cannot connect the board to its RJ45 work-order FIFOs");
        };
        connect({device.holder,board_port(device.row,order),endpoint.holder,board_port(endpoint.row,card.order_contact)},
                card.request_slots);
        connect({endpoint.holder,board_port(endpoint.row,card.reply_contact),device.holder,board_port(device.row,reply)},
                card.reply_slots);
    }

    ~RestRouteService() {
        auto& registry = tool_registry_global();
        if (service_registered) registry.unregister_tool(rest_service_tool);
        if (card_registered) registry.unregister_tool(rest_card_tool);
    }

    std::optional<RestOrder> query(std::string_view card, int64_t ip, int64_t port) {
        const auto found = cards.find(card);
        if (found == cards.end()) return std::nullopt;
        // The order rides the house tick; replies are matched by correlation and the route remembered.
        while (const auto answer = receive(found->second)) {
            const auto asked = in_flight.find((*answer)[0]);
            if (asked == in_flight.end()) continue;
            known[asked->second] = *answer;
            in_flight.erase(asked);
        }
        const auto key = std::tuple{std::string(card),ip,port};
        if (std::ranges::none_of(in_flight,[&](const auto& entry) { return entry.second == key; })) {
            const RestOrder order{++sequence,ip,port};
            send(found->second,order);
            in_flight.emplace(order[0],key);
        }
        const auto route = known.find(key);
        return route == known.end() ? std::nullopt : std::optional<RestOrder>(route->second);
    }
    std::map<int64_t,std::tuple<std::string,int64_t,int64_t>> in_flight;
    std::map<std::tuple<std::string,int64_t,int64_t>,RestOrder> known;

    // `frame` is the house's own tick for one frame; the replies arrive on it.
    void verify(std::ostream& receipt, const std::function<void()>& frame) {
        std::vector<std::pair<const Card*,RestOrder>> expected;
        std::size_t route{};
        for (const auto& [_,card] : cards) {
            const auto& dest = routes[route++%routes.size()];
            const auto id = ++sequence;
            send(card,{id,dest.ip,dest.port});
            expected.push_back({&card,{id,dest.local,dest.actions}});
        }
        for (int turn=0; turn<24 && !expected.empty(); ++turn) {
            frame();
            std::erase_if(expected,[&](const auto& item) {
                const auto answer = receive(*item.first);
                if (answer && *answer != item.second) throw std::runtime_error("Wrong RestRoute reply on Ethernet card");
                return answer.has_value();
            });
        }
        if (!expected.empty() || query(cards.begin()->first,0,0).value()[1] != 0)
            throw std::runtime_error("Ethernet route work-order verification failed");
        receipt << "Coax RestRoute " << identity << ", " << cards.size()
                << " Ethernet cards with request/reply FIFOs, " << routes.size() << " addresses; concurrent replies and misses verified\n";
    }

private:
    struct Card {
        int request_slots{}, reply_slots{};
        int order_contact{-1}, reply_contact{-1};
        std::string orders, results;
    };
    struct Route { int64_t ip{},port{},local{},actions{}; };
    std::string identity,topology,library;
    std::map<std::string,Card,std::less<>> cards;
    std::vector<Route> routes;
    std::unique_ptr<SDL_SharedObject,decltype(&SDL_UnloadObject)> native{nullptr,SDL_UnloadObject};
    NodusHeadlessGraph* canvas{};
    BlueprintMachine::Endpoint endpoint;
    int64_t sequence{};
    bool card_registered{},service_registered{};

    void wire(int source,int output,int destination,int input,const NodusHeadlessFifoConfig& config) {
        const GP_CanvasEdgeDesc edge{source,output,destination,input};
        const auto index = nodus_headless_add_edge(canvas,&edge,0);
        if (index < 0 || !nodus_headless_configure_edge_fifo(canvas,index,&config))
            throw std::runtime_error("Cannot wire a RestRoute work-order edge");
    }
    void send(const Card& card,const RestOrder& order) {
        if (!nodus_headless_canvas_port_publish(canvas,card.orders.c_str(),&order,sizeof(order)))
            throw std::runtime_error("Ethernet route request FIFO is full");
    }
    std::optional<RestOrder> receive(const Card& card) {
        RestOrder answer{};
        std::size_t bytes{};
        if (!nodus_headless_canvas_port_consume(canvas,card.results.c_str(),&answer,sizeof(answer),&bytes))
            return std::nullopt;
        if (bytes != sizeof(answer)) throw std::runtime_error("Invalid Ethernet route reply size");
        return answer;
    }
};

constexpr char light_tool[] = "nodus.studio.light";
// The time step a board's timing card wrote on this turn (the card skips the board on any turn it does not grant).
double table_step(const ToolStackContext& context) {
    if (!context.object) return 0.;
    std::uint64_t count{};
    const char* storage{};
    const auto* dt=static_cast<const double*>(context.object->field(context.object->host,"dt",&count,&storage));
    return dt && count && storage && std::string_view(storage)=="float64" && std::isfinite(*dt) ? *dt : 0.;
}

constexpr char light_schema[] = "nodus.table-class.v1\nclass Light\nfield dt float64 1\n"
    "field adjustments float64 8\nfield phase float64 1\nfield temperature float64 48\n"
    "field optical_load float64 1\nfield hull float64 3\nfield hold int64 1\n"
    "field jobs int64 1\nfield route int64 1\nfield light_limit int64 1\nfield exposure_limit int64 1\n";
constexpr std::array light_scene_limits{16,32,64,100,LightBudget::max_sources};
constexpr std::array light_exposure_limits{1,4,8,16,32,64,100};
constexpr char light_panel_tool[] = "nodus.studio.light.panel";
constexpr char light_panel_schema[] = "nodus.table-class.v1\nclass LightPanel\nfield dt float64 1\nfield position float64 8\n";
enum LightAdjustment { light_rate_slot,light_heat,light_cooling,light_diffusion,light_contrast,
                       light_gain,light_hull,light_refresh,light_adjustments };
constexpr std::array<std::string_view,light_adjustments> light_adjustment_names{
    "rate","heat","cooling","diffusion","contrast","gain","hull","refresh"};
using LightControls = std::array<double,light_adjustments>;
using LightAutomationLanes = std::array<double,16>;
using LightFirmware = void (*)(const double*, double*);
enum SourceControl { source_select, source_adjust, source_falloff, source_priority, source_group, source_all };
constexpr std::array source_control_names{
    "source_select","source_adjust","source_falloff","source_priority","source_group","source_all"};
struct LightPanelSample {
    LightControls chamber{};
    int64_t command{-1}, steps{};
};

struct LightCircuit {
    NodusHeadlessGraph* canvas{};
    int table{-1}, row{-1};
    bool registered{};
    uint64_t pending{};
    std::uint32_t map_seed{}, observed_seed{};
    double seed_elapsed{};
    std::vector<std::string> thermal_inputs;
    std::unique_ptr<SDL_SharedObject,decltype(&SDL_UnloadObject)> library{nullptr,SDL_UnloadObject};
    LightFirmware thermal{};
    std::array<std::size_t,7> input_slots{};
    std::optional<RestOrder> order, reply;
    int64_t route_sequence{}, ethernet_address{};
    std::optional<LightControls> panel_sample;
    using Source = std::pair<std::string,std::string>;
    std::vector<Source> sources;
    std::array<std::vector<std::string>,2> source_lists;

    ~LightCircuit() {
        if (pending) nodus_tensor_destroy(pending);
        if (registered) tool_registry_global().unregister_tool(light_tool);
    }

    template<class T> T* columns(const char* field, std::size_t n = 1) const {
        uint64_t count{};
        const char* type{};
        auto* data = nodus_headless_module_object_field(canvas,table,field,&count,&type);
        const std::string_view expected = std::is_same_v<T,double> ? "float64" : "int64";
        if (!data || count != n || !type || type != expected)
            throw std::runtime_error("Invalid Light board field " + std::string(field));
        return static_cast<T*>(data);
    }

    double* settings() const { return columns<double>("adjustments",light_adjustments); }
    double* mixer() const { return columns<double>("source_mix",3*sources.size()); }
    int64_t* selection() const { return columns<int64_t>("source_selection",5); }

    void source_control(int64_t command, int64_t steps) {
        if (sources.empty()) return;
        auto* state = selection();
        auto& index = state[0];
        auto& grouped = state[1];
        auto& priority = state[2];
        auto& all = state[3];
        if (command == source_priority) priority = !priority;
        else if (command == source_all) all = !all;
        else if (command == source_group) {
            grouped = !grouped;
            index = 0;
        } else if (command == source_select) {
            const auto count = static_cast<int64_t>(source_lists[grouped].size());
            index = ((index+steps)%count + count)%count;
        } else if (command == source_adjust || command == source_falloff) {
            const auto& selected = source_lists[grouped].at(index);
            auto* values = mixer();
            for (std::size_t i=0; i<sources.size(); ++i) {
                if (!all && (grouped ? sources[i].second : sources[i].first) != selected) continue;
                auto* mix = values + 3*i;
                if (command == source_falloff) mix[2] = std::clamp(mix[2]+.1*steps,0.,6.);
                else if (priority) mix[1] = std::clamp(mix[1]+steps,-10.,10.);
                else mix[0] = std::clamp(mix[0]+.05*steps,0.,4.);
            }
        } else return;
        ++state[4];
    }

    void step(double seconds, bool activity) {
        const auto dt = std::clamp(seconds,0.,1./60.);
        auto& load = *columns<double>("optical_load");
        if (activity) {
            load = std::min(1., load+.24);
            ++*columns<int64_t>("jobs");
        }
        const auto* setting = settings();
        const auto period = setting[light_refresh];
        if (dt == 0. && seed_elapsed < period) return;
        const auto expanded = thermal_inputs.size() == input_slots.size();
        load *= std::exp(-dt/6.);
        if ((seed_elapsed += dt) >= period) {
            seed_elapsed = 0.;
            auto seed = observed_seed;
            auto* hull = columns<double>("hull",3);
            for (int i = 0; i < 3; ++i) {
                seed = seed*1664525u+1013904223u;
                hull[i] = 6.283185307179586*(seed >> 8)/16777216.;
            }
        }
        auto& phase = *columns<double>("phase");
        if (!*columns<int64_t>("hold")) phase = std::fmod(phase+dt*setting[light_rate_slot],6.283185307179586);
        auto* previous = columns<double>("temperature",48);
        std::array<double,48> next{};
        for (int ring=0; ring<3; ++ring) for (int sector=0; sector<16; ++sector) {
            const auto i = ring*16+sector;
            const double neighbors = .25*(previous[ring*16+(sector+15)%16]+previous[ring*16+(sector+1)%16]+
                                          previous[std::max(0,ring-1)*16+sector]+previous[std::min(2,ring+1)*16+sector]);
            const double spot = .5+.5*std::cos(sector*.392699081698724-phase);
            const auto hotspot = .975 + setting[light_contrast]*(.55+.85*spot-.975);
            const double values[]{previous[i],neighbors,(170.+540.*load)*hotspot*setting[light_heat],
                                  ring*.5,dt,setting[light_diffusion],setting[light_cooling]};
            std::array<double,7> inputs{};
            for (std::size_t k = 0; k < (expanded ? 7u : 5u); ++k) inputs[input_slots[k]] = values[k];
            thermal(inputs.data(),&next[i]);
        }
        std::copy(next.begin(),next.end(),previous);
    }
};

class LightChip final : public ITool {
public:
    explicit LightChip(LightCircuit& board) : board_(board) {}
    const char* id_cstr() const noexcept override { return light_tool; }
    const char* name_cstr() const noexcept override { return "Light"; }
    void initialize(const ToolInitContext&) override {}
    void shutdown() override {}
    void tick(double,HostAPI&) override {}
    void render(RenderContext&) override {}
    int32_t row_port_count() const override { return 8; }
    ToolRowPort row_port(int32_t i) const override {
        switch (i) {
        case 0: return {ToolPortKind::Argument,0.f,.5f,"ray_in",8};
        case 1: return {ToolPortKind::Return,1.f,.5f,"ray_work",8};
        case 2: return {ToolPortKind::Return,1.f,.75f,"route_order",sizeof(RestOrder)};
        case 3: return {ToolPortKind::Argument,0.f,.75f,"route_reply",sizeof(RestOrder)};
        case 4: return {ToolPortKind::Argument,0.f,.25f,"controls",sizeof(LightPanelSample)};
        case 5: return {ToolPortKind::Argument,0.f,.25f,"rate",sizeof(double)};
        case 6: return {ToolPortKind::Argument,0.f,.25f,"hold",sizeof(uint8_t)};
        default: return {ToolPortKind::Argument,0.f,.25f,"link",sizeof(uint8_t)};
        }
    }
    void execute_stack(ToolStackContext& context) override {
        bool sent{};
        if (context.row_ports) {
            const auto& port = *context.row_ports;
            std::size_t size{};
            if (!board_.pending) port.consume(port.host,0,&board_.pending,sizeof(board_.pending),&size);
            if (board_.pending && port.can_publish(port.host,1,1) &&
                port.publish(port.host,1,&board_.pending,sizeof(board_.pending))) {
                board_.pending = 0;
                sent = true;
            }
            if (board_.order && port.can_publish(port.host,2,1) &&
                port.publish(port.host,2,&*board_.order,sizeof(RestOrder))) board_.order.reset();
            RestOrder reply{};
            if (port.consume(port.host,3,&reply,sizeof(reply),&size) && size == sizeof(reply) &&
                reply[0] == board_.route_sequence) {
                *board_.columns<int64_t>("route") = reply[1];
                board_.reply = reply;
            }
            LightPanelSample sample{};
            if (port.consume(port.host,4,&sample,sizeof(sample),&size) && size == sizeof(sample)) {
                const auto& controls = sample.chamber;
                auto* settings = board_.settings();
                for (std::size_t i = 0; i < controls.size(); ++i)
                    if (!board_.panel_sample || (*board_.panel_sample)[i] != controls[i]) settings[i] = controls[i];
                board_.panel_sample = controls;
                if (sample.command >= 0) board_.source_control(sample.command,sample.steps);
            }
            double rate{};
            if (port.consume(port.host,5,&rate,sizeof(rate),&size) && size == sizeof(rate) && std::isfinite(rate))
                board_.settings()[light_rate_slot] = std::clamp(rate,.05,4.);
            uint8_t pressed{};
            if (port.consume(port.host,6,&pressed,sizeof(pressed),&size) && size == sizeof(pressed) && pressed) {
                auto& hold = *board_.columns<int64_t>("hold");
                hold = !hold;
            }
            if (port.consume(port.host,7,&pressed,sizeof(pressed),&size) && size == sizeof(pressed) && pressed) {
                board_.reply.reset();
                board_.order = RestOrder{++board_.route_sequence,board_.ethernet_address,80};
            }
        }
        board_.step(table_step(context),sent);
    }
private:
    LightCircuit& board_;
};

struct LightPanel {
    struct Adjustment { std::string name; double low{},high{},initial{},step{}; };
    std::string identity, chamber, library_path, entry;
    std::vector<std::string> inputs;
    std::vector<Adjustment> knobs;
    std::array<std::size_t,19> slots{};
    int fifo_slots{}, table{-1}, row{-1};
    bool registered{}, changed{true};
    LightAutomationLanes lanes{};
    NodusHeadlessGraph* canvas{};
    std::unique_ptr<SDL_SharedObject,decltype(&SDL_UnloadObject)> library{nullptr,SDL_UnloadObject};
    LightFirmware servo{};

    ~LightPanel() { if (registered) tool_registry_global().unregister_tool(light_panel_tool); }
    double* positions() const {
        uint64_t count{};
        const char* type{};
        auto* data = nodus_headless_module_object_field(canvas,table,"position",&count,&type);
        if (!data || !type || std::string_view(type) != "float64" || count != light_adjustments)
            throw std::runtime_error("Invalid Light Controls servo state");
        return static_cast<double*>(data);
    }
    double value(std::size_t i) const { return std::lerp(knobs[i].low,knobs[i].high,positions()[i]); }
    void step(double dt) {
        if (!dt || std::all_of(lanes.begin(),lanes.end(),[](double item) { return item == 0.; })) return;
        auto* position = positions();
        std::array<double,19> input{};
        input[slots[0]] = dt;
        for (std::size_t lane=0; lane<lanes.size(); ++lane) input[slots[lane+3]] = lanes[lane];
        for (std::size_t i=0; i<knobs.size(); ++i) {
            input[slots[1]] = double(i+1);
            input[slots[2]] = position[i];
            double next{};
            servo(input.data(),&next);
            next = std::clamp(next,0.,1.);
            changed = changed || next != position[i];
            position[i] = next;
        }
    }
};

class LightPanelChip final : public ITool {
public:
    explicit LightPanelChip(LightPanel& panel) : panel_(panel) {}
    const char* id_cstr() const noexcept override { return light_panel_tool; }
    const char* name_cstr() const noexcept override { return "Light Controls"; }
    void initialize(const ToolInitContext&) override {}
    void shutdown() override {}
    void tick(double,HostAPI&) override {}
    void render(RenderContext&) override {}
    int32_t row_port_count() const override { return 2 + light_adjustments + int(source_control_names.size()); }
    ToolRowPort row_port(int32_t i) const override {
        if (i == 0) return {ToolPortKind::Argument,0.f,.5f,"automation",sizeof(LightAutomationLanes)};
        if (i == 1) return {ToolPortKind::Return,1.f,.5f,"controls",sizeof(LightPanelSample)};
        if (i < 2 + light_adjustments)
            return {ToolPortKind::Argument,0.f,.5f,light_adjustment_names.at(i-2).data(),sizeof(double)};
        return {ToolPortKind::Argument,0.f,.5f,source_control_names.at(i-2-light_adjustments),sizeof(int64_t)};
    }
    void execute_stack(ToolStackContext& context) override {
        if (!context.row_ports) return;
        const auto& port = *context.row_ports;
        LightAutomationLanes lanes{};
        std::size_t size{};
        while (port.consume(port.host,0,lanes.data(),sizeof(lanes),&size)) {
            if (size == sizeof(lanes) &&
                std::all_of(lanes.begin(),lanes.end(),[](double v) { return std::isfinite(v); })) panel_.lanes = lanes;
        }
        for (int i = 0; i < light_adjustments; ++i) {
            double input{};
            if (port.consume(port.host,2+i,&input,sizeof(input),&size) && size == sizeof(input) && std::isfinite(input)) {
                panel_.positions()[i] = std::clamp(input,0.,1.);
                panel_.changed = true;
            }
        }
        panel_.step(table_step(context));
        if (!port.can_publish(port.host,1,1)) return;
        LightPanelSample sample;
        for (std::size_t i=0; i<source_control_names.size(); ++i) {
            if (port.consume(port.host,2+light_adjustments+int(i),&sample.steps,sizeof(sample.steps),&size) &&
                size == sizeof(sample.steps)) {
                sample.command = int64_t(i);
                break;
            }
        }
        if (!panel_.changed && sample.command < 0) return;
        for (std::size_t i=0; i<sample.chamber.size(); ++i) sample.chamber[i] = panel_.value(i);
        if (port.publish(port.host,1,&sample,sizeof(sample))) panel_.changed = false;
    }
private:
    LightPanel& panel_;
};

namespace {
uint8_t encode_display(double linear) {
    const double srgb = linear < .0031308 ? linear*12.92 : 1.055*std::pow(linear,1./2.4)-.055;
    return static_cast<uint8_t>(std::lround(255*srgb));
}
}

uint8_t studio_hdr_display_sample(float sample, double scale) {
    const double x = std::max(0., sample*scale);
    return encode_display(std::clamp((x*(2.51*x+.03))/(x*(2.43*x+.59)+.14),0.,1.));
}

namespace {
constexpr const char* hdr_tools[]{
    "nodus.studio.hdr", "nodus.studio.hdr.linear_monitor", "nodus.studio.hdr.hdr_monitor"};
constexpr const char* still_ports[]{"nodus.studio.still.order", "nodus.studio.still.receipt"};
constexpr char still_exec[] = "exec.studio.still";
constexpr char hdr_schema[] = "nodus.table-class.v1\nclass ExposureNormalizer\n"
    "field camera_ev float64 1\nfield trim_ev float64 1\nfield peak float64 1\n"
    "field scale float64 1\nfield manual int64 1\nfield capture int64 1\n";
constexpr int monitor_width = HdrMonitorFrame::width, monitor_height = HdrMonitorFrame::height;
constexpr int monitor_samples = monitor_width*monitor_height*3;

struct HdrCircuit {
    NodusHeadlessGraph* canvas{};
    std::array<int,3> tables{-1,-1,-1}, rows{-1,-1,-1};
    std::array<bool,3> registered{};
    std::array<HdrMonitorFrame,2> frames;
    std::array<uint64_t,2> pending{};
    std::array<bool,2> wired{};
    std::vector<float> preview;
    std::optional<HdrOutput> result;
    std::exception_ptr failure;
    bool full_output{};
    bool adjust{};
    std::function<std::unique_ptr<StudioStillJob>()> still_source;
    std::unique_ptr<StudioStillJob> still;
    std::array<bool,2> still_registered{};
    std::array<uint64_t,2> still_revisions{};
    uint64_t still_order{};
    bool still_normalizing{}, still_normalized{}, still_error{};

    ~HdrCircuit() {
        for (auto handle : pending) if (handle) nodus_tensor_destroy(handle);
        for (int i = 0; i < 3; ++i)
            if (registered[i]) tool_registry_global().unregister_tool(hdr_tools[i]);
        if (still_order) nodus_tensor_destroy(still_order);
        for (int i=0; i<2; ++i)
            if (still_registered[i]) tool_registry_global().unregister_tool(still_ports[i]);
    }
    void* field(const char* name, uint64_t count, std::string_view storage) const {
        uint64_t actual{};
        const char* type{};
        auto* ptr = nodus_headless_module_object_field(canvas,tables[0],name,&actual,&type);
        if (!ptr || actual != count || !type || type != storage)
            throw std::runtime_error("Invalid HDR board field " + std::string(name));
        return ptr;
    }
    double& scalar(const char* name) const { return *static_cast<double*>(field(name,1,"float64")); }
    int64_t& manual() const { return *static_cast<int64_t*>(field("manual",1,"int64")); }
    int64_t& capture() const { return *static_cast<int64_t*>(field("capture",1,"int64")); }
    double normalization() const {
        return std::exp2(scalar("camera_ev")+scalar("trim_ev"))/(manual() ? 1. : std::max(1.,scalar("peak")));
    }
    void publish_preview(int layer, double scale) {
        if (pending[layer]) nodus_tensor_destroy(std::exchange(pending[layer],0));
        std::vector<uint8_t> pixels(monitor_samples);
        std::transform(preview.begin(),preview.end(),pixels.begin(),[layer,scale](float sample) {
            return layer ? studio_hdr_display_sample(sample,scale) : encode_display(std::clamp(sample,0.f,1.f));
        });
        const uint64_t shape[]{monitor_height,monitor_width,3};
        pending[layer] = nodus_tensor_create(NODUS_DTYPE_U8,3,shape);
        if (!pending[layer] || nodus_tensor_write(pending[layer],0,pixels.data(),pixels.size()) != pixels.size())
            throw std::runtime_error("Cannot prepare HDR monitor frame");
    }
    void receive_image(uint64_t input) {
        NodusTensorDesc desc{};
        if (nodus_tensor_describe(input,&desc) != NODUS_OK || desc.dtype != NODUS_DTYPE_F32 ||
            desc.rank != 3 || desc.shape[2] != 3 || !desc.shape[0] || !desc.shape[1] ||
            desc.shape[0] > 16384 || desc.shape[1] > 16384 || desc.shape[0]*desc.shape[1] > 100'000'000)
            throw std::runtime_error("Invalid scene-linear RGB tensor at HDR input");
        const int height = int(desc.shape[0]), width = int(desc.shape[1]);
        const auto [thumb_width,thumb_height,left,top] = HdrMonitorFrame::fit(width,height);
        preview.assign(monitor_samples,0.f);
        std::vector<float> row(std::size_t(width)*3);
        const auto row_bytes = row.size()*sizeof(float);
        const auto read_row = [&](int y) {
            if (nodus_tensor_read(input,std::size_t(y)*row_bytes,row.data(),row_bytes) != row_bytes)
                throw std::runtime_error("Cannot read HDR input scanline");
        };
        auto& peak = scalar("peak");
        if (peak < 0.) {
            peak = 0.;
            for (int y = 0; y < height; ++y) {
                read_row(y);
                peak = std::max(peak,double(*std::max_element(row.begin(),row.end())));
            }
        }
        const double scale = normalization();
        if (full_output) result = HdrOutput{peak,scale};
        int preview_y = 0;
        for (int y = 0; y < height; ++y) {
            const auto next_preview_row = [&] { return (2*preview_y+1)*height/(2*thumb_height); };
            if (next_preview_row() != y) continue;
            read_row(y);
            while (preview_y < thumb_height && next_preview_row() == y) {
                for (int x = 0; x < thumb_width; ++x) {
                    const auto source = 3*((2*x+1)*width/(2*thumb_width));
                    const auto target = 3*((top+preview_y)*monitor_width+left+x);
                    std::copy_n(row.data()+source,3,preview.data()+target);
                }
                ++preview_y;
            }
        }
        scalar("scale") = scale;
        publish_preview(0,scale);
        publish_preview(1,scale);
        adjust = false;
    }

    void capture_tick(const ToolRowPortAccess& port) {
        if (!still_source) return;
        uint64_t token{};
        std::size_t bytes{};
        if (port.consume(port.host,4,&token,sizeof(token),&bytes)) {
            NodusTensorDesc desc{};
            std::array<char,StudioStillJob::success.size()> tail{};
            const bool okay = token && nodus_tensor_describe(token,&desc) == NODUS_OK &&
                desc.total_bytes >= tail.size() &&
                nodus_tensor_read(token,desc.total_bytes-tail.size(),tail.data(),tail.size()) == tail.size() &&
                std::string_view(tail.data(),tail.size()) == StudioStillJob::success;
            if (token) nodus_tensor_destroy(token);
            const bool delivered = okay && still_normalized;
            if (still) still->complete(delivered);
            still.reset();
            capture() = delivered ? 2 : -1;
        }
        if (port.consume(port.host,5,&token,sizeof(token),&bytes) && !still) {
            still = still_source();
            if (!still) return;
            still_order = tensor(NODUS_DTYPE_U8,still->request());
            still_normalizing = still_normalized = still_error = false;
            capture() = 1;
        }
        if (!still) return;
        if (still_order && port.can_publish(port.host,3,1) &&
            port.publish(port.host,3,&still_order,sizeof(still_order))) still_order = 0;
        if (still_error || still_normalized) return;
        try {
            if (!still_normalizing) {
                const auto input = still->preview();
                if (!input) return;
                const uint64_t shape[]{monitor_height,monitor_width,3};
                const auto handle = nodus_tensor_create(NODUS_DTYPE_F32,3,shape);
                struct Image { uint64_t id; ~Image() { if (id) nodus_tensor_destroy(id); } } image{handle};
                const auto size = input->pixels.size()*sizeof(float);
                if (!handle || nodus_tensor_write(handle,0,input->pixels.data(),size) != size)
                    throw std::runtime_error("Cannot receive still preview on the HDR board");
                scalar("camera_ev") = input->exposure;
                scalar("peak") = input->peak;
                still_revisions = {frames[0].revision,frames[1].revision};
                receive_image(handle);
                still_normalizing = true;
            } else if (frames[0].revision > still_revisions[0] && frames[1].revision > still_revisions[1]) {
                still->normalized({scalar("peak"),scalar("scale")},frames[0].revision,frames[1].revision);
                still_normalized = true;
            }
        } catch (const std::exception& error) {
            std::fprintf(stderr,"HDR machine capture: %s\n",error.what());
            still_error = true;
        }
    }
};

class StillExecPort final : public ITool {
public:
    explicit StillExecPort(int port) : port_(port) {}
    ~StillExecPort() override { shutdown(); }
    const char* id_cstr() const noexcept override { return still_ports[port_]; }
    const char* name_cstr() const noexcept override { return id_cstr(); }
    void initialize(const ToolInitContext&) override {}
    void shutdown() override { if (pending_) nodus_tensor_destroy(std::exchange(pending_,0)); }
    void tick(double,HostAPI&) override {}
    void render(RenderContext&) override {}
    int32_t row_port_count() const override { return 1; }
    ToolRowPort row_port(int32_t) const override {
        return {port_ ? ToolPortKind::Return : ToolPortKind::Argument,float(port_),.5f,
                port_ ? "receipt" : "order",8};
    }
    void execute_stack(ToolStackContext& context) override {
        if (!context.row_ports || !context.stack.raw) return;
        const auto& cable = *context.row_ports;
        if (!port_) {
            shutdown();
            std::size_t bytes{};
            if (cable.consume(cable.host,0,&pending_,sizeof(pending_),&bytes))
                context.succeeded = bytes == sizeof(pending_) &&
                    raw_stack_push_abstract_tensor(*context.stack.raw,{pending_});
        } else {
            if (!pending_) {
                nodus::tensors::AbstractTensorHandle handle{};
                if (raw_stack_pop_abstract_tensor(*context.stack.raw,handle)) pending_ = handle.id;
            }
            if (pending_ && cable.can_publish(cable.host,0,1) &&
                cable.publish(cable.host,0,&pending_,sizeof(pending_))) pending_ = 0;
        }
    }
private:
    int port_;
    uint64_t pending_{};
};

class HdrChip final : public ITool {
public:
    HdrChip(HdrCircuit& board, int chip) : board_(board), chip_(chip) {}
    const char* id_cstr() const noexcept override { return hdr_tools[chip_]; }
    const char* name_cstr() const noexcept override { return id_cstr(); }
    void initialize(const ToolInitContext&) override {}
    void shutdown() override {}
    void tick(double,HostAPI&) override {}
    void render(RenderContext&) override {}
    int32_t row_port_count() const override { return chip_ ? 1 : board_.still_source ? 6 : 3; }
    ToolRowPort row_port(int32_t i) const override {
        if (!i) return {ToolPortKind::Argument,0.f,.5f,chip_ ? "image" : "linear",8};
        if (i == 3) return {ToolPortKind::Return,1.f,.9f,"still order",8};
        if (i >= 4) return {ToolPortKind::Argument,0.f,i == 4 ? .25f : .75f,
                            i == 4 ? "still receipt" : "capture",8};
        return {ToolPortKind::Return,1.f,i == 1 ? .25f : .75f,i == 1 ? "accumulator" : "hdr",8};
    }
    void execute_stack(ToolStackContext& context) override {
        if (!context.row_ports || board_.failure) return;
        const auto& port = *context.row_ports;
        struct Input {
            uint64_t handle{};
            ~Input() { if (handle) nodus_tensor_destroy(handle); }
        } input;
        try {
            std::size_t bytes{};
            if (port.consume(port.host,0,&input.handle,sizeof(input.handle),&bytes)) {
                if (bytes != sizeof(input.handle) || !input.handle)
                    throw std::runtime_error("Invalid HDR optical frame handle");
                if (!chip_) board_.receive_image(input.handle);
                else {
                    NodusTensorDesc desc{};
                    if (nodus_tensor_describe(input.handle,&desc) != NODUS_OK || desc.dtype != NODUS_DTYPE_U8 ||
                        desc.rank != 3 || desc.shape[0] != monitor_height || desc.shape[1] != monitor_width ||
                        desc.shape[2] != 3)
                        throw std::runtime_error("HDR monitor received an invalid RGB frame");
                    auto& frame = board_.frames[chip_-1];
                    frame.pixels.resize(monitor_samples);
                    if (nodus_tensor_read(input.handle,0,frame.pixels.data(),frame.pixels.size()) != frame.pixels.size())
                        throw std::runtime_error("Cannot read HDR monitor input");
                    ++frame.revision;
                }
            }
            if (chip_) return;
            try { board_.capture_tick(port); }
            catch (const std::exception& error) {
                std::fprintf(stderr,"HDR machine capture: %s\n",error.what());
                board_.still.reset();
                board_.capture() = -1;
            }
            if (std::exchange(board_.adjust,false) && !board_.preview.empty()) {
                const auto scale = board_.normalization();
                board_.scalar("scale") = scale;
                board_.publish_preview(1,scale);
            }
            for (int layer = 0; layer < 2; ++layer) {
                auto& pending = board_.pending[layer];
                if (pending && port.can_publish(port.host,layer+1,1) &&
                    port.publish(port.host,layer+1,&pending,sizeof(pending))) pending = 0;
            }
        } catch (...) {
            board_.failure = std::current_exception();
            context.succeeded = false;
        }
    }
private:
    HdrCircuit& board_;
    int chip_;
};
} // namespace

class ComputeRack {
public:
    void record(const std::string& key, std::istream& row);
    void boot(NodusHeadlessGraph* parent, const std::filesystem::path& folder, BlueprintMachine::Endpoint& endpoint);
    // `frame` runs the house's own tick for one frame of dt seconds; the checks read the replies after it.
    void verify(const std::function<void(double)>& frame, std::ostream& receipt);
    MapMachine::PhongJobFactory phong_worker;
    std::function<std::unique_ptr<StudioStillJob>()> still_source;
    // Fits a board's timing card on its table, before its chip, fed by its room's clock: returns the card's tool id.
    std::function<std::string(const std::string& identity,NodusHeadlessGraph* canvas,int table)> fit_card;
    // A render timing card is fitted on the Phong board: the map machine wires the frame requests through it.
    bool frame_timing{};
    int phong_cable() const;
    std::string render_cable;
    bool has_cable(const std::string& plug) const { return service_fibers.contains(plug); }
    bool cable_seated(const std::string& plug) const;
    bool seat_cable(const std::string& plug, bool seated);
    bool submit_phong(std::string_view adapter, const std::array<double,4>& frame, std::mutex& scene_access,
                      const std::atomic<std::uint64_t>& finished, bool wait = true);
    void store_phong_input(std::uint64_t address, std::span<const std::byte> data);
    PhongCircuit* phong() const { return phong_board.get(); }
    std::size_t phong_view_values{};   // the house's largest view signal, from the Player Camera
    LightCircuit* light() const { return light_board.get(); }
    LightPanel* light_controls() const { return light_panel.get(); }
    HdrCircuit* hdr() const { return hdr_board.get(); }
    nodus::gpu::TensorStateLibraryTool& fabric_library() { return session->library(); }
    void register_fabric_card(std::uint64_t address, const std::string& id,
                              const std::string& library,const std::string& entry) {
        nodus::gpu::FabricSpringProducts products;
        products.llvm_dll = library;
        products.llvm_entry = entry;
        if (!session->register_fabric_spring(products,id,"cpu",address,4000))
            throw std::runtime_error("Cannot register the curtain's fabric firmware");
    }
    std::optional<HdrOutput> hdr_latest;
    std::uint64_t generation() const { return phong_board ? phong_board->generation.load(std::memory_order_acquire) : 0; }
    bool order_in_flight() const {
        if (!phong_board) return false;
        const auto* finished = phong_board->finished.load(std::memory_order_acquire);
        return finished && finished->load(std::memory_order_acquire) <
                           phong_board->generation.load(std::memory_order_acquire);
    }
    bool phong_ordered() const {
        return !phong_board || phong_board->issued.load(std::memory_order_acquire) >=
                               phong_board->requested.load(std::memory_order_acquire);
    }
    HdrOutput hdr_frame(NodusHeadlessGraph* root, const std::vector<float>& samples,
                        int width, int height, double ev, std::optional<float> peak);
    bool queue_image(std::uint64_t image, bool ethernet);
    void service_images(std::string_view adapter, std::mutex& scene_access, const std::atomic<std::uint64_t>& finished);
    std::string phong_ethernet, phong_ip;
    int phong_loopback{};
    std::string light_ethernet, light_ip, light_library, light_entry;
    int light_loopback{};

private:
    struct Link { std::string from, to; int slots{}; std::string output, input, plug; };
    struct ServiceFiber { GP_CanvasEdgeDesc edge; int slots; };
    std::map<std::string,ServiceFiber> service_fibers;
    std::string placement, cpu_library, spring_shader, ray_shader;
    std::map<std::string, std::string> boards;
    std::map<std::string, int> gpu_devices;
    int order_ports{};
    std::vector<Link> links;
    std::optional<Link> phong_work;
    std::array<int,10> phong_glyphs{};
    std::unique_ptr<PhongCircuit> phong_board;
    std::unique_ptr<LightCircuit> light_board;
    std::unique_ptr<LightPanel> light_panel;
    std::unique_ptr<HdrCircuit> hdr_board;
    std::optional<std::array<Vec,3>> light_sample;
    std::unique_ptr<nodus::gpu::KernelLibrarySession> session;
    NodusHeadlessGraph* canvas{};
    bool phong_connected{};
    bool light_connected{};
    std::optional<GP_CanvasEdgeDesc> phong_fiber;
    std::vector<std::size_t> phong_devices;
    std::optional<std::size_t> phong_device;
    void bind_phong_device(std::string_view adapter);
};

void ComputeRack::record(const std::string& key, std::istream& row) {
    if (key == "map_compute_rack") row >> std::quoted(placement);
    else if (key == "map_compute_board") {
        std::string board, tool;
        row >> std::quoted(board) >> std::quoted(tool);
        if (!boards.emplace(board, tool).second) throw std::runtime_error("Duplicate compute board");
    } else if (key == "map_compute_worker") {
        std::string board;
        int device{-1};
        row >> std::quoted(board) >> device;
        if (device < 0 || !gpu_devices.emplace(board,device).second)
            throw std::runtime_error("Invalid GPU worker board target");
    } else if (key == "map_compute_orders") {
        row >> order_ports;
        if (order_ports < 2 || order_ports > 32) throw std::runtime_error("Invalid compute work-order port count");
    } else if (key == "map_compute_link" || key == "map_compute_fiber") {
        auto& link = links.emplace_back();
        row >> std::quoted(link.from) >> std::quoted(link.to) >> link.slots;
        if (key == "map_compute_fiber") {
            row >> std::quoted(link.output) >> std::quoted(link.input);
            if (row && !row.eof()) row >> std::ws;
            if (row && !row.eof()) row >> std::quoted(link.plug);
        }
    } else if (key == "map_compute_spring") {
        row >> std::quoted(cpu_library) >> std::quoted(spring_shader);
    } else if (key == "map_compute_ray_bvh") {
        row >> std::quoted(ray_shader);
    } else if (key == "map_compute_phong_shader") {
        std::string obsolete;
        row >> std::quoted(obsolete);
    } else if (key == "map_compute_light") {
        light_board = std::make_unique<LightCircuit>();
        row >> std::quoted(light_ethernet) >> std::quoted(light_ip) >> light_loopback >> light_board->map_seed
            >> std::quoted(light_library) >> std::quoted(light_entry);
        std::string fields;
        std::getline(row,fields);
        std::istringstream input(fields);
        for (std::string name; input >> name;) light_board->thermal_inputs.push_back(name);
    } else if (key == "map_compute_light_panel") {
        light_panel = std::make_unique<LightPanel>();
        auto& panel = *light_panel;
        row >> std::quoted(panel.identity) >> std::quoted(panel.chamber) >> panel.fifo_slots
            >> std::quoted(panel.library_path) >> std::quoted(panel.entry);
        for (std::size_t i=0; i<panel.slots.size(); ++i) {
            panel.inputs.emplace_back();
            row >> panel.inputs.back();
        }
    } else if (key == "map_compute_light_adjustable" && light_panel) {
        auto& knob = light_panel->knobs.emplace_back();
        row >> std::quoted(knob.name) >> knob.low >> knob.high >> knob.initial >> knob.step;
    } else if (key == "map_compute_light_sample") {
        auto& sample = light_sample.emplace();
        for (auto& vertex : sample) for (auto& coordinate : vertex) row >> coordinate;
    } else if (key == "map_compute_phong_work") {
        auto& link = phong_work.emplace();
        row >> std::quoted(link.from) >> std::quoted(link.to) >> link.slots;
    } else if (key == "map_compute_phong_network") {
        row >> std::quoted(phong_ethernet) >> std::quoted(phong_ip) >> phong_loopback;
    } else if (key == "map_compute_phong_glyphs") {
        for (auto& glyph : phong_glyphs) row >> glyph;
    } else throw std::runtime_error("Unexpected compute rack record " + key);
}

bool ComputeRack::cable_seated(const std::string& plug) const {
    const auto& link = service_fibers.at(plug);
    return gp_canvas_find_edge(nodus_headless_canvas_context(canvas),&link.edge) >= 0;
}

bool ComputeRack::seat_cable(const std::string& plug, bool seated) {
    const auto& link = service_fibers.at(plug);
    const auto edge = gp_canvas_find_edge(nodus_headless_canvas_context(canvas),&link.edge);
    if (seated) {
        if (edge < 0) compute_wire(canvas,link.edge.a_module,link.edge.a_contact_idx,
                                    link.edge.b_module,link.edge.b_contact_idx,link.slots);
        return true;
    }
    if (edge < 0) return true;
    // Unaccepted tensor tickets still belong to this cable. Accepted work stays with the rack.
    uint64_t token{};
    std::size_t bytes{};
    while (nodus_headless_consume_edge_token(canvas,edge,&token,sizeof(token),&bytes)) {
        if (bytes == sizeof(token) && token) nodus_tensor_destroy(token);
    }
    return nodus_headless_remove_edge(canvas,edge) != 0;
}

int ComputeRack::phong_cable() const {
    if (!phong_fiber || !phong_worker || !canvas) return -1;
    const auto& cable = *phong_fiber;
    for (int i = 0, count = nodus_headless_get_edge_count(canvas); i < count; ++i) {
        GP_CanvasEdgeDesc edge{};
        int32_t type{};
        if (nodus_headless_get_edge(canvas,i,&edge,&type) && edge.a_module == cable.a_module &&
            edge.a_contact_idx == cable.a_contact_idx && edge.b_module == cable.b_module &&
            edge.b_contact_idx == cable.b_contact_idx) return i;
    }
    return -1;
}

void ComputeRack::store_phong_input(std::uint64_t address, std::span<const std::byte> data) {
    const auto value = tensor(NODUS_DTYPE_U8,data);
    try {
        library_request(session->library_row(), {2, MapMachine::phong_card, 1, address}, value);
    } catch (...) {
        nodus_tensor_destroy(value);
        throw;
    }
    nodus_tensor_destroy(value);
}

void ComputeRack::bind_phong_device(std::string_view adapter) {
    if (phong_device) return;
    auto& library = session->library();
    const auto matches = [&](std::size_t slot) {
        const auto name = library.device_name(slot);
        return !name.empty() && (adapter == name || adapter.starts_with(name+"/"));
    };
    const auto device = std::find_if(phong_devices.begin(),phong_devices.end(),matches);
    if (device == phong_devices.end() || *device >= 3 || std::any_of(device+1,phong_devices.end(),matches))
        throw std::runtime_error("The Phong graphics adapter does not match a unique placed GPU worker");
    constexpr uint64_t budget = 512ull << 20;
    std::array<uint64_t,12> card{1,MapMachine::phong_card,1,0,budget};
    card[5 + *device] = budget;
    const auto empty = tensor(NODUS_DTYPE_U64,std::array<uint64_t,1>{0});
    try {
        library_request(session->library_row(),card,empty);
    } catch (...) {
        nodus_tensor_destroy(empty);
        throw;
    }
    nodus_tensor_destroy(empty);

    const uint64_t image{};
    store_phong_input(MapMachine::phong_image,std::as_bytes(std::span(&image,1)));
    const std::array<double,4> frame{};
    store_phong_input(MapMachine::phong_frame,std::as_bytes(std::span(frame)));
    const uint64_t slime{};
    store_phong_input(MapMachine::phong_slime,std::as_bytes(std::span(&slime,1)));
    for (const auto screen : {MapMachine::projector_screen,MapMachine::lab_tv_screen}) {
        const VideoFrame none{};
        store_phong_input(MapMachine::phong_screens+std::uint64_t(screen),std::as_bytes(std::span(&none,1)));
    }
    if (phong_view_values) {
        const std::vector<double> empty_view(phong_view_values+1);
        for (std::uint64_t feed = 0; feed < 3; ++feed)
            store_phong_input(MapMachine::phong_view+feed,std::as_bytes(std::span(empty_view)));
        phong_board->view_values.store(phong_view_values,std::memory_order_release);
    }

    phong_device = *device;
    phong_board->program.store(phong_program,std::memory_order_release);
    phong_board->library.store(&library,std::memory_order_release);
    phong_board->device.store(*device+1,std::memory_order_release);
}

bool ComputeRack::submit_phong(std::string_view adapter, const std::array<double,4>& frame,
                               std::mutex&, const std::atomic<uint64_t>& finished, bool wait) {
    if (phong_cable() < 0) throw std::runtime_error("The Phong worker cable is disconnected");
    bind_phong_device(adapter);
    auto& board = *phong_board;
    board.finished.store(&finished,std::memory_order_release);
    // A request on the board's frame port; the board orders the render on its own tick.
    const auto edge = gp_canvas_find_edge(nodus_headless_canvas_context(canvas),&board.frame_in);
    const auto sequence = board.requested.load(std::memory_order_acquire)+1;
    const PhongRequest request{frame[0],frame[1],frame[2],frame[3],static_cast<double>(sequence)};
    NodusHeadlessPublishResult publication{};
    if (edge < 0 || !nodus_headless_publish_edge_token(canvas,edge,request.data(),sizeof(request),&publication) ||
        !publication.accepted) {
        if (wait) throw std::runtime_error("The Phong board refused the render request");
        return false;
    }
    board.requested.store(sequence,std::memory_order_release);
    return true;
}

bool ComputeRack::queue_image(std::uint64_t image, bool ethernet) {
    if (!phong_board || !image) return false;
    const auto edge = gp_canvas_find_edge(nodus_headless_canvas_context(canvas),&phong_board->image_in[ethernet]);
    NodusHeadlessPublishResult result{};
    if (edge < 0 || !nodus_headless_publish_edge_token(canvas,edge,&image,sizeof(image),&result) || !result.accepted)
        return false;
    phong_board->queued_images.fetch_add(1,std::memory_order_acq_rel);
    return true;
}

void ComputeRack::service_images(std::string_view adapter, std::mutex&,
                                 const std::atomic<std::uint64_t>& finished) {
    // Images are ordered by the board itself; this only seats the worker it orders on.
    if (!phong_board->queued_images.load(std::memory_order_acquire) || !phong_board->scalar("powered") ||
        phong_cable() < 0) return;
    bind_phong_device(adapter);
    phong_board->finished.store(&finished,std::memory_order_release);
}

void ComputeRack::boot(NodusHeadlessGraph* parent, const std::filesystem::path& folder, BlueprintMachine::Endpoint& endpoint) {
    using namespace nodus::gpu;
    auto& registry = tool_registry_global();
    session = std::make_unique<nodus::gpu::KernelLibrarySession>(registry);
    if (!*session || !session->register_volunteer_library())
        throw std::runtime_error("Cannot boot the state tensor library");
    std::vector<std::vector<std::string>> gpu_rows(session->library().device_count());
    std::string cpu_row;
    const auto install_shader = [&](const GpuShaderJobContract& shader) {
        if (!session->register_shader(shader) || !session->register_volunteer_rows(shader))
            throw std::runtime_error("Cannot install GPU worker firmware " + shader.id);
        for (std::size_t d = 0; d < gpu_rows.size(); ++d)
            gpu_rows[d].push_back("nodus.volunteer.work." + shader.id + ".vulkan." + std::to_string(d));
    };
    if (!cpu_library.empty()) {
        CpuLawSettings law;
        law.dll = packaged_file(folder, cpu_library).string();
        law.entry = "spring_network_step_batched__tick";
        law.batch = spring_batch;
        law.program_id = spring_program;
        if (!session->register_volunteer_cpu(law))
            throw std::runtime_error("Cannot install the compiled spring firmware in the CPU worker");
        cpu_row = "nodus.volunteer.work.cpu." + law.id;

        GpuShaderJobContract shader;
        shader.id = "nodus.shader.spring";
        shader.program_id = spring_program;
        shader.local_size_x = 64;
        shader.maximum_invocations = spring_batch;
        shader.spirv = read_spirv(packaged_file(folder, spring_shader));
        shader.minimum_binding_bytes.assign(27, sizeof(double) * spring_batch);
        shader.minimum_binding_bytes.back() = sizeof(uint32_t);
        shader.writable.assign(27, 0);
        shader.writable[24] = shader.writable[25] = 1;
        install_shader(shader);
    }
    if (!ray_shader.empty()) {
        GpuShaderJobContract ray;
        ray.id = "nodus.shader.spectral.coupled_t1";
        ray.program_id = ray_bvh_program;
        ray.spirv = read_spirv(packaged_file(folder, ray_shader));
        ray.local_size_x = 64;
        ray.maximum_invocations = 1;
        ray.writable = {0, 1, 1, 0, 0, 0, 0, 0, 0};
        for (const auto words : ray_bvh_words) ray.minimum_binding_bytes.push_back(words * sizeof(uint32_t));
        install_shader(ray);
    }
    if (phong_worker) {
        for (std::size_t device = 0; device < gpu_rows.size(); ++device) {
            if (!gpu_devices.empty() && std::none_of(gpu_devices.begin(),gpu_devices.end(),
                    [device](const auto& entry) { return static_cast<std::size_t>(entry.second)==device; })) continue;
            const auto id = "nodus.studio.phong.opengl." + std::to_string(device);
            auto& library = session->library();
            if (!session->register_gpu_work({id,"Studio Phong",ToolCaps::None,{},[this,&library,device] {
                    return ToolRegistry::Factory::result_type(
                        phong_worker(library,device).release(),[](ITool* job){delete job;});
                }},phong_program,device))
                throw std::runtime_error("Cannot install Studio Phong on the GPU worker");
            gpu_rows[device].push_back("nodus.volunteer.work."+id);
            phong_devices.push_back(device);
        }
    }
    std::map<std::string,std::uint64_t> worker_targets;
    std::vector<std::uint64_t> active_workers;
    if (order_ports) {
        std::set<std::uint64_t> placed_targets;
        for (const auto& [board, tool] : boards) {
            if (tool != "nodus.volunteer.work.cpu" && tool != "nodus.volunteer.work") continue;
            const auto target = tool == "nodus.volunteer.work.cpu" ? TensorStateLibraryTool::kCpuTarget :
                std::uint64_t(gpu_devices.at(board))+1;
            if (!placed_targets.insert(target).second)
                throw std::runtime_error("Two worker boards target the same processor");
            worker_targets.emplace(board,target);
            if (target == TensorStateLibraryTool::kCpuTarget || target <= gpu_rows.size())
                active_workers.push_back(target);
        }
        session->library().configure_worker_ports(active_workers);
    }
    canvas = add_canvas(parent, placement, empty_canvas, &endpoint);
    std::map<std::string, std::pair<int, int>> contacts;
    std::map<std::string, int> roles;
    for (const auto& [board, tool] : boards) {
        const int table = add_table(canvas, board);
        const auto hdr_tool = std::find(std::begin(hdr_tools),std::end(hdr_tools),tool);
        if (hdr_tool != std::end(hdr_tools)) {
            if (!hdr_board) hdr_board = std::make_unique<HdrCircuit>();
            auto& hdr = *hdr_board;
            const int chip = int(hdr_tool-std::begin(hdr_tools));
            if (table < 0 || hdr.tables[chip] >= 0)
                throw std::runtime_error("Duplicate or invalid exposure rack board");
            hdr.canvas = canvas;
            hdr.tables[chip] = table;
            if (!chip && registry.find(still_exec)) hdr.still_source = still_source;
            if (!chip && !nodus_headless_set_module_class(canvas,table,hdr_schema))
                throw std::runtime_error("Cannot install HDR Normalizer class");
            hdr.registered[chip] = registry.register_tool({hdr_tools[chip],hdr_tools[chip],ToolCaps::None,{},
                [&hdr,chip] { return ToolRegistry::Factory::result_type(
                    new HdrChip(hdr,chip),[](ITool* instance) { delete instance; }); }});
            hdr.rows[chip] = nodus_headless_bind_plugin_tool(canvas,table,hdr_tools[chip]);
            if (!hdr.registered[chip] || hdr.rows[chip] < 0)
                throw std::runtime_error("Cannot bind exposure rack firmware");
            if (!chip) {
                const auto input = nodus_headless_declare_canvas_port(canvas,"hdr_linear",1,1);
                if (input < 0) throw std::runtime_error("Cannot expose HDR scene-linear input");
                compute_wire(canvas,nodus_headless_canvas_root_module(canvas),input,table,board_port(hdr.rows[chip]),2);
                if (hdr.still_source) {
                    const int process = add_table(canvas,board+" > Still capture");
                    if (process < 0 || !nodus_headless_set_module_stack_contract(canvas,process,2))
                        throw std::runtime_error("Cannot install the HDR machine still table");
                    for (int index=0; index<2; ++index) {
                        hdr.still_registered[index] = registry.register_tool({still_ports[index],still_ports[index],ToolCaps::None,{},
                            [index] { return ToolRegistry::Factory::result_type(
                                new StillExecPort(index),[](ITool* tool) { delete tool; }); }});
                        if (!hdr.still_registered[index]) throw std::runtime_error("Cannot register the still table FIFO contacts");
                    }
                    const int order = nodus_headless_bind_plugin_tool(canvas,process,still_ports[0]);
                    const int exec = nodus_headless_bind_plugin_tool(canvas,process,still_exec);
                    const int reply = nodus_headless_bind_plugin_tool(canvas,process,still_ports[1]);
                    if (order < 0 || exec < 0 || reply < 0) throw std::runtime_error("Cannot bind the declared still exec row");
                    wire_control_input(canvas,table,hdr.rows[chip],5,"hdr_capture",sizeof(uint64_t));
                    compute_wire(canvas,table,board_port(hdr.rows[chip],3),process,board_port(order),2);
                    compute_wire(canvas,process,board_port(reply),table,board_port(hdr.rows[chip],4),2);
                }
            }
            contacts.emplace(board,std::pair{table,0});
            continue;
        }
        if (tool == light_panel_tool) {
            if (!light_panel || light_panel->identity != board || light_panel->knobs.size() != light_adjustments)
                throw std::runtime_error("Light Controls does not match its placed board");
            auto& panel = *light_panel;
            panel.canvas = canvas;
            panel.table = table;
            const auto path = packaged_file(folder,panel.library_path).u8string();
            panel.library.reset(SDL_LoadObject(reinterpret_cast<const char*>(path.c_str())));
            if (!panel.library) throw std::runtime_error(SDL_GetError());
            panel.servo = reinterpret_cast<LightFirmware>(SDL_LoadFunction(panel.library.get(),panel.entry.c_str()));
            std::vector<std::string> names{"dt","chan_position","position"};
            for (int i=1; i<=8; ++i) {
                const auto lane = "lane_"+std::to_string(i);
                names.push_back(lane+"_channel");
                names.push_back(lane+"_value");
            }
            for (std::size_t i=0; i<names.size(); ++i) {
                const auto found = std::find(panel.inputs.begin(),panel.inputs.end(),names[i]);
                if (found == panel.inputs.end()) throw std::runtime_error("Light Contacts servo firmware ABI changed");
                panel.slots[i] = std::size_t(found-panel.inputs.begin());
            }
            if (table < 0 || !panel.servo || !nodus_headless_set_module_class(canvas,table,light_panel_schema))
                throw std::runtime_error("Cannot install Light Controls' compiled servo board");
            auto* positions = panel.positions();
            for (std::size_t i=0; i<panel.knobs.size(); ++i) {
                const auto& knob = panel.knobs[i];
                if (knob.name != light_adjustment_names[i] || !(knob.low < knob.high) ||
                    knob.initial < knob.low || knob.initial > knob.high || !(knob.step > 0.))
                    throw std::runtime_error("Invalid Light Controls pin assignment or travel");
                positions[i] = (knob.initial-knob.low)/(knob.high-knob.low);
            }
            panel.registered = registry.register_tool({light_panel_tool,"Light Controls",ToolCaps::None,{},[&panel] {
                return ToolRegistry::Factory::result_type(new LightPanelChip(panel),[](ITool* tool){ delete tool; });
            }});
            if (!fit_card || nodus_headless_bind_plugin_tool(canvas,table,fit_card(board,canvas,table).c_str())<0)
                throw std::runtime_error("Cannot fit Light Controls' timing card");
            panel.row = nodus_headless_bind_plugin_tool(canvas,table,light_panel_tool);
            const auto automation = nodus_headless_declare_canvas_port(canvas,"light_automation",1,1);
            const GP_CanvasEdgeDesc wire{nodus_headless_canvas_root_module(canvas),automation,table,board_port(panel.row)};
            const NodusHeadlessFifoConfig fifo{sizeof(LightAutomationLanes),4,0,-1,2,0,0};
            const auto edge = automation >= 0 && panel.row >= 0 ? nodus_headless_add_edge(canvas,&wire,0) : -1;
            if (!panel.registered || edge < 0 || !nodus_headless_configure_edge_fifo(canvas,edge,&fifo))
                throw std::runtime_error("Cannot connect the placed Sony 9-pin automation input");
            for (int i = 0; i < light_adjustments; ++i)
                wire_control_input(canvas,table,panel.row,2+i,
                    ("light_panel_" + panel.knobs[i].name).c_str(),sizeof(double));
            for (std::size_t i = 0; i < source_control_names.size(); ++i)
                wire_control_input(canvas,table,panel.row,2+light_adjustments+int(i),
                    source_control_names[i],sizeof(int64_t));
            continue;
        }
        if (tool == light_tool) {
            if (!light_board || light_board->table >= 0) throw std::runtime_error("Missing Light firmware product");
            auto& light = *light_board;
            light.canvas = canvas;
            light.table = table;
            const auto path = packaged_file(folder,light_library).u8string();
            light.library.reset(SDL_LoadObject(reinterpret_cast<const char*>(path.c_str())));
            if (!light.library) throw std::runtime_error(SDL_GetError());
            light.thermal = reinterpret_cast<LightFirmware>(SDL_LoadFunction(light.library.get(),light_entry.c_str()));
            constexpr std::array<std::string_view,7> names{
                "temperature","neighbors","load","radius","dt","diffusion_gain","cooling_gain"};
            if (light.thermal_inputs.size() != 5 && light.thermal_inputs.size() != names.size())
                throw std::runtime_error("Invalid Light thermal ABI");
            for (std::size_t i = 0; i < light.thermal_inputs.size(); ++i) {
                const auto found = std::find(light.thermal_inputs.begin(),light.thermal_inputs.end(),names[i]);
                if (found == light.thermal_inputs.end()) throw std::runtime_error("Invalid Light thermal ABI");
                light.input_slots[i] = std::size_t(found-light.thermal_inputs.begin());
            }
            auto schema = std::string(light_schema);
            if (!light.sources.empty())
                schema += "field source_selection int64 5\nfield source_mix float64 " +
                    std::to_string(3*light.sources.size()) + "\n";
            if (table < 0 || !light.thermal || !nodus_headless_set_module_class(canvas,table,schema.c_str()))
                throw std::runtime_error("Cannot mount Light's thermal firmware");
            if (!light.sources.empty()) {
                auto* values = light.mixer();
                for (std::size_t i=0; i<light.sources.size(); ++i) {
                    values[3*i] = 1.;
                    values[3*i+1] = 0.;
                    values[3*i+2] = light.sources[i].first.starts_with("led-lens-") ? 6. : 2.;
                }
                std::fill_n(light.selection(),5,0);
            }
            unsigned a{},b{},c{},d{};
            if (std::sscanf(light_ip.c_str(),"%u.%u.%u.%u",&a,&b,&c,&d) != 4 || (a|b|c|d) > 255)
                throw std::runtime_error("Invalid Light Ethernet address");
            light.ethernet_address = (int64_t(a)<<24)|(int64_t(b)<<16)|(int64_t(c)<<8)|d;
            constexpr LightControls defaults{1.1,1.,1.,1.,1.,.025,1.,1.};
            std::copy(defaults.begin(),defaults.end(),light.settings());
            *light.columns<int64_t>("light_limit") = light_scene_limits.size()-1;
            *light.columns<int64_t>("exposure_limit") = light_exposure_limits.size()-1;
            std::fill_n(light.columns<double>("temperature",48),48,920.);
            light.observed_seed = light.map_seed;
            light.seed_elapsed = 1.;
            light.step(0.,false);
            light.registered = registry.register_tool({light_tool,"Light",ToolCaps::None,{},[&light] {
                return ToolRegistry::Factory::result_type(new LightChip(light),[](ITool* tool){ delete tool; });
            }});
            if (!fit_card || nodus_headless_bind_plugin_tool(canvas,table,fit_card(board,canvas,table).c_str())<0)
                throw std::runtime_error("Cannot fit Light's timing card");
            light.row = nodus_headless_bind_plugin_tool(canvas,table,light_tool);
            const auto input = nodus_headless_declare_canvas_port(canvas,"light_ray_in",1,1);
            if (!light.registered || light.row < 0 || input < 0)
                throw std::runtime_error("Cannot install Light");
            wire_control_input(canvas,table,light.row,5,"light_rate",sizeof(double));
            wire_control_input(canvas,table,light.row,6,"light_hold",sizeof(uint8_t));
            wire_control_input(canvas,table,light.row,7,"light_link",sizeof(uint8_t));
            const auto rack_root = nodus_headless_canvas_root_module(canvas);
            compute_wire(canvas,rack_root,input,table,board_port(light.row),4);
            contacts.emplace(board,std::pair{table,0});
            continue;
        }
        if (tool == phong_chips[1]) {
            phong_board = std::make_unique<PhongCircuit>();
            auto& phong = *phong_board;
            phong.canvas = canvas;
            phong.table = table;
            phong.glyphs = phong_glyphs;
            if (table < 0 || !nodus_headless_set_module_class(canvas,table,phong_schema))
                throw std::runtime_error("Cannot mount Phong stack table");
            phong.scalar("powered") = 1;
            phong.scalar("aa") = 2;
            phong.scalar("renderer") = static_cast<int64_t>(PhongRenderer::library);
            *phong.columns<double>("softness",1) = 1.;
            std::fill_n(phong.columns<double>("profile",6),6,-1.);
            int rows[4];
            for (int i = 0; i < 4; ++i) {
                auto* circuit = &phong;
                phong.installed[i] = registry.register_tool({phong_chips[i],phong_chips[i],ToolCaps::None,{},
                    [circuit,i] { return std::unique_ptr<ITool,std::function<void(ITool*)>>(
                        new PhongChip(*circuit,i),[](ITool* tool){ delete tool; }); }});
                rows[i] = nodus_headless_bind_plugin_tool(canvas,table,phong_chips[i]);
                if (!phong.installed[i] || rows[i] < 0)
                    throw std::runtime_error("Cannot bind the placed Phong circuit chip");
            }
            phong.work_row = rows[2];
            phong.scene_row = rows[0];
            for (const auto& [from,out,to,in] : {std::array{rows[0],2,rows[1],0},std::array{rows[1],1,rows[2],5}}) {
                const GP_CanvasEdgeDesc trace{table,board_port(from,out),table,board_port(to,in)};
                const NodusHeadlessFifoConfig config{8,4,0,nodus_headless_abstract_tensor_type_id(),2,16,0};
                const auto edge = nodus_headless_add_edge(canvas,&trace,0);
                if (edge < 0 || !nodus_headless_configure_edge_fifo(canvas,edge,&config) ||
                    !nodus_headless_set_edge_on_change(canvas,edge,1))
                    throw std::runtime_error("Cannot lay the Phong board traces");
            }
            for (int lane = 0; lane < 2; ++lane) {
                const auto name = lane == 0 ? "phong_image_2" : "phong_image_3";
                const auto contact = nodus_headless_declare_canvas_port(canvas,name,1,1);
                auto& wire = phong.image_in[lane];
                wire = {nodus_headless_canvas_root_module(canvas),contact,table,board_port(rows[2],lane+1)};
                const auto edge = contact < 0 ? -1 : nodus_headless_add_edge(canvas,&wire,0);
                const NodusHeadlessFifoConfig config{8,8,0,-1,2,0,0};
                if (edge < 0 || !nodus_headless_configure_edge_fifo(canvas,edge,&config))
                    throw std::runtime_error("Cannot wire the Phong image input");
            }
            {
                const auto contact = nodus_headless_declare_canvas_port(canvas,"phong_frame",1,1);
                if (contact < 0) throw std::runtime_error("Cannot wire the Phong frame request input");
                phong.frame_in = {nodus_headless_canvas_root_module(canvas),contact,table,board_port(rows[2],3)};
                // With a fitted render timing card the requests reach this port through the card, wired once its
                // law is loaded (MapMachine::boot_render_timing).
                if (!frame_timing) {
                    const auto edge = nodus_headless_add_edge(canvas,&phong.frame_in,0);
                    const NodusHeadlessFifoConfig config{sizeof(PhongRequest),4,0,-1,2,0,0};
                    if (edge < 0 || !nodus_headless_configure_edge_fifo(canvas,edge,&config))
                        throw std::runtime_error("Cannot wire the Phong frame request input");
                }
            }
            contacts.emplace(board,std::pair{table,0});
            continue;
        }
        const bool library = tool == "nodus.volunteer.library";
        const int input_count = library ? (order_ports ? order_ports+static_cast<int>(worker_targets.size()) :
                                           phong_work ? 3 : 2) : 1;
        std::vector<GP_CanvasModuleRowDesc> rows{{0, 0, input_count, 0, nullptr}};
        if (library) rows.push_back({1, 0, 0, 1, tool.c_str()});
        else if (tool == "nodus.volunteer.work.cpu") {
            if (!cpu_row.empty()) rows.push_back({1, 0, 0, 1, cpu_row.c_str()});
        } else if (tool == "nodus.volunteer.work") {
            if (order_ports) {
                const auto device = gpu_devices.at(board);
                if (static_cast<std::size_t>(device) < gpu_rows.size())
                    for (const auto& id : gpu_rows[device]) rows.push_back({1, 0, 0, 1, id.c_str()});
            } else {
                for (const auto& device : gpu_rows)
                    for (const auto& id : device) rows.push_back({1, 0, 0, 1, id.c_str()});
            }
        } else throw std::runtime_error("Unknown compute board tool " + tool);
        if (!library || !order_ports) rows.push_back({2, 0, 1, 0, nullptr});
        if (table < 0 || (library && !roles.emplace(tool, table).second) ||
            !nodus_headless_set_module_rows(canvas, table, rows.data(), static_cast<int>(rows.size())) ||
            !nodus_headless_set_module_stack_contract(canvas, table, 1))
            throw std::runtime_error("Cannot install compute board " + board);
        contacts.emplace(board, std::pair{table, input_count});
    }
    if (light_panel) {
        if (!light_board || light_panel->table < 0 || !contacts.contains(light_panel->chamber) ||
            contacts.at(light_panel->chamber).first != light_board->table || light_panel->fifo_slots < 1)
            throw std::runtime_error("Light Controls' DB-25 cable is missing its chamber");
        const GP_CanvasEdgeDesc wire{light_panel->table,board_port(light_panel->row,1),
                                      light_board->table,board_port(light_board->row,4)};
        const NodusHeadlessFifoConfig config{sizeof(LightPanelSample),light_panel->fifo_slots,0,-1,2,0,0};
        const auto cable = nodus_headless_add_edge(canvas,&wire,0);
        if (cable < 0 || !nodus_headless_configure_edge_fifo(canvas,cable,&config))
            throw std::runtime_error("Cannot connect Light's DB-25 control harness");
    }
    const auto fifo = [](int slots) {
        return NodusHeadlessFifoConfig{8, slots, 0, nodus_headless_abstract_tensor_type_id(), 2, 16, 0};
    };
    const int lib = roles.at("nodus.volunteer.library");
    if (phong_board)
        phong_fiber = GP_CanvasEdgeDesc{phong_board->table,board_port(phong_board->work_row),
                                       lib,order_ports ? 0 : 2};
    std::set<std::string> dispatch_fibers, return_fibers;
    for (const auto& link : links) {
        const auto [from, output] = contacts.at(link.from);
        const auto [to, inputs] = contacts.at(link.to);
        const auto wire = [&](int source_pin,int sink_pin) {
            compute_wire(canvas,from,source_pin,to,sink_pin,link.slots);
            if (!link.plug.empty() && !service_fibers.emplace(link.plug,ServiceFiber{{from,source_pin,to,sink_pin},link.slots}).second)
                throw std::runtime_error("One inventory plug names two compute fibers");
        };
        if (hdr_board && from == hdr_board->tables[0]) {
            auto& hdr = *hdr_board;
            const int layer = link.output == "accumulator" ? 0 : link.output == "hdr" ? 1 : -1;
            if (layer < 0 || hdr.wired[layer] || hdr.tables[layer+1] != to || link.input != "image")
                throw std::runtime_error("Invalid exposure rack monitor fiber");
            wire(board_port(hdr.rows[0],layer+1),board_port(hdr.rows[layer+1]));
            hdr.wired[layer] = true;
            continue;
        }
        if (order_ports) {
            const auto worker_label = [](std::uint64_t target) {
                return target == TensorStateLibraryTool::kCpuTarget ? std::string("cpu_0") : "gpu_"+std::to_string(target-1);
            };
            if (from == lib) {
                const auto target = worker_targets.at(link.to);
                if (link.output != worker_label(target)+"_work" || link.input != "work" ||
                    !dispatch_fibers.insert(link.to).second)
                    throw std::runtime_error("Invalid library-to-worker optical port");
                const auto port = std::find(active_workers.begin(),active_workers.end(),target);
                if (port != active_workers.end())
                    wire(board_port(1,2+static_cast<int>(port-active_workers.begin())),0);
            } else if (to == lib && worker_targets.contains(link.from)) {
                const auto worker = worker_targets.find(link.from);
                if (link.output != "completed" || link.input != worker_label(worker->second)+"_completed" ||
                    !return_fibers.insert(link.from).second)
                    throw std::runtime_error("Invalid worker-to-library optical port");
                wire(output,order_ports+static_cast<int>(std::distance(worker_targets.begin(),worker)));
            } else if (to == lib && phong_board && from == phong_board->table && link.output == "gpu_work" &&
                       link.input == "order_0" && !phong_connected) {
                wire(board_port(phong_board->work_row),0);
                render_cable = link.plug;
                phong_connected = true;
            } else if (to == lib && light_board && from == light_board->table && link.output == "ray_work" &&
                       link.input == "order_2" && !light_connected) {
                wire(board_port(light_board->row,1),2);
                light_connected = true;
            } else throw std::runtime_error("Unrecognized compute rack fiber");
            continue;
        }
        wire(output,inputs > 1 ? 1 : 0);
    }
    if (order_ports && (dispatch_fibers.size() != worker_targets.size() || return_fibers.size() != worker_targets.size()))
        throw std::runtime_error("A placed worker is missing its dispatch or return fiber");
    if (phong_work) {
        const auto [source, source_pins] = contacts.at(phong_work->from);
        const auto [target, target_pins] = contacts.at(phong_work->to);
        if (!phong_board || source != phong_board->table || target != lib)
            throw std::runtime_error("Phong job cable does not terminate at the tensor library");
        compute_wire(canvas,source,board_port(phong_board->work_row),target,2,phong_work->slots);
        phong_connected = true;
    }
    const auto buffering = fifo(4);
    if (cpu_row.empty() && std::all_of(gpu_rows.begin(),gpu_rows.end(),[](const auto& device) { return device.empty(); })) return;
    if (!nodus_headless_declare_input_port_ex(canvas, "work", lib, order_ports ? 1 : 0, &buffering))
        throw std::runtime_error("Cannot expose the state tensor library's work input");
    if (light_board && !light_connected) throw std::runtime_error("Missing Light to ray worker fiber");
    for (int i = 2; i < order_ports; ++i)
        if (!(light_connected && i == 2) &&
            !nodus_headless_declare_input_port_ex(canvas, ("order_"+std::to_string(i)).c_str(), lib, i, &buffering))
            throw std::runtime_error("Cannot expose the rack's optical work-order input");

    // The stock tensor mint lends the U64[8,10] containers used by the volunteer cycle.
    if (hdr_board && (!hdr_board->wired[0] || !hdr_board->wired[1]))
        throw std::runtime_error("Missing exposure rack monitor fibers");
    const auto source = std::filesystem::path(NODUS_REPO_ROOT) / "module_library/source/tools/tensor_mint.cpp";
    const auto plugins = folder / "compute/plugins";
    char mint_id[1024]{};
    if (!load_packaged_tool(plugins,"tensor_mint",mint_id,sizeof(mint_id)) &&
        !nodus_headless_build_plugin_source(source.string().c_str(), NODUS_REPO_ROOT, plugins.string().c_str(),
                                           mint_id, sizeof(mint_id)))
        throw std::runtime_error("Cannot build the stock tensor mint");
    const int mint = add_table(canvas, "Tensor mint");
    const GP_CanvasModuleRowDesc mint_rows[]{{0, 0, 6, 0, nullptr}, {1, 0, 0, 1, mint_id}};
    if (mint < 0 || !nodus_headless_set_module_rows(canvas, mint, mint_rows, 2) ||
        !nodus_headless_set_module_stack_contract(canvas, mint, 1))
        throw std::runtime_error("Cannot install the tensor mint");
    const auto library_board = std::find_if(boards.begin(), boards.end(), [](const auto& board) {
        return board.second == "nodus.volunteer.library";
    })->first;
    const auto join = [&](const std::string& pair) {
        char error[512]{};
        const int edge = nodus_headless_apply_port_pair(canvas, pair.c_str(), error, sizeof(error));
        if (edge < 0 || !nodus_headless_configure_edge_fifo(canvas, edge, &buffering))
            throw std::runtime_error("Cannot connect the tensor mint: " + std::string(error));
    };
    join("Tensor mint.1:blank0 > " + library_board + ".1:blank");
    join(library_board + ".1:spent > Tensor mint.1:returned");
    const NodusHeadlessFifoConfig scalar{4, 4, 1, -1, 2, 0, 0};
    const char* params[] = {"dtype", "d0", "d1", "d2", "d3", "depth"};
    const float settings[] = {14.f, 8.f, 10.f, 0.f, 0.f, 4.f};
    for (int k = 0; k < 6; ++k) {
        if (!nodus_headless_declare_input_port_ex(canvas, params[k], mint, k, &scalar) ||
            !nodus_headless_push_token(canvas, params[k], &settings[k], sizeof(float)))
            throw std::runtime_error("Cannot configure the tensor mint");
    }
}

HdrOutput ComputeRack::hdr_frame(NodusHeadlessGraph* root, const std::vector<float>& samples,
                                int width, int height, double ev, std::optional<float> peak) {
    auto& hdr = *hdr_board;
    if (samples.size() != std::size_t(width)*height*3) throw std::runtime_error("Incomplete scene-linear image");
    const uint64_t shape[]{uint64_t(height),uint64_t(width),3};
    auto handle = nodus_tensor_create(NODUS_DTYPE_F32,3,shape);
    const auto bytes = samples.size()*sizeof(float);
    if (!handle || nodus_tensor_write(handle,0,samples.data(),bytes) != bytes ||
        !nodus_headless_canvas_port_publish(canvas,"hdr_linear",&handle,sizeof(handle))) {
        if (handle) nodus_tensor_destroy(handle);
        throw std::runtime_error("Cannot send the Camera image to HDR");
    }
    hdr.scalar("camera_ev") = ev;
    hdr.scalar("peak") = peak.value_or(-1.f);
    // The board answers in a house tick; the tone map uses its latest answer, as an eye adapts.
    hdr.full_output = true;
    if (hdr.failure) std::rethrow_exception(hdr.failure);
    if (hdr.result) {
        hdr_latest = *std::exchange(hdr.result,std::nullopt);
        hdr.full_output = false;
    }
    if (hdr_latest) return *hdr_latest;
    const double measured = std::max<double>(peak.value_or(1.f),1e-6);
    return {measured,std::exp2(ev)/std::max(measured,1.)};
}

void ComputeRack::verify(const std::function<void(double)>& frame, std::ostream& receipt) {
    receipt << "Laboratory compute rack " << placement << ", placed boards " << boards.size()
            << (order_ports ? ", optical tensor FIFOs " : ", direct tensor FIFO cables ")
            << links.size()+bool(phong_work) << '\n';
    if (light_panel) {
        auto& panel = *light_panel;
        constexpr auto slot = light_gain;
        auto* position = panel.positions();
        const auto initial = position[slot];
        LightAutomationLanes lanes{};
        lanes[0] = slot+1;
        lanes[1] = 1.;
        if (!nodus_headless_canvas_port_publish(canvas,"light_automation",lanes.data(),sizeof(lanes)))
            throw std::runtime_error("Light Controls automation input refused a valid channel");
        for (int tick=0; tick<15; ++tick) frame(1./120.);
        if (position[slot] <= initial || position[slot] >= 1. ||
            std::abs(light_board->settings()[slot]-panel.value(slot)) > 1e-9)
            throw std::runtime_error("The compiled motor did not send its slewed position over Light's DB-25");
        receipt << "Light Controls servo channel " << slot+1 << " advanced " << position[slot]-initial
                << " of its travel; the chamber received pin " << slot+1 << " through the DB-25 FIFO\n";
        lanes.fill(0.);
        if (!nodus_headless_canvas_port_publish(canvas,"light_automation",lanes.data(),sizeof(lanes)))
            throw std::runtime_error("Cannot release Light Controls' automation channels");
        position[slot] = initial;
        panel.changed = true;
    }
    if (order_ports) {
        receipt << "Work-order fiber ports " << order_ports << ", CPU dispatch targets 1, placed GPU workers "
                << gpu_devices.size() << '\n';
        for (const auto& [board,device] : gpu_devices) {
            const auto name = session->library().device_name(device);
            receipt << "GPU worker " << device << ' ' << board << " on " << (name.empty() ? "offline" : name) << '\n';
        }
    }
    const bool spring = !cpu_library.empty(), ray_bvh = !ray_shader.empty();
    if (!spring && !ray_bvh) {
        receipt << "Compute firmware absent, work input disabled\n";
        return;
    }
    using Library = nodus::gpu::TensorStateLibraryTool;
    auto& library = session->library_row();
    const auto dummy = tensor(NODUS_DTYPE_U64, std::array<uint64_t, 1>{0});
    library_request(library, {1, spring_card, 1, 0, 1 << 20, 1 << 20, 1 << 20, 1 << 20}, dummy);
    nodus_tensor_destroy(dummy);
    constexpr uint64_t cpu_base = 100, gpu_base = 200, ray_base = 900;
    std::vector<uint64_t> gpu_targets;
    if (order_ports) {
        for (const auto& [board,device] : gpu_devices)
            if (static_cast<std::size_t>(device) < session->library().device_count())
                gpu_targets.push_back(std::uint64_t(device)+1);
    } else if (session->library().device_count()) gpu_targets.push_back(0);
    const auto seed = [&](uint64_t address, uint64_t data) {
        library_request(library, {2, spring_card, 1, address}, data);
        nodus_tensor_destroy(data);
    };
    const auto submit = [&](uint64_t base, uint64_t lanes, uint64_t target, uint64_t program) {
        const auto work = tensor(NODUS_DTYPE_U64, std::array<uint64_t, 7>{
            spring_card, base, lanes, base, 0, target, program});
        const auto through_light = base == ray_base && light_connected;
        const char* inlet = order_ports > 2 && base == ray_base ? "order_2" : "work";
        const auto accepted = through_light ?
            nodus_headless_canvas_port_publish(canvas,"light_ray_in",&work,sizeof(work)) :
            nodus_headless_push_token(canvas,inlet,&work,sizeof(work));
        if (!accepted) {
            nodus_tensor_destroy(work);
            throw std::runtime_error("The rack's work FIFO refused the verification job");
        }
    };
    if (spring) {
        for (std::size_t i = 0; i <= gpu_targets.size(); ++i) {
            const auto base = i ? gpu_base+(i-1)*32 : cpu_base;
            for (uint64_t i = 0; i < 26; ++i) {
                std::array<double, spring_batch> values{};
                if (i == 0 || i == 10 || i == 15 || i == 17) values.fill(1.);
                if (i == 3) values.fill(.05);
                if (i == 4) values.fill(.001);
                if (i == 9) values.fill(-9.8);
                if (i == 22) values.fill(10.);
                seed(base + i, tensor(NODUS_DTYPE_F64, values));
            }
            seed(base + 26, tensor(NODUS_DTYPE_U32, std::array<uint32_t, 1>{spring_batch}));
            submit(base, spring_batch, i ? gpu_targets[i-1] : Library::kCpuTarget, spring_program);
        }
    }
    if (ray_bvh) {
        // Probe the installed mesh through one leaf of the Spectral T1 layout.
        // Older packages carry the original known one-triangle probe.
        const auto bits = [](float f) { return std::bit_cast<uint32_t>(f); };
        std::array<std::vector<uint32_t>, ray_bvh_words.size()> state;
        for (std::size_t i = 0; i < state.size(); ++i) state[i].resize(ray_bvh_words[i]);
        state[0][0] = bits(-.04f);
        state[0][1] = state[0][2] = bits(-.002f);
        state[0][3] = bits(-1.f);
        state[0][7] = UINT32_MAX;  // vacuum
        state[0][22] = bits(1.f);
        state[2][8] = 1;           // live intent count
        state[3] = {bits(-.051f), bits(-.01f), bits(-.01f),
                    bits(-.049f), bits(.01f), bits(.01f), UINT32_MAX, UINT32_MAX, 0, 1};
        state[5] = {bits(-.05f), bits(-.01f), bits(-.01f), 0, bits(.02f), 0,
                    0, 0, bits(.02f), bits(1.f), 0, 0, 0, 0, UINT32_MAX, UINT32_MAX};
        if (light_sample) {
            const auto& [a,b,c] = *light_sample;
            const auto edge1 = b-a, edge2 = c-a, normal = unit(cross(edge1,edge2));
            const auto center = (a+b+c)*(1./3.);
            const auto eye = center+normal*.025;
            for (int axis=0; axis<3; ++axis) {
                const auto value = [axis,&bits](const Vec& v) { return bits(float(v[axis])); };
                state[0][axis] = value(eye);
                state[0][3+axis] = value(normal * -1.);
                state[3][axis] = bits(float(std::min({a[axis],b[axis],c[axis]})-.00001));
                state[3][axis+3] = bits(float(std::max({a[axis],b[axis],c[axis]})+.00001));
                state[5][axis] = value(a);
                state[5][3+axis] = value(edge1);
                state[5][6+axis] = value(edge2);
                state[5][9+axis] = value(normal);
            }
        }
        state[8] = {1, 1, 1, 0, 1, 0, 0, 0};
        for (std::size_t i = 0; i < state.size(); ++i) seed(ray_base + i, tensor(NODUS_DTYPE_U32, state[i]));
        submit(ray_base, 1, 0, ray_bvh_program);
    }
    const uint64_t jobs = (spring ? 1+gpu_targets.size() : 0) + (ray_bvh ? 1 : 0);
    Library::CycleCounts counts;
    for (int i = 0; i < 2400; ++i) {
        frame(1. / 60.);
        counts = session->library().cycle_counts();
        if (counts.completed == jobs) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    if (counts.completed != jobs || counts.completed_by_cpu != (spring ? 1 : 0) || counts.retried)
        throw std::runtime_error("Compute work loop did not complete all jobs cleanly (completed " +
            std::to_string(counts.completed) + ", retried " + std::to_string(counts.retried) + ")");
    if (ray_bvh) {
        const auto hit = session->library().borrow_cpu(spring_card, ray_base + 1, false);
        const auto counters = session->library().borrow_cpu(spring_card, ray_base + 2, false);
        if (!hit || !counters) throw std::runtime_error("Cannot read the Spectral T1 hit from the library");
        const auto* h = static_cast<const uint32_t*>(hit.data());
        const auto* c = static_cast<const uint32_t*>(counters.data());
        const float x = std::bit_cast<float>(h[0]);
        const auto expected = light_sample ? ((*light_sample)[0]+(*light_sample)[1]+(*light_sample)[2])*(1./3.) :
                                            Vec{-.05,-.002,-.002};
        const Vec actual{x,std::bit_cast<float>(h[1]),std::bit_cast<float>(h[2])};
        const auto difference = actual-expected;
        if (c[0] != 1 || c[1] != 0 || h[14] != 0 || !std::isfinite(dot(difference,difference)) ||
            dot(difference,difference) > 1e-12)
            throw std::runtime_error("Unexpected Spectral T1 ray intersection");
        receipt << "Spectral T1 BVH GPU worker job 1, hits " << c[0] << ", misses " << c[1]
                << ", hit X " << x << " m\n";
        if (light_connected) {
            if (*light_board->columns<int64_t>("jobs") != 1 || *light_board->columns<double>("optical_load") <= 0.)
                throw std::runtime_error("Light did not account for its submitted ray order");
            receipt << "Light LC dispatch through Tensor State Library order_2, board optical load "
                    << *light_board->columns<double>("optical_load") << '\n';
        }
    }
    if (!spring) return;
    double position{};
    for (const int output : {24,25}) {
        const auto cpu = session->library().borrow_cpu(spring_card,cpu_base+output,false);
        if (!cpu) throw std::runtime_error("Cannot read CPU worker output");
        const auto* expected = static_cast<const double*>(cpu.data());
        if (output == 24) position = expected[0];
        for (std::size_t worker = 0; worker < gpu_targets.size(); ++worker) {
            const auto gpu = session->library().borrow_cpu(spring_card,gpu_base+worker*32+output,false);
            if (!gpu) throw std::runtime_error("Cannot read GPU worker output");
            const auto* actual = static_cast<const double*>(gpu.data());
            for (std::size_t lane = 0; lane < spring_batch; ++lane)
                if (!std::isfinite(expected[lane]) || !std::isfinite(actual[lane]) ||
                    std::abs(expected[lane]-actual[lane]) > 1e-12)
                    throw std::runtime_error("The CPU and GPU spring values differ");
        }
    }
    if (position <= .99 || position >= 1.) throw std::runtime_error("Spring state did not advance");
    receipt << "Native spring jobs " << 1+gpu_targets.size() << ", CPU 1, Vulkan " << gpu_targets.size()
            << ", retries 0, matching output lanes " << spring_batch*2*gpu_targets.size()
            << ", next position " << std::setprecision(12) << position << '\n';
}

namespace {
constexpr const char* slime_rows[]{"nodus.studio.slime.core", "nodus.studio.slime.geometry",
                                   "nodus.studio.slime.phong", "nodus.studio.slime.dvi",
                                   "nodus.studio.dt.system", "nodus.studio.dt.video"};
constexpr std::array slime_ports{"x","y","vx","vy","fill","size","length","pointer_x","pointer_y","held","drop",
    "dvx_dt","dvy_dt","dfill_dt","floor_y","break_length","drop_radius","reset_x","reset_y","reset_vx","reset_vy",
    "break_margin","drop_scale","drop_carry","reset_scale","reset_kick","refill_after_break",
    "reset_fill","drop_vx","drop_vy"};
constexpr std::array slime_dials{"initial_x","initial_y","initial_vx","initial_vy","initial_fill",
    "size","length","pointer_x","pointer_y","break_mode","break_margin","drop_scale","drop_carry",
    "reset_scale","reset_kick","refill_after_break","particle_scene","dt_window","dt_max_step"};
constexpr std::array slime_buttons{"hold","reset","run","step"};
constexpr std::size_t slime_original_ports=21, slime_original_dials=9, slime_event_inputs=6;
enum SlimeEventOutput : std::size_t {
    slime_reset_fill=slime_original_ports+slime_event_inputs, slime_drop_vx, slime_drop_vy
};
enum class SlimeBreakMode { disabled, reset_only, detach_drop };
constexpr std::array slime_break_modes{"Disabled", "Reset only", "Detach drop"};
constexpr std::array slime_scenes{"Strand", "Fan release", "Falling curtain", "Crosscurrent"};
constexpr std::size_t slime_limit_dial=slime_dials.size()-1, slime_window_dial=slime_limit_dial-1,
                      slime_scene_dial=slime_window_dial-1;
static_assert(slime_ports.size()==SL_COLUMNS);
struct SlimeCommand { double elapsed{}; int dial{-1}, steps{}; };
struct RoomClockSample { double seconds{}, opportunity{}; };
struct RoomTurn { double due{}, give_back{}, run{}; };
struct LawStep {
    std::uint64_t id{};
    double seconds{};
    bool begin{}, finish{}, initial_proposal{};
};
struct LawMetrics {
    std::uint64_t id{};
    double peak_speed{};
    bool advanced{}, reset{};
};
struct SlimeParticle { double x{}, y{}, vx{}, vy{}, radius{}; };
struct SlimeState {
    SlimeParticle strand;
    double rest_length{};
    std::array<SlimeParticle,SlimeGeometry::drops> drops;
    std::uint64_t revision{};
    SlimeCloud cloud;
};

class SlimeRow final : public ITool {
public:
    struct Port { const char* name; ToolPortKind kind; std::uint32_t bytes; };
    using Run = std::function<void(ToolStackContext&)>;
    SlimeRow(const char* id, std::vector<Port> ports, Run run)
        : id_(id), ports_(std::move(ports)), run_(std::move(run)) {}
    const char* id_cstr() const noexcept override { return id_; }
    const char* name_cstr() const noexcept override { return id_; }
    void initialize(const ToolInitContext&) override {}
    void shutdown() override {}
    void tick(double,HostAPI&) override {}
    void render(RenderContext&) override {}
    int32_t row_port_count() const override { return static_cast<int32_t>(ports_.size()); }
    ToolRowPort row_port(int32_t pin) const override {
        const auto& port=ports_.at(pin);
        return {port.kind,port.kind==ToolPortKind::Return ? 1.f : 0.f,
                .22f+.18f*pin,port.name,port.bytes};
    }
    void execute_stack(ToolStackContext& context) override {
        if (context.row_ports) run_(context);
        context.succeeded = true;
    }
private:
    const char* id_;
    std::vector<Port> ports_;
    Run run_;
};

template<class T> bool slime_receive(ToolStackContext& context,T& packet,int input=0) {
    const auto& ports = *context.row_ports;
    std::size_t bytes{};
    if (!ports.consume(ports.host,input,&packet,sizeof(packet),&bytes)) return false;
    if (bytes != sizeof(packet)) throw std::runtime_error("Invalid Slime FIFO packet size");
    return true;
}

template<class T> void slime_send(ToolStackContext& context,const T& packet,int output=1) {
    const auto& ports = *context.row_ports;
    if (!ports.publish(ports.host,output,&packet,sizeof(packet)))
        throw std::runtime_error("Slime output FIFO rejected a packet");
}

int slime_wire(NodusHeadlessGraph* rack,const GP_CanvasEdgeDesc& ends,std::size_t bytes,bool latest,int slots=8) {
    const auto edge = nodus_headless_add_edge(rack,&ends,0);
    const NodusHeadlessFifoConfig config{static_cast<std::int32_t>(bytes),slots,latest ? slots : 0,-1,2,0,0};
    if (edge<0 || !nodus_headless_configure_edge_fifo(rack,edge,&config))
        throw std::runtime_error("Cannot connect Slime ports "+std::to_string(ends.a_module)+"."+
            std::to_string(ends.a_contact_idx)+" to "+std::to_string(ends.b_module)+"."+
            std::to_string(ends.b_contact_idx));
    return edge;
}

double& step_field(const ToolTableObject& table,const char* name) {
    uint64_t size{};
    const char* storage{};
    auto* field=table.field(table.host,name,&size,&storage);
    if (!field || size!=1 || !storage || std::string_view(storage)!="float64")
        throw std::runtime_error(std::string("Invalid timing field ")+name);
    return *static_cast<double*>(field);
}

int64_t& step_reset(const ToolTableObject& table) {
    uint64_t size{};
    const char* storage{};
    auto* field=table.field(table.host,"reset",&size,&storage);
    if (!field || size!=1 || !storage || std::string_view(storage)!="int64")
        throw std::runtime_error("Missing timing reset field");
    return *static_cast<int64_t*>(field);
}

void run_timing_chip(nodus::python_row::Interpreter& row,const ToolTableObject& table) {
    std::string error;
    if (row.execute_table(table,&error)!=nodus::python_row::Interpreter::TableResult::Executed)
        throw std::runtime_error(error);
}

class SlimeLawChip {
public:
    explicit SlimeLawChip(const std::filesystem::path& source) : row_(descriptor(source)) {}

    void bind(nodus::python_row::TableCall call) {
        std::string error;
        if (!row_.bind_table_call(std::move(call),&error)) throw std::runtime_error(error);
    }

    double advance(const ToolTableObject& table,std::span<double> state,
                   std::span<const double> controls,bool reset,double seconds) {
        struct Fields {
            const ToolTableObject& table;
            uint64_t state_bytes, control_bytes;
        } fields{table,state.size_bytes(),controls.size_bytes()};
        ToolTableObject view{};
        view.host=&fields;
        view.field=[](void* host,const char* name,uint64_t* count,const char** storage) -> void* {
            auto& fields=*static_cast<Fields*>(host);
            auto* data=fields.table.field(fields.table.host,name,count,storage);
            const std::string_view key(name);
            const uint64_t used=key=="state" ? fields.state_bytes : key=="controls" ? fields.control_bytes : 0;
            if (used) {
                if (!data || *count<used || !*storage || std::string_view(*storage)!="uint8") return nullptr;
                *count=used;
            }
            return data;
        };
        uint64_t size{};
        const char* storage{};
        auto* state_field=view.field(view.host,"state",&size,&storage);
        auto* control_field=view.field(view.host,"controls",&size,&storage);
        if (!state_field || !control_field) throw std::runtime_error("Missing Slime law buffers");
        std::memcpy(state_field,state.data(),state.size_bytes());
        std::memcpy(control_field,controls.data(),controls.size_bytes());
        step_reset(view)=reset;
        step_field(view,"step_s")=seconds;
        run_timing_chip(row_,view);
        std::memcpy(state.data(),state_field,state.size_bytes());
        return step_field(view,"peak_speed");
    }

private:
    static nodus::python_row::Descriptor descriptor(const std::filesystem::path& source) {
        using namespace nodus::python_row;
        Descriptor d;
        d.tool_id="nodus.studio.slime.law";
        d.tool_name="Slime law step";
        d.source_path=source.string();
        d.module_name="_nodus_slime_law";
        d.callable_name="advance";
        d.inputs={{"state",PrimitiveType::Bytes},{"controls",PrimitiveType::Bytes},
                  {"reset",PrimitiveType::Int64},{"step_s",PrimitiveType::Float64}};
        d.outputs={{"state",PrimitiveType::Bytes},{"peak_speed",PrimitiveType::Float64}};
        return d;
    }
    nodus::python_row::Interpreter row_;
};

struct DtSystem {
    struct Range { double low,high,step; };

    DtSystem(const std::filesystem::path& source,double window,double limit,Range window_range,Range limit_range)
        : chip(descriptor(source)), window(window), limit(limit),
          window_range(window_range), limit_range(limit_range) {}

    void steer(const ToolTableObject& table,double used,double speed,bool reset) {
        step_reset(table)=reset;
        step_field(table,"step_s")=used;
        step_field(table,"peak_speed")=speed;
        step_field(table,"window_s")=window;
        step_field(table,"step_limit_s")=limit;
        run_timing_chip(chip,table);
        next=step_field(table,"next_dt_s");
        if (!(next>0.) || !std::isfinite(next)) throw std::runtime_error("Invalid managed dt proposal");
    }

    static nodus::python_row::Descriptor descriptor(const std::filesystem::path& source) {
        using namespace nodus::python_row;
        Descriptor d;
        d.tool_id="nodus.studio.dt.policy";
        d.tool_name="Managed dt policy";
        d.source_path=source.string();
        d.module_name="_nodus_dt_policy";
        d.callable_name="steer";
        d.inputs={{"step_s",PrimitiveType::Float64},{"peak_speed",PrimitiveType::Float64},
                  {"step_limit_s",PrimitiveType::Float64},{"reset",PrimitiveType::Int64}};
        d.outputs={{"next_dt_s",PrimitiveType::Float64}};
        return d;
    }

    nodus::python_row::Interpreter chip;
    int module{-1};
    double window,limit,next{};
    Range window_range,limit_range;
    double elapsed{},remaining{},active_window{};
    std::uint64_t request_id{};
    std::optional<LawStep> pending;
    bool running{true}, manual_window{}, room_scheduled{}, room_wired{};
    unsigned manual{},substeps{},last_substeps{};
    std::uint64_t clock_due{},clock_returned{},clock_runs{},clock_offers{};
    double last_step_s{}, last_clock{};
    bool have_clock{};

    void execute(ToolStackContext& context) {
        const auto& ports=*context.row_ports;
        const auto& table=*context.object;
        bool granted=false;
        RoomTurn turn;
        if (room_wired) {
            while (slime_receive(context,turn,3)) {
                ++clock_offers;
                clock_due+=turn.due!=0.;
                clock_returned+=turn.give_back!=0.;
                clock_runs+=turn.run!=0.;
                granted=turn.run!=0.;
            }
        }
        RoomClockSample clock;
        while (slime_receive(context,clock,4)) {
            if (have_clock && !room_scheduled && running && std::isfinite(clock.seconds))
                elapsed+=std::max(0.,clock.seconds-last_clock);
            last_clock=clock.seconds;
            have_clock=true;
        }
        SlimeCommand order;
        while (slime_receive(context,order)) {
            if (order.dial==int(slime_window_dial))
                window=std::clamp(window+window_range.step*order.steps,window_range.low,window_range.high);
            else if (order.dial==int(slime_limit_dial))
                limit=std::clamp(limit+limit_range.step*order.steps,limit_range.low,limit_range.high);
            else if (order.dial==int(slime_dials.size()+2)) running=!running;
            else if (order.dial==int(slime_dials.size()+3) && !running) ++manual;
        }
        LawMetrics metrics;
        while (slime_receive(context,metrics,2)) {
            if (!pending || pending->id!=metrics.id) continue;
            if (metrics.advanced) {
                steer(table,pending->seconds,metrics.peak_speed,metrics.reset);
                last_step_s=pending->seconds;
                ++substeps;
            }
            if (!metrics.advanced && metrics.reset) {
                // The law reset before committing this window. Retry its
                // outstanding time at the cap, with a fresh controller.
                next=0.;
                remaining=0.;
            } else if (pending->finish || !metrics.advanced) {
                if (manual_window) --manual;
                else elapsed-=active_window;
                remaining=0.;
                last_substeps=substeps;
            } else remaining-=pending->seconds;
            pending.reset();
        }
        if (pending || !ports.can_publish(ports.host,1,1)) return;

        const bool begin=remaining<=0.;
        if (begin && !(running && (room_scheduled ? granted : elapsed>=window)) && !manual) return;
        const auto span=begin ? window : remaining;
        const double cap=std::min(span,limit);
        const double seconds=std::min(cap,next>0. ? next : cap);
        const LawStep step{request_id+1,seconds,begin,seconds==span,begin && seconds==cap};
        if (!ports.publish(ports.host,1,&step,sizeof(step))) return;
        ++request_id;
        pending=step;
        if (begin) {
            manual_window=manual>0;
            active_window=room_scheduled ? 0. : span;
            remaining=span;
            substeps=0;
        }
    }
};
}

struct MapMachine::Slime {
    using Law = void (*)(void**, const std::int32_t*);
    struct Dial { double value{}, low{}, high{}, step{}; bool installed{}; };
    std::array<Dial,slime_dials.size()> dials{};
    std::string core, geometry, library, entry;
    std::string law_table,law_program,dt_identity,dt_table,dt_program;
    bool local_clock{};
    std::unique_ptr<SlimeLawChip> law_chip;
    std::unique_ptr<DtSystem> timing;
    bool reset_dt{true};
    std::optional<LawMetrics> law_reply;
    std::vector<double> next_state, tick_controls;
    struct Fiber {
        std::string plug;
        std::optional<std::size_t> part;
        GP_CanvasEdgeDesc ends{};
        std::size_t bytes{};
        int slots{},delay_frames{};
        bool latest{true};
    };
    std::array<Fiber,4> fibers;
    std::vector<std::string> order;
    std::string batch_library, batch_entry;
    std::vector<std::string> batch_order;
    std::unique_ptr<SDL_SharedObject,decltype(&SDL_UnloadObject)> batch_object{nullptr,SDL_UnloadObject};
    Law batch_law{};
    std::optional<std::size_t> card_socket, scalar_item, batch_item;
    enum Card { empty, scalar, batch };
    Card card=scalar;
    struct Particles {
        std::array<std::vector<double>,SL_COLUMNS> columns;
        std::vector<uint8_t> events;
        SlimeParticleColumns view{};
        std::array<void*,SL_COLUMNS> buffers{};
        explicit Particles(const std::vector<std::string>& order) : events(SLIME_PARTICLE_COUNT) {
            view.count=SLIME_PARTICLE_COUNT;
            view.broken=events.data();
            for (std::size_t i=0;i<columns.size();++i) {
                columns[i].resize(i==SL_RESET_VX ? 1 : view.count);
                view.port[i]=columns[i].data();
            }
            std::set<std::size_t> seen;
            for (std::size_t i=0;i<order.size();++i) {
                const auto pin=std::ranges::find(slime_ports,order[i]);
                const auto index=std::size_t(pin-slime_ports.begin());
                if (pin==slime_ports.end() || !seen.insert(index).second)
                    throw std::runtime_error("Invalid Slime particle card port");
                buffers[i]=view.port[index];
            }
        }
    };
    std::unique_ptr<Particles> particles;
    std::unique_ptr<SDL_SharedObject,decltype(&SDL_UnloadObject)> object{nullptr,SDL_UnloadObject};
    Law law{};
    NodusHeadlessGraph* rack{};
    std::array<bool,6> registered{};
    SlimeState state;
    SlimeGeometry frame;
    double fill{};
    int held_drop{-1};
    bool held{}, dirty{true};
    std::size_t next_drop{};
    std::uint64_t steps{}, splits{};
    std::array<std::size_t,slime_ports.size()> port_indices{};
    std::array<double,slime_ports.size()> fields{};

    bool has_event_card() const { return order.size()==slime_ports.size(); }

    SlimeBreakMode break_mode() const {
        return has_event_card() ? SlimeBreakMode(int(dials[slime_original_dials].value)) : SlimeBreakMode::detach_drop;
    }

    ~Slime() {
        for (std::size_t i=0;i<registered.size();++i)
            if (registered[i]) tool_registry_global().unregister_tool(slime_rows[i]);
    }

    void seat_fiber(Fiber& fiber,bool seated) {
        const auto edge=gp_canvas_find_edge(nodus_headless_canvas_context(rack),&fiber.ends);
        if (seated && edge<0) {
            const auto mounted=slime_wire(rack,fiber.ends,fiber.bytes,fiber.latest,fiber.slots);
            if (fiber.delay_frames &&
                !gp_canvas_set_edge_delay(nodus_headless_canvas_context(rack),mounted,fiber.delay_frames))
                throw std::runtime_error("Cannot configure DT feedback");
            dirty=true;
        }
        if (!seated && edge>=0 && !nodus_headless_remove_edge(rack,edge))
            throw std::runtime_error("Cannot unplug the Slime optical fiber");
    }

    void reset() {
        reset_dt=true;
        const int scene=int(dials[slime_scene_dial].value);
        state.cloud.count=particles && scene ? SLIME_PARTICLE_COUNT : 0;
        if (state.cloud.count) {
            auto& view=particles->view;
            slime_seed(&view,scene);
            for (unsigned i=0;i<view.count;++i) {
                view.port[SL_X][i]+=dials[0].value-48.;
                view.port[SL_Y][i]+=dials[1].value-125.;
                view.port[SL_VX][i]+=dials[2].value-100.;
                view.port[SL_VY][i]+=dials[3].value;
                view.port[SL_FILL][i]*=dials[4].value;
                view.port[SL_SIZE][i]*=dials[5].value/21.;
                view.port[SL_LENGTH][i]*=dials[6].value/185.;
            }
        }
        state.strand = {dials[0].value,dials[1].value,dials[2].value,dials[3].value,dials[5].value};
        state.drops = {};
        state.rest_length=dials[6].value;
        fill=dials[4].value;
        held_drop=-1;
        next_drop=0;
        dirty=true;
    }

    void bind_law(const std::map<std::string, std::string>& binds, unsigned width, const char* name) {
        using nodus::python_row::PrimitiveType;
        constexpr std::array input_names{"x","y","vx","vy","fill","size","length","pointer_x","pointer_y",
            "held","drop","break_margin","drop_scale","drop_carry","reset_scale","reset_kick","refill_after_break"};
        // dx_dt and dy_dt are aliases in the baked ABI.
        constexpr std::array output_names{"vx","vy","dvx_dt","dvy_dt","dfill_dt"};
        nodus::python_row::TableCall call;
        call.name = name;
        for (auto pin : input_names) call.inputs.push_back({binds.at(pin), PrimitiveType::Float64, width});
        for (auto pin : output_names) call.outputs.push_back({binds.at(pin), PrimitiveType::Float64, width});
        call.invoke = [this, binds, width](const ToolTableObject& object) {
            const bool batched = card == batch;
            if (card == empty || (batched && width != SLIME_PARTICLE_COUNT))
                throw std::runtime_error("The seated law chip cannot serve this dt board call");
            const auto& ordered = batched ? batch_order : order;
            std::array<double*,slime_ports.size()> data{};
            for (std::size_t i=0; i<ordered.size(); ++i) {
                uint64_t count{};
                const char* storage{};
                data[i] = static_cast<double*>(object.field(object.host, binds.at(ordered[i]).c_str(), &count, &storage));
                const auto need = ordered[i] == "reset_vx" ? 1u : width;
                if (!data[i] || count < need || !storage || std::string_view(storage) != "float64")
                    throw std::runtime_error("Incompatible native law bind for " + ordered[i]);
            }
            std::array<void*,slime_ports.size()> buffers{};
            const std::int32_t extent{};
            const auto call_count = batched ? 1u : width;
            for (unsigned lane=0; lane<call_count; ++lane) {
                for (std::size_t i=0; i<ordered.size(); ++i)
                    buffers[i]=data[i]+(ordered[i]=="reset_vx" ? 0 : lane);
                (batched ? batch_law : law)(buffers.data(),&extent);
            }
        };
        law_chip->bind(std::move(call));
    }

    void evaluate(const SlimeParticle& particle, bool grabbed, bool drop) {
        const std::array inputs{particle.x,particle.y,particle.vx,particle.vy,fill,dials[5].value,
            dials[6].value,dials[7].value,dials[8].value,grabbed ? 1. : 0.,drop ? 1. : 0.};
        std::ranges::copy(inputs,fields.begin());
        std::array<void*,slime_ports.size()> buffers{};
        if (has_event_card()) {
            // The event settings follow the mode dial in the authored panel.
            for (std::size_t i=0;i<slime_event_inputs;++i)
                fields[slime_original_ports+i]=dials[slime_original_dials+1+i].value;
        }
        for (std::size_t i=0;i<order.size();++i) buffers[i]=&fields[port_indices[i]];
        const std::int32_t scalar_extent{};
        law(buffers.data(),&scalar_extent);
    }

    void evaluate_particles() {
        auto& p=*particles;
        const std::int32_t extent{};
        if (card==batch) {
            batch_law(p.buffers.data(),&extent);
            return;
        }
        std::array<void*,slime_ports.size()> buffers{};
        for (unsigned lane=0;lane<p.view.count;++lane) {
            for (std::size_t i=0;i<order.size();++i) {
                const auto pin=port_indices[i];
                buffers[i]=p.view.port[pin]+(pin==SL_RESET_VX ? 0 : lane);
            }
            law(buffers.data(),&extent);
        }
    }

    double integrate_particles(const ToolTableObject& table,const LawStep& step) {
        auto& p=*particles;
        const auto lanes=p.view.count;
        if (step.begin) {
            slime_force(&p.view,dials[7].value,dials[8].value,held);
            for (std::size_t pin=0;pin<slime_event_inputs;++pin)
                std::fill_n(p.view.port[SL_MARGIN+pin],p.view.count,dials[slime_original_dials+1+pin].value);
            next_state.resize(5 * std::size_t(lanes));
            tick_controls.resize(12 * std::size_t(lanes));
            for (std::size_t i=0; i<5; ++i)
                std::copy_n(p.view.port[i],lanes,next_state.data()+i*lanes);
            for (std::size_t i=0; i<6; ++i) {
                std::copy_n(p.view.port[SL_SIZE+i],lanes,tick_controls.data()+i*lanes);
                std::copy_n(p.view.port[SL_MARGIN+i],lanes,tick_controls.data()+(i+6)*lanes);
            }
        }
        const auto speed=law_chip->advance(table,next_state,tick_controls,reset_dt,step.seconds);
        reset_dt=false;
        if (!step.finish) return speed;
        for (std::size_t i=0; i<4; ++i)
            std::copy_n(next_state.data()+i*lanes,lanes,p.view.port[i]);
        evaluate_particles();
        const int mode=int(break_mode());
        const auto events=slime_finish_tick(&p.view,mode,next_state.data()+4*lanes);
        if (events) {
            evaluate_particles();
            slime_apply_events(&p.view,mode);
        }
        splits+=events;
        ++steps;
        dirty=true;
        return speed;
    }

    void sample_particles() {
        if (!state.cloud.count) return;
        const auto& view=particles->view;
        for (unsigned i=0;i<view.count;++i)
            state.cloud.points[i]={float(view.port[SL_X][i]),float(view.port[SL_Y][i]),float(view.port[SL_DROP][i])};
    }

    LawMetrics integrate(const ToolTableObject& table,const LawStep& step) {
        if (card==empty) return {step.id,0.,false,false};
        if (reset_dt && !step.initial_proposal) return {step.id,0.,false,true};
        const bool reset=reset_dt;
        if (state.cloud.count)
            return {step.id,integrate_particles(table,step),true,reset};
        auto& strand = state.strand;
        std::array<SlimeParticle*, SlimeGeometry::drops + 1> points{&strand};
        std::array<bool, SlimeGeometry::drops + 1> grabbed{held && held_drop<0};
        std::size_t lanes=1;
        for (std::size_t i=0;i<state.drops.size();++i) {
            if (!state.drops[i].radius) continue;
            grabbed[lanes]=held && int(i)==held_drop;
            points[lanes++]=&state.drops[i];
        }
        if (step.begin) {
            next_state.resize(5*lanes);
            tick_controls.resize(12*lanes);
            for (std::size_t i=0; i<lanes; ++i) {
                const auto& point=*points[i];
                const std::array values{point.x,point.y,point.vx,point.vy,fill};
                const std::array controls{dials[5].value,dials[6].value,dials[7].value,dials[8].value,
                    grabbed[i] ? 1. : 0., i ? 1. : 0.,
                    dials[10].value,dials[11].value,dials[12].value,dials[13].value,dials[14].value,dials[15].value};
                for (std::size_t col=0; col<values.size(); ++col) next_state[col*lanes+i]=values[col];
                for (std::size_t col=0; col<controls.size(); ++col) tick_controls[col*lanes+i]=controls[col];
            }
        }
        const auto speed=law_chip->advance(table,next_state,tick_controls,reset,step.seconds);
        reset_dt=false;
        if (!step.finish) return {step.id,speed,true,reset};
        for (std::size_t i=0; i<lanes; ++i) {
            auto& point=*points[i];
            point.x=next_state[i]; point.y=next_state[lanes+i];
            point.vx=next_state[2*lanes+i]; point.vy=next_state[3*lanes+i];
            if (i && !grabbed[i] && point.y+point.radius>=330.) point={};
        }
        evaluate(strand,grabbed[0],false);
        strand.y=std::max(fields[14],strand.y);
        strand.radius=dials[5].value;
        state.rest_length=dials[6].value;
        const auto mode=break_mode();
        if (mode!=SlimeBreakMode::disabled && std::hypot(strand.x,strand.y)>fields[15]) {
            // Evaluate the event at the integrated tip with the pre-step fill.
            evaluate(strand,held && held_drop<0,false);
            if (mode==SlimeBreakMode::detach_drop) {
                std::size_t slot=next_drop;
                if (held && int(slot)==held_drop) slot=(slot+1)%state.drops.size();
                next_drop=(slot+1)%state.drops.size();
                const auto drop_vx=has_event_card() ? fields[slime_drop_vx] : strand.vx*.5;
                const auto drop_vy=has_event_card() ? fields[slime_drop_vy] : strand.vy*.5;
                state.drops[slot]={strand.x,strand.y,drop_vx,drop_vy,fields[16]};
            }
            strand={fields[17],fields[18],fields[19],fields[20],strand.radius};
            fill=has_event_card() ? fields[slime_reset_fill] : 0.;
            ++splits;
        } else fill=std::min(1.,next_state[4*lanes]);
        ++steps;
        dirty=true;
        return {step.id,speed,true,reset};
    }

    void command(const SlimeCommand& order) {
        if (order.dial>=0 && order.dial<int(dials.size())) {
            auto& dial=dials[order.dial];
            dial.value=std::clamp(dial.value+dial.step*order.steps,dial.low,dial.high);
            if (std::size_t(order.dial)==slime_scene_dial) {
                if (card==batch) dial.value=std::max(1.,dial.value);
                reset();
            }
        } else if (order.dial==int(dials.size())) {
            held=!held;
            held_drop=-1;
            if (held) {
                double nearest=std::numeric_limits<double>::infinity();
                for (std::size_t i=0;i<state.drops.size();++i) {
                    const auto& drop=state.drops[i];
                    const auto distance=std::hypot(drop.x-dials[7].value,drop.y-dials[8].value);
                    if (drop.radius && distance<=drop.radius && distance<nearest) {
                        held_drop=int(i);
                        nearest=distance;
                    }
                }
            }
        } else if (order.dial==int(dials.size()+1)) reset();
    }

    static void model(const SlimeState& sample,SlimeGeometry& result) {
        result.revision=sample.revision;
        result.cloud.count=sample.cloud.count;
        if (sample.cloud.count) {
            std::copy_n(sample.cloud.points.begin(),sample.cloud.count,result.cloud.points.begin());
            return;
        }
        result.poses[0]=studio::identity;
        const auto ring = [](const Vec& center,const Vec& tangent,double radius) {
            const auto right=unit(cross(Vec{0.,0.,1.},tangent));
            const auto depth=cross(right,tangent);
            auto pose=studio::identity;
            for (std::size_t axis=0;axis<3;++axis) {
                pose[axis]=float(right[axis]*radius);
                pose[4+axis]=float(tangent[axis]*radius);
                pose[8+axis]=float(depth[axis]*radius);
                pose[12+axis]=float(center[axis]);
            }
            return pose;
        };
        const auto& strand=sample.strand;
        constexpr double pixels_per_unit=120.;
        const auto strand_y=std::max(strand.y,.6*strand.radius);
        std::array<Vec,SlimeGeometry::body_rings> centers{}, tangents{};
        std::array<double,SlimeGeometry::body_rings> arc{};
        for (std::size_t i=0;i<centers.size();++i) {
            const auto t=double(i)/(centers.size()-1);
            const double phase=t*std::numbers::pi;
            centers[i]=Vec{strand.x*t*t,330.-strand_y*t,5.*std::sin(phase)}*(1./pixels_per_unit);
            tangents[i]=unit(Vec{2.*strand.x*t,-strand_y,5.*std::numbers::pi*std::cos(phase)});
            if (i) {
                const auto delta=centers[i]-centers[i-1];
                arc[i]=arc[i-1]+std::sqrt(dot(delta,delta));
            }
        }
        const double rest=sample.rest_length/pixels_per_unit;
        // Hold cross-sectional area times centerline length roughly constant
        // in tension. Compression keeps the authored maximum thickness.
        const double stretch=std::max(1.,arc.back()/rest);
        const double thickness=strand.radius/(pixels_per_unit*std::sqrt(stretch));
        for (std::size_t i=0;i<centers.size();++i) {
            const auto t=arc[i]/arc.back();
            const auto radius=thickness*(.65+.35*t*t*(3.-2.*t));
            result.poses[1+SlimeGeometry::cap_rings+i]=ring(centers[i],tangents[i],radius);
        }
        for (std::size_t i=0;i<SlimeGeometry::cap_rings;++i) {
            const auto angle=SlimeGeometry::cap_angle(i);
            const auto root_radius=.65*thickness;
            result.poses[1+i]=ring(centers.front()-tangents.front()*(root_radius*std::sin(angle)),
                                   tangents.front(),root_radius);
            result.poses[SlimeGeometry::tube_rings-i]=ring(
                centers.back()+tangents.back()*(thickness*std::sin(angle)),tangents.back(),thickness);
        }
        for (std::size_t i=0;i<sample.drops.size();++i) {
            const auto& drop=sample.drops[i];
            auto pose=studio::identity;
            pose[0]=pose[5]=pose[10]=float(drop.radius/pixels_per_unit);
            pose[12]=float(drop.x/pixels_per_unit);
            pose[13]=float((330.-drop.y)/pixels_per_unit);
            pose[14]=float((drop.radius ? 17. : 10000.)/pixels_per_unit);
            result.poses[1+SlimeGeometry::tube_rings+i]=pose;
        }
    }
};

struct MapMachine::RoomTiming {
    std::string clock_board,card,room,product;
    BlueprintMachine::Endpoint room_canvas,rack;
    NodusHeadlessGraph* graph{};
    std::span<double> seconds, rates;
    std::span<int64_t> distances;
    std::vector<std::vector<std::size_t>> neighbors;
    std::vector<std::string> registered;
    std::optional<double> reference_fixture,last_reference;
    int64_t player{-1}, destination{-1};
    int dt_row{-1},clock_owner{-1},clock_row{-1};
    bool priority{},proximity_dirty{};

    using GateLaw=void (*)(void**, const int32_t*);
    struct Gate {
        std::vector<void*> buffers;
        std::vector<std::pair<double*,const double*>> retained;
        double *sample_time{},*opportunity{},*frequency{},*divisor{},*due{},*give_back{},*run{},*elapsed{};
        std::uint64_t grants{};
        bool ready{};
        bool evaluate(GateLaw law,const RoomClockSample& sample) {
            *sample_time=sample.seconds;
            *opportunity=sample.opportunity;
            const int32_t scalar_extent{};
            law(buffers.data(),&scalar_extent);
            for (const auto& [at,next]:retained) *at=*next;
            if (*run!=0.) {
                ++grants;
                ready=true;
            }
            return *run!=0.;
        }
    };
    std::unique_ptr<SDL_SharedObject,decltype(&SDL_UnloadObject)> library{nullptr,SDL_UnloadObject};
    GateLaw law{};
    nodus::machine::MachineTable design;
    Gate slime_gate;
    std::array<Gate,2> desk_gates;
    // A board's own timing card (its first row, machines/board_timing_card): its room's clock arrives on a wire from
    // the house clock, and on a turn the card grants, the card writes the clock's seconds since the board last ran
    // into the board's "dt".
    struct BoardClock {
        int64_t room{-1};          // the board's place; -1: unplaced, the house's own game time
        NodusHeadlessGraph* graph{};
        int table{-1}, pin{-1};    // the board's table and the house clock's pin that feeds it
        int row{}, input{};        // the row and its pin the clock is wired to (a card: its first row, pin 0)
    };
    // The card's compiled law, loaded once for every card in the house (the room card's, the desk timers', each
    // board's): read from the packaged card table.
    void load_card_law(const std::filesystem::path& folder) {
        if (law) return;
        std::string error;
        if (!nodus::machine::read_machine_table(packaged_file(folder,product).string(),design,&error) ||
            design.frame!=1 || design.stages.size()!=1)
            throw std::runtime_error("Cannot read the placed timing card: "+error);
        const auto& stage=design.stages.front();
        library.reset(SDL_LoadObject(stage.dll.c_str()));
        if (library) law=reinterpret_cast<GateLaw>(SDL_LoadFunction(library.get(),stage.entry.c_str()));
        if (!law || stage.batch!=1 || stage.steps!=1)
            throw std::runtime_error("Cannot load the placed timing card's scalar LLVM gate");
    }
    // Where a board card's law columns live in its own fields.
    studio::machines::TimingCardLayout card_layout() const {
        studio::machines::TimingCardLayout layout;
        layout.law=law;
        const auto& stage=design.stages.front();
        std::vector<std::string> names;
        const auto slot=[&](const std::string& name) {
            const auto at=std::ranges::find(names,name);
            if (at!=names.end()) return int(at-names.begin());
            names.push_back(name);
            return int(names.size()-1);
        };
        layout.buffer_slot.assign(stage.inputs.size()+stage.outputs.size(),-1);
        for (const auto* columns:{&stage.inputs,&stage.outputs})
            for (const auto& item:*columns) layout.buffer_slot.at(item.buffer)=slot(item.name);
        if (std::ranges::find(layout.buffer_slot,-1)!=layout.buffer_slot.end())
            throw std::runtime_error("The timing card has an unbound native column");
        layout.initial.assign(names.size(),0.);
        for (const auto& [name,value]:design.values)
            if (const auto at=std::ranges::find(names,name);at!=names.end()) layout.initial[std::size_t(at-names.begin())]=value;
        for (const auto& [next,state]:stage.state)
            layout.retained.emplace_back(layout.buffer_slot.at(state),layout.buffer_slot.at(next));
        const auto named=[&](const char* name) {
            const auto at=std::ranges::find(names,name);
            if (at==names.end()) throw std::runtime_error(std::string("The timing card has no column ")+name);
            return int(at-names.begin());
        };
        layout.clock=named("clock_seconds");
        layout.opportunity=named("opportunity_index");
        layout.run=named("run");
        layout.elapsed=named("elapsed");
        return layout;
    }
    std::map<std::string,BoardClock,std::less<>> board_clocks;
    double game_seconds{};
    std::mutex advance_mutex;
    std::map<int64_t,double> advances;   // verification's clock moves, by place (-1: game time), for the next tick
    std::array<std::string,2> desk_boards;
    std::array<double,2> desk_periods{};
    std::string desk_room_name;
    int64_t desk_room{-1};
    ~RoomTiming() {
        for (const auto& tool:registered) tool_registry_global().unregister_tool(tool);
    }

    void select_player(int64_t place) {
        if (place<0 || std::size_t(place)>=neighbors.size() || place==player) return;
        player=place;
        proximity_dirty=true;
        std::ranges::fill(distances,-1);
        distances[place]=0;
        std::deque<std::size_t> queue{std::size_t(place)};
        while (!queue.empty()) {
            const auto at=queue.front();
            queue.pop_front();
            for (const auto next:neighbors[at]) {
                if (distances[next]>=0) continue;
                distances[next]=distances[at]+1;
                queue.push_back(next);
            }
        }
    }

    double rate(std::size_t room) const {
        return priority && distances[room]>=0 ? std::ldexp(rates[room],-int(distances[room])) : rates[room];
    }

    void tick_clock(ToolStackContext& context) {
        int64_t at{};
        while (slime_receive(context,at)) select_player(at);
        // Game time advances by the tick the house clock is given; each room's clock is game time times the room's
        // modifier (its rate knob, halved per room between it and the player). A verification fixture replaces it.
        double elapsed=std::max(0.,context.dt);
        if (reference_fixture) {
            elapsed=last_reference ? std::max(0.,*reference_fixture-*last_reference) : 0.;
            last_reference=reference_fixture;
        }
        game_seconds+=elapsed;
        for (std::size_t room=0;room<seconds.size();++room) seconds[room]+=elapsed*rate(room);
        {
            std::lock_guard lock(advance_mutex);
            for (const auto& [room,moved]:std::exchange(advances,{})) {
                if (room<0) game_seconds+=moved;
                else if (std::size_t(room)<seconds.size()) seconds[std::size_t(room)]+=moved;
            }
        }
        const auto& ports=*context.row_ports;
        if (ports.can_publish(ports.host,1,1))
            slime_send(context,RoomClockSample{seconds[destination],double(context.tick_id)});
        if (desk_room>=0) {
            for (int pin:{3,4})
                if (ports.can_publish(ports.host,pin,1))
                    slime_send(context,RoomClockSample{seconds[desk_room],double(context.tick_id)},pin);
        }
        for (const auto& [_,board]:board_clocks)
            if (board.pin>=0 && ports.can_publish(ports.host,board.pin,1))
                slime_send(context,RoomClockSample{board.room>=0 ? seconds[std::size_t(board.room)] : game_seconds,
                                                   double(context.tick_id)},board.pin);
        if (proximity_dirty && ports.can_publish(ports.host,2,1)) {
            const std::vector<double> values(distances.begin(),distances.end());
            const auto handle=tensor(NODUS_DTYPE_F64,values);
            if (ports.publish(ports.host,2,&handle,sizeof(handle))) proximity_dirty=false;
            else nodus_tensor_destroy(handle);
        }
    }

    void tick_card(ToolStackContext& context) {
        const auto& ports=*context.row_ports;
        RoomClockSample sample;
        while (ports.can_publish(ports.host,1,1) && slime_receive(context,sample)) {
            slime_gate.evaluate(law,sample);
            slime_send(context,RoomTurn{*slime_gate.due,*slime_gate.give_back,*slime_gate.run});
        }
    }

    void bind_gate(Gate& gate,NodusHeadlessGraph* canvas,int module) { bind_gate(gate,canvas,module,design); }
    static void bind_gate(Gate& gate,NodusHeadlessGraph* canvas,int module,const nodus::machine::MachineTable& design) {
        if (module<0 || !nodus_headless_set_module_class(canvas,module,design.class_text.c_str()))
            throw std::runtime_error("Cannot mount the timing card's compiled table");
        const auto field=[&](const std::string& name) {
            std::uint64_t count{};
            const char* storage{};
            auto* value=nodus_headless_module_object_field(canvas,module,name.c_str(),&count,&storage);
            if (!value || count!=1 || !storage || std::string_view(storage)!="float64")
                throw std::runtime_error("Timing gate field differs from its compiled contract: "+name);
            return static_cast<double*>(value);
        };
        const auto& stage=design.stages.front();
        for (const auto& [name,value]:design.values) *field(name)=value;
        gate.buffers.resize(stage.inputs.size()+stage.outputs.size());
        for (const auto* columns:{&stage.inputs,&stage.outputs})
            for (const auto& item:*columns) gate.buffers.at(item.buffer)=field(item.name);
        if (std::ranges::find(gate.buffers,nullptr)!=gate.buffers.end())
            throw std::runtime_error("The timing gate has an unbound native column");
        for (const auto& [next,state]:stage.state)
            gate.retained.emplace_back(static_cast<double*>(gate.buffers.at(state)),
                                       static_cast<const double*>(gate.buffers.at(next)));
        gate.sample_time=field("clock_seconds");
        gate.opportunity=field("opportunity_index");
        gate.frequency=field("frequency_hz");
        gate.divisor=field("gate_divisor");
        gate.due=field("due");
        gate.give_back=field("give_back");
        gate.run=field("run");
        gate.elapsed=field("elapsed");
    }
};


// The standard timing card fitted on the Phong board's order outlet. It holds the newest frame request and passes it
// to the exposure chip only on a turn its gate runs; a turn it does not run is given back and nothing is rendered.
struct MapMachine::RenderTiming {
    static constexpr const char* row_id="nodus.studio.render_timing_card";
    std::string card,product;
    nodus::machine::MachineTable design;
    std::unique_ptr<SDL_SharedObject,decltype(&SDL_UnloadObject)> library{nullptr,SDL_UnloadObject};
    RoomTiming::GateLaw law{};
    RoomTiming::Gate gate;
    std::optional<PhongRequest> held;
    bool registered{};
    ~RenderTiming() { if (registered) tool_registry_global().unregister_tool(row_id); }

    void tick(ToolStackContext& context) {
        PhongRequest request;
        while (slime_receive(context,request)) {
            // A merged request keeps any redraw it absorbed and the newest sequence.
            if (held) request[2]=std::max(request[2],(*held)[2]);
            held=request;
        }
        const auto& ports=*context.row_ports;
        if (!held || !ports.can_publish(ports.host,1,1)) return;
        using Clock=std::chrono::steady_clock;
        const auto seconds=std::chrono::duration<double>(Clock::now().time_since_epoch()).count();
        if (!gate.evaluate(law,RoomClockSample{seconds,double(context.tick_id)})) return;
        slime_send(context,*held);
        held.reset();
    }
};

void MapMachine::boot_render_timing(const std::filesystem::path& folder) {
    if (!render_timing_) return;
    auto* phong=compute ? compute->phong() : nullptr;
    if (!phong || !phong->canvas || phong->work_row<0)
        throw std::runtime_error("The render timing card needs its placed Phong board");
    auto& timing=*render_timing_;
    std::string error;
    if (!nodus::machine::read_machine_table(packaged_file(folder,timing.product).string(),timing.design,&error) ||
        timing.design.frame!=1 || timing.design.stages.size()!=1)
        throw std::runtime_error("Cannot read the placed render timing card: "+error);
    const auto& stage=timing.design.stages.front();
    timing.library.reset(SDL_LoadObject(stage.dll.c_str()));
    if (timing.library)
        timing.law=reinterpret_cast<RoomTiming::GateLaw>(SDL_LoadFunction(timing.library.get(),stage.entry.c_str()));
    if (!timing.law || stage.batch!=1 || stage.steps!=1)
        throw std::runtime_error("Cannot load the render timing card's scalar LLVM gate");
    auto* canvas=phong->canvas;
    const auto card=add_table(canvas,timing.card);
    RoomTiming::bind_gate(timing.gate,canvas,card,timing.design);
    constexpr auto input=ToolPortKind::Argument, output=ToolPortKind::Return;
    if (!tool_registry_global().register_tool({RenderTiming::row_id,RenderTiming::row_id,ToolCaps::None,{},[&timing] {
            return ToolRegistry::Factory::result_type(new SlimeRow(RenderTiming::row_id,
                {{"request",input,sizeof(PhongRequest)},{"frame",output,sizeof(PhongRequest)}},
                [&timing](auto& context){timing.tick(context);}),[](ITool* tool){delete tool;});
        }})) throw std::runtime_error("Cannot register the render timing card");
    timing.registered=true;
    const auto row=nodus_headless_bind_plugin_tool(canvas,card,RenderTiming::row_id);
    if (row<0) throw std::runtime_error("Cannot mount the render timing card");
    const GP_CanvasEdgeDesc requests{phong->frame_in.a_module,phong->frame_in.a_contact_idx,card,board_port(row)};
    slime_wire(canvas,requests,sizeof(PhongRequest),false,4);
    slime_wire(canvas,{card,board_port(row,1),phong->table,board_port(phong->work_row,3)},sizeof(PhongRequest),false,4);
    phong->frame_in=requests;
}

void MapMachine::boot_slime(NodusHeadlessGraph* house,const BlueprintMachine::Endpoint& compute_rack,
                            const BlueprintMachine::Endpoint& matrix,const std::filesystem::path& folder) {
    if (!slime_) return;
    auto& core=*slime_;
    if (dt_rack_identity_.empty() || dt_mixer_board_.empty())
        throw std::runtime_error("The DT rack and its video mixer are required");
    BlueprintMachine::Endpoint placed_rack, local_mixer;
    auto* rack_parent=house;
    if (room_timing_)
        rack_parent=add_canvas(house,room_timing_->room,empty_canvas,&room_timing_->room_canvas);
    auto* rack=add_canvas(rack_parent,dt_rack_identity_,empty_canvas,&placed_rack);
    if (room_timing_) room_timing_->rack=placed_rack;
    auto* local=add_canvas(rack,dt_mixer_board_,empty_canvas,&local_mixer);
    std::array<NodusHeadlessGraph*,VideoMatrix::max_sources> buffers{};
    std::array<int,VideoMatrix::max_sources> holders{},rows{};
    for (int i=0;i<int(dt_video_buffers_.size());++i) {
        BlueprintMachine::Endpoint endpoint;
        buffers[i]=add_canvas(local,dt_video_buffers_[i],empty_canvas,&endpoint);
        holders[i]=endpoint.holder;
        rows[i]=endpoint.row;
    }
    dt_video_matrix_=std::make_unique<VideoMatrix>();
    dt_video_matrix_->boot(local,buffers,holders,rows,2,false,true);
    auto* phong=compute ? compute->phong() : nullptr;
    const bool has_particles=!core.batch_library.empty();
    const auto dial_count=has_particles ? core.dials.size() :
        core.has_event_card() ? slime_scene_dial : slime_original_dials;
    if (!rack || !matrix.canvas || !phong || !video_matrix_ || core.core.empty() || core.geometry.empty() ||
        std::ranges::any_of(std::span(core.dials).first(dial_count),[](const auto& dial) { return !dial.installed; }))
        throw std::runtime_error("Incomplete Slime Core / Geometry / Phong assembly");
    core.rack=rack;
    const auto file=packaged_file(folder,core.library).u8string();
    core.object.reset(SDL_LoadObject(reinterpret_cast<const char*>(file.c_str())));
    if (core.object) core.law=reinterpret_cast<Slime::Law>(SDL_LoadFunction(core.object.get(),core.entry.c_str()));
    if (!core.law) throw std::runtime_error("Cannot load Slime Core LLVM chip: "+std::string(SDL_GetError()));
    std::set<std::string_view> seen;
    for (std::size_t i=0;i<core.order.size();++i) {
        const auto slot=std::ranges::find(slime_ports,core.order[i]);
        const auto index=std::size_t(slot-slime_ports.begin());
        if (index>=core.order.size() || !seen.insert(*slot).second)
            throw std::runtime_error("Invalid port in the Slime Core LLVM chip");
        core.port_indices[i]=index;
    }
    if (has_particles) {
        const auto binary=packaged_file(folder,core.batch_library).u8string();
        core.batch_object.reset(SDL_LoadObject(reinterpret_cast<const char*>(binary.c_str())));
        if (core.batch_object)
            core.batch_law=reinterpret_cast<Slime::Law>(SDL_LoadFunction(core.batch_object.get(),core.batch_entry.c_str()));
        if (!core.batch_law) throw std::runtime_error("Cannot load the Slime particle LLVM card");
        core.particles=std::make_unique<Slime::Particles>(core.batch_order);
    }
    core.reset();
    using Port=SlimeRow::Port;
    constexpr auto in=ToolPortKind::Argument, out=ToolPortKind::Return;
    const auto mount=[&](std::size_t kind,NodusHeadlessGraph* graph,int table,std::vector<Port> ports,SlimeRow::Run run) {
        const auto* id=slime_rows[kind];
        auto& registry=tool_registry_global();
        core.registered[kind]=registry.register_tool({id,id,ToolCaps::None,{},
            [id,ports=std::move(ports),run=std::move(run)] {
                return ToolRegistry::Factory::result_type(new SlimeRow(id,ports,run),[](ITool* tool) { delete tool; });
            }});
        const auto chip=core.registered[kind] && table>=0 ? nodus_headless_bind_plugin_tool(graph,table,id) : -1;
        if (chip<0) throw std::runtime_error("Cannot mount "+std::string(id));
        return chip;
    };
    const auto core_board=add_table(rack,core.core), geometry_board=add_table(rack,core.geometry);
    if (core.dt_identity.empty()) throw std::runtime_error("Missing placed DT System machine");
    const auto dt_board=add_table(rack,core.dt_identity);
    const auto load_design=[&](int table,const std::string& name) {
        nodus::machine::MachineTable design;
        std::string error;
        if (name.empty() || !nodus::machine::read_machine_table(packaged_file(folder,name).string(),design,&error) ||
            !nodus_headless_set_module_class(rack,table,design.class_text.c_str()))
            throw std::runtime_error("Cannot mount machine table "+name+": "+error);
        return design;
    };
    const auto law_design=load_design(core_board,core.law_table);
    const auto dt_design=load_design(dt_board,core.dt_table);
    const auto dt_setting=[&](std::size_t pin,const char* field) {
        const auto nominal=dt_design.values.find(field);
        const auto& dial=core.dials[pin];
        if (nominal==dt_design.values.end() || !std::isfinite(nominal->second) || nominal->second<=0. ||
            !dial.installed || std::abs(dial.value-nominal->second)>1.e-12)
            throw std::runtime_error(std::string("DT board and faceplate defaults differ: ")+field);
        return nominal->second;
    };
    const auto range=[&](std::size_t pin) {
        const auto& dial=core.dials[pin];
        return DtSystem::Range{dial.low,dial.high,dial.step};
    };
    core.timing=std::make_unique<DtSystem>(packaged_file(folder,core.dt_program),
        dt_setting(slime_window_dial,"window_s"),dt_setting(slime_limit_dial,"step_limit_s"),
        range(slime_window_dial),range(slime_limit_dial));
    core.timing->module=dt_board;
    const auto law_slot=std::ranges::find(law_design.stages,std::string("slime-law"),&nodus::machine::LawStage::name);
    if (law_slot==law_design.stages.end()) throw std::runtime_error("Missing Slime law socket");
    core.law_chip=std::make_unique<SlimeLawChip>(packaged_file(folder,core.law_program));
    core.bind_law(law_slot->bind,1,"law_scalar");
    if (has_particles) core.bind_law(law_slot->bind,SLIME_PARTICLE_COUNT,"law_batch");
    const auto core_row=mount(0,rack,core_board,{{"controls",in,sizeof(SlimeCommand)},{"state",out,sizeof(SlimeState)},
        {"step",in,sizeof(LawStep)},{"metrics",out,sizeof(LawMetrics)}},[this,&core](auto& context) {
        if (core.card_socket) {
            const auto seated=installed_panel_boards()[*core.card_socket];
            const auto card=!seated ? Slime::empty :
                seated==*core.batch_item+1 ? Slime::batch : Slime::scalar;
            if (card!=core.card) {
                core.card=card;
                if (card==Slime::batch && !core.state.cloud.count) {
                    core.dials[slime_scene_dial].value=1.;
                    core.reset();
                }
            }
        }
        SlimeCommand order;
        if (!context.object) throw std::runtime_error("The Slime law chip has no board fields");
        while (slime_receive(context,order)) core.command(order);
        const auto& ports=*context.row_ports;
        if (!core.law_reply && ports.can_publish(ports.host,3,1)) {
            LawStep step;
            if (slime_receive(context,step,2)) core.law_reply=core.integrate(*context.object,step);
        }
        if (core.law_reply && ports.publish(ports.host,3,&*core.law_reply,sizeof(LawMetrics)))
            core.law_reply.reset();
        if (!core.dirty || !context.row_ports->can_publish(context.row_ports->host,1,1)) return;
        ++core.state.revision;
        core.sample_particles();
        slime_send(context,core.state);
        core.dirty=false;
    });
    const auto geometry_row=mount(1,rack,geometry_board,{{"state",in,sizeof(SlimeState)},{"scene",out,sizeof(SlimeGeometry)}},
        [sample=std::make_shared<SlimeState>(),shape=std::make_shared<SlimeGeometry>()](auto& context) {
            bool received=false;
            while (slime_receive(context,*sample)) received=true;
            if (received && context.row_ports->can_publish(context.row_ports->host,1,1)) {
                Slime::model(*sample,*shape);
                slime_send(context,*shape);
            }
        });
    // The scene row keeps the newest slime geometry and announces its revision on the Phong board's slime input,
    // where the board orders the slime's frame as its own job.
    const auto scene_row=mount(2,rack,geometry_board,{{"scene",in,sizeof(SlimeGeometry)},
        {"slime_scene",out,sizeof(std::uint64_t)}},[&core,announced=std::uint64_t{}](auto& context) mutable {
        while (slime_receive(context,core.frame)) {}
        const auto& ports=*context.row_ports;
        if (core.frame.revision>announced && ports.can_publish(ports.host,1,1)) {
            slime_send(context,core.frame.revision);
            announced=core.frame.revision;
        }
    });
    const auto dvi_row=mount(3,compute_rack.canvas,phong->table,{{"frame",in,sizeof(VideoFrame)},
        {"DVI",out,sizeof(VideoFrame)},{"VCR",out,sizeof(VideoFrame)}},[](auto& context) {
        VideoFrame frame{}, latest{};
        while (slime_receive(context,frame)) latest=frame;
        if (!latest.sequence) return;
        // The two DVI jacks use separate row ports. Each port publishes on
        // its own edge so unplugging one receiver leaves the other live.
        for (int output:{1,2})
            if (context.row_ports->can_publish(context.row_ports->host,output,1))
                slime_send(context,latest,output);
    });
    const auto video_row=mount(5,rack,geometry_board,{{"rendered frame",in,sizeof(VideoFrame)},
        {"DT mixer",out,sizeof(VideoFrame)}},[](auto& context) {
        const auto& ports=*context.row_ports;
        if (!ports.can_publish(ports.host,1,1)) return;
        VideoFrame frame{};
        if (!slime_receive(context,frame)) return;
        frame.feed=0;
        ports.publish(ports.host,1,&frame,sizeof(frame));
    });
    const auto dt_row=mount(4,rack,dt_board,{{"controls",in,sizeof(SlimeCommand)},
        {"step",out,sizeof(LawStep)},{"metrics",in,sizeof(LawMetrics)},{"room turn",in,sizeof(RoomTurn)},
        {"room clock",in,sizeof(RoomClockSample)}},[&core](auto& context) {
        if (!context.object) throw std::runtime_error("The DT System chip has no board fields");
        core.timing->execute(context);
    });
    if (room_timing_) room_timing_->dt_row=dt_row;
    // The DT board's free-running time is its room's clock, on a wire from the house clock.
    subscribe_room_clock(dt_rack_identity_+"/dt",rack,dt_board,dt_row,4);
    const auto commands=nodus_headless_declare_canvas_port(rack,"slime_command",1,1);
    const auto frames=nodus_headless_declare_canvas_port(rack,"slime_frame",1,1);
    const auto dt_commands=nodus_headless_declare_canvas_port(rack,"dt_command",1,1);
    const auto boundary=nodus_headless_canvas_root_module(rack);
    if (boundary<0 || commands<0 || frames<0 || dt_commands<0)
        throw std::runtime_error("Cannot expose Slime and DT contacts");
    slime_wire(rack,{boundary,commands,core_board,board_port(core_row)},sizeof(SlimeCommand),false);
    slime_wire(rack,{boundary,dt_commands,dt_board,board_port(dt_row)},sizeof(SlimeCommand),false);
    core.fibers[0].ends={core_board,board_port(core_row,1),geometry_board,board_port(geometry_row)};
    core.fibers[0].bytes=sizeof(SlimeState);
    slime_wire(rack,{geometry_board,board_port(geometry_row,1),geometry_board,board_port(scene_row)},sizeof(SlimeGeometry),true,2);
    core.fibers[1].ends={geometry_board,board_port(video_row,1),local_mixer.holder,board_port(local_mixer.row,0)};
    core.fibers[1].bytes=sizeof(VideoFrame);
    core.fibers[1].latest=false;
    core.fibers[2].ends={dt_board,board_port(dt_row,1),core_board,board_port(core_row,2)};
    core.fibers[2].bytes=sizeof(LawStep);
    core.fibers[2].latest=false;
    core.fibers[3].ends={core_board,board_port(core_row,3),dt_board,board_port(dt_row,2)};
    core.fibers[3].bytes=sizeof(LawMetrics);
    core.fibers[3].latest=false;
    for (auto& fiber:core.fibers) {
        if (fiber.plug.empty() || fiber.slots<2) throw std::runtime_error("Missing placed Slime optical fiber");
        core.seat_fiber(fiber,true);
    }
    slime_wire(rack,{boundary,frames,geometry_board,board_port(video_row)},sizeof(VideoFrame),true);
    auto* house_video=compute_rack.canvas;
    slime_wire(house_video,{phong->table,board_port(dvi_row,1),matrix.holder,
                            board_port(matrix.row,video_matrix_->slime_input_contact())},sizeof(VideoFrame),false,2);
    // The DT mixer's video straight to the Phong board's DVI receiver, the slime DVI cable the matrix seats and pulls.
    const auto rack_video=direct_wire(rack,local_mixer.holder,board_port(local_mixer.row,dt_video_matrix_->output_contact(0)),
        house_video,phong->table,board_port(dvi_row),{int32_t(sizeof(VideoFrame)),2,0,-1,2,0,0},"slime DVI");
    video_matrix_->attach_slime_dvi(house,rack_video,rack,*dt_video_matrix_);
    // The slime scene fiber straight to the Phong board's auxiliary input.
    direct_wire(rack,geometry_board,board_port(scene_row,1),house_video,phong->table,board_port(phong->work_row,4),
                {int32_t(sizeof(std::uint64_t)),2,2,-1,2,0,0},"slime_scene");
    if (!lab_vcr_board_.empty()) {
        BlueprintMachine::Endpoint receiver;
        add_canvas(house_video,lab_vcr_board_,empty_canvas,&receiver);
        const auto* drive=std::getenv("NODUS_PROGRAMMER_DISK");
        const auto media=(drive && *drive ? std::filesystem::u8path(drive) : folder)/"recordings";
        video_matrix_->attach_vcr(house_video,{phong->table,board_port(dvi_row,2),0,0},
                                  receiver.canvas,receiver.holder,receiver.row,media);
    }
}

void MapMachine::boot_estate_backbone(NodusHeadlessGraph* house,const std::filesystem::path& folder) {
    if (mv_backbone_package_.empty()) return;
    const auto path=folder/mv_backbone_package_;
    studio::machines::BackbonePackage package;
    std::string error;
    if (!studio::machines::read_backbone_package(path.string(),package,&error))
        throw std::runtime_error("Cannot read the estate backbone: "+error);
    // Loading the compiled solve is a system call: the shell's, at load. The row only calls it.
    const auto library=(path.parent_path()/package.library).string();
    mv_solve_library_.reset(SDL_LoadObject(library.c_str()),[](void* object) {
        if (object) SDL_UnloadObject(static_cast<SDL_SharedObject*>(object));
    });
    if (mv_solve_library_)
        package.solve=reinterpret_cast<void (*)(void**,const int32_t*)>(
            SDL_LoadFunction(static_cast<SDL_SharedObject*>(mv_solve_library_.get()),package.entry.c_str()));
    if (!package.solve) throw std::runtime_error("Cannot load the estate backbone's compiled solve "+library);
    const auto inputs=package.boundaries();
    const std::string backbone_id="estate/mv_backbone",city_id="estate/city_service";
    if (!tool_registry_global().register_tool({backbone_id,backbone_id,ToolCaps::None,{},[backbone_id,package] {
            return ToolRegistry::Factory::result_type(studio::machines::make_estate_backbone(backbone_id,package),
                                                      [](ITool* tool){delete tool;});
        }}) ||
        !tool_registry_global().register_tool({city_id,city_id,ToolCaps::None,{},
            [city_id,kv=mv_line_kv_,mva=mv_short_circuit_mva_,xr=mv_x_over_r_] {
            return ToolRegistry::Factory::result_type(studio::machines::make_city_service(city_id,kv,mva,xr),
                                                      [](ITool* tool){delete tool;});
        }}))
        throw std::runtime_error("Cannot register the estate backbone");
    const auto backbone=add_table(house,"Estate 12.47 kV backbone");
    const auto city=add_table(house,"City service");
    if (backbone<0 || city<0 || nodus_headless_bind_plugin_tool(house,backbone,backbone_id.c_str())<0 ||
        nodus_headless_bind_plugin_tool(house,city,city_id.c_str())<0)
        throw std::runtime_error("Cannot seat the estate backbone");
    mv_backbone_table_=backbone;
    mv_boundaries_=inputs;
    // The city's Norton on its wire into the backbone's first input. The wire keeps the newest pair: the backbone
    // holds the last one it read, so a boundary that has not spoken this turn keeps its last word (the tear's loss).
    const NodusHeadlessFifoConfig fifo{sizeof(studio::machines::BoundaryNorton),2,1,-1,2,0,0};
    const GP_CanvasEdgeDesc wire{city,board_port(0,0),backbone,board_port(0,0)};
    const auto edge=nodus_headless_add_edge(house,&wire,0);
    if (edge<0 || !nodus_headless_configure_edge_fifo(house,edge,&fifo))
        throw std::runtime_error("Cannot wire the city to the estate backbone");
}

void MapMachine::boot_house_power(NodusHeadlessGraph* house) {
    if (!house_power_ || !house_power_->booted()) return;
    // A transformer is the boundary of every building's power: each building with its own can on the backbone
    // gets its own power machine below it; the house keeps the rest of the records.
    std::map<std::string,std::string,std::less<>> can_of;
    if (mv_backbone_table_>=0)
        for (const auto& [transformer,building]:mv_serves_)
            if (std::ranges::find(mv_boundaries_,transformer)!=mv_boundaries_.end()) can_of[building]=transformer;
    std::vector<std::string> own;
    for (const auto& feeder:house_power_->feeders())
        if (!feeder.switched && !feeder.panel.empty() && can_of.contains(feeder.id)) own.push_back(feeder.id);
    house_power_->partition(own);
    auto& registry=tool_registry_global();
    const auto wire=[&](const GP_CanvasEdgeDesc& ends,std::size_t bytes,int slots,bool latest,const std::string& what) {
        const auto edge=nodus_headless_add_edge(house,&ends,0);
        const NodusHeadlessFifoConfig fifo{int32_t(bytes),slots,latest?slots:0,-1,2,0,0};
        if (edge<0 || !nodus_headless_configure_edge_fifo(house,edge,&fifo))
            throw std::runtime_error("Cannot wire the "+what);
    };
    const auto boundary=nodus_headless_canvas_root_module(house);
    if (boundary<0) throw std::runtime_error("The house canvas has no boundary for its power machines");
    for (std::size_t k=0;k<house_power_->building_count();++k) {
        const auto& building=house_power_->building(k);
        const auto id="nodus.studio.power."+building;
        registry.unregister_tool(id);
        if (!registry.register_tool({id,id,ToolCaps::None,{},[id,core=house_power_->machine(k)] {
                return ToolRegistry::Factory::result_type(studio::machines::make_house_power(id,core),
                                                          [](ITool* tool){delete tool;});
            }}))
            throw std::runtime_error("Cannot register the "+building+" power machine");
        auto title=building+" power";
        if (title[0]>='a' && title[0]<='z') title[0]=char(title[0]-'a'+'A');
        const auto table=add_table(house,title);
        if (table<0 || nodus_headless_bind_plugin_tool(house,table,id.c_str())<0)
            throw std::runtime_error("Cannot seat the "+building+" power machine");
        if (k==0) {
            house_power_table_=table;
            // The house's small generator card on wires: its reading in, the run and demand back to it.
            if (has_generator_card()) {
                char error[256]{};
                const NodusHeadlessFifoConfig request{int32_t(sizeof(studio::machines::GeneratorLinkRequest)),2,2,-1,2,0,0};
                const NodusHeadlessFifoConfig reading{int32_t(sizeof(studio::machines::GeneratorLinkReading)),2,2,-1,2,0,0};
                if (nodus_headless_connect_across(house,table,board_port(0,7),generator_card.graph,generator_card.table,
                        board_port(generator_card.link_row,0),"generator_request",&request,error,sizeof(error))<0 ||
                    nodus_headless_connect_across(generator_card.graph,generator_card.table,
                        board_port(generator_card.link_row,1),house,table,board_port(0,6),"generator_reading",&reading,
                        error,sizeof(error))<0)
                    throw std::runtime_error(std::string("Cannot wire the generator card to the house power: ")+error);
            }
        }
        // Its time: its building's clock (the house's power sits in the generator room), on a wire from the house clock.
        if (room_timing_) subscribe_room_clock((k==0?std::string("generator"):building)+"/power",house,table,0,0);
        // Its supply: its transformer's secondary on the estate backbone, and what it draws there back as a Norton.
        const std::string transformer=k==0?"house-padmount":can_of.at(building);
        if (mv_backbone_table_>=0) {
            const auto found=std::ranges::find(mv_boundaries_,transformer);
            if (found==mv_boundaries_.end()) throw std::runtime_error("The estate backbone has no "+transformer);
            const auto at=int(found-mv_boundaries_.begin());
            // The backbone's pins: a Norton input per boundary but the recloser (second in its order), the
            // recloser's command, then a volts output per boundary.
            const int norton_in=at-1;
            const int volts_out=int(mv_boundaries_.size())-1+1+at;
            wire({mv_backbone_table_,board_port(0,volts_out),table,board_port(0,1)},
                 sizeof(studio::machines::BoundaryVolts),2,true,building+" power service volts");
            wire({table,board_port(0,3),mv_backbone_table_,board_port(0,norton_in)},
                 sizeof(studio::machines::BoundaryNorton),2,true,building+" power service Norton");
        }
        // The game's hands in, and its state out: the house canvas's own ports, which the shell uses.
        const auto order_port=building+"_power_order",state_port=building+"_power_state";
        const auto orders=nodus_headless_declare_canvas_port(house,order_port.c_str(),1,1);
        const auto state=nodus_headless_declare_canvas_port(house,state_port.c_str(),0,1);
        if (orders<0 || state<0) throw std::runtime_error("Cannot expose the "+building+" power machine's ports");
        wire({boundary,orders,table,board_port(0,2)},sizeof(studio::machines::HousePowerOrder),64,false,
             building+" power orders");
        wire({table,board_port(0,4),boundary,state},sizeof(studio::machines::HousePowerModel*),4,false,
             building+" power state");
        house_power_->connect(k,[house,order_port](const studio::machines::HousePowerOrder& order) {
            return nodus_headless_canvas_port_publish(house,order_port.c_str(),&order,sizeof(order))!=0;
        });
    }
}

bool MapMachine::take_energy() {
    if (energy_.table<0 || !house_canvas) return false;
    studio::machines::EnergyReading reading;
    size_t bytes{};
    bool taken=false;
    while (nodus_headless_canvas_port_consume(house_canvas,"energy_state",&reading,sizeof(reading),&bytes))
        if (bytes==sizeof(reading)) energy_reading_=reading, taken=true;
    return taken;
}

bool MapMachine::take_house_power() {
    if (!house_power_ || !house_canvas) return false;
    bool changed=false;
    for (std::size_t k=0;k<house_power_->building_count();++k) {
        const auto port=house_power_->building(k)+"_power_state";
        studio::machines::HousePowerModel* state{};
        size_t bytes{};
        while (nodus_headless_canvas_port_consume(house_canvas,port.c_str(),&state,sizeof(state),&bytes))
            if (bytes==sizeof(state)) changed=house_power_->take(k,state) || changed;
    }
    return changed;
}

void MapMachine::boot_room_timing(NodusHeadlessGraph* house,const BlueprintMachine::Endpoint& map,
                                  const std::filesystem::path& folder) {
    auto& timing=*room_timing_;
    timing.destination=place(timing.room);
    if (!timing.desk_room_name.empty()) {
        timing.desk_room=place(timing.desk_room_name);
        if (timing.desk_room<0 || timing.desk_boards[0].empty() || timing.desk_boards[1].empty())
            throw std::runtime_error("The Blueprint Desk needs both timers on its authored room clock");
    }
    if (!slime_ || !timing.rack.canvas || timing.destination<0)
        throw std::runtime_error("The room timing card needs its placed DT rack and map room");
    timing.neighbors.resize(places.size());
    for (const auto& crossing:crossings) {
        const auto a=std::size_t(place(crossing.from)), b=std::size_t(place(crossing.to));
        timing.neighbors.at(a).push_back(b);
        timing.neighbors.at(b).push_back(a);
    }
    const auto mount=[&](NodusHeadlessGraph* graph,int holder,const char* id,
                         std::vector<SlimeRow::Port> ports,SlimeRow::Run run) {
        if (!tool_registry_global().register_tool({id,id,ToolCaps::None,{},
            [id,ports=std::move(ports),run=std::move(run)] {
                return ToolRegistry::Factory::result_type(new SlimeRow(id,ports,run),[](ITool* tool){delete tool;});
            }})) throw std::runtime_error(std::string("Cannot register ")+id);
        timing.registered.emplace_back(id);
        const auto row=nodus_headless_bind_plugin_tool(graph,holder,id);
        if (row<0) throw std::runtime_error(std::string("Cannot mount ")+id);
        return row;
    };
    const auto column=[](NodusHeadlessGraph* graph,int module,const std::string& name,
                         const char* type,std::size_t width) {
        std::uint64_t count{};
        const char* storage{};
        auto* value=nodus_headless_module_object_field(graph,module,name.c_str(),&count,&storage);
        if (!value || count!=width || !storage || std::string_view(storage)!=type)
            throw std::runtime_error("Room timing board field differs from its contract: "+name);
        return value;
    };
    constexpr auto input=ToolPortKind::Argument, output=ToolPortKind::Return;
    timing.graph=house;
    const auto owner=add_table(house,timing.clock_board);
    const auto count=std::to_string(places.size());
    const auto clock_class=std::string("nodus.table-class.v1\nclass HouseClock\nfield room_seconds float64 ")+count+
        "\nfield room_rate float64 "+count+"\nfield player_distance int64 "+count+"\n";
    if (owner<0 || !nodus_headless_set_module_class(house,owner,clock_class.c_str()))
        throw std::runtime_error("Cannot mount the House Clock PCB");
    timing.seconds={static_cast<double*>(column(house,owner,"room_seconds","float64",places.size())),places.size()};
    timing.rates={static_cast<double*>(column(house,owner,"room_rate","float64",places.size())),places.size()};
    timing.distances={static_cast<int64_t*>(column(house,owner,"player_distance","int64",places.size())),places.size()};
    std::ranges::fill(timing.rates,1.);
    std::ranges::fill(timing.distances,-1);
    std::vector<SlimeRow::Port> clock_ports{{"player_place",input,sizeof(int64_t)},
        {"room_realtime",output,sizeof(RoomClockSample)},{"room_proximity",output,sizeof(uint64_t)},
        {"structural_clock",output,sizeof(RoomClockSample)},{"breakage_clock",output,sizeof(RoomClockSample)}};
    // One pin per board timing card: the clock of the board's room.
    for (auto& [_,board]:timing.board_clocks) {
        board.pin=int(clock_ports.size());
        clock_ports.push_back({"board_clock",output,sizeof(RoomClockSample)});
    }
    const auto clock=mount(house,owner,"nodus.studio.house_clock",std::move(clock_ports),
        [&timing](auto& context){timing.tick_clock(context);});
    timing.clock_owner=owner;
    timing.clock_row=clock;
    for (auto& [identity,board]:timing.board_clocks)
        direct_wire(house,owner,board_port(clock,board.pin),board.graph,board.table,board_port(board.row,board.input),
                    {int32_t(sizeof(RoomClockSample)),4,4,-1,2,0,0},("board_clock "+identity).c_str());

    const auto location=mount(map.canvas,table,"nodus.studio.map.clock_location",{{"player_place",output,sizeof(int64_t)}},
        [previous=int64_t{-1}](auto& context) mutable {
            const auto& fields=*context.object;
            uint64_t count{};
            const char* storage{};
            auto* at=static_cast<const int64_t*>(fields.field(fields.host,"at",&count,&storage));
            if (!at || count!=1 || *at==previous) return;
            const auto& ports=*context.row_ports;
            if (ports.can_publish(ports.host,0,1)) {
                slime_send(context,*at,0);
                previous=*at;
            }
        });
    direct_wire(map.canvas,table,board_port(location),house,owner,board_port(clock),
                {int32_t(sizeof(int64_t)),4,0,-1,2,0,0},"clock_player_place");
    const auto& rack=timing.rack;

    timing.load_card_law(folder);
    const auto card=add_table(rack.canvas,timing.card);
    timing.bind_gate(timing.slime_gate,rack.canvas,card);
    const auto gate=mount(rack.canvas,card,"nodus.studio.room_timing_card",
        {{"room_realtime",input,sizeof(RoomClockSample)},{"turn",output,sizeof(RoomTurn)}},
        [&timing](auto& context){timing.tick_card(context);});
    direct_wire(house,owner,board_port(clock,1),rack.canvas,card,board_port(gate),
                {int32_t(sizeof(RoomClockSample)),4,0,-1,2,0,0},"room_realtime");
    auto& controller=*slime_->timing;
    slime_wire(rack.canvas,{card,board_port(gate,1),controller.module,board_port(timing.dt_row,3)},sizeof(RoomTurn),false,4);
    controller.room_wired=true;
}

void MapMachine::boot_desk_timing(NodusHeadlessGraph* house,const BlueprintMachine::Endpoint& desk) {
    if (!room_timing_ || room_timing_->desk_room<0) return;
    auto& timing=*room_timing_;
    constexpr std::array ids{"nodus.studio.structure.timer","nodus.studio.breakage.timer"};
    constexpr std::array names{"structural_clock","breakage_clock"};
    for (std::size_t index=0;index<ids.size();++index) {
        const auto* id=ids[index];
        auto& gate=timing.desk_gates[index];
        const auto table=add_table(desk.canvas,timing.desk_boards[index]);
        timing.bind_gate(gate,desk.canvas,table);
        *gate.frequency=1./timing.desk_periods[index];
        const auto step=[&timing,&gate](ToolStackContext& context) {
            RoomClockSample sample;
            while (slime_receive(context,sample)) gate.evaluate(timing.law,sample);
            // A granted turn goes on the timer's wire to the machine it paces (the pond ground).
            const auto& ports=*context.row_ports;
            const std::uint8_t pulse=1;
            if (gate.ready && ports.can_publish(ports.host,1,1) && ports.publish(ports.host,1,&pulse,sizeof(pulse)))
                gate.ready=false;
        };
        if (!tool_registry_global().register_tool({id,id,ToolCaps::None,{},[id,step] {
            return ToolRegistry::Factory::result_type(new SlimeRow(id,
                {{"room_realtime",ToolPortKind::Argument,sizeof(RoomClockSample)},
                 {"turn",ToolPortKind::Return,1}},step),[](ITool* tool){delete tool;});
        }})) throw std::runtime_error(std::string("Cannot register ")+id);
        timing.registered.emplace_back(id);
        const auto row=nodus_headless_bind_plugin_tool(desk.canvas,table,id);
        if (row<0) throw std::runtime_error("Cannot connect a Blueprint Desk timer");
        desk_turns_[index]={desk.canvas,table,row};
        direct_wire(house,timing.clock_owner,board_port(timing.clock_row,3+int(index)),desk.canvas,table,board_port(row),
                    {int32_t(sizeof(RoomClockSample)),4,0,-1,2,0,0},names[index]);
    }
}


std::vector<MapMachine::RoomClockReading> MapMachine::room_clocks() const {
    std::vector<RoomClockReading> clocks;
    if (!room_timing_ || !room_timing_->graph) return clocks;
    const auto& timing=*room_timing_;
    clocks.reserve(places.size());
    for (std::size_t index=0;index<places.size();++index)
        clocks.push_back({places[index].name,timing.seconds[index],timing.rates[index],timing.rate(index),
                          int(timing.distances[index])});
    return clocks;
}

std::optional<double> MapMachine::room_seconds(std::string_view room) const {
    if (!room_timing_ || !room_timing_->graph) return std::nullopt;
    for (std::size_t index=0;index<places.size();++index)
        if (places[index].name==room) return room_timing_->seconds[index];
    return std::nullopt;
}

bool MapMachine::adjust_room_clock(std::string_view room,int steps) {
    if (!room_timing_) return false;
    const auto index=place(std::string(room));
    if (index<0) return false;
    auto& rate=room_timing_->rates[std::size_t(index)];
    rate=std::clamp(std::ldexp(rate,steps),1./64.,16.);
    return true;
}

bool MapMachine::toggle_room_priority() {
    if (!room_timing_) return false;
    return room_timing_->priority=!room_timing_->priority;
}

bool MapMachine::toggle_room_scheduling() {
    if (!room_timing_ || !slime_) return false;
    auto& timing=*slime_->timing;
    timing.elapsed=0.;
    return timing.room_scheduled=!timing.room_scheduled;
}

bool MapMachine::room_priority_enabled() const { return room_timing_ && room_timing_->priority; }
bool MapMachine::room_scheduling_enabled() const { return slime_ && slime_->timing->room_scheduled; }
int MapMachine::room_gate_ratio() const { return room_timing_ ? int(*room_timing_->slime_gate.divisor) : 0; }

bool MapMachine::adjust_room_gate(int steps) {
    if (!room_timing_) return false;
    auto& divisor=*room_timing_->slime_gate.divisor;
    divisor=std::clamp(divisor+steps,1.,1024.);
    return true;
}

std::uint64_t MapMachine::scheduled_toy_steps() const { return slime_ ? slime_->steps : 0; }

void MapMachine::verify_room_timing(std::ostream& report) {
    if (!room_timing_ || !slime_ || !view_rack)
        throw std::runtime_error("Room timing verification needs the House Clock, DT rack and Geometry Filter");
    auto& board=*room_timing_;
    auto& dt=*slime_->timing;
    const auto original_player=*field("at");
    const auto room=std::size_t(board.destination);
    const double window=dt.window, cap=dt.limit, frequency=*board.slime_gate.frequency;
    const auto skip=[&] {
        int value{};
        if (!gp_canvas_get_module_exec_skip_count(nodus_headless_canvas_context(slime_->rack),dt.module,&value))
            throw std::runtime_error("Cannot read the DT table's native gate ratio");
        return value;
    };
    const auto native_ratio=skip();
    const auto start=board.last_reference.value_or(0.);
    double reference=start;
    const auto advance=[&](double seconds,int turns) {
        const auto due=dt.clock_due, returned=dt.clock_returned, offers=dt.clock_offers;
        for (int turn=0;turn<turns;++turn) {
            board.reference_fixture=(reference+=seconds);
            idle(0.);
        }
        return std::array{dt.clock_due-due,dt.clock_returned-returned,dt.clock_offers-offers};
    };
    *board.slime_gate.frequency=1.;
    board.seconds[room]=0.;
    advance(0.,8);
    const auto normal=advance(.25,16);
    if (!adjust_room_clock(board.room,-1)) throw std::runtime_error("Cannot slow the laboratory room clock");
    const auto slow=advance(.25,16);
    if (normal[0]!=4 || slow[0]!=2 || normal[1] || slow[1] || skip()!=native_ratio ||
        dt.window!=window || dt.limit!=cap)
        throw std::runtime_error("A room rate change did not preserve the DT interval and Nodus cadence");
    report << "Clinical lab 1.0x to 0.5x: " << normal[0] << " to " << slow[0]
           << " deadlines in four reference seconds. DT window " << window*1000.
           << " ms, maximum step " << cap*1000. << " ms, Nodus ratio 1/"
           << native_ratio+1 << " throughout.\n";
    adjust_room_gate(2);
    const auto gated=advance(.25,24);
    if (gated[0]!=3 || gated[1]!=16 || gated[2]!=24 || skip()!=native_ratio ||
        dt.window!=window || dt.limit!=cap)
        throw std::runtime_error("The card gate did not return two turns out of three at the same room rate");
    report << "Card gate 1/3 returned " << gated[1] << " of " << gated[2] << " opportunities. "
           << gated[0] << " deadlines in six reference seconds at 0.5x.\n";
    *field("at")=place("bright_studio");
    toggle_room_priority();
    advance(0.,8);
    const auto distance=board.distances[room];
    if (distance<=0 || board.rate(room)!=std::ldexp(.5,-int(distance)) || !view_rack->room_proximity_received())
        throw std::runtime_error("The live room priority did not reach the Geometry Filter");
    report << "Bright studio to clinical lab: " << distance << " map crossings, laboratory rate "
           << board.rate(room) << "x. Geometry Filter received the room-distance packet.\n";
    toggle_room_priority();
    adjust_room_clock(board.room,1);
    adjust_room_gate(-2);
    if (board.desk_room>=0) {
        const auto installed=[&](std::string_view name) -> const auto& {
            const auto found=std::ranges::find_if(socketed_boards,[&](const auto& item) {
                return item.second.design.machine==name;
            });
            if (found==socketed_boards.end() || !found->second.active_chip || found->second.work_gate.empty())
                throw std::runtime_error("The Blueprint Desk is missing its fitted "+std::string(name)+" chip");
            return *found;
        };
        const auto& [integrity_id,integrity_board]=installed("structure-integrity");
        const auto& [breakage_id,breakage_board]=installed("structure-breakage");
        const auto integrity_work=integrity_board.evaluations, breakage_work=breakage_board.evaluations;
        const auto integrity=board.desk_gates[0].grants, breakage=board.desk_gates[1].grants;
        advance(.5,40);
        if (board.desk_gates[0].grants-integrity!=2 || board.desk_gates[1].grants-breakage!=2 ||
            integrity_board.evaluations!=integrity_work || breakage_board.evaluations!=breakage_work)
            throw std::runtime_error("Blueprint Desk timers did not each offer two turns in twenty room seconds");
        std::array<double,3> load{};
        std::array<double,2> damage{};
        // Request now, read later: each work order is answered on a granted turn, and its outputs come back on
        // the card's report wire.
        const auto ask=[&](const std::string& id,const auto& board,auto work,auto& out,std::uint64_t before) {
            socket_card_outputs(id,work,out);
            for (int turn=0;turn<8 && board.evaluations==before;++turn) advance(.5,40);
            return board.evaluations==before+1 && socket_card_outputs(id,work,out);
        };
        if (!ask(integrity_id,integrity_board,std::array{20.,60.,40.,100.,1.},load,integrity_work) ||
            !ask(breakage_id,breakage_board,std::array{load[2],0.,1.,1.},damage,breakage_work) ||
            std::abs(load[2]-1.2)>1e-9 || std::abs(damage[0]-.2)>1e-9)
            throw std::runtime_error("The timed Blueprint Desk work did not run on both fitted chips");
        report << "Blueprint Desk Structural Analysis and Breakage each offered two turns in twenty room seconds. "
                  "Fitted native chips stayed idle between work orders and solved a 1.2 load ratio and 0.2 damage.\n";
    }
    *board.slime_gate.frequency=frequency;
    *field("at")=original_player;
    board.reference_fixture.reset();
    board.last_reference.reset();
    idle(0.);
}

void MapMachine::feed_slime(double dt) {
    if (!slime_ || !slime_->rack || !(dt>0.)) return;
    if (auto* vcr=video_matrix_->recorder()) vcr->advance(dt);
}

bool MapMachine::dt_local_clock() const {
    return slime_ && slime_->local_clock;
}

bool MapMachine::is_dt_table(const NodusHeadlessGraph* graph,int module) const {
    return slime_ && slime_->timing && slime_->rack==graph && slime_->timing->module==module;
}

bool MapMachine::adjust_table_cadence(NodusHeadlessGraph* graph,int module,int steps) {
    auto* context=nodus_headless_canvas_context(graph);
    int skip{};
    if (!gp_canvas_get_module_exec_skip_count(context,module,&skip)) return false;
    const auto limit=std::numeric_limits<int>::max();
    const auto next=std::clamp(int64_t(skip)+steps,int64_t{0},int64_t(limit));
    return gp_canvas_set_module_exec_skip_count(context,module,int(next));
}

bool MapMachine::slime_control(std::string_view action,int steps) {
    if (!slime_ || !slime_->rack) return false;
    if (action=="dt_delay") return adjust_table_cadence(slime_->rack,slime_->timing->module,steps);
    const auto dial=std::ranges::find(slime_dials,action);
    int pin=int(dial-slime_dials.begin());
    if (dial==slime_dials.end()) {
        const auto button=std::ranges::find(slime_buttons,action);
        if (button==slime_buttons.end() || steps) return false;
        pin+=int(button-slime_buttons.begin());
    } else if (!slime_->dials[pin].installed) return false;
    const SlimeCommand order{0.,pin,steps ? steps : 1};
    const bool dt=action=="dt_window" || action=="dt_max_step" || action=="run" || action=="step";
    return nodus_headless_canvas_port_publish(slime_->rack,dt ? "dt_command" : "slime_command",&order,sizeof(order)) != 0;
}

std::optional<double> MapMachine::slime_position(std::string_view action) const {
    if (!slime_) return std::nullopt;
    if (action=="dt_delay") {
        int skip{};
        if (!gp_canvas_get_module_exec_skip_count(nodus_headless_canvas_context(slime_->rack),slime_->timing->module,&skip))
            return std::nullopt;
        return double(skip)/(double(skip)+4.);
    }
    const auto dial=std::ranges::find(slime_dials,action);
    if (dial==slime_dials.end()) return std::nullopt;
    const auto& setting=slime_->dials[dial-slime_dials.begin()];
    if (!setting.installed) return std::nullopt;
    const auto value=action=="dt_window" ? slime_->timing->window :
        action=="dt_max_step" ? slime_->timing->limit : setting.value;
    return (value-setting.low)/(setting.high-setting.low);
}

const SlimeGeometry* MapMachine::slime_geometry() const {
    return slime_ && slime_->frame.revision ? &slime_->frame : nullptr;
}

std::string MapMachine::slime_readout(std::string_view action) const {
    if (!slime_) return {};
    if (action=="dt_delay") {
        int skip{};
        if (!gp_canvas_get_module_exec_skip_count(nodus_headless_canvas_context(slime_->rack),slime_->timing->module,&skip))
            return {};
        return "1 / "+std::to_string(int64_t(skip)+1);
    }
    if (action=="hold") return slime_->held ? "Held" : "Released";
    if (action=="run") return slime_->timing->running ? "Running" : "Paused";
    if (action=="dt_window" || action=="dt_max_step" || action=="dt_proposed") {
        const double seconds=action=="dt_window" ? slime_->timing->window :
            action=="dt_max_step" ? slime_->timing->limit : slime_->timing->next;
        if (!(seconds>0.)) return "--";
        std::ostringstream label;
        label << std::fixed << std::setprecision(2) << seconds*1000. << " ms";
        return label.str();
    }
    if (action=="dt_substeps") return std::to_string(slime_->timing->last_substeps);
    if (action=="step") return slime_->timing->running ? "Pause to step" : "Advance "+slime_readout("dt_window");
    const auto pin=std::ranges::find(slime_dials,action);
    if (pin==slime_dials.end()) return {};
    const auto index=std::size_t(pin-slime_dials.begin());
    const auto& dial=slime_->dials[index];
    if (!dial.installed) return {};
    if (action=="break_mode") return slime_break_modes[std::size_t(slime_->break_mode())];
    if (action=="particle_scene") {
        const auto card=slime_->card;
        return std::string(slime_scenes[std::size_t(dial.value)]) +
            (card==Slime::empty ? " · card removed" : card==Slime::batch ? " · batch card" : " · scalar card");
    }
    constexpr std::array units{" px"," px"," px/s"," px/s","%"," px"," px"," px"," px",""," px","%","%","%"," px/s","%"};
    std::ostringstream out;
    out << dial.value*(std::string_view(units[index])=="%" ? 100. : 1.) << units[index];
    return out.str();
}

void MapMachine::verify_slime(std::ostream& receipt,
                              const std::function<void(std::string_view,int)>& use_control) {
    if (!slime_geometry()) throw std::runtime_error("The Slime Geometry board did not receive the LLVM core state");
    auto& core=*slime_;
    auto& timing=*core.timing;
    auto* graph=nodus_headless_canvas_context(core.rack);
    const std::array<int32_t,2> edges{gp_canvas_find_edge(graph,&core.fibers[2].ends),
                                      gp_canvas_find_edge(graph,&core.fibers[3].ends)};
    const auto observer=nodus_headless_meta_create(core.rack,edges.data(),int32_t(edges.size()),0);
    if (!observer) throw std::runtime_error("Missing the optical DT step and metrics FIFOs");
    const auto settle=[&] { for (int tick=0;tick<12;++tick) idle(0.); };
    const auto operate=[&](std::string_view action,int steps) {
        use_control(action,steps);
        settle();
    };
    settle();
    const auto initial=core.state.strand;
    const auto before=core.steps;
    idle(timing.window);
    for (int tick=0;tick<8 && (core.steps==before || core.frame.revision!=core.state.revision);++tick) idle(0.);
    if (core.steps!=before+1 || core.state.strand.x==initial.x ||
        !std::isfinite(core.state.strand.y) || core.frame.revision!=core.state.revision) {
        std::ostringstream error;
        error << "Slime fixed-step state: steps " << before << " to " << core.steps << ", x "
              << initial.x << " to " << core.state.strand.x << ", state revision "
              << core.state.revision << ", Phong revision " << core.frame.revision;
        throw std::runtime_error(error.str());
    }
    if (!slime_control("size",-100) || !slime_control("length",-100) || !slime_control("pointer_x",100) ||
        !slime_control("pointer_y",-14) || !slime_control("hold",0))
        throw std::runtime_error("Slime Core panel input did not reach its board");
    const auto splits=core.splits;
    for (int tick=0;tick<250 && core.splits==splits;++tick) idle(.004);
    if (core.splits==splits ||
        std::ranges::none_of(core.state.drops,[](const auto& drop) { return drop.radius>0.; }) ||
        core.fill!=0.)
        throw std::runtime_error("The Slime chip did not split off a drop and reset refill");
    if (!slime_control("run",0)) throw std::runtime_error("DT System did not accept Pause");
    settle();
    const auto paused=core.steps;
    idle(.032);
    settle();
    if (core.steps!=paused) throw std::runtime_error("Slime Core continued to step while paused");
    receipt << "Interpreted RK4 dt chip, seated LLVM Slime law, Geometry FIFO, drop break-off, refill reset and Pause verified.\n";
    if (!slime_control("hold",0) || !slime_control("size",17) || !slime_control("length",29) ||
        !slime_control("pointer_y",14) || !slime_control("pointer_x",-16) || !slime_control("reset",0))
        throw std::runtime_error("Cannot restore the Slime Core defaults");
    if (core.has_event_card()) {
        const auto saved_dials=core.dials;
        operate("initial_x",4);
        operate("initial_fill",-5);
        operate("size",-100);
        operate("length",-100);
        operate("break_margin",-100);
        operate("drop_scale",-4);
        operate("drop_carry",-6);
        operate("reset_scale",-4);
        operate("reset_kick",4);
        operate("refill_after_break",6);
        operate("break_mode",-2);
        operate("reset",0);
        const auto start=core.state.strand;
        const auto start_fill=core.fill;
        const auto event_count=core.splits;
        operate("step",0);
        idle(.032);
        const auto extended=core.state.strand;
        if (start.x!=saved_dials[0].value+32. || std::abs(start_fill-.75)>1e-9 ||
            core.steps!=paused+1 || extended.x==start.x || core.splits!=event_count)
            throw std::runtime_error("Slime start dials, disabled break or single-step did not take effect");

        const auto check_reset=[&] {
            const auto& strand=core.state.strand;
            if (std::abs(strand.x-.25*extended.x)>1e-9 || std::abs(strand.y-.25*extended.y)>1e-9 ||
                strand.vx!=0. || strand.vy!=-300. || std::abs(core.fill-.30)>1e-9)
                throw std::runtime_error("Slime Core did not apply the programmed reset");
        };
        operate("break_mode",1);
        operate("reset",0);
        operate("step",0);
        check_reset();
        if (core.splits!=event_count+1 ||
            std::ranges::any_of(core.state.drops,[](const auto& drop) { return drop.radius>0.; }))
            throw std::runtime_error("Slime reset-only mode produced a drop");

        operate("break_mode",1);
        operate("reset",0);
        operate("step",0);
        check_reset();
        const auto& drop=core.state.drops.front();
        if (core.splits!=event_count+2 || drop.x!=extended.x || drop.y!=extended.y ||
            std::abs(drop.vx-.2*extended.vx)>1e-9 || std::abs(drop.vy-.2*extended.vy)>1e-9 ||
            std::abs(drop.radius-.66*extended.radius*(.45+.55*start_fill))>1e-9) {
            std::ostringstream error;
            error.precision(17);
            error << "Slime programmed drop: " << core.splits-event_count << " splits, position "
                  << drop.x << ", " << drop.y << " (expected " << extended.x << ", " << extended.y
                  << "), velocity " << drop.vx << ", " << drop.vy << " (expected "
                  << .2*extended.vx << ", " << .2*extended.vy << "), radius " << drop.radius
                  << " (expected " << .66*extended.radius*(.45+.55*start_fill) << ")";
            throw std::runtime_error(error.str());
        }

        operate("break_margin",15);
        operate("reset",0);
        operate("step",0);
        if (core.splits!=event_count+2 || core.state.strand.x!=extended.x)
            throw std::runtime_error("Slime break ignored the increased threshold");
        core.dials=saved_dials;
        operate("reset",0);
        receipt << "Slime faceplate reset applies the start dials. A paused Step advances 4 ms. "
                << "All three break modes, the adjusted threshold, drop size and speed, "
                << "and the programmed reset position, velocity and fill verified.\n";
    }
    const double original_window=timing.window, original_cap=timing.limit;
    const auto initial_vx=core.dials[2].value;
    if (!slime_control("dt_window",2) || !slime_control("dt_max_step",-1) ||
        !slime_control("initial_vx",20) || !slime_control("reset",0) || !slime_control("step",0))
        throw std::runtime_error("Cannot adjust the DT System for the adaptive check");
    settle();
    if (timing.window<=original_window || timing.limit>=original_cap ||
        timing.last_substeps<2 || !(timing.next>0. && timing.next<timing.limit))
        throw std::runtime_error("Slime did not adapt its managed substeps from measured speed");
    receipt << "Adaptive Slime window " << timing.window*1000. << " ms, cap " << timing.limit*1000.
            << " ms, next proposal " << timing.next*1000. << " ms across " << timing.last_substeps << " substeps.\n";
    if (!slime_control("dt_window",-2) || !slime_control("dt_max_step",1) ||
        !slime_control("initial_vx",int(std::round((initial_vx-core.dials[2].value)/core.dials[2].step))) ||
        !slime_control("reset",0))
        throw std::runtime_error("Cannot restore the Slime dt controls");
    if (core.card_socket) {
        const auto socket=*core.card_socket, scalar=*core.scalar_item, batch=*core.batch_item;
        operate("particle_scene",1);
        operate("reset",0);
        if (core.card!=Slime::scalar || core.state.cloud.count!=SLIME_PARTICLE_COUNT)
            throw std::runtime_error("The scalar Slime card did not seed the particle scene");
        const auto initial=core.particles->view.port[SL_X][0];
        operate("step",0);
        const auto reference=core.particles->view.port[SL_X][0];
        if (reference==initial) throw std::runtime_error("The scalar card did not move the particles");
        if (use_inventory_part(socket)!=1 || use_inventory_part(batch)!=1 ||
            !equip_inventory_item(batch) || use_inventory_part(socket)!=2)
            throw std::runtime_error("Cannot fit the Slime batch card from its spare bin");
        operate("reset",0);
        operate("step",0);
        if (core.card!=Slime::batch ||
            std::abs(core.particles->view.port[SL_X][0]-reference)>1e-9)
            throw std::runtime_error("The seated batch card did not reproduce the scalar particle step");
        if (use_inventory_part(socket)!=1 || !equip_inventory_item(scalar) || use_inventory_part(socket)!=2)
            throw std::runtime_error("Cannot refit the default Slime scalar card");
        operate("particle_scene",-1);
        operate("reset",0);
        receipt << "Ran the 65,536-particle scene, swapped the scalar and batch cards through inventory, "
                << "and verified matching motion through both cards.\n";
    }
    operate("run",0);
    settle();
    std::array<uint64_t,GP_META_SNAPSHOT_HEADER_WORDS+2*GP_META_RECORD_WORDS> traffic{};
    const auto recorded=nodus_headless_meta_snapshot(core.rack,observer,traffic.data(),int32_t(traffic.size()));
    nodus_headless_meta_destroy(core.rack,observer);
    if (recorded!=traffic.size())
        throw std::runtime_error("Cannot read the DT link's Nodus observations");
    for (std::size_t lane=0;lane<edges.size();++lane) {
        const auto offset=GP_META_SNAPSHOT_HEADER_WORDS+lane*GP_META_RECORD_WORDS;
        if (!traffic[offset+GP_META_REC_WRITE_SEQ] || !traffic[offset+GP_META_REC_READ_SEQ])
            throw std::runtime_error("No packet crossed a DT System optical FIFO");
    }
    receipt << "Nodus observed live step requests and measured replies on the separate timing rack's lossless links.\n";
}

void MapMachine::record(const std::string& key, std::istream& row) {
    const auto vector = [&](Vec& v) { row >> v[0] >> v[1] >> v[2]; };
    if (key.starts_with("map_compute_")) {
        if (!compute) compute = std::make_shared<ComputeRack>();
        compute->record(key, row);
    } else if (key.starts_with("map_rest_")) {
        if (!rest_route) rest_route = std::make_unique<RestRouteService>();
        rest_route->record(key,row);
    } else if (key == "map_blueprint") {
        std::string board;
        row >> std::quoted(board) >> std::quoted(blueprint_map);
        blueprint_machine = std::make_shared<BlueprintMachine>(std::move(board));
    } else if (key == "map_blueprint_video") {
        row >> std::quoted(blueprint_video_board);
    } else if (key == "map_blueprint_video_buffer") {
        if (!(row >> std::quoted(blueprint_video_buffer) >> blueprint_video_slots) ||
            blueprint_video_buffer.empty() || blueprint_video_slots < 1)
            throw std::runtime_error("Invalid projector video buffer board");
    } else if (key == "map_video_matrix") {
        if (!(row >> std::quoted(video_matrix_board_) >> std::quoted(video_feed_boards_[0])
                  >> std::quoted(video_feed_boards_[1]) >> video_feed_slots_) ||
            video_feed_slots_ < 2 || video_feed_boards_[0] == video_feed_boards_[1])
            throw std::runtime_error("Invalid live video board assembly");
    } else if (key == "map_video_console_buffer") {
        if (!(row >> std::quoted(video_feed_boards_[VideoMatrix::map_console_feed]) >> std::quoted(map_dvi_plug_)))
            throw std::runtime_error("Missing the placed Map Console video buffer");
    } else if (key == "map_video_lab_tv") {
        if (!(row >> std::quoted(lab_tv_board_) >> std::quoted(lab_tv_plug_)) ||
            lab_tv_board_.empty() || lab_tv_plug_.empty())
            throw std::runtime_error("Missing the Lab TV DVI assembly");
    } else if (key == "map_video_lab_vcr") {
        if (!(row >> std::quoted(lab_vcr_board_) >> std::quoted(lab_vcr_plug_)) ||
            lab_vcr_board_.empty() || lab_vcr_plug_.empty())
            throw std::runtime_error("Missing the Lab VCR DVI assembly");
    } else if (key == "map_video_slime_buffer") {
        if (!(row >> std::quoted(video_feed_boards_[VideoMatrix::slime_feed]) >> std::quoted(slime_dvi_plug_)))
            throw std::runtime_error("Missing the placed Slime video buffer");
    } else if (key == "map_slime_core") {
        if (!slime_) slime_=std::make_shared<Slime>();
        else if (!slime_->core.empty()) throw std::runtime_error("Duplicate Slime Core");
        auto& slime=*slime_;
        std::string pins;
        if (!(row >> std::quoted(slime.core) >> std::quoted(slime.geometry)
                  >> std::quoted(slime.library) >> std::quoted(slime.entry)) || !std::getline(row,pins))
            throw std::runtime_error("Invalid Slime LLVM socket");
        std::istringstream port_stream(pins);
        for (std::string pin;port_stream >> pin;) slime.order.push_back(std::move(pin));
        if (slime.order.size()!=slime_original_ports && !slime.has_event_card())
            throw std::runtime_error("Invalid Slime LLVM socket pin count");
    } else if (key == "map_slime_particles") {
        if (!slime_ || !slime_->batch_library.empty())
            throw std::runtime_error("Invalid Slime particle card placement");
        unsigned count{};
        std::string pins;
        if (!(row >> std::quoted(slime_->batch_library) >> std::quoted(slime_->batch_entry) >> count) ||
            count!=SLIME_PARTICLE_COUNT || !std::getline(row,pins))
            throw std::runtime_error("Invalid Slime particle card ABI");
        std::istringstream port_stream(pins);
        for (std::string pin;port_stream>>pin;) slime_->batch_order.push_back(std::move(pin));
        if (slime_->batch_order.size()!=slime_ports.size())
            throw std::runtime_error("Invalid Slime particle card pin count");
    } else if (key == "map_render_timing") {
        render_timing_=std::make_unique<RenderTiming>();
        if (!(row >> std::quoted(render_timing_->card) >> std::quoted(render_timing_->product)))
            throw std::runtime_error("Invalid render timing card placement");
        if (!compute) compute = std::make_shared<ComputeRack>();
        compute->frame_timing=true;
    } else if (key == "map_mv_backbone") {
        if (!(row >> std::quoted(mv_backbone_package_)))
            throw std::runtime_error("Invalid estate backbone package");
    } else if (key == "map_plant") {
        if (!plant_.board.empty() ||
            !(row >> std::quoted(plant_.board) >> std::quoted(plant_.schema) >> std::quoted(plant_.descriptor)
                  >> std::quoted(plant_.room) >> std::quoted(plant_.transformer) >> plant_.rated_w >> plant_.rated_hz
                  >> plant_.rated_phase_v) || plant_.board.empty() || !(plant_.rated_w > 0.) || !(plant_.rated_phase_v > 0.))
            throw std::runtime_error("Invalid estate plant");
    } else if (key == "map_heavens") {
        auto& h=heavens_;
        if (!h.table_file.empty() || !(row >> std::quoted(h.table_file) >> h.vane.heading_deg >> h.vane.latitude_deg
                  >> h.vane.longitude_deg >> h.rated_sun_sine) || h.table_file.empty())
            throw std::runtime_error("Invalid heavens");
    } else if (key == "map_heavens_atmosphere") {
        auto& h=heavens_;
        if (!h.sky_file.empty() || !(row >> std::quoted(h.sky_file) >> std::quoted(h.sunlight_file) >> h.view_steps) ||
            h.sky_file.empty() || h.sunlight_file.empty() || h.view_steps<1)
            throw std::runtime_error("Invalid heavens atmosphere");
    } else if (key == "map_heavens_clouds") {
        auto& h=heavens_;
        if (!h.clouds_file.empty() || !(row >> std::quoted(h.clouds_file) >> std::quoted(h.cloud_card) >> h.cloud_base_m) ||
            h.clouds_file.empty() || h.cloud_card.empty() || !(h.cloud_base_m > 0.))
            throw std::runtime_error("Invalid heavens clouds");
    } else if (key == "map_energy_controller") {
        auto& e=energy_;
        if (!e.board.empty() || !(row >> std::quoted(e.board) >> std::quoted(e.schema) >> std::quoted(e.descriptor)
                  >> std::quoted(e.room) >> e.terms[0] >> e.terms[1] >> e.terms[2] >> e.terms[3] >> e.terms[4]
                  >> e.terms[5] >> e.plant_kw >> e.day_tank_l) || e.board.empty() || !(e.day_tank_l > 0.))
            throw std::runtime_error("Invalid estate energy controller");
    } else if (key == "map_mv_serves") {
        std::string transformer,building;
        if (!(row >> std::quoted(transformer) >> std::quoted(building)) || transformer.empty() || building.empty())
            throw std::runtime_error("Invalid estate transformer service");
        mv_serves_[transformer]=building;
    } else if (key == "map_mv_city") {
        if (!(row >> mv_line_kv_ >> mv_short_circuit_mva_ >> mv_x_over_r_) || !(mv_line_kv_ > 0.) ||
            !(mv_short_circuit_mva_ > 0.))
            throw std::runtime_error("Invalid city service at the estate's service point");
    } else if (key == "map_room_timing") {
        room_timing_=std::make_unique<RoomTiming>();
        auto& timing=*room_timing_;
        if (!(row >> std::quoted(timing.clock_board) >> std::quoted(timing.card) >>
              std::quoted(timing.room) >> std::quoted(timing.product)))
            throw std::runtime_error("Invalid room timing board placement");
    } else if (key == "map_desk_firmware") {
        std::string board,firmware;
        if (!(row >> std::quoted(board) >> std::quoted(firmware)) || !socketed_boards.contains(board))
            throw std::runtime_error("Invalid Blueprint Desk factory firmware");
        socketed_boards.at(board).factory_firmware=firmware;
    } else if (key == "map_desk_timing") {
        std::string kind,room;
        row >> kind;
        if (!room_timing_ || (kind!="integrity" && kind!="breakage"))
            throw std::runtime_error("Invalid Blueprint Desk timing card");
        auto& timing=*room_timing_;
        const auto index=std::size_t(kind=="breakage");
        if (!(row >> std::quoted(timing.desk_boards[index]) >> std::quoted(room) >> timing.desk_periods[index]) ||
            !(timing.desk_periods[index]>0. && std::isfinite(timing.desk_periods[index])))
            throw std::runtime_error("Invalid Blueprint Desk timing period");
        timing.desk_room_name=room;
    } else if (key == "map_slime_dt_board") {
        if (!slime_ || !slime_->law_table.empty() ||
            !(row >> std::quoted(slime_->law_table) >> std::quoted(slime_->law_program)))
            throw std::runtime_error("Invalid Slime law board placement");
    } else if (key == "map_dt_system") {
        if (!slime_ || !slime_->dt_identity.empty() ||
            !(row >> std::quoted(slime_->dt_identity) >> std::quoted(slime_->dt_table) >>
              std::quoted(slime_->dt_program) >> slime_->local_clock))
            throw std::runtime_error("Invalid DT System placement");
    } else if (key == "map_dt_video") {
        if (!slime_ || !(row >> std::quoted(dt_rack_identity_) >> std::quoted(dt_mixer_board_) >>
            std::quoted(dt_video_buffers_[0]) >> std::quoted(dt_video_buffers_[1]) >>
            std::quoted(slime_->fibers[1].plug)))
            throw std::runtime_error("Invalid placed DT rack video mixer");
        slime_->fibers[1].slots=2;
    } else if (key == "map_slime_fiber") {
        if (!slime_) slime_=std::make_shared<Slime>();
        std::size_t lane{};
        if (!(row >> lane) || lane>=slime_->fibers.size()) throw std::runtime_error("Invalid Slime fiber lane");
        auto& fiber=slime_->fibers[lane];
        if (!fiber.plug.empty() || !(row >> std::quoted(fiber.plug) >> fiber.slots >> fiber.delay_frames))
            throw std::runtime_error("Invalid Slime fiber");
    } else if (key == "map_slime_dial") {
        std::string name;
        row >> std::quoted(name);
        const auto pin=std::ranges::find(slime_dials,name);
        if (pin==slime_dials.end() || !slime_) throw std::runtime_error("Unknown Slime Core dial");
        auto& dial=slime_->dials[pin-slime_dials.begin()];
        row >> dial.value >> dial.low >> dial.high >> dial.step;
        if (!row || dial.installed ||
            !(dial.low<=dial.value && dial.value<=dial.high && dial.high>dial.low && dial.step>0.) ||
            (name=="break_mode" && (dial.low!=0. || dial.high!=2. || dial.step!=1. || std::trunc(dial.value)!=dial.value)) ||
            (name=="particle_scene" && (dial.low!=0. || dial.high!=3. || dial.step!=1. || std::trunc(dial.value)!=dial.value)))
            throw std::runtime_error("Invalid Slime Core dial");
        dial.installed=true;
    } else if (key == "map_view_fiber") {
        std::string name;
        ViewRack::Fiber fiber;
        row >> std::quoted(name) >> std::quoted(fiber.plug) >> fiber.slots >> fiber.keep;
        if (!row || fiber.plug.empty() || fiber.slots < 1 || fiber.keep < 0 || fiber.keep > fiber.slots ||
            !view_fibers.emplace(name,fiber).second)
            throw std::runtime_error("Invalid Camera fiber " + name);
    } else if (key == "map_view_rack") {
        row >> std::quoted(camera_board) >> std::quoted(filter_board);
    } else if (key == "map_table_mode") {
        InitialTableMode setting;
        std::string mode;
        row >> std::quoted(setting.owner) >> std::quoted(setting.table) >> std::quoted(mode);
        if (!row || setting.owner.empty() || mode != "free")
            throw std::runtime_error("Invalid saved table mode for " + setting.owner);
        initial_table_modes.push_back(std::move(setting));
    } else if (key == "map_walk_board") {
        row >> std::quoted(walk_board) >> std::quoted(walk_tool);
    } else if (key == "map_joystick_reader") {
        if (!(row >> std::quoted(joystick_reader_board) >> std::quoted(joystick_game_io_board)))
            throw std::runtime_error("Invalid Joystick Reader record");
    } else if (key == "map_antenna_driver") {
        if (!(row >> std::quoted(antenna_board))) throw std::runtime_error("Invalid Antenna Driver record");
    } else if (key == "map_walk_ai") {
        row >> std::quoted(walk_ai_board);
        if (!row.eof()) row >> std::ws;
        if (!row.eof() && !(row>>std::quoted(walk_ai_receiver_board)))
            throw std::runtime_error("Invalid Game I/O AI receiver board");
    } else if (key == "map_resident_rack") {
        auto& rack = resident_rack;
        if (!(row >> std::quoted(rack.resident_board) >> std::quoted(rack.projector_board) >>
                    std::quoted(rack.bridge_card) >> rack.bridge_ip >> rack.bridge_port))
            throw std::runtime_error("Invalid placed Resident rack");
    } else if (key == "map_resident_service") {
        auto& rack = resident_rack;
        if (!(row >> std::quoted(rack.service_board) >> std::quoted(rack.service_schema) >>
                    std::quoted(rack.service_descriptor)))
            throw std::runtime_error("Invalid placed SpeakToMe Bridge firmware");
    } else if (key == "map_resident_cable") {
        std::string name, plug;
        if (!(row >> std::quoted(name) >> std::quoted(plug)) ||
            !resident_rack.cables.emplace(name,ResidentRack::Cable{plug}).second)
            throw std::runtime_error("Invalid placed Resident cable");
    } else if (key == "map_inventory_board") {
        row >> std::quoted(inventory_board) >> std::quoted(inventory_tool)
            >> inventory_items >> inventory_width >> inventory_actors;
    } else if (key == "map_hal_panel") {
        if (!(row>>std::quoted(hal.board)>>std::quoted(hal.chip))) throw std::runtime_error("Invalid HAL panel");
    } else if (key == "map_hal_route") {
        if (!(row>>std::quoted(hal.nic)>>hal.address>>hal.port>>hal.local) || hal.nic.empty())
            throw std::runtime_error("Invalid HAL network interface");
    } else if (key == "map_hal_led") {
        std::string button,encoding;
        if (!(row>>std::quoted(button)>>std::quoted(encoding)) || (encoding!="rgb" && encoding!="hsl") ||
            !hal.led.emplace(button,encoding).second) throw std::runtime_error("Invalid HAL lamp");
    } else if (key == "map_learning") {
        row >> std::quoted(nn.owner) >> std::quoted(nn.product);
        if (!row || nn.owner.empty() || nn.product.empty()) throw std::runtime_error("Invalid learning rack");
    } else if (key == "map_tone") {
        std::string owner, board, product;
        row >> std::quoted(owner) >> std::quoted(board) >> std::quoted(product);
        if (!row || !tones.emplace(owner, ToneGenerator{std::move(board),std::move(product)}).second)
            throw std::runtime_error("Invalid placed tone generator " + owner);
    } else if (key == "map_tone_control") {
        std::string owner, pin;
        ToneControl control;
        row >> std::quoted(owner) >> std::quoted(pin) >> std::quoted(control.field)
            >> control.increment >> control.positions;
        if (!row || control.increment <= 0 || control.positions < 0 ||
            !tones.at(owner).controls.emplace(pin,std::move(control)).second)
            throw std::runtime_error("Invalid tone generator contact " + pin);
    } else if (key == "map_programmer") {
        if (!programmer.board.empty() ||
            !(row >> std::quoted(programmer.board) >> std::quoted(programmer.topology) >> std::quoted(programmer.prefix)
               >> programmer.capacity >> programmer.loan_ticks >> programmer.port >> programmer.host_id >> programmer.adopt) ||
            programmer.board.empty() || programmer.prefix.empty() || programmer.capacity <= 0 ||
            !programmer.loan_ticks || !programmer.host_id || programmer.port <= 0 || programmer.port > 65535 ||
            (programmer.adopt != 0 && programmer.adopt != 1))
            throw std::runtime_error("Invalid placed chip programmer");
    } else if (key == "map_programmer_notebook" || key == "map_programmer_board_notebook") {
        auto& book = programmer.notebooks.emplace_back();
        if (key == "map_programmer_board_notebook") row >> std::quoted(book.label) >> std::quoted(book.board);
        else book.label = "Envelope source chip";
        if (!(row >> std::quoted(book.source) >> std::quoted(book.request) >> std::quoted(book.contract)) ||
            book.source.empty() || book.label.empty() || (key == "map_programmer_board_notebook" && book.board.empty()) ||
            std::any_of(programmer.notebooks.begin(),programmer.notebooks.end()-1,
                        [&](const auto& other) { return other.source == book.source; }))
            throw std::runtime_error("Invalid workbench notebook");
    } else if (key == "map_programmer_math_notebook") {
        auto& book = programmer.notebooks.emplace_back();
        book.label = "Pure math chip";
        book.math = true;
        if (!(row >> std::quoted(book.source)) || book.source.empty())
            throw std::runtime_error("Invalid math chip notebook path");
    } else if (key == "map_printer_wifi" || key == "map_paper_wifi") {
        auto& wifi = key == "map_printer_wifi" ? printer_wifi : paper_wifi;
        if (!(row >> wifi.slots >> std::quoted(wifi.plugs.emplace_back())))
            throw std::runtime_error("Invalid printer Wi-Fi peer cable record");
    } else if (key == "map_printer_wifi_board" || key == "map_paper_wifi_board") {
        auto& wifi = key == "map_printer_wifi_board" ? printer_wifi : paper_wifi;
        auto& [board,descriptor] = wifi.boards.emplace_back();
        if (!(row >> std::quoted(board) >> std::quoted(descriptor))) throw std::runtime_error("Invalid Wi-Fi card package");
    } else if (key == "map_paper_laser") {
        if (!(row >> std::quoted(paper_wifi.laser_owner) >> std::quoted(paper_wifi.laser_descriptor)))
            throw std::runtime_error("Invalid office laser card package");
        row >> paper_wifi.separator_pad;
    } else if (key == "map_curtain_solver") {
        if (!curtain_library.empty() || !(row >> std::quoted(curtain_library) >> std::quoted(curtain_entry)))
            throw std::runtime_error("Invalid curtain firmware product");
    } else if (key == "map_socketed_board") {
        std::string board, product;
        if (!(row >> std::quoted(board) >> std::quoted(product)) || board.empty() || product.empty())
            throw std::runtime_error("Invalid socketed board package");
        auto [placement,inserted] = socketed_boards.try_emplace(board);
        if (!inserted) throw std::runtime_error("Duplicate socketed board " + board);
        placement->second.product = std::move(product);
    } else if (key == "map_generator_card") {
        if (!generator_card.board.empty() ||
            !(row >> std::quoted(generator_card.board) >> std::quoted(generator_card.schema)
                  >> std::quoted(generator_card.descriptor)) || generator_card.board.empty())
            throw std::runtime_error("Invalid generator panel card");
    } else if (key == "map_panel_order") {
        if (!panel_order.board.empty() ||
            !(row >> std::quoted(panel_order.board) >> std::quoted(panel_order.schema)
                  >> std::quoted(panel_order.descriptor) >> std::quoted(panel_order.manifest)) || panel_order.board.empty())
            throw std::runtime_error("Invalid Fabricator Server panel order card");
    } else if (key == "map_sheet_motion") {
        std::string identity;
        SheetMotion board;
        if (!(row >> std::quoted(identity) >> std::quoted(board.schema) >> std::quoted(board.descriptor)))
            throw std::runtime_error("Invalid placed sheet motion card");
        row >> std::ws;
        if (!row.eof() && (!(row >> std::quoted(board.source) >> board.stock) || board.stock < 0))
            throw std::runtime_error("Invalid sheet stock source " + identity);
        if (!row.eof()) row >> std::ws;
        if (!row.eof() && (!(row >> board.filament) || board.filament < 0))
            throw std::runtime_error("Invalid printer spool on " + identity);
        if (row.eof()) row.clear();
        board.jobs.push_back(board.source.empty() ? SheetMotion::Job{"cover","Tone generator cover",board.stock,{}}
                                                  : SheetMotion::Job{"fold","Fold cover",board.stock,{}});
        if (!row || identity.empty() || !sheet_motion.emplace(identity,std::move(board)).second)
            throw std::runtime_error("Invalid placed sheet motion card " + identity);
    } else if (key == "map_sheet_job") {
        std::string identity;
        std::size_t slot{};
        SheetMotion::Job job;
        if (!(row >> std::quoted(identity) >> slot >> std::quoted(job.name) >> std::quoted(job.label) >> job.stock) ||
            job.name.empty() || job.label.empty() || job.stock < 0)
            throw std::runtime_error("Invalid prepared sheet job");
        if (!row.eof()) row >> std::ws;
        if (!row.eof() && (!(row >> job.filament) || job.filament < 0))
            throw std::runtime_error("Invalid prepared print's material use");
        if (row.eof()) row.clear();
        auto& jobs = sheet_motion.at(identity).jobs;
        if (slot == 0 && jobs.size() == 1 && jobs.front().phases.empty()) jobs.front() = std::move(job);
        else if (slot == jobs.size()) jobs.push_back(std::move(job));
        else throw std::runtime_error("Invalid prepared sheet job slot");
    } else if (key == "map_sheet_phase") {
        std::string identity;
        SheetPhase phase;
        unsigned axes{};
        row >> std::quoted(identity) >> std::quoted(phase.name) >> std::quoted(phase.tape)
            >> phase.duration >> axes;
        if (!row || !std::isfinite(phase.duration) || phase.duration < 0. || axes < 1 || axes > 16)
            throw std::runtime_error("Invalid prepared sheet motion phase");
        phase.origin.resize(axes);
        for (auto& value : phase.origin) row >> value;
        if (!row) throw std::runtime_error("Missing sheet motion axis origin");
        std::size_t slot{};
        if (!row.eof()) row >> std::ws;
        if (!row.eof() && !(row >> slot)) throw std::runtime_error("Missing sheet phase job slot");
        sheet_motion.at(identity).jobs.at(slot).phases.push_back(std::move(phase));
    } else if (key == "map_machine") {
        row >> std::quoted(machine) >> std::quoted(placement) >> std::quoted(chip)
            >> std::quoted(topology) >> std::quoted(schema) >> std::quoted(receipt)
            >> std::quoted(ip) >> service_port >> std::quoted(loopback);
    } else if (key == "map_read") {
        std::string path, column;
        row >> std::quoted(path) >> std::quoted(column);
        if (!reads.emplace(path, column).second) throw std::runtime_error("Duplicate map REST action");
    } else if (key == "map_spawn") {
        row >> std::quoted(spawn);
    } else if (key == "map_occupancy") {
        row >> occupant_capacity >> identity_bytes >> monitor_floors >> std::quoted(panel_tool);
    } else if (key == "map_occupant") {
        auto& occupant = occupant_spawns.emplace_back();
        row >> std::quoted(occupant.identity) >> std::quoted(occupant.room) >> occupant.local;
        vector(occupant.eye);
    } else if (key=="map_pond_float") {
        for (auto& endpoint:pond_float_endpoints) row >> std::quoted(endpoint);
    } else if (key=="map_pond_clock") {
        if (!(row >> std::quoted(pond_clock_terminal)) || pond_clock_terminal.empty())
            throw std::runtime_error("Invalid pond clock contact");
    } else if (key=="map_terrain_geometry") {
        if (!terrain_geometry_board.empty() || !(row>>std::quoted(terrain_geometry_board)) || terrain_geometry_board.empty())
            throw std::runtime_error("Invalid terrain Geometry board");
    } else if (key=="map_terrain_fiber") {
        std::string service,board;
        int slots{};
        if (!(row>>std::quoted(service)>>std::quoted(board)>>slots) || board.empty() || slots<1 || slots>16)
            throw std::runtime_error("Invalid terrain geometry fiber");
        constexpr std::array<std::string_view,3> names{"pond","irrigation","soil"};
        const auto found=std::ranges::find(names,service);
        if (found==names.end()) throw std::runtime_error("Unknown terrain receiver "+service);
        auto& fiber=terrain_fibers[found-names.begin()];
        if (!fiber.receiver.empty()) throw std::runtime_error("Duplicate terrain receiver "+service);
        fiber.receiver=std::move(board);
        fiber.slots=slots;
    } else if (key=="map_game_io") {
        row >> std::quoted(game_io_part);
    } else if (key=="map_edit_clearance") {
        row >> std::quoted(edit_clearance_board);
    } else if (key == "map_place") {
        row >> std::quoted(places.emplace_back().name);
    } else if (key == "map_surface" && !places.empty()) {
        auto& s = places.back().surfaces.emplace_back();
        vector(s.origin); vector(s.u); vector(s.v);
        s.u = s.u - s.origin;
        s.v = s.v - s.origin;
    } else if (key == "map_edge") {
        auto& edge = crossings.emplace_back();
        row >> std::quoted(edge.name) >> std::quoted(edge.from) >> std::quoted(edge.to);
        vector(edge.approach);
    } else {
        throw std::runtime_error("Unexpected map machine record " + key);
    }
}

MapMachine::MapMachine() = default;

MapMachine::~MapMachine() {
    unplug_pond_clock();
    if (pond_wire) {
        tool_registry_global().unregister_tool(float_contact);
        tool_registry_global().unregister_tool(fill_coil);
    }
    if (game_io_graph) {
        tool_registry_global().unregister_tool(controller_input);
        tool_registry_global().unregister_tool(event_dispatch);
    }
    root.reset();
    for (const auto& [_,board]:socketed_boards)
        if (!board.work_gate.empty()) tool_registry_global().unregister_tool(board.work_gate);
    room_timing_.reset();
    render_timing_.reset();
    slime_.reset();
    for (auto* machine:{&nn,&hal.policy})
        for (auto token:machine->inputs) if (token) nodus_headless_tensor_destroy(token);
    for (const auto* tool:terrain_tools) tool_registry_global().unregister_tool(tool);
    for (const auto& tool:tone_tools) tool_registry_global().unregister_tool(tool);
    if (ai_walk_registered) tool_registry_global().unregister_tool(ai_motion_tool);
    if (ai_receiver_registered) tool_registry_global().unregister_tool(ai_receiver_tool);
    if (sdl_input_registered) tool_registry_global().unregister_tool(sdl_input_tool);
    if (sdl_transmitter_registered) tool_registry_global().unregister_tool(sdl_transmitter_tool);
    if (joystick_registered) tool_registry_global().unregister_tool(joystick_reader_tool);
    if (game_controller_registered) tool_registry_global().unregister_tool(game_controller_tool);
    unmount_edit_card();
    if (programmer.acquired)
        nodus_headless_release_contract_pair(programmer.prefix.c_str());
    for (const auto& [_, card] : sheet_motion)
        if (!card.tool.empty()) gp_plugin_unload(card.tool.c_str());
    for (const auto& [_, tone] : tones)
        if (tone.silence) nodus_tensor_destroy(tone.silence);
    if (walk_registered) tool_registry_global().unregister_tool(walk_tool);
    if (resident_rack.registered) tool_registry_global().unregister_tool(avatar_projector_tool);
    if (resident_rack.bridge_registered) tool_registry_global().unregister_tool(bridge_io_tool);
    if (resident_rack.end_registered) tool_registry_global().unregister_tool("flow_end");
    if (!resident_rack.service_tool.empty()) gp_plugin_unload(resident_rack.service_tool.c_str());
    if (panel_registered) tool_registry_global().unregister_tool(panel_tool);
    if (inventory_registered) tool_registry_global().unregister_tool(inventory_tool);
}

void MapMachine::boot_programmer(NodusHeadlessGraph* house, const std::filesystem::path& folder) {
    if (programmer.board.empty()) return;
    const char* python = std::getenv("NODUS_PROGRAMMER_PYTHON");
    const char* turing = std::getenv("NODUS_PROGRAMMER_TURING");
    const char* disk = std::getenv("NODUS_PROGRAMMER_DISK");
    if (!python || !*python || !turing || !*turing || !disk || !*disk)
        throw std::runtime_error("The chip programmer requires its compiler and Fabricator server disk configuration");
    const auto path = std::filesystem::u8path(disk);
    const auto jobs = path / "jobs";
    const auto library = path / "module_library";
    std::filesystem::create_directories(jobs);
    std::filesystem::create_directories(library);

    const auto* prefix = programmer.prefix.c_str();
    programmer.acquired = nodus_headless_acquire_contract_pair_with_loan(prefix,programmer.capacity,programmer.loan_ticks);
    if (!programmer.acquired) throw std::runtime_error("Cannot acquire the chip programmer's Nodus contract pair");
    auto* graph = add_canvas(house,programmer.board,read_file(packaged_file(folder,programmer.topology)));
    int32_t port{};
    if (!nodus_headless_get_contract_port(graph,prefix,&port,nullptr,nullptr) || port != programmer.port)
        throw std::runtime_error("The placed chip programmer's canvas does not own its LINK port");
    if (!nodus_headless_attach_compile_host(prefix,programmer.host_id,python,NODUS_REPO_ROOT,turing,
                                            library.string().c_str(),jobs.string().c_str(),programmer.adopt))
        throw std::runtime_error("Cannot attach Turing's compile host to the chip programmer");

    if (programmer.notebooks.empty()) return;
    programmer.jobs = jobs;
    for (auto& book : programmer.notebooks) {
        const auto stock_source = packaged_file(folder,book.source);
        book.source_file = book.board.empty() && !book.math ? path / "workbench/source.py" : packaged_file(path,book.source);
        std::filesystem::create_directories(book.source_file.parent_path());
        if (!std::filesystem::exists(book.source_file)) write_notebook_file(book.source_file,read_file(stock_source));
        if (book.math) continue;
        book.extraction_contract = packaged_file(folder,book.contract);
        const auto request = read_file(packaged_file(folder,book.request));
        const auto end = request.find_last_not_of(" \t\r\n");
        if (request.empty() || request.front() != '{' || end == std::string::npos || request[end] != '}')
            throw std::runtime_error("Invalid chip programmer request from the placed board");
        book.request_fields = request.substr(0,end);
    }
    auto* pair = nodus::contracts::find(programmer.prefix);
    if (!pair || !pair->add_engine({notebook_engine,
        [this](const nodus::contracts::Result& result) {
            std::lock_guard lock(programmer.mutex);
            if (result.loan.work.id != programmer.job) return false;
            programmer.result = result.payload;
            return true;
        },
        [this](nodus::contracts::Contract& request) {
            std::lock_guard lock(programmer.mutex);
            if (!programmer.job || programmer.admitted) return false;
            request = {programmer.job,notebook_engine,1,0};
            return true;
        },
        [this](std::uint64_t id) {
            std::lock_guard lock(programmer.mutex);
            if (id == programmer.job) programmer.admitted = true;
        }}))
        throw std::runtime_error("Cannot connect the workbench to the programmer's contract pair");
}

bool MapMachine::has_notebook() const { return notebook_count() && !programmer.notebooks.front().source_file.empty(); }

std::size_t MapMachine::notebook_count() const { return programmer.notebooks.size(); }

std::string_view MapMachine::notebook_label() const { return programmer.notebooks.at(programmer.selected).label; }

std::string_view MapMachine::notebook_board() const { return programmer.notebooks.at(programmer.selected).board; }

bool MapMachine::math_notebook() const { return has_notebook() && programmer.notebooks.at(programmer.selected).math; }

bool MapMachine::select_math_notebook() {
    const auto entry = std::ranges::find_if(programmer.notebooks,[](const auto& book) { return book.math; });
    if (entry == programmer.notebooks.end()) return false;
    programmer.selected = entry-programmer.notebooks.begin();
    return true;
}

std::string MapMachine::math_notebook_mapping() const {
    if (!programmer.math_job) return {};
    const auto mapping = programmer.jobs / std::to_string(programmer.math_job) / "workbench.mapping.txt";
    return std::filesystem::is_regular_file(mapping) ? read_file(mapping) : std::string{};
}

void MapMachine::fabricate_math_notebook(Reply then) {
    if (math_notebook_mapping().empty()) return then("Lower this notebook before ordering its card");
    if (read_file(programmer.jobs/(std::to_string(programmer.math_job)+".source.py")) != notebook_source())
        return then("Lower the edited notebook before ordering its card");
    stock_command("math fabricate " + std::to_string(programmer.math_job),std::move(then));
}

void MapMachine::cycle_notebook(int direction) {
    const auto count = notebook_count();
    if (count) programmer.selected = (programmer.selected + (direction < 0 ? count-1 : 1)) % count;
}

std::string MapMachine::notebook_source() const {
    if (!has_notebook()) return {};
    auto text = read_file(programmer.notebooks.at(programmer.selected).source_file);
    if (text.size() > 128*1024) throw std::runtime_error("Notebook exceeds the Programmer's 128 KiB job memory");
    return text;
}

void MapMachine::save_notebook(std::string_view source) const {
    if (!has_notebook()) throw std::runtime_error("The workbench notebook is unavailable");
    if (source.size() > 128*1024) throw std::runtime_error("Notebook exceeds the Programmer's 128 KiB job memory");
    write_notebook_file(programmer.notebooks.at(programmer.selected).source_file,source);
}

PanelOffsets MapMachine::panel_draft_offsets(std::string_view machine, const PanelOffsets& initial) const {
    const auto path = panel_draft_file(machine);
    if (!std::filesystem::exists(path)) return initial;
    std::istringstream input(read_file(path));
    input.imbue(std::locale::classic());
    const auto expect = [&](char token) {
        char actual{};
        if (!(input >> actual) || actual != token) throw std::runtime_error("Invalid saved panel draft");
    };
    std::string field, saved_machine;
    expect('{');
    if (!(input >> std::quoted(field)) || field != "machine") throw std::runtime_error("Missing draft machine");
    expect(':');
    if (!(input >> std::quoted(saved_machine)) || saved_machine != machine)
        throw std::runtime_error("Saved draft belongs to a different machine");
    expect(',');
    if (!(input >> std::quoted(field)) || field != "moves_mm") throw std::runtime_error("Missing draft fitting offsets");
    expect(':');
    expect('{');
    PanelOffsets offsets;
    while (input >> std::ws && input.peek() != '}') {
        std::string name;
        Point2 offset{};
        input >> std::quoted(name);
        expect(':');
        expect('[');
        input >> offset[0];
        expect(',');
        input >> offset[1];
        expect(']');
        if (name.empty() || !std::isfinite(offset[0]) || !std::isfinite(offset[1]) ||
            !offsets.emplace(name,offset).second)
            throw std::runtime_error("Invalid saved fitting offset");
        if (input >> std::ws && input.peek() == '}') break;
        expect(',');
    }
    expect('}');
    expect('}');
    if (input >> std::ws && !input.eof()) throw std::runtime_error("Unexpected panel draft data");
    return offsets;
}

void MapMachine::save_panel_draft(std::string_view machine, const PanelOffsets& offsets) const {
    const auto path = panel_draft_file(machine);
    std::ostringstream text;
    text.imbue(std::locale::classic());
    text << "{\n  \"machine\": " << std::quoted(std::string(machine)) << ",\n  \"moves_mm\": {";
    bool first = true;
    for (const auto& [name,offset] : offsets) {
        if (name.empty() || name.find_first_of("\r\n\t") != std::string::npos ||
            !std::isfinite(offset[0]) || !std::isfinite(offset[1]))
            throw std::runtime_error("Cannot save an invalid fitting offset");
        if (offset == Point2{}) continue;
        text << (std::exchange(first,false) ? "\n" : ",\n") << "    " << std::quoted(name) << ": ["
             << std::setprecision(17) << offset[0] << ", " << offset[1] << "]";
    }
    text << "\n  }\n}\n";
    std::filesystem::create_directories(path.parent_path());
    write_notebook_file(path,text.str());
}

std::span<char> MapMachine::PanelOrder::field(const char* name) const {
    uint64_t count{};
    const char* storage{};
    auto* data = static_cast<char*>(nodus_headless_module_object_field(graph,table,name,&count,&storage));
    if (!data || !count || !storage || std::string_view(storage) != "uint8")
        throw std::runtime_error(std::string("Invalid Fabricator order field ")+name);
    return {data,static_cast<std::size_t>(count)};
}

std::string MapMachine::PanelOrder::text(const char* name) const {
    const auto bytes = field(name);
    return {bytes.begin(),std::find(bytes.begin(),bytes.end(),0)};
}

void MapMachine::prepare_panel_order(std::string_view machine, const PanelOffsets& offsets, Reply then) {
    if (!has_panel_order()) throw std::runtime_error("The Fabricator Server is unavailable");
    if (machine.empty() || machine.size() >= panel_order.field("request").size())
        throw std::runtime_error("This machine identity does not fit the Fabricator order card");
    save_panel_draft(machine,offsets);
    post_server("request",std::string(machine),std::move(then));
}

static std::filesystem::path circuit_draft_file() {
    return panel_draft_file("circuit").parent_path().parent_path()/"circuit.pcb";
}

std::string MapMachine::circuit_draft(std::string_view seed) const {
    const auto path = circuit_draft_file();
    return std::filesystem::is_regular_file(path) ? read_file(path) : std::string(seed);
}

void MapMachine::save_circuit_draft(std::string_view source) const {
    const auto path = circuit_draft_file();
    std::filesystem::create_directories(path.parent_path());
    write_notebook_file(path,source);
}

void MapMachine::run_circuit_draft(bool bench_check, Reply then) {
    if (!has_circuit_editor()) throw std::runtime_error("The Fabricator's circuit input is unavailable");
    post_server("request",bench_check ? "circuit:check" : "circuit:submit",std::move(then));
}

void MapMachine::stock_command(std::string_view request, Reply then) {
    if (!has_office_stock()) throw std::runtime_error("The placed Fabricator has no stock input");
    if (request.empty() || request.size() >= panel_order.field("stock_request").size())
        throw std::runtime_error("The request does not fit the Fabricator stock input");
    post_server("stock_request",std::string(request),std::move(then));
}

// The Server's request slots are mailboxes: every pending order is a "ticket\tbody" line, the server row
// handles all of them in its run and answers each on its reply slot. Nothing waits and nothing steps.
void MapMachine::post_server(const char* slot, std::string body, Reply then) {
    // The line goes to the server's mail slot; a full mailbox comes back as a refusal with its ticket.
    const auto line = std::to_string(++server_ticket) + '\t' + body + '\n';
    if (line.size() >= studio::machines::FieldMail{}.text.size() ||
        !mail_panel(studio::machines::FieldMail::append_text,slot,line,0,server_ticket)) {
        if (then) then("The Fabricator Server is busy");
        return;
    }
    server_replies.emplace(server_ticket,std::move(then));
}

bool MapMachine::mail_panel(int op,const char* field,std::string_view text,int64_t i,std::uint64_t tag) {
    if (!panel_order.graph || panel_order.mail_row<0) return false;
    studio::machines::FieldMail mail{};
    std::strncpy(mail.field.data(),field,mail.field.size()-1);
    mail.op=op;
    mail.tag=tag;
    mail.i=i;
    if (text.size()>=mail.text.size()) return false;
    mail.length=std::uint32_t(text.size());
    std::memcpy(mail.text.data(),text.data(),text.size());
    return nodus_headless_canvas_port_publish(panel_order.graph,"server_mail",&mail,sizeof(mail))!=0;
}

void MapMachine::receive_server() {
    if (!panel_order.graph || panel_order.mail_row<0) return;
    std::map<std::string,std::string> drained;
    studio::machines::FieldReport report{};
    size_t bytes{};
    while (nodus_headless_canvas_port_consume(panel_order.graph,"server_reports",&report,sizeof(report),&bytes)) {
        if (bytes!=sizeof(report)) continue;
        report.field.back()=0;
        if (report.kind==studio::machines::FieldReport::refused) {
            if (const auto reply=server_replies.find(report.tag); reply!=server_replies.end()) {
                auto then=std::move(reply->second);
                server_replies.erase(reply);
                if (then) then("The Fabricator Server is busy");
            }
        } else drained[report.field.data()].append(report.text.data(),std::min<std::size_t>(report.length,report.text.size()));
    }
    for (const char* slot : {"reply","stock_reply"}) {
        std::istringstream lines(drained[slot]);
        for (std::string line; std::getline(lines,line);) {
            const auto tab = line.find('\t');
            if (tab == std::string::npos) continue;
            const auto reply = server_replies.find(std::strtoll(line.c_str(),nullptr,10));
            if (reply == server_replies.end()) continue;
            auto then = std::move(reply->second);
            server_replies.erase(reply);
            std::string text;
            for (std::size_t i = tab+1; i < line.size(); ++i)
                text += line[i] == '\\' && i+1 < line.size() ? (line[++i] == 'n' ? '\n' : line[i]) : line[i];
            if (then) then(text);
        }
    }
}

static bool fabrication_hash(const std::string& key) {
    return key.size() == 64 && key.find_first_not_of("0123456789abcdef") == std::string::npos;
}

static std::filesystem::path panel_order_assets(const std::string& order) {
    if (!fabrication_hash(order)) throw std::runtime_error("Invalid sheet order identity");
    auto directory = panel_draft_file("draft").parent_path().parent_path()/"board-orders"/order/"sheet";
#ifdef _WIN32
    directory = std::filesystem::absolute(directory);
    auto path = directory.native();
    if (!path.starts_with(LR"(\\?\)")) {
        path = path.starts_with(LR"(\\)") ? LR"(\\?\UNC\)" + path.substr(2) : LR"(\\?\)" + path;
        directory = path;
    }
#endif
    return directory;
}

static std::vector<float> read_order_mesh(const std::filesystem::path& file,std::size_t vertices) {
    if (!vertices || vertices%3 || vertices > 1000000 ||
        std::filesystem::file_size(file) != vertices*6*sizeof(float))
        throw std::runtime_error("The mesh does not match the Fabricator order");
    const auto bytes = read_file(file);
    if (bytes.size() != vertices*6*sizeof(float))
        throw std::runtime_error("The order mesh changed while loading");
    std::vector<float> result(vertices*6);
    std::memcpy(result.data(),bytes.data(),bytes.size());
    return result;
}

std::vector<MapMachine::SheetOrder> MapMachine::prepared_sheet_order() const {
    if (!panel_order.sheets) return {};
    const auto order = panel_order.text("sheet_order");
    if (order.empty()) return {};
    const auto directory = panel_order_assets(order);
    std::vector<SheetOrder> orders;
    std::set<std::string> faces;
    std::istringstream plan(panel_order.text("sheet_plan"));
    std::string line;
    while (std::getline(plan,line)) {
        std::istringstream fields(line);
        SheetOrder job;
        std::size_t vertices{}, phases{};
        fields >> job.face >> job.revision >> vertices;
        for (auto& coordinate : job.minimum) fields >> coordinate;
        for (auto& coordinate : job.maximum) fields >> coordinate;
        if (!(fields >> phases) ||
            (job.face != "front" && job.face != "rear") || !faces.insert(job.face).second ||
            !fabrication_hash(job.revision) ||
            phases < 1 || phases > 2)
            throw std::runtime_error("Invalid cutter job on the Fabricator drive");
        const auto target = std::find_if(sheet_outputs.begin(),sheet_outputs.end(),[&](const auto& part) {
            return part.second.card->jobs.at(part.second.job).name == job.face;
        });
        if (target == sheet_outputs.end()) throw std::runtime_error("No cutter tray for the "+job.face+" sheet");
        job.item = target->first;
        for (std::size_t index = 0; index < phases; ++index) {
            auto& phase = job.phases.emplace_back();
            phase.origin.resize(4);
            fields >> phase.name >> phase.duration;
            for (auto& axis : phase.origin) fields >> axis;
            if (!fields || !std::isfinite(phase.duration) || phase.duration <= 0. ||
                phase.name != (phases==2 && index==0 ? "spindle" : "laser"))
                throw std::runtime_error("Invalid sheet cutter phase");
            phase.program = read_file(directory/(job.face+"-"+phase.name+".f64"));
        }
        job.mesh = read_order_mesh(directory/(job.revision+".f32"),vertices);
        orders.push_back(std::move(job));
    }
    if (orders.size() != 2) throw std::runtime_error("The sheet order must contain both faces");
    return orders;
}

std::vector<MapMachine::PcbSurface> MapMachine::prepared_pcbs(std::string_view expected_face) const {
    if (!panel_order.fitted_pcbs) return {};
    const auto order = panel_order.text("sheet_order");
    if (order.empty()) return {};
    const auto directory = panel_order_assets(order);
    std::istringstream plan(panel_order.text("pcb_plan"));
    std::string line;
    std::vector<PcbSurface> result;
    while (std::getline(plan,line)) {
        std::istringstream fields(line);
        std::string face;
        PcbSurface surface;
        std::size_t vertices{};
        if (!(fields >> face >> surface.board >> surface.revision >> surface.material >> surface.detail >> vertices) ||
            !fabrication_hash(surface.revision) || surface.detail > 1 ||
            surface.material.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-") != std::string::npos)
            throw std::runtime_error("Invalid fitted PCB surface");
        if (face != expected_face) continue;
        surface.vertices = read_order_mesh(directory/(surface.revision+"-"+surface.material+"-"+
                                            std::to_string(surface.detail)+".f32"),vertices);
        result.push_back(std::move(surface));
    }
    return result;
}

std::map<std::string,MapMachine::HarnessOrder> MapMachine::prepared_harnesses() const {
    if (!panel_order.fitted_harnesses) return {};
    const auto order = panel_order.text("sheet_order");
    if (order.empty()) return {};
    const auto directory = panel_order_assets(order);
    std::istringstream plan(panel_order.text("harness_plan"));
    std::string line;
    std::map<std::string,HarnessOrder> result;
    while (std::getline(plan,line)) {
        std::istringstream fields(line);
        std::string key, model;
        if (!(fields >> key >> std::quoted(model)) || model.empty())
            throw std::runtime_error("Invalid fitted cable identity");
        auto& route = result[model];
        if (key == "grip") {
            InventoryPart::Grip grip{};
            for (auto& value : grip.center) fields >> value;
            for (auto& value : grip.normal) fields >> value;
            if (!(fields >> grip.radius) || grip.radius <= 0.)
                throw std::runtime_error("Invalid fitted cable grip");
            route.grips.push_back(grip);
        } else if (key == "mesh") {
            PcbSurface surface;
            std::size_t vertices{};
            if (!(fields >> surface.revision >> surface.material >> surface.detail >> vertices) ||
                !fabrication_hash(surface.revision) || surface.detail > 1 ||
                surface.material.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-") != std::string::npos)
                throw std::runtime_error("Invalid fitted cable surface");
            surface.vertices = read_order_mesh(directory/(surface.revision+"-"+surface.material+"-"+
                                                std::to_string(surface.detail)+".f32"),vertices);
            route.surfaces.push_back(std::move(surface));
        } else throw std::runtime_error("Unknown fitted cable record");
    }
    return result;
}

void MapMachine::update_panel_mounts(const std::map<std::size_t,std::string>& revisions) {
    const auto installed = installed_panel_boards();
    for (const auto& [seat,revision] : revisions) {
        if (!mount_revisions.contains(seat) || !fabrication_hash(revision) ||
            (installed[seat] && installed[seat] != seat+1))
            throw std::runtime_error("Remove the previously fitted revision before loading a new one");
    }
    for (const auto& [seat,revision] : revisions) *mount_revisions.at(seat) = revision;
}

void MapMachine::load_sheet_order(std::vector<SheetOrder>& orders) {
    // Check the complete order before changing either stocked tray.
    for (const auto& order : orders) {
        const auto& output = sheet_outputs.at(order.item);
        const auto& card = *output.card;
        if (card.field<int32_t>("phase","int32")[0])
            throw std::runtime_error("The sheet cutter already has a job");
        if (card.count("started",output.job) || inventory_output_released()[order.item])
            throw std::runtime_error("The "+order.face+" tray has already used its sheet");
        for (std::size_t index = 0; index < order.phases.size(); ++index) {
            const auto& phase = order.phases[index];
            const auto capacity = card.field<uint8_t>(index ? "next_tape" : "tape","uint8").size();
            if (phase.program.empty() || phase.program.size() > capacity || phase.program.size()%sizeof(double) ||
                phase.origin != order.phases.front().origin)
                throw std::runtime_error("The "+order.face+" program does not fit the cutter's job memory");
        }
    }
    for (auto& order : orders) {
        const auto& output = sheet_outputs.at(order.item);
        auto& card = std::find_if(sheet_motion.begin(),sheet_motion.end(),[&](const auto& entry) {
            return &entry.second == output.card;
        })->second;
        card.jobs[output.job].phases = std::move(order.phases);
        (*inventory_revisions)[order.item] = order.revision;
        if (card.selected() == output.job) mail_sheet_job(card,output.job);
    }
}

std::string MapMachine::fabricator_status() const {
    return panel_order.period ? panel_order.text("status") : std::string{};
}

int MapMachine::fabricator_completed() const {
    return panel_order.completed ? *panel_order.completed : 0;
}

std::string MapMachine::await_server_for_verification(const std::function<void(Reply)>& post) {
    auto reply = std::make_shared<std::optional<std::string>>();
    post([reply](const std::string& text) { *reply = text; });
    for (int frame = 0; !*reply && frame < 2400; ++frame) idle(1./120.);
    if (!*reply) throw std::runtime_error("The Fabricator Server did not answer within 20 game seconds");
    return **reply;
}

// Verification advances the Fabricator's job clock by dt: the period is its input for the house's next frame tick.
void MapMachine::step_fabricator_for_verification(double dt) {
    if (!panel_order.period) throw std::runtime_error("The placed Fabricator has no job clock");
    advance_room_clock(std::string_view(panel_order.board).substr(0,panel_order.board.rfind('/')),dt);
    frame(1./120.);
}

bool MapMachine::programmer_owner(std::string_view owner) const {
    const std::string_view board = programmer.board;
    return !owner.empty() && owner == board.substr(0,board.rfind('/'));
}

bool MapMachine::program_notebook(std::string& feedback) {
    if (!has_notebook()) return false;
    settle_programmer_target(true);
    try {
        std::lock_guard lock(programmer.mutex);
        if (programmer.target_job || (programmer.job && !programmer.result)) {
            feedback = programmer.target_error.empty() ? "The Chip Programmer is already working on this notebook" :
                programmer.target_error;
            return false;
        }
        if (programmer.completed) {
            feedback = "Waiting for the finished chip to appear in its socket";
            return false;
        }
        int target_site = 0;
        for (const auto& [site,_] : programmer.sockets) {
            if (programmed_chip_in_socket(site)) continue;
            target_site = site;
            break;
        }
        if (!programmer.sockets.empty() && !target_site) {
            feedback = "Collect a programmed chip to free a target socket";
            return false;
        }
        const auto source = notebook_source();
        if (source.find_first_not_of(" \r\n\t") == std::string::npos) {
            feedback = "The notebook is empty";
            return false;
        }
        auto id = static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count());
        if (id <= programmer.job) id = programmer.job+1;
        while (std::filesystem::exists(programmer.jobs/std::to_string(id)) ||
               std::filesystem::exists(programmer.jobs/(std::to_string(id)+".request.json"))) ++id;
        const auto prefix = programmer.jobs / std::to_string(id);
        const auto snapshot = prefix.string()+".source.py";
        const auto contract = prefix.string()+".contract.yaml";
        const auto path_for_json = [](const std::filesystem::path& path) {
            return std::filesystem::absolute(path).generic_string();
        };
        std::ostringstream request;
        const auto& book = programmer.notebooks.at(programmer.selected);
        request << book.request_fields << ",\n \"source_path\": " << std::quoted(path_for_json(snapshot))
                << ",\n \"extraction_contract\": " << std::quoted(path_for_json(contract)) << "\n}\n";
        if (book.math) write_notebook_file(snapshot,source);
        programmer.target_job = id;   // claimed until the server answers
        programmer.target_error.clear();
        const auto notebook = programmer.selected;
        stock_command("programmer submit " + std::to_string(id) + (book.math ? " 1" : " 0"),
            [this,id,notebook,target_site,snapshot,contract,source,prefix,request=request.str()](const std::string& reply) {
                std::lock_guard lock(programmer.mutex);
                const auto& book = programmer.notebooks.at(notebook);
                if (!reply.starts_with("OK ")) {
                    programmer.target_job = 0;
                    programmer.target_error = reply;
                    return;
                }
                try {
                    programmer.target_notebook = notebook;
                    programmer.target_site = target_site;
                    if (!book.math) {
                        write_notebook_file(snapshot,source);
                        write_notebook_file(contract,read_file(book.extraction_contract));
                        write_notebook_file(prefix.string()+".request.json",request);
                    }
                    programmer.job = id;
                    if (book.math) programmer.math_job = 0;
                    programmer.admitted = false;
                    programmer.result.reset();
                } catch (const std::exception& error) {
                    programmer.target_error = error.what();
                }
            });
        feedback = "Seating a blank IC for " + book.label;
        return true;
    } catch (const std::exception& error) {
        feedback = error.what();
        settle_programmer_target(true);
        return false;
    }
}

void MapMachine::settle_programmer_target(bool retry) {
    if (!programmer.target_job) return;
    std::lock_guard lock(programmer.mutex);
    if (!retry && !programmer.target_error.empty()) return;
    const bool submitted = programmer.target_job == programmer.job;
    if (submitted && !programmer.result) return;
    const bool adopted = submitted && compiler_adopted(*programmer.result);
    try {
        std::optional<ProgrammedPickup> finished;
        if (adopted && programmer.target_site) {
            const auto& book = programmer.notebooks.at(programmer.target_notebook);
            const auto receipt = programmer.jobs / std::to_string(programmer.target_job) / "nodus-row-tool-product.receipt";
            if (!std::filesystem::is_regular_file(receipt)) throw std::runtime_error("The adopted chip has no product receipt");
            finished = ProgrammedPickup{programmer.target_job,programmer.target_site,
                programmer.sockets.at(programmer.target_site).part,book.label,book.board,receipt};
        }
        if (programmer.settling) return;
        programmer.settling = true;
        const bool math = programmer.notebooks.at(programmer.target_notebook).math;
        stock_command("programmer settle " + std::to_string(programmer.target_job) +
                      (adopted ? " adopted " : " refused ") + (math ? "1" : "0"),
            [this,adopted,math,finished](const std::string& reply) {
                std::lock_guard lock(programmer.mutex);
                programmer.settling = false;
                const auto split = reply.find('\x1f');
                const auto response = reply.substr(0,split);
                if (!response.starts_with("OK ")) {
                    programmer.target_error = "Chip Programmer stock: " + response;
                    return;
                }
                if (finished) programmer.completed = finished;
                programmer.target_job = 0;
                programmer.target_site = 0;
                programmer.target_error.clear();
                if (adopted && math) {
                    const auto mapping = split == std::string::npos ? std::string{} : reply.substr(split+1);
                    if (mapping.starts_with("OK ")) programmer.math_job = programmer.job;
                    else programmer.target_error = mapping;
                }
            });
    } catch (const std::exception& error) {
        programmer.target_error = std::string("Chip Programmer stock: ") + error.what();
    }
}

std::string MapMachine::notebook_status() const {
    std::lock_guard lock(programmer.mutex);
    if (!programmer.target_error.empty()) return programmer.target_error;
    if (!programmer.job) return "Ready";
    const auto id = std::to_string(programmer.job);
    if (!programmer.result) return (programmer.admitted ? "Compiling " : "Waiting for Programmer ")+id;
    if (programmer.target_job) return "Returning compiler result for job "+id;
    if (compiler_adopted(*programmer.result)) return "Chip adopted for job "+id;
    return "Job "+id+" failed. See its compile-host.result.json.";
}

void MapMachine::boot_inventory(std::span<const InventoryPart> parts) {
    if (parts.empty() && inventory_board.empty()) return;
    if (inventory_board.empty() || inventory_tool != "nodus.studio.inventory" ||
        inventory_items != parts.size() || inventory_width != 10 || !inventory_actors ||
        inventory_actors != occupant_capacity)
        throw std::runtime_error("Invalid House Map Server inventory board");

    const auto items = inventory_items, width = inventory_width, actors = inventory_actors;
    std::map<std::size_t,std::vector<std::size_t>> release;
    std::map<std::size_t,std::vector<std::size_t>> rack_mounts;
    std::map<std::size_t,std::vector<std::size_t>> harness_plates;
    std::map<std::size_t,std::size_t> bench_parent, cover_of_fastener;
    std::map<std::size_t,std::size_t> panel_cover;
    std::map<std::size_t,InventoryTool::Mount> mounts;
    std::map<std::size_t,InventoryPart::KnobMount> knobs;
    std::map<std::size_t,std::optional<std::size_t>> covers;
    std::map<std::size_t,std::string> override_sockets, override_cards;
    inventory_revisions = std::make_shared<std::vector<std::string>>(items);
    std::vector<bool> output_items(items), workpieces(items), fixed_bins(items);
    for (std::size_t i = 0; i < parts.size(); ++i) {
        const auto& part = parts[i];
        if (part.bench_parent) bench_parent.emplace(i,*part.bench_parent);
        (*inventory_revisions)[i] = part.fabrication_key;
        if (part.override_socket) override_sockets.emplace(i,part.override_interface);
        if (part.override_socket && part.override_interface.starts_with("nn."))
            nn.seats.emplace(part.override_interface.substr(3),i);
        if (part.override_card) override_cards.emplace(i,part.override_interface);
        output_items[i] = part.output_item;
        workpieces[i] = part.workpiece;
        fixed_bins[i] = part.output_bin && !part.chassis;
        if (part.knob_mount) {
            const auto& mount = *part.knob_mount;
            if (mount.board >= items || !parts[mount.board].panel_cover || parts[mount.board].rear_board ||
                part.bench_parent != parts[mount.board].bench_parent ||
                (mount.plate >= 0 && (static_cast<std::size_t>(mount.plate) >= items || !parts[mount.plate].plate_mount ||
                                     parts[mount.plate].bench_parent != part.bench_parent)) ||
                (mount.requires_revised_plate && (mount.plate < 0 || !parts[mount.plate].mount_variant ||
                                                  parts[mount.board].pcb_plate != mount.plate)) ||
                !fabrication_hash(mount.revision))
                throw std::runtime_error("Invalid knob seat on a front-panel board");
            knobs.emplace(i,mount);
        }
        if (!part.harness_variants.empty()) {
            auto& list = harness_plates[i];
            for (const auto& [plate,_] : part.harness_variants.front().plates) list.push_back(plate);
        }
        if (part.panel_cover) {
            panel_cover.emplace(i,*part.panel_cover);
            if (!part.rear_board && !part.plate_mount && part.chip_board.empty())
                panel_boards[part.machine_owner].push_back(i);
        }
        if (!part.chip_board.empty() && !part.panel_cover) panel_cover.emplace(i,i);
        if (part.pcb_plate) {
            const auto plate = *part.pcb_plate;
            if (!part.mount_variant || !parts[plate].plate_mount || !parts[plate].mount_variant ||
                part.mount_variant->plate != parts[plate].mount_variant->plate ||
                part.bench_parent != parts[plate].bench_parent || part.panel_cover != parts[plate].panel_cover ||
                part.mount_variant->revision.empty() || part.fabrication_key.empty())
                throw std::runtime_error("Invalid paired faceplate and PCB seats");
            auto [parent,inserted] = mounts.try_emplace(plate,InventoryTool::Mount{{},{},*parts[plate].mount_variant,{}});
            if (inserted) {
                parent->second.revision = std::make_shared<std::string>(parts[plate].mount_variant->revision);
                mount_revisions.emplace(plate,parent->second.revision);
            }
            parent->second.boards.push_back(i);
            auto revision = std::make_shared<std::string>(part.mount_variant->revision);
            mount_revisions.emplace(i,revision);
            mounts.emplace(i,InventoryTool::Mount{{},plate,*part.mount_variant,std::move(revision)});
        } else if (part.panel_cover && !part.plate_mount && part.fabrication_key.empty()) {
            throw std::runtime_error("A PCB seat needs a fabrication revision");
        }
        if (!part.chassis && !part.cover) continue;
        if (std::any_of(part.release.begin(),part.release.end(),
            [i,items](std::size_t part) { return part >= items || part == i; }))
            throw std::runtime_error("Invalid assembly fastener list");
        release.emplace(i,part.release);
        if (part.chassis)
            for (const auto fastener : part.release) rack_mounts[fastener].push_back(i);
        if (part.cover) {
            std::optional<std::size_t> replacement;
            if (const auto& mount = part.mount_variant) {
                if (mount->plate >= items || !parts[mount->plate].workpiece || !parts[mount->plate].output_item ||
                    parts[mount->plate].output_recipe != "fold" || !fabrication_hash(mount->revision) ||
                    parts[mount->plate].fabrication_key != mount->revision)
                    throw std::runtime_error("Invalid folded cover workpiece");
                replacement = mount->plate;
            }
            covers.emplace(i,replacement);
            for (const auto screw : part.release)
                if (!parts[screw].requires_tool || parts[screw].bench_parent != part.bench_parent ||
                    !cover_of_fastener.emplace(screw,i).second)
                    throw std::runtime_error("Invalid cover fastener");
        }
    }
    std::vector<bool> portable;
    for (const auto& part:parts) portable.push_back(part.portable_bounds.has_value());
    inventory_registered = tool_registry_global().register_tool({inventory_tool, "Living Map inventory",
        ToolCaps::None, {}, [width,actors,release=std::move(release),
                            bench_parent=std::move(bench_parent),cover_of_fastener=std::move(cover_of_fastener),
                            rack_mounts=std::move(rack_mounts),fabrication_keys=inventory_revisions,
                            panel_cover=std::move(panel_cover),output_items=std::move(output_items),
                            workpieces=std::move(workpieces),fixed_bins=std::move(fixed_bins),portable=std::move(portable),mounts=std::move(mounts),
                            harness_plates=std::move(harness_plates),knobs=std::move(knobs),covers=std::move(covers),
                            override_sockets=std::move(override_sockets),override_cards=std::move(override_cards)] {
            return std::unique_ptr<ITool, std::function<void(ITool*)>>(
                new InventoryTool(width,actors,release,bench_parent,cover_of_fastener,rack_mounts,
                                  fabrication_keys,panel_cover,output_items,workpieces,fixed_bins,portable,mounts,harness_plates,
                                  knobs,covers,override_sockets,override_cards),
                [](ITool* firmware) { delete firmware; });
        }});
    const auto class_text = inventory_class(items);
    inventory_table = add_table(canvas,inventory_board);
    if (!inventory_registered || inventory_table < 0 ||
        !nodus_headless_set_module_class(canvas,inventory_table,class_text.c_str()) ||
        (inventory_row = nodus_headless_bind_plugin_tool(canvas,inventory_table,inventory_tool.c_str())) < 0)
        throw std::runtime_error("Cannot boot the placed inventory board");
    {
        const auto order = nodus_headless_declare_canvas_port(canvas,"inventory_order",1,1);
        const auto receipt = nodus_headless_declare_canvas_port(canvas,"inventory_receipt",0,1);
        const auto boundary = nodus_headless_canvas_root_module(canvas);
        const GP_CanvasEdgeDesc in{boundary,order,inventory_table,board_port(inventory_row,0)};
        const GP_CanvasEdgeDesc out{inventory_table,board_port(inventory_row,1),boundary,receipt};
        const NodusHeadlessFifoConfig order_fifo{int32_t(sizeof(InventoryTool::Order)),64,0,-1,2,0,0};
        const NodusHeadlessFifoConfig receipt_fifo{int32_t(sizeof(InventoryTool::Receipt)),64,0,-1,2,0,0};
        const auto a = order < 0 ? -1 : nodus_headless_add_edge(canvas,&in,0);
        const auto b = receipt < 0 ? -1 : nodus_headless_add_edge(canvas,&out,0);
        if (a < 0 || b < 0 || !nodus_headless_configure_edge_fifo(canvas,a,&order_fifo) ||
            !nodus_headless_configure_edge_fifo(canvas,b,&receipt_fifo))
            throw std::runtime_error("Cannot wire the inventory board's order and receipt edges");
    }
    auto kind = inventory_field("tool",items);
    auto requires_tool = inventory_field("requires_tool",items);
    auto installed = inventory_field("installed",items);
    if (slime_ && slime_->particles) {
        for (std::size_t i=0;i<parts.size();++i) {
            const auto& part=parts[i];
            if (part.override_interface!="slime.core") continue;
            if (part.override_socket) slime_->card_socket=i;
            if (part.fabrication_key=="slime-scalar") slime_->scalar_item=i;
            if (part.fabrication_key=="slime-batch") slime_->batch_item=i;
        }
        if (!slime_->card_socket || !slime_->scalar_item || !slime_->batch_item)
            throw std::runtime_error("Missing Slime card or spare parts bin");
        installed[*slime_->card_socket]=*slime_->scalar_item+1;
    }
    auto released = inventory_field("output_released",items);
    for (std::size_t i = 0; i < parts.size(); ++i) {
        // Inventory kind 1 is the Phillips driver. Framing tools cannot undo case screws.
        if (!hal.chip.empty() && parts[i].identity==hal.chip) { hal.socket=i; installed[i]=i+1; }
        kind[i] = parts[i].tool ? (parts[i].fastening_tool.empty() ? 1 : 2) : 0;
        requires_tool[i] = parts[i].requires_tool;
        if ((parts[i].panel_cover && parts[i].chip_board.empty()) ||
            (parts[i].knob_mount && !parts[i].knob_mount->requires_revised_plate) || parts[i].cover)
            installed[i] = i+1;
        if (const auto board = socketed_boards.find(parts[i].chip_board); board != socketed_boards.end()) {
            if (board->second.seat || bool(parts[i].bench_parent)!=bool(parts[i].panel_cover))
                throw std::runtime_error("Invalid board chip seat " + board->first);
            board->second.seat = i;
            board->second.chassis = parts[i].bench_parent;
        }
        if (parts[i].output_item) {
            if (const auto site = parts[i].programmer_socket) {
                const auto bin = parts[i].pickup_bin;
                if (site < 1 || site > programmer.capacity || !bin || *bin >= items ||
                    !parts[*bin].output_bin || parts[*bin].programmer_socket != site ||
                    !programmer.sockets.emplace(site,ChipProgrammer::Socket{i,{}}).second)
                    throw std::runtime_error("Invalid chip programmer target socket");
            } else if (parts[i].output_producer.empty()) released[i] = 1;
            else {
                const auto& card = sheet_motion.at(parts[i].output_producer);
                const auto slot = card.slot(parts[i].output_recipe);
                if (parts[i].print_template) {
                    if (!card.filament) throw std::runtime_error("Print pickup has no printer board");
                    print_outputs.emplace(i,PrintOutput{&card,slot,0});
                } else sheet_outputs.emplace(i,SheetOutput{&card,slot});
            }
        }
        if (!parts[i].power_target.empty() && !tone_power_cords.emplace(parts[i].power_target,i).second)
            throw std::runtime_error("Duplicate power cord for " + parts[i].power_target);
        if (compute && parts[i].lead && compute->has_cable(parts[i].identity)) {
            compute_cable_parts.emplace(i,parts[i].identity);
            if (parts[i].identity == compute->render_cable) render_cable_part = i;
        }
        if (parts[i].lead)
            for (const auto& [name,cable] : resident_rack.cables)
                if (cable.plug == parts[i].identity) resident_rack.plugs.emplace(i,name);
        if (parts[i].lead)
            for (const auto& [name,cable] : view_fibers)
                if (cable.plug == parts[i].identity) view_plugs.emplace(i,name);
        if (parts[i].lead && parts[i].identity == map_dvi_plug_) map_dvi_part_ = i;
        if (parts[i].lead && parts[i].identity == slime_dvi_plug_) slime_dvi_part_ = i;
        if (parts[i].lead && parts[i].identity == lab_tv_plug_) lab_tv_part_ = i;
        if (parts[i].lead && parts[i].identity == lab_vcr_plug_) lab_vcr_part_ = i;
        if (slime_ && parts[i].lead)
            for (auto& fiber:slime_->fibers)
                if (fiber.plug==parts[i].identity) fiber.part=i;
        for (auto* wifi : {&printer_wifi,&paper_wifi})
            if (parts[i].lead && std::ranges::find(wifi->plugs,parts[i].identity) != wifi->plugs.end())
                wifi->inventory.push_back(i);
    }
    if (compute && !compute->render_cable.empty() && !render_cable_part)
        throw std::runtime_error("The Phong render fiber is missing its inventory plug");
    if (view_plugs.size() != view_fibers.size())
        throw std::runtime_error("A Camera fiber has no physical inventory lead");
    if (resident_rack.plugs.size() != resident_rack.cables.size())
        throw std::runtime_error("A Resident rack fiber is missing its inventory plug");
    if (!lab_vcr_plug_.empty() && !lab_vcr_part_)
        throw std::runtime_error("The Lab VCR DVI is missing its inventory plug");
    if (!lab_tv_plug_.empty() && !lab_tv_part_)
        throw std::runtime_error("The Lab TV DVI is missing its inventory plug");
    if (!map_dvi_plug_.empty() && !map_dvi_part_)
        throw std::runtime_error("The Map Console DVI is missing its inventory plug");
}

std::string MapMachine::inventory_class(std::size_t items) const {
    return std::string("nodus.table-class.v1\nclass EntityInventory\n")
        + "field command int64 3\nfield result int64 1\n"
        + "field workbench int64 1\n"
        + "field tool_wear int64 " + std::to_string(items) + "\n"
        + "field tool int64 " + std::to_string(items) + "\n"
        + "field requires_tool int64 " + std::to_string(items) + "\n"
        + "field held_by int64 " + std::to_string(items) + "\n"
        + "field output_released int64 " + std::to_string(items) + "\n"
        + "field installed int64 " + std::to_string(items) + "\n"
        + "field selected int64 " + std::to_string(inventory_actors) + "\n"
        + "field slots int64 " + std::to_string(inventory_width*inventory_actors) + "\n";
}

std::optional<MapMachine::FabricatorPickup> MapMachine::next_fabricator_pickup() const {
    if (!panel_order.offered || *panel_order.offered <= panel_order.pickup_after_value()) return {};
    return FabricatorPickup{*panel_order.offered,panel_order.text("offer_identity"),panel_order.text("offer_name"),
                            panel_order.text("offer_revision")};
}

void MapMachine::register_fabricator_pickup(const FabricatorPickup& pickup, std::size_t index) {
    if (inventory_table < 0 || index != inventory_items || !panel_order.offered ||
        pickup.number != *panel_order.offered || pickup.number <= panel_order.pickup_after_value())
        throw std::runtime_error("Invalid Fabricator workpiece offer");
    const auto [registration,inserted] = live_pickups.emplace(index,pickup.number);
    if (!inserted) throw std::runtime_error("The Fabricator workpiece is already registered");
    try { append_inventory_pickup(index,pickup.revision); }
    catch (...) { live_pickups.erase(registration); throw; }
    mail_panel(studio::machines::FieldMail::set_i64,"pickup_after",{},pickup.number);
    panel_order.pickup_sent = pickup.number;
}

std::optional<MapMachine::PrintPickup> MapMachine::next_print_pickup() const {
    for (const auto& [part,output] : print_outputs)
        if (output.card->count("completed",output.job) > output.offered)
            return PrintPickup{part,output.offered+1};
    return {};
}

void MapMachine::register_print_pickup(const PrintPickup& pickup, std::size_t index, std::string revision) {
    auto& output = print_outputs.at(pickup.part);
    if (pickup.serial != output.offered+1 || pickup.serial > output.card->count("completed",output.job))
        throw std::runtime_error("Invalid completed print offer");
    const auto [entry,inserted] = print_pickups.emplace(index,pickup.part);
    if (!inserted) throw std::runtime_error("The finished print is already registered");
    try { append_inventory_pickup(index,std::move(revision)); }
    catch (...) { print_pickups.erase(entry); throw; }
    ++output.offered;
}

int MapMachine::prints_in_tray(std::size_t part) const {
    const auto& output = print_outputs.at(part);
    return static_cast<int>(output.card->count("completed",output.job)-output.card->count("picked",output.job));
}

const std::optional<MapMachine::ProgrammedPickup>& MapMachine::next_programmed_pickup() const {
    return programmer.completed;
}

void MapMachine::register_programmed_pickup(std::size_t index) {
    if (!programmer.completed) throw std::runtime_error("No adopted chip awaiting a target socket");
    const auto& offer = *programmer.completed;
    auto& socket = programmer.sockets.at(offer.site);
    if (!offer.factory && programmed_chip_in_socket(offer.site))
        throw std::runtime_error("The target socket is already occupied");
    const auto [entry,inserted] = programmer.products.emplace(index,offer);
    if (!inserted) throw std::runtime_error("The programmed chip is already registered");
    try { append_inventory_pickup(index,offer.board); }
    catch (...) { programmer.products.erase(entry); throw; }
    if (!offer.factory) socket.item = index;
    programmer.completed.reset();
}

std::optional<std::size_t> MapMachine::programmed_chip_in_socket(int site) const {
    const auto socket = programmer.sockets.find(site);
    if (socket == programmer.sockets.end()) return {};
    const auto item = socket->second.item;
    return item && fabrication_output_ready(*item) ? item : std::nullopt;
}

const MapMachine::ProgrammedPickup* MapMachine::programmed_chip(std::size_t index) const {
    const auto item = programmer.products.find(index);
    return item == programmer.products.end() ? nullptr : &item->second;
}

void MapMachine::register_office_parcel(std::size_t index, std::string identity) {
    const auto [registered,inserted] = office_parcels.emplace(index,std::move(identity));
    if (!inserted) throw std::runtime_error("The office parcel is already registered");
    try { append_inventory_pickup(index,{}); }
    catch (...) { office_parcels.erase(registered); throw; }
}

void MapMachine::append_inventory_pickup(std::size_t index, std::string revision) {
    if (inventory_table < 0 || index != inventory_items)
        throw std::runtime_error("Invalid pickup place in the House Map inventory");
    const auto old_count = inventory_items;
    const auto enlarged = inventory_class(old_count+1);
    constexpr std::array item_fields{"tool","requires_tool","held_by","output_released","installed","tool_wear"};
    const std::array actor_fields{std::pair{"selected",inventory_actors},
                                  std::pair{"slots",inventory_width*inventory_actors},
                                  std::pair{"workbench",std::size_t(1)}};
    std::vector<std::pair<const char*,std::vector<int64_t>>> saved;
    const auto save = [&](const char* name, std::size_t size) {
        const auto field = inventory_field(name,size);
        saved.emplace_back(name,std::vector<int64_t>(field.begin(),field.end()));
    };
    for (const auto* name : item_fields) save(name,old_count);
    for (const auto& [name,size] : actor_fields) save(name,size);
    inventory_revisions->reserve(old_count+1);
    if (!nodus_headless_set_module_class(canvas,inventory_table,enlarged.c_str()))
        throw std::runtime_error("Cannot add a workpiece to the House Map inventory table");
    inventory_revisions->push_back(std::move(revision));
    ++inventory_items;
    for (std::size_t i = 0; i < saved.size(); ++i) {
        const auto& [name,contents] = saved[i];
        auto field = inventory_field(name,i < item_fields.size() ? inventory_items : contents.size());
        std::copy(contents.begin(),contents.end(),field.begin());
    }
    inventory_field("output_released",inventory_items)[index] = 1;
    ++inventory_output_revision;
}

std::span<int64_t> MapMachine::inventory_field(const char* name, std::size_t size) const {
    if (inventory_table < 0) return {};
    uint64_t count{};
    const char* storage{};
    auto* data = static_cast<int64_t*>(nodus_headless_module_object_field(canvas,inventory_table,name,&count,&storage));
    if (!data || count != size || !storage || std::string_view(storage) != "int64")
        throw std::runtime_error(std::string("Invalid inventory board field ") + name);
    return {data,size};
}

int MapMachine::inventory_request(int action, int64_t target, std::function<void(int)> then) {
    if (inventory_table < 0) return 0;
    const auto actor = occupant_slot(player);
    if (actor < 0) return 0;
    const InventoryTool::Order order{++inventory_ticket,actor,action,target};
    if (!nodus_headless_canvas_port_publish(canvas,"inventory_order",&order,sizeof(order))) return 0;
    if (then) inventory_replies.emplace(order.ticket,std::move(then));
    return 1;   // sent; the receipt runs `then` once the board has consumed it
}

void MapMachine::receive_inventory() {
    InventoryTool::Receipt receipt{};
    std::size_t size{};
    while (inventory_table >= 0 &&
           nodus_headless_canvas_port_consume(canvas,"inventory_receipt",&receipt,sizeof(receipt),&size)) {
        if (size != sizeof(receipt)) throw std::runtime_error("Invalid inventory receipt");
        const auto reply = inventory_replies.find(receipt.ticket);
        if (reply == inventory_replies.end()) continue;
        auto then = std::move(reply->second);
        inventory_replies.erase(reply);
        then(static_cast<int>(receipt.result));
    }
}

int MapMachine::use_inventory_part(std::size_t index, std::function<void(int)> then) {
    return inventory_request(1,static_cast<int64_t>(index),[this,index,then=std::move(then)](int result) {
    if (result != 1 && result != 2) {
        if (then) then(result);
        return;
    }
    const auto cable = compute_cable_parts.find(index);
    if (cable != compute_cable_parts.end() && !compute->seat_cable(cable->second,result == 2))
        throw std::runtime_error("The compute cable could not update its Nodus FIFO: "+cable->second);
    if (const auto plug = view_plugs.find(index); plug != view_plugs.end())
        view_rack->seat_fiber(plug->second,result == 2);
    if (const auto plug = resident_rack.plugs.find(index); plug != resident_rack.plugs.end())
        seat_resident_cable(plug->second,result == 2);
    if (slime_) for (auto& fiber:slime_->fibers)
        if (fiber.part==index) slime_->seat_fiber(fiber,result==2);
    if (lab_vcr_part_ == index && (!video_matrix_ || !video_matrix_->seat_vcr_dvi(result == 2)))
        throw std::runtime_error("Cannot change the Lab VCR DVI FIFO");
    if (lab_tv_part_ == index && (!video_matrix_ || !video_matrix_->seat_tv_dvi(result == 2)))
        throw std::runtime_error("Cannot change the Lab TV DVI FIFO");
    if (slime_dvi_part_ == index && (!video_matrix_ || !video_matrix_->seat_slime_dvi(result == 2)))
        throw std::runtime_error("Cannot change the Slime DVI FIFO");
    if (map_dvi_part_ == index && (!video_matrix_ || !video_matrix_->seat_map_dvi(result == 2)))
        throw std::runtime_error("Cannot change the Map Console DVI FIFO");
    if (then) then(result);
    });
}

int MapMachine::place_inventory_part(std::function<void(int)> then) {
    return inventory_request(3,0,std::move(then));
}

bool MapMachine::place_portable_item(std::size_t item) {
    return inventory_request(7,static_cast<int64_t>(item))==1;
}

namespace {
constexpr std::array edit_inputs{"previous","direction","speed","elapsed","inward","forward",
    "soil_start","cavity","saved_heave","area","margin","soil_mass","soil_overhead","soil_dig",
    "soil_packing","soil_cell_m3","soil_void_m3"};
constexpr std::array edit_outputs{"distance","frontier","heave","allowed","soil_remaining",
    "soil_overhead_remaining","soil_packed_height","soil_mound_m3","soil_void_remaining","soil_response"};
}

void MapMachine::unmount_edit_card() {
    if (edit_card) {
        std::string error;
        nodus::machine::bind_machine_socket_tool(edit_card->graph,edit_card->table,edit_card->design,"",&error);
    }
    edit_card=nullptr;
    edit_known.clear();
    edit_queue.clear();
    edit_on_card=excavation_ports=excavation_card=false;
}

// The Room edit card is a chip in its own socket on the game-system rack, in the house like every other card.
void MapMachine::mount_edit_card(SocketedBoard& board,const std::filesystem::path& receipt) {
    unmount_edit_card();
    if (receipt.empty()) return;
    std::string error;
    char chip[1024]{};
    if (!gp_turing_product_loaded_tool(receipt.string().c_str(),chip,sizeof(chip)) ||
        !nodus::machine::bind_machine_socket_tool(board.graph,board.table,board.design,chip,&error))
        throw std::runtime_error("Cannot fit the fabricated Room edit card: "+error);
    edit_card=&board;
    excavation_ports=edit_has(false,"soil_response");
    if (excavation_ports) edit_answer(std::array<double,edit_inputs.size()>{});   // does the chip answer soil work?
}

bool MapMachine::edit_has(bool input,std::string_view name) const {
    if (!edit_card) return false;
    const auto& sockets=input?edit_card->design.inputs:edit_card->design.outputs;
    return std::ranges::find(sockets,name,&std::pair<std::string,std::string>::first)!=sockets.end();
}

int MapMachine::add_controls(NodusHeadlessGraph* graph,int table,const std::string& name) {
    const auto id="nodus.studio.controls."+name;
    auto& registry=tool_registry_global();
    registry.unregister_tool(id);
    if (!registry.register_tool({id,id,ToolCaps::None,{},[id] {
            return ToolRegistry::Factory::result_type(studio::machines::make_board_controls(id),
                                                      [](ITool* tool){delete tool;});
        }}))
        throw std::runtime_error(name+": cannot register its controls");
    const auto row=nodus_headless_bind_plugin_tool(graph,table,id.c_str());
    if (row<0) throw std::runtime_error(name+": cannot seat its controls");
    control_targets_.push_back({graph,table,row,name});
    return int(control_targets_.size())-1;
}

bool MapMachine::send_control(int target,const char* field,int index,int op,double value,double lo,double hi) {
    if (target<0 || control_desk_table_<0 || !house_canvas) return false;
    studio::machines::BoardControlOrder order{target,{}};
    std::strncpy(order.control.field.data(),field,order.control.field.size()-1);
    order.control.index=index;
    order.control.op=op;
    order.control.value=value;
    order.control.lo=lo;
    order.control.hi=hi;
    return nodus_headless_canvas_port_publish(house_canvas,"board_controls",&order,sizeof(order))!=0;
}

void MapMachine::boot_control_desk(NodusHeadlessGraph* house) {
    // The socketed boards' controls are their last gate.
    for (auto& [identity,board]:socketed_boards) if (!board.controls.empty()) {
        board.desk_pin=1+int(control_targets_.size());
        control_targets_.push_back({board.graph,board.table,int(board.gates().size())-1,identity});
    }
    const int boards=int(control_targets_.size());
    if (!boards) return;
    const std::string id="nodus.studio.control_desk";
    auto& registry=tool_registry_global();
    registry.unregister_tool(id);
    if (!registry.register_tool({id,id,ToolCaps::None,{},[id,boards] {
            return ToolRegistry::Factory::result_type(studio::machines::make_control_desk(id,boards),
                                                      [](ITool* tool){delete tool;});
        }}))
        throw std::runtime_error("Cannot register the control desk");
    control_desk_table_=add_table(house,"Control desk");
    if (control_desk_table_<0 || nodus_headless_bind_plugin_tool(house,control_desk_table_,id.c_str())<0)
        throw std::runtime_error("Cannot seat the control desk");
    const auto boundary=nodus_headless_canvas_root_module(house);
    const auto port=nodus_headless_declare_canvas_port(house,"board_controls",1,1);
    const GP_CanvasEdgeDesc ends{boundary,port,control_desk_table_,board_port(0,0)};
    const auto edge=boundary<0||port<0?-1:nodus_headless_add_edge(house,&ends,0);
    const NodusHeadlessFifoConfig orders{int32_t(sizeof(studio::machines::BoardControlOrder)),256,0,-1,2,0,0};
    if (edge<0 || !nodus_headless_configure_edge_fifo(house,edge,&orders))
        throw std::runtime_error("Cannot wire the control desk");
    const NodusHeadlessFifoConfig controls{int32_t(sizeof(studio::machines::BoardControl)),32,0,-1,2,0,0};
    char error[256]{};
    for (std::size_t k=0;k<control_targets_.size();++k) {
        const auto& target=control_targets_[k];
        if (nodus_headless_connect_across(house,control_desk_table_,board_port(0,1+int(k)),target.graph,target.table,
                board_port(target.row,0),("controls_"+target.name).c_str(),&controls,error,sizeof(error))<0)
            throw std::runtime_error(target.name+": cannot wire its controls: "+error);
    }
}

bool MapMachine::send_board_control(const SocketedBoard& board,const char* field,int index,int op,double value,
                                     double lo,double hi) {
    return board.desk_pin>0 && send_control(board.desk_pin-1,field,index,op,value,lo,hi);
}

void MapMachine::boot_edit_asker(NodusHeadlessGraph* house) {
    const auto found=socketed_boards.find(edit_clearance_board);
    if (found==socketed_boards.end() || !found->second.cabled) return;
    const auto& board=found->second;
    const int inputs=int(board.design.inputs.size()), outputs=int(board.design.outputs.size());
    if (inputs>int(studio::machines::CardAsk::capacity) || outputs>int(studio::machines::CardAsk::capacity))
        throw std::runtime_error("The Room edit card has more contacts than its asker");
    const std::string id="nodus.studio.room_edit.asker";
    auto& registry=tool_registry_global();
    registry.unregister_tool(id);
    if (!registry.register_tool({id,id,ToolCaps::None,{},[id,inputs,outputs] {
            return ToolRegistry::Factory::result_type(studio::machines::make_card_asker(id,inputs,outputs),
                                                      [](ITool* tool){delete tool;});
        }}))
        throw std::runtime_error("Cannot register the Room edit asker");
    edit_asker_table=add_table(house,"Room edit asker");
    if (edit_asker_table<0 || nodus_headless_bind_plugin_tool(house,edit_asker_table,id.c_str())<0)
        throw std::runtime_error("Cannot seat the Room edit asker");
    const auto boundary=nodus_headless_canvas_root_module(house);
    const auto ask=nodus_headless_declare_canvas_port(house,"edit_ask",1,1);
    const auto answer=nodus_headless_declare_canvas_port(house,"edit_answer",0,1);
    const auto wire=[&](const GP_CanvasEdgeDesc& ends,std::size_t bytes) {
        const auto edge=nodus_headless_add_edge(house,&ends,0);
        const NodusHeadlessFifoConfig fifo{int32_t(bytes),16,0,-1,2,0,0};
        if (edge<0 || !nodus_headless_configure_edge_fifo(house,edge,&fifo))
            throw std::runtime_error("Cannot wire the Room edit asker");
    };
    if (boundary<0 || ask<0 || answer<0) throw std::runtime_error("Cannot expose the Room edit asker's ports");
    wire({boundary,ask,edit_asker_table,board_port(0,0)},sizeof(studio::machines::CardAsk));
    wire({edit_asker_table,board_port(0,1),boundary,answer},sizeof(studio::machines::CardAnswer));
    const NodusHeadlessFifoConfig packets{8,8,0,nodus_headless_abstract_tensor_type_id(),2,16,0};
    char error[256]{};
    int pin=2;
    for (const auto& [name,_]:board.design.inputs)
        if (nodus_headless_connect_across(house,edit_asker_table,board_port(0,pin++),board.graph,board.table,
                nodus::machine::machine_contact(board.design,name),("edit_"+name).c_str(),&packets,error,sizeof(error))<0)
            throw std::runtime_error(std::string("Cannot cable the Room edit card: ")+error);
    for (const auto& [name,_]:board.design.outputs)
        if (nodus_headless_connect_across(board.graph,board.table,nodus::machine::machine_contact(board.design,name),
                house,edit_asker_table,board_port(0,pin++),("edit_"+name).c_str(),&packets,error,sizeof(error))<0)
            throw std::runtime_error(std::string("Cannot cable the Room edit card: ")+error);
}

// The card's answer to exactly this work, or null while the work waits for the house tick to run the card.
const std::vector<double>* MapMachine::edit_answer(std::span<const double> work) {
    if (!edit_card) return nullptr;
    std::vector<double> key(excavation_ports?edit_inputs.size():EditWork{}.size());
    std::ranges::copy(work.first(std::min(work.size(),key.size())),key.begin());
    if (const auto known=edit_known.find(key); known!=edit_known.end()) return &known->second;
    if (std::ranges::find(edit_queue,key)==edit_queue.end()) edit_queue.push_back(std::move(key));
    return nullptr;
}

void MapMachine::feed_edit() {
    if (!edit_card || edit_on_card || edit_queue.empty() || edit_asker_table<0) return;
    const auto& work=edit_queue.front();
    // The work in the card's own contact order; a card missing a contact the work needs refuses it.
    studio::machines::CardAsk ask{++edit_ticket,{}};
    const auto& inputs=edit_card->design.inputs;
    for (std::size_t i=0;i<work.size();++i) {
        const auto found=std::ranges::find(inputs,std::string_view(edit_inputs[i]),
                                           &std::pair<std::string,std::string>::first);
        if (found==inputs.end()) {
            edit_known[work]={};
            edit_queue.pop_front();
            return;
        }
        ask.values[std::size_t(found-inputs.begin())]=work[i];
    }
    if (!nodus_headless_canvas_port_publish(house_canvas,"edit_ask",&ask,sizeof(ask))) return;
    edit_on_card=true;
    edit_waited=0;
}

void MapMachine::receive_edit() {
    if (!edit_card || !edit_on_card) return;
    std::optional<studio::machines::CardAnswer> answer;
    studio::machines::CardAnswer packet{};
    size_t bytes{};
    while (nodus_headless_canvas_port_consume(house_canvas,"edit_answer",&packet,sizeof(packet),&bytes))
        if (bytes==sizeof(packet) && packet.ticket==edit_ticket) answer=packet;
    if (!answer && ++edit_waited<600) return;   // the card has not answered yet
    std::vector<double> result(excavation_ports?edit_outputs.size():EditResult{}.size());
    const auto& outputs=edit_card->design.outputs;
    for (std::size_t i=0;i<result.size();++i) {
        const auto found=std::ranges::find(outputs,std::string_view(edit_outputs[i]),
                                           &std::pair<std::string,std::string>::first);
        const auto value=answer && found!=outputs.end()?answer->values[std::size_t(found-outputs.begin())]:NAN;
        if (!std::isfinite(value)) {
            result.clear();
            break;
        }
        result[i]=value;
    }
    const auto work=std::move(edit_queue.front());
    edit_queue.pop_front();
    edit_on_card=false;
    if (excavation_ports && std::ranges::all_of(work,[](double value) { return value==0.; }))
        excavation_card=!result.empty() && result.back()==1.;
    if (edit_known.size()>=64) edit_known.clear();
    edit_known[work]=std::move(result);
}

MapMachine::Card MapMachine::edit_property(const EditWork& work,EditResult& result) {
    const auto* answer=edit_answer(work);
    if (!answer) return edit_card?Card::pending:Card::refused;
    if (answer->size()<result.size()) return Card::refused;
    std::ranges::copy(std::span(*answer).first(result.size()),result.begin());
    return Card::answered;
}

MapMachine::Card MapMachine::edit_soil(const std::array<double,6>& work,SoilResult& result) {
    if (!edit_card || !excavation_ports) return Card::refused;
    std::array<double,edit_inputs.size()> request{};
    std::ranges::copy(work,request.begin()+EditWork{}.size());
    const auto* answer=edit_answer(request);
    if (!answer) return Card::pending;
    if (answer->size()!=edit_outputs.size() || answer->back()!=1.) return Card::refused;
    result={(*answer)[4],(*answer)[5],(*answer)[6],(*answer)[7],(*answer)[8]};
    return Card::answered;
}

bool MapMachine::mounted_room_edit_card(std::size_t item) const {
    const auto board=socketed_boards.find(edit_clearance_board);
    return board!=socketed_boards.end() && board->second.seat &&
           installed_panel_boards()[*board->second.seat]==item+1;
}

bool MapMachine::save_socketed_cards(const std::filesystem::path& folder) const {
    const auto path=folder/"room-edit-card.txt", pending=folder/"room-edit-card.txt.tmp";
    if (socketed_boards.empty()) return true;
    const auto installed=installed_panel_boards();
    std::vector<std::size_t> cards;
    for (const auto& [_,board]:socketed_boards)
        if (board.seat && installed[*board.seat] && programmed_chip(installed[*board.seat]-1))
            cards.push_back(installed[*board.seat]-1);
    std::error_code error;
    if (cards.empty()) {
        std::filesystem::remove(path,error);
        return !error;
    }
    std::ranges::sort(cards);
    std::ofstream file(pending);
    file << "studio-socketed-cards-v2\n";
    for (const auto index:cards) {
        const auto& product=*programmed_chip(index);
        file << std::quoted(product.board) << ' ' << std::quoted(product.label) << ' '
             << product.job << ' ' << product.site << ' ' << std::quoted(product.receipt.string()) << '\n';
    }
    file.close();
    if (!file) return false;
    std::filesystem::rename(pending,path,error);
    return !error;
}

std::vector<MapMachine::ProgrammedPickup> MapMachine::saved_socketed_cards(const std::filesystem::path& folder) const {
    std::ifstream file(folder/"room-edit-card.txt");
    std::string schema;
    if (!(file>>schema)) return {};
    std::vector<ProgrammedPickup> cards;
    std::set<std::string> placed;
    const auto append=[&](const std::string& board,const std::string& label,uint64_t job,int site,const std::string& receipt) {
        const auto found=socketed_boards.find(board);
        if (found!=socketed_boards.end() && found->second.seat && job && programmer.sockets.contains(site) &&
            std::filesystem::is_regular_file(receipt) && placed.insert(board).second)
            cards.push_back({job,site,programmer.sockets.at(site).part,label,board,receipt});
    };
    if (schema=="studio-room-edit-card-v1") {
        uint64_t job{};
        int site{};
        std::string receipt;
        if (file>>job>>site>>std::quoted(receipt)) append(edit_clearance_board,"Room edit card",job,site,receipt);
    } else if (schema=="studio-socketed-cards-v2") {
        std::string board,label,receipt;
        uint64_t job{};
        int site{};
        while (file>>std::quoted(board)>>std::quoted(label)>>job>>site>>std::quoted(receipt))
            append(board,label,job,site,receipt);
    }
    return cards;
}

static void adopt_saved_programmed_card(const MapMachine::ProgrammedPickup& product) {
    const auto receipt=product.receipt.string();
    const auto parent=product.receipt.parent_path();
    const auto library=(product.factory ? parent : parent/"module_library").string();
    char tool[1024]{};
    if (!gp_turing_product_loaded_tool(receipt.c_str(),tool,sizeof(tool)) &&
        !gp_turing_product_adopt_and_load(receipt.c_str(),NODUS_REPO_ROOT,library.c_str(),nullptr,
                                          tool,sizeof(tool),nullptr,0))
        throw std::runtime_error("Cannot adopt the saved "+product.label);
}

std::vector<MapMachine::ProgrammedPickup> MapMachine::default_structure_cards(const std::filesystem::path& folder) const {
    std::vector<ProgrammedPickup> cards;
    const auto installed=installed_panel_boards();
    for (const auto& [identity,board]:socketed_boards) {
        if (board.factory_firmware.empty() || !board.seat || installed[*board.seat] ||
            std::ranges::any_of(programmer.products,[&](const auto& item) {
                return item.second.factory && item.second.board==identity;
            })) continue;
        if (programmer.sockets.empty()) throw std::runtime_error("Blueprint Desk needs the standard chip inventory profile");
        const auto& [site,profile]=*programmer.sockets.begin();
        const auto label=board.design.machine=="structure-integrity" ? "Structural integrity" : "Breakage";
        cards.push_back({0,site,profile.part,label,identity,packaged_file(folder,board.factory_firmware),true});
    }
    return cards;
}

void MapMachine::stage_saved_card(const ProgrammedPickup& product) {
    adopt_saved_programmed_card(product);
    programmer.completed=product;
}

void MapMachine::register_restored_programmed_card(const ProgrammedPickup& product,std::size_t index,bool in_programmer) {
    auto& socket=programmer.sockets.at(product.site);
    if ((!product.job && !product.factory) || socket.part!=product.part ||
        (in_programmer && (socket.item || product.factory)))
        throw std::runtime_error("Invalid saved programmer target");
    adopt_saved_programmed_card(product);
    const auto [entry,inserted]=programmer.products.emplace(index,product);
    if (!inserted) throw std::runtime_error("Saved programmer card already registered");
    try { append_inventory_pickup(index,product.board); }
    catch (...) { programmer.products.erase(entry); throw; }
    if (in_programmer) socket.item=index;
}

void MapMachine::register_restored_workpiece(std::size_t index,std::string revision) {
    append_inventory_pickup(index,std::move(revision));
}

void MapMachine::reattach_restored_fabricator_pickup(const FabricatorPickup& pickup,std::size_t index) {
    if (index>=inventory_items || !panel_order.offered || pickup.number!=*panel_order.offered ||
        pickup.number<=panel_order.pickup_after_value() || inventory_revisions->at(index)!=pickup.revision)
        throw std::runtime_error("Rebuilt property received a different Fabricator workpiece");
    if (fabrication_output_ready(index)) live_pickups.insert_or_assign(index,pickup.number);
    mail_panel(studio::machines::FieldMail::set_i64,"pickup_after",{},pickup.number);
    panel_order.pickup_sent=pickup.number;
}

void MapMachine::restore_saved_card_slot(std::size_t item) {
    const auto& board=socketed_boards.at(programmer.products.at(item).board);
    inventory_field("installed",inventory_items)[*board.seat]=item+1;
    inventory_field("output_released",inventory_items)[item]=0;
    refresh_socketed_boards();
}

MapMachine::Card MapMachine::edit_clearance(double margin) {
    EditWork work{};
    work.back()=margin;
    EditResult result{};
    const auto card=edit_property(work,result);
    return card==Card::answered && result[3]<1.-1e-8?Card::refused:card;
}

int MapMachine::collect_fabricator_output(std::size_t index) {
    if (programmed_chip(index)) return collect_inventory_pickup(index,[](auto done) { done(true); });
    if (const auto print = print_pickups.find(index); print != print_pickups.end()) {
        return collect_inventory_pickup(index,[this,part=print->second](auto done) {
            if (prints_in_tray(part) <= 0) return done(false);
            const auto& output = print_outputs.at(part);
            const auto picked = output.card->count("picked",output.job)+1.;
            auto field = output.card->field<uint8_t>("picked","uint8");
            std::memcpy(field.data()+output.job*sizeof(picked),&picked,sizeof(picked));
            done(true);
        });
    }
    if (const auto parcel = office_parcels.find(index); parcel != office_parcels.end()) {
        return collect_inventory_pickup(index,[this,identity=parcel->second](auto done) {
            std::ostringstream command;
            command << "take " << std::quoted(identity);
            stock_command(command.str(),[done](const std::string& reply) { done(reply.starts_with("OK ")); });
        });
    }
    const auto live = live_pickups.find(index);
    if (live == live_pickups.end()) return inventory_request(4,static_cast<int64_t>(index));
    const auto& key = inventory_revisions->at(index);
    if (key.size() >= panel_order.field("pickup_revision").size())
        throw std::runtime_error("Fabricator pickup revision does not fit its card");
    // The server row takes the workpiece in its next run and reports it on `taken`; the take slot holds one.
    return collect_inventory_pickup(index,[this,key,take=live->second](auto done) {
        if (*panel_order.take || live_take.done) return done(false);
        // The revision and the take go to the server's mail slot; the server takes the workpiece in its next run.
        if (!mail_panel(studio::machines::FieldMail::set_text,"pickup_revision",key) ||
            !mail_panel(studio::machines::FieldMail::set_i64,"take",{},take)) return done(false);
        live_take = {take,std::move(done)};
    });
}

void MapMachine::receive_live_take() {
    if (!live_take.done) return;
    // The take is in the slot once its mail has arrived, and done once the server has cleared it.
    if (*panel_order.take == live_take.take) live_take.seen = true;
    const bool taken = *panel_order.taken == live_take.take;
    if (!taken && (!live_take.seen || *panel_order.take) && ++live_take.waited < 1200) return;
    auto done = std::move(live_take.done);
    live_take = {};
    done(taken);
}

int MapMachine::collect_inventory_pickup(std::size_t index, Accept accept) {
    if (!fabrication_output_ready(index)) return 0;
    const auto before = inventory_slots();
    std::vector<int64_t> slots(before.begin(),before.end());
    return inventory_request(4,static_cast<int64_t>(index),[this,index,slots=std::move(slots),accept=std::move(accept)](int result) {
        if (result != 1) return;
        accept([this,index,slots](bool accepted) {
            if (accepted) {
                inventory_field("held_by",inventory_items)[index] = 0;
                inventory_field("output_released",inventory_items)[index] = 0;
                ++inventory_output_revision;
                return;
            }
            inventory_field("held_by",inventory_items)[index] = 0;
            auto held = inventory_field("slots",inventory_width*inventory_actors);
            const auto actor = static_cast<std::size_t>(occupant_slot(player));
            std::copy(slots.begin(),slots.end(),held.subspan(actor*inventory_width,inventory_width).begin());
        });
    });
}

bool MapMachine::load_stock_parcel(std::size_t index, std::string_view location, Reply then) {
    const auto parcel = office_parcels.find(index);
    const auto selected = inventory_selection();
    if (parcel == office_parcels.end() || !selected || inventory_slots()[selected-1] != index+1 ||
        !inventory_carried_here(index)) return false;
    std::ostringstream command;
    command << "load " << std::quoted(parcel->second) << ' ' << std::quoted(std::string(location));
    stock_command(command.str(),[this,index,then=std::move(then)](const std::string& reply) {
        if (!reply.starts_with("OK ")) return then(reply);
        inventory_request(6,static_cast<int64_t>(index),[this,then,text=reply.substr(3)](int retired) {
            if (retired == 1) ++inventory_output_revision;
            then(retired == 1 ? text : "Stock received the parcel, but inventory could not retire it");
        });
    });
    return true;
}

bool MapMachine::fabrication_output_ready(std::size_t index) const {
    const auto held = inventory_owners();
    const auto installed = installed_panel_boards();
    return index < held.size() && inventory_output_released()[index] && !held[index] && bench_inventory_part() != index &&
        std::find(installed.begin(),installed.end(),index+1) == installed.end();
}

std::span<const int64_t> MapMachine::inventory_output_released() const {
    return inventory_field("output_released",inventory_items);
}

std::optional<std::size_t> MapMachine::bench_inventory_part() const {
    const auto bench = inventory_field("workbench",1);
    return bench.empty() || !bench[0] ? std::nullopt : std::optional<std::size_t>(bench[0]-1);
}

void MapMachine::translate_inventory_pose(int pose, const Vec& offset) {
    if (!walk_world) return;
    auto transform = walk_world->poses.at(pose);
    for (int i = 0; i < 3; ++i) transform[12+i] = float(offset[i]);
    set_inventory_pose(pose,transform);
}

void MapMachine::set_inventory_pose(int pose, const Mat& transform) {
    if (!walk_world) return;
    walk_world->poses.at(pose) = transform;
    for (auto& box : walk_world->colliders)
        if (box.pose == pose) box.update(transform);
}

bool MapMachine::select_inventory_slot(int number) {
    return inventory_request(2,number-1) == 1;
}

bool MapMachine::equip_inventory_item(std::size_t index) {
    return inventory_request(5,static_cast<int64_t>(index)) == 1;
}

std::span<const int64_t> MapMachine::inventory_slots() const {
    if (inventory_table < 0) return {};
    const auto actor = occupant_slot(player);
    if (actor < 0) return {};
    return inventory_field("slots",inventory_width*inventory_actors).subspan(actor*inventory_width,inventory_width);
}

int MapMachine::inventory_selection() const {
    if (inventory_table < 0) return 0;
    const auto actor = occupant_slot(player);
    return actor < 0 ? 0 : static_cast<int>(inventory_field("selected",inventory_actors)[actor]);
}

bool MapMachine::inventory_carried_here(std::size_t index) const {
    const auto actor = occupant_slot(player);
    const auto owners = inventory_owners();
    return actor >= 0 && index < owners.size() && owners[index] == actor+1;
}

std::span<const int64_t> MapMachine::inventory_owners() const {
    return inventory_field("held_by",inventory_items);
}

MapMachine::InventoryReload MapMachine::inventory_for_reload() const {
    InventoryReload snapshot;
    if (inventory_table<0) return snapshot;
    const auto copy=[&](const char* name,std::size_t count) {
        const auto field=inventory_field(name,count);
        snapshot.emplace(name,std::vector<int64_t>(field.begin(),field.end()));
    };
    for (const auto* name:{"held_by","installed","output_released","tool_wear"}) copy(name,inventory_items);
    copy("slots",inventory_actors*inventory_width);
    copy("selected",inventory_actors);
    copy("workbench",1);
    return snapshot;
}

void MapMachine::restore_inventory_for_reload(const InventoryReload& state) {
    if (inventory_for_reload().size()!=state.size())
        throw std::runtime_error("Rebuilt property inventory has a different table");
    for (const auto& [name,values]:state) {
        auto field=inventory_field(name.c_str(),values.size());
        std::ranges::copy(values,field.begin());
    }
    for (const auto& [index,name]:view_plugs)
        view_rack->seat_fiber(name,!inventory_owners()[index]);
    if (compute) for (const auto& [index,cable]:compute_cable_parts)
        if (!compute->seat_cable(cable,!inventory_owners()[index]))
            throw std::runtime_error("Cannot restore compute cable "+cable);
}

bool MapMachine::deposit_construction_part(std::size_t index) {
    return inventory_request(8,static_cast<int64_t>(index))==1;
}

bool MapMachine::withdraw_construction_part(std::size_t index) {
    return inventory_request(9,static_cast<int64_t>(index))==1;
}

void MapMachine::restore_construction_part(std::size_t index) {
    if (index>=inventory_items) throw std::runtime_error("Unknown construction inventory part");
    inventory_field("held_by",inventory_items)[index]=-1;
}

std::span<const int64_t> MapMachine::installed_panel_boards() const {
    return inventory_field("installed",inventory_items);
}

int64_t MapMachine::place(const std::string& name) const {
    const auto it = std::find_if(places.begin(), places.end(), [&](const Place& p) { return p.name == name; });
    if (it == places.end()) throw std::runtime_error("Unknown map place " + name);
    return it - places.begin();
}

void* MapMachine::field_storage(const char* name, std::size_t required, std::string_view expected) const {
    uint64_t count = 0;
    const char* storage = nullptr;
    auto* data = nodus_headless_module_object_field(canvas, table, name, &count, &storage);
    if (!data || count < required || !storage || std::string_view(storage) != expected)
        throw std::runtime_error(std::string("Invalid MapState field ") + name);
    return data;
}

int64_t* MapMachine::field(const char* name, std::size_t required) const {
    return static_cast<int64_t*>(field_storage(name, required, "int64"));
}

double* MapMachine::ToneGenerator::scalar(const std::string& field) const {
    if (!graph) return nullptr;
    std::uint64_t count{};
    const char* storage{};
    auto* value = nodus_headless_module_object_field(graph, table, field.c_str(), &count, &storage);
    return value && count == 1 && storage && std::string_view(storage) == "float64" ?
        static_cast<double*>(value) : nullptr;
}

bool MapMachine::ToneGenerator::request_mode(int mode) const {
    return request_execution_mode(graph,table,mode);
}

namespace {
std::string_view power_room(std::string_view owner) { return owner.substr(0,owner.find('/')); }

std::size_t power_field_bytes(NodusHeadlessGraph* graph,int module,const std::string& schema) {
    std::istringstream lines(schema);
    std::set<const void*> seen;
    std::size_t bytes=0;
    for (std::string line;std::getline(lines,line);) {
        std::istringstream field(line);
        std::string key,name;
        if (!(field>>key>>name) || key!="field") continue;
        uint64_t count{};
        const char* type{};
        const auto* data=nodus_headless_module_object_field(graph,module,name.c_str(),&count,&type);
        if (!data || !type || !seen.insert(data).second) continue;
        const std::string_view dtype(type);
        if (dtype=="float64" || dtype=="int64" || dtype=="uint64") bytes+=count*8;
        else if (dtype=="float32" || dtype=="int32" || dtype=="uint32") bytes+=count*4;
        else if (dtype=="uint8" || dtype=="int8") bytes+=count;
    }
    return bytes;
}
}

void MapMachine::boot_learning(NodusHeadlessGraph* house,const std::filesystem::path& folder) {
    if (nn.product.empty()) return;
    mount_learning(nn,house,folder);
    if (!hal.board.empty()) {
        hal.policy.owner=hal.board.substr(0,hal.board.rfind('.'))+".card_bus";
        hal.policy.product=nn.product;
        mount_learning(hal.policy,house,folder);
    }
}

void MapMachine::mount_learning(LearningRack& nn,NodusHeadlessGraph* house,const std::filesystem::path& folder) {
    nodus::machine::MachineTable design;
    std::string error;
    if (!nodus::machine::read_machine_table(packaged_file(folder,nn.product).string(),design,&error))
        throw std::runtime_error(nn.owner+": "+error);
    for (const auto* name:{"learning","inference_x","training_x","training_target",
                           "prediction","weight_updates.weight","weight_updates.bias"})
        if (nodus::machine::machine_contact(design,name)<0)
            throw std::runtime_error(nn.owner+": missing "+name);
    if (design.inputs.size()!=4 || design.outputs.size()!=3 ||
        design.vectors.at("weight").size()!=6 || design.vectors.at("bias").size()!=2)
        throw std::runtime_error("Learning rack needs the certified 3x2 carrier");
    std::ranges::copy(design.vectors.at("weight"),nn.weights.begin());
    std::ranges::copy(design.vectors.at("bias"),nn.bias.begin());
    for (auto suffix:{".feed.write",".feed.read"}) {
        const auto name="nodus.machine."+design.machine+suffix;
        if (!tool_registry_global().find(name)) tone_tools.push_back(name);
    }
    if (&nn!=&hal.policy && !nodus::machine::register_machine_rows(design,&error)) throw std::runtime_error(nn.owner+": "+error);
    nn.graph=add_canvas(house,nn.owner.substr(0,nn.owner.rfind('/')),empty_canvas);
    const auto module=nodus::machine::add_machine_table(nn.graph,design,nn.owner,{},&error);
    if (module<0 || !nodus_headless_set_module_empty_input(nn.graph,module,1))
        throw std::runtime_error("Cannot mount "+nn.owner+": "+error);
    const NodusHeadlessFifoConfig fifo{8,4,0,nodus_headless_abstract_tensor_type_id(),2,16,0};
    for (const auto& [name,field]:design.inputs)
        if (!nodus_headless_declare_input_port_ex(nn.graph,name.c_str(),module,
                nodus::machine::machine_contact(design,name),&fifo))
            throw std::runtime_error("Cannot connect learning input "+name);
    for (const auto& [name,field]:design.outputs)
        if (!nodus_headless_declare_output_port_ex(nn.graph,name.c_str(),module,
                nodus::machine::machine_contact(design,name),&fifo,1))
            throw std::runtime_error("Cannot connect learning output "+name);
}

bool MapMachine::learning_ready() const {
    if (!nn.graph || nn.seats.size()!=4) return false;
    const auto installed=installed_panel_boards();
    for (const auto& [name,index]:nn.seats)
        if (index>=installed.size() || installed[index]<=0) return false;
    return true;
}

void MapMachine::request_learning_batch(bool first) {
    if (nn.batching) return;
    nn.batching=true;
    stock_command(first?"dataset load":"dataset next",[this,first](const std::string& response) {
        nn.batching=false;
        try {
            if (learning_batch(response)) {
                if (first) { nn.loaded=nn.request=true; nn.status="Dataset loaded from drive. Learning off"; }
            } else if (!first && nn.status=="Dataset complete") request_learning_batch(true);
            else nn.loaded=nn.enabled=false;
        } catch (const std::exception& e) {
            nn.status=e.what();
            nn.loaded=nn.enabled=false;
        }
    });
}

bool MapMachine::learning_batch(const std::string& response) {
    std::istringstream data(response);
    std::string status;
    data>>status;
    if (status!="OK") {
        nn.status=response=="END"?"Dataset complete":response;
        return false;
    }
    std::string hex;
    if (!(data>>hex) || hex.size()!=16*(nn.x.size()+nn.target.size()))
        throw std::runtime_error("Invalid dataset reply length");
    std::size_t at{};
    const auto read=[&](double& value) {
        std::uint64_t bits{};
        const auto* begin=hex.data()+at;
        const auto parsed=std::from_chars(begin,begin+16,bits,16);
        value=std::bit_cast<double>(bits);
        if (parsed.ec!=std::errc{} || parsed.ptr!=begin+16 || !std::isfinite(value))
            throw std::runtime_error("Invalid dataset value");
        at+=16;
    };
    for (auto& v:nn.x) read(v);
    for (auto& v:nn.target) read(v);
    return true;
}

std::string MapMachine::learning_control(std::string_view action) {
    if (action.starts_with("hal.")) {
        const auto key=action.substr(4);
        constexpr std::array<std::string_view,7> keys{"video","control","geometry","ethernet","fiber","clear","mode"};
        const auto found=std::ranges::find(keys,key);
        if (!hal.policy.graph || found==keys.end()) return "HAL panel absent";
        const int64_t index=found-keys.begin();
        return nodus_headless_canvas_port_publish(house_canvas,"hal_keys",&index,sizeof(index))?
            "HAL key sent":"HAL input busy";
    }
    if (!nn.graph) return "No learning rack";
    if (action=="learn" && nn.enabled) {
        nn.enabled=false;
        return nn.status="Learning off";
    }
    if (nn.pending) return "Waiting for the current batch";
    if (action=="load") {
        nn.loaded=nn.enabled=nn.request=false;
        request_learning_batch(true);
        return nn.status="Loading the dataset from the drive";
    }
    if (!learning_ready()) return "Seat FORWARD, BACKWARD, LOSS and OPTIMIZER";
    if (!nn.loaded) return "Press LOAD on DATASET";
    nn.enabled=true;
    return nn.status="Learning on";
}

void MapMachine::feed_learning() {
    feed_hal();
    if (!nn.graph || nn.pending || !nn.loaded || (!nn.enabled && !nn.request)) return;
    if (!learning_ready()) { nn.enabled=false; return; }
    feed_learning(nn);
}

void MapMachine::feed_learning(LearningRack& nn) {
    nn.training=nn.enabled;
    nn.request=false;
    const double gate=nn.training?1.:0.;
    const auto send=[&](int i,const char* name,const double* values,std::uint64_t count) {
        auto& id=nn.inputs[i];
        id=nodus_headless_tensor_create(NODUS_DTYPE_F64,1,&count);
        const auto bytes=count*sizeof(double);
        if (!id || nodus_headless_tensor_write(id,0,values,bytes)!=bytes ||
            !nodus_headless_push_token(nn.graph,name,&id,sizeof(id)))
            throw std::runtime_error(std::string("Cannot publish learning input ")+name);
    };
    send(0,"learning",&gate,1);
    send(1,"inference_x",nn.x.data(),6);
    send(2,"training_x",nn.x.data(),nn.x.size());
    send(3,"training_target",nn.target.data(),nn.target.size());
    nn.pending=7;
}

void MapMachine::receive_learning() {
    receive_learning(nn);
    receive_hal();
}

void MapMachine::receive_learning(LearningRack& nn) {
    if (!nn.pending) return;
    const auto receive=[&](unsigned bit,const char* name,auto& values) {
        if (!(nn.pending&bit)) return;
        std::uint64_t id{};
        std::size_t got{};
        if (!nodus_headless_pull_token(nn.graph,name,&id,sizeof(id),&got)) return;
        const auto bytes=values.size()*sizeof(double);
        if (got!=sizeof(id) || !id) throw std::runtime_error("Invalid learning tensor handle");
        const auto read=nodus_headless_tensor_read(id,0,values.data(),bytes);
        nodus_headless_tensor_destroy(id);
        if (read!=bytes) throw std::runtime_error(std::string("Short learning tensor on ")+name);
        nn.pending&=~bit;
    };
    receive(1,"prediction",nn.prediction);
    receive(2,"weight_updates.weight",nn.weights);
    receive(4,"weight_updates.bias",nn.bias);
    if (nn.pending) return;
    for (auto& id:nn.inputs) { nodus_headless_tensor_destroy(id); id=0; }
    if (!nn.training) { ++nn.inferences; return; }
    ++nn.updates;
    if (!nn.enabled) return;
    request_learning_batch(false);
}

void MapMachine::boot_tones(NodusHeadlessGraph* house, const std::filesystem::path& folder) {
    std::map<std::string, NodusHeadlessGraph*> racks;
    std::map<std::string, nodus::machine::MachineTable> products;
    for (auto& [owner, tone] : tones) {
        const auto rack = owner.substr(0, owner.rfind('/'));
        auto& canvas = racks[rack];
        if (!canvas) canvas = add_canvas(house, rack, empty_canvas);

        auto [product, loaded] = products.try_emplace(tone.product);
        const auto& table = product->second;
        std::string error;
        if (loaded) {
            if (!nodus::machine::read_machine_table(packaged_file(folder,tone.product).string(),product->second,&error))
                throw std::runtime_error(tone.board + ": " + error);
            // Machine-table rows live in the process registry. Editions reopen in this same process.
            const auto prefix="nodus.machine."+table.machine;
            const auto remember=[&](const std::string& name) {
                if (!tool_registry_global().find(name)) tone_tools.push_back(name);
            };
            remember(prefix+".feed.write");
            remember(prefix+".feed.read");
            if (!table.previous.empty()) remember(prefix+".feed.previous");
            for (const auto& stage:table.stages) if (stage.receipt.empty()) remember(prefix+"."+stage.name);
            if (!nodus::machine::register_machine_rows(table,&error))
                throw std::runtime_error(tone.board + ": " + error);
        }

        tone.graph = canvas;
        tone.table = nodus::machine::add_machine_table(canvas,table,tone.board,{},&error);
        if (tone.table < 0 || !nodus_headless_set_module_empty_input(canvas,tone.table,1))
            throw std::runtime_error("Cannot mount " + tone.board + ": " + error);
        tone.power.field_bytes=power_field_bytes(canvas,tone.table,table.class_text);
        tone.control_target=add_controls(canvas,tone.table,"tone."+owner);   // its knobs and inlets
        for (const auto& [pin, control] : tone.controls)
            if (!tone.scalar(control.field)) throw std::runtime_error(tone.board + ": no field for " + pin);
        const auto* dt = tone.scalar("dt");
        if (!dt || *dt <= 0.) throw std::runtime_error(tone.board + ": invalid sample rate");
        tone.rate = 1. / *dt;
        tone.period = table.frame * *dt;
        tone.silence = nodus_tensor_create(NODUS_DTYPE_F64,1,&table.frame);
        if (!tone.silence || nodus_tensor_zero(tone.silence,0,0) < 0)
            throw std::runtime_error("Cannot reserve unpatched tone-generator input");
        // The tone's sample clock: a crystal beside it on the rack, clocked by its room's clock, sends a silent block
        // to every input each block period; nothing outside the house paces the tone.
        const auto clock_id="nodus.studio.tone_clock."+owner;
        const auto outputs=int(table.inputs.size());
        if (!tool_registry_global().register_tool({clock_id,clock_id,ToolCaps::None,{},
                [clock_id,period=tone.period,block=tone.silence,outputs] {
            return ToolRegistry::Factory::result_type(
                studio::machines::make_tone_sample_clock(clock_id,period,block,outputs),[](ITool* tool){delete tool;});
        }})) throw std::runtime_error(tone.board+": cannot register its sample clock");
        tone_tools.push_back(clock_id);
        const auto crystal=add_table(canvas,tone.board+" sample clock");
        if (crystal<0 || nodus_headless_bind_plugin_tool(canvas,crystal,clock_id.c_str())<0)
            throw std::runtime_error(tone.board+": cannot fit its sample clock");
        const NodusHeadlessFifoConfig fifo{8,4,0,nodus_headless_abstract_tensor_type_id(),2,16,0};
        int pin=1;
        for (const auto& [socket, field] : table.inputs) {
            const GP_CanvasEdgeDesc wire{crystal,board_port(0,pin++),tone.table,nodus::machine::machine_contact(table,socket)};
            const auto edge=nodus_headless_add_edge(canvas,&wire,0);
            if (edge<0 || !nodus_headless_configure_edge_fifo(canvas,edge,&fifo))
                throw std::runtime_error("Cannot clock " + owner + "/" + socket);
        }
        subscribe_room_clock(tone.board+"/sample_clock",canvas,crystal);
    }
}

void MapMachine::feed_tones() {
    for (auto& [owner, tone] : tones) {
        if (!tone_powered(owner)) continue;
        if (house_power_) {
            const auto rack_room=house_power_->rack_room(owner);
            const auto room=rack_room.empty()?power_room(owner):rack_room;
            // DEFECT: read off the house power machines' states and sent as controls; the power machines should
            // send the supply on wires to the generator's inlets themselves.
            const auto send=[&](std::size_t k,const char* field,double volts) {
                if (tone.inlets_sent[k]==volts || !tone.scalar(field)) return;
                if (send_control(tone.control_target,field,0,studio::machines::BoardControl::fill,volts))
                    tone.inlets_sent[k]=volts;
            };
            send(0,"mains_inlet_v",house_power_->rack_volts(owner).value_or(house_power_->volts_in(room)));
            if (const auto* supply=house_power_->transformer_for(room)) send(1,"analog_supply_v",supply->secondary_v);
        }
    }
}

std::span<double> MapMachine::SocketedBoard::field(const char* name) const {
    uint64_t count{};
    const char* storage{};
    auto* data = static_cast<double*>(nodus_headless_module_object_field(graph,table,name,&count,&storage));
    if (!data || count != design.frame || !storage || std::string_view(storage) != "float64") return {};
    return {data,static_cast<std::size_t>(count)};
}

static bool self_powered_socket(std::string_view name) {
    return name.starts_with("pond-") || name.starts_with("weather-") || name.starts_with("structure-") ||
           name=="soil-wheelbarrow";
}

namespace {
}

void MapMachine::boot_socketed_boards(NodusHeadlessGraph* house,const std::filesystem::path& folder,
                                     const BlueprintMachine::Endpoint& desk,std::string_view desk_owner) {
    std::map<std::string,NodusHeadlessGraph*> racks;
    for (auto& [identity,board] : socketed_boards) {
        const auto owner = identity.substr(0,identity.rfind('/'));
        const auto rack = owner.substr(0,owner.rfind('/'));
        if (desk.canvas && owner==desk_owner) board.graph=desk.canvas;
        else {
            auto& graph=racks[rack];
            if (!graph) graph=add_canvas(house,rack,empty_canvas);
            board.graph=graph;
        }
        auto* graph=board.graph;
        std::string error;
        // The heavens' cloud card is cabled: the cloud board asks it on its enable contact and takes its answer
        // off its output contacts.
        board.cabled=identity==edit_clearance_board ||
            (!heavens_.clouds_file.empty() && identity==heavens_.cloud_card) ||
            (irrigation_seed_ && std::ranges::find(irrigation_seed_->soil_cards,identity,
                &studio::machines::IrrigationModel::SoilCard::board)!=irrigation_seed_->soil_cards.end()) ||
            (ground_seed_ && std::ranges::find(ground_seed_->cards,identity)!=ground_seed_->cards.end()) ||
            (pond_seed_ && std::ranges::find(pond_seed_->board,identity)!=pond_seed_->board.end());
        if (!nodus::machine::read_machine_table(packaged_file(folder,board.product).string(),board.design,&error) ||
            (board.table = board.cabled ? nodus::machine::add_cabled_machine_socket(graph,board.design,identity,&error)
                                        : nodus::machine::add_socketed_machine_table(graph,board.design,identity,&error)) < 0)
            throw std::runtime_error(identity + ": " + error);
        if (graph==desk.canvas && room_timing_ && !room_timing_->desk_room_name.empty() &&
            (board.design.machine=="structure-integrity" || board.design.machine=="structure-breakage")) {
            const auto id="nodus.studio."+board.design.machine+".work";
            tool_registry_global().unregister_tool(id);
            if (!tool_registry_global().register_tool({id,id,ToolCaps::None,{},[id] {
                return ToolRegistry::Factory::result_type(studio::machines::make_work_gate(id),
                    [](ITool* tool){delete tool;});
            }})) throw std::runtime_error(identity+": cannot register the structural work gate");
            board.work_gate=id;
        }
        // A self-powered card's outputs are watched by a row on its table and leave on a wire when they change.
        if (!board.cabled && identity!=edit_clearance_board && self_powered_socket(board.design.machine)) {
            std::vector<studio::machines::FieldWatch> watches;
            for (const auto& [_,field]:board.design.outputs) watches.push_back({field,0,field});
            const auto id="nodus.studio.board_report."+identity;
            auto& registry=tool_registry_global();
            registry.unregister_tool(id);
            if (!registry.register_tool({id,id,ToolCaps::None,{},[id,watches] {
                    return ToolRegistry::Factory::result_type(studio::machines::make_field_mail(id,{},watches),
                                                              [](ITool* tool){delete tool;});
                }}))
                throw std::runtime_error(identity+": cannot register its report");
            board.report=id;
        }
        board.power.field_bytes=power_field_bytes(graph,board.table,board.design.class_text);
        // Every board with a time step has its own timing card, its first row; its room's clock is wired to it when
        // the house clock boots (boot_room_timing).
        if (identity!=edit_clearance_board && !board.field("dt").empty())
            board.timing_card=fit_timing_card(identity,graph,board.table,folder,"dt");
        // Its controls, the last gate: the hand on its knobs and the supply on its inlets arrive on a wire.
        if (!board.cabled && identity!=edit_clearance_board) {
            const auto id="nodus.studio.board_controls."+identity;
            auto& registry=tool_registry_global();
            registry.unregister_tool(id);
            if (!registry.register_tool({id,id,ToolCaps::None,{},[id] {
                    return ToolRegistry::Factory::result_type(studio::machines::make_board_controls(id),
                                                              [](ITool* tool){delete tool;});
                }}))
                throw std::runtime_error(identity+": cannot register its controls");
            board.controls=id;
        }
        if (const auto gates=board.gates(); !gates.empty()) {
            if (!nodus::machine::bind_machine_socket_gated(graph,board.table,board.design,{},gates,&error))
                throw std::runtime_error(identity+": "+error);
            // The report's and the work gate's wires to the shell: outputs and evaluations out, requests in.
            const auto boundary=nodus_headless_canvas_root_module(graph);
            const auto row=[&](const std::string& id){
                return int(std::ranges::find(gates,id)-gates.begin());
            };
            const auto wire=[&](const GP_CanvasEdgeDesc& ends,int bytes,bool latest) {
                const auto edge=nodus_headless_add_edge(graph,&ends,0);
                const NodusHeadlessFifoConfig fifo{bytes,latest?1:32,latest?1:0,-1,2,0,0};
                if (edge<0 || !nodus_headless_configure_edge_fifo(graph,edge,&fifo))
                    throw std::runtime_error(identity+": cannot wire its report");
            };
            if (!board.report.empty()) {
                const auto port=nodus_headless_declare_canvas_port(graph,("report:"+identity).c_str(),0,1);
                wire({board.table,board_port(row(board.report),2),boundary,port},
                     int(sizeof(studio::machines::FieldMail)),false);
            }
            if (!board.work_gate.empty()) {
                const auto ask=nodus_headless_declare_canvas_port(graph,("work:"+identity).c_str(),1,1);
                const auto done=nodus_headless_declare_canvas_port(graph,("worked:"+identity).c_str(),0,1);
                wire({boundary,ask,board.table,board_port(row(board.work_gate),0)},int(sizeof(int32_t)),true);
                wire({board.table,board_port(row(board.work_gate),1),boundary,done},int(sizeof(uint64_t)),true);
            }
        }
        if (identity==edit_clearance_board || self_powered_socket(board.design.machine)) continue;
        for (const auto* field : {"dt","level","mode","reset","output_v"})
            if (board.field(field).empty()) throw std::runtime_error(identity + ": missing board field " + field);
    }
}

void MapMachine::subscribe_room_clock(const std::string& identity,NodusHeadlessGraph* graph,int table,int row,int input) {
    if (!room_timing_) throw std::runtime_error(identity+": it needs the house clock");
    auto& clock=room_timing_->board_clocks[identity];
    clock.graph=graph;
    clock.table=table;
    clock.row=row;
    clock.input=input;
    const auto owner_name=std::string_view(identity).substr(0,identity.rfind('/'));
    const auto rack_room=house_power_?house_power_->rack_room(owner_name):std::string_view{};
    clock.room=place(std::string(rack_room.empty()?power_room(owner_name):rack_room));
}

std::string MapMachine::fit_timing_card(const std::string& identity,NodusHeadlessGraph* graph,int table,
                                        const std::filesystem::path& folder,const char* step_field) {
    subscribe_room_clock(identity,graph,table);
    room_timing_->load_card_law(folder);
    const auto id="nodus.studio.board_timing."+identity;
    if (!tool_registry_global().register_tool({id,id,ToolCaps::None,{},
            [id,layout=room_timing_->card_layout(),field=std::string(step_field)] {
        return ToolRegistry::Factory::result_type(studio::machines::make_board_timing_card(id,layout,field),
            [](ITool* tool){delete tool;});
    }})) throw std::runtime_error(identity+": cannot register its timing card");
    room_timing_->registered.push_back(id);
    return id;
}

void MapMachine::card_ahead_of_chip(const std::string& identity,NodusHeadlessGraph* graph,int table,
                                    const std::string& chip,const std::filesystem::path& folder,const char* step_field) {
    const auto card=fit_timing_card(identity,graph,table,folder,step_field);
    const GP_CanvasModuleRowDesc rows[]{{1,0,0,1,card.c_str()},{1,0,0,1,chip.c_str()}};
    if (!nodus_headless_set_module_rows(graph,table,rows,2))
        throw std::runtime_error(identity+": cannot fit its timing card ahead of its chip");
}

void MapMachine::advance_room_clock(std::string_view owner,double seconds) {
    if (!room_timing_ || !(seconds>0.)) return;
    const auto rack_room=house_power_?house_power_->rack_room(owner):std::string_view{};
    const auto room=place(std::string(rack_room.empty()?power_room(owner):rack_room));
    std::lock_guard lock(room_timing_->advance_mutex);
    room_timing_->advances[room]+=seconds;
}

void MapMachine::refresh_socketed_boards() {
    if (socketed_boards.empty() || inventory_table < 0) return;
    const auto installed = installed_panel_boards();
    const auto owners = inventory_owners();
    const auto bench = bench_inventory_part();
    for (auto& [identity,board] : socketed_boards) {
        const auto owner = std::string_view(identity).substr(0,identity.rfind('/'));
        std::optional<std::size_t> active;
        const auto cord=tone_power_cords.find(std::string(owner));
        const bool plugged=cord==tone_power_cords.end() || !owners[cord->second];
        const auto rack_room=house_power_?house_power_->rack_room(owner):std::string_view{};
        const auto room=rack_room.empty()?power_room(owner):rack_room;
        const bool studio_lights=room=="photo_studio" || room=="dark_studio";
        const auto* supply=house_power_?house_power_->transformer_for(studio_lights?"photo_studio":room):nullptr;
        const double mains=house_power_?house_power_->rack_volts(owner).value_or(
            studio_lights?house_power_->volts_at("studio-lighting"):house_power_->volts_in(room)):120.;
        if (board.seat && installed[*board.seat] &&
            (!board.chassis || (!owners[*board.chassis] && bench!=board.chassis)) &&
            (self_powered_socket(board.design.machine) || (plugged && mains>=85. && (!supply || supply->secondary_v>=8.))))
            active=installed[*board.seat]-1;
        if (active != board.active_chip) {
            const auto* product = active ? programmed_chip(*active) : nullptr;
            if (active && (!product || product->board != identity)) throw std::runtime_error("Wrong chip fitted to " + identity);
            std::string error;
            if (identity==edit_clearance_board)
                mount_edit_card(board,product ? product->receipt : std::filesystem::path{});
            else {
                const auto receipt=product ? product->receipt.string() : std::string{};
                // The board's gates (its timing card, a structural work gate, its controls) stay first as chips
                // come and go.
                const auto gates=board.gates();
                char chip[1024]{};
                if (!receipt.empty() && !gp_turing_product_loaded_tool(receipt.c_str(),chip,sizeof(chip)))
                    throw std::runtime_error(identity+": no adopted chip for "+receipt);
                if (board.cabled ? !nodus::machine::bind_machine_socket_tool(board.graph,board.table,board.design,chip,&error)
                                 : !nodus::machine::bind_machine_socket_gated(board.graph,board.table,board.design,chip,gates,&error))
                    throw std::runtime_error(identity + ": " + error);
            }
            board.active_chip = active;
        }
        if (active && identity!=edit_clearance_board) {
            // DEFECT: the supply is read off the house power machines' states here and sent to the board's inlets
            // as controls; the power machines should send it on wires to the boards' inlets themselves.
            const auto send=[&](std::size_t k,const char* field,double volts) {
                if (board.inlets_sent[k]==volts) return;
                if (send_board_control(board,field,0,studio::machines::BoardControl::fill,volts))
                    board.inlets_sent[k]=volts;
            };
            if (house_power_) {
                send(0,"mains_inlet_v",mains);
                send(1,"line_v",board.design.machine=="dimmer-pack" && !studio_lights?
                    house_power_->volts_at("studio-lighting"):mains);
            }
            if (supply) send(2,"analog_supply_v",supply->secondary_v);
        } else board.inlets_sent={NAN,NAN,NAN};
    }
}

std::optional<double> MapMachine::pond_card_output(std::string_view identity,std::span<const double> work) {
    std::array<double,1> result{};
    if (!socket_card_outputs(identity,work,result)) return {};
    return result.front();
}

bool MapMachine::socket_card_active(std::string_view identity) const {
    const auto found=socketed_boards.find(identity);
    return found!=socketed_boards.end() && found->second.active_chip.has_value();
}

bool MapMachine::socket_card_outputs(std::string_view identity,std::span<const double> work,
                                     std::span<double> outputs) {
    const auto found=socketed_boards.find(identity);
    if (found==socketed_boards.end() || !found->second.active_chip) return false;
    auto& board=found->second;
    if (!self_powered_socket(board.design.machine) || board.design.inputs.size()!=work.size() ||
        board.design.outputs.size()!=outputs.size()) return false;
    if (board.report.empty()) return false;
    // The inputs go to the card's controls on the desk's wire when they change, and a work request on its own;
    // the outputs are what its report wire last carried.
    for (std::size_t i=0;i<work.size();++i) {
        const auto& name=board.design.inputs[i].second;
        const auto sent=board.inputs_sent.find(name);
        if (sent!=board.inputs_sent.end() && sent->second==work[i]) continue;
        if (!send_board_control(board,name.c_str(),0,studio::machines::BoardControl::set,work[i])) return false;
        board.inputs_sent[name]=work[i];
    }
    if (!board.work_gate.empty()) {
        const int32_t ask=1;
        nodus_headless_canvas_port_publish(board.graph,("work:"+std::string(identity)).c_str(),&ask,sizeof(ask));
    }
    receive_board_reports();
    if (!board.work_gate.empty() && !board.evaluations) return false;
    for (std::size_t i=0;i<outputs.size();++i) {
        const auto value=board.outputs.find(board.design.outputs[i].second);
        if (value==board.outputs.end() || !std::isfinite(value->second)) return false;
        outputs[i]=value->second;
    }
    return true;
}

void MapMachine::receive_board_reports() {
    for (auto& [identity,board]:socketed_boards) {
        if (board.report.empty() || !board.graph) continue;
        studio::machines::FieldMail mail{};
        size_t bytes{};
        const auto report="report:"+identity;
        while (nodus_headless_canvas_port_consume(board.graph,report.c_str(),&mail,sizeof(mail),&bytes))
            if (bytes==sizeof(mail)) {
                mail.field.back()=0;
                board.outputs[mail.field.data()]=mail.d;
            }
        if (board.work_gate.empty()) continue;
        const auto worked="worked:"+identity;
        for (uint64_t count{}; nodus_headless_canvas_port_consume(board.graph,worked.c_str(),&count,sizeof(count),&bytes);)
            if (bytes==sizeof(count)) board.evaluations=count;
    }
}

std::string MapMachine::next_pond_clock_source(const std::string& current) const {
    const auto next=current.empty() || !tones.contains(current)?tones.begin():tones.upper_bound(current);
    return next==tones.end()?std::string{}:next->first;
}

void MapMachine::unplug_pond_clock() {
    // The wires stay nested in the house; unplugging only stops listening to one.
    pond_clock_wire = nullptr;
    pond_clock_source.clear();
    pond_clock_delivered.reset();
}

std::optional<double> MapMachine::pond_clock_hz(const std::string& source) {
    if (pond_clock_source!=source) unplug_pond_clock();
    if (!tones.contains(source) || !tone_powered(source) || !tone_panel_connected(source)) return {};
    const auto frequency=tone_frequency(source);
    if (!frequency || !std::isfinite(*frequency) || *frequency<=0.) return {};
    // DEFECT: the tone generators do not send their clock on a contact yet; the shell reads the patched tone's
    // frequency here and the pond fountain takes it as an order.
    return *frequency;
}

bool MapMachine::dimmer_control(std::string_view owner,std::string_view pin,int steps) {
    const auto entry = socketed_boards.find(std::string(owner)+"/dimmer-pack.board");
    if (entry == socketed_boards.end() || !entry->second.active_chip || !pin.starts_with("ch_")) return false;
    auto& board = entry->second;
    const auto split = pin.find('_',3);
    if (split == std::string_view::npos) return false;
    std::size_t channel{};
    const auto end = pin.data()+split;
    const auto parsed = std::from_chars(pin.data()+3,end,channel);
    if (parsed.ec != std::errc{} || parsed.ptr != end || !channel || channel > board.design.frame) return false;
    const auto control = pin.substr(split+1);
    using Control=studio::machines::BoardControl;
    const int i=int(channel-1);
    if (control == "level" && steps) return send_board_control(board,"level",i,Control::add,.05*steps,0.,1.);
    if (control == "mode")
        return steps ? send_board_control(board,"mode",i,Control::add,steps,0.,2.)
                     : send_board_control(board,"mode",i,Control::cycle,1.,0.,3.);
    // A pulse: the pack reads it on its next turn, then its controls clear it.
    if (control == "breaker_reset" && !steps) return send_board_control(board,"reset",i,Control::pulse,1.);
    return false;
}

std::optional<double> MapMachine::dimmer_voltage(std::string_view identity,std::size_t channel) const {
    const auto board = socketed_boards.find(identity);
    if (board == socketed_boards.end() || !board->second.active_chip) return {};
    const auto volts = board->second.field("output_v");
    return channel < volts.size() ? std::optional(volts[channel]) : std::nullopt;
}

bool MapMachine::tone_control(const std::string& owner, const std::string& pin, int steps) {
    const auto tone = tones.find(owner);
    if (tone == tones.end() || !tone_powered(owner) || !tone_panel_connected(owner)) return false;
    const auto target = tone->second.controls.find(pin);
    if (target == tone->second.controls.end()) return false;
    const auto& control = target->second;
    if (!steps && !control.positions) return false;
    // The control writes its own column; the generator's table reads it on its
    // own ticks, Free-running or not. Nothing is stepped to make it take effect.
    // The knob is a control on the generator's own wire; its controls row turns it on the generator's turn.
    using Control=studio::machines::BoardControl;
    if (!tone->second.scalar(control.field)) return false;
    if (!steps) return send_control(tone->second.control_target,control.field.c_str(),0,Control::cycle,1.,0.,
                                    double(control.positions));
    const double maximum = control.positions ? control.positions - 1. :
        control.field == "frequency" ? tone->second.rate * .5 : std::numeric_limits<double>::max();
    return send_control(tone->second.control_target,control.field.c_str(),0,Control::add,control.increment*steps,0.,maximum);
}

bool MapMachine::tone_powered(const std::string& owner) const {
    const auto cord = tone_power_cords.find(owner);
    if (cord!=tone_power_cords.end() && inventory_owners()[cord->second]) return false;
    if (!house_power_) return true;
    const auto rack_room=house_power_->rack_room(owner);
    const auto room=rack_room.empty()?power_room(owner):rack_room;
    const auto* supply=house_power_->transformer_for(room);
    const auto rack_volts=house_power_->rack_volts(owner);
    return (rack_volts?*rack_volts>=85.:house_power_->supplies(room)) &&
           (!supply || supply->branch=="studio-lighting" || supply->secondary_v>=8.);
}

void MapMachine::observe_office_timing(NodusHeadlessGraph* graph) {
    if (graph==office_timing_graph_) return;
    if (office_timing_graph_) {
        const auto power=power_timing_.find(office_timing_graph_);
        nodus_headless_set_module_timing_enabled(office_timing_graph_,power!=power_timing_.end() && power->second);
    }
    office_timing_graph_=graph;
    if (graph) nodus_headless_set_module_timing_enabled(graph,1);
}

std::optional<std::size_t> MapMachine::table_field_bytes(NodusHeadlessGraph* graph, int module) const {
    int32_t size{};
    nodus_headless_get_module_class(graph,module,nullptr,0,&size);
    if (size<=1) return std::nullopt;
    std::string schema(static_cast<std::size_t>(size),'\0');
    if (!nodus_headless_get_module_class(graph,module,schema.data(),size,&size)) return std::nullopt;
    schema.pop_back();
    return power_field_bytes(graph,module,schema);
}

void MapMachine::sample_house_power() {
    if (!house_power_ || !house_power_->booted()) return;
    const auto owners=inventory_owners();
    house_power_->sample_rack_connections([&](std::string_view owner) {
        const auto cord=tone_power_cords.find(std::string(owner));
        return cord==tone_power_cords.end() || !owners[cord->second];
    });
    const double now=double(SDL_GetTicksNS())*1e-9;
    const double elapsed=now-power_sample_time_;
    if (elapsed<.25) return;
    power_sample_time_=now;
    std::map<NodusHeadlessGraph*,bool> samples;
    std::map<std::string,std::array<double,2>> readings;
    auto add=[&](auto& board,std::string_view room,bool present) {
        const auto* unit=house_power_->transformer_for(room);
        if (!unit || !board.graph) return;
        samples[board.graph] |= unit->timing;
        auto& metrics=readings[std::string(room)];
        if (present) metrics[1]+=double(board.power.field_bytes);
        uint64_t count{};
        double total{};
        const bool measured=unit->timing &&
            nodus_headless_get_module_timing(board.graph,board.table,&count,&total);
        if (measured && board.power.timing_sampled && present && elapsed>0.)
            metrics[0]+=std::max(0.,total-board.power.timed_seconds)/elapsed;
        board.power.timed_seconds=total;
        board.power.timing_sampled=measured;
    };
    for (auto& [owner,tone]:tones) {
        const auto rack_room=house_power_->rack_room(owner);
        const auto room=rack_room.empty()?power_room(owner):rack_room;
        const auto* unit=house_power_->transformer_for(room);
        if (unit && unit->branch!="studio-lighting") add(tone,room,tone_powered(owner));
    }
    for (auto& [owner,board]:socketed_boards) {
        const auto chassis=std::string_view(owner).substr(0,owner.rfind('/'));
        const auto rack_room=house_power_->rack_room(chassis);
        const auto room=rack_room.empty()?power_room(owner):rack_room;
        add(board,room=="dark_studio"?"photo_studio":room,board.active_chip.has_value());
    }
    const auto sample_fabricator=[&](auto& card,std::string_view part) {
        const auto owner=part.substr(0,part.rfind('/'));
        const auto rack_room=house_power_->rack_room(owner);
        const auto room=rack_room.empty()?power_room(owner):rack_room;
        const auto mains=house_power_->rack_volts(owner).value_or(house_power_->volts_in(room));
        add(card,room,mains>=85.);
    };
    for (auto& [part,card]:sheet_motion) sample_fabricator(card,part);
    if (panel_order.graph) sample_fabricator(panel_order,panel_order.board);
    for (const auto& [room,metrics]:readings) house_power_->sample_transformer(room,metrics[0],metrics[1]);
    for (const auto& [graph,enabled]:samples) {
        bool& timing=power_timing_[graph];
        if (timing!=enabled && nodus_headless_set_module_timing_enabled(graph,enabled || graph==office_timing_graph_))
            timing=enabled;
    }
}

bool MapMachine::tone_panel_connected(const std::string& owner) const {
    const auto seats = panel_boards.find(owner);
    if (seats == panel_boards.end()) return true;
    const auto installed = installed_panel_boards();
    return std::all_of(seats->second.begin(),seats->second.end(),
                       [&](std::size_t i) { return installed[i] != 0; });
}

std::optional<double> MapMachine::tone_frequency(const std::string& owner) const {
    const auto tone = tones.find(owner);
    if (tone == tones.end()) return std::nullopt;
    if (auto* value = tone->second.scalar("frequency")) return *value;
    return std::nullopt;
}

std::vector<std::pair<std::string, int>> MapMachine::rack_table_modes(const std::string& rack) const {
    std::vector<std::pair<std::string, int>> result;
    visit_execution_tables(root.get(),[&](auto*,int,std::string_view path,std::string_view label,int mode) {
        auto name = rack_table_name(rack,path,label,machine,placement);
        if (!name.empty()) result.emplace_back(std::move(name),mode);
    });
    std::sort(result.begin(),result.end());
    return result;
}

bool MapMachine::set_rack_table_mode(const std::string& rack, const std::string& table, int mode) {
    if (table.empty()) return false;
    NodusHeadlessGraph* owner{};
    int module{-1};
    bool duplicate{};
    visit_execution_tables(root.get(),[&](auto* graph,int candidate,std::string_view path,std::string_view label,int) {
        if (rack_table_name(rack,path,label,machine,placement) != table) return;
        if (owner) duplicate = true;
        owner = graph;
        module = candidate;
    });
    // The mode change is a canvas action nodus applies at its own next step boundary.
    return owner && !duplicate && request_execution_mode(owner,module,mode);
}

bool MapMachine::set_rack_policy(const std::string& rack, int mode) {
    struct Table { NodusHeadlessGraph* graph; int index, previous; };
    std::vector<Table> tables;
    if (rack.empty() || mode < -1 || mode > 3) return false;
    visit_execution_tables(root.get(),[&](auto* graph,int index,std::string_view path,std::string_view label,int previous) {
        if (!rack_table_name(rack,path,label,machine,placement).empty())
            tables.push_back({graph,index,previous});
    });
    if (tables.empty()) return false;
    std::size_t applied = 0;
    for (; applied < tables.size(); ++applied) {
        const auto& row = tables[applied];
        if (!request_execution_mode(row.graph,row.index,mode)) break;
    }
    if (applied == tables.size()) return true;
    while (applied) {
        const auto& row = tables[--applied];
        request_execution_mode(row.graph,row.index,row.previous);
    }
    return false;
}

namespace {
std::string machine_table_name(std::string_view owner, std::string_view path, std::string_view label,
                               std::string_view map_canvas, std::string_view map_board) {
    if (label == owner) return "Canvas";
    const std::string board_prefix = std::string(owner)+"/";
    if (label.starts_with(board_prefix)) return std::string(label.substr(board_prefix.size()));
    const auto qualified = path.find(board_prefix);
    if (qualified != path.npos && (qualified == 0 || path.substr(0,qualified).ends_with(" > ")))
        return std::string(path.substr(qualified+board_prefix.size()));
    const auto separator = owner.rfind('/');
    if (separator == owner.npos) return {};
    const auto name = owner.substr(separator+1);
    auto table = rack_table_name(owner.substr(0,separator),path,label,map_canvas,map_board);
    if (table == name) return "Canvas";
    if (table.starts_with(std::string(name)+"/")) return table.substr(name.size()+1);
    if (table.starts_with(std::string(name)+" > ")) return table.substr(name.size()+3);
    return {};
}
}

std::vector<std::pair<std::string,int>> MapMachine::machine_table_modes(std::string_view owner) const {
    std::vector<std::pair<std::string,int>> result;
    visit_execution_tables(root.get(),[&](auto*,int,std::string_view path,std::string_view label,int mode) {
        auto name = machine_table_name(owner,path,label,machine,placement);
        if (!name.empty()) result.emplace_back(std::move(name),mode);
    });
    std::sort(result.begin(),result.end());
    return result;
}

std::filesystem::path MapMachine::clock_table_product(const NodusHeadlessGraph* graph, int module,
                                                     const std::filesystem::path& folder) const {
    if (graph == canvas && module == table) return packaged_file(folder,receipt);
    return view_rack ? view_rack->table_product(graph,module) : std::filesystem::path{};
}

bool MapMachine::set_machine_table_mode(std::string_view owner, std::string_view table, int mode) {
    if (table.empty()) return false;
    NodusHeadlessGraph* graph{};
    int module{-1};
    bool ambiguous{};
    visit_execution_tables(root.get(),[&](auto* candidate,int index,std::string_view path,std::string_view label,int) {
        if (machine_table_name(owner,path,label,machine,placement) != table) return;
        if (graph) ambiguous = true;
        graph = candidate;
        module = index;
    });
    return graph && !ambiguous && request_execution_mode(graph,module,mode);
}

void MapMachine::apply_initial_table_modes() {
    constexpr int free_mode = 3;
    for (auto& setting : initial_table_modes) {
        visit_execution_tables(root.get(),[&](auto* graph,int module,std::string_view path,std::string_view label,int) {
            const bool matches = setting.table.empty()
                ? label == setting.owner || label.starts_with(setting.owner + " > ")
                : label == setting.table &&
                  (path.starts_with(setting.owner + " > ") ||
                   path.find(" > " + setting.owner + " > ") != path.npos);
            if (!matches) return;
            if (!nodus_headless_set_module_exec_mode(graph,module,free_mode))
                throw std::runtime_error("Cannot apply saved Free mode to " + std::string(path));
            setting.matches.emplace_back(path,free_mode);
        });
        if (setting.matches.empty())
            throw std::runtime_error("Saved Free table not found for " + setting.owner);
    }
}

void MapMachine::verify_initial_table_modes(std::ostream& receipt) const {
    for (const auto& setting : initial_table_modes) {
        for (const auto& [name,expected] : setting.matches) {
            bool matched = false;
            visit_execution_tables(root.get(),[&](auto*,int,std::string_view path,std::string_view,int mode) {
                if (path == name) matched = mode == expected;
            });
            if (!matched) throw std::runtime_error("Saved Free mode was not applied to " + name);
            receipt << "Free " << name << '\n';
        }
    }
}

template<class T>
std::span<T> MapMachine::SheetMotion::field(const char* name, std::string_view type) const {
    uint64_t count{};
    const char* storage{};
    auto* data = nodus_headless_module_object_field(graph,table,name,&count,&storage);
    if (!data || !storage || type != storage || !count)
        throw std::runtime_error(std::string("Invalid sheet motion field ") + name);
    return {static_cast<T*>(data),static_cast<std::size_t>(count)};
}

std::size_t MapMachine::SheetMotion::selected() const {
    if (jobs.size() == 1) return 0;
    const auto recipe = field<int32_t>("recipe","int32")[0];
    if (recipe < 0 || static_cast<std::size_t>(recipe) >= jobs.size())
        throw std::runtime_error("The cutter selected an empty job slot");
    return static_cast<std::size_t>(recipe);
}

std::size_t MapMachine::SheetMotion::slot(std::string_view name) const {
    if (name.empty()) return 0;
    const auto it = std::find_if(jobs.begin(),jobs.end(),[&](const auto& job) { return job.name == name; });
    if (it == jobs.end()) throw std::runtime_error("Unknown sheet job " + std::string(name));
    return static_cast<std::size_t>(it-jobs.begin());
}

double MapMachine::SheetMotion::count(const char* name, std::size_t job) const {
    if (jobs.size() == 1) return field<double>(name,"float64")[0];
    const auto bytes = field<uint8_t>(name,"uint8");
    if (bytes.size() != jobs.size()*sizeof(double) || job >= jobs.size())
        throw std::runtime_error("Invalid sheet cutter job counters");
    double value{};
    std::memcpy(&value,bytes.data()+job*sizeof(double),sizeof(value));
    return value;
}

void MapMachine::SheetMotion::load_job(std::size_t index) const {
    const auto& job = jobs.at(index);
    auto tape = field<uint8_t>("tape","uint8");
    auto next = field<uint8_t>("next_tape","uint8");
    std::fill(tape.begin(),tape.end(),0);
    std::fill(next.begin(),next.end(),0);
    for (std::size_t i = 0; i < job.phases.size(); ++i) {
        const auto& program = job.phases[i].program;
        std::memcpy((i ? next : tape).data(),program.data(),program.size());
    }
    const auto origin = std::as_bytes(std::span(job.phases.front().origin));
    std::memcpy(field<uint8_t>("base","uint8").data(),origin.data(),origin.size());
    std::memcpy(field<uint8_t>("pos","uint8").data(),origin.data(),origin.size());
}

static std::string load_board_row(const std::filesystem::path& abi_path, const std::string& board,
                                  bool isolate_build=false) {
    auto library=abi_path.parent_path()/"module_library";
    if (isolate_build) library/=abi_path.filename();
    nodus::python_row::Descriptor abi;
    std::string error;
    if (!nodus::python_row::read_descriptor(abi_path.string(),&abi,&error))
        throw std::runtime_error(board + ": " + error);
    const auto sources = library / "source/tools";
    const auto retained = sources / (abi.module_name + ".py");
    nodus::python_row::Descriptor deployed;
    std::error_code path_error;
    const bool installed_source = nodus::python_row::read_descriptor(
        (sources / (abi.module_name + ".pyabi")).string(),&deployed,nullptr) &&
        std::filesystem::equivalent(std::filesystem::u8path(deployed.source_path),retained,path_error);
    char tool[1024]{};
    if (!(installed_source && load_packaged_tool(library,abi.module_name + "_cpython",tool,sizeof(tool)))) {
        GP_PythonRowDeploymentReport report{};
        if (!nodus_headless_deploy_python_row(abi_path.string().c_str(),"cpython",nullptr,nullptr,nullptr,nullptr,
                NODUS_REPO_ROOT,library.string().c_str(),&report,tool,sizeof(tool),nullptr,0,nullptr,0))
            throw std::runtime_error("Cannot deploy the Python chip on " + board);
    }
    return tool;
}

template <class T>
T* MapMachine::GeneratorCard::field(const char* name, std::string_view storage) const {
    uint64_t count{};
    const char* kind{};
    auto* data = nodus_headless_module_object_field(graph,table,name,&count,&kind);
    if (!data || count != 1 || !kind || std::string_view(kind) != storage)
        throw std::runtime_error(std::string("Invalid generator card port ")+name);
    return static_cast<T*>(data);
}

void MapMachine::boot_generator_card(NodusHeadlessGraph* house, const std::filesystem::path& folder) {
    if (generator_card.board.empty()) return;
    const auto tool = load_board_row(packaged_file(folder,generator_card.descriptor),generator_card.board);
    const auto schema = read_file(packaged_file(folder,generator_card.schema));
    generator_card.graph = add_canvas(house,generator_card.board.substr(0,generator_card.board.rfind('/')),empty_canvas);
    generator_card.table = add_table(generator_card.graph,generator_card.board);
    if (generator_card.table < 0 ||
        !nodus_headless_set_module_class(generator_card.graph,generator_card.table,schema.c_str()) ||
        nodus_headless_bind_plugin_tool(generator_card.graph,generator_card.table,tool.c_str()) < 0)
        throw std::runtime_error("Cannot boot the generator panel card");
    card_ahead_of_chip(generator_card.board,generator_card.graph,generator_card.table,tool,folder,"period_s");
    // Its link, after the chip: the house power machine's run and demand in, the card's reading out. The house
    // power machine boots later and wires itself to it.
    const auto id="nodus.studio.generator_link";
    auto& registry=tool_registry_global();
    registry.unregister_tool(id);
    if (!registry.register_tool({id,id,ToolCaps::None,{},[id] {
            return ToolRegistry::Factory::result_type(studio::machines::make_generator_link(id),
                                                      [](ITool* tool){delete tool;});
        }}) ||
        (generator_card.link_row=nodus_headless_bind_plugin_tool(generator_card.graph,generator_card.table,id))<0)
        throw std::runtime_error("Cannot link the generator panel card");
}

MapMachine::GeneratorCardReading MapMachine::generator_reading() const {
    if (!has_generator_card()) return {};
    const auto value = [&](const char* name) { return *generator_card.field<const double>(name,"float64"); };
    return {value("rpm"),value("crank_angle_deg"),value("phase_v"),value("line_v"),value("frequency_hz"),
            value("output_w"),value("fuel_frac"),*generator_card.field<const uint8_t>("running","uint8") != 0};
}

void MapMachine::boot_plant(NodusHeadlessGraph* house, const std::filesystem::path& folder) {
    if (plant_.board.empty()) return;
    if (mv_backbone_table_<0) throw std::runtime_error("The estate plant needs the estate backbone");
    const auto found=std::ranges::find(mv_boundaries_,plant_.transformer);
    if (found==mv_boundaries_.end()) throw std::runtime_error("The estate backbone has no "+plant_.transformer);
    const auto chip=load_board_row(packaged_file(folder,plant_.descriptor),plant_.board);
    const auto schema=read_file(packaged_file(folder,plant_.schema));
    plant_.table=add_table(house,plant_.board);
    if (plant_.table<0 || !nodus_headless_set_module_class(house,plant_.table,schema.c_str()) ||
        nodus_headless_bind_plugin_tool(house,plant_.table,chip.c_str())<0)
        throw std::runtime_error("Cannot seat the estate plant's card");
    // Its board: the timing card on the plant room's clock, then the coupling, then the engine chip. The card writes the
    // chip's period; the coupling puts what crosses the pad-mount into the chip's demand, ahead of its step.
    const auto clock=plant_.room+"/"+plant_.board.substr(plant_.board.rfind('/')+1);
    const auto card=fit_timing_card(clock,house,plant_.table,folder,"period_s");
    const auto coupling="nodus.studio.plant_coupling";
    auto& registry=tool_registry_global();
    registry.unregister_tool(coupling);
    if (!registry.register_tool({coupling,coupling,ToolCaps::None,{},
            [id=std::string(coupling),rating=studio::machines::PlantRating{plant_.rated_w,plant_.rated_hz,plant_.rated_phase_v}] {
        return ToolRegistry::Factory::result_type(studio::machines::make_plant_coupling(id,rating),[](ITool* tool){delete tool;});
    }})) throw std::runtime_error("Cannot register the estate plant's coupling");
    const GP_CanvasModuleRowDesc rows[]{{1,0,0,1,card.c_str()},{1,0,0,1,coupling},{1,0,0,1,chip.c_str()}};
    if (!nodus_headless_set_module_rows(house,plant_.table,rows,3))
        throw std::runtime_error("Cannot fit the estate plant's card, coupling and chip");
    const auto wire=[&](const GP_CanvasEdgeDesc& ends,std::size_t bytes,int slots,bool latest,const char* what) {
        const auto edge=nodus_headless_add_edge(house,&ends,0);
        const NodusHeadlessFifoConfig fifo{int32_t(bytes),slots,latest?slots:0,-1,2,0,0};
        if (edge<0 || !nodus_headless_configure_edge_fifo(house,edge,&fifo))
            throw std::runtime_error(std::string("Cannot wire the estate plant's ")+what);
    };
    // The backbone's pins: a Norton input per boundary but the recloser (second in its order), the recloser's command,
    // then a volts output per boundary.
    const auto at=int(found-mv_boundaries_.begin());
    wire({mv_backbone_table_,board_port(0,int(mv_boundaries_.size())-1+1+at),plant_.table,board_port(1,0)},
         sizeof(studio::machines::BoundaryVolts),2,true,"pad-mount volts");
    wire({plant_.table,board_port(1,2),mv_backbone_table_,board_port(0,at-1)},
         sizeof(studio::machines::BoundaryNorton),2,true,"Norton");
}

// The heavens' ephemeris board on the house canvas: game time on a wire from the house clock, the vane's settings and
// the real moment game time began on the canvas's ports, the sky out on a port and the sun to the house's solar array.
void MapMachine::boot_heavens(NodusHeadlessGraph* house, const std::filesystem::path& folder) {
    auto& h=heavens_;
    if (h.table_file.empty()) return;
    std::string error;
    nodus::machine::MachineTable design;
    if (!nodus::machine::read_machine_table(packaged_file(folder,h.table_file).string(),design,&error) ||
        design.stages.size()!=1)
        throw std::runtime_error("Cannot read the heavens' ephemeris law: "+error);
    const auto& stage=design.stages.front();
    h.library.reset(SDL_LoadObject(stage.dll.c_str()));
    studio::machines::EphemerisLayout layout;
    if (h.library)
        layout.law=reinterpret_cast<studio::machines::EphemerisLayout::Law>(SDL_LoadFunction(h.library.get(),
                                                                                             stage.entry.c_str()));
    if (!layout.law || stage.batch!=1) throw std::runtime_error("Cannot load the heavens' ephemeris law");
    std::vector<std::string> names;
    layout.buffer_slot.assign(stage.inputs.size()+stage.outputs.size(),-1);
    for (const auto* columns:{&stage.inputs,&stage.outputs})
        for (const auto& item:*columns) {
            layout.buffer_slot.at(item.buffer)=int(names.size());
            names.push_back(item.name);
        }
    if (std::ranges::find(layout.buffer_slot,-1)!=layout.buffer_slot.end())
        throw std::runtime_error("The heavens' ephemeris law has an unbound column");
    layout.slots=int(names.size());
    const auto slot=[&](const char* name) {
        const auto at=std::ranges::find(names,name);
        if (at==names.end()) throw std::runtime_error(std::string("The heavens' ephemeris law has no column ")+name);
        return int(at-names.begin());
    };
    layout.latitude=slot("latitude_deg"); layout.longitude=slot("longitude_deg");
    layout.heading=slot("heading_deg"); layout.days=slot("days");
    layout.sun_x=slot("sun_x"); layout.sun_y=slot("sun_y"); layout.sun_z=slot("sun_z");
    layout.sun_elevation=slot("sun_elevation_deg"); layout.sun_azimuth=slot("sun_azimuth_deg");
    layout.sun_declination=slot("sun_declination_deg");
    layout.moon_x=slot("moon_x"); layout.moon_y=slot("moon_y"); layout.moon_z=slot("moon_z");
    layout.moon_elevation=slot("moon_elevation_deg"); layout.moon_azimuth=slot("moon_azimuth_deg");
    layout.moon_illuminated=slot("moon_illuminated"); layout.sidereal=slot("local_sidereal_deg");
    const auto id="nodus.studio.heavens.ephemeris";
    auto& registry=tool_registry_global();
    registry.unregister_tool(id);
    studio::machines::EphemerisSetup setup{h.vane,0.,.25,h.rated_sun_sine};
    if (!registry.register_tool({id,id,ToolCaps::None,{},[id=std::string(id),layout,setup] {
        return ToolRegistry::Factory::result_type(studio::machines::make_heavens_ephemeris(id,layout,setup),
                                                  [](ITool* tool){delete tool;});
    }})) throw std::runtime_error("Cannot register the heavens' ephemeris board");
    h.table=add_table(house,"Heavens");
    if (h.table<0 || nodus_headless_bind_plugin_tool(house,h.table,id)<0)
        throw std::runtime_error("Cannot seat the heavens' ephemeris board");
    // Game time, not a room's: the sky is the same over the whole map.
    if (room_timing_) {
        subscribe_room_clock("heavens/ephemeris",house,h.table,0,0);
        room_timing_->board_clocks["heavens/ephemeris"].room=-1;
    }
    const auto wire=[&](const GP_CanvasEdgeDesc& ends,std::size_t bytes,int slots,bool latest,const char* what) {
        const auto edge=nodus_headless_add_edge(house,&ends,0);
        const NodusHeadlessFifoConfig fifo{int32_t(bytes),slots,latest?slots:0,-1,2,0,0};
        if (edge<0 || !nodus_headless_configure_edge_fifo(house,edge,&fifo))
            throw std::runtime_error(std::string("Cannot wire the heavens' ")+what);
    };
    const auto boundary=nodus_headless_canvas_root_module(house);
    const auto vane=nodus_headless_declare_canvas_port(house,"weather_vane",1,1);
    const auto epoch=nodus_headless_declare_canvas_port(house,"heavens_epoch",1,1);
    const auto sky=nodus_headless_declare_canvas_port(house,"heavens_state",0,1);
    if (boundary<0 || vane<0 || epoch<0 || sky<0) throw std::runtime_error("Cannot expose the heavens' ports");
    wire({boundary,vane,h.table,board_port(0,1)},sizeof(studio::machines::VaneSettings),2,true,"vane");
    wire({boundary,epoch,h.table,board_port(0,2)},sizeof(double),2,true,"epoch");
    if (h.sky_file.empty()) wire({h.table,board_port(0,3),boundary,sky},sizeof(studio::machines::SkyState),2,true,"sky");
    else {
        // The atmosphere board sits between the ephemeris and the sky port: it gives the light its colour after
        // the air and fills the sky texture.
        studio::machines::AtmosphereLayout atmosphere;
        const auto load=[&](const std::string& file,auto& library,const char* what,std::vector<int>& buffer_slot,
                            int& slots) {
            nodus::machine::MachineTable table;
            if (!nodus::machine::read_machine_table(packaged_file(folder,file).string(),table,&error) ||
                table.stages.size()!=1)
                throw std::runtime_error(std::string("Cannot read the heavens' ")+what+" law: "+error);
            const auto& law=table.stages.front();
            library.reset(SDL_LoadObject(law.dll.c_str()));
            const auto entry=library ? reinterpret_cast<studio::machines::AtmosphereLayout::Law>(
                SDL_LoadFunction(library.get(),law.entry.c_str())) : nullptr;
            if (!entry || law.batch!=1) throw std::runtime_error(std::string("Cannot load the heavens' ")+what+" law");
            std::vector<std::string> columns;
            buffer_slot.assign(law.inputs.size()+law.outputs.size(),-1);
            for (const auto* items:{&law.inputs,&law.outputs})
                for (const auto& item:*items) {
                    buffer_slot.at(item.buffer)=int(columns.size());
                    columns.push_back(item.name);
                }
            if (std::ranges::find(buffer_slot,-1)!=buffer_slot.end())
                throw std::runtime_error(std::string("The heavens' ")+what+" law has an unbound column");
            slots=int(columns.size());
            return std::pair{entry,columns};
        };
        const auto column=[](const std::vector<std::string>& columns,const char* name) {
            const auto at=std::ranges::find(columns,name);
            if (at==columns.end()) throw std::runtime_error(std::string("The heavens' atmosphere has no column ")+name);
            return int(at-columns.begin());
        };
        const auto [sky_law,sky_columns]=load(h.sky_file,h.sky_library,"sky",atmosphere.sky_buffer_slot,
                                              atmosphere.sky_slots);
        const auto [sun_law,sun_columns]=load(h.sunlight_file,h.sunlight_library,"sunlight",
                                              atmosphere.sun_buffer_slot,atmosphere.sun_slots);
        atmosphere.sky=sky_law;
        atmosphere.sun=sun_law;
        atmosphere.mu=column(sky_columns,"mu"); atmosphere.mu_s=column(sky_columns,"mu_s");
        atmosphere.nu=column(sky_columns,"nu"); atmosphere.aerosol=column(sky_columns,"aerosol");
        atmosphere.fraction=column(sky_columns,"s"); atmosphere.ray=column(sky_columns,"ray_m");
        for (int c=0; c<3; ++c) {
            const std::string channel(1,"rgb"[c]);
            atmosphere.scatter[c]=column(sky_columns,("scatter_"+channel).c_str());
            atmosphere.extinction[c]=column(sky_columns,("extinction_"+channel).c_str());
            atmosphere.ground[c]=column(sky_columns,("ground_"+channel).c_str());
        }
        atmosphere.sun_mu_s=column(sun_columns,"mu_s"); atmosphere.sun_aerosol=column(sun_columns,"aerosol");
        atmosphere.sun_r=column(sun_columns,"sun_r"); atmosphere.sun_g=column(sun_columns,"sun_g");
        atmosphere.sun_b=column(sun_columns,"sun_b");
        const auto atmosphere_id="nodus.studio.heavens.atmosphere";
        registry.unregister_tool(atmosphere_id);
        studio::machines::AtmosphereSetup setup;
        setup.view_steps=h.view_steps;
        if (!registry.register_tool({atmosphere_id,atmosphere_id,ToolCaps::None,{},
                                     [id=std::string(atmosphere_id),atmosphere,setup] {
            return ToolRegistry::Factory::result_type(
                studio::machines::make_heavens_atmosphere(id,atmosphere,setup),
                [](ITool* tool){delete tool;});
        }})) throw std::runtime_error("Cannot register the heavens' atmosphere board");
        h.atmosphere_table=add_table(house,"Heavens atmosphere");
        if (h.atmosphere_table<0 || nodus_headless_bind_plugin_tool(house,h.atmosphere_table,atmosphere_id)<0)
            throw std::runtime_error("Cannot seat the heavens' atmosphere board");
        const auto texture=nodus_headless_declare_canvas_port(house,"heavens_sky",0,1);
        if (texture<0) throw std::runtime_error("Cannot expose the heavens' sky texture");
        wire({h.table,board_port(0,3),h.atmosphere_table,board_port(0,0)},sizeof(studio::machines::SkyState),2,true,
             "sky to the atmosphere");
        wire({h.atmosphere_table,board_port(0,2),boundary,texture},sizeof(studio::machines::SkyTexture),2,true,
             "sky texture");
        if (h.clouds_file.empty())
            wire({h.atmosphere_table,board_port(0,1),boundary,sky},sizeof(studio::machines::SkyState),2,true,"sky");
        else {
            // The cloud board sits between the atmosphere and the sky port, takes game time from the house clock,
            // asks the roof station's cloud card and tells the ephemeris how much of the sun's beam gets through.
            studio::machines::CloudLayout clouds;
            const auto [cloud_law,cloud_columns]=load(h.clouds_file,h.clouds_library,"cloud",clouds.buffer_slot,
                                                      clouds.slots);
            clouds.law=cloud_law;
            clouds.noise=column(cloud_columns,"noise"); clouds.cover=column(cloud_columns,"cover");
            clouds.rain=column(cloud_columns,"rain"); clouds.mu=column(cloud_columns,"mu");
            clouds.mu_s=column(cloud_columns,"mu_s"); clouds.nu=column(cloud_columns,"nu");
            clouds.transmittance=column(cloud_columns,"transmittance");
            clouds.sun_transmittance=column(cloud_columns,"sun_transmittance");
            clouds.lit=column(cloud_columns,"lit"); clouds.ambient=column(cloud_columns,"ambient");
            const auto clouds_id="nodus.studio.heavens.clouds";
            registry.unregister_tool(clouds_id);
            studio::machines::CloudSetup cloud_setup;
            cloud_setup.base_m=h.cloud_base_m;
            if (!registry.register_tool({clouds_id,clouds_id,ToolCaps::None,{},
                                         [id=std::string(clouds_id),clouds,cloud_setup] {
                return ToolRegistry::Factory::result_type(studio::machines::make_heavens_clouds(id,clouds,cloud_setup),
                                                          [](ITool* tool){delete tool;});
            }})) throw std::runtime_error("Cannot register the heavens' cloud board");
            h.clouds_table=add_table(house,"Heavens clouds");
            if (h.clouds_table<0 || nodus_headless_bind_plugin_tool(house,h.clouds_table,clouds_id)<0)
                throw std::runtime_error("Cannot seat the heavens' cloud board");
            const auto cloud_port=nodus_headless_declare_canvas_port(house,"heavens_clouds",0,1);
            if (cloud_port<0) throw std::runtime_error("Cannot expose the heavens' cloud texture");
            wire({h.atmosphere_table,board_port(0,1),h.clouds_table,board_port(0,0)},sizeof(studio::machines::SkyState),
                 2,true,"sky to the clouds");
            wire({h.clouds_table,board_port(0,4),boundary,sky},sizeof(studio::machines::SkyState),2,true,"sky");
            wire({h.clouds_table,board_port(0,6),h.table,board_port(0,5)},sizeof(studio::machines::SkyWeather),2,true,
                 "weather");
            wire({h.clouds_table,board_port(0,7),boundary,cloud_port},sizeof(studio::machines::CloudTexture),2,true,
                 "cloud texture");
            if (room_timing_) {
                subscribe_room_clock("heavens/clouds",house,h.clouds_table,0,3);
                room_timing_->board_clocks["heavens/clouds"].room=-1;
            }
            // The cloud card's cables: the board's question to its enable contact, its answer back on two cables.
            const auto card=socketed_boards.find(h.cloud_card);
            if (card==socketed_boards.end() || !card->second.cabled)
                throw std::runtime_error("The heavens' cloud card is not a cabled socket: "+h.cloud_card);
            const auto& board=card->second;
            const NodusHeadlessFifoConfig packets{8,4,0,nodus_headless_abstract_tensor_type_id(),2,16,0};
            const auto cable=[&](NodusHeadlessGraph* from,int from_module,int from_port,NodusHeadlessGraph* to,
                                 int to_module,int to_port,const char* name) {
                char message[256]{};
                if (from_port<0 || to_port<0 ||
                    nodus_headless_connect_across(from,from_module,from_port,to,to_module,to_port,name,&packets,
                                                  message,sizeof(message))<0)
                    throw std::runtime_error(std::string("Cannot cable the cloud card's ")+name+": "+message);
            };
            cable(house,h.clouds_table,board_port(0,5),board.graph,board.table,
                  nodus::machine::machine_contact(board.design,"enable"),"cloud_enable");
            cable(board.graph,board.table,nodus::machine::machine_contact(board.design,"light_loss"),house,
                  h.clouds_table,board_port(0,1),"cloud_cover");
            cable(board.graph,board.table,nodus::machine::machine_contact(board.design,"rain_mm_h"),house,
                  h.clouds_table,board_port(0,2),"cloud_rain");
        }
    }
    if (house_power_table_>=0)
        wire({h.table,board_port(0,4),house_power_table_,board_port(0,5)},sizeof(double),2,true,"sunlight");
    // Game second 0 is the real moment the house boots (a system call): days since J2000.0, 2000-01-01 12:00 UT.
    const double unix_seconds=std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
    const double days=(unix_seconds-946728000.)/86400.;
    nodus_headless_canvas_port_publish(house,"heavens_epoch",&days,sizeof(days));
}

void MapMachine::boot_irrigation(NodusHeadlessGraph* house) {
    if (!irrigation_seed_) return;
    const auto& seed=*irrigation_seed_;
    const std::string id="nodus.studio.garden.irrigation";
    auto& registry=tool_registry_global();
    registry.unregister_tool(id);
    if (!registry.register_tool({id,id,ToolCaps::None,{},[id,seed] {
            return ToolRegistry::Factory::result_type(studio::machines::make_garden_irrigation(id,seed),
                                                      [](ITool* tool){delete tool;});
        }}))
        throw std::runtime_error("Cannot register the garden irrigation machine");
    irrigation_table_=add_table(house,"Garden irrigation");
    if (irrigation_table_<0 || nodus_headless_bind_plugin_tool(house,irrigation_table_,id.c_str())<0)
        throw std::runtime_error("Cannot seat the garden irrigation machine");
    const auto wire=[&](const GP_CanvasEdgeDesc& ends,std::size_t bytes,int slots,bool latest,const std::string& what) {
        const auto edge=nodus_headless_add_edge(house,&ends,0);
        const NodusHeadlessFifoConfig fifo{int32_t(bytes),slots,latest?slots:0,-1,2,0,0};
        if (edge<0 || !nodus_headless_configure_edge_fifo(house,edge,&fifo))
            throw std::runtime_error("Cannot wire the garden irrigation's "+what);
    };
    const auto boundary=nodus_headless_canvas_root_module(house);
    const auto orders=nodus_headless_declare_canvas_port(house,"irrigation_order",1,1);
    const auto state=nodus_headless_declare_canvas_port(house,"irrigation_state",0,1);
    if (boundary<0 || orders<0 || state<0) throw std::runtime_error("Cannot expose the garden irrigation's ports");
    wire({boundary,orders,irrigation_table_,board_port(0,1)},sizeof(studio::machines::IrrigationOrder),128,false,"orders");
    wire({irrigation_table_,board_port(0,3),boundary,state},sizeof(studio::machines::IrrigationModel*),4,false,"state");
    // The rain: the clouds' weather, on its own pin of the cloud board.
    if (heavens_.clouds_table>=0)
        wire({heavens_.clouds_table,board_port(0,8),irrigation_table_,board_port(0,2)},
             sizeof(studio::machines::SkyWeather),2,true,"weather");
    // Its time: the wheelbarrow's room's clock (the garden's), on a wire from the house clock.
    std::string owner="garden";
    for (const auto& card:seed.soil_cards)
        if (!card.board.empty()) { owner=card.board.substr(0,card.board.rfind('/')); break; }
    if (room_timing_) subscribe_room_clock(owner+"/irrigation",house,irrigation_table_,0,0);
    // The soil cards' cables: the bed's soil selector to the card, the card's profile back on three cables.
    const NodusHeadlessFifoConfig packets{8,4,0,nodus_headless_abstract_tensor_type_id(),2,16,0};
    const auto cable=[&](NodusHeadlessGraph* from,int from_module,int from_port,NodusHeadlessGraph* to,
                         int to_module,int to_port,const std::string& name) {
        char message[256]{};
        if (from_port<0 || to_port<0 ||
            nodus_headless_connect_across(from,from_module,from_port,to,to_module,to_port,name.c_str(),&packets,
                                          message,sizeof(message))<0)
            throw std::runtime_error("Cannot cable the soil card's "+name+": "+message);
    };
    int pin=4;
    for (std::size_t i=0;i<seed.soil_cards.size();++i) {
        const auto& identity=seed.soil_cards[i].board;
        if (identity.empty()) continue;
        const auto card=socketed_boards.find(identity);
        if (card==socketed_boards.end() || !card->second.cabled)
            throw std::runtime_error("The soil card is not a cabled socket: "+identity);
        const auto& board=card->second;
        const auto slot="soil"+std::to_string(i+1)+"_";
        cable(house,irrigation_table_,board_port(0,pin),board.graph,board.table,
              nodus::machine::machine_contact(board.design,"soil_selector"),slot+"selector");
        constexpr std::array<const char*,3> outputs{"capacity","infiltration","drain"};
        for (int k=0;k<3;++k)
            cable(board.graph,board.table,nodus::machine::machine_contact(board.design,outputs[std::size_t(k)]),house,
                  irrigation_table_,board_port(0,pin+1+k),slot+outputs[std::size_t(k)]);
        pin+=4;
    }
}

void MapMachine::boot_pond(NodusHeadlessGraph* house,const std::filesystem::path& folder) {
    if (!pond_seed_) return;
    auto& seed=*pond_seed_;
    auto setup=seed.setup;
    for (std::size_t k=0;k<4;++k) {
        if (seed.library[k].empty()) continue;
        const auto file=(folder/seed.library[k]).u8string();
        pond_objects_[k].reset(SDL_LoadObject(reinterpret_cast<const char*>(file.c_str())));
        if (!pond_objects_[k]) throw std::runtime_error(SDL_GetError());
        setup.laws[k].call=reinterpret_cast<void(*)(const double*,double*)>(
            SDL_LoadFunction(pond_objects_[k].get(),seed.entry[k].c_str()));
        if (!setup.laws[k].call) throw std::runtime_error(SDL_GetError());
        setup.laws[k].carded=!seed.board[k].empty();
    }
    // Each stage's card slot is cabled: one cable per value the stage takes, and one back for the card's answer.
    std::array<const SocketedBoard*,4> cards{};
    for (std::size_t k=0;k<4;++k) {
        if (!setup.laws[k].carded) continue;
        const auto card=socketed_boards.find(seed.board[k]);
        if (card==socketed_boards.end() || !card->second.cabled)
            throw std::runtime_error("The pond card is not a cabled socket: "+seed.board[k]);
        if (card->second.design.inputs.size()!=std::size_t(setup.laws[k].columns) || card->second.design.outputs.size()!=1)
            throw std::runtime_error("The pond card's contacts differ from its stage: "+seed.board[k]);
        cards[k]=&card->second;
    }
    const std::string id="nodus.studio.pond.fountain";
    auto& registry=tool_registry_global();
    registry.unregister_tool(id);
    if (!registry.register_tool({id,id,ToolCaps::None,{},[id,setup] {
            return ToolRegistry::Factory::result_type(studio::machines::make_pond_fountain(id,setup),
                                                      [](ITool* tool){delete tool;});
        }}))
        throw std::runtime_error("Cannot register the pond fountain");
    pond_table_=add_table(house,"Pond fountain");
    if (pond_table_<0 || nodus_headless_bind_plugin_tool(house,pond_table_,id.c_str())<0)
        throw std::runtime_error("Cannot seat the pond fountain");
    const auto wire=[&](const GP_CanvasEdgeDesc& ends,std::size_t bytes,int slots,bool latest,const std::string& what) {
        const auto edge=nodus_headless_add_edge(house,&ends,0);
        const NodusHeadlessFifoConfig fifo{int32_t(bytes),slots,latest?slots:0,-1,2,0,0};
        if (edge<0 || !nodus_headless_configure_edge_fifo(house,edge,&fifo))
            throw std::runtime_error("Cannot wire the pond fountain's "+what);
    };
    const auto boundary=nodus_headless_canvas_root_module(house);
    const auto orders=nodus_headless_declare_canvas_port(house,"pond_order",1,1);
    const auto state=nodus_headless_declare_canvas_port(house,"pond_state",0,1);
    if (boundary<0 || orders<0 || state<0) throw std::runtime_error("Cannot expose the pond fountain's ports");
    wire({boundary,orders,pond_table_,board_port(0,1)},sizeof(studio::machines::PondOrder),128,false,"orders");
    wire({pond_table_,board_port(0,2),boundary,state},sizeof(studio::machines::PondState),4,true,"state");
    if (room_timing_) subscribe_room_clock("pond/fountain",house,pond_table_,0,0);
    const NodusHeadlessFifoConfig packets{8,8,0,nodus_headless_abstract_tensor_type_id(),2,16,0};
    const auto cable=[&](NodusHeadlessGraph* from,int from_module,int from_port,NodusHeadlessGraph* to,
                         int to_module,int to_port,const std::string& name) {
        char message[256]{};
        if (from_port<0 || to_port<0 ||
            nodus_headless_connect_across(from,from_module,from_port,to,to_module,to_port,name.c_str(),&packets,
                                          message,sizeof(message))<0)
            throw std::runtime_error("Cannot cable the pond card's "+name+": "+message);
    };
    int pin=5;
    for (std::size_t k=0;k<4;++k) {
        if (!cards[k]) continue;
        const auto& board=*cards[k];
        const auto stage="pond_stage"+std::to_string(k)+"_";
        for (std::size_t i=0;i<board.design.inputs.size();++i)
            cable(house,pond_table_,board_port(0,pin++),board.graph,board.table,
                  nodus::machine::machine_contact(board.design,board.design.inputs[i].first),stage+board.design.inputs[i].first);
        cable(board.graph,board.table,nodus::machine::machine_contact(board.design,board.design.outputs[0].first),
              house,pond_table_,board_port(0,pin++),stage+"answer");
    }
}

void MapMachine::boot_ground(NodusHeadlessGraph* house) {
    if (!ground_seed_ || pond_table_<0) return;
    auto& seed=*ground_seed_;
    studio::machines::GroundSetup setup;
    setup.walker_radius=seed.walker_radius;
    std::array<const SocketedBoard*,2> cards{};
    for (std::size_t c=0;c<2;++c) {
        if (seed.cards[c].empty()) continue;
        const auto card=socketed_boards.find(seed.cards[c]);
        if (card==socketed_boards.end() || !card->second.cabled)
            throw std::runtime_error("The pond structure card is not a cabled socket: "+seed.cards[c]);
        cards[c]=&card->second;
        setup.card_inputs[c]=int(card->second.design.inputs.size());
        setup.card_outputs[c]=int(card->second.design.outputs.size());
    }
    setup.gated_turns=desk_turns_[0].canvas && desk_turns_[1].canvas;
    const std::string id="nodus.studio.pond.ground";
    auto& registry=tool_registry_global();
    registry.unregister_tool(id);
    if (!registry.register_tool({id,id,ToolCaps::None,{},[id,setup] {
            return ToolRegistry::Factory::result_type(studio::machines::make_pond_ground(id,setup),
                                                      [](ITool* tool){delete tool;});
        }}))
        throw std::runtime_error("Cannot register the pond ground");
    ground_table_=add_table(house,"Pond ground");
    if (ground_table_<0 || nodus_headless_bind_plugin_tool(house,ground_table_,id.c_str())<0)
        throw std::runtime_error("Cannot seat the pond ground");
    const auto wire=[&](const GP_CanvasEdgeDesc& ends,std::size_t bytes,int slots,bool latest,const std::string& what) {
        const auto edge=nodus_headless_add_edge(house,&ends,0);
        const NodusHeadlessFifoConfig fifo{int32_t(bytes),slots,latest?slots:0,-1,2,0,0};
        if (edge<0 || !nodus_headless_configure_edge_fifo(house,edge,&fifo))
            throw std::runtime_error("Cannot wire the pond ground's "+what);
    };
    const auto boundary=nodus_headless_canvas_root_module(house);
    const auto orders=nodus_headless_declare_canvas_port(house,"ground_order",1,1);
    const auto state=nodus_headless_declare_canvas_port(house,"ground_state",0,1);
    if (boundary<0 || orders<0 || state<0) throw std::runtime_error("Cannot expose the pond ground's ports");
    wire({boundary,orders,ground_table_,board_port(0,1)},sizeof(studio::machines::GroundOrder),256,false,"orders");
    wire({ground_table_,board_port(0,2),boundary,state},sizeof(studio::machines::GroundState*),64,false,"state");
    // The pond's water: the fountain's level to the ground, and what the ground takes or returns back to it.
    wire({pond_table_,board_port(0,3),ground_table_,board_port(0,3)},sizeof(studio::machines::PondLevel),2,true,"pond level");
    wire({ground_table_,board_port(0,4),pond_table_,board_port(0,4)},sizeof(double),64,false,"pond draws");
    if (room_timing_) subscribe_room_clock("pond/ground",house,ground_table_,0,0);
    char error[256]{};
    const auto across=[&](NodusHeadlessGraph* from,int from_module,int from_port,NodusHeadlessGraph* to,int to_module,
                          int to_port,const NodusHeadlessFifoConfig& fifo,const std::string& name) {
        if (nodus_headless_connect_across(from,from_module,from_port,to,to_module,to_port,name.c_str(),&fifo,
                                          error,sizeof(error))<0)
            throw std::runtime_error("Cannot wire the pond ground's "+name+": "+error);
    };
    // Its geometry to the Geometry board, and the pond and soil receivers' deliveries back.
    if (terrain_canvas && terrain_geometry_) {
        const NodusHeadlessFifoConfig frames{int32_t(sizeof(TerrainGeometry)),1,1,-1,2,0,0};
        across(house,ground_table_,board_port(0,7),terrain_canvas,terrain_geometry_->first,
               board_port(terrain_geometry_->second,0),frames,"geometry");
        const std::array<std::size_t,2> roles{std::size_t(TerrainReceiver::pond),std::size_t(TerrainReceiver::soil)};
        const NodusHeadlessFifoConfig deliveries{int32_t(sizeof(TerrainGeometry)),8,8,-1,2,0,0};
        for (std::size_t r=0;r<2;++r) if (const auto& receiver=terrain_receivers_[roles[r]])
            across(terrain_canvas,receiver->first,board_port(receiver->second,1),house,ground_table_,
                   board_port(0,8+int(r)),deliveries,r?"soil_delivery":"pond_delivery");
    }
    // The desk's structural and breakage timers' turns.
    if (setup.gated_turns) {
        const NodusHeadlessFifoConfig turns{1,8,0,-1,2,0,0};
        for (std::size_t t=0;t<2;++t)
            across(desk_turns_[t].canvas,desk_turns_[t].table,board_port(desk_turns_[t].row,1),house,ground_table_,
                   board_port(0,10+int(t)),turns,t?"breakage_turn":"integrity_turn");
    }
    // The structure cards' cables: one per value asked, one per result answered.
    const NodusHeadlessFifoConfig packets{8,8,0,nodus_headless_abstract_tensor_type_id(),2,16,0};
    int pin=13;
    for (std::size_t c=0;c<2;++c) {
        if (!cards[c]) continue;
        const auto& board=*cards[c];
        const auto prefix="ground_card"+std::to_string(c)+"_";
        for (const auto& [name,_]:board.design.inputs)
            across(house,ground_table_,board_port(0,pin++),board.graph,board.table,
                   nodus::machine::machine_contact(board.design,name),packets,prefix+name);
        for (const auto& [name,_]:board.design.outputs)
            across(board.graph,board.table,nodus::machine::machine_contact(board.design,name),house,ground_table_,
                   board_port(0,pin++),packets,prefix+name);
    }
}

bool MapMachine::send_ground(const studio::machines::GroundOrder& order) {
    return ground_table_>=0 && house_canvas &&
        nodus_headless_canvas_port_publish(house_canvas,"ground_order",&order,sizeof(order))!=0;
}

std::unique_ptr<studio::machines::GroundState> MapMachine::take_ground() {
    std::unique_ptr<studio::machines::GroundState> newest;
    if (ground_table_<0 || !house_canvas) return newest;
    studio::machines::GroundState* state{};
    size_t bytes{};
    while (nodus_headless_canvas_port_consume(house_canvas,"ground_state",&state,sizeof(state),&bytes))
        if (bytes==sizeof(state) && state) {
            // Each state names the cells changed since the one before: carry the older ones' forward.
            if (newest) {
                state->changed.insert(state->changed.end(),newest->changed.begin(),newest->changed.end());
                state->visibility|=newest->visibility;
                state->airlock|=newest->airlock;
                state->caved|=newest->caved;
                state->hatch_failed|=newest->hatch_failed;
                state->save_due|=newest->save_due;
                if (!state->aquarium_check && newest->aquarium_check) {
                    state->aquarium_check=newest->aquarium_check;
                    state->aquarium_utilization=newest->aquarium_utilization;
                }
            }
            newest.reset(state);
        }
    return newest;
}

bool MapMachine::send_pond(const studio::machines::PondOrder& order) {
    return pond_table_>=0 && house_canvas &&
        nodus_headless_canvas_port_publish(house_canvas,"pond_order",&order,sizeof(order))!=0;
}

std::optional<studio::machines::PondState> MapMachine::take_pond() {
    std::optional<studio::machines::PondState> newest;
    if (pond_table_<0 || !house_canvas) return newest;
    studio::machines::PondState state{};
    size_t bytes{};
    while (nodus_headless_canvas_port_consume(house_canvas,"pond_state",&state,sizeof(state),&bytes))
        if (bytes==sizeof(state)) newest=state;
    return newest;
}

bool MapMachine::send_irrigation(const studio::machines::IrrigationOrder& order) {
    return irrigation_table_>=0 && house_canvas &&
        nodus_headless_canvas_port_publish(house_canvas,"irrigation_order",&order,sizeof(order))!=0;
}

std::unique_ptr<studio::machines::IrrigationModel> MapMachine::take_irrigation() {
    std::unique_ptr<studio::machines::IrrigationModel> newest;
    if (irrigation_table_<0 || !house_canvas) return newest;
    studio::machines::IrrigationModel* state{};
    size_t bytes{};
    while (nodus_headless_canvas_port_consume(house_canvas,"irrigation_state",&state,sizeof(state),&bytes))
        if (bytes==sizeof(state) && state) newest.reset(state);
    return newest;
}

void MapMachine::set_heavens_epoch(double days_since_j2000) {
    if (heavens_.table<0 || !house_canvas) return;
    nodus_headless_canvas_port_publish(house_canvas,"heavens_epoch",&days_since_j2000,sizeof(days_since_j2000));
}

void MapMachine::set_weather_vane(const studio::machines::VaneSettings& vane) {
    if (heavens_.table<0 || !house_canvas) return;
    nodus_headless_canvas_port_publish(house_canvas,"weather_vane",&vane,sizeof(vane));
}

bool MapMachine::take_cloud_texture() {
    if (heavens_.clouds_table<0 || !house_canvas) return false;
    auto texture=std::make_unique<studio::machines::CloudTexture>();
    size_t bytes{};
    bool taken=false;
    while (nodus_headless_canvas_port_consume(house_canvas,"heavens_clouds",texture.get(),sizeof(*texture),&bytes))
        if (bytes==sizeof(*texture)) {
            cloud_texture_=std::move(texture);
            texture=std::make_unique<studio::machines::CloudTexture>();
            taken=true;
        }
    return taken;
}

bool MapMachine::take_sky_texture() {
    if (heavens_.atmosphere_table<0 || !house_canvas) return false;
    auto texture=std::make_unique<studio::machines::SkyTexture>();
    size_t bytes{};
    bool taken=false;
    while (nodus_headless_canvas_port_consume(house_canvas,"heavens_sky",texture.get(),sizeof(*texture),&bytes))
        if (bytes==sizeof(*texture)) {
            sky_texture_=std::move(texture);
            texture=std::make_unique<studio::machines::SkyTexture>();
            taken=true;
        }
    return taken;
}

bool MapMachine::take_sky() {
    if (heavens_.table<0 || !house_canvas) return false;
    studio::machines::SkyState sky;
    size_t bytes{};
    bool taken=false;
    while (nodus_headless_canvas_port_consume(house_canvas,"heavens_state",&sky,sizeof(sky),&bytes))
        if (bytes==sizeof(sky)) sky_=sky, taken=true;
    return taken;
}

void MapMachine::boot_energy_controller(NodusHeadlessGraph* house, const std::filesystem::path& folder) {
    if (energy_.board.empty()) return;
    if (plant_.table<0) throw std::runtime_error("The energy controller needs the estate plant");
    const auto chip=load_board_row(packaged_file(folder,energy_.descriptor),energy_.board);
    const auto schema=read_file(packaged_file(folder,energy_.schema));
    energy_.table=add_table(house,energy_.board);
    if (energy_.table<0 || !nodus_headless_set_module_class(house,energy_.table,schema.c_str()) ||
        nodus_headless_bind_plugin_tool(house,energy_.table,chip.c_str())<0)
        throw std::runtime_error("Cannot seat the energy controller's strategy card");
    const auto clock=energy_.room+"/"+energy_.board.substr(energy_.board.rfind('/')+1);
    const auto card=fit_timing_card(clock,house,energy_.table,folder,"period_s");
    const auto link="nodus.studio.energy_link";
    auto& registry=tool_registry_global();
    registry.unregister_tool(link);
    const studio::machines::EnergyLinkSetup setup{{energy_.terms[0],energy_.terms[1],energy_.terms[2],energy_.terms[3],
                                                   energy_.terms[4],energy_.terms[5]},energy_.plant_kw,energy_.day_tank_l};
    if (!registry.register_tool({link,link,ToolCaps::None,{},[id=std::string(link),setup] {
        return ToolRegistry::Factory::result_type(studio::machines::make_energy_link(id,setup),[](ITool* tool){delete tool;});
    }})) throw std::runtime_error("Cannot register the energy controller's link");
    const GP_CanvasModuleRowDesc rows[]{{1,0,0,1,card.c_str()},{1,0,0,1,link},{1,0,0,1,chip.c_str()}};
    if (!nodus_headless_set_module_rows(house,energy_.table,rows,3))
        throw std::runtime_error("Cannot fit the energy controller's card, link and chip");
    const auto wire=[&](const GP_CanvasEdgeDesc& ends,std::size_t bytes,int slots,bool latest,const char* what) {
        const auto edge=nodus_headless_add_edge(house,&ends,0);
        const NodusHeadlessFifoConfig fifo{int32_t(bytes),slots,latest?slots:0,-1,2,0,0};
        if (edge<0 || !nodus_headless_configure_edge_fifo(house,edge,&fifo))
            throw std::runtime_error(std::string("Cannot wire the energy controller's ")+what);
    };
    // The backbone's pins: a Norton input per boundary but the recloser, the recloser's command, a volts output per
    // boundary, then its meter.
    const auto n=int(mv_boundaries_.size());
    wire({mv_backbone_table_,board_port(0,(n-1)+1+n),energy_.table,board_port(1,0)},
         sizeof(studio::machines::BackboneMeter),2,true,"backbone meter");
    wire({plant_.table,board_port(1,3),energy_.table,board_port(1,1)},sizeof(studio::machines::PlantReading),2,true,
         "plant reading");
    wire({energy_.table,board_port(1,4),plant_.table,board_port(1,1)},sizeof(studio::machines::PlantDispatch),2,true,
         "plant dispatch");
    wire({energy_.table,board_port(1,5),mv_backbone_table_,board_port(0,n-1)},sizeof(double),2,true,"recloser");
    const auto boundary=nodus_headless_canvas_root_module(house);
    const auto prices=nodus_headless_declare_canvas_port(house,"energy_prices",1,1);
    const auto resupply=nodus_headless_declare_canvas_port(house,"fuel_resupply",1,1);
    const auto state=nodus_headless_declare_canvas_port(house,"energy_state",0,1);
    if (boundary<0 || prices<0 || resupply<0 || state<0)
        throw std::runtime_error("Cannot expose the energy controller's ports");
    wire({boundary,prices,energy_.table,board_port(1,2)},sizeof(studio::machines::EnergyPrices),2,true,"prices");
    wire({boundary,resupply,energy_.table,board_port(1,3)},sizeof(studio::machines::FuelDelivery),16,false,"resupply");
    wire({energy_.table,board_port(1,6),boundary,state},sizeof(studio::machines::EnergyReading),2,true,"reading");
}

void MapMachine::boot_panel_order(NodusHeadlessGraph* house, const std::filesystem::path& folder) {
    if (panel_order.board.empty()) return;
    const auto tool = load_board_row(packaged_file(folder,panel_order.descriptor),panel_order.board);
    const auto schema = read_file(packaged_file(folder,panel_order.schema));
    panel_order.graph = add_canvas(house,panel_order.board.substr(0,panel_order.board.rfind('/')),empty_canvas);
    panel_order.table = add_table(panel_order.graph,panel_order.board);
    if (panel_order.table < 0 || !nodus_headless_set_module_class(panel_order.graph,panel_order.table,schema.c_str()) ||
        nodus_headless_bind_plugin_tool(panel_order.graph,panel_order.table,tool.c_str()) < 0)
        throw std::runtime_error("Cannot boot the placed Fabricator Server panel order card");
    if (nodus_headless_module_object_field(panel_order.graph,panel_order.table,"period_s",nullptr,nullptr))
        card_ahead_of_chip(panel_order.board,panel_order.graph,panel_order.table,tool,folder,"period_s");
    panel_order.power.field_bytes=power_field_bytes(panel_order.graph,panel_order.table,schema);
    const auto copy = [&](const char* name, std::string_view text) {
        auto field = panel_order.field(name);
        if (text.size() >= field.size()) throw std::runtime_error(std::string("Fabricator order field too small: ")+name);
        std::fill(field.begin(),field.end(),0);
        std::copy(text.begin(),text.end(),field.begin());
    };
    const auto disk = panel_draft_file("draft").parent_path().parent_path().parent_path().u8string();
    copy("drive",{reinterpret_cast<const char*>(disk.data()),disk.size()});
    copy("manifest",read_file(packaged_file(folder,panel_order.manifest)));
    uint64_t count{};
    const char* storage{};
    auto* period = nodus_headless_module_object_field(panel_order.graph,panel_order.table,"period_s",&count,&storage);
    if (period) {
        if (count != 1 || !storage || std::string_view(storage) != "float64")
            throw std::runtime_error("Invalid Fabricator job clock");
        panel_order.period = static_cast<double*>(period);
        const auto* completed = nodus_headless_module_object_field(panel_order.graph,panel_order.table,"completed",&count,&storage);
        if (!completed || count != 1 || !storage || std::string_view(storage) != "int32")
            throw std::runtime_error("Invalid completed-board count");
        panel_order.completed = static_cast<const int32_t*>(completed);
    }
    const auto pickup_field = [&](const char* name) -> int64_t* {
        auto* data = nodus_headless_module_object_field(panel_order.graph,panel_order.table,name,&count,&storage);
        if (data && (count != 1 || !storage || std::string_view(storage) != "int64"))
            throw std::runtime_error(std::string("Invalid Fabricator pickup field ")+name);
        return static_cast<int64_t*>(data);
    };
    panel_order.offered = pickup_field("offered");
    panel_order.sheets = nodus_headless_module_object_field(
        panel_order.graph,panel_order.table,"sheet_order",&count,&storage) != nullptr;
    panel_order.fitted_pcbs = nodus_headless_module_object_field(
        panel_order.graph,panel_order.table,"pcb_plan",&count,&storage) != nullptr;
    panel_order.fitted_harnesses = nodus_headless_module_object_field(
        panel_order.graph,panel_order.table,"harness_plan",&count,&storage) != nullptr;
    panel_order.stock = nodus_headless_module_object_field(
        panel_order.graph,panel_order.table,"stock_request",&count,&storage) != nullptr;
    auto* circuit = nodus_headless_module_object_field(
        panel_order.graph,panel_order.table,"circuit_request",&count,&storage);
    if (circuit && count == 1 && storage && std::string_view(storage) == "uint8")
        panel_order.circuit_request = static_cast<uint8_t*>(circuit);
    // Its mail slot, a row after the server: the shell's posts and pickup marks arrive on a wire into its fields,
    // and the reply mailboxes leave on another.
    {
        const auto id="nodus.studio.fabricator.mail";
        auto& registry=tool_registry_global();
        registry.unregister_tool(id);
        if (!registry.register_tool({id,id,ToolCaps::None,{},[id] {
                return ToolRegistry::Factory::result_type(
                    studio::machines::make_field_mail(id,{"reply","stock_reply"}),[](ITool* tool){delete tool;});
            }}) ||
            (panel_order.mail_row=nodus_headless_bind_plugin_tool(panel_order.graph,panel_order.table,id))<0)
            throw std::runtime_error("Cannot fit the Fabricator's mail slot");
        auto* g=panel_order.graph;
        const auto boundary=nodus_headless_canvas_root_module(g);
        const auto mail=nodus_headless_declare_canvas_port(g,"server_mail",1,1);
        const auto reports=nodus_headless_declare_canvas_port(g,"server_reports",0,1);
        const auto wire=[&](const GP_CanvasEdgeDesc& ends,std::size_t bytes) {
            const auto edge=nodus_headless_add_edge(g,&ends,0);
            const NodusHeadlessFifoConfig fifo{int32_t(bytes),32,0,-1,2,0,0};
            return edge>=0 && nodus_headless_configure_edge_fifo(g,edge,&fifo);
        };
        if (boundary<0 || mail<0 || reports<0 ||
            !wire({boundary,mail,panel_order.table,board_port(panel_order.mail_row,0)},sizeof(studio::machines::FieldMail)) ||
            !wire({panel_order.table,board_port(panel_order.mail_row,1),boundary,reports},sizeof(studio::machines::FieldReport)))
            throw std::runtime_error("Cannot wire the Fabricator's mail slot");
    }
    if (panel_order.offered) {
        panel_order.pickup_after = pickup_field("pickup_after");
        panel_order.take = pickup_field("take");
        panel_order.taken = pickup_field("taken");
        if (!panel_order.pickup_after || !panel_order.take || !panel_order.taken)
            throw std::runtime_error("Incomplete Fabricator pickup ports");
    }
}

void MapMachine::boot_sheet_motion(NodusHeadlessGraph* house, const std::filesystem::path& folder) {
    for (auto& [board, card] : sheet_motion) {
        if (card.stock < 0) continue;  // older packages held a completed cover
        card.tool = load_board_row(packaged_file(folder,card.descriptor),board);
        card.graph = add_canvas(house,board.substr(0,board.rfind('/')),empty_canvas);
        card.table = add_table(card.graph,board);
        const auto table_class = read_file(packaged_file(folder,card.schema));
        if (card.table < 0 || !nodus_headless_set_module_class(card.graph,card.table,table_class.c_str()) ||
            nodus_headless_bind_plugin_tool(card.graph,card.table,card.tool.c_str()) < 0)
            throw std::runtime_error("Cannot boot the placed sheet motion card " + board);
        card_ahead_of_chip(board,card.graph,card.table,card.tool,folder,"period_s");
        card.power.field_bytes=power_field_bytes(card.graph,card.table,table_class);
        if (card.jobs.empty() || (!card.source.empty() &&
            (card.source == board || !sheet_motion.contains(card.source))))
            throw std::runtime_error("Invalid prepared job for " + board);
        const auto axes = card.field<uint8_t>("base","uint8").size();
        if (axes != card.field<uint8_t>("pos","uint8").size())
            throw std::runtime_error("The sheet head's position differs from its base on " + board);
        std::set<std::string> names;
        std::vector<double> stock;
        for (auto& job : card.jobs) {
            if (job.phases.empty() || job.phases.size() > 2 || !names.insert(job.name).second)
                throw std::runtime_error("Invalid sheet job " + job.name + " on " + board);
            stock.push_back(job.stock);
            for (std::size_t i = 0; i < job.phases.size(); ++i) {
                auto& phase = job.phases[i];
                phase.program = read_file(packaged_file(folder,phase.tape));
                const auto capacity = card.field<uint8_t>(i ? "next_tape" : "tape","uint8").size();
                if (phase.program.empty() || phase.program.size() > capacity || phase.program.size() % sizeof(double) ||
                    phase.origin.size()*sizeof(double) != axes || phase.origin != job.phases.front().origin)
                    throw std::runtime_error("Prepared program does not fit " + board);
            }
        }
        if (card.filament) {
            std::vector<double> costs;
            for (const auto& job : card.jobs) {
                if (job.filament <= 0) throw std::runtime_error("A print has no material charge on " + board);
                costs.push_back(job.filament);
            }
            auto consumption = card.field<uint8_t>("consumption","uint8");
            if (consumption.size() != costs.size()*sizeof(double) ||
                card.field<uint8_t>("picked","uint8").size() != consumption.size())
                throw std::runtime_error("Printer recipes differ from their board pin shapes on " + board);
            std::memcpy(consumption.data(),costs.data(),consumption.size());
            card.field<int32_t>("filament","int32")[0] = card.filament;
        } else if (stock.size() == 1) card.field<double>("available","float64")[0] = stock.front();
        else {
            const auto available = card.field<uint8_t>("available","uint8");
            if (available.size() != stock.size()*sizeof(double))
                throw std::runtime_error("The stock count does not fit the sheet cutter's job slots");
            std::memcpy(available.data(),stock.data(),available.size());
        }
        card.load_job(card.selected());
    }
    for (auto& [board,card]:sheet_motion) if (card.table>=0) fit_sheet_mail(board,card);
    // The cutters' completed covers, on wires from their mail slots to the folders'.
    char error[256]{};
    const NodusHeadlessFifoConfig fifo{int32_t(sizeof(studio::machines::FieldMail)),8,0,-1,2,0,0};
    for (auto& [board,card]:sheet_motion) {
        if (card.table<0 || card.source.empty()) continue;
        const auto& cutter=sheet_motion.at(card.source);
        if (nodus_headless_connect_across(cutter.graph,cutter.table,board_port(cutter.mail_row,2),card.graph,card.table,
                board_port(card.mail_row,3),("covers:"+board).c_str(),&fifo,error,sizeof(error))<0)
            throw std::runtime_error("Cannot wire the covers to "+board+": "+error);
    }
}

const MapMachine::SheetMotion* MapMachine::sheet_card(std::string_view owner) const {
    for (const auto& [board,card] : sheet_motion)
        if (card.table >= 0 && std::string_view(board).substr(0,board.rfind('/')) == owner) return &card;
    return nullptr;
}

std::optional<int> MapMachine::printer_filament(std::string_view owner) const {
    const auto* card = sheet_card(owner);
    if (!card || !card->filament) return {};
    return card->field<int32_t>("filament","int32")[0];
}

std::span<std::int64_t> MapMachine::PrinterWifi::paper_state() const {
    std::uint64_t count{};
    const char* type{};
    auto* state = nodus_headless_module_object_field(graph,reply.a_module,"paper_feed",&count,&type);
    if (!state || count != 3 || !type || std::string_view(type) != "int64")
        throw std::runtime_error("Invalid office laser paper-feed state");
    return {static_cast<std::int64_t*>(state),3};
}

void MapMachine::boot_printer_wifi(PrinterWifi& wifi,NodusHeadlessGraph* house,const std::filesystem::path& folder,
                                  const char* label) {
    if (wifi.boards.empty()) return;
    if (wifi.boards.size() != 2 || wifi.slots < 1 || wifi.plugs.size() != 1)
        throw std::runtime_error("The printer Wi-Fi pair needs two radios and the switch peer cable");
    wifi.graph = add_canvas(house,label,empty_canvas);
    if (!nodus_headless_set_scheduler_mode(wifi.graph,1))
        throw std::runtime_error("Cannot configure the printer Wi-Fi canvas");
    std::array<int,2> radios{};
    for (std::size_t i = 0; i < radios.size(); ++i) {
        const auto& [board,descriptor] = wifi.boards[i];
        wifi.firmware[i] = load_board_row(packaged_file(folder,descriptor),board,true);
        const auto table = add_table(wifi.graph,board);
        if (table < 0 || !nodus_headless_set_module_stack_contract(wifi.graph,table,1) ||
            !nodus_headless_set_module_empty_input(wifi.graph,table,1))
            throw std::runtime_error("Cannot mount the printer Wi-Fi card on "+board);
        radios[i] = table;
    }
    const auto from = nodus_headless_declare_canvas_port(wifi.graph,"printer-order",1,1);
    const auto to = nodus_headless_declare_canvas_port(wifi.graph,"printer-received",0,1);
    const auto port = nodus_headless_canvas_root_module(wifi.graph);
    if (from < 0 || to < 0) throw std::runtime_error("Cannot expose the printer Wi-Fi contacts");
    wifi.command = {port,from,radios[0],0};
    wifi.radio = {radios[0],1,radios[1],0};
    wifi.reply = {radios[1],1,port,to};
    if (!wifi.laser_descriptor.empty()) {
        wifi.laser_firmware = load_board_row(packaged_file(folder,wifi.laser_descriptor),wifi.laser_owner,true);
        const auto laser = add_table(wifi.graph,wifi.laser_owner+"/laser-engine");
        if (laser < 0 ||
            !nodus_headless_set_module_stack_contract(wifi.graph,laser,1) ||
            !nodus_headless_set_module_empty_input(wifi.graph,laser,1))
            throw std::runtime_error("Cannot mount the office laser card");
        wifi.reply = {laser,1,port,to};
        wifi.laser_links = {{radios[1],1,laser,0}};
        if (wifi.separator_pad) {
            constexpr char schema[] = "nodus.table-class.v1\nclass OfficeLaser\nfield paper_feed int64 3\n";
            if (!nodus_headless_set_module_class(wifi.graph,laser,schema))
                throw std::runtime_error("Cannot mount the office laser paper-feed state");
            wifi.paper_state()[0] = 500;
        }
    }
}

// An order goes out on the Wi-Fi command edge; the radio and laser cards run in the house tick and the
// reply is taken off the reply edge after it. Replies come back in the order the orders went out.
void MapMachine::post_printer_wifi(PrinterWifi& wifi,std::int64_t order,bool cover_open,PrinterWifi::Then then) {
    using namespace nodus::gpu;
    const bool laser = !wifi.laser_links.empty();
    PrinterWifi::Flight flight{};
    flight.packet = {order,wifi.paper_remaining};
    if (wifi.separator_pad) {
        const auto state = wifi.paper_state();
        std::copy(state.begin(),state.end(),flight.packet.begin()+1);
        flight.packet[4] = cover_open;
    }
    flight.bytes = sizeof(order)*(wifi.separator_pad ? flight.packet.size() : laser ? 2 : 1);
    const uint64_t shape[] = {flight.bytes};
    flight.token = nodus_tensor_create(laser ? NODUS_DTYPE_U8 : NODUS_DTYPE_I64,laser ? 1 : 0,laser ? shape : nullptr);
    const auto edge = gp_canvas_find_edge(nodus_headless_canvas_context(wifi.graph),&wifi.command);
    NodusHeadlessPublishResult sent{};
    if (!flight.token || nodus_tensor_write(flight.token,0,flight.packet.data(),flight.bytes) != int64_t(flight.bytes) ||
        !nodus_headless_publish_edge_token(wifi.graph,edge,&flight.token,sizeof(flight.token),&sent) || !sent.accepted) {
        if (flight.token) nodus_tensor_destroy(flight.token);
        if (then) then(false,PaperResult::offline);
        return;
    }
    flight.then = std::move(then);
    wifi.flights.push_back(std::move(flight));
}

void MapMachine::receive_printer_wifi(PrinterWifi& wifi) {
    using namespace nodus::gpu;
    if (!wifi.graph || wifi.flights.empty()) return;
    const auto edge = gp_canvas_find_edge(nodus_headless_canvas_context(wifi.graph),&wifi.reply);
    const bool laser = !wifi.laser_links.empty();
    std::uint64_t reply{};
    std::size_t size{};
    while (!wifi.flights.empty() && edge >= 0 &&
           nodus_headless_consume_edge_token(wifi.graph,edge,&reply,sizeof(reply),&size)) {
        auto flight = std::move(wifi.flights.front());
        wifi.flights.pop_front();
        const auto& packet = flight.packet;
        std::array<std::int64_t,6> received{};
        bool success = size == sizeof(reply) &&
            nodus_tensor_read(reply,0,received.data(),flight.bytes) == int64_t(flight.bytes) && received[0] == packet[0];
        if (reply && reply != flight.token) nodus_tensor_destroy(reply);
        nodus_tensor_destroy(flight.token);
        auto status = PaperResult::offline;
        if (success && wifi.separator_pad) {
            success = received[1] >= 0 && received[1] <= packet[1] &&
                received[2] >= packet[2] && received[2]-packet[2] <= 1 &&
                (received[3] == 0 || received[3] == 1) && received[4] == packet[4] &&
                received[5] >= int(PaperResult::printed) && received[5] <= int(PaperResult::ready);
            if (success) {
                std::copy_n(received.begin()+1,3,wifi.paper_state().begin());
                status = static_cast<PaperResult>(received[5]);
            }
        } else if (success && laser) {
            success = received[1] == packet[1]-(packet[0]>0);
            if (success) wifi.paper_remaining = received[1];
            if (success) status = packet[0] > 0 ? PaperResult::printed : PaperResult::ready;
        }
        if (flight.then) flight.then(success,status);
    }
}

bool MapMachine::printer_wifi_associated() {
    return printer_wifi_associated(printer_wifi);
}

bool MapMachine::printer_wifi_associated(PrinterWifi& wifi) {
    if (!wifi.graph || wifi.inventory.size() != wifi.plugs.size()) return false;
    const auto owners = inventory_owners();
    const bool plugged = std::ranges::none_of(wifi.inventory,[&](auto part) { return owners[part] != 0; });
    const auto edge = gp_canvas_find_edge(nodus_headless_canvas_context(wifi.graph),&wifi.command);
    if (!plugged && edge >= 0) {
        std::vector links{wifi.command,wifi.radio,wifi.reply};
        links.insert(links.end(),wifi.laser_links.begin(),wifi.laser_links.end());
        for (const auto& link : links) {
            const auto wire = gp_canvas_find_edge(nodus_headless_canvas_context(wifi.graph),&link);
            if (wire >= 0 && !nodus_headless_remove_edge(wifi.graph,wire))
                throw std::runtime_error("Cannot disconnect the printer Wi-Fi peer");
        }
        for (const int table : {wifi.radio.a_module,wifi.radio.b_module})
            if (!nodus_headless_set_module_rows(wifi.graph,table,nullptr,0))
                throw std::runtime_error("Cannot detach the unpowered printer Wi-Fi link rows");
        if (!wifi.laser_links.empty() && !nodus_headless_set_module_rows(wifi.graph,wifi.reply.a_module,nullptr,0))
            throw std::runtime_error("Cannot detach the office laser card");
        wifi.associated = false;
    } else if (plugged && edge < 0) {
        const std::array tables{wifi.radio.a_module,wifi.radio.b_module};
        for (std::size_t i = 0; i < tables.size(); ++i) {
            const GP_CanvasModuleRowDesc rows[] = {{0,0,1,0,nullptr},{1,0,0,1,wifi.firmware[i].c_str()},{2,0,1,0,nullptr}};
            if (!nodus_headless_set_module_rows(wifi.graph,tables[i],rows,3))
                throw std::runtime_error("Cannot activate the printer Wi-Fi peer");
        }
        if (!wifi.laser_links.empty()) {
            const GP_CanvasModuleRowDesc rows[] = {{0,0,1,0,nullptr},
                {1,0,0,1,wifi.laser_firmware.c_str()},{2,0,1,0,nullptr}};
            if (!nodus_headless_set_module_rows(wifi.graph,wifi.reply.a_module,rows,3))
                throw std::runtime_error("Cannot activate the office laser card");
        }
        for (const auto& link : {wifi.command,wifi.radio,wifi.reply})
            compute_wire(wifi.graph,link.a_module,link.a_contact_idx,link.b_module,link.b_contact_idx,wifi.slots);
        for (const auto& link : wifi.laser_links)
            compute_wire(wifi.graph,link.a_module,link.a_contact_idx,link.b_module,link.b_contact_idx,wifi.slots);
        post_printer_wifi(wifi,0,false,[&wifi](bool answered,PaperResult) { wifi.associated = answered; });
    }
    return wifi.associated;
}

void MapMachine::office_paper_request(std::int64_t order,bool cover_open,std::function<void(PaperResult)> then) {
    if (paper_wifi.laser_links.empty() || !printer_wifi_associated(paper_wifi)) return then(PaperResult::offline);
    if (!paper_wifi.separator_pad) {
        if (order < 0) return then(PaperResult::ready);
        if (!paper_wifi.paper_remaining) return then(PaperResult::empty);
    }
    post_printer_wifi(paper_wifi,order,cover_open,[then=std::move(then)](bool answered,PaperResult result) {
        then(answered ? result : PaperResult::offline);
    });
}

bool MapMachine::office_paper_jammed() const {
    return paper_wifi.separator_pad && !paper_wifi.laser_links.empty() && paper_wifi.paper_state()[2] != 0;
}

void MapMachine::register_paper_pickup(std::size_t index) {
    append_inventory_pickup(index,{});
}

void MapMachine::print_preset(std::string_view recipe,Reply then) {
    const auto found = std::ranges::find_if(sheet_motion,[](const auto& entry) { return entry.second.filament != 0; });
    if (found == sheet_motion.end()) return then("The bench printer is unavailable");
    const auto& [board,card] = *found;
    const auto job = std::ranges::find_if(card.jobs,[&](const auto& slot) { return slot.name == recipe; });
    if (job == card.jobs.end()) return then("Unknown printer job");
    if (recipe == "custom" && !custom_print_ready) return then("Load a mesh from the Fabricator terminal");
    if (card.field<int32_t>("phase","int32")[0]) return then("A print is already running");
    if (!printer_wifi_associated()) return then("The bench printer is offline");
    const auto index = std::size_t(job-card.jobs.begin());
    post_printer_wifi(printer_wifi,1+std::int64_t(index),false,
        [this,board=board,index,then=std::move(then)](bool answered,PaperResult) {
            if (!answered) return then("The bench printer is offline");
            const auto& card = sheet_motion.at(board);
            if (card.jobs.size() > 1 && card.selected() != index) {
                mail_sheet(card,studio::machines::FieldMail::set_i32,"recipe",{},int64_t(index));   // the job acknowledged
                mail_sheet_job(card,index);
            }
            std::string feedback;
            sheet_control(std::string_view(board).substr(0,board.rfind('/')),"start",feedback);
            then(feedback);
        });
}

void MapMachine::prepare_print(std::string_view source,std::string_view key,
                               std::function<void(PreparedPrint)> done, Reply failed) {
    if (!printer_wifi_associated()) throw std::runtime_error("The bench printer is offline");
    const auto output = std::ranges::find_if(print_outputs,[](const auto& entry) {
        const auto& lane = entry.second;
        return lane.card->jobs.at(lane.job).name == "custom";
    });
    if (output == print_outputs.end()) throw std::runtime_error("The printer has no custom job slot");
    const auto part = output->first;
    const auto slot = output->second.job;
    if (prints_in_tray(part)) throw std::runtime_error("Collect the previous custom print first");
    auto& card = std::ranges::find_if(sheet_motion,[&](const auto& entry) { return &entry.second == output->second.card; })->second;
    if (card.field<int32_t>("phase","int32")[0]) throw std::runtime_error("The printer is working");
    std::ostringstream command;
    command << "printer prepare " << std::quoted(source) << ' ' << std::quoted(key);
    stock_command(command.str(),[this,part,slot,&card,done=std::move(done),failed=std::move(failed)](const std::string& response) {
    try {
    if (!response.starts_with("OK ")) throw std::runtime_error(response);
    PreparedPrint print;
    print.part = part;
    std::size_t length{};
    int filament{};
    double duration{};
    std::istringstream fields(response.substr(3));
    if (!(fields >> print.revision >> length >> filament >> duration) || !fabrication_hash(print.revision) ||
        !std::isfinite(duration) || duration <= 0. ||
        length > 49152 || filament < 1 || filament > card.field<int32_t>("filament","int32")[0])
        throw std::runtime_error("The prepared print exceeds its mesh slot or the remaining filament");
    std::getline(fields >> std::ws,print.label);
    const auto directory = panel_draft_file("draft").parent_path().parent_path()/"print-orders"/print.revision;
    print.vertices = read_order_mesh(directory/"mesh.f32",length);
    auto program = read_file(directory/"motion.f64");
    if (program.empty() || program.size()%sizeof(double) || program.size() > card.field<uint8_t>("tape","uint8").size())
        throw std::runtime_error("The print does not fit the controller's job memory");
    auto& job = card.jobs.at(slot);
    job.label = print.label;
    job.filament = filament;
    job.phases.front().program = std::move(program);
    job.phases.front().duration = duration;
    const auto cost = double(filament);
    mail_sheet(card,studio::machines::FieldMail::write_bytes,"consumption",
               {reinterpret_cast<const char*>(&cost),sizeof(cost)},int64_t(slot*sizeof(cost)));
    if (card.selected() == slot) mail_sheet_job(card,slot);
    (*inventory_revisions)[part] = print.revision;
    custom_print_ready = true;
    done(std::move(print));
    } catch (const std::exception& error) { failed(error.what()); }
    });
}

void MapMachine::feed_sheet_motion() {
    // The cutters' completed covers reach the folders on wires between their mail slots (fit_sheet_mail).
}

void MapMachine::fit_sheet_mail(const std::string& board,SheetMotion& card) {
    // A cutter watches its completed covers for the cards that fold them.
    std::vector<studio::machines::FieldWatch> watches;
    for (const auto& [_,other]:sheet_motion)
        if (other.source==board) watches.push_back({"completed",card.slot("cover"),"available"});
    const auto id="nodus.studio.sheet_mail."+board;
    auto& registry=tool_registry_global();
    registry.unregister_tool(id);
    if (!registry.register_tool({id,id,ToolCaps::None,{},[id,watches] {
            return ToolRegistry::Factory::result_type(studio::machines::make_field_mail(id,{},watches),
                                                      [](ITool* tool){delete tool;});
        }}) ||
        (card.mail_row=nodus_headless_bind_plugin_tool(card.graph,card.table,id.c_str()))<0)
        throw std::runtime_error("Cannot fit the mail slot of "+board);
    auto* g=card.graph;
    const auto boundary=nodus_headless_canvas_root_module(g);
    const auto port=nodus_headless_declare_canvas_port(g,("mail:"+board).c_str(),1,1);
    const GP_CanvasEdgeDesc ends{boundary,port,card.table,board_port(card.mail_row,0)};
    const auto edge=boundary<0||port<0?-1:nodus_headless_add_edge(g,&ends,0);
    const NodusHeadlessFifoConfig fifo{int32_t(sizeof(studio::machines::FieldMail)),64,0,-1,2,0,0};
    if (edge<0 || !nodus_headless_configure_edge_fifo(g,edge,&fifo))
        throw std::runtime_error("Cannot wire the mail slot of "+board);
}

bool MapMachine::mail_sheet(const SheetMotion& card,int op,const char* field,std::string_view bytes,int64_t i) {
    if (card.mail_row<0) return false;
    const auto board=std::ranges::find_if(sheet_motion,[&](const auto& entry){return &entry.second==&card;});
    if (board==sheet_motion.end()) return false;
    studio::machines::FieldMail mail{};
    std::strncpy(mail.field.data(),field,mail.field.size()-1);
    mail.op=op;
    mail.i=i;
    if (bytes.size()>mail.text.size()) return false;
    mail.length=std::uint32_t(bytes.size());
    std::memcpy(mail.text.data(),bytes.data(),bytes.size());
    return nodus_headless_canvas_port_publish(card.graph,("mail:"+board->first).c_str(),&mail,sizeof(mail))!=0;
}

void MapMachine::mail_sheet_job(const SheetMotion& card,std::size_t index) {
    // The job's tapes and origin, in pieces, to the card's mail slot; the card loads them on its turn.
    using Mail=studio::machines::FieldMail;
    const auto& job=card.jobs.at(index);
    mail_sheet(card,Mail::zero,"tape");
    mail_sheet(card,Mail::zero,"next_tape");
    const auto piece=Mail{}.text.size();
    for (std::size_t p=0;p<job.phases.size() && p<2;++p) {
        const auto& program=job.phases[p].program;
        const auto* bytes=reinterpret_cast<const char*>(program.data());
        const auto size=program.size()*sizeof(*program.data());
        for (std::size_t at=0;at<size;at+=piece)
            mail_sheet(card,Mail::write_bytes,p?"next_tape":"tape",{bytes+at,std::min(piece,size-at)},int64_t(at));
    }
    const auto origin=std::as_bytes(std::span(job.phases.front().origin));
    const std::string_view o(reinterpret_cast<const char*>(origin.data()),origin.size());
    mail_sheet(card,Mail::write_bytes,"base",o,0);
    mail_sheet(card,Mail::write_bytes,"pos",o,0);
}

void MapMachine::publish_sheet_motion() {
    if (sheet_outputs.empty()) return;
    auto released = inventory_field("output_released",inventory_items);
    for (const auto& [index,output] : sheet_outputs) {
        if (released[index] || output.card->count("completed",output.job) < 1.) continue;
        released[index] = 1;
        ++inventory_output_revision;
    }
}

bool MapMachine::sheet_control(std::string_view owner, std::string_view pin, std::string& feedback) {
    const auto* card = sheet_card(owner);
    if (!card || (pin != "start" && pin != "pause" && !(pin == "select" && card->jobs.size() > 1))) return false;
    if (pin == "start" && card->filament && card->jobs.at(card->selected()).name == "custom" && !custom_print_ready) {
        feedback = "Load a mesh from the Fabricator terminal";
        return true;
    }
    feed_sheet_motion();
    auto& button = card->field<uint8_t>(std::string(pin).c_str(),"uint8")[0];
    if (button) {
        feedback = "Waiting for the motion card";
        return true;
    }
    // Pressed: the chip reads the button on the house's next tick. The feedback
    // below reports the chip's latest answer, which that tick replaces.
    button = 1;
    const int result = card->field<int32_t>("result","int32")[0];
    if (!result) {
        feedback = "Sent to the motion card";
        return true;
    }
    switch (result) {
        case 1: feedback = card->filament ? "Printing " + card->jobs[card->selected()].label :
            card->source.empty() ? "Cutting sheet" : "Folding cut blank"; break;
        case 2: feedback = "Motion held"; break;
        case 3: feedback = "Motion resumed"; break;
        case 4:
            mail_sheet_job(*card,card->selected());
            feedback = card->jobs.at(card->selected()).label;
            break;
        case -1: feedback = card->filament ? "Not enough filament" :
            card->source.empty() ? "No sheet stock" : "No cut blank ready"; break;
        case -2: feedback = "A job is already running"; break;
        case -3: feedback = "No motion to hold"; break;
        default: throw std::runtime_error("The placed sheet motion chip returned an unknown control result");
    }
    return true;
}

std::optional<MapMachine::SheetStatus> MapMachine::sheet_status(std::string_view owner) const {
    const auto* card = sheet_card(owner);
    if (!card) return std::nullopt;
    const auto index = card->selected();
    const auto& job = card->jobs.at(index);
    double duration = 0.;
    for (const auto& phase : job.phases) duration += phase.duration;
    const auto source = std::string_view(card->source).substr(0,card->source.rfind('/'));
    const auto phase = card->field<int32_t>("phase","int32")[0];
    const auto stage = phase > 0 && std::size_t(phase) <= job.phases.size() ?
        std::string_view(job.phases[phase-1].name) : std::string_view{};
    return SheetStatus{card->count("started",index),card->count("completed",index),duration,
                       card->field<double>("t_in","float64")[0],phase,
                       card->field<int32_t>("cursor","int32")[0],
                       card->field<uint8_t>("hold","uint8")[0] != 0,source,stage,job.label,job.name};
}

// Verification advances the sheet motion cards by dt: their elapsed time is their input for the house's next frame tick.
void MapMachine::step_sheet_for_verification(double dt) {
    // Every sheet motion card's room clock moves on by dt (once per room the cards share).
    std::set<std::string> rooms;
    for (const auto& [board,_]:sheet_motion) {
        const std::string_view owner=std::string_view(board).substr(0,board.rfind('/'));
        const auto rack_room=house_power_?house_power_->rack_room(owner):std::string_view{};
        if (rooms.insert(std::string(rack_room.empty()?power_room(owner):rack_room)).second)
            advance_room_clock(owner,dt);
    }
    frame(1./120.);
}

void MapMachine::boot_terrain_fibers(NodusHeadlessGraph* house) {
    constexpr const char* sender="nodus.studio.terrain.geometry";
    constexpr std::array<const char*,3> receivers{"nodus.studio.terrain.pond", "nodus.studio.terrain.irrigation",
                                                  "nodus.studio.terrain.soil"};
    terrain_canvas=add_canvas(house,"Terrain Geometry fibers",empty_canvas);
    if (!nodus_headless_set_scheduler_mode(terrain_canvas,1))
        throw std::runtime_error("Cannot schedule the terrain fibers");
    const auto board=[&](const char* name,const std::string& placement,TerrainGeometryTool::Receive receive={},
                         bool forward=false) {
        if (!tool_registry_global().register_tool({name,name,ToolCaps::None,{},[name,receive=std::move(receive),forward] {
            return ToolRegistry::Factory::result_type(new TerrainGeometryTool(name,receive,forward),[](ITool* tool) { delete tool; });
        }})) throw std::runtime_error("Cannot register the terrain geometry row");
        terrain_tools.push_back(name);
        const auto module=add_table(terrain_canvas,placement);
        const auto row=nodus_headless_bind_plugin_tool(terrain_canvas,module,name);
        if (row<0) throw std::runtime_error("Cannot bind the terrain row to "+placement);
        return std::pair{module,row};
    };
    const auto wire=[&](GP_CanvasEdgeDesc ends,int slots) {
        const auto edge=nodus_headless_add_edge(terrain_canvas,&ends,0);
        NodusHeadlessFifoConfig fifo{sizeof(TerrainGeometry),slots,slots,-1,2,0,0};
        if (edge<0 || !nodus_headless_configure_edge_fifo(terrain_canvas,edge,&fifo))
            throw std::runtime_error("Cannot configure the terrain geometry FIFO");
    };
    const auto [geometry,source]=board(sender,terrain_geometry_board);
    terrain_geometry_=std::pair{geometry,source};
    for (std::size_t i=0;i<terrain_fibers.size();++i) {
        auto& fiber=terrain_fibers[i];
        if (fiber.receiver.empty()) continue;
        const auto [receiver,row]=board(receivers[i],fiber.receiver,[this,i](const TerrainGeometry& frame) {
            auto& link=terrain_fibers[i];
            auto& region=link.regions[frame.origin];
            if (region.revision<frame.revision) region=frame;
            if (!link.latest || link.latest->revision<frame.revision) link.latest=frame;
        },i!=std::size_t(TerrainReceiver::irrigation));
        terrain_receivers_[i]=std::pair{receiver,row};
        wire({geometry,board_port(source,int(i)+1),receiver,board_port(row,0)},fiber.slots);
    }
}

const TerrainGeometry* MapMachine::terrain_geometry(TerrainReceiver receiver) const {
    const auto& frame=terrain_fibers.at(std::size_t(receiver)).latest;
    return frame?&*frame:nullptr;
}

const TerrainGeometry* MapMachine::terrain_geometry(TerrainReceiver receiver,const Vec& origin) const {
    const auto& regions=terrain_fibers.at(std::size_t(receiver)).regions;
    const auto found=regions.find(origin);
    return found==regions.end()?nullptr:&found->second;
}

void MapMachine::extend_terrain_depth(double bottom) {
    if (walk_world) walk_world->minimum[1]=std::min(walk_world->minimum[1],bottom);
}

void MapMachine::boot(const std::filesystem::path& folder) {
    if (machine.empty() || placement.empty() || chip.empty() || places.empty() || crossings.empty() ||
        service_port <= 0 || loopback.empty() || reads.empty())
        throw std::runtime_error("Incomplete placed map machine");
    auto& registry = tool_registry_global();
    constexpr auto row_id = nodus::canvas_row::kCanvasRowToolId;
    if (!registry.find(row_id) && !registry.register_tool({row_id, "Canvas row", ToolCaps::None, {}, [] {
        return std::unique_ptr<ITool, std::function<void(ITool*)>>(
            new nodus::canvas_row::CanvasRow, [](ITool* tool) { delete tool; });
    }})) throw std::runtime_error("Cannot register the Nodus canvas row");

    const auto product = packaged_file(folder, receipt);
    // The importer can locate the backend relative to the wrapper when both are in the product.
    const auto library = product.parent_path();
    GP_TuringProductAdoptionReport report{};
    char tool[1024]{}, source[4096]{};
    if (!load_packaged_tool(library,"compiled_table_map_state_step_llvm",tool,sizeof(tool)) &&
        !gp_turing_product_adopt_and_load(product.string().c_str(), NODUS_REPO_ROOT, library.string().c_str(),
                                          &report, tool, sizeof(tool), source, sizeof(source)))
        throw std::runtime_error("Cannot adopt the placed map chip's compiled table");

    root.reset(nodus_headless_create());
    if (!root || !nodus_headless_set_scheduler_mode(root.get(), 1))
        throw std::runtime_error("Cannot start the placed map machine");
    const auto compiled = read_file(packaged_file(folder, topology));
    auto* house = (blueprint_machine || compute || rest_route || !walk_board.empty() ||
                   !tones.empty() || !socketed_boards.empty() || !sheet_motion.empty() || !programmer.board.empty() || !panel_order.board.empty()) ?
        add_canvas(root.get(), "House", empty_canvas) : root.get();
    house_canvas = house;
    if (!terrain_geometry_board.empty()) boot_terrain_fibers(house);
    if (!curtain_library.empty()) curtain_library = packaged_file(folder,curtain_library).string();
    boot_learning(house,folder);
    boot_tones(house,folder);
    BlueprintMachine::Endpoint producer;
    std::string desk_owner;
    if (blueprint_machine) {
        const auto& board=blueprint_machine->identity();
        desk_owner=board.substr(0,board.rfind('/'));
        add_canvas(house,desk_owner,empty_canvas,&producer);
    }
    boot_socketed_boards(house,folder,producer,desk_owner);
    boot_sheet_motion(house,folder);
    boot_printer_wifi(printer_wifi,house,folder,"Fabricator switch printer peer");
    boot_printer_wifi(paper_wifi,house,folder,"Fabricator switch office printer peer");
    boot_programmer(house,folder);
    boot_panel_order(house,folder);
    boot_generator_card(house,folder);
    if (rest_route) rest_route->boot(house,folder);
    BlueprintMachine::Endpoint compute_endpoint, matrix_endpoint;
    if (compute) {
        compute->fit_card=[this,&folder](const std::string& identity,NodusHeadlessGraph* canvas,int table) {
            return fit_timing_card(identity,canvas,table,folder,"dt");
        };
        compute->boot(house, folder, compute_endpoint);
    }
    boot_render_timing(folder);
    if (!video_matrix_board_.empty()) {
        if (!compute_endpoint.canvas) throw std::runtime_error("The video matrix needs its compute rack");
        auto* matrix = add_canvas(compute_endpoint.canvas,video_matrix_board_,empty_canvas,&matrix_endpoint);
        std::array<NodusHeadlessGraph*,VideoMatrix::max_sources> buffers{};
        std::array<int,VideoMatrix::max_sources> holders{}, rows{};
        for (int feed=0; feed<int(buffers.size()); ++feed) {
            if (video_feed_boards_[feed].empty()) continue;
            BlueprintMachine::Endpoint endpoint;
            buffers[feed] = add_canvas(matrix,video_feed_boards_[feed],empty_canvas,&endpoint);
            holders[feed] = endpoint.holder;
            rows[feed] = endpoint.row;
        }
        video_matrix_ = std::make_unique<VideoMatrix>();
        video_compute_ = compute_endpoint;
        video_mixer_ = matrix_endpoint;
        video_matrix_->boot(matrix,buffers,holders,rows,video_feed_slots_,!lab_tv_board_.empty());
        if (!lab_tv_board_.empty()) {
            BlueprintMachine::Endpoint tv;
            add_canvas(compute_endpoint.canvas,lab_tv_board_,empty_canvas,&tv);
            video_matrix_->attach_tv(compute_endpoint.canvas,matrix_endpoint.holder,matrix_endpoint.row,
                                     tv.canvas,tv.holder,tv.row);
            // The Lab TV's frames on a wire to the Phong board's Lab TV input.
            if (const auto* phong = compute ? compute->phong() : nullptr) {
                if (phong->canvas != compute_endpoint.canvas || phong->work_row < 0 ||
                    !nodus_headless_row_canvas(compute_endpoint.canvas,tv.holder,tv.row))
                    throw std::runtime_error("Cannot wire the Lab TV to the Phong board");
                slime_wire(compute_endpoint.canvas,{tv.holder,board_port(tv.row,video_matrix_->tv_output_contact()),
                    phong->table,board_port(phong->work_row,6+MapMachine::lab_tv_screen)},sizeof(VideoFrame),true,2);
            }
        }
        boot_slime(house,compute_endpoint,matrix_endpoint,folder);
    }
    if (compute && compute->light()) {
        if (!rest_route) throw std::runtime_error("Light's Ethernet board needs the placed RestRoute service");
        const auto* light = compute->light();
        rest_route->connect_board(house,compute_endpoint.canvas,light->table,board_port(light->row,2),
                                  board_port(light->row,3),compute->light_ethernet);
    }
    canvas = add_canvas(house, machine, compiled, &walk_endpoint);
    if (!canvas || nodus_headless_get_module_count(canvas) != static_cast<int>(places.size()) ||
        nodus_headless_get_edge_count(canvas) != static_cast<int>(crossings.size()))
        throw std::runtime_error("Compiled canvas does not match the map machine's traversal graph");
    table = add_table(canvas, chip);
    const auto class_text = read_file(packaged_file(folder, schema));
    if (table < 0 || !nodus_headless_set_module_class(canvas, table, class_text.c_str()) ||
        nodus_headless_bind_plugin_tool(canvas, table, tool) < 0)
        throw std::runtime_error("Cannot bind MapState to its compiled chip");
    auto* sources = field("sources", crossings.size());
    auto* targets = field("targets", crossings.size());
    auto* relationships = field("relationships", crossings.size());
    for (std::size_t i = 0; i < places.size(); ++i)
        nodus_headless_set_module_empty_input(canvas, static_cast<int>(i), 1);
    for (std::size_t i = 0; i < crossings.size(); ++i) {
        GP_CanvasEdgeDesc edge{};
        int type = 0;
        const auto& crossing = crossings[i];
        if (!nodus_headless_get_edge(canvas, static_cast<int>(i), &edge, &type) ||
            edge.a_module != place(crossing.from) || edge.b_module != place(crossing.to))
            throw std::runtime_error("Compiler-emitted traversal differs from " + crossing.name);
        sources[i] = edge.a_module;
        targets[i] = edge.b_module;
        relationships[i] = static_cast<int64_t>(i);
    }
    *field("edge_count") = static_cast<int64_t>(crossings.size());
    *field("node_count") = static_cast<int64_t>(places.size());
    for (const auto& [path, column] : reads) (void)field(column.c_str());
    boot_estate_backbone(house,folder);
    boot_house_power(house);
    boot_plant(house,folder);
    boot_energy_controller(house,folder);
    boot_heavens(house,folder);
    boot_irrigation(house);
    boot_pond(house,folder);
    if (blueprint_machine) {
        BlueprintMachine::Endpoint video;
        if (!blueprint_video_board.empty())
            add_canvas(house, blueprint_video_board.substr(0, blueprint_video_board.rfind('/')), empty_canvas, &video);
        BlueprintMachine::Endpoint buffer;
        if (!blueprint_video_buffer.empty()) {
            if (!video.canvas || !blueprint_video_buffer.starts_with(
                    blueprint_video_board.substr(0,blueprint_video_board.rfind('/')+1)))
                throw std::runtime_error("The video buffer needs its projector seat");
            add_canvas(video.canvas,blueprint_video_buffer,empty_canvas,&buffer);
        }
        blueprint_machine->boot(root.get(), house, producer, walk_endpoint, folder, video, blueprint_video_board,
                                buffer, blueprint_video_slots);
        if (room_timing_) {
            boot_room_timing(house,walk_endpoint,folder);
            boot_desk_timing(house,producer);
        }
        if (video_matrix_ && video.canvas) {
            const auto projector_out =
                BlueprintMachine::wire_live_projector(house,compute_endpoint,matrix_endpoint,video,*video_matrix_);
            // The projector's frames on a wire across the house to the Phong board's projector input.
            const auto* phong = compute ? compute->phong() : nullptr;
            if (phong && (phong->canvas != compute_endpoint.canvas || phong->work_row < 0))
                throw std::runtime_error("Cannot wire the projector to the Phong board");
            if (phong) direct_wire(house,video.holder,board_port(video.row,projector_out),compute_endpoint.canvas,
                phong->table,board_port(phong->work_row,6+MapMachine::projector_screen),
                {int32_t(sizeof(VideoFrame)),2,2,-1,2,0,0},"projector_screen");
        }
        if (!filter_board.empty()) {
            BlueprintMachine::Endpoint camera, filter;
            add_canvas(house, camera_board.substr(0, camera_board.rfind('/')), empty_canvas, &camera);
            add_canvas(house, filter_board.substr(0, filter_board.rfind('/')), empty_canvas, &filter);
            view_rack = std::make_unique<ViewRack>();
            view_rack->attach_video_matrix(video_matrix_ != nullptr);
            const auto* phong = compute ? compute->phong() : nullptr;
            view_rack->boot(root.get(), house, producer, walk_endpoint, camera, filter, folder, camera_board, filter_board,
                            compute_endpoint, phong ? phong->table : -1, phong ? phong->scene_row : -1, view_fibers);
            if (room_timing_) {
                std::vector<std::string> names;
                for (const auto& room:places) names.push_back(room.name);
                view_rack->wire_room_proximity(room_timing_->clock_owner,board_port(room_timing_->clock_row,2),names);
            }
        }
        // Boot only wires. The map, geometry and slide cross the Blueprint fiber on the
        // house's own frame ticks; frame() accepts them the frame they have arrived.
    }
    if (!resident_rack.resident_board.empty()) boot_resident_rack(house,walk_endpoint.holder,walk_endpoint.row,folder);
    if (!hal.board.empty()) boot_hal(house);
    if (video_matrix_ && video_matrix_->sources() > VideoMatrix::map_console_feed)
        BlueprintMachine::wire_map_console(house,walk_endpoint,compute_endpoint,matrix_endpoint,*video_matrix_);
    boot_ground(house);
    boot_edit_asker(house);
    boot_control_desk(house);
    reset();
    if (!blueprint_machine) seed_occupants();
}

bool MapMachine::property_received() const { return !blueprint_machine || blueprint_received; }

// The frame the Blueprint fiber has delivered the property: its map, spawn points and occupants.
void MapMachine::receive_blueprint() {
    if (property_received() || !blueprint_machine->delivered()) return;
    if (blueprint_machine->map_identity() != blueprint_map)
        throw std::runtime_error("Blueprint fiber is serving a different map from the Walk / Collide topology");
    occupant_spawns.clear();
    for (const auto& actor : blueprint_machine->spawns()) {
        occupant_spawns.push_back({actor.identity, actor.room, actor.eye, actor.local});
        if (actor.local) spawn = actor.room;
    }
    blueprint_received = true;
    reset();
    seed_occupants();
}

void MapMachine::seed_occupants() {
    if (occupant_capacity) {
        if (identity_bytes < 2 || occupant_spawns.size() > occupant_capacity || monitor_floors < 1 ||
            panel_tool != "nodus.studio.map_console")
            throw std::runtime_error("Invalid house occupant capacity");
        (void)field("occupant_flags", occupant_capacity);
        *field("occupant_selected") = -1;
        for (const auto& actor : occupant_spawns) {
            const auto feet = actor.eye - Vec{0, WalkWorld::eye_height, 0};
            if (!update_occupant(actor.identity, feet, actor.room))
                throw std::runtime_error("Cannot seed MapState occupant " + actor.identity);
            if (actor.local) {
                if (!player.empty()) throw std::runtime_error("Two occupants claim the local walking controls");
                player = actor.identity;
            }
        }
        const auto local = occupant_slot(player);
        if (local < 0) throw std::runtime_error("No local player in the house's MapState");
        *field("occupant_selected") = local;
        *field("monitor_floor") = -1;
        *field("monitor_floors") = monitor_floors;
        panel_registered = tool_registry_global().register_tool({panel_tool, "Map console controls", ToolCaps::None, {}, [local] {
            return std::unique_ptr<ITool, std::function<void(ITool*)>>(
                new MapConsoleTool(local), [](ITool* firmware) { delete firmware; });
        }});
        const int panel_row = panel_registered ? nodus_headless_bind_plugin_tool(canvas, table, panel_tool.c_str()) : -1;
        if (panel_row < 0)
            throw std::runtime_error("Cannot boot the map console front-panel board");
        for (int pin = 0; pin < static_cast<int>(map_console_pins.size()); ++pin)
            wire_control_input(canvas,table,panel_row,pin,map_console_pins[pin],sizeof(int64_t));
        occupant_spawns.clear();
    }
}

namespace {
void resident_wire(NodusHeadlessGraph* graph, const GP_CanvasEdgeDesc& pins, int32_t bytes, bool tensor = false) {
    const auto edge = nodus_headless_add_edge(graph,&pins,0);
    const NodusHeadlessFifoConfig fifo{bytes,4,0,tensor ? nodus_headless_abstract_tensor_type_id() : -1,
                                     2,tensor ? 16 : 0,0};
    if (edge < 0 || !nodus_headless_configure_edge_fifo(graph,edge,&fifo))
        throw std::runtime_error("Cannot connect the Resident fiber FIFO " +
            std::to_string(pins.a_module) + "/" + std::to_string(pins.a_contact_idx) + " -> " +
            std::to_string(pins.b_module) + "/" + std::to_string(pins.b_contact_idx) +
            " (" + std::to_string(bytes) + " bytes)");
}

int resident_contact(NodusHeadlessGraph* graph, const char* name, bool input) {
    const auto contact = nodus_headless_declare_canvas_port(graph,name,input,1);
    if (contact < 0) throw std::runtime_error(std::string("Cannot add Resident contact ")+name);
    return contact;
}
}

namespace {
constexpr char hal_frame_tool[]="nodus.studio.hal.frame";
constexpr char hal_bus_tool[]="nodus.studio.hal.receiver";
constexpr std::array hal_keys{"video","control","geometry","ethernet","fiber","clear","mode"};
constexpr std::array hal_ports{"hal_video","hal_control","hal_geometry","hal_ethernet","hal_fiber"};
class HalFrameTool final : public ITool {
public:
    using Run=std::function<void(ToolStackContext&)>;
    HalFrameTool(bool receiver,Run run):receiver_(receiver),run_(std::move(run)) {}
    const char* id_cstr() const noexcept override { return receiver_?hal_bus_tool:hal_frame_tool; }
    const char* name_cstr() const noexcept override { return receiver_?"HAL NN input":"Frame multiplexer"; }
    void initialize(const ToolInitContext&) override {}
    void shutdown() override {}
    void tick(double,HostAPI&) override {}
    void render(RenderContext&) override {}
    int32_t row_port_count() const override { return receiver_?1:8; }
    ToolRowPort row_port(int32_t pin) const override {
        if (pin==7) return {ToolPortKind::Argument,7.f,.5f,"LED pins",sizeof(MapMachine::HalLampPins)};
        const bool bus=receiver_ || pin==6;
        return {pin==6?ToolPortKind::Return:ToolPortKind::Argument,float(pin),.5f,
                bus?"DB25":pin?hal_ports[pin-1]:"Keys",uint32_t(bus?sizeof(MapMachine::HalPacket):
                    pin?sizeof(MapMachine::HalSource):sizeof(int64_t))};
    }
    void execute_stack(ToolStackContext& ctx) override {
        if (ctx.row_ports) { run_(ctx); ctx.succeeded=true; }
    }
private:
    bool receiver_;
    Run run_;
};
}

void MapMachine::boot_hal(NodusHeadlessGraph* house) {
    const auto mount=[&](bool receiver,const std::string& board,HalFrameTool::Run run) {
        const auto* id=receiver?hal_bus_tool:hal_frame_tool;
        if (!tool_registry_global().register_tool({id,receiver?"HAL NN receiver":"HAL source panel",ToolCaps::None,{},
                [receiver,run] { return ToolRegistry::Factory::result_type(new HalFrameTool(receiver,run),
                    [](ITool* tool){delete tool;}); }})) throw std::runtime_error("Cannot register HAL board");
        tone_tools.emplace_back(id);
        const int module=add_table(house,board);
        const int row=nodus_headless_bind_plugin_tool(house,module,id);
        if (row<0 || !nodus_headless_set_module_empty_input(house,module,1))
            throw std::runtime_error("Cannot mount "+board);
        return std::pair{module,row};
    };
    const auto [sender,mux]=mount(false,hal.board,[this](ToolStackContext& ctx) {
        const auto& ports=*ctx.row_ports;
        std::size_t got{};
        HalLampPins lamp{};
        while (ports.consume(ports.host,7,&lamp,sizeof(lamp),&got)) {
            if (!hal.powered || got!=sizeof(lamp) || lamp.key<0 || lamp.key>=int(hal.pins.size())) continue;
            if (!std::ranges::all_of(lamp.values,[](double v){return std::isfinite(v);})) continue;
            const auto mode=hal.led.find(hal_keys[lamp.key]);
            if (mode==hal.led.end()) continue;
            for (int i=0;i<3;++i) lamp.values[i]=std::clamp(lamp.values[i],0.,i==0 && mode->second=="hsl"?360.:1.);
            hal.pins[lamp.key]=lamp.values;
        }
        int64_t key{};
        while (ports.consume(ports.host,0,&key,sizeof(key),&got)) {
            if (!hal.powered || got!=sizeof(key) || key<0 || key>6) continue;
            if (key==6) hal.enabled=!hal.enabled && hal.connected;
            else if (key==5) { hal.order.clear(); hal.latest={}; hal.enabled=false; }
            else if (std::erase(hal.order,int(key))==0) hal.order.push_back(int(key));
            ++hal.revision;
            hal.received={};
            hal.dirty=true;
        }
        for (int i=0;i<5;++i) {
            HalSource frame{};
            while (ports.consume(ports.host,1+i,&frame,sizeof(frame),&got)) {
                if (got!=sizeof(frame) || !hal.powered || !frame.sequence ||
                    !std::ranges::all_of(frame.values,[](double v){return std::isfinite(v);})) continue;
                frame.channel=i;
                hal.latest[i]=frame;
                if (std::ranges::find(hal.order,i)!=hal.order.end()) hal.dirty=true;
            }
        }
        if (!hal.dirty || !hal.connected || !hal.powered || hal.order.empty() ||
            !ports.can_publish(ports.host,6,1)) return;
        HalPacket packet{hal.revision};
        for (const auto i:hal.order) {
            if (!hal.latest[i].sequence) return;
            packet.frames[packet.count++]=hal.latest[i];
        }
        if (ports.publish(ports.host,6,&packet,sizeof(packet))) hal.dirty=false;
    });
    wire_control_input(house,sender,mux,7,"hal_led_pins",sizeof(HalLampPins));
    wire_control_input(house,sender,mux,0,"hal_keys",sizeof(int64_t));
    for (int i=0;i<5;++i) wire_control_input(house,sender,mux,1+i,hal_ports[i],sizeof(HalSource));
    const auto [target,rx]=mount(true,resident_rack.resident_board+".nn_input",[this](ToolStackContext& ctx) {
        const auto& ports=*ctx.row_ports;
        HalPacket packet{};
        std::size_t got{};
        while (ports.consume(ports.host,0,&packet,sizeof(packet),&got))
            if (hal.powered && hal.connected && got==sizeof(packet) && packet.revision==hal.revision)
                hal.received=packet;
    });
    auto& link=resident_rack.cables.at("hal_nn");
    link.contacts={sender,board_port(mux,6),target,board_port(rx)};
    link.bytes=sizeof(HalPacket);
    resident_wire(house,link.contacts,link.bytes);
}

bool MapMachine::hal_tensor(std::string_view source,uint64_t handle,std::string_view path) {
    // Like the Phong spool, resolve the destination on the placed card. Optical
    // sources enter their own FIFOs directly and never require a local port.
    const auto it=std::ranges::find(hal_keys,source);
    if (!hal.powered || it>=hal_keys.begin()+hal_ports.size()) return false;
    if (source=="ethernet") {
        if (!rest_route || path!="/frames" || !hal.local) return false;
        const auto route=rest_route->query(hal.nic,hal.address,hal.port);
        if (!route || (*route)[1]!=hal.local) return false;
    } else if (!path.empty()) return false;
    NodusTensorDesc desc{};
    HalSource frame{};
    if (nodus_tensor_describe(handle,&desc)!=NODUS_OK || desc.dtype!=NODUS_DTYPE_F64 ||
        desc.rank!=1 || desc.shape[0]!=frame.values.size() ||
        nodus_tensor_read(handle,0,frame.values.data(),sizeof(frame.values))!=sizeof(frame.values)) return false;
    frame.width=3;
    frame.height=2;
    return hal_input(int(it-hal_keys.begin()),frame);
}

bool MapMachine::hal_input(int channel, HalSource frame) {
    if (hal.board.empty() || !house_canvas || channel<0 || channel>=5) return false;
    frame.channel=channel;
    if (!frame.sequence) frame.sequence=++hal.serial;
    return nodus_headless_canvas_port_publish(house_canvas,hal_ports[channel],&frame,sizeof(frame));
}

bool MapMachine::hal_active(std::string_view key) const {
    if (!hal.powered) return false;
    if (key=="mode") return hal.enabled;
    return std::ranges::any_of(hal.order,[&](int i){return hal_keys[i]==key;});
}

std::string MapMachine::hal_status() const {
    if (!hal.powered) return "HAL panel unpowered";
    if (!hal.connected) return "HAL DB-25 unplugged";
    if (!hal.socket || !installed_panel_boards()[*hal.socket]) return "HAL NN socket empty";
    std::string result=hal.enabled?"HAL NN":"HAL manual";
    for (auto i:hal.order) result+=" | "+std::string(hal_keys[i])+(hal.latest[i].sequence?"":" (waiting)");
    return result+" | "+std::to_string(hal.replies)+" NN replies";
}

std::array<double,3> MapMachine::hal_rgb(std::string_view key) const {
    if (!hal_active(key)) return {};
    const auto it=hal.led.find(key);
    if (it==hal.led.end()) return {};
    const auto index=std::ranges::find(hal_keys,key)-hal_keys.begin();
    if (index==hal_keys.size()) return {};
    if (it->second=="rgb") return hal.pins[index];
    const auto [h,s,l]=hal.pins[index];
    auto component=[&](int n) {
        const double k=std::fmod(n+h/30.,12.);
        return l-s*std::min(l,1.-l)*std::clamp(std::min(k-3.,9.-k),-1.,1.);
    };
    return {component(0),component(8),component(4)};
}

void MapMachine::verify_hal(std::ostream& report) {
    auto check=[&](bool success,std::string_view step) {
        if (!success) throw std::runtime_error(std::string(step)+" failed. "+hal_status());
        report<<step<<std::endl;
    };
    auto tick=[&] { for (int i=0;i<4;++i) idle(.016); };
    tick();
    check(hal.powered && hal.policy.graph && hal.socket && installed_panel_boards()[*hal.socket],
          "Powered HAL single-chip carrier and compiled policy");
    auto press=[&](std::string_view key) {
        if (learning_control("hal."+std::string(key))!="HAL key sent") throw std::runtime_error("HAL input refused");
        tick();
    };
    press("fiber");
    press("ethernet");
    const auto ethernet=tensor(NODUS_DTYPE_F64,std::array{4.,5.,6.,0.,0.,0.});
    const auto fiber=tensor(NODUS_DTYPE_F64,std::array{1.,2.,3.,0.,0.,0.});
    const bool delivered=!hal_tensor("ethernet",ethernet,"/wrong") &&
        hal_tensor("ethernet",ethernet,"/frames") && hal_tensor("fiber",fiber);
    nodus_tensor_destroy(ethernet);
    nodus_tensor_destroy(fiber);
    check(delivered,"Published tensor samples through RestRoute /frames and direct fiber");
    tick();
    check(hal.received.count==2 && hal.received.frames[0].channel==4 &&
          hal.received.frames[1].channel==3 && hal_rgb("fiber")[2]>.9 && hal_rgb("ethernet")[0]>.9,
          "DB-25 delivered fiber before Ethernet with RGB and HSL lamps active");
    HalLampPins lamp{3,{240.,1.,.5}};
    check(nodus_headless_canvas_port_publish(house_canvas,"hal_led_pins",&lamp,sizeof(lamp)),
          "Published hue, saturation and lightness on the panel pins");
    tick();
    check(hal_rgb("ethernet")[2]>.99 && hal_rgb("ethernet")[0]<.01,"Ethernet lamp changed to blue");
    check(ai_walk_sequence!=nullptr,"Walk / Collide AI receiver is installed");
    const auto previous=*ai_walk_sequence;
    press("mode");
    tick();
    check(*ai_walk_sequence!=previous,"Walk / Collide consumed the NN controller order");
    check(hal.enabled && hal.replies && hal.motions &&
          std::equal(hal.policy.x.begin(),hal.policy.x.begin()+6,std::array{1.,2.,3.,4.,5.,6.}.begin()),
          "Ordered inputs ran through the NN and published to the controller receiver");
    const auto& link=resident_rack.cables.at("hal_nn");
    const auto plug=std::ranges::find_if(resident_rack.plugs,[](const auto& p){return p.second=="hal_nn";});
    auto edge=[&] {return gp_canvas_find_edge(nodus_headless_canvas_context(resident_rack.housing),&link.contacts);};
    check(plug!=resident_rack.plugs.end() && edge()>=0 && use_inventory_part(plug->first)==1 &&
          edge()<0 && !hal.enabled && !hal.connected,"Removing DB-25 removed the FIFO and dropped NN control");
    check(use_inventory_part(plug->first)==2 && edge()>=0 && hal.connected,"Reseated DB-25 restored the FIFO");
    press("clear");
    check(hal.order.empty() && !hal.enabled && !hal_active("fiber"),"Clear released all inputs and lamps");
    const auto socket=*hal.socket;
    const auto removed=use_inventory_part(socket);
    report<<"Socket removal result "<<removed<<std::endl;
    check(!installed_panel_boards()[socket],"Open socket released the NN chip");
    press("mode");
    check(!hal.enabled,"Empty socket inhibited NN takeover");
    check(equip_inventory_item(socket),"Equipped loose NN chip");
    use_inventory_part(socket);
    check(installed_panel_boards()[socket]==socket+1,"Reinstalled NN chip");
    press("geometry");
    tick();
    check(hal.received.count==1 && hal.received.frames[0].height>0,"Received house geometry");
    press("clear");
    check(house_power_!=nullptr,"House power available");
    auto& power=*house_power_;
    using Supply=HousePower::Supply;
    check(std::ranges::any_of(power.feeders(),&HousePower::Feeder::switched),"Transfer switch carries a supply line");
    for (const auto& feeder:power.feeders()) {
        if (!feeder.switched) {
            check(feeder.source==Supply::utility && !feeder.panel.empty() &&
                  std::ranges::any_of(power.branches(),[&](const auto& b){return b.feeder==feeder.id && b.volts>1.;}),
                  feeder.label+" energized from its own transformer");
            continue;
        }
        const auto& id=feeder.id;
        const auto original=feeder.source;
        const auto before=power.branches();
        power.select_supply(id,Supply::off);
        size_t count{};
        for (size_t i=0;i<before.size();++i) {
            const auto& branch=power.branches()[i];
            if (branch.feeder==id) ++count;
            if (before[i].closed!=branch.closed || before[i].tripped!=branch.tripped ||
                (branch.feeder==id ? branch.volts!=0. : (before[i].volts>1.)!=(branch.volts>1.)))
                throw std::runtime_error("Feeder isolation mismatch: "+branch.id);
        }
        check(count>0,feeder.label+" isolated only its own circuits");
        for (const auto source:{Supply::utility,Supply::battery}) {
            power.select_supply(id,source);
            check(std::ranges::all_of(power.branches(),[&](const auto& branch){
                return branch.feeder!=id || !branch.closed || branch.tripped || branch.volts>1.;
            }),feeder.label+" on "+power.supply_label(id));
        }
        power.select_supply(id,original);
    }
    report<<hal_status()<<std::endl;
}

void MapMachine::feed_hal() {
    if (!hal.policy.graph || !hal.socket || !house_canvas) return;
    const auto powered=[&](const std::string& board) {
        return !house_power_ || house_power_->rack_volts(board.substr(0,board.rfind('/'))).value_or(0.)>1.;
    };
    hal.powered=powered(hal.board) && powered(resident_rack.resident_board);
    if (!hal.powered || !hal.connected || !installed_panel_boards()[*hal.socket]) {
        if (hal.enabled) ++hal.revision;
        hal.enabled=false;
        hal.received={};
        if (!hal.powered) {hal.latest={};hal.order.clear();}
        return;
    }
    if (hal_active("geometry") && hal.geometry && hal.geometry->size()>=6 && !hal.latest[2].sequence) {
        HalSource geometry{};
        geometry.resource=hal.geometry_id;
        geometry.width=6;
        geometry.height=uint32_t(hal.geometry->size()/6);
        std::copy_n(hal.geometry->begin(),6,geometry.values.begin());
        hal_input(2,geometry);
    }
    auto& policy=hal.policy;
    if (!hal.enabled || policy.pending || !hal.received.count || hal.received.revision!=hal.revision) return;
    // The reference product accepts two triples. Keep the complete ordered packet
    // on the bus and share its six scalar input lanes across the selected sources.
    std::size_t lane{};
    for (int i=0;i<hal.received.count;++i) {
        const auto& source=hal.received.frames[i];
        const int n=6/hal.received.count+(i<6%hal.received.count);
        std::copy_n(source.values.begin(),n,policy.x.begin()+lane);
        lane+=n;
    }
    hal.submitted=hal.received.revision;
    hal.received={};
    policy.enabled=false;
    feed_learning(policy);
}

void MapMachine::receive_hal() {
    auto& policy=hal.policy;
    if (!policy.pending) return;
    receive_learning(policy);
    if (policy.pending || !hal.powered || !hal.connected || !hal.enabled || hal.submitted!=hal.revision) return;
    ++hal.replies;
    if (!canvas || !ai_walk_sequence || !has_ai_receivers() || (!inventory_items || !hal.socket ||
        !installed_panel_boards()[*hal.socket]) || (ai_receivers_swapped && player_frozen())) return;
    const auto& prediction=policy.prediction;
    if (!std::isfinite(prediction[0]) || !std::isfinite(prediction[1])) return;
    const double length=std::max(1.,std::hypot(prediction[0],prediction[1]));
    WalkCommand motion{WalkOperation::walk,{1./120.,prediction[0]/length,prediction[1]/length,0.}};
    if (nodus_headless_canvas_port_publish(canvas,ai_motion_port,&motion,sizeof(motion))) ++hal.motions;
}

void MapMachine::boot_resident_rack(NodusHeadlessGraph* house, int map_holder, int map_row,
                                    const std::filesystem::path& folder) {
    auto& rack = resident_rack;
    rack.housing = house;
    const auto cable = [&](const char* name,const GP_CanvasEdgeDesc& pins,int32_t bytes,bool tensor = false) {
        if (const auto found = rack.cables.find(name); found != rack.cables.end()) {
            found->second.contacts = pins;
            found->second.bytes = bytes;
            found->second.tensor = tensor;
        }
        resident_wire(house,pins,bytes,tensor);
    };
    BlueprintMachine::Endpoint resident, projector;
    rack.graph = add_canvas(house,rack.resident_board,empty_canvas,&resident);
    auto* avatar = add_canvas(house,rack.projector_board,empty_canvas,&projector);
    rack.registered = tool_registry_global().register_tool({avatar_projector_tool,"Avatar Projector",ToolCaps::None,{},[this] {
        return ToolRegistry::Factory::result_type(
            new AvatarProjectorTool([this](const auto& pose){ project_resident(pose); }),[](ITool* tool){ delete tool; });
    }});
    const auto display = add_table(avatar,"Avatar Projector board");
    const auto chip = display < 0 ? -1 : nodus_headless_bind_plugin_tool(avatar,display,avatar_projector_tool);
    if (!rack.registered || chip < 0) throw std::runtime_error("Cannot mount the Avatar Projector board");
    const auto pose = resident_contact(avatar,"pose",true);
    resident_wire(avatar,{nodus_headless_canvas_root_module(avatar),pose,display,board_port(chip)},
                  sizeof(WalkCollideTool::Receipt));

    const auto local_order = resident_contact(rack.graph,"local_order",true);
    const auto order = resident_contact(rack.graph,"order",false);
    const auto reply = resident_contact(rack.graph,"receipt",true);
    const auto local_reply = resident_contact(rack.graph,"local_receipt",false);
    const auto boundary = nodus_headless_canvas_root_module(rack.graph);
    resident_wire(rack.graph,{boundary,local_order,boundary,order},sizeof(WalkCollideTool::Order));
    resident_wire(rack.graph,{boundary,reply,boundary,local_reply},sizeof(WalkCollideTool::Receipt));
    if (!nodus_headless_row_canvas(house,map_holder,map_row) ||
        !nodus_headless_row_canvas(house,resident.holder,resident.row) ||
        !nodus_headless_row_canvas(house,projector.holder,projector.row))
        throw std::runtime_error("Cannot expose the Resident rack contacts");
    // The order, receipt and avatar cables go straight to Walk / Collide once its board is mounted (wire_resident_walk).
    rack.resident_holder = resident.holder;
    rack.resident_row = resident.row;
    rack.projector_holder = projector.holder;
    rack.projector_row = projector.row;
    if (rack.service_board.empty()) return;
    if (!rest_route) throw std::runtime_error("The SpeakToMe Bridge needs its RestRoute card");

    BlueprintMachine::Endpoint bridge;
    auto* service = add_canvas(house,rack.service_board,empty_canvas,&bridge);
    rack.bridge_registered = tool_registry_global().register_tool({bridge_io_tool,"SpeakToMe Bridge I/O",
        ToolCaps::None,{},[ip=rack.bridge_ip,port=rack.bridge_port] {
            return ToolRegistry::Factory::result_type(new SpeakToMeBridgeIo(ip,port),[](ITool* tool){delete tool;});
        }});
    if (!tool_registry_global().find("flow_end"))
        rack.end_registered = tool_registry_global().register_tool({"flow_end","Flow End",ToolCaps::None,{},[] {
            return ToolRegistry::Factory::result_type(new nodus_flow::FlowRow<ToolFlow::End>("flow_end","Flow End"),
                                                       [](ITool* tool){delete tool;});
        }});
    const auto service_table = add_table(service,"SpeakToMe service board");
    const auto schema = read_file(packaged_file(folder,rack.service_schema));
    rack.service_tool = load_board_row(packaged_file(folder,rack.service_descriptor),rack.service_board);
    if (!rack.bridge_registered || service_table < 0 ||
        !nodus_headless_set_module_class(service,service_table,schema.c_str()))
        throw std::runtime_error("Cannot mount the SpeakToMe service board");
    const auto io = nodus_headless_bind_plugin_tool(service,service_table,bridge_io_tool);
    if (io < 0 || nodus_headless_bind_plugin_tool(service,service_table,rack.service_tool.c_str()) < 0 ||
        nodus_headless_bind_plugin_tool(service,service_table,"flow_end") < 0 ||
        !nodus_headless_set_module_exec_mode(service,service_table,3))
        throw std::runtime_error("Cannot run the SpeakToMe service board in Free mode");

    const auto local_service = resident_contact(rack.graph,"local_service_request",true);
    const auto service_out = resident_contact(rack.graph,"service_request",false);
    const auto service_in = resident_contact(rack.graph,"service_response",true);
    const auto local_response = resident_contact(rack.graph,"local_service_response",false);
    resident_wire(rack.graph,{boundary,local_service,boundary,service_out},sizeof(uint64_t),true);
    resident_wire(rack.graph,{boundary,service_in,boundary,local_response},sizeof(uint64_t),true);
    const auto request = resident_contact(service,"request",true);
    const auto response = resident_contact(service,"response",false);
    const auto route_order = resident_contact(service,"route_request",false);
    const auto route_reply = resident_contact(service,"route_reply",true);
    const auto service_boundary = nodus_headless_canvas_root_module(service);
    resident_wire(service,{service_boundary,request,service_table,board_port(io,0)},sizeof(uint64_t),true);
    resident_wire(service,{service_table,board_port(io,1),service_boundary,response},sizeof(uint64_t),true);
    resident_wire(service,{service_table,board_port(io,2),service_boundary,route_order},sizeof(RestOrder));
    resident_wire(service,{service_boundary,route_reply,service_table,board_port(io,3)},sizeof(RestOrder));
    if (!nodus_headless_row_canvas(house,resident.holder,resident.row) ||
        !nodus_headless_row_canvas(house,bridge.holder,bridge.row))
        throw std::runtime_error("Cannot expose the SpeakToMe Bridge contacts");
    cable("resident_service_request",{resident.holder,board_port(resident.row,5),bridge.holder,board_port(bridge.row,0)},
                  sizeof(uint64_t),true);
    cable("resident_service_response",{bridge.holder,board_port(bridge.row,1),resident.holder,board_port(resident.row,6)},
                  sizeof(uint64_t),true);
    rest_route->connect_card(house,bridge,rack.bridge_card,2,3);
}

void MapMachine::seat_resident_cable(std::string_view name, bool seated) {
    if (name=="hal_nn") {
        hal.connected=seated;
        ++hal.revision;
        hal.received={};
        hal.dirty=true;
        if (!seated) hal.enabled=false;
    }
    auto& cable = resident_rack.cables.find(name)->second;
    auto* graph = resident_rack.housing;
    cable.seated = seated;
    if (cable.wire >= 0) {
        if (direct_wire_seated(graph,cable.wire) != seated) seat_direct_wire(graph,cable.wire,seated,std::string(name));
        return;
    }
    const auto edge = gp_canvas_find_edge(nodus_headless_canvas_context(graph),&cable.contacts);
    if (seated && edge < 0) resident_wire(graph,cable.contacts,cable.bytes,cable.tensor);
    if (seated || edge < 0) return;
    if (cable.tensor) {
        uint64_t handle{};
        std::size_t size{};
        while (nodus_headless_consume_edge_token(graph,edge,&handle,sizeof(handle),&size))
            if (size == sizeof(handle) && handle) nodus_tensor_destroy(handle);
    }
    if (!nodus_headless_remove_edge(graph,edge)) throw std::runtime_error("Cannot remove the unplugged Resident fiber FIFO");
}

void MapMachine::wire_resident_walk(int row) {
    auto& rack = resident_rack;
    auto* house = rack.housing;
    const auto lay = [&](const std::string& name,NodusHeadlessGraph* from,int from_module,int from_contact,
                         NodusHeadlessGraph* to,int to_module,int to_contact,int32_t bytes) {
        const auto wire = direct_wire(from,from_module,from_contact,to,to_module,to_contact,{bytes,4,0,-1,2,0,0},name);
        const auto found = rack.cables.find(name);
        if (found == rack.cables.end()) return;
        found->second.wire = wire;
        found->second.bytes = bytes;
        if (!found->second.seated) seat_direct_wire(house,wire,false,name);
    };
    lay("resident_order",house,rack.resident_holder,board_port(rack.resident_row,1),canvas,walk_table,board_port(row,0),
        sizeof(WalkCollideTool::Order));
    lay("resident_receipt",canvas,walk_table,board_port(row,1),house,rack.resident_holder,board_port(rack.resident_row,2),
        sizeof(WalkCollideTool::Receipt));
    lay("resident_avatar",canvas,walk_table,board_port(row,2),house,rack.projector_holder,
        board_port(rack.projector_row,0),sizeof(WalkCollideTool::Receipt));
}

bool MapMachine::resident_submit(const WalkCommand& command) {
    if (!resident_installed()) return false;
    WalkCollideTool::Order order{resident_rack.sequence+1,static_cast<double>(command.operation)};
    std::copy(command.parameters.begin(),command.parameters.end(),order.begin()+2);
    if (!nodus_headless_canvas_port_publish(resident_rack.graph,"local_order",&order,sizeof(order))) return false;
    resident_rack.sequence = order[0];
    return true;
}

std::optional<std::array<double,8>> MapMachine::resident_receipt() {
    WalkCollideTool::Receipt result{};
    std::size_t size{};
    if (!resident_installed() ||
        !nodus_headless_canvas_port_consume(resident_rack.graph,"local_receipt",&result,sizeof(result),&size))
        return std::exchange(ai_resident_receipt,std::nullopt);
    if (size != sizeof(result)) throw std::runtime_error("Invalid Resident receipt");
    return result;
}

bool MapMachine::resident_service_submit(std::string_view request) {
    if (!resident_installed() || resident_rack.service_tool.empty() || request.size() > bridge_request_bytes) return false;
    std::array<char,bridge_request_bytes> packet{};
    std::copy(request.begin(),request.end(),packet.begin());
    const auto handle = tensor(NODUS_DTYPE_U8,packet);
    if (nodus_headless_canvas_port_publish(resident_rack.graph,"local_service_request",&handle,sizeof(handle)))
        return true;
    nodus_tensor_destroy(handle);
    return false;
}

std::optional<std::string> MapMachine::resident_service_reply() {
    uint64_t handle{};
    std::size_t size{};
    if (!resident_installed() || resident_rack.service_tool.empty() ||
        !nodus_headless_canvas_port_consume(resident_rack.graph,"local_service_response",&handle,sizeof(handle),&size))
        return std::nullopt;
    std::vector<char> packet(bridge_reply_bytes);
    const auto received = size == sizeof(handle) && handle &&
        nodus_tensor_read(handle,0,packet.data(),packet.size()) == static_cast<int64_t>(packet.size());
    if (handle) nodus_tensor_destroy(handle);
    if (!received) throw std::runtime_error("Invalid SpeakToMe Bridge reply tensor");
    return std::string(packet.begin(),std::find(packet.begin(),packet.end(),'\0'));
}

WalkCollideTool::Receipt MapMachine::run_resident(const WalkCollideTool::Order& order) {
    const auto slot = occupant_slot("Resident");
    if (slot < 0 || !walk_world) return {order[0],-3.};
    const auto count = occupant_capacity;
    const auto flags = field("occupant_flags",count)[slot];
    auto& room = field("occupant_room",count)[slot];
    auto* stored_feet = occupant_feet()+3*slot;
    const Vec feet{stored_feet[0],stored_feet[1],stored_feet[2]};
    auto& actor = resident_rack.actor;
    const auto delta = feet-(actor.position-Vec{0,actor.height(),0});
    if (dot(delta,delta) > 1e-12 || order[0] == 0.) {
        actor = {};
        actor.position = feet+Vec{0,actor.height(),0};
        actor.yaw = walk_world->yaw;
    }
    int result = -2;
    WalkCommand command{};
    std::copy(order.begin()+2,order.end(),command.parameters.begin());
    auto& p = command.parameters;
    const double op = order[1];
    const bool allowed = !(flags & (MapOccupant::frozen | MapOccupant::banned));
    if (allowed && std::all_of(p.begin(),p.end(),[](double value) { return std::isfinite(value); })) {
        if (op == 0.) result = 0; // Read the authoritative pose without advancing it.
        else if (op == static_cast<double>(WalkOperation::look) && std::abs(p[0]) <= 8192. &&
                 std::abs(p[1]) <= 8192.) command.operation = WalkOperation::look;
        else if (op == static_cast<double>(WalkOperation::use)) command.operation = WalkOperation::use;
        else if (op == static_cast<double>(WalkOperation::dial) && p[0] >= 0. && p[0] == std::floor(p[0]) &&
                 p[1] >= 0. && p[1] <= 1.) command.operation = WalkOperation::dial;
        else if (op == static_cast<double>(WalkOperation::stop)) command.operation = WalkOperation::stop;
        else if (op == static_cast<double>(WalkOperation::walk) && p[0] > 0. && p[0] <= 1./30. &&
                 std::hypot(p[1],p[2]) <= 1.000001 && p[3] >= 0. && p[3] <= 15. && p[3] == std::floor(p[3]))
            command.operation = WalkOperation::walk;
        if (command.operation != WalkOperation{}) {
            result = walk_world->apply(actor,command);
            if (const auto crossing = walk_crossing(room,actor.position,actor.height())) room = crossing->target;
            const auto next = actor.position-Vec{0,actor.height(),0};
            std::copy(next.begin(),next.end(),stored_feet);
        }
    }
    return {order[0],static_cast<double>(result),static_cast<double>(room),stored_feet[0],stored_feet[1],
            stored_feet[2],actor.yaw,actor.height()};
}

namespace {
std::string json_text(std::string_view text) {
    std::string out;
    for (const char c : text) {
        if (c == '"' || c == '\\') { out += '\\'; out += c; }
        else if (static_cast<unsigned char>(c) < 0x20) out += ' ';
        else out += c;
    }
    return out;
}

// The string value of "key" in a flat JSON reply, unescaped (the bridge's avatar lines are ASCII).
std::optional<std::string> json_string(std::string_view reply, std::string_view key) {
    const auto at = reply.find("\""+std::string(key)+"\":\"");
    if (at == std::string_view::npos) return std::nullopt;
    std::string out;
    for (auto i = at+key.size()+4; i < reply.size(); ++i) {
        const char c = reply[i];
        if (c == '"') return out;
        if (c != '\\' || i+1 >= reply.size()) { out += c; continue; }
        const char next = reply[++i];
        out += next == 'n' ? '\n' : next == 't' ? ' ' : next;
    }
    return std::nullopt;
}
} // namespace

void MapMachine::feed_avatar(double dt) {
    auto& link = avatar_link;
    if (!link.checked) {
        link.checked = true;
        const auto* relay = std::getenv("SPEAKTOME_RESIDENT_RELAY");
        link.enabled = relay && *relay && resident_installed() && !resident_rack.service_tool.empty();
        link.status = link.enabled ? "Avatar link: listening on relay address "+std::string(relay) :
            "Avatar link off: set SPEAKTOME_RESIDENT_RELAY and fit the Resident's SpeakToMe Bridge";
    }
    if (!link.enabled || ai_receivers_swapped) return;
    link.since_poll += dt;
    if (!link.current && !link.orders.empty()) {
        link.current = std::move(link.orders.front());
        link.orders.pop_front();
    }
    if (link.current && !link.order_out) {
        auto& order = *link.current;
        WalkCommand command{static_cast<WalkOperation>(order.op),order.p};
        if (order.op == static_cast<int>(WalkOperation::walk)) {
            const auto step = std::min(1./30.,order.seconds);
            command.parameters = {step,order.p[0],order.p[1],order.p[2]};
            order.seconds -= step;
        }
        link.order_out = resident_submit(command);
    }
    if (!link.waiting && (link.since_poll >= .5 || !link.receipts.empty())) {
        std::ostringstream request;
        request << "{\"avatar\":{\"after\":" << link.after << ",\"receipts\":[";
        std::size_t sent = 0, length = 64;
        for (; sent < link.receipts.size() && length+link.receipts[sent].size()+1 < bridge_request_bytes; ++sent) {
            request << (sent ? "," : "") << link.receipts[sent];
            length += link.receipts[sent].size()+1;
        }
        request << "]}}";
        if (resident_service_submit(request.str())) {
            link.receipts.erase(link.receipts.begin(),link.receipts.begin()+static_cast<std::ptrdiff_t>(sent));
            link.waiting = true;
            link.since_poll = 0.;
        }
    }
}

void MapMachine::receive_avatar() {
    auto& link = avatar_link;
    if (!link.enabled) return;
    if (link.waiting) if (const auto reply = resident_service_reply()) {
        link.waiting = false;
        const auto lines = json_string(*reply,"avatar");
        if (!lines) link.status = "Avatar link: the bridge answered "+reply->substr(0,160);
        else {
            std::istringstream text(*lines);
            for (std::string line; std::getline(text,line);) {
                std::istringstream row(line);
                std::string word;
                row >> word;
                if (word == "AFTER") row >> link.after;
                else if (word == "ORDER") {
                    MapMachine::AvatarLink::Order order;
                    if (row >> order.id >> order.from >> order.op >> order.seconds >>
                        order.p[0] >> order.p[1] >> order.p[2] >> order.p[3]) link.orders.push_back(std::move(order));
                } else if (word == "REFUSED") {
                    std::int64_t id{};
                    std::string from, why;
                    row >> id >> from;
                    std::getline(row >> std::ws,why);
                    link.receipts.push_back("{\"to\":\""+json_text(from)+"\",\"receipt\":{\"order\":"+
                        std::to_string(id)+",\"refused\":\""+json_text(why)+"\"}}");
                }
            }
            link.status = "Avatar link: "+std::to_string(link.orders.size()+(link.current ? 1 : 0))+" orders waiting";
        }
    }
    if (!link.order_out) return;
    const auto receipt = resident_receipt();
    if (!receipt) return;
    link.order_out = false;
    auto& order = *link.current;
    if (order.op == static_cast<int>(WalkOperation::walk) && order.seconds > 1e-9 && (*receipt)[1] >= 0.) return;
    std::ostringstream body;
    body.precision(9);
    const auto& r = *receipt;
    body << "{\"to\":\"" << json_text(order.from) << "\",\"receipt\":{\"order\":" << order.id
         << ",\"result\":" << r[1] << ",\"room\":" << r[2] << ",\"feet\":[" << r[3] << ',' << r[4] << ',' << r[5]
         << "],\"yaw\":" << r[6] << ",\"eye\":" << r[7] << "}}";
    link.receipts.push_back(body.str());
    link.current.reset();
}

void MapMachine::project_resident(const WalkCollideTool::Receipt& pose) {
    if (!walk_world || !resident_rack.avatar_pose || pose[1] == -3.) return;
    // The authored body's front is +Z. Apply heading and stance in its existing instance transform.
    const float c = static_cast<float>(std::sin(pose[6])), s = -static_cast<float>(std::cos(pose[6]));
    auto& matrix = walk_world->poses.at(resident_rack.avatar_pose);
    matrix = {c,0,s,0, 0,static_cast<float>(pose[7]/WalkWorld::eye_height),0,0, -s,0,c,0,
              static_cast<float>(pose[3]),static_cast<float>(pose[4]),static_cast<float>(pose[5]),1};
}

void MapMachine::verify_resident_bridge(std::ostream& report) {
    if (!resident_installed() || !rest_route) throw std::runtime_error("The Resident bridge is missing");
    if (const auto cable = resident_rack.cables.find("resident_order"); cable != resident_rack.cables.end()) {
        const auto plug = std::find_if(resident_rack.plugs.begin(),resident_rack.plugs.end(),
                                       [&](const auto& entry) { return entry.second == cable->first; });
        const auto edge = [&] {
            if (cable->second.wire >= 0) return direct_wire_seated(resident_rack.housing,cable->second.wire) ? 0 : -1;
            return gp_canvas_find_edge(nodus_headless_canvas_context(resident_rack.housing),&cable->second.contacts);
        };
        if (plug == resident_rack.plugs.end() || edge() < 0 || use_inventory_part(plug->first) != 1 ||
            edge() >= 0 || use_inventory_part(plug->first) != 2 || edge() < 0)
            throw std::runtime_error("The Resident plug did not unplug and reseat its wire");
        report << "Unplugging and reseating the Resident order fiber unplugged and reseated its wire.\n";
    }
    const auto reply = rest_route->query(resident_rack.bridge_card,resident_rack.bridge_ip,80);
    if (!reply || (*reply)[1] != resident_rack.bridge_port)
        throw std::runtime_error("The placed SpeakToMe Bridge did not resolve through RestRoute");
    report << "The placed SpeakToMe Bridge Ethernet card resolved its own loopback route through RestRoute.\n";
    if (!std::getenv("NODUS_VERIFY_SPEAKTOME_BRIDGE")) return;
    const auto exchange = [this](std::string_view request,std::string_view evidence) {
        if (!resident_service_submit(request)) throw std::runtime_error("Cannot enqueue the SpeakToMe request");
        const auto until = SDL_GetTicks() + 15000;
        while (SDL_GetTicks() < until) {
            idle(1./100.);
            if (const auto response = resident_service_reply()) {
                if (response->find(evidence) == std::string::npos)
                    throw std::runtime_error("SpeakToMe Bridge reply did not contain its expected service result");
                return;
            }
            SDL_Delay(1);
        }
        throw std::runtime_error("The SpeakToMe Bridge did not reply through its service FIFO");
    };
    exchange(R"({"rest":{"path":"/api/ready"}})","loading_anim");
    exchange(R"({"mcp":{"jsonrpc":"2.0","id":1,"method":"tools/list"}})","\"tools\"");
    report << "Resident reached Meowdoku REST readiness and the SpeakToMe MCP catalog over the bridge fibers.\n";
}

void MapMachine::boot_curtain_cards() {
    if (!compute || curtain_library.empty()) return;
    curtain_cards.resize(walk_world->curtains.size());
    for (std::size_t i=0; i<curtain_cards.size(); ++i) {
        if (!walk_world->curtains[i].socket) continue;
        auto& card = curtain_cards[i];
        card.address = 0x63757274u+i;
        const auto id = "spring.network.curtain."+std::to_string(i);
        compute->register_fabric_card(card.address,id,curtain_library,curtain_entry);
        card.graph = add_canvas(house_canvas,id,empty_canvas);
        const auto table = add_table(card.graph,"Spring fabric card");
        const GP_CanvasModuleRowDesc rows[] = {{0,0,1,0,nullptr},{1,0,0,1,id.c_str()},{2,0,1,0,nullptr}};
        if (table < 0 || !nodus_headless_set_module_rows(card.graph,table,rows,3) ||
            !nodus_headless_set_module_stack_contract(card.graph,table,1))
            throw std::runtime_error("Cannot install the spring fabric card's Nodus table");
        card.table = table;
    }
}

void MapMachine::seat_curtain_cards() {
    // The hand's fitted and pulled curtain cards, as orders to the walker that drives them.
    if (curtain_cards.empty() || inventory_table < 0 || !walk_canvas_ready()) return;
    const auto fitted = installed_panel_boards();
    for (std::size_t i=0; i<curtain_cards.size(); ++i) {
        auto& card = curtain_cards[i];
        const auto& motion = walk_world->curtains[i];
        if (!card.graph) continue;
        const bool seated = fitted[*motion.socket] != 0;
        if (seated == card.seated) continue;
        const WalkCollideTool::CurtainSeat order{int32_t(i),seated?1:0};
        if (nodus_headless_canvas_port_publish(canvas,"curtain_seat",&order,sizeof(order))) card.seated = seated;
    }
}

bool MapMachine::boot_walk(std::shared_ptr<WalkWorld> world, int avatar_pose) {
    if (walk_board.empty()) return false;
    if (walk_tool != "nodus.studio.walk_collide") throw std::runtime_error("Unexpected Walk / Collide firmware");
    walk_world = std::move(world);
    boot_curtain_cards();
    std::vector<std::size_t> driven;
    for (std::size_t i=0;i<curtain_cards.size();++i) if (curtain_cards[i].graph) driven.push_back(i);
    const auto weak = std::weak_ptr<WalkWorld>(walk_world);
    resident_rack.avatar_pose = avatar_pose;
    if (resident_installed()) project_resident(run_resident({}));
    walk_registered = tool_registry_global().register_tool({walk_tool, "Walk / Collide", ToolCaps::None, {}, [this,weak,driven] {
        WalkCollideTool::Resident resident,controller;
        if (resident_installed()) resident = [this](const auto& order) { return run_resident(order); };
        if (resident && has_ai_receivers()) controller=[this](auto order) {
            order[0]=++resident_rack.sequence;
            const auto receipt=run_resident(order);
            ai_resident_receipt=receipt;
            return receipt;
        };
        WalkCollideTool::Player player;
        if (!joystick_reader_board.empty())
            player=[this](const PlayerControl& control,double dt) { player_control(control,dt); };
        return std::unique_ptr<ITool, std::function<void(ITool*)>>(
            new WalkCollideTool(weak,std::move(resident),std::move(controller),std::move(player),driven),
            [](ITool* tool) { delete tool; });
    }});
    if (!walk_registered) throw std::runtime_error("Cannot register Walk / Collide firmware");
    walk_table = add_table(canvas, walk_board);
    if (walk_table < 0 || !nodus_headless_set_module_class(canvas, walk_table, walk_schema))
        throw std::runtime_error("Cannot install the placed Walk / Collide board");
    const auto walk_row=nodus_headless_bind_plugin_tool(canvas,walk_table,walk_tool.c_str());
    if (walk_row<0)
        throw std::runtime_error("Cannot install the placed Walk / Collide board");
    if (view_rack) view_rack->wire_walker(walk_endpoint,walk_table,walk_row);
    {
        const auto order = nodus_headless_declare_canvas_port(canvas,"walk_order",1,1);
        const auto receipt = nodus_headless_declare_canvas_port(canvas,"walk_receipt",0,1);
        const auto boundary = nodus_headless_canvas_root_module(canvas);
        const GP_CanvasEdgeDesc in{boundary,order,walk_table,board_port(walk_row,4)};
        const GP_CanvasEdgeDesc out{walk_table,board_port(walk_row,5),boundary,receipt};
        const NodusHeadlessFifoConfig order_fifo{int32_t(sizeof(WalkCollideTool::WalkOrder)),256,0,-1,2,0,0};
        const NodusHeadlessFifoConfig receipt_fifo{int32_t(sizeof(WalkCollideTool::WalkReceipt)),256,0,-1,2,0,0};
        const auto a = order < 0 ? -1 : nodus_headless_add_edge(canvas,&in,0);
        const auto b = receipt < 0 ? -1 : nodus_headless_add_edge(canvas,&out,0);
        if (a < 0 || b < 0 || !nodus_headless_configure_edge_fifo(canvas,a,&order_fifo) ||
            !nodus_headless_configure_edge_fifo(canvas,b,&receipt_fifo))
            throw std::runtime_error("Cannot wire the Walk / Collide order and receipt edges");
    }
    if (resident_installed()) wire_resident_walk(walk_row);
    // Each curtain's card: a cable from the walker to the card's command contact and one back from its answer;
    // the hand's seat orders on the walker's canvas port.
    if (!driven.empty()) {
        const auto seat=nodus_headless_declare_canvas_port(canvas,"curtain_seat",1,1);
        const auto boundary=nodus_headless_canvas_root_module(canvas);
        const GP_CanvasEdgeDesc in{boundary,seat,walk_table,board_port(walk_row,10)};
        const auto edge=seat<0?-1:nodus_headless_add_edge(canvas,&in,0);
        const NodusHeadlessFifoConfig seats{int32_t(sizeof(WalkCollideTool::CurtainSeat)),64,0,-1,2,0,0};
        if (edge<0 || !nodus_headless_configure_edge_fifo(canvas,edge,&seats))
            throw std::runtime_error("Cannot wire the curtain seat orders");
        const NodusHeadlessFifoConfig packets{8,2,0,nodus_headless_abstract_tensor_type_id(),2,16,0};
        for (std::size_t k=0;k<driven.size();++k) {
            const auto& card=curtain_cards[driven[k]];
            char error[256]{};
            const auto name="curtain"+std::to_string(driven[k]);
            const int pin=WalkCollideTool::first_drive+2*int(k);
            if (nodus_headless_connect_across(canvas,walk_table,board_port(walk_row,pin),card.graph,
                                              card.table,0,(name+"_command").c_str(),&packets,error,sizeof(error))<0 ||
                nodus_headless_connect_across(card.graph,card.table,1,canvas,walk_table,board_port(walk_row,pin+1),
                                              (name+"_answer").c_str(),&packets,error,sizeof(error))<0)
                throw std::runtime_error(std::string("Cannot cable the curtain card: ")+error);
        }
    }
    // The pond ground: the walker's place and the doors' openings to it, and the hatch it opens back.
    if (ground_table_>=0 && house_canvas) {
        char error[256]{};
        const NodusHeadlessFifoConfig place{int32_t(sizeof(studio::machines::WalkerPlace)),2,2,-1,2,0,0};
        const NodusHeadlessFifoConfig doors{8,4,0,nodus_headless_abstract_tensor_type_id(),2,16,0};
        const NodusHeadlessFifoConfig hatch{int32_t(sizeof(int32_t)),4,0,-1,2,0,0};
        if (nodus_headless_connect_across(canvas,walk_table,board_port(walk_row,12),house_canvas,ground_table_,
                                          board_port(0,5),"ground_walker",&place,error,sizeof(error))<0 ||
            nodus_headless_connect_across(canvas,walk_table,board_port(walk_row,13),house_canvas,ground_table_,
                                          board_port(0,6),"ground_doors",&doors,error,sizeof(error))<0 ||
            nodus_headless_connect_across(house_canvas,ground_table_,board_port(0,12),canvas,walk_table,
                                          board_port(walk_row,11),"ground_hatch",&hatch,error,sizeof(error))<0)
            throw std::runtime_error(std::string("Cannot wire the walker to the pond ground: ")+error);
    }
    // The heavens' heading to the weather vane: one direct wire from the house canvas to Walk / Collide.
    if (heavens_.table>=0 && house_canvas) {
        const NodusHeadlessFifoConfig heading{int32_t(sizeof(double)),2,2,-1,2,0,0};
        char error[256]{};
        if (nodus_headless_connect_across(house_canvas,heavens_.table,board_port(0,6),canvas,walk_table,
                                          board_port(walk_row,9),"vane_heading",&heading,error,sizeof(error))<0)
            throw std::runtime_error(std::string("Cannot wire the heavens to the weather vane: ")+error);
    }
    if (!walk_ai_board.empty()) {
        if (has_ai_receivers() && !resident_installed())
            throw std::runtime_error("The Game I/O AI receiver needs the independent Resident rack");
        const SignalSink route=[this](GamePacket& bytes) {
            WalkCommand command{};
            std::memcpy(&command,bytes.data(),sizeof(command));
            const AiMotion motion{command,has_ai_receivers() && !ai_receivers_swapped};
            std::memcpy(bytes.data(),&motion,sizeof(motion));
        };
        ai_walk_registered=tool_registry_global().register_tool(
            {ai_motion_tool,"AI control",ToolCaps::None,{},[route,split=has_ai_receivers()] {
                return ToolRegistry::Factory::result_type(
                    new GameEventTool(ai_motion_tool,ai_motion_bytes,split?SignalSink{}:route,
                                      split?ai_motion_bytes:sizeof(AiMotion)),
                                                          [](ITool* tool) { delete tool; });
            }});
        const auto ai_table=ai_walk_registered?add_table(canvas,walk_ai_board):-1;
        const auto ai_row=ai_table<0?-1:nodus_headless_bind_plugin_tool(canvas,ai_table,ai_motion_tool);
        if (ai_row<0) throw std::runtime_error("Cannot mount the AI control transmitter");
        wire_control_input(canvas,ai_table,ai_row,0,ai_motion_port,ai_motion_bytes);
        int sender=ai_table, output=board_port(ai_row,1);
        if (has_ai_receivers()) {
            ai_receiver_registered=tool_registry_global().register_tool(
                {ai_receiver_tool,"Game I/O controller board",ToolCaps::None,{},[route] {
                    return ToolRegistry::Factory::result_type(
                        new GameEventTool(ai_receiver_tool,ai_motion_bytes,route,sizeof(AiMotion)),
                        [](ITool* tool) { delete tool; });
                }});
            sender=ai_receiver_registered?add_table(canvas,walk_ai_receiver_board):-1;
            game_io_table=sender;
            const auto receiver=sender<0?-1:nodus_headless_bind_plugin_tool(canvas,sender,ai_receiver_tool);
            if (receiver<0) throw std::runtime_error("Cannot mount the Game I/O AI receiver");
            resident_wire(canvas,{ai_table,output,sender,board_port(receiver,0)},ai_motion_bytes);
            output=board_port(receiver,1);
        }
        resident_wire(canvas,{sender,output,walk_table,board_port(walk_row,3)},sizeof(AiMotion));
        uint64_t count{};
        const char* type{};
        ai_walk_sequence=static_cast<int64_t*>(nodus_headless_module_object_field(
            canvas,walk_table,"ai_sequence",&count,&type));
        if (!ai_walk_sequence)
            throw std::runtime_error("Cannot connect the AI control fiber to Walk / Collide");
    }
    if (!joystick_reader_board.empty()) wire_player_controls(walk_table,walk_row);
    wire_antenna_transmitter();
    if (walk({WalkOperation::stop})) return true;
    release_walk();
    return false;
}

void MapMachine::wire_player_controls(int walk_table,int walk_row) {
    const auto factory=[](auto make) {
        return [make] { return ToolRegistry::Factory::result_type(make(),[](ITool* tool) { delete tool; }); };
    };
    sdl_input_registered=tool_registry_global().register_tool(
        {sdl_input_tool,"SDL Input",ToolCaps::None,{},factory(machines::make_sdl_input)});
    joystick_registered=tool_registry_global().register_tool(
        {joystick_reader_tool,"Joystick Reader",ToolCaps::None,{},factory(machines::make_joystick_reader)});
    game_controller_registered=tool_registry_global().register_tool(
        {game_controller_tool,"Game I/O controllers",ToolCaps::None,{},factory(machines::make_game_controller)});
    if (!sdl_input_registered || !joystick_registered || !game_controller_registered)
        throw std::runtime_error("Cannot register the SDL Input, Joystick Reader and Game I/O controller chips");
    const auto reader_table=add_table(canvas,joystick_reader_board);
    if (reader_table<0 || !nodus_headless_set_module_class(canvas,reader_table,joystick_schema))
        throw std::runtime_error("Cannot install the placed Joystick Reader board");
    const auto reader_row=nodus_headless_bind_plugin_tool(canvas,reader_table,joystick_reader_tool);
    const auto io_table=game_io_table>=0 && joystick_game_io_board==walk_ai_receiver_board ?
        game_io_table : add_table(canvas,joystick_game_io_board);
    const auto controller_row=io_table<0?-1:nodus_headless_bind_plugin_tool(canvas,io_table,game_controller_tool);
    if (reader_row<0 || controller_row<0)
        throw std::runtime_error("Cannot mount the Joystick Reader and Game I/O controller chips");
    // The Antenna Driver's receiver: its own table, Free, so it runs whenever a dump reaches it. Its one input is the
    // boundary port the system-call bridge publishes on; its four wires go to whatever plugs into them.
    const auto sdl_table=add_table(canvas,antenna_board.empty() ? std::string("SDL Input") : antenna_board+"/receiver");
    const auto sdl_row=sdl_table<0?-1:nodus_headless_bind_plugin_tool(canvas,sdl_table,sdl_input_tool);
    if (sdl_row<0) throw std::runtime_error("Cannot mount the SDL Input node");
    wire_control_input(canvas,sdl_table,sdl_row,0,sdl_dump_port,sizeof(signals::SdlDump));
    resident_wire(canvas,{sdl_table,board_port(sdl_row,1),io_table,board_port(controller_row,0)},
                  sizeof(signals::KeySet));
    resident_wire(canvas,{sdl_table,board_port(sdl_row,2),io_table,board_port(controller_row,1)},
                  sizeof(signals::MouseHand));
    resident_wire(canvas,{sdl_table,board_port(sdl_row,3),reader_table,board_port(reader_row,0)},
                  sizeof(signals::PadState));
    resident_wire(canvas,{sdl_table,board_port(sdl_row,4),reader_table,board_port(reader_row,1)},
                  sizeof(signals::PadState));
    resident_wire(canvas,{reader_table,board_port(reader_row,2),io_table,board_port(controller_row,2)},
                  sizeof(PlayerControl));
    resident_wire(canvas,{io_table,board_port(controller_row,3),walk_table,board_port(walk_row,6)},
                  sizeof(PlayerControl));
    if (!nodus_headless_set_module_exec_mode(canvas,sdl_table,3))
        throw std::runtime_error("Cannot run the SDL Input table Free");
    uint64_t count{};
    const char* type{};
    joystick_select=static_cast<int64_t*>(nodus_headless_module_object_field(canvas,reader_table,"select",&count,&type));
    if (!joystick_select) throw std::runtime_error("Cannot read the Joystick Reader's selector");
    *joystick_select=1;
    player_wired=true;
}

// The Antenna Driver's transmitter, on the walker's canvas beside its receiver. One wire from the video mixer's window
// output leaves the compute rack, crosses the house into the walker's canvas and reaches the transmitter; the
// transmitter's output is the sdl_video port the window drains. Nothing else carries video to SDL.
void MapMachine::wire_antenna_transmitter() {
    if (antenna_board.empty() || !video_matrix_ || !video_compute_.canvas || !canvas || !house_canvas) return;
    const auto bytes=static_cast<unsigned>(sizeof(VideoFrame));
    sdl_transmitter_registered=tool_registry_global().register_tool(
        {sdl_transmitter_tool,"Antenna transmitter",ToolCaps::None,{},[bytes] {
            return ToolRegistry::Factory::result_type(machines::make_sdl_transmitter(bytes),
                                                       [](ITool* tool) { delete tool; });
        }});
    if (!sdl_transmitter_registered) throw std::runtime_error("Cannot register the Antenna transmitter chip");
    const auto table=add_table(canvas,antenna_board+"/transmitter");
    const auto row=table<0?-1:nodus_headless_bind_plugin_tool(canvas,table,sdl_transmitter_tool);
    if (row<0) throw std::runtime_error("Cannot mount the Antenna transmitter");
    // One wire from the mixer's window output to the transmitter; Nodus builds the boundary ports through the
    // canvases' common ancestor.
    const NodusHeadlessFifoConfig video{static_cast<std::int32_t>(sizeof(VideoFrame)),2,2,-1,2,0,0};
    char error[256]{};
    if (nodus_headless_connect_across(video_compute_.canvas,video_mixer_.holder,
            board_port(video_mixer_.row,video_matrix_->output_contact(VideoMatrix::shell_sink)),
            canvas,table,board_port(row,0),"antenna_video",&video,error,sizeof(error))<0)
        throw std::runtime_error(std::string("Cannot wire the mixer to the Antenna transmitter: ")+error);
    const auto sdl_out=nodus_headless_declare_canvas_port(canvas,"sdl_video",GP_CANVAS_PORT_OUT,1);
    if (sdl_out<0) throw std::runtime_error("Cannot expose the Antenna's SDL video port");
    slime_wire(canvas,{table,board_port(row,1),nodus_headless_canvas_root_module(canvas),sdl_out},
               sizeof(VideoFrame),true,2);
    video_matrix_->route_window(canvas,"sdl_video");
}

// In Walk / Collide's tick: look, then walk, on the player's world. The bookkeeping that belongs to the main
// thread (the HAL copy, the Resident when the receivers are swapped, the map's observation) waits for the tick.
void MapMachine::player_control(const PlayerControl& control,double dt) {
    if (!walk_world || player_frozen()) return;
    const double sensitivity=walk_world->sensitivity>0.?walk_world->sensitivity:1.;
    const WalkCommand look{WalkOperation::look,{control[2]+control[4]/sensitivity,control[3]+control[5]/sensitivity}};
    const WalkCommand walk{WalkOperation::walk,{std::clamp(dt,1e-4,.1),control[0],control[1],control[6]}};
    std::lock_guard lock(player_lock);
    for (const auto* command:{&look,&walk}) {
        if (command==&look && !look.parameters[0] && !look.parameters[1]) continue;
        if (command==&walk && dt<=0.) continue;
        if (ai_receivers_swapped) {
            player_routed.push_back(*command);
            continue;
        }
        walk_world->apply(*command);
        player_echo.push_back(*command);
        if (command==&walk) player_walked_dt+=walk.parameters[0];
    }
}

void MapMachine::receive_player() {
    std::vector<WalkCommand> echo, routed;
    double walked{};
    {
        std::lock_guard lock(player_lock);
        echo.swap(player_echo);
        routed.swap(player_routed);
        walked=std::exchange(player_walked_dt,0.);
    }
    for (auto command:routed) {
        if (command.operation==WalkOperation::walk) {
            auto& p=command.parameters;
            const auto length=std::max(1.,std::hypot(p[1],p[2]));
            p[1]/=length;
            p[2]/=length;
        }
        resident_submit(command);
    }
    if (!hal.board.empty()) for (const auto& command:echo) {
        HalSource input{};
        std::copy_n(command.parameters.begin(),4,input.values.begin());
        input.values[4]=double(command.operation);
        hal_input(1,input);
    }
    if (walked>0. && walk_world) {
        ++walk_count;
        update_event_view();
        observe(walk_world->position,walk_world->height(),walked,true);
    }
}

bool MapMachine::sdl_dump(const signals::SdlDump& dump) {
    return player_wired && nodus_headless_canvas_port_publish(canvas,sdl_dump_port,&dump,sizeof(dump));
}

bool MapMachine::joystick_control(std::string_view action,int steps) {
    if (action!="pad_select" || !joystick_select) return false;
    auto& select=*joystick_select;
    select=std::clamp<int64_t>(select,0,2);
    select=steps?std::clamp<int64_t>(select+steps,0,2):(select+1)%3;
    return true;
}

std::optional<double> MapMachine::joystick_position(std::string_view action) const {
    if (action!="pad_select" || !joystick_select) return std::nullopt;
    return double(std::clamp<int64_t>(*joystick_select,0,2))/2.;
}

bool MapMachine::submit_ai_walk(const WalkCommand& command) {
    const bool resident=has_ai_receivers() && !ai_receivers_swapped;
    if (!ai_walk_sequence || !walk_world || (!resident && player_frozen())) return false;
    if (command.operation!=WalkOperation::look && command.operation!=WalkOperation::walk
        && command.operation!=WalkOperation::stop) return false;
    if (!std::ranges::all_of(command.parameters,[](double value) { return std::isfinite(value); })) return false;
    auto motion=command;
    auto& args=motion.parameters;
    if (motion.operation==WalkOperation::walk) {
        args[0]=std::clamp(args[0],1./1000.,1./30.);
        const auto length=std::max(1.,std::hypot(args[1],args[2]));
        args[1]/=length;
        args[2]/=length;
        args[3]=std::clamp(std::floor(args[3]),0.,15.);
    }
    if (!nodus_headless_canvas_port_publish(canvas,ai_motion_port,&motion,sizeof(motion))) return false;
    if (!resident) update_event_view();
    return true;
}

void MapMachine::receive_signals() {
    GamePacket bytes{};
    std::size_t used{};
    while (game_io_graph && nodus_headless_canvas_port_consume(game_io_graph,"target",&bytes,sizeof(bytes),&used))
        if (used==sizeof(bytes) && bytes[0]==static_cast<std::byte>(SignalKind::popup)) {
            GamePopupOffers chosen{};
            std::memcpy(&chosen,bytes.data()+signal_header_bytes,sizeof(chosen));
            if (chosen<static_cast<GamePopupOffers>(GamePopup::none)) popup_choice=static_cast<GamePopup>(chosen);
        }
    while (pond_clock_wire && nodus_headless_canvas_port_consume(pond_clock_wire,"target",&bytes,sizeof(bytes),&used))
        if (used==sizeof(bytes) && bytes[0]==static_cast<std::byte>(SignalKind::clock)) {
            double hz{};
            std::memcpy(&hz,bytes.data()+signal_header_bytes,sizeof(hz));
            pond_clock_delivered=hz;
        }
    while (pond_wire && nodus_headless_canvas_port_consume(pond_wire,"target",&bytes,sizeof(bytes),&used))
        if (used==sizeof(bytes)) std::memcpy(&pond_contact,bytes.data()+signal_header_bytes,sizeof(pond_contact));
}

bool MapMachine::boot_game_io() {
    // Nested in the house, so the house tick runs it.
    game_io_graph = add_canvas(house_canvas ? house_canvas : root.get(),"Game events",empty_canvas);
    return game_io_graph && wire_signal_pair(game_io_graph,controller_input,event_dispatch,
                                            game_io_part,"Game events",[this](GamePacket& packet) {
        auto* payload=packet.data()+signal_header_bytes;
        switch (static_cast<SignalKind>(packet[0])) {
        case SignalKind::pose: {
            ViewPose pose;
            std::memcpy(&pose,payload,sizeof(pose));
            event_view=pose;
            break;
        }
        case SignalKind::popup: {
            GamePopupOffers offered{};
            std::memcpy(&offered,payload,sizeof(offered));
            const auto selected=static_cast<GamePopupOffers>(preferred_popup(offered));
            std::memcpy(payload,&selected,sizeof(selected));
            break;
        }
        default: break;
        }
    });
}

bool MapMachine::route_game_event(void* event,std::size_t size) {
    if (game_io_part.empty()) return true;
    return (game_io_graph || boot_game_io()) && post_signal(game_io_graph,event,size,SignalKind::controller);
}

GamePopup MapMachine::request_game_popup(GamePopupOffers offered) {
    if (!offered || game_io_part.empty()) return preferred_popup(offered);
    if (!(game_io_graph || boot_game_io()) || !post_signal(game_io_graph,&offered,sizeof(offered),SignalKind::popup))
        return GamePopup::none;
    return popup_choice.value_or(preferred_popup(offered));
}

void MapMachine::update_event_view() {
    if (game_io_part.empty() || !walk_world) return;
    ViewPose current{walk_world->eye(),walk_world->heading()};
    if (event_view==current) return;
    if (!(game_io_graph || boot_game_io()) || !post_signal(game_io_graph,&current,sizeof(current),SignalKind::pose))
        event_view.reset();
}

bool MapMachine::pond_fill_contact(bool closed) {
    if (pond_float_endpoints[0].empty() || pond_float_endpoints[1].empty()) return false;
    if (!pond_wire) {
        pond_wire = add_canvas(house_canvas ? house_canvas : root.get(),"Pond float wire",empty_canvas);
        if (!pond_wire || !wire_signal_pair(pond_wire,float_contact,fill_coil,
                                            pond_float_endpoints[0],pond_float_endpoints[1]))
            return false;
    }
    const int64_t contact=closed;
    post_signal(pond_wire,&contact,sizeof(contact));
    return pond_contact==1;   // the coil follows the contact the wire last delivered
}

bool MapMachine::post_walk(const WalkCommand& command, std::function<void(int)> then) {
    const WalkCollideTool::WalkOrder order{++walk_ticket,command};
    if (!nodus_headless_canvas_port_publish(canvas,"walk_order",&order,sizeof(order))) return false;
    if (then) walk_replies.emplace(order.ticket,std::move(then));
    return true;
}

void MapMachine::receive_walk() {
    WalkCollideTool::WalkReceipt receipt{};
    std::size_t used{};
    while (nodus_headless_canvas_port_consume(canvas,"walk_receipt",&receipt,sizeof(receipt),&used)) {
        if (used != sizeof(receipt)) throw std::runtime_error("Invalid walk receipt");
        const auto reply = walk_replies.find(receipt.ticket);
        if (reply == walk_replies.end()) continue;
        auto then = std::move(reply->second);
        walk_replies.erase(reply);
        then(static_cast<int>(receipt.result));
    }
}

// Commands go onto the Walk / Collide edge and are answered after the frame tick that applies them.
// `doors` is the frame: it is posted last and the house gets its one tick for this frame.
std::optional<int> MapMachine::walk(const WalkCommand& command,bool route_receiver,std::function<void(int)> then) {
    if (!walk_world) return std::nullopt;
    auto action=command;
    if (!hal.board.empty() && route_receiver && (action.operation==WalkOperation::walk ||
        action.operation==WalkOperation::look || action.operation==WalkOperation::use)) {
        HalSource input{};
        std::copy_n(action.parameters.begin(),4,input.values.begin());
        input.values[4]=double(action.operation);
        hal_input(1,input);
    }
    if (command.operation!=WalkOperation::doors && !route_game_event(&action,sizeof(action))) return {};
    if (route_receiver && ai_receivers_swapped && (action.operation==WalkOperation::look ||
        action.operation==WalkOperation::walk || action.operation==WalkOperation::use)) {
        if (action.operation==WalkOperation::walk) {
            auto& p=action.parameters;
            const auto length=std::max(1.,std::hypot(p[1],p[2]));
            p[1]/=length;
            p[2]/=length;
        }
        if (!resident_submit(action)) return action.operation==WalkOperation::use?-1:0;
        return 0;
    }
    if (command.operation != WalkOperation::doors) {
        const auto operation = action.operation;
        const auto dt = action.parameters[0];
        if (!post_walk(action,[this,operation,dt,then=std::move(then)](int result) {
                ++walk_count;
                if (view_rack && (operation == WalkOperation::place || operation == WalkOperation::spawn ||
                                  operation == WalkOperation::reset)) view_rack->invalidate_view();
                update_event_view();
                if (operation == WalkOperation::walk) observe(walk_world->position,walk_world->height(),dt,true);
                if (then) then(result);
            })) return std::nullopt;
        return 0;
    }
    const double dt = command.parameters[0];
    std::optional<int> moved;
    if (!post_walk(action,[&moved](int result) { moved = result; })) return std::nullopt;
    frame(dt);
    if (then && moved) then(*moved);
    return moved;
}

std::shared_ptr<WalkWorld> MapMachine::release_walk() {
    return std::move(walk_world);
}

void MapMachine::resume_walk(std::shared_ptr<WalkWorld> state) {
    walk_world = std::move(state);
}

const WalkWorld& MapMachine::walking() const { return *walk_world; }

void MapMachine::suspend_walk_for_verification() {
    if (walk_table < 0 || !nodus_headless_set_module_rows(canvas, walk_table, nullptr, 0))
        throw std::runtime_error("Cannot suspend the Walk / Collide firmware for fallback verification");
}

void MapMachine::verify_compute(std::ostream& receipt) {
    report_execution_modes(root.get(),receipt);
    if (!programmer.board.empty()) {
        uint64_t stats[5]{};
        if (!nodus_headless_compile_host_stats(programmer.prefix.c_str(),programmer.host_id,stats))
            throw std::runtime_error("The placed chip programmer has no active compile host");
        receipt << "Placed programmer " << programmer.board << " owns LINK " << programmer.port
                << " with its Turing compile host attached.\n";
    }
    if (compute) compute->verify([this](double dt) { frame(dt); }, receipt);
    if (rest_route) rest_route->verify(receipt, [this] { frame(1./120.); });
    if (compute && compute->light()) {
        if (!light_control("link",0)) throw std::runtime_error("Light could not send its RJ45 route order");
        const auto* light = compute->light();
        if (!light->reply || (*light->reply)[1] != compute->light_loopback || (*light->reply)[2] < 1)
            throw std::runtime_error("Light's RestRoute work order did not resolve its address");
        receipt << "Light " << compute->light_ip << " RestRoute through " << compute->light_ethernet
                << " replies " << (*light->reply)[1] << ", offered actions " << (*light->reply)[2] << '\n';
    }
}

void MapMachine::install_phong_worker(PhongJobFactory factory) {
    if (compute) compute->phong_worker = std::move(factory);
}

bool MapMachine::phong_order_in_flight() const { return compute && compute->order_in_flight(); }

bool MapMachine::phong_worker_connected() const {
    return compute && phong_render_cable_seated() && compute->phong_cable() >= 0;
}

bool MapMachine::phong_render_cable_seated() const {
    return !render_cable_part || compute->cable_seated(compute->render_cable);
}

std::optional<std::size_t> MapMachine::phong_render_cable_part() const {
    return render_cable_part;
}

bool MapMachine::queue_phong_image(std::uint64_t image) {
    return compute && compute->queue_image(image,false);
}

bool MapMachine::spool_phong_image(std::string_view address, int port, std::string_view path, std::uint64_t image) {
    if (!compute || !rest_route || address.empty() || address != compute->phong_ip ||
        port != 80 || path != "/images/spool" || !image) return false;
    unsigned a{}, b{}, c{}, d{};
    if (std::sscanf(compute->phong_ip.c_str(),"%u.%u.%u.%u",&a,&b,&c,&d) != 4 || (a|b|c|d) > 255) return false;
    const auto route = rest_route->query(compute->phong_ethernet,(int64_t(a)<<24)|(int64_t(b)<<16)|(int64_t(c)<<8)|d,port);
    return route && (*route)[1] == compute->phong_loopback && compute->queue_image(image,true);
}

void MapMachine::service_phong_images(std::string_view adapter, std::mutex& scene_access,
                                      const std::atomic<std::uint64_t>& finished) {
    if (view_rack && compute && !compute->phong_view_values) compute->phong_view_values = view_rack->view_signal_values();
    if (compute && compute->phong()) compute->service_images(adapter,scene_access,finished);
}

VideoFrame MapMachine::phong_screen(int screen) const {
    VideoFrame frame{};
    if (!compute || !compute->phong() || !compute->phong()->library.load(std::memory_order_acquire)) return frame;
    auto& library = *compute->phong()->library.load(std::memory_order_acquire);
    const auto loan = library.borrow_cpu(phong_card,phong_screens+std::uint64_t(screen),false);
    if (loan && loan.bytes() == sizeof(frame)) std::memcpy(&frame,loan.data(),sizeof(frame));
    return frame;
}

bool MapMachine::submit_phong(std::string_view adapter, const std::array<double,4>& frame,
                             std::mutex& scene_access, const std::atomic<uint64_t>& finished, bool wait) {
    if (!compute) throw std::runtime_error("There is no State Tensor Library in this house");
    if (!phong_render_cable_seated()) throw std::runtime_error("The Phong render fiber is unplugged");
    if (view_rack && !compute->phong_view_values) compute->phong_view_values = view_rack->view_signal_values();
    if (!compute->submit_phong(adapter,frame,scene_access,finished,wait)) return false;
    if (!wait) return true;
    // An offline capture runs ordinary house frames until the board has ordered
    // the request and the worker reports that order done.
    const auto deadline = std::chrono::steady_clock::now()+std::chrono::seconds(45);
    while (!compute->phong_ordered() || finished.load(std::memory_order_acquire) < compute->generation()) {
        if (std::chrono::steady_clock::now() >= deadline)
            throw std::runtime_error("The Phong worker did not complete the render order");
        {
            std::lock_guard lock(scene_access);
            this->frame(0.);
        }
        std::this_thread::yield();
    }
    return true;
}

void MapMachine::store_phong_input(std::uint64_t address, std::span<const std::byte> data) {
    if (!compute) throw std::runtime_error("There is no State Tensor Library in this house");
    compute->store_phong_input(address,data);
}

void MapMachine::phong_profile(const std::array<double,6>& samples) {
    if (auto* board = compute ? compute->phong() : nullptr) {
        auto* fields = board->columns<double>("profile",6);
        for (int i = 0; i < 6; ++i) if (samples[i] >= 0.) fields[i] = samples[i];
        board->paint = true;
    }
}

std::array<int,30> MapMachine::phong_digits() const {
    std::array<int,30> digits{};
    if (auto* board = compute ? compute->phong() : nullptr; board && board->scalar("powered")) {
        const auto* masks = board->columns<int64_t>("digit_mask",30);
        for (int i = 0; i < 30; ++i) digits[i] = static_cast<int>(masks[i]);
    }
    return digits;
}

PhongPanelSettings MapMachine::phong_panel() const {
    const auto* board = compute ? compute->phong() : nullptr;
    if (!board) return {};
    return {*board->columns<double>("ev",1),*board->columns<double>("softness",1),board->scalar("coverage") != 0,
            phong_sample_counts[std::clamp<std::int64_t>(board->scalar("aa"),0,3)],board->scalar("redraw") != 0};
}

PhongRenderer MapMachine::phong_renderer_requested() const {
    const auto* board = compute ? compute->phong() : nullptr;
    if (!board || !board->scalar("powered")) return PhongRenderer::sdl;
    // Any other stored position, including the removed middle detent, is the Library.
    return board->scalar("renderer") > 0 ? PhongRenderer::library : PhongRenderer::sdl;
}

PhongRenderer MapMachine::phong_renderer() const {
    const auto selected = phong_renderer_requested();
    if (selected == PhongRenderer::library && !phong_worker_connected()) return PhongRenderer::sdl;
    return selected;
}

bool MapMachine::phong_control(std::string_view action, int steps) {
    auto* board = compute ? compute->phong() : nullptr;
    if (!board || !board->scalar("powered")) return false;
    if (action == "coverage") {
        auto& coverage = board->scalar("coverage");
        coverage = steps ? steps > 0 : !coverage;
        return true;
    }
    if (action == "aa" || action == "renderer" || action == "redraw") {
        auto& setting = board->scalar(std::string(action).c_str());
        const int detents = action == "aa" ? 4 : 2;
        setting = std::clamp<int64_t>(setting,0,detents-1);
        setting = steps ? std::clamp<int64_t>(setting+steps,0,detents-1) : (setting+1)%detents;
        return true;
    }
    const bool exposure = action == "ev";
    if (!exposure && action != "softness") return false;
    auto& value = *board->columns<double>(exposure ? "ev" : "softness",1);
    value = std::clamp(value + (steps ? steps : 1)*.25,
                       exposure ? -phong_ev_limit : 0.,exposure ? phong_ev_limit : phong_filter_limit);
    return true;
}

std::optional<double> MapMachine::phong_position(std::string_view action) const {
    const auto settings = phong_panel();
    if (action == "ev") return (1.+settings.exposure_trim/phong_ev_limit)*.5;
    if (action == "softness") return settings.shadow_radius/phong_filter_limit;
    if (action == "coverage") return settings.full_shadows ? 1. : 0.;
    if (action == "aa" || action == "renderer" || action == "redraw") {
        const auto* board = compute ? compute->phong() : nullptr;
        if (board) return action == "aa" ? board->scalar("aa")/3. : board->scalar(std::string(action).c_str()) > 0 ? 1. : 0.;
    }
    return std::nullopt;
}

bool MapMachine::has_hdr() const { return compute && compute->hdr(); }

HdrMonitorFrame::Fit HdrMonitorFrame::fit(int source_width, int source_height) {
    const double ratio = std::min(double(width)/source_width,double(height)/source_height);
    const int w = std::clamp(int(std::lround(source_width*ratio)),1,width);
    const int h = std::clamp(int(std::lround(source_height*ratio)),1,height);
    return {w,h,(width-w)/2,(height-h)/2};
}

HdrOutput MapMachine::run_hdr(const std::vector<float>& samples, int width, int height, double ev,
                              std::optional<float> measured_peak) {
    return compute->hdr_frame(root.get(),samples,width,height,ev,measured_peak);
}

const HdrMonitorFrame* MapMachine::hdr_monitor(int layer) const {
    return has_hdr() ? &compute->hdr()->frames.at(layer) : nullptr;
}

bool MapMachine::hdr_control(std::string_view action, int steps) {
    auto* hdr = compute ? compute->hdr() : nullptr;
    if (!hdr) return false;
    if (action == "capture" && !steps) {
        const uint64_t press = 1;
        return hdr->still_source && nodus_headless_canvas_port_publish(hdr->canvas,"hdr_capture",&press,sizeof(press));
    }
    if (action == "manual" || action == "normalization") hdr->manual() = steps ? steps > 0 : !hdr->manual();
    else if (action == "trim_ev" || action == "hdr_ev") {
        auto& ev = hdr->scalar("trim_ev");
        ev = std::clamp(ev+.25*(steps ? steps : 1),-6.,6.);
    } else return false;
    hdr->adjust = true;
    return true;
}

void MapMachine::install_still_source(std::function<std::unique_ptr<StudioStillJob>()> source) {
    if (compute) compute->still_source = std::move(source);
}

int MapMachine::hdr_capture_status() const {
    const auto* hdr = compute ? compute->hdr() : nullptr;
    return hdr && hdr->still_source ? static_cast<int>(hdr->capture()) : 0;
}

std::optional<double> MapMachine::hdr_position(std::string_view action) const {
    const auto* hdr = compute ? compute->hdr() : nullptr;
    if (!hdr) return std::nullopt;
    if (action == "manual" || action == "normalization") return hdr->manual() ? 1. : 0.;
    if (action == "trim_ev" || action == "hdr_ev") return .5 + hdr->scalar("trim_ev")/12.;
    return std::nullopt;
}

void MapMachine::idle(double dt) { frame(dt); }

// The house's one tick for this frame. Inputs were posted on edges; replies are drained after it.
void MapMachine::frame(double dt) {
    if (!property_received()) {
        // The property is still crossing the Blueprint fiber. The house runs its tick; nothing reads it yet.
        if (root && !nodus_headless_step(root.get(), dt)) throw std::runtime_error("Cannot step the house canvas");
        receive_blueprint();
        return;
    }
    feed_learning();
    feed_slime(dt);
    refresh_socketed_boards();
    seat_curtain_cards();
    feed_tones();
    feed_sheet_motion();
    feed_edit();
    feed_avatar(dt);
    if (root && !nodus_headless_step(root.get(), dt)) throw std::runtime_error("Cannot step the house canvas");
    receive_walk();
    receive_player();
    receive_inventory();
    receive_server();
    receive_board_reports();
    receive_live_take();
    receive_signals();
    receive_printer_wifi(printer_wifi);
    receive_printer_wifi(paper_wifi);
    receive_learning();
    receive_edit();
    receive_avatar();
    publish_sheet_motion();
    settle_programmer_target();
    if (const auto* hdr = compute ? compute->hdr() : nullptr; hdr && hdr->failure)
        std::rethrow_exception(hdr->failure);
}

bool MapMachine::light_control(std::string_view action, int steps) {
    auto* light = compute ? compute->light() : nullptr;
    if (!light) return false;
    if (action == "light_limit" || action == "exposure_limit") {
        const bool scene = action == "light_limit";
        auto& value = *light->columns<int64_t>(scene ? "light_limit" : "exposure_limit");
        const auto stops = scene ? light_scene_limits.size() : light_exposure_limits.size();
        value = steps ? std::clamp<int64_t>(value+steps,0,stops-1) : (value+1)%stops;
        return true;
    }
    if (action == "rate") {
        const auto rate = std::clamp(light_rate()+.15*(steps ? steps : 1),.05,4.);
        return nodus_headless_canvas_port_publish(light->canvas,"light_rate",&rate,sizeof(rate)) != 0;
    }
    const uint8_t pressed = 1;
    if (action == "hold") {
        return nodus_headless_canvas_port_publish(light->canvas,"light_hold",&pressed,sizeof(pressed)) != 0;
    }
    if (action != "link") return false;
    // The RestRoute reply arrives on the house's own ticks.
    return nodus_headless_canvas_port_publish(light->canvas,"light_link",&pressed,sizeof(pressed)) != 0;
}

bool MapMachine::light_panel_control(std::string_view action, int steps) {
    auto* light = compute ? compute->light() : nullptr;
    auto* panel = compute ? compute->light_controls() : nullptr;
    if (!light || !panel) return false;
    const auto command = std::find(source_control_names.begin(),source_control_names.end(),action);
    if (command != source_control_names.end()) {
        if (light->sources.empty()) return false;
        const int64_t delta = std::clamp(steps ? steps : 1,-100,100);
        return nodus_headless_canvas_port_publish(panel->canvas,*command,&delta,sizeof(delta)) != 0;
    }
    const auto slot = std::find(light_adjustment_names.begin(),light_adjustment_names.end(),action);
    if (slot == light_adjustment_names.end()) return false;
    const auto i = std::size_t(slot-light_adjustment_names.begin());
    const auto& knob = panel->knobs[i];
    const auto value = std::clamp(panel->value(i)+knob.step*(steps ? steps : 1),knob.low,knob.high);
    const auto position = (value-knob.low)/(knob.high-knob.low);
    if (position == panel->positions()[i]) return true;
    // The servo carries the position to the chamber board on the house's own ticks.
    return nodus_headless_canvas_port_publish(panel->canvas,("light_panel_" + knob.name).c_str(),&position,
                                              sizeof(position)) != 0;
}

void MapMachine::set_light_catalog(std::span<const Light> sources) {
    auto* light = compute ? compute->light() : nullptr;
    if (!light) return;
    std::set<LightCircuit::Source> identities;
    std::set<std::string> profiles,groups;
    for (const auto& source : sources) {
        if (source.profile.empty()) continue;
        identities.emplace(source.profile,source.group);
        profiles.insert(source.profile);
        groups.insert(source.group);
    }
    light->sources.assign(identities.begin(),identities.end());
    light->source_lists[0].assign(profiles.begin(),profiles.end());
    light->source_lists[1].assign(groups.begin(),groups.end());
}

LightMixValue MapMachine::light_mix(std::string_view profile, std::string_view group) const {
    const auto* light = compute ? compute->light() : nullptr;
    if (!light || profile.empty()) return {};
    const auto it = std::lower_bound(light->sources.begin(),light->sources.end(),
        std::pair{profile,group},[](const auto& source,const auto& key) {
            return std::pair<std::string_view,std::string_view>{source.first,source.second} < key;
        });
    if (it == light->sources.end() || it->first != profile || it->second != group) return {};
    const auto* value = light->mixer()+3*(it-light->sources.begin());
    return {value[0],value[1],value[2]};
}

uint64_t MapMachine::light_mix_revision() const {
    const auto* light = compute ? compute->light() : nullptr;
    return light && !light->sources.empty() ? uint64_t(light->selection()[4]) : 0;
}

std::vector<std::size_t> MapMachine::phong_emissive_order() const {
    const auto* board = compute ? compute->phong() : nullptr;
    if (!board) return {};
    const std::lock_guard lock(board->importance_lock);
    return board->emissive_order;
}

LightMixDisplay MapMachine::light_mix_display() const {
    LightMixDisplay result;
    const auto* light = compute ? compute->light() : nullptr;
    if (!light || light->sources.empty()) return result;
    const auto* selection = light->selection();
    result.grouped = selection[1] != 0;
    result.priority = selection[2] != 0;
    result.all = selection[3] != 0;
    result.revision = uint64_t(selection[4]);
    const auto& list = light->source_lists[result.grouped];
    for (std::size_t i=0; i<list.size(); ++i) {
        LightMixRow row{list[i],{},false,!result.all && std::size_t(selection[0]) == i};
        bool first = true;
        for (const auto& [profile,group] : light->sources) {
            if ((result.grouped ? group : profile) != row.name) continue;
            const auto value = light_mix(profile,group);
            if (first) row.value = value;
            else if (value.intensity != row.value.intensity || value.priority != row.value.priority ||
                     value.falloff != row.value.falloff) row.mixed = true;
            first = false;
        }
        result.rows.push_back(std::move(row));
    }
    return result;
}

LightBudget MapMachine::light_budget() const {
    const auto* light = compute ? compute->light() : nullptr;
    if (!light) return {};
    return {light_scene_limits.at(*light->columns<int64_t>("light_limit")),
            light_exposure_limits.at(*light->columns<int64_t>("exposure_limit"))};
}

double MapMachine::light_rate() const {
    const auto* light = compute ? compute->light() : nullptr;
    return light ? light->settings()[light_rate_slot] : 0.;
}

double MapMachine::light_phase() const {
    const auto* light = compute ? compute->light() : nullptr;
    return light ? *light->columns<double>("phase") : 0.;
}

std::optional<double> MapMachine::light_position(std::string_view action) const {
    const auto* light = compute ? compute->light() : nullptr;
    if (light && action == "light_limit")
        return double(*light->columns<int64_t>("light_limit"))/double(light_scene_limits.size()-1);
    if (light && action == "exposure_limit")
        return double(*light->columns<int64_t>("exposure_limit"))/double(light_exposure_limits.size()-1);
    const auto* panel = compute ? compute->light_controls() : nullptr;
    const auto found = std::find(light_adjustment_names.begin(),light_adjustment_names.end(),action);
    if (!panel || found == light_adjustment_names.end()) return std::nullopt;
    return panel->positions()[found-light_adjustment_names.begin()];
}

std::optional<LightSurface> MapMachine::light_surface() const {
    const auto* light = compute ? compute->light() : nullptr;
    if (!light) return std::nullopt;
    LightSurface surface;
    surface.gain = float(light->settings()[light_gain]);
    surface.hull_amount = float(light->settings()[light_hull]);
    std::copy_n(light->columns<double>("hull",3),3,surface.hull.begin());
    const auto* temperature = light->columns<double>("temperature",48);
    std::transform(temperature,temperature+48,surface.temperature.begin(),[](double kelvin) { return float(kelvin); });
    return surface;
}

void MapMachine::reset() {
    if (!root) return;
    if (blueprint_machine) {
        for (const auto& point : blueprint_machine->spawns()) if (point.local) spawn = point.room;
    }
    *field("at") = place(spawn);
    *field("revision") = 0;
    *field("step_pending") = 0;
}

double* MapMachine::occupant_feet() const {
    return static_cast<double*>(field_storage("occupant_feet", occupant_capacity * 3, "float64"));
}

std::string MapMachine::occupant_identity(std::size_t slot) const {
    const auto* first = field("occupant_identity", occupant_capacity * identity_bytes) + slot * identity_bytes;
    const auto* end = std::find(first, first + identity_bytes, 0);
    std::string name;
    name.reserve(end - first);
    for (; first != end; ++first) name += static_cast<char>(*first);
    return name;
}

std::int64_t MapMachine::occupant_slot(std::string_view identity) const {
    if (!occupant_capacity) return -1;
    const auto count = *field("occupant_count");
    if (count < 0 || static_cast<std::uint64_t>(count) > occupant_capacity)
        throw std::runtime_error("Invalid MapState occupant count");
    for (int64_t i = 0; i < count; ++i)
        if (occupant_identity(i) == identity) return i;
    return -1;
}

bool MapMachine::update_occupant(std::string_view identity, const Vec& feet, std::string_view room_name) {
    if (!occupant_capacity || identity.empty() || identity.size() >= identity_bytes ||
        identity.find('\0') != std::string_view::npos ||
        std::any_of(feet.begin(), feet.end(), [](double value) { return !std::isfinite(value); })) return false;
    auto slot = occupant_slot(identity);
    auto* count = field("occupant_count");
    auto* flags = field("occupant_flags", occupant_capacity);
    if (slot >= 0 && (flags[slot] & (MapOccupant::banned | MapOccupant::frozen))) return false;
    const auto region = place(std::string(room_name));
    if (slot < 0) {
        if (static_cast<std::uint64_t>(*count) == occupant_capacity) return false;
        slot = *count;
        auto* bytes = field("occupant_identity", occupant_capacity * identity_bytes) + slot * identity_bytes;
        std::fill_n(bytes, identity_bytes, 0);
        for (std::size_t i = 0; i < identity.size(); ++i) bytes[i] = static_cast<unsigned char>(identity[i]);
        ++*count;
    }
    field("occupant_room", occupant_capacity)[slot] = region;
    std::copy(feet.begin(), feet.end(), occupant_feet() + 3 * slot);
    return true;
}

std::vector<MapOccupant> MapMachine::occupants() const {
    if (!occupant_capacity) return {};
    const auto count = *field("occupant_count");
    if (count < 0 || static_cast<uint64_t>(count) > occupant_capacity)
        throw std::runtime_error("Invalid MapState occupant count");
    const auto selected = *field("occupant_selected");
    const auto* flags = field("occupant_flags", occupant_capacity);
    const auto* rooms = field("occupant_room", occupant_capacity);
    const auto* feet = occupant_feet();
    std::vector<MapOccupant> snapshot;
    for (int64_t i = 0; i < count; ++i) {
        if (flags[i] & MapOccupant::banned) continue;
        snapshot.push_back({occupant_identity(i), places.at(rooms[i]).name,
                            {feet[3*i], feet[3*i+1], feet[3*i+2]}, flags[i], i == selected, i});
    }
    return snapshot;
}

void MapMachine::sync_player(const Vec& eye, double eye_height) {
    if (!player.empty()) update_occupant(player, eye - Vec{0, eye_height, 0}, room());
}

bool MapMachine::player_frozen() const {
    const auto slot = occupant_slot(player);
    return slot >= 0 && (field("occupant_flags", occupant_capacity)[slot] & MapOccupant::frozen);
}

int MapMachine::seek_turn() const {
    return occupant_capacity ? static_cast<int>(*field("occupant_seek")) : 0;
}

MapDisplaySettings MapMachine::display_settings() const {
    if (!occupant_capacity) return {};
    return {static_cast<int>(*field("monitor_floor")), static_cast<int>(*field("monitor_zoom")),
            static_cast<int>(*field("monitor_pan_x")), static_cast<int>(*field("monitor_pan_y")),
            *field("monitor_follow") != 0};
}

bool MapMachine::console_action(MapConsoleAction action, int value) {
    if (!occupant_capacity) return false;
    // One command slot, read by the map chip on the house's next tick. A second
    // turn of the same control before then adds to it; a different one waits.
    auto& command = *field("panel_command");
    if (command && command != static_cast<int64_t>(action)) return false;
    *field("panel_value") = command ? *field("panel_value")+value : value;
    command = static_cast<int64_t>(action);
    return true;
}

bool MapMachine::console_panel_input(const std::string& pin, int steps) {
    if (!panel_registered || std::find(map_console_pins.begin(),map_console_pins.end(),pin) == map_console_pins.end())
        return false;
    const int64_t value = steps;
    return nodus_headless_canvas_port_publish(canvas,pin.c_str(),&value,sizeof(value)) != 0;
}

const std::string& MapMachine::room() const {
    return places.at(static_cast<std::size_t>(*field("at"))).name;
}

std::optional<int64_t> MapMachine::read_rest(std::string_view address, int port, std::string_view path) {
    const auto it = reads.find(path);
    if (address != ip || port != service_port || it == reads.end()) return std::nullopt;
    if (rest_route) {
        unsigned a{},b{},c{},d{};
        if (std::sscanf(ip.c_str(),"%u.%u.%u.%u",&a,&b,&c,&d) != 4 || (a|b|c|d) > 255)
            throw std::runtime_error("Invalid placed map IPv4 address");
        constexpr std::string_view board_suffix = "_board";
        if (!placement.ends_with(board_suffix)) throw std::runtime_error("Invalid map Ethernet board identity");
        const auto card = std::string_view(placement).substr(0,placement.size()-board_suffix.size());
        const auto result = rest_route->query(card,(int64_t(a)<<24)|(int64_t(b)<<16)|(int64_t(c)<<8)|d,port);
        if (!result || (*result)[1] != std::stoi(loopback.substr(loopback.rfind(':')+1))) return std::nullopt;
    }
    return *field(it->second.c_str());
}

void MapMachine::observe(const Vec& position, double height, double dt, bool already_stepped) {
    if (!root) return;
    traverse(position, height, dt, already_stepped);
    sync_player(position, height);
    if (auto* light = compute ? compute->light() : nullptr) {
        auto seed = light->map_seed;
        const auto add = [&seed](double value) { seed = (seed ^ uint32_t(std::llround(value*64.))) * 16777619u; };
        for (const auto& person : occupants())
            for (const auto axis : person.feet) add(axis);
        if (walk_world)
            for (const auto& pose : walk_world->poses)
                for (const auto value : pose) add(value);
        light->observed_seed = seed;
    }
}

std::optional<MapMachine::WalkCrossing> MapMachine::walk_crossing(
        int64_t at, const Vec& position, double height) const {
    const auto on = [&](const Place& p) {
        return std::any_of(p.surfaces.begin(), p.surfaces.end(), [&](const Support& s) {
            return std::abs(position[1] - height - s.origin[1]) < .075 && s.contains(position[0], position[2]);
        });
    };
    if (on(places.at(static_cast<std::size_t>(at)))) return std::nullopt;
    double distance = std::numeric_limits<double>::infinity();
    int64_t selected = -1, target = -1;
    bool outgoing = true;
    for (std::size_t i = 0; i < crossings.size(); ++i) {
        const auto& edge = crossings[i];
        const auto from = place(edge.from), to = place(edge.to);
        if (from != at && to != at) continue;
        const auto next = from == at ? to : from;
        if (!on(places[static_cast<std::size_t>(next)])) continue;
        const auto delta = edge.approach - position;
        if (dot(delta, delta) >= distance) continue;
        distance = dot(delta, delta);
        selected = static_cast<int64_t>(i);
        target = next;
        outgoing = from == at;
    }
    if (selected < 0) return std::nullopt;
    return WalkCrossing{selected,target,outgoing};
}

void MapMachine::traverse(const Vec& position, double height, double dt, bool already_stepped) {
    if (*field("step_pending")) return;   // the previous crossing has not run yet
    const auto crossing = walk_crossing(*field("at"),position,height);
    if (!crossing) return;
    *field("target") = crossing->target;
    *field("relationship") = crossing->index;
    *field("outgoing") = crossing->outgoing;
    *field("expected_revision") = *field("revision");
    *field("step_pending") = 1;
}
} // namespace studio
