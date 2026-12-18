#pragma once
#ifdef STUDIO_MACHINE_ROW
#error "Machine code cannot include studio_map_machine.h: a machine reads its pins, its own table and the system calls it drives, never the shell."
#endif

#include "studio_property_scene.h"
#include "studio_terrain.h"
#include "studio_slime.h"
#include "studio_view_rack.h"
#include "nodus_headless_abi.h"
#include "machine_table.h"
#include "machines/machine_signals.h"
#include "machines/phong_board.h"
#include "machines/light_board.h"
#include "machines/walk_signals.h"
#include "machines/inventory.h"
#include "machines/house_map.h"
#include "machines/hal_panel.h"
#include "machines/rest_rows.h"
#include "machines/energy_link.h"
#include "machines/heavens_ephemeris.h"
#include "machines/heavens_atmosphere.h"
#include "machines/heavens_clouds.h"
#include "machines/garden_irrigation.h"
#include "machines/pond_fountain.h"
#include "machines/pond_ground.h"

#include <cstdint>
#include <atomic>
#include <bit>
#include <iosfwd>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string_view>

class ITool;
namespace nodus::gpu { class TensorStateLibraryTool; }

namespace studio {
class ComputeRack;
class RestRouteService;
class BlueprintMachine;
class VideoMatrix;

// The Game Events board resolves simultaneously reachable panels in this order.
enum class GamePopup : std::uint8_t {
    memory, irrigation, power, booklet, clock, geometry, output,
    catalogue, rack_stock, circuit, sketchbook, binder, notebook, inventory, office_profile, bulletin, energy, vane, none
};
using GamePopupOffers = std::uint32_t;
constexpr GamePopupOffers popup_offer(GamePopup popup) {
    return GamePopupOffers{1} << static_cast<unsigned>(popup);
}
constexpr GamePopup preferred_popup(GamePopupOffers offered) {
    const auto eligible=offered & (popup_offer(GamePopup::none)-1);
    return eligible ? static_cast<GamePopup>(std::countr_zero(eligible)) : GamePopup::none;
}

struct MapOccupant {
    enum Control : std::int64_t { frozen = 1, muted = 2, banned = 4 };
    std::string identity, room;
    Vec feet;
    std::int64_t flags{};
    bool selected{};
    std::int64_t slot{};
};

struct PhongView {
    Vec eye, direction;
    double fov, aspect, exposure;
};

enum class PhongRenderer { sdl, library };

struct PhongPanelSettings {
    double exposure_trim{};
    double shadow_radius{1.};
    bool full_shadows{};
    int samples{};
    // The REDRAW KEY knob: a camera feed is drawn again only when its change key moved. Full keys on everything
    // the draw reads; narrow on the camera, the scene-change flag and the in-scene screens only.
    bool narrow_redraw{};
};

// What the Phong panel's switches and dials mean to the draw, and the digits it shows: from the board's panel record.
PhongPanelSettings phong_panel_settings(const machines::PhongPanelState& panel);
// One feed lane's settings (machines::phong_lanes: player, studio, map, slime).
PhongPanelSettings phong_lane_settings(const machines::PhongPanelState& panel, int lane);
std::array<int,30> phong_panel_digits(const machines::PhongPanelState& panel);

struct HdrOutput {
    double peak{}, scale{};
};

class StudioStillJob {
public:
    static constexpr std::string_view success = "NODUS_STUDIO_STILL_COMPLETE";
    struct Preview { std::vector<float> pixels; double peak{}, exposure{}; };
    virtual ~StudioStillJob() = default;
    virtual std::string request() const = 0;
    virtual std::optional<Preview> preview() const = 0;
    virtual void normalized(HdrOutput output, std::uint64_t linear, std::uint64_t hdr) = 0;
    virtual void complete(bool success) = 0;
};

struct HdrMonitorFrame {
    static constexpr int width = 640, height = 360;
    struct Fit { int width, height, left, top; };
    static Fit fit(int source_width, int source_height);
    std::vector<std::uint8_t> pixels;
    std::uint64_t revision{};
};

std::uint8_t studio_hdr_display_sample(float sample, double scale);

struct LightSurface {
    Vec hull{};
    std::array<float,48> temperature{};
    float gain{.025f}, hull_amount{1.f};
    bool operator==(const LightSurface&) const = default;
};

struct LightBudget {
    static constexpr int max_sources = 500;
    int lights = 100;
    int exposures = 100;
};

struct LightMixValue {
    double intensity{1.}, priority{}, falloff{2.};
};

struct LightMixRow {
    std::string name;
    LightMixValue value;
    bool mixed{}, selected{};
};

struct LightMixDisplay {
    std::vector<LightMixRow> rows;
    bool all{}, grouped{}, priority{};
    uint64_t revision{};
};

// What Light says: its state and source mix, read against its sources (fixed at boot). The map machine reads
// its mirror into one; a Phong job reads the lighting record the board put in the library into one.
struct LightReading {
    using Source = std::pair<std::string,std::string>;
    const std::vector<Source>* sources{};
    const std::array<std::vector<std::string>,2>* source_lists{};
    studio::machines::LightState state{};
    std::vector<double> mix;
    LightMixValue value(std::string_view profile, std::string_view group) const;
    uint64_t revision() const;
    LightMixDisplay display() const;
    LightBudget budget() const;
    LightSurface surface() const;
    // The lighting record (a LightState, then the mix): false if it does not fit the sources.
    bool read(std::span<const std::uint8_t> record);
};

class MapMachine {
public:
    void install_still_source(std::function<std::unique_ptr<StudioStillJob>()> source);
    // The Phong jobs on a graphics worker: device, then the job (machines::PhongJob).
    using PhongJobFactory = std::function<std::unique_ptr<ITool>(nodus::gpu::TensorStateLibraryTool&, std::size_t,
                                                                 std::uint64_t)>;
    static constexpr std::uint64_t phong_card = 8, phong_frame = 1000;
    void install_phong_worker(PhongJobFactory factory);
    bool phong_worker_connected() const;
    // An order the Phong board placed is still with the worker (one is in flight until it finishes).
    bool phong_order_in_flight() const;
    bool phong_render_cable_seated() const;
    std::optional<std::size_t> phong_render_cable_part() const;
    static constexpr std::uint64_t phong_image = 1020;
    // A slime frame order: the slime's own low-priority job on the Phong board's auxiliary input.
    static constexpr std::uint64_t phong_slime = 1040;
    // The resolve chip's view inputs for the render job, one per view (direct, walker's eye, selected head): the
    // view signal the board carried from the Player Camera, length first.
    static constexpr std::uint64_t phong_view = 1060;
    // The resolve chip's screen inputs for the render job: the newest frame on the projector's wire (0) and on the
    // Lab TV's wire (1), as each receiver sent it to the Phong board. No signal is an empty frame.
    static constexpr std::uint64_t phong_screens = 1080;
    // The draw's state inputs: record k (machines::PhongStateInput) at phong_state + k.
    static constexpr std::uint64_t phong_state = 1100;
    static constexpr std::uint64_t phong_objects = 2000;
    static constexpr int projector_screen = 0, lab_tv_screen = 1;
    // A screen input as the resolve chip last stored it; empty before the render job exists.
    VideoFrame phong_screen(int screen) const;
    bool queue_phong_image(std::uint64_t image);
    bool spool_phong_image(std::string_view address, int port, std::string_view path, std::uint64_t image);
    void service_phong_images(std::string_view adapter, std::mutex& scene_access, const std::atomic<std::uint64_t>& finished);
    bool submit_phong(std::string_view adapter, const std::array<double,4>& frame, std::mutex& scene_access,
                      const std::atomic<std::uint64_t>& finished, bool wait = true);
    MapMachine();
    ~MapMachine();
    void record(const std::string& key, std::istream& row);
    void boot(const std::filesystem::path& folder);
    bool boot_walk(std::shared_ptr<WalkWorld> state, int avatar_pose = 0);
    std::optional<int> walk(const WalkCommand& command,bool route_receiver=true,std::function<void(int)> then={});
    bool has_ai_walk() const { return !walk_ai_board.empty(); }
    bool has_ai_receivers() const { return !walk_ai_receiver_board.empty(); }
    void set_ai_receivers_swapped(bool swapped) { ai_receivers_swapped=swapped; publish_ai_swap(); }
    bool submit_ai_walk(const WalkCommand& command);
    const std::optional<ViewPose>& event_view_pose() const { return event_view; }
    std::shared_ptr<WalkWorld> release_walk();
    void resume_walk(std::shared_ptr<WalkWorld> state);
    const WalkWorld& walking() const;
    const std::string& walk_identity() const { return walk_board; }
    std::uint64_t walk_commands() const { return walk_count; }
    bool resident_installed() const { return resident_rack.graph != nullptr; }
    int resident_avatar_pose() const { return resident_rack.avatar_pose; }
    bool resident_submit(const WalkCommand& command);
    std::optional<std::array<double,8>> resident_receipt();
    bool resident_service_submit(std::string_view request);
    std::optional<std::string> resident_service_reply();
    void verify_resident_bridge(std::ostream& report);
    // The relay avatar link: an agent's orders arrive at the Resident's relay address through the SpeakToMe
    // Bridge, go to the Resident's order port one at a time, and each receipt goes back to its sender.
    const std::string& avatar_status() const { return avatar_link.status; }
    void suspend_walk_for_verification();
    void reset();
    void idle(double dt);
    void frame(double dt);
    // True once the Blueprint fiber has delivered the property (always, without a Blueprint machine).
    // Until then frame() runs the house's tick and nothing else.
    bool property_received() const;
    void observe(const Vec& position, double height, double dt, bool already_stepped = false);
    void sync_player(const Vec& eye, double eye_height);
    bool update_occupant(std::string_view identity, const Vec& feet, std::string_view room);
    std::vector<MapOccupant> occupants() const;
    bool console_action(MapConsoleAction action, int steps = 0);
    bool console_panel_input(const std::string& pin, int steps);
    bool tone_control(const std::string& owner, const std::string& pin, int steps);
    bool tone_powered(const std::string& owner) const;
    void set_house_power(HousePower* power) { house_power_ = power; }
    // The garden's irrigation runs as a machine on the house canvas: its starting state is handed over before the
    // house boots it; the shell sends its hands' orders and takes its newest state off its port.
    void set_irrigation(const studio::machines::IrrigationModel& model) { irrigation_seed_ = model; }
    bool send_irrigation(const studio::machines::IrrigationOrder& order);
    std::unique_ptr<studio::machines::IrrigationModel> take_irrigation();
    // The pond's fountain runs as a machine on the house canvas: its laws' files and card slots are handed over
    // before the house boots it; the shell sends its hands' orders and takes its newest state off its port.
    struct PondSeed {
        std::array<std::string,4> library, entry, board;
        studio::machines::PondSetup setup;
    };
    void set_pond(PondSeed seed) { pond_seed_ = std::move(seed); }
    // The ground under the pond runs as a machine on the house canvas, beside the fountain: its structure cards are
    // named before the house boots it; the shell sends its hands' orders and takes its states off its port.
    struct GroundSeed { std::array<std::string,2> cards; double walker_radius{}; };
    void set_ground(GroundSeed seed) { ground_seed_ = std::move(seed); }
    bool send_ground(const studio::machines::GroundOrder& order);
    std::unique_ptr<studio::machines::GroundState> take_ground();
    bool pond_fill_wired() const { return !pond_float_endpoints[0].empty() && !pond_float_endpoints[1].empty(); }
    bool send_pond(const studio::machines::PondOrder& order);
    std::optional<studio::machines::PondState> take_pond();
    void sample_house_power();
    // The house power machine's newest state, off its port, into the shell's view. True when the view changed.
    bool take_house_power();
    // The energy controller's reading, as it last left the house canvas's energy_state port.
    bool take_energy();
    // The heavens' latest sky, taken off its port; and the real moment game time began, put on the epoch port.
    bool take_sky();
    const studio::machines::SkyState* sky() const { return sky_ ? &*sky_ : nullptr; }
    // The atmosphere's sky texture, as it last left the house canvas's heavens_sky port (null until the first).
    bool take_sky_texture();
    const studio::machines::SkyTexture* sky_texture() const { return sky_texture_.get(); }
    // The cloud board's texture, as it last left the house canvas's heavens_clouds port (null until the first).
    bool take_cloud_texture();
    const studio::machines::CloudTexture* cloud_texture() const { return cloud_texture_.get(); }
    bool has_heavens() const { return heavens_.table>=0; }
    void set_weather_vane(const studio::machines::VaneSettings& vane);
    const studio::machines::EnergyReading* energy_reading() const { return energy_reading_ ? &*energy_reading_ : nullptr; }
    void observe_office_timing(NodusHeadlessGraph* graph);
    std::optional<std::size_t> table_field_bytes(NodusHeadlessGraph* graph, int module) const;
    bool tone_panel_connected(const std::string& owner) const;
    std::optional<double> tone_frequency(const std::string& owner) const;
    std::vector<std::pair<std::string, int>> rack_table_modes(const std::string& rack) const;
    bool set_rack_table_mode(const std::string& rack, const std::string& table, int mode);
    bool set_rack_policy(const std::string& rack, int mode);
    std::vector<std::pair<std::string,int>> machine_table_modes(std::string_view owner) const;
    bool set_machine_table_mode(std::string_view owner, std::string_view table, int mode);
    NodusHeadlessGraph* house_graph() const { return root.get(); }
    std::filesystem::path clock_table_product(const NodusHeadlessGraph* graph, int module,
                                               const std::filesystem::path& folder) const;
    void apply_initial_table_modes();
    void verify_initial_table_modes(std::ostream& receipt) const;
    void boot_inventory(std::span<const InventoryPart> parts);
    bool select_inventory_slot(int number);
    bool equip_inventory_item(std::size_t index);
    int use_inventory_part(std::size_t index, std::function<void(int)> then = {});
    int place_inventory_part(std::function<void(int)> then = {});
    bool place_portable_item(std::size_t item);
    using EditWork=std::array<double,11>;
    using EditResult=std::array<double,4>;
    // The Room edit card is asked by putting work on its pins. `pending` means the work waits for the house tick
    // to run the card; the same question asked after that tick reads the answer.
    enum class Card { pending, refused, answered };
    Card edit_property(const EditWork& work, EditResult& result);
    struct SoilResult {
        double mass, overhead, packed_height, mound, cavity;
    };
    bool excavation_ready() const { return excavation_card; }
    Card edit_soil(const std::array<double,6>& work, SoilResult& result);
    Card edit_clearance(double margin);
    bool route_game_event(void* event,std::size_t size);
    GamePopup request_game_popup(GamePopupOffers offered);
    std::optional<double> pond_card_output(std::string_view board,std::span<const double> work);
    bool socket_card_outputs(std::string_view board,std::span<const double> work,std::span<double> outputs);
    bool socket_card_active(std::string_view board) const;
    std::string next_pond_clock_source(const std::string& current) const;
    std::optional<double> pond_clock_hz(const std::string& source);
    bool pond_fill_contact(bool closed);
    const TerrainGeometry* terrain_geometry(TerrainReceiver receiver) const;
    const TerrainGeometry* terrain_geometry(TerrainReceiver receiver,const Vec& origin) const;
    void extend_terrain_depth(double bottom);
    bool room_edit_card_ready() const { return bool(edit_card); }
    bool save_socketed_cards(const std::filesystem::path& folder) const;
    bool mounted_room_edit_card(std::size_t item) const;
    int collect_fabricator_output(std::size_t index);
    struct FabricatorPickup { int64_t number; std::string identity, name, revision; };
    std::optional<FabricatorPickup> next_fabricator_pickup() const;
    void register_fabricator_pickup(const FabricatorPickup& pickup, std::size_t index);
    struct PrintPickup { std::size_t part; int serial; };
    std::optional<PrintPickup> next_print_pickup() const;
    void register_print_pickup(const PrintPickup& pickup, std::size_t index, std::string revision);
    struct ProgrammedPickup {
        std::uint64_t job;
        int site;
        std::size_t part;
        std::string label, board;
        std::filesystem::path receipt;
        bool factory{};
    };
    const std::optional<ProgrammedPickup>& next_programmed_pickup() const;
    void register_programmed_pickup(std::size_t index);
    std::optional<std::size_t> programmed_chip_in_socket(int site) const;
    std::vector<ProgrammedPickup> saved_socketed_cards(const std::filesystem::path& folder) const;
    std::vector<ProgrammedPickup> default_structure_cards(const std::filesystem::path& folder) const;
    void stage_saved_card(const ProgrammedPickup& product);
    void register_restored_programmed_card(const ProgrammedPickup& product,std::size_t index,bool in_programmer);
    void register_restored_workpiece(std::size_t index,std::string revision);
    void reattach_restored_fabricator_pickup(const FabricatorPickup& pickup,std::size_t index);
    void restore_saved_card_slot(std::size_t item);
    const ProgrammedPickup* programmed_chip(std::size_t index) const;
    bool dimmer_control(std::string_view owner, std::string_view pin, int steps);
    std::optional<double> dimmer_voltage(std::string_view board, std::size_t channel) const;
    int prints_in_tray(std::size_t part) const;
    std::optional<int> printer_filament(std::string_view owner) const;
    bool fabrication_output_ready(std::size_t index) const;
    std::span<const int64_t> inventory_output_released() const;
    std::uint64_t output_revision() const { return inventory_output_revision; }
    std::optional<std::size_t> bench_inventory_part() const;
    void translate_inventory_pose(int pose, const Vec& offset);
    void set_inventory_pose(int pose, const Mat& transform);
    std::span<const int64_t> inventory_slots() const;
    int inventory_selection() const;
    bool inventory_carried_here(std::size_t index) const;
    std::span<const int64_t> inventory_owners() const;
    using InventoryReload = std::map<std::string,std::vector<int64_t>>;
    InventoryReload inventory_for_reload() const;
    void restore_inventory_for_reload(const InventoryReload& state);
    bool deposit_construction_part(std::size_t index);
    bool withdraw_construction_part(std::size_t index);
    void restore_construction_part(std::size_t index);
    std::span<const int64_t> installed_panel_boards() const;
    bool player_frozen() const;
    int seek_turn() const;
    MapDisplaySettings display_settings() const;
    std::optional<int64_t> read_rest(std::string_view address, int port, std::string_view path);
    const std::string& identity() const { return placement; }
    const std::string& room() const;
    const std::string& game_address() const { return ip; }
    int game_port() const { return service_port; }
    const std::string& rest_address() const { return loopback; }
    void verify_compute(std::ostream& receipt);
    bool sheet_control(std::string_view owner, std::string_view pin, std::string& feedback);
    struct SheetPhase {
        std::string name, tape, program;
        double duration{};
        std::vector<double> origin;
    };
    struct SheetOrder {
        std::size_t item{};
        std::string face, revision;
        Vec minimum, maximum;
        std::vector<float> mesh;
        std::vector<SheetPhase> phases;
    };
    std::vector<SheetOrder> prepared_sheet_order() const;
    void load_sheet_order(std::vector<SheetOrder>& orders);
    struct PcbSurface {
        std::string board, revision, material;
        unsigned detail{};
        std::vector<float> vertices;
    };
    std::vector<PcbSurface> prepared_pcbs(std::string_view face) const;
    struct HarnessOrder {
        std::vector<PcbSurface> surfaces;
        std::vector<InventoryPart::Grip> grips;
    };
    std::map<std::string,HarnessOrder> prepared_harnesses() const;
    void update_panel_mounts(const std::map<std::size_t,std::string>& revisions);
    struct SheetStatus {
        double started, completed, duration, elapsed_step;
        int phase, cursor;
        bool held;
        std::string_view source, stage, job, recipe;
    };
    std::optional<SheetStatus> sheet_status(std::string_view owner) const;
    void step_sheet_for_verification(double dt);
    bool has_notebook() const;
    std::size_t notebook_count() const;
    std::string_view notebook_label() const;
    std::string_view notebook_board() const;
    bool math_notebook() const;
    std::string math_notebook_mapping() const;
    using Reply = std::function<void(const std::string&)>;
    void fabricate_math_notebook(Reply then);
    bool select_math_notebook();
    void print_preset(std::string_view recipe, Reply then);
    bool printer_wifi_associated();
    struct PreparedPrint { std::size_t part{}; std::string label,revision; std::vector<float> vertices; };
    void prepare_print(std::string_view source,std::string_view key,
                       std::function<void(PreparedPrint)> done, Reply failed);
    void cycle_notebook(int direction);
    std::string notebook_source() const;
    void save_notebook(std::string_view source) const;
    PanelOffsets panel_draft_offsets(std::string_view machine, const PanelOffsets& initial) const;
    void save_panel_draft(std::string_view machine, const PanelOffsets& offsets) const;
    bool has_panel_order() const { return panel_order.table >= 0; }
    // The generator panel's card: Engine Sim's generator set as a Python chip on the house canvas. Its start
    // contact and load demand go on its ports before the house tick; its reading is taken off them after.
    struct GeneratorCardReading {
        double rpm{}, crank_angle_deg{}, phase_v{}, line_v{}, frequency_hz{}, output_w{}, fuel_frac{};
        bool running{};
    };
    bool has_generator_card() const { return generator_card.table >= 0; }

    GeneratorCardReading generator_reading() const;
    bool has_fabricator_jobs() const { return panel_order.period != nullptr; }
    bool has_fabricator_pickups() const { return panel_order.offered != nullptr; }
    bool has_office_stock() const { return panel_order.stock; }
    bool learning_ready() const;
    using HalSource = studio::machines::HalSource;
    using HalLampPins = studio::machines::HalLampPins;
    using HalPacket = studio::machines::HalPacket;
    bool hal_input(int channel, HalSource frame);
    bool hal_tensor(std::string_view source, uint64_t handle, std::string_view path={});
    std::string hal_status() const;
    bool hal_active(std::string_view key) const;
    std::array<double,3> hal_rgb(std::string_view key) const;
    void attach_hal_geometry(std::shared_ptr<const std::vector<float>> data) { hal.geometry=std::move(data); ++hal.geometry_id; hal.latest[2]={}; }
    void verify_hal(std::ostream& report);
    std::string learning_control(std::string_view action);
    const auto& learning_state() const { return nn; }
    // Fabricator Server requests post into the server's mailbox slots; each reply runs `then`.
    void stock_command(std::string_view request, Reply then = {});
    enum class PaperResult { offline, printed, jammed, open, empty, cleared, ready };
    void office_paper_request(std::int64_t order, bool cover_open, std::function<void(PaperResult)> then);
    bool office_paper_jammed() const;
    void register_paper_pickup(std::size_t index);
    void register_office_parcel(std::size_t index, std::string identity);
    bool load_stock_parcel(std::size_t index, std::string_view location, Reply then);
    // Verification only: post, then run ordinary game frames until the reply arrives.
    std::string await_server_for_verification(const std::function<void(Reply)>& post);
    void prepare_panel_order(std::string_view machine, const PanelOffsets& offsets, Reply then = {});
    bool has_circuit_editor() const { return panel_order.circuit_request != nullptr; }
    std::string circuit_draft(std::string_view seed) const;
    void save_circuit_draft(std::string_view source) const;
    void run_circuit_draft(bool bench_check, Reply then = {});
    std::string fabricator_status() const;
    int fabricator_completed() const;
    void step_fabricator_for_verification(double dt);
    bool programmer_owner(std::string_view owner) const;
    bool program_notebook(std::string& feedback);
    std::string notebook_status() const;
    void phong_profile(const std::array<double,6>& samples);
    PhongRenderer phong_renderer() const;
    PhongRenderer phong_renderer_requested() const;
    std::array<int,30> phong_digits() const;
    PhongPanelSettings phong_panel() const;
    // The FEED LANE switch's lane and that lane's settings (what the knobs show).
    PhongPanelSettings phong_selected_lane() const;
    int phong_lane() const;
    bool phong_control(std::string_view action, int steps);
    // The Joystick Reader's PAD selector: Off, Pad 1, Pad 2.
    bool joystick_control(std::string_view action, int steps);
    std::optional<double> joystick_position(std::string_view action) const;
    // forward, strafe, look x/y in mouse counts, look x/y in radians, action flags, present.
    using PlayerControl = signals::PlayerControl;
    // The Game I/O controller chip and the Joystick Reader move the player inside the house tick.
    bool player_on_machines() const { return player_wired; }
    // The two things only the window's main thread can read: mouse motion and whether the game holds the cursor.
    // The system-call bridge's SDL dump onto the house's boundary port; false while the port is full.
    // The top canvas of the house's tree: where the shell looks for the contract's canvas ports
    // (nodus_shell_contract.h).
    NodusHeadlessGraph* tree() const;
    std::optional<double> phong_position(std::string_view action) const;
    bool has_hdr() const;
    HdrOutput run_hdr(const std::vector<float>& samples, int width, int height, double ev,
                      std::optional<float> measured_peak);
    const HdrMonitorFrame* hdr_monitor(int layer) const;
    bool hdr_control(std::string_view action, int steps);
    int hdr_capture_status() const;
    std::optional<double> hdr_position(std::string_view action) const;
    bool light_control(std::string_view action, int steps);
    bool light_panel_control(std::string_view action, int steps);
    LightBudget light_budget() const;
    void set_light_catalog(std::span<const Light> sources);
    LightMixValue light_mix(std::string_view profile, std::string_view group) const;
    LightMixDisplay light_mix_display() const;
    uint64_t light_mix_revision() const;
    std::vector<std::size_t> phong_emissive_order() const;
    // Light's reading from the shell's mirror; its sources for reading the board's lighting record.
    std::optional<LightReading> light_reading() const;
    std::optional<LightSurface> light_surface() const;
    double light_phase() const;
    double light_rate() const;
    std::optional<double> light_position(std::string_view action) const;
    BlueprintMachine* blueprint() const { return blueprint_machine.get(); }
    bool slime_control(std::string_view action, int steps);
    bool is_dt_table(const NodusHeadlessGraph* graph, int module) const;
    bool dt_local_clock() const;
    VideoMatrix* dt_video_matrix() { return dt_video_matrix_.get(); }
    const VideoMatrix* dt_video_matrix() const { return dt_video_matrix_.get(); }
    bool adjust_table_cadence(NodusHeadlessGraph* graph,int module,int steps);
    struct RoomClockReading {
        std::string room;
        double seconds{}, rate{}, effective_rate{};
        int distance{-1};
    };
    std::vector<RoomClockReading> room_clocks() const;
    // A room's own local time, if the house clock runs it; it passes slower the farther the player is.
    std::optional<double> room_seconds(std::string_view room) const;
    bool adjust_room_clock(std::string_view room,int steps);
    bool toggle_room_priority();
    bool toggle_room_scheduling();
    bool room_priority_enabled() const;
    bool room_scheduling_enabled() const;
    int room_gate_ratio() const;
    bool adjust_room_gate(int steps);
    std::uint64_t scheduled_toy_steps() const;
    void verify_room_timing(std::ostream& report);
    std::optional<double> slime_position(std::string_view action) const;
    const SlimeGeometry* slime_geometry() const;
    std::string slime_readout(std::string_view action) const;
    void verify_slime(std::ostream& receipt, const std::function<void(std::string_view,int)>& use_control);
    VideoMatrix* video_matrix() const { return video_matrix_.get(); }
    ViewRack* views() const { return view_rack.get(); }

private:
    struct InitialTableMode {
        std::string owner, table;
        std::vector<std::pair<std::string,int>> matches;
    };
    std::vector<InitialTableMode> initial_table_modes;
    struct Place {
        std::string name;
        std::vector<Support> surfaces;
    };
    struct Crossing {
        std::string name, from, to;
        Vec approach;
    };
    struct WalkCrossing { std::int64_t index, target; bool outgoing; };
    struct OccupantSpawn {
        std::string identity, room;
        Vec eye;
        bool local{};
    };
    struct ToneControl {
        std::string field;
        double increment{};
        int positions{};
    };
    struct CardPowerMetrics {
        std::size_t field_bytes{};
        double timed_seconds{};
        bool timing_sampled{};
    };
    struct ToneGenerator {
        std::string board, product;
        std::map<std::string, ToneControl> controls;
        NodusHeadlessGraph* graph{};
        int table{-1};
        std::uint64_t silence{};
        double period{}, rate{};
        int control_target{-1};                          // its controls' target on the control desk
        std::array<double,2> inlets_sent{NAN,NAN};       // mains and analog supply last sent
        CardPowerMetrics power;
        double* scalar(const std::string& field) const;
        bool request_mode(int mode) const;
    };
    struct LearningRack {
        std::string owner, product;
        NodusHeadlessGraph* graph{};
        std::map<std::string,std::size_t> seats;
        std::array<double,12> x{};
        std::array<double,8> target{};
        std::array<std::uint64_t,4> inputs{};
        std::array<double,6> weights{};
        std::array<double,2> bias{};
        std::array<double,4> prediction{};
        bool loaded{}, enabled{}, request{}, training{}, batching{};
        unsigned pending{}, inferences{}, updates{};
        std::string status;
    } nn;
    struct Hal {
        std::string board, chip, nic;
        int64_t address{}, port{}, local{};
        std::optional<size_t> socket;
        std::shared_ptr<const std::vector<float>> geometry;
        std::map<std::string,std::string,std::less<>> led;
        std::array<std::array<double,3>,7> pins{{
            {0.,0.,1.},{120.,1.,.5},{1.,0.,0.},{40.,1.,.5},{0.,0.,1.},{40.,1.,.5},{0.,1.,0.}
        }};
        std::vector<int> order;
        std::array<HalSource,5> latest{};
        HalPacket received{};
        uint64_t geometry_id{}, serial{}, revision{1}, submitted{}, replies{}, motions{};
        bool enabled{}, connected{true}, powered{}, geometry_posted{};
        studio::machines::HalSupply supply_sent{0xff};
        LearningRack policy;
    } hal;
    void mount_learning(LearningRack& machine,NodusHeadlessGraph* house,const std::filesystem::path& folder);
    void feed_learning(LearningRack& machine);
    void receive_learning(LearningRack& machine);
    void boot_hal(NodusHeadlessGraph* house);
    void feed_hal();
    void receive_hal();
    void boot_learning(NodusHeadlessGraph* house,const std::filesystem::path& folder);
    void feed_learning();
    void receive_learning();
    bool learning_batch(const std::string& response);
    void request_learning_batch(bool first);
    void boot_tones(NodusHeadlessGraph* house, const std::filesystem::path& folder);
    void feed_tones();
    std::map<std::string, ToneGenerator> tones;
    std::vector<std::string> tone_tools;

    struct SocketedBoard {
        std::string product;
        nodus::machine::MachineTable design;
        std::string factory_firmware;
        NodusHeadlessGraph* graph{};
        int table{-1};
        std::optional<std::size_t> seat, chassis, active_chip;
        std::string work_gate;     // its work request gate: the chip runs once per request
        std::string report;        // its outputs, watched and sent on a wire when they change
        std::map<std::string,double,std::less<>> outputs;   // what the report wire last carried
        std::map<std::string,double,std::less<>> inputs_sent;
        std::string timing_card;   // the board's timing card row: it lets the chip run and writes its time step
        std::string controls;      // its controls row, the last gate: knobs, switches and inlets arrive on its wire
        int desk_pin{-1};          // its wire's pin on the house's control desk
        std::array<double,3> inlets_sent{NAN,NAN,NAN};   // mains, line, analog supply last sent
        std::vector<std::string> gates() const {
            std::vector<std::string> rows;
            for (const auto* gate:{&timing_card,&report,&work_gate,&controls}) if (!gate->empty()) rows.push_back(*gate);
            return rows;
        }
        bool cabled{};             // a cabled socket: its chip is bound with its contacts, and cables go on them
        std::uint64_t evaluations{};
        CardPowerMetrics power;
        std::span<double> field(const char* name) const;
    };
    std::map<std::string,SocketedBoard,std::less<>> socketed_boards;
    HousePower* house_power_{};
    std::map<NodusHeadlessGraph*,bool> power_timing_;
    NodusHeadlessGraph* office_timing_graph_{};
    double power_sample_time_{};
    void receive_board_reports();
    void boot_socketed_boards(NodusHeadlessGraph* house,const std::filesystem::path& folder,
                              const BlueprintMachine::Endpoint& desk,std::string_view desk_owner);
    void refresh_socketed_boards();
    // Fits a timing card ahead of a board's chip: registers its row, fed by the clock of the owner's room, and returns
    // the row's tool id. step_field is the field it writes on a granted turn.
    std::string fit_timing_card(const std::string& identity,NodusHeadlessGraph* graph,int table,
                                const std::filesystem::path& folder,const char* step_field);
    // Puts a table's first row on the house clock: its pin 0 is wired from the clock of the owner's room.
    void subscribe_room_clock(const std::string& identity,NodusHeadlessGraph* graph,int table,int row=0,int input=0);
    // A card table with one plugin chip: the timing card, then the chip.
    void card_ahead_of_chip(const std::string& identity,NodusHeadlessGraph* graph,int table,const std::string& chip,
                            const std::filesystem::path& folder,const char* step_field);
    // Verification moves a room's clock on by `seconds` at the house clock's next tick, ahead of the room's rate.
    void advance_room_clock(std::string_view owner,double seconds);

    struct SheetMotion {
        struct Job {
            std::string name, label;
            int stock{};
            std::vector<SheetPhase> phases;
            int filament{};
        };
        std::string schema, descriptor, source, tool;
        int stock{-1};
        int filament{};
        std::vector<Job> jobs;
        NodusHeadlessGraph* graph{};
        int table{-1};
        CardPowerMetrics power;
        template<class T> std::span<T> field(const char* name, std::string_view type) const;
        std::size_t selected() const;
        std::size_t slot(std::string_view name) const;
        double count(const char* field, std::size_t job) const;
        void load_job(std::size_t job) const;   // at boot only; while the house runs, mail_sheet_job
        int mail_row{-1};                       // its mail slot: jobs, recipe and costs arrive on its wire
    };
    void boot_sheet_motion(NodusHeadlessGraph* house, const std::filesystem::path& folder);
    struct PrinterWifi {
        NodusHeadlessGraph* graph{};
        std::vector<std::pair<std::string,std::string>> boards;
        std::vector<std::string> plugs;
        std::vector<std::size_t> inventory;
        std::array<std::string,2> firmware;
        GP_CanvasEdgeDesc command{}, radio{}, reply{};
        std::vector<GP_CanvasEdgeDesc> laser_links;
        std::string laser_owner, laser_descriptor, laser_firmware;
        std::int64_t paper_remaining{500};
        int slots{};
        bool separator_pad{};
        bool associated{};
        using Then = std::function<void(bool,PaperResult)>;
        struct Flight { std::array<std::int64_t,6> packet{}; std::size_t bytes{}; std::uint64_t token{}; Then then; };
        std::deque<Flight> flights;   // orders on the air, oldest first
        std::span<std::int64_t> paper_state() const;
    } printer_wifi,paper_wifi;
    void boot_printer_wifi(PrinterWifi& wifi,NodusHeadlessGraph* house,const std::filesystem::path& folder,
                           const char* label);
    void post_printer_wifi(PrinterWifi& wifi,std::int64_t order,bool cover_open,PrinterWifi::Then then);
    void receive_printer_wifi(PrinterWifi& wifi);
    bool printer_wifi_associated(PrinterWifi& wifi);
    bool custom_print_ready{};
    void feed_sheet_motion();
    void publish_sheet_motion();
    const SheetMotion* sheet_card(std::string_view owner) const;
    std::map<std::string, SheetMotion> sheet_motion;
    struct SheetOutput { const SheetMotion* card{}; std::size_t job{}; };
    std::map<std::size_t,SheetOutput> sheet_outputs;
    struct PrintOutput { const SheetMotion* card{}; std::size_t job{}; int offered{}; };
    std::map<std::size_t,PrintOutput> print_outputs;
    std::map<std::size_t,std::size_t> print_pickups;
    std::uint64_t inventory_output_revision{};

    struct ChipProgrammer {
        struct Notebook {
            std::string label, board, source, request, contract, request_fields;
            std::filesystem::path source_file, extraction_contract;
            bool math{};
        };
        std::string board, topology, prefix;
        std::vector<Notebook> notebooks;
        std::size_t selected{};
        std::filesystem::path jobs;
        int capacity{}, port{}, adopt{};
        std::uint64_t loan_ticks{}, host_id{};
        std::uint64_t job{};
        std::uint64_t math_job{};
        std::uint64_t target_job{};
        std::size_t target_notebook{};
        int target_site{};
        struct Socket { std::size_t part; std::optional<std::size_t> item; };
        std::map<int,Socket> sockets;
        std::optional<ProgrammedPickup> completed;
        std::map<std::size_t,ProgrammedPickup> products;
        std::optional<std::uint64_t> result;
        std::string target_error;
        mutable std::mutex mutex;
        bool admitted{};
        bool settling{};   // a settle order is posted and unanswered
        bool acquired{};
    } programmer;
    void boot_programmer(NodusHeadlessGraph* house, const std::filesystem::path& folder);
    void settle_programmer_target(bool retry = false);
    int64_t server_ticket{};
    std::map<int64_t,Reply> server_replies;
    void post_server(const char* slot, std::string body, Reply then);
    void receive_server();

    struct PanelOrder {
        std::string board, schema, descriptor, manifest;
        NodusHeadlessGraph* graph{};
        int table{-1};
        CardPowerMetrics power;
        double* period{};
        const int32_t* completed{};
        int64_t* pickup_after{};
        int64_t* take{};
        const int64_t* offered{};
        const int64_t* taken{};
        bool sheets{};
        bool fitted_pcbs{};
        bool fitted_harnesses{};
        int mail_row{-1};              // its mail slot: posts and pickup marks in, the reply mailboxes out
        int64_t pickup_sent{};         // the newest pickup mark mailed to it
        int64_t pickup_after_value() const { return std::max(pickup_after?*pickup_after:0,pickup_sent); }
        bool stock{};
        uint8_t* circuit_request{};
        std::span<char> field(const char* name) const;
        std::string text(const char* name) const;
    } panel_order;
    void boot_panel_order(NodusHeadlessGraph* house, const std::filesystem::path& folder);
    struct GeneratorCard {
        std::string board, schema, descriptor;
        NodusHeadlessGraph* graph{};
        int table{-1};
        int link_row{-1};   // its link to the house power machine, a row after its chip
        template <class T> T* field(const char* name, std::string_view storage) const;
    } generator_card;
    void boot_generator_card(NodusHeadlessGraph* house, const std::filesystem::path& folder);

    void* field_storage(const char* name, std::size_t count, std::string_view storage) const;
    int64_t* field(const char* name, std::size_t count = 1) const;
    int64_t place(const std::string& name) const;
    void traverse(const Vec& position, double height, double dt, bool already_stepped);
    std::optional<WalkCrossing> walk_crossing(std::int64_t at, const Vec& position, double height) const;
    static std::optional<WalkCrossing> find_crossing(const std::vector<Place>& places,
                                                     const std::vector<Crossing>& crossings, std::int64_t at,
                                                     const Vec& position, double height);
    // The mirror of the House Map's register, from its state wire; the shell's changes go to it as orders.
    struct MapView {
        std::int64_t at{}, revision{}, step_pending{}, count{}, selected{-1}, seek{}, floor{-1}, floors{}, zoom{},
                     pan_x{}, pan_y{}, follow{};
        std::vector<std::int64_t> flags, rooms;
        std::vector<double> feet;
        std::vector<std::string> identities;
    } map_view;
    void map_order(const studio::machines::MapOrder& order);
    void receive_map_state();
    void wire_resident_map();
    std::vector<studio::machines::MapOrder> pending_map_orders;
    int map_row{-1}, walk_row_{-1};
    bool resident_map_wired{};
    void boot_resident_rack(NodusHeadlessGraph* house, int map_holder, int map_row,const std::filesystem::path& folder);
    void wire_resident_walk(int row);
    void seat_resident_cable(std::string_view name, bool seated);
    void walk_edit(const studio::machines::WalkEdit& edit);
    void receive_walk_state();
    std::string occupant_identity(std::size_t slot) const;
    std::int64_t occupant_slot(std::string_view identity) const;
    std::string machine, placement, chip, topology, schema, receipt, ip, loopback, spawn;
    int service_port{};
    std::vector<Place> places;
    std::vector<Crossing> crossings;
    std::vector<OccupantSpawn> occupant_spawns;
    std::string player;
    std::size_t occupant_capacity{}, identity_bytes{};
    std::int64_t monitor_floors{};
    std::string panel_tool;
    bool panel_registered{};
    std::map<std::string, std::string, std::less<>> reads;
    std::shared_ptr<ComputeRack> compute;
    std::unique_ptr<RestRouteService> rest_route;
    std::shared_ptr<BlueprintMachine> blueprint_machine;
    bool blueprint_received{};
    // Verification-only advances, taken as inputs by the house's next frame tick.

    void receive_blueprint();
    void seed_occupants();
    std::string blueprint_map;
    std::string blueprint_video_board;
    std::string blueprint_video_buffer;
    int blueprint_video_slots{};
    std::unique_ptr<VideoMatrix> video_matrix_;
    std::string video_matrix_board_;
    std::array<std::string,4> video_feed_boards_;
    int video_feed_slots_{};
    std::string map_dvi_plug_;
    std::optional<std::size_t> map_dvi_part_;
    std::string dt_rack_identity_, dt_mixer_board_;
    std::array<std::string,2> dt_video_buffers_;
    std::unique_ptr<VideoMatrix> dt_video_matrix_;
    std::string slime_dvi_plug_;
    std::optional<std::size_t> slime_dvi_part_;
    std::string lab_tv_board_, lab_tv_plug_, lab_vcr_board_, lab_vcr_plug_;
    std::optional<std::size_t> lab_tv_part_, lab_vcr_part_;
    struct Slime;
    std::shared_ptr<Slime> slime_;
    struct RoomTiming;
    std::unique_ptr<RoomTiming> room_timing_;
    struct RenderTiming;
    std::unique_ptr<RenderTiming> render_timing_;
    void boot_render_timing(const std::filesystem::path& folder);
    // The estate's 12.47 kV backbone (packaged by mv_backbone_model) and the city's source at its service point.
    std::string mv_backbone_package_;
    double mv_line_kv_{},mv_short_circuit_mva_{},mv_x_over_r_{};
    std::shared_ptr<void> mv_solve_library_;
    int mv_backbone_table_{-1};
    std::vector<std::string> mv_boundaries_;
    // Which building each backbone transformer serves (the export's declaration), by transformer id.
    std::map<std::string,std::string,std::less<>> mv_serves_;
    void boot_estate_backbone(NodusHeadlessGraph* house,const std::filesystem::path& folder);
    // The house power machine below the house transformer: its clock, its volts and Norton on the backbone, its
    // orders in and its state out on the house canvas's ports.
    void boot_house_power(NodusHeadlessGraph* house);
    // The estate plant: its control panel's card (a timing card, its coupling row, Engine Sim's C18 chip) on the house
    // canvas, its coupling wired to the backbone at its pad-mount and to the energy controller, which dispatches it.
    struct Plant {
        std::string board, schema, descriptor, room, transformer;
        double rated_w{}, rated_hz{60.}, rated_phase_v{};
        int table{-1};
    } plant_;
    void boot_plant(NodusHeadlessGraph* house, const std::filesystem::path& folder);
    // The estate energy controller: its strategy card (a timing card, its link row, the strategy chip) on the house
    // canvas, reading the backbone's meter and the plant, dispatching the plant and commanding the recloser. Prices and
    // resupplies arrive from the machines holding the city's offer and the supplier's order; its reading leaves on energy_state.
    struct EnergyController {
        std::string board, schema, descriptor, room;
        double terms[6]{}, plant_kw{}, day_tank_l{};
        int table{-1};
    } energy_;
    std::optional<studio::machines::EnergyReading> energy_reading_;
    void boot_energy_controller(NodusHeadlessGraph* house, const std::filesystem::path& folder);
    struct Heavens {
        std::string table_file;
        studio::machines::VaneSettings vane{};
        double rated_sun_sine{1.};
        std::unique_ptr<SDL_SharedObject,decltype(&SDL_UnloadObject)> library{nullptr,SDL_UnloadObject};
        int table{-1};
        // The atmosphere board's two laws (the sky's radiance, the sunlight's transmittance) and its table.
        std::string sky_file, sunlight_file;
        int view_steps{};
        std::unique_ptr<SDL_SharedObject,decltype(&SDL_UnloadObject)> sky_library{nullptr,SDL_UnloadObject};
        std::unique_ptr<SDL_SharedObject,decltype(&SDL_UnloadObject)> sunlight_library{nullptr,SDL_UnloadObject};
        int atmosphere_table{-1};
        // The cloud board's law, the cloud card it asks (a cabled socket among the socketed boards), its table.
        std::string clouds_file, cloud_card;
        double cloud_base_m{};
        std::unique_ptr<SDL_SharedObject,decltype(&SDL_UnloadObject)> clouds_library{nullptr,SDL_UnloadObject};
        int clouds_table{-1};
    } heavens_;
    std::optional<studio::machines::SkyState> sky_;
    std::unique_ptr<studio::machines::SkyTexture> sky_texture_;
    std::unique_ptr<studio::machines::CloudTexture> cloud_texture_;
    int house_power_table_{-1};
    void boot_heavens(NodusHeadlessGraph* house, const std::filesystem::path& folder);
    std::optional<studio::machines::IrrigationModel> irrigation_seed_;
    int irrigation_table_{-1};
    void boot_irrigation(NodusHeadlessGraph* house);
    // The house's objects (bulletin object-register-2026-12-17): one table per class on the Objects canvas under
    // the map, each field a part and its column the part's instance record in every object of the class; and the
    // directory naming every object by its own path.
    struct ObjectClass { std::string maker; int objects{}, fields{}; int table{-1}, row{-1}; };
    struct ObjectName { int object_class{}, column{}; std::string path; };
    std::vector<ObjectClass> object_classes;
public:
    // The sky's object in the register (fed by the heavens): its class, and its fields' offsets in the object the
    // Phong board keeps in the library (phong_objects + class). Class -1: the house has no heavens.
    static inline const std::string sky_class_name = "heavens-sky";
    struct SkyObject { int object_class{-1}; std::uint64_t sky{}, sky_texture{}, clouds{}; } sky_object;
private:
    std::vector<ObjectName> object_names;
    NodusHeadlessGraph* objects_canvas{};
    int object_directory{-1}, object_store_row{-1};
    std::string object_store_board, object_store_tool;
    std::vector<std::string> object_class_tools;
    void boot_objects(const std::filesystem::path& folder, NodusHeadlessGraph* blueprint);
    // The cables the house declares (map_cable): a port pair and its contract, laid by Nodus at the end of boot.
    // A named cable has a plug the house can pull and reseat.
    struct DeclaredCable { std::string pair, contract, name; };
    NodusHeadlessGraph* slime_dvi_producer_{};
    std::vector<DeclaredCable> declared_cables;
    void lay_declared_cables(NodusHeadlessGraph* any, bool last);
    std::optional<PondSeed> pond_seed_;
    int pond_table_{-1};
    std::array<std::unique_ptr<SDL_SharedObject,decltype(&SDL_UnloadObject)>,4> pond_objects_{{
        {nullptr,SDL_UnloadObject},{nullptr,SDL_UnloadObject},{nullptr,SDL_UnloadObject},{nullptr,SDL_UnloadObject}}};
    void boot_pond(NodusHeadlessGraph* house, const std::filesystem::path& folder);
    std::optional<GroundSeed> ground_seed_;
    int ground_table_{-1};
    void boot_ground(NodusHeadlessGraph* house);
    struct DeskTurn { NodusHeadlessGraph* canvas{}; int table{-1}, row{-1}; };
    std::array<DeskTurn,2> desk_turns_{};
    std::optional<std::pair<int,int>> terrain_geometry_;
    std::array<std::optional<std::pair<int,int>>,std::size_t(TerrainReceiver::count)> terrain_receivers_{};
    void boot_room_timing(NodusHeadlessGraph* house,const BlueprintMachine::Endpoint& map,
                          const std::filesystem::path& folder);
    void boot_desk_timing(NodusHeadlessGraph* house,const BlueprintMachine::Endpoint& desk);
    void boot_slime(NodusHeadlessGraph* house, const BlueprintMachine::Endpoint& compute_rack,
                    const BlueprintMachine::Endpoint& matrix,
                    const std::filesystem::path& folder);
    void feed_slime(double dt);
    std::string camera_board, filter_board;
    ViewRack::Fibers view_fibers;
    std::map<std::size_t,std::string> view_plugs;
    std::unique_ptr<ViewRack> view_rack;
    // The mirror of Walk / Collide's world, refreshed from its state wire; held while the scene walks itself.
    std::shared_ptr<WalkWorld> walk_world, held_walk;
    struct CurtainCard {
        NodusHeadlessGraph* graph{};
        int table{-1};
        std::uint64_t address{};
        bool seated{};   // what the walker was last told
    };
    std::vector<CurtainCard> curtain_cards;
    std::string curtain_library, curtain_entry;
    NodusHeadlessGraph* house_canvas{};
    void boot_curtain_cards();
    void seat_curtain_cards();
    bool walk_canvas_ready() const { return walk_table >= 0; }
    struct ResidentRack {
        struct Cable {
            std::string plug;
            GP_CanvasEdgeDesc contacts{};
            int32_t bytes{};
            bool tensor{};
            int wire{-1};       // a direct wire into the walk canvas (studio_direct_wire.h), else the house edge
            bool seated{true};
        };
        std::string resident_board, projector_board, bridge_card;
        std::string service_board, service_schema, service_descriptor, service_tool;
        std::int64_t bridge_ip{};
        int bridge_port{}, avatar_pose{};
        NodusHeadlessGraph* graph{};
        NodusHeadlessGraph* housing{};
        int resident_holder{-1}, resident_row{-1}, projector_holder{-1}, projector_row{-1};
        NodusHeadlessGraph* projector_canvas{};
        int projector_table{-1}, projector_chip{-1};
        std::map<std::string,Cable,std::less<>> cables;
        std::map<std::size_t,std::string> plugs;
        WalkActor actor;
        double sequence{};
        bool registered{}, bridge_registered{}, end_registered{};
    } resident_rack;
    std::string walk_board, walk_tool, walk_ai_board, walk_ai_receiver_board;
    std::string joystick_reader_board, joystick_game_io_board;
    // The Antenna Driver: the house's SDL crossover. Its receiver takes the SDL dump, its transmitter carries the
    // video mixer's window wire out to SDL.
    std::string antenna_board;
    bool sdl_transmitter_registered{};
    BlueprintMachine::Endpoint video_compute_, video_mixer_;   // the compute rack in the house; the mixer in it
    void wire_antenna_transmitter();
    bool sdl_input_registered{}, joystick_registered{}, game_controller_registered{}, player_wired{};
    int game_io_table{-1};
    int64_t* joystick_select{};
    // Walk / Collide's player input, applied in its tick; what the main thread does with it after the tick.
    std::array<double,2> player_gate_sent{-1.,-1.};
    void wire_player_controls(int walk_table, int walk_row);
    void receive_player();
    std::int64_t walk_ai_sequence{};
    bool ai_walk_installed{}, ai_swap_wired{};
    void publish_ai_swap() {
        const std::uint8_t swapped=ai_receivers_swapped;
        if (ai_swap_wired) nodus_headless_canvas_port_publish(canvas,"ai_receivers_swapped",&swapped,1);
    }
    bool ai_walk_registered{}, ai_receiver_registered{}, ai_receivers_swapped{};
    struct AvatarLink {
        struct Order { std::int64_t id{}; std::string from; int op{}; double seconds{}; std::array<double,4> p{}; };
        bool checked{}, enabled{}, waiting{}, order_out{};
        std::int64_t after{};
        double since_poll{};
        std::deque<Order> orders;
        std::optional<Order> current;
        std::vector<std::string> receipts;   // {"to":...,"receipt":{...}} fragments the next exchange carries
        std::string status;
    } avatar_link;
    void feed_avatar(double dt);
    void receive_avatar();
    std::uint64_t walk_count{};
    std::unique_ptr<NodusHeadlessGraph, decltype(&nodus_headless_destroy)> root{nullptr, nodus_headless_destroy};
    NodusHeadlessGraph* canvas{};
    int table{-1};
    int walk_table{-1};
    BlueprintMachine::Endpoint walk_endpoint;   // the house holder of the walker's canvas
    bool walk_registered{};
    std::string inventory_board, inventory_tool;
    std::size_t inventory_items{}, inventory_width{}, inventory_actors{};
    int inventory_table{-1};
    std::optional<std::size_t> render_cable_part;
    std::map<std::size_t,std::string> compute_cable_parts;
    bool inventory_registered{};
    std::shared_ptr<std::vector<std::string>> inventory_revisions;
    std::map<std::size_t,std::string> mount_revisions;
    // The mirror of the inventory board's table, from its state wire; the shell's changes go to it as edits.
    mutable std::array<std::vector<int64_t>,std::size_t(studio::machines::InventoryField::count)> inventory_view;
    void inventory_set(studio::machines::InventoryField field, std::size_t index, int64_t value);
    void inventory_edit(const studio::machines::InventoryEdit& edit);
    void inventory_text(studio::machines::InventoryEdit::Kind kind, std::size_t index, std::string_view text);
    void inventory_load();
    void receive_inventory_state();
    std::map<std::size_t,int64_t> live_pickups;
    std::map<std::string,std::size_t> tone_power_cords;
    std::map<std::string,std::vector<std::size_t>> panel_boards;
    std::span<int64_t> inventory_field(const char* name, std::size_t size) const;
    std::string inventory_class(std::size_t items) const;
    std::array<std::string,2> pond_float_endpoints;
    struct TerrainFiber {
        std::string receiver;
        int slots{};
        std::optional<TerrainGeometry> latest;
        std::map<Vec,TerrainGeometry> regions;
    };
    std::string terrain_geometry_board;
    std::array<TerrainFiber,std::size_t(TerrainReceiver::count)> terrain_fibers;
    std::vector<const char*> terrain_tools;
    NodusHeadlessGraph* terrain_canvas{};
    void boot_terrain_fibers(NodusHeadlessGraph* house);
    void receive_terrain();
    void receive_hal_panel();
    void send_hal_supply();
    NodusHeadlessGraph* pond_wire{};   // nested in the house
    int64_t pond_contact{};
    std::string pond_clock_terminal{"Pond valve sequencer"}, pond_clock_source;
    void unplug_pond_clock();
    std::string game_io_part;
    std::optional<ViewPose> event_view;
    NodusHeadlessGraph* game_io_graph{};   // nested in the house
    std::optional<GamePopup> popup_choice;
    void receive_signals();
    bool boot_game_io();
    void update_event_view();
    std::string edit_clearance_board;
    SocketedBoard* edit_card{};   // the fitted Room edit card's socket in the house
    bool excavation_ports{}, excavation_card{};
    std::map<std::vector<double>,std::vector<double>> edit_known;   // answered work; empty when refused
    std::deque<std::vector<double>> edit_queue;
    // The Room edit card is cabled; its asker, on the house canvas, sends each question on the card's contacts and
    // the answer back on the edit_answer port.
    bool edit_on_card{};
    std::uint64_t edit_ticket{};
    int edit_waited{}, edit_asker_table{-1};
    void boot_edit_asker(NodusHeadlessGraph* house);
    int control_desk_table_{-1};
    // The tables the control desk reaches: each has a controls row, wired from one of the desk's outputs.
    struct ControlTarget { NodusHeadlessGraph* graph{}; int table{-1}, row{-1}; std::string name; };
    std::vector<ControlTarget> control_targets_;
    int add_controls(NodusHeadlessGraph* graph,int table,const std::string& name);   // binds a controls row
    bool send_control(int target,const char* field,int index,int op,double value,double lo=0.,double hi=0.);
    void boot_control_desk(NodusHeadlessGraph* house);
    bool send_board_control(const SocketedBoard& board,const char* field,int index,int op,double value,
                            double lo=0.,double hi=0.);
    bool edit_has(bool input,std::string_view name) const;
    const std::vector<double>* edit_answer(std::span<const double> work);
    void feed_edit();
    void receive_edit();
    void mount_edit_card(SocketedBoard& board, const std::filesystem::path& receipt);
    void unmount_edit_card();
    void append_inventory_pickup(std::size_t index, std::string revision);
    using Accept = std::function<void(std::function<void(bool)>)>;
    int collect_inventory_pickup(std::size_t index, Accept accept);
    struct { int64_t take{}; std::function<void(bool)> done; bool seen{}; int waited{}; } live_take;
    bool mail_panel(int op,const char* field,std::string_view text={},int64_t i=0,std::uint64_t tag=0);
    bool mail_sheet(const SheetMotion& card,int op,const char* field,std::string_view bytes={},int64_t i=0);
    void mail_sheet_job(const SheetMotion& card,std::size_t job);
    void fit_sheet_mail(const std::string& board,SheetMotion& card);
    void receive_live_take();
    std::map<std::size_t,std::string> office_parcels;
    // Inventory orders go down an edge; the board consumes all of them each run
    // and each receipt runs its order's continuation.
    int inventory_row{-1};
    int64_t inventory_ticket{};
    std::map<int64_t,std::function<void(int)>> inventory_replies;
    int inventory_request(int action, int64_t target, std::function<void(int)> then = {});
    void receive_inventory();
    int64_t walk_ticket{};
    std::map<int64_t,std::function<void(int)>> walk_replies;
    bool post_walk(const WalkCommand& command, std::function<void(int)> then);
    void receive_walk();
};
} // namespace studio
