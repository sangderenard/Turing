#pragma once
#ifdef STUDIO_MACHINE_ROW
#error "Machine code cannot include studio_property_scene.h: a machine reads its pins, its own table and the system calls it drives, never the shell."
#endif
#include <numbers>

#include "studio_terrain.h"

#include "studio_house_power.h"
#include "machines/garden_irrigation.h"
#include "machines/pond_fountain.h"
#include "machines/pond_ground.h"

#include <SDL3/SDL.h>

#include <array>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace studio {
class MapMachine;
using Vec = std::array<double, 3>;
using Mat = std::array<float, 16>;  // OpenGL column order
using Point2 = std::array<double, 2>;

struct ViewPose {
    Vec eye, heading;
    bool operator==(const ViewPose&) const = default;
};

Vec operator+(const Vec& a, const Vec& b);
Vec operator-(const Vec& a, const Vec& b);
Vec operator*(const Vec& v, double k);
double dot(const Vec& a, const Vec& b);
Vec cross(const Vec& a, const Vec& b);
Vec unit(const Vec& v);
Vec direction(const Mat& matrix, const Vec& v);
Vec point(const Mat& matrix, const Vec& v);
Mat multiply(const Mat& a, const Mat& b);
Mat rigid(const Vec& axis, double radians, const Vec& from, const Vec& to);
inline constexpr Mat identity{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};

struct Placement {
    unsigned first{}, count{};
    unsigned detail_first{}, detail_count{};
    std::size_t source{};
    int material{}, pose{};
    int phong_segment{-1};
    int light_surface{};
    bool opaque{};
    Vec center;
    Mat transform = identity;
};

struct Light {
    Vec position, color, axis;
    double intensity{};
    Point2 cone;
    std::string profile, group;
    double intensity_gain{1.}, priority{}, falloff{2.};
};

struct Support {
    Vec origin, u, v;
    int pose{};
    bool contains(double x, double z) const;
};

struct Door {
    std::string name;
    Vec threshold, axis, hinge;
    double width{}, initial{}, open{}, value{}, target{};
    bool locked{};
    int pose{}, panels{};
    Vec right{}, up{}, normal{};
    double cabinet_height{};
    bool paper_service{};
    std::vector<std::vector<Point2>> track;
    void update(double dt, std::vector<Mat>& poses);
    std::optional<double> cabinet_hit(const Vec& eye, const Vec& ray, const Mat& matrix) const;
};

struct Curtain {
    Vec pull;
    int open_frame{}, close_frame{};
    double fps{}, frame{};
    bool target_open{};
    // A dial-driven track (the studio divider): its owner names the dimmers
    // that drive it, `amounts` is each opening frame's baked fold amount, and
    // `dial_frame` the baked frame nearest the dial's level.
    std::string dial_owner;
    std::vector<double> amounts;
    double level{};
    std::optional<int> dial_frame;
    void set_level(double value);
    std::optional<std::size_t> socket;
    std::vector<double> configuration, rails, positions;
    std::vector<std::uint32_t> faces;
    std::size_t nodes_per_leaf{};
    std::uint64_t live_revision{};
    int sample() const;
    void step(double dt);
};

struct Collider {
    enum Side { none, west, east, south, north };
    int pose{};
    bool surface{};
    bool walk_support = true;
    double radius_scale = 1;
    Vec center, radius, minimum, maximum;
    std::array<Vec, 3> axes;
    void update(const Mat& matrix);
};

using PhysicsLaw = void (*)(const double*, double*);

enum class WalkOperation : std::int64_t { reset = 1, look, use, doors, walk, stop, place, open_door, spawn, dial };
enum class WalkStance { standing, bend, crouch };
struct WalkCommand {
    WalkOperation operation;
    std::array<double, 4> parameters{};
};

struct WalkActor {
    Vec position{};
    double yaw{}, pitch{};
    static constexpr double eye_height = 1.65;
    double eye_level = eye_height, lean_distance{};
    double height() const { return eye_level; }
    Point2 velocity{};
    double vertical_velocity{};
    bool grounded = true;
    std::vector<Collider::Side> contacts;
};

// The walker's world as data: what Walk / Collide owns and what it sends on its state wire. Copyable, so a reader
// keeps its own mirror; the physics law it was loaded with is named so a copy can load its own.
struct WalkState : WalkActor {
    Vec minimum, maximum, spawn, start_direction;
    double move_speed{}, run_multiplier{}, jump_speed{}, sensitivity{};
    static constexpr double radius = .25;
    static constexpr double bend_eye_height = 1.36, crouch_eye_height = 1.03;
    std::vector<Mat> poses;
    std::vector<Door> doors;
    std::vector<Curtain> curtains;
    std::vector<Collider> colliders;
    std::vector<double> geometry_override;
    std::uint64_t geometry_override_revision{};
    // Counts the doors' and curtains' moves, so a reader sees that they moved without being told by the mover.
    std::uint64_t motion_revision{};
    std::vector<Support> surfaces;
    std::map<std::string, std::size_t> physics_in, physics_out;
    std::vector<double> inputs, outputs;
    // The weather vane's cross and arrow: one pose turned about the mast from the heading they were built at.
    int vane_pose{};
    Vec vane_pivot{};
    double vane_built_heading{}, vane_heading{};
    std::filesystem::path physics_file;
    std::string physics_entry;
};

struct WalkWorld : WalkState {
    WalkWorld() = default;
    // A walker of its own from a world's data, with its own copy of the physics law.
    explicit WalkWorld(const WalkState& state) : WalkState(state) {
        if (!physics_file.empty()) load_physics(physics_file, physics_entry);
    }
    void load_physics(const std::filesystem::path& file, const std::string& entry);
    void input(const char* name, double value);
    Vec heading() const;
    Vec eye() const;
    int apply(const WalkCommand& command);
    int apply(WalkActor& actor, const WalkCommand& command);
    // The doors and curtains move by the time the walker's tick is given.
    bool move_doors(double dt);
    bool turn_vane(double heading_deg);

private:
    void horizontal(const Vec& previous, Vec& target);
    void vertical(double dt);
    void reset();
    void look(double x, double y);
    const Door* use();
    void walk(double dt, double forward, double strafe, bool sprint, bool jump,
              WalkStance stance = WalkStance::standing);
    std::unique_ptr<SDL_SharedObject, decltype(&SDL_UnloadObject)> library{nullptr, SDL_UnloadObject};
    PhysicsLaw physics{};
};

enum class MapConsoleAction : std::int64_t {
    seek = 1, freeze, mute, ban, teleport, floor, follow, zoom, pan_left, pan_right, pan_up, pan_down, select
};

struct MapDisplaySettings {
    int floor{-1}, zoom{}, pan_x{}, pan_y{};
    bool follow{};
    bool operator==(const MapDisplaySettings&) const = default;
};

struct MonitorSurface {
    Vec center, right, up, normal;
    int width{}, height{};
};

struct BlueprintScreen : MonitorSurface {
    struct Button { int command; Vec center; Point2 half; };
    int material{};
    std::vector<Button> controls;
};

struct WallProjection {
    Vec lens, target;
    Point2 half;
    int width{}, height{};
};

struct MapMonitor : MonitorSurface {
    struct Level { double height{}, x{}, y{}, scale{}; std::array<double, 4> tile{}; };
    struct View { std::array<double, 4> crop; Point2 inset; };
    struct Button { MapConsoleAction action; Vec center; Point2 half; };
    int material{};
    std::vector<Level> levels;
    std::optional<MonitorSurface> roster;
    std::vector<Button> controls;
    Point2 pixel(const Vec& feet) const;
    std::vector<Point2> markers(const std::vector<Vec>& feet) const;
    Point2 player_pixel(const WalkWorld& world) const;
    View view(MapDisplaySettings settings, const std::optional<Vec>& selected) const;
    std::optional<Point2> touched_pixel(const Vec& eye, const Vec& heading, const View& view) const;
    std::optional<MapConsoleAction> aimed_action(const Vec& eye, const Vec& heading, int wheel,
                                                 bool include_roster = true) const;
};

struct FaceControl {
    std::string owner, identity, label, machine, action;
    int pose{};
    bool drag{};
    Vec center, right, up, normal;
    Point2 half;
    bool rear{}, detented{};
    Vec panel_center;
    Point2 panel_half;
    std::optional<std::size_t> required_part;
    bool is_phong() const { return machine == "phong" || machine == "nodus.studio.phong.panel"; }
};

struct LightPanelPose { int pose{}; std::string action; Vec center, normal; };
struct ToneSegment { int pose{}, slot{}; std::string owner; char segment{}; };
struct RackBinder {
    struct Finding { std::string owner, part, issue; };
    struct Machine { std::string identity, label; };
    std::string rack;
    std::string title, front_image;
    int pose{};
    Vec center, right, up, normal;
    Point2 half;
    std::vector<Machine> machines;
    std::vector<Finding> findings;
};

struct InventoryPart {
    struct CaseBooklet {
        int pose{};
        std::string machine;
        Vec center, pivot, right, up, normal;
        Point2 half;
    };
    struct Grip {
        Vec center, normal;
        double radius{};
    };
    struct HarnessVariant {
        int pose{};
        std::string model;
        std::vector<std::pair<std::size_t,bool>> plates;
        std::vector<Grip> grips;
    };
    struct MountVariant { std::size_t plate; int pose; std::string revision; };
    struct Fitting { int pose; Vec offset; std::string name; bool requires_revised_plate{}; };
    struct KnobMount {
        std::size_t board;
        int plate, shaft, cap, pointer, fitting;
        double extension;
        std::string revision;
        bool requires_revised_plate{};
    };
    std::string identity, label;
    std::string interaction_tool;
    std::string power_target;
    std::filesystem::path image_mesh;
    std::filesystem::path paper_document;
    std::string fabrication_key, machine_owner, output_producer, output_recipe;
    std::string chip_board;
    bool override_socket{}, override_card{};
    std::string override_interface;
    Vec override_offset{};
    int pose{};
    bool tool{}, requires_tool{}, lead{};
    Vec center, normal;
    std::optional<std::array<Vec,2>> portable_bounds;
    std::optional<Vec> portable_wall;
    std::string construction_material, fastener_json, fastening_tool;
    double head_standout_mm{};
    int construction_quantity{};
    double radius{};
    std::vector<Grip> grips;
    std::vector<HarnessVariant> harness_variants;
    bool chassis{}, cover{}, rear_board{}, plate_mount{};
    std::optional<CaseBooklet> booklet;
    std::string open_schedule;
    bool output_bin{}, output_item{}, workpiece{};
    bool office_parcel{};
    bool print_template{};
    int programmer_socket{};
    std::optional<std::size_t> printed_from;
    std::optional<std::size_t> bench_parent;
    std::optional<std::size_t> panel_cover;
    std::optional<std::size_t> pcb_plate;
    std::optional<MountVariant> mount_variant;
    std::vector<Fitting> fittings;
    std::optional<KnobMount> knob_mount;
    std::optional<std::size_t> pickup_bin;
    Vec rest_origin;
    Point2 chassis_half;
    std::vector<std::size_t> release;
    std::vector<std::size_t> rack_mounts;
    std::vector<int> assembly_poses;
};

using PanelOffsets = std::map<std::string,Point2>;

struct OfficeStock {
    struct Entry { std::size_t chassis{}; std::string key,description,typical,location; };
    Vec catalogue;
    std::optional<Vec> computer;
    std::size_t mail{};
    std::vector<Entry> entries;
    int last_delivery{};
};

struct CircuitSketchbook {
    struct Pad { std::string name; Point2 at; };
    struct Part {
        std::string key,label,value;
        Point2 half;
        std::vector<Pad> pads;
    };
    Vec location;
    std::string source;
    std::vector<Part> parts;
};

struct PanelSketchbook {
    struct Fitting {
        std::string identity, label;
        Point2 center, half;
        bool round{};
    };
    struct Face {
        std::string label;
        std::vector<Point2> outline;
        std::vector<std::vector<Point2>> windows;
        std::vector<Vec> holes;
        std::vector<Fitting> fittings;
    };
    Vec location;
    std::string machine, label;
    PanelOffsets offsets;
    std::vector<Face> faces;
};

struct Scene {
    explicit Scene(const std::filesystem::path& path, bool safety = false,
                   const std::function<void(MapMachine&)>& configure = {}, bool standalone_still = false);
    ~Scene();
    // A property the house's Blueprint fiber delivers arrives on the house's own frame ticks. The load
    // completes in receive_property() the frame it has arrived; until it returns true the scene is not
    // loaded, and only the shell's frame loop (one house tick, then receive_property) may use it.
    bool receive_property();
    Scene(const Scene&) = delete;
    Scene& operator=(const Scene&) = delete;

    void reset();
    void look(double x, double y);
    Vec heading() const;
    void use();                     // posted; the door, if any, is used in the next frame tick
    const Door* use_and_wait();     // verification: post, run one frame, return the used door
    bool move_doors(double dt);
    std::uint64_t seen_motion_revision{};
    void walk(double dt, double forward, double strafe, bool sprint, bool jump,
              WalkStance stance = WalkStance::standing);
    void stop();
    bool use_map_console(int wheel = 0);
    bool begin_map_dial_drag();
    bool drag_map_dial(double relative_y);
    void end_map_dial_drag();
    bool touch_map_console();
    bool use_blueprint();
    bool use_face_control(int steps = 0, bool capture = false);
    bool step_house_power(double elapsed);
    HousePower house_power;
    // Verification fixtures only: runs the house until the house power machine has applied every order sent.
    void settle_house_power();
    struct EnginePose {
        int pose{};
        Vec origin{}, axis{};
        double angle{};
    };
    std::optional<EnginePose> generator_pose;
    struct GardenBlock {
        std::string identity;
        int pose{}, layers{}, zone{};
        double base{}, left{}, right{}, back{}, front{}, eroded{};
    };
    std::vector<GardenBlock> garden_blocks;
    struct ErosionEdge { std::size_t a{}, b{}; double spacing{}, area{}; };
    std::vector<ErosionEdge> erosion_edges;
    std::array<std::size_t,3> erosion_inputs{};
    std::string erosion_library, erosion_entry;
    std::unique_ptr<SDL_SharedObject,decltype(&SDL_UnloadObject)> erosion_object{nullptr,SDL_UnloadObject};
    PhysicsLaw erosion_flux{};
    std::string garden_shovel;
    double garden_soil{}, garden_capacity{};
    void restore_garden_soil(WalkWorld& world);
    bool save_garden_soil() const;
    void erode_garden(int zone);
    void update_garden_block(const GardenBlock& block);
    enum class GardenControl { programmer, meter, wheelbarrow };
    // The garden's irrigation is a machine on the house canvas: this is the newest state it sent, to show and save.
    using Irrigation = studio::machines::IrrigationModel;
    std::optional<Irrigation> irrigation;
    std::array<Vec,3> irrigation_controls{};
    std::uint64_t irrigation_ticket{};
    std::map<int,double> irrigation_rim_sent;
    // Verification only: run the house until the irrigation machine has applied what was sent.
    std::function<void()> irrigation_fixture_settle;
    bool send_irrigation(studio::machines::IrrigationOrder order);
    bool set_irrigation_open(bool open);
    void settle_irrigation();
    void advance_irrigation(double seconds);
    bool take_irrigation();
    std::optional<GardenControl> aimed_garden_control() const;
    void update_irrigation_cards(WalkWorld& world) const;
    void restore_irrigation();
    bool save_irrigation() const;
    bool exchange_irrigation_card(std::size_t slot, int region);
    bool run_irrigation_card(std::size_t slot);
    bool set_soil_card(std::size_t slot, int region, const std::string& profile);
    struct WallPress {
        struct Member { int pose{}, mode{}; double anchor{}; };
        struct Target {
            std::string key, label;
            int axis{};
            int sign{1};
            bool has_opening{};
            double plane{}, forward{}, inward{}, speed{}, soil_start{}, cavity{}, saved_heave{}, area{};
            std::array<double,4> lawn{};
            Vec low{}, high{};
            std::vector<Member> members;
            // Where the wall was last released: metres from its baked plane along +axis (the card's distance × sign),
            // with the heaved soil and the soil face its ground tiles show (zero when they show none).
            double committed{}, heave{}, frontier{};
        };
        std::array<std::string,6> command;
        std::vector<Target> targets;
        std::vector<int> tiles;
        std::unique_ptr<SDL_Process,decltype(&SDL_DestroyProcess)> process{nullptr,SDL_DestroyProcess};
        const Target* active{};
        const Target* heaved{};                        // the wall whose raised ground the shared tiles show
        double distance{}, heave{}, frontier{};        // the held wall now, as Target::committed counts it
        double grade{};
        int direction{};
        std::optional<std::array<double,11>> asked;   // the work on the Room edit card, until it answers
        double elapsed{};                              // press time since the card was last asked
        Uint64 requested_at{};
        std::string response, feedback;
        std::filesystem::path ready;
    };
    WallPress wall_press;
    const WallPress::Target* aimed_wall_press() const;
    std::array<int,3> opening_settings{};
    std::string opening_hint() const;
    bool edit_wall_opening(bool remove, const std::filesystem::path& editions);
    bool queue_property_edit(const WallPress::Target* wall, std::string_view packet,
                             std::string_view status, const std::filesystem::path& editions);
    bool step_wall_press(double dt, int direction);
    void preview_wall_press(double distance, double heave=0., double frontier=0.);
    void pose_wall_press(const WallPress::Target& wall, double distance, double heave, double frontier,
                         WalkWorld* initial=nullptr);
    void cancel_wall_press();
    bool settle_wall_heave();
    bool save_wall_press() const;
    void restore_wall_press(WalkWorld& world);
    struct GameIo {
        struct Receiver { int pose{}; Vec at{}; };
        Vec position;
        std::array<int,4> cards{};
        std::array<Receiver,2> receivers{};
        bool swapped{};
    };
    std::optional<GameIo> game_io;
    bool aimed_game_io() const;
    bool aimed_game_receiver() const;
    bool swap_game_receivers();
    void restore_game_receivers();
    struct RoofWeather {
        Vec bottom{}, top{}, ground_eye{}, roof_eye{}, daylight_direction{};
        std::array<std::string,4> boards;
        double elapsed{}, rain_mm_h{};
    };
    std::optional<RoofWeather> roof_weather;
    bool aimed_weather_ladder() const;
    bool use_weather_control();
    bool step_weather(double elapsed);
    struct Pond {
        struct Kernel {
            std::string library, entry, board;
            std::array<int,4> inputs{};
        };
        std::array<Kernel,4> kernels;
        int water_pose{}, jet_pose{}, float_pose{};
        Vec jet_origin{}, shutoff{}, program{};
        std::optional<Vec> clock_contact;
        std::string clock_source;
        std::optional<double> room_seconds;   // the pond room clock at the last step
        double length{}, initial{}, capacity{}, area{}, angle{};
        double liters{}, flow{}, phase{}, elapsed{}, save_elapsed{};
        double fill_length{}, fill_low{}, fill_high{}, fill_flow{};
        bool supply{true}, float_contact{};
        // The fountain is a machine on the house canvas: what was last sent to it, and the newest state it sent.
        std::uint64_t ticket{};
        std::array<int,4> fitted_sent{-1,-1,-1,-1};
        int tone_mode_sent{-1};
        double tone_hz_sent{};
        std::optional<studio::machines::PondState> state;
    };
    std::optional<Pond> pond;
    std::function<void()> pond_fixture_settle;   // verification only
    bool send_pond(studio::machines::PondOrder order);
    void send_pond_restore();
    void settle_pond();
    void advance_pond(double seconds);
    void set_pond_level(double litres);
    bool set_pond_supply(bool open);
    bool aimed_pond_clock() const;
    bool use_pond_control();
    bool step_pond(double dt);
    bool save_pond() const;
    void restore_pond_settings();
    void restore_pond(WalkWorld& world);
    struct PondTerrain {
        using Address=std::array<int,3>;
        static constexpr std::size_t absent=std::size_t(-1);
        static constexpr std::array<Address,6> directions{{
            {0,-1,0},{-1,0,0},{1,0,0},{0,0,-1},{0,0,1},{0,1,0}}};
        struct Cell {
            int soil_pose{}, water_pose{};
            double mass{1.}, height{1.}, pore{}, standing{};
            Address at{};
            std::size_t region{};
        };
        struct Law {
            std::string library, entry;
            std::vector<std::size_t> inputs, outputs;
            std::unique_ptr<SDL_SharedObject,decltype(&SDL_UnloadObject)> object{nullptr,SDL_UnloadObject};
            PhysicsLaw run{};
            void evaluate(std::span<const double> input,std::span<double> output) const;
        };
        struct Aquarium {
            bool installed{};
            double allowable{};
            std::array<std::array<Vec,2>,2> clearance{};
            Vec anchor{}, approach{};
            int hatch_pose{};
            struct Stack {
                double radius{},height{},tank{},depth{},collar{},piston{},stroke{},aperture{},seal{},grate{};
                std::array<int,5> poses{};
                std::array<Vec,2> controls{};
                double lock_l{},tank_l{},extension{},target{};
                double area() const { return std::numbers::pi*tank*tank; }
                double displacement() const { return std::numbers::pi*piston*piston*extension; }
                double capacity() const { return 1000.*area()*depth; }
            };
            std::optional<Stack> stack;
            bool intersects(const Vec& center,double half) const;
        };
        struct Quadrant { std::string key; std::size_t x{},z{},size{}; };
        std::vector<Quadrant> quadrants;
        struct Slab { int pose{}; bool grass{}; Vec center{},half{}; };
        std::vector<Slab> slabs;
        std::vector<std::array<int,2>> pieces;
        std::map<std::pair<int,int>,int> cuts;
        struct Shore {
            std::size_t item{};
            std::array<int,3> poses{};
            Address foot{}; // first bearing cell underneath the posts
            int span{-1}; // X or Z, -1 while uninstalled
            Address other() const { auto at=foot; ++at[span]; return at; }
        };
        std::vector<Shore> shores;
        bool bearing(const Shore& frame) const;
        bool supported(const Address& at) const;
        std::array<Mat,3> timber_poses(const Shore& frame) const;
        TerrainGeometry geometry;
        std::vector<Cell> cells;
        // Region zero is the original survey. Further regions are aligned to its
        // quadtree leaves and stack vertically in bands of the survey's depth.
        struct Region {
            Address base{};
            std::size_t first{};
            TerrainGeometry packet{};
            bool dirty{true};
        };
        std::vector<Region> regions;
        std::map<Address,std::size_t> leaves;
        std::size_t publish_cursor{},water_cursor{},soil_cursor{};
        std::set<std::size_t> frontier,displayed;
        std::vector<std::array<int,2>> free_poses;
        Vec last_focus{};
        bool clipped{},grade_clipped{};
        Vec grade_focus{};
        Address leaf_base(Address at) const;
        std::size_t find(Address at) const;
        std::size_t ensure(Address at);
        std::size_t neighbor(std::size_t i,int face) const;
        void expose(std::size_t i);
        void initialize_survey();
        void mark(std::size_t i);
        bool sealed(std::size_t i) const;
        std::array<Law,3> laws;
        int floor_pose{}, spill_steps{};
        Vec center{};
        std::optional<Vec> spill_control;
        std::array<std::optional<Vec>,2> timing_controls;
        std::array<TerrainClock,2> clocks;
        std::optional<Aquarium> aquarium;
        double intake_radius{}, porosity{}, strength{}, spoil{}, damage{}, shell_damage{};
        double structural_elapsed{};
        std::optional<double> ground_utilization,shell_utilization;
        bool open{}, pending{true};
        // The ground runs as a machine on the house canvas: what was last sent to it, and what it has applied.
        std::uint64_t ticket{}, answered{};
        std::array<int,2> fitted_sent{-1,-1};
        bool cut_sent{}, settling{};
        struct AquariumAsk { std::uint64_t ticket{}; std::filesystem::path editions; };
        std::optional<AquariumAsk> aquarium_ask;
        std::size_t index(std::size_t x,std::size_t y,std::size_t z) const;
        Vec cell_center(std::size_t index) const;
    };
    std::optional<PondTerrain> pond_terrain;
    std::array<std::string,2> pond_structure_cards;
    struct RoomProposal {
        struct Piece { std::string kind; Vec center{},half{}; };
        struct Job { std::string label,material; int quantity{}; std::string stock; };
        std::string key,label;
        Vec colour{},low{},high{},offset{};
        std::vector<Piece> pieces;
        std::vector<Job> jobs;
        bool published{};
    };
    std::vector<RoomProposal> proposals;
    std::string planner_board;
    Vec planner_key{};
    bool aimed_planner() const;
    bool proposal_status(const RoomProposal&,std::array<double,4>&);
    bool plan_room(RoomProposal&,int x,int z,bool toggle);
    bool room_stock(RoomProposal&,bool give_back);
    bool stock_ghost();
    std::vector<std::size_t> proposal_soil(const RoomProposal&) const;
    bool dig_pond_terrain();
    bool dig_grade();
    void refresh_terrain(WalkWorld* initial=nullptr);
    bool layout_grade(WalkWorld* initial=nullptr,bool validate=false);
    bool build_pond_aquarium(const std::filesystem::path& editions);
    std::map<std::string,Vec> learning_controls;
    struct Indicator { std::string key; int slot{}; };
    std::map<size_t,Indicator> hal_indicators;
    std::map<size_t,std::string> transfer_throws;
    bool shop_projecting{},shop_reverse{},shop_clamp{},shop_glue{},shop_baked{};
    std::string shop_status() const;
    std::string_view aimed_learning() const;
    bool use_learning();
    bool use_pond_timing();
    void load_pond_terrain(WalkWorld& world);
    bool save_pond_terrain() const;
    bool step_pond_terrain(double elapsed);
    std::function<void()> ground_fixture_settle;   // verification only
    studio::machines::GroundModel ground_model() const;
    void apply_ground(const studio::machines::GroundModel& model);
    bool send_ground(studio::machines::GroundOrder order);
    void restore_ground();
    void settle_ground();
    void advance_ground(double seconds);
    bool take_ground();
    void update_airlock(WalkWorld* initial=nullptr);
    void update_pond_cell(std::size_t index,WalkWorld* initial=nullptr);
    struct Excavation {
        struct Cell {
            int pose{};
            Vec center{}, size{};
            double mass{1.}, height{1.}, falling{};
        };
        struct Spoil { int pose{}; double x{},z{},width{},depth{},weight{}; };
        std::string wall;
        std::size_t layers{};
        double packing{}, cavity{}, grade{}, mound{}, cadence{};
        bool open{};
        std::vector<Cell> cells;
        std::vector<Spoil> spoil;
    };
    std::vector<Excavation> excavations;
    bool open_excavation();
    bool dig_excavation();
    bool step_excavation(double dt);
    bool save_excavations() const;
    void restore_excavations(WalkWorld& world);
    void update_excavation(Excavation& site,WalkWorld* initial=nullptr);
    struct ObjectPlacement {
        std::optional<std::size_t> item;
        Vec center{}, normal{};
        Mat rotation=identity;
        Mat transform=identity;
        double margin{-1.};
        bool hit{}, valid{}, locked{};
    };
    ObjectPlacement placement_tool;
    std::map<std::size_t,std::optional<Mat>> portable_state;
    std::string_view equipped_edit_tool() const;
    bool cycle_placement_item(int direction);
    void aim_placement();
    bool target_placement_item();
    void rotate_placement(int axis,double radians);
    bool confirm_placement();
    // An action that asked the Room edit card and waits for the house tick to run it.
    std::function<bool()> card_retry;
    bool card_pending() const { return bool(card_retry); }
    bool retry_card_action();
    void load_portable_items();
    bool save_portable_items() const;
    struct ShopWork {
        std::vector<std::string> requires_parts, produces;
    };
    struct ShopStation {
        std::string label;
        Vec position{}, normal{}, half{};
        std::map<std::string,ShopWork> work;
        bool selector{};
    };
    struct ShopRecipe {
        std::string engine, label, output;
        int pose{};
        std::set<std::string> parts;
    };
    std::vector<ShopStation> engine_shop;
    std::vector<ShopRecipe> shop_recipes;
    std::size_t active_shop_recipe{};
    const ShopStation* aimed_engine_shop() const;
    bool use_engine_shop();
    bool save_engine_shop(std::size_t selected,const std::set<std::string>& selected_parts) const;
    const FaceControl* aimed_face_control() const;
    bool face_control_available(const FaceControl& control) const;
    const RackBinder* aimed_rack_binder() const;
    const InventoryPart* aimed_case_booklet() const;
    bool case_booklet_open(std::size_t cover) const;
    std::optional<std::size_t> aimed_inventory_part() const;
    bool aimed_fabricator_output() const;
    bool aimed_office_catalogue() const;
    bool aimed_office_computer() const;
    bool aimed_office_tower() const;
    std::optional<Vec> office_tower;
    // The office bulletin board's face and the environment variable naming its folder of documents.
    bool aimed_office_bulletin() const;
    // The energy controller's server front panel, where its page is read.
    std::optional<Vec> energy_controller_face;
    bool aimed_energy_controller() const;
    // The weather vane on the roof weather station's landing: the property's heading (degrees from north of its +z
    // front), latitude and longitude, put on the heavens' vane port and saved in vane-state.txt.
    std::optional<Vec> weather_vane_face;
    std::array<double,3> vane{};
    bool vane_published{};
    bool aimed_weather_vane() const;
    bool set_vane(const std::array<double,3>& settings);
    void publish_vane();
    std::optional<Vec> office_bulletin;
    std::string office_bulletin_env;
    struct TimingCrystal { std::string board, reference, frequency; };
    std::vector<TimingCrystal> timing_crystals;
    std::optional<std::size_t> aimed_stock_rack() const;
    // Fabricator Server requests are asynchronous: `then` runs from a later frame tick with the feedback.
    void order_office_part(std::string_view key, int quantity, std::function<void(const std::string&)> then);
    void load_office_parcel(const OfficeStock::Entry& stock, std::function<void(const std::string&)> then);
    // Posts an "offer" chain that drains the mail tray one reply at a time; office_mail_pending guards it.
    void refresh_office_mail();
    bool office_mail_pending{};
    bool take_fabricator_output(std::size_t index);
    const InventoryPart::HarnessVariant* active_harness(const InventoryPart& lead) const;
    void refresh_fabricator_pickup();
    void refresh_print_pickup();
    void refresh_programmed_pickup();
    bool save_inventory_custody() const;
    bool restore_inventory_custody();
    void prepare_panel_order(std::string_view machine, const PanelOffsets& offsets,
                             std::function<void(const std::string&)> then);
    bool use_inventory_part(bool precise = false);
    bool place_inventory_part();
    bool edit_garden_soil(int layers);
    bool aimed_workbench() const;
    bool aimed_notebook() const;
    int aimed_fabricator_terminal() const;
    void print_mesh(std::string_view source,std::string_view key,std::function<void(const std::string&)> then);
    std::string list_paper_sheets(std::size_t page) const;
    void print_paper_sheet(std::size_t number,std::function<void(const std::string&)> then);
    const Door* paper_service_door() const;
    bool service_paper_printer();
    bool aimed_panel_sketchbook() const;
    bool aimed_circuit_sketchbook() const;
    const MapMachine* inventory_machine() const;
    MapMachine* inventory_machine();
    bool drag_face_control(double y, double x = 0.);
    void release_face_control(bool click = false);
    std::vector<FaceControl> face_controls;
    std::vector<LightPanelPose> light_panel_poses;
    std::vector<ToneSegment> tone_segments;
    std::vector<RackBinder> rack_binders;
    std::vector<InventoryPart> inventory_parts;
    struct MeshUpdate {
        unsigned first{}, capacity{};
        std::string revision;
        std::vector<float> vertices;
    };
    struct SheetMesh : MeshUpdate {
        std::array<Vec,3> axes;
        Vec minimum, maximum;
    };
    struct PcbMesh : MeshUpdate {
        std::string material;
        unsigned detail{};
    };
    std::map<int,SheetMesh> sheet_meshes;
    std::map<int,std::vector<PcbMesh>> pcb_meshes;
    struct CurtainMesh : MeshUpdate {
        std::vector<float> frames;
        int sample{};
        std::uint64_t live_revision{};
    };
    std::vector<CurtainMesh> curtain_meshes;
    void stage_panel_mount(std::size_t tray, const std::string& face, const std::string& revision,
                           std::span<const float> vertices, const PanelOffsets& offsets);
    void stage_mesh(MeshUpdate& mesh, const std::string& revision, std::vector<float> vertices);
    std::optional<Vec> inventory_workbench;
    std::optional<Vec> workbench_notebook;
    std::optional<std::array<Vec,2>> fabricator_terminal;
    struct PaperSheet {
        std::string label;
        std::filesystem::path document;
        bool construction{};
        std::vector<std::pair<Vec,Vec>> boxes;
        std::map<std::string,int> materials;
        std::string tool;
    };
    std::vector<PaperSheet> paper_sheets;
    std::string set_construction_fastener(std::string_view settings);
    std::string set_wall_joint(std::string_view settings);
    struct ConstructionSite {
        // Treatment is entered before construction and belongs to this site.
        std::size_t recipe{};
        Vec origin{};
        double yaw{};
        bool clamped{}, glued{}, reverse_skins{};
        std::string adhesive;
        double clamp_pressure_pa{}, cure_seconds{};
        std::size_t tool{};
    };
    std::optional<ConstructionSite> construction_site;
    std::vector<std::string> construction_escrow,construction_spent;
    std::size_t construction_serial{};
    bool construction_building{};
    std::optional<ConstructionSite> construction_preview(std::size_t recipe) const;
    bool use_construction(const std::filesystem::path& editions);
    bool cancel_construction();
    bool use_shoring();
    void sync_shoring();
    bool save_construction(const std::filesystem::path& destination,bool assembled=false) const;
    void restore_construction();
    std::string paper_output;
    std::size_t paper_serial{};
    int printer_antenna_pose{-1};
    double printer_antenna_travel{};
    std::optional<PanelSketchbook> panel_sketchbook;
    std::optional<CircuitSketchbook> circuit_sketchbook;
    std::optional<OfficeStock> office_stock;
    std::string inventory_feedback;
    std::optional<MapConsoleAction> held_map_dial;
    double map_drag_distance{};
    void place_for_verification(const Vec& position);
    void resume_after_wall_press(const Vec& eye,const Vec& heading);
    void open_for_verification(std::size_t door);
    const WalkWorld& walking() const;
    bool machine_walking() const { return !local_walk; }
    bool safety_mode() const { return safety; }
    bool can_resume_machines() const { return bool(paused_machines); }
    void set_safety_mode(bool enabled);
    bool using_walk_recovery() const { return walk_recovery; }
    ViewPose view_pose() const;
    void retry_machine_walk();

    Vec sun_direction;
    // The house's own colour for the outdoor light, before the heavens' atmosphere tints it.
    std::optional<Vec> sun_base_color;
    Vec light_mesh_center{};
    double light_mesh_radius{.070};
    double fov{};
    int avatar_pose{};
    int monitor_knob_pose{};
    int phong_led{-1};
    double authored_eye_height{};
    std::filesystem::path folder;
    std::vector<Placement> placements;
    std::vector<Light> lights;
    std::vector<Light> grouped_lights;
    const std::vector<Light>& light_sources(std::size_t limit) const;
    std::optional<MapMonitor> monitor;
    std::optional<BlueprintScreen> projection;
    std::array<std::optional<MonitorSurface>,2> hdr_monitors;
    int hdr_monitor_material{-1};
    std::optional<WallProjection> wall_projection;
    std::optional<MonitorSurface> lab_tv;
    int lab_tv_material{-1};
    std::optional<MonitorSurface> light_profile_screen;
    int light_profile_material{-1};
    std::shared_ptr<const std::vector<float>> fiber_geometry;
    std::vector<uint8_t> fiber_slide;
    std::map<std::string, std::size_t> materials;
    std::size_t vertices{};
    struct PendingLoad {
        Vec eye, target;
        double authored_eye{};
        std::vector<Light> lamps;
        std::string dll, entry;
        bool standalone_still{};
    };
    std::unique_ptr<PendingLoad> pending_load;
    void complete_load(PendingLoad& load);
    std::unique_ptr<MapMachine> map_machine;

private:
    void post_office_mail_offer();
    std::string stage_prepared_panel_order(std::string feedback, const PanelOffsets& offsets);
    bool safety{};
    bool resume_walk_board{};
    bool walk_recovery{};
    std::unique_ptr<MapMachine> paused_machines;
    const FaceControl* held_control{};
    double face_drag_distance{};
    bool face_drag_moved{};
    bool dispatch_control(const FaceControl& control, int steps);
    void sync_inventory_poses();
    std::uint64_t inventory_output_revision{};
    int send(WalkCommand command,bool route_receiver=true,std::function<void(int)> then={});
    std::shared_ptr<WalkWorld> local_walk = std::make_shared<WalkWorld>();
};
} // namespace studio
