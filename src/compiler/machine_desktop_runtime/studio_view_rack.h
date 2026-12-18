#pragma once
#ifdef STUDIO_MACHINE_ROW
#error "Machine code cannot include studio_view_rack.h: a machine reads its pins, its own table and the system calls it drives, never the shell."
#endif

#include "studio_blueprint_machine.h"
#include "machines/phong_view_packet.h"
#include <functional>
#include <map>
#include <span>

namespace studio {
struct LightMixValue;
struct PhongView;
inline constexpr double emissive_importance_packet = machines::phong_emissive_importance;

class ViewRack {
public:
    struct Optics {
        double focal_mm{}, focus_m{}, f_number{}, gate_width{}, gate_height{};
        double image_distance{}, pupil_radius{}, film_irradiance{};
        double field(double aspect) const;
    };
    struct Plan {
        Vec eye, direction;
        double fov{}, aspect{}, exposure{};
        std::vector<double> visible;
        std::vector<unsigned> linear_passes;
        std::size_t scene_occluded{};
        bool high_detail = true;
        bool from_filter{};
        bool sampled{};
        std::optional<Optics> optics;
    };
    struct StillCamera {
        Vec eye, direction;
        double fov{};
        std::optional<Optics> optics;
    };
    struct Exposure {
        int x{}, y{}, width{}, height{}, light{-1};
        int light_count{};
        bool last{};
    };

    struct Fiber {
        std::string plug;
        int slots{}, keep{};
    };
    using Fibers = std::map<std::string,Fiber>;
    void seat_fiber(const std::string& name, bool seated);
    bool connected(const std::string& name) const;
    bool shadow_filtered() const;
    bool guidance_current() const;
    ViewRack();
    ~ViewRack();
    void boot(NodusHeadlessGraph* root, NodusHeadlessGraph* house, BlueprintMachine::Endpoint desk,
              BlueprintMachine::Endpoint walk, BlueprintMachine::Endpoint camera, BlueprintMachine::Endpoint filter,
              const std::filesystem::path& folder, const std::string& camera_board, const std::string& filter_board,
              BlueprintMachine::Endpoint phong, int phong_table, int scene_row, const Fibers& fibers);
    const Plan& update(const ViewPose& walk, double fov, double aspect, double exposure, std::size_t lights,
                       std::span<const Mat> poses = {}, int width = 0, int height = 0,
                       const StillCamera* still = nullptr);
    StillCamera still_camera(const ViewPose& walk, double fov, double aspect) const;
    // The window the camera serves, put on the Player Camera's display pin once a frame: the window's size
    // and the player's exposure keys. The camera builds its views from it and the walker wire in its own tick.
    bool publish_display(int width, int height, double exposure);
    // Load-time settings of the camera: the export's field of view, the house's lamp count, and whether the
    // video matrix carries the feeds.
    void attach_lens(double fov, std::size_t lamps);
    void attach_video_matrix(bool buffered);
    // The most values one view signal on the phong_view wire can hold in this house.
    std::size_t view_signal_values() const;
    // Wire Walk / Collide's walker output into the Player Camera's walker pin.
    void wire_walker(BlueprintMachine::Endpoint walk, int walk_table, int walk_row);

    std::optional<StillCamera> video_camera(const ViewPose& walk,double fov,double aspect,int feed) const;
    bool has_sampled_visibility() const;
    bool sampled_visibility_enabled() const;
    bool adjust_sampled_visibility(int steps);
    void attach_geometry(std::shared_ptr<const std::vector<float>> geometry);
    void attach_emitters(std::span<const Light> lamps);
    void wire_room_proximity(int clock_table,int clock_contact,std::span<const std::string> rooms);
    bool room_proximity_received() const;
    static bool light_intersects_view(const Light& light,const LightMixValue& mix,const PhongView& view,
                                      double threshold,double near_plane,double far_plane);
    std::span<const double> live_light_mask(std::span<const Light> sources,
        std::span<const LightMixValue> settings,const PhongView& view,double near_plane,double far_plane);
    std::filesystem::path table_product(const NodusHeadlessGraph* graph, int module) const;
    struct GeometryGroup {
        std::string identity;
        std::vector<std::string> labels;
    };
    std::span<const GeometryGroup> geometry_groups() const;
    bool geometry_group_enabled(std::size_t index) const;
    void toggle_geometry_group(std::size_t index);
    std::span<const double> geometry_group_mask() const;
    std::uint64_t geometry_group_revision() const;
    // Never waits and never steps the graph. Posts the request for these views
    // once and returns at once: the filtered masks when the reply for exactly
    // these views has arrived (shadow_filtered() is then true), otherwise the
    // Desk's unfiltered casters, or nothing when that backup is absent
    // (shadow_filtered() is false). A caller that needs the filtered masks calls
    // again with the same views after a later frame. standalone_still no longer
    // waits; it only makes a failed Camera board throw here.
    std::vector<std::uint32_t> shadow_casters(std::span<const Mat> views, bool standalone_still = false);
    void invalidate_view();
    void translate_geometry(int pose, const Vec& translation);
    void enable_guidance(bool enabled);
    void scene_occlusion_for_verification(bool enabled);
    bool high_detail() const;
    void adjust_detail(int steps);
    bool adjust_camera(std::string_view action, int steps);
    std::optional<double> camera_position(std::string_view action) const;
    std::optional<Optics> camera_optics() const;
    bool select_camera_head(std::string_view owner);
    bool mounted_camera() const;
    // Never waits and never steps the graph. The first call posts the shot order
    // and returns 0 without calling expose: not issued yet. The Camera board
    // issues the whole schedule on a house tick. The same call (same width,
    // height, tile and exposure_limit, same light plan) after a later frame
    // hands every exposure to expose and returns their count, which is never 0;
    // it keeps doing so until the light plan changes or four newer orders have
    // displaced it. Several different orders may be outstanding at once.
    std::size_t capture(int width, int height, int tile, const std::function<void(const Exposure&)>& expose,
                        int exposure_limit = 100);
    std::uint64_t revision() const;
    std::uint64_t render_revision() const;
    std::uint64_t override_revision() const;

private:
    struct Circuit;
    std::unique_ptr<Circuit> circuit_;
};

// One view's context as the Player Camera sends it to the Phong scene chip on the phong_view fiber:
// feed (-1 the direct view, 0 the walker's eye, 1 the selected head), eye, direction, field of view,
// aspect, exposure, detail, filtered, occluded instances, optics, the camera's render revision, the
// visibility mask, the light passes, and a closing sequence number.
struct PhongViewContext {
    int feed{-1};
    ViewRack::Plan plan;
    std::uint64_t render_revision{};
};
inline constexpr std::size_t phong_view_header = machines::phong_view_header;
std::vector<double> encode_phong_view(int feed, const ViewRack::Plan& plan, std::uint64_t render_revision,
                                      std::uint64_t sequence);
std::optional<PhongViewContext> decode_phong_view(std::span<const double> packet);
} // namespace studio
