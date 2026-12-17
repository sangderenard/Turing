#pragma once
#ifdef STUDIO_MACHINE_ROW
#error "Machine code cannot include studio_house_power.h: a machine reads its pins, its own table and the system calls it drives, never the shell."
#endif

#include <SDL3/SDL.h>

#include <array>
#include <filesystem>
#include <functional>
#include <istream>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace studio {

class HousePower {
public:
    using Position = std::array<double,3>;
    struct Control {
        std::string id, label;
        Position center{}, half{}, normal{};
    };
    enum class Supply : int { utility=-1, off=0, battery=1 };
    struct Feeder {
        std::string id, label, panel;
        Supply source;
        // false: the panel has its own transformer on the estate backbone and
        // no blade on the house transfer switch; its source stays utility.
        bool switched{true};
        double loop_ohm{}, amps{}, drop_v{};
        std::string gauge, insulation;
        double length_m{};
    };
    struct Panel {
        std::string label;
        double rating{};
        bool closed{true}, tripped{}, service_only{};
    };
    enum class Protection { none, breaker, outlet };
    struct Reading { double watts{},amps{},volts{},vars{},ohms{-1.},residual{}; bool trip{}; };
    struct Breaker {
        std::string id, label, panel, room, card, feeder;
        bool closed{true}, tripped{}, card_installed{};
        double rating{}, meter_w{}, card_w{}, volts{}, amps{};
        Protection protection{};
        bool ground_open{};
        double leakage_a{}, card_var{}, active_a{}, reactive_a{};
        double outlet_v() const { return ground_open ? 0. : volts; }
        bool outlet_open() const { return ground_open && protection==Protection::outlet; }
    };
    struct Transformer {
        std::string id, room, branch, card;
        double rated_v{}, rated_a{}, efficiency{}, primary_v{}, primary_w{};
        double secondary_v{}, secondary_a{}, load_ohm{}, work_fraction{}, field_bytes{};
        bool card_installed{}, timing{};
    };

    void record(std::string_view key, std::istream& row);
    struct GeneratorReading {
        double rpm{}, crank_angle_deg{}, phase_v{}, line_v{}, frequency_hz{}, output_w{}, fuel_frac{};
        bool running{};
    };
    void install_generator(std::string engine);
    void take_generator(const GeneratorReading& reading);
    bool generator_start() const { return read("gen_run")>.5; }
    void boot(const std::filesystem::path& folder);
    bool advance(double elapsed);
    void set_sunlight_fraction(double fraction);
    const Control* aimed(const Position& eye, const Position& direction) const;
    const Control* control(std::string_view id) const;
    std::vector<Breaker*> breakers(std::string_view panel);
    void switch_branch(Breaker& branch);
    void test_ground(Breaker& branch);
    void reset_ground(Breaker& branch);
    void set_leakage(Breaker& branch,double amps);
    void adjust_reactive(Breaker& branch,double delta);
    Reading measure(const Breaker& branch,bool outlet=false,double offset=0.);
    Reading detect(double volts,double active,double reactive,double leakage,double offset=0.);
    const auto& feeders() const { return feeders_; }
    void select_supply(const std::string& id,Supply source);
    Supply supply(const std::string& id) const;
    std::string supply_label(const std::string& id) const;
    const auto& branches() const { return branches_; }
    bool transfer_closed() const { return transfer_closed_; }
    void switch_transfer() { transfer_closed_=!transfer_closed_; apply(); }
    void switch_panel(std::string_view panel);
    void swap_card(Breaker& branch);
    void adjust_card(Breaker& branch, double delta);
    void switch_utility();
    void export_contract(bool enabled,double rate);
    void cycle_generator();
    void save() const;
    double light_level(std::string_view scope) const;
    double volts_in(std::string_view room) const;
    double volts_at(std::string_view branch) const;
    std::optional<double> rack_volts(std::string_view owner) const;
    std::string_view rack_room(std::string_view owner) const;
    void sample_rack_connections(const std::function<bool(std::string_view)>& connected);
    bool supplies(std::string_view room) const;
    Transformer* transformer(std::string_view id);
    const Transformer* transformer_for(std::string_view room) const;
    void sample_transformer(std::string_view room,double work_fraction,double field_bytes);
    void transformer_card(Transformer& unit);
    void transformer_timing(Transformer& unit);
    bool ready() const { return !kernels_.empty(); }
    double read(std::string_view column) const;
    bool utility_closed() const { return utility_closed_; }
    bool generator_available() const { return !engine_id_.empty(); }
    bool generator_ready() const { return engine_ready_; }
    double crank_angle() const { return crank_angle_; }
    const std::map<std::string,Panel>& panels() const { return panels_; }
private:
    using Columns = std::map<std::string,double,std::less<>>;
    struct Unload {
        void operator()(SDL_SharedObject* object) const { SDL_UnloadObject(object); }
    };
    struct Kernel {
        std::string library, entry;
        std::unique_ptr<SDL_SharedObject,Unload> object;
        void (*call)(const double*,double*){};
        std::vector<std::string> inputs, outputs;
        std::vector<double> feed, result;
        void run(Columns& state, const Columns& override = {});
    };
    struct Rack {
        struct Outlet {
            int index{};
            std::string owner;
            double admittance{}, volts{};
            bool connected{true};
        };
        std::string id, branch;
        Columns columns;
        std::vector<Outlet> outlets;
        double wall_w{};
    };
    void step(double seconds);
    void apply();
    void restore();
    bool panel_closed(std::string_view panel) const;
    double branch_feed(const Breaker& branch) const;
    std::map<std::string,Kernel,std::less<>> kernels_;
    Columns state_;
    std::map<std::string,Panel> panels_;
    std::vector<Control> controls_;
    std::vector<Feeder> feeders_;
    std::vector<Breaker> branches_;
    std::vector<Transformer> transformers_;
    std::vector<Rack> racks_;
    std::map<std::string,std::string,std::less<>> light_branches_;
    std::filesystem::path save_path_;
    std::string engine_id_;
    double crank_angle_{};
    bool engine_ready_{};
    double pending_{};
    double service_rating_{200.};
    double grid_voltage_{120.};
    double authored_pv_amps_{};
    bool utility_closed_{true}, transfer_closed_{true};
};
}
