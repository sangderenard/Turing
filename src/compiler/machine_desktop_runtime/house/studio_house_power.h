#pragma once
#ifdef STUDIO_MACHINE_ROW
#error "Machine code cannot include studio_house_power.h: a machine reads its pins, its own table and the system calls it drives, never the shell."
#endif

// The shell's side of the house power: no simulation. The house power machine (machines/house_power_core) runs
// below the house transformer on the house's own ticks. The shell
//   - reads the export's records and loads the compiled kernels (system calls) at load, and hands the machine its model;
//   - takes the machine's state off its port and shows it;
//   - turns the game's hands (breakers, switches, cards, the meter) into orders on the machine's order port;
//   - writes the save file when the machine asks.
// Until the machine's first state arrives, every reading is the unpowered-house default.

#include "../machines/house_power_core.h"

#include <SDL3/SDL.h>

#include <array>
#include <cstdint>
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
    using Model = machines::HousePowerModel;
    using Order = machines::HousePowerOrder;
    using Position = std::array<double,3>;
    struct Control {
        std::string id, label;
        Position center{}, half{}, normal{};
    };
    using Supply = Model::Supply;
    using Feeder = Model::Feeder;
    using Panel = Model::Panel;
    using Protection = Model::Protection;
    using Reading = Model::Reading;
    using Breaker = Model::Breaker;
    using Transformer = Model::Transformer;

    void record(std::string_view key, std::istream& row);
    struct GeneratorReading {
        double rpm{}, crank_angle_deg{}, phase_v{}, line_v{}, frequency_hz{}, output_w{}, fuel_frac{};
        bool running{};
    };
    void install_generator(std::string engine);
    void take_generator(const GeneratorReading& reading);
    bool generator_start() const { return read("gen_run")>.5; }
    // Loads the kernels and the save: the model the machine starts from.
    void boot(const std::filesystem::path& folder);
    bool booted() const { return booted_; }
    // Each building under its own can on the estate backbone (named by the feeder that serves its panel) gets its
    // own power machine; the house keeps the rest. Building 0 is the house.
    void partition(const std::vector<std::string>& own_cans);
    std::size_t building_count() const { return buildings_.size(); }
    const std::string& building(std::size_t index) const { return buildings_.at(index).id; }
    machines::HousePowerCore machine(std::size_t building) const;
    // A building machine's order port; set by the map machine when it seats the machine.
    void connect(std::size_t building,std::function<bool(const Order&)> send) { buildings_.at(building).send=std::move(send); }
    // A state off a building machine's port (owned; this takes it). True when it changed what is shown.
    bool take(std::size_t building,Model* state);
    std::uint64_t revision() const { return buildings_.front().revision; }
    // Every order sent has been applied by its machine.
    bool settled() const;
    // Verification fixtures only: runs the house until an order is applied, so a check reads its result.
    std::function<void()> fixture_settle;

    void set_sunlight_fraction(double fraction);
    const Control* aimed(const Position& eye, const Position& direction) const;
    const Control* control(std::string_view id) const;
    std::vector<Breaker*> breakers(std::string_view panel);
    void switch_branch(Breaker& branch);
    void test_ground(Breaker& branch);
    void reset_ground(Breaker& branch);
    void set_leakage(Breaker& branch,double amps);
    void adjust_reactive(Breaker& branch,double delta);
    // The meter held at a breaker or its outlet: the machine's last reading there (request now, read later).
    Reading measure(const Breaker& branch,bool outlet=false,double offset=0.);
    const auto& feeders() const { return model_.feeders; }
    void select_supply(const std::string& id,Supply source);
    Supply supply(const std::string& id) const { return model_.supply(id); }
    std::string supply_label(const std::string& id) const;
    const auto& branches() const { return model_.branches; }
    bool transfer_closed() const { return model_.transfer_closed; }
    void switch_transfer();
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
    // Every building's machine has sent its first state.
    bool ready() const;
    double read(std::string_view column) const { return model_.read(column); }
    bool utility_closed() const { return model_.utility_closed; }
    bool generator_available() const { return !engine_id_.empty(); }
    bool generator_ready() const { return model_.engine_ready; }
    double crank_angle() const { return model_.crank_angle; }
    const std::map<std::string,Panel>& panels() const { return model_.panels; }
private:
    struct Unload {
        void operator()(SDL_SharedObject* object) const { SDL_UnloadObject(object); }
    };
    struct Library { std::string library, entry; };
    // A building's share of the house's records: the whole-house indices of its own, in its machine's order.
    struct Building {
        std::string id;
        std::vector<int> branches, feeders, transformers, racks;
        std::vector<std::string> panels;
        std::function<bool(const Order&)> send;
        std::uint64_t ticket{}, answered{}, revision{};
        Model::Probe probe{};
        Reading probe_reading{};
        bool received{};
    };
    struct Seat { std::size_t building{}; int local{-1}; };
    void send(std::size_t building,Order order);
    Seat branch_seat(const Breaker& branch) const;
    Model model_;
    std::vector<Building> buildings_;
    std::vector<Seat> branch_seats_, feeder_seats_, transformer_seats_, rack_seats_;
    std::map<std::string,Seat,std::less<>> panel_seats_;
    std::map<std::string,Library,std::less<>> libraries_;
    std::vector<std::unique_ptr<SDL_SharedObject,Unload>> objects_;
    std::vector<Control> controls_;
    std::filesystem::path save_path_;
    std::string engine_id_;
    double sunlight_{-1.};
    bool booted_{};
};
}
