#include "studio_house_power.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace studio {

void HousePower::record(std::string_view key,std::istream& row) {
    auto vec = [&](Position& p) { row >> p[0] >> p[1] >> p[2]; };
    auto& m=model_;
    std::string id, name;
    if (key=="house_power_kernel") {
        row >> id;
        auto& law=libraries_[id];
        row >> std::quoted(law.library) >> std::quoted(law.entry);
        (void)m.kernels[id];
    } else if (key=="house_power_input") {
        double value{};
        row >> id >> name >> value;
        m.kernels.at(id).inputs.push_back(name);
        m.state.try_emplace(name,value);
    } else if (key=="house_power_output") {
        row >> id >> name;
        m.kernels.at(id).outputs.push_back(name);
        m.state.try_emplace(name,0.);
    } else if (key=="house_power_service") {
        row >> m.service_rating;
    } else if (key=="house_power_panel" || key=="house_power_control") {
        Control control;
        row >> id >> std::quoted(control.label);
        control.id=id;
        vec(control.center);
        vec(control.half);
        vec(control.normal);
        if (key=="house_power_panel") {
            auto& panel=m.panels[id];
            panel.label=control.label;
            row >> panel.rating;
        }
        controls_.push_back(std::move(control));
    } else if (key=="house_power_direct") {
        row>>id;
        m.panels.at(id).service_only=true;
    } else if (key=="house_power_feeder") {
        std::string feed,label,panel;
        double loop{};
        if (!(row>>std::quoted(id)>>std::quoted(label)>>std::quoted(panel)>>feed>>loop) ||
            (panel.empty() ? (feed!="off" || loop!=0.) :
                (!m.panels.contains(panel) || m.panels.at(panel).service_only ||
                 (feed!="utility" && feed!="transfer" && feed!="service"))) ||
            !(loop>=0.) || id.empty() ||
            std::ranges::find(m.feeders,panel,&Feeder::panel)!=m.feeders.end() ||
            std::ranges::find(m.feeders,id,&Feeder::id)!=m.feeders.end())
            throw std::runtime_error("Invalid generator room feeder "+id);
        m.feeders.push_back({id,label,panel,panel.empty()?Supply::off:feed=="transfer"?Supply::battery:Supply::utility,
                             feed!="service",loop});
        auto& f=m.feeders.back();
        f.switched=feed!="service";
        row>>std::quoted(f.gauge)>>std::quoted(f.insulation)>>f.length_m;
    } else if (key=="house_power_branch") {
        Breaker branch;
        row >> std::quoted(branch.id) >> std::quoted(branch.label) >> branch.panel >> std::quoted(branch.room)
            >> branch.feeder >> branch.rating >> branch.meter_w >> std::quoted(branch.card);
        const bool valid=m.feeders.empty()?(branch.feeder=="transfer" || branch.feeder=="utility"):
            (m.panels.at(branch.panel).service_only && branch.feeder=="utility") ||
            std::ranges::any_of(m.feeders,[&](const Feeder& f){return f.id==branch.feeder && f.panel==branch.panel;});
        if (!valid || !m.panels.contains(branch.panel) || !(branch.rating>0) || !(branch.meter_w>=0))
            throw std::runtime_error("Invalid house breaker "+branch.id);
        branch.card_w=branch.meter_w;
        m.branches.push_back(std::move(branch));
    } else if (key=="house_power_gfci") {
        row>>std::quoted(id)>>name;
        if (m.branches.empty() || m.branches.back().id!=id || (name!="breaker" && name!="outlet"))
            throw std::runtime_error("Unbound ground-fault protection "+id);
        m.branches.back().protection=name=="outlet"?Protection::outlet:Protection::breaker;
    } else if (key=="house_power_light") {
        row >> std::quoted(name) >> std::quoted(id);
        m.light_branches.emplace(name,id);
    } else if (key=="house_power_transformer") {
        Transformer unit;
        Control control;
        row >> std::quoted(unit.id) >> std::quoted(unit.room) >> std::quoted(unit.branch);
        control.id=unit.id;
        control.label="Isolation transformer";
        vec(control.center);
        vec(control.half);
        vec(control.normal);
        row >> unit.rated_v >> unit.rated_a >> unit.efficiency >> std::quoted(unit.card);
        if (!(unit.rated_v>0.) || !(unit.rated_a>0.) || !(unit.efficiency>0. && unit.efficiency<=1.))
            throw std::runtime_error("Invalid transformer "+unit.id);
        m.transformers.push_back(std::move(unit));
        controls_.push_back(std::move(control));
    } else if (key=="house_power_rack") {
        auto& rack=m.racks.emplace_back();
        row >> std::quoted(rack.id) >> std::quoted(rack.branch);
    } else if (key=="house_power_rack_parameter" && !m.racks.empty()) {
        double value{};
        row >> std::quoted(name) >> value;
        m.racks.back().columns.emplace(name,value);
    } else if (key=="house_power_rack_outlet" && !m.racks.empty()) {
        auto& outlet=m.racks.back().outlets.emplace_back();
        row >> outlet.index >> std::quoted(outlet.owner) >> outlet.admittance;
    } else {
        throw std::runtime_error("Unknown house power record");
    }
    if (!row) throw std::runtime_error("Invalid house power record "+std::string(key));
}

void HousePower::boot(const std::filesystem::path& folder) {
    auto& m=model_;
    if (m.kernels.empty()) return;
    if (m.branches.empty() || !(m.service_rating>0)) throw std::runtime_error("Incomplete house power service");
    for (const auto* id : {"start","transfer","feeder","supply","meter","room"}) (void)m.kernels.at(id);
    if (!m.transformers.empty()) (void)m.kernels.at("transformer");
    // Loading the compiled kernels is a system call: the shell's, at load. The machine only calls them.
    for (auto& [id,law]:m.kernels) {
        const auto& library=libraries_.at(id);
        if (law.inputs.empty() || law.outputs.empty() ||
            std::filesystem::path(library.library).filename()!=library.library)
            throw std::runtime_error("Invalid house power kernel path or schema");
        const auto path=(folder/library.library).u8string();
        auto& object=objects_.emplace_back(SDL_LoadObject(reinterpret_cast<const char*>(path.c_str())));
        if (!object) throw std::runtime_error(SDL_GetError());
        law.call=reinterpret_cast<decltype(law.call)>(SDL_LoadFunction(object.get(),library.entry.c_str()));
        if (!law.call) throw std::runtime_error(SDL_GetError());
        law.feed.resize(law.inputs.size());
        law.result.resize(law.outputs.size());
    }
    if (!m.racks.empty()) {
        (void)m.kernels.at("rack_strip");
        for (const auto& rack:m.racks)
            if (std::ranges::find(m.branches,rack.branch,&Breaker::id)==m.branches.end())
                throw std::runtime_error("Rack has no room feed: "+rack.id);
    }
    m.state["contract_limit_a"]=m.service_rating;
    m.grid_voltage=m.state.at("utility_v");
    m.authored_pv_amps=read("pv_available_a");
    m.state["gen_rpm"]=0.;
    save_path_=folder/"house-power-state.txt";
    std::ifstream in(save_path_);
    std::ostringstream text;
    text << in.rdbuf();
    m.restore(text.str());
    booted_=true;
}

bool HousePower::take(Model* state) {
    std::unique_ptr<Model> owned(state);
    if (!owned) return false;
    auto& m=model_;
    // The machine's model has the same structure as the one it was given: copy into it in place, so the breakers,
    // feeders and transformers the game's pages hold stay where they are.
    if (owned->branches.size()!=m.branches.size() || owned->feeders.size()!=m.feeders.size() ||
        owned->transformers.size()!=m.transformers.size() || owned->racks.size()!=m.racks.size() ||
        owned->panels.size()!=m.panels.size())
        throw std::runtime_error("The house power machine's state differs from its model");
    const bool changed=!received_ || owned->revision!=m.revision || owned->answered!=m.answered ||
                       owned->probe_reading.amps!=m.probe_reading.amps || owned->probe_reading.watts!=m.probe_reading.watts;
    std::ranges::copy(owned->branches,m.branches.begin());
    std::ranges::copy(owned->feeders,m.feeders.begin());
    std::ranges::copy(owned->transformers,m.transformers.begin());
    std::ranges::copy(owned->racks,m.racks.begin());
    for (auto& [id,panel]:m.panels) panel=owned->panels.at(id);
    m.state=std::move(owned->state);
    m.crank_angle=owned->crank_angle;
    m.engine_ready=owned->engine_ready;
    m.grid_voltage=owned->grid_voltage;
    m.utility_closed=owned->utility_closed;
    m.transfer_closed=owned->transfer_closed;
    m.utility_var=owned->utility_var;
    m.probe=owned->probe;
    m.probe_reading=owned->probe_reading;
    m.revision=owned->revision;
    m.answered=owned->answered;
    received_=true;
    if (owned->save_due) save();
    return changed;
}

void HousePower::send(Order order) {
    if (!send_) return;
    order.ticket=++ticket_;
    if (!send_(order)) { --ticket_; return; }
    if (fixture_settle) fixture_settle();
}

int HousePower::index_of(const Breaker& branch) const {
    const auto& rows=model_.branches;
    const auto* first=rows.data();
    if (&branch<first || &branch>=first+rows.size()) throw std::runtime_error("Breaker is not this house's");
    return int(&branch-first);
}

void HousePower::install_generator(std::string engine) {
    engine_id_=std::move(engine);
}

void HousePower::take_generator(const GeneratorReading& reading) {
    // The panel card's last reading, on to the house power machine.
    Order order{Order::generator};
    order.value[0]=reading.rpm;
    order.value[1]=reading.crank_angle_deg;
    order.value[2]=reading.phase_v;
    order.value[3]=reading.line_v;
    order.value[4]=reading.frequency_hz;
    order.value[5]=reading.output_w;
    order.value[6]=reading.fuel_frac;
    order.value[7]=reading.running?1.:0.;
    if (send_) send_(order);
}

const HousePower::Control* HousePower::aimed(const Position& eye,const Position& direction) const {
    if (!booted_) return nullptr;
    const Control* result=nullptr;
    double closest=1.8;
    for (const auto& control:controls_) {
        double facing=0., side=0.;
        for (std::size_t i=0;i<eye.size();++i) {
            facing+=direction[i]*control.normal[i];
            side+=(eye[i]-control.center[i])*control.normal[i];
        }
        if (facing>=0. || side<=0.) continue;
        double near=0.,far=closest;
        for (std::size_t i=0;i<eye.size();++i) {
            const auto delta=control.center[i]-eye[i];
            if (std::abs(direction[i])<1e-9) {
                if (std::abs(delta)>control.half[i]) far=-1.;
                continue;
            }
            const auto a=(delta-control.half[i])/direction[i],b=(delta+control.half[i])/direction[i];
            near=std::max(near,std::min(a,b));
            far=std::min(far,std::max(a,b));
        }
        if (far>=near) { closest=near; result=&control; }
    }
    return result;
}

const HousePower::Control* HousePower::control(std::string_view id) const {
    const auto selected=std::ranges::find(controls_,id,&Control::id);
    return selected==controls_.end()?nullptr:&*selected;
}

std::optional<double> HousePower::rack_volts(std::string_view owner) const {
    for (const auto& rack:model_.racks)
        if (const auto item=std::ranges::find(rack.outlets,owner,&Model::Rack::Outlet::owner); item!=rack.outlets.end())
            return item->volts;
    return {};
}

std::string_view HousePower::rack_room(std::string_view owner) const {
    for (const auto& rack:model_.racks)
        if (std::ranges::find(rack.outlets,owner,&Model::Rack::Outlet::owner)!=rack.outlets.end()) {
            const auto branch=std::ranges::find(model_.branches,rack.branch,&Breaker::id);
            return branch==model_.branches.end()?std::string_view{}:std::string_view(branch->room);
        }
    return {};
}

void HousePower::sample_rack_connections(const std::function<bool(std::string_view)>& connected) {
    for (std::size_t r=0;r<model_.racks.size();++r) {
        const auto& outlets=model_.racks[r].outlets;
        for (std::size_t o=0;o<outlets.size();++o) {
            const bool now=connected(outlets[o].owner);
            if (now==outlets[o].connected) continue;
            Order order{Order::rack_connected,int(r),int(o)};
            order.value[0]=now?1.:0.;
            send(order);
        }
    }
}

std::vector<HousePower::Breaker*> HousePower::breakers(std::string_view panel) {
    std::vector<Breaker*> result;
    for (auto& branch:model_.branches) if (branch.panel==panel || panel=="outlet/"+branch.id) result.push_back(&branch);
    return result;
}

void HousePower::set_sunlight_fraction(double fraction) {
    if (!booted_ || fraction==sunlight_) return;
    sunlight_=fraction;
    Order order{Order::sunlight};
    order.value[0]=fraction;
    if (send_) send_(order);
}

HousePower::Reading HousePower::measure(const Breaker& b,bool outlet,double offset) {
    const auto& probe=model_.probe;
    const int index=index_of(b);
    if (probe.index!=index || probe.outlet!=outlet || probe.offset!=offset) {
        Order order{Order::meter_probe,index};
        order.value[0]=outlet?1.:0.;
        order.value[1]=offset;
        send(order);
    }
    return model_.probe_reading;
}

void HousePower::set_leakage(Breaker& b,double amps) {
    Order order{Order::set_leakage,index_of(b)};
    order.value[0]=amps;
    send(order);
}

void HousePower::test_ground(Breaker& b) { send({Order::test_ground,index_of(b)}); }
void HousePower::reset_ground(Breaker& b) { send({Order::reset_ground,index_of(b)}); }

void HousePower::adjust_reactive(Breaker& b,double delta) {
    Order order{Order::adjust_reactive,index_of(b)};
    order.value[0]=delta;
    send(order);
}

void HousePower::switch_branch(Breaker& branch) { send({Order::switch_branch,index_of(branch)}); }

std::string HousePower::supply_label(const std::string& id) const {
    switch (supply(id)) {
    case Supply::utility: return "Utility";
    case Supply::battery: return "Backed";
    default: return "Off";
    }
}

void HousePower::select_supply(const std::string& id,Supply source) {
    const auto it=std::ranges::find(model_.feeders,id,&Feeder::id);
    if (it==model_.feeders.end() || !it->switched) return;
    Order order{Order::select_supply,int(it-model_.feeders.begin())};
    order.value[0]=double(int(source));
    send(order);
}

void HousePower::switch_transfer() { send({Order::switch_transfer}); }

void HousePower::switch_panel(std::string_view id) {
    const auto at=model_.panels.find(std::string(id));
    if (at==model_.panels.end()) return;
    send({Order::switch_panel,int(std::distance(model_.panels.begin(),at))});
}

void HousePower::swap_card(Breaker& branch) { send({Order::swap_card,index_of(branch)}); }

void HousePower::adjust_card(Breaker& branch,double delta) {
    Order order{Order::adjust_card,index_of(branch)};
    order.value[0]=delta;
    send(order);
}

void HousePower::export_contract(bool enabled,double rate) {
    Order order{Order::export_contract};
    order.value[0]=enabled?1.:0.;
    order.value[1]=rate;
    send(order);
}

void HousePower::switch_utility() { send({Order::switch_utility}); }
void HousePower::cycle_generator() { send({Order::cycle_generator}); }

double HousePower::light_level(std::string_view scope) const {
    const auto route=model_.light_branches.find(scope);
    if (route==model_.light_branches.end() || !ready()) return 1.;
    const auto branch=std::ranges::find(model_.branches,route->second,&Breaker::id);
    return branch==model_.branches.end()?1.:std::clamp(branch->volts/120.,0.,1.);
}

double HousePower::volts_in(std::string_view room) const {
    const auto branch=std::ranges::find(model_.branches,room,&Breaker::room);
    return branch==model_.branches.end()||!ready()?120.:branch->volts;
}

bool HousePower::supplies(std::string_view room) const { return volts_in(room)>=96.; }

double HousePower::volts_at(std::string_view id) const {
    const auto branch=std::ranges::find(model_.branches,id,&Breaker::id);
    return branch==model_.branches.end()||!ready()?120.:branch->volts;
}

HousePower::Transformer* HousePower::transformer(std::string_view id) {
    const auto found=std::ranges::find(model_.transformers,id,&Transformer::id);
    return found==model_.transformers.end()?nullptr:&*found;
}

const HousePower::Transformer* HousePower::transformer_for(std::string_view room) const {
    const auto found=std::ranges::find(model_.transformers,room,&Transformer::room);
    return found==model_.transformers.end()?nullptr:&*found;
}

void HousePower::sample_transformer(std::string_view room,double work_fraction,double field_bytes) {
    for (std::size_t i=0;i<model_.transformers.size();++i) {
        const auto& unit=model_.transformers[i];
        if (unit.room!=room) continue;
        const auto fraction=std::clamp(work_fraction,0.,1.);
        if (unit.work_fraction==fraction && unit.field_bytes==field_bytes) continue;
        Order order{Order::sample_transformer,int(i)};
        order.value[0]=fraction;
        order.value[1]=field_bytes;
        if (send_) send_(order);
    }
}

void HousePower::transformer_card(Transformer& unit) {
    send({Order::transformer_card,int(&unit-model_.transformers.data())});
}

void HousePower::transformer_timing(Transformer& unit) {
    send({Order::transformer_timing,int(&unit-model_.transformers.data())});
}

void HousePower::save() const {
    if (save_path_.empty() || !booted_) return;
    auto temporary=save_path_;
    temporary += ".tmp";
    std::ofstream out(temporary);
    out << model_.save_text();
    out.close();
    if (!out) return;
    std::error_code ignored;
    std::filesystem::rename(temporary,save_path_,ignored);
}
}
