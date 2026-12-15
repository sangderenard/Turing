#include "studio_house_power.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace studio {

void HousePower::Kernel::run(Columns& state,const Columns& override) {
    for (std::size_t i=0; i<inputs.size(); ++i) {
        const auto alternate = override.find(inputs[i]);
        feed[i] = alternate==override.end() ? state[inputs[i]] : alternate->second;
    }
    call(feed.data(),result.data());
    for (std::size_t i=0; i<outputs.size(); ++i) {
        if (!std::isfinite(result[i])) throw std::runtime_error("House power produced a nonfinite "+outputs[i]);
        state[outputs[i]]=result[i];
    }
}

void HousePower::record(std::string_view key,std::istream& row) {
    auto vec = [&](Position& p) { row >> p[0] >> p[1] >> p[2]; };
    std::string id, name;
    if (key=="house_power_kernel") {
        row >> id;
        auto& law=kernels_[id];
        row >> std::quoted(law.library) >> std::quoted(law.entry);
    } else if (key=="house_power_input") {
        double value{};
        row >> id >> name >> value;
        kernels_.at(id).inputs.push_back(name);
        state_.try_emplace(name,value);
    } else if (key=="house_power_output") {
        row >> id >> name;
        kernels_.at(id).outputs.push_back(name);
        state_.try_emplace(name,0.);
    } else if (key=="house_power_service") {
        row >> service_rating_;
    } else if (key=="house_power_panel" || key=="house_power_control") {
        Control control;
        row >> id >> std::quoted(control.label);
        control.id=id;
        vec(control.center);
        vec(control.half);
        vec(control.normal);
        if (key=="house_power_panel") {
            auto& panel=panels_[id];
            panel.label=control.label;
            row >> panel.rating;
        }
        controls_.push_back(std::move(control));
    } else if (key=="house_power_branch") {
        Breaker branch;
        std::string feed;
        row >> std::quoted(branch.id) >> std::quoted(branch.label) >> branch.panel >> std::quoted(branch.room)
            >> feed >> branch.rating >> branch.meter_w >> std::quoted(branch.card);
        branch.backed=feed=="transfer";
        if ((feed!="transfer" && feed!="utility") || !panels_.contains(branch.panel) ||
            !(branch.rating>0) || !(branch.meter_w>=0))
            throw std::runtime_error("Invalid house breaker "+branch.id);
        branch.card_w=branch.meter_w;
        branches_.push_back(std::move(branch));
    } else if (key=="house_power_light") {
        row >> std::quoted(name) >> std::quoted(id);
        light_branches_.emplace(name,id);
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
        transformers_.push_back(std::move(unit));
        controls_.push_back(std::move(control));
    } else if (key=="house_power_rack") {
        auto& rack=racks_.emplace_back();
        row >> std::quoted(rack.id) >> std::quoted(rack.branch);
    } else if (key=="house_power_rack_parameter" && !racks_.empty()) {
        double value{};
        row >> std::quoted(name) >> value;
        racks_.back().columns.emplace(name,value);
    } else if (key=="house_power_rack_outlet" && !racks_.empty()) {
        auto& outlet=racks_.back().outlets.emplace_back();
        row >> outlet.index >> std::quoted(outlet.owner) >> outlet.admittance;
    } else {
        throw std::runtime_error("Unknown house power record");
    }
    if (!row) throw std::runtime_error("Invalid house power record "+std::string(key));
}

void HousePower::boot(const std::filesystem::path& folder) {
    if (!ready()) return;
    if (branches_.empty() || !(service_rating_>0)) throw std::runtime_error("Incomplete house power service");
    for (const auto* id : {"start","transfer","feeder","supply","meter","room"}) (void)kernels_.at(id);
    if (!transformers_.empty()) (void)kernels_.at("transformer");
    for (auto& [id,law]:kernels_) {
        if (law.inputs.empty() || law.outputs.empty() ||
            std::filesystem::path(law.library).filename()!=law.library)
            throw std::runtime_error("Invalid house power kernel path or schema");
        const auto path=(folder/law.library).u8string();
        law.object.reset(SDL_LoadObject(reinterpret_cast<const char*>(path.c_str())));
        if (!law.object) throw std::runtime_error(SDL_GetError());
        law.call=reinterpret_cast<decltype(law.call)>(SDL_LoadFunction(law.object.get(),law.entry.c_str()));
        if (!law.call) throw std::runtime_error(SDL_GetError());
        law.feed.resize(law.inputs.size());
        law.result.resize(law.outputs.size());
    }
    if (!racks_.empty()) {
        (void)kernels_.at("rack_strip");
        for (const auto& rack:racks_)
            if (std::ranges::find(branches_,rack.branch,&Breaker::id)==branches_.end())
                throw std::runtime_error("Rack has no room feed: "+rack.id);
    }
    grid_voltage_=state_.at("utility_v");
    authored_pv_amps_=read("pv_available_a");
    state_["gen_rpm"]=0.;
    save_path_=folder/"house-power-state.txt";
    restore();
    step(0.);
}

double HousePower::read(std::string_view column) const {
    const auto value=state_.find(column);
    return value==state_.end()?0.:value->second;
}

bool HousePower::panel_closed(std::string_view panel) const {
    if (auto it=panels_.find("branch-transfer"); it!=panels_.end() &&
        (!it->second.closed || it->second.tripped)) return false;
    const auto& own=panels_.at(std::string(panel));
    if (!own.closed || own.tripped) return false;
    if (panel!="grotto-panel") return true;
    const auto& junction=panels_.at("utility-junction");
    return junction.closed && !junction.tripped;
}

double HousePower::branch_feed(const Breaker& branch) const {
    if (!branch.closed || branch.tripped || !panel_closed(branch.panel)) return 0.;
    return read(branch.backed?"panel_v":"mains_v");
}

void HousePower::step(double seconds) {
    auto& s=state_;
    s["dt"]=seconds;
    s["utility_v"]=utility_closed_?grid_voltage_:0.;
    s["load_w"]=s["utility_load_w"]=0.;
    for (const auto& branch:branches_) {
        if (!branch.closed || branch.tripped || !panel_closed(branch.panel)) continue;
        auto& demand=s[branch.backed?"load_w":"utility_load_w"];
        demand+=branch.card_installed?branch.card_w:branch.meter_w;
        for (const auto& unit:transformers_) if (unit.branch==branch.id) demand+=unit.primary_w;
        for (const auto& rack:racks_) if (rack.branch==branch.id) demand+=rack.wall_w;
    }
    kernels_.at("start").run(s);
    kernels_.at("transfer").run(s);
    kernels_.at("feeder").run(s);
    s["source"]=s.at("selected_source");
    Columns supply{{"utility_v",s.at("transfer_utility_v")},{"utility_ohm",s.at("transfer_utility_ohm")}};
    if (s.at("battery_soc")>=1.) supply.emplace("bank_charge_limit_a",0.);
    kernels_.at("supply").run(s,supply);
    s["utility_out_t"]=s.at("utility_out_t_next");
    s["ags_latch"]=s.at("ags_latch_next");
    s["gen_ok_t"]=s.at("gen_ok_t_next");
    for (auto& unit:transformers_) {
        const auto branch=std::find_if(branches_.begin(),branches_.end(),
                                      [&](const auto& row){return row.id==unit.branch &&
                                          (row.room==unit.room || (row.id=="studio-lighting" && unit.room=="photo_studio"));});
        if (branch==branches_.end()) throw std::runtime_error("Transformer has no room feed: "+unit.id);
        unit.primary_v=branch_feed(*branch);
        kernels_.at("transformer").run(s,{{"primary_v",unit.primary_v},{"secondary_nominal_v",unit.rated_v},
            {"secondary_limit_a",unit.rated_a},{"efficiency",unit.efficiency},{"analog_amps",.12},
            {"work_fraction",unit.timing?unit.work_fraction:0.},{"field_bytes",unit.field_bytes},
            {"winding_card",unit.card_installed?1.:0.}});
        unit.secondary_v=s.at("secondary_v");
        unit.secondary_a=s.at("secondary_a");
        unit.load_ohm=s.at("secondary_load_ohm");
        unit.primary_w=s.at("primary_w");
    }

    std::map<std::string,double> panel_amps;
    double utility_w=0., transfer_w=0.;
    for (auto& branch:branches_) {
        branch.volts=branch_feed(branch);
        kernels_.at("room").run(s,{{"room_v",branch.volts},{"room_limit_a",branch.rating},
            {"room_card",branch.card_installed?1.:0.},{"room_meter_w",branch.meter_w},{"room_card_w",branch.card_w}});
        branch.amps=s.at("room_amps");
        for (const auto& unit:transformers_)
            if (unit.branch==branch.id && unit.primary_v>0.) branch.amps+=unit.primary_w/unit.primary_v;
        for (auto& rack:racks_) {
            if (rack.branch!=branch.id) continue;
            rack.columns["wall_v"]=branch.volts;
            for (const auto& outlet:rack.outlets)
                rack.columns["outlet_"+std::to_string(outlet.index)+"_admittance_s"]=outlet.connected?outlet.admittance:0.;
            kernels_.at("rack_strip").run(rack.columns);
            const auto amps=std::max(0.,rack.columns.at("strip_a"));
            rack.wall_w=branch.volts*amps;
            branch.amps+=amps;
            for (auto& outlet:rack.outlets)
                outlet.volts=outlet.connected?rack.columns.at("outlet_"+std::to_string(outlet.index)+"_v"):0.;
        }
        if (s.at("room_trip")>.5 || branch.amps>branch.rating) branch.tripped=true;
        if (branch.tripped) branch.amps=0.;
        if (branch.tripped) branch.volts=0.;
        panel_amps[branch.panel]+=branch.amps;
        if (panels_.contains("branch-transfer")) panel_amps["branch-transfer"]+=branch.amps;
        if (branch.panel=="grotto-panel") panel_amps["utility-junction"]+=branch.amps;
    }
    for (auto& [id,panel]:panels_)
        if (panel_amps[id]>panel.rating) panel.tripped=true;
    for (auto& branch:branches_) {
        branch.volts=branch_feed(branch);
        if (branch.volts==0.) {
            branch.amps=0.;
            for (auto& unit:transformers_) if (unit.branch==branch.id)
                unit.primary_v=unit.primary_w=unit.secondary_v=unit.secondary_a=unit.load_ohm=0.;
            for (auto& rack:racks_) if (rack.branch==branch.id) {
                rack.wall_w=0.;
                for (auto& outlet:rack.outlets) outlet.volts=0.;
            }
        }
        (branch.backed?transfer_w:utility_w)+=branch.volts*branch.amps;
    }
    // Meter final outlet deliveries after room and panel trips. Preserve the compiled charger draw.
    const double nominal_transfer_w=s.at("panel_v")*s.at("load_a");
    s["source_w"]=transfer_w+std::max(0.,s.at("source_w")-nominal_transfer_w);
    s["actual_utility_branch_w"]=utility_w;
    kernels_.at("meter").run(s);
    s["utility_kwh"]=s.at("utility_kwh_next");
    s["battery_soc"]=s.at("battery_soc_next");
    s["bank_ocv"]=s.at("bank_ocv_next");
    if (s.at("mains_v")>0. && s.at("utility_w")/s.at("mains_v")>service_rating_) utility_closed_=false;
}

bool HousePower::advance(double elapsed) {
    if (!ready()) return false;
    step_engine(elapsed);
    pending_+=elapsed;
    if (pending_<.25) return false;
    step(pending_);
    pending_=0.;
    return true;
}

void HousePower::CloseProcess::operator()(SDL_Process* process) const {
    SDL_KillProcess(process,true);
    SDL_DestroyProcess(process);
}

void HousePower::install_generator(const std::filesystem::path& program,std::string engine) {
    engine_program_=program.string();
    engine_id_=std::move(engine);
}

void HousePower::step_engine(double seconds) {
    if (!generator_available() || engine_failed_) return;
    const auto fail=[this](const std::string& reason) {
        SDL_LogError(SDL_LOG_CATEGORY_APPLICATION,"Engine Sim generator %s",reason.c_str());
        engine_process_.reset();
        engine_failed_=true;
        state_["gen_rpm"]=state_["engine_running"]=0.;
    };
    const bool start=read("gen_run")>.5;
    if (!engine_process_) {
        if (!start) return;
        const char* command[]{engine_program_.c_str(),engine_id_.c_str(),nullptr};
        engine_process_.reset(SDL_CreateProcess(command,true));
        if (!engine_process_) { fail(std::string("could not launch: ")+SDL_GetError()); return; }
    }
    int exit_status{};
    if (SDL_WaitProcess(engine_process_.get(),false,&exit_status)) {
        fail("worker exited ("+std::to_string(exit_status)+")");
        return;
    }

    engine_pending_=std::min(.1,engine_pending_+seconds);
    if (engine_request_time_) {
        char buffer[128];
        auto* output=SDL_GetProcessOutput(engine_process_.get());
        if (!output) { fail("worker has no response pipe"); return; }
        const auto received=SDL_ReadIO(output,buffer,sizeof(buffer));
        if (!received) {
            const auto io=SDL_GetIOStatus(output);
            if (io==SDL_IO_STATUS_EOF || io==SDL_IO_STATUS_ERROR) {
                fail("worker closed its response pipe");
                return;
            }
        }
        engine_response_.append(buffer,received);
        if (engine_response_.size()>sizeof(buffer)) { fail("worker sent an oversized response"); return; }
        if (!engine_response_.ends_with('\n')) {
            // The first valid frame acknowledges the packaged Engine Sim's cold library and model load.
            constexpr Uint64 startup_ms=20000, reply_ms=5000;
            if (SDL_GetTicks()-engine_request_time_>(engine_ready_?reply_ms:startup_ms))
                fail(engine_ready_?"worker stopped responding":"worker did not become ready during startup");
            return;
        }
        std::istringstream reply(engine_response_);
        double rpm{}, angle{};
        int running{};
        std::string trailing;
        if (!(reply>>rpm>>angle>>running) || !std::isfinite(rpm) || rpm<0. || !std::isfinite(angle) ||
            (running!=0 && running!=1) || (reply>>trailing)) { fail("worker sent an invalid response"); return; }
        engine_ready_=true;
        state_["gen_rpm"]=rpm;
        state_["engine_running"]=running;
        crank_angle_=angle;
        engine_response_.clear();
        engine_request_time_=0;
    }
    if (engine_pending_<.04 || (!start && read("gen_rpm")==0.)) return;
    const auto request=std::to_string(engine_pending_)+" "+(start?"1 ":"0 ")+
                       std::to_string(read("gen_shaft_nm"))+"\n";
    auto* input=SDL_GetProcessInput(engine_process_.get());
    if (!input || SDL_WriteIO(input,request.data(),request.size())!=request.size()) {
        fail("worker rejected a shaft command");
        return;
    }
    engine_pending_=0.;
    engine_request_time_=SDL_GetTicks();
}

const HousePower::Control* HousePower::aimed(const Position& eye,const Position& direction) const {
    if (!ready()) return nullptr;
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
    for (const auto& rack:racks_)
        if (const auto item=std::ranges::find(rack.outlets,owner,&Rack::Outlet::owner); item!=rack.outlets.end())
            return item->volts;
    return {};
}

std::string_view HousePower::rack_room(std::string_view owner) const {
    for (const auto& rack:racks_)
        if (std::ranges::find(rack.outlets,owner,&Rack::Outlet::owner)!=rack.outlets.end()) {
            const auto branch=std::ranges::find(branches_,rack.branch,&Breaker::id);
            return branch==branches_.end()?std::string_view{}:std::string_view(branch->room);
        }
    return {};
}

void HousePower::sample_rack_connections(const std::function<bool(std::string_view)>& connected) {
    for (auto& rack:racks_) for (auto& outlet:rack.outlets)
        outlet.connected=connected(outlet.owner);
}

std::vector<HousePower::Breaker*> HousePower::breakers(std::string_view panel) {
    std::vector<Breaker*> result;
    for (auto& branch:branches_) if (branch.panel==panel || panel=="branch-transfer") result.push_back(&branch);
    return result;
}

void HousePower::apply() { step(0.); save(); }

void HousePower::set_sunlight_fraction(double fraction) {
    if (ready()) state_["pv_available_a"]=authored_pv_amps_*std::clamp(fraction,0.,1.);
}

void HousePower::switch_branch(Breaker& branch) {
    if (branch.tripped) { branch.tripped=false; branch.closed=true; }
    else branch.closed=!branch.closed;
    apply();
}

bool HousePower::backed(std::string_view id) const {
    const auto found=std::ranges::find(branches_,id,&Breaker::id);
    return found!=branches_.end() && found->backed;
}

void HousePower::select_supply(Breaker& branch,bool backed) {
    if (!panels_.contains("branch-transfer") || branch.backed==backed) return;
    const bool was_closed=branch.closed;
    branch.closed=false;
    step(0.);
    branch.backed=backed;
    branch.closed=was_closed;
    apply();
}

void HousePower::switch_panel(std::string_view id) {
    auto& panel=panels_.at(std::string(id));
    if (panel.tripped) { panel.tripped=false; panel.closed=true; }
    else panel.closed=!panel.closed;
    apply();
}

void HousePower::swap_card(Breaker& branch) {
    if (branch.card.empty()) return;
    branch.card_installed=!branch.card_installed;
    apply();
}

void HousePower::adjust_card(Breaker& branch,double delta) {
    if (!branch.card_installed) return;
    branch.card_w=std::clamp(branch.card_w+delta,0.,240.*branch.rating);
    apply();
}

void HousePower::switch_utility() { utility_closed_=!utility_closed_; apply(); }
void HousePower::cycle_generator() { state_["gen_mode"]=std::fmod(read("gen_mode")+1.,3.); apply(); }

double HousePower::light_level(std::string_view scope) const {
    const auto route=light_branches_.find(scope);
    if (route==light_branches_.end() || !ready()) return 1.;
    const auto branch=std::find_if(branches_.begin(),branches_.end(),[&](const auto& row){return row.id==route->second;});
    return branch==branches_.end()?1.:std::clamp(branch->volts/120.,0.,1.);
}

double HousePower::volts_in(std::string_view room) const {
    const auto branch=std::find_if(branches_.begin(),branches_.end(),[&](const auto& row){return row.room==room;});
    return branch==branches_.end()||!ready()?120.:branch->volts;
}

bool HousePower::supplies(std::string_view room) const { return volts_in(room)>=96.; }

double HousePower::volts_at(std::string_view id) const {
    const auto branch=std::find_if(branches_.begin(),branches_.end(),[&](const auto& row){return row.id==id;});
    return branch==branches_.end()||!ready()?120.:branch->volts;
}

HousePower::Transformer* HousePower::transformer(std::string_view id) {
    const auto found=std::find_if(transformers_.begin(),transformers_.end(),[&](const auto& unit){return unit.id==id;});
    return found==transformers_.end()?nullptr:&*found;
}

const HousePower::Transformer* HousePower::transformer_for(std::string_view room) const {
    const auto found=std::find_if(transformers_.begin(),transformers_.end(),[&](const auto& unit){return unit.room==room;});
    return found==transformers_.end()?nullptr:&*found;
}

void HousePower::sample_transformer(std::string_view room,double work_fraction,double field_bytes) {
    for (auto& unit:transformers_) if (unit.room==room) {
        unit.work_fraction=std::clamp(work_fraction,0.,1.);
        unit.field_bytes=field_bytes;
    }
}

void HousePower::transformer_card(Transformer& unit) { unit.card_installed=!unit.card_installed; apply(); }
void HousePower::transformer_timing(Transformer& unit) {
    unit.timing=!unit.timing;
    if (!unit.timing) unit.work_fraction=0.;
    apply();
}

void HousePower::save() const {
    if (save_path_.empty()) return;
    auto temporary=save_path_;
    temporary += ".tmp";
    std::ofstream out(temporary);
    out << "house-power-v1\n" << std::setprecision(17)
        << "service " << utility_closed_ << ' ' << read("gen_mode") << ' ' << read("utility_kwh") << ' ' << read("battery_soc") << '\n';
    for (const auto& [id,panel]:panels_) out << "panel " << id << ' ' << panel.closed << ' ' << panel.tripped << '\n';
    for (const auto& row:branches_) out << "branch " << row.id << ' ' << row.closed << ' ' << row.tripped
        << ' ' << row.card_installed << ' ' << row.card_w << ' ' << row.backed << '\n';
    for (const auto& unit:transformers_) out << "transformer " << unit.id << ' ' << unit.card_installed << ' ' << unit.timing << '\n';
    out.close();
    if (!out) return;
    std::error_code ignored;
    std::filesystem::rename(temporary,save_path_,ignored);
}

void HousePower::restore() {
    std::ifstream in(save_path_);
    std::string line;
    if (!std::getline(in,line) || line!="house-power-v1") return;
    while (std::getline(in,line)) {
        std::istringstream row(line);
        std::string type,id;
        row >> type;
        if (type=="service") {
            bool utility{};
            double mode{},kwh{},soc{};
            if (row >> utility >> mode >> kwh >> soc && mode>=0 && mode<=2 && std::floor(mode)==mode &&
                std::isfinite(kwh) && kwh>=0. && soc>=0. && soc<=1.) {
                utility_closed_=utility;
                state_["gen_mode"]=mode;
                state_["utility_kwh"]=kwh;
                state_["battery_soc"]=soc;
                state_["bank_ocv"]=41.6+12.8*soc;
            }
        } else if (type=="panel") {
            bool closed{},tripped{};
            if (row >> id >> closed >> tripped; row && panels_.contains(id)) {
                panels_.at(id).closed=closed; panels_.at(id).tripped=tripped;
            }
        } else if (type=="transformer") {
            bool card{},timing{};
            if (row >> id >> card >> timing) if (auto* unit=transformer(id)) {
                unit->card_installed=card;
                unit->timing=timing;
            }
        } else if (type=="branch") {
            bool closed{},tripped{},card{};
            double demand{};
            if (!(row >> id >> closed >> tripped >> card >> demand)) continue;
            const auto branch=std::find_if(branches_.begin(),branches_.end(),[&](const auto& b){return b.id==id;});
            if (branch==branches_.end() || !std::isfinite(demand)) continue;
            bool backed{};
            if (row >> backed) branch->backed=backed;
            branch->closed=closed;
            branch->tripped=tripped;
            branch->card_installed=card && !branch->card.empty();
            branch->card_w=std::clamp(demand,0.,240.*branch->rating);
        }
    }
}
}
