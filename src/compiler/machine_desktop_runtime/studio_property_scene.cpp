#include "studio_property_scene.h"
#include "studio_map_machine.h"
#include "studio_view_rack.h"
#include "studio_blueprint_machine.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <numbers>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace studio {
Vec operator+(const Vec& a, const Vec& b) { return {a[0]+b[0], a[1]+b[1], a[2]+b[2]}; }
Vec operator-(const Vec& a, const Vec& b) { return {a[0]-b[0], a[1]-b[1], a[2]-b[2]}; }
Vec operator*(const Vec& v, double k) { return {v[0]*k, v[1]*k, v[2]*k}; }
double dot(const Vec& a, const Vec& b) { return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]; }
Vec cross(const Vec& a, const Vec& b) {
    return {a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]};
}
Vec unit(const Vec& v) { return v * (1 / std::sqrt(dot(v, v))); }
Vec direction(const Mat& matrix, const Vec& v) {
    Vec result{};
    for (int i = 0; i < 3; ++i) result[i] = matrix[i]*v[0] + matrix[4+i]*v[1] + matrix[8+i]*v[2];
    return result;
}
Vec point(const Mat& matrix, const Vec& v) {
    return direction(matrix, v) + Vec{matrix[12], matrix[13], matrix[14]};
}
Mat multiply(const Mat& a, const Mat& b) {
    Mat product{};
    for (int c = 0; c < 4; ++c)
        for (int r = 0; r < 4; ++r)
            for (int i = 0; i < 4; ++i) product[4*c+r] += a[4*i+r]*b[4*c+i];
    return product;
}

static std::istream& operator>>(std::istream& in, Vec& v) { return in >> v[0] >> v[1] >> v[2]; }
static std::istream& operator>>(std::istream& in, Point2& v) { return in >> v[0] >> v[1]; }

Mat rigid(const Vec& axis, double radians, const Vec& from, const Vec& to) {
    const auto [x, y, z] = axis;
    const float c = float(std::cos(radians)), s = float(std::sin(radians)), k = 1-c;
    Mat matrix{float(c+x*x*k), float(y*x*k+z*s), float(z*x*k-y*s), 0,
               float(x*y*k-z*s), float(c+y*y*k), float(z*y*k+x*s), 0,
               float(x*z*k+y*s), float(y*z*k-x*s), float(c+z*z*k), 0, 0, 0, 0, 1};
    const Vec translation = to - direction(matrix, from);
    for (int i = 0; i < 3; ++i) matrix[12+i] = float(translation[i]);
    return matrix;
}

bool Support::contains(double x, double z) const {
    const Vec offset{x-origin[0], 0, z-origin[2]};
    for (const Vec& axis : {u, v}) {
        const double t = dot(offset, axis) / dot(axis, axis);
        if (!(t >= -1e-6 && t <= 1+1e-6)) return false;
    }
    return true;
}

void Collider::update(const Mat& matrix) {
    const Vec moved = point(matrix, center);
    Vec extent{};
    for (int j = 0; j < 3; ++j) {
        const Vec axis = direction(matrix, axes[j]);
        for (int i = 0; i < 3; ++i) extent[i] += std::abs(axis[i]) * radius[j];
    }
    minimum = moved - extent;
    maximum = moved + extent;
}

void Door::update(double dt, std::vector<Mat>& poses) {
    const double limit = dt * (track.empty() ? 118 : .52);
    value += std::clamp(target-value, -limit, limit);
    if (track.empty()) {
        poses[pose] = rigid(axis, (value-initial)*std::numbers::pi/180, hinge, hinge);
        return;
    }
    const auto frame = [&](double phase, int k) {
        const double sample = phase * (track.size()-1);
        const auto i = std::size_t(sample), next = std::min(i+1, track.size()-1);
        const auto interpolate = [&](int hinge_index) {
            const auto& a = track[i][hinge_index];
            const auto& b = track[next][hinge_index];
            return Point2{std::lerp(a[0], b[0], sample-i), std::lerp(a[1], b[1], sample-i)};
        };
        const auto a = interpolate(k), b = interpolate(k+1);
        return std::pair{Vec{(a[0]+b[0])/2, (a[1]+b[1])/2, 0}, std::atan2(b[1]-a[1], b[0]-a[0])};
    };
    for (int k = 0; k < panels; ++k) {
        const auto [origin, original] = frame(initial, k);
        const auto [moved, angle] = frame(value, k);
        poses[pose+k] = rigid({0, 0, 1}, angle-original, origin, moved);
    }
}

int Curtain::sample() const { return static_cast<int>(std::round(frame)); }

void Curtain::set_level(double value) {
    level = std::clamp(value,0.,1.);
    int nearest = 0;
    for (int i = 1; i < static_cast<int>(amounts.size()); ++i)
        if (std::abs(amounts[i]-level) < std::abs(amounts[nearest]-level)) nearest = i;
    dial_frame = nearest;
    target_open = level >= .5;
}

void Curtain::step(double dt) {
    if (dial_frame) {
        // A dial moves along the opening half only; fold a closing frame back onto it.
        if (frame > open_frame) frame = close_frame-frame;
        frame += std::clamp(*dial_frame-frame,-fps*dt,fps*dt);
        return;
    }
    if (target_open && frame == close_frame) frame = 0.;
    const auto target = target_open ? open_frame : frame < open_frame ? 0 : close_frame;
    frame += std::clamp(target-frame,-fps*dt,fps*dt);
}

static void collision_record(WalkWorld& state, const std::string& key, std::istream& row) {
    if (key == "surface") {
        Support surface{};
        row >> surface.origin >> surface.u >> surface.v;
        if (row && row.rdbuf()->in_avail() && row >> std::ws && !row.eof()) row >> surface.pose;
        surface.u = surface.u - surface.origin;
        surface.v = surface.v - surface.origin;
        if (row) state.surfaces.push_back(surface);
    } else if (key == "box") {
        Collider box{};
        row >> box.pose >> box.surface >> box.center >> box.radius;
        for (auto& axis : box.axes) row >> axis;
        if (row && row.rdbuf()->in_avail() && row >> std::ws && !row.eof())
            row >> box.radius_scale >> box.walk_support;
        if (row) {
            box.update(identity);
            state.colliders.push_back(box);
        }
    } else throw std::runtime_error("Unexpected Blueprint collision geometry record");
}

static Vec safe_spawn(const WalkWorld& world, const Vec& eye, double authored_eye) {
    const auto& direction = world.start_direction;
    const Vec setback = eye - Vec{direction[0], 0, direction[2]}*.34;
    const auto supported = std::any_of(world.surfaces.begin(), world.surfaces.end(), [&](const Support& surface) {
        return std::abs(surface.origin[1]-(setback[1]-authored_eye)) < .046 &&
               surface.contains(setback[0], setback[2]);
    });
    return supported ? setback : eye;
}

Scene::Scene(const std::filesystem::path& path, bool safety_mode,
             const std::function<void(MapMachine&)>& configure, bool standalone_still)
    : folder(std::filesystem::absolute(path).parent_path()), safety(safety_mode) {
    auto& state = *local_walk;
    std::ifstream file(path);
    std::string line, dll, entry;
    if (!std::getline(file, line) || line != "nodus.machine-studio-property.v1")
        throw std::runtime_error("Invalid SDL Studio property file");
    Vec eye{}, target{};
    double authored_eye{};
    int track_rows = 0;
    std::vector<Light> lamps;
    while (std::getline(file, line)) {
        std::istringstream row(line);
        std::string key, name;
        if (!(row >> key)) continue;
        bool handled=true;
        if (key.starts_with("map_")) {
            if (safety) continue;
            if (standalone_still && (key.starts_with("map_programmer") || key.starts_with("map_printer_wifi") || key == "map_panel_order" ||
                                     key.starts_with("map_sheet_") || key.starts_with("map_tone"))) continue;
            if (key == "map_machine" && !map_machine) map_machine = std::make_unique<MapMachine>();
            if (!map_machine) throw std::runtime_error("Map data was supplied without a placed machine");
            map_machine->record(key, row);
        } else if (key.starts_with("house_power_")) house_power.record(key,row);
        else if (key=="generator_engine") {
            auto& engine=generator_pose.emplace();
            std::string identity;
            row >> engine.pose >> engine.origin >> engine.axis >> std::quoted(identity);
            if (!row || engine.pose<=0 || identity.empty() || std::abs(dot(engine.axis,engine.axis)-1.)>.001)
                throw std::runtime_error("Invalid installed Engine Sim generator");
            house_power.install_generator(std::move(identity));
        }
        else if (key=="generator_engine_bake") continue;
        else if (key=="garden_soil") {
            row >> std::quoted(garden_shovel) >> garden_capacity >> garden_soil;
            if (!row || garden_shovel.empty() || !(garden_soil>=0. && garden_soil<=garden_capacity))
                throw std::runtime_error("Invalid wheelbarrow soil supply");
        } else if (key=="irrigation_controls") {
            auto& water=irrigation.emplace();
            std::size_t soil_slots{};
            for (auto& position:irrigation_controls) row >> position;
            row >> water.regulated >> water.minimum >> water.rating >> water.coefficient >> soil_slots;
            if (!row || !(water.regulated>=water.minimum && water.minimum>0. &&
                          water.rating>0. && water.coefficient>0.) || soil_slots>64)
                throw std::runtime_error("Invalid irrigation meter ratings");
            water.soil_cards.resize(soil_slots);
        } else if (key=="irrigation_soil_board") {
            auto& cards=irrigation.value().soil_cards;
            std::size_t slot{};
            std::string board;
            if (!(row >> slot >> std::quoted(board)) || slot>=cards.size() || board.empty() ||
                !cards[slot].board.empty() || std::ranges::find(cards,board,&Irrigation::SoilCard::board)!=cards.end())
                throw std::runtime_error("Invalid wheelbarrow soil card socket");
            cards[slot].board=std::move(board);
        } else if (key=="irrigation_slot") {
            auto& slot=irrigation.value().slots.emplace_back();
            row >> slot.pose >> slot.region;
            if (!row || slot.pose<=0 || slot.region<0) throw std::runtime_error("Invalid sprinkler slot");
        } else if (key=="irrigation_region") {
            int number{};
            double nozzle{};
            row >> number >> nozzle;
            if (!row || number<=0 || !(nozzle>0.) ||
                !irrigation.value().regions.emplace(number,Irrigation::Region{nozzle}).second)
                throw std::runtime_error("Invalid sprinkler region");
        } else if (key=="irrigation_profile") {
            std::string name;
            Irrigation::Profile profile;
            row >> std::quoted(name) >> profile.capacity >> profile.infiltration >> profile.drain;
            if (!row || name.empty() || !(profile.capacity>0. && profile.infiltration>=0. && profile.drain>=0.) ||
                !irrigation.value().profiles.emplace(name,profile).second)
                throw std::runtime_error("Invalid soil profile");
        } else if (key=="garden_block") {
            auto& block=garden_blocks.emplace_back();
            row >> std::quoted(block.identity) >> block.pose >> block.base >> block.left >> block.right >> block.back >> block.front;
            if (row && row.rdbuf()->in_avail() && row >> std::ws && !row.eof()) row >> block.zone;
            if (!row || block.identity.empty() || !(block.left<block.right && block.back<block.front))
                throw std::runtime_error("Invalid garden block");
        } else if (key=="garden_flux") {
            row >> std::quoted(erosion_library) >> std::quoted(erosion_entry);
            for (auto& input:erosion_inputs) row >> input;
            auto ordered=erosion_inputs;
            std::ranges::sort(ordered);
            if (!row || ordered!=std::array<std::size_t,3>{0,1,2} ||
                std::filesystem::path(erosion_library).filename()!=erosion_library)
                throw std::runtime_error("Invalid yard erosion kernel ABI");
        } else if (key=="garden_erosion_edge") {
            auto& edge=erosion_edges.emplace_back();
            row >> edge.a >> edge.b >> edge.spacing >> edge.area;
            if (!row || edge.a==edge.b || edge.a>=garden_blocks.size() || edge.b>=garden_blocks.size() ||
                garden_blocks[edge.a].zone!=garden_blocks[edge.b].zone || !(edge.spacing>0. && edge.area>0.))
                throw std::runtime_error("Invalid garden erosion neighbors");
        } else if (key=="game_io") {
            auto& device=game_io.emplace();
            row >> device.position;
            for (auto& pose:device.cards) row >> pose;
            if (!row) throw std::runtime_error("Invalid game I/O rack");
        } else if (key=="game_receiver" && game_io) {
            std::string actor;
            GameIo::Receiver receiver;
            if (!(row>>std::quoted(actor)>>receiver.pose>>receiver.at) ||
                (actor!="resident" && actor!="player") || receiver.pose<=0)
                throw std::runtime_error("Invalid Game I/O receiver");
            auto& slot=game_io->receivers[actor=="resident"?0:1];
            if (slot.pose) throw std::runtime_error("Duplicate Game I/O receiver");
            slot=receiver;
        } else if (key=="roof_weather") {
            auto& weather=roof_weather.emplace();
            row >> weather.bottom >> weather.top >> weather.ground_eye >> weather.roof_eye;
            for (auto& board:weather.boards) row >> std::quoted(board);
            if (!row || !(weather.ground_eye[1]<weather.roof_eye[1]) ||
                std::ranges::any_of(weather.boards,[](const auto& board) { return board.empty(); }))
                throw std::runtime_error("Invalid roof weather station");
        } else if (key=="pond_service") {
            auto& feature=pond.emplace();
            row >> feature.water_pose >> feature.jet_pose >> feature.jet_origin >> feature.length
                >> feature.initial >> feature.capacity >> feature.area >> feature.angle >> feature.shutoff >> feature.program;
            if (!row || !(feature.initial>=0. && feature.initial<=feature.capacity &&
                         feature.length>0. && feature.area>0. && feature.angle>0.))
                throw std::runtime_error("Invalid plumbed pond");
        } else if (key=="pond_clock_input" && pond) {
            if (!(row >> pond->clock_contact.emplace())) throw std::runtime_error("Invalid pond clock input");
        } else if (key=="pond_float" && pond) {
            row >> pond->float_pose >> pond->fill_low >> pond->fill_high >> pond->fill_length;
            if (!row || pond->float_pose<=0 || !(pond->fill_length>0. && pond->fill_low>=0. &&
                pond->fill_low<pond->fill_high && pond->fill_high<=pond->capacity))
                throw std::runtime_error("Invalid pond float switch");
        } else if (key=="pond_kernel" && pond) {
            std::size_t stage{};
            if (!(row>>stage) || stage>=pond->kernels.size()) throw std::runtime_error("Invalid pond stage");
            auto& kernel=pond->kernels[stage];
            row >> std::quoted(kernel.library) >> std::quoted(kernel.entry) >> std::quoted(kernel.board);
            const auto columns=std::min(std::size_t(4),stage+2);
            for (std::size_t i=0;i<columns;++i) {
                row >> kernel.inputs[i];
                if (!row || kernel.inputs[i]<0 || std::size_t(kernel.inputs[i])>=columns)
                    throw std::runtime_error("Invalid pond kernel columns");
            }
        } else if (key=="pond_terrain") {
            auto& terrain=pond_terrain.emplace();
            auto& geometry=terrain.geometry;
            row >> geometry.site >> terrain.floor_pose >> geometry.origin;
            for (auto& dimension:geometry.dimensions) row >> dimension;
            row >> geometry.spacing >> terrain.center >> terrain.intake_radius >> terrain.porosity
                >> terrain.spill_steps >> terrain.strength;
            if (!row || !geometry.site || terrain.floor_pose<=0 || !(geometry.spacing>=.1 && geometry.spacing<=2.) ||
                !std::ranges::all_of(geometry.dimensions,[](auto n) { return n>0 && n<=TerrainGeometry::max_cells; }) ||
                geometry.cells()>TerrainGeometry::max_cells || !(terrain.intake_radius>0.) ||
                !(terrain.porosity>0. && terrain.porosity<1.) || terrain.spill_steps<1 ||
                std::size_t(terrain.spill_steps)>TerrainGeometry::max_cells || !(terrain.strength>0.))
                throw std::runtime_error("Invalid pond terrain region");
        } else if (key=="tunnel_lumber" && pond_terrain) {
            auto& f=pond_terrain->shores.emplace_back();
            if (!(row>>f.item>>f.poses[0]>>f.poses[1]>>f.poses[2]) || f.item>=inventory_parts.size() ||
                inventory_parts[f.item].construction_material!="raw-pine" || inventory_parts[f.item].construction_quantity!=3)
                throw std::runtime_error("Invalid tunnel lumber");
        } else if (key=="grade_slab" && pond_terrain) {
            auto& slab=pond_terrain->slabs.emplace_back();
            if (!(row>>slab.pose>>slab.grass>>slab.center>>slab.half) || slab.pose<1)
                throw std::runtime_error("Invalid grade surface");
        } else if (key=="grade_piece" && pond_terrain) {
            auto& piece=pond_terrain->pieces.emplace_back();
            if (!(row>>piece[0]>>piece[1]) || piece[0]<1 || piece[1]<1)
                throw std::runtime_error("Invalid grade poses");
        } else if (key=="pond_quadrant" && pond_terrain) {
            auto& q=pond_terrain->quadrants.emplace_back();
            const auto& dims=pond_terrain->geometry.dimensions;
            if (!(row>>q.key>>q.x>>q.z>>q.size) || !q.size || q.size>dims[0] || q.size>dims[2] ||
                q.x>dims[0]-q.size || q.z>dims[2]-q.size) throw std::runtime_error("Bad terrain quadrant");
        } else if (key=="desk_planner" && pond_terrain) {
            if (!(row>>std::quoted(planner_board)>>planner_key)) throw std::runtime_error("Invalid planning card");
        } else if (key=="desk_room" && !planner_board.empty()) {
            auto& plan=proposals.emplace_back();
            if (!(row>>plan.key>>std::quoted(plan.label)>>plan.colour>>plan.low>>plan.high))
                throw std::runtime_error("Invalid planned room");
        } else if (key=="desk_projection" && !proposals.empty()) {
            auto& piece=proposals.back().pieces.emplace_back();
            if (!(row>>piece.kind>>piece.center>>piece.half)) throw std::runtime_error("Invalid room projection");
        } else if (key=="desk_job" && !proposals.empty()) {
            auto& job=proposals.back().jobs.emplace_back();
            if (!(row>>std::quoted(job.label)>>std::quoted(job.material)>>job.quantity) || job.quantity<1)
                throw std::runtime_error("Invalid room work order");
        } else if (key=="pond_terrain_cell" && pond_terrain) {
            auto& cell=pond_terrain->cells.emplace_back();
            if (!(row>>cell.soil_pose>>cell.water_pose) || cell.soil_pose<=0 || cell.water_pose<=0)
                throw std::runtime_error("Invalid pond terrain cell");
        } else if (key=="pond_spill_control" && pond_terrain) {
            if (!(row>>pond_terrain->spill_control.emplace())) throw std::runtime_error("Invalid pond spill selector");
        } else if ((key=="pond_timing" || key=="pond_timing_control") && pond_terrain) {
            std::string kind;
            if (!(row>>kind) || (kind!="water" && kind!="soil")) throw std::runtime_error("Invalid pond clock role");
            const auto index=std::size_t(kind=="soil");
            if (key=="pond_timing_control") {
                if (!(row>>pond_terrain->timing_controls[index].emplace())) throw std::runtime_error("Invalid terrain DT selector");
            } else {
                auto& clock=pond_terrain->clocks[index];
                if (!(row>>clock.interval>>clock.step) || !(clock.interval>=.125 && clock.interval<=10.) ||
                    !(clock.step>=0. && clock.step<=.5)) throw std::runtime_error("Invalid terrain DT policy");
            }
        } else if (key=="pond_aquarium" && pond_terrain) {
            auto& aquarium=pond_terrain->aquarium.emplace();
            row>>aquarium.installed>>aquarium.allowable;
            for (auto& box:aquarium.clearance) row>>box[0]>>box[1];
            row>>aquarium.anchor>>aquarium.approach>>aquarium.hatch_pose;
            if (!row || !(aquarium.allowable>0.) || (aquarium.installed && aquarium.hatch_pose<=0))
                throw std::runtime_error("Invalid aquarium placement envelope");
        } else if (key=="aquarium_stack" && pond_terrain && pond_terrain->aquarium) {
            auto& a=*pond_terrain->aquarium;
            auto& stack=a.stack.emplace();
            row>>stack.radius>>stack.height>>stack.tank>>stack.depth>>stack.collar>>stack.piston
               >>stack.stroke>>stack.aperture>>stack.seal>>stack.grate;
            for (auto& pose:stack.poses) row>>pose;
            row>>stack.controls[0]>>stack.controls[1];
            if (!row || !(stack.tank>stack.radius && stack.radius>stack.aperture && stack.aperture>0. &&
                stack.piston>0. && stack.piston<stack.tank && stack.stroke>0. && stack.depth>stack.stroke &&
                stack.height>0. && stack.collar>0. && stack.seal>=0. && stack.seal<=1. &&
                stack.grate>0. && stack.grate<=1.) ||
                (a.installed && std::ranges::any_of(stack.poses,[](int pose){return pose<=0;})))
                throw std::runtime_error("Invalid aquarium stack");
            stack.tank_l=stack.capacity()-1000.*stack.area()*.55;
        } else if (key=="pond_terrain_law" && pond_terrain) {
            std::string kind;
            if (!(row>>kind) || (kind!="balance" && kind!="collapse" && kind!="port"))
                throw std::runtime_error("Invalid pond terrain law");
            auto& law=pond_terrain->laws[kind=="port"?2:kind=="collapse"];
            row >> std::quoted(law.library) >> std::quoted(law.entry);
            law.inputs.resize(kind=="port"?8:kind=="collapse"?9:7);
            law.outputs.resize(kind=="port"?2:kind=="collapse"?3:4);
            for (auto* pins:{&law.inputs,&law.outputs}) {
                for (auto& pin:*pins)
                    if (!(row>>pin) || pin>=pins->size()) throw std::runtime_error("Invalid pond terrain law pin");
            }
        } else if (key=="pond_structure_cards") {
            for (auto& board:pond_structure_cards)
                if (!(row>>std::quoted(board)) || board.empty()) throw std::runtime_error("Invalid Blueprint structural card");
        } else if (key=="excavation_site") {
            auto& site=excavations.emplace_back();
            row >> std::quoted(site.wall) >> site.layers >> site.packing >> site.cavity >> site.grade;
            if (!row || site.wall.empty() || site.layers<2 || site.layers>12 || site.packing<0. ||
                site.packing>=1. || site.cavity<0. || !std::isfinite(site.grade))
                throw std::runtime_error("Invalid excavation site");
        } else if (key=="excavation_cell" && !excavations.empty()) {
            auto& cell=excavations.back().cells.emplace_back();
            row >> cell.pose >> cell.center >> cell.size;
            if (!row || cell.pose<=0 || std::ranges::any_of(cell.size,[](double s) { return !(s>0.); }))
                throw std::runtime_error("Invalid underground soil cell");
        } else if (key=="excavation_spoil" && !excavations.empty()) {
            auto& tile=excavations.back().spoil.emplace_back();
            row >> tile.pose >> tile.x >> tile.z >> tile.width >> tile.depth >> tile.weight;
            if (!row || tile.pose<=0 || !(tile.width>0. && tile.depth>0. && tile.weight>0.))
                throw std::runtime_error("Invalid excavation spoil bank");
        } else if (key=="wall_press_worker") {
            for (auto& argument:wall_press.command) row >> std::quoted(argument);
            row >> wall_press.grade;
            if (!row) throw std::runtime_error("Invalid wall press worker");
        } else if (key=="wall_press_target") {
            auto& wall=wall_press.targets.emplace_back();
            row >> std::quoted(wall.key) >> std::quoted(wall.label) >> wall.axis >> wall.plane >> wall.low >> wall.high;
            if (!row || (wall.axis!=0 && wall.axis!=2)) throw std::runtime_error("Invalid movable wall");
            if (row >> std::ws && !row.eof()) row >> wall.sign;
            if (row >> std::ws && !row.eof()) row >> wall.forward >> wall.inward;
            if (!row.eof() && row >> std::ws && !row.eof()) row >> wall.has_opening;
        } else if (key=="wall_press_soil") {
            auto& wall=wall_press.targets.back();
            row >> wall.speed >> wall.soil_start >> wall.cavity >> wall.saved_heave >> wall.area;
            for (auto& coordinate:wall.lawn) row >> coordinate;
            if (!row) throw std::runtime_error("Invalid wall press soil data");
        } else if (key=="wall_press_member") {
            auto& member=wall_press.targets.back().members.emplace_back();
            row >> member.pose >> member.mode >> member.anchor;
            if (!row || member.pose<=0 || member.mode<0 || member.mode>2)
                throw std::runtime_error("Invalid movable wall mesh");
        } else if (key=="wall_press_tile") {
            row >> wall_press.tiles.emplace_back();
            if (!row) throw std::runtime_error("Invalid wall press terrain tile");
        } else if (key=="engine_shop_output" || key=="engine_shop_recipe") {
            auto& recipe=shop_recipes.emplace_back();
            row >> recipe.pose;
            if (key=="engine_shop_recipe") row >> std::quoted(recipe.engine) >> std::quoted(recipe.label);
            else {
                recipe.engine="genset-420cc-ohv-single";
                recipe.label="420 cc OHV generator engine";
            }
            row >> std::quoted(recipe.output);
            if (!row || recipe.pose<=0 || recipe.engine.empty() || recipe.label.empty() || recipe.output.empty())
                throw std::runtime_error("Invalid engine shop recipe");
        } else if (key=="engine_shop_station" || key=="engine_shop_selector" || key=="engine_shop_work") {
            const auto parts=[&](std::vector<std::string>& names) {
                std::size_t count{};
                row >> count;
                if (!row || count>16) throw std::runtime_error("Invalid engine shop station parts");
                names.resize(count);
                for (auto& name:names) row >> std::quoted(name);
            };
            std::string engine;
            if (key=="engine_shop_work") {
                if (engine_shop.empty() || engine_shop.back().selector || !(row>>std::quoted(engine)) || engine.empty())
                    throw std::runtime_error("Invalid engine shop work order");
            } else {
                auto& station=engine_shop.emplace_back();
                row >> std::quoted(station.label) >> station.position >> station.normal >> station.half;
                if (!row || station.label.empty()) throw std::runtime_error("Invalid engine shop station");
                if (key=="engine_shop_selector") {
                    station.selector=true;
                    continue;
                }
            }
            ShopWork work;
            parts(work.requires_parts);
            parts(work.produces);
            if (key=="engine_shop_station" && !work.produces.empty() && !shop_recipes.empty())
                engine=shop_recipes.front().engine;
            if (!row || (key=="engine_shop_work" && work.produces.empty()) ||
                (!engine.empty() && !engine_shop.back().work.emplace(engine,std::move(work)).second))
                throw std::runtime_error("Invalid engine shop station work");
        }
        else if (key == "physics") row >> std::quoted(dll) >> std::quoted(entry);
        else if (key == "input") {
            double value{};
            row >> name >> value;
            state.physics_in.emplace(name, state.inputs.size());
            state.inputs.push_back(value);
        } else if (key == "output") {
            row >> name;
            state.physics_out.emplace(name, state.outputs.size());
            state.outputs.push_back(0);
        } else if (key == "surface" || key == "box") {
            collision_record(state, key, row);
        } else if (key == "door") {
            Door door{};
            row >> std::quoted(door.name) >> door.threshold >> door.width >> door.initial >> door.open >> door.locked;
            door.target = door.value = door.initial;
            state.doors.push_back(door);
        } else if (key == "vane_pose") {
            row >> state.vane_pose >> state.vane_pivot >> state.vane_built_heading;
            if (!row || state.vane_pose<=0) throw std::runtime_error("Invalid weather vane pose");
            state.vane_heading=state.vane_built_heading;
        } else if (key == "hinge" && !state.doors.empty()) {
            auto& door = state.doors.back();
            row >> door.pose >> door.axis >> door.hinge;
        } else if (key == "cabinet_leaf" && !state.doors.empty()) {
            auto& door = state.doors.back();
            row >> door.right >> door.up >> door.normal >> door.cabinet_height;
            if (!row || door.cabinet_height <= 0.) throw std::runtime_error("Invalid cabinet door surface");
            row >> door.paper_service;
        } else if (key == "track" && !state.doors.empty()) {
            auto& door = state.doors.back();
            row >> door.pose >> door.panels >> track_rows;
            if (door.panels <= 0 || track_rows < 2) throw std::runtime_error("Invalid garage door track");
        } else if (key == "sample" && !state.doors.empty() && track_rows > 0) {
            auto& door = state.doors.back();
            auto& sample = door.track.emplace_back(door.panels+1);
            for (auto& hinge : sample) row >> hinge;
            --track_rows;
        } else if (key == "poses") {
            int count{};
            row >> count;
            if (count < 1) throw std::runtime_error("Missing Studio pose table");
            state.poses.resize(count, identity);
        } else if (key == "minimum") row >> state.minimum;
        else if (key == "maximum") row >> state.maximum;
        else if (key == "camera") row >> eye >> target >> fov >> authored_eye;
        else if (key == "revision" || key == "trigger") continue;
        else if (key == "resident") row >> avatar_pose;
        else if (key == "monitor_knob_pose") row >> monitor_knob_pose;
        else if (key == "light_panel_pose") {
            auto& control = light_panel_poses.emplace_back();
            row >> control.pose >> std::quoted(control.action) >> control.center >> control.normal;
        }
        else if (key == "tone_segment") {
            auto& glyph = tone_segments.emplace_back();
            row >> glyph.pose >> std::quoted(glyph.owner) >> glyph.slot >> glyph.segment;
            if (!row || (glyph.slot == -1 ? glyph.segment != 'k' :
                glyph.slot < 0 || glyph.slot >= 7 || glyph.segment < 'a' || glyph.segment > 'g'))
                throw std::runtime_error("Invalid tone-generator LCD segment");
        }
        else if (key == "rack_binder") {
            auto& binder = rack_binders.emplace_back();
            row >> std::quoted(binder.rack) >> binder.pose >> binder.center
                >> binder.right >> binder.up >> binder.normal >> binder.half;
            if (!row || binder.rack.empty() || binder.half[0] <= 0 || binder.half[1] <= 0)
                throw std::runtime_error("Invalid rack binder");
        }
        else if (key == "rack_manual_title") {
            if (rack_binders.empty() || !(row >> std::quoted(rack_binders.back().title)))
                throw std::runtime_error("Invalid rack manual title");
        }
        else if (key == "rack_front_image") {
            if (rack_binders.empty() || !(row >> std::quoted(rack_binders.back().front_image)))
                throw std::runtime_error("Rack face image has no manual");
        }
        else if (key == "rack_manual_machine") {
            if (rack_binders.empty()) throw std::runtime_error("Rack machine has no manual");
            auto& machine = rack_binders.back().machines.emplace_back();
            if (!(row >> std::quoted(machine.identity) >> std::quoted(machine.label)) || machine.identity.empty())
                throw std::runtime_error("Invalid rack manual machine");
        }
        else if (key == "inventory_part") {
            auto& part = inventory_parts.emplace_back();
            row >> std::quoted(part.identity) >> std::quoted(part.label) >> part.pose >> part.tool
                >> part.center >> part.normal >> part.radius;
            if (!row || part.identity.empty() || part.label.empty() || part.radius <= 0)
                throw std::runtime_error("Invalid inventory part");
            part.requires_tool = !part.tool;
            if (!row.eof()) row >> std::ws;
            if (!row.eof() && !(row >> part.requires_tool >> part.lead >> std::quoted(part.power_target)))
                throw std::runtime_error("Invalid inventory connection");
        }
        else if (key=="inventory_portable") {
            std::size_t item{};
            std::array<Vec,2> bounds;
            std::string tool;
            row >> item >> bounds[0] >> bounds[1] >> std::quoted(tool);
            if (!row || item>=inventory_parts.size()) throw std::runtime_error("Invalid portable inventory item");
            for (int axis=0;axis<3;++axis)
                if (!(bounds[1][axis]>bounds[0][axis])) throw std::runtime_error("Invalid portable object bounds");
            inventory_parts[item].portable_bounds=bounds;
            inventory_parts[item].interaction_tool=std::move(tool);
        }
        else if (key=="inventory_portable_wall") {
            std::size_t item{};
            Vec rear{};
            if (!(row>>item>>rear) || item>=inventory_parts.size() || !inventory_parts[item].portable_bounds ||
                !(std::abs(dot(rear,rear)-1.)<1e-5 && std::abs(rear[1])<.01))
                throw std::runtime_error("Invalid portable equipment wall bracket");
            inventory_parts[item].portable_wall=rear;
        }
        else handled=false;
        // Keep the manifest dispatch below MSVC's nested-block limit.
        if (handled) {
            if (!row) throw std::runtime_error("Incomplete SDL property record " + key);
            continue;
        }
        if (key=="inventory_open_schedule") {
            size_t index{};
            if (!(row>>index>>std::quoted(inventory_parts.at(index).open_schedule)))
                throw std::runtime_error("Invalid open machine schedule");
        } else if (key=="transfer_throw" && !placements.empty()) {
            if (!(row>>std::quoted(transfer_throws[placements.back().source])))
                throw std::runtime_error("Invalid transfer blade");
        } else if (key=="hal_indicator" && !placements.empty()) {
            auto& led=hal_indicators[placements.back().source];
            if (!(row>>std::quoted(led.key)>>led.slot) || led.slot<0)
                throw std::runtime_error("Invalid HAL indicator");
        } else if (key=="learning_control") {
            std::string action;
            Vec at;
            if (!(row>>std::quoted(action)>>at) || !learning_controls.emplace(action,at).second)
                throw std::runtime_error("Invalid learning control");
        }
        else if (key=="construction_fastener") {
            std::size_t item{};
            row >> item >> std::quoted(inventory_parts.at(item).fastener_json);
        }
        else if (key=="construction_tool") {
            std::size_t item{};
            row >> item >> std::quoted(inventory_parts.at(item).fastening_tool) >> inventory_parts.at(item).head_standout_mm;
        }
        else if (key=="construction_material") {
            std::size_t item{};
            std::string material;
            int quantity{};
            if (!(row>>item>>std::quoted(material)>>quantity) || item>=inventory_parts.size() ||
                material.empty() || quantity<=0)
                throw std::runtime_error("Invalid wall construction stock");
            inventory_parts[item].construction_material=std::move(material);
            inventory_parts[item].construction_quantity=quantity;
        }
        else if (key == "inventory_image") {
            std::size_t index{};
            std::string source;
            if (!(row >> index >> std::quoted(source)) || index >= inventory_parts.size())
                throw std::runtime_error("Invalid inventory image source");
            inventory_parts[index].image_mesh = folder / std::filesystem::u8path(source);
        }
        else if (key == "paper_output") {
            if (!(row >> std::quoted(paper_output))) throw std::runtime_error("Invalid office printer output");
        }
        else if (key == "paper_sheet") {
            auto& sheet = paper_sheets.emplace_back();
            std::string path;
            if (!(row >> std::quoted(sheet.label) >> std::quoted(path) >> sheet.construction))
                throw std::runtime_error("Invalid printed schematic");
            sheet.document = folder / std::filesystem::u8path(path);
        }
        else if (key == "paper_ghost_box") {
            if (paper_sheets.empty() || !paper_sheets.back().construction)
                throw std::runtime_error("Construction geometry needs a build sheet");
            auto& [center,half] = paper_sheets.back().boxes.emplace_back();
            if (!(row >> center >> half) || std::ranges::any_of(half,[](double value) { return !(value > 0.); }))
                throw std::runtime_error("Invalid build sheet part");
        }
        else if (key=="paper_material") {
            std::string material;
            int quantity{};
            if (paper_sheets.empty() || !paper_sheets.back().construction ||
                !(row>>std::quoted(material)>>quantity) || material.empty() || quantity<=0 ||
                !paper_sheets.back().materials.emplace(material,quantity).second)
                throw std::runtime_error("Invalid build sheet materials");
        }
        else if (key=="paper_tool") {
            if (paper_sheets.empty() || !paper_sheets.back().construction ||
                !(row>>std::quoted(paper_sheets.back().tool)) || paper_sheets.back().tool!="screwdriver")
                throw std::runtime_error("Invalid build sheet tool");
        }
        else if (key == "inventory_workbench") {
            Vec mount;
            if (!(row >> mount)) throw std::runtime_error("Invalid workbench mount");
            inventory_workbench = mount;
        }
        else if (key == "workbench_notebook") {
            Vec location;
            if (!(row >> location)) throw std::runtime_error("Invalid workbench notebook position");
            workbench_notebook = location;
        }
        else if (key == "fabricator_terminal") {
            auto& terminal = fabricator_terminal.emplace();
            if (!(row >> terminal[0] >> terminal[1])) throw std::runtime_error("Invalid Fabricator terminal placement");
        }
        else if (key == "printer_wifi_antenna") {
            if (!(row >> printer_antenna_pose >> printer_antenna_travel) || printer_antenna_pose < 1 || printer_antenna_travel <= 0.)
                throw std::runtime_error("Invalid bench printer antenna pose");
        }
        else if (key == "workbench_circuit") {
            auto& book = circuit_sketchbook.emplace();
            row >> book.location;
        }
        else if (key == "office_stock") {
            auto& stock = office_stock.emplace();
            row >> stock.mail >> stock.catalogue;
            if (!row || stock.mail >= inventory_parts.size() || !inventory_parts[stock.mail].output_bin)
                throw std::runtime_error("Invalid office mail tray");
        }
        else if (key == "timing_crystal") {
            auto& crystal=timing_crystals.emplace_back();
            if (!(row >> std::quoted(crystal.board) >> std::quoted(crystal.reference) >> std::quoted(crystal.frequency)))
                throw std::runtime_error("Invalid fitted timing crystal");
        }
        else if (key == "office_tower") {
            if (!(row >> office_tower.emplace())) throw std::runtime_error("Invalid office CPU tower placement");
        }
        else if (key == "weather_vane") {
            if (!(row >> weather_vane_face.emplace() >> vane[0] >> vane[1] >> vane[2]))
                throw std::runtime_error("Invalid weather vane");
        }
        else if (key == "energy_controller_face") {
            if (!(row >> energy_controller_face.emplace())) throw std::runtime_error("Invalid energy controller face");
        }
        else if (key == "office_bulletin") {
            if (!(row >> std::quoted(office_bulletin_env) >> office_bulletin.emplace()) || office_bulletin_env.empty())
                throw std::runtime_error("Invalid office bulletin board");
        }
        else if (key == "office_computer") {
            if (!office_stock || !(row >> office_stock->computer.emplace()))
                throw std::runtime_error("The office computer has no stock catalogue");
        }
        else if (key == "stock_entry") {
            if (!office_stock) throw std::runtime_error("The stock entry has no office catalogue");
            auto& entry = office_stock->entries.emplace_back();
            row >> entry.chassis >> std::quoted(entry.key) >> std::quoted(entry.description)
                >> std::quoted(entry.typical) >> std::quoted(entry.location);
            if (!row || entry.chassis >= inventory_parts.size() || !inventory_parts[entry.chassis].chassis ||
                entry.key.empty() || entry.location.empty() || entry.description.empty())
                throw std::runtime_error("Invalid placed stock entry");
        }
        else if (key == "circuit_part" || key == "circuit_pad" || key == "circuit_seed") {
            if (!circuit_sketchbook) throw std::runtime_error("Circuit data has no bench sketchbook");
            auto& book = *circuit_sketchbook;
            if (key == "circuit_part") {
                auto& part = book.parts.emplace_back();
                row >> std::quoted(part.key) >> std::quoted(part.label) >> std::quoted(part.value) >> part.half;
            } else if (key == "circuit_pad") {
                if (book.parts.empty()) throw std::runtime_error("Circuit pad has no footprint");
                auto& pad = book.parts.back().pads.emplace_back();
                row >> std::quoted(pad.name) >> pad.at;
            } else {
                std::string line;
                row >> std::quoted(line);
                book.source += line + '\n';
            }
        }
        else if (key == "panel_sketchbook") {
            auto& book = panel_sketchbook.emplace();
            row >> book.location >> std::quoted(book.machine) >> std::quoted(book.label);
            if (book.machine.empty() || book.label.empty()) throw std::runtime_error("Invalid panel sketchbook");
        }
        else if (key == "panel_drawing" || key == "panel_window" || key == "panel_hole" ||
                 key == "panel_fitting" || key == "panel_offset") {
            if (!panel_sketchbook) throw std::runtime_error("Panel geometry has no sketchbook");
            auto& book = *panel_sketchbook;
            if (key == "panel_offset") {
                std::string name;
                Point2 offset{};
                if (!(row >> std::quoted(name) >> offset) || !book.offsets.emplace(name,offset).second)
                    throw std::runtime_error("Invalid packaged panel offset");
            } else {
                if (key == "panel_drawing") row >> std::quoted(book.faces.emplace_back().label);
                if (book.faces.empty()) throw std::runtime_error("A panel drawing needs a face");
                auto& face = book.faces.back();
                if (key == "panel_hole") row >> face.holes.emplace_back();
                else if (key == "panel_fitting") {
                    auto& item = face.fittings.emplace_back();
                    row >> std::quoted(item.identity) >> std::quoted(item.label) >> item.center >> item.half >> item.round;
                    if (item.identity.empty() || item.half[0] <= 0 || item.half[1] <= 0)
                        throw std::runtime_error("Invalid movable panel fitting");
                } else {
                    auto& contour = key == "panel_drawing" ? face.outline : face.windows.emplace_back();
                    while (!row.eof() && row >> std::ws && !row.eof()) {
                        Point2 point;
                        if (!(row >> point)) throw std::runtime_error("Invalid panel contour vertex");
                        contour.push_back(point);
                    }
                    if (contour.size() < 3) throw std::runtime_error("A panel contour needs three points");
                }
            }
        }
        else if (key == "inventory_grip") {
            std::size_t index{};
            if (!(row >> index) || index >= inventory_parts.size() || !inventory_parts[index].lead)
                throw std::runtime_error("Invalid cable grip owner");
            auto& grip = inventory_parts[index].grips.emplace_back();
            if (!(row >> grip.center >> grip.normal >> grip.radius) || grip.radius <= 0)
                throw std::runtime_error("Invalid cable grip");
        }
        else if (key == "inventory_harness_variant") {
            std::size_t index{},plate{};
            int pose{};
            bool revised{};
            if (!(row >> index >> pose) || index >= inventory_parts.size() || !inventory_parts[index].lead || pose <= 0)
                throw std::runtime_error("Invalid rear harness variant");
            auto& route = inventory_parts[index].harness_variants.emplace_back();
            route.pose = pose;
            while (row >> plate) {
                if (!(row >> revised) || plate >= inventory_parts.size()) throw std::runtime_error("Invalid harness plate seat");
                route.plates.emplace_back(plate,revised);
            }
            if (route.plates.empty()) throw std::runtime_error("A revised harness needs its plate seats");
            row.clear();
        }
        else if (key == "inventory_harness_model" || key == "inventory_harness_grip") {
            std::size_t index{};
            if (!(row >> index) || index >= inventory_parts.size() || inventory_parts[index].harness_variants.empty())
                throw std::runtime_error("Invalid rear harness grip owner");
            auto& route = inventory_parts[index].harness_variants.back();
            if (key == "inventory_harness_model") {
                if (!(row >> std::quoted(route.model)) || route.model.empty())
                    throw std::runtime_error("Invalid rear harness model");
            } else {
                auto& grip = route.grips.emplace_back();
                if (!(row >> grip.center >> grip.normal >> grip.radius) || grip.radius <= 0)
                    throw std::runtime_error("Invalid rear harness grip");
            }
        }
        else if (key == "inventory_chassis") {
            std::size_t index{}, needed{};
            if (!(row >> index) || index >= inventory_parts.size())
                throw std::runtime_error("Invalid serviceable chassis");
            auto& part = inventory_parts[index];
            part.chassis = true;
            if (!(row >> part.rest_origin >> part.chassis_half[0] >> part.chassis_half[1]) ||
                part.chassis_half[0] <= 0 || part.chassis_half[1] <= 0)
                throw std::runtime_error("Invalid chassis face");
            while (row >> needed) part.release.push_back(needed);
            row.clear();
        }
        else if (key == "inventory_chassis_poses") {
            std::size_t index{};
            int pose{};
            if (!(row >> index) || index >= inventory_parts.size())
                throw std::runtime_error("Invalid chassis pose owner");
            while (row >> pose) inventory_parts[index].assembly_poses.push_back(pose);
            row.clear();
        }
        else if (key == "inventory_service") {
            std::size_t index{}, parent{}, needed{};
            bool cover{};
            if (!(row >> index >> parent >> cover) || index >= inventory_parts.size() ||
                parent >= inventory_parts.size() || !inventory_parts[parent].chassis)
                throw std::runtime_error("Invalid bench service part");
            auto& part = inventory_parts[index];
            part.bench_parent = parent;
            part.cover = cover;
            while (row >> needed) part.release.push_back(needed);
            row.clear();
        }
        else if (key == "inventory_case_booklet") {
            std::size_t index{};
            InventoryPart::CaseBooklet book{};
            if (!(row >> index >> book.pose >> std::quoted(book.machine) >> book.center >> book.pivot >>
                  book.right >> book.up >> book.normal >> book.half[0] >> book.half[1]) ||
                index >= inventory_parts.size() || !inventory_parts[index].cover || book.machine.empty() ||
                book.pose <= 0 || book.half[0] <= 0. || book.half[1] <= 0.)
                throw std::runtime_error("Invalid machine cover booklet");
            inventory_parts[index].booklet = std::move(book);
        }
        else if (key == "inventory_workpiece") {
            std::size_t index{};
            if (!(row >> index) || index >= inventory_parts.size() || !(row >> inventory_parts[index].rest_origin))
                throw std::runtime_error("Invalid bench workpiece");
            inventory_parts[index].workpiece = true;
        }
        else if (key == "inventory_output_bin" || key == "inventory_output_item" || key == "inventory_panel_board") {
            std::size_t index{}, cover{};
            if (!(row >> index) || index >= inventory_parts.size())
                throw std::runtime_error("Invalid Fabricator inventory item");
            auto& part = inventory_parts[index];
            if (key == "inventory_output_bin") {
                part.output_bin = true;
            } else if (key == "inventory_output_item") {
                std::size_t bin{};
                if (!(row >> bin >> std::quoted(part.fabrication_key)) ||
                    ((!part.workpiece || !part.fabrication_key.empty()) &&
                     (part.fabrication_key.size() != 64 ||
                      part.fabrication_key.find_first_not_of("0123456789abcdef") != std::string::npos)) ||
                    bin >= inventory_parts.size() || !inventory_parts[bin].output_bin)
                    throw std::runtime_error("Invalid manufactured item");
                part.output_item = true;
                part.pickup_bin = bin;
            } else {
                if (!(row >> cover >> std::quoted(part.fabrication_key) >> std::quoted(part.machine_owner)) ||
                    cover >= inventory_parts.size() || !inventory_parts[cover].cover ||
                    !part.bench_parent || inventory_parts[cover].bench_parent != part.bench_parent ||
                    (!part.fabrication_key.empty() && part.fabrication_key.size() != 64) || part.machine_owner.empty())
                    throw std::runtime_error("Invalid bench PCB mount");
                part.panel_cover = cover;
                if (!row.eof()) row >> std::ws;
                if (!row.eof() && !(row >> part.rear_board))
                    throw std::runtime_error("Invalid PCB seat side");
            }
        }
        else if (key == "inventory_chip_seat") {
            std::size_t index{};
            int cover{};
            if (!(row >> index >> cover) || index>=inventory_parts.size() || cover < -1 ||
                (cover>=0 && (std::size_t(cover)>=inventory_parts.size() || !inventory_parts[cover].cover)))
                throw std::runtime_error("Invalid chip seat");
            auto& part=inventory_parts[index];
            if (!(row >> std::quoted(part.chip_board) >> std::quoted(part.machine_owner)) || part.chip_board.empty() ||
                (cover>=0 && (!part.bench_parent || part.bench_parent!=inventory_parts[cover].bench_parent)))
                throw std::runtime_error("Invalid chip board");
            if (cover>=0) part.panel_cover=cover;
            part.fabrication_key=part.chip_board;
        }
        else if (key == "inventory_plate_mount" || key == "inventory_pcb_plate" ||
                 key == "inventory_mount_variant" || key == "inventory_shift_fitting") {
            std::size_t index{}, plate{};
            if (!(row >> index) || index >= inventory_parts.size() ||
                !(inventory_parts[index].panel_cover || (key == "inventory_mount_variant" && inventory_parts[index].cover)))
                throw std::runtime_error("Invalid panel assembly seat");
            auto& part = inventory_parts[index];
            if (key == "inventory_plate_mount") part.plate_mount = true;
            else if (key == "inventory_pcb_plate") {
                if (!(row >> plate) || plate >= inventory_parts.size() || plate == index)
                    throw std::runtime_error("Invalid PCB faceplate dependency");
                part.pcb_plate = plate;
            } else if (key == "inventory_mount_variant") {
                int pose{};
                std::string revision;
                if (!(row >> plate >> pose >> std::quoted(revision)) || plate >= inventory_parts.size() ||
                    !inventory_parts[plate].workpiece || pose <= 0 ||
                    (!revision.empty() && revision.size() != 64))
                    throw std::runtime_error("Invalid alternate mounting detail");
                part.mount_variant = InventoryPart::MountVariant{plate,pose,std::move(revision)};
            } else {
                InventoryPart::Fitting fitting{};
                if (!(row >> fitting.pose >> fitting.offset) || fitting.pose <= 0)
                    throw std::runtime_error("Invalid plate fitting position");
                row >> std::ws;
                if (!row.eof()) row >> std::quoted(fitting.name);
                if (!row.eof()) row >> fitting.requires_revised_plate;
                part.fittings.push_back(fitting);
            }
        }
        else if (key == "inventory_knob_mount") {
            std::size_t index{};
            InventoryPart::KnobMount mount{};
            if (!(row >> index >> mount.board >> mount.plate >> mount.shaft >> mount.cap >> mount.pointer >> mount.fitting
                  >> mount.extension >> std::quoted(mount.revision)) || index >= inventory_parts.size() ||
                !inventory_parts[index].bench_parent || mount.plate < -1 || mount.shaft < 1 || mount.cap < 1 ||
                mount.pointer < 0 || mount.fitting < 0 || !std::isfinite(mount.extension) || mount.extension < 0.)
                throw std::runtime_error("Invalid workbench knob mount");
            if (!row.eof()) row >> mount.requires_revised_plate;
            inventory_parts[index].knob_mount = std::move(mount);
        }
        else if (key == "inventory_print_template") {
            std::size_t index{};
            if (!(row >> index) || index >= inventory_parts.size() || !inventory_parts[index].output_item)
                throw std::runtime_error("Invalid tray print template");
            inventory_parts[index].print_template = true;
        }
        else if (key == "inventory_override") {
            std::size_t index{};
            bool socket{};
            row >> index;
            auto& part = inventory_parts.at(index);
            row >> std::quoted(part.override_interface) >> std::quoted(part.fabrication_key) >> socket;
            part.override_socket = socket;
            part.override_card = !socket;
            row >> part.override_offset;
            if (!row || part.override_interface.empty() || (!socket && part.fabrication_key.empty()))
                throw std::runtime_error("Invalid simulation card inventory part");
        }
        else if (key == "inventory_programmer_socket") {
            std::size_t index{};
            int site{};
            if (!(row >> index >> site) || index >= inventory_parts.size() || site < 1 ||
                inventory_parts[index].programmer_socket)
                throw std::runtime_error("Invalid programmer socket inventory part");
            auto& part = inventory_parts[index];
            part.programmer_socket = site;
            if (!part.output_bin) {
                std::size_t bin{};
                if (!(row >> bin) || bin >= inventory_parts.size() || !inventory_parts[bin].output_bin ||
                    inventory_parts[bin].programmer_socket != site || part.output_item)
                    throw std::runtime_error("Invalid programmed chip geometry");
                part.output_item = true;
                part.pickup_bin = bin;
            }
        }
        else if (key == "inventory_output_producer") {
            std::size_t index{};
            std::string producer;
            if (!(row >> index >> std::quoted(producer)) || producer.empty() ||
                index >= inventory_parts.size() ||
                (!inventory_parts[index].workpiece && !inventory_parts[index].print_template) ||
                !inventory_parts[index].output_item || !inventory_parts[index].output_producer.empty())
                throw std::runtime_error("Invalid workpiece output producer");
            inventory_parts[index].output_producer = std::move(producer);
            if (!row.eof()) row >> std::ws;
            if (!row.eof() && !(row >> std::quoted(inventory_parts[index].output_recipe)))
                throw std::runtime_error("Invalid workpiece output job");
        }
        else if (key == "rack_inspection") {
            if (rack_binders.empty()) throw std::runtime_error("Inspection has no rack binder");
            auto& finding = rack_binders.back().findings.emplace_back();
            row >> std::quoted(finding.owner) >> std::quoted(finding.part) >> std::quoted(finding.issue);
            if (!row || finding.part.empty() || finding.issue.empty())
                throw std::runtime_error("Invalid rack inspection finding");
        }
        else if (key == "phong_led") row >> phong_led;
        else if (key == "light_mesh_center") {
            row >> light_mesh_center >> light_mesh_radius;
            if (!(light_mesh_radius > 0.)) throw std::runtime_error("Invalid Light mesh radius");
        }
        else if (key == "face_control") {
            auto& control = face_controls.emplace_back();
            row >> std::quoted(control.owner) >> std::quoted(control.identity) >> std::quoted(control.label)
                >> std::quoted(control.machine) >> std::quoted(control.action) >> control.drag
                >> control.center >> control.right >> control.up >> control.normal >> control.half;
            if (row.rdbuf()->in_avail()) row >> control.rear >> control.panel_center >> control.panel_half;
            if (row.rdbuf()->in_avail()) row >> control.detented;
            if (!row.eof()) row >> std::ws;
            if (!row.eof()) row >> control.pose;
            if (!row.eof()) {
                int required = -1;
                if (row >> required; required >= 0) {
                    if (static_cast<std::size_t>(required) >= inventory_parts.size())
                        throw std::runtime_error("Invalid required part for " + control.identity);
                    control.required_part = static_cast<std::size_t>(required);
                }
            }
            if (control.half[0] <= 0 || control.half[1] <= 0)
                throw std::runtime_error("Invalid faceplate control " + control.identity);
        }
        else if (key == "lab_tv") {
            auto& panel = lab_tv.emplace();
            row >> lab_tv_material >> panel.width >> panel.height >> panel.center >> panel.right >> panel.up >> panel.normal;
            if (!row || lab_tv_material < 0 || panel.width < 1 || panel.height < 1)
                throw std::runtime_error("Invalid Lab TV screen");
        }
        else if (key == "hdr_monitor") {
            std::string layer;
            int material{};
            row >> layer >> material;
            const int index = layer == "linear" ? 0 : layer == "hdr" ? 1 : -1;
            if (index < 0 || hdr_monitors[index] ||
                (hdr_monitor_material >= 0 && hdr_monitor_material != material))
                throw std::runtime_error("Invalid exposure rack monitor");
            hdr_monitor_material = material;
            auto& panel = hdr_monitors[index].emplace();
            row >> panel.width >> panel.height >> panel.center >> panel.right >> panel.up >> panel.normal;
            if (panel.width != HdrMonitorFrame::width || panel.height != HdrMonitorFrame::height)
                throw std::runtime_error("Exposure rack monitor resolution does not match its firmware");
        }
        else if (key == "blueprint_screen") {
            auto& panel = projection.emplace();
            row >> panel.material >> panel.width >> panel.height >> panel.center >> panel.right >> panel.up >> panel.normal;
        } else if (key == "blueprint_control" && projection) {
            static const std::map<std::string, int> commands{
                {"map",1},{"reference",2},{"previous",3},{"next",4},{"publish",5},{"wall",6}};
            row >> name;
            auto& button = projection->controls.emplace_back();
            button.command = commands.at(name);
            row >> button.center >> button.half;
        } else if (key == "wall_projector") {
            auto& wall = wall_projection.emplace();
            row >> wall.width >> wall.height >> wall.lens >> wall.target >> wall.half;
            if (wall.width < 1 || wall.height < 1 || wall.half[0] <= 0 || wall.half[1] <= 0 ||
                wall.target[2]-wall.lens[2] <= .15)
                throw std::runtime_error("Invalid ceiling projector installation");
        } else if (key == "monitor") {
            auto& panel = monitor.emplace();
            row >> panel.material >> panel.width >> panel.height >> panel.center >> panel.right >> panel.up >> panel.normal;
        } else if (key == "monitor_level" && monitor) {
            auto& level = monitor->levels.emplace_back();
            row >> level.height >> level.x >> level.y >> level.scale;
            if (row && row.rdbuf()->in_avail())
                row >> level.tile[0] >> level.tile[1] >> level.tile[2] >> level.tile[3];
        } else if (key == "monitor_roster" && monitor) {
            auto& panel = monitor->roster.emplace();
            row >> panel.width >> panel.height >> panel.center >> panel.right >> panel.up >> panel.normal;
        } else if (key == "monitor_control" && monitor) {
            static const std::map<std::string, MapConsoleAction> actions{
                {"seek", MapConsoleAction::seek}, {"freeze", MapConsoleAction::freeze}, {"mute", MapConsoleAction::mute},
                {"ban", MapConsoleAction::ban}, {"teleport", MapConsoleAction::teleport},
                {"floor", MapConsoleAction::floor}, {"follow", MapConsoleAction::follow}, {"zoom", MapConsoleAction::zoom},
                {"pan_left", MapConsoleAction::pan_left}, {"pan_right", MapConsoleAction::pan_right},
                {"pan_up", MapConsoleAction::pan_up}, {"pan_down", MapConsoleAction::pan_down}};
            row >> name;
            auto& control = monitor->controls.emplace_back();
            control.action = actions.at(name);
            row >> control.center >> control.half;
        }
        else if (key == "controls") row >> state.move_speed >> state.run_multiplier >> state.jump_speed >> state.sensitivity;
        else if (key == "sun") {
            Light sun{};
            row >> sun_direction >> sun.color;
            sun_direction = unit(sun_direction);
            sun.intensity = 1;
            sun.profile = sun.group = "Sun";
            lights.push_back(sun);
        } else if (key == "light_profile_display") {
            auto& panel = light_profile_screen.emplace();
            row >> light_profile_material >> panel.width >> panel.height >> panel.center
                >> panel.right >> panel.up >> panel.normal;
        } else if (key == "emissive_light" || key == "grouped_emissive_light") {
            Light light{};
            row >> light.position >> light.color >> light.intensity;
            row >> std::ws;
            if (!row.eof()) row >> std::quoted(light.profile) >> std::quoted(light.group);
            (key == "emissive_light" ? lamps : grouped_lights).push_back(light);
        } else if (key == "light") {
            // Older property products must be repacked to register their mesh emitters.
            continue;
        } else if (key == "material") {
            std::size_t count{};
            row >> name >> count;
            materials.emplace(name, count);
        } else if (key == "vertices") row >> vertices;
        else if (key == "instance") {
            Placement placement;
            placement.source = placements.size();
            Vec translation{}, axis{};
            row >> placement.first >> placement.count >> placement.material >> placement.pose
                >> placement.opaque >> placement.center >> translation;
            for (int col = 0; col < 3; ++col) {
                row >> axis;
                for (int i = 0; i < 3; ++i) placement.transform[4*col+i] = float(axis[i]);
            }
            if (row.rdbuf()->in_avail()) row >> placement.phong_segment;
            if (row.rdbuf()->in_avail()) row >> placement.light_surface;
            if (placement.phong_segment < -1 || placement.phong_segment >= 240)
                throw std::runtime_error("Invalid Phong profile segment");
            for (int i = 0; i < 3; ++i) placement.transform[12+i] = float(translation[i]);
            placements.push_back(placement);
        } else if (key == "curtain" && !placements.empty()) {
            const auto& placement = placements.back();
            auto& motion = state.curtains.emplace_back();
            auto& mesh = curtain_meshes.emplace_back();
            row >> std::quoted(name) >> motion.fps >> motion.open_frame >> motion.close_frame >> mesh.sample >> motion.pull;
            const auto product = std::filesystem::path(name);
            if (!row || product != product.filename() || !placement.count || !std::isfinite(motion.fps) ||
                motion.fps <= 0. || motion.open_frame <= 0 || motion.close_frame <= motion.open_frame ||
                (mesh.sample != 0 && mesh.sample != motion.open_frame))
                throw std::runtime_error("Invalid curtain pose track");
            mesh.first = placement.first;
            mesh.capacity = placement.count;
            motion.frame = mesh.sample;
            motion.target_open = mesh.sample == motion.open_frame;
            std::ifstream input(path.parent_path()/product,std::ios::binary | std::ios::ate);
            const auto count = (static_cast<std::size_t>(motion.close_frame)+1)*mesh.capacity*6;
            const auto size = count*sizeof(float);
            if (!input || input.tellg() != static_cast<std::streamoff>(size))
                throw std::runtime_error("Incomplete curtain pose product");
            mesh.frames.resize(count);
            if (!input.seekg(0).read(reinterpret_cast<char*>(mesh.frames.data()),size))
                throw std::runtime_error("Cannot read curtain pose product");
        } else if (key == "curtain_dial" && !state.curtains.empty()) {
            auto& motion = state.curtains.back();
            row >> std::quoted(motion.dial_owner);
            for (double amount; row >> amount;) motion.amounts.push_back(amount);
            // Reading the open-ended amount list ends on end of line; that is not a short record.
            if (row.eof()) row.clear();
            if (motion.dial_owner.empty() || static_cast<int>(motion.amounts.size()) != motion.open_frame+1 ||
                !std::ranges::all_of(motion.amounts,[](double v) { return v >= 0. && v <= 1.; }))
                throw std::runtime_error("Invalid divider dial track");
            motion.set_level(motion.amounts[static_cast<std::size_t>(motion.sample())]);
        } else if (key == "curtain_override" && !state.curtains.empty()) {
            auto& motion = state.curtains.back();
            std::string config,rails,faces;
            std::size_t socket{}, face_count{};
            row >> socket >> std::quoted(config) >> std::quoted(rails) >> std::quoted(faces)
                >> face_count >> motion.nodes_per_leaf;
            if (!row || !inventory_parts.at(socket).override_socket || motion.nodes_per_leaf < 4 ||
                motion.nodes_per_leaf > 256 || face_count*6 != curtain_meshes.back().capacity)
                throw std::runtime_error("Invalid cloth card mount or topology");
            motion.socket = socket;
            const auto load = [&](auto& data, const std::string& filename, std::size_t count) {
                const auto product = std::filesystem::path(filename);
                if (product != product.filename()) throw std::runtime_error("Invalid fabric product name");
                std::ifstream file(path.parent_path()/product,std::ios::binary | std::ios::ate);
                const auto bytes = count*sizeof(typename std::decay_t<decltype(data)>::value_type);
                if (!file || file.tellg() != static_cast<std::streamoff>(bytes))
                    throw std::runtime_error("Incomplete fabric product");
                data.resize(count);
                if (!file.seekg(0).read(reinterpret_cast<char*>(data.data()),bytes))
                    throw std::runtime_error("Cannot read fabric product");
            };
            load(motion.configuration,config,8*256*38);
            load(motion.rails,rails,(motion.close_frame+1)*motion.nodes_per_leaf*12);
            load(motion.faces,faces,face_count*3);
            if (*std::max_element(motion.faces.begin(),motion.faces.end()) >= motion.nodes_per_leaf*2)
                throw std::runtime_error("Invalid fabric face index");
        } else if (key == "mesh_detail" && !placements.empty()) {
            auto& placement = placements.back();
            if (placement.detail_count) throw std::runtime_error("Duplicate dense mesh for a placement");
            row >> placement.detail_first >> placement.detail_count;
        } else if (key == "sheet_mesh" && !placements.empty()) {
            int pose{};
            SheetMesh mesh{};
            row >> pose >> mesh.first >> mesh.capacity;
            for (auto& axis : mesh.axes) row >> axis;
            row >> mesh.minimum >> mesh.maximum;
            const auto& placement = placements.back();
            if (!row || pose <= 0 || pose != placement.pose || mesh.first != placement.first ||
                mesh.capacity < placement.count || !sheet_meshes.emplace(pose,std::move(mesh)).second)
                throw std::runtime_error("Invalid reserved sheet mesh");
        } else if ((key == "pcb_mesh" || key == "mounted_mesh") && !placements.empty()) {
            int pose{};
            PcbMesh mesh{};
            row >> pose >> std::quoted(mesh.material) >> mesh.detail >> mesh.first >> mesh.capacity;
            const auto& placement = placements.back();
            const auto first = mesh.detail ? placement.detail_first : placement.first;
            const auto count = mesh.detail ? placement.detail_count : placement.count;
            if (!row || pose <= 0 || pose != placement.pose || mesh.detail > 1 || mesh.first != first ||
                mesh.capacity < count || !count)
                throw std::runtime_error("Invalid reserved PCB mesh");
            pcb_meshes[pose].push_back(std::move(mesh));
        } else throw std::runtime_error("Unexpected SDL property record " + key);
        if (!row) throw std::runtime_error("Incomplete SDL property record " + key);
    }
    if (track_rows || state.poses.empty() || lights.size() != 1 || state.surfaces.empty() || !vertices || placements.empty() ||
        !(fov > 0 && fov < 180 && state.move_speed > 0 && authored_eye > 0))
        throw std::runtime_error("Incomplete SDL Studio property");
    if (monitor && (monitor->width < 1 || monitor->height < 1 || monitor->levels.empty()))
        throw std::runtime_error("Incomplete map monitor data");
    if (irrigation) {
        // The irrigation's starting state, from the property and its save, before the house boots its machine.
        auto& water=*irrigation;
        if (!water.profiles.contains("loam") || water.slots.empty() || water.regions.empty() || water.soil_cards.empty())
            throw std::runtime_error("Incomplete irrigation controls");
        for (const auto& block:garden_blocks)
            water.regions.at(block.zone).area+=(block.right-block.left)*(block.front-block.back);
        restore_irrigation();
        if (map_machine) map_machine->set_irrigation(*irrigation);
    }
    if (pond && map_machine) {
        // The fountain's laws and card slots, before the house boots its machine.
        MapMachine::PondSeed seed;
        auto& setup=seed.setup;
        for (std::size_t k=0;k<pond->kernels.size();++k) {
            const auto& kernel=pond->kernels[k];
            seed.library[k]=kernel.library;
            seed.entry[k]=kernel.entry;
            seed.board[k]=kernel.board;
            setup.laws[k].inputs=kernel.inputs;
            setup.laws[k].columns=int(std::min(std::size_t(4),k+2));
        }
        if (!pond->float_pose) seed.library[3].clear(), seed.board[3].clear();
        setup.length=pond->length;
        setup.initial=pond->initial;
        setup.capacity=pond->capacity;
        setup.area=pond->area;
        setup.angle=pond->angle;
        setup.fill_length=pond->fill_length;
        setup.fill_low=pond->fill_low;
        setup.fill_high=pond->fill_high;
        setup.float_switch=pond->float_pose>0;
        setup.fill_wired=map_machine->pond_fill_wired();
        map_machine->set_pond(std::move(seed));
    }
    if (map_machine) {
        if (configure) configure(*map_machine);
        auto sources = lamps;
        sources.push_back(lights.front());
        if (wall_projection) {
            Light projector{};
            projector.profile = projector.group = "Blueprint projector";
            sources.push_back(std::move(projector));
        }
        map_machine->set_light_catalog(sources);
        // The house power runs as a machine on the house canvas: its model is ready before the house boots it.
        house_power.boot(folder);
        if (house_power.booted()) map_machine->set_house_power(&house_power);
        map_machine->boot(folder);
        if (map_machine->blueprint() &&
            (!projection || projection->width < 1 || projection->height < 1 || projection->controls.size() < 4))
            throw std::runtime_error("Incomplete Blueprint projector panel");
    }
    // The load completes the frame the property has arrived: here, from the file, or on the frame the
    // house's own tick delivers it over the Blueprint fiber (receive_property, from the shell's frame loop).
    pending_load = std::make_unique<PendingLoad>(PendingLoad{eye, target, authored_eye, std::move(lamps), dll, entry,
                                                             standalone_still});
    receive_property();
}

bool Scene::receive_property() {
    if (!pending_load) return true;
    if (map_machine && !map_machine->property_received()) return false;
    const auto load = std::move(pending_load);
    complete_load(*load);
    return true;
}

void Scene::complete_load(PendingLoad& load) {
    auto& state = *local_walk;
    auto& [eye, target, authored_eye, lamps, dll, entry, standalone_still] = load;
    std::string line;
    if (map_machine) {
        if (auto* blueprint = map_machine->blueprint()) {
            fiber_geometry = std::make_shared<const std::vector<float>>(blueprint->take_geometry());
            map_machine->attach_hal_geometry(fiber_geometry);
            fiber_slide = blueprint->take_slide();
            if (fiber_geometry->size() != vertices*6) throw std::runtime_error("Blueprint mesh disagrees with its instances");
            if (auto* rack = map_machine->views()) {
                rack->attach_geometry(fiber_geometry);
                rack->attach_emitters(lamps);
            }
            state.surfaces.clear();
            state.colliders.clear();
            std::istringstream received(blueprint->collision());
            while (std::getline(received, line)) {
                std::istringstream row(line);
                std::string key;
                if (row >> key) {
                    collision_record(state, key, row);
                    if (!row) throw std::runtime_error("Incomplete Blueprint collision packet");
                }
            }
            if (state.surfaces.empty() || state.colliders.empty())
                throw std::runtime_error("Walk / Collide did not receive support surfaces and colliders");
            for (const auto& spawn : blueprint->spawns()) if (spawn.local) {
                target = target - eye + spawn.eye;
                eye = spawn.eye;
            }
        }
    }
    const auto valid_pose = [&](int k) { return k >= 0 && std::size_t(k) < state.poses.size(); };
    for (const auto& surface:state.surfaces) if (!valid_pose(surface.pose))
        throw std::runtime_error("Invalid garden support pose");
    for (const auto& block:garden_blocks) if (!block.pose || !valid_pose(block.pose))
        throw std::runtime_error("Invalid garden block pose");
    for (const auto& target:wall_press.targets)
        for (const auto& member:target.members)
            if (!valid_pose(member.pose)) throw std::runtime_error("Invalid wall press pose");
    for (const auto pose:wall_press.tiles) {
        if (!pose || !valid_pose(pose)) throw std::runtime_error("Invalid wall press terrain pose");
        state.poses[pose][13]=1024.f;
    }
    for (auto& box:state.colliders)
        if (box.pose) box.update(state.poses.at(box.pose));
    if (!erosion_library.empty()) {
        const auto file=(folder/erosion_library).u8string();
        erosion_object.reset(SDL_LoadObject(reinterpret_cast<const char*>(file.c_str())));
        if (!erosion_object) throw std::runtime_error(SDL_GetError());
        erosion_flux=reinterpret_cast<PhysicsLaw>(SDL_LoadFunction(erosion_object.get(),erosion_entry.c_str()));
        if (!erosion_flux) throw std::runtime_error(SDL_GetError());
    }
    restore_garden_soil(state);
    restore_wall_press(state);   // before the excavations, which bury the walls they removed
    restore_excavations(state);
    restore_pond(state);
    load_pond_terrain(state);
    send_pond_restore();   // the saved level and settings, with the terrain's, to the fountain
    if (irrigation) {
        auto& water=*irrigation;
        std::set<int> planted;
        for (const auto& slot:water.slots)
            if (!valid_pose(slot.pose) ||
                (slot.region && (!water.regions.contains(slot.region) || !planted.insert(slot.region).second)))
                throw std::runtime_error("Invalid installed sprinkler card");
        update_irrigation_cards(state);
    }
    if (!shop_recipes.empty()) {
        std::set<std::string> engines;
        for (const auto& recipe:shop_recipes) {
            if (!valid_pose(recipe.pose) || !engines.insert(recipe.engine).second)
                throw std::runtime_error("Missing or duplicate engine shop recipe");
            for (const auto& station:engine_shop)
                if (!station.selector && !station.work.contains(recipe.engine))
                    throw std::runtime_error("Engine recipe has no work order for "+station.label);
        }
        std::ifstream work(folder/"engine-shop.txt");
        std::string version, engine, part;
        if (work>>version && version=="studio-engine-shop-v1") {
            while (work>>std::quoted(part)) shop_recipes.front().parts.insert(part);
        } else if (version=="studio-engine-shop-v2" && work>>std::quoted(engine)) {
            for (std::size_t i=0;i<shop_recipes.size();++i)
                if (shop_recipes[i].engine==engine) active_shop_recipe=i;
            while (work>>std::quoted(engine)>>std::quoted(part))
                for (auto& recipe:shop_recipes)
                    if (recipe.engine==engine) recipe.parts.insert(part);
        }
        for (const auto& recipe:shop_recipes)
            if (&recipe!=&shop_recipes[active_shop_recipe] || !recipe.parts.contains(recipe.output))
                state.poses[recipe.pose][13]=1024.f;
    }
    if (!valid_pose(monitor_knob_pose)) throw std::runtime_error("Invalid map console knob pose");
    for (const auto& glyph : tone_segments)
        if (!valid_pose(glyph.pose)) throw std::runtime_error("Invalid tone-generator LCD pose");
    for (const auto& binder : rack_binders)
        if (!valid_pose(binder.pose)) throw std::runtime_error("Invalid rack binder pose");
    for (const auto& part : inventory_parts) {
        if (!part.pose || !valid_pose(part.pose)) throw std::runtime_error("Invalid inventory part pose");
        else if (part.chassis && (part.assembly_poses.empty() ||
                 std::any_of(part.assembly_poses.begin(),part.assembly_poses.end(),
                             [&](int pose) { return !pose || !valid_pose(pose); })))
            throw std::runtime_error("Invalid inventory chassis assembly poses");
        for (const auto& route : part.harness_variants) {
            if (!part.lead || !valid_pose(route.pose) || route.grips.empty() ||
                std::any_of(route.plates.begin(),route.plates.end(),[&](const auto& pair) {
                    const auto& plate = inventory_parts.at(pair.first);
                    return !plate.plate_mount || !plate.mount_variant;
                })) throw std::runtime_error("Invalid rear harness variant geometry or plate seat");
        }
    }
    for (std::size_t chassis = 0; chassis < inventory_parts.size(); ++chassis)
        if (inventory_parts[chassis].chassis)
            for (const auto fastener : inventory_parts[chassis].release)
                inventory_parts.at(fastener).rack_mounts.push_back(chassis);
    for (auto& control : face_controls) {
        if (control.pose) {
            if (!valid_pose(control.pose)) throw std::runtime_error("Invalid faceplate fitting pose");
            continue;
        }
        auto longest = std::size_t{};
        for (const auto& part : inventory_parts) {
            if (!part.chassis) continue;
            const auto scope = std::string_view(part.identity).substr(0,part.identity.rfind('/')+1);
            if (scope.size() <= longest || !std::string_view(control.identity).starts_with(scope)) continue;
            longest = scope.size();
            control.pose = part.pose;
        }
    }
    for (const auto& control : light_panel_poses)
        if (!control.pose || !valid_pose(control.pose)) throw std::runtime_error("Invalid Light Controls knob pose");
    for (const auto& part : inventory_parts) if (const auto& mount = part.knob_mount) {
        if (!valid_pose(mount->shaft) || !valid_pose(mount->cap) || !valid_pose(mount->pointer) || !valid_pose(mount->fitting))
            throw std::runtime_error("Invalid mounted knob geometry pose");
    }
    for (const auto& part : inventory_parts)
        if (part.booklet && !valid_pose(part.booklet->pose)) throw std::runtime_error("Invalid booklet pose");
    for (const auto& door : state.doors)
        if (!valid_pose(door.pose) || !valid_pose(door.pose+std::max(door.panels-1, 0)))
            throw std::runtime_error("Invalid Studio door pose");
    for (const auto& box : state.colliders)
        if (!valid_pose(box.pose)) throw std::runtime_error("Invalid Studio collider pose");
    for (const auto& placement : placements)
        if (!valid_pose(placement.pose) || placement.first+std::size_t(placement.count) > vertices ||
            placement.detail_first+std::size_t(placement.detail_count) > vertices)
            throw std::runtime_error("Invalid Studio instance range");
    if (roof_weather) roof_weather->daylight_direction=sun_direction;
    if (wall_projection) lights.push_back({wall_projection->lens, {1.,1.,1.}, {}, 18., {},
                                           "Blueprint projector", "Blueprint projector"});
    if (!grouped_lights.empty()) grouped_lights.insert(grouped_lights.begin(),lights.begin(),lights.end());
    lights.insert(lights.end(), lamps.begin(), lamps.end());
    if (auto* rack = map_machine ? map_machine->views() : nullptr) rack->attach_lens(fov,lights.size());
    if (generator_pose && !valid_pose(generator_pose->pose)) throw std::runtime_error("Invalid generator shaft pose");
    state.start_direction = target-eye;
    authored_eye_height = authored_eye;
    state.spawn = safe_spawn(state, eye, authored_eye_height);
    state.apply({WalkOperation::reset});
    state.input("radius", state.radius);
    state.input("minimum_x", state.minimum[0]); state.input("maximum_x", state.maximum[0]);
    state.input("minimum_y", state.minimum[1]+state.eye_height-state.radius); state.input("maximum_y", state.maximum[1]);
    state.input("minimum_z", state.minimum[2]); state.input("maximum_z", state.maximum[2]);
    for (const char* field : {"dt", "position_x", "position_y", "position_z", "velocity_y"})
        (void)state.physics_in.at(field);
    (void)state.physics_out.at("position_y_next");
    (void)state.physics_out.at("velocity_y_next");
    state.load_physics(folder / std::filesystem::u8path(dll), entry);
    if (map_machine) {
        if (!valid_pose(avatar_pose)) throw std::runtime_error("Invalid Resident avatar pose");
        if (map_machine->boot_walk(local_walk, avatar_pose)) local_walk.reset();
        map_machine->sync_player(walking().position, WalkWorld::eye_height);
        restore_game_receivers();
        if (!standalone_still) {
            const auto slime_panel=std::ranges::find_if(face_controls,[](const auto& control) {
                return control.machine=="nodus.studio.slime.panel";
            });
            if (slime_panel!=face_controls.end())
                for (auto& part:inventory_parts)
                    if (part.override_interface=="slime.core") part.normal=slime_panel->normal;
            map_machine->boot_inventory(inventory_parts);
            if (!restore_inventory_custody()) {
                for (const auto& product:map_machine->saved_socketed_cards(folder)) {
                    const auto item=inventory_parts.size();
                    map_machine->stage_saved_card(product);
                    refresh_programmed_pickup();
                    map_machine->restore_saved_card_slot(item);
                }
            }
            for (const auto& product:map_machine->default_structure_cards(folder)) {
                const auto item=inventory_parts.size();
                map_machine->stage_saved_card(product);
                refresh_programmed_pickup();
                map_machine->restore_saved_card_slot(item);
            }
            load_portable_items();
            restore_construction();
            sync_shoring();
            sync_inventory_poses();
            step_weather(.25);
        }
        map_machine->apply_initial_table_modes();
    } else {
        for (const auto& part : inventory_parts) if (!part.output_producer.empty()) {
            auto& pose = state.poses.at(part.pose);
            pose[13] = 1024.f;
            for (auto& box : state.colliders) if (box.pose == part.pose) box.update(pose);
        }
    }
}

Scene::~Scene() = default;

void Scene::set_safety_mode(bool enabled) {
    if (enabled == safety || (!enabled && !paused_machines)) return;
    release_face_control();
    end_map_dial_drag();
    if (enabled) {
        resume_walk_board = machine_walking();
        if (resume_walk_board) local_walk = map_machine->release_walk();
        paused_machines = std::move(map_machine);
        local_walk->apply({WalkOperation::stop});
    } else {
        const auto position = local_walk->position;
        const auto height = local_walk->height();
        paused_machines->sync_player(position,height);
        if (resume_walk_board) paused_machines->resume_walk(std::move(local_walk));
        map_machine = std::move(paused_machines);
    }
    safety = enabled;
}

const std::vector<Light>& Scene::light_sources(std::size_t limit) const {
    if (lights.size() <= limit) return lights;
    if (!grouped_lights.empty() && grouped_lights.size() <= limit) return grouped_lights;
    throw std::runtime_error("Studio has " + std::to_string(lights.size()) + " light sources and " +
        std::to_string(grouped_lights.size()) + " after consolidating declared groups. Available slots: " +
        std::to_string(limit));
}

void Scene::settle_house_power() {
    if (!map_machine) return;
    for (int turn=0;turn<600 && !house_power.settled();++turn) {
        map_machine->idle(1./120.);
        map_machine->take_house_power();
    }
    if (!house_power.settled()) throw std::runtime_error("The house power machine did not apply its orders");
}

bool Scene::step_house_power(double) {
    // The house power machine runs on the house's own ticks. Here the shell only hands it what it samples (rack
    // cords, transformer work, the generator card) and takes its newest state off its port to show.
    if (!house_power.booted() || !map_machine) return false;
    bool dirty=false;
    map_machine->sample_house_power();
    if (map_machine->has_generator_card()) {
        // Request now, read later: the card ran on the house's last tick; this frame's request rides the next.
        const auto card=map_machine->generator_reading();
        house_power.take_generator({card.rpm,card.crank_angle_deg,card.phase_v,card.line_v,card.frequency_hz,
                                    card.output_w,card.fuel_frac,card.running});
        map_machine->request_generator(house_power.generator_start(),house_power.read("gen_demand_w"));
    }
    const bool power_tick=map_machine->take_house_power();
    map_machine->take_energy();
    if (generator_pose && generator_pose->angle!=house_power.crank_angle()) {
        auto& engine=*generator_pose;
        engine.angle=house_power.crank_angle();
        const auto shaft=rigid(engine.axis,engine.angle*std::numbers::pi/180.,engine.origin,engine.origin);
        if (local_walk) local_walk->poses.at(engine.pose)=shaft;
        else map_machine->set_inventory_pose(engine.pose,shaft);
        const auto delta=walking().position-engine.origin;
        dirty=dot(delta,delta)<25.;
    }
    if (!power_tick) return dirty;
    for (auto* rows : {&lights,&grouped_lights})
        for (auto& light:*rows) {
            const auto level=house_power.light_level(light.group);
            if (light.intensity_gain!=level) {
                light.intensity_gain=level;
                dirty=true;
            }
        }
    return dirty;
}

void WalkWorld::load_physics(const std::filesystem::path& file, const std::string& entry) {
    const auto path = file.u8string();
    library.reset(SDL_LoadObject(reinterpret_cast<const char*>(path.c_str())));
    if (!library) throw std::runtime_error(SDL_GetError());
    physics = reinterpret_cast<PhysicsLaw>(SDL_LoadFunction(library.get(), entry.c_str()));
    if (!physics) throw std::runtime_error(SDL_GetError());
}

const WalkWorld& Scene::walking() const {
    return local_walk ? *local_walk : map_machine->walking();
}

ViewPose Scene::view_pose() const {
    if (!local_walk && map_machine && map_machine->event_view_pose()) return *map_machine->event_view_pose();
    return {walking().eye(),walking().heading()};
}

Point2 MapMonitor::pixel(const Vec& feet) const {
    const auto level = std::min_element(levels.begin(), levels.end(), [&](const Level& a, const Level& b) {
        return std::abs(a.height-feet[1]) < std::abs(b.height-feet[1]);
    });
    return {feet[0]*level->scale+level->x, feet[2]*level->scale+level->y};
}

Point2 MapMonitor::player_pixel(const WalkWorld& world) const {
    return pixel(world.position - Vec{0, world.height(), 0});
}

std::vector<Point2> MapMonitor::markers(const std::vector<Vec>& feet) const {
    std::vector<Point2> points;
    for (const auto& position : feet) {
        const auto origin = pixel(position);
        const auto free = [&](const Point2& point) {
            return std::none_of(points.begin(), points.end(), [&](const Point2& peer) {
                return std::hypot(point[0]-peer[0], point[1]-peer[1]) < 17.;
            });
        };
        Point2 marker = origin;
        for (int ring = 1; !free(marker) && ring <= 6; ++ring) {
            for (int i = 0; i < 8; ++i) {
                const double phi = i * std::numbers::pi/4;
                const Point2 candidate{origin[0]+18*ring*std::cos(phi), origin[1]+18*ring*std::sin(phi)};
                if (free(candidate)) { marker = candidate; break; }
            }
        }
        points.push_back(marker);
    }
    return points;
}

MapMonitor::View MapMonitor::view(MapDisplaySettings settings, const std::optional<Vec>& selected) const {
    std::array<double, 4> bounds{0., 0., double(width), double(height)};
    int floor = settings.floor;
    if (settings.follow && selected) {
        const auto closest = std::min_element(levels.begin(), levels.end(), [&](const Level& a, const Level& b) {
            return std::abs(a.height-(*selected)[1]) < std::abs(b.height-(*selected)[1]);
        });
        floor = int(closest-levels.begin());
    }
    if (floor >= 0 && std::size_t(floor) < levels.size() && levels[floor].tile[2] > 0) bounds = levels[floor].tile;
    Point2 aim{bounds[0]+bounds[2]/2, bounds[1]+bounds[3]/2};
    const double zoom = std::exp2(settings.zoom*.5);
    const bool follow = settings.follow && selected.has_value();
    if (follow) aim = pixel(*selected);
    double span_x = bounds[2]/zoom, span_y = bounds[3]/zoom;
    if (follow) {
        span_x *= .47;
        span_y = std::min(span_y*.47, span_x * height/width);
    } else {
        aim[0] += settings.pan_x * span_x/8;
        aim[1] += settings.pan_y * span_y/8;
    }
    const double x = std::clamp(aim[0]-span_x/2, bounds[0], bounds[0]+(bounds[2]-span_x));
    const double y = std::clamp(aim[1]-span_y/2, bounds[1], bounds[1]+(bounds[3]-span_y));
    const double aspect = (span_x/span_y) / (double(width)/height);
    return {{x, y, span_x, span_y}, {std::min(1., aspect), std::min(1., 1./aspect)}};
}

std::optional<Point2> MapMonitor::touched_pixel(const Vec& eye, const Vec& heading, const View& view) const {
    const double approach = dot(heading, normal);
    if (approach >= -.07) return std::nullopt;
    const double distance = dot(center-eye, normal)/approach;
    if (distance < .02 || distance > 1.35) return std::nullopt;
    const auto hit = eye + heading*distance - center;
    const Point2 uv{.5 + dot(hit, right)/view.inset[0], .5 - dot(hit, up)/view.inset[1]};
    if (uv[0] < 0 || uv[0] > 1 || uv[1] < 0 || uv[1] > 1) return std::nullopt;
    return Point2{view.crop[0] + uv[0]*view.crop[2], view.crop[1] + uv[1]*view.crop[3]};
}

std::optional<MapConsoleAction> MapMonitor::aimed_action(const Vec& eye, const Vec& heading, int wheel,
                                                        bool include_roster) const {
    const double approach = dot(heading, normal);
    if (approach >= -.07) return std::nullopt;
    const auto offset = [&](const Vec& target) -> std::optional<Vec> {
        const double distance = dot(target-eye, normal) / approach;
        if (distance < .02 || distance > 1.35) return std::nullopt;
        return eye + heading*distance - target;
    };
    for (const auto& control : controls) {
        const bool dial = control.action == MapConsoleAction::seek || control.action == MapConsoleAction::floor ||
                          control.action == MapConsoleAction::zoom;
        if (control.action != MapConsoleAction::follow && dial != (wheel != 0)) continue;
        if (const auto hit = offset(control.center); hit &&
            std::abs(dot(*hit, unit(right))) <= control.half[0] &&
            std::abs(dot(*hit, unit(up))) <= control.half[1]) return control.action;
    }
    if (wheel && roster && include_roster) {
        if (const auto hit = offset(roster->center); hit &&
            std::abs(dot(*hit, roster->right)) <= .5 && std::abs(dot(*hit, roster->up)) <= .5)
            return MapConsoleAction::seek;
    }
    return std::nullopt;
}

int Scene::send(WalkCommand command,bool route_receiver,std::function<void(int)> then) {
    if (!local_walk) {
        const auto previous = walking().position;
        try {
            if (const auto result = map_machine->walk(command,route_receiver,then)) {
                const auto& walk = walking();
                if (std::all_of(walk.position.begin(),walk.position.end(),[](double value) { return std::isfinite(value); }) &&
                    std::isfinite(walk.yaw) && std::isfinite(walk.pitch)) {
                    walk_recovery = false;
                    return *result;
                }
                throw std::runtime_error("Walk / Collide returned an invalid pose");
            }
            if (!walk_recovery)
                std::fputs("SDL walk recovery: Walk / Collide did not complete its command\n",stderr);
        } catch (const std::exception& error) {
            if (!walk_recovery) std::fprintf(stderr,"SDL walk recovery: %s\n",error.what());
        }
        local_walk = map_machine->release_walk();
        if (!local_walk) throw std::runtime_error("Walk / Collide lost its world state");
        local_walk->position = previous;
        local_walk->geometry_override.clear();
        local_walk->geometry_override_revision = 0;
        if (!std::isfinite(local_walk->yaw) || !std::isfinite(local_walk->pitch)) local_walk->apply({WalkOperation::reset});
        walk_recovery = true;
    }
    const int result = local_walk->apply(command);
    if (then) then(result);
    if (map_machine && !walk_recovery && command.operation == WalkOperation::walk)
        map_machine->observe(local_walk->position, local_walk->height(), command.parameters[0]);
    return result;
}

void Scene::retry_machine_walk() {
    if (!walk_recovery || !map_machine || !local_walk) return;
    map_machine->resume_walk(std::move(local_walk));
}

void Scene::reset() {
    if (map_machine && map_machine->player_frozen()) return;
    WalkCommand command{WalkOperation::reset};
    if (map_machine && map_machine->blueprint()) {
        for (const auto& point : map_machine->blueprint()->spawns()) if (point.local) {
            const auto spawn = safe_spawn(walking(), point.eye, authored_eye_height);
            command = {WalkOperation::spawn, {spawn[0], spawn[1], spawn[2]}};
        }
    }
    send(command);
    if (map_machine) {
        map_machine->reset();
        map_machine->sync_player(walking().position, WalkWorld::eye_height);
    }
}

void Scene::look(double x, double y) {
    if (x || y) send({WalkOperation::look, {x, y}});
}

Vec Scene::heading() const { return walking().heading(); }

void Scene::use() { send({WalkOperation::use}); }

const Door* Scene::use_and_wait() {
    std::optional<int> index;
    send({WalkOperation::use},true,[&index](int result) { index = result; });
    if (!index) move_doors(1./120.);
    return !index || *index < 0 ? nullptr : &walking().doors.at(static_cast<std::size_t>(*index));
}

bool WalkWorld::turn_vane(double heading_deg) {
    if (vane_pose<=0 || std::size_t(vane_pose)>=poses.size() || heading_deg==vane_heading) return false;
    vane_heading=heading_deg;
    // North at heading h lies at (sin h, 0, cos h): turning +z toward +x about +y by the change in heading.
    poses[std::size_t(vane_pose)]=rigid({0.,1.,0.},(heading_deg-vane_built_heading)*std::numbers::pi/180.,
                                        vane_pivot,vane_pivot);
    ++motion_revision;
    return true;
}

bool Scene::move_doors(double dt) {
    // Walk / Collide moves the doors and curtains in its own tick. Until the house runs on its own clock the shell
    // still steps it here, once a frame; with the walker lost, the shell's local walker moves them itself.
    if (local_walk) local_walk->move_doors(dt);
    else if (map_machine) map_machine->frame(dt);
    bool moved = walking().motion_revision != seen_motion_revision;
    seen_motion_revision = walking().motion_revision;
    const auto& curtains = walking().curtains;
    for (std::size_t i=0; i<curtain_meshes.size(); ++i) {
        auto& mesh = curtain_meshes[i];
        const int sample = curtains[i].sample();
        const auto& curtain = curtains[i];
        if (!curtain.positions.empty()) {
            if (mesh.live_revision == curtain.live_revision) continue;
            mesh.live_revision = curtain.live_revision;
            moved = true;
            const auto nodes = curtain.nodes_per_leaf*2;
            std::vector<Vec> points(nodes), normals(nodes);
            for (std::size_t v=0; v<nodes; ++v) {
                const auto index = (v/curtain.nodes_per_leaf*256+v%curtain.nodes_per_leaf)*3;
                std::copy_n(curtain.positions.begin()+index,3,points[v].begin());
            }
            for (std::size_t f=0; f<curtain.faces.size(); f+=3) {
                const auto a=curtain.faces[f], b=curtain.faces[f+1], c=curtain.faces[f+2];
                const auto n = cross(points[b]-points[a],points[c]-points[a]);
                for (auto v : {a,b,c}) normals[v] = normals[v]+n;
            }
            for (auto& n : normals) n = unit(n);
            mesh.vertices.clear();
            mesh.vertices.reserve(mesh.capacity*6);
            const auto append = [&](std::uint32_t v,double face) {
                const auto n = normals[v]*face;
                const auto p = points[v]+n*.0004;
                mesh.vertices.insert(mesh.vertices.end(),p.begin(),p.end());
                mesh.vertices.insert(mesh.vertices.end(),n.begin(),n.end());
            };
            for (auto v : curtain.faces) append(v,1.);
            for (std::size_t f=0; f<curtain.faces.size(); f+=3)
                for (int j : {2,1,0}) append(curtain.faces[f+j],-1.);
            mesh.revision = "live-"+std::to_string(mesh.live_revision);
            mesh.sample = -1;
            continue;
        }
        mesh.live_revision = 0;
        if (mesh.sample == sample) continue;
        moved = true;
        mesh.sample = sample;
        const auto vertices = std::span(mesh.frames).subspan(std::size_t(sample)*mesh.capacity*6,mesh.capacity*6);
        mesh.vertices.assign(vertices.begin(),vertices.end());
        mesh.revision = std::to_string(sample);
    }
    refresh_fabricator_pickup();
    refresh_print_pickup();
    refresh_programmed_pickup();
    if (!map_machine || inventory_output_revision == map_machine->output_revision()) return moved;
    inventory_output_revision = map_machine->output_revision();
    sync_inventory_poses();
    return true;
}

void Scene::walk(double dt, double forward, double strafe, bool sprint, bool jump, WalkStance stance) {
    if (map_machine && map_machine->player_frozen()) return;
    const int posture = stance == WalkStance::crouch ? 4 : stance == WalkStance::bend ? 8 : 0;
    send({WalkOperation::walk, {dt, forward, strafe, double((sprint ? 1 : 0) + (jump ? 2 : 0) + posture)}});
}

bool Scene::use_map_console(int wheel) {
    if (!monitor || !map_machine) return false;
    const auto action = monitor->aimed_action(walking().eye(), heading(), wheel);
    if (!action) return false;
    if (map_machine->console_action(*action, wheel) && *action == MapConsoleAction::freeze &&
        map_machine->player_frozen()) stop();
    return true;
}

bool Scene::begin_map_dial_drag() {
    end_map_dial_drag();
    if (!monitor || !map_machine) return false;
    const auto action = monitor->aimed_action(walking().eye(),heading(),1,false);
    if (!action || *action == MapConsoleAction::follow) return false;
    held_map_dial = action;
    return true;
}

bool Scene::drag_map_dial(double relative_y) {
    if (!held_map_dial) return false;
    constexpr double detent = 6.;
    map_drag_distance -= relative_y;
    const auto steps = static_cast<int>(map_drag_distance/detent);
    if (steps) {
        map_drag_distance -= steps*detent;
        map_machine->console_action(*held_map_dial,steps);
    }
    return true;
}

void Scene::end_map_dial_drag() {
    held_map_dial.reset();
    map_drag_distance = 0.;
}

bool Scene::use_blueprint() {
    if (!projection || !map_machine || !map_machine->blueprint()) return false;
    const auto forward = heading();
    const double approach = dot(forward, projection->normal);
    if (approach >= -.07) return false;
    for (const auto& button : projection->controls) {
        const auto ray = walking().eye();
        const double distance = dot(button.center-ray, projection->normal)/approach;
        if (distance < .02 || distance > 1.65) continue;
        const auto offset = ray+forward*distance-button.center;
        if (std::abs(dot(offset, unit(projection->right))) > button.half[0] ||
            std::abs(dot(offset, unit(projection->up))) > button.half[1]) continue;
        map_machine->blueprint()->control(button.command);
        return true;
    }
    return false;
}

bool Scene::dispatch_control(const FaceControl& control, int steps) {
    if (!face_control_available(control)) return false;
    const bool geometry_detail = (control.machine == "geometry" && control.action == "detail") ||
        (control.machine == "nodus.studio.geometry.filter" && control.action == "mesh_detail");
    if (paused_machines) {
        if (control.is_phong())
            return paused_machines->phong_control(control.action,steps);
        if (control.machine == "joystick")
            return paused_machines->joystick_control(control.action,steps);
        if (control.machine == "nodus.studio.light" &&
            (control.action == "light_limit" || control.action == "exposure_limit"))
            return paused_machines->light_control(control.action,steps);
        if (geometry_detail && paused_machines->views()) {
            paused_machines->views()->adjust_detail(steps);
            return true;
        }
    }
    if (!map_machine) return false;
    if (control.machine == "nodus.studio.vcr") {
        const auto* matrix=map_machine->video_matrix();
        return matrix && matrix->recorder() && matrix->recorder()->control(control.action,steps);
    }
    if (control.machine=="nodus.studio.dt.panel" && !map_machine->dt_local_clock()) return false;
    if (control.machine=="nodus.studio.slime.panel" || control.machine=="nodus.studio.dt.panel")
        return map_machine->slime_control(control.action,steps);
    if (control.machine=="nodus.studio.video.dt_matrix" && map_machine->dt_video_matrix())
        return map_machine->dt_video_matrix()->select(VideoMatrix::shell_sink,steps);
    if (control.machine == "nodus.studio.video.matrix" && map_machine->video_matrix()) {
        const auto sink = control.action == "shell_source" ? VideoMatrix::shell_sink :
            control.action == "tv_source" ? VideoMatrix::tv_sink : VideoMatrix::projector_sink;
        return map_machine->video_matrix()->select(sink,steps);
    }
    if (!steps && control.action == "go" && map_machine->programmer_owner(control.owner)) {
        map_machine->program_notebook(inventory_feedback);
        return true;
    }
    if (control.machine == "fab_chips:sheet_cycle" || control.machine == "fab_chips:sheet_cutter_cycle" ||
        control.machine == "fab_chips:printer_cycle")
        return !steps && map_machine->sheet_control(control.owner,control.action,inventory_feedback);
    if (control.machine == "crt_tone_source.oscillator")
        return map_machine->tone_control(control.owner,control.action,steps);
    if (control.machine.starts_with("hot_light_rows.row_request('dimmer_row',"))
        return map_machine->dimmer_control(control.owner,control.action,steps);
    if (control.machine == "nodus.studio.light.panel" ||
        (control.machine == "light" && control.owner.ends_with("/light-panel")))
        return map_machine->light_panel_control(control.action,steps);
    if (control.machine == "light" || control.machine == "nodus.studio.light")
        return map_machine->light_control(control.action, steps);
    if (control.is_phong())
        return map_machine->phong_control(control.action, steps);
    if (control.machine == "joystick")
        return map_machine->joystick_control(control.action, steps);
    if (control.machine == "hdr" || control.machine == "nodus.studio.hdr")
        return map_machine->hdr_control(control.action, steps);
    if (control.machine == "nodus.studio.geometry.camera" && map_machine->views())
        return map_machine->views()->adjust_camera(control.action,steps);
    if (control.machine == "nodus.studio.camera.head" && map_machine->views())
        return map_machine->views()->select_camera_head(control.owner);
    if (geometry_detail && map_machine->views()) {
        map_machine->views()->adjust_detail(steps);
        return true;
    }
    if (control.machine == "nodus.studio.geometry.filter" && control.action == "sampled_visibility" &&
        map_machine->views())
        return map_machine->views()->adjust_sampled_visibility(steps);
    if (control.machine == "blueprint" && map_machine->blueprint()) {
        if (steps) return false;
        static const std::map<std::string, int> actions{
            {"map",1}, {"reference",2}, {"previous",3}, {"next",4}, {"publish",5}, {"wall",6}};
        map_machine->blueprint()->control(actions.at(control.action));
        return true;
    }
    if (control.machine == "nodus.studio.map_console") {
        if (map_machine->console_panel_input(control.action,steps) && map_machine->player_frozen()) stop();
        return true;
    }
    if (control.machine == "divider") {
        // Every track the dimmers drive shares one level: a click runs it fully
        // open or shut, each detent moves it a twenty-second of its travel.
        const auto& tracks = walking().curtains;
        const auto first = std::ranges::find(tracks,control.action,&Curtain::dial_owner);
        if (first == tracks.end()) return false;
        const double level = steps ? std::clamp(first->level+steps/22.,0.,1.) : first->level < .5 ? 1. : 0.;
        send({WalkOperation::dial,{static_cast<double>(first-tracks.begin()),level}});
        return true;
    }
    if (control.machine != "map") return false;
    static const std::map<std::string, MapConsoleAction> actions{
        {"seek",MapConsoleAction::seek}, {"freeze",MapConsoleAction::freeze}, {"mute",MapConsoleAction::mute},
        {"ban",MapConsoleAction::ban}, {"teleport",MapConsoleAction::teleport}, {"floor",MapConsoleAction::floor},
        {"follow",MapConsoleAction::follow}, {"zoom",MapConsoleAction::zoom}, {"pan_left",MapConsoleAction::pan_left},
        {"pan_right",MapConsoleAction::pan_right}, {"pan_up",MapConsoleAction::pan_up}, {"pan_down",MapConsoleAction::pan_down}};
    if (map_machine->console_action(actions.at(control.action),steps) && map_machine->player_frozen()) stop();
    return true;
}

const FaceControl* Scene::aimed_face_control() const {
    const auto eye = walking().eye(), forward = heading();
    const FaceControl* nearest{};
    double distance = 1.65;
    for (const auto& door : walking().doors)
        if (const auto hit = door.cabinet_hit(eye,forward,walking().poses.at(door.pose)))
            distance = std::min(distance,*hit);
    for (const auto& control : face_controls) {
        if (!face_control_available(control)) continue;
        const auto center = point(walking().poses.at(control.pose),control.center);
        const double toward = dot(forward,control.normal);
        if (toward >= -.07) continue;
        const double hit = dot(center-eye,control.normal)/toward;
        if (hit < .02 || hit >= distance) continue;
        const auto offset = eye+forward*hit-center;
        if (std::abs(dot(offset,control.right)) > control.half[0] ||
            std::abs(dot(offset,control.up)) > control.half[1]) continue;
        nearest = &control;
        distance = hit;
    }
    return nearest;
}

bool Scene::face_control_available(const FaceControl& control) const {
    if (!control.required_part) return true;
    if (!map_machine) return false;
    const auto& part = inventory_parts.at(*control.required_part);
    const auto& mount = *part.knob_mount;
    const auto& plate = *inventory_parts.at(mount.plate).mount_variant;
    const auto installed = map_machine->installed_panel_boards();
    return installed[*control.required_part] && installed[mount.board] && installed[mount.plate] == plate.plate+1;
}

const RackBinder* Scene::aimed_rack_binder() const {
    const auto eye = walking().eye(), facing = heading();
    const RackBinder* nearest{};
    double range = 1.65;
    for (const auto& binder : rack_binders) {
        const auto& pose = walking().poses.at(binder.pose);
        const auto normal = direction(pose,binder.normal);
        const auto toward = dot(facing,normal);
        if (toward >= -.07) continue;
        const auto center = point(pose,binder.center);
        const double hit = dot(center-eye,normal)/toward;
        if (hit <= .02 || hit >= range) continue;
        const auto offset = eye+facing*hit-center;
        if (std::abs(dot(offset,direction(pose,binder.right))) > binder.half[0] ||
            std::abs(dot(offset,direction(pose,binder.up))) > binder.half[1]) continue;
        nearest = &binder;
        range = hit;
    }
    return nearest;
}

const MapMachine* Scene::inventory_machine() const {
    return map_machine ? map_machine.get() : paused_machines.get();
}

MapMachine* Scene::inventory_machine() {
    return map_machine ? map_machine.get() : paused_machines.get();
}

bool Scene::case_booklet_open(std::size_t index) const {
    const auto* map = inventory_machine();
    const auto& cover = inventory_parts.at(index);
    if (!map || !cover.booklet || map->bench_inventory_part() != cover.bench_parent || !cover.bench_parent)
        return false;
    const auto installed = map->installed_panel_boards();
    return index < installed.size() && !installed[index];
}

static bool inventory_ray_blocked(const WalkWorld& world,const Vec& eye,const Vec& forward,double distance,
                                  int target_pose = -1) {
    for (const auto& box : world.colliders) {
        // A cable's boot and terminal can enclose its grip on the same pose.
        if (box.pose == target_pose) continue;
        double enter = .02, leave = distance - .006;
        const auto& pose = world.poses.at(box.pose);
        const auto from = eye - point(pose,box.center);
        for (int i = 0; i < 3 && enter <= leave; ++i) {
            const auto axis = direction(pose,box.axes[i]);
            const auto speed = dot(forward,axis), offset = dot(from,axis);
            const auto extent=box.radius[i]*dot(axis,axis);
            if (std::abs(speed) < 1e-8) {
                if (std::abs(offset) > extent) leave = -1.;
            } else {
                const auto a = (-extent-offset)/speed, b = (extent-offset)/speed;
                enter = std::max(enter,std::min(a,b));
                leave = std::min(leave,std::max(a,b));
            }
        }
        if (enter <= leave) return true;
    }
    return false;
}

std::optional<std::size_t> Scene::aimed_inventory_part() const {
    if (!map_machine) return {};
    const auto owners = map_machine->inventory_owners();
    const auto installed = map_machine->installed_panel_boards();
    const auto bench = map_machine->bench_inventory_part();
    const auto selected = map_machine->inventory_selection();
    const auto equipped = selected ? map_machine->inventory_slots()[selected-1] : 0;
    const auto& world = walking();
    const auto eye = world.eye(), forward = heading();
    double range = 1.65;
    for (const auto& door : world.doors)
        if (const auto hit = door.cabinet_hit(eye,forward,world.poses.at(door.pose)))
            range = std::min(range,*hit);
    std::optional<std::size_t> candidate, chassis;
    double item_distance = range, chassis_distance = range;
    double item_miss = std::numeric_limits<double>::infinity();
    const auto consider_grip = [&](std::size_t i,const Vec& center,const Vec& normal,double radius) {
        if (!inventory_parts[i].tool && !inventory_parts[i].portable_bounds && dot(normal,normal)>0. && dot(forward,normal) >= -.12) return;
        const auto offset = center-eye;
        const auto distance = dot(offset,forward);
        if (distance < .02 || distance >= range || distance > item_distance+.025) return;
        const auto miss = offset-forward*distance;
        const auto error = dot(miss,miss)/(radius*radius);
        if (error > 1. || (distance >= item_distance-.025 && error >= item_miss) ||
            inventory_ray_blocked(world,eye,forward,distance,
                inventory_parts[i].override_socket && installed[i] ? inventory_parts.at(installed[i]-1).pose :
                inventory_parts[i].pose)) return;
        candidate = i;
        item_distance = distance;
        item_miss = error;
    };
    for (std::size_t i = 0; i < owners.size(); ++i) {
        const auto& part = inventory_parts[i];
        if ((part.output_item && (!part.workpiece || bench != i)) || (part.panel_cover && installed[*part.panel_cover]) ||
            (part.override_card && std::find(installed.begin(),installed.end(),i+1) != installed.end())) continue;
        if (part.programmer_socket && !map_machine->programmed_chip_in_socket(part.programmer_socket)) continue;
        if (part.bench_parent && (bench != part.bench_parent || !inventory_workbench)) continue;
        if (owners[i] && !part.panel_cover && !part.cover) {
            if (!map_machine->inventory_carried_here(i)) continue;
            if (part.chassis) {
                if (equipped != i+1) continue;
            } else if (!part.bench_parent && part.rack_mounts.empty()) continue;
            if (part.requires_tool && (!equipped || !inventory_parts[equipped-1].tool)) continue;
            if (std::any_of(part.rack_mounts.begin(),part.rack_mounts.end(),
                            [&](std::size_t mount) { return owners[mount] || bench == mount; })) continue;
        }
        if (const auto* route = active_harness(part)) {
            for (const auto& grip : route->grips) consider_grip(i,grip.center,grip.normal,grip.radius);
            continue;
        }
        for (const auto& grip : part.grips)
            consider_grip(i,owners[i] ? grip.center : point(world.poses.at(part.pose),grip.center),
                          grip.normal,grip.radius);
        const double facing = dot(forward,part.normal);
        if (!part.tool && !part.portable_bounds && dot(part.normal,part.normal)>0. && facing >= -.12) continue;
        auto center = part.bench_parent
            ? part.center + (*inventory_workbench - inventory_parts[*part.bench_parent].rest_origin)
            : (owners[i] || !part.chip_board.empty()) ? part.center : point(world.poses.at(part.pose),part.center);
        if (const auto& mount = part.knob_mount) {
            if (mount->fitting) center = point(world.poses.at(mount->fitting),part.center);
            const auto cap = installed[i];
            if (cap && cap != i+1) center = center+part.normal*mount->extension;
        }
        if (!part.chassis) {
            const auto& bounds=part.portable_bounds;
            if (bounds) {
                const auto mid=((*bounds)[0]+(*bounds)[1])*.5;
                const auto half=((*bounds)[1]-(*bounds)[0])*.5;
                consider_grip(i,point(world.poses.at(part.pose),mid),part.normal,
                              std::clamp(std::sqrt(dot(half,half)),part.radius,.85));
            } else consider_grip(i,center,part.normal,part.radius);
            continue;
        }
        const auto offset = center-eye;
        const double distance = dot(offset,part.normal)/facing;
        if (distance < .02 || distance >= range) continue;
        const auto miss = offset - forward*distance;
        const auto right = unit(cross({0.,1.,0.},part.normal));
        const auto up = cross(part.normal,right);
        if (std::abs(dot(miss,right)) > part.chassis_half[0] ||
            std::abs(dot(miss,up)) > part.chassis_half[1]) continue;
        if (distance < chassis_distance && !inventory_ray_blocked(world,eye,forward,distance)) {
            chassis = i;
            chassis_distance = distance;
        }
    }
    // Screws and plugs laid against the face take precedence over the broad chassis target.
    return candidate && item_distance <= chassis_distance+.018 ? candidate : chassis;
}

const InventoryPart* Scene::aimed_case_booklet() const {
    if (auto index=aimed_inventory_part();index && !inventory_parts[*index].open_schedule.empty() &&
        aimed_learning().empty()) return &inventory_parts[*index];
    const auto& world = walking();
    const auto eye = world.eye(), facing = heading();
    for (std::size_t i=0; i<inventory_parts.size(); ++i) {
        if (!case_booklet_open(i)) continue;
        const auto& part = inventory_parts[i];
        const auto& book = *part.booklet;
        const auto& pose = world.poses.at(book.pose);
        const auto normal = direction(pose,book.normal);
        const auto toward = dot(facing,normal);
        if (toward >= -.07) continue;
        const auto center = point(pose,book.center);
        const auto hit = dot(center-eye,normal)/toward;
        if (hit <= .02 || hit >= 1.65 || inventory_ray_blocked(world,eye,facing,hit,book.pose)) continue;
        const auto delta = eye+facing*hit-center;
        if (std::abs(dot(delta,direction(pose,book.right))) <= book.half[0] &&
            std::abs(dot(delta,direction(pose,book.up))) <= book.half[1]) return &part;
    }
    return nullptr;
}

const InventoryPart::HarnessVariant* Scene::active_harness(const InventoryPart& lead) const {
    if (lead.harness_variants.empty()) return nullptr;
    const auto installed = map_machine->installed_panel_boards();
    for (const auto& route : lead.harness_variants) {
        if (std::all_of(route.plates.begin(),route.plates.end(),[&](const auto& match) {
                const auto [plate,revised] = match;
                const auto& option = inventory_parts[plate].mount_variant;
                return installed[plate] && (installed[plate] == option->plate+1) == revised;
            })) return &route;
    }
    return nullptr;
}

bool Scene::aimed_fabricator_output() const {
    const auto aimed = aimed_inventory_part();
    if (!aimed || !inventory_parts[*aimed].output_bin) return false;
    const auto held = map_machine->inventory_owners();
    const auto& mounts = inventory_parts[*aimed].release;
    return !held[*aimed] && (mounts.empty() ||
        std::any_of(mounts.begin(),mounts.end(),[&](auto item) { return !held[item]; }));
}

bool Scene::take_fabricator_output(std::size_t index) {
    if (index >= inventory_parts.size() || !inventory_parts[index].output_item ||
        !aimed_fabricator_output() || inventory_parts[index].pickup_bin != aimed_inventory_part()) return false;
    if (map_machine->collect_fabricator_output(index) != 1) return false;
    sync_inventory_poses();
    inventory_feedback = "Picked up " + inventory_parts[index].label;
    return true;
}

void Scene::refresh_fabricator_pickup() {
    if (!map_machine) return;
    const auto offer = map_machine->next_fabricator_pickup();
    if (!offer) return;
    const auto bin = std::find_if(inventory_parts.begin(),inventory_parts.end(),[](const InventoryPart& item) {
        return item.output_bin && item.chassis;
    });
    if (bin == inventory_parts.end()) throw std::runtime_error("The Fabricator has no placed output drawer");
    if (!offer->identity.starts_with("fabricator/output/") || offer->name.empty() || offer->revision.size() != 64 ||
        offer->revision.find_first_not_of("0123456789abcdef") != std::string::npos)
        throw std::runtime_error("Invalid Fabricator workpiece identity or revision");
    if (const auto found=std::ranges::find(inventory_parts,offer->identity,&InventoryPart::identity);
        found!=inventory_parts.end()) {
        map_machine->reattach_restored_fabricator_pickup(*offer,std::size_t(found-inventory_parts.begin()));
        return;
    }
    InventoryPart part;
    part.identity = offer->identity;
    part.label = offer->name;
    part.fabrication_key = offer->revision;
    if (const auto* drive = std::getenv("NODUS_PROGRAMMER_DISK"))
        part.image_mesh = std::filesystem::u8path(drive)/"workbench"/"inventory"/(offer->revision+".pim");
    part.pose = -1;
    part.output_item = true;
    part.pickup_bin = static_cast<std::size_t>(bin-inventory_parts.begin());
    inventory_parts.reserve(inventory_parts.size()+1);
    map_machine->register_fabricator_pickup(*offer,inventory_parts.size());
    inventory_parts.push_back(std::move(part));
}

void Scene::refresh_print_pickup() {
    if (!map_machine) return;
    while (const auto offer = map_machine->next_print_pickup()) {
        const auto& profile = inventory_parts.at(offer->part);
        InventoryPart part;
        auto serial=offer->serial;
        const auto prefix=profile.identity+"/print/";
        do {
            part.identity=prefix+std::to_string(serial++);
        } while (std::ranges::find(inventory_parts,part.identity,&InventoryPart::identity)!=inventory_parts.end());
        part.label = profile.label;
        part.pose = -1;
        part.output_item = true;
        part.pickup_bin = profile.pickup_bin;
        part.fabrication_key = profile.fabrication_key;
        part.image_mesh = profile.image_mesh;
        if (const auto* drive = std::getenv("NODUS_PROGRAMMER_DISK"); drive && part.fabrication_key.size() == 64) {
            const auto mesh = std::filesystem::u8path(drive)/"workbench"/"inventory"/(part.fabrication_key+".pim");
            if (std::filesystem::is_regular_file(mesh)) part.image_mesh = mesh;
        }
        part.printed_from = offer->part;
        inventory_parts.reserve(inventory_parts.size()+1);
        map_machine->register_print_pickup(*offer,inventory_parts.size(),part.fabrication_key);
        inventory_parts.push_back(std::move(part));
    }
}

void Scene::refresh_programmed_pickup() {
    if (!map_machine) return;
    const auto& offer = map_machine->next_programmed_pickup();
    if (!offer) return;
    const auto& profile = inventory_parts.at(offer->part);
    InventoryPart part;
    part.identity = profile.identity + (offer->factory ? "/factory/"+offer->board : "/job/"+std::to_string(offer->job));
    part.label = offer->label.ends_with(" chip") ? offer->label : offer->label + " chip";
    part.pose = -1;
    part.output_item = true;
    part.pickup_bin = profile.pickup_bin;
    part.image_mesh = profile.image_mesh;
    inventory_parts.reserve(inventory_parts.size()+1);
    map_machine->register_programmed_pickup(inventory_parts.size());
    inventory_parts.push_back(std::move(part));
}

static void orient_sheet(std::vector<float>& vertices,const std::array<Vec,3>& axes) {
    for (std::size_t i = 0; i < vertices.size(); i += 3) {
        const Vec in{vertices[i],vertices[i+1],vertices[i+2]};
        for (int axis = 0; axis < 3; ++axis)
            vertices[i+axis] = float(in[0]*axes[0][axis]+in[1]*axes[1][axis]+in[2]*axes[2][axis]);
    }
}

void Scene::prepare_panel_order(std::string_view machine, const PanelOffsets& offsets,
                                std::function<void(const std::string&)> then) {
    // The server answers on a later frame tick; the prepared sheet order is only valid once it has replied.
    map_machine->prepare_panel_order(machine,offsets,[this,offsets,then=std::move(then)](const std::string& reply) {
        std::string result;
        try { result = stage_prepared_panel_order(reply,offsets); }
        catch (const std::exception& error) { result = error.what(); }
        if (then) then(result);
    });
}

std::string Scene::stage_prepared_panel_order(std::string feedback, const PanelOffsets& offsets) {
    auto orders = map_machine->prepared_sheet_order();
    if (orders.empty()) return feedback;
    std::vector<std::vector<float>> mounted;
    try {
        for (auto& order : orders) {
            mounted.push_back(order.mesh);
            const auto& part = inventory_parts.at(order.item);
            const auto& mesh = sheet_meshes.at(part.pose);
            if (order.mesh.size()/6 > mesh.capacity)
                throw std::runtime_error("The "+order.face+" solid does not fit the cutter tray");
            for (int axis = 0; axis < 3; ++axis) {
                if (std::abs(order.minimum[axis]-mesh.minimum[axis]) > 1e-6 ||
                    std::abs(order.maximum[axis]-mesh.maximum[axis]) > 1e-6)
                    throw std::runtime_error("The "+order.face+" outline or gauge differs from the loaded stock");
            }
            if (!std::all_of(order.mesh.begin(),order.mesh.end(),[](float value) { return std::isfinite(value); }))
                throw std::runtime_error("Invalid vertices on the Fabricator drive");
            orient_sheet(order.mesh,mesh.axes);
        }
        map_machine->load_sheet_order(orders);
        for (auto& order : orders) {
            auto& part = inventory_parts.at(order.item);
            auto& mesh = sheet_meshes.at(part.pose);
            part.fabrication_key = order.revision;
            stage_mesh(mesh,order.revision,std::move(order.mesh));
        }
    } catch (const std::exception& error) {
        return feedback + "   " + error.what();
    }
    feedback += "   Cutter loaded";
    for (std::size_t i = 0; i < orders.size(); ++i) {
        const auto& order = orders[i];
        try {
            stage_panel_mount(order.item,order.face,order.revision,mounted[i],offsets);
        } catch (const std::exception& error) {
            feedback += "   " + order.face + ": " + error.what();
        }
    }
    return feedback;
}

void Scene::stage_mesh(MeshUpdate& mesh, const std::string& revision, std::vector<float> vertices) {
    mesh.revision = revision;
    mesh.vertices = std::move(vertices);
    const auto count = static_cast<unsigned>(mesh.vertices.size()/6);
    for (auto& placement : placements) {
        if (placement.first == mesh.first) placement.count = count;
        if (placement.detail_count && placement.detail_first == mesh.first) placement.detail_count = count;
    }
}

void Scene::stage_panel_mount(std::size_t tray,const std::string& face,const std::string& revision,
                              std::span<const float> vertices,const PanelOffsets& offsets) {
    std::vector<std::size_t> plates;
    for (std::size_t index = 0; index < inventory_parts.size(); ++index) {
        const auto& part = inventory_parts[index];
        if (part.plate_mount && part.mount_variant && part.mount_variant->plate == tray &&
            part.mount_variant->revision != revision) plates.push_back(index);
    }
    if (plates.empty()) return;
    const auto pcbs = map_machine->prepared_pcbs(face);
    if (pcbs.empty()) return;
    struct Candidate {
        MeshUpdate* mesh;
        std::string revision;
        std::vector<float> vertices;
    };
    std::vector<Candidate> candidates;
    std::map<std::size_t,std::string> revisions;
    const auto match = [&](auto& meshes,const MapMachine::PcbSurface& surface) {
        const auto mesh = std::find_if(meshes.begin(),meshes.end(),[&](const auto& entry) {
            return entry.material == surface.material && entry.detail == surface.detail;
        });
        if (mesh == meshes.end() || surface.vertices.size()/6 > mesh->capacity ||
            !std::all_of(surface.vertices.begin(),surface.vertices.end(),[](float value) { return std::isfinite(value); }))
            throw std::runtime_error("The revised part does not fit its reserved material surface");
        candidates.push_back({&*mesh,surface.revision,surface.vertices});
    };
    for (const auto plate : plates) {
        auto& mounted = inventory_parts[plate];
        auto& sheet = sheet_meshes.at(mounted.mount_variant->pose);
        if (vertices.size()/6 > sheet.capacity)
            throw std::runtime_error("The edited faceplate does not fit the chassis mesh allocation");
        auto& plate_mesh = candidates.emplace_back(Candidate{&sheet,revision,{vertices.begin(),vertices.end()}});
        orient_sheet(plate_mesh.vertices,sheet.axes);
        revisions.emplace(plate,revision);
        for (std::size_t index = 0; index < inventory_parts.size(); ++index) {
            const auto& pcb = inventory_parts[index];
            if (pcb.pcb_plate != plate) continue;
            auto& meshes = pcb_meshes.at(pcb.mount_variant->pose);
            const auto name = pcb.identity.substr(pcb.identity.rfind('/')+1);
            std::size_t matched{};
            for (const auto& surface : pcbs) {
                if (surface.board != name) continue;
                match(meshes,surface);
                ++matched;
                const auto [entry,inserted] = revisions.emplace(index,surface.revision);
                if (!inserted && entry->second != surface.revision)
                    throw std::runtime_error("Two PCB revisions targeted the same mounting seat");
            }
            if (!matched || matched != meshes.size())
                throw std::runtime_error("The PCB's fitted material surfaces differ from its seat");
        }
    }
    std::vector<std::pair<InventoryPart::HarnessVariant*,std::vector<InventoryPart::Grip>>> grips;
    if (face == "rear") {
        auto routes = map_machine->prepared_harnesses();
        for (auto& part : inventory_parts) for (auto& route : part.harness_variants) {
            if (std::none_of(route.plates.begin(),route.plates.end(),[&](const auto& match) {
                return match.second && revisions.contains(match.first);
            })) continue;
            const auto data = routes.find(route.model);
            if (data == routes.end() || data->second.grips.size() != route.grips.size())
                throw std::runtime_error("The Fabricator order has no fitted route for "+part.label);
            auto& meshes = pcb_meshes.at(route.pose);
            if (data->second.surfaces.size() != meshes.size())
                throw std::runtime_error("The fitted lead's material surfaces differ from its rack");
            for (const auto& surface : data->second.surfaces) match(meshes,surface);
            grips.emplace_back(&route,std::move(data->second.grips));
        }
    }
    map_machine->update_panel_mounts(revisions);
    for (const auto& [item,key] : revisions) inventory_parts[item].mount_variant->revision = key;
    for (const auto plate : plates) {
        auto& part = inventory_parts[plate];
        const auto& frame = sheet_meshes.at(part.mount_variant->pose).axes;
        for (auto& fitting : part.fittings) {
            const auto move = offsets.find(fitting.name);
            fitting.offset = move == offsets.end() ? Vec{} :
                frame[0]*(move->second[0]*.001)+frame[1]*(move->second[1]*.001);
        }
    }
    for (auto& candidate : candidates)
        stage_mesh(*candidate.mesh,candidate.revision,std::move(candidate.vertices));
    for (auto& [route,points] : grips) route->grips = std::move(points);
}

void Scene::sync_inventory_poses() {
    const auto owners = map_machine->inventory_owners();
    const auto installed = map_machine->installed_panel_boards();
    const auto released = map_machine->inventory_output_released();
    const auto workbench = map_machine->bench_inventory_part();
    const auto move_pose = [&](int pose,const Vec& offset) {
        const auto& current = walking().poses.at(pose);
        const Vec previous{current[12],current[13],current[14]};
        const Vec applied{float(offset[0]),float(offset[1]),float(offset[2])};
        if (previous == applied) return;
        if (auto* views = map_machine->views()) views->translate_geometry(pose,applied);
        if (local_walk) {
            auto& transform = local_walk->poses.at(pose);
            for (int axis = 0; axis < 3; ++axis) transform[12+axis] = float(offset[axis]);
            for (auto& box : local_walk->colliders)
                if (box.pose == pose) box.update(transform);
        } else {
            map_machine->translate_inventory_pose(pose,offset);
        }
    };
    const Vec carried{0.,1024.,0.};
    std::vector<bool> in_a_seat(owners.size());
    for (std::size_t i = 0; i < installed.size(); ++i)
        if (installed[i] && installed[i] != i+1) in_a_seat.at(installed[i]-1) = true;
    std::map<int,Vec> positions;
    for (std::size_t i = 0; i < owners.size(); ++i) {
        const auto& part = inventory_parts[i];
        if (!part.chassis) continue;
        Vec offset{};
        if (owners[i]) offset = carried;
        else if (workbench == i && inventory_workbench) offset = *inventory_workbench - part.rest_origin;
        for (const auto pose : part.assembly_poses) positions[pose] = offset;
    }
    for (std::size_t i = 0; i < owners.size(); ++i) {
        const auto& part = inventory_parts[i];
        const int pose = part.pose;
        if (pose < 0) continue;
        if (!part.harness_variants.empty()) {
            const auto* active = active_harness(part);
            for (const auto& route : part.harness_variants)
                positions[route.pose] = !owners[i] && active == &route ? Vec{} : carried;
            if (active) {
                positions[pose] = carried;
                continue;
            }
        }
        if (part.mount_variant) {
            const auto& option = *part.mount_variant;
            const auto plate = part.pcb_plate.value_or(i);
            const bool revised = installed[i] && installed[plate] == option.plate+1;
            const auto parent = *part.bench_parent;
            const auto parent_offset = owners[parent] ? carried : workbench == parent && inventory_workbench
                ? *inventory_workbench-inventory_parts[parent].rest_origin : Vec{};
            positions[option.pose] = revised ? parent_offset : carried;
            for (const auto& fitting : part.fittings)
                positions[fitting.pose] = installed[i] && (revised || !fitting.requires_revised_plate)
                    ? parent_offset+(revised ? fitting.offset : Vec{}) : carried;
            if (revised) {
                positions[pose] = carried;
                continue;
            }
        }
        if (part.print_template) positions[pose] = map_machine->prints_in_tray(i) > 0 ? Vec{} : carried;
        else if (part.programmer_socket && part.output_item)
            positions[pose] = map_machine->programmed_chip_in_socket(part.programmer_socket) ? Vec{} : carried;
        else if (in_a_seat[i] || (part.output_item && !released[i]) ||
                 ((part.panel_cover || part.cover || !part.chip_board.empty()) ? !installed[i] : owners[i]))
            positions[pose] = carried;
        else if (part.workpiece && workbench == i && inventory_workbench)
            positions[pose] = *inventory_workbench-part.rest_origin;
        else positions.try_emplace(pose,Vec{});
    }
    for (std::size_t i = 0; i < inventory_parts.size(); ++i) {
        const auto& part = inventory_parts[i];
        const auto& mount = part.knob_mount;
        if (part.override_socket && installed[i]) {
            const auto& card=inventory_parts.at(installed[i]-1);
            positions[card.pose]=part.override_interface=="slime.core" ? part.center-card.center : part.override_offset;
        }
        if (!mount) continue;
        const auto parent = *part.bench_parent;
        const auto offset = mount->fitting ? positions.at(mount->fitting) :
            workbench == parent && inventory_workbench ? *inventory_workbench-inventory_parts[parent].rest_origin : Vec{};
        const bool hardware = !owners[parent] && installed[mount->board] &&
            (mount->plate < 0 || installed[mount->plate]) &&
            (!mount->requires_revised_plate || installed[mount->plate] == inventory_parts[mount->plate].mount_variant->plate+1);
        const bool original = hardware && installed[i] == i+1;
        const bool printed = hardware && installed[i] && !original;
        const auto extended = offset+part.normal*mount->extension;
        positions[part.pose] = original ? offset : carried;
        positions[mount->shaft] = hardware ? offset : carried;
        positions[mount->cap] = printed ? offset : carried;
        if (mount->pointer) positions[mount->pointer] = printed ? extended : original ? offset : carried;
    }
    if (game_io && game_io->swapped) {
        const auto& receivers=game_io->receivers;
        for (std::size_t i=0; i<receivers.size(); ++i)
            if (auto pose=positions.find(receivers[i].pose); pose!=positions.end())
                pose->second=pose->second+receivers[1-i].at-receivers[i].at;
    }
    const auto turn_cover = [&](int pose,const Mat& transform,const Vec& reference) {
        if (walking().poses.at(pose) == transform) return;
        if (auto* views = map_machine->views()) views->translate_geometry(pose,point(transform,reference)-reference);
        if (local_walk) {
            local_walk->poses.at(pose) = transform;
            for (auto& box : local_walk->colliders) if (box.pose == pose) box.update(transform);
        } else map_machine->set_inventory_pose(pose,transform);
    };
    for (std::size_t i=0; i<inventory_parts.size(); ++i) {
        const auto& cover = inventory_parts[i];
        if (!cover.booklet) continue;
        const auto& book = *cover.booklet;
        const auto& parent = inventory_parts.at(*cover.bench_parent);
        const auto offset = positions.at(parent.pose);
        const bool open = case_booklet_open(i);
        const auto service = rigid(book.right,-100.*std::numbers::pi/180.,book.pivot,book.pivot+offset);
        const auto flat = [&](const Vec& shift) { return rigid(book.right,0.,Vec{},shift); };
        const bool formed = open && cover.mount_variant && owners[cover.mount_variant->plate] &&
                            (!owners[i] || walking().poses.at(cover.mount_variant->pose)[13] < 1000.);
        turn_cover(book.pose,open ? service : flat(offset),book.center);
        turn_cover(cover.pose,open && !formed ? service : flat(positions.at(cover.pose)),cover.center);
        positions.erase(cover.pose);
        if (cover.mount_variant) {
            const auto pose = cover.mount_variant->pose;
            turn_cover(pose,formed ? service : flat(positions.at(pose)),cover.center);
            positions.erase(pose);
        }
    }
    for (const auto& [pose,offset] : positions) move_pose(pose,offset);
    for (const auto& [item,placement]:portable_state) {
        const auto& part=inventory_parts.at(item);
        if (owners[item] || workbench==item || !part.portable_bounds || !placement) continue;
        const auto center=((*part.portable_bounds)[0]+(*part.portable_bounds)[1])*.5;
        turn_cover(part.pose,*placement,center);
    }
    if (printer_antenna_pose >= 0) move_pose(printer_antenna_pose,{0.,map_machine->printer_wifi_associated() ? 0. : -printer_antenna_travel,0.});
}

bool Scene::use_inventory_part(bool precise) {
    const auto target = aimed_inventory_part();
    if (!target) return false;
    const auto& part = inventory_parts[*target];
    if (part.output_bin && !part.chassis) return false;
    if (precise && (part.chassis || part.cover || part.knob_mount)) return false;
    const auto before=part.portable_bounds?map_machine->inventory_for_reload():MapMachine::InventoryReload{};
    const auto index = *target;
    // The inventory table answers on the house's tick; the feedback follows it.
    map_machine->use_inventory_part(index,[this,index,before](int result) {
        const auto& part = inventory_parts[index];
        const auto target = std::optional<std::size_t>(index);
        if (!part.chip_board.empty() && (result==1 || result==2) && !map_machine->save_socketed_cards(folder))
            inventory_feedback="Could not save the fitted machine cards";
        if (result == 1) {
            if (part.portable_bounds) {
                const auto old=portable_state.find(*target);
                const auto previous=old==portable_state.end()?std::optional<Mat>{}:old->second;
                const bool had_record=old!=portable_state.end();
                portable_state[*target]=std::nullopt;
                if (!save_portable_items()) {
                    map_machine->restore_inventory_for_reload(before);
                    if (had_record) portable_state[*target]=previous;
                    else portable_state.erase(*target);
                    inventory_feedback="Could not save the inventory pickup";
                    return;
                }
            }
            sync_inventory_poses();
            if (part.override_socket) inventory_feedback = part.label + " emptied";
            else if (part.override_card) inventory_feedback = part.label + " picked up";
            else if (part.chassis) {
                inventory_feedback = part.label + " carried";
            } else if (part.cover) {
                inventory_feedback = part.booklet ? "Case cover open · Table booklet inside" : "Case cover removed";
            } else if (!part.chip_board.empty()) {
                inventory_feedback = "Program card removed";
            } else if (part.panel_cover) {
                inventory_feedback = part.label + " removed";
            } else if (part.knob_mount) {
                inventory_feedback = part.label + " removed from its shaft";
            } else if (part.workpiece) {
                inventory_feedback = part.label + " carried";
            } else if (part.lead) inventory_feedback = part.label + " disconnected";
            else inventory_feedback = part.tool ? part.label + " picked up" : "Screw removed";
        } else if (result == 2) {
            sync_inventory_poses();
            if (part.override_socket) {
                inventory_feedback = part.label + " fitted";
                return;
            }
            inventory_feedback = part.label + (part.lead ? " reconnected" : " installed");
        }
        else if (result == -1) inventory_feedback = "Equip the Phillips driver";
        else if (result == -2) {
            if (part.cover) inventory_feedback = "Remove the cover screws first";
            else {
                const auto owners = map_machine->inventory_owners();
                std::map<std::string,std::size_t> attached;
                for (const auto i : part.release) {
                    if (owners[i]) continue;
                    const auto& fastener = inventory_parts[i];
                    auto label = fastener.label;
                    if (fastener.lead && dot(fastener.normal,part.normal) < -.5) label += " (rear)";
                    ++attached[label];
                }
                inventory_feedback = "Still attached";
                for (const auto& [label,count] : attached)
                    inventory_feedback += " · " + std::to_string(count) + " " + label;
            }
        }
        else if (result == -4) inventory_feedback = "Put the cover back before tightening its screws";
        else if (result == -5) inventory_feedback = "Reassemble the case before moving the machine";
        else if (result == -6) inventory_feedback = "Return the connected machines to their rack seats first";
        else if (result == -7) inventory_feedback = "Remove the case cover to service the " + part.label;
        else if (result == -8) inventory_feedback = part.override_socket ? "Select a compatible simulation card" :
                                                    !part.chip_board.empty() ? "Select firmware for this board" :
                                                    part.knob_mount ? "Select a knob with the matching D-shaped bore" :
                                                    part.cover ? "Select a cover that fits this chassis" :
                                                    part.plate_mount ? "Select a faceplate for this chassis" :
                                                    "Select a PCB of the matching revision";
        else if (result == -9) inventory_feedback = "Install the faceplate before its PCB";
        else if (result == -10) inventory_feedback = "Remove the PCB before its faceplate";
        else if (result == -11) inventory_feedback = "Install the rear plate before reconnecting its lead";
        else if (result == -12) inventory_feedback = "Install the matching faceplate and front PCB first";
        else if (result == -13) inventory_feedback = "Remove the printed knob before changing its PCB";
    });
    return true;
}

static bool aimed_workbench_surface(const WalkWorld& world, Vec forward, const std::optional<Vec>& surface,
                                    double radius) {
    if (!surface) return false;
    const auto eye = world.eye();
    const auto offset = *surface - eye;
    const auto distance = dot(offset,forward);
    const auto miss = offset-forward*distance;
    return distance >= .02 && distance <= 1.65 && dot(miss,miss) <= radius*radius &&
        !inventory_ray_blocked(world,eye,forward,distance);
}

std::string_view Scene::aimed_learning() const {
    if (map_machine) for (const auto& [action,at]:learning_controls)
        if (aimed_workbench_surface(walking(),heading(),at,action.starts_with("shop.")?.084:
            action.starts_with("feed.")?.052:action.starts_with("hal.")?.023:.031)) return action;
    return {};
}

std::string Scene::shop_status() const {
    return std::string("Woodshop | ")+(shop_projecting?(shop_reverse?"Plaster front / stucco back":"Stucco front / plaster back"):"Projector off")+
        (shop_clamp?" | clamped":" | free")+(shop_glue?" | glued":" | dry")+(shop_baked?" | saved":"");
}

bool Scene::use_learning() {
    const auto action=aimed_learning();
    if (action.empty()) return false;
    if (action.starts_with("feed.")) {
        for (const auto& feed:house_power.feeders()) if (feed.id==action.substr(5)) {
            const auto& id=feed.id;
            using Supply=HousePower::Supply;
            const auto current=house_power.supply(id);
            house_power.select_supply(id,current==Supply::utility?Supply::off:
                current==Supply::off?Supply::battery:Supply::utility);
            inventory_feedback=feed.label+" | "+house_power.supply_label(id);
            step_house_power(0.);
            return true;
        }
        return false;
    }
    if (action.starts_with("shop.")) {
        if (house_power.volts_in("woodshop")<1.) { inventory_feedback="Woodshop breaker is off"; return true; }
        if (action=="shop.frame") {
            if (!shop_projecting) shop_projecting=true;
            else if (!shop_reverse) shop_reverse=true;
            else shop_projecting=shop_reverse=false;
            shop_baked=false;
        }
        if (action=="shop.clamp") {shop_clamp=!shop_clamp;shop_baked=false;}
        if (action=="shop.glue") {shop_glue=!shop_glue;shop_baked=false;}
        if (action=="shop.bake") {
            std::ostringstream args;
            args<<shop_clamp<<' '<<shop_glue<<' '<<std::quoted(shop_glue?"PVA":"")<<" 0 0";
            const bool previous=construction_site && construction_site->reverse_skins;
            if (construction_site) construction_site->reverse_skins=shop_reverse;
            inventory_feedback=set_wall_joint(args.str());
            if (construction_site && !inventory_feedback.starts_with("Saved")) construction_site->reverse_skins=previous;
            shop_baked=inventory_feedback.starts_with("Saved");
        } else inventory_feedback=shop_status();
        return true;
    }
    inventory_feedback=map_machine->learning_control(action);
    return true;
}

bool Scene::aimed_workbench() const {
    return aimed_workbench_surface(walking(),heading(),inventory_workbench,.25);
}

bool Scene::aimed_notebook() const {
    return aimed_workbench_surface(walking(),heading(),workbench_notebook,.145);
}

int Scene::aimed_fabricator_terminal() const {
    if (!fabricator_terminal || !map_machine || !map_machine->has_office_stock()) return 0;
    if (aimed_workbench_surface(walking(),heading(),(*fabricator_terminal)[0],.085)) return 1;
    if (aimed_workbench_surface(walking(),heading(),(*fabricator_terminal)[1],.109)) return 2;
    return 0;
}

void Scene::print_mesh(std::string_view source,std::string_view key,std::function<void(const std::string&)> then) {
    auto shared = std::make_shared<std::function<void(const std::string&)>>(std::move(then));
    const auto report = [shared](const std::string& text) { if (*shared) (*shared)(text); };
    map_machine->prepare_print(source,key,[this,report](MapMachine::PreparedPrint job) {
        try {
            auto& tray = inventory_parts.at(job.part);
            auto& mesh = sheet_meshes.at(tray.pose);
            stage_mesh(mesh,job.revision,std::move(job.vertices));
            tray.label = std::move(job.label);
            tray.fabrication_key = std::move(job.revision);
            map_machine->print_preset("custom",report);
        } catch (const std::exception& error) { report(error.what()); }
    },report);
}

std::string Scene::list_paper_sheets(std::size_t page) const {
    constexpr std::size_t count = 7;
    const auto pages = (paper_sheets.size()+count-1)/count;
    if (!page || page > pages) return "Use sheets 1 through "+std::to_string(pages);
    std::ostringstream listing;
    for (auto index = (page-1)*count; index < std::min(page*count,paper_sheets.size()); ++index)
        listing << (index+1) << "  " << paper_sheets[index].label << '\n';
    listing << "Page " << page << '/' << pages << "  ·  sheet NUMBER sends it to the office laser";
    return listing.str();
}

const Door* Scene::paper_service_door() const {
    const auto& doors = walking().doors;
    const auto door = std::ranges::find(doors,true,&Door::paper_service);
    return door == doors.end() ? nullptr : &*door;
}

bool Scene::service_paper_printer() {
    const auto* door = paper_service_door();
    if (!door || door->target != door->open || door->value < door->open*.85 ||
        !map_machine || !map_machine->office_paper_jammed()) return false;
    const auto& world = walking();
    const auto hit = door->cabinet_hit(world.eye(),heading(),world.poses.front());
    if (!hit || *hit > 1.65) return false;
    using Result = MapMachine::PaperResult;
    map_machine->office_paper_request(-1,true,[this](Result reply) {
        inventory_feedback = reply == Result::cleared ? "Jammed sheet removed. Close the printer door."
                                                      : "The office laser did not acknowledge the cleared paper path.";
    });
    return true;
}

void Scene::print_paper_sheet(std::size_t number,std::function<void(const std::string&)> then) {
    if (!number || number > paper_sheets.size()) return then("Use sheets to find a printable schematic");
    const auto& sheet = paper_sheets[number-1];
    const auto tray = std::ranges::find(inventory_parts,paper_output,&InventoryPart::identity);
    if (!map_machine || tray == inventory_parts.end() || !std::filesystem::is_regular_file(sheet.document))
        return then("The office printer or schematic is unavailable");
    InventoryPart paper;
    paper.identity = paper_output+"/sheets/"+std::to_string(paper_serial+1);
    paper.label = sheet.label;
    paper.pose = -1;
    paper.output_item = true;
    paper.paper_document = sheet.document;
    paper.pickup_bin = std::size_t(tray-inventory_parts.begin());
    inventory_parts.reserve(inventory_parts.size()+1);
    using Result = MapMachine::PaperResult;
    const auto* door = paper_service_door();
    map_machine->office_paper_request(static_cast<std::int64_t>(number),door && (door->target > 0. || door->value > 0.),
        [this,paper=std::move(paper),label=sheet.label,then=std::move(then)](Result result) mutable {
            switch (result) {
                case Result::printed: break;
                case Result::jammed: return then("Paper jam. Open the printer door, then use the exposed paper path.");
                case Result::open: return then("Close the printer door before printing.");
                case Result::empty: return then("The office printer is out of paper.");
                default: return then("The office printer did not answer. Check its Wi-Fi link.");
            }
            paper.identity = paper_output+"/sheets/"+std::to_string(paper_serial+1);
            map_machine->register_paper_pickup(inventory_parts.size());
            inventory_parts.push_back(std::move(paper));
            ++paper_serial;
            then("Printed "+label+". Pick it up at the office printer.");
        });
}

bool Scene::aimed_panel_sketchbook() const {
    return panel_sketchbook && aimed_workbench_surface(walking(),heading(),panel_sketchbook->location,.074);
}

bool Scene::aimed_circuit_sketchbook() const {
    return aimed_workbench_surface(walking(),heading(),
        circuit_sketchbook ? std::optional(circuit_sketchbook->location) : std::nullopt,.14);
}

bool Scene::aimed_office_catalogue() const {
    return office_stock && map_machine && map_machine->has_office_stock() &&
        aimed_workbench_surface(walking(),heading(),office_stock->catalogue,.11);
}

bool Scene::aimed_weather_vane() const {
    return aimed_workbench_surface(walking(),heading(),weather_vane_face,.30);
}

bool Scene::set_vane(const std::array<double,3>& settings) {
    std::array<double,3> next{std::fmod(std::fmod(settings[0],360.)+360.,360.),std::clamp(settings[1],-90.,90.),
                              std::clamp(settings[2],-180.,180.)};
    const auto path=folder/"vane-state.txt", pending=folder/"vane-state.txt.tmp";
    {
        std::ofstream out(pending);
        out << "studio-vane-v1 " << std::setprecision(17) << next[0] << ' ' << next[1] << ' ' << next[2] << '\n';
        if (!out) return false;
    }
    std::error_code error;
    std::filesystem::rename(pending,path,error);
    if (error) return false;
    vane=next;
    publish_vane();
    return true;
}

void Scene::publish_vane() {
    if (map_machine) map_machine->set_weather_vane({vane[0],vane[1],vane[2]});
    vane_published=true;
}

bool Scene::aimed_energy_controller() const {
    return aimed_workbench_surface(walking(),heading(),energy_controller_face,.30);
}

bool Scene::aimed_office_bulletin() const {
    return aimed_workbench_surface(walking(),heading(),office_bulletin,.62);
}

bool Scene::aimed_office_tower() const {
    return map_machine && aimed_workbench_surface(walking(),heading(),office_tower,.115);
}

bool Scene::aimed_office_computer() const {
    return office_stock && map_machine && map_machine->has_office_stock() &&
        aimed_workbench_surface(walking(),heading(),office_stock->computer,.23);
}

std::optional<std::size_t> Scene::aimed_stock_rack() const {
    if (!office_stock || !map_machine || !map_machine->has_office_stock()) return {};
    const auto selected = map_machine->inventory_selection();
    if (!selected) return {};
    const auto item = map_machine->inventory_slots()[selected-1];
    if (!item || !inventory_parts.at(item-1).office_parcel) return {};
    const auto chassis = aimed_inventory_part();
    if (!chassis || std::none_of(office_stock->entries.begin(),office_stock->entries.end(),[&](const auto& entry) {
            return entry.chassis == *chassis;
        })) return {};
    return chassis;
}

void Scene::order_office_part(std::string_view key, int quantity, std::function<void(const std::string&)> then) {
    if (!aimed_office_catalogue() && !aimed_office_computer()) {
        if (then) then("Aim at the office computer or parts catalogue");
        return;
    }
    map_machine->stock_command("order " + std::string(key) + ' ' + std::to_string(quantity),std::move(then));
}

void Scene::load_office_parcel(const OfficeStock::Entry& stock, std::function<void(const std::string&)> then) {
    if (aimed_stock_rack() != stock.chassis) {
        if (then) then("Aim at the rack's supply machine");
        return;
    }
    const auto selected = map_machine->inventory_selection();
    const auto slots = map_machine->inventory_slots();
    const auto item = selected > 0 && std::size_t(selected) <= slots.size() ? std::size_t(slots[selected-1]-1) : ~std::size_t{};
    auto shared = std::make_shared<std::function<void(const std::string&)>>(std::move(then));
    const bool posted = map_machine->load_stock_parcel(item,stock.location,[shared](const std::string& feedback) {
        if (*shared) (*shared)(feedback.empty() ? "Select a carried catalogue parcel" : feedback);
    });
    if (!posted && *shared) (*shared)("Select a carried catalogue parcel");
}

void Scene::refresh_office_mail() {
    if (office_mail_pending || !office_stock || !map_machine || !map_machine->has_office_stock()) return;
    office_mail_pending = true;
    post_office_mail_offer();
}

// One link of the mail chain: ask for the next offer; the reply handler registers it and posts the next link,
// until the server answers "empty". Errors end the chain and land in inventory_feedback.
void Scene::post_office_mail_offer() {
    try {
        map_machine->stock_command("offer " + std::to_string(office_stock->last_delivery),[this](const std::string& offer) {
            try {
                if (!office_stock || offer == "empty") { office_mail_pending = false; return; }
                auto& office = *office_stock;
                std::istringstream row(offer);
                int number{}, quantity{};
                std::string identity,key;
                if (!(row >> number >> std::quoted(identity) >> key >> quantity) || number <= office.last_delivery ||
                    quantity < 1 || !identity.starts_with(inventory_parts[office.mail].identity+"/deliveries/"))
                    throw std::runtime_error("Invalid parcel from the office mail tray");
                if (std::ranges::find(inventory_parts,identity,&InventoryPart::identity)==inventory_parts.end()) {
                    const auto entry = std::find_if(office.entries.begin(),office.entries.end(),[&](const auto& part) {
                        return part.key == key;
                    });
                    if (entry == office.entries.end()) throw std::runtime_error("Office parcel is absent from the catalogue");
                    InventoryPart parcel;
                    parcel.identity = identity;
                    parcel.label = std::to_string(quantity) + " x " + entry->key;
                    parcel.pose = -1;
                    parcel.office_parcel = parcel.output_item = true;
                    parcel.pickup_bin = office.mail;
                    inventory_parts.reserve(inventory_parts.size()+1);
                    map_machine->register_office_parcel(inventory_parts.size(),std::move(identity));
                    inventory_parts.push_back(std::move(parcel));
                }
                office.last_delivery = number;
                post_office_mail_offer();
            } catch (const std::exception& error) {
                office_mail_pending = false;
                inventory_feedback = error.what();
            }
        });
    } catch (const std::exception& error) {
        office_mail_pending = false;
        inventory_feedback = error.what();
    }
}

bool Scene::place_inventory_part() {
    if (!map_machine || !inventory_workbench) return false;
    const auto selected = map_machine->inventory_selection();
    const auto slots = map_machine->inventory_slots();
    if (!selected || slots.empty()) return false;
    const auto item = slots[selected-1];
    if (!item) return false;
    const auto& selected_part = inventory_parts.at(item-1);
    if (!selected_part.chassis && !selected_part.workpiece) return false;
    if (!aimed_workbench()) return false;
    const auto label = selected_part.label;
    map_machine->place_inventory_part([this,label](int result) {
        if (result == 1) {
            sync_inventory_poses();
            inventory_feedback = label + " on the workbench";
        } else if (result == -3) inventory_feedback = "The workbench already holds a machine";
    });
    return true;
}

std::string_view Scene::equipped_edit_tool() const {
    const auto* inventory=inventory_machine();
    if (!inventory) return {};
    const auto slots=inventory->inventory_slots();
    const auto selected=inventory->inventory_selection();
    if (selected<=0 || static_cast<std::size_t>(selected)>slots.size() || !slots[selected-1]) return {};
    return inventory_parts.at(slots[selected-1]-1).interaction_tool;
}

bool Scene::cycle_placement_item(int direction) {
    if (!map_machine) return false;
    std::vector<std::size_t> carried;
    for (std::size_t i=0;i<inventory_parts.size();++i)
        if (inventory_parts[i].portable_bounds && inventory_parts[i].interaction_tool!="placement" &&
            map_machine->inventory_carried_here(i)) carried.push_back(i);
    if (carried.empty()) {
        placement_tool={};
        return false;
    }
    auto item=placement_tool.item?std::ranges::find(carried,*placement_tool.item):carried.end();
    if (item==carried.end()) item=direction<0?carried.end()-1:carried.begin();
    else if (direction<0) item=item==carried.begin()?carried.end()-1:item-1;
    else if (direction>0) item=item+1==carried.end()?carried.begin():item+1;
    const auto next=*item;
    if (placement_tool.item!=next) {
        placement_tool={};
        placement_tool.item=next;
    }
    aim_placement();
    return true;
}

namespace {
struct PlacementBox {
    Vec center, radius;
    std::array<Vec,3> axes;
};
PlacementBox transformed_box(const Collider& box,const Mat& pose) {
    PlacementBox result{point(pose,box.center),box.radius,box.axes};
    for (int i=0;i<3;++i) {
        const auto axis=direction(pose,box.axes[i]);
        const auto length=std::sqrt(dot(axis,axis));
        if (length>1e-8) {
            result.axes[i]=axis*(1./length);
            result.radius[i]*=length;
        }
    }
    return result;
}
double projection_radius(const PlacementBox& box,const Vec& axis) {
    double result{};
    for (int i=0;i<3;++i) result+=box.radius[i]*std::abs(dot(box.axes[i],axis));
    return result;
}
double box_clearance(const PlacementBox& a,const PlacementBox& b) {
    const auto offset=b.center-a.center;
    double clearance=-std::numeric_limits<double>::infinity();
    const auto measure=[&](const Vec& axis) {
        const auto length=std::sqrt(dot(axis,axis));
        if (length>1e-8) {
            const auto distance=(std::abs(dot(offset,axis))-projection_radius(a,axis)-projection_radius(b,axis))/length;
            clearance=std::max(clearance,distance);
        }
    };
    for (const auto& axis:a.axes) measure(axis);
    for (const auto& axis:b.axes) measure(axis);
    for (const auto& x:a.axes) for (const auto& y:b.axes) measure(cross(x,y));
    return clearance;
}
std::optional<std::pair<double,Vec>> placement_ray(const PlacementBox& box,const Vec& eye,const Vec& ray,double reach) {
    double near=.03,far=reach;
    Vec normal{};
    for (int i=0;i<3;++i) {
        const auto axis=box.axes[i];
        const auto speed=dot(ray,axis), position=dot(eye-box.center,axis), extent=box.radius[i];
        if (std::abs(speed)<1e-8) {
            if (std::abs(position)>extent) return {};
            continue;
        }
        const auto a=(-extent-position)/speed,b=(extent-position)/speed;
        if (std::min(a,b)>near) {
            near=std::min(a,b);
            normal=axis*(speed>0.?-1.:1.);
        }
        far=std::min(far,std::max(a,b));
        if (near>far) return {};
    }
    if (dot(normal,normal)<.5) return {};
    return std::pair{near,normal};
}
} // namespace

void Scene::aim_placement() {
    auto& preview=placement_tool;
    if (!preview.item || !map_machine || !map_machine->inventory_carried_here(*preview.item)) {
        preview={};
        return;
    }
    const auto& part=inventory_parts.at(*preview.item);
    const auto& world=walking();
    const auto origin=((*part.portable_bounds)[0]+(*part.portable_bounds)[1])*.5;
    PlacementBox candidate{preview.center,((*part.portable_bounds)[1]-(*part.portable_bounds)[0])*.5,{}};
    if (!preview.locked) {
        preview.hit=false;
        double reach=3.25;
        const auto eye=world.eye(), ray=heading();
        for (const auto& box:world.colliders) {
            if (!box.walk_support || box.pose==part.pose || box.minimum[1]>world.maximum[1]) continue;
            if (const auto hit=placement_ray(transformed_box(box,world.poses.at(box.pose)),eye,ray,reach)) {
                reach=hit->first;
                preview.normal=hit->second;
                preview.center=eye+ray*reach;
                preview.hit=true;
            }
        }
        for (const auto& surface:world.surfaces) {
            const auto& pose=world.poses.at(surface.pose);
            const auto origin=point(pose,surface.origin);
            if (origin[1]>world.maximum[1]) continue;
            const auto u=studio::direction(pose,surface.u), v=studio::direction(pose,surface.v);
            const auto area=cross(u,v);
            if (std::abs(area[1])<1e-8) continue;
            const auto normal=unit(area)*(area[1]>0.?1.:-1.);
            const auto rate=dot(normal,ray);
            if (rate>=-1e-7) continue;
            const auto t=dot(normal,origin-eye)/rate;
            if (t<.03 || t>reach) continue;
            const auto hit=eye+ray*t, local=hit-origin;
            const auto a=dot(cross(local,v),area)/dot(area,area);
            const auto b=dot(cross(u,local),area)/dot(area,area);
            if (a<0. || a>1. || b<0. || b>1.) continue;
            reach=t;
            preview.normal=normal;
            preview.center=hit;
            preview.hit=true;
        }
    }
    preview.valid=false;
    preview.margin=-1.;
    if (!preview.hit) return;
    const bool wall=std::abs(preview.normal[1])<.2;
    if (part.portable_wall && wall && !preview.locked) {
        const auto rear=*part.portable_wall;
        const auto yaw=std::atan2(-preview.normal[0],-preview.normal[2])-std::atan2(rear[0],rear[2]);
        preview.rotation=rigid(Vec{0,1,0},yaw,Vec{},Vec{});
    }
    for (int i=0;i<3;++i) {
        Vec axis{};
        axis[i]=1.;
        candidate.axes[i]=studio::direction(preview.rotation,axis);
    }
    candidate.center=preview.center+preview.normal*(projection_radius(candidate,preview.normal)+.002);
    preview.transform=preview.rotation;
    const auto translation=candidate.center-studio::direction(preview.rotation,origin);
    for (int i=0;i<3;++i) preview.transform[12+i]=float(translation[i]);
    const PlacementBox player{world.position-Vec{0,world.height()*.5,0},
        {WalkWorld::radius,world.height()*.5,WalkWorld::radius},
        {Vec{1,0,0},Vec{0,1,0},Vec{0,0,1}}};
    if (part.portable_wall) {
        const auto rear=studio::direction(preview.rotation,*part.portable_wall);
        if (candidate.axes[1][1]<.985 || (wall ? dot(rear,preview.normal)>-.985 : preview.normal[1]<.985)) return;
    } else if (preview.normal[1]<=.65 && part.interaction_tool.empty()) return;
    preview.margin=box_clearance(candidate,player);
    const auto extent=std::sqrt(dot(candidate.radius,candidate.radius));
    for (const auto& box:world.colliders) {
        if (preview.margin<0.) break;
        if (box.pose==part.pose || box.minimum[1]>world.maximum[1]) continue;
        bool nearby=true;
        for (int i=0;i<3;++i)
            if (candidate.center[i]+extent<box.minimum[i] || candidate.center[i]-extent>box.maximum[i]) nearby=false;
        if (nearby) preview.margin=std::min(preview.margin,box_clearance(candidate,transformed_box(box,world.poses.at(box.pose))));
    }
    preview.valid=preview.margin>=0.;
}

bool Scene::target_placement_item() {
    const auto aimed=aimed_inventory_part();
    if (!aimed || !inventory_parts[*aimed].portable_bounds || !map_machine ||
        map_machine->inventory_carried_here(*aimed)) return false;
    if (!use_inventory_part() || !map_machine->inventory_carried_here(*aimed)) return false;
    placement_tool={};
    placement_tool.item=*aimed;
    return true;
}

void Scene::rotate_placement(int axis,double radians) {
    if (!placement_tool.hit || axis<0 || axis>2) return;
    Vec normal{};
    normal[axis]=1.;
    placement_tool.rotation=multiply(rigid(normal,radians,Vec{},Vec{}),placement_tool.rotation);
    aim_placement();
}

bool Scene::retry_card_action() {
    if (!card_retry) return false;
    const auto retry=std::exchange(card_retry,{});
    return retry();
}

bool Scene::confirm_placement() {
    aim_placement();
    if (!map_machine || !map_machine->room_edit_card_ready()) {
        inventory_feedback="Program and install the Room edit card in the game-system rack";
        return false;
    }
    const auto clear=placement_tool.item?map_machine->edit_clearance(placement_tool.margin):MapMachine::Card::refused;
    if (clear==MapMachine::Card::pending) {
        card_retry=[this] { return confirm_placement(); };
        return false;
    }
    if (clear!=MapMachine::Card::answered) {
        inventory_feedback="Aim at a clear support to place the object";
        return false;
    }
    const auto item=*placement_tool.item;
    const auto snapshot=map_machine->inventory_for_reload();
    if (!map_machine->place_portable_item(item)) {
        inventory_feedback="The object is no longer available to place";
        return false;
    }
    portable_state[item]=placement_tool.transform;
    if (!save_portable_items()) {
        portable_state[item]=std::nullopt;
        map_machine->restore_inventory_for_reload(snapshot);
        inventory_feedback="Could not save the object placement";
        return false;
    }
    sync_inventory_poses();
    inventory_feedback=inventory_parts[item].label+" placed";
    placement_tool={};
    return true;
}

bool Scene::save_portable_items() const {
    const auto path=folder/"portable-items.txt", temporary=folder/"portable-items.txt.tmp";
    std::ofstream output(temporary);
    output << "studio-portable-items-v1\n" << std::setprecision(9);
    for (const auto& [item,placement]:portable_state) {
        output << std::quoted(inventory_parts.at(item).identity) << ' ' << bool(placement);
        if (placement) for (const auto value:*placement) output << ' ' << value;
        output << '\n';
    }
    output.close();
    if (!output) return false;
    std::error_code error;
    std::filesystem::rename(temporary,path,error);
    return !error;
}

void Scene::load_portable_items() {
    std::ifstream input(folder/"portable-items.txt");
    std::string schema;
    if (!(input>>schema) || schema!="studio-portable-items-v1") return;
    decltype(portable_state) saved;
    std::string name;
    while (input>>std::quoted(name)) {
        bool placed{};
        if (!(input>>placed)) return;
        std::optional<Mat> transform;
        if (placed) {
            transform.emplace();
            for (auto& value:*transform) if (!(input>>value) || !std::isfinite(value)) return;
            if ((*transform)[3]!=0.f || (*transform)[7]!=0.f || (*transform)[11]!=0.f || (*transform)[15]!=1.f) return;
        }
        const auto found=std::ranges::find(inventory_parts,name,&InventoryPart::identity);
        if (found!=inventory_parts.end() && found->portable_bounds)
            saved.emplace(static_cast<std::size_t>(found-inventory_parts.begin()),transform);
    }
    if (!input.eof()) return;
    portable_state=std::move(saved);
    for (const auto& [item,transform]:portable_state)
        if (!transform) map_machine->use_inventory_part(item);
}

namespace {
constexpr double garden_block_height=.15;
constexpr int garden_layer_limit=3;

Mat garden_block_pose(double height) {
    auto pose=identity;
    pose[13]=static_cast<float>(height);
    return pose;
}
}

void Scene::restore_garden_soil(WalkWorld& world) {
    if (garden_blocks.empty()) return;
    std::ifstream file(folder/"garden-soil.txt");
    std::string schema;
    double soil{};
    if (!(file>>schema>>soil) || !(soil>=0. && soil<=garden_capacity) ||
        (schema!="studio-garden-soil-v1" && schema!="studio-garden-soil-v2")) return;
    std::map<std::string,std::pair<int,double>,std::less<>> layers;
    std::string part;
    int height{};
    while (file>>std::quoted(part)>>height) {
        double eroded{};
        if (schema=="studio-garden-soil-v2" && !(file>>eroded)) return;
        if (height < -garden_layer_limit || height > garden_layer_limit ||
            !(std::abs(height*garden_block_height+eroded)<=garden_layer_limit*garden_block_height+1e-6) ||
            !layers.emplace(part,std::pair{height,eroded}).second) return;
    }
    if (!file.eof()) return;
    garden_soil=soil;
    for (auto& block:garden_blocks) {
        const auto saved=layers.find(block.identity);
        if (saved==layers.end()) continue;
        std::tie(block.layers,block.eroded)=saved->second;
        const auto transform=garden_block_pose(block.layers*garden_block_height+block.eroded);
        world.poses.at(block.pose)=transform;
        for (auto& box:world.colliders) if (box.pose==block.pose) box.update(transform);
    }
}

bool Scene::save_garden_soil() const {
    const auto path=folder/"garden-soil.txt";
    auto temporary=path;
    temporary+=".tmp";
    std::ofstream file(temporary);
    file << "studio-garden-soil-v2 " << std::setprecision(17) << garden_soil << '\n';
    for (const auto& block:garden_blocks) if (block.layers || block.eroded!=0.)
        file << std::quoted(block.identity) << ' ' << block.layers << ' ' << block.eroded << '\n';
    file.close();
    if (!file) return false;
    std::error_code error;
    std::filesystem::rename(temporary,path,error);
    return !error;
}

void Scene::update_garden_block(const GardenBlock& block) {
    const auto transform=garden_block_pose(block.layers*garden_block_height+block.eroded);
    if (local_walk) {
        local_walk->poses.at(block.pose)=transform;
        for (auto& box:local_walk->colliders) if (box.pose==block.pose) box.update(transform);
    } else map_machine->set_inventory_pose(block.pose,transform);
}

void Scene::erode_garden(int zone) {
    if (!erosion_flux) { inventory_feedback="This property has no erosion kernel"; return; }
    std::vector<double> offsets(garden_blocks.size());
    double moved{};
    const auto area=[](const GardenBlock& block) { return (block.right-block.left)*(block.front-block.back); };
    for (const auto& edge:erosion_edges) {
        const auto& a=garden_blocks[edge.a];
        const auto& b=garden_blocks[edge.b];
        if (a.zone!=zone) continue;
        double inputs[3]{}, flux{};
        inputs[erosion_inputs[0]]=a.layers*garden_block_height+a.eroded;
        inputs[erosion_inputs[1]]=b.layers*garden_block_height+b.eroded;
        inputs[erosion_inputs[2]]=edge.spacing;
        erosion_flux(inputs,&flux);
        if (!std::isfinite(flux)) { inventory_feedback="The erosion kernel returned invalid soil movement"; return; }
        const auto volume=flux*std::min({edge.area,area(a),area(b)});
        moved+=std::abs(volume);
        offsets[edge.a]-=volume/area(a);
        offsets[edge.b]+=volume/area(b);
    }
    if (moved<1e-8) { inventory_feedback="No loose soil moved in this bed"; return; }
    for (std::size_t i=0;i<offsets.size();++i) garden_blocks[i].eroded+=offsets[i];
    if (!save_garden_soil()) {
        for (std::size_t i=0;i<offsets.size();++i) garden_blocks[i].eroded-=offsets[i];
        inventory_feedback="Could not save the soil edit";
        return;
    }
    for (std::size_t i=0;i<offsets.size();++i) if (offsets[i]!=0.) update_garden_block(garden_blocks[i]);
    inventory_feedback="Loose soil settled within this bed";
}

bool Scene::edit_garden_soil(int layers) {
    if (!map_machine || garden_blocks.empty()) return false;
    const auto slot=map_machine->inventory_selection();
    const auto slots=map_machine->inventory_slots();
    if (!slot || std::size_t(slot)>slots.size() || !slots[slot-1] ||
        inventory_parts.at(slots[slot-1]-1).identity!=garden_shovel) return false;
    const auto& world=walking();
    const auto eye=world.eye(), forward=heading();
    if (forward[1]>=-.025) return false;
    GardenBlock* hit=nullptr;
    double reach=2.7;
    for (auto& block:garden_blocks) {
        const auto t=(block.base+world.poses.at(block.pose)[13]-eye[1])/forward[1];
        if (t<=0. || t>reach) continue;
        const auto p=eye+forward*t;
        if (p[0]<block.left || p[0]>block.right || p[2]<block.back || p[2]>block.front) continue;
        hit=&block;
        reach=t;
    }
    if (!hit || inventory_ray_blocked(world,eye,forward,reach,hit->pose)) return false;
    if (!layers) { erode_garden(hit->zone); return true; }
    const auto next=hit->layers+layers;
    if (std::abs(next)>garden_layer_limit ||
        std::abs(next*garden_block_height+hit->eroded)>garden_layer_limit*garden_block_height+1e-6) {
        inventory_feedback="Soil block reached its digging limit";
        return true;
    }
    const auto& body=world.position;
    if (layers>0 && body[0]+world.radius>hit->left && body[0]-world.radius<hit->right &&
        body[2]+world.radius>hit->back && body[2]-world.radius<hit->front) {
        inventory_feedback="Step off the block before filling it";
        return true;
    }
    const auto volume=(hit->right-hit->left)*(hit->front-hit->back)*garden_block_height*1000.;
    const auto next_soil=garden_soil-layers*volume;
    if (next_soil<0. || next_soil>garden_capacity) {
        inventory_feedback=layers>0?"The wheelbarrow is out of soil":"The wheelbarrow is full";
        return true;
    }
    const auto previous_soil=garden_soil;
    garden_soil=next_soil;
    hit->layers=next;
    if (!save_garden_soil()) {
        garden_soil=previous_soil;
        hit->layers-=layers;
        inventory_feedback="Could not save the soil edit";
        return true;
    }
    update_garden_block(*hit);
    inventory_feedback=layers>0?"Filled one soil layer":"Dug one soil layer";
    return true;
}

std::optional<Scene::GardenControl> Scene::aimed_garden_control() const {
    if (!irrigation) return {};
    constexpr std::array<Vec,3> bounds{Vec{.20,.21,.10},Vec{.22,.23,.15},Vec{.46,.46,.60}};
    const auto& world=walking();
    const auto eye=world.eye(), forward=heading();
    double nearest=2.;
    std::optional<GardenControl> target;
    for (std::size_t i=0;i<bounds.size();++i) {
        const auto delta=eye-irrigation_controls[i];
        double near=.02, far=nearest;
        for (int axis=0;axis<3 && near<far;++axis) {
            const auto speed=forward[axis], half=bounds[i][axis];
            if (std::abs(speed)<1e-8) {
                if (std::abs(delta[axis])>half) far=0.;
                continue;
            }
            const auto a=(-half-delta[axis])/speed, b=(half-delta[axis])/speed;
            near=std::max(near,std::min(a,b));
            far=std::min(far,std::max(a,b));
        }
        if (near<far && !inventory_ray_blocked(world,eye,forward,near)) {
            nearest=near;
            target=static_cast<GardenControl>(i);
        }
    }
    if (target==GardenControl::wheelbarrow) {
        if (const auto item=aimed_inventory_part(); item && !inventory_parts[*item].chip_board.empty() &&
            std::ranges::find(irrigation->soil_cards,inventory_parts[*item].chip_board,&Irrigation::SoilCard::board)
                !=irrigation->soil_cards.end()) return {};
    }
    return target;
}

void Scene::update_irrigation_cards(WalkWorld& world) const {
    for (const auto& slot:irrigation->slots)
        world.poses.at(slot.pose)=garden_block_pose(slot.region?0.:1024.);
}

bool Scene::save_irrigation() const {
    if (!irrigation) return true;
    const auto& water=*irrigation;
    const auto path=folder/"garden-irrigation.txt", temporary=folder/"garden-irrigation.txt.tmp";
    std::ofstream save(temporary);
    save << "studio-irrigation-v1 " << std::setprecision(17) << water.clock << ' ' << water.total << ' '
         << water.open << ' ' << water.slots.size() << ' ' << water.soil_cards.size() << ' '
         << water.regions.size() << '\n';
    for (const auto& slot:water.slots) save << slot.region << ' ';
    save << '\n';
    for (const auto& card:water.soil_cards) save << card.region << ' ' << std::quoted(card.profile) << '\n';
    for (const auto& [number,region]:water.regions)
        save << number << ' ' << region.phase << ' ' << region.soil << ' ' << region.surface << ' '
             << region.applied << ' ' << region.runoff << '\n';
    save.close();
    if (!save) return false;
    std::error_code error;
    std::filesystem::rename(temporary,path,error);
    return !error;
}

void Scene::restore_irrigation() {
    auto next=*irrigation;
    std::ifstream save(folder/"garden-irrigation.txt");
    std::string schema;
    std::size_t slots{}, cards{}, regions{};
    const auto volume=[](double value) { return std::isfinite(value) && value>=0.; };
    if (!(save >> schema >> next.clock >> next.total >> next.open >> slots >> cards >> regions) ||
        schema!="studio-irrigation-v1" || !volume(next.clock) || !volume(next.total) ||
        slots!=next.slots.size() || cards!=next.soil_cards.size() || regions!=next.regions.size()) return;
    std::set<int> assigned;
    const auto allowed=[&](int id) { return !id || (next.regions.contains(id) && assigned.insert(id).second); };
    for (auto& slot:next.slots) if (!(save>>slot.region) || !allowed(slot.region)) return;
    assigned.clear();
    for (auto& card:next.soil_cards) {
        if (!(save>>card.region>>std::quoted(card.profile)) || !allowed(card.region) ||
            !next.profiles.contains(card.profile)) return;
        card.programmed.reset();
    }
    for (auto& [number,region]:next.regions) {
        int id{};
        if (!(save>>id>>region.phase>>region.soil>>region.surface>>region.applied>>region.runoff) || id!=number ||
            !(volume(region.phase) && region.phase<=next.clock && volume(region.soil) && volume(region.surface) &&
              volume(region.applied) && volume(region.runoff))) return;
    }
    save >> std::ws;
    if (save.eof()) irrigation=std::move(next);
}

bool Scene::send_irrigation(studio::machines::IrrigationOrder order) {
    if (!irrigation || !map_machine) return false;
    order.ticket=++irrigation_ticket;
    if (!map_machine->send_irrigation(order)) { --irrigation_ticket; return false; }
    if (irrigation_fixture_settle) irrigation_fixture_settle();
    return true;
}

bool Scene::set_irrigation_open(bool open) {
    studio::machines::IrrigationOrder order{};
    order.kind=studio::machines::IrrigationOrder::open;
    order.value=open?1.:0.;
    return send_irrigation(order);
}

bool Scene::exchange_irrigation_card(std::size_t slot, int region) {
    auto& water=*irrigation;
    if (slot>=water.slots.size() || (region && !water.regions.contains(region))) return false;
    if (water.slots[slot].region==region) return true;
    studio::machines::IrrigationOrder order{};
    order.kind=studio::machines::IrrigationOrder::exchange;
    order.slot=int(slot);
    order.region=region;
    return send_irrigation(order);
}

bool Scene::run_irrigation_card(std::size_t slot) {
    studio::machines::IrrigationOrder order{};
    order.kind=studio::machines::IrrigationOrder::run;
    order.slot=int(slot);
    return send_irrigation(order);
}

bool Scene::set_soil_card(std::size_t slot, int region, const std::string& profile) {
    auto& water=*irrigation;
    if (slot>=water.soil_cards.size() || (region && !water.regions.contains(region)) ||
        !water.profiles.contains(profile) || profile.size()>=sizeof(studio::machines::IrrigationOrder::profile)) return false;
    const auto other=std::ranges::find(water.soil_cards,region,&Irrigation::SoilCard::region);
    if (region && other!=water.soil_cards.end() && other!=water.soil_cards.begin()+slot) return false;
    studio::machines::IrrigationOrder order{};
    order.kind=studio::machines::IrrigationOrder::soil;
    order.slot=int(slot);
    order.region=region;
    std::copy(profile.begin(),profile.end(),order.profile);
    return send_irrigation(order);
}

bool Scene::take_irrigation() {
    // The irrigation machine runs on the house's own ticks. Here the shell only hands it the beds' rims (how much
    // water each bed's walls hold above its soil, which the shovel changes) and takes its newest state to show.
    if (!irrigation || !map_machine) return false;
    std::map<int,double> rim;
    for (const auto& block:garden_blocks) {
        const auto area=(block.right-block.left)*(block.front-block.back);
        rim[block.zone]+=area*(2.+1000.*std::max(0.,-block.layers*garden_block_height-block.eroded));
    }
    for (const auto& [number,litres]:rim) {
        const auto sent=irrigation_rim_sent.find(number);
        if (sent!=irrigation_rim_sent.end() && sent->second==litres) continue;
        studio::machines::IrrigationOrder order{};
        order.kind=studio::machines::IrrigationOrder::rim;
        order.region=number;
        order.value=litres;
        order.ticket=++irrigation_ticket;
        if (map_machine->send_irrigation(order)) irrigation_rim_sent[number]=litres;
        else --irrigation_ticket;
    }
    auto state=map_machine->take_irrigation();
    if (!state) return false;
    const auto before=irrigation->slots;
    irrigation=std::move(*state);
    // A card that moved shows in its new slot.
    bool moved=before.size()!=irrigation->slots.size();
    for (std::size_t i=0;!moved && i<before.size();++i) moved=before[i].region!=irrigation->slots[i].region;
    if (moved)
        for (const auto& card:irrigation->slots) {
            const auto transform=garden_block_pose(card.region?0.:1024.);
            if (local_walk) local_walk->poses.at(card.pose)=transform;
            else map_machine->set_inventory_pose(card.pose,transform);
        }
    if (irrigation->save_due && !save_irrigation()) inventory_feedback="Could not save irrigation state";
    return true;
}

void Scene::settle_irrigation() {
    if (!map_machine || !irrigation) return;
    for (int turn=0;turn<2400 && irrigation->answered<irrigation_ticket;++turn) {
        map_machine->idle(1./120.);
        take_irrigation();
    }
    if (irrigation->answered<irrigation_ticket)
        throw std::runtime_error("The irrigation machine did not apply its orders");
}

void Scene::advance_irrigation(double seconds) {
    // Verification only: run the house until the garden's clock has carried the irrigation the given time.
    if (!map_machine || !irrigation) return;
    const auto start=irrigation->clock;
    for (int turn=0;turn<20000 && irrigation->clock<start+seconds-1e-9;++turn) {
        map_machine->idle(1./120.);
        take_irrigation();
    }
    if (irrigation->clock<start+seconds-1e-9)
        throw std::runtime_error("The irrigation machine's clock did not advance");
}

bool Scene::aimed_game_io() const {
    if (!game_io) return false;
    const auto& world=walking();
    const auto eye=world.eye(), ray=heading(), delta=game_io->position-eye;
    const auto distance=dot(delta,ray);
    const auto offset=delta-ray*distance;
    return distance>0. && distance<1.65 && dot(offset,offset)<.036 &&
           !inventory_ray_blocked(world,eye,ray,distance-.07);
}

bool Scene::aimed_game_receiver() const {
    if (!game_io || !map_machine || !map_machine->has_ai_receivers()) return false;
    const auto& world=walking();
    const auto eye=world.eye(), ray=heading();
    return std::ranges::any_of(game_io->receivers,[&](const auto& receiver) {
        if (receiver.pose<=0) return false;
        const auto offset=point(world.poses.at(receiver.pose),receiver.at)-eye;
        const auto distance=dot(offset,ray);
        const auto miss=offset-ray*distance;
        return distance>0. && distance<1.65 && dot(miss,miss)<.00065 &&
            !inventory_ray_blocked(world,eye,ray,distance-.055);
    });
}

void Scene::restore_game_receivers() {
    if (!game_io || !map_machine || !map_machine->has_ai_receivers()) return;
    for (const auto& receiver:game_io->receivers)
        if (receiver.pose<=0 || std::size_t(receiver.pose)>=walking().poses.size())
            throw std::runtime_error("Game I/O is missing a physical receiver plug");
    std::ifstream state(folder/"game-io-receivers.txt");
    std::string version;
    if (state && (!(state>>version>>game_io->swapped) || version!="studio-receivers-v1"))
        throw std::runtime_error("Invalid saved Game I/O receivers");
    map_machine->set_ai_receivers_swapped(game_io->swapped);
}

bool Scene::swap_game_receivers() {
    if (!aimed_game_receiver()) return false;
    const auto temporary=folder/"game-io-receivers.txt.tmp";
    std::ofstream state(temporary);
    state << "studio-receivers-v1 " << !game_io->swapped << '\n';
    state.close();
    std::error_code error;
    if (state) std::filesystem::rename(temporary,folder/"game-io-receivers.txt",error);
    if (!state || error) {
        inventory_feedback="Could not save the Game I/O receiver positions";
        return true;
    }
    restore_game_receivers();
    sync_inventory_poses();
    inventory_feedback=game_io->swapped ? "AI receiver → Player · Human receiver → Resident" :
                                         "AI receiver → Resident · Human receiver → Player";
    return true;
}

bool Scene::aimed_weather_ladder() const {
    if (!roof_weather) return false;
    const auto& weather=*roof_weather;
    const auto eye=walking().eye();
    const auto ray=heading();
    const auto aimed=[&](const Vec& target,const Vec& landing) {
        if (std::abs(eye[1]-landing[1])>.9) return false;
        const auto offset=target-eye;
        const auto distance=dot(offset,ray);
        const auto miss=offset-ray*distance;
        return distance>0. && distance<1.8 && dot(miss,miss)<.34*.34 &&
               !inventory_ray_blocked(walking(),eye,ray,distance-.08);
    };
    return aimed(weather.bottom,weather.ground_eye) || aimed(weather.top,weather.roof_eye);
}

bool Scene::use_weather_control() {
    if (!aimed_weather_ladder()) return false;
    const auto& weather=*roof_weather;
    const auto roof=std::abs(walking().eye()[1]-weather.roof_eye[1])<.9;
    auto destination=roof?weather.ground_eye:weather.roof_eye;
    destination[1]+=walking().height()-1.65;
    send({WalkOperation::stop});
    send({WalkOperation::place,{destination[0],destination[1],destination[2]}});
    inventory_feedback=roof?"Climbed down from the roof weather station":"Climbed to the roof weather station";
    return true;
}

bool Scene::step_weather(double elapsed) {
    if (!roof_weather || !map_machine || lights.empty()) return false;
    auto& weather=*roof_weather;
    // The vane's saved settings, once, on the heavens' vane port.
    if (!vane_published && weather_vane_face) {
        std::ifstream saved(folder/"vane-state.txt");
        std::string schema;
        std::array<double,3> settings{};
        if (saved >> schema >> settings[0] >> settings[1] >> settings[2] && schema=="studio-vane-v1" &&
            std::ranges::all_of(settings,[](double v) { return std::isfinite(v); })) vane=settings;
        publish_vane();
    }
    // The heavens' sky, off its port: the outdoor light's direction and strength, and the rain.
    if (!map_machine->take_sky()) return false;
    const auto& sky=*map_machine->sky();
    const Vec direction{sky.light[0],sky.light[1],sky.light[2]};
    if (!sun_base_color) sun_base_color=lights.front().color;
    const Vec color{(*sun_base_color)[0]*sky.light_color[0],(*sun_base_color)[1]*sky.light_color[1],
                    (*sun_base_color)[2]*sky.light_color[2]};
    const bool changed=direction!=sun_direction || lights.front().intensity!=sky.light_intensity ||
                       lights.front().color!=color;
    map_machine->take_sky_texture();
    map_machine->take_cloud_texture();
    sun_direction=direction;
    lights.front().color=color;
    if (!grouped_lights.empty()) grouped_lights.front().color=color;
    lights.front().intensity=sky.light_intensity;
    if (!grouped_lights.empty()) grouped_lights.front().intensity=sky.light_intensity;
    weather.rain_mm_h=sky.rain_mm_h;
    return changed;
}

void Scene::restore_pond(WalkWorld& world) {
    if (!pond) return;
    auto& p=*pond;
    if (p.water_pose<=0 || p.jet_pose<=0 || std::size_t(std::max(p.water_pose,p.jet_pose))>=world.poses.size())
        throw std::runtime_error("Pond parts have no pose");
    restore_pond_settings();
    world.poses[p.water_pose][13]=float((p.liters-p.initial)/(p.area*1000.));
    world.poses[p.jet_pose][13]=1024.f;
    if (p.float_pose>0) world.poses.at(p.float_pose)[13]=world.poses[p.water_pose][13];
}

void Scene::restore_pond_settings() {
    auto& p=*pond;
    p.liters=p.initial;
    std::ifstream input(folder/"pond-state.txt");
    if (!input) return;
    std::string schema;
    if (!(input>>schema>>p.liters>>p.supply) || !(p.liters>=0. && p.liters<=p.capacity))
        throw std::runtime_error("Invalid saved pond state");
    if (schema=="studio-pond-v3") {
        if (!(input>>p.phase>>p.float_contact>>std::quoted(p.clock_source)))
            throw std::runtime_error("Invalid saved pond clock patch");
    } else if (schema=="studio-pond-v1" || schema=="studio-pond-v2") {
        bool music{};
        if (!(input>>music>>p.phase) || (schema=="studio-pond-v2" && !(input>>p.float_contact)))
            throw std::runtime_error("Invalid legacy pond state");
        p.clock_source=music && map_machine?map_machine->next_pond_clock_source({}):std::string{};
    } else {
        throw std::runtime_error("Unknown saved pond format");
    }
    if (!std::isfinite(p.phase)) throw std::runtime_error("Invalid saved pond phase");
}

bool Scene::save_pond() const {
    if (!pond) return true;
    const auto path=folder/"pond-state.txt", pending=folder/"pond-state.txt.tmp";
    std::ofstream out(pending);
    out << "studio-pond-v3 " << std::setprecision(17) << pond->liters << ' ' << pond->supply << ' '
        << pond->phase << ' ' << pond->float_contact << ' ' << std::quoted(pond->clock_source) << '\n';
    out.close();
    if (!out) return false;
    std::error_code error;
    std::filesystem::rename(pending,path,error);
    return !error && save_pond_terrain();
}

bool Scene::aimed_pond_clock() const {
    if (!pond || !map_machine) return false;
    const auto& world=walking();
    const auto eye=world.eye(), ray=heading();
    const auto offset=pond->clock_contact.value_or(pond->program)-eye;
    const auto depth=dot(offset,ray);
    const auto miss=offset-ray*depth;
    const auto radius=pond->clock_contact?.105:.25;
    if (depth<=0. || depth>=1.9 || dot(miss,miss)>=radius*radius ||
        inventory_ray_blocked(world,eye,ray,depth-.08)) return false;
    const auto part=aimed_inventory_part();
    return !part || inventory_parts[*part].chip_board.empty();
}

bool Scene::use_pond_control() {
    if (!pond) return false;
    if (const auto part=aimed_inventory_part(); part && !inventory_parts[*part].chip_board.empty()) return false;
    auto& p=*pond;
    const auto& world=walking();
    const auto eye=world.eye(), ray=heading();
    const auto hits=[&](const Vec& at,double radius) {
        const auto offset=at-eye;
        const auto distance=dot(offset,ray);
        const auto miss=offset-ray*distance;
        return distance>0. && distance<1.9 && dot(miss,miss)<radius*radius;
    };
    if (pond_terrain && pond_terrain->spill_control && hits(*pond_terrain->spill_control,.082)) {
        auto& terrain=*pond_terrain;
        const int previous=terrain.spill_steps;
        terrain.spill_steps=previous==0?8:previous<=8?16:0;
        if (!save_pond_terrain()) {
            terrain.spill_steps=previous;
            inventory_feedback="Could not save the spill selector";
        } else inventory_feedback=terrain.spill_steps==0?"Pond spill held":
                                  terrain.spill_steps<=8?"Pond spill limited":"Pond spill open";
        return true;
    }
    if (hits(p.shutoff,.14)) {
        if (!set_pond_supply(!p.supply)) inventory_feedback="Could not turn the pond shutoff";
        else inventory_feedback=p.supply?"Pond city-water shutoff open":"Pond city-water shutoff closed";
        return true;
    }
    if (aimed_pond_clock()) {
        auto previous=p.clock_source;
        p.clock_source=map_machine->next_pond_clock_source(previous);
        if (!save_pond()) {
            p.clock_source=std::move(previous);
            inventory_feedback="Could not save the pond clock patch";
        } else {
            inventory_feedback=p.clock_source.empty()?"Pond clock: local":
                                               "Pond clock patched to "+p.clock_source;
        }
        return true;
    }
    return false;
}

bool Scene::send_pond(studio::machines::PondOrder order) {
    if (!pond || !map_machine) return false;
    order.ticket=++pond->ticket;
    if (!map_machine->send_pond(order)) { --pond->ticket; return false; }
    if (pond_fixture_settle) pond_fixture_settle();
    return true;
}

void Scene::send_pond_restore() {
    if (!pond) return;
    studio::machines::PondOrder order{};
    order.kind=studio::machines::PondOrder::restore;
    order.value={pond->liters,pond->supply?1.:0.,pond->phase,pond->float_contact?1.:0.};
    send_pond(order);
}

void Scene::draw_pond(double litres) {
    // Water the other pond systems take from the fountain's pond (or return): shown at once, sent as an order.
    if (!pond || litres==0.) return;
    pond->liters=std::clamp(pond->liters+litres,0.,pond->capacity);
    studio::machines::PondOrder order{};
    order.kind=studio::machines::PondOrder::draw;
    order.value[0]=litres;
    order.ticket=++pond->ticket;
    if (!map_machine || !map_machine->send_pond(order)) --pond->ticket;
}

void Scene::set_pond_level(double litres) {
    studio::machines::PondOrder order{};
    order.kind=studio::machines::PondOrder::level;
    order.value[0]=litres;
    send_pond(order);
}

bool Scene::set_pond_supply(bool open) {
    if (!pond) return false;
    studio::machines::PondOrder order{};
    order.kind=studio::machines::PondOrder::supply;
    order.value[0]=open?1.:0.;
    if (!send_pond(order)) return false;
    pond->supply=open;
    return true;
}

void Scene::settle_pond() {
    if (!map_machine || !pond) return;
    for (int turn=0;turn<2400 && (!pond->state || pond->state->answered<pond->ticket);++turn) {
        map_machine->idle(1./120.);
        step_pond(0.);
    }
    if (!pond->state || pond->state->answered<pond->ticket)
        throw std::runtime_error("The pond fountain did not apply its orders");
}

void Scene::advance_pond(double seconds) {
    // Verification only: run the house until the pond's clock has carried the fountain the given time.
    if (!map_machine || !pond) return;
    const auto start=pond->state?pond->state->clock:0.;
    for (int turn=0;turn<20000 && (!pond->state || pond->state->clock<start+seconds-1e-9);++turn) {
        map_machine->idle(1./120.);
        step_pond(0.);
    }
    if (!pond->state || pond->state->clock<start+seconds-1e-9)
        throw std::runtime_error("The pond fountain's clock did not advance");
}

bool Scene::step_pond(double dt) {
    // The fountain runs on the house's own ticks. Here the shell hands it the hand's patch and fitted cards, steps the
    // pond terrain (not yet a machine) on the pond room's time, and takes the fountain's newest state to show.
    if (!pond || !map_machine) return false;
    auto& p=*pond;
    if (const auto seconds=map_machine->room_seconds("pond")) {
        dt=p.room_seconds ? std::max(0.,*seconds-*p.room_seconds) : 0.;
        p.room_seconds=*seconds;
    }
    const bool terrain_changed=step_pond_terrain(dt);
    // DEFECT: the patched tone's clock, read by the shell until the tone generators send it on a contact.
    const auto tone=p.clock_source.empty()?std::optional<double>{}:map_machine->pond_clock_hz(p.clock_source);
    const int mode=p.clock_source.empty()?0:tone?2:1;
    const double hz=tone.value_or(0.);
    if (mode!=p.tone_mode_sent || hz!=p.tone_hz_sent) {
        studio::machines::PondOrder order{};
        order.kind=studio::machines::PondOrder::tone;
        order.value[0]=mode;
        order.value[1]=hz;
        if (map_machine->send_pond(order)) p.tone_mode_sent=mode, p.tone_hz_sent=hz;
    }
    for (std::size_t k=0;k<p.kernels.size();++k) {
        if (p.kernels[k].board.empty()) continue;
        const int fitted=map_machine->socket_card_active(p.kernels[k].board);
        if (fitted==p.fitted_sent[k]) continue;
        studio::machines::PondOrder order{};
        order.kind=studio::machines::PondOrder::fitted;
        order.stage=int(k);
        order.value[0]=fitted;
        order.ticket=++p.ticket;
        if (map_machine->send_pond(order)) p.fitted_sent[k]=fitted;
        else --p.ticket;
    }
    const auto state=map_machine->take_pond();
    if (!state) return terrain_changed;
    p.state=*state;
    p.liters=state->liters;
    p.flow=state->flow;
    p.fill_flow=state->fill_flow;
    p.phase=state->phase;
    p.float_contact=state->float_contact;
    p.supply=state->supply;
    auto water=identity, jet=identity;
    water[13]=float((p.liters-p.initial)/(p.area*1000.));
    if (p.flow<.015) jet[13]=1024.f;
    else {
        const auto scale=std::clamp(p.flow/.23,.05,2.);
        jet[5]=float(scale);
        jet[13]=float(p.jet_origin[1]*(1.-scale));
    }
    map_machine->set_inventory_pose(p.water_pose,water);
    map_machine->set_inventory_pose(p.jet_pose,jet);
    if (p.float_pose) map_machine->set_inventory_pose(p.float_pose,water);
    if (state->save_due) save_pond();
    return true;
}

namespace {
Mat soil_box(Vec center,Vec size) {
    auto pose=identity;
    for (int axis=0;axis<3;++axis) {
        pose[axis*5]=float(size[axis]);
        pose[12+axis]=float(center[axis]);
    }
    return pose;
}

Mat buried_pose() {
    auto pose=identity;
    pose[13]=1024.f;
    return pose;
}

Mat excavation_cell_pose(const Scene::Excavation::Cell& cell) {
    if (cell.mass<=1e-7) return buried_pose();
    auto center=cell.center, size=cell.size;
    size[1]*=cell.height;
    center[1]+=(size[1]-cell.size[1])*.5+cell.falling;
    return soil_box(center,size);
}
}

void Scene::update_excavation(Excavation& site,WalkWorld* initial) {
    const auto install=[&](int pose,const Mat& transform) {
        if (auto* world=initial?initial:local_walk.get()) {
            world->poses.at(pose)=transform;
            for (auto& collider:world->colliders) if (collider.pose==pose) collider.update(transform);
        } else map_machine->set_inventory_pose(pose,transform);
    };
    const auto wall=std::ranges::find(wall_press.targets,site.wall,&WallPress::Target::key);
    if (wall==wall_press.targets.end()) throw std::runtime_error("Excavation has no retaining wall");
    if (site.open)
        for (const auto& member:wall->members) if (!member.mode) install(member.pose,buried_pose());
    for (const auto& cell:site.cells) install(cell.pose,excavation_cell_pose(cell));
    double weighted_area{};
    for (const auto& tile:site.spoil) weighted_area+=tile.width*tile.depth*tile.weight;
    for (const auto& tile:site.spoil) {
        const auto rise=weighted_area?site.mound*tile.weight/weighted_area:0.;
        install(tile.pose,rise>1e-7?soil_box({tile.x,site.grade+rise*.5-.006,tile.z},
                    {tile.width,rise,tile.depth}):buried_pose());
    }
}

bool Scene::save_excavations() const {
    if (excavations.empty()) return true;
    const auto path=folder/"basement-soil.txt", temporary=folder/"basement-soil.txt.tmp";
    std::ofstream output(temporary);
    output << "studio-basement-soil-v1\n" << std::setprecision(17);
    for (const auto& site:excavations) if (site.open) {
        output << std::quoted(site.wall) << ' ' << site.cells.size() << ' ' << site.cavity << ' ' << site.mound;
        for (const auto& cell:site.cells) output << ' ' << cell.mass << ' ' << cell.height;
        output << '\n';
    }
    output.close();
    if (!output) return false;
    std::error_code error;
    std::filesystem::rename(temporary,path,error);
    return !error;
}

void Scene::restore_excavations(WalkWorld& world) {
    if (excavations.empty()) return;
    for (const auto& site:excavations) {
        const auto valid=[&](const auto& instance) { return std::size_t(instance.pose)<world.poses.size(); };
        if (site.cells.empty() || site.cells.size()%site.layers || site.spoil.empty() ||
            !std::ranges::all_of(site.cells,valid) || !std::ranges::all_of(site.spoil,valid))
            throw std::runtime_error("Excavation meshes are incomplete");
    }
    std::ifstream input(folder/"basement-soil.txt");
    if (input) {
        auto saved=excavations;
        std::string schema,key;
        if (!(input>>schema) || schema!="studio-basement-soil-v1")
            throw std::runtime_error("Invalid basement soil save");
        while (input>>std::quoted(key)) {
            const auto site=std::ranges::find(saved,key,&Excavation::wall);
            std::size_t count{};
            if (site==saved.end() || site->open || !(input>>count>>site->cavity>>site->mound) ||
                !count || count>site->cells.size() || count%site->layers ||
                !(site->cavity>=0.) || !(site->mound>=0.) ||
                !std::isfinite(site->cavity) || !std::isfinite(site->mound))
                throw std::runtime_error("Basement soil save does not match its excavation site");
            for (auto& cell:std::span(site->cells).first(count))
                if (!(input>>cell.mass>>cell.height) || !(cell.mass>=0. && cell.mass<=1.) ||
                    !(cell.height>=0. && cell.height<=cell.mass))
                    throw std::runtime_error("Invalid saved underground cell");
            site->open=true;
        }
        if (!input.eof()) throw std::runtime_error("Could not read the basement soil save");
        excavations=std::move(saved);
    }
    for (auto& site:excavations) update_excavation(site,&world);
}

bool Scene::open_excavation() {
    if (equipped_edit_tool()!="room") return false;
    if (wall_press.active) {
        inventory_feedback="Release the wall press before opening the ground";
        return true;
    }
    const auto* wall=aimed_wall_press();
    if (!wall) return false;
    if (wall->has_opening) {
        inventory_feedback="Delete the doorway before removing this wall";
        return true;
    }
    const auto site=std::ranges::find(excavations,wall->key,&Excavation::wall);
    if (site==excavations.end()) {
        inventory_feedback="Aim at a basement wall with clear ground behind it";
        return true;
    }
    if (site->open) return false;
    if (!map_machine || !map_machine->excavation_ready()) {
        inventory_feedback="Fabricate and install the Room Edit card with basement soil support";
        return true;
    }
    site->open=true;
    if (!save_excavations()) {
        site->open=false;
        inventory_feedback="Could not save the basement opening";
        return true;
    }
    update_excavation(*site);
    inventory_feedback="Wall removed. Equip the shovel and press E on the exposed soil.";
    return true;
}

bool Scene::dig_excavation() {
    if (!map_machine || garden_shovel.empty()) return false;
    const auto selected=map_machine->inventory_selection();
    const auto slots=map_machine->inventory_slots();
    if (!selected || std::size_t(selected)>slots.size() || !slots[selected-1] ||
        inventory_parts.at(slots[selected-1]-1).identity!=garden_shovel) return false;
    if (dig_pond_terrain()) return true;
    const auto& world=walking();
    const auto eye=world.eye(), ray=heading();
    Excavation* target=nullptr;
    Excavation::Cell* block=nullptr;
    double reach=2.7;
    for (auto& site:excavations) if (site.open) for (auto& cell:site.cells) {
        if (cell.mass<=1e-7) continue;
        const auto pose=excavation_cell_pose(cell);
        const PlacementBox box{{pose[12],pose[13],pose[14]},{pose[0]*.5,pose[5]*.5,pose[10]*.5},
                               {Vec{1,0,0},Vec{0,1,0},Vec{0,0,1}}};
        if (const auto hit=placement_ray(box,eye,ray,reach)) {
            reach=hit->first;
            target=&site;
            block=&cell;
        }
    }
    if (!block || inventory_ray_blocked(world,eye,ray,reach-.02,block->pose)) return false;
    const auto volume=block->size[0]*block->size[1]*block->size[2];
    MapMachine::SoilResult settled{};
    const auto card=map_machine->edit_soil({block->mass,0.,1.,target->packing,volume,target->cavity},settled);
    if (card==MapMachine::Card::pending) {
        card_retry=[this] { return dig_excavation(); };
        return true;
    }
    const auto* result=card==MapMachine::Card::answered?&settled:nullptr;
    if (!result || result->mass!=0. || result->overhead!=0. || result->mound<0. ||
        result->mound>volume*2. || result->cavity<0. || result->cavity>target->cavity) {
        inventory_feedback="The installed Room Edit card could not settle this soil";
        return true;
    }
    const auto previous=*block;
    const auto mound=target->mound, cavity=target->cavity;
    block->mass=block->height=block->falling=0.;
    target->mound+=result->mound;
    target->cavity=result->cavity;
    if (!save_excavations()) {
        *block=previous;
        target->mound=mound;
        target->cavity=cavity;
        inventory_feedback="Could not save the underground soil";
        return true;
    }
    update_excavation(*target);
    inventory_feedback="Dug a basement soil block";
    return true;
}

void Scene::PondTerrain::Law::evaluate(std::span<const double> input,std::span<double> output) const {
    std::array<double,9> fields{}, result{};
    for (std::size_t pin=0; pin<input.size(); ++pin) fields[inputs[pin]]=input[pin];
    run(fields.data(),result.data());
    for (std::size_t pin=0; pin<output.size(); ++pin) output[pin]=result[outputs[pin]];
}

std::size_t Scene::PondTerrain::index(std::size_t x,std::size_t y,std::size_t z) const {
    return (x*geometry.dimensions[2]+z)*geometry.dimensions[1]+y;
}

void Scene::PondTerrain::initialize_survey() {
    regions.push_back({{},0,geometry});
    const auto [nx,ny,nz]=geometry.dimensions;
    for (std::uint32_t x=0;x<nx;++x) for (std::uint32_t z=0;z<nz;++z)
        for (std::uint32_t y=0;y<ny;++y) {
            auto& cell=cells[index(x,y,z)];
            cell.at={int(x),int(y),int(z)};
            free_poses.push_back({cell.soil_pose,cell.water_pose});
            cell.soil_pose=cell.water_pose=0;
        }
}

auto Scene::PondTerrain::leaf_base(Address at) const -> Address {
    const int side=quadrants.empty()?int(geometry.dimensions[0]):int(quadrants.front().size);
    for (int axis=0;axis<3;++axis) {
        const int period=axis==1?int(geometry.dimensions[1]):side;
        // Floor division is essential on the negative side of every seam.
        at[axis]-=(at[axis]%period+period)%period;
    }
    return at;
}

std::size_t Scene::PondTerrain::find(Address at) const {
    const auto [x,y,z]=at;
    const auto [nx,ny,nz]=geometry.dimensions;
    if (y>=int(ny)) return absent;
    if (x>=0 && y>=0 && z>=0 && x<int(nx) && z<int(nz)) return index(x,y,z);
    const auto key=leaf_base(at);
    const auto found=leaves.find(key);
    if (found==leaves.end()) return absent;
    const auto& region=regions[found->second];
    return region.first+((x-key[0])*region.packet.dimensions[2]+z-key[2])*ny+(y-key[1]);
}

std::size_t Scene::PondTerrain::ensure(Address at) {
    const auto known=find(at);
    if (known!=absent || at[1]>=int(geometry.dimensions[1])) return known;
    const auto base=leaf_base(at);
    const int side=quadrants.empty()?int(geometry.dimensions[0]):int(quadrants.front().size);
    const auto page=regions.size();
    auto& region=regions.emplace_back();
    leaves.emplace(base,page);
    region.base=base;
    region.first=cells.size();
    auto& frame=region.packet;
    frame.site=geometry.site;
    frame.origin=geometry.origin+Vec{double(base[0]),double(base[1]),double(base[2])}*geometry.spacing;
    frame.spacing=geometry.spacing;
    frame.dimensions={std::uint32_t(side),geometry.dimensions[1],std::uint32_t(side)};
    cells.resize(region.first+frame.cells());
    std::size_t n=0;
    for (int x=0;x<side;++x) for (int z=0;z<side;++z) for (int y=0;y<int(frame.dimensions[1]);++y) {
        const auto i=region.first+n++;
        auto& cell=cells[i];
        cell.at={base[0]+x,base[1]+y,base[2]+z};
        cell.region=page;
        if (aquarium && aquarium->installed && shell_damage<1. && aquarium->intersects(cell_center(i),geometry.spacing*.5)) {
            cell.mass=cell.height=0.;
            TerrainGeometry::set(frame.sealed,i-region.first);
        }
    }
    return find(at);
}

std::size_t Scene::PondTerrain::neighbor(std::size_t i,int face) const {
    auto at=cells[i].at;
    for (int d=0;d<3;++d) at[d]+=directions[face][d];
    return find(at);
}

bool Scene::PondTerrain::sealed(std::size_t i) const {
    const auto& region=regions[cells[i].region];
    return TerrainGeometry::contains(region.packet.sealed,i-region.first);
}

void Scene::PondTerrain::mark(std::size_t i) {
    const auto& c=cells[i];
    if (c.height<1.-1e-8 || c.standing>1e-8) frontier.insert(i);
    else frontier.erase(i);
}

void Scene::PondTerrain::expose(std::size_t i) {
    mark(i);
    if (!frontier.contains(i) || sealed(i)) return;
    const auto at=cells[i].at;
    for (const auto& d:directions) ensure({at[0]+d[0],at[1]+d[1],at[2]+d[2]});
}

Vec Scene::PondTerrain::cell_center(std::size_t i) const {
    const auto& at=cells[i].at;
    return geometry.origin+Vec{at[0]+.5,at[1]+.5,at[2]+.5}*geometry.spacing;
}

bool Scene::PondTerrain::Aquarium::intersects(const Vec& center,double half) const {
    if (stack && center[1]-half<anchor[1]-stack->collar && center[1]+half>anchor[1]-stack->collar-stack->depth) {
        const double x=std::max(0.,std::abs(center[0]-anchor[0])-half);
        const double z=std::max(0.,std::abs(center[2]-anchor[2])-half);
        if (x*x+z*z<std::pow(stack->tank+.065,2.)) return true;
    }
    for (const auto& [low,high]:clearance)
        if (center[0]+half>low[0] && center[0]-half<high[0] && center[1]+half>low[1] &&
            center[1]-half<high[1] && center[2]+half>low[2] && center[2]-half<high[2]) return true;
    return false;
}

// Physics cells persist independently of the finite mesh pool. A virgin solid
// needs a pose only when a surface cut, void or liquid exposes it to the walk.
void Scene::refresh_terrain(WalkWorld* initial) {
    auto& t=*pond_terrain;
    const auto& grid=t.geometry;
    const Vec focus=initial?initial->position:walking().position;
    const int top=int(grid.dimensions[1])-1;
    std::set<std::size_t> visible;
    for (const auto& [xz,_]:t.cuts) {
        const auto i=t.find({xz.first,top,xz.second});
        if (i!=t.absent) visible.insert(i);
    }
    for (std::size_t x=0;x<grid.dimensions[0];++x) for (std::size_t z=0;z<grid.dimensions[2];++z) {
        const auto i=t.index(x,top,z);
        const auto delta=t.cell_center(i)-t.center;
        if (delta[0]*delta[0]+delta[2]*delta[2]<=std::pow(t.intake_radius+grid.spacing,2.)) visible.insert(i);
    }
    for (auto i:t.frontier) {
        const auto& cell=t.cells[i];
        if (cell.height>1e-6 || cell.standing>1e-6) visible.insert(i);
        for (int face=0;face<6;++face) {
            const auto j=t.neighbor(i,face);
            if (j!=t.absent && t.cells[j].height>1e-6) visible.insert(j);
        }
    }
    const auto capacity=t.free_poses.size()+t.displayed.size();
    t.clipped=visible.size()>capacity;
    if (t.clipped) {
        std::vector<std::pair<double,std::size_t>> nearest;
        for (auto i:visible) {
            const auto d=t.cell_center(i)-focus;
            nearest.emplace_back(dot(d,d),i);
        }
        std::nth_element(nearest.begin(),nearest.begin()+capacity,nearest.end());
        visible.clear();
        for (std::size_t n=0;n<capacity;++n) visible.insert(nearest[n].second);
    }
    t.last_focus=focus;
    const auto hide=[&](int pose) {
        if (initial) initial->poses.at(pose)=buried_pose();
        else map_machine->set_inventory_pose(pose,buried_pose());
    };
    if (initial) {
        for (auto pair:t.free_poses) for (int pose:pair) hide(pose);
        // The same boxes support the feet and stop horizontal tunnel traversal.
        std::set<int> soil;
        for (auto pair:t.free_poses) soil.insert(pair[0]);
        for (auto& box:initial->colliders) if (soil.contains(box.pose)) box.surface=false;
    }
    for (auto i:t.displayed) if (!visible.contains(i)) {
        auto& c=t.cells[i];
        hide(c.soil_pose);
        hide(c.water_pose);
        t.free_poses.push_back({c.soil_pose,c.water_pose});
        c.soil_pose=c.water_pose=0;
    }
    for (auto i:visible) if (!t.displayed.contains(i)) {
        auto& c=t.cells[i];
        const auto pair=t.free_poses.back();
        t.free_poses.pop_back();
        c.soil_pose=pair[0];
        c.water_pose=pair[1];
        update_pond_cell(i,initial);
    }
    t.displayed.swap(visible);
    double bottom=grid.origin[1];
    for (const auto& region:t.regions) bottom=std::min(bottom,region.packet.origin[1]);
    if (initial) initial->minimum[1]=std::min(initial->minimum[1],bottom-grid.spacing);
    else map_machine->extend_terrain_depth(bottom-grid.spacing);
}

void Scene::update_pond_cell(std::size_t i,WalkWorld* initial) {
    const auto& terrain=*pond_terrain;
    const auto& cell=terrain.cells[i];
    if (!cell.soil_pose) return;
    const auto side=terrain.geometry.spacing;
    const auto center=terrain.cell_center(i);
    const auto bottom=center[1]-side*.5;
    const auto install=[&](int pose,const Mat& transform) {
        if (!initial) { map_machine->set_inventory_pose(pose,transform); return; }
        initial->poses.at(pose)=transform;
        for (auto& box:initial->colliders) if (box.pose==pose) box.update(transform);
    };
    const auto soil=cell.height*side;
    const auto water=std::min(side-soil,cell.standing/(1000.*side*side));
    install(cell.soil_pose,soil>1e-6?soil_box({center[0],bottom+soil*.5,center[2]},{side,soil,side}):buried_pose());
    install(cell.water_pose,water>1e-5?soil_box({center[0],bottom+soil+water*.5,center[2]},{side,water,side}):buried_pose());
}

bool Scene::save_pond_terrain() const {
    if (!pond_terrain) return true;
    const auto& terrain=*pond_terrain;
    const auto file=folder/"pond-terrain.txt", temporary=folder/"pond-terrain.txt.tmp";
    std::ofstream output(temporary);
    output<<"studio-pond-terrain-v6 "<<terrain.geometry.site<<' '<<terrain.geometry.cells()<<' '
          <<std::setprecision(17)<<terrain.spoil<<' '<<terrain.damage<<' '<<terrain.open<<' '
          <<terrain.spill_steps<<' '<<pond->liters<<' '<<terrain.shell_damage;
    for (const auto& clock:terrain.clocks) output<<' '<<clock.interval<<' '<<clock.step<<' '<<clock.elapsed;
    output<<'\n';
    if (terrain.aquarium && terrain.aquarium->installed && terrain.aquarium->stack) {
        const auto& a=*terrain.aquarium->stack;
        output<<1<<' '<<a.lock_l<<' '<<a.tank_l<<' '<<a.extension<<' '<<a.target<<'\n';
    } else output<<"0\n";
    output<<terrain.cuts.size()<<'\n';
    for (const auto& [at,depth]:terrain.cuts) output<<at.first<<' '<<at.second<<' '<<depth<<'\n';
    const auto write_cell=[&](const auto& cell) {
        output<<cell.mass<<' '<<cell.height<<' '<<cell.pore<<' '<<cell.standing<<'\n';
    };
    for (std::size_t i=0;i<terrain.geometry.cells();++i) write_cell(terrain.cells[i]);
    output<<terrain.regions.size()-1<<'\n';
    for (std::size_t n=1;n<terrain.regions.size();++n) {
        const auto& page=terrain.regions[n];
        const auto [x,y,z]=page.base;
        output<<x<<' '<<y<<' '<<z<<'\n';
        for (std::size_t k=0;k<page.packet.cells();++k) {
            const auto& cell=terrain.cells[page.first+k];
            if (cell.mass==1. && cell.height==1. && !cell.pore && !cell.standing) continue;
            output<<k<<' ';
            write_cell(cell);
        }
        output<<-1<<'\n';
    }
    output.close();
    if (!output) return false;
    std::error_code error;
    std::filesystem::rename(temporary,file,error);
    return !error;
}

void Scene::load_pond_terrain(WalkWorld& world) {
    if (!pond_terrain) return;
    auto& terrain=*pond_terrain;
    const auto valid=[&](int pose) { return std::size_t(pose)<world.poses.size(); };
    if (!pond || terrain.cells.size()!=terrain.geometry.cells() || !valid(terrain.floor_pose))
        throw std::runtime_error("The pond terrain meshes do not match their region");
    for (auto& law:terrain.laws) {
        if (&law==&terrain.laws[2] && law.library.empty() && !(terrain.aquarium && terrain.aquarium->stack)) continue;
        law.object.reset(SDL_LoadObject((folder/law.library).string().c_str()));
        if (law.object) law.run=reinterpret_cast<PhysicsLaw>(SDL_LoadFunction(law.object.get(),law.entry.c_str()));
        if (!law.run) throw std::runtime_error("Cannot load the compiled pond terrain law: "+std::string(SDL_GetError()));
    }
    if (!terrain.quadrants.empty()) {
        std::vector<bool> covered(terrain.cells.size());
        for (const auto& q:terrain.quadrants)
            for (auto x=q.x;x<q.x+q.size;++x) for (auto z=q.z;z<q.z+q.size;++z)
                for (std::size_t y=0;y<terrain.geometry.dimensions[1];++y) {
                    const auto i=terrain.index(x,y,z);
                    if (covered.at(i)) throw std::runtime_error("Overlapping terrain leaves");
                    covered[i]=true;
                }
        if (std::ranges::find(covered,false)!=covered.end()) throw std::runtime_error("Incomplete terrain tiling");
    }
    for (const auto& room:proposals) if (room.jobs.size()!=3 || room.pieces.empty() || terrain.quadrants.empty())
        throw std::runtime_error("Incomplete Blueprint planning program");
    for (const auto& c:terrain.cells) if (!valid(c.soil_pose) || !valid(c.water_pose))
        throw std::runtime_error("Missing terrain pose");
    for (const auto& frame:terrain.shores) for (int pose:frame.poses) {
        if (pose<=0 || !valid(pose)) throw std::runtime_error("Missing tunnel timber pose");
        world.poses[pose]=buried_pose();
    }
    terrain.initialize_survey();
    std::ifstream input(folder/"pond-terrain.txt");
    if (input) {
        std::string schema;
        std::uint64_t site{};
        std::size_t count{};
        if (!(input>>schema>>site>>count>>terrain.spoil>>terrain.damage) ||
            (schema!="studio-pond-terrain-v1" && schema!="studio-pond-terrain-v2" && schema!="studio-pond-terrain-v3" &&
             schema!="studio-pond-terrain-v4" && schema!="studio-pond-terrain-v5" && schema!="studio-pond-terrain-v6") ||
            site!=terrain.geometry.site || (count!=terrain.cells.size() &&
                !(count==512 && terrain.geometry.dimensions==std::array<std::uint32_t,3>{16,12,16})) || !std::isfinite(terrain.spoil) ||
            terrain.spoil<0. || !(terrain.damage>=0. && terrain.damage<=1.))
            throw std::runtime_error("Invalid saved pond terrain region");
        terrain.open=true;
        if (schema!="studio-pond-terrain-v1" &&
            (!(input>>terrain.open>>terrain.spill_steps>>pond->liters) || terrain.spill_steps<0 ||
             std::size_t(terrain.spill_steps)>TerrainGeometry::max_cells || !(pond->liters>=0. && pond->liters<=pond->capacity)))
            throw std::runtime_error("Invalid saved pond spill settings");
        if ((schema=="studio-pond-terrain-v3" || schema=="studio-pond-terrain-v4" || schema=="studio-pond-terrain-v5" || schema=="studio-pond-terrain-v6") && (!(input>>terrain.shell_damage) ||
            !(terrain.shell_damage>=0. && terrain.shell_damage<=1.))) throw std::runtime_error("Invalid aquarium damage");
        if (schema=="studio-pond-terrain-v4" || schema=="studio-pond-terrain-v5" || schema=="studio-pond-terrain-v6") for (auto& clock:terrain.clocks) {
            if (!(input>>clock.interval>>clock.step>>clock.elapsed) || !(clock.interval>=.125 && clock.interval<=10.) ||
                !(clock.step>=0. && clock.step<=.5) || !(clock.elapsed>=0. && std::isfinite(clock.elapsed)))
                throw std::runtime_error("Invalid saved terrain DT policy");
        }
        if (schema=="studio-pond-terrain-v5" || schema=="studio-pond-terrain-v6") {
            bool has_stack{};
            if (!(input>>has_stack)) throw std::runtime_error("Missing saved water state");
            if (has_stack) {
                if (!terrain.aquarium || !terrain.aquarium->stack || !terrain.aquarium->installed)
                    throw std::runtime_error("Saved tank needs its airlock");
                auto& a=*terrain.aquarium->stack;
                if (!(input>>a.lock_l>>a.tank_l>>a.extension>>a.target) ||
                    !(a.extension>=0 && a.extension<=a.stroke && a.target>=0 && a.target<=a.stroke &&
                      a.lock_l>=0 && a.lock_l<=1000.*std::numbers::pi*a.radius*a.radius*a.height+1.e-6 &&
                      a.tank_l>=0 && a.tank_l+1000.*a.displacement()<=a.capacity()+1.e-6))
                    throw std::runtime_error("Invalid saved airlock volume");
            }
        }
        if (schema=="studio-pond-terrain-v5" || schema=="studio-pond-terrain-v6") {
            std::size_t cuts{};
            if (!(input>>cuts))
                throw std::runtime_error("Invalid surface excavation count");
            const auto outside_lot=[&](int n,int axis) {
                const auto& g=terrain.geometry;
                const double lo=g.origin[axis]+n*g.spacing;
                return lo+g.spacing<world.minimum[axis] || lo>world.maximum[axis];
            };
            while (cuts--) {
                int x,z,depth;
                if (!(input>>x>>z>>depth) || depth<1 || depth>int(terrain.geometry.dimensions[1])+1 ||
                    outside_lot(x,0) || outside_lot(z,2) ||
                    !terrain.cuts.emplace(std::pair{x,z},depth).second) throw std::runtime_error("Invalid surface cut");
            }
        }
        const auto read_cell=[&](PondTerrain::Cell& cell) {
            if (!(input>>cell.mass>>cell.height>>cell.pore>>cell.standing) || !(cell.mass>=0. && cell.mass<=1.) ||
                !(cell.height>=0. && cell.height<=cell.mass) || !(cell.pore>=0. && std::isfinite(cell.pore)) ||
                !(cell.standing>=0. && std::isfinite(cell.standing)))
                throw std::runtime_error("Invalid saved pond terrain cell");
        };
        for (std::size_t n=0;n<count;++n) {
            // Keep all original 8-cube cells at the same world coordinates.
            read_cell(terrain.cells.at(count==terrain.geometry.cells()?n:terrain.index(6+n/64,4+n%8,8+n/8%8)));
        }
        if (schema=="studio-pond-terrain-v6") {
            std::size_t pages{};
            if (!(input>>pages)) throw std::runtime_error("Missing terrain regions");
            while (pages--) {
                PondTerrain::Address base{};
                if (!(input>>base[0]>>base[1]>>base[2]) || base[1]>0 ||
                    std::ranges::any_of(base,[](int a){return std::abs(double(a))>std::numeric_limits<int>::max()/2.;}) ||
                    base!=terrain.leaf_base(base) || terrain.find(base)!=terrain.absent)
                    throw std::runtime_error("Invalid or duplicate terrain region");
                const auto first=terrain.ensure(base);
                int last=-1;
                for (;;) {
                    int offset{};
                    if (!(input>>offset)) throw std::runtime_error("Truncated terrain leaf");
                    if (offset==-1) break;
                    if (offset<=last || std::size_t(offset)>=terrain.regions.back().packet.cells())
                        throw std::runtime_error("Invalid terrain leaf address");
                    read_cell(terrain.cells.at(first+offset));
                    last=offset;
                }
            }
        }
        // v5 represented cuts outside the pond as a depth counter. Recover each
        // removed voxel and its spoil once, then let the live solver own it.
        for (auto& [xz,depth]:terrain.cuts) {
            const int top=int(terrain.geometry.dimensions[1])-1;
            terrain.ensure({xz.first,top,xz.second});
            if (schema!="studio-pond-terrain-v6") for (int n=1;n<depth;++n) {
                const auto i=terrain.ensure({xz.first,top+1-n,xz.second});
                auto& cell=terrain.cells[i];
                terrain.spoil+=cell.mass;
                cell.mass=cell.height=0.;
            }
            depth=1;
        }
        world.poses[pond->water_pose][13]=float((pond->liters-pond->initial)/(pond->area*1000.));
        if (pond->float_pose>0) world.poses.at(pond->float_pose)[13]=world.poses[pond->water_pose][13];
        if (terrain.open) {
            world.poses[terrain.floor_pose]=buried_pose();
            for (auto& box:world.colliders) if (box.pose==terrain.floor_pose) box.update(buried_pose());
        }
    }
    if (terrain.aquarium && terrain.aquarium->installed && terrain.shell_damage<1.) {
        const auto half=terrain.geometry.spacing*.5;
        const auto capacity=1000.*terrain.geometry.spacing*terrain.geometry.spacing*terrain.geometry.spacing;
        double displaced{};
        for (std::size_t i=0;i<terrain.cells.size();++i) if (terrain.aquarium->intersects(terrain.cell_center(i),half)) {
            auto& cell=terrain.cells[i];
            if (cell.mass>1e-6) throw std::runtime_error("The installed aquarium overlaps underground soil");
            auto& page=terrain.regions[cell.region];
            TerrainGeometry::set(page.packet.sealed,i-page.first);
            if (!cell.region) TerrainGeometry::set(terrain.geometry.sealed,i);
            displaced+=std::exchange(cell.pore,0.)+std::exchange(cell.standing,0.);
        }
        const auto return_to_pond=std::min(displaced,pond->capacity-pond->liters);
        pond->liters+=return_to_pond;
        displaced-=return_to_pond;
        for (std::size_t i=0;i<terrain.cells.size() && displaced>1e-8;++i) {
            auto& cell=terrain.cells[i];
            if (terrain.sealed(i)) continue;
            const auto moved=std::min(displaced,std::max(0.,(1.-cell.height)*capacity-cell.standing));
            cell.standing+=moved;
            displaced-=moved;
        }
        if (displaced>1e-6) throw std::runtime_error("The aquarium displaced more water than the site could hold");
        world.poses[pond->water_pose][13]=float((pond->liters-pond->initial)/(pond->area*1000.));
        if (pond->float_pose>0) world.poses.at(pond->float_pose)[13]=world.poses[pond->water_pose][13];
    }
    const auto restored=terrain.cells.size();
    for (std::size_t i=0;i<restored;++i) terrain.expose(i);
    refresh_terrain(&world);
    update_airlock(&world);
    if (!layout_grade(&world)) throw std::runtime_error("Surface cuts exceed this property's mesh pool");
}

bool Scene::layout_grade(WalkWorld* initial,bool validate) {
    auto& t=*pond_terrain;
    const auto& grid=t.geometry;
    const auto side=grid.spacing;
    struct Patch { double x,u,z,v; };
    const auto focus=initial?initial->position:walking().eye();
    std::vector<std::pair<double,std::pair<int,int>>> cuts;
    for (const auto& [at,_]:t.cuts) {
        const double dx=grid.origin[0]+(at.first+.5)*side-focus[0];
        const double dz=grid.origin[2]+(at.second+.5)*side-focus[2];
        cuts.emplace_back(dx*dx+dz*dz,at);
    }
    std::vector<std::pair<int,Mat>> updates;
    std::array<std::size_t,2> used{};
    // Combine contiguous holes before clipping each turf/subsoil slab. Only
    // visual detail is paged when highly fragmented cuts exhaust the pool.
    const auto fit=[&](std::size_t count) {
        updates.clear();
        used={};
        std::map<int,std::vector<int>> rows;
        for (std::size_t i=0;i<count;++i) {
            const auto [x,z]=cuts[i].second;
            rows[z].push_back(x);
        }
        std::vector<Patch> holes;
        std::map<std::pair<int,int>,std::size_t> previous;
        for (auto& [z,xs]:rows) {
            std::ranges::sort(xs);
            std::map<std::pair<int,int>,std::size_t> next;
            for (std::size_t i=0;i<xs.size();) {
                int x=xs[i++],u=x+1;
                while (i<xs.size() && xs[i]==u) { ++i; ++u; }
                const auto id=std::pair{x,u};
                const auto last=previous.find(id);
                const double near_z=grid.origin[2]+z*side, far_z=grid.origin[2]+(z+1)*side;
                if (last!=previous.end() && holes[last->second].v==near_z) {
                    holes[last->second].v=far_z;
                    next[id]=last->second;
                } else {
                    next[id]=holes.size();
                    holes.push_back({grid.origin[0]+x*side,grid.origin[0]+u*side,near_z,far_z});
                }
            }
            previous.swap(next);
        }
        for (const auto& slab:t.slabs) {
            const auto lo=slab.center-slab.half, hi=slab.center+slab.half;
            std::vector<Patch> patches{{lo[0],hi[0],lo[2],hi[2]}};
            bool touched=false;
            for (const auto& [a,b,c,d]:holes) {
                if (a>=hi[0] || b<=lo[0] || c>=hi[2] || d<=lo[2]) continue;
                touched=true;
                std::vector<Patch> next;
                for (const auto& p:patches) {
                    const auto left=std::max(p.x,a),right=std::min(p.u,b),back=std::max(p.z,c),front=std::min(p.v,d);
                    if (right<=left || front<=back) { next.push_back(p); continue; }
                    if (p.x<left) next.push_back({p.x,left,p.z,p.v});
                    if (p.u>right) next.push_back({right,p.u,p.z,p.v});
                    if (p.z<back) next.push_back({left,right,p.z,back});
                    if (p.v>front) next.push_back({left,right,front,p.v});
                }
                patches.swap(next);
            }
            updates.emplace_back(slab.pose,touched?buried_pose():identity);
            if (!touched) continue;
            const auto lane=slab.grass?0:1;
            for (const auto& p:patches) {
                if (p.u-p.x<1e-6 || p.v-p.z<1e-6) continue;
                if (used[lane]>=t.pieces.size()) return false;
                updates.emplace_back(t.pieces[used[lane]++][lane],soil_box({(p.x+p.u)*.5,slab.center[1],(p.z+p.v)*.5},
                    {p.u-p.x,slab.half[1]*2.,p.v-p.z}));
            }
        }
        return true;
    };
    std::size_t count=cuts.size();
    if (!fit(count)) {
        std::ranges::sort(cuts);
        do {
            count/=2;
            if (!count) return false;
        } while (!fit(count));
    }
    if (validate) return true;
    t.grade_focus=focus;
    t.grade_clipped=count<cuts.size();
    for (int i=0;i<2;++i) for (auto n=used[i];n<t.pieces.size();++n)
        updates.emplace_back(t.pieces[n][i],buried_pose());
    for (const auto& [pose,m]:updates) {
        if (initial) initial->poses.at(pose)=m;
        else if (walking().poses.at(pose)!=m) map_machine->set_inventory_pose(pose,m);
    }
    if (initial) for (auto& box:initial->colliders) if (box.pose) box.update(initial->poses.at(box.pose));
    return true;
}

bool Scene::dig_grade() {
    auto& t=*pond_terrain;
    const auto& grid=t.geometry;
    const auto side=grid.spacing;
    const auto eye=walking().eye(),ray=heading();
    if (ray[1]>=-1e-6) return false;
    double reach=2.7;
    std::optional<std::pair<int,int>> cut;
    const auto address=[&](const Vec& point) {
        return std::pair{int(std::floor((point[0]-grid.origin[0])/side)),int(std::floor((point[2]-grid.origin[2])/side))};
    };
    for (const auto& s:t.slabs) if (s.grass) {
        const double dist=(s.center[1]+s.half[1]-eye[1])/ray[1];
        if (dist<=.02 || dist>=reach) continue;
        const auto p=eye+ray*dist;
        if (std::abs(p[0]-s.center[0])>s.half[0] || std::abs(p[2]-s.center[2])>s.half[2]) continue;
        if (t.cuts.contains(address(p))) continue;
        reach=dist;
        cut=address(p);
    }
    if (!cut || inventory_ray_blocked(walking(),eye,ray,reach-.02)) return false;
    t.ensure({cut->first,int(grid.dimensions[1])-1,cut->second});
    t.cuts[*cut]=1;
    if (!layout_grade(nullptr,true) || !save_pond_terrain()) {
        t.cuts.erase(*cut);
        inventory_feedback="Unable to allocate or save the excavation";
        return true;
    }
    layout_grade();
    refresh_terrain();
    inventory_feedback="Opened the ground";
    return true;
}

bool Scene::dig_pond_terrain() {
    if (!pond_terrain) return false;
    if (dig_grade()) return true;
    auto& terrain=*pond_terrain;
    const auto eye=walking().eye(), ray=heading();
    constexpr std::array<Vec,3> axes{Vec{1,0,0},Vec{0,1,0},Vec{0,0,1}};
    if (!terrain.open && std::abs(ray[1])>1e-8) {
        const auto distance=(terrain.center[1]-eye[1])/ray[1];
        const auto delta=eye+ray*distance-terrain.center;
        if (distance>.02 && distance<=2.7 && dot(delta,delta)<=terrain.intake_radius*terrain.intake_radius &&
            !inventory_ray_blocked(walking(),eye,ray,distance-.02,terrain.floor_pose)) {
            terrain.open=true;
            if (!save_pond_terrain()) {
                terrain.open=false;
                inventory_feedback="Could not save the pond opening";
                return true;
            }
            map_machine->set_inventory_pose(terrain.floor_pose,buried_pose());
            terrain.pending=true;
            inventory_feedback="Pond liner opened";
            return true;
        }
    }
    std::size_t selected=terrain.cells.size();
    double reach=2.7;
    const auto side=terrain.geometry.spacing;
    const auto test_cell=[&](std::size_t i) {
        const auto& cell=terrain.cells[i];
        if (cell.height<=1e-6) return;
        auto center=terrain.cell_center(i);
        center[1]+=(cell.height-1.)*side*.5;
        if (const auto hit=placement_ray({center,{side*.5,cell.height*side*.5,side*.5},axes},eye,ray,reach)) {
            selected=i;
            reach=hit->first;
        }
    };
    // Only exposed cells can be reached. The soil behind the
    // first solid face do not need a separate ray test.
    for (const auto i:terrain.displayed) test_cell(i);
    if (selected==terrain.cells.size() || inventory_ray_blocked(walking(),eye,ray,reach-.02,terrain.cells[selected].soil_pose))
        return false;
    auto& cell=terrain.cells[selected];
    const auto previous=cell;
    terrain.spoil+=cell.mass;
    cell.standing+=std::exchange(cell.pore,0.);
    cell.mass=cell.height=0.;
    if (!save_pond_terrain()) {
        cell=previous;
        terrain.spoil-=previous.mass;
        inventory_feedback="Could not save the pond excavation";
        return true;
    }
    terrain.regions[cell.region].dirty=true;
    terrain.expose(selected);
    refresh_terrain();
    update_pond_cell(selected);
    inventory_feedback="Dug a soil cell";
    return true;
}

bool Scene::build_pond_aquarium(const std::filesystem::path& editions) {
    if (!pond_terrain || !pond_terrain->aquarium || pond_terrain->aquarium->installed ||
        equipped_edit_tool()!="room" || !map_machine || !pond) return false;
    const auto& terrain=*pond_terrain;
    const auto& aquarium=*terrain.aquarium;
    const auto eye=walking().eye();
    const auto ray=heading();
    const auto offset=terrain.center-eye;
    const auto distance=dot(offset,ray);
    const auto miss=offset-ray*distance;
    if (distance<=0. || distance>3.4 || dot(miss,miss)>terrain.intake_radius*terrain.intake_radius) return false;
    if (!terrain.open) {
        inventory_feedback="Open and dig below the pond liner before placing the aquarium section";
        return true;
    }
    if (!map_machine->room_edit_card_ready() ||
        !std::ranges::all_of(pond_structure_cards,[&](const auto& card) { return map_machine->socket_card_active(card); })) {
        inventory_feedback="Install Room Edit, Structural Integrity, and Breakage cards to commission this section";
        return true;
    }
    const auto half=terrain.geometry.spacing*.5;
    const auto capacity=8000.*half*half*half;
    double displaced{}, free=pond->capacity-pond->liters;
    for (std::size_t i=0;i<terrain.cells.size();++i) {
        const auto& cell=terrain.cells[i];
        if (aquarium.intersects(terrain.cell_center(i),half)) {
            if (cell.mass>1e-6) {
                inventory_feedback="Clear the cylinder and its stair approach before installing the aquarium";
                return true;
            }
            displaced+=cell.standing+cell.pore;
        } else free+=std::max(0.,(1.-cell.height)*capacity-cell.standing);
    }
    if (displaced>free+1e-6) {
        inventory_feedback="The surrounding region has no room for displaced water";
        return true;
    }
    const auto head=terrain.center[1]+pond->liters/(1000.*pond->area)-aquarium.clearance[0][0][1];
    std::array<double,3> integrity{};
    if (!map_machine->socket_card_outputs(pond_structure_cards[0],
            std::array{0.,std::max(0.,head)*9810.,0.,aquarium.allowable,1.},integrity) || integrity[2]>1.) {
        inventory_feedback="Structural Integrity denied the aquarium under its current water load";
        return true;
    }
    queue_property_edit(nullptr,"aquarium {\"site\":"+std::to_string(terrain.geometry.site)+
                        (aquarium.stack?",\"stack\":true}\n":"}\n"),
                        "Installing the first aquarium section and rebuilding the property",editions);
    return true;
}

bool Scene::use_pond_timing() {
    if (!pond_terrain) return false;
    const auto eye=walking().eye(), ray=heading();
    auto& terrain=*pond_terrain;
    if (terrain.aquarium && terrain.aquarium->installed && terrain.aquarium->stack) {
        auto& stack=*terrain.aquarium->stack;
        for (int i=0;i<2;++i) {
            const auto delta=stack.controls[i]-eye;
            const double t=dot(delta,ray);
            const auto miss=delta-ray*t;
            if (t<.02 || t>1.9 || dot(miss,miss)>.0081 || inventory_ray_blocked(walking(),eye,ray,t-.06)) continue;
            const auto previous=stack.target;
            stack.target=std::clamp(stack.target+(i?-1.:1.),0.,stack.stroke);
            if (!save_pond_terrain()) stack.target=previous;
            inventory_feedback="Displacer target "+std::to_string(int(stack.target))+" m";
            return true;
        }
    }
    for (std::size_t i=0;i<terrain.timing_controls.size();++i) {
        if (!terrain.timing_controls[i]) continue;
        const auto offset=*terrain.timing_controls[i]-eye;
        const auto distance=dot(offset,ray);
        const auto miss=offset-ray*distance;
        if (distance<=0. || distance>1.9 || dot(miss,miss)>.0064 ||
            inventory_ray_blocked(walking(),eye,ray,distance-.05)) continue;
        auto& clock=terrain.clocks[i];
        const auto previous=clock;
        const std::array<TerrainClock,3> presets{{{.125,.125},{.25,.125},{.5,.25}}};
        const auto preset=std::ranges::find(presets,clock.interval,&TerrainClock::interval);
        const auto next=preset==presets.end()?0:(preset-presets.begin()+1)%presets.size();
        clock=presets[next];
        clock.elapsed=previous.elapsed*clock.interval/previous.interval;
        if (!save_pond_terrain()) {
            clock=previous;
            inventory_feedback="Could not save the terrain DT policy";
        } else {
            std::ostringstream label;
            label<<(i?"Soil":"Water")<<" advances "<<clock.step<<" s every "<<clock.interval<<" s";
            inventory_feedback=label.str();
        }
        return true;
    }
    return false;
}

void Scene::update_airlock(WalkWorld* initial) {
    if (!pond_terrain || !pond_terrain->aquarium) return;
    const auto& a=*pond_terrain->aquarium;
    if (!a.installed || !a.stack) return;
    const auto& s=*a.stack;
    const auto install=[&](int pose,Mat m) {
        if (initial) initial->poses.at(pose)=m;
        else map_machine->set_inventory_pose(pose,m);
    };
    const auto scale_water=[&](int pose,double base,double factor) {
        Mat m=identity;
        m[5]=float(factor);
        m[13]=float(base*(1.-factor));
        install(pose,factor>1e-8?m:buried_pose());
    };
    scale_water(s.poses[2],a.anchor[1],s.lock_l/(1000.*std::numbers::pi*s.radius*s.radius*s.height));
    scale_water(s.poses[3],a.anchor[1]-s.collar-s.depth,
                std::min(1.,(s.tank_l+1000.*s.displacement())/s.capacity()));
    Mat rod=identity;
    rod[13]=float(s.extension);
    install(s.poses[4],rod);
}

bool Scene::step_airlock(double dt) {
    if (!(dt>0.) || !pond_terrain || !pond_terrain->aquarium) return false;
    auto& t=*pond_terrain;
    auto& a=*t.aquarium;
    if (!a.installed || !a.stack) return false;
    auto& s=*a.stack;
    const auto& doors=walking().doors;
    const auto opening=[&](int pose) {
        const auto d=std::ranges::find(doors,pose,&Door::pose);
        if (d==doors.end() || d->open==d->initial) return 0.;
        return std::clamp((d->value-d->initial)/(d->open-d->initial),0.,1.);
    };
    const auto before=std::array{s.tank_l,s.lock_l,s.extension};
    const double pi=std::numbers::pi, area=pi*s.aperture*s.aperture;
    const double lock_area=pi*s.radius*s.radius, capacity=1000.*lock_area*s.height;
    const auto flow=[&](double source,double space,double head,double aperture,double fraction,double backing) {
        std::array<double,2> out{};
        t.laws[2].evaluate(std::array{source,std::max(0.,space),std::max(0.,head),aperture,dt,fraction,s.seal,backing},out);
        return out[0];
    };
    const auto fill=flow(pond->liters,capacity-s.lock_l,pond->liters/(1000.*pond->area),area,opening(s.poses[0]),1.);
    draw_pond(-fill);
    s.lock_l+=fill;
    // The piston enters from the sump. A shut outlet hydraulically limits its travel.
    const auto available=s.capacity()-s.tank_l-1000.*s.displacement();
    const auto bottom=opening(s.poses[1]);
    const double stroke_l=1000.*pi*s.piston*s.piston;
    if (s.target<s.extension) s.extension=std::max(s.target,s.extension-dt*.4);
    else if (s.extension<s.target) {
        const auto wanted=std::min(s.target-s.extension,dt*.4)*stroke_l;
        const auto excess=std::max(0.,wanted-available);
        const auto lift=flow(std::min(excess,s.tank_l),capacity-s.lock_l,excess/(1000.*s.area()),area,bottom,s.grate);
        s.tank_l-=lift;
        s.lock_l+=lift;
        s.extension+=std::min(wanted,std::max(0.,available+lift))/stroke_l;
    }
    const auto down=flow(s.lock_l,s.capacity()-s.tank_l-1000.*s.displacement(),
                         s.lock_l/(1000.*lock_area),area,bottom,s.grate);
    s.tank_l+=down;
    s.lock_l-=down;
    // The lateral bulkhead opens onto the excavated landing. Exchange with its free water.
    const auto lateral=opening(a.hatch_pose);
    if (lateral>0. || s.seal>0.) {
        const auto side=t.geometry.spacing;
        const auto target=a.anchor+Vec{0.,side*.5,s.radius+side};
        double nearest=side*side*2.;
        std::size_t seat=t.cells.size();
        for (std::size_t i=0;i<t.cells.size();++i) {
            const auto delta=t.cell_center(i)-target;
            if (t.cells[i].height>1e-6 || dot(delta,delta)>=nearest) continue;
            nearest=dot(delta,delta);
            seat=i;
        }
        if (seat<t.cells.size()) {
            auto& cell=t.cells[seat];
            const double head=s.lock_l/(1000.*lock_area)-cell.standing/(1000.*side*side);
            const auto spill=head>0.?flow(s.lock_l,1000.*side*side*side-cell.standing,head,side*side,lateral,1.):
                -flow(cell.standing,capacity-s.lock_l,-head,side*side,lateral,1.);
            cell.standing+=spill;
            s.lock_l-=spill;
            if (spill!=0.) update_pond_cell(seat);
        }
    }
    if (before==std::array{s.tank_l,s.lock_l,s.extension}) return false;
    update_airlock();
    return true;
}

// The placed fibers are latest-only, one record deep. Send at most one
// complete region per pass, retrying unacknowledged revisions in rotation.
// A late region only holds exchanges involving its own cells.
bool Scene::publish_regions() {
    auto& t=*pond_terrain;
    if (t.pending) { t.regions[0].dirty=true; t.pending=false; }
    for (std::size_t n=0;n<t.regions.size();++n) {
        const auto page=t.publish_cursor++%t.regions.size();
        auto& region=t.regions[page];
        auto& packet=region.packet;
        if (region.dirty) {
            packet.revision=++t.geometry.revision;
            packet.solid={};
            packet.flags=t.open?1:0;
            for (std::size_t k=0;k<packet.cells();++k)
                if (t.cells[region.first+k].mass>1e-6) TerrainGeometry::set(packet.solid,k);
            if (!page) { t.geometry.solid=packet.solid; t.geometry.flags=packet.flags; }
            region.dirty=false;
        } else {
            const auto* water=map_machine->terrain_geometry(TerrainReceiver::pond,packet.origin);
            const auto* soil=map_machine->terrain_geometry(TerrainReceiver::soil,packet.origin);
            if (water && soil && water->revision==packet.revision && soil->revision==packet.revision) continue;
        }
        if (map_machine->publish_terrain_geometry(packet)) map_machine->idle(0.);
        return true;
    }
    return false;
}

bool Scene::step_pond_terrain(double elapsed) {
    if (!pond_terrain || !map_machine) return false;
    auto& terrain=*pond_terrain;
    auto& frame=terrain.geometry;
    if (terrain.grade_clipped) {
        const auto delta=walking().position-terrain.grade_focus;
        if (delta[0]*delta[0]+delta[2]*delta[2]>frame.spacing*frame.spacing) layout_grade();
    }
    const auto travel=walking().position-terrain.last_focus;
    if (terrain.clipped && dot(travel,travel)>frame.spacing*frame.spacing) refresh_terrain();
    publish_regions();
    if (!terrain.open && terrain.cuts.empty() && !terrain.spoil && terrain.frontier.empty()) return false;
    const auto water_dt=terrain.clocks[0].advance(elapsed);
    const auto soil_dt=terrain.clocks[1].advance(elapsed);
    if (water_dt==0. && soil_dt==0.) return false;
    const auto [nx,ny,nz]=frame.dimensions;
    const auto side=frame.spacing;
    const auto volume=1000.*side*side*side;
    std::vector<const TerrainGeometry*> water,soil;
    for (const auto& region:terrain.regions) {
        const auto delivered=[&](TerrainReceiver role)->const TerrainGeometry* {
            if (region.dirty) return nullptr;
            const auto* packet=map_machine->terrain_geometry(role,region.packet.origin);
            return packet && packet->revision==region.packet.revision?packet:nullptr;
        };
        water.push_back(delivered(TerrainReceiver::pond));
        soil.push_back(delivered(TerrainReceiver::soil));
    }
    const auto accessible=[&](const auto& received,std::size_t i) {
        if (i==terrain.absent) return false;
        const auto page=terrain.cells[i].region;
        return received[page] && !TerrainGeometry::contains(received[page]->sealed,i-terrain.regions[page].first);
    };
    const auto order=[&](std::size_t a,std::size_t b) {
        const auto& x=terrain.cells[a].at;
        const auto& y=terrain.cells[b].at;
        return std::tie(x[1],x[0],x[2])<std::tie(y[1],y[0],y[2]);
    };
    std::set<std::size_t> changed;
    const auto finish=[&]{
        bool visibility=false;
        for (auto i:changed) {
            const bool before=terrain.frontier.contains(i);
            terrain.expose(i);
            visibility|=before!=terrain.frontier.contains(i) || !terrain.cells[i].soil_pose;
        }
        if (visibility) refresh_terrain();
        for (auto i:changed) update_pond_cell(i);
    };
    const auto accept=[&](std::size_t i,double incoming) {
        auto& cell=terrain.cells[i];
        std::array<double,4> result{};
        terrain.laws[0].evaluate(std::array{cell.pore,cell.standing,cell.mass*terrain.porosity*volume,
            incoming,water_dt*8.,0.,(1.-cell.height)*volume},result);
        if (cell.pore!=result[0] || cell.standing!=result[1]) changed.insert(i);
        cell.pore=result[0];
        cell.standing=result[1];
        return result[2]+result[3];
    };
    // The pond's water is the fountain's: what the spill takes from it goes back to it as an order.
    double reservoir=pond->liters;
    const bool active_stack=terrain.aquarium && terrain.aquarium->installed && terrain.aquarium->stack;
    const bool chamber_changed=step_airlock(water_dt);
    if (water_dt>0. && terrain.spill_steps) {
        for (std::size_t x=0;x<nx;++x) for (std::size_t z=0;z<nz;++z) {
            if (!terrain.open || !water[0] || (active_stack && terrain.shell_damage<1.)) continue;
            const auto i=terrain.index(x,ny-1,z);
            const auto offset=terrain.cell_center(i)-terrain.center;
            if (offset[0]*offset[0]+offset[2]*offset[2]>terrain.intake_radius*terrain.intake_radius ||
                !accessible(water,i)) continue;
            const auto inlet=TerrainGeometry::contains(water[0]->solid,i)?.35:55.;
            const auto offered=std::min(reservoir,water_dt*inlet);
            if (offered>0.) reservoir+=accept(i,offered)-offered;
        }
        int steps{};
        const auto transfer=[&](std::size_t from,std::size_t to,bool downward) {
            if (steps>=terrain.spill_steps || !accessible(water,to)) return;
            auto& source=terrain.cells[from];
            if (!downward && source.standing<=terrain.cells[to].standing+1e-6) return;
            const auto offered=std::min(source.standing,water_dt*(downward?55.:18.));
            if (offered<=1e-6) return;
            const auto accepted=offered-accept(to,offered);
            if (std::abs(accepted)>1e-6) {
                source.standing-=accepted;
                changed.insert(from);
                ++steps;
            }
        };
        std::vector<std::size_t> sources;
        for (const auto i:terrain.frontier)
            if (terrain.cells[i].standing>1e-6 && accessible(water,i)) sources.push_back(i);
        // Include water just admitted through the liner in this solve.
        for (auto i:changed) if (!terrain.frontier.contains(i) && terrain.cells[i].standing>1e-6)
            sources.push_back(i);
        std::ranges::sort(sources,order);
        for (std::size_t n=0;n<sources.size() && steps<terrain.spill_steps;++n) {
            const auto i=sources[terrain.water_cursor++%sources.size()];
            for (int face=0;face<5;++face) transfer(i,terrain.neighbor(i,face),face==0);
        }
    }
    if (reservoir!=pond->liters) draw_pond(reservoir-pond->liters);
    if (soil_dt==0.) {
        finish();
        return chamber_changed || !changed.empty();
    }
    double head{}, overburden{};
    const auto surface=terrain.center[1]+reservoir/(1000.*pond->area);
    for (auto i:terrain.frontier) {
        const auto& cell=terrain.cells[i];
        if (cell.standing<=1e-5) continue;
        const auto center=terrain.cell_center(i);
        head=std::max(head,surface-center[1]);
        double column_load{};
        auto at=cell.at;
        while (++at[1]<int(ny)) {
            const auto above=terrain.find(at);
            if (above==terrain.absent) {
                column_load+=1600.*side*9.81;
                continue;
            }
            const auto& layer=terrain.cells[above];
            column_load+=(layer.mass*1600.*side*side*side+layer.pore+layer.standing)*9.81/(side*side);
        }
        overburden=std::max(overburden,column_load);
    }
    double utilization=(head*9810.+overburden)/terrain.strength;
    std::array<double,3> integrity{};
    const bool analyze=map_machine->take_desk_structure_turn(false);
    const bool evaluate_breakage=map_machine->take_desk_structure_turn(true);
    if (!map_machine->socket_card_active(pond_structure_cards[0])) {
        terrain.ground_utilization.reset();
        terrain.shell_utilization.reset();
    } else if (analyze && map_machine->socket_card_outputs(pond_structure_cards[0],
               std::array{0.,head*9810.,overburden,terrain.strength,1.-terrain.damage},integrity)) {
        terrain.ground_utilization=integrity[2];
    }
    utilization=terrain.ground_utilization.value_or(utilization);
    if (map_machine->socket_card_active(pond_structure_cards[1])) terrain.structural_elapsed+=soil_dt;
    else terrain.structural_elapsed=0.;
    const auto damage_window=evaluate_breakage ? std::exchange(terrain.structural_elapsed,0.) : 0.;
    std::array<double,2> breakage{};
    if (damage_window>0. && map_machine->socket_card_outputs(pond_structure_cards[1],
          std::array{utilization,terrain.damage,damage_window,6.},breakage))
        terrain.damage=std::clamp(breakage[0],terrain.damage,1.);

    if (terrain.aquarium && terrain.aquarium->installed && terrain.shell_damage<1.) {
        const auto& aquarium=*terrain.aquarium;
        const auto load=std::max(0.,surface-aquarium.clearance[0][0][1])*9810.;
        if (analyze && map_machine->socket_card_outputs(pond_structure_cards[0],
              std::array{0.,load,overburden,aquarium.allowable,1.-terrain.shell_damage},integrity))
            terrain.shell_utilization=integrity[2];
        if (terrain.shell_utilization && damage_window>0. && map_machine->socket_card_outputs(pond_structure_cards[1],
              std::array{*terrain.shell_utilization,terrain.shell_damage,damage_window,8.},breakage)) {
            terrain.shell_damage=std::clamp(breakage[0],terrain.shell_damage,1.);
            if (terrain.shell_damage>=1.) {
                frame.sealed={};
                for (auto& r:terrain.regions) { r.packet.sealed={}; r.dirty=true; }
                const auto& doors=walking().doors;
                const auto hatch=std::ranges::find(doors,aquarium.hatch_pose,&Door::pose);
                if (hatch!=doors.end()) send({WalkOperation::open_door,{double(hatch-doors.begin())}});
                inventory_feedback="The aquarium pressure hatch failed under load";
            }
        }
    }

    const auto collapse=[&](std::size_t from,std::size_t to,bool vertical) {
        if (!accessible(soil,from) || !accessible(soil,to)) return false;
        const auto page=terrain.cells[from].region;
        if (!TerrainGeometry::contains(soil[page]->solid,from-terrain.regions[page].first)) return false;
        auto& donor=terrain.cells[from];
        auto& receiver=terrain.cells[to];
        if (receiver.mass>=1.-1e-6 || (vertical && receiver.mass>1e-6) || donor.mass<=1e-6) return false;
        const auto delta=walking().position-terrain.cell_center(to);
        if (std::abs(delta[0])<side*.5+WalkWorld::radius && std::abs(delta[2])<side*.5+WalkWorld::radius &&
            delta[1]>-side*.5 && delta[1]<side*.5+walking().height()) return false;
        std::array<double,3> result{};
        // The cap carries only this overhead face. Horizontal wet slumps
        // and water exchange retain their ordinary paths through the bay.
        const bool braced=vertical && terrain.supported(receiver.at);
        terrain.laws[1].evaluate(std::array{donor.mass,donor.pore,donor.mass*terrain.porosity*volume,
            receiver.mass,double(vertical && !braced),double(!braced),.70-.32*terrain.damage,(.52+terrain.damage*.80)*soil_dt,.18},result);
        if (result[0]<=1e-6) return false;
        donor.height*=(donor.mass-result[0])/donor.mass;
        donor.mass-=result[0];
        donor.pore=std::max(0.,donor.pore-result[1]);
        receiver.mass+=result[0];
        receiver.height+=result[2];
        receiver.pore+=result[1];
        receiver.standing+=accept(to,0.);
        changed.insert(from);
        changed.insert(to);
        terrain.regions[donor.region].dirty=true;
        terrain.regions[receiver.region].dirty=true;
        inventory_feedback="Ground caved in";
        return true;
    };
    // Visit exposed receivers instead of sweeping every untouched rock column.
    std::vector<std::size_t> sinks;
    for (auto i:terrain.frontier) if (terrain.cells[i].mass<1.-1e-6) sinks.push_back(i);
    std::ranges::sort(sinks,order);
    bool moved=false;
    for (std::size_t n=0;n<sinks.size() && !moved;++n) {
        const auto to=sinks[terrain.soil_cursor++%sinks.size()];
        for (int face:{5,1,2,3,4}) if (collapse(terrain.neighbor(to,face),to,face==5)) {
            moved=true;
            break;
        }
    }
    finish();
    return chamber_changed || !changed.empty();
}

bool Scene::step_excavation(double dt) {
    bool moved=false;
    for (auto& site:excavations) if (site.open) {
        site.cadence+=dt;
        bool falling=false;
        for (auto& cell:site.cells) if (cell.falling>0.) {
            const auto elapsed=std::sqrt((cell.size[1]-cell.falling)/4.905)+dt;
            cell.falling=std::max(0.,cell.size[1]-4.905*elapsed*elapsed);
            moved=falling=true;
            map_machine->set_inventory_pose(cell.pose,excavation_cell_pose(cell));
        }
        if (falling || site.cadence<.12 || !map_machine || !map_machine->excavation_ready()) continue;
        site.cadence=0.;
        const auto& player=walking().position;
        for (std::size_t i=0;i+1<site.cells.size();++i) {
            auto& below=site.cells[i];
            auto& above=site.cells[i+1];
            if ((i+1)%site.layers==0 || below.mass>1e-7 || above.mass<=1e-7) continue;
            if (std::abs(player[0]-below.center[0])<below.size[0]*.5+WalkWorld::radius &&
                std::abs(player[2]-below.center[2])<below.size[2]*.5+WalkWorld::radius &&
                player[1]>below.center[1]-below.size[1]*.5 &&
                player[1]-walking().height()<above.center[1]+above.size[1]*.5) continue;
            MapMachine::SoilResult settled{};
            const auto card=map_machine->edit_soil({below.mass,above.mass,0.,site.packing,0.,site.cavity},settled);
            if (card==MapMachine::Card::pending) {
                site.cadence=.12;   // asked; read the card's answer next frame
                break;
            }
            const auto* result=card==MapMachine::Card::answered?&settled:nullptr;
            if (!result || std::abs(result->mass+result->overhead-below.mass-above.mass)>1e-7 ||
                result->mass<=0. || result->overhead!=0. ||
                result->packed_height<=0. || result->packed_height>result->mass) break;
            const auto previous_below=below,previous_above=above;
            below.mass=result->mass;
            below.height=result->packed_height;
            below.falling=below.size[1];
            above.mass=above.height=above.falling=0.;
            if (!save_excavations()) {
                below=previous_below;
                above=previous_above;
                inventory_feedback="Could not save the settled soil";
                break;
            }
            update_excavation(site);
            moved=true;
            break;
        }
    }
    return moved;
}

const Scene::WallPress::Target* Scene::aimed_wall_press() const {
    const auto& world=walking();
    const auto eye=world.eye(), forward=heading();
    const WallPress::Target* selected=nullptr;
    double reach=2.4;
    for (const auto& wall:wall_press.targets) {
        auto low=wall.low, high=wall.high;   // the baked box, moved with the released wall
        low[wall.axis]+=wall.committed;
        high[wall.axis]+=wall.committed;
        double near=.02, far=reach;
        for (int axis=0;axis<3 && near<far;++axis) {
            if (std::abs(forward[axis])<1e-8) {
                if (eye[axis]<low[axis] || eye[axis]>high[axis]) far=0.;
                continue;
            }
            const auto a=(low[axis]-eye[axis])/forward[axis], b=(high[axis]-eye[axis])/forward[axis];
            near=std::max(near,std::min(a,b));
            far=std::min(far,std::max(a,b));
        }
        if (near<far && !inventory_ray_blocked(world,eye,forward,near-.09)) {
            reach=near;
            selected=&wall;
        }
    }
    return selected;
}

// Poses one wall at `distance` (counted as Target::committed) with `heave` m³ of soil raised up to `frontier`.
void Scene::pose_wall_press(const WallPress::Target& wall,double distance,double heave,double frontier,
                            WalkWorld* initial) {
    auto& job=wall_press;
    const auto install=[&](int pose,const Mat& transform) {
        if (auto* world=initial?initial:local_walk.get()) {
            world->poses.at(pose)=transform;
            for (auto& box:world->colliders) if (box.pose==pose) box.update(transform);
        } else map_machine->set_inventory_pose(pose,transform);
    };
    const auto axis=wall.axis;
    std::vector<Mat> tiles;
    if (heave>0. && job.tiles.size()>=48) {
        auto [left,right,back,front]=wall.lawn;
        const auto face=wall.plane+wall.sign*frontier;
        auto& lo=axis==0?left:back;
        auto& hi=axis==0?right:front;
        if (wall.sign>0) {
            lo=std::max(lo,face);
            hi=std::min(hi,lo+3.);
        } else {
            hi=std::min(hi,face);
            lo=std::max(lo,hi-3.);
        }
        if (right>left && front>back) {
            const auto dx=(right-left)/8., dz=(front-back)/6.;
            for (int i=0;i<8;++i) for (int j=0;j<6;++j) {
                const double rise=heave*std::min(i+1,8-i)*std::min(j+1,6-j)/(240.*dx*dz);
                const auto height=job.grade-.006+rise;
                const auto depth=std::max(.024,height-(job.grade-.024));
                auto tile=identity;
                tile[0]=float(dx);
                tile[5]=float(depth);
                tile[10]=float(dz);
                tile[12]=float(left+(i+.5)*dx);
                tile[13]=float(height-depth*.5);
                tile[14]=float(back+(j+.5)*dz);
                tiles.push_back(tile);
            }
        }
    }
    auto hidden=identity;
    hidden[13]=1024.f;
    for (const auto& member:wall.members) {
        auto transform=identity;
        if (!member.mode) transform[12+axis]=static_cast<float>(distance);
        else if (member.mode==1) {
            const auto length=wall.plane-member.anchor;
            if (std::abs(length)>1e-6) {
                const auto scale=distance/length;
                transform[axis*5]=static_cast<float>(1.+scale);
                transform[12+axis]=static_cast<float>(-scale*member.anchor);
            }
        } else if (!tiles.empty()) transform=hidden;
        install(member.pose,transform);
    }
    // There is one set of heave tiles. A wall that raises ground takes it, and the wall that had it shows its berm again.
    if (!tiles.empty() && job.heaved && job.heaved!=&wall)
        for (const auto& member:job.heaved->members) if (member.mode==2) install(member.pose,identity);
    if (!tiles.empty() || job.heaved==&wall) {
        for (std::size_t i=0;i<job.tiles.size();++i) install(job.tiles[i],i<tiles.size()?tiles[i]:hidden);
        job.heaved=tiles.empty()?nullptr:&wall;
    }
}

void Scene::preview_wall_press(double distance,double heave,double frontier) {
    auto& job=wall_press;
    if (!job.active) return;
    pose_wall_press(*job.active,distance,heave,frontier);
    job.distance=distance;
    job.heave=heave;
    job.frontier=frontier;
}

// Only the wall that holds the heave tiles keeps a released heave. True when another wall lost its own.
bool Scene::settle_wall_heave() {
    bool dropped=false;
    for (auto& wall:wall_press.targets) if (&wall!=wall_press.heaved && wall.heave>0.) {
        wall.heave=wall.frontier=0.;
        dropped=true;
    }
    return dropped;
}

// Drops a held press: the wall goes back to where it was last released.
void Scene::cancel_wall_press() {
    auto& job=wall_press;
    if (job.active && !job.process) {
        const auto& wall=*job.active;
        pose_wall_press(wall,wall.committed,wall.heave,wall.frontier);
        if (settle_wall_heave()) save_wall_press();
    }
    job.active=nullptr;
    job.asked.reset();
    job.distance=job.heave=job.frontier=job.elapsed=0.;
}

bool Scene::save_wall_press() const {
    const auto path=folder/"wall-press.txt", temporary=folder/"wall-press.txt.tmp";
    std::ofstream output(temporary);
    output << "studio-wall-press-v1\n" << std::setprecision(17);
    for (const auto& wall:wall_press.targets) if (wall.committed!=0.) {
        output << std::quoted(wall.key) << ' ' << wall.committed;
        if (wall.heave>0.) output << ' ' << wall.heave << ' ' << wall.frontier;
        output << '\n';
    }
    output.close();
    if (!output) return false;
    std::error_code error;
    std::filesystem::rename(temporary,path,error);
    return !error;
}

void Scene::restore_wall_press(WalkWorld& world) {
    std::ifstream input(folder/"wall-press.txt");
    if (!input) return;
    std::string line,key;
    if (!std::getline(input,line) || line!="studio-wall-press-v1") throw std::runtime_error("Invalid wall press save");
    while (std::getline(input,line)) {
        if (line.empty()) continue;
        std::istringstream row(line);
        double distance{},heave{},frontier{};
        if (!(row>>std::quoted(key)>>distance) || !std::isfinite(distance) ||
            (row>>heave && !(row>>frontier && heave>0. && std::isfinite(heave) && std::isfinite(frontier))))
            throw std::runtime_error("Invalid saved wall press");
        const auto wall=std::ranges::find(wall_press.targets,key,&WallPress::Target::key);
        if (wall==wall_press.targets.end()) continue;   // the house no longer has this wall
        wall->committed=distance;
        wall->heave=heave;
        wall->frontier=frontier;
        pose_wall_press(*wall,distance,heave,frontier,&world);
    }
    settle_wall_heave();
}

namespace {
constexpr std::array opening_styles{"cavity","casing","door"};
constexpr std::array opening_materials{"pine-framing","aluminium","galvanized-steel"};
constexpr std::array opening_material_names{"Pine","Aluminum","Steel"};
constexpr std::array opening_studs{std::array{.038,.14},std::array{.038,.089},std::array{.051,.102}};
constexpr std::array opening_stock_names{"38×140","38×89","Raw 2×4"};
}

std::string Scene::opening_hint() const {
    return "P place/move "+std::string(opening_styles[opening_settings[0]])+
        " · Delete remove · O style · Shift+O "+opening_material_names[opening_settings[1]]+
        " · Ctrl+O "+opening_stock_names[opening_settings[2]];
}

bool Scene::queue_property_edit(const WallPress::Target* wall,std::string_view packet,
                                std::string_view status,const std::filesystem::path& editions) {
    auto& job=wall_press;
    cancel_wall_press();   // a rebuild starts from the released walls
    const auto fail=[&](std::string message) {
        job.active=nullptr;
        if (job.process) SDL_KillProcess(job.process.get(),true);
        job.process.reset();
        job.feedback=std::move(message);
        return true;
    };
    const auto current=folder.string(),destination=editions.string();
    const auto& cmd=job.command;
    if (cmd[0].empty() || !std::filesystem::is_regular_file(cmd[0]) ||
        !std::filesystem::is_regular_file(cmd[1]))
        return fail("Saving an edit needs the Studio authoring toolchain");
    const char* argv[]{cmd[0].c_str(),cmd[1].c_str(),current.c_str(),destination.c_str(),
                       cmd[2].c_str(),cmd[3].c_str(),cmd[4].c_str(),cmd[5].c_str(),nullptr};
    job.process.reset(SDL_CreateProcess(argv,true));
    if (!job.process) return fail(SDL_GetError());
    auto* input=SDL_GetProcessInput(job.process.get());
    if (!input || SDL_WriteIO(input,packet.data(),packet.size())!=packet.size())
        return fail("Could not send the approved edit for saving");
    job.active=wall;
    job.requested_at=SDL_GetTicks();
    job.feedback=status;
    return true;
}

std::optional<Scene::ConstructionSite> Scene::construction_preview(std::size_t recipe) const {
    if (recipe>=paper_sheets.size() || paper_sheets[recipe].boxes.empty()) return {};
    const auto& world=walking();
    const auto ray=heading(), eye=world.eye();
    if (ray[1]>=-.04 || std::hypot(ray[0],ray[2])<.01) return {};
    std::optional<Vec> target;
    double nearest=5.;
    for (const auto& floor:world.surfaces) {
        const auto& pose=world.poses.at(floor.pose);
        const Support surface{point(pose,floor.origin),direction(pose,floor.u),direction(pose,floor.v)};
        const auto distance=(surface.origin[1]-eye[1])/ray[1];
        if (distance<.40 || distance>=nearest) continue;
        const auto hit=eye+ray*distance;
        if (!surface.contains(hit[0],hit[2])) continue;
        target=hit;
        nearest=distance;
    }
    if (!target || inventory_ray_blocked(world,eye,ray,nearest-.05)) return {};
    const auto normal=unit(Vec{ray[0],0.,ray[2]});
    const auto right=cross(Vec{0,1,0},normal);
    double width{};
    for (const auto& [center,half]:paper_sheets[recipe].boxes) width=std::max(width,center[0]+half[0]);
    return ConstructionSite{recipe,*target-right*(width*.5),
                            std::atan2(normal[0],normal[2])*180./std::numbers::pi};
}

bool Scene::aimed_planner() const {
    if (!map_machine || !pond_terrain || proposals.empty()) return false;
    const auto delta=planner_key-walking().eye(), ray=heading();
    const auto t=dot(ray,delta);
    const auto miss=delta-ray*t;
    return t>.02 && t<2.1 && dot(miss,miss)<.0081;
}

std::vector<std::size_t> Scene::proposal_soil(const RoomProposal& room) const {
    std::vector<std::size_t> result;
    const auto& ground=pond_terrain.value();
    const auto& grid=ground.geometry;
    const auto low=room.low+room.offset, high=room.high+room.offset;
    for (const auto& q:ground.quadrants) {
        const auto start=grid.origin+Vec{double(q.x),0.,double(q.z)}*grid.spacing;
        if (start[0]>=high[0] || start[2]>=high[2] ||
            start[0]+q.size*grid.spacing<=low[0] || start[2]+q.size*grid.spacing<=low[2]) continue;
        for (auto x=q.x;x<q.x+q.size;++x) for (auto z=q.z;z<q.z+q.size;++z)
            for (std::size_t y=0;y<grid.dimensions[1];++y) {
                const auto i=ground.index(x,y,z);
                const auto p=ground.cell_center(i);
                if (p[0]>=low[0] && p[0]<high[0] && p[1]>=low[1] && p[1]<high[1] &&
                    p[2]>=low[2] && p[2]<high[2] && ground.cells[i].mass>1e-6) result.push_back(i);
            }
    }
    return result;
}

bool Scene::proposal_status(const RoomProposal& room,std::array<double,4>& out) {
    if (!map_machine || !pond_terrain || room.jobs.size()!=3) return false;
    std::array<double,5> work{room.published?1.:0.,double(proposal_soil(room).size())};
    for (std::size_t i=0;i<3;++i) work[2+i]=room.jobs[i].stock.empty()?room.jobs[i].quantity:0.;
    return map_machine->socket_card_outputs(planner_board,work,out);
}

static bool fits_survey(const Scene::PondTerrain& ground,const Scene::RoomProposal& room) {
    const auto& g=ground.geometry;
    const auto lo=room.low+room.offset, hi=room.high+room.offset;
    for (int i=0;i<3;++i) {
        const double cells=room.offset[i]/g.spacing;
        if (!std::isfinite(cells) || std::abs(cells-std::round(cells))>1e-6 ||
            lo[i]<g.origin[i]-1e-6 || hi[i]>g.origin[i]+g.dimensions[i]*g.spacing+1e-6) return false;
    }
    if (room.offset[1]!=0.) return false;
    if (ground.aquarium) for (const auto& clearance:ground.aquarium->clearance) {
        bool overlaps=true;
        for (int i=0;i<3;++i) if (lo[i]>=clearance[1][i] || hi[i]<=clearance[0][i]) overlaps=false;
        if (overlaps) return false;
    }
    return true;
}

bool Scene::plan_room(RoomProposal& room,int x,int z,bool toggle) {
    if (std::ranges::any_of(room.jobs,[](const auto& job){return !job.stock.empty();})) {
        inventory_feedback="Return the reserved kits before moving or withdrawing this plan";
        return false;
    }
    auto next=room;
    if (toggle) next.published=!room.published;
    next.offset=room.offset+Vec{double(x),0.,double(z)}*pond_terrain->geometry.spacing;
    if (!fits_survey(*pond_terrain,next)) {
        inventory_feedback="Outside the survey or inside the aquarium clearance";
        return false;
    }
    std::array<double,4> status{};
    if (!proposal_status(next,status)) {
        inventory_feedback="Fit the Room planner card in the Blueprint Desk";
        return false;
    }
    std::swap(room,next);
    if (!save_construction(folder)) {
        std::swap(room,next);
        inventory_feedback="Unable to save the room survey";
        return false;
    }
    inventory_feedback=room.published?"Projection active at the pond":"Draft saved";
    return true;
}

bool Scene::room_stock(RoomProposal& room,bool give_back) {
    std::array<double,4> status{};
    if (!room.published || !proposal_status(room,status)) {
        inventory_feedback="Publish the plan with the Room planner card first";
        return false;
    }
    RoomProposal::Job* match=nullptr;
    std::size_t index=inventory_parts.size();
    if (give_back) {
        for (auto& job:room.jobs) if (!job.stock.empty()) match=&job;
        if (match) index=std::ranges::find(inventory_parts,match->stock,&InventoryPart::identity)-inventory_parts.begin();
    } else {
        const auto slots=map_machine->inventory_slots();
        const auto slot=map_machine->inventory_selection();
        if (slot>0 && std::size_t(slot)<=slots.size() && slots[slot-1]) {
            index=slots[slot-1]-1;
            const auto& item=inventory_parts.at(index);
            for (auto& job:room.jobs) if (job.stock.empty() && item.construction_material==job.material &&
                    item.construction_quantity==job.quantity) match=&job;
        }
    }
    if (!match || index>=inventory_parts.size()) {
        inventory_feedback=give_back?"No kits reserved":"Equip a matching bundle on the hotbar";
        return false;
    }
    if (!(give_back?map_machine->withdraw_construction_part(index):map_machine->deposit_construction_part(index))) {
        inventory_feedback=give_back?"Make space in inventory":"This item is unavailable";
        return false;
    }
    std::string stock=give_back?std::string{}:inventory_parts[index].identity;
    match->stock.swap(stock);
    if (!save_construction(folder)) {
        match->stock.swap(stock);
        if (give_back) map_machine->deposit_construction_part(index);
        else map_machine->withdraw_construction_part(index);
        inventory_feedback="Unable to save room stock";
        return false;
    }
    sync_inventory_poses();
    inventory_feedback=room.label+" / "+match->label+(give_back?" returned":" reserved");
    return true;
}

bool Scene::stock_ghost() {
    if (!map_machine || proposals.empty()) return false;
    const auto slots=map_machine->inventory_slots();
    const auto slot=map_machine->inventory_selection();
    if (slot<1 || std::size_t(slot)>slots.size() || !slots[slot-1] ||
        inventory_parts.at(slots[slot-1]-1).construction_material.empty()) return false;
    constexpr std::array<Vec,3> axes{Vec{1,0,0},Vec{0,1,0},Vec{0,0,1}};
    RoomProposal* selected=nullptr;
    double reach=5.;
    for (auto& room:proposals) if (room.published) {
        const auto center=(room.low+room.high)*.5+room.offset;
        if (const auto hit=placement_ray({center,(room.high-room.low)*.5,axes},walking().eye(),heading(),reach)) {
            reach=hit->first;
            selected=&room;
        }
    }
    if (!selected) return false;
    room_stock(*selected,false);
    return true;
}

bool Scene::PondTerrain::bearing(const Shore& frame) const {
    for (auto at:{frame.foot,frame.other()}) {
        const auto i=find(at);
        if (i==absent || sealed(i) || cells[i].height<1.-1e-6) return false;
    }
    return true;
}

bool Scene::PondTerrain::supported(const Address& at) const {
    auto base=at;
    base[1]-=4;
    for (const auto& frame:shores)
        if (frame.span>=0 && (base==frame.foot || base==frame.other()) && bearing(frame)) return true;
    return false;
}

std::array<Mat,3> Scene::PondTerrain::timber_poses(const Shore& frame) const {
    if (frame.span<0) return {buried_pose(),buried_pose(),buried_pose()};
    const auto pitch=geometry.spacing;
    const auto height=4*pitch;
    const auto mid=(cell_center(find(frame.foot))+cell_center(find(frame.other())))*.5+Vec{0,pitch*.5,0};
    Vec delta{},cap{.10,.10,.10};
    delta[frame.span]=pitch-.05;
    cap[frame.span]=2*pitch;
    const auto post=mid+Vec{0,(height-.10)*.5,0};
    const Vec size{.10,height-.10,.10};
    return {soil_box(post-delta,size),soil_box(post+delta,size),soil_box(mid+Vec{0,height-.05,0},cap)};
}

void Scene::sync_shoring() {
    if (!pond_terrain) return;
    for (const auto& frame:pond_terrain->shores) {
        const auto poses=pond_terrain->timber_poses(frame);
        for (int i=0;i<3;++i) map_machine->set_inventory_pose(frame.poses[i],poses[i]);
    }
}

bool Scene::use_shoring() {
    if (!pond_terrain || pond_terrain->shores.empty()) return false;
    auto& t=*pond_terrain;
    const auto& world=walking();
    const auto eye=world.eye(), ray=heading();
    const auto slots=map_machine->inventory_slots();
    const auto slot=map_machine->inventory_selection();
    const auto item=slot>0 && std::size_t(slot)<=slots.size() && slots[slot-1]?
        std::size_t(slots[slot-1]-1):t.absent;
    auto stock=std::ranges::find(t.shores,item,&PondTerrain::Shore::item);
    const auto commit=[&](PondTerrain::Shore& frame,const PondTerrain::Shore& next) {
        const bool removing=next.span<0;
        const auto previous=frame;
        if (!(removing?map_machine->withdraw_construction_part(frame.item):
                       map_machine->deposit_construction_part(frame.item))) {
            inventory_feedback=removing?"Make room for the pine in your inventory":"Equip a bundle of raw pine";
            return true;
        }
        frame=next;
        if (!save_construction(folder)) {
            frame=previous;
            if (removing) map_machine->deposit_construction_part(frame.item);
            else map_machine->withdraw_construction_part(frame.item);
            inventory_feedback="Unable to save tunnel support";
            return true;
        }
        sync_shoring();
        sync_inventory_poses();
        inventory_feedback=removing?"Tunnel support removed. Pine returned.":"Pine frame installed. Two roof cells supported.";
        return true;
    };
    constexpr std::array<Vec,3> axes{Vec{1,0,0},Vec{0,1,0},Vec{0,0,1}};
    if (stock==t.shores.end()) {
        for (auto& frame:t.shores) if (frame.span>=0) for (int pose:frame.poses) {
            const auto& m=world.poses.at(pose);
            const auto hit=placement_ray({point(m,{}),{m[0]*.5,m[5]*.5,m[10]*.5},axes},eye,ray,2.7);
            if (!hit || inventory_ray_blocked(world,eye,ray,hit->first,pose)) continue;
            auto next=frame;
            next.span=-1;
            return commit(frame,next);
        }
        return false;
    }
    const auto& g=t.geometry;
    const auto side=g.spacing;
    double reach=2.7;
    std::size_t target=t.absent;
    Vec normal{};
    for (auto i:t.displayed) {
        const auto& c=t.cells[i];
        if (c.height<=1e-6) continue;
        const auto center=t.cell_center(i)+Vec{0,(c.height-1.)*.5*side,0};
        if (const auto hit=placement_ray({center,{side*.5,side*c.height*.5,side*.5},axes},eye,ray,reach)) {
            target=i;
            reach=hit->first;
            normal=hit->second;
        }
    }
    if (target==t.absent || inventory_ray_blocked(world,eye,ray,reach-.02,t.cells[target].soil_pose)) return false;
    auto next=*stock;
    next.foot=t.cells[target].at;
    // Aiming at the heading lets a miner frame the next bay before taking
    // its first shovel cut. A floor hit instead braces an existing opening.
    if (normal[1]<.5)
        next.foot[1]=int(std::round((world.position[1]-world.height()-g.origin[1])/side))-1;
    const auto along=normal[1]>.5?ray:normal;
    next.span=std::abs(along[0])>std::abs(along[2])?2:0;
    const auto hit=eye+ray*reach;
    if (hit[next.span]<t.cell_center(target)[next.span]) --next.foot[next.span];
    if (normal[1]<-.5 || next.foot[1]+5>=int(g.dimensions[1]) || side*4>2.4+1e-6) {
        inventory_feedback="Aim at a tunnel floor or face with 2.4 m of ground overhead";
        return true;
    }
    for (auto at:{next.foot,next.other()}) {
        for (int y=0;y<=5;++y,++at[1]) {
            const auto i=t.ensure(at);
            if (t.sealed(i) || (y==5 && t.cells[i].mass<1e-6)) {
                inventory_feedback="A frame needs a soil roof over both posts";
                return true;
            }
        }
    }
    if (!t.bearing(next)) {
        inventory_feedback="Both posts need firm ground";
        return true;
    }
    for (const auto& frame:t.shores) if (frame.span>=0 && std::abs(frame.foot[1]-next.foot[1])<4)
        for (auto a:{next.foot,next.other()}) for (auto b:{frame.foot,frame.other()})
            if (a[0]==b[0] && a[2]==b[2]) {
                inventory_feedback="This bay already has a frame";
                return true;
            }
    const PlacementBox player{world.position-Vec{0,world.height()*.5,0},
        {WalkWorld::radius,world.height()*.5,WalkWorld::radius},axes};
    std::set<int> soil;
    for (auto i:t.displayed) soil.insert(t.cells[i].soil_pose);
    for (const auto& pose:t.timber_poses(next)) {
        const PlacementBox piece{point(pose,{}),{pose[0]*.5,pose[5]*.5,pose[10]*.5},axes};
        if (box_clearance(piece,player)<0.) { inventory_feedback="Stand clear of the posts"; return true; }
        for (const auto& box:world.colliders) {
            if (box.maximum[1]<piece.center[1]-piece.radius[1] || box.minimum[1]>piece.center[1]+piece.radius[1] ||
                soil.contains(box.pose)) continue;
            if (box_clearance(piece,transformed_box(box,world.poses.at(box.pose)))<-.001) {
                inventory_feedback="The frame would intersect another structure";
                return true;
            }
        }
    }
    return commit(*stock,next);
}

bool Scene::save_construction(const std::filesystem::path& destination,bool assembled) const {
    const auto is_pack=[](const InventoryPart& item) { return !item.fastener_json.empty(); };
    const bool shored=pond_terrain && std::ranges::any_of(pond_terrain->shores,[](const auto& f){return f.span>=0;});
    if (!shored && proposals.empty() && !construction_site && construction_spent.empty() && !std::ranges::any_of(inventory_parts,is_pack)) {
        std::error_code error;
        std::filesystem::remove(destination/"construction-state.txt",error);
        return !error;
    }
    const auto temporary=destination/"construction-state.txt.tmp";
    std::ofstream state(temporary);
    state << "studio-construction-v1 " << construction_serial+assembled << '\n' << std::setprecision(17);
    for (const auto& plan:proposals) {
        state<<"plan "<<std::quoted(plan.key)<<' '<<plan.published<<' '<<plan.offset[0]<<' '
             <<plan.offset[1]<<' '<<plan.offset[2]<<'\n';
        for (const auto& job:plan.jobs) if (!job.stock.empty())
            state<<"allocation "<<std::quoted(job.stock)<<' '<<std::quoted(plan.key)<<'\n';
    }
    if (construction_site && !assembled) {
        const auto& site=*construction_site;
        state << "site " << std::quoted(paper_sheets.at(site.recipe).label) << ' '
              << site.origin[0] << ' ' << site.origin[1] << ' ' << site.origin[2] << ' ' << site.yaw << '\n';
    }
    if (construction_site && !assembled) {
        const auto& site=*construction_site;
        if (site.reverse_skins) state << "skins reverse\n";
        state<<"joint "<<std::quoted(site.adhesive)<<' '<<site.clamped<<' '<<site.glued<<' '
             <<site.clamp_pressure_pa<<' '<<site.cure_seconds<<'\n';
    }
    for (const auto& item:inventory_parts) if (is_pack(item))
        state<<"pack "<<std::quoted(item.identity)<<' '<<std::quoted(item.fastener_json)<<'\n';
    if (pond_terrain) for (const auto& f:pond_terrain->shores) if (f.span>=0)
        state<<"shore "<<std::quoted(inventory_parts.at(f.item).identity)<<' '<<f.foot[0]<<' '
             <<f.foot[1]<<' '<<f.foot[2]<<' '<<f.span<<'\n';
    for (const auto& item:construction_spent) state << "spent " << std::quoted(item) << '\n';
    for (const auto& item:construction_escrow) state << (assembled?"spent ":"escrow ") << std::quoted(item) << '\n';
    state.close();
    std::error_code error;
    if (state) std::filesystem::rename(temporary,destination/"construction-state.txt",error);
    return state && !error;
}

void Scene::restore_construction() {
    std::ifstream state(folder/"construction-state.txt");
    if (!state) return;
    std::string version;
    if (!(state>>version>>construction_serial) || version!="studio-construction-v1")
        throw std::runtime_error("Invalid construction site save");
    std::string record,label;
    std::set<std::string> seen,plans;
    while (state>>record) {
        if (!(state>>std::quoted(label))) throw std::runtime_error("Truncated construction site save");
        if (record=="plan" && plans.insert(label).second) {
            const auto plan=std::ranges::find(proposals,label,&RoomProposal::key);
            if (plan==proposals.end() || !(state>>plan->published>>plan->offset) || !fits_survey(*pond_terrain,*plan))
                throw std::runtime_error("Invalid saved room plan");
        } else if (record=="shore" && pond_terrain && seen.insert(label).second) {
            auto& t=*pond_terrain;
            const auto item=std::ranges::find(inventory_parts,label,&InventoryPart::identity);
            auto f=std::ranges::find(t.shores,std::size_t(item-inventory_parts.begin()),&PondTerrain::Shore::item);
            if (f==t.shores.end() || !(state>>f->foot[0]>>f->foot[1]>>f->foot[2]>>f->span) ||
                (f->span!=0 && f->span!=2) || f->foot[1]>int(t.geometry.dimensions[1])-6 ||
                std::ranges::any_of(f->foot,[](int n){return std::abs(double(n))>std::numeric_limits<int>::max()/2.;}))
                throw std::runtime_error("Invalid tunnel support");
            for (auto at:{f->foot,f->other()}) for (int y=0;y<=5;++y,++at[1]) t.ensure(at);
            map_machine->restore_construction_part(f->item);
        } else if (record=="allocation" && seen.insert(label).second) {
            std::string key;
            if (!(state>>std::quoted(key)) || !plans.contains(key)) throw std::runtime_error("Missing room plan");
            auto& plan=*std::ranges::find(proposals,key,&RoomProposal::key);
            const auto part=std::ranges::find(inventory_parts,label,&InventoryPart::identity);
            if (part==inventory_parts.end() || !plan.published) throw std::runtime_error("Missing room stock");
            const auto job=std::ranges::find(plan.jobs,part->construction_material,&RoomProposal::Job::material);
            if (job==plan.jobs.end() || !job->stock.empty() || job->quantity!=part->construction_quantity)
                throw std::runtime_error("Invalid room material allocation");
            job->stock=label;
            map_machine->restore_construction_part(part-inventory_parts.begin());
        } else if (record=="site" && !construction_site) {
            const auto recipe=std::ranges::find(paper_sheets,label,&PaperSheet::label);
            ConstructionSite site;
            if (recipe==paper_sheets.end() || !recipe->construction || !(state>>site.origin>>site.yaw) ||
                !std::isfinite(site.yaw) || !std::ranges::all_of(site.origin,[](double coordinate) {
                    return std::isfinite(coordinate);
                }))
                throw std::runtime_error("Invalid saved construction site");
            site.recipe=recipe-paper_sheets.begin();
            construction_site=site;
        } else if (record=="pack") {
            const auto pack=std::ranges::find(inventory_parts,label,&InventoryPart::identity);
            if (pack==inventory_parts.end() || pack->fastener_json.empty() || !(state>>std::quoted(pack->fastener_json)) ||
                !pack->fastener_json.starts_with("{") || !pack->fastener_json.ends_with("}") ||
                pack->fastener_json.find_first_of("\r\n")!=std::string::npos)
                throw std::runtime_error("Invalid saved fastener pack");
        } else if (record=="skins" && construction_site && label=="reverse") {
            construction_site->reverse_skins=true;
        } else if (record=="joint" && construction_site) {
            auto& site=*construction_site;
            site.adhesive=label;
            if (!(state>>site.clamped>>site.glued>>site.clamp_pressure_pa>>site.cure_seconds))
                throw std::runtime_error("Invalid construction joint");
        } else if ((record=="spent" || record=="escrow") && seen.insert(label).second) {
            const auto item=std::ranges::find(inventory_parts,label,&InventoryPart::identity);
            if (item==inventory_parts.end() || item->construction_material.empty())
                throw std::runtime_error("Invalid saved construction stock");
            (record=="spent"?construction_spent:construction_escrow).push_back(label);
            map_machine->restore_construction_part(item-inventory_parts.begin());
        } else throw std::runtime_error("Invalid saved construction record");
    }
    if (!state.eof() || (!construction_site && !construction_escrow.empty()))
        throw std::runtime_error("Incomplete construction site save");
}

std::string Scene::set_construction_fastener(std::string_view settings) {
    if (!map_machine) return "The house inventory is unavailable";
    const auto selected = map_machine->inventory_selection();
    const auto index = selected ? map_machine->inventory_slots()[selected-1] : 0;
    if (!index || inventory_parts.at(index-1).fastener_json.empty())
        return "Equip a fastener pack to assign its measured profile";
    std::string drive,profile,collation;
    std::array<double,7> dimensions{};
    std::istringstream input{std::string(settings)};
    if (!(input >> drive >> profile >> dimensions[0] >> dimensions[1] >> dimensions[2] >> dimensions[3] >>
          dimensions[4] >> dimensions[5] >> dimensions[6] >> std::quoted(collation)))
        return "Use fastener DRIVE PROFILE LENGTH DIA ROOT HEAD PROFILED PITCH POINT \"COLLATION\" (mm)";
    const auto [length,diameter,root,head,profiled,pitch,point] = dimensions;
    if (!std::ranges::all_of(dimensions,[](double d) { return std::isfinite(d) && d >= 0.; }) ||
        (drive!="impact" && drive!="phillips") || (profile!="smooth" && profile!="ring" && profile!="helical") ||
        !(length > 0. && root > 0. && root <= diameter && diameter <= head && profiled+point <= length) ||
        (profile!="smooth" && !(profiled>0. && pitch>0. && root<diameter)) ||
        (drive=="phillips" && profile!="helical") ||
        (collation!="" && collation!="framing-strip"))
        return "Fastener dimensions, profile or collation are inconsistent";
    auto& stock = inventory_parts.at(index-1);
    std::ostringstream record;
    record << std::setprecision(17) << "{\"label\":\"Custom measured fasteners\",\"drive\":" << std::quoted(drive)
           << ",\"profile\":" << std::quoted(profile) << ",\"length_mm\":" << length << ",\"diameter_mm\":" << diameter
           << ",\"root_mm\":" << root << ",\"head_mm\":" << head << ",\"profiled_mm\":" << profiled
           << ",\"pitch_mm\":" << pitch << ",\"point_mm\":" << point << ",\"collation\":" << std::quoted(collation) << '}';
    const auto before=stock.fastener_json;
    stock.fastener_json = record.str();
    if (!save_construction(folder)) {
        stock.fastener_json=before;
        return "Cannot save fastener profile";
    }

    return "Saved the fastener geometry on the equipped pack";
}

std::string Scene::set_wall_joint(std::string_view settings) {
    if (!construction_site || construction_building) return "Place a wall sheet before setting its joints";
    bool clamped{}, glued{};
    std::string adhesive;
    double pressure{}, cure{};
    std::istringstream input{std::string(settings)};
    if (!(input >> clamped >> glued >> std::quoted(adhesive) >> pressure >> cure) ||
        !std::isfinite(pressure) || pressure < 0 || !std::isfinite(cure) || cure < 0 ||
        (!clamped && pressure) || (!glued && (cure || !adhesive.empty())) ||
        adhesive.find_first_of("\r\n\t") != std::string::npos)
        return "Use joint CLAMPED GLUED \"ADHESIVE\" PRESSURE_PA CURE_SECONDS with 0 or 1 for each flag";
    if (adhesive.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789 -_.")!=std::string::npos)
        return "Use a simple adhesive name";
    const auto before=*construction_site;
    construction_site->clamped = clamped;
    construction_site->glued = glued;
    construction_site->adhesive = std::move(adhesive);
    construction_site->clamp_pressure_pa = pressure;
    construction_site->cure_seconds = cure;
    if (!save_construction(folder)) {
        *construction_site=before;
        return "Cannot save joint settings";
    }
    return "Saved clamp and glue properties for this wall";
}

bool Scene::use_construction(const std::filesystem::path& editions) {
    if (!map_machine || wall_press.process || !wall_press.ready.empty()) return false;
    if (use_shoring()) return true;
    const auto slots=map_machine->inventory_slots();
    const auto selected=map_machine->inventory_selection();
    if (selected<1 || std::size_t(selected)>slots.size() || !slots[selected-1]) return false;
    const auto index=std::size_t(slots[selected-1]-1);
    const auto& equipped=inventory_parts.at(index);
    const auto sheet=equipped.paper_document.empty()?paper_sheets.end():
        std::ranges::find(paper_sheets,equipped.paper_document,&PaperSheet::document);
    if (!construction_site) {
        if (sheet==paper_sheets.end() || !sheet->construction) return false;
        construction_site=construction_preview(sheet-paper_sheets.begin());
        if (construction_site && !save_construction(folder)) {
            construction_site.reset();
            inventory_feedback="Could not save the construction site";
        } else inventory_feedback=construction_site?"Wall site marked. Equip each material bundle and press E at the site.":
                                                    "Aim the wall sheet at a clear floor";
        return true;
    }
    const auto& site=*construction_site;
    const auto& recipe=paper_sheets.at(site.recipe);
    const auto eye=walking().eye(), ray=heading();
    const auto yaw=site.yaw*std::numbers::pi/180.;
    const Vec right{std::cos(yaw),0.,-std::sin(yaw)};
    double width{};
    for (const auto& [center,half]:recipe.boxes) width=std::max(width,center[0]+half[0]);
    const auto offset=site.origin+right*(width*.5)+Vec{0,.65,0}-eye;
    const auto distance=dot(offset,ray);
    const auto miss=offset-ray*distance;
    if (distance<.1 || distance>3. || dot(miss,miss)>1.05) return false;
    if (sheet!=paper_sheets.end() && sheet->construction) {
        inventory_feedback="Equip wall materials, then a screwdriver. Delete returns deposited bundles.";
        return true;
    }
    if (!equipped.tool && equipped.construction_material.empty()) return false;
    auto needed=recipe.materials;
    const InventoryPart* fastener=nullptr;
    for (const auto& name:construction_escrow) {
        const auto item=std::ranges::find(inventory_parts,name,&InventoryPart::identity);
        if (!item->fastener_json.empty()) fastener=&*item;
        else needed.at(item->construction_material)-=item->construction_quantity;
    }
    if (!equipped.construction_material.empty()) {
        if (!equipped.fastener_json.empty() && !fastener)
            needed.emplace("fastener",equipped.construction_quantity);
        const auto material=needed.find(equipped.construction_material);
        if (material==needed.end() || material->second<equipped.construction_quantity ||
            !map_machine->deposit_construction_part(index)) {
            inventory_feedback="The wall does not need this bundle";
            return true;
        }
        construction_escrow.push_back(equipped.identity);
        material->second-=equipped.construction_quantity;
        if (!save_construction(folder)) {
            construction_escrow.pop_back();
            map_machine->withdraw_construction_part(index);
            inventory_feedback="Could not save the deposited material";
        } else {
            inventory_feedback=std::ranges::all_of(needed,[](const auto& row) { return row.second==0; })?
                "Materials complete. Equip the screwdriver and press E to assemble.":"Deposited "+equipped.label;
            sync_inventory_poses();
        }
        return true;
    }
    if (!std::ranges::all_of(needed,[](const auto& row) { return row.second==0; })) {
        inventory_feedback="Deposit all required wall materials before assembly";
        return true;
    }
    if (recipe.tool!="screwdriver") {
        inventory_feedback="The wall sheet has no supported assembly tool";
        return true;
    }
    const auto clear=map_machine->room_edit_card_ready()?map_machine->edit_clearance(0.):MapMachine::Card::refused;
    if (clear==MapMachine::Card::pending) {
        card_retry=[this,editions] { return use_construction(editions); };
        return true;
    }
    if (clear!=MapMachine::Card::answered) {
        inventory_feedback="Install the fabricated Room Edit card before assembly";
        return true;
    }
    std::ostringstream packet;
    packet << std::setprecision(17) << "construction {\"site\":\"built-wall-" << construction_serial+1
           << "\",\"at_m\":[" << site.origin[0] << ',' << site.origin[1] << ',' << site.origin[2]
           << "],\"yaw_deg\":" << site.yaw << ",\"tool\":" << std::quoted(
                  equipped.fastening_tool.empty()?std::string("screwdriver"):equipped.fastening_tool)
           << ",\"head_standout_mm\":" << equipped.head_standout_mm;
    construction_site->tool=index;
    packet << ",\"reverse_skins\":" << std::boolalpha << site.reverse_skins;
    packet << ",\"joint\":{\"clamped\":" << std::boolalpha << site.clamped << ",\"glued\":" << site.glued
           << ",\"adhesive\":" << std::quoted(site.adhesive) << ",\"clamp_pressure_pa\":" << site.clamp_pressure_pa
           << ",\"cure_seconds\":" << site.cure_seconds << "}";
    if (fastener) packet << ",\"fastener\":" << fastener->fastener_json;
    packet << ",\"escrow\":{";
    const char* separation="";
    for (const auto& [material,quantity]:recipe.materials) {
        packet << separation << std::quoted(material) << ':' << quantity;
        separation=",";
    }
    packet << "}}\n";
    queue_property_edit(nullptr,packet.str(),"Assembling the wall and rebuilding collision",editions);
    construction_building=bool(wall_press.process);
    if (!construction_building) inventory_feedback=wall_press.feedback;
    return true;
}

bool Scene::cancel_construction() {
    if (!construction_site || !map_machine || wall_press.process || !wall_press.ready.empty()) return false;
    const auto delta=construction_site->origin-walking().eye();
    if (dot(delta,delta)>16.) return false;
    const auto snapshot=map_machine->inventory_for_reload();
    auto site=std::exchange(construction_site,std::nullopt);
    auto escrow=std::exchange(construction_escrow,{});
    for (const auto& name:escrow) {
        const auto item=std::ranges::find(inventory_parts,name,&InventoryPart::identity);
        if (!map_machine->withdraw_construction_part(item-inventory_parts.begin())) {
            map_machine->restore_inventory_for_reload(snapshot);
            construction_site=site;
            construction_escrow=std::move(escrow);
            inventory_feedback="Could not return the deposited materials";
            return true;
        }
    }
    if (!save_construction(folder)) {
        map_machine->restore_inventory_for_reload(snapshot);
        construction_site=site;
        construction_escrow=std::move(escrow);
        inventory_feedback="Could not save construction cancellation";
        return true;
    }
    sync_inventory_poses();
    inventory_feedback="Wall site cleared. Deposited bundles returned to inventory.";
    return true;
}

bool Scene::edit_wall_opening(bool remove,const std::filesystem::path& editions) {
    auto& job=wall_press;
    if (job.active || job.process || !job.ready.empty()) return false;
    const auto* wall=aimed_wall_press();
    const auto reject=[&](const char* feedback) {
        inventory_feedback=feedback;
        return true;
    };
    if (!wall) return reject("Aim at the room wall");
    if (!map_machine || !map_machine->room_edit_card_ready())
        return reject("Program and install the Room edit card in the game-system rack");
    if (!remove && std::ranges::any_of(excavations,[&](const Excavation& site) {
        if (!site.open) return false;
        const auto target=std::ranges::find(job.targets,site.wall,&WallPress::Target::key);
        const auto cross=2-wall->axis;
        return target!=job.targets.end() && target->axis==wall->axis &&
            wall->plane>=target->low[wall->axis] && wall->plane<=target->high[wall->axis] &&
            std::min(wall->high[cross],target->high[cross])>std::max(wall->low[cross],target->low[cross]) &&
            std::min(wall->high[1],target->high[1])>std::max(wall->low[1],target->low[1]);
    }))
        return reject("Close the excavation before cutting another opening in this wall");
    const auto eye=walking().eye(), forward=heading();
    if (!remove && std::abs(forward[wall->axis])<1e-8) return reject("Face the wall to place an opening");
    const auto cross=2-wall->axis;
    const auto span=wall->high[cross]-wall->low[cross];
    const auto center=remove?0.:eye[cross]+forward[cross]*(wall->plane-eye[wall->axis])/forward[wall->axis]-wall->low[cross];
    const auto [stud_width,stud_depth]=opening_studs[opening_settings[2]];
    const auto margin=remove?0.:std::min({center-.52-2.*stud_width,span-center-.52-2.*stud_width,
                                        wall->high[1]-wall->low[1]-2.18-2.*stud_width});
    MapMachine::EditResult reply{};
    const auto card=map_machine->edit_property({center,0.,0.,0.,0.,span,0.,0.,0.,0.,margin},reply);
    if (card==MapMachine::Card::pending) {
        card_retry=[this,remove,editions] { return edit_wall_opening(remove,editions); };
        return true;
    }
    if (card!=MapMachine::Card::answered || reply[3]<1.-1e-8 || std::abs(reply[0]-center)>1.e-7)
        return reject("The Room edit card found insufficient opening clearance");
    std::ostringstream command;
    command << "opening " << wall->key << ' ' << std::setprecision(17) << reply[0] << ' '
            << (remove?"remove":opening_styles[opening_settings[0]]) << ' '
            << opening_materials[opening_settings[1]] << ' ' << stud_width << ' ' << stud_depth << '\n';
    if (queue_property_edit(wall,command.str(),"Saving opening and rebuilding the property",editions) && !job.active)
        inventory_feedback=job.feedback;
    return true;
}

bool Scene::step_wall_press(double dt,int direction) {
    auto& job=wall_press;
    const auto fail=[&](std::string message) {
        cancel_wall_press();
        job.response.clear();
        job.feedback=std::move(message);
        inventory_feedback=job.feedback;
        construction_building=false;
        if (job.process) SDL_KillProcess(job.process.get(),true);
        job.process.reset();
        return true;
    };
    if (!job.ready.empty()) return false;
    if (job.process) {
        char bytes[8192];
        const auto read=SDL_ReadIO(SDL_GetProcessOutput(job.process.get()),bytes,sizeof(bytes));
        job.response.append(bytes,read);
        if (SDL_WaitProcess(job.process.get(),false,nullptr) || job.response.size()>32768 ||
            SDL_GetTicks()-job.requested_at>900000u) return fail("Property build worker stopped responding");
        const auto end=job.response.find('\n');
        if (end==std::string::npos) return false;
        std::istringstream reply(job.response.substr(0,end));
        std::string verb,message;
        reply >> verb;
        if (verb=="ready" && reply>>std::quoted(message)) {
            job.ready=std::filesystem::u8path(message);
            return true;
        }
        if (verb=="error" && reply>>std::quoted(message)) return fail(message);
        if (verb=="unchanged") return fail("The saved room layout did not change");
        return fail("Invalid property build response");
    }
    if (!job.active) {
        if (!direction) {
            job.direction=0;
            return false;
        }
        if (job.direction==direction) return false;
        const auto* target=aimed_wall_press();
        if (!target) return false;
        job.direction=direction;
        const auto room=target->key.substr(0,target->key.rfind('/')+1);
        if (std::ranges::any_of(excavations,[&](const Excavation& site) {
            return site.open && site.wall.starts_with(room);
        })) return fail("This room has an open excavation");
        if (!map_machine || !map_machine->room_edit_card_ready())
            return fail("Program and install the Room edit card in the game-system rack");
        // The limits count from the baked plane, so what is left is the limit less where the wall already sits.
        const auto pressed=target->committed*target->sign;
        const auto travel=direction>0?target->forward-pressed:target->inward+pressed;
        const auto clear=map_machine->edit_clearance(travel-1e-7);
        if (clear==MapMachine::Card::pending) {
            job.direction=0;   // asked; the card answers after the house tick
            return false;
        }
        if (clear!=MapMachine::Card::answered) return fail("Wall at its clearance limit");
        job.active=target;
        job.distance=target->committed;
        job.heave=target->heave;
        job.frontier=target->frontier;
        job.asked.reset();
        job.elapsed=0.;
        job.feedback="Wall press engaged";
    }
    const auto& wall=*job.active;
    if (direction!=job.direction) {
        if (std::abs(job.distance-wall.committed)<1e-7) return fail("Wall at its clearance limit");
        // Released: the wall stays where the press left it, and that is saved with the game.
        auto& released=job.targets[std::size_t(job.active-job.targets.data())];
        released.committed=job.distance;
        released.heave=job.heaved==&released?job.heave:0.;
        released.frontier=released.heave>0.?job.frontier:0.;
        settle_wall_heave();
        job.active=nullptr;
        job.asked.reset();
        job.distance=job.heave=job.frontier=job.elapsed=0.;
        job.feedback=save_wall_press()?"Wall saved":"Could not save the wall position";
        inventory_feedback=job.feedback;
        return true;
    }
    const auto& camera=walking().position;
    const auto axis=wall.axis;
    const auto gap=(camera[axis]-(wall.plane+job.distance))*direction*wall.sign;
    if (gap>0. && gap<=.34 &&
        camera[1]>=wall.low[1]-.25 && camera[1]<=wall.high[1]+.25 &&
        camera[2-axis]>=wall.low[2-axis]-.25 && camera[2-axis]<=wall.high[2-axis]+.25) {
        job.feedback="Wall press paused at the player's clearance";
        return false;
    }
    // The press asks the card where the wall may go, and moves it when the house tick has run the card.
    job.elapsed+=dt;
    if (!job.asked) {
        job.asked=MapMachine::EditWork{job.distance*wall.sign,double(direction),wall.speed,job.elapsed,
            wall.inward,wall.forward,wall.soil_start,wall.cavity,wall.saved_heave,wall.area,0.};
        job.elapsed=0.;
    }
    MapMachine::EditResult reply{};
    const auto card=map_machine->edit_property(*job.asked,reply);
    if (card==MapMachine::Card::pending) return false;
    job.asked.reset();
    if (card!=MapMachine::Card::answered || reply[3]<1.-1e-8) return fail("The Room edit card did not return wall clearance");
    const auto [distance,frontier,heave,allowed]=reply;
    constexpr double tolerance=1e-7;
    if (distance < -wall.inward-tolerance || distance > wall.forward+tolerance ||
        frontier < std::max(wall.soil_start,distance)-tolerance ||
        heave < wall.saved_heave-tolerance)
        return fail("The Room edit card returned a result outside the wall's limits");
    if (std::abs(distance*wall.sign-job.distance)<tolerance) {
        job.feedback="Wall at its clearance limit";
        return false;
    }
    preview_wall_press(distance*wall.sign,heave,frontier);
    job.feedback="Wall press engaged";
    return true;
}

const Scene::ShopStation* Scene::aimed_engine_shop() const {
    const auto& world=walking();
    const auto eye=world.eye(), forward=heading();
    const ShopStation* station=nullptr;
    double reach=1.8;
    for (const auto& item:engine_shop) {
        const auto facing=dot(forward,item.normal);
        if (facing>=-1e-8) continue;
        const auto offset=item.position-eye;
        const Vec absolute_normal{std::abs(item.normal[0]),std::abs(item.normal[1]),std::abs(item.normal[2])};
        const auto distance=(dot(offset,item.normal)+dot(item.half,absolute_normal))/facing;
        if (distance<=.02 || distance>=reach) continue;
        const auto miss=eye+forward*distance-item.position;
        if (std::abs(miss[0])>item.half[0]+.001 || std::abs(miss[1])>item.half[1]+.001 ||
            std::abs(miss[2])>item.half[2]+.001 || inventory_ray_blocked(world,eye,forward,distance)) continue;
        reach=distance;
        station=&item;
    }
    return station;
}

bool Scene::use_engine_shop() {
    const auto* station=aimed_engine_shop();
    if (!station || shop_recipes.empty()) return false;
    if (station->selector) {
        const auto selected=(active_shop_recipe+1)%shop_recipes.size();
        const auto& displayed=shop_recipes[selected];
        if (!save_engine_shop(selected,displayed.parts)) {
            inventory_feedback="Could not select the engine recipe";
            return true;
        }
        active_shop_recipe=selected;
        for (const auto& recipe:shop_recipes) {
            auto pose=identity;
            if (&recipe!=&displayed || !recipe.parts.contains(recipe.output)) pose[13]=1024.f;
            if (local_walk) local_walk->poses.at(recipe.pose)=pose;
            else map_machine->set_inventory_pose(recipe.pose,pose);
        }
        inventory_feedback="Engine recipe selected: "+displayed.label;
        return true;
    }
    if (house_power.ready() && !house_power.supplies("garage")) {
        inventory_feedback="The engine shop has no power";
        return true;
    }
    auto& recipe=shop_recipes[active_shop_recipe];
    const auto& work=station->work.at(recipe.engine);
    for (const auto& part:work.requires_parts) if (!recipe.parts.contains(part)) {
        inventory_feedback="Required part: "+part;
        return true;
    }
    auto next=recipe.parts;
    next.insert(work.produces.begin(),work.produces.end());
    if (next==recipe.parts) {
        inventory_feedback=station->label+" has finished this work";
        return true;
    }
    if (!save_engine_shop(active_shop_recipe,next)) {
        inventory_feedback="Could not save the engine shop work";
        return true;
    }
    recipe.parts=std::move(next);
    if (recipe.parts.contains(recipe.output)) {
        if (local_walk) local_walk->poses.at(recipe.pose)=identity;
        else map_machine->set_inventory_pose(recipe.pose,identity);
    }
    inventory_feedback=work.produces.front()+" complete";
    return true;
}

bool Scene::save_engine_shop(std::size_t selected,const std::set<std::string>& selected_parts) const {
    const auto path=folder/"engine-shop.txt";
    auto temporary=path;
    temporary+=".tmp";
    std::ofstream file(temporary);
    file << "studio-engine-shop-v2\n" << std::quoted(shop_recipes[selected].engine) << '\n';
    for (const auto& recipe:shop_recipes)
        for (const auto& part:&recipe==&shop_recipes[selected]?selected_parts:recipe.parts)
            file << std::quoted(recipe.engine) << ' ' << std::quoted(part) << '\n';
    file.close();
    std::error_code error;
    if (file) std::filesystem::rename(temporary,path,error);
    return file && !error;
}

bool Scene::use_face_control(int steps, bool capture) {
    const auto* nearest = aimed_face_control();
    if (!nearest || nearest->machine.empty() || (steps && !nearest->drag)) return false;
    if (capture && nearest->drag && nearest->action != "follow") {
        held_control = nearest;
        return true;
    }
    return dispatch_control(*nearest,steps);
}

bool Scene::drag_face_control(double y, double x) {
    if (!held_control) return false;
    const auto eye = walking().eye();
    const auto ray = point(walking().poses.at(held_control->pose),held_control->center)-eye;
    const auto distance = std::sqrt(dot(ray,ray));
    if (distance <= .02) return false;
    for (const auto& door : walking().doors) {
        const auto hit = door.cabinet_hit(eye,ray*(1./distance),walking().poses.at(door.pose));
        if (hit && *hit < distance) {
            release_face_control();
            return false;
        }
    }
    face_drag_distance += std::abs(y) >= std::abs(x) ? -y : x;
    constexpr double detent = 6.;
    const auto steps = static_cast<int>(face_drag_distance/detent);
    if (steps) {
        face_drag_distance -= steps*detent;
        face_drag_moved = true;
        dispatch_control(*held_control, steps);
    }
    return true;
}

void Scene::release_face_control(bool click) {
    if (click && held_control && aimed_face_control() == held_control && !face_drag_moved &&
        (held_control->detented || held_control->is_phong() || held_control->machine == "geometry"))
        dispatch_control(*held_control,0);
    held_control = nullptr;
    face_drag_distance = 0.;
    face_drag_moved = false;
}

bool Scene::touch_map_console() {
    if (!monitor || !monitor->roster || !map_machine) return false;
    const auto people = map_machine->occupants();
    const auto selected = std::find_if(people.begin(), people.end(), [](const auto& person) { return person.selected; });
    const auto view = monitor->view(map_machine->display_settings(),
                                    selected == people.end() ? std::nullopt : std::optional{selected->feet});
    const auto hit = monitor->touched_pixel(walking().eye(), heading(), view);
    if (!hit) return false;
    std::vector<Vec> feet;
    for (const auto& person : people) feet.push_back(person.feet);
    const auto markers = monitor->markers(feet);
    const MapOccupant* nearest = nullptr;
    double best = 18.;
    for (std::size_t i = 0; i < people.size(); ++i) {
        const auto& point = markers[i];
        const auto distance = std::hypot(point[0]-(*hit)[0], point[1]-(*hit)[1]);
        if (distance < best) { best = distance; nearest = &people[i]; }
    }
    if (nearest) map_machine->console_action(MapConsoleAction::select, static_cast<int>(nearest->slot));
    return true;
}

void Scene::stop() { send({WalkOperation::stop}); }

void Scene::place_for_verification(const Vec& position) {
    send({WalkOperation::place, {position[0], position[1], position[2]}});
}

void Scene::resume_after_wall_press(const Vec& eye,const Vec& direction) {
    send({WalkOperation::place,{eye[0],eye[1],eye[2]}});
    const auto& world=walking();
    send({WalkOperation::look,{(std::atan2(direction[2],direction[0])-world.yaw)/world.sensitivity,
                               (world.pitch-std::asin(std::clamp(direction[1],-1.,1.)))/world.sensitivity}},false);
    sync_inventory_poses();
}

void Scene::open_for_verification(std::size_t door) {
    send({WalkOperation::open_door, {static_cast<double>(door)}});
}

int WalkWorld::apply(const WalkCommand& command) {
    const auto& p = command.parameters;
    switch (command.operation) {
    case WalkOperation::reset: reset(); break;
    case WalkOperation::look: look(p[0], p[1]); break;
    case WalkOperation::use:
        if (const Door* door = use()) return static_cast<int>(door - doors.data());
        return -1;
    case WalkOperation::doors: return move_doors(p[0]);
    case WalkOperation::walk: {
        const auto flags = static_cast<int>(p[3]);
        const auto stance = flags & 4 ? WalkStance::crouch : flags & 8 ? WalkStance::bend : WalkStance::standing;
        walk(p[0], p[1], p[2], flags & 1, flags & 2, stance);
        break;
    }
    case WalkOperation::stop: velocity = {}; break;
    case WalkOperation::place: position = {p[0], p[1], p[2]}; break;
    case WalkOperation::dial: {
        const auto index = static_cast<std::size_t>(p[0]);
        if (index >= curtains.size() || curtains[index].dial_owner.empty()) return 0;
        const auto owner = curtains[index].dial_owner;
        for (auto& curtain : curtains)
            if (curtain.dial_owner == owner) curtain.set_level(p[1]);
        return 1;
    }
    case WalkOperation::spawn: spawn = {p[0], p[1], p[2]}; reset(); break;
    case WalkOperation::open_door: {
        auto& door = doors.at(static_cast<std::size_t>(p[0]));
        door.target = door.open;
        break;
    }
    }
    return 0;
}

int WalkWorld::apply(WalkActor& actor, const WalkCommand& command) {
    // The actor owns contact history. Geometry, door poses and the physics law stay shared.
    auto& local = static_cast<WalkActor&>(*this);
    std::swap(local, actor);
    try {
        const auto result = apply(command);
        std::swap(local, actor);
        return result;
    } catch (...) {
        std::swap(local, actor);
        throw;
    }
}

void WalkWorld::input(const char* name, double value) { inputs[physics_in.at(name)] = value; }

void WalkWorld::reset() {
    position = spawn;
    eye_level = eye_height;
    lean_distance = 0.;
    yaw = std::atan2(start_direction[2], start_direction[0]);
    pitch = std::asin(unit(start_direction)[1]);
    velocity = {};
    vertical_velocity = 0;
    grounded = true;
    contacts.assign(colliders.size(), Collider::none);
}

void WalkWorld::look(double x, double y) {
    yaw += x*sensitivity;
    pitch = std::clamp(pitch-y*sensitivity, -1.35, 1.35);
}

Vec WalkWorld::heading() const {
    const double c = std::cos(pitch);
    return {std::cos(yaw)*c, std::sin(pitch), std::sin(yaw)*c};
}

Vec WalkWorld::eye() const {
    if (lean_distance <= 0.) return position;
    const Vec forward{std::cos(yaw),0.,std::sin(yaw)};
    // Sweep the camera's near plane so leaning at a rack cannot put it
    // through the faceplate. The walker's body and feet stay at position.
    double distance = lean_distance;
    constexpr double clearance = .08;
    for (const auto& box : colliders) {
        if (box.surface || position[1]+clearance <= box.minimum[1] ||
            position[1]-clearance >= box.maximum[1]) continue;
        double enter = 0., leave = distance;
        for (int axis : {0,2}) {
            const double low = box.minimum[axis]-clearance-position[axis];
            const double high = box.maximum[axis]+clearance-position[axis];
            const double ray = forward[axis];
            if (std::abs(ray) < 1e-10) {
                if (low > 0. || high < 0.) { enter = 1.; leave = 0.; break; }
                continue;
            }
            const auto [near,far] = std::minmax({low/ray,high/ray});
            enter = std::max(enter,near);
            leave = std::min(leave,far);
        }
        if (enter <= leave) distance = enter;
        if (distance <= 0.) break;
    }
    return position + forward*distance;
}

std::optional<double> Door::cabinet_hit(const Vec& eye, const Vec& ray, const Mat& matrix) const {
    if (cabinet_height <= 0.) return std::nullopt;
    const auto center = point(matrix,threshold);
    const auto facing = direction(matrix,normal);
    const auto along = dot(ray,facing);
    if (std::abs(along) < 1e-6) return std::nullopt;
    const auto hit = dot(center-eye,facing)/along;
    if (hit < .02) return std::nullopt;
    const auto offset = eye+ray*hit-center;
    if (std::abs(dot(offset,direction(matrix,right))) > width*.5 ||
        std::abs(dot(offset,direction(matrix,up))) > cabinet_height*.5) return std::nullopt;
    return hit;
}

const Door* WalkWorld::use() {
    const Vec forward = heading();
    const auto camera = eye();
    double nearest = 2.8;
    Door* chosen = nullptr;
    for (auto& door : doors) {
        if (door.cabinet_height > 0.) {
            const auto hit = door.cabinet_hit(camera,forward,poses.at(door.pose));
            if (hit && *hit < nearest && *hit <= 1.65) {
                nearest = *hit;
                chosen = &door;
            }
            continue;
        }
        const Vec offset = door.threshold + Vec{0, eye_height*.67, 0} - camera;
        const double along = dot(offset, forward);
        if (along <= 0 || along > nearest) continue;
        const Vec miss = offset - forward*along;
        if (dot(miss, miss) > std::pow(door.width*.67, 2)) continue;
        nearest = along;
        chosen = &door;
    }
    Curtain* pull = nullptr;
    for (auto& curtain : curtains) {
        const Vec offset = curtain.pull-camera;
        const double along = dot(offset,forward);
        if (along <= 0. || along >= nearest || along > 1.85) continue;
        const auto miss = offset-forward*along;
        if (dot(miss,miss) > .12*.12) continue;
        nearest = along;
        pull = &curtain;
    }
    if (pull) {
        pull->target_open = !pull->target_open;
        return nullptr;
    }
    if (!chosen || chosen->locked) return nullptr;
    chosen->target = chosen->target == chosen->open ? 0 : chosen->open;
    return chosen;
}

bool WalkWorld::move_doors(double dt) {
    bool dirty = false;
    for (auto& door : doors) {
        if (door.value == door.target) continue;
        door.update(dt, poses);
        dirty = true;
    }
    if (dirty)
        for (auto& box : colliders)
            if (box.pose) box.update(poses[box.pose]);
    for (auto& curtain : curtains) {
        const int before = curtain.sample();
        curtain.step(dt);
        dirty = curtain.sample() != before || dirty;
    }
    if (dirty) ++motion_revision;
    return dirty;
}

// Host contact adapter for the Living Map controller. The numerical world
// step below is the exported Turing law loaded from the property package.
void WalkWorld::horizontal(const Vec& previous, Vec& target) {
    auto& x = target[0];
    auto& z = target[2];
    contacts.resize(colliders.size(), Collider::none);
    for (std::size_t index = 0; index < colliders.size(); ++index) {
        const auto& box = colliders[index];
        auto& side = contacts[index];
        if (box.surface || previous[1]+radius <= box.minimum[1]+1e-5 ||
            previous[1]-height() >= box.maximum[1]-1e-5) continue;
        const double clearance = radius*box.radius_scale;
        const double left = box.minimum[0]-clearance, right = box.maximum[0]+clearance;
        const double back = box.minimum[2]-clearance, front = box.maximum[2]+clearance;
        if (previous[0] <= left) side = Collider::west;
        else if (previous[0] >= right) side = Collider::east;
        else if (previous[2] <= back) side = Collider::south;
        else if (previous[2] >= front) side = Collider::north;
        if (z > back && z < front) {
            if ((previous[0] <= left && x > left) ||
                (previous[0] > left && previous[0] < right && side == Collider::west && x > previous[0]))
                { x = left; velocity[0] = 0; }
            else if ((previous[0] >= right && x < right) ||
                     (previous[0] > left && previous[0] < right && side == Collider::east && x < previous[0]))
                { x = right; velocity[0] = 0; }
        }
        if (x > left && x < right) {
            if ((previous[2] <= back && z > back) ||
                (previous[2] > back && previous[2] < front && side == Collider::south && z > previous[2]))
                { z = back; velocity[1] = 0; }
            else if ((previous[2] >= front && z < front) ||
                     (previous[2] > back && previous[2] < front && side == Collider::north && z < previous[2]))
                { z = front; velocity[1] = 0; }
        }
    }
}

void WalkWorld::vertical(double dt) {
    input("dt", dt);
    input("position_x", position[0]); input("position_y", position[1]); input("position_z", position[2]);
    input("velocity_y", vertical_velocity);
    input("minimum_y",minimum[1]+height()-radius);
    physics(inputs.data(), outputs.data());
    const double next = outputs[physics_out.at("position_y_next")];
    vertical_velocity = outputs[physics_out.at("velocity_y_next")];
    if (!std::isfinite(next) || !std::isfinite(vertical_velocity))
        throw std::runtime_error("Compiled world physics produced non-finite output");
    const double previous_foot = position[1]-height(), next_foot = next-height();
    double support = -std::numeric_limits<double>::infinity();
    if (vertical_velocity <= .18) {
        for (const auto& surface : surfaces) {
            const auto& matrix=poses.at(surface.pose);
            const auto origin=point(matrix,surface.origin);
            const double height=origin[1];
            if (height <= support || height > previous_foot+.202 || height < next_foot-.058) continue;
            const Support moved{origin,direction(matrix,surface.u),direction(matrix,surface.v),0};
            if (moved.contains(position[0],position[2])) support=height;
        }
    }
    if (!std::isfinite(support) && vertical_velocity <= .15) {
        for (const auto& box : colliders) {
            const double top = box.maximum[1];
            if (box.walk_support && top > support && previous_foot >= top-.035 && next_foot <= top+.012 &&
                position[0] >= box.minimum[0]-radius && position[0] <= box.maximum[0]+radius &&
                position[2] >= box.minimum[2]-radius && position[2] <= box.maximum[2]+radius) support = top;
        }
    }
    grounded = std::isfinite(support) || next <= minimum[1]+height()+.035;
    position[1] = std::isfinite(support) ? support+height() : next;
    if (grounded) vertical_velocity = 0;
}

void WalkWorld::walk(double dt, double forward, double strafe, bool sprint, bool jump, WalkStance stance) {
    const double target_height = stance == WalkStance::bend ? bend_eye_height :
                                 stance == WalkStance::crouch ? crouch_eye_height : eye_height;
    double lift = std::clamp(target_height-eye_level,-2.8*dt,2.8*dt);
    if (lift > 0.) {
        const double head = position[1]+radius;
        for (const auto& box : colliders) {
            const double clearance = radius*box.radius_scale;
            if (box.minimum[1] < head+lift && box.maximum[1] > head &&
                position[0] > box.minimum[0]-clearance && position[0] < box.maximum[0]+clearance &&
                position[2] > box.minimum[2]-clearance && position[2] < box.maximum[2]+clearance)
                lift = std::max(0.,box.minimum[1]-head);
        }
    }
    position[1] += lift;
    eye_level += lift;
    const double target_lean = stance == WalkStance::bend && eye_level > bend_eye_height-.05 ? .15 : 0.;
    lean_distance += std::clamp(target_lean-lean_distance,-1.5*dt,1.5*dt);
    const bool standing = stance == WalkStance::standing && eye_level >= eye_height-1e-6;
    if (jump && grounded && standing) { vertical_velocity = jump_speed; grounded = false; }
    const double speed = move_speed * (standing ? (sprint ? run_multiplier : 1.) :
                                      eye_level >= bend_eye_height-.05 ? .72 : .49);
    const double x = std::cos(yaw), z = std::sin(yaw);
    if (std::hypot(forward, strafe) > .05) {
        const Point2 delta{(x*forward-z*strafe)*speed-velocity[0], (z*forward+x*strafe)*speed-velocity[1]};
        const double length = std::hypot(delta[0], delta[1]);
        const double scale = length > 18*dt ? 18*dt/length : 1;
        for (int i = 0; i < 2; ++i) velocity[i] += delta[i]*scale;
    } else {
        const double friction = std::exp(-18*dt);
        for (auto& value : velocity) value *= friction;
        if (std::hypot(velocity[0], velocity[1]) < .008) velocity = {};
    }
    const Vec previous = position;
    Vec target = previous + Vec{velocity[0]*dt, 0, velocity[1]*dt};
    horizontal(previous, target);
    for (int axis : {0, 2}) target[axis] = std::clamp(target[axis], minimum[axis]+radius, maximum[axis]-radius);
    position = target;
    vertical(dt);
}
namespace {
struct SavedPickup {
    std::string kind, identity, label, revision, bin, profile, paper, mesh_scope, mesh, board, receipt;
    std::uint64_t job{};
    int site{};
    bool in_programmer{};
};

std::filesystem::path custody_drive() {
    if (const auto* drive=std::getenv("NODUS_PROGRAMMER_DISK"); drive && *drive) return std::filesystem::u8path(drive);
    return {};
}

std::filesystem::path custody_relative(const std::filesystem::path& root,const std::filesystem::path& asset) {
    if (root.empty() || asset.empty()) return {};
    const auto relative=std::filesystem::weakly_canonical(asset).lexically_relative(std::filesystem::weakly_canonical(root));
    if (relative.empty() || relative.has_root_path() || *relative.begin()==".." || relative==".") return {};
    return relative;
}

std::filesystem::path custody_asset(const std::filesystem::path& root,const std::string& name) {
    const auto relative=std::filesystem::u8path(name);
    if (root.empty() || relative.empty() || relative.has_root_path() ||
        std::ranges::any_of(relative,[](const auto& segment) { return segment==".."; }))
        throw std::runtime_error("Invalid inventory asset path");
    const auto path=(root/relative).lexically_normal();
    if (custody_relative(root,path).empty() || !std::filesystem::is_regular_file(path))
        throw std::runtime_error("Inventory asset is unavailable: "+name);
    return path;
}
} // namespace

bool Scene::save_inventory_custody() const {
    if (!map_machine) return true;
    const auto first=std::ranges::find_if(inventory_parts,[](const InventoryPart& part) { return part.pose<0; });
    const auto path=folder/"inventory-custody.txt";
    std::error_code error;
    if (first==inventory_parts.end() && !map_machine->learning_state().graph) {
        std::filesystem::remove(path,error);
        return !error;
    }
    const auto authored=std::size_t(first-inventory_parts.begin());
    const auto drive=custody_drive();
    std::ostringstream content;
    content<<"studio-inventory-custody-v1\n"<<authored<<' '<<inventory_parts.size()<<"\n";
    for (std::size_t item=0; item<authored; ++item) content<<std::quoted(inventory_parts[item].identity)<<'\n';
    const auto identity_at=[&](const std::optional<std::size_t>& index) {
        return index?inventory_parts.at(*index).identity:std::string{};
    };
    for (std::size_t item=authored; item<inventory_parts.size(); ++item) {
        const auto& part=inventory_parts[item];
        if (part.pose>=0 || !part.output_item) throw std::runtime_error("Dynamic inventory no longer follows authored items");
        SavedPickup entry;
        entry.identity=part.identity;
        entry.label=part.label;
        entry.revision=part.fabrication_key;
        entry.bin=identity_at(part.pickup_bin);
        if (const auto* chip=map_machine->programmed_chip(item)) {
            entry.kind=chip->factory ? "factory-chip" : "chip";
            entry.board=chip->board;
            entry.profile=inventory_parts.at(chip->part).identity;
            entry.job=chip->job;
            entry.site=chip->site;
            entry.in_programmer=map_machine->programmed_chip_in_socket(chip->site)==item;
            entry.receipt=custody_relative(chip->factory ? folder : drive,chip->receipt).generic_string();
            if (entry.receipt.empty()) throw std::runtime_error("Saved chip receipt is outside its asset root");
        } else if (!part.paper_document.empty()) {
            entry.kind="paper";
            entry.paper=custody_relative(folder,part.paper_document).generic_string();
            if (entry.paper.empty()) throw std::runtime_error("Saved sheet is outside the property edition");
        } else if (part.office_parcel) {
            entry.kind="parcel";
        } else if (part.printed_from) {
            entry.kind="print";
            entry.profile=identity_at(part.printed_from);
        } else {
            entry.kind="fabricator";
        }
        if (!part.image_mesh.empty() && std::filesystem::is_regular_file(part.image_mesh)) {
            auto mesh=custody_relative(folder,part.image_mesh);
            entry.mesh_scope="edition";
            if (mesh.empty()) {
                mesh=custody_relative(drive,part.image_mesh);
                entry.mesh_scope="drive";
            }
            if (mesh.empty()) throw std::runtime_error("Saved inventory preview is outside its asset roots");
            entry.mesh=mesh.generic_string();
        }
        for (const auto* value:{&entry.kind,&entry.identity,&entry.label,&entry.revision,&entry.bin,&entry.profile,
                                &entry.paper,&entry.mesh_scope,&entry.mesh,&entry.board,&entry.receipt})
            content<<std::quoted(*value)<<' ';
        content<<entry.job<<' '<<entry.site<<' '<<entry.in_programmer<<'\n';
    }
    const auto state=map_machine->inventory_for_reload();
    content<<state.size()<<'\n';
    for (const auto& [field,values]:state) {
        content<<std::quoted(field)<<' '<<values.size();
        for (const auto value:values) content<<' '<<value;
        content<<'\n';
    }
    auto pending=path;
    pending+=".tmp";
    std::ofstream file(pending);
    file<<content.str();
    file.close();
    if (file) std::filesystem::rename(pending,path,error);
    return file && !error;
}

bool Scene::restore_inventory_custody() {
    std::ifstream file(folder/"inventory-custody.txt");
    if (!file) return false;
    std::string schema;
    std::size_t authored{},total{};
    if (!(file>>schema>>authored>>total) || schema!="studio-inventory-custody-v1" ||
        authored!=inventory_parts.size() || total<authored || total>100000)
        throw std::runtime_error("Inventory custody does not match this edition");
    std::map<std::string,std::size_t,std::less<>> profiles;
    for (std::size_t index=0; index<authored; ++index) {
        std::string name;
        if (!(file>>std::quoted(name)) || inventory_parts[index].identity!=name ||
            !profiles.emplace(std::move(name),index).second)
            throw std::runtime_error("Authored inventory order changed in this edition");
    }
    std::vector<SavedPickup> pickups(total-authored);
    std::set<std::string,std::less<>> identities;
    for (auto& entry:pickups) {
        for (auto* value:{&entry.kind,&entry.identity,&entry.label,&entry.revision,&entry.bin,&entry.profile,
                          &entry.paper,&entry.mesh_scope,&entry.mesh,&entry.board,&entry.receipt}) file>>std::quoted(*value);
        if (!(file>>entry.job>>entry.site>>entry.in_programmer) || entry.identity.empty() ||
            profiles.contains(entry.identity) || !identities.insert(entry.identity).second)
            throw std::runtime_error("Invalid saved pickup");
    }
    const auto template_state=map_machine->inventory_for_reload();
    MapMachine::InventoryReload state;
    std::size_t fields{};
    if (!(file>>fields) || (fields!=template_state.size() && fields+1!=template_state.size())) throw std::runtime_error("Invalid inventory custody table");
    for (std::size_t index=0; index<fields; ++index) {
        std::string name;
        std::size_t count{};
        if (!(file>>std::quoted(name)>>count) || !template_state.contains(name) || state.contains(name))
            throw std::runtime_error("Invalid inventory custody column");
        const bool item_column=name=="held_by" || name=="installed" || name=="output_released" || name=="tool_wear";
        if (count!=(item_column?total:template_state.at(name).size()))
            throw std::runtime_error("Inventory custody column has a different length");
        auto& values=state[name];
        values.resize(count);
        for (std::size_t item=0; item<count; ++item) {
            auto& value=values[item];
            if (!(file>>value)) throw std::runtime_error("Invalid inventory custody value");
            const bool construction_stock=name=="held_by" && item<authored &&
                                          !inventory_parts[item].construction_material.empty();
            if (value<(construction_stock?-1:0) ||
                ((name=="installed" || name=="slots" || name=="workbench") && std::uint64_t(value)>total))
                throw std::runtime_error("Invalid inventory custody value");
        }
    }
    if (!state.contains("tool_wear")) state["tool_wear"].resize(total);
    if (state.size()!=template_state.size()) throw std::runtime_error("Missing inventory column");
    const auto drive=custody_drive();
    for (const auto& entry:pickups) {
        const auto index=inventory_parts.size();
        InventoryPart part;
        part.identity=entry.identity;
        part.label=entry.label;
        part.fabrication_key=entry.revision;
        part.pose=-1;
        part.output_item=true;
        if (!entry.bin.empty()) part.pickup_bin=profiles.at(entry.bin);
        if (!entry.mesh.empty()) {
            if (entry.mesh_scope!="drive" && entry.mesh_scope!="edition")
                throw std::runtime_error("Invalid saved preview asset scope");
            part.image_mesh=custody_asset(entry.mesh_scope=="drive"?drive:folder,entry.mesh);
        }
        if (entry.kind=="paper") {
            part.paper_document=custody_asset(folder,entry.paper);
            const auto sheet=std::ranges::find(paper_sheets,part.paper_document,&PaperSheet::document);
            const auto prefix=paper_output+"/sheets/";
            std::size_t serial{};
            if (sheet==paper_sheets.end() || !part.identity.starts_with(prefix))
                throw std::runtime_error("Saved paper has no authored schematic");
            const auto finish=part.identity.data()+part.identity.size();
            const auto number=std::from_chars(part.identity.data()+prefix.size(),finish,serial);
            if (!serial || number.ec!=std::errc{} || number.ptr!=finish)
                throw std::runtime_error("Invalid saved paper serial");
            paper_serial=std::max(paper_serial,serial);
            map_machine->register_paper_pickup(index);
        } else if (entry.kind=="chip" || entry.kind=="factory-chip") {
            const bool factory=entry.kind=="factory-chip";
            const auto profile=profiles.at(entry.profile);
            const auto expected=entry.profile+(factory ? "/factory/"+entry.board : "/job/"+std::to_string(entry.job));
            if (part.identity!=expected) throw std::runtime_error("Saved firmware identity does not match its programmer");
            map_machine->register_restored_programmed_card({entry.job,entry.site,profile,entry.label,entry.board,
                custody_asset(factory ? folder : drive,entry.receipt),factory},index,entry.in_programmer);
            if (std::ranges::find(state.at("installed"),static_cast<int64_t>(index+1))!=state.at("installed").end())
                map_machine->restore_saved_card_slot(index);
        } else if (entry.kind=="parcel") {
            part.office_parcel=true;
            map_machine->register_office_parcel(index,part.identity);
        } else if (entry.kind=="print" || entry.kind=="fabricator") {
            if (entry.kind=="print") {
                part.printed_from=profiles.at(entry.profile);
                if (!part.identity.starts_with(entry.profile+"/print/")) throw std::runtime_error("Invalid saved print identity");
            } else if (!part.identity.starts_with("fabricator/output/"))
                throw std::runtime_error("Invalid saved Fabricator identity");
            map_machine->register_restored_workpiece(index,part.fabrication_key);
        } else {
            throw std::runtime_error("Unknown saved pickup kind");
        }
        inventory_parts.push_back(std::move(part));
    }
    map_machine->restore_inventory_for_reload(state);
    return true;
}
} // namespace studio
