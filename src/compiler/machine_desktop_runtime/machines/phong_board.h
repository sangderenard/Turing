#pragma once
// The Phong board: four chips on one table (scene, shade, resolve, panel). It reads only its pins and its own table.
// The resolve chip sends the render job's inputs to the tensor state library as request packets on its work wire,
// ahead of each work order, and learns that an order is drawn from the library's settled pin.
#include "tool_api.h"
#include <array>
#include <cstdint>

namespace studio::machines {
inline constexpr const char* phong_chip_ids[]{"nodus.studio.phong.scene","nodus.studio.phong.raster",
                                              "nodus.studio.phong.exposure","nodus.studio.phong.panel"};

// A frame request: width, height, redraw, exposure, then the request's sequence number.
using PhongRequest = std::array<double,5>;
// A screen frame on a monitor wire (the layout of the shell's VideoFrame).
struct PhongScreen { std::uint64_t sequence{}; std::uint32_t texture{}, width{}, height{}, feed{}; };
// Where the render job's inputs live in the library, and the card's budget.
struct PhongAddresses {
    std::uint64_t card{}, frame{}, image{}, slime{}, view{}, screens{}, budget{};
};
// The graphics worker the render job runs on: device + 1, its program, and the view input's length.
struct PhongDevice { std::uint64_t device{}, program{}, view_values{}; };
// The library's settled record {card, base, work id, status}.
using PhongSettled = std::array<std::uint64_t,4>;

// What the resolve chip reports: the newest request it ordered, the orders it made and saw drawn, the last failure
// the library settled, and the screens it holds.
struct PhongWorkState {
    std::uint64_t issued{}, generation{}, finished{}, failures{}, last_status{};
    std::array<PhongScreen,2> screens{};
    std::uint64_t revision{};
};

enum PhongAction : std::int32_t { phong_coverage, phong_aa, phong_renderer, phong_redraw, phong_ev, phong_softness };
struct PhongControl { std::int32_t action{}, steps{}; };
using PhongProfile = std::array<double,6>;
// The front panel: its switches and dials and the digits it shows.
struct PhongPanelState {
    std::int64_t powered{}, coverage{}, aa{}, renderer{}, redraw{};
    double ev{}, softness{};
    std::array<std::int64_t,30> digits{};
    std::uint64_t revision{};
};
inline constexpr double phong_ev_limit = 6., phong_filter_limit = 3.;

// Chip pins.
//  scene   (0): 0 view in, 1 importance in, 2 context out (to shade), 3 importance out (F64 tensor of group ids).
//  shade   (1): 0 context in, 1 linear out (to resolve).
//  resolve (2): 0 work out (request packets and work orders, to the library), 1/2 image in (local, Ethernet),
//               3 frame request in, 4 slime frame in (a U8 tensor whose first word is its revision; written
//               to the slime input ahead of the slime's own order), 5 linear in, 6/7 projector / lab TV screen in,
//               8 device in, 9 settled in (from the library), 10 work state out.
//  panel   (3): 0 profile in, 1 controls in, 2 panel state out.
ITool* make_phong_chip(int chip, const PhongAddresses& addresses, const std::array<int,10>& glyphs);
} // namespace studio::machines
