#pragma once
// A screen's state: what a screen object in the house shows. A texture is pose data: the screen's machine sends it to
// Walk / Collide on that screen's jack, the way a machine sends a part's pose, and the world keeps it with the screen.
// The world sends it on with the poses, on the poses wire to the draw; the Phong board keeps the newest per screen in
// the library (one entry each, written only when its revision moves) and the draw binds it to the screen's surface.
//
// The signal is a U8 tensor: a ScreenStateHeader, then, for a raster, its pixels (rows top first). On the poses wire
// each record starts with its PartRecord word.
#include <cstddef>
#include <cstdint>

namespace studio::machines {

// The house's screens, each one object.
enum ScreenObject : std::uint32_t {
    screen_projector,        // the ceiling projector's wall image
    screen_lab_tv,           // the Lab TV
    screen_hdr_accumulator,  // the exposure rack's accumulator monitor
    screen_hdr_monitor,      // the exposure rack's HDR monitor
    screen_map_console,      // the Map Console's screen
    screen_blueprint,        // the Blueprint projector's slide
    screen_light_profile,    // the Light board's profile screen
    screen_objects
};

// What a screen shows: nothing, a raster its machine made, or a frame Phong already drew (by feed and sequence, so a
// camera frame is never copied back off the graphics card).
enum ScreenContent : std::uint32_t { screen_blank, screen_rgb8, screen_rgba8, screen_feed };

struct ScreenStateHeader {
    std::uint32_t object{}, content{}, width{}, height{};
    std::uint64_t revision{};          // a new revision is a new picture
    std::uint64_t feed{}, sequence{};  // screen_feed: the drawn frame shown
};

// What a record on the poses wire is.
enum PartRecord : std::uint64_t { part_poses, part_screen };

inline constexpr std::size_t screen_pixel_bytes(std::uint32_t content) {
    return content == screen_rgb8 ? 3 : content == screen_rgba8 ? 4 : 0;
}
// The whole signal's size for a header, or 0 when the header is not a screen's.
inline constexpr std::size_t screen_state_bytes(const ScreenStateHeader& h) {
    if (h.object >= screen_objects || h.content > screen_feed) return 0;
    return sizeof(ScreenStateHeader)+screen_pixel_bytes(h.content)*std::size_t(h.width)*h.height;
}

} // namespace studio::machines
