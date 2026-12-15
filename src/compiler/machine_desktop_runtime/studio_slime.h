#pragma once

#include "studio_property_scene.h"

namespace studio {

struct SlimeGeometry {
    static constexpr std::size_t beads = 40, drops = 24;
    static constexpr int width = 640, height = 360;
    std::uint64_t revision{};
    std::array<Mat,1+beads+drops> poses{};
};

} // namespace studio
