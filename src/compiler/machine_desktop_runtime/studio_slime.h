#pragma once

#include "studio_property_scene.h"
#include "studio_slime_particles.h"

#include <numbers>

namespace studio {

struct SlimeCloud {
    struct Point { float x{}, y{}, drop{}; };
    unsigned count{};
    std::array<Point,SLIME_PARTICLE_COUNT> points;
};

struct SlimeGeometry {
    static constexpr std::size_t body_rings = 40, cap_rings = 6, drops = 24;
    static constexpr std::size_t tube_rings = body_rings + 2*cap_rings;
    static constexpr int width = 640, height = 360;
    static constexpr double cap_angle(std::size_t from_pole) {
        return (cap_rings-from_pole)*std::numbers::pi/(2.*cap_rings);
    }
    std::uint64_t revision{};
    std::array<Mat,1+tube_rings+drops> poses{};
    SlimeCloud cloud;
};

} // namespace studio
