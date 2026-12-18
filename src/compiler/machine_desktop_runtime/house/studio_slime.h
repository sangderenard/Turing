#pragma once

#include "studio_property_scene.h"
#include "../machines/slime_particles.h"
#include "../machines/slime_frame.h"

#include <numbers>

namespace studio {

// The slime's frame travels the DT rack's wires: machines/slime_frame.h.
static_assert(std::is_same_v<Mat,machines::SlimeMat>);
using SlimeCloud = machines::SlimeCloud;
using SlimeGeometry = machines::SlimeGeometry;

} // namespace studio
