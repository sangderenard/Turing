"""The Studio Phong light loop as a tensor law (nodus docs/TENSOR_NAMES.md).

The loop over real emitters of ``spectral-analyzer/csrc/shaders/base_material.frag.glsl``: for every point, the diffuse
and the specular light that reaches it from every lamp.  Same law, same constants.  Two things stay with the caller:
the material's colours, which multiply these sums, and each lamp's visibility (the shadow map lookup), so these are
the sums of unshadowed light.

``points`` (P, 11): position, unit normal, unit direction to the eye, shininess, group.
``lamps``  (13, L): position, linear colour, intensity, spot direction (zero: a point lamp), cos inner, cos outer, group.
Position, normal and directions are all in view space.  A lamp does not light its own group; an unused lamp has
intensity 0.  Returns six (P, 1) columns: diffuse r g b, specular r g b.
"""
POINTS, LAMPS = 256, 128
SHAPES = {"points": (POINTS, 11), "lamps": (13, LAMPS)}
OUTPUTS = ("diffuse_r", "diffuse_g", "diffuse_b", "specular_r", "specular_g", "specular_b")


def light_sum(points, lamps):
    px, py, pz = points[:, 0:1], points[:, 1:2], points[:, 2:3]
    nx, ny, nz = points[:, 3:4], points[:, 4:5], points[:, 5:6]
    vx, vy, vz = points[:, 6:7], points[:, 7:8], points[:, 8:9]
    shininess = points[:, 9:10].clamp_min(1.0)
    dx, dy, dz = lamps[0:1, :] - px, lamps[1:2, :] - py, lamps[2:3, :] - pz
    r2 = (dx * dx + dy * dy + dz * dz).clamp_min(1e-8)
    inverse = 1.0 / r2.sqrt()
    lx, ly, lz = dx * inverse, dy * inverse, dz * inverse
    intensity = lamps[6:7, :].clamp_min(0.0)
    strength = intensity / (r2 + intensity * 0.0795774715).clamp_min(1e-8)
    sx, sy, sz = lamps[7:8, :], lamps[8:9, :], lamps[9:10, :]
    s2 = sx * sx + sy * sy + sz * sz
    spot = (s2 > 0.25) * 1.0
    toward = (lx * sx + ly * sy + lz * sz) * -1.0 / s2.clamp_min(1e-8).sqrt()
    inner, outer = lamps[10:11, :], lamps[11:12, :]
    edge = ((toward - outer) / (inner - outer).clamp_min(1e-8)).clamp_min(0.0).clamp_max(1.0)
    cone = edge * edge * (3.0 - 2.0 * edge)
    group = points[:, 10:11] - lamps[12:13, :]
    lit = strength * (spot * cone + (1.0 - spot)) * ((group * group > 0.25) * 1.0)
    hx, hy, hz = lx + vx, ly + vy, lz + vz
    half = 1.0 / (hx * hx + hy * hy + hz * hz).clamp_min(1e-12).sqrt()
    diffuse = lit * (nx * lx + ny * ly + nz * lz).clamp_min(0.0)
    specular = lit * ((nx * hx + ny * hy + nz * hz) * half).clamp_min(0.0) ** shininess
    red, green, blue = lamps[3:4, :], lamps[4:5, :], lamps[5:6, :]
    return ((diffuse * red).sum(dim=1, keepdim=True), (diffuse * green).sum(dim=1, keepdim=True),
            (diffuse * blue).sum(dim=1, keepdim=True), (specular * red).sum(dim=1, keepdim=True),
            (specular * green).sum(dim=1, keepdim=True), (specular * blue).sum(dim=1, keepdim=True))
