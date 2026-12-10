"""Independent reference for the protector insert law run as a Nodus CPU law row.

The protector (engine_toy/signal_ports.py ``protector_equations``) is a gain
stage with rails, then a fuse in series with the load. The fuse element is a
lumped thermal mass, C dT/dt = I^2 R - (T - T_ambient) / R_th, that melts at
its melt temperature and stays open; the probe voltage is held over each
sample interval dt.

This script does not use the law or the compiler. It reads the parameter
values from the row manifest ``tools/build_law_nodus_row.py`` wrote, makes a
probe stream, and writes the expected outputs from the physics:

  * closed form (numpy, float64): per interval the ODE with constant current
    is linear, so T(t) = T_inf + (T0 - T_inf) exp(-t / tau); the melt instant
    is tau * ln((T_inf - T0) / (T_inf - T_melt)) when T_inf > T_melt, and the
    element then cools with no current for the rest of the interval;
  * cross-check (scipy solve_ivp, DOP853, terminal melt event), reported only.

Files (float64, little-endian): <out>/<run>.inputs.f64 = [probe][sample],
<out>/<run>.expected.f64 = [output][sample] in the manifest's output order.

    python tools/protector_law_reference.py <manifest> <out dir> <run> <amplitude V> <packets> <steps>
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np


def manifest_values(path: Path) -> tuple[dict[str, float], list[str], list[str]]:
    values, inputs, outputs = {}, [], []
    for line in path.read_text(encoding="utf-8").splitlines()[1:]:
        words = line.split()
        if not words:
            continue
        if words[0] == "value":
            values[words[1]] = float(words[2])
        elif words[0] == "input":
            inputs.append((words[3], words[4]))
        elif words[0] == "output":
            outputs.append(words[3])
    return values, inputs, outputs


def closed_form(probe: np.ndarray, p: dict[str, float]):
    rf, rl, rth, cth = p["fuse_resistance"], p["load_resistance"], p["fuse_thermal_resistance"], p["fuse_heat_capacity"]
    melt, amb, dt = p["fuse_melt_temperature"], p["ambient_temperature"], p["dt"]
    tau = rth * cth
    theta, blown = p["fuse_temperature"], p["fuse_blown"]
    out = np.zeros((4, probe.size))
    for k, v in enumerate(probe):
        amplified = min(max(p["gain"] * v, -p["rail_voltage"]), p["rail_voltage"])
        current = amplified / (rf + rl)
        if blown:
            theta = amb + (theta - amb) * math.exp(-dt / tau)
            current = 0.0
        else:
            target = amb + current * current * rf * rth
            t_melt = tau * math.log((target - theta) / (target - melt)) if target > melt else math.inf
            if t_melt < dt:
                theta = amb + (melt - amb) * math.exp(-(dt - max(t_melt, 0.0)) / tau)
                blown, current = 1.0, 0.0
            else:
                theta = target + (theta - target) * math.exp(-dt / tau)
        out[:, k] = (current, current * rl, theta, blown)
    return out


def ode_check(probe: np.ndarray, p: dict[str, float]) -> float:
    from scipy.integrate import solve_ivp

    rf, rl, rth, cth = p["fuse_resistance"], p["load_resistance"], p["fuse_thermal_resistance"], p["fuse_heat_capacity"]
    melt, amb, dt = p["fuse_melt_temperature"], p["ambient_temperature"], p["dt"]
    theta, blown, temperatures = p["fuse_temperature"], p["fuse_blown"], []
    for v in probe:
        current = 0.0 if blown else min(max(p["gain"] * v, -p["rail_voltage"]), p["rail_voltage"]) / (rf + rl)
        rhs = lambda t, y, i=current: [(i * i * rf - (y[0] - amb) / rth) / cth]
        event = lambda t, y: y[0] - melt
        event.terminal, event.direction = True, 1
        s = solve_ivp(rhs, (0.0, dt), [theta], method="DOP853", rtol=1e-13, atol=1e-12,
                      events=None if blown else event)
        theta = float(s.y[0, -1])
        if not blown and s.t_events[0].size:
            blown = 1.0
            r = solve_ivp(lambda t, y: [-(y[0] - amb) / (rth * cth)], (float(s.t_events[0][0]), dt), [melt],
                          method="DOP853", rtol=1e-13, atol=1e-12)
            theta = float(r.y[0, -1])
        temperatures.append(theta)
    return np.asarray(temperatures)


def main() -> None:
    manifest, out, run = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    amplitude, packets, steps = float(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
    values, inputs, outputs = manifest_values(manifest)
    if [c for c, role in inputs if role == "sample"] != ["probe_voltage"]:
        raise SystemExit("the manifest's sample input is not probe_voltage")
    if outputs != ["load_current", "load_voltage", "fuse_temperature_next", "fuse_blown_next"]:
        raise SystemExit(f"unexpected outputs {outputs}")
    n = packets * steps
    t = np.arange(n) * values["dt"]
    probe = amplitude * np.sin(2 * np.pi * 440.0 * t)
    expected = closed_form(probe, values)
    out.mkdir(parents=True, exist_ok=True)
    probe.astype("<f8").tofile(out / f"{run}.inputs.f64")
    expected.astype("<f8").tofile(out / f"{run}.expected.f64")
    blown_at = int(np.argmax(expected[3] > 0)) if expected[3].any() else -1
    ode = ode_check(probe, values)
    ode_rel = float(np.max(np.abs(ode - expected[2]) / np.abs(expected[2])))
    print(f"{run}: {n} samples ({packets} packets of {steps}); fuse blown at sample "
          f"{blown_at} (packet {blown_at // steps if blown_at >= 0 else -1}); peak temperature "
          f"{expected[2].max():.6f} K; final {expected[2][-1]:.6f} K; peak current {np.abs(expected[0]).max():.6f} A; "
          f"solve_ivp temperature max relative deviation {ode_rel:.3e}")


if __name__ == "__main__":
    main()
