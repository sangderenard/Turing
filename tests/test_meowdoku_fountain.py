"""The fountain: a DEM granular law, a compiler-chosen and compiler-generated compute program,
no per-id tables, and deterministic image verification."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "examples"))

from meowdoku import fountain as F  # noqa: E402
from meowdoku import fountain_build as B  # noqa: E402
from meowdoku import toy_design as TD  # noqa: E402
from src.common.tensors import AbstractTensor  # noqa: E402

REST_STEPS = int(14.0 / F.DT)               # sim time by which a 256-id pile is at rest


def test_the_size_ladder_reaches_ten_million_without_padding():
    counts = [count for _tag, (count, _pad) in F.SIZES.items()]
    assert counts == [256, 4096, 16384, 65536, 262144, 1048576, 4194304, 10_000_000]
    assert all(pad == count for count, pad in F.SIZES.values())           # no power-of-two pad: the sort is a merge exchange


def test_every_per_id_constant_is_derived_from_the_id_so_mix_picks_the_species():
    """One eager step: ``rad`` is the species radius derived from the id; mix 0 leaves two
    species, mix 1 all four.  No per-id table is an argument of the law."""
    n = 256
    assert F.ARGUMENTS == F.STATE + ("pid", "ir", "ig", "ib") + F.UNIFORMS
    piece = F.make_piece(n)
    radii = {}
    for mix in (0.0, 1.0):
        out = F.run_frames(piece, F.initial_columns(n, mix=mix), 1)
        radii[mix] = set(np.unique(np.round(out["rad"], 6)))
    assert len(radii[0.0]) == 2 and len(radii[1.0]) == 4
    assert radii[0.0] <= radii[1.0]


@pytest.fixture(scope="module")
def native_piece():
    n = F.N_SMALL
    columns = F.initial_columns(n, mix=0.5)
    piece = F.make_piece(n)
    piece.compile(columns)
    return piece, columns


def test_the_pile_forms_and_settles_by_contact_forces(native_piece):
    piece, columns = native_piece
    final = F.run_frames(piece, columns, REST_STEPS)
    geo = F.basin(F.N_SMALL)
    assert not np.isnan(final["x"]).any()
    assert np.all(np.abs(final["x"]) <= geo["half"] + 1e-3) and float(final["y"].min()) > -1e-3
    assert float(np.hypot(final["vx"], final["vy"]).max()) < 0.2          # at rest
    top = float(np.percentile(final["y"], 99))
    fraction = float((np.pi * final["rad"] ** 2).sum() / (geo["width"] * top))
    assert 0.55 < fraction < 0.95
    x, y, r = final["x"], final["y"], final["rad"]
    gap = np.hypot(x[:, None] - x[None, :], y[:, None] - y[None, :]) - (r[:, None] + r[None, :])
    np.fill_diagonal(gap, 1.0)
    assert float(gap.min()) > -0.6 * float(r.max())


def test_the_replay_is_bit_identical_and_the_settled_pile_shows_the_image(native_piece):
    """End to end, in the native lane: phase 1 settles; the image is sampled at the recorded rest
    positions (the page's rule, ``fit_extent`` + ``sample_raster``); phase 2 replays the identical
    simulation, every id lands where it did, and each id's colour is its image sample."""
    piece, columns = native_piece
    steps = REST_STEPS
    again = F.run_frames(piece, columns, 300)
    assert all(np.array_equal(again[k], F.run_frames(piece, columns, 300)[k]) for k in F.STATE)
    phase1 = F.run_frames(piece, columns, steps)
    u, v = F.fit_extent(phase1["x"], phase1["y"])
    raster = (np.random.default_rng(0).random((72, 96, 3)) * 255).astype(np.uint8)
    samples = F.sample_raster(raster, u, v)
    phase2 = dict(columns)
    phase2.update(F.uniforms(n=256, mode=0, use_image=1.0, mix=0.5))
    phase2["ir"], phase2["ig"], phase2["ib"] = samples[:, 0], samples[:, 1], samples[:, 2]
    final = F.run_frames(piece, phase2, steps)
    assert np.array_equal(final["x"], phase1["x"]) and np.array_equal(final["y"], phase1["y"])
    assert np.array_equal(final["cr"], samples[:, 0]) and np.array_equal(final["cg"], samples[:, 1])
    assert np.array_equal(final["cb"], samples[:, 2])


def test_hue_modes_trig_and_rotation_differ_and_stay_in_range(native_piece):
    piece, columns = native_piece
    a = F.run_frames(piece, columns, 2)
    b = F.run_frames(piece, F.initial_columns(F.N_SMALL, mix=0.5, mode=1), 2)
    assert not np.allclose(a["cr"], b["cr"])
    for out in (a, b):
        assert all(0.0 <= float(out[k].min()) and float(out[k].max()) <= 1.0 for k in ("cr", "cg", "cb"))


def test_the_compiler_chooses_per_size_and_the_program_carries_no_per_id_data():
    # 256 ids sits at the break-even (K_RUN = 16 candidates per row put it just over the model's bar):
    # the verdict is the classifier's, so the test holds only that it is the weakest of the ladder
    small = B.verdict_for("small")
    assert small.speedup < B.verdict_for("4k").speedup / 2
    for tag in ("4k", "64k", "1M", "10M"):
        assert B.verdict_for(tag).pays, tag
    compiled, _program, _outputs, ids = B.passes_for("10M")
    assert compiled.complete, compiled.shortfalls
    pad = F.SIZES["10M"][1]
    # N is baked into the dispatch structure: Knuth's merge-exchange stages + search/contact + the iota
    assert compiled.dispatches == len(F.merge_exchange_stages(F.SIZES["10M"][0])) + 2 + len(F.reduction_shifts(pad))
    assert compiled.groups[1] > 1 and compiled.groups[0] * compiled.groups[1] * 64 >= pad     # a 2D grid
    assert ids["pid"] not in compiled.feed_slots                       # the iota is the invocation index
    assert sorted(compiled.feed_slots) == sorted(ids[n] for n in F.STATE + ("ir", "ig", "ib"))
    assert "lane0[" in compiled.source and "f32(i)" in compiled.source
    # bytes per id (rematerialised sort temporaries hold no slot): the pile state and colours, plus the seven reduced
    # diagnostics, each carried through the reduction's stages in two buffers
    assert compiled.arena_elements * 4 / pad < 170
    # the arena is split across bindings of at most 256 MiB, none of the single-buffer limit's business
    assert compiled.bindings > 1 and compiled.slots_per_binding * pad * 4 <= 256 * 1024 * 1024
    assert compiled.bindings == -(-compiled.slots // compiled.slots_per_binding)


def test_the_wgsl_program_is_generated_from_the_authored_law():
    compiled, _program, _outputs, ids = B.passes_for("small")
    assert compiled.complete, compiled.shortfalls
    assert compiled.dispatches == len(F.merge_exchange_stages(256)) + 2 + len(F.reduction_shifts(256))
    assert "atan2(" in compiled.source and "tanh(" in compiled.source
    assert compiled.source.count("@binding(") == compiled.bindings + 1       # the lane bindings and the uniform head
    assert compiled.backend_identity_decisions[0].identity == "shader_float64_storage_to_float32"
    assert set(compiled.uniform_index) == {ids[n] for n in F.UNIFORMS}


def test_elementwise_lowering_names_what_it_cannot_express():
    from src.common.tensors.accelerator_backends.ssa_backend import SSATensorOperations, SSATensorProgram
    from src.compiler import ssa_webgpu_backend as webgpu
    from src.compiler.work_contract import PRESETS, scoped_work_contract

    with scoped_work_contract(PRESETS["fast"]):
        program = SSATensorProgram("reduces")
        x = SSATensorOperations.input(program, (8,))
        with program.activate():
            total = (x * 2.0).sum()
        artifact = webgpu.emit_tensor_program_module(program.module, "reduces", [total.data.value], count=8)
        passes = webgpu.emit_tensor_program_passes(program.module, "reduces", [total.data.value], count=8)
    for compiled in (artifact, passes):
        assert not compiled.complete
        assert any("sum_double" in item.format() and "not an elementwise" in item.format()
                   for item in compiled.shortfalls)


JS_SAMPLE = """
import fs from 'node:fs';
import {pathToFileURL} from 'node:url';
const [dir] = process.argv.slice(2);
const {sampleRasterAt} = await import(pathToFileURL(`${dir}/compute.js`).href);
const spec = JSON.parse(fs.readFileSync(`${dir}/job.json`, 'utf8'));
const f32 = (name, n) => { const b = fs.readFileSync(`${dir}/${name}.bin`); return new Float32Array(b.buffer, b.byteOffset, n); };
const raster = {w: spec.w, h: spec.h, data: new Uint8ClampedArray(fs.readFileSync(`${dir}/raster.bin`))};
const {bytes, channels} = sampleRasterAt(raster, f32('x', spec.n), f32('y', spec.n), spec.n, ['ir', 'ig', 'ib']);
fs.writeFileSync(`${dir}/out.bin`, Buffer.concat([Buffer.from(bytes), Buffer.from(Float32Array.from(channels.flatMap((c) => Array.from(c))).buffer)]));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="node runs the page's sampling code")
def test_the_pages_image_sampling_equals_pythons_sample_raster(tmp_path):
    """The file and camera controls both end in ``sampleRasterAt``: held against ``fit_extent`` +
    ``sample_raster`` on a random pile and a random raster."""
    rng = np.random.default_rng(3)
    n, w, h = 4000, 96, 72
    x = rng.normal(0, 0.6, n).astype(np.float32)
    y = np.abs(rng.normal(0.4, 0.2, n)).astype(np.float32)
    raster = (rng.random((h, w, 3)) * 255).astype(np.uint8)
    rgba = np.concatenate([raster, np.full((h, w, 1), 255, np.uint8)], axis=2)
    rgba.tofile(tmp_path / "raster.bin"); x.tofile(tmp_path / "x.bin"); y.tofile(tmp_path / "y.bin")
    (tmp_path / "job.json").write_text(json.dumps({"n": n, "w": w, "h": h}))
    shutil.copyfile(ROOT / "examples" / "meowdoku" / "web" / "compute.js", tmp_path / "compute.js")
    shutil.copyfile(ROOT / "examples" / "meowdoku" / "web" / "recording.js", tmp_path / "recording.js")
    shutil.copyfile(ROOT / "examples" / "meowdoku" / "web" / "particle_styles.js", tmp_path / "particle_styles.js")
    shutil.copyfile(ROOT / "examples" / "meowdoku" / "web" / "noise_filter.js", tmp_path / "noise_filter.js")
    shutil.copyfile(ROOT / "examples" / "mobile_reference_app" / "web" / "turing-wasm-shell.js", tmp_path / "turing-wasm-shell.js")
    (tmp_path / "run.mjs").write_text(JS_SAMPLE)
    done = subprocess.run(["node", str(tmp_path / "run.mjs"), str(tmp_path)], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-1500:]
    raw = (tmp_path / "out.bin").read_bytes()
    got_bytes = np.frombuffer(raw[: 3 * n], dtype=np.uint8).reshape(n, 3)
    got = np.frombuffer(raw[3 * n:], dtype="<f4").reshape(3, n).T
    u, v = F.fit_extent(x, y)
    expect = F.sample_raster(raster, u, v)
    assert np.array_equal(got_bytes, np.rint(expect * 255).astype(np.uint8))
    assert np.array_equal(got.astype(np.float64), expect)


@pytest.mark.skipif(shutil.which("node") is None, reason="node is needed to load the wasm product")
def test_wasm_product_agrees_with_the_native_law_over_a_short_horizon(tmp_path, native_piece):
    from meowdoku import fountain_parity as P

    piece, columns = native_piece
    B.build(tmp_path, ("small",))
    ref = F.run_frames(piece, columns, 120)
    got = P.wasm_frames(columns, "small", tmp_path, 120, job="test_small")
    assert max(P.compare(ref, got)["max_abs"].values()) < 1e-6


def test_server_game_declares_a_compute_product_sizes_and_count_only_images():
    import base64

    game = F.FountainGame(size="small")
    before = game.state()["compute"]["epoch"]
    game.do({"type": "fountain_start", "mix": 0.25, "mode": 1})
    state = game.state()
    assert (state["phase"], state["mode"], state["n"]) == ("fill", 1, 256)
    assert state["board"] == "free" and state["entities"] == [] and state["input"] == "compute"
    assert state["compute"]["epoch"] == before + 1 and state["compute"]["uniforms"] == {k: float(v) for k, v in F.uniforms(n=256, mode=1, mix=0.25).items()}
    assert "layout" not in state["compute"]                              # nothing per-id is served
    ids = {item["id"]: item for item in state["controls_ui"]}
    assert [o[0] for o in ids["size"]["options"]] == list(F.SIZES) and ids["replay"]["enabled"] is False
    with pytest.raises(ValueError):
        game.do({"type": "fountain_replay"})
    game.do({"type": "fountain_image", "rgb": base64.b64encode(((np.arange(256 * 3) % 251).astype(np.uint8)).tobytes()).decode()})
    assert {i["id"]: i for i in game.state()["controls_ui"]}["replay"]["enabled"] is True
    game.do({"type": "fountain_replay"})
    assert game.state()["phase"] == "replay" and game.state()["compute"]["uniforms"]["use_image"] == 1.0
    game.do({"type": "fountain_size", "size": "10M"})
    assert game.state()["n"] == 10_000_000 and not game.state()["has_image"]
    game.do({"type": "fountain_image", "count": 10_000_000})              # too many to ship: only the count
    assert game.state()["has_image"]
    with pytest.raises(ValueError):
        game.do({"type": "fountain_image", "count": 5})


def _one_step(columns, n=256):
    piece = F.make_piece(n)
    return F.run_frames(piece, columns, 1)


def test_an_id_emitted_this_step_is_not_a_ghost_in_the_pile():
    """The step an id is emitted its stored state is still the parked zero state, i.e. a body at the
    floor's centre.  It must take part in no contact, or each emission kicks the grains resting there.
    Id 0 (emit time 0) is emitted at age 0; id 1 rests overlapping the origin, already placed."""
    columns = F.initial_columns(256, mix=1.0)
    columns["age"][1] = 1.0
    columns["x"][1], columns["y"][1] = 0.01, 0.0145
    out = _one_step(columns)
    assert abs(out["vy"][1] - (-F.G * F.DT)) < 1e-4 and abs(out["vx"][1]) < 1e-4


def test_slip_friction_stays_finite_for_any_slip_speed_and_coincident_ids_separate():
    """An emitted grain meets the plume at ~1.5 m/s, so slip / VREF reaches ~75 and a tanh built from
    exp(2x) overflows f32 (NaN) past ~44: the argument is clamped.  Two ids at one point are pushed
    apart along an id-fixed direction instead of dividing a zero separation."""
    t = AbstractTensor.get_tensor([0.0, 5.0, -5.0])
    z, one = t * 0.0, t * 0.0 + 1.0
    fx, fy, ft, _roll = F._contact(t + 0.01, one, t + 0.01, z, one, t, t, z, z, one, one, z + 0.3, z + F.ZETA, z, one, one, z, z)
    assert np.isfinite(np.asarray(ft)).all()
    assert abs(float(np.asarray(ft)[1]) + 0.3 * float(np.asarray(fy)[1])) < 1e-6      # saturated: |ft| = mu * fn
    columns = F.initial_columns(256, mix=1.0)
    columns["age"][2:4] = 1.0
    columns["x"][2:4], columns["y"][2:4] = 0.05, 0.5
    out = _one_step(columns)
    assert np.isfinite(out["vx"]).all() and np.isfinite(out["vy"]).all()
    assert out["vx"][2] * out["vx"][3] < 0                                            # equal and opposite, by id


def test_the_merge_exchange_network_sorts_every_length():
    rng = np.random.default_rng(7)
    for n in (2, 3, 5, 17, 100, 1000, 4097):
        cell = rng.integers(0, 40, n).astype(np.float64)
        pid = np.arange(n, dtype=np.float64)
        kc, ki = cell.copy(), pid.copy()
        for (p, d, r) in F.merge_exchange_stages(n):
            bs = np.floor(pid / p) - 2 * np.floor(pid / (2 * p))
            pj = np.clip(pid - d, 0, n - 1)
            bo = np.floor(pj / p) - 2 * np.floor(pj / (2 * p))
            lower = (np.abs(bs - r) < .5) * (pid + d < n)
            upper = (np.abs(bo - r) < .5) * (pid >= d) * (1 - lower)
            partner = (pid + d * (lower - upper)).astype(int)
            oc, oi = kc[partner], ki[partner]
            less = (kc < oc) * 1.0 + (np.abs(kc - oc) < .5) * (ki < oi)
            keep = (1 - lower - upper) + lower * less + upper * (1 - less)
            kc, ki = np.where(keep > .5, kc, oc), np.where(keep > .5, ki, oi)
        assert np.array_equal(ki, np.lexsort((pid, cell))), n


# ------------------------------------------------------------------ emission, conservation, mirror, settle, aspect
def _series(piece, columns, steps, keep=()):
    """Step the compiled law ``steps`` times; returns (final state, per-step diagnostics totals, and the per-step
    columns named in ``keep``)."""
    state = {name: np.array(columns[name], dtype=np.float64) for name in F.STATE}
    diag = {name: [] for name in F.DIAGNOSTICS}
    kept = {name: [] for name in keep}
    for _ in range(steps):
        produced = dict(zip(F.OUTPUTS, piece(*[state[k] if k in state else columns[k] for k in F.ARGUMENTS])))
        for name in F.STATE:
            state[name] = produced[name + "_next"]
        for name in F.DIAGNOSTICS:
            diag[name].append(float(produced[name][0]))
        for name in keep:
            kept[name].append(np.array(produced[name] if name in produced else state[name]))
    return state, {k: np.array(v) for k, v in diag.items()}, kept, {k: produced[k] for k in ("rad",)}


@pytest.fixture(scope="module")
def emission_run(native_piece):
    """The 256-id fountain from round zero through its whole emission, with every step's post-step state kept."""
    piece, columns = native_piece
    steps = int(F.EMIT_SPAN / F.DT) + 120
    state, diag, kept, extra = _series(piece, columns, steps, keep=F.STATE)
    return {"state": state, "diag": diag, "kept": kept, "rad": extra["rad"], "steps": steps, "columns": columns}


def _system_energy(x, y, vx, vy, w, rad, live):
    """Kinetic + rotational + gravitational + the contacts' elastic energy of the live grains (the springs' ``kn delta^2 / 2``)."""
    species = {round(s[1], 6): s for s in F.SPECIES}
    mass = np.array([species[round(float(r), 6)][2] * np.pi * r * r for r in rad])
    idx = np.where(live)[0]
    m, r, px, py = mass[idx], rad[idx], x[idx], y[idx]
    total = float((0.5 * m * (vx[idx] ** 2 + vy[idx] ** 2) + 0.25 * m * r * r * w[idx] ** 2 + m * F.G * py).sum())
    d = np.hypot(px[:, None] - px[None, :], py[:, None] - py[None, :])
    delta = np.clip(r[:, None] + r[None, :] - d, 0.0, None)
    np.fill_diagonal(delta, 0.0)
    meff = m[:, None] * m[None, :] / (m[:, None] + m[None, :])
    total += float(0.25 * (F.OMEGA ** 2 * meff * delta ** 2).sum())                    # each pair once
    for gap in (r - py, r - (px + emission_half), r - (emission_half - px)):
        total += float((0.5 * F.OMEGA ** 2 * m * np.clip(gap, 0.0, None) ** 2).sum())
    return total


emission_half = F.basin(F.N_SMALL)["half"]


def test_an_emitted_grain_never_spawns_inside_another_and_the_system_gains_no_energy(emission_run):
    """Measured on the plume: the step an id is placed at the nozzle it overlaps no live grain, so the contact springs
    inject no energy there; and the system's mechanical energy (kinetic + rotational + gravitational + elastic) never
    exceeds what the emissions have put in (each grain's launch energy): collisions and drag only take energy out.  So
    no height or speed is beyond what the launches allow."""
    run, n = emission_run, F.N_SMALL
    x, y, vx, vy, w = (np.array(run["kept"][k]) for k in ("x", "y", "vx", "vy", "w"))      # (steps, n)
    rad = run["rad"]
    live = ((np.abs(x) + np.abs(y)) >= 1e-30) & (vy > F.ARMED * 0.5)               # launched: not parked, not armed at the slot
    placed_at = np.where(live.any(axis=0), live.argmax(axis=0), -1)
    assert (placed_at >= 0).all()                                                    # every id was emitted
    deepest = 0.0
    for j in range(n):
        k = placed_at[j]
        others = np.where(live[k])[0]
        others = others[others != j]
        gap = np.hypot(x[k, others] - x[k, j], y[k, others] - y[k, j]) - (rad[others] + rad[j])
        deepest = max(deepest, float(-gap.min()) if gap.size else 0.0)
    assert deepest <= 3e-3, deepest                       # placed overlapping nothing (4k, measured: 2 of 4096 spawns by <= 1.8 mm; the baseline: half of them, up to 25 mm)
    species = {round(s[1], 6): s for s in F.SPECIES}
    mass = np.array([species[round(float(r), 6)][2] * np.pi * r * r for r in rad])
    launch = 0.5 * mass * (vx[placed_at, np.arange(n)] ** 2 + vy[placed_at, np.arange(n)] ** 2) \
        + mass * F.G * y[placed_at, np.arange(n)]
    worst = -np.inf
    for k in range(0, run["steps"], 30):
        e_in = float(launch[placed_at <= k].sum())
        worst = max(worst, _system_energy(x[k], y[k], vx[k], vy[k], w[k], rad, live[k]) - e_in)
    assert worst < 0.03 * float(launch.sum()), worst      # semi-implicit Euler's own drift, ~1% (4k, measured)
    ceiling = (y[placed_at, np.arange(n)] + vy[placed_at, np.arange(n)] ** 2 / (2.0 * F.G)).max()
    assert float(np.where(live, y, -np.inf).max()) <= 1.06 * ceiling           # the highest grain is within 6% of the highest launch ceiling (measured: 4% at 256, 2% at 4k; before: 42% over)


def test_an_id_waits_for_a_clear_nozzle_slot_and_goes_the_step_it_clears(native_piece):
    piece, columns = native_piece
    n = F.N_SMALL
    geo = F.basin(n)
    slot = [float(np.asarray(v)[0]) for v in F._nozzle(AbstractTensor.get_tensor(np.zeros(1)), geo["bar_half"], geo["nozzle_y"])]

    def after(state, steps=1):
        out = F.run_frames(piece, {**columns, **state}, steps)
        return {k: np.array(out[k]) for k in F.STATE}

    armed = after({k: np.array(columns[k]) for k in F.STATE})
    assert armed["vy"][0] == F.ARMED and abs(armed["x"][0] - slot[0]) < 1e-6 and abs(armed["y"][0] - slot[1]) < 1e-6   # due: armed AT its slot
    blocked = dict(armed)
    for k in ("age", "x", "y"):
        blocked[k] = armed[k].copy()
    blocked["age"][5] = 1.0                                                          # a live grain beside id 0's slot
    blocked["x"][5], blocked["y"][5] = slot[0] + 0.005, slot[1]
    held = after(blocked)
    assert held["vy"][0] == F.ARMED and abs(held["x"][0] - slot[0]) < 1e-6          # id 0 waits, unmoved
    clear = dict(blocked)
    clear["x"] = blocked["x"].copy()
    clear["y"] = blocked["y"].copy()
    clear["x"][5], clear["y"][5] = slot[0] + 0.3, slot[1] - 0.5
    went = after(clear)
    assert abs(went["x"][0] - slot[0]) < 1e-6 and abs(went["y"][0] - slot[1]) < 1e-6 and went["vy"][0] > 0.5


def test_every_id_is_in_exactly_one_class_every_step_and_nothing_leaves_the_walls(emission_run):
    diag, n = emission_run["diag"], F.N_SMALL
    total = diag["n_nan"] + diag["n_out"] + diag["n_parked"] + diag["n_live"]
    assert np.array_equal(total, np.full(len(total), float(n)))
    assert diag["n_nan"].max() == 0 and diag["n_out"].max() == 0
    assert diag["n_drop"].max() == 0                                                  # the neighbour walk dropped no contact
    assert diag["n_live"][-1] == n and diag["n_parked"][-1] == 0
    assert (np.diff(diag["n_live"]) >= 0).all()                                       # nothing returns to the parked class


def test_the_reduction_is_the_sum_of_the_columns(emission_run):
    """Element 0 of the reduced diagnostics is the sum (the max) of the per-id values, computed here from the state."""
    run = emission_run
    last = run["steps"] - 1
    x, y, vx, vy, w = (run["kept"][k][last] for k in ("x", "y", "vx", "vy", "w"))
    rad = run["rad"]
    species = {round(s[1], 6): s for s in F.SPECIES}
    mass = np.array([species[round(float(r), 6)][2] * np.pi * r * r for r in rad])
    ke = float((0.5 * mass * (vx ** 2 + vy ** 2) + 0.5 * (0.5 * mass * rad ** 2) * w ** 2).sum())
    assert abs(run["diag"]["ke"][last] - ke) < 1e-9 * max(ke, 1.0)
    assert abs(run["diag"]["vmax2"][last] - float((vx ** 2 + vy ** 2).max())) < 1e-12


def test_a_mirrored_post_emission_state_evolves_mirrored(emission_run, native_piece):
    """x -> -x, vx -> -vx, spin -> -spin with the same ids: the evolution is the mirror image within float noise.  A
    neighbour walk that drops contacts on one side (the right-hand cells of a row run) would break it."""
    piece, columns = native_piece
    run = emission_run
    state = {k: np.array(run["kept"][k][-1]) for k in F.STATE}
    mirrored = dict(state)
    mirrored["x"], mirrored["vx"], mirrored["w"] = -state["x"], -state["vx"], -state["w"]
    steps = 80
    a, da, _, _ = _series(piece, {**columns, **state}, steps)
    b, db, _, _ = _series(piece, {**columns, **mirrored}, steps)
    assert da["n_drop"].max() == 0 and db["n_drop"].max() == 0
    assert float(np.abs(a["x"] + b["x"]).max()) < 1e-9 and float(np.abs(a["y"] - b["y"]).max()) < 1e-9
    assert float(np.abs(a["vx"] + b["vx"]).max()) < 1e-8 and float(np.abs(a["w"] + b["w"]).max()) < 1e-8


def test_the_settle_step_comes_from_the_energy_and_differs_with_size_and_mix(native_piece):
    piece, columns = native_piece
    steps = int(24.0 / F.DT)
    found = {}
    for mix in (0.0, 1.0):
        cols = F.initial_columns(F.N_SMALL, mix=mix)
        _s, diag, _k, _e = _series(piece, cols, steps)
        found[mix] = F.settle_step(diag, F.N_SMALL, F.N_SMALL)
        assert found[mix] is not None and found[mix] % F.SETTLE["sample"] == 0
        assert found[mix] * F.DT > F.EMIT_SPAN                                          # never before everything is emitted
    assert found[0.0] != found[1.0]


def test_the_basin_stretches_to_the_screen_at_the_same_pile_area():
    ref = F.basin(4096)
    for aspect in (0.35, 0.46, 1.0, 2.2, 3.0):
        geo = F.basin(4096, aspect)
        view = geo["view"]
        assert abs((view[1] - view[0]) / (view[3] - view[2]) - aspect) < 1e-9
        assert geo["cols"] * F.CELL >= geo["width"] and geo["rows"] * F.CELL >= geo["nozzle_y"] + 0.1
    assert F.basin(4096, 100.0)["view"] == F.basin(4096, F.ASPECT_MAX)["view"]          # clamped
    assert F.basin(4096, None) == ref and F.basin(4096)["width"] == F.WIDTH_BASE
    # a narrow basin is tall and a wide one is flat: the pile (width x height) keeps its area
    tall, flat = F.basin(4096, 0.4), F.basin(4096, 2.5)
    assert tall["width"] < ref["width"] < flat["width"] and tall["nozzle_y"] > ref["nozzle_y"] > flat["nozzle_y"]


def test_the_basin_is_a_runtime_uniform_so_one_program_serves_every_aspect_and_fills_it(native_piece):
    """The same compiled piece, three basins: the pile stays inside each one's walls, nothing is lost and no contact is dropped."""
    piece, _columns = native_piece
    for aspect in (0.4, 1.0, 2.5):
        cols = F.initial_columns(F.N_SMALL, mix=0.5, aspect=aspect)
        geo = F.basin(F.N_SMALL, aspect)
        assert float(cols["half"]) == pytest.approx(geo["half"], rel=1e-6)
        state, diag, _k, _e = _series(piece, cols, 1500)
        live = diag["n_live"][-1]
        assert diag["n_nan"].max() == 0 and diag["n_out"].max() == 0 and live > 0
        placed = (np.abs(state["x"]) + np.abs(state["y"])) > 0
        assert float(np.abs(state["x"][placed]).max()) <= geo["half"] + 1e-3
        assert float(state["y"][placed].min()) > -1e-3


def test_the_server_basin_is_fixed_by_the_run_and_kept_by_its_replay():
    import base64

    game = F.FountainGame(size="small", aspect=2.0)
    first = game.state()["compute"]
    assert first["aspect"] == 2.0 and abs((first["view"][1] - first["view"][0]) / (first["view"][3] - first["view"][2]) - 2.0) < 1e-9
    width, height = F.board_size(first["view"])
    assert abs(width / height - 2.0) < 1e-9 and game.state()["width"] == width
    assert first["uniforms"]["half"] == pytest.approx(F.basin(256, 2.0)["half"], rel=1e-6)
    game.do({"type": "fountain_start", "aspect": 0.5})                                  # a new run takes the screen's aspect
    run = game.state()["compute"]
    assert run["aspect"] == 0.5 and run["uniforms"]["half"] < first["uniforms"]["half"]
    game.do({"type": "fountain_image", "rgb": base64.b64encode(bytes(256 * 3)).decode()})
    game.do({"type": "layout", "aspect": 3.0}) if hasattr(game, "layout") else None     # the screen rotates: nothing changes
    game.do({"type": "fountain_replay"})
    replay = game.state()["compute"]
    assert replay["view"] == run["view"] and replay["aspect"] == 0.5
    assert {k: v for k, v in replay["uniforms"].items() if k not in ("use_image",)} == \
        {k: v for k, v in run["uniforms"].items() if k not in ("use_image",)}


JS_SETTLE = """
import fs from 'node:fs';
import {pathToFileURL} from 'node:url';
const [dir] = process.argv.slice(2);
const {SettleDetector} = await import(pathToFileURL(`${dir}/compute.js`).href);
const spec = JSON.parse(fs.readFileSync(`${dir}/series.json`, 'utf8'));
const detector = new SettleDetector(spec.params, spec.active, spec.pad);
let found = null;
for (let step = spec.params.sample; step <= spec.ke.length && found === null; step += spec.params.sample) {
  found = detector.push(step, {ke: spec.ke[step - 1], vmax2: spec.vmax2[step - 1], n_parked: spec.n_parked[step - 1]});
}
fs.writeFileSync(`${dir}/settle.json`, JSON.stringify({step: found}));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="node runs the page's settle rule")
def test_the_pages_settle_rule_equals_pythons_on_a_native_series(tmp_path, emission_run):
    """The page ends phase 1 with ``SettleDetector`` (compute.js); ``fountain.settle_step`` is the same rule: held on the
    diagnostics of a native run (and on a series that quiets, built from it)."""
    diag = emission_run["diag"]
    quiet = {k: np.concatenate([v, np.full(4000, v[-1] if k != "ke" else 1e-9)]) for k, v in diag.items()}
    quiet["vmax2"][len(diag["ke"]):] = 1e-6
    shutil.copyfile(ROOT / "examples" / "meowdoku" / "web" / "compute.js", tmp_path / "compute.js")
    shutil.copyfile(ROOT / "examples" / "meowdoku" / "web" / "recording.js", tmp_path / "recording.js")
    shutil.copyfile(ROOT / "examples" / "meowdoku" / "web" / "particle_styles.js", tmp_path / "particle_styles.js")
    shutil.copyfile(ROOT / "examples" / "meowdoku" / "web" / "noise_filter.js", tmp_path / "noise_filter.js")
    shutil.copyfile(ROOT / "examples" / "mobile_reference_app" / "web" / "turing-wasm-shell.js", tmp_path / "turing-wasm-shell.js")
    (tmp_path / "run.mjs").write_text(JS_SETTLE)
    for series in (diag, quiet):
        (tmp_path / "series.json").write_text(json.dumps({
            "params": F.SETTLE, "active": F.N_SMALL, "pad": F.N_SMALL,
            "ke": series["ke"].tolist(), "vmax2": series["vmax2"].tolist(), "n_parked": series["n_parked"].tolist()}))
        done = subprocess.run(["node", str(tmp_path / "run.mjs"), str(tmp_path)], capture_output=True, text=True)
        assert done.returncode == 0, done.stderr[-1500:]
        assert json.loads((tmp_path / "settle.json").read_text())["step"] == F.settle_step(series, F.N_SMALL, F.N_SMALL)
    assert F.settle_step(quiet, F.N_SMALL, F.N_SMALL) is not None


# ---------------------------------------------------------- run modes: gravity, recording, playback
#: sha256 of the float64 bytes of STATE + (cr, cg, cb) after 700 steps of the 256-id law at mix 0.5, as the law ran BEFORE gravity
#: became a runtime vector (``G`` baked into ``vy``).  The default inputs must reproduce it bit for bit.
PRE_GRAVITY_DIGEST_700 = "576e50eb1463aa61fa3727fae820dadd018e01f587c0e54a46a70de49692643f"


def _digest(final) -> str:
    import hashlib
    return hashlib.sha256(b"".join(np.ascontiguousarray(final[k], dtype=np.float64).tobytes()
                                   for k in ("x", "y", "vx", "vy", "w", "age") + ("cr", "cg", "cb"))).hexdigest()


def test_gravity_is_a_runtime_input_the_default_is_the_old_law_and_a_tilt_changes_it_without_a_rebuild(native_piece):
    piece, columns = native_piece
    assert {"grav_x", "grav_y", "lid", "rows"} <= set(F.RUNTIME_INPUTS) and set(F.RUNTIME_INPUTS) <= set(F.UNIFORMS)
    assert float(columns["grav_x"]) == 0.0 and float(columns["grav_y"]) == -F.G and float(columns["lid"]) == F.LID_OFF
    default = F.run_frames(piece, columns, 700)
    assert _digest(default) == PRE_GRAVITY_DIGEST_700                     # the default is bit for bit the law before the change
    tilted = dict(columns, grav_x=np.float64(0.5), grav_y=np.float64(-0.8660254))
    other = F.run_frames(piece, tilted, 700)                              # the same compiled piece: only the uniform changed
    assert _digest(other) != _digest(default)
    live = (np.abs(default["x"]) + np.abs(default["y"])) > 0
    assert float(other["x"][live].mean()) > float(default["x"][live].mean()) + 0.05          # the pile slid toward +x
    assert np.isfinite(other["x"]).all() and float(other["n_nan"][0]) == 0 and float(other["n_out"][0]) == 0


def test_colour_rate_is_a_runtime_uniform_that_changes_only_the_colours(native_piece):
    piece, columns = native_piece
    assert "strata" in F.UNIFORMS and F.STRATA in F.STRATA_CHOICES
    strata = dict(columns, mode=np.float64(2.0))
    slow = F.run_frames(piece, dict(strata, strata=np.float64(1.0)), 400)
    fast = F.run_frames(piece, dict(strata, strata=np.float64(4.0)), 400)   # the same compiled piece
    for k in F.STATE:                                                       # the physics is untouched
        assert np.array_equal(slow[k], fast[k]), k
    live = (np.abs(slow["x"]) + np.abs(slow["y"])) > 0
    colour = lambda f: np.stack([f["cr"], f["cg"], f["cb"]], axis=1)[live]
    assert not np.array_equal(colour(slow), colour(fast))                   # the hue turns at the chosen rate
    # slower = fewer colour changes between neighbours in emission order (wider bands in place)
    order = np.argsort(columns["pid"][live]) if columns["pid"].shape == live.shape else None
    jumps = lambda c: float(np.abs(np.diff(c[order], axis=0)).sum())
    assert jumps(colour(slow)) < jumps(colour(fast))


def test_the_lid_keeps_grains_in_the_basin_when_gravity_points_up(native_piece):
    piece, columns = native_piece
    geo = F.basin(F.N_SMALL)
    top = geo["rows"] * F.CELL
    up = dict(columns, grav_x=np.float64(0.0), grav_y=np.float64(F.G))
    free = F.run_frames(piece, dict(up), 700)
    closed = F.run_frames(piece, dict(up, lid=np.float64(top)), 700)
    placed = lambda f: (np.abs(f["x"]) + np.abs(f["y"])) > 0
    assert float(free["y"][placed(free)].max()) > top + 0.5               # open top: the spray leaves
    assert float(closed["y"][placed(closed)].max()) <= top + 1e-3         # closed: nothing passes the lid
    assert float(closed["n_nan"][0]) == 0


def test_the_server_declares_the_run_modes_and_the_tilt_inputs():
    game = F.FountainGame(size="small")
    state = game.state()
    assert state["compute"]["run"] == "continuous"                         # the default run never stops
    ids = {item["id"]: item for item in state["controls_ui"]}
    for name in ("rebirth", "rec_replay", "bounce", "continue"):
        assert ids[name]["kind"] == "button" and ids[name]["local"] == name.replace("rec_", "")
    assert ids["tilt"]["kind"] == "toggle" and ids["tilt"]["local"] == "tilt" and ids["tilt"]["value"] is True
    assert ids["run"]["value"] == "continuous" and [o[0] for o in ids["run"]["options"]] == ["continuous", "settle"]
    assert [o[0] for o in ids["speed"]["options"]] == [1, 2, 4, 0]          # 0: follow the newest frame
    tilt = state["compute"]["tilt"]                                          # what the page writes while the sensor drives gravity
    geo = F.basin(256)
    assert tilt["lid"] > geo["nozzle_y"] + 1.35 and tilt["rows"] * F.CELL >= tilt["lid"]
    before = state["compute"]["epoch"]
    game.do({"type": "fountain_run", "run": "settle"})
    assert game.state()["compute"]["run"] == "settle" and game.state()["compute"]["epoch"] == before + 1
    with pytest.raises(ValueError):
        game.do({"type": "fountain_run", "run": "sideways"})


JS_RECORDING = """
import assert from 'node:assert/strict';
import {pathToFileURL} from 'node:url';
const [dir] = process.argv.slice(2);
const {Recording, Playback} = await import(pathToFileURL(`${dir}/recording.js`).href);

// ---- the window: a memory cap in bytes, oldest frame out first
const rec = new Recording({snapEvery: 6, frameBytes: 100, capBytes: 1000, keyBytes: 1e9, keyEvery: 60});
assert.equal(rec.capFrames, 10);
const evicted = [];
for (let k = 1; k <= 25; k++) evicted.push(...rec.push(k, {k}).frames.map((f) => f.k));
assert.deepEqual([rec.lo, rec.hi, rec.length], [16, 25, 10]);
assert.deepEqual(evicted, Array.from({length: 15}, (_, i) => i + 1));
assert.equal(rec.get(15), null); assert.equal(rec.get(16).k, 16); assert.equal(rec.get(25).k, 25); assert.equal(rec.get(26), null);
assert.throws(() => rec.push(27, {}));                 // frames come in order

// ---- playback: live follows at the pace given and never passes the newest; turbo is the newest
const play = new Playback();
play.set('live', rec); play.jump(16);
assert.equal(play.advance(3.5, rec), 19);
assert.equal(play.advance(100, rec), 25);
assert.equal(play.advance(0, rec, {turbo: true}), 25);
play.jump(16); assert.equal(play.advance(1, rec, {maxLead: 2}), 23);   // too far behind: skips ahead to within maxLead
// replay: the window's first frame to its last, then holds
play.set('replay', rec);
assert.equal(play.advance(0, rec), 16);
assert.equal(play.advance(4, rec), 20);
assert.equal(play.advance(100, rec), 25); assert.equal(play.ended, true); assert.equal(play.advance(5, rec), 25);
// bounce: forward then backward, for ever, inside the window
play.set('bounce', rec);
const seen = [];
for (let i = 0; i < 40; i++) seen.push(play.advance(1, rec));
assert.deepEqual(seen.slice(0, 11), [17, 18, 19, 20, 21, 22, 23, 24, 25, 24, 23]);
assert.ok(seen.every((k) => k >= 16 && k <= 25));
assert.ok(seen.includes(16) && seen.slice(18).includes(25));              // it turns at both ends
assert.equal(play.advance(37.5, rec) >= 16, true);                        // a long step still reflects into the window

// ---- continue is EXACT: a toy law with a runtime input, keyframes, and the input log
const SNAP = 6, KEY = 60;
const law = (s, g) => s * 1.0001 + g;                    // deterministic, input-dependent
const run = new Recording({snapEvery: SNAP, frameBytes: 8, capBytes: 8 * 200, keyBytes: 1e9, keyEvery: KEY});
let s = 1.5, g = -1, step = 0;
run.setInputs(0, {g});
const truth = new Map(), keys = new Map();
const inputAt = (st) => (st === 70 ? 0.3 : st === 133 ? -0.2 : st === 500 ? 0.9 : null);
for (let k = 1; k <= 160; k++) {
  const target = k * SNAP;
  for (; step < target; step++) {
    const change = inputAt(step);
    if (change !== null) { g = change; run.setInputs(step, {g}); }
    s = law(s, g);
  }
  truth.set(k, s);
  run.push(k, s);
  if (target % KEY === 0) { keys.set(target, s); run.addKey(target, s, 8); }
}
assert.equal(run.length, 160);
const replay = (f) => {
  const plan = run.plan(f);
  let state = plan.key ? plan.key.snap : 1.5, gg = plan.initial ? plan.initial.g : -1;
  for (const op of plan.ops) { if (op.set) gg = op.set.g; else for (let i = 0; i < op.steps; i++) state = law(state, gg); }
  return {state, plan};
};
for (const f of [1, 2, 11, 12, 23, 24, 60, 99, 100, 158, 160]) {
  const {state, plan} = replay(f);
  assert.equal(state, truth.get(f), `frame ${f}`);                         // bit for bit
  assert.ok(plan.start <= plan.target);
  if (f >= 10) assert.ok(plan.key !== null && plan.start % KEY === 0);      // from a keyframe, not from the start
}
// branching drops the future (frames, keys, inputs) and leaves the rest replayable
const dropped = run.truncateAfter(100);
assert.equal(run.hi, 100); assert.equal(dropped.frames.length, 60);
assert.ok(run.keys.every((k) => k.step <= 600));
assert.equal(replay(100).state, truth.get(100));

// ---- a long run under the cap: the window slides, keyframes older than the window's start are dropped, replay still exact
const slide = new Recording({snapEvery: SNAP, frameBytes: 8, capBytes: 8 * 30, keyBytes: 1e9, keyEvery: KEY});
let t = 1.5, gg = -1, st = 0; slide.setInputs(0, {g: gg});
const truth2 = new Map();
for (let k = 1; k <= 400; k++) {
  for (; st < k * SNAP; st++) { if (st % 97 === 0) { gg = ((st / 97) % 5) - 2; slide.setInputs(st, {g: gg}); } t = law(t, gg); }
  truth2.set(k, t); slide.push(k, t);
  if ((k * SNAP) % KEY === 0) slide.addKey(k * SNAP, t, 8);
}
assert.deepEqual([slide.lo, slide.hi], [371, 400]);
assert.ok(slide.keys.length <= 5 && slide.keys[0].step <= slide.lo * SNAP);
assert.ok(slide.inputs.length < 400 / 97 * 2);
for (const f of [371, 380, 400]) {
  const plan = slide.plan(f);
  let state = plan.key ? plan.key.snap : 1.5, g2 = plan.initial ? plan.initial.g : -1;
  for (const op of plan.ops) { if (op.set) g2 = op.set.g; else for (let i = 0; i < op.steps; i++) state = law(state, g2); }
  assert.equal(state, truth2.get(f), `slid frame ${f}`);
}
// thinning: keyframes over their byte budget keep the oldest and the newest
const thin = new Recording({snapEvery: SNAP, frameBytes: 8, capBytes: 8 * 1000, keyBytes: 50, keyEvery: KEY});
for (let k = 1; k <= 100; k++) { thin.push(k, k); if ((k * SNAP) % KEY === 0) thin.addKey(k * SNAP, k, 8); }
assert.ok(thin.keyBytesUsed <= 50 + 8 && thin.keys[0].step === 60 && thin.keys.at(-1).step === 600);
console.log('ok');
"""

JS_GRAVITY = """
import assert from 'node:assert/strict';
import {pathToFileURL} from 'node:url';
const [dir] = process.argv.slice(2);
const {gravityInScreen, gravityFromAcceleration, GravitySensor, layoutTransform} = await import(pathToFileURL(`${dir}/gravity.js`).href);
const near = (a, b) => assert.ok(Math.abs(a - b) < 1e-9, `${a} vs ${b}`);
let g = gravityInScreen(90, 0, 0); near(g[0], 0); near(g[1], -1);              // held upright: straight down the screen
g = gravityInScreen(0, 0, 0); near(g[0], 0); near(g[1], 0);                     // lying flat: no pull in the screen's plane
g = gravityInScreen(60, 0, 0); near(g[0], 0); near(g[1], -Math.sin(Math.PI / 3));      // tipped back 30 degrees
g = gravityInScreen(0, 30, 0); near(g[0], 0.5); near(g[1], 0);                  // flat, right edge down
g = gravityInScreen(0, -90, 90); near(g[0], 0); near(g[1], -1);                 // landscape (screen angle 90): still down the screen
g = gravityFromAcceleration(0, 9.81, 0, 0, true); near(g[0], 0); near(g[1], -1);    // Android upright reads +y; gravity is the other way
g = gravityFromAcceleration(0, -9.81, 0, 0, false); near(g[0], 0); near(g[1], -1); // iOS reads the opposite

// the sensor: nothing listens until the first tap on iOS; the tap asks permission; the off switch releases the gravity
const listeners = {}, calls = [];
const win = {DeviceOrientationEvent: {requestPermission: async () => 'granted'}, screen: {orientation: {angle: 0}},
             addEventListener: (type, fn) => { listeners[type] = fn; }};
const states = [];
const sensor = new GravitySensor({win, onGravity: (x, y) => calls.push([x, y]), onState: (s) => states.push(s)});
sensor.start();
assert.deepEqual(Object.keys(listeners), []);                                   // iOS: no events before a gesture
await sensor.grant();
assert.ok(listeners.deviceorientation); assert.equal(sensor.enabled, true);
listeners.deviceorientation({beta: 90, gamma: 0});
assert.equal(calls.length, 1); near(calls[0][1], -1); assert.equal(sensor.state, 'on');
listeners.deviceorientation({beta: null, gamma: null});                          // a desktop's empty event is ignored
assert.equal(calls.length, 1);
sensor.enabled = false;
assert.deepEqual(calls.at(-1), [null, null]); assert.equal(sensor.state, 'off');
const denied = new GravitySensor({win: {...win, DeviceOrientationEvent: {requestPermission: async () => 'denied'}, addEventListener: () => { throw new Error('must not listen'); }}, onGravity: () => {}});
assert.equal(await denied.grant(), 'denied');
// elsewhere (no permission API) it listens at once and is on by default
const plain = {addEventListener: (type, fn) => { listeners['plain' + type] = fn; }, screen: {orientation: {angle: 0}}};
const other = new GravitySensor({win: plain, onGravity: (x, y) => calls.push([x, y])});
assert.equal(other.enabled, true); other.start(); assert.ok(listeners.plaindeviceorientation);
// iOS: BOTH permission requests are made inside the tap.  A request issued after an await has lost the tap's activation
// and throws (it used to fail the whole grant, so the switch had to be cycled before gravity followed the phone).
let active = true;
const strict = (answer) => () => { if (!active) throw new Error('NotAllowedError: no user activation'); queueMicrotask(() => { active = false; }); return Promise.resolve(answer); };
const L2 = {};
const ios = new GravitySensor({win: {DeviceOrientationEvent: {requestPermission: strict('granted')}, DeviceMotionEvent: {requestPermission: strict('granted')},
                                     screen: {orientation: {angle: 0}}, addEventListener: (type, fn) => { L2[type] = fn; }}, onGravity: () => {}});
assert.equal(await ios.grant(), 'waiting'); assert.ok(L2.deviceorientation);
// the layout lock: a turn of the screen is undone, and gravity is read in the locked frame
assert.equal(layoutTransform(0, 0, 390, 844), null);
assert.equal(layoutTransform(0, 90, 390, 844), 'translate(0px, 390px) rotate(-90deg)');
assert.equal(layoutTransform(0, 270, 390, 844), 'translate(844px, 0px) rotate(90deg)');
assert.equal(layoutTransform(90, 0, 844, 390), 'translate(390px, 0px) rotate(90deg)');
const held = []; const L3 = {};
const locked = new GravitySensor({win: {screen: {orientation: {angle: 90}}, addEventListener: (type, fn) => { L3[type] = fn; }}, onGravity: (x, y) => held.push([x, y])});
locked.lockedAngle = 0; locked.start();
L3.deviceorientation({beta: 90, gamma: 0});            // upright in the locked (portrait) frame, whatever the screen says
near(held[0][0], 0); near(held[0][1], -1);
console.log('ok');
"""


JS_WATCH_CASE = """
import assert from 'node:assert/strict';
import {pathToFileURL} from 'node:url';
const [dir] = process.argv.slice(2);
const {gravityAngle, spinGravity} = await import(pathToFileURL(`${dir}/compute.js`).href);
const {caseModel, lawToWorld, rotateDirection, unrotateDirection} = await import(pathToFileURL(`${dir}/gravity.js`).href);
const near = (a, b, tol = 1e-6) => assert.ok(Math.abs(a - b) < tol, `${a} vs ${b}`);
const D = Math.PI / 180;
// theta(t): spin = phase + 2 pi hz t (+ the start offset); rock = (arc/2) sin(phase)
near(gravityAngle(0.5, 0.5, {kind: 'spin'}), Math.PI / 2);
near(gravityAngle(0.5, 0, {kind: 'spin', phase: 90}), Math.PI / 2);
near(gravityAngle(1, 0.25, {kind: 'rock', arc: 60}), 30 * D);                    // a quarter cycle in: the swing's peak
near(gravityAngle(1, 0, {kind: 'rock', arc: 60, phase: 90}), 30 * D);            // started that far into the swing
near(gravityAngle(1, 0.75, {kind: 'rock', arc: 60}), -30 * D);
near(gravityAngle(-0.25, 1, {kind: 'spin'}), -Math.PI / 2);                      // negative = clockwise
// the angle IS the gravity's: spinGravity = (sin theta, -cos theta)
for (const [hz, t, m] of [[0.3, 1.7, {kind: 'spin'}], [2, 0.123, {kind: 'rock', arc: 120, phase: 40}]]) {
  const a = gravityAngle(hz, t, m), g = spinGravity(hz, t, m);
  near(g[0], Math.sin(a)); near(g[1], -Math.cos(a));
}
// gravity in the WORLD frame stays straight down the screen (law y -> -Z, so down = +Z) as the case turns by theta:
// world gravity = (the case's model turn) applied to the case-frame gravity
const cx = 3.0, cz = 4.5;
for (const m of [{kind: 'spin'}, {kind: 'spin', phase: 77}, {kind: 'rock', arc: 90}, {kind: 'rock', arc: 200, phase: 33}]) {
  for (const hz of [0.37, -1.1, 4]) {
    for (let k = 0; k < 40; k++) {
      const t = k * 0.0731, theta = gravityAngle(hz, t, m), model = caseModel(theta, cx, cz);
      const law = lawToWorld(spinGravity(hz, t, m)), w = rotateDirection(model, law);
      near(w[0], 0); near(w[1], 0); near(w[2], 1);                                // straight down the screen, full strength
      const back = unrotateDirection(model, w);
      near(back[0], law[0]); near(back[2], law[2]);                              // the inverse turn undoes it
    }
  }
}
// the model turns about the case centre: the centre is fixed; a point right of it, with the case turned by theta = +90 degrees
// (gravity in the case frame pointing at +x, i.e. the case's right side is down), is carried to the bottom (+Z) of the centre
const apply = (m, [x, y, z]) => [m[0] * x + m[4] * y + m[8] * z + m[12], m[1] * x + m[5] * y + m[9] * z + m[13], m[2] * x + m[6] * y + m[10] * z + m[14]];
const q = apply(caseModel(0.7, cx, cz), [cx, 0.25, cz]); near(q[0], cx); near(q[1], 0.25); near(q[2], cz);
const r = apply(caseModel(Math.PI / 2, cx, cz), [cx + 1, 0, cz]); near(r[0], cx); near(r[2], cz + 1);
const id = caseModel(0, cx, cz); for (let i = 0; i < 16; i++) near(id[i], i % 5 === 0 ? 1 : 0);
console.log('ok');
"""


def _run_node(tmp_path, script: str, *modules: str) -> str:
    for name in modules:
        shutil.copyfile(ROOT / "examples" / "meowdoku" / "web" / name, tmp_path / name)
    (tmp_path / "run.mjs").write_text(script, encoding="utf-8")
    done = subprocess.run(["node", str(tmp_path / "run.mjs"), str(tmp_path)], capture_output=True, text=True)
    assert done.returncode == 0, (done.stdout + done.stderr)[-2500:]
    return done.stdout


@pytest.mark.skipif(shutil.which("node") is None, reason="node runs the page's recording logic")
def test_the_recording_window_playback_and_continue_are_exact(tmp_path):
    """The page's recording (a memory-capped sliding window with keyframes and an input log), its Replay / Bounce /
    live cursor, and the Continue plan: a frame's state rebuilt from a keyframe plus the logged inputs equals the run."""
    assert _run_node(tmp_path, JS_RECORDING, "recording.js").strip() == "ok"


@pytest.mark.skipif(shutil.which("node") is None, reason="node runs the page's gravity code")
def test_the_phone_orientation_gives_the_screen_plane_gravity_and_the_sensor_asks_on_a_tap(tmp_path):
    assert _run_node(tmp_path, JS_GRAVITY, "gravity.js").strip() == "ok"


@pytest.mark.skipif(shutil.which("node") is None, reason="node runs the page's case-angle code")
def test_watch_the_case_move_turns_the_case_by_the_angle_that_keeps_world_gravity_down(tmp_path):
    """The page's "watch the case move" view: the case angle theta(t) is the gravity's own, and the model turn of the case's
    objects (-theta about world Y through the case centre) leaves the gravity straight down the screen in the world frame."""
    web = ROOT / "examples" / "meowdoku" / "web"
    for name in ("recording.js", "particle_styles.js", "noise_filter.js"):        # (compute.js imports them)
        shutil.copyfile(web / name, tmp_path / name)
    shutil.copyfile(ROOT / "examples" / "mobile_reference_app" / "web" / "turing-wasm-shell.js", tmp_path / "turing-wasm-shell.js")
    assert _run_node(tmp_path, JS_WATCH_CASE, "compute.js", "gravity.js").strip() == "ok"


JS_STYLES = """
import assert from 'node:assert/strict';
import {pathToFileURL} from 'node:url';
const [dir] = process.argv.slice(2);
const {STYLES, STYLE_IDS, DEFAULT_STYLE, chooseStyle, styleAvailability} = await import(pathToFileURL(`${dir}/particle_styles.js`).href);
const full = {floatRender: 'float', maxPointSize: 256}, half = {floatRender: 'half', maxPointSize: 256}, none = {floatRender: null, maxPointSize: 256};
assert.equal(DEFAULT_STYLE, 'points'); assert.equal(STYLE_IDS[0], 'points'); assert.equal(new Set(STYLE_IDS).size, STYLE_IDS.length);
// the default and unknown names are always points; an ordinary device runs every style
assert.deepEqual(chooseStyle('points', null), {style: 'points', requested: 'points', reason: ''});
assert.equal(chooseStyle('no-such-style', full).style, 'points');
for (const id of STYLE_IDS) assert.equal(chooseStyle(id, full).style, id);
// no float render targets: the float styles fall back to points and say why; sand loses only its ambient occlusion; stamp and glow need none
for (const id of ['liquid', 'heat']) {
  const c = chooseStyle(id, none);
  assert.equal(c.style, 'points'); assert.equal(c.requested, id); assert.match(c.reason, /float/);
}
for (const id of ['sand', 'glow', 'stamp']) assert.equal(chooseStyle(id, none).style, id);
assert.match(chooseStyle('sand', none).reason, /ambient/);
// half float runs them, with the precision noted
assert.equal(chooseStyle('liquid', half).style, 'liquid'); assert.match(chooseStyle('liquid', half).reason, /half/);
// tiny point sprites (some phones): every sprite style falls back
assert.equal(chooseStyle('glow', {floatRender: 'float', maxPointSize: 1}).style, 'points');
// a style that failed at run time is not retried
assert.equal(chooseStyle('liquid', full, {liquid: 'incomplete target'}).style, 'points');
assert.match(chooseStyle('liquid', full, {liquid: 'incomplete target'}).reason, /incomplete target/);
assert.equal(styleAvailability('liquid', null).ok, false);
console.log(JSON.stringify(STYLES.map((s) => [s.id, s.label])));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="node runs the page's particle style registry")
def test_the_particle_styles_registry_picks_a_style_the_device_can_run_and_matches_the_server(tmp_path):
    """Render-only looks (web/particle_styles.js): the registry, what a device can run, the fallback to points -- and the
    server's `look` control declares exactly the page's styles, in the page's order."""
    import json
    listed = json.loads(_run_node(tmp_path, JS_STYLES, "particle_styles.js").strip().splitlines()[-1])
    ids = {item["id"]: item for item in F.FountainGame(size="small").state()["controls_ui"]}
    look = ids["pstyle"]
    assert look["kind"] == "select" and look["local"] == "particle_style" and look["value"] == "points"
    assert look["options"] == listed


JS_RENDER = """
import assert from 'node:assert/strict';
import {pathToFileURL} from 'node:url';
const [dir] = process.argv.slice(2);
const P = await import(pathToFileURL(`${dir}/particle_styles.js`).href);
const full = {floatRender: 'float', maxPointSize: 256};
// ---- colour source
const albedo = (n) => ({glass: [0.2, 0.4, 0.8]})[n] || null;
assert.equal(P.resolveColorSource({source: 'simulation'}).tint[3], 0);
assert.equal(P.resolveColorSource({source: 'nonsense'}).mode, 'simulation');
const solid = P.resolveColorSource({source: 'solid', solid: '#ff8000'});
assert.deepEqual(solid.tint.map((v) => Math.round(v * 255)), [255, 128, 0, 255]); assert.equal(solid.mode, 'solid');
assert.equal(P.resolveColorSource({source: 'solid', solid: 'zz'}).mode, 'simulation');
assert.match(P.resolveColorSource({source: 'solid', solid: 'zz'}).reason, /not a colour/);
const mat = P.resolveColorSource({source: 'material', material: 'glass'}, albedo);
assert.equal(mat.mode, 'material'); assert.equal(mat.material, 'glass'); assert.equal(mat.tint[3], 1);
assert.ok(mat.tint[2] > mat.tint[0]);
assert.equal(P.resolveColorSource({source: 'material', material: 'nope'}, albedo).mode, 'simulation');
assert.match(P.resolveColorSource({source: 'material', material: ''}, albedo).reason, /no material chosen/);
// size and species, through palettes
const size = P.resolveColorSource({source: 'size', palette: 'sea'});
assert.equal(size.grain.mode, 2); assert.equal(size.tint[3], 0); assert.equal(size.grain.lut.length, 48);
assert.ok(size.grain.lut[2] > size.grain.lut[0]);
const sea = P.paletteLut('sea'); assert.ok(sea[45] > 0.8 && sea[46] > 0.8 && sea[47] > 0.8);
assert.deepEqual(Array.from(P.paletteLut('native')).slice(0, 3), Array.from(P.paletteLut('nonsense')).slice(0, 3));
const species = P.resolveColorSource({source: 'species', palette: 'ember'}, undefined, [['a', 0.009], ['b', 0.0105], ['c', 0.012], ['d', 0.014]]);
assert.equal(species.grain.mode, 3); assert.equal(species.species.length, 4);
assert.equal(P.resolveColorSource({source: 'simulation', palette: 'sea'}).grain.mode, 4);
assert.equal(P.resolveColorSource({source: 'simulation', palette: 'native'}).grain.mode, 0);
// species from the radius: the nearest of the manifest's radii, one function
const table = P.speciesTable([['pearl', 0.014], ['grain', 0.009], ['bead', 0.0105], ['dust', 0.012]]);
assert.deepEqual(table.map((t) => t.name), ['grain', 'bead', 'dust', 'pearl']);
for (const [r, want] of [[0.0085, 0], [0.009, 0], [0.0101, 1], [0.0108, 1], [0.0119, 2], [0.0131, 3], [0.02, 3]]) assert.equal(P.speciesOf(r, table), want, `radius ${r}`);
const bands = P.speciesBands(table); assert.ok(Math.abs(bands[0] - 0.00975) < 1e-6); assert.equal(bands[3], 1e9);
// ---- packing is read in one place
const data = new Float32Array([0.5, 0.25, 0.1, 0, 109,  1, 2, -0.05, 0, 214,  0, 0, 0, 0, 0]);       // [x, y, z, rgba8, meta]: 5 words, 20 bytes
assert.equal(P.pointCount(data), 3);
const p0 = P.readPoint(data, 0); assert.ok(p0.alive && p0.moving && Math.abs(p0.radius - 0.009) < 1e-6);
const p1 = P.readPoint(data, 1); assert.ok(!p1.moving && Math.abs(p1.radius - 0.014) < 1e-6);
assert.ok(!P.readPoint(data, 2).alive); assert.equal(P.PACKING.stride, 20); assert.ok(Math.abs(P.readPoint(data, 0).z - 0.1) < 1e-6 && Math.abs(P.readPoint(data, 1).z + 0.05) < 1e-6);
// ---- LOD and the fallback to sand
const plan = (count, radiusPx) => P.materialPlan({count, radiusPx});
assert.equal(plan(4000, 12).tris, 320); assert.equal(plan(4000, 3).tris, 80); assert.equal(plan(4000, 1).tris, 20);   // detailAtPx [1.5, 4]
assert.equal(plan(60000, 12).tris, 20);
assert.equal(plan(20000, 12).tris, 80); assert.equal(plan(5000, 12).tris, 320);
assert.equal(plan(P.MATERIAL_BUDGET.maxInstances, 4).ok, true); assert.equal(plan(P.MATERIAL_BUDGET.maxInstances + 1, 4).ok, false);
assert.match(plan(1e6, 4).reason, /frame rate/); assert.match(plan(4000, 0.1).reason, /too small/);
assert.equal(P.materialPlan({ready: false}).ok, false);
let c = P.chooseStyle('material', full, {}, {ready: true, count: 4000, radiusPx: 3});
assert.equal(c.style, 'material'); assert.equal(c.lod, 1);
c = P.chooseStyle('material', full, {}, {ready: true, count: 1e6, radiusPx: 5});
assert.equal(c.style, 'sand'); assert.equal(c.requested, 'material'); assert.match(c.reason, /showing sand/);
c = P.chooseStyle('material', full, {}, {ready: false, count: 4000, radiusPx: 5}); assert.equal(c.style, 'sand');
c = P.chooseStyle('stained', full, {}, {ready: true, count: 100000, radiusPx: 5}); assert.equal(c.style, 'sand');
assert.equal(P.chooseStyle('material', full, {}, {ready: true, count: 100000, radiusPx: 5}).style, 'material');
assert.equal(P.chooseStyle('material', full, {material: 'link failed'}).style, 'sand');
assert.equal(P.chooseStyle('material', {floatRender: null, maxPointSize: 1}, {}, {ready: true, count: 10, radiusPx: 5}).style, 'material');
assert.equal(P.chooseStyle('material', null).style, 'points');
// ---- icospheres
for (const [lvl, tris, verts] of [[0, 20, 12], [1, 80, 42], [2, 320, 162]]) {
  const m = P.icosphere(lvl); assert.equal(m.triangles, tris); assert.equal(m.positions.length / 3, verts); assert.equal(m.indices.length, tris * 3);
  for (let i = 0; i < verts; i++) assert.ok(Math.abs(Math.hypot(m.positions[3 * i], m.positions[3 * i + 1], m.positions[3 * i + 2]) - 1) < 1e-5);
  let vol = 0;
  for (let t = 0; t < tris; t++) { const [a, b, d] = [0, 1, 2].map((k) => m.indices[3 * t + k] * 3); const A = m.positions.slice(a, a + 3), B = m.positions.slice(b, b + 3), D = m.positions.slice(d, d + 3);
    vol += (A[0] * (B[1] * D[2] - B[2] * D[1]) - A[1] * (B[0] * D[2] - B[2] * D[0]) + A[2] * (B[0] * D[1] - B[1] * D[0])) / 6; }
  assert.ok(vol > 0);
}
// ---- the scene shader's instancing extension keeps the original code and adds the instance path
const vert = '#version 300 es\\nlayout(location = 0) in vec3 aPos;\\nlayout(location = 1) in vec3 aNorm;\\nuniform mat4 uMVP;\\nuniform mat4 uMV;\\nout vec3 vNormV;\\nout vec3 vPosV;\\nout vec3 vPosObj;\\nvoid main() {\\n  gl_Position = uMVP * vec4(aPos, 1.0);\\n}\\n';
const frag = '#version 300 es\\nvoid main() {\\n    int id = 0;\\n    vec3  albedo   = mat_albedo   (id);\\n    vec3  inner    = ph_inner    (id);\\n    FragColor = vec4(albedo, 1.0);\\n}\\n';
const ext = P.extendForInstancing(vert, frag);
assert.ok(ext.vert.includes('void main_scene() {') && ext.vert.includes('uInstanced') && ext.vert.includes('aInstPos') && ext.vert.includes('grainColor'));
assert.ok(ext.vert.includes('gl_Position = uMVP * vec4(aPos, 1.0);'));
assert.ok(ext.frag.includes('if (vInstUse > 0.5) albedo = vInstColor;') && ext.frag.includes('if (vInstUse > 0.5) inner = vInstColor;'));
assert.ok(ext.frag.indexOf('flat in float vInstUse') < ext.frag.indexOf('void main()'));
assert.throws(() => P.extendForInstancing(vert, frag.replace('mat_albedo', 'other')), /albedo/);
assert.throws(() => P.extendForInstancing(vert.replace('uMV;', 'uMX;'), frag), /uMV/);
// ---- heat tone mapping
const hist = new Float64Array(P.HEAT_HIST_BINS); hist.fill(1);
const t = P.heatTarget(hist); assert.ok(t[0] < t[1]); assert.ok(Math.abs(t[0] - 0.02 * P.HEAT_X_MAX) < 0.05 && Math.abs(t[1] - 0.98 * P.HEAT_X_MAX) < 0.05);
assert.equal(P.heatTarget(new Float64Array(P.HEAT_HIST_BINS)), null);
const flat = new Float64Array(P.HEAT_HIST_BINS); flat[100] = 500; assert.ok(P.heatTarget(flat)[1] - P.heatTarget(flat)[0] >= P.HEAT_MIN_SPAN - 1e-9);
let r = P.adaptRange(null, [1, 3], 0.1); assert.deepEqual(r, [1, 3]);
for (let i = 0; i < 10; i++) r = P.adaptRange(r, [2, 6], 0.1);
assert.ok(Math.abs(r[0] - (1 + (1 - Math.exp(-1)))) < 1e-9);
assert.equal(P.adaptRange([1, 2], null, 1)[0], 1);
assert.equal(P.heatMap(0, [0.5, 3]), 0); assert.equal(P.heatMap(1e6, [0.5, 3]), 1);
const range = [P.quantityToX(0.05), P.quantityToX(2)];
assert.ok(P.heatMap(0.2, range) > 0 && P.heatMap(1.0, range) < 1);
assert.ok(Math.abs(P.xToQuantity(P.quantityToX(1.7)) - 1.7) < 1e-9);
assert.ok(P.heatMap(0.5, range, 2) < P.heatMap(0.5, range, 1));
console.log('ok');
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="node runs the page's render styles")
def test_the_material_style_colour_sources_lod_fallback_and_heat_curve_are_exact(tmp_path):
    """Render-only pure parts (web/particle_styles.js): the colour source (simulation / solid / material / size / species,
    through palettes), the species-from-radius function, the packing reads, the material style's LOD and its fallback to sand
    by count and size, the icospheres, the scene shader's instancing extension, and the heat style's adaptive tone map."""
    assert _run_node(tmp_path, JS_RENDER, "particle_styles.js").strip().splitlines()[-1] == "ok"


JS_NOISE = """
import assert from 'node:assert/strict';
import {pathToFileURL} from 'node:url';
const [dir] = process.argv.slice(2);
const N = await import(pathToFileURL(`${dir}/noise_filter.js`).href);
const near = (a, b, tol = 0.02) => assert.ok(Math.abs(a - b) <= tol, `${a} vs ${b}`);
// variance ladders (fine -> coarse) of known spectra: band energy v_k = s * 2^(k (beta - 2))
const raw = (beta, s = 0.01) => Array.from({length: N.GAPS}, (_, k) => s * 2 ** (k * (beta - 2)));
const ladder = raw;
for (const beta of [0, 0.5, 1, 1.5, 2]) near(N.fitBeta(ladder(beta)), beta);
near(N.fitBeta(ladder(3)), 3); near(N.fitBeta(ladder(4)), 4, 1e-3);                 // an edge reads 3, a ramp 4 (clamped)
assert.equal(N.fitBeta(ladder(5)), 4); assert.equal(N.fitBeta(ladder(-3)), -1);       // clamped both ways
near(N.fitBeta(ladder(1, 1e-3)), 1);                                                     // scale-free in the amplitude
// a lone band: all the variance at the finest scale reads as white or steeper, at the coarsest as steep; neither is NaN
const lone = (k) => [0, 0, 0, 0, 0].map((_, i) => (i === k ? 0.01 : 0));
assert.ok(N.fitBeta(lone(0)) < N.WHITE_PINK); assert.ok(N.fitBeta(lone(4)) > N.PINK_BROWN);
// the noise share: speckle high, coarse structure low
near(N.noiseShare(raw(0)), 0.984, 0.002); near(N.noiseShare(raw(1)), 0.903, 0.002); near(N.noiseShare(raw(2)), 0.6, 0.002);
near(N.noiseShare(raw(3)), 0.226, 0.002); near(N.noiseShare(raw(4)), 0.062, 0.002);
assert.equal(N.noiseShare([0, 0, 0, 0, 0]), 0);
// the classes
const c = (v, lum = 0.2) => N.classify(v, lum).cls;
assert.equal(c(ladder(0)), 'white'); assert.equal(c(ladder(0), 0.95), 'grey');
assert.equal(c(ladder(1)), 'pink'); assert.equal(c(ladder(1), 0.95), 'pink');            // grey is a white-noise subclass
assert.equal(c(ladder(2)), 'brown'); assert.equal(c(ladder(3)), 'brown');
assert.equal(c(ladder(0, 1e-6)), 'solid'); assert.equal(c([0, 0, 0, 0, 0]), 'solid');
// the boundaries sit where the constants say
assert.equal(c(ladder(N.WHITE_PINK - 0.05)), 'white'); assert.equal(c(ladder(N.WHITE_PINK + 0.05)), 'pink');
assert.equal(c(ladder(N.PINK_BROWN - 0.05)), 'pink'); assert.equal(c(ladder(N.PINK_BROWN + 0.05)), 'brown');
// noise vs structure: white speckle is replaced, an edge or a strata ramp is kept, at the default threshold
assert.equal(N.classify(ladder(0), 0.2).noise, true); assert.equal(N.classify(ladder(3), 0.2).noise, false); assert.equal(N.classify(ladder(4), 0.2).noise, false);
assert.ok(N.noiseWeight(0.98, 0.5) > 0.99 && N.noiseWeight(0.23, 0.5) < 0.01);
assert.ok(N.noiseWeight(0.6, 0.3) > N.noiseWeight(0.6, 0.7));                              // a higher threshold keeps more
assert.ok(N.solidWeight(0) === 0 && N.solidWeight(1) === 1);
// the palette: the fixed colour at beta 0 / 1 / 2, mixed between, grey replacing white as the luminance share rises
const eq = (a, b) => a.forEach((x, i) => near(x, b[i], 1e-9));
eq(N.paletteFor(0, 0), N.PALETTE.white); eq(N.paletteFor(0, 1), N.PALETTE.grey); eq(N.paletteFor(1, 0.3), N.PALETTE.pink); eq(N.paletteFor(2, 0.3), N.PALETTE.brown);
eq(N.paletteFor(-1, 0), N.PALETTE.white); eq(N.paletteFor(4, 0), N.PALETTE.brown);
eq(N.paletteFor(1.5, 0), N.PALETTE.pink.map((x, i) => (x + N.PALETTE.brown[i]) / 2));
// replacement: mean mode blends only noise; spectral mode also tints solid regions with the solid colour
const mean = {mode: 'mean', strength: 0.8, threshold: 0.5}, spec = {mode: 'spectral', strength: 0.8, threshold: 0.5};
near(N.replacement(ladder(0), 0.2, mean).alpha, 0.8); assert.equal(N.replacement(ladder(0), 0.2, mean).rgb, null);
near(N.replacement(ladder(3), 0.2, mean).alpha, 0); near(N.replacement(ladder(0, 1e-7), 0.2, mean).alpha, 0);
near(N.replacement(ladder(3), 0.2, spec).alpha, 0);
near(N.replacement(ladder(0, 1e-7), 0.2, spec).alpha, 0.8); eq(N.replacement(ladder(0, 1e-7), 0.2, spec).rgb, N.PALETTE.solid);
N.replacement(ladder(1), 0.2, spec).rgb.forEach((x, i) => near(x, N.PALETTE.pink[i], 0.01));
// availability: off with a reason without float or half-float render targets
const full = {floatRender: 'float', maxPointSize: 256}, half = {floatRender: 'half', maxPointSize: 256}, none = {floatRender: null, maxPointSize: 256};
assert.deepEqual(N.chooseNoise(false, none), {on: false, reason: ''});
assert.equal(N.chooseNoise(true, full).on, true); assert.equal(N.chooseNoise(true, half).on, true); assert.match(N.chooseNoise(true, half).reason, /half/);
assert.equal(N.chooseNoise(true, none).on, false); assert.match(N.chooseNoise(true, none).reason, /float/);
assert.equal(N.chooseNoise(true, null).on, false);
assert.equal(N.chooseNoise(true, full, 'incomplete target').on, false); assert.match(N.chooseNoise(true, full, 'incomplete target').reason, /incomplete target/);
console.log(JSON.stringify(N.NOISE_MODES));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="node runs the page's noise filter logic")
def test_the_noise_filters_slope_fit_and_classes_read_synthetic_variance_ladders_and_match_the_server(tmp_path):
    """Render-only spectral noise filter (web/noise_filter.js): the log-variance slope fit reads white 0 / pink 1 / brown 2
    from band-energy ladders (edge 3, ramp 4), the classes and palette, the speckle-vs-structure weight, the fallback
    without float render targets -- and the server's controls declare the page's local noise controls and modes."""
    import json
    listed = json.loads(_run_node(tmp_path, JS_NOISE, "noise_filter.js", "particle_styles.js").strip().splitlines()[-1])
    ids = {item["id"]: item for item in F.FountainGame(size="small").state()["controls_ui"]}
    assert ids["nf"]["kind"] == "toggle" and ids["nf"]["local"] == "noise_on" and ids["nf"]["value"] is False
    assert ids["nfmode"]["local"] == "noise_mode" and ids["nfmode"]["options"] == listed and ids["nfmode"]["value"] == "mean"
    for key, local in (("nfstrength", "noise_strength"), ("nfthr", "noise_threshold")):
        assert ids[key]["kind"] == "range" and ids[key]["local"] == local and ids[key]["min"] < ids[key]["value"] < ids[key]["max"]


JS_OIT = r"""
import assert from 'node:assert/strict';
import {pathToFileURL} from 'node:url';
const [dir] = process.argv.slice(2);
const P = await import(pathToFileURL(`${dir}/particle_styles.js`).href);
const near = (a, b, e = 1e-9) => assert.ok(Math.abs(a - b) <= e, `${a} vs ${b}`);
// transmittance: the product of (1 - a), independent of order; stacked beads of one coverage
near(P.transmittance([]), 1); near(P.transmittance([0.42]), 0.58);
near(P.transmittance([0.2, 0.5, 0.9]), P.transmittance([0.9, 0.2, 0.5]));
near(P.transmittance(Array(2 * 3).fill(0.42)), Math.pow(0.58, 6));          // three beads, two faces each: the old fixed-opacity look (~4 %)
assert.ok(P.transmittance(Array(2 * 3).fill(0.42)) < 0.05);
near(P.transmittance(Array(2 * 10).fill(0.12)), Math.pow(0.88, 20));        // ten clear beads still pass light
// the composite: the summed optical depth gives exactly the product, in any order
const alphas = [0.3, 0.12, 0.6, 0.12];
const tau = alphas.reduce((s, a) => s + P.oitTau(a), 0);
near(P.oitComposite([0, 0, 0, 1], tau).reveal, P.transmittance(alphas), 1e-12);
near(P.oitComposite([0, 0, 0, 1], tau).alpha, 1 - P.transmittance(alphas), 1e-12);
// the averaged colour is the weighted mean of the fragments' colours
const frags = [[1, 0, 0, 0.5, 4], [0, 0, 1, 0.5, 9]];                     // r, g, b, a, eye distance
let acc = [0, 0, 0, 0];
for (const [r, g, b, a, z] of frags) { const w = P.oitWeight(z); acc = [acc[0] + r * a * w, acc[1] + g * a * w, acc[2] + b * a * w, acc[3] + a * w]; }
const c = P.oitComposite(acc, 0.1); near(c.rgb[0] + c.rgb[2], 1, 1e-9); assert.ok(c.rgb[0] > c.rgb[2]);   // the nearer fragment weighs more
assert.ok(P.oitWeight(4) > P.oitWeight(9)); assert.ok(P.oitWeight(0.01) <= P.OIT_WEIGHT_MAX); assert.ok(P.oitWeight(1e4) >= 1e-2);
near(P.oitTau(0.5), Math.log(2)); assert.ok(Number.isFinite(P.oitTau(1)));
// which compositing: OIT with float or half-float targets; alpha (with the reason) otherwise, and always for the fast style
const full = {floatRender: 'float', maxPointSize: 256}, half = {floatRender: 'half', maxPointSize: 256}, none = {floatRender: null, maxPointSize: 256};
assert.equal(P.glassMode({caps: full}).mode, 'oit'); assert.equal(P.glassMode({caps: half}).mode, 'oit'); assert.match(P.glassMode({caps: half}).reason, /half/);
assert.equal(P.glassMode({caps: none}).mode, 'alpha'); assert.match(P.glassMode({caps: none}).reason, /EXT_color_buffer_float/);
assert.equal(P.glassMode({caps: null}).mode, 'alpha');
assert.equal(P.glassMode({caps: full, broken: 'blit failed'}).mode, 'alpha'); assert.match(P.glassMode({caps: full, broken: 'blit failed'}).reason, /blit failed/);
assert.equal(P.glassMode({fast: true, caps: full}).mode, 'alpha'); assert.match(P.glassMode({fast: true, caps: full}).reason, /fast/);
assert.ok(P.isGlass(0.42) && P.isGlass(0.12) && !P.isGlass(1.0) && !P.isGlass(0.95));
// both styles exist: stained (OIT) and stained_fast (alpha), each with the sand fallback
for (const id of ['stained', 'stained_fast']) { assert.ok(P.STYLE_IDS.includes(id)); assert.equal(P.chooseStyle(id, full, {}, {ready: false, count: 10, radiusPx: 5}).style, 'sand'); }
// the shader extension: a second output and the accumulation write; the original colour write is kept for uOit = false
const frag = 'precision highp float;\nout vec4 FragColor;\nvoid main() {\n    vec3 srgb = vec3(1.0); float alpha = 0.5;\n    FragColor = vec4(srgb, alpha);\n}\n';
const ext = P.extendForOit(frag);
assert.match(ext, /layout\(location = 0\) out vec4 FragColor;/); assert.match(ext, /layout\(location = 1\) out vec4 oitTau;/); assert.match(ext, /uniform bool uOit;/);
assert.match(ext, /else \{\s*FragColor = vec4\(srgb, alpha\);/); assert.match(ext, /-log\(1\.0 - oa\)/);
assert.throws(() => P.extendForOit('void main() {}'), /FragColor/);
assert.throws(() => P.extendForOit('out vec4 FragColor;\nvoid main() {}'), /colour write/);
// FragColor declared in both branches of an #ifdef (the scene shader, PLUCK_SECONDARY_FIELD): the new declarations go after the
// #endif, never into a branch that may be inactive, and the #else declaration gets its location too
const branched = 'precision highp float;\n#ifdef SECOND\nlayout(location = 0) out vec4 FragColor;\nlayout(location = 1) out uvec2 R;\n#else\nout vec4 FragColor;\n#endif\nvoid main() {\n    vec3 srgb = vec3(1.0); float alpha = 0.5;\n    FragColor = vec4(srgb, alpha);\n}\n';
const bext = P.extendForOit(branched);
assert.ok(bext.indexOf('uniform bool uOit;') > bext.indexOf('#endif') && bext.indexOf('out vec4 oitTau;') > bext.indexOf('#endif'));
assert.match(bext, /#else\nlayout\(location = 0\) out vec4 FragColor;\n#endif/);
assert.equal((bext.match(/uniform bool uOit;/g) || []).length, 1);
assert.throws(() => P.extendForOit('#ifdef A\nout vec4 FragColor;\nvoid main() {\n    FragColor = vec4(srgb, alpha);\n}\n#endif\n'), /#if blocks/);
// nested: the last declaration sits two levels deep (#ifdef inside #if); the new declarations go after the OUTER #endif, not the
// inner one, and each appears exactly once
const nested = 'precision highp float;\n#if QUALITY > 1\n#ifdef SECOND\nlayout(location = 0) out vec4 FragColor;\n#else\nout vec4 FragColor;\n#endif\n#define OUTER_ONLY 1\n#else\n#define OUTER_ONLY 0\n#endif\nvoid main() {\n    vec3 srgb = vec3(1.0); float alpha = 0.5;\n    FragColor = vec4(srgb, alpha);\n}\n';
const next = P.extendForOit(nested), outerEnd = next.lastIndexOf('#endif');
assert.equal((next.match(/out vec4 oitTau;/g) || []).length, 1); assert.equal((next.match(/uniform bool uOit;/g) || []).length, 1);
assert.ok(next.indexOf('out vec4 oitTau;') > outerEnd && next.indexOf('uniform bool uOit;') > outerEnd, 'oitTau and uOit after the outer #endif');
assert.match(next, /#define OUTER_ONLY 0\n#endif\nlayout\(location = 1\) out vec4 oitTau;\nuniform bool uOit;/);
// the depth formats a blit may need are all named
for (const f of P.OIT_DEPTH_ORDER) assert.ok(P.OIT_DEPTH_FORMATS[f].internal && P.OIT_DEPTH_FORMATS[f].attach);
console.log('ok');
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="node runs the page's glass compositing maths")
def test_glass_grains_composite_order_independently_and_fall_back_to_alpha_with_a_reason(tmp_path):
    """Render-only (web/particle_styles.js): weighted blended OIT for the glass grains -- the transmittance of a stack is the product of
    (1 - a) in any order, the summed optical depth is the revealage, the nearer fragment weighs more -- the choice between OIT and plain
    alpha (the fast style, a device without float render targets, a failed depth copy) with its reason, and the shader extension."""
    assert _run_node(tmp_path, JS_OIT, "particle_styles.js").strip() == "ok"


# ------------------------------------------------------------- species tunables (runtime uniforms) and orbeez
def test_the_species_table_is_runtime_uniforms_with_wide_clamped_ranges_and_the_default_is_exactly_one():
    u = F.uniforms(n=256)
    assert all(float(u[f"{k}{i}"]) == 1.0 for k in ("rscale", "fscale", "dscale", "zscale") for i in range(4))
    assert float(u["cell_scale"]) == 1.0 and float(u["fl_rho"]) == 0.0 and float(u["fl_mu"]) == 0.0 and all(float(u[f"swell{i}"]) == 0.0 for i in range(4))
    wide = F.uniforms(n=256, params={"r0": 10.0, "mu0": 100.0, "r1": 1.0e-9, "mu1": -3.0, "e2": 5.0, "rho3": 0.0})
    assert float(wide["rscale0"]) == pytest.approx(10.0) and float(wide["rscale1"]) == pytest.approx(0.1)        # radius 0.1x..10x, clamped
    assert float(wide["fscale0"]) == pytest.approx(2.0 / F.SPECIES[0][3]) and float(wide["fscale1"]) == 0.0         # friction 0..2 absolute
    assert F.restitution_of(F.ZETA) == pytest.approx(0.0461, abs=1e-3)
    assert float(wide["zscale2"]) == pytest.approx(F.zeta_of(0.95) / F.ZETA, rel=1e-6)                              # restitution clamped to 0.95
    assert float(wide["dscale3"]) == pytest.approx(F.DENSITY_RANGE[0] / F.SPECIES[3][2], rel=1e-6)
    # the grid cell follows the largest radius a grain can reach (a swelling species grows to swmax x)
    assert float(wide["cell_scale"]) * F.CELL == pytest.approx(2.0 * 10.0 * F.SPECIES[0][1], rel=1e-6)
    swelling = F.uniforms(n=256, params={"swell3": 0.2, "swmax3": 3.0})
    assert float(swelling["cell_scale"]) * F.CELL == pytest.approx(2.0 * 3.0 * F.SPECIES[3][1], rel=1e-6)
    assert "cell_scale" in F.UNIFORMS and "rs" in F.STATE and "rs_next" in F.OUTPUTS
    assert {"fl_rho", "fl_mu", "fscale0", "swell0", "swmax3"} <= set(F.RUNTIME_INPUTS) and "solvent" not in F.UNIFORMS and "rscale0" not in F.RUNTIME_INPUTS


def _orbeez_scene(piece, fluid="water", rate=0.3, steps=360):
    """Species-0 grains: A free, B3 touching three inert species-1 grains, B6 touching six; all others parked.  Gravity off."""
    n = F.N_SMALL
    probe = F.run_frames(piece, dict(F.initial_columns(n, mix=0.0), age=np.full(n, 1.0e3)), 1)["rad"]
    s0 = [int(i) for i in np.where(np.abs(probe - F.SPECIES[0][1]) < 1e-9)[0]]
    s1 = [int(i) for i in np.where(np.abs(probe - F.SPECIES[1][1]) < 1e-9)[0]]
    cols = F.initial_columns(n, mix=0.0, params={"swell0": rate, "swmax0": 3.0, "fl_rho": F.FLUIDS[fluid][0], "fl_mu": F.FLUIDS[fluid][1]})
    cols.update(grav_x=np.float64(0.0), grav_y=np.float64(0.0), age=np.full(n, -1.0e9))
    a, b3, b6 = s0[0], s0[1], s0[2]
    ring3, ring6 = s1[:3], s1[3:9]
    gap = F.SPECIES[0][1] + F.SPECIES[1][1] - 0.0004
    place = {a: (-0.15, 0.4), b3: (0.0, 0.4), b6: (0.12, 0.4)}
    for ids, centre in ((ring3, place[b3]), (ring6, place[b6])):
        for k, i in enumerate(ids):
            ang = 2.0 * np.pi * k / len(ids)
            place[i] = (centre[0] + gap * np.cos(ang), centre[1] + gap * np.sin(ang))
    for i, (px, py) in place.items():
        cols["x"][i], cols["y"][i], cols["age"][i], cols["rs"][i] = px, py, 1.0e3, probe[i]      # placed grains, at their species radius
    out = F.run_frames(piece, cols, steps)
    return out, a, b3, b6


def test_orbeez_swell_with_open_surface_in_a_solvent_only(native_piece):
    """Growth is proportional to the exposed surface: in ONE step in water a free grain grows at the full rate, one touching
    three of its six possible neighbours at half of it, one closed in by six not at all.  Over a second a free grain grows
    ~ rate x r0 x t.  In air nothing grows.  Counters stay exact."""
    piece, _columns = native_piece
    r0, rate = F.SPECIES[0][1], 0.3
    first, a, b3, b6 = _orbeez_scene(piece, "water", steps=1)
    share = lambda i: (float(first["rs"][i]) - r0) / (rate * r0 * F.DT)
    assert share(a) == pytest.approx(1.0, abs=1e-3) and share(b3) == pytest.approx(0.5, abs=1e-3) and abs(share(b6)) < 1e-3
    wet, a, b3, b6 = _orbeez_scene(piece, "water")
    assert float(wet["rs"][a]) / r0 == pytest.approx(1.0 + rate * 1.0, abs=0.01)        # t = 360 steps = 1 s, fully exposed throughout
    dry, a, b3, b6 = _orbeez_scene(piece, "air")
    assert all(float(dry["rs"][i]) == r0 for i in (a, b3, b6))             # air: nothing swells
    for out in (first, wet, dry):
        assert float(out["n_nan"][0]) == 0 and float(out["n_out"][0]) == 0
        assert float(out["n_live"][0] + out["n_parked"][0] + out["n_out"][0] + out["n_nan"][0]) == F.N_SMALL
    assert float(wet["rad"][a]) == pytest.approx(float(wet["rs"][a]), abs=1.0e-5)      # the drawn radius is the step's own (the state is one step of growth ahead)


# ------------------------------------------------------------- the turning case (fictitious forces in the case frame)
def _turning_case(piece, omega, steps, domega=0.0, v0=(0.0, 0.0), at=(0.08, 0.3)):
    """One pearl (the species with the least drag) at rest in the case frame, gravity off, the case turning about (0, 0.3)."""
    n = F.N_SMALL
    probe = F.run_frames(piece, dict(F.initial_columns(n, mix=1.0), age=np.full(n, 1.0e3)), 1)["rad"]
    i = int(np.where(np.abs(probe - F.SPECIES[3][1]) < 1e-9)[0][0])
    cols = F.initial_columns(n, mix=1.0)
    cols.update(grav_x=np.float64(0.0), grav_y=np.float64(0.0), case_omega=np.float64(omega), case_domega=np.float64(domega),
                pivot_x=np.float64(0.0), pivot_y=np.float64(0.3), age=np.full(n, -1.0e9))
    cols["age"][i] = 1.0e3
    cols["x"][i], cols["y"][i], cols["rs"][i], cols["vx"][i], cols["vy"][i] = at[0], at[1], probe[i], v0[0], v0[1]
    return F.run_frames(piece, cols, steps), i


def _rotating_frame_reference(r0, v0, omega, domega, drag, steps):
    """RK4 of the case-frame equation of motion  v' = -drag v - 2 w x v + w^2 r - dw x r  (r from the pivot), small substeps."""
    r, v = np.array(r0, float), np.array(v0, float)

    def acc(r, v):
        w = omega
        return np.array([-drag * v[0] + 2 * w * v[1] + w * w * r[0] + domega * r[1],
                         -drag * v[1] - 2 * w * v[0] + w * w * r[1] - domega * r[0]])
    h, sub = F.DT / 20.0, steps * 20
    for _ in range(sub):
        k1r, k1v = v, acc(r, v)
        k2r, k2v = v + 0.5 * h * k1v, acc(r + 0.5 * h * k1r, v + 0.5 * h * k1v)
        k3r, k3v = v + 0.5 * h * k2v, acc(r + 0.5 * h * k2r, v + 0.5 * h * k2v)
        k4r, k4v = v + h * k3v, acc(r + h * k3r, v + h * k3v)
        r, v = r + h / 6 * (k1r + 2 * k2r + 2 * k3r + k4r), v + h / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
    return r, v


def test_a_turning_case_drags_its_contents_with_gravity_off(native_piece):
    """At gravity 0 a turning case throws a resting grain outward (centrifugal) and bends its path sideways (Coriolis); one grain
    follows the rotating-frame equation of motion; at omega = 0 nothing moves; the angular acceleration (Euler) is a force too."""
    piece, _columns = native_piece
    drag = F.SPECIES[3][4]
    assert {"case_omega", "case_domega"} <= set(F.RUNTIME_INPUTS) and {"pivot_x", "pivot_y"} <= set(F.UNIFORMS)
    still, i = _turning_case(piece, 0.0, 150)
    assert float(still["x"][i]) == 0.08 and float(still["y"][i]) == 0.3 and float(still["vx"][i]) == 0.0      # defaults: nothing
    steps, omega = 150, 3.0
    turned, i = _turning_case(piece, omega, steps)
    rel = np.array([float(turned["x"][i]) - 0.0, float(turned["y"][i]) - 0.3])
    assert rel[0] > 0.08 + 0.02                                              # outward
    assert rel[1] < -1e-3                                                    # outward motion bends to -y for a case turning counterclockwise
    ref, ref_v = _rotating_frame_reference((0.08, 0.0), (0.0, 0.0), omega, 0.0, drag, steps)
    assert np.hypot(*(rel - ref)) < 0.03 * np.hypot(*(ref - np.array([0.08, 0.0]))) + 1e-4, (rel, ref)
    spun, i = _turning_case(piece, -omega, steps)                            # the other way: the sideways drift flips, the outward does not
    assert float(spun["y"][i]) - 0.3 > 1e-3 and float(spun["x"][i]) > 0.08 + 0.02
    # Euler: a case speeding up (domega) pushes a grain off-radius sideways even at omega = 0
    eul, i = _turning_case(piece, 0.0, steps, domega=4.0)
    ref_e, _ = _rotating_frame_reference((0.08, 0.0), (0.0, 0.0), 0.0, 4.0, drag, steps)
    assert float(eul["y"][i]) - 0.3 < -1e-3
    assert np.hypot(float(eul["x"][i]) - ref_e[0], float(eul["y"][i]) - 0.3 - ref_e[1]) < 0.03 * np.hypot(*(ref_e - np.array([0.08, 0.0]))) + 1e-4
    for out in (turned, spun, eul):
        assert float(out["n_nan"][0]) == 0 and float(out["n_out"][0]) == 0


# ------------------------------------------------------------- polygon chambers (the shapes of the 3-D fountain, in 2D)
def test_the_2d_shapes_are_closed_polygons_inscribed_in_the_window_and_the_box_adds_nothing():
    for n in (256, 4096):
        geo = F.basin(n)
        x0, x1, y0, y1 = geo["view"]
        zero = F.uniforms(n=n)
        assert all(float(zero[f"{c}{k}"]) == 0.0 for c in ("px", "py") for k in range(F.NV))         # the box: zero-length segments, exact zeros
        for shape in ("funnel", "hexagon", "ramp"):
            verts = F.shape_vertices(shape, geo)
            xs, ys = [v[0] for v in verts], [v[1] for v in verts]
            assert min(xs) >= x0 + 2.0 * geo["cell"] and max(xs) <= x1 - 2.0 * geo["cell"] and min(ys) >= 0.0 and max(ys) <= y1 - 2.0 * geo["cell"], shape
            assert verts[0] == verts[-1] and len(verts) <= F.NV and max(xs) == pytest.approx(-min(xs))
            u = F.uniforms(n=n, shape=shape)
            xl, xr = F.chord(verts, float(u["nozzle_y"]))
            assert xl < -float(u["bar_half"]) and float(u["bar_half"]) < xr                           # the inlet bar is inside the chord
    game = F.FountainGame(size="small")
    before = game.state()["compute"]["epoch"]
    game.do({"type": "fountain_choice", "name": "shape", "value": "hexagon"})
    state = game.state()["compute"]
    assert state["epoch"] == before + 1 and state["uniforms"]["py3"] > 0.0
    ids = {c["id"]: c for c in game.state()["controls_ui"]}
    assert ids["shape"]["kind"] == "select" and [o[0] for o in ids["shape"]["options"]] == [k for k, _ in F.CHAMBER_CHOICES]


def test_a_violent_grain_stays_inside_every_polygon_chamber(native_piece):
    """Grains thrown at the walls and corners at 6-12 m/s end inside the chamber (the walls are thick, sided half-spaces through
    the same contact law; a grain on the wrong side is pushed back, never out)."""
    piece, _columns = native_piece
    n = F.N_SMALL
    throws = {"funnel": [((-0.10, 0.12), (-3.0, -8.0)), ((0.12, 0.30), (6.0, -6.0))], "hexagon": [((-0.12, 0.10), (-6.0, -6.0)), ((0.1, 0.05), (5.0, -9.0))],
              "ramp": [((0.12, 0.05), (9.0, -4.0)), ((-0.12, 0.2), (-9.0, 0.0))]}
    for shape, grains in throws.items():
        cols = F.initial_columns(n, mix=0.0, shape=shape)
        cols.update(age=np.full(n, -1.0e9))
        for i, ((px, py), (vx, vy)) in enumerate(grains):
            cols["age"][i], cols["x"][i], cols["y"][i], cols["vx"][i], cols["vy"][i] = 1.0e3, px, py, vx, vy
        out = F.run_frames(piece, cols, 400)
        verts = F.shape_vertices(shape, F.basin(n))
        for i in range(len(grains)):
            xl, xr = F.chord(verts, float(out["y"][i]))
            assert xl - 0.01 <= float(out["x"][i]) <= xr + 0.01 and 0.0 <= float(out["y"][i]) <= max(v[1] for v in verts) + 0.01, (shape, i)
        assert float(out["n_nan"][0]) == 0 and float(out["n_out"][0]) == 0, shape


# ------------------------------------------------------------- SDF chambers and the regular n-gon presets
def test_the_regular_ngons_are_equilateral_closed_and_inscribed_and_the_sdf_presets_hold_the_inlet_inside():
    for n in (256, 4096):
        geo = F.basin(n)
        x0, x1, y_bottom, y1 = geo["view"]
        for shape, count in F.NGON_SHAPES.items():
            verts = F.shape_vertices(shape, geo)
            assert verts[0] == verts[-1] and len(verts) == count + 1 <= F.NV
            edges = [np.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(verts[:-1], verts[1:])]
            assert max(edges) == pytest.approx(min(edges))                              # equilateral
            xs, ys = [v[0] for v in verts], [v[1] for v in verts]
            assert min(xs) >= x0 + 2.0 * geo["cell"] and max(xs) <= x1 - 2.0 * geo["cell"] and min(ys) >= -1e-9 and max(ys) <= y1 - 2.0 * geo["cell"]
            u = F.uniforms(n=n, shape=shape)
            xl, xr = F.chord(verts, float(u["nozzle_y"]))
            assert xl < -float(u["bar_half"]) and float(u["bar_half"]) < xr
        for shape in F.SDF_SHAPES:
            u = F.uniforms(n=n, shape=shape)
            assert float(u["sdf_on"]) == 1.0 and all(float(u[f"{c}{k}"]) == 0.0 for c in ("px", "py") for k in range(F.NV))
            d = F.chamber_distance(u, np.array([0.0]), np.array([float(u["nozzle_y"])]))[0][0]
            if not (shape == "sdf_annulus" and n == 256):                                # (a ring in the tiny window is too narrow for a bar)
                assert d > geo["cell"], (shape, n)
            cx0, cx1, cy0, cy1 = F.chamber_basin(shape, n)["view"]                       # the view follows the designed chamber
            for line in F.chamber_outline(shape, n):                                     # the outline lies inside it
                a = np.asarray(line)
                assert a[:, 0].min() >= cx0 and a[:, 0].max() <= cx1 and a[:, 1].min() >= cy0 and a[:, 1].max() <= cy1
    assert float(F.uniforms(n=256)["sdf_on"]) == 0.0 and F.chamber_outline("box", 256) == []


def test_the_sdf_normal_is_the_analytic_gradient_and_walls_face_into_the_fluid():
    u = F.uniforms(n=4096, shape="sdf_toy")
    rng = np.random.default_rng(5)
    xs, ys = rng.uniform(-0.9, 0.9, 400), rng.uniform(0.05, 2.5, 400)
    d, nx, ny = F.chamber_distance(u, xs, ys)
    e = 2.0e-3                                                                         # (the NumPy backend is float32: a smaller step is noise)
    gx = (F.chamber_distance(u, xs + e, ys)[0] - F.chamber_distance(u, xs - e, ys)[0]) / (2 * e)
    gy = (F.chamber_distance(u, xs, ys + e)[0] - F.chamber_distance(u, xs, ys - e)[0]) / (2 * e)
    smooth = (np.abs(d) < 0.3) & (np.abs(d) > 0.01) & (np.abs(np.hypot(gx, gy) - 1.0) < 0.05)
    assert smooth.sum() > 20
    err = np.maximum(np.abs(nx - gx), np.abs(ny - gy))[smooth]
    assert np.quantile(err, 0.99) < 3e-2 and err.max() < 0.25          # (a sample straddling a switch of the nearest feature differs by a few percent)
    assert np.allclose(np.hypot(nx, ny), 1.0, atol=1e-3)


def test_an_sdf_grain_thrown_at_the_wall_stays_inside():
    n, active = 4, 4096
    cols = F.initial_columns(n, mix=0.0, shape="sdf_circle", active=active)
    u = {k: float(cols[k]) for k in F.UNIFORMS}
    law = F.make_law(n, active)
    cols["age"][:] = 1.0e3
    cols["x"][:], cols["y"][:] = [0.7, -0.7, 0.0, 0.3], [0.95, 0.97, 0.5, 1.7]        # (the circle sits on the floor now: centre (0, R))
    cols["vx"][:], cols["vy"][:] = [12.0, -9.0, 0.0, 6.0], [0.0, 3.0, -12.0, 8.0]
    state = {k: np.array(cols[k], dtype=np.float64) for k in F.STATE}
    worst = 0.0
    for _ in range(40):
        ts = [AbstractTensor.get_tensor(np.asarray(state[k] if k in state else cols[k], dtype=np.float64)) for k in F.ARGUMENTS]
        out = dict(zip(F.OUTPUTS, (np.broadcast_to(np.asarray(v.numpy()), (n,)).copy() for v in law(*ts))))
        state = {k: out[k + "_next"] for k in F.STATE}
        worst = min(worst, float(F.chamber_distance(u, state["x"], state["y"])[0].min()))
    assert float(out["n_out"][0]) == 0 and float(out["n_nan"][0]) == 0 and worst > -0.05
    assert float(out["n_out_x"][0]) == 0 and float(out["n_out_y"][0]) == 0 and float(out["n_sdf_gone"][0]) == 0


def test_the_out_reasons_cover_n_out():
    """Case a0e9535f: ``n_out_x`` / ``n_out_y`` / ``n_sdf_gone`` say why ids are ``n_out``.  Each reason counts only
    outside ids, and every outside id has at least one reason (an id may have two)."""
    n, active = 4, 4096
    cols = F.initial_columns(n, mix=0.0, shape="sdf_circle", active=active)
    law = F.make_law(n, active)
    cols["age"][:] = 1.0e3
    cols["x"][:], cols["y"][:] = [5.0, 0.0, -5.0, 0.0], [0.5, -3.0, -3.0, 0.5]        # past a side wall, under the floor, both, inside
    cols["vx"][:], cols["vy"][:] = 0.0, 0.0
    ts = [AbstractTensor.get_tensor(np.asarray(cols[k], dtype=np.float64)) for k in F.ARGUMENTS]
    out = dict(zip(F.OUTPUTS, (np.broadcast_to(np.asarray(v.numpy()), (n,)).copy() for v in law(*ts))))
    n_out, ox, oy, og = (float(out[k][0]) for k in ("n_out", "n_out_x", "n_out_y", "n_sdf_gone"))
    assert n_out > 0
    assert ox <= n_out and oy <= n_out and og <= n_out
    assert ox + oy + og >= n_out


# ------------------------------------------------- the 3-D law's tunables in the 2-D law (eager lane: no compile needed)
class _Eager:
    """The law as plain AbstractTensor ops (the eager lane), called like a piece: columns in, outputs out.  ``mod`` is the law's module."""

    def __init__(self, n, active=None, mod=F):
        self.law, self.batch = mod.make_law(n, active), n

    def __call__(self, *columns):
        tensors = [AbstractTensor.get_tensor(np.asarray(c, dtype=np.float64)) for c in columns]
        return tuple(np.broadcast_to(np.asarray(v.numpy(), dtype=np.float64), (self.batch,)).copy() for v in self.law(*tensors))


def _eager_run(piece, columns, steps, mod=F):
    """``steps`` steps from ``columns``; returns the final state, the last step's colours and radii, and each diagnostic per step."""
    state = {k: np.array(columns[k], dtype=np.float64) for k in mod.STATE}
    series = {k: [] for k in mod.DIAGNOSTICS}
    out = {}
    for _ in range(steps):
        out = dict(zip(mod.OUTPUTS, piece(*[state[k] if k in state else columns[k] for k in mod.ARGUMENTS])))
        state = {k: out[k + "_next"] for k in mod.STATE}
        for k in mod.DIAGNOSTICS:
            series[k].append(float(out[k][0]))
    return {**state, **{k: out[k] for k in ("rad", "cr", "cg", "cb")}, **{k: np.array(v) for k, v in series.items()}}


def _placed(piece, columns, ids_xy, mod=F):
    """``columns`` with every id parked except ``ids_xy`` = {id: (x, y)}, which are placed at rest at their species radius (read from the law);
    also returns that radius of every id."""
    n = len(columns["pid"])
    probe = _eager_run(piece, dict(columns, age=np.full(n, 1.0e3)), 1, mod)["rad"]
    out = dict(columns, age=np.full(n, -1.0e9))
    for k in ("x", "y", "vx", "vy", "w", "rs"):
        out[k] = np.array(columns[k], dtype=np.float64)
    for i, (x, y) in ids_xy.items():
        out["age"][i], out["x"][i], out["y"][i], out["rs"][i] = 1.0e3, x, y, probe[i]
    return out, probe


def _contact_rich_digest(mod, piece, shape) -> str:
    """sha256 of the state after 30 steps of a crowded, overlapping, spinning block of 200 grains (mix 1: all four species) in chamber ``shape``."""
    import hashlib
    n, m = 256, 200
    columns = mod.initial_columns(n, mix=1.0, shape=shape)
    rng = np.random.default_rng(5)
    placed, _probe = _placed(piece, columns, {i: (0.0, 0.0) for i in range(m)}, mod)
    half = float(columns["half"])
    placed["x"][:m], placed["y"][:m] = rng.uniform(-0.6, 0.6, m) * half, rng.uniform(0.05, 0.6, m)
    placed["vx"][:m], placed["vy"][:m], placed["w"][:m] = rng.normal(0, 1.0, m), rng.normal(0, 1.0, m), rng.normal(0, 3.0, m)
    final = _eager_run(piece, placed, 30, mod)
    return hashlib.sha256(b"".join(np.ascontiguousarray(final[k], dtype=np.float64).tobytes() for k in mod.STATE + ("rad",))).hexdigest()


#: sha256 of that block after 30 steps, as the 2-D law ran BEFORE the 3-D law's tunables were ported to it (the previous commit's
#: ``fountain.py``, run in this same eager lane).  The neutral defaults must reproduce them bit for bit.
PRE_TUNABLES_DIGESTS = {
    "box": "aaaf79a4f6f13b4b66555b012fc8af23d084d6465cc175b8c1e384d85e8dee61",
    "funnel": "d5aa47283e4ea2fb2b4f6e08e68b15c887c82cfabfbcb4e94c0ebbaf918b4972",
    "sdf_toy": "375b6b4e828ed9c0c3d8047011568071185aef23404353abfc8bd99497ffc2e2",   # refreshed 2026-11-07: the SDF where() f32 fix, the designed-height toy, then the toy's collection pool (box and funnel are untouched)
}


def test_every_new_tunable_at_its_neutral_value_is_the_old_law_bit_for_bit():
    """30 contact-rich steps (floor, side walls, polygon walls and SDF walls, four species, spin) in the eager lane."""
    piece = _Eager(256)
    for shape, digest in PRE_TUNABLES_DIGESTS.items():
        assert _contact_rich_digest(F, piece, shape) == digest, shape


def test_the_new_tunables_add_uniforms_and_no_per_id_column():
    """Memory: the state is still seven columns (x y vx vy w age rs) and the outputs are unchanged; the tunables are uniforms."""
    assert F.STATE == ("x", "y", "vx", "vy", "w", "age", "rs") and F.CONSTANTS == ("pid", "ir", "ig", "ib")
    assert len(F.OUTPUTS) == 11 + len(F.DIAGNOSTICS)
    new = ("omega", "hertz", "coh", "spin_drag", "temp", "k_run", "nozzle_speed", "emit_scale", "fl_rho", "fl_mu", "lognormal", "bi_ratio", "bi_frac")
    assert set(new) <= set(F.UNIFORMS) and all(f"{k}{s}" in F.UNIFORMS for k in ("roll", "irr") for s in range(4))
    live = ("omega", "hertz", "coh", "spin_drag", "temp", "k_run", "nozzle_speed", "fl_rho", "fl_mu") + tuple(f"roll{s}" for s in range(4))
    assert set(live) <= set(F.RUNTIME_INPUTS) and not ({"emit_scale", "lognormal", "bi_ratio", "bi_frac", "irr0", "rscale0"} & set(F.RUNTIME_INPUTS))
    u = F.uniforms(n=256)
    assert [float(u[k]) for k in ("omega", "hertz", "coh", "spin_drag", "temp", "k_run")] == [150.0, 0.0, 0.0, 3.0, 0.0, 24.0]
    assert [float(u[k]) for k in ("nozzle_speed", "emit_scale", "fl_rho", "fl_mu", "lognormal", "bi_ratio")] == [1.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    assert all(float(u[f"{k}{s}"]) == 0.0 for k in ("roll", "irr") for s in range(4))
    assert float(F.uniforms(n=256, params={"omega": 1000.0, "hertz": 1.0})["omega"]) == pytest.approx(F.OMEGA_MAX / 3 ** 0.5, rel=1e-6)    # the CFL bound drops with Hertz
    assert float(F.uniforms(n=256, params={"rate": 2.0})["emit_scale"]) == 0.5 and float(F.uniforms(n=256, params={"k_run": 99})["k_run"]) == F.K_RUN_MAX


def test_the_temperature_thermostat_settles_near_the_set_kT_for_small_grains_in_a_fluid_with_gravity_off():
    """Small grains (r ~ 1e-3) in glycerine: a strong drag, so the measured kT = ke / (1.5 n_live) is at the set kT within a few steps.
    At kT = 0 nothing moves, exactly; the noise is a hash of (id, step, component), so a rerun repeats it."""
    n, m, kT = 256, 100, 1.0e-9
    piece = _Eager(n)
    params = {"r0": 0.0010, "r1": 0.0011, "fl_rho": F.FLUIDS["glycerine"][0], "fl_mu": F.FLUIDS["glycerine"][1]}
    gx, gy = np.meshgrid(np.linspace(-0.2, 0.2, 10), np.linspace(0.2, 0.7, 10))
    ids = {i: (float(x), float(y)) for i, (x, y) in enumerate(zip(gx.ravel(), gy.ravel()))}

    def run(temp, steps):
        cols = F.initial_columns(n, mix=0.0, params=dict(params, temp=temp))
        cols.update(grav_x=np.float64(0.0), grav_y=np.float64(0.0))
        cols, _ = _placed(piece, cols, ids)
        return _eager_run(piece, cols, steps)

    cold = run(0.0, 3)
    assert float(np.abs(cold["vx"]).max()) == 0.0 and float(np.abs(cold["vy"]).max()) == 0.0 and float(np.abs(cold["w"]).max()) == 0.0
    hot = run(kT, 50)
    measured = np.array([F.measured_temperature({"ke": ke, "n_live": nl}) for ke, nl in zip(hot["ke"], hot["n_live"])])
    assert float(hot["n_live"][-1]) == m and float(hot["n_out"].max()) == 0 and float(hot["n_nan"].max()) == 0
    assert 0.9 * kT < float(measured[10:].mean()) < 1.1 * kT, measured[10:].mean() / kT
    assert np.array_equal(run(kT, 5)["ke"], hot["ke"][:5])                      # a replay repeats the noise


def test_fluid_presets_change_the_terminal_velocity_in_the_right_order():
    """One grain per fluid (the fluid is a per-id uniform here: they share a run, far apart): after 60 steps of free fall the fall speed
    is air > water > glycerine, each within a few percent of the grain's own species + Stokes drag relaxing toward its buoyed terminal
    velocity (the quadratic drag is small at these speeds)."""
    n = 256
    piece = _Eager(n)
    cols = F.initial_columns(n, mix=0.0)
    probe = _eager_run(piece, dict(cols, age=np.full(n, 1.0e3)), 1)["rad"]
    ids = [i for i in range(n) if abs(probe[i] - F.SPECIES[0][1]) < 1e-9][:3]
    rho, mu = np.zeros(n), np.zeros(n)
    for i, name in zip(ids, ("air", "water", "glycerine")):
        rho[i], mu[i] = F.FLUIDS[name]
    cols.update(fl_rho=rho, fl_mu=mu)
    cols, _ = _placed(piece, cols, {i: (-0.15 + 0.15 * k, 1.0) for k, i in enumerate(ids)})
    final = _eager_run(piece, cols, 60)
    v = [-float(final["vy"][i]) for i in ids]
    assert v[0] > v[1] > v[2] > 0.0
    r, rho0, drag = F.SPECIES[0][1], F.SPECIES[0][2], F.SPECIES[0][4]
    for vi, name in zip(v, ("air", "water", "glycerine")):
        fl_rho, fl_mu = F.FLUIDS[name]
        gamma = drag + 4.5 * fl_mu / (rho0 * r * r)
        expect = F.G * (1.0 - fl_rho / rho0) / gamma * (1.0 - math.exp(-gamma * 60 * F.DT))
        assert vi == pytest.approx(expect, rel=0.06), (name, vi, expect)


def test_cohesion_holds_a_small_clump_together():
    """Two clumps of seven disks (a hexagon around one), the outer ones given an outward speed, gravity off: with cohesion (coh = 3,
    adhesion reaching 0.1 radius) the outer disks stay at contact; without, they fly apart.  Each disk feels its own ``coh``
    (a per-id uniform here: a clump's disks share one value, so a pair is symmetric)."""
    n, r = 256, 0.009
    piece = _Eager(n)
    cols = F.initial_columns(n, mix=0.0)
    cols.update(grav_x=np.float64(0.0), grav_y=np.float64(0.0), coh=np.where(np.arange(n) < 7, 3.0, 0.0))
    ids, d = {}, 2.0 * r * 0.995
    for cx, first in ((-0.12, 0), (0.12, 7)):
        for k in range(7):
            ang = 2.0 * math.pi * (k - 1) / 6.0
            ids[first + k] = (cx, 0.5) if k == 0 else (cx + d * math.cos(ang), 0.5 + d * math.sin(ang))
    cols, _ = _placed(piece, cols, ids)
    for first in (0, 7):
        cols["rs"][first:first + 7] = r
        for k in range(1, 7):
            ang = 2.0 * math.pi * (k - 1) / 6.0
            cols["vx"][first + k], cols["vy"][first + k] = 0.03 * math.cos(ang), 0.03 * math.sin(ang)
    final = _eager_run(piece, cols, 60)
    spread = lambda first: np.hypot(final["x"][first + 1:first + 7] - final["x"][first], final["y"][first + 1:first + 7] - final["y"][first]) / (2.0 * r)
    assert spread(0).max() < 1.02 and spread(7).min() > 1.2                     # held at contact / flown apart
    assert float(final["n_nan"][-1]) == 0 and float(final["n_out"][-1]) == 0


def test_roughness_is_rolling_resistance_that_slows_a_spinning_grain_on_the_floor():
    """A frictionless disk spinning on the floor keeps its spin (up to the spin drag) unless its species is rough: rolling resistance
    is a torque against the relative spin, limited like friction (a per-id ``roll0`` here: ids 0 and 2 are both species 0)."""
    n = 256
    piece = _Eager(n)
    cols = F.initial_columns(n, mix=0.0, params={"mu0": 0.0, "mu1": 0.0})
    cols.update(roll0=np.where(np.arange(n) == 0, 0.3, 0.0), roll1=np.zeros(n))
    cols, probe = _placed(piece, cols, {0: (-0.1, 0.0), 2: (0.1, 0.0)})
    assert abs(probe[0] - probe[2]) < 1e-12
    for i in (0, 2):
        cols["y"][i], cols["w"][i] = probe[i] * 0.999, 5.0
    final = _eager_run(piece, cols, 20)
    assert float(final["w"][2]) > 4.0 and float(final["w"][0]) < 0.5 * float(final["w"][2])


def test_size_distributions_are_hashed_per_id_and_off_by_default():
    n = 256
    piece = _Eager(n)

    def radii(**params):
        return _eager_run(piece, {**F.initial_columns(n, mix=0.0, params=params), "age": np.full(n, 1.0e3)}, 1)["rad"]

    base = radii()
    assert len(np.unique(np.round(base, 7))) == 2                                  # grain and bead: no spread, ratio 1
    uni = radii(irr0=0.2, irr1=0.2)
    assert len(np.unique(np.round(uni, 7))) > 20 and float(uni.min()) >= 0.0090 * 0.8 - 1e-9 and float(uni.max()) <= 0.0105 * 1.2 + 1e-9
    logn = radii(irr0=0.2, irr1=0.2, lognormal=1.0)
    assert len(np.unique(np.round(logn, 7))) > 20 and float(logn.max()) <= 0.0105 * math.exp(0.6) + 1e-9
    assert not np.array_equal(uni, logn) and np.array_equal(logn, radii(irr0=0.2, irr1=0.2, lognormal=1.0))     # a hash: repeatable
    ratio = radii(bi_ratio=2.0, bi_frac=0.5) / base
    assert set(np.unique(np.round(ratio, 6))) == {round(2.0 ** 0.5, 6), round(2.0 ** -0.5, 6)} and 0.3 < float((ratio > 1).mean()) < 0.7
    # the grid cell follows the widest grain the distribution can produce
    wide = F.uniforms(n=n, params={"irr0": 0.2, "lognormal": 1.0})["cell_scale"]
    assert float(wide) == pytest.approx(max(math.exp(0.6) * F.SPECIES[0][1], F.SPECIES[3][1]) / F.SPECIES[3][1], rel=1e-6)


def test_nozzle_speed_and_rate_scale_the_launch_and_the_emission():
    n = 256
    piece = _Eager(n)

    def launch(**params):
        cols = F.initial_columns(n, mix=0.0, params=params)
        cols["age"][:] = 0.5                                         # the first ids are due: armed at their slots on step 1, launched on step 2
        out = _eager_run(piece, cols, 2)
        launched = out["vy"] > 0.5 * F.ARMED
        assert launched.any()
        return float(np.hypot(out["vx"], out["vy"])[launched].max())

    assert launch(nozzle_speed=2.0) == pytest.approx(4.0 * launch(nozzle_speed=0.5), rel=1e-4)
    # at rate 2 the second id leaves at half the time: id k is due at k * EMIT_SPAN / active / rate
    for rate in (1.0, 2.0):
        cols = F.initial_columns(n, mix=0.0, params={"rate": rate})
        due = F.EMIT_SPAN / n / rate
        cols["age"][:] = 0.5 * due                                  # before id 1's time at either rate...
        cols["age"][1] = 1.5 * due                                  # ...and id 1 is past its own
        out = _eager_run(piece, cols, 1)
        assert float(out["y"][1]) != 0.0 and float(out["y"][2]) == 0.0


def test_one_fluid_drives_the_drag_the_buoyancy_and_the_orbeez_uptake():
    """The orbeez 'solvent' IS the fluid: in ONE step a free swelling grain grows at the full rate in water, at half of it in glycerine
    (viscosity-limited uptake), and not at all in air; a custom fluid (density, viscosity) sets the uptake the same way."""
    n = 256
    piece = _Eager(n)
    r0, rate = F.SPECIES[0][1], 0.3

    def growth(**fluid):
        cols = F.initial_columns(n, mix=0.0, params={"swell0": rate, "swmax0": 3.0, **fluid})
        cols.update(grav_x=np.float64(0.0), grav_y=np.float64(0.0))
        cols, probe = _placed(piece, cols, {0: (0.0, 0.4)})
        out = _eager_run(piece, cols, 1)
        return (float(out["rs"][0]) - float(probe[0])) / (rate * r0 * F.DT)

    air, water, glycerine = growth(), growth(fl_rho=0.38, fl_mu=2.5e-5), growth(fl_rho=0.48, fl_mu=2.0e-4)
    assert air == 0.0 and water == pytest.approx(1.0, abs=1e-3) and glycerine == pytest.approx(0.5, abs=1e-3)
    assert growth(fl_rho=0.19, fl_mu=2.5e-5) == pytest.approx(0.5, abs=1e-3)                  # half as dense a fluid soaks half as much


def test_the_game_declares_the_grouped_controls_the_fluid_choice_and_the_temperature_readout():
    game = F.FountainGame(size="small")
    state = game.state()
    ids = {c["id"]: c for c in state["controls_ui"]}
    for name in ("omega", "hertz", "coh", "spin_drag", "temp", "nozzle_speed", "rate", "k_run"):
        assert ids[name]["group"] == "Physics" and ids[name]["action"] == "fountain_param"
    for name in ("fl_rho", "fl_mu"):
        assert ids[name]["group"] == "Fluid"
    for name in ("bi_ratio", "bi_frac", "lognormal", "roll0", "irr3"):
        assert ids[name]["group"] == "Grains"
    assert ids["fluid"]["group"] == "Fluid" and ids["fluid"]["kind"] == "select" and "solvent" not in ids
    assert [o[0] for o in ids["fluid"]["options"]] == list(F.FLUIDS)
    assert ids["temp"]["scale"] == "log" and ids["temp"]["min"] == 0.0 and ids["temp"]["log_min"] == F.TEMP_MIN_LOG
    assert ids["k_run_drop"]["kind"] == "readout" and ids["k_run_drop"]["diag"] == "n_drop" and ids["shape"]["group"] == "Chamber"
    assert ids["irr0"]["aspect"] and ids["rate"]["aspect"] and ids["lognormal"]["aspect"] and "aspect" not in ids["coh"]
    epoch = state["compute"]["epoch"]
    game.do({"type": "fountain_param", "name": "temp", "value": 2.0e-7})                       # a live tunable: no restart
    after = game.state()["compute"]
    assert after["uniforms"]["temp"] == pytest.approx(2.0e-7, rel=1e-6) and after["epoch"] == epoch
    game.do({"type": "fountain_choice", "name": "fluid", "value": "glycerine"})
    after = game.state()
    assert after["compute"]["uniforms"]["fl_rho"] == pytest.approx(0.48, rel=1e-6) and after["compute"]["uniforms"]["fl_mu"] == pytest.approx(2.0e-4, rel=1e-6)
    assert {c["id"]: c for c in after["controls_ui"]}["fluid"]["value"] == "glycerine" and after["compute"]["epoch"] == epoch
    game.do({"type": "fountain_param", "name": "fl_mu", "value": 1.0e-4})                      # setting the viscosity by hand makes the fluid custom
    assert {c["id"]: c for c in game.state()["controls_ui"]}["fluid"]["value"] == "custom"
    game.do({"type": "fountain_param", "name": "lognormal", "value": 1})                       # a restart tunable begins a new run
    assert game.state()["compute"]["epoch"] == epoch + 1
    with pytest.raises(ValueError):
        game.do({"type": "fountain_choice", "name": "solvent", "value": "water"})
    assert F.measured_temperature({"ke": 3.0, "n_live": 2.0}) == pytest.approx(1.0) and B._manifest({})["law"]["dof"] == F.DOF == 3


# ------------------------------------------------------------- the hinged waterwheel (body variant of the 2-D law)
class _EagerBody:
    """The body variant of the law as plain AbstractTensor ops: columns in, outputs out."""

    def __init__(self, n, active=None):
        self.law, self.batch = F.make_law(n, active, body=True), n

    def __call__(self, *columns):
        tensors = [AbstractTensor.get_tensor(np.asarray(c, dtype=np.float64)) for c in columns]
        return tuple(np.broadcast_to(np.asarray(v.numpy(), dtype=np.float64), (self.batch,)).copy() for v in self.law(*tensors))


def _wheel_world(n=64, **uniform_overrides):
    """A wheel world of ``n`` ids, all parked (never emitted), the wheel at rest: (law, columns)."""
    cols = F.initial_columns(n, mix=0.0, shape="waterwheel")
    cols["age"][:] = -1.0e9
    for k, v in uniform_overrides.items():
        cols[k] = np.float64(v)
    return _EagerBody(n), cols


def _wheel_place(cols, grains):
    """Place grains {id: (x, y, vx, vy)} live (rs = their species radius is learnt by the law on step one)."""
    for i, (x, y, vx, vy) in grains.items():
        cols["age"][i], cols["x"][i], cols["y"][i], cols["vx"][i], cols["vy"][i] = 1.0e3, x, y, vx, vy


def _wheel_steps(law, cols, steps, each=None):
    """Step ``steps`` times; returns the state dict and the per-step (body_th, body_om, body_tq).  ``each(step, cols, out)`` may write runtime inputs."""
    names = F.STATE + F.BODY_STATE
    state = {k: np.array(cols[k], dtype=np.float64) for k in names}
    series = []
    out = {}
    for step in range(steps):
        out = dict(zip(F.BODY_OUTPUTS, law(*[state[k] if k in state else cols[k] for k in F.BODY_ARGUMENTS])))
        state = {k: out[k + "_next"] for k in names}
        series.append((float(out["body_th"][0]), float(out["body_om"][0]), float(out["body_tq"][0])))
        if each is not None:
            each(step, cols, out)
    return state, np.array(series), out


def test_the_default_law_has_no_body_columns_and_the_wheel_variant_adds_exactly_them():
    assert F.BODY_ARGUMENTS == F.STATE + F.BODY_STATE + F.CONSTANTS + F.UNIFORMS + F.BODY_UNIFORMS
    assert not set(F.BODY_STATE + F.BODY_UNIFORMS) & set(F.ARGUMENTS) and len(F.ARGUMENTS) == len(set(F.ARGUMENTS))
    assert "bth" not in F.initial_columns(16) and "bth" in F.initial_columns(16, shape="waterwheel")
    assert F.chamber_outline("waterwheel", 256) == []


def test_the_waterwheel_spins_the_way_the_stream_hits_it():
    for side, sign in ((+1.0, -1.0), (-1.0, +1.0)):                     # a stream on the right half turns it clockwise, on the left counterclockwise
        law, cols = _wheel_world(64)
        bx, by, reach = float(cols["body_x"]), float(cols["body_y"]), float(cols["body_pl"])
        # a column of grains falling onto the paddles on one side of the hinge
        _wheel_place(cols, {i: (bx + side * (0.45 * reach + 0.012 * (i % 2)), by + reach + 0.03 + 0.03 * i, 0.0, -1.5) for i in range(12)})
        _state, series, _out = _wheel_steps(law, cols, 110)
        assert sign * series[-1, 1] > 0.05, (side, series[-1])
        assert np.isfinite(series).all()


def test_a_grain_hitting_a_paddle_changes_the_wheel_by_impulse_times_arm_over_inertia():
    law, cols = _wheel_world(64, grav_x=0.0, grav_y=0.0, body_gam=0.0, half=1.0)
    bx, by, reach, inertia = (float(cols[k]) for k in ("body_x", "body_y", "body_pl", "body_i"))
    _wheel_place(cols, {0: (bx + 0.6 * reach, by + 0.05, 0.0, -2.0)})
    state = {k: np.array(cols[k], dtype=np.float64) for k in F.STATE + F.BODY_STATE}

    def angular_momentum(st, rad):
        mass = [s[2] for s in F.SPECIES if abs(s[1] - rad) < 1.0e-9][0] * np.pi * rad * rad
        return (mass * ((st["x"][0] - bx) * st["vy"][0] - (st["y"][0] - by) * st["vx"][0]) + 0.5 * mass * rad * rad * st["w"][0])
    first = dict(zip(F.BODY_OUTPUTS, law(*[state[k] if k in state else cols[k] for k in F.BODY_ARGUMENTS])))
    rad = float(first["rad"][0])
    before = angular_momentum(state, rad)
    final, series, _ = _wheel_steps(law, cols, 30)           # the hit is over by step 10; the grain is then clear of the wheel
    after = angular_momentum(final, rad)
    delta_wheel = inertia * final["bom"][0]
    assert abs(delta_wheel) > 0.2 * abs(before)                                 # the paddle did take it
    assert abs(delta_wheel + (after - before)) < 0.06 * abs(before), (delta_wheel, after - before)     # the pair's angular momentum is conserved (to the air drag)


def test_a_motor_torque_drives_the_wheel_against_the_hinge_damping_to_alpha_over_gamma():
    law, cols = _wheel_world(16, body_alpha=40.0, body_gam=20.0)
    _s, series, _ = _wheel_steps(law, cols, 320)
    # the semi-implicit fixed point (applied torque first, then the hinge impulse, as engine_toy orders them): alpha (1 - gam DT) / gam,
    # which is alpha / gam to O(gam DT)
    assert abs(series[-1, 1] - 40.0 * (1.0 - 20.0 * F.DT) / 20.0) < 1.0e-6 and abs(series[-1, 1] - 2.0) < 1.1 * 20.0 * F.DT * 2.0
    assert abs(series[-1, 1] - series[-2, 1]) < 1.0e-6
    law, cols = _wheel_world(16, body_alpha=0.0, body_gam=20.0)                 # free: it stays at rest
    assert np.all(_wheel_steps(law, cols, 20)[1][:, 1] == 0.0)


def test_the_wheel_is_driven_through_an_engine_toy_coupling_written_each_batch():
    """The page's path: a machine-sim coupling (a fluid coupling from a shaft at 3 rad/s) writes ``body_tau`` each batch of 10 steps from the
    wheel speed it reads back; the wheel settles where the coupling's torque equals the hinge damping."""
    from couplings import Coupling
    law, cols = _wheel_world(16, body_gam=5.0)
    coupling, drive, batch = Coupling(kind="fluid-coupling", diameter_m=0.14), 3.0, 10

    def write(step, cols, out):
        if (step + 1) % batch == 0:
            cols["body_tau"] = np.float64(coupling.step(batch * F.DT, drive, float(out["body_om"][0]), 0.0))
    _s, series, _ = _wheel_steps(law, cols, 600, each=write)
    c, omega = float(cols["body_gam"]) * float(cols["body_i"]), series[-1, 1]
    expected = max((o for o in np.linspace(0.0, drive, 30001) if Coupling(kind="fluid-coupling", diameter_m=0.14).step(1.0, drive, o, 0.0) >= c * o), default=0.0)
    assert 0.2 < omega < drive and abs(omega - expected) < 0.05 * expected, (omega, expected)


def test_the_wheel_replay_is_bit_identical_and_split_runs_agree():
    law, cols = _wheel_world(64)
    bx, by, reach = float(cols["body_x"]), float(cols["body_y"]), float(cols["body_pl"])
    _wheel_place(cols, {i: (bx + 0.4 * reach, by + reach + 0.03 + 0.03 * i, 0.0, -1.5) for i in range(8)})
    one = _wheel_steps(law, cols, 60)
    two = _wheel_steps(law, cols, 60)
    assert all(np.array_equal(one[0][k], two[0][k]) for k in one[0]) and np.array_equal(one[1], two[1])
    # every id carries the same copy of the body state
    assert np.all(one[0]["bth"] == one[0]["bth"][0]) and np.all(one[0]["bom"] == one[0]["bom"][0])


def test_the_sdf_presets_keep_their_designed_height_and_the_view_follows_the_chamber():
    for n in (256, 4096, 65536):
        base = F.basin(n)
        heights = {}
        for shape in F.SDF_SHAPES:
            geo = F.chamber_basin(shape, n)
            u = F.uniforms(n=n, shape=shape)
            assert geo["view"][:3] == base["view"][:3] and geo["view"][3] > 0.0               # only the top follows
            lines = F.chamber_outline(shape, n)
            top = max(max(pt[1] for pt in line) for line in lines)
            assert geo["view"][3] - 3.5 * geo["cell"] <= top <= geo["view"][3]          # the view is the chamber plus the margin
            assert float(u["rows"]) * geo["cell"] >= top and float(u["pivot_y"]) == pytest.approx(0.5 * (geo["view"][2] + geo["view"][3]), rel=1e-6)
            assert F.board_size(geo["view"])[0] > 0.0
            heights[shape] = top
            d = F.chamber_distance(u, np.array([0.0]), np.array([float(u["nozzle_y"])]))[0][0]
            if not (shape == "sdf_annulus" and n == 256):
                assert d > geo["cell"], (shape, n)
    # defaults: the box and the polygons are the basin as it was
    for shape in ("box", "funnel", "hexagon", "ramp", "ngon5", "waterwheel"):
        assert F.chamber_basin(shape, 4096) == F.basin(4096)
    # the toy at 4k: peg rows, throat, funnel and the three ramps stack to the height the parts need, not a window fraction
    toy = F.sdf_preset("sdf_toy", F.basin(4096))
    assert toy["top"] > 2.8 and F.tilt_inputs(4096, None, F.CELL, "sdf_toy")["lid"] >= toy["top"]


def test_the_toy_has_a_generous_open_pool_under_the_peg_field_and_grew_taller_to_fit_it():
    """The collection pool: between the floor and the lowest peg there is an open span as wide as the vessel, ``TOY_POOL_W`` half widths deep (at least
    ``TOY_POOL_MIN_CELLS`` cells), at every size; the toy is taller by what the pool adds over the earlier 4-cell clearance; the pegs, funnel and ramps are as they were."""
    for n in (4096, 65536):
        geo = F.chamber_basin("sdf_toy", n)
        spec = F.sdf_preset("sdf_toy", geo)
        c, w = geo["cell"], spec["half"]
        pegs = next(s for s in spec["slots"] if s["kind"] == F.SDF_KINDS["pegs"])
        lowest_peg_bottom = pegs["cy"] - 0.5 * (pegs["p4"] - 1.0) * pegs["p1"] - pegs["p2"]
        assert lowest_peg_bottom == pytest.approx(spec["pool"], abs=1e-9) and spec["pool"] >= max(TD.POOL_W * w, TD.POOL_MIN_CELLS * c) - 1e-12
        u = {k: float(v) for k, v in F.uniforms(n=n, shape="sdf_toy").items()}
        xs = np.linspace(-w, w, 801)
        for y in (0.15 * spec["pool"], 0.5 * spec["pool"], 0.9 * spec["pool"]):
            assert (F.chamber_distance(u, xs[40:-40], np.full(721, y))[0] > 0.0).all()          # open across the whole vessel under the pegs
        assert pegs["p0"] == pytest.approx(4.6 * c) and pegs["p4"] == 6.0                       # the peg field itself is unchanged
        assert spec["top"] > 4.0 * c + (5 * 4.6 * c + 0.9 * c) + 0.5 * spec["pool"]            # taller than the old 4-cell clearance design
    assert F.sdf_preset("sdf_toy", F.chamber_basin("sdf_toy", 4096))["top"] > 3.38


def test_a_toy_edit_rekeys_no_product_the_digests_leave_the_toy_region_out():
    import inspect
    assert "# <toy>" in inspect.getsource(F) and "# <toy>" in inspect.getsource(B)
    for text in (B._sources(), B._module_sources(False, B._MARKED_MOB), B._module_sources(False)):
        assert "# <toy>" not in text and "TOY_POOL_W" not in text
    assert len({B.digest("4k"), B.digest("4k", True), B.purrline_digest("4k"), B.mobroad_digest("4k")}) == 4


# ------------------------------------------------- the toy: a free wheel under a short last ramp, arms open at the case sides
# (the toy's one description is ``toy_design.py``; its preset lives in the ``# <toy>`` regions, which no product digest hashes)
class _ToyWorld:
    """Grains of the toy at the 4096-id design, placed by hand (every id parked until placed), stepped in the eager lane with the HINGED-BODY law
    (the toy runs on the wheel product)."""

    def __init__(self, n, mix=0.0, params=None, **uniform_overrides):
        self.n = n
        self.cols = F.initial_columns(n, mix=mix, shape="sdf_toy", active=4096, params=params)
        for k, v in uniform_overrides.items():
            self.cols[k] = np.float64(v)
        self.design = F.sdf_preset("sdf_toy", F.chamber_basin("sdf_toy", 4096))["design"]
        self.law = F.make_law(n, 4096, body=True)
        self.cols["age"][:] = 1.0e3
        self.state = {k: np.array(self.cols[k], dtype=np.float64) for k in F.STATE + F.BODY_STATE}
        self.rad = self.step()["rad"].copy()
        self.state["rs"][:] = self.rad

    def step(self):
        tensors = [AbstractTensor.get_tensor(np.asarray(self.state[k] if k in self.state else self.cols[k], dtype=np.float64)) for k in F.BODY_ARGUMENTS]
        out = dict(zip(F.BODY_OUTPUTS, (np.broadcast_to(np.asarray(v.numpy(), dtype=np.float64), (self.n,)).copy() for v in self.law(*tensors))))
        self.last = out
        return out

    def run(self, steps):
        for _ in range(steps):
            out = self.step()
            self.state = {k: out[k + "_next"] for k in F.STATE + F.BODY_STATE}
        return self.last

    def on_ramp(self, k, s, speed, underside=False, first=0):
        """Place the grains on ramp ``k`` at the fractions ``s`` of its length from the HIGH end (on top, or under it), moving ``speed`` down the ramp."""
        r = self.design["ramps"][k]
        (hx, hy), (lx, ly) = r["high"], r["low"]
        length = math.hypot(lx - hx, ly - hy)
        ax, ay = (lx - hx) / length, (ly - hy) / length
        nx, ny = -ay, ax
        if ny < 0:
            nx, ny = -nx, -ny                                                # the ramp's up-facing normal
        side = -1.0 if underside else 1.0
        for i, f in enumerate(s, first):
            self.state["x"][i] = hx + ax * length * f + side * nx * (r["r"] + self.rad[i] + 0.002)
            self.state["y"][i] = hy + ay * length * f + side * ny * (r["r"] + self.rad[i] + 0.002)
            self.state["vx"][i], self.state["vy"][i] = ax * speed, ay * speed
        return (hx, hy), (ax, ay)


def test_the_ramps_are_open_at_the_case_sides_the_last_is_short_and_ends_over_a_free_wheel():
    spec = F.sdf_preset("sdf_toy", F.chamber_basin("sdf_toy", 4096))
    d = spec["design"]
    u = {k: float(v) for k, v in F.uniforms(n=4096, shape="sdf_toy").items()}
    for r in d["ramps"]:                                                      # each ramp's high end stands >= 3 grain cells off the wall, and that span is free fluid
        hx, hy = r["high"]
        assert d["w"] - abs(hx) - r["r"] >= 3.0 * d["c"] - 1e-9
        xs = np.sign(hx) * np.linspace(abs(hx) + r["r"] + 0.005, d["w"] - 0.005, 40)
        assert (F.chamber_distance(u, xs, np.full_like(xs, hy))[0] > 0.0).all()
    length = [math.hypot(r["high"][0] - r["low"][0], r["high"][1] - r["low"][1]) for r in d["ramps"]]
    assert length[2] < 0.7 * min(length[0], length[1])                        # the last diagonal is short
    wh, last = d["wheel"], d["ramps"][2]
    assert wh["y"] + wh["reach"] < last["low"][1] - last["r"] and abs(wh["x"] - last["low"][0]) < 0.35 * d["w"]       # the wheel hangs under its low end
    assert wh["y"] - wh["reach"] > d["yc"]                                    # ... over the funnel, so the hourglass empties beneath it
    uu = F.uniforms(n=4096, shape="sdf_toy")
    assert float(uu["body_x"]) == pytest.approx(wh["x"], abs=1e-6) and float(uu["body_alpha"]) == 0.0 and float(uu["body_np"]) == 8.0    # free: no motor
    assert F.chamber_distance(u, np.array([wh["x"]]), np.array([wh["y"]]))[0][0] > 0.0
    assert "sdf_toy" in F.BODY_SHAPES and "bth" in F.initial_columns(16, shape="sdf_toy")
    game = F.FountainGame(size="4k")
    game.do({"type": "fountain_choice", "name": "shape", "value": "sdf_toy"})
    st = game.state()["compute"]
    assert st["manifest"] == "fountain_wheel.manifest.json" and st["body"]["paddles"] == 8 and st["body"]["hinge"][1] == pytest.approx(wh["y"], abs=1e-5)


def test_the_stream_off_the_last_ramp_turns_the_free_wheel():
    """Eager lane, the body law: ten grains leave the last ramp at the speed the cascade gives them; the wheel (no motor) is turned by the stream."""
    world = _ToyWorld(10)
    world.on_ramp(2, np.linspace(0.6, 0.97, 10), 0.7)
    last = world.run(230)
    assert abs(float(last["body_om"][0])) > 0.1 and abs(float(last["body_th"][0])) > 0.01, (last["body_om"][0], last["body_th"][0])      # turning, from rest (the stream lands left of the hinge: counterclockwise)
    assert float(last["n_out"][0]) == 0 and float(last["n_nan"][0]) == 0


def _dribble(world, steps, ramps, per, first_of, up=False):
    """Run ``steps`` and count, per ramp, the grains that went THROUGH its hole (below the ramp, near the hole) and those that crossed it (past the hole
    along the ramp, still on it); ``up``: turned over, the 'below' is above."""
    through, crossed = {k: set() for k in ramps}, {k: set() for k in ramps}
    for _ in range(steps):
        out = world.step()
        world.state = {k: out[k + "_next"] for k in F.STATE + F.BODY_STATE}
        for k in ramps:
            r = world.design["ramps"][k]
            (hx, hy), (ux, uy) = r["high"], r["hole"]["dir"]
            ids = range(first_of(k), first_of(k) + per)
            nx, ny = (-uy, ux) if ux > 0 else (uy, -ux)                       # the ramp's up-facing normal
            gap, c = r["hole"]["gap"], world.design["c"]
            for i in ids:
                dx, dy = world.state["x"][i] - hx, world.state["y"][i] - hy
                s_, above = dx * ux + dy * uy, dx * nx + dy * ny                # along the ramp from its high end; over its axis (up-facing positive)
                near = abs(s_ - r["hole"]["at"]) < gap + c
                if near and (above > r["r"] + 0.4 * c if up else above < -(r["r"] + 0.4 * c)):
                    through[k].add(i)                                         # on the far side of the ramp, at the hole: it went through
                past = s_ < r["hole"]["at"] - gap - c if up else s_ > r["hole"]["at"] + gap + c
                if past and abs(above) < 2.5 * c:
                    crossed[k].add(i)                                         # still on the ramp, beyond the hole
    return {k: (len(through[k]), len(crossed[k])) for k in ramps}


def test_each_ramp_has_a_dribble_hole_a_thin_return_flow_below_the_main_flow_and_nothing_escapes():
    """The three ramps are each two pieces with a hole between (a capsule and a rounded box: the capsule slots are only three).  Grains slide down
    each ramp: a trickle falls through its hole (a dribble, > 0, not all); a fast stream bridges it; n_out = 0.  The same turned over (grains under the
    last ramp moving up it)."""
    n, per = 18, 6
    world = _ToyWorld(n)
    for k in range(3):
        world.on_ramp(k, np.linspace(0.28, 0.46, per), 0.1, first=k * per)
    counts = _dribble(world, 220, range(3), per, lambda k: k * per)
    last = world.last
    assert float(last["n_out"][0]) == 0 and float(last["n_nan"][0]) == 0
    for k, (through, crossed) in counts.items():
        assert 0 < through < per, (k, counts)                                  # a slow trickle falls through (a fast stream, 0.6-0.9 m/s, bridges the hole: 0 of 18 fell, all crossed)
    for r in world.design["ramps"]:
        assert 2.3 * world.design["c"] < r["hole"]["gap"] < 2.5 * world.design["c"] and len(r["pieces"]) == 2
    up = _ToyWorld(per, grav_y=+1.0, lid=world.design["top"] + 0.05)
    up.on_ramp(2, np.linspace(0.55, 0.72, per), -0.5, underside=True)
    counts_up = _dribble(up, 130, [2], per, lambda k: 0, up=True)
    assert float(up.last["n_out"][0]) == 0 and counts_up[2][1] + counts_up[2][0] > 0


def test_turned_over_the_flow_follows_the_ramps_through_the_open_ends_and_nothing_escapes():
    """Gravity up (the toy turned over; the page closes the lid): grains on the UNDERSIDE of the last ramp slide to its high end and leave through the
    open gap at the case wall (they would be dammed at a sealed end); n_out = 0."""
    world = _ToyWorld(10, grav_y=+1.0, lid=F.sdf_preset("sdf_toy", F.chamber_basin("sdf_toy", 4096))["top"] + 0.05)
    (hx, hy), (ax, ay) = world.on_ramp(2, np.linspace(0.08, 0.4, 10), -0.4, underside=True)       # moving up the ramp, toward its high end
    along0 = float(((world.state["x"] - hx) * ax + (world.state["y"] - hy) * ay).mean())
    last = world.run(200)
    along = ((world.state["x"] - hx) * ax + (world.state["y"] - hy) * ay)
    assert float(along.mean()) < along0 - 0.1                                  # they travelled up the ramp ...
    assert int((world.state["x"] > hx + world.design["ramps"][2]["r"]).sum()) >= 8      # ... and out through the open end (past the capsule's end, toward the wall)
    assert float(last["n_out"][0]) == 0 and float(last["n_nan"][0]) == 0


def test_the_toy_internal_parts_obstruct_and_guide_grains_and_nothing_leaves_the_chamber():
    """sdf_toy in the eager lane (the f32 NumPy backend): grains laid on a ramp slide DOWN ALONG it and never sink into it; grains dropped onto the
    peg field stay out of every peg; the composed distance never goes negative past a radius and no id is outside or not finite (the 'weird
    gravity pushing things out of containment' report: the law's solids and walls are right; the runtime inputs carry the default pull)."""
    n = 8
    cols = F.initial_columns(n, mix=0.0, shape="sdf_toy", active=4096)
    law = _Eager(n, 4096)
    u = {k: float(cols[k]) for k in F.UNIFORMS}
    assert (u["grav_x"], u["grav_y"]) == (0.0, -F.G) and u["sdf_on"] == 1.0
    spec = F.sdf_preset("sdf_toy", F.chamber_basin("sdf_toy", 4096))
    ramp = next(s for s in spec["slots"] if s["kind"] == F.SDF_KINDS["capsule"])
    ax, ay = math.cos(ramp["rot"]), math.sin(ramp["rot"])
    if ay > 0:
        ax, ay = -ax, -ay                                     # the axis pointing DOWN the ramp
    nx_, ny_ = -ay, ax
    if ny_ < 0:
        nx_, ny_ = -nx_, -ny_                                 # the ramp's up-facing normal
    pegs = next(s for s in spec["slots"] if s["kind"] == F.SDF_KINDS["pegs"])
    cols["age"][:] = -1.0e9
    along = np.linspace(-0.5, 0.5, 4) * ramp["p0"]
    for i in range(4):                                        # four grains on the ramp, 0.06 above its surface
        cols["age"][i], cols["x"][i], cols["y"][i] = 1.0e3, ramp["cx"] - along[i] * ax + 0.06 * nx_, ramp["cy"] - along[i] * ay + 0.06 * ny_
    for i in range(4, 8):                                     # four above the peg field, over a peg column each
        cols["age"][i], cols["x"][i], cols["y"][i] = 1.0e3, pegs["cx"] + (i - 5.5) * pegs["p0"], pegs["cy"] + 0.5 * (pegs["p4"] - 1.0) * pegs["p1"] + 0.12 + 0.01 * i
    start = np.array(cols["x"][:4]) * ax + np.array(cols["y"][:4]) * ay
    state = {k: np.array(cols[k], dtype=np.float64) for k in F.STATE}
    worst, out = 0.0, {}
    for _ in range(120):
        out = dict(zip(F.OUTPUTS, law(*[state[k] if k in state else cols[k] for k in F.ARGUMENTS])))
        state = {k: out[k + "_next"] for k in F.STATE}
        worst = min(worst, float(F.chamber_distance(u, state["x"], state["y"])[0].min()))
    radius = out["rad"]
    assert float(out["n_out"][0]) == 0 and float(out["n_nan"][0]) == 0 and worst > -0.2 * float(radius.min())    # no id past a wall, solid or peg
    moved = (state["x"][:4] * ax + state["y"][:4] * ay) - start                                                    # progress along the DOWN-ramp axis
    assert np.all(moved > 0.0) and np.all(state["vx"][:4] * ax + state["vy"][:4] * ay > 0.0)                      # they slide down it ...
    height = (state["x"][:4] - ramp["cx"]) * nx_ + (state["y"][:4] - ramp["cy"]) * ny_
    assert np.all(height > ramp["p1"] + 0.8 * radius[:4])                                                        # ... riding on its surface, not in it


# ------------------------------------------- purrline sand: the occupancy grid and the moving solid boxes (WORKLIST.md, Purrline sand mode, C)
# A PRODUCT VARIANT of the law (``make_law_purrline``, ``PURRLINE_ARGUMENTS``): the default and wheel laws are untouched.
class _EagerPurrline:
    """The purrline variant as plain AbstractTensor ops, called like a piece: columns in, outputs out."""

    def __init__(self, n, active=None):
        self.law, self.batch = F.make_law_purrline(n, active), n

    def __call__(self, *columns):
        tensors = [AbstractTensor.get_tensor(np.asarray(c, dtype=np.float64)) for c in columns]
        return tuple(np.broadcast_to(np.asarray(v.numpy(), dtype=np.float64), (self.batch,)).copy() for v in self.law(*tensors))


def _purrline_world(mask=None, falling=(), n=4096):
    """The variant's uniforms (``n`` ids' basin) with the game's mask and falling items written the way the page writes them: (uniforms dict, board map)."""
    spec = F.sdf_preset("sdf_purrline", F.chamber_basin("sdf_purrline", n))
    game = {"rows": 8, "cols": 8, "cell": 1.0, "origin": [0.0, 0.0], "occupancy": [1] * 64 if mask is None else list(mask), "falling": list(falling)}
    u = {k: float(v) for k, v in F.uniforms(n=n, shape="sdf_purrline").items()}
    u.update(F.purrline_defaults(spec["map"]))
    u.update(F.purrline_inputs(game, spec["map"]))
    return u, spec["map"]


def _board_to_fountain(m, bx, by):
    return m["cx"] + (np.asarray(bx) - 4.0) * m["cell"], m["cy"] - (np.asarray(by) - 4.0) * m["cell"]


def _union_reference(mask, m, xs, ys):
    """The union of the occupied cells' distance OUTSIDE it (exact, float64): the minimum over cells of the box distance."""
    c, best = m["cell"], np.full(len(xs), 1e9)
    for r in range(8):
        for col in range(8):
            if mask[8 * r + col]:
                cx, cy = _board_to_fountain(m, col + 0.5, r + 0.5)
                qx, qy = np.abs(xs - cx) - 0.5 * c, np.abs(ys - cy) - 0.5 * c
                best = np.minimum(best, np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0))
    return best


def test_the_occupancy_grid_distance_matches_the_mask_with_an_analytic_gradient():
    rng = np.random.default_rng(11)
    mask = (rng.random(64) < 0.6).astype(int)
    mask[3 * 8 + 3] = 0                                      # a known hole, and a known solid beside it
    mask[3 * 8 + 4] = 1
    u, m = _purrline_world(mask)
    c = m["cell"]
    # (1) the packed words: rows 0-2 are word 0, 3-5 word 1, 6-7 word 2, a byte per row, column c = bit c
    words = [int(u[f"og_w{k}"]) for k in range(3)]
    for r in range(8):
        for col in range(8):
            assert (words[r // 3] >> (8 * (r % 3) + col)) & 1 == mask[8 * r + col]
    assert all(w < 2 ** 24 for w in words)
    # (2) cell centres: inside a solid cell < 0, in a hole > 0 (its nearest solid is at most a cell away)
    bx, by = np.meshgrid(np.arange(8) + 0.5, np.arange(8) + 0.5)
    xs, ys = _board_to_fountain(m, bx.ravel(), by.ravel())
    d, nx, ny = F.grid_distance(u, xs, ys)
    assert np.all(d[mask == 1] < -1e-3) and np.all(d[mask == 0] > 1e-3)
    # (3) outside the union the distance IS the nearest occupied cell's box distance, to f32 precision
    px = rng.uniform(-4.2 * c, 4.2 * c, 3000)
    py = rng.uniform(m["cy"] - 4.0 * c - 0.3 * c, m["cy"] + 4.0 * c + 0.3 * c, 3000)
    ref = _union_reference(mask, m, px, py)
    d, nx, ny = F.grid_distance(u, px, py)
    out = (ref > 0.0) & (ref < 0.9 * c)
    assert out.sum() > 400 and np.max(np.abs(d[out] - ref[out])) < 2e-5
    assert np.all(d[ref < -1e-4] <= 1e-5)                       # inside: never positive
    assert np.allclose(np.hypot(nx, ny), 1.0, atol=1e-3)
    # (4) EXACT on cell faces: the top face of an occupied cell with the grid's edge above it is a zero, and so is the face between a hole and a solid
    top_y = m["cy"] + 4.0 * c
    cols_top = [col for col in range(8) if mask[col]]
    fx = np.array([_board_to_fountain(m, col + 0.3, 0)[0] for col in cols_top])
    assert len(cols_top) > 2 and np.max(np.abs(F.grid_distance(u, fx, np.full(len(fx), top_y))[0])) < 2e-6
    side_x, side_y = _board_to_fountain(m, 4.0, 3.5)                    # the face between the hole (3,3) and the solid (4,3): the solid's left face
    assert abs(F.grid_distance(u, np.array([side_x]), np.array([side_y]))[0][0]) < 2e-6
    # (5) the gradient is analytic: it matches the central difference of the distance, away from the medial axes
    e = 2.0e-3
    gx = (F.grid_distance(u, px + e, py)[0] - F.grid_distance(u, px - e, py)[0]) / (2 * e)
    gy = (F.grid_distance(u, px, py + e)[0] - F.grid_distance(u, px, py - e)[0]) / (2 * e)
    smooth = out & (ref > 0.02 * c) & (np.abs(np.hypot(gx, gy) - 1.0) < 0.05)
    assert smooth.sum() > 300
    err = np.maximum(np.abs(nx - gx), np.abs(ny - gy))[smooth]
    assert np.quantile(err, 0.99) < 3e-2 and err.max() < 0.1
    # (6) inside a solid cell the gradient points out through a face that borders a FREE cell (here: into the hole, from the solid beside it)
    gxh, gyh = _board_to_fountain(m, 4.05, 3.5)                          # inside (4,3), near its left face; (3,3) is the hole
    dh, nxh, nyh = F.grid_distance(u, np.array([gxh]), np.array([gyh]))
    assert dh[0] < 0 and nxh[0] == pytest.approx(-1.0) and abs(nyh[0]) < 1e-6 and dh[0] == pytest.approx(-0.05 * c, abs=1e-5)


def test_a_grain_inside_a_newly_solid_cell_leaves_through_the_free_face_never_into_an_occupied_neighbour():
    """A cell with ONE free face (the top): wherever the grain is inside it, the gradient is straight up; with a free side it is that side."""
    mask = [1] * 64
    mask[3 * 8 + 3] = 0                                      # a hole at (3,3); the cell (2,3) above it is solid ... free the top of (1,3) too
    mask[1 * 8 + 3] = 0                                      # (1,3) is a hole: (2,3) has its top free, the hole below (3,3) is free too
    u, m = _purrline_world(mask)
    c = m["cell"]
    rng = np.random.default_rng(4)
    bx, by = 3.5 + rng.uniform(-0.4, 0.4, 200), 2.5 + rng.uniform(-0.4, 0.4, 200)       # inside (2,3): free above (1,3) and below (3,3), solid left and right
    d, nx, ny = F.grid_distance(u, *_board_to_fountain(m, bx, by))
    assert np.all(d < 0) and np.all(np.abs(nx) < 1e-6) and np.all(np.abs(ny) == 1.0)      # out through the top or the bottom, never sideways into (2,2) / (2,4)
    mask2 = [1] * 64
    mask2[2 * 8 + 3] = 0                                     # only the cell above (3,3) is free
    u2, _ = _purrline_world(mask2)
    d2, nx2, ny2 = F.grid_distance(u2, *_board_to_fountain(m, 3.5 + rng.uniform(-0.4, 0.4, 200), 3.5 + rng.uniform(-0.4, 0.4, 200)))
    assert np.all(d2 < 0) and np.all(np.abs(nx2) < 1e-6) and np.all(ny2 == 1.0)             # out of the top into the free cell, from anywhere in the cell
    # the distance is to that face, not to a shared one: the cell centre is half a cell from it
    dc, _, _ = F.grid_distance(u2, *_board_to_fountain(m, np.array([3.5]), np.array([3.5])))
    assert dc[0] == pytest.approx(-0.5 * c, abs=1e-5)


def test_an_unused_grid_and_unused_boxes_add_exact_zeros_so_the_variant_is_the_default_law():
    """The variant with ``og_on`` 0 and every box off is the DEFAULT law bit for bit (whatever the unused fields hold); and the default law's
    argument list has none of the variant's uniforms."""
    assert not set(F.PURRLINE_UNIFORMS) & set(F.ARGUMENTS) and F.PURRLINE_ARGUMENTS == F.ARGUMENTS + F.PURRLINE_UNIFORMS
    assert F.OUTPUTS == F.OUTPUTS and not any("purrline" in k for k in F.RUNTIME_INPUTS)
    base = F.initial_columns(256, mix=1.0, shape="sdf_toy")
    default, variant = _Eager(256), _EagerPurrline(256)
    rng = np.random.default_rng(3)
    m = 120
    placed, _ = _placed(default, base, {i: (0.0, 0.0) for i in range(m)})
    placed["x"][:m], placed["y"][:m] = rng.uniform(-0.6, 0.6, m), rng.uniform(0.05, 1.5, m)
    placed["vx"][:m], placed["vy"][:m] = rng.normal(0, 1.0, m), rng.normal(0, 1.0, m)
    junk = dict(placed, **{name: np.float64(0.37) for name in F.PURRLINE_UNIFORMS})
    junk["og_on"] = np.float64(0.0)
    for k in range(F.MB_COUNT):
        junk[f"mb{k}_on"] = np.float64(0.0)
    a = _eager_run(default, placed, 20)
    state = {k: np.array(junk[k], dtype=np.float64) for k in F.STATE}
    for _ in range(20):
        out = dict(zip(F.OUTPUTS, variant(*[state[k] if k in state else junk[k] for k in F.PURRLINE_ARGUMENTS])))
        state = {k: out[k + "_next"] for k in F.STATE}
    assert all(np.array_equal(a[k], state[k]) for k in F.STATE)


def test_the_default_products_digest_ignores_the_purrline_regions():
    """The variant lives between ``# <purrline>`` markers; the default and wheel products' source text leaves them out (so they are the products
    they were), the variant's own digest keeps them."""
    text = B._sources()
    assert "# <purrline>" not in text and "make_law_purrline" not in text and "_PURRLINE" not in text
    assert B.purrline_digest("4k") != B.digest("4k") and B.digest("4k") == B.digest("4k", False)
    assert "make_law_purrline" in B._module_sources(False)


class _PL:
    """``_placed`` / ``_eager_run`` take the law's module for its name lists: the variant's argument list."""
    STATE, DIAGNOSTICS, OUTPUTS, ARGUMENTS = F.STATE, F.DIAGNOSTICS, F.OUTPUTS, F.PURRLINE_ARGUMENTS


def _purrline_eager(n=4, gravity=(0.0, -F.G)):
    cols = F.purrline_columns(n, active=4096)
    law = _EagerPurrline(n, 4096)
    cols["age"][:] = -1.0e9
    cols["grav_x"], cols["grav_y"] = np.float64(gravity[0]), np.float64(gravity[1])
    return law, cols


def _run_columns(law, cols, steps, each=None):
    state = {k: np.array(cols[k], dtype=np.float64) for k in F.STATE}
    out = {}
    track = []
    for step in range(steps):
        out = dict(zip(F.OUTPUTS, law(*[state[k] if k in state else cols[k] for k in F.PURRLINE_ARGUMENTS])))
        state = {k: out[k + "_next"] for k in F.STATE}
        track.append((state["x"][0], state["y"][0], state["vx"][0], state["vy"][0]))
        if each is not None:
            each(step, cols, state)
    return state, np.array(track), out


def test_a_grain_resting_on_an_occupied_cell_falls_through_when_the_cell_becomes_a_hole():
    mask = [1] * 64
    law, cols = _purrline_eager(gravity=(0.0, -4.0 * F.G))                   # (4 g: the fall is short; the contact law is the same)
    u, m = _purrline_world(mask)
    c = m["cell"]
    cols.update({k: np.float64(v) for k, v in u.items() if k.startswith(("og_", "mb"))})
    top = m["cy"] + 4.0 * c
    x0 = float(_board_to_fountain(m, 3.5, 0)[0])
    placed, probe = _placed(law, cols, {0: (x0, top + 0.05)}, _PL)
    radius = float(probe[0])
    # phase 1: it settles on the top face of the cell and stays there
    state, track, out = _run_columns(law, placed, 240)
    assert abs(track[-1, 1] - (top + radius)) < 0.25 * radius and abs(track[-1, 3]) < 0.05 and float(out["n_out"][0]) == 0
    # phase 2: the game empties the cell below it (the mask is a runtime input: no rebuild) AND the one under that
    hole = list(mask)
    hole[3], hole[8 + 3] = 0, 0
    placed.update({k: np.float64(v) for k, v in F.purrline_inputs({"rows": 8, "cols": 8, "cell": 1.0, "origin": [0.0, 0.0], "occupancy": hole, "falling": []}, m).items()})
    for k in F.STATE:
        placed[k] = np.array(state[k], dtype=np.float64)
    _, track2, out2 = _run_columns(law, placed, 330)
    assert track2[:, 1].min() < top - 1.5 * c                  # it fell through two rows of holes ...
    rest = top - 2.0 * c + radius                              # ... onto the face of the first solid cell below them (it bounces a little first)
    assert rest - 0.5 * radius < track2[-1, 1] < rest + 0.35 * c and track2[:, 1].min() > rest - radius
    assert abs(track2[-1, 0] - x0) < 0.5 * c and float(out2["n_nan"][0]) == 0


def test_a_moving_box_pushes_a_resting_grain_with_its_own_velocity_and_is_not_slowed():
    law, cols = _purrline_eager(gravity=(0.0, 0.0))                          # no gravity: the push alone
    v, half = 0.8, 0.1
    start = -0.5
    u, m = _purrline_world(None, [])
    cols.update({k: np.float64(x) for k, x in u.items() if k.startswith(("og_", "mb"))})
    y_mid = m["cy"] + 4.0 * m["cell"] + 0.6 * m["cell"]                      # in the headroom over the board
    cols.update({"mb0_on": np.float64(1.0), "mb0_cx": np.float64(start), "mb0_cy": np.float64(y_mid), "mb0_hw": np.float64(half),
                 "mb0_hh": np.float64(half), "mb0_rc": np.float64(0.02), "mb0_vx": np.float64(v), "mb0_vy": np.float64(0.0)})
    placed, probe = _placed(law, cols, {0: (0.0, float(y_mid))}, _PL)
    pose = []

    def drive(step, cols_, state):                    # POSITION-DRIVEN: the page moves the box; the law never does
        cols_["mb0_cx"] = np.float64(start + v * (step + 1) * F.DT)
        pose.append(float(cols_["mb0_cx"]))
    state, track, out = _run_columns(law, placed, 330, drive)
    assert track[:100, 2].max() < 1e-6                                       # before contact it is at rest
    assert abs(track[-1, 2] - v) < 0.12 * v and abs(track[-40:, 2].mean() - v) < 0.12 * v     # (the contact spring overshoots a little) it rides in front of the box
    assert track[-1, 0] > 0.15                                              # it was carried a good way
    assert abs(pose[-1] - (start + v * 330 * F.DT)) < 1e-9                  # the box is exactly where the page put it: the law holds no state to slow
    assert not any(name.startswith("mb") for name in F.STATE + F.OUTPUTS) and float(out["n_nan"][0]) == 0


def test_a_box_pressing_sand_onto_the_board_cannot_fire_it_out_the_imparted_speed_is_bounded():
    """A box drives down at 6 cells/s onto a grain resting on a solid cell (a squeeze: the box one way, the cell the other).  The grain is held between
    them by the saturating contacts and its speed stays within the contact's own saturation speed (omega x 6 radii) of the box; and a grain inside a
    cell that has just become solid leaves through its free face within a few steps, at a bounded speed, never downward through the occupied cell."""
    law, cols = _purrline_eager(gravity=(0.0, -F.G))
    mask = [1] * 64
    u, m = _purrline_world(mask)
    c = m["cell"]
    cols.update({k: np.float64(v) for k, v in u.items() if k.startswith(("og_", "mb"))})
    top = m["cy"] + 4.0 * c
    x0 = float(_board_to_fountain(m, 3.5, 0)[0])
    placed, probe = _placed(law, cols, {0: (x0, top + 0.012), 1: (x0 + 0.05, top + 0.012), 2: (x0, top + 0.1)}, _PL)
    radius = float(probe[0])
    vbox = 6.0 * c                                                           # 6 board cells per second
    y0 = top + 0.5 * c + 0.03
    placed.update({"mb0_on": np.float64(1.0), "mb0_cx": np.float64(x0), "mb0_cy": np.float64(y0), "mb0_hw": np.float64(0.5 * c), "mb0_hh": np.float64(0.5 * c),
                   "mb0_rc": np.float64(0.12 * c), "mb0_vx": np.float64(0.0), "mb0_vy": np.float64(-vbox)})
    peak = [0.0]

    def drive(step, cols_, state):
        cols_["mb0_cy"] = np.float64(max(y0 - vbox * (step + 1) * F.DT, top + 0.5 * c - 3.0 * radius))   # the box stops pressing 3 radii into the cell face's reach
        peak[0] = max(peak[0], float(np.hypot(state["vx"][:3], state["vy"][:3]).max()))
    cap = 150.0 * 6.0 * radius + vbox
    state, track, out = _run_columns(law, placed, 150, drive)
    assert float(out["n_out"][0]) == 0 and float(out["n_nan"][0]) == 0 and peak[0] <= cap
    d_in = F.grid_distance(dict(placed), state["x"][:3], state["y"][:3])[0]
    assert np.all(d_in > -0.5 * radius)                                      # the grains are out of the cells (within a half radius of their face)
    # a cell that has just become solid around a resting grain
    law2, cols2 = _purrline_eager(gravity=(0.0, -F.G))
    hole = [1] * 64
    hole[3 * 8 + 3] = 0
    hole[2 * 8 + 3] = 0                                                      # a two-cell hole (2,3),(3,3); the grain sits in the lower one ...
    u2, _ = _purrline_world(hole)
    cols2.update({k: np.float64(v) for k, v in u2.items() if k.startswith(("og_", "mb"))})
    xc, yc = (float(v) for v in _board_to_fountain(m, 3.5, 3.4))
    placed2, probe2 = _placed(law2, cols2, {0: (xc, yc)}, _PL)
    hole2 = [1] * 64
    hole2[2 * 8 + 3] = 0                                                     # ... and the lower one (3,3) turns solid under it: free face = the top, into (2,3)
    placed2.update({k: np.float64(v) for k, v in F.purrline_inputs({"rows": 8, "cols": 8, "cell": 1.0, "origin": [0.0, 0.0], "occupancy": hole2, "falling": []}, m).items()})
    _, track2, out2 = _run_columns(law2, placed2, 25)
    ytop_free = _board_to_fountain(m, 3.5, 3.0)[1]                           # the face between the two cells
    assert np.all(np.diff(track2[:8, 1]) > -1e-9) and track2[-1, 1] > float(ytop_free) - 0.5 * float(probe2[0])      # it only moves UP, out of the solid cell
    assert np.hypot(track2[:, 2], track2[:, 3]).max() <= 150.0 * 6.0 * float(probe2[0]) + 1e-6 and float(out2["n_out"][0]) == 0


def test_the_page_write_maps_the_board_into_the_chamber_with_y_flipped_and_the_lowest_items_first():
    spec = F.sdf_preset("sdf_purrline", F.chamber_basin("sdf_purrline", 4096))
    m = spec["map"]
    falling = [{"x": 2.5, "y": -3.0, "vx": 0.0, "vy": 12.0}, {"x": 5.5, "y": -1.0, "vx": 0.0, "vy": 20.0}] + [{"x": 0.5, "y": -9.0 - k, "vx": 0.0, "vy": 1.0} for k in range(6)]
    game = {"rows": 8, "cols": 8, "cell": 1.0, "origin": [0.0, 0.0], "occupancy": [1, 0] * 32, "falling": falling}
    w = F.purrline_inputs(game, m)
    assert w["mb0_on"] == 1.0 and w["mb0_cx"] == pytest.approx(m["cx"] + 1.5 * m["cell"], abs=1e-6)       # the lowest (y = -1) first; x 5.5 -> +1.5 cells
    assert w["mb0_cy"] == pytest.approx(m["cy"] + 5.0 * m["cell"], abs=1e-5)                                  # y = -1 is 5 cells ABOVE the board centre (4): up is +
    assert w["mb0_vy"] == pytest.approx(-20.0 * m["cell"], rel=1e-5) and w["mb0_vx"] == 0.0                   # falling (y down +) is velocity DOWN (-) in the chamber
    assert w["mb0_hw"] == pytest.approx(0.5 * m["cell"], rel=1e-6) and w["mb1_cx"] == pytest.approx(m["cx"] - 1.5 * m["cell"], abs=1e-6)
    assert sum(w[f"mb{k}_on"] for k in range(F.MB_COUNT)) == 6.0                                              # eight items, six boxes
    none = F.purrline_inputs({**game, "falling": []}, m)
    assert all(none[f"mb{k}_{f}"] == 0.0 for k in range(F.MB_COUNT) for f in F.MB_FIELDS)
    assert w["og_cell"] == pytest.approx(m["cell"], rel=1e-6) and set(w) == set(F.PURRLINE_UNIFORMS) <= set(F.PURRLINE_RUNTIME_INPUTS)


JS_PURRLINE = """
import fs from 'node:fs';
import assert from 'node:assert/strict';
import {pathToFileURL} from 'node:url';
const [dir] = process.argv.slice(2);
const {purrlineInputs} = await import(pathToFileURL(`${dir}/compute.js`).href);
const {game, map, boxes, expect} = JSON.parse(fs.readFileSync(`${dir}/case.json`, 'utf8'));
const got = purrlineInputs(game, map, boxes);
assert.deepEqual(Object.keys(got).sort(), Object.keys(expect).sort());
for (const k of Object.keys(expect)) assert.ok(Math.fround(got[k]) === Math.fround(expect[k]), `${k}: ${got[k]} vs ${expect[k]}`);
console.log('ok');
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="node runs the page's purrline sand write")
def test_the_pages_purrline_write_equals_pythons(tmp_path):
    """web/compute.js ``purrlineInputs`` (what the page writes to the variant's solids each batch) is fountain.py's ``purrline_inputs``."""
    m = F.sdf_preset("sdf_purrline", F.chamber_basin("sdf_purrline", 4096))["map"]
    rng = np.random.default_rng(2)
    game = {"rows": 8, "cols": 8, "cell": 1.0, "origin": [0.0, 0.0], "occupancy": [int(v) for v in rng.integers(0, 2, 64)],
            "falling": [{"id": f"{k}:0", "x": 0.5 + k % 8, "y": -1.0 - 1.3 * k, "vx": 0.0, "vy": 5.0 + k} for k in range(8)]}
    web = ROOT / "examples" / "meowdoku" / "web"
    for name in ("recording.js", "particle_styles.js", "noise_filter.js"):
        shutil.copyfile(web / name, tmp_path / name)
    shutil.copyfile(ROOT / "examples" / "mobile_reference_app" / "web" / "turing-wasm-shell.js", tmp_path / "turing-wasm-shell.js")
    (tmp_path / "case.json").write_text(json.dumps({"game": game, "map": m, "boxes": F.MB_COUNT, "expect": F.purrline_inputs(game, m)}), encoding="utf-8")
    assert _run_node(tmp_path, JS_PURRLINE, "compute.js").strip() == "ok"


def test_the_armed_queue_is_bounded_so_a_blocked_inlet_cannot_pile_ids_past_the_neighbour_walk():
    """Every id is due at once (age past every emission time) and the inlet passes none (a grain beside each slot would do; the
    simplest blocked inlet is one whose slots are all taken by the queue itself): only the ids the nominal schedule emits in
    ``QUEUE_STEPS`` steps may arm (take their nozzle slot and wait); the rest stay parked, invisible to the grid.  Unbounded, all
    1024 armed at the slots of a 4093-periodic hash (thousands per grid cell at 64k ids, far past ``k_run``): the walk was blind there
    (millions of dropped contacts) and ids were emitted INTO one another, the energy source of the toy chamber's violent inlet."""
    n = 1024
    columns = F.initial_columns(n, shape="sdf_toy")
    piece = F.make_piece(n)
    state = {k: np.zeros(n) for k in F.STATE}
    state["age"] = np.full(n, 100.0)                                              # every id is due
    produced = dict(zip(F.OUTPUTS, piece(*[state[k] if k in state else columns[k] for k in F.ARGUMENTS])))
    queue = max(1, int(n * F.QUEUE_STEPS * F.DT / F.EMIT_SPAN))
    armed = np.asarray(produced["vy_next"]) < F.ARMED * 0.5
    assert 0 < armed.sum() <= queue, (int(armed.sum()), queue)
    assert armed[:queue].all() and not armed[queue:].any()                       # the first ids go first
