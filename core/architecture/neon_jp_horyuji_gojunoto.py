"""Horyu-ji Five-Storey Pagoda (Goju-no-to, Nara, 607 CE): world's oldest surviving wooden
structure — stepped double stone podium, lower mokoshi aisle, five dramatically diminishing
Asuka-period storeys with entasis vermilion columns, carved kumo-hijiki cloud-scroll
brackets, hanging bronze corner wind-bells, continuous seismic-damping shinbashira heart
pillar, and towering nine-ringed patinated-bronze sorin spire.
"""
from __future__ import annotations

from math import cos, pi, sin, tau
import numpy as np

from .neon_jp_kigumi import (
    SIDES,
    balustrade_run,
    block,
    cylinder_y,
    ensure_outward,
    extrude_xy,
    extrude_zy,
    solid,
    sori_roof,
    taper_cylinder_y,
    translate,
    turn90,
)
from .kigumi import _U, _V, _W

# Reference Asuka kumo-hijiki cloud-scroll bracket station on Floor 2 south eave for tests & Panel 04 closeup
KUMO_STATION = (0.0, 10.60, -4.60)


def kumo_hijiki_bracket(
    x: float,
    y: float,
    z: float,
    side: int,
    scale: float = 1.0,
    axis: str = "z",
    role_daito: str = "masu",
    role_kumo: str = "vermilion",
    role_makito: str = "gold",
    role_arm: str = "hijiki",
):
    """Authentic Asuka-period Horyu-ji Kumo-hijiki (cloud-scroll stepped bracket) assembly.

    Consists of:
    - Large tapered capital bearing block (`daito`)
    - Lower transverse bracket arm (`hijiki`) with end `makito` blocks
    - Sculpted curved S-scroll `kumo-hijiki` cantilever arm projecting outward with stepped cloud volutes!
    - Upper bearing `makito` blocks carrying the cantilevered eave purlin!
    """
    s = scale
    parts = []
    # 1) Large capital block (daito) seated on the entasis column top
    parts.append((role_daito, block(-0.24 * s, 0.24 * s, y, y + 0.18 * s, -0.24 * s, 0.24 * s)))
    # 2) Lower transverse wall-parallel hijiki + twin end makito blocks
    parts.append((role_arm, block(-0.68 * s, 0.68 * s, y + 0.18 * s, y + 0.36 * s, -0.14 * s, 0.14 * s)))
    for end in SIDES:
        parts.append((role_makito, block(
            end * 0.54 * s - 0.12 * s, end * 0.54 * s + 0.12 * s,
            y + 0.36 * s, y + 0.48 * s, -0.14 * s, 0.14 * s,
        )))
    # 3) Iconic sculpted Asuka Kumo-hijiki cloud-scroll cantilever arm in local (Z, Y) extruded along X!
    # Local +Z * side is outward toward the deep eave.
    z_in = -side * 0.58 * s
    z_mid = side * 0.42 * s
    z_out = side * 1.12 * s
    # Undulating cloud-scroll stepped profile
    cloud_prof = [
        (z_in, y + 0.36 * s),
        (z_in, y + 0.58 * s),
        (side * 0.18 * s, y + 0.58 * s),
        (z_mid, y + 0.72 * s),
        (side * 0.78 * s, y + 0.72 * s),
        (z_out, y + 0.88 * s),
        (z_out, y + 0.66 * s),
        (side * 0.85 * s, y + 0.52 * s),
        (z_mid, y + 0.46 * s),
        (side * 0.12 * s, y + 0.36 * s),
    ]
    if side < 0:
        cloud_prof = list(reversed(cloud_prof))
    parts.append((role_kumo, extrude_zy(cloud_prof, -0.12 * s, 0.12 * s)))
    # 4) Outer cloud-tip makito block + middle makito block + inner bearing block
    for cz, cy_b in [(side * 0.96 * s, y + 0.88 * s), (side * 0.48 * s, y + 0.72 * s), (0.0, y + 0.58 * s)]:
        parts.append((role_makito, block(-0.15 * s, 0.15 * s, cy_b, cy_b + 0.14 * s, cz - 0.15 * s, cz + 0.15 * s)))
    # 5) Upper cantilevered transverse eave arm resting on outer cloud scroll
    parts.append((role_arm, block(-0.76 * s, 0.76 * s, y + 1.02 * s, y + 1.20 * s,
                                  side * 0.96 * s - 0.13 * s, side * 0.96 * s + 0.13 * s)))

    if axis == "z":
        yield from translate(parts, x, 0.0, z)
    else:
        yield from translate(turn90(parts, 3), x, 0.0, z)


def _podium_and_shinso():
    """Stepped double Nara granite podium (niju-kidan), four cardinal stairs, and subterranean shinso foundation stone."""
    # Broad temple gravel court
    yield "approach", block(-15.5, 15.5, -0.45, 0.0, -15.5, 15.5)
    # Lower podium tier
    yield "ishi", block(-9.2, 9.2, 0.0, 0.92, -9.2, 9.2)
    # Upper podium tier
    yield "sangi", block(-8.0, 8.0, 0.92, 1.80, -8.0, 8.0)
    # Sacred buried foundation stone (shinso) directly beneath the shinbashira heart pillar!
    yield "dais", cylinder_y(0.0, 0.0, -0.35, 0.55, 1.35, sections=12)

    # Four cardinal stone approach staircases
    for turn in range(4):
        stair = []
        for i in range(8):
            z = -9.2 - (8 - i) * 0.34
            stair.append(("approach", block(-1.75, 1.75, 0.0, 1.80 * (i + 1) / 8, z, z + 0.34)))
        for sx in SIDES:
            stair.append(("sangi", block(sx * 1.95 - 0.20, sx * 1.95 + 0.20, 0.0, 1.95, -11.9, -8.0)))
        yield from turn90(stair, turn)


def _pagoda_floor_deck(a: float, y: float, hole_r: float = 0.85):
    """Independent floor diaphragm framing a clear seismic isolation ring around the central shinbashira!"""
    # Four non-overlapping joist & plank quadrants leaving a square central clearance well around the heart pillar!
    for xa, xb, za, zb in [
        (-a, -hole_r, -a, a),
        (hole_r, a, -a, a),
        (-hole_r, hole_r, -a, -hole_r),
        (-hole_r, hole_r, hole_r, a),
    ]:
        yield "board", block(xa, xb, y - 0.12, y, za, zb)
    # Seismic perimeter collar beams framing the central shaft opening (with clear gap around shinbashira!)
    for s in SIDES:
        yield "beam", block(-a + 0.2, a - 0.2, y - 0.42, y - 0.12, s * hole_r - 0.14, s * hole_r + 0.14)
        yield "beam", block(s * hole_r - 0.14, s * hole_r + 0.14, y - 0.42, y - 0.12, -a + 0.2, a - 0.2)


def _pagoda_tiers_and_sorin():
    """Continuous shinbashira heart pillar, lower mokoshi aisle, five diminishing Asuka tiers, and 9-ringed bronze sorin spire."""
    # Colossal continuous earthquake-damping heart pillar (shinbashira) rising from shinso stone right into the spire!
    yield "shinbashira", taper_cylinder_y(0.0, 0.0, 0.55, 25.8, 0.54, 0.34, sections=16)

    # Lower protective lean-to aisle (Mokoshi) around Floor 1 (a = 6.7, y = 1.80..4.65)
    ma = 6.7
    xs_m = np.linspace(-ma, ma, 7)
    for u in xs_m:
        for s in SIDES:
            yield "vermilion", cylinder_y(u, s * ma, 1.80, 4.35, 0.16, sections=10)
            if abs(u) < ma - 0.1:
                yield "vermilion", cylinder_y(s * ma, u, 1.80, 4.35, 0.16, sections=10)
    for s in SIDES:
        yield "vermilion", block(-ma - 0.2, ma + 0.2, 4.35, 4.60, s * ma - 0.14, s * ma + 0.14)
        yield "vermilion", block(s * ma - 0.14, s * ma + 0.14, 4.35, 4.60, -ma - 0.2, ma + 0.2)
    yield from sori_roof(
        ma + 1.45, ma + 1.45, run=2.1, rise=1.15, y=4.60,
        rows=5, corner_lift=0.35, tile_density=3.6,
    )

    # Sacred Ground-Floor Inner Clay-Diorama Core Altar (Shumisan) wrapping the base of the shinbashira!
    yield "dais", block(-2.6, 2.6, 1.80, 3.10, -2.6, 2.6)
    for s in SIDES:
        yield "gold", taper_cylinder_y(0.0, s * 1.9, 3.10, 4.55, 0.42, 0.24, sections=10)
        yield "gold", taper_cylinder_y(s * 1.9, 0.0, 3.10, 4.55, 0.42, 0.24, sections=10)

    # Five dramatically diminishing Asuka storeys (famous 2:1 tapering ratio!)
    # (half_width, y_base, storey_h, eave_proj, roof_run, roof_rise, bracket_scale)
    tiers = [
        (5.40, 1.80, 5.20, 2.95, 3.85, 2.25, 0.96),   # Tier 1 (tall grand ground hall)
        (4.60, 7.00, 3.60, 2.65, 3.45, 2.05, 0.90),   # Tier 2
        (3.90, 10.60, 3.45, 2.40, 3.10, 1.88, 0.84),  # Tier 3
        (3.30, 14.05, 3.30, 2.15, 2.75, 1.72, 0.78),  # Tier 4
        (2.75, 17.35, 3.35, 2.05, 4.25, 3.45, 0.74),  # Tier 5 (deep soaring pyramidal crown roof!)
    ]

    for k, (a, y0, h, proj, run, rise, bscale) in enumerate(tiers):
        y1 = y0 + h
        if k > 0:
            yield from _pagoda_floor_deck(a, y0, hole_r=0.82 - 0.05 * k)
            # Iconic Asuka upper-storey crimson koran veranda balcony wrapping Tiers 2..5!
            ba = a + 0.52
            yield "board", block(-ba, ba, y0 - 0.12, y0, -ba, ba)
            yield from balustrade_run(-ba, -ba, ba, -ba, y0, height=0.78)
            yield from balustrade_run(-ba, ba, ba, ba, y0, height=0.78)
            yield from balustrade_run(-ba, -ba, -ba, ba, y0, height=0.78)
            yield from balustrade_run(ba, -ba, ba, ba, y0, height=0.78)

        # 3-bay per side grid of entasis-tapered vermilion cylindrical columns (maru-bashira!)
        coords = np.linspace(-a, a, 4)
        for u in coords:
            for s in SIDES:
                yield "vermilion", taper_cylinder_y(u, s * a, y0, y1 - 0.30, 0.24 - 0.015 * k, 0.19 - 0.012 * k, sections=12)
                if abs(u) < a - 0.1:
                    yield "vermilion", taper_cylinder_y(s * a, u, y0, y1 - 0.30, 0.24 - 0.015 * k, 0.19 - 0.012 * k, sections=12)
        # Four inner corner sanctuary columns framing the shinbashira
        ia = a * 0.48
        for sx in SIDES:
            for sz in SIDES:
                yield "hashira", cylinder_y(sx * ia, sz * ia, y0, y1 - 0.30, 0.18, sections=10)

        # Perimeter keta beams & white plaster walls with crimson doors/renji lattices
        for s in SIDES:
            yield "vermilion", block(-a - 0.20, a + 0.20, y1 - 0.30, y1, s * a - 0.16, s * a + 0.16)
            yield "vermilion", block(s * a - 0.16, s * a + 0.16, y1 - 0.30, y1, -a - 0.20, a + 0.20)
            for i, (u0, u1) in enumerate(zip(coords[:-1], coords[1:])):
                if i == 1:
                    # Central bay: dark vermilion carved sanctuary doors
                    yield "dark_wood", block(u0 + 0.22, u1 - 0.22, y0, y1 - 0.55, s * a - 0.09, s * a + 0.09)
                    yield "dark_wood", block(s * a - 0.09, s * a + 0.09, y0, y1 - 0.55, u0 + 0.22, u1 - 0.22)
                    yield "plaster", block(u0 + 0.22, u1 - 0.22, y1 - 0.55, y1 - 0.30, s * a - 0.08, s * a + 0.08)
                    yield "plaster", block(s * a - 0.08, s * a + 0.08, y1 - 0.55, y1 - 0.30, u0 + 0.22, u1 - 0.22)
                else:
                    # Flanking crisp white plaster panels + crimson lattice windows
                    yield "plaster", block(u0 + 0.22, u1 - 0.22, y0, y1 - 0.30, s * a - 0.08, s * a + 0.08)
                    yield "plaster", block(s * a - 0.08, s * a + 0.08, y0, y1 - 0.30, u0 + 0.22, u1 - 0.22)

        # Signature Asuka Kumo-hijiki cloud-scroll brackets along all four elevations!
        # Also include a center station at u = 0.0 for rich cornice rhythm and Panel 04 joinery closeup!
        b_stations = [float(u) for u in coords] + [0.0]
        for s in SIDES:
            for u in b_stations:
                yield from kumo_hijiki_bracket(u, y1, s * a, s, scale=bscale, axis="z")
                if abs(u) < a - 0.1:
                    yield from kumo_hijiki_bracket(s * a, y1, u, s, scale=bscale, axis="x")

        # Deep sweeping sori roof eaves + hanging bronze corner wind-bells (futaku) at all 4 corners!
        eave_y = y1 + 1.05 * bscale
        ra = a + proj
        if k < 4:
            yield from sori_roof(
                ra, ra, run=run, rise=rise, y=eave_y,
                rows=7, corner_lift=0.72 - 0.04 * k, tile_density=3.8,
            )
        else:
            # Top Tier 5: full pyramidal Hogyo roof converging cleanly right onto the bronze sorin dew basin!
            top_half = 0.65
            run_top = ra - top_half
            for turn in range(4):
                count = max(10, round(ra * 4.0))
                rows = 10
                for i in range(count):
                    u = 2.0 * (i + _U) / count - 1.0
                    for j in range(rows):
                        t = (j + _W) / rows
                        x = u * (ra - run_top * t)
                        z = -ra + run_top * t
                        hr = eave_y + rise * (0.44 * t + 0.56 * t * t) + 0.78 * (u ** 8) * ((1.0 - t) ** 2)
                        for _ in range(turn):
                            x, z = -z, x
                        yield "kawara", solid(np.column_stack((x, hr + 0.14 * _V, z)))
                        if j == 0:
                            yield "fascia", solid(np.column_stack((x, hr - 0.24 + 0.10 * _V, z)))
                        if i % 2 == 0:
                            v = (u - (2 * i + 1) / count + 1) * 0.28 + (2 * i + 1) / count - 1
                            ht = eave_y + rise * (0.44 * t + 0.56 * t * t) + 0.78 * (v ** 8) * ((1.0 - t) ** 2)
                            xx, zz = v * (ra - run_top * t), -ra + run_top * t
                            for _ in range(turn):
                                xx, zz = -zz, xx
                            yield "taruki", solid(np.column_stack((xx, ht - 0.16 + 0.15 * _V, zz)))

        # Hanging patinated bronze wind-bells (futaku) suspended under all 4 upturned eaves corners!
        for sx in SIDES:
            for sz in SIDES:
                bx, bz = sx * (ra - 0.22), sz * (ra - 0.22)
                by = eave_y + (0.72 - 0.04 * k) - 0.10
                yield "copper", taper_cylinder_y(bx, bz, by - 0.58, by - 0.12, 0.16, 0.10, sections=8)
                yield "gold", block(bx - 0.05, bx + 0.05, by - 0.78, by - 0.58, bz - 0.05, bz + 0.05)

    # --- TOWERING PATINATED BRONZE SORIN SPIRE (y = 25.0..35.4 m!) ---
    ys = 25.05
    # Square dew basin (roban), inverted bowl (fukubachi), & upturned lotus collar (ukebana)
    yield "copper", block(-0.92, 0.92, ys, ys + 0.55, -0.92, 0.92)
    yield "copper", taper_cylinder_y(0.0, 0.0, ys + 0.55, ys + 1.05, 0.78, 0.52, sections=14)
    yield "gold", taper_cylinder_y(0.0, 0.0, ys + 1.05, ys + 1.45, 0.48, 0.68, sections=14)
    # Central bronze spire mast (satsu)
    yield "copper", taper_cylinder_y(0.0, 0.0, ys + 1.45, ys + 9.85, 0.24, 0.12, sections=12)
    # Nine sacred rings (Kurin) stacked rhythmically up the mast!
    for r_idx in range(9):
        yr = ys + 1.75 + r_idx * 0.56
        rad = 0.62 - 0.025 * r_idx
        yield "copper", cylinder_y(0.0, 0.0, yr, yr + 0.18, rad, sections=16)
        yield "gold", cylinder_y(0.0, 0.0, yr + 0.18, yr + 0.24, rad * 0.78, sections=16)
    # Openwork filigree water-flame (Suien) projecting in 4 cardinal directions
    y_suien = ys + 7.15
    for turn in range(4):
        flame = [
            ("gold", block(0.16, 0.92, y_suien, y_suien + 0.18, -0.05, 0.05)),
            ("gold", block(0.22, 1.08, y_suien + 0.35, y_suien + 0.55, -0.05, 0.05)),
            ("gold", block(0.18, 0.85, y_suien + 0.72, y_suien + 0.92, -0.05, 0.05)),
            ("gold", block(0.75, 0.95, y_suien + 0.18, y_suien + 1.15, -0.05, 0.05)),
        ]
        yield from turn90(flame, turn)
    # Dragon wheel (Ryusha) & Sacred Flame Jewel (Hoju) crowning the spire at y = 35.6 m!
    yield "gold", taper_cylinder_y(0.0, 0.0, ys + 9.20, ys + 9.85, 0.42, 0.28, sections=12)
    yield "gold", taper_cylinder_y(0.0, 0.0, ys + 9.85, ys + 10.65, 0.32, 0.04, sections=12)


def members():
    """Yield all watertight solid members of Horyu-ji Five-Storey Pagoda (Goju-no-to)."""
    yield from _podium_and_shinso()
    yield from _pagoda_tiers_and_sorin()
