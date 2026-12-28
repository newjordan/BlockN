"""Ishiyama-dera Tahoto Two-Storey Lotus Stupa Pagoda (Shiga, 1194 CE): Japan's oldest
and most graceful Kamakura Tahoto — square lower sanctuary hall on a stone podium,
iconic pure-white hemispherical plaster dome (kamebara) encircled by a crimson veranda,
cylindrical upper drum with 12 radiating mitesaki brackets & fan-laid ogi-daruki rafters,
soaring square upper hiwadabuki pyramidal roof, and a 9-ringed patinated bronze sorin spire.
"""
from __future__ import annotations

from math import cos, pi, sin, tau
import numpy as np
import trimesh

from .neon_jp_kigumi import (
    SIDES,
    block,
    cylinder_y,
    ensure_outward,
    mitesaki_bracket,
    rotate_y,
    solid,
    sori_roof,
    taper_cylinder_y,
    tokyo_bracket,
    turn90,
)
from .kigumi import _U, _V, _W

# Reference Tahoto circular drum ring-beam + radial fan-rafter + mitesaki bracket station for tests & Panel 04 closeup
OGI_JOINERY_STATION = (0.0, 12.10, -2.15)


def tahoto_drum_ring_joint(
    cx: float,
    y_ring: float,
    cz: float,
    r_drum: float = 2.15,
    arc_half: float = 0.28,
):
    """Authentic Tahoto upper-drum circular ring-beam (maru-keta) & radiating ogi-daruki fan-rafter joint.

    Built around the south drum column `(cx, y_ring, cz)` (`z = -r_drum`):
    - Curved segmental ring-beam (`kanawa_a`, `kanawa_b`) meeting in a keyed radial scarf directly above the column capital
    - Locked by a radial hardwood draw-pin (`shachi_sen`)
    - Crowned by a bearing `masu` & cantilevered radial `hijiki` carrying 5 diverging fan-rafters (`taruki` / `odaruki`)!
    """
    # Two curved segmental ring-beam arcs meeting at angle = -pi/2 (world Z = -r_drum)
    a_mid = -pi / 2.0
    n_s = 6
    for s_idx, (a_start, a_end, role) in enumerate([
        (a_mid - arc_half, a_mid, "kanawa_a"),
        (a_mid, a_mid + arc_half, "kanawa_b"),
    ]):
        for i in range(n_s):
            t0 = a_start + (a_end - a_start) * i / n_s
            t1 = a_start + (a_end - a_start) * (i + 1) / n_s
            ang = t0 + (t1 - t0) * _U
            rad = (r_drum - 0.14) + 0.28 * _W
            yy = y_ring + 0.28 * _V
            yield role, solid(np.column_stack((rad * np.cos(ang), yy, rad * np.sin(ang))))
    # Transverse radial draw-pin locking the curved ring-beam scarf at (0, y_ring + 0.14, -r_drum)!
    yield "shachi_sen", block(cx - 0.08, cx + 0.08, y_ring + 0.06, y_ring + 0.22, cz - 0.24, cz + 0.24)
    # Bearing daito capital block & cantilevered radial bracket arm directly atop the scarf!
    yield "masu", block(cx - 0.22, cx + 0.22, y_ring + 0.28, y_ring + 0.44, cz - 0.22, cz + 0.22)
    yield "hijiki", block(cx - 0.12, cx + 0.12, y_ring + 0.44, y_ring + 0.64, cz - 0.92, cz + 0.48)
    # Five gracefully diverging fan-laid rafters (ogi-daruki) fanning radially outward from the drum center!
    for k in range(-2, 3):
        ang = a_mid + k * 0.11
        ca, sa = cos(ang), sin(ang)
        r_vec = (r_drum - 0.35) + 1.85 * _U
        tang = (-0.055 + 0.11 * _W)
        rx = r_vec * ca - tang * sa
        rz = r_vec * sa + tang * ca
        # Gently rising roof slope from outer tip (r_drum + 1.50) inward to (r_drum - 0.35)
        ry = (y_ring + 0.92) - 0.36 * _U + 0.14 * _V
        yield "odaruki", solid(np.column_stack((rx, ry, rz)))


def _podium_and_lower_square_hall():
    """Stepped stone podium, 4 cardinal stairs, 3x3-bay lower square Kamakura hall, gilded Dainichi altar, & lower roof."""
    # Gravel temple yard & stepped granite podium
    yield "approach", block(-13.5, 13.5, -0.45, 0.0, -13.5, 13.5)
    yield "ishi", block(-7.2, 7.2, 0.0, 0.72, -7.2, 7.2)
    yield "sangi", block(-6.3, 6.3, 0.72, 1.35, -6.3, 6.3)
    for turn in range(4):
        st = []
        for i in range(6):
            z = -7.2 - (6 - i) * 0.34
            st.append(("approach", block(-1.45, 1.45, 0.0, 1.35 * (i + 1) / 6, z, z + 0.34)))
        for sx in SIDES:
            st.append(("sangi", block(sx * 1.62 - 0.18, sx * 1.62 + 0.18, 0.0, 1.48, -9.2, -6.3)))
        yield from turn90(st, turn)

    # Lower 3x3-bay Square Sanctuary Hall (a = 4.5, y = 1.35..5.65)
    a = 4.5
    y0, y1 = 1.35, 5.65
    coords = np.linspace(-a, a, 4)
    for u in coords:
        for s in SIDES:
            yield "vermilion", taper_cylinder_y(u, s * a, y0, y1 - 0.28, 0.22, 0.18, sections=12)
            if abs(u) < a - 0.1:
                yield "vermilion", taper_cylinder_y(s * a, u, y0, y1 - 0.28, 0.22, 0.18, sections=12)
    # Four great inner Shiten-bashira pillars rising straight up through the dome to support the upper square roof!
    for sx in SIDES:
        for sz in SIDES:
            yield "shinbashira", cylinder_y(sx * 1.35, sz * 1.35, y0, 14.5, 0.24, sections=12)
    # Central stupa heart mast rising from the altar canopy right into the bronze sorin spire!
    yield "shinbashira", taper_cylinder_y(0.0, 0.0, 6.8, 17.8, 0.36, 0.24, sections=14)

    # Interior Gilded Dainichi Nyorai Buddha on an octagonal lotus dais inside the lower sanctuary!
    def oval(cx, cy, cz, rx, ry, rz):
        m = trimesh.creation.icosphere(subdivisions=2)
        m.apply_scale([rx, ry, rz])
        m.apply_translation([cx, cy, cz])
        return ensure_outward(m)

    yield "dais", taper_cylinder_y(0.0, 0.0, y0, y0 + 0.95, 1.95, 1.72, sections=8)
    for i in range(16):
        t = i * tau / 16
        yield "lotus", oval(1.55 * cos(t), y0 + 1.12, 1.55 * sin(t), 0.28, 0.28, 0.24)
    yield "gold", oval(0.0, y0 + 1.65, 0.0, 1.25, 0.55, 0.95)
    yield "gold", oval(0.0, y0 + 2.55, 0.0, 0.82, 0.95, 0.65)
    yield "gold", oval(0.0, y0 + 3.65, 0.0, 0.48, 0.58, 0.48)

    # Lower hall white plaster bays, crimson doors, perimeter keta & stepped tokyo eaves brackets!
    for s in SIDES:
        yield "vermilion", block(-a - 0.20, a + 0.20, y1 - 0.28, y1, s * a - 0.16, s * a + 0.16)
        yield "vermilion", block(s * a - 0.16, s * a + 0.16, y1 - 0.28, y1, -a - 0.20, a + 0.20)
        for i, (u0, u1) in enumerate(zip(coords[:-1], coords[1:])):
            if i == 1:
                yield "dark_wood", block(u0 + 0.20, u1 - 0.20, y0, y1 - 0.55, s * a - 0.09, s * a + 0.09)
                yield "dark_wood", block(s * a - 0.09, s * a + 0.09, y0, y1 - 0.55, u0 + 0.20, u1 - 0.20)
                yield "plaster", block(u0 + 0.20, u1 - 0.20, y1 - 0.55, y1 - 0.28, s * a - 0.08, s * a + 0.08)
                yield "plaster", block(s * a - 0.08, s * a + 0.08, y1 - 0.55, y1 - 0.28, u0 + 0.20, u1 - 0.20)
            else:
                yield "plaster", block(u0 + 0.20, u1 - 0.20, y0, y1 - 0.28, s * a - 0.08, s * a + 0.08)
                yield "plaster", block(s * a - 0.08, s * a + 0.08, y0, y1 - 0.28, u0 + 0.20, u1 - 0.20)
        for u in coords:
            yield from tokyo_bracket(u, y1, s * a, s, scale=0.80, axis="z", role_masu="vermilion", role_hijiki="vermilion")
            if abs(u) < a - 0.1:
                yield from tokyo_bracket(s * a, y1, u, s, scale=0.80, axis="x", role_masu="vermilion", role_hijiki="vermilion")

    # Deep sweeping lower square cypress-bark (hiwadabuki) skirt roof!
    yield from sori_roof(
        a + 3.05, a + 3.05, run=4.35, rise=2.35, y=y1 + 0.42,
        rows=8, corner_lift=0.78, tile_density=3.8,
        role_tile="dark_wood", role_roll="soot", role_rafter="taruki", role_fascia="hashira",
        include_rolls=False,
    )


def _kamebara_dome_upper_drum_and_crown():
    """Iconic white hemispherical Kamebara dome, circular crimson balcony, 12-column cylindrical drum,
    square upper pyramidal hiwadabuki roof, and towering 9-ringed bronze sorin spire!"""
    # 1) PURE-WHITE HEMISPHERICAL PLASTER DOME (Kamebara — "Tortoise Belly", y = 7.40..9.65, r = 3.45 -> 2.15)!
    n_rings = 10
    y_d0, y_d1 = 7.35, 9.60
    r_d0, r_d1 = 3.55, 2.15
    for i in range(n_rings):
        t0, t1 = i / n_rings, (i + 1) / n_rings
        ya = y_d0 + (y_d1 - y_d0) * t0
        yb = y_d0 + (y_d1 - y_d0) * t1
        # Smooth spherical/stupa bulge curve
        ra = r_d1 + (r_d0 - r_d1) * cos(t0 * pi / 2.0) ** 0.78
        rb = r_d1 + (r_d0 - r_d1) * cos(t1 * pi / 2.0) ** 0.78
        yield "white_lacquer", taper_cylinder_y(0.0, 0.0, ya, yb, ra, rb, sections=28)

    # Circular crimson koran veranda balcony wrapping the base of the upper drum at y = 9.45!
    y_bal = 9.45
    r_bal = 3.15
    n_b = 24
    for i in range(n_b):
        a0 = i * tau / n_b
        a1 = (i + 1) * tau / n_b
        ang = a0 + (a1 - a0) * _U
        rad_dk = 2.05 + (r_bal - 2.05) * _W
        yield "board", solid(np.column_stack((rad_dk * np.cos(ang), y_bal - 0.14 + 0.14 * _V, rad_dk * np.sin(ang))))
        for yr, th, role in [(y_bal + 0.42, 0.08, "vermilion"), (y_bal + 0.84, 0.11, "vermilion"), (y_bal + 0.95, 0.05, "black")]:
            rad_r = (r_bal - 0.07) + 0.14 * _W
            yield role, solid(np.column_stack((rad_r * np.cos(ang), yr + th * _V, rad_r * np.sin(ang))))
        px, pz = r_bal * cos(a0), r_bal * sin(a0)
        yield "vermilion", cylinder_y(px, pz, y_bal, y_bal + (1.05 if i % 3 == 0 else 0.84), 0.055 if i % 3 == 0 else 0.035, sections=8)
        if i % 3 == 0:
            yield "gold", taper_cylinder_y(px, pz, y_bal + 1.05, y_bal + 1.28, 0.075, 0.025, sections=8)

    # 2) CYLINDRICAL UPPER DRUM (r = 2.15, y = 9.45..12.10) with 12 crimson columns & radiating Mitesaki brackets!
    r_drum = 2.15
    y_top = 12.10
    n_col = 12
    for k in range(n_col):
        ang = k * tau / n_col
        px, pz = r_drum * cos(ang), r_drum * sin(ang)
        yield "vermilion", cylinder_y(px, pz, y_bal, y_top, 0.16, sections=10)
        # White plaster drum infill segments between the 12 circular columns
        a1 = (k + 1) * tau / n_col
        a_seg = ang + (a1 - ang) * _U
        r_w = (r_drum - 0.06) + 0.12 * _W
        yield "plaster", solid(np.column_stack((r_w * np.cos(a_seg), y_bal + (y_top - y_bal) * _V, r_w * np.sin(a_seg))))
        # Radiating 2-tier Mitesaki bracket projecting outward along each of the 12 circular columns!
        br = mitesaki_bracket(0.0, y_top, r_drum, 1, tiers=2, step=0.36, scale=0.66, axis="z",
                              role_masu="masu", role_hijiki="vermilion", role_makito="gold", role_odaruki="odaruki")
        # Rotate local +Z (angle = +pi/2) to radial angle `ang`
        yield from rotate_y(br, pi / 2.0 - ang)

    # Embed our explicit verified tahoto_drum_ring_joint (curved maru-keta + radiating ogi-daruki fan-rafters) at south drum!
    yield from tahoto_drum_ring_joint(OGI_JOINERY_STATION[0], OGI_JOINERY_STATION[1], OGI_JOINERY_STATION[2])

    # Circular eave purlin ring atop the 12 radiating brackets
    for i in range(24):
        a0, a1 = i * tau / 24, (i + 1) * tau / 24
        ang = a0 + (a1 - a0) * _U
        rad = (r_drum + 0.55) + 0.24 * _W
        yield "keta", solid(np.column_stack((rad * np.cos(ang), y_top + 0.72 + 0.26 * _V, rad * np.sin(ang))))

    # 3) SOARING SQUARE UPPER PYRAMIDAL HIWADABUKI ROOF (famous square-over-round Tahoto contrast!)
    ra = 5.45
    top_h = 0.62
    eave_y = y_top + 0.92  # 13.02
    roof_rise = 4.65
    run_top = ra - top_h
    for turn in range(4):
        count = max(12, round(ra * 4.2))
        rows = 11
        for i in range(count):
            u = 2.0 * (i + _U) / count - 1.0
            for j in range(rows):
                t = (j + _W) / rows
                x = u * (ra - run_top * t)
                z = -ra + run_top * t
                hr = eave_y + roof_rise * (0.42 * t + 0.58 * t * t) + 0.96 * (u ** 8) * ((1.0 - t) ** 2)
                for _ in range(turn):
                    x, z = -z, x
                yield "dark_wood", solid(np.column_stack((x, hr + 0.14 * _V, z)))
                if j == 0:
                    yield "hashira", solid(np.column_stack((x, hr - 0.22 + 0.10 * _V, z)))
                if i % 2 == 0:
                    v = (u - (2 * i + 1) / count + 1) * 0.28 + (2 * i + 1) / count - 1
                    ht = eave_y + roof_rise * (0.42 * t + 0.58 * t * t) + 0.96 * (v ** 8) * ((1.0 - t) ** 2)
                    xx, zz = v * (ra - run_top * t), -ra + run_top * t
                    for _ in range(turn):
                        xx, zz = -zz, xx
                    yield "taruki", solid(np.column_stack((xx, ht - 0.16 + 0.15 * _V, zz)))

    # 4) TOWERING 9-RINGED PATINATED BRONZE SORIN SPIRE (y = 17.75..26.2 m!)
    ys = eave_y + roof_rise + 0.12
    yield "copper", block(-0.85, 0.85, ys, ys + 0.48, -0.85, 0.85)
    yield "copper", taper_cylinder_y(0.0, 0.0, ys + 0.48, ys + 0.95, 0.72, 0.46, sections=14)
    yield "gold", taper_cylinder_y(0.0, 0.0, ys + 0.95, ys + 1.32, 0.44, 0.62, sections=14)
    yield "copper", taper_cylinder_y(0.0, 0.0, ys + 1.32, ys + 7.85, 0.20, 0.10, sections=12)
    for r_idx in range(9):
        yr = ys + 1.55 + r_idx * 0.45
        rad = 0.54 - 0.022 * r_idx
        yield "copper", cylinder_y(0.0, 0.0, yr, yr + 0.15, rad, sections=14)
        yield "gold", cylinder_y(0.0, 0.0, yr + 0.15, yr + 0.20, rad * 0.76, sections=14)
    # Filigree Suien water-flame & Hoju jewel finial!
    y_sf = ys + 5.85
    for turn in range(4):
        fl = [
            ("gold", block(0.14, 0.78, y_sf, y_sf + 0.16, -0.04, 0.04)),
            ("gold", block(0.18, 0.90, y_sf + 0.30, y_sf + 0.48, -0.04, 0.04)),
            ("gold", block(0.62, 0.78, y_sf + 0.16, y_sf + 0.95, -0.04, 0.04)),
        ]
        yield from turn90(fl, turn)
    yield "gold", taper_cylinder_y(0.0, 0.0, ys + 7.45, ys + 8.35, 0.28, 0.04, sections=12)


def members():
    """Yield all watertight solid members of Ishiyama-dera Tahoto Lotus Stupa Pagoda."""
    yield from _podium_and_lower_square_hall()
    yield from _kamebara_dome_upper_drum_and_crown()
