"""Shirakawa-go Gassho-zukuri Mountain Farmhouse (Wada-ke, Gifu): iconic 4-storey
60-degree thick layered reed-thatch alpine lodge built without nails — monumental
smoked-timber Gassho ('praying hands') A-frame trusses, curved chona-bari tie beams,
3 nested silkworm attic lofts, glowing sunken irori hearth, tiered gable shoji windows,
stone-lined mountain irrigation stream, and a sculpted wooden waterwheel (suisha).
"""
from __future__ import annotations

from math import cos, pi, sin, tau
import numpy as np

from .neon_jp_kigumi import (
    SIDES,
    block,
    cylinder_y,
    ensure_outward,
    extrude_xy,
    solid,
    taper_cylinder_y,
)
from .kigumi import _U, _V, _W

# Reference Gassho A-Frame Apex & Collar-Tie Interlock station for tests & Panel 04 closeup
GASSHO_APEX_STATION = (0.0, 13.6, 0.0)


def gassho_apex_truss_joint(
    cx: float,
    y_apex: float,
    cz: float,
    arm_down: float = 3.2,
    arm_over: float = 0.72,
    slope_x: float = 0.56,
    thick_z: float = 0.30,
    bar_w: float = 0.32,
):
    """Authentic Shirakawa-go Gassho ('praying hands') A-frame apex half-lap + ridge pole + collar tie + neso lashings.

    Two steep inclined pine rafters (`kanawa_a`, `kanawa_b`) cross in complementary Z-half-lap
    cheeks (`[cz-t/2, cz]` and `[cz, cz+t/2]`) directly cradling the heavy ridge pole (`spine`)
    above and stabilized below by a double-notched horizontal collar beam (`nuki`) & twisted
    `neso` hazel lashing collars (`kusabi`)!
    """
    ht = thick_z / 2.0
    hw = bar_w / 2.0
    norm = (1.0 + slope_x * slope_x) ** 0.5
    for s, z0, z1, role in [
        (1, cz - ht, cz, "kanawa_a"),
        (-1, cz, cz + ht, "kanawa_b"),
    ]:
        x0, y0 = cx - s * slope_x * arm_down, y_apex - arm_down
        x1, y1 = cx + s * slope_x * arm_over, y_apex + arm_over
        nx, ny = -1.0 / norm * hw, s * slope_x / norm * hw
        prof = [(x0 - nx, y0 - ny), (x0 + nx, y0 + ny), (x1 + nx, y1 + ny), (x1 - nx, y1 - ny)]
        yield role, extrude_xy(prof, z0, z1)

    # Ridge pole (munagi) cradled squarely in the upper V-fork of the praying-hands rafters!
    yield "spine", block(cx - 0.18, cx + 0.18, y_apex + 0.24, y_apex + 0.62, cz - 1.15, cz + 1.15)
    # Transverse collar tie beam (yanaka) clamped across both rafters at y = y_apex - 1.75
    y_col = y_apex - 1.75
    col_half_x = slope_x * 1.75 + 0.55
    yield "nuki", block(cx - col_half_x, cx + col_half_x, y_col - 0.15, y_col + 0.15, cz - ht - 0.16, cz - ht)
    # Three authentic Neso (witch-hazel vine) lashing collars binding apex crossing & collar-rafter seats!
    yield "kusabi", block(cx - 0.24, cx + 0.24, y_apex - 0.22, y_apex + 0.22, cz - ht - 0.10, cz + ht + 0.10)
    for sx in SIDES:
        lx = cx + sx * (slope_x * 1.75)
        yield "kusabi", block(lx - 0.18, lx + 0.18, y_col - 0.22, y_col + 0.22, cz - ht - 0.22, cz + ht + 0.08)


def _site_stream_and_waterwheel():
    """Alpine cobblestone terrace, stone-lined mountain irrigation channel (yosui), & wooden waterwheel (suisha)."""
    # Broad mossy mountain village ground pad
    yield "moss", block(-15.5, 16.5, -0.45, 0.0, -15.5, 15.5)
    # Dressed gravel & stone foundation pad directly beneath Wada-ke farmhouse
    yield "flagstone", block(-8.2, 8.2, -0.35, 0.25, -11.8, 11.8)
    # Stone-lined mountain irrigation stream channel running along the east flank (x in [8.8, 11.4])!
    yield "water", block(8.8, 11.4, -0.45, -0.05, -15.5, 15.5)
    for sx in (8.6, 11.6):
        yield "ishi", block(sx - 0.28, sx + 0.28, -0.45, 0.35, -15.5, 15.5)
    # Timber footbridge crossing the irrigation stream to the east entrance
    yield "sleeper", block(8.2, 12.0, 0.22, 0.38, -5.2, -4.9)
    yield "sleeper", block(8.2, 12.0, 0.22, 0.38, -2.5, -2.2)
    for i in range(10):
        x0 = 8.3 + i * 0.36
        yield "walk", block(x0, x0 + 0.32, 0.38, 0.48, -5.3, -2.1)

    # Sculpted Wooden Mountain Waterwheel (Suisha) spinning in the irrigation channel at (9.6, 1.55, 4.2)!
    wx, wy, wz = 9.5, 1.55, 4.2
    rad = 1.65
    # Heavy stone wheel-axle mount & timber shaft
    yield "ishi", block(7.9, 8.8, 0.0, 1.75, wz - 0.42, wz + 0.42)
    yield "ishi", block(10.2, 11.0, -0.40, 1.75, wz - 0.36, wz + 0.36)
    yield "hashira", block(8.2, 10.7, wy - 0.15, wy + 0.15, wz - 0.15, wz + 0.15)
    # 12 radial spokes, dual rim rings, & wooden splash paddles!
    n_sp = 12
    for i in range(n_sp):
        a0 = i * tau / n_sp
        a1 = (i + 1) * tau / n_sp
        c0, s0 = cos(a0), sin(a0)
        c1, s1 = cos(a1), sin(a1)
        # Spoke radiating from hub to rim in YZ plane!
        prof_sp = [
            (wz - 0.06 * s0, wy + 0.06 * c0),
            (wz + 0.06 * s0, wy - 0.06 * c0),
            (wz + rad * c0 + 0.05 * s0, wy + rad * s0 - 0.05 * c0),
            (wz + rad * c0 - 0.05 * s0, wy + rad * s0 + 0.05 * c0),
        ]
        m_sp = extrude_xy(prof_sp, wx - 0.06, wx + 0.06)
        v = m_sp.vertices.copy()
        m_sp.vertices = np.column_stack((v[:, 2], v[:, 1], v[:, 0]))
        yield "hashira", ensure_outward(m_sp)
        # Outer wooden rim segment (twin rims at wx ± 0.28)
        for dx_r in (-0.28, 0.28):
            r_in, r_out = rad - 0.18, rad
            prof_rm = [
                (wz + r_in * c0, wy + r_in * s0),
                (wz + r_out * c0, wy + r_out * s0),
                (wz + r_out * c1, wy + r_out * s1),
                (wz + r_in * c1, wy + r_in * s1),
            ]
            mr = extrude_xy(prof_rm, wx + dx_r - 0.05, wx + dx_r + 0.05)
            vr = mr.vertices.copy()
            mr.vertices = np.column_stack((vr[:, 2], vr[:, 1], vr[:, 0]))
            yield "dark_wood", ensure_outward(mr)
        # Water scoop paddle blade spanning between the twin rims!
        px0, py0 = wz + (rad - 0.14) * c0, wy + (rad - 0.14) * s0
        px1, py1 = wz + (rad + 0.22) * c0, wy + (rad + 0.22) * s0
        prof_p = [
            (px0 - 0.04 * s0, py0 + 0.04 * c0),
            (px0 + 0.04 * s0, py0 - 0.04 * c0),
            (px1 + 0.04 * s0, py1 - 0.04 * c0),
            (px1 - 0.04 * s0, py1 + 0.04 * c0),
        ]
        mp = extrude_xy(prof_p, wx - 0.30, wx + 0.30)
        vp = mp.vertices.copy()
        mp.vertices = np.column_stack((vp[:, 2], vp[:, 1], vp[:, 0]))
        yield "board", ensure_outward(mp)


def _wada_ke_farmhouse():
    """Monumental 4-storey Shirakawa-go Gassho-zukuri farmhouse with 60-degree layered thatch & smoked timber lofts."""
    a, b = 5.8, 9.6       # Ground footprint: 11.6 m wide (X) x 19.2 m long (Z)
    y0 = 0.45
    y1 = 3.55             # Ground floor eaves height

    # River-boulder foundation stones (soseki) & heavy ground timber sill beams (dodai)
    xs_g = np.linspace(-a, a, 5)
    zs_g = np.linspace(-b, b, 7)
    for x in xs_g:
        for z in zs_g:
            if abs(x) == a or abs(z) == b or (abs(x) < 3.5 and abs(z) < 7.0):
                yield "ishi", block(x - 0.32, x + 0.32, 0.15, y0 + 0.05, z - 0.32, z + 0.32)
                yield "dark_wood", block(x - 0.15, x + 0.15, y0 + 0.05, y1 - 0.30, z - 0.15, z + 0.15)
    # Perimeter ground sills & eaves top-plates (keta)
    for z in zs_g:
        yield "beam", block(-a - 0.2, a + 0.2, y1 - 0.34, y1, z - 0.18, z + 0.18)
        # Signature massive bowed mountain-pine Chona-bari knee-beams bridging across X at y = 3.0..3.4!
        for sx in SIDES:
            yield "sleeper", block(sx * (a - 1.6) - 1.6, sx * (a - 1.6) + 1.6, y1 - 0.56, y1 - 0.26, z - 0.15, z + 0.15)
    for sx in SIDES:
        yield "keta", block(sx * a - 0.18, sx * a + 0.18, y1 - 0.34, y1, -b - 0.2, b + 0.2)

    # Ground floor tatami & plank deck + GLOWING SUNKEN IRORI HEARTH right in the center!
    for xa, xb, za, zb in [
        (-a, -1.2, -b, b), (1.2, a, -b, b), (-1.2, 1.2, -b, -1.2), (-1.2, 1.2, 1.2, b),
    ]:
        yield "tatami", block(xa, xb, y0, y0 + 0.14, za, zb)
    # Sunken Irori charcoal hearth pit with dark oak curb, glowing vermilion embers, & suspended pot hook!
    yield "ishi", block(-1.2, 1.2, 0.15, y0 + 0.02, -1.2, 1.2)
    yield "vermilion", block(-0.62, 0.62, y0 + 0.02, y0 + 0.16, -0.62, 0.62)  # glowing embers
    yield "gold", block(-0.26, 0.26, y0 + 0.16, y0 + 0.28, -0.26, 0.26)       # hearth flame
    yield "dark_wood", block(-0.05, 0.05, y0 + 0.85, y1 - 0.20, -0.05, 0.05)  # jizai-kagi hanging rod
    yield "black", cylinder_y(0.0, 0.0, y0 + 0.45, y0 + 0.90, 0.32, sections=10)  # iron tetsubin kettle!

    # Ground-floor walls: crisp white plaster + dark timber framing + sliding warm shoji screens!
    for sz in SIDES:
        z = sz * b
        for i, (x0, x1) in enumerate(zip(xs_g[:-1], xs_g[1:])):
            yield "dark_wood", block(x0 + 0.15, x1 - 0.15, y0, y0 + 0.85, z - 0.10, z + 0.10)
            if i in (1, 2):
                yield "shoji", block(x0 + 0.18, x1 - 0.18, y0 + 0.85, y1 - 0.65, z - 0.05, z + 0.05)
            else:
                yield "plaster", block(x0 + 0.15, x1 - 0.15, y0 + 0.85, y1 - 0.65, z - 0.09, z + 0.09)
            yield "plaster", block(x0 + 0.15, x1 - 0.15, y1 - 0.65, y1 - 0.34, z - 0.09, z + 0.09)
    for sx in SIDES:
        x = sx * a
        for i, (z0, z1) in enumerate(zip(zs_g[:-1], zs_g[1:])):
            if sx > 0 and i in (1, 2):
                # East entrance shoji veranda opening onto the stream footbridge!
                yield "shoji", block(x - 0.05, x + 0.05, y0 + 0.15, y1 - 0.65, z0 + 0.18, z1 - 0.18)
                yield "plaster", block(x - 0.09, x + 0.09, y1 - 0.65, y1 - 0.34, z0 + 0.15, z1 - 0.15)
            else:
                yield "dark_wood", block(x - 0.10, x + 0.10, y0, y0 + 1.05, z0 + 0.15, z1 - 0.15)
                yield "shoji", block(x - 0.05, x + 0.05, y0 + 1.05, y1 - 0.85, z0 + 0.20, z1 - 0.20)
                yield "plaster", block(x - 0.09, x + 0.09, y1 - 0.85, y1 - 0.34, z0 + 0.15, z1 - 0.15)

    # --- MONUMENTAL 60-DEGREE GASSHO ('PRAYING HANDS') A-FRAME TIMBER ATTIC & 3 SILKWORM LOFTS! ---
    # Roof rises from eave at (|x| = 6.6, y = 3.0) up to towering apex at (x = 0, y = 14.3) -> slope ~ 60 deg!
    roof_half_x = 6.65
    roof_half_z = b + 1.45  # 11.05
    y_eave_thatch = 2.95
    y_apex = 14.15
    slope_x = roof_half_x / (y_apex - y_eave_thatch)  # ~0.594 (~59.3 deg!)

    # 1) Seven monumental full-height smoked-timber Gassho A-frame truss pairs along Z!
    for z in zs_g:
        if abs(z) < 0.05:
            # Central truss apex uses the explicit verified gassho_apex_truss_joint for Panel 04 closeup!
            yield from gassho_apex_truss_joint(GASSHO_APEX_STATION[0], GASSHO_APEX_STATION[1], GASSHO_APEX_STATION[2],
                                               arm_down=3.2, arm_over=0.72, slope_x=slope_x)
            # Lower continuation legs of the central Gassho A-frame down to y1 = 3.55
            for s in SIDES:
                x0, y_lo = s * (a - 0.2), y1
                x1, y_hi = s * (slope_x * 3.2), GASSHO_APEX_STATION[1] - 3.2
                prof = [(x0 - 0.16, y_lo), (x0 + 0.16, y_lo), (x1 + 0.15, y_hi), (x1 - 0.15, y_hi)]
                yield "truss", extrude_xy(prof, z - 0.13, z + 0.13)
        else:
            for s in SIDES:
                x0, y_lo = s * (a - 0.15), y1 - 0.10
                x1, y_hi = -s * 0.35, y_apex + 0.35
                prof = [(x0 - 0.16, y_lo), (x0 + 0.16, y_lo), (x1 + 0.14, y_hi), (x1 - 0.14, y_hi)]
                yield "truss", extrude_xy(prof, z - 0.13, z + 0.13)
            # Horizontal tie beams at all 3 silkworm attic floor levels (y = 3.55, 6.75, 9.95)
            for yl in (6.75, 9.95):
                hw_l = max(0.8, (y_apex - yl) * slope_x - 0.15)
                yield "beam", block(-hw_l, hw_l, yl - 0.24, yl, z - 0.13, z + 0.13)
    # Continuous longitudinal smoked-timber purlins (yanaka) & main ridge pole (munagi)!
    yield "spine", block(-0.18, 0.18, y_apex - 0.10, y_apex + 0.30, -roof_half_z, roof_half_z)
    for yl in (5.2, 7.6, 10.0, 12.2):
        xp = (y_apex - yl) * slope_x
        for sx in SIDES:
            yield "keta", block(sx * xp - 0.12, sx * xp + 0.12, yl - 0.12, yl + 0.12, -roof_half_z + 0.2, roof_half_z - 0.2)

    # 2) Three nested slatted silkworm attic floor decks (y = 3.55, 6.75, 9.95) & steep wooden loft ladders!
    for idx, yl in enumerate((3.55, 6.75, 9.95)):
        hw_l = max(1.2, (y_apex - yl) * slope_x - 0.65)
        n_slats = max(8, round(hw_l * 2.8))
        xs_s = np.linspace(-hw_l, hw_l, n_slats + 1)
        for xa, xb in zip(xs_s[:-1], xs_s[1:]):
            yield "board", block(xa, xb - 0.03, yl, yl + 0.10, -b + 0.3, b - 0.3)
        # Steep wooden loft ladder climbing from floor below up to this silkworm level!
        y_from = y0 + 0.15 if idx == 0 else (3.55 if idx == 1 else 6.75)
        lx = -0.8 if idx % 2 == 0 else 0.8
        for step in range(9):
            yt = y_from + (yl - y_from) * (step + 0.5) / 9
            zt = -3.8 + step * 0.22
            yield "tread", block(lx - 0.38, lx + 0.38, yt, yt + 0.08, zt - 0.10, zt + 0.10)

    # 3) Iconic Multi-Tier Triangular Gable Ends (South z = -b & North z = +b) with Stacked Lattice Silkworm Windows!
    for sz in SIDES:
        z = sz * b
        # Three stacked gable floor bands fitting tightly inside the 60-degree A-frame triangle!
        for y_lo, y_hi in ((3.55, 6.75), (6.75, 9.95), (9.95, 13.6)):
            w_lo = max(0.4, (y_apex - y_lo) * slope_x - 0.35)
            w_hi = max(0.2, (y_apex - y_hi) * slope_x - 0.35)
            # Outer trapezoidal dark smoked-board spandrels + central shoji/koshi silkworm window!
            win_w = min(w_hi * 0.72, 2.2)
            # Left & right timber spandrels
            for sx in SIDES:
                p_sp = [
                    (sx * win_w, y_lo),
                    (sx * w_lo, y_lo),
                    (sx * w_hi, y_hi),
                    (sx * win_w, y_hi),
                ]
                if sx < 0:
                    p_sp = list(reversed(p_sp))
                yield "dark_wood", extrude_xy(p_sp, z - 0.10, z + 0.10)
            # Central warm bright shoji window with vertical cedar lattice bars (koshi-mado)!
            if win_w > 0.35 and y_hi - y_lo > 1.5:
                yield "shoji", block(-win_w, win_w, y_lo + 0.35, y_hi - 0.45, z - 0.05, z + 0.05)
                yield "dark_wood", block(-win_w, win_w, y_lo, y_lo + 0.35, z - 0.10, z + 0.10)
                yield "dark_wood", block(-win_w, win_w, y_hi - 0.45, y_hi, z - 0.10, z + 0.10)
                for mx in np.linspace(-win_w + 0.18, win_w - 0.18, max(5, round(win_w * 4))):
                    yield "renji", block(mx - 0.032, mx + 0.032, y_lo + 0.35, y_hi - 0.45, z - 0.08, z + 0.08)

    # 4) COLOSSAL THICK LAYERED 60-DEGREE REED-THATCH ROOF (Kaya-buki, 70 cm thick stepped courses!)
    n_courses = 34
    n_len = 44
    thatch_thick = 0.72
    for side_x in SIDES:
        for i in range(n_len):
            za = -roof_half_z + (2.0 * roof_half_z) * i / n_len
            zb = -roof_half_z + (2.0 * roof_half_z) * (i + 1) / n_len
            for j in range(n_courses):
                t0, t1 = j / n_courses, (j + 1) / n_courses
                t = t0 + (t1 - t0) * _U
                # Subtle organic thatch belly swell near eaves
                x_in = side_x * roof_half_x * (1.0 - t)
                y_in = y_eave_thatch + (y_apex - y_eave_thatch) * t
                # Project outward perpendicular to roof slope by thatch_thick!
                th = thatch_thick * (1.05 - 0.15 * t)
                x = x_in + side_x * th * 0.72 * _V
                y = y_in + th * 0.62 * _V
                z = za + (zb - za) * _W
                # Alternate weathered warm thatch tones (fascia / approach / sangi) for authentic stepped kaya texture!
                role = "fascia" if j % 3 == 0 else ("approach" if j % 3 == 1 else "sangi")
                yield role, solid(np.column_stack((x, y, z)))
                if i % 4 == 0 and j % 4 == 0:
                    # Inner bamboo purlin battens (taruki) supporting the thick reed thatch!
                    yield "taruki", solid(np.column_stack((x_in - side_x * 0.10 * _V, y_in - 0.10 * _V, z)))

    # Stacked winter firewood cords (maki-dana) neatly sheltered under the west eave!
    for iz in range(18):
        z_log = -7.5 + iz * 0.85
        for row in range(4):
            yield "hashira", block(-6.35, -5.85, 0.28 + row * 0.24, 0.50 + row * 0.24, z_log, z_log + 0.76)

    # Woven dark bamboo-and-straw ridge cap (Gushi) with rhythmic X-lashed wind stakes (Umako)!
    yield "dark_wood", block(-0.62, 0.62, y_apex + 0.25, y_apex + 0.95, -roof_half_z - 0.15, roof_half_z + 0.15)
    yield "fascia", block(-0.48, 0.48, y_apex + 0.95, y_apex + 1.25, -roof_half_z - 0.20, roof_half_z + 0.20)
    for kz in np.linspace(-roof_half_z + 0.6, roof_half_z - 0.6, 15):
        for sx in SIDES:
            p_st = [(0.0, y_apex + 0.55), (sx * 0.78, y_apex + 1.55), (sx * 0.66, y_apex + 1.62), (-sx * 0.10, y_apex + 0.62)]
            if sx < 0:
                p_st = list(reversed(p_st))
            yield "hashira", extrude_xy(p_st, kz - 0.05, kz + 0.05)


def members():
    """Yield all watertight solid members of Shirakawa-go Gassho-zukuri Mountain Farmhouse (Wada-ke)."""
    yield from _site_stream_and_waterwheel()
    yield from _wada_ke_farmhouse()
