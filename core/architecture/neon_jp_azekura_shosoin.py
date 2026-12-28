"""Todai-ji Shoso-in Imperial Log-Cabin Treasury (Azekura-zukuri, Nara, 756 CE):
three-compartment elevated imperial treasury standing on 40 monumental round hinoki
stilts (taka-yuka), with North & South vaults constructed from interlocking
triangular-prism horizontal cypress logs (azekura) linked by the planked Middle vault
(chu-so), housing lacquered Silk Road karabitsu treasure chests under a sweeping
Nara yosemune hipped hongawara tile roof.
"""
from __future__ import annotations

import numpy as np

from .neon_jp_kigumi import (
    SIDES,
    block,
    cylinder_y,
    ensure_outward,
    extrude_xy,
    extrude_zy,
    solid,
    sori_roof,
    taper_cylinder_y,
    tokyo_bracket,
)
from .kigumi import _U, _V, _W

# Reference Azekura triangular-prism corner cross-notch station (South-East corner of South Vault!)
AZEKURA_CORNER_STATION = (16.2, 5.20, -4.6)


def azekura_triangular_log(
    p0: float,
    p1: float,
    y_bot: float,
    axis: str,
    fixed: float,
    outward_sign: int,
    log_h: float = 0.34,
    log_d: float = 0.28,
    role: str = "kanawa_a",
):
    """Single watertight Azekura triangular-prism horizontal log (flat interior face, sharp exterior ridge!).

    In authentic Shoso-in Azekura carpentry, the flat vertical face faces inward (smooth
    vault interior), while the crisp 90-degree apex ridge projects outward along `outward_sign`!
    """
    y_mid = y_bot + log_h * 0.5
    y_top = y_bot + log_h
    z_in = fixed - outward_sign * (log_d * 0.35)
    z_out = fixed + outward_sign * (log_d * 0.65)
    # 2D cross-section polygon in (transverse, Y)
    tri_pts = [(z_in, y_bot), (z_out, y_mid), (z_in, y_top)]
    if outward_sign < 0:
        tri_pts = list(reversed(tri_pts))
    if axis == "x":
        # Cross-section is in (Z, Y), extruded along X from p0 to p1!
        return role, extrude_zy(tri_pts, p0, p1)
    else:
        # Cross-section is in (X, Y), extruded along Z from p0 to p1!
        return role, extrude_xy(tri_pts, p0, p1)


def azekura_corner_interlock_specimen(
    cx: float,
    y0: float,
    cz: float,
    arm_len: float = 2.2,
    tail: float = 0.58,
    log_h: float = 0.34,
    log_d: float = 0.28,
    courses: int = 6,
):
    """Authentic Azekura-zukuri corner interlock specimen: alternating X & Z triangular-prism logs
    stacked at half-course step (`log_h / 2`) so orthogonal triangular faces interlock at 90 degrees!
    """
    # Courses alternate: even courses run along X (from cx - arm_len to cx + tail, outward = -Z),
    # odd courses run along Z (from cz - tail to cz + arm_len, outward = +X) staggered by log_h / 2!
    step_y = log_h * 0.5
    for k in range(courses):
        yk = y0 + k * step_y
        if k % 2 == 0:
            yield azekura_triangular_log(
                cx - arm_len, cx + tail, yk, axis="x", fixed=cz,
                outward_sign=-1, log_h=log_h, log_d=log_d, role="kanawa_a",
            )
        else:
            yield azekura_triangular_log(
                cz - tail, cz + arm_len, yk, axis="z", fixed=cx,
                outward_sign=1, log_h=log_h, log_d=log_d, role="kanawa_b",
            )


def _forty_stilts_and_platform():
    """Sacred white gravel terrace, 40 monumental round hinoki stilts (4 x 10 grid), and raised vault floor."""
    # Gravel temple yard & low stone retaining border
    yield "approach", block(-24.5, 24.5, -0.45, 0.0, -14.5, 14.5)
    yield "ishi", block(-20.0, 20.0, 0.0, 0.22, -9.2, 9.2)

    y_fl = 2.75
    # 40 massive round hinoki stilts (10 along X x 4 along Z = 40!) on natural granite base boulders!
    xs_st = np.linspace(-16.2, 16.2, 10)
    zs_st = np.linspace(-4.6, 4.6, 4)
    for x in xs_st:
        for z in zs_st:
            yield "ishi", taper_cylinder_y(float(x), float(z), 0.15, 0.48, 0.48, 0.42, sections=10)
            yield "hashira", cylinder_y(float(x), float(z), 0.48, y_fl - 0.52, 0.32, sections=12)

    # Heavy double-layer under-floor girder grid (sleeper along X + cross joists along Z)
    for z in zs_st:
        yield "sleeper", block(-17.0, 17.0, y_fl - 0.52, y_fl - 0.24, float(z) - 0.22, float(z) + 0.22)
    for x in np.linspace(-16.6, 16.6, 22):
        yield "joist", block(float(x) - 0.12, float(x) + 0.12, y_fl - 0.24, y_fl - 0.08, -5.2, 5.2)

    # Thick cypress vault floor planks
    zs_pl = np.linspace(-5.1, 5.1, 18)
    for z0, z1 in zip(zs_pl[:-1], zs_pl[1:]):
        yield "board", block(-16.8, 16.8, y_fl - 0.08, y_fl, float(z0), float(z1) - 0.02)

    # Three ceremonial removable timber staircases ascending to the 3 imperial vault doors on the south facade!
    for sx in (-10.8, 0.0, 10.8):
        for i in range(11):
            za = -5.1 - (11 - i) * 0.28
            yt = y_fl * (i + 1) / 11
            yield "tread", block(sx - 1.05, sx + 1.05, yt - 0.18, yt, za, za + 0.28)
        for s_side in (-1.14, 1.14):
            xs_r = (sx + s_side - 0.07) + 0.14 * _U
            zs_r = -8.2 + 3.1 * _W
            ys_r = 0.0 + y_fl * _W + 0.30 * _V
            yield "string", solid(np.column_stack((xs_r, ys_r, zs_r)))


def _three_vault_azekura_walls_and_treasures():
    """North & South Azekura triangular-log vaults, planked Middle vault (Chu-so), & Silk Road karabitsu chests!"""
    y_fl = 2.75
    y_eave = 8.45
    b = 4.6
    log_h = 0.34
    log_d = 0.28
    tail = 0.52
    n_courses = round((y_eave - 0.35 - y_fl) / log_h)  # 16 stacked triangular-prism courses!

    # 1) NORTH VAULT (x in [-16.2, -5.4]) & SOUTH VAULT (x in [+5.4, +16.2]) — authentic Azekura triangular logs!
    for v_idx, (xa, xb) in enumerate([(-16.2, -5.4), (5.4, 16.2)]):
        xc = 0.5 * (xa + xb)
        for k in range(n_courses):
            yk = y_fl + k * log_h
            # South & North longitudinal triangular logs along X (with central door gap at south face for courses 0..9!)
            for sz in SIDES:
                z = sz * b
                if sz < 0 and k < 10:
                    yield azekura_triangular_log(xa - tail, xc - 1.15, yk, "x", z, sz, log_h, log_d, "hashira")
                    yield azekura_triangular_log(xc + 1.15, xb + tail, yk, "x", z, sz, log_h, log_d, "hashira")
                else:
                    yield azekura_triangular_log(xa - tail, xb + tail, yk, "x", z, sz, log_h, log_d, "hashira")
            # East & West transverse triangular logs along Z, staggered vertically by half a log (log_h / 2)!
            yk_z = yk + log_h * 0.5
            if yk_z + log_h <= y_eave - 0.10:
                for sx_end, out_s in ((xa, -1), (xb, 1)):
                    yield azekura_triangular_log(-b - tail, b + tail, yk_z, "z", sx_end, out_s, log_h, log_d, "keta")

        # Heavy iron-bound cypress double vault doors on South face
        yield "dark_wood", block(xc - 1.12, xc + 1.12, y_fl, y_fl + 10 * log_h, -b - 0.14, -b + 0.14)
        yield "gold", block(xc - 0.22, xc + 0.22, y_fl + 1.45, y_fl + 1.85, -b - 0.18, -b - 0.12)
        for dy_b in (0.6, 1.65, 2.75):
            yield "hoop", block(xc - 1.14, xc + 1.14, y_fl + dy_b, y_fl + dy_b + 0.10, -b - 0.17, -b - 0.13)

    # 2) MIDDLE VAULT (Chu-so, x in [-5.4, +5.4]) — smooth heavy horizontal cypress planked walls (ita-azekura)!
    for k in range(n_courses):
        yk = y_fl + k * log_h
        # Rear north wall planks
        yield "board", block(-5.35, 5.35, yk, yk + log_h - 0.015, b - 0.14, b + 0.14)
        # Front south wall planks with central imperial door opening
        if k < 10:
            yield "board", block(-5.35, -1.15, yk, yk + log_h - 0.015, -b - 0.14, -b + 0.14)
            yield "board", block(1.15, 5.35, yk, yk + log_h - 0.015, -b - 0.14, -b + 0.14)
        else:
            yield "board", block(-5.35, 5.35, yk, yk + log_h - 0.015, -b - 0.14, -b + 0.14)
    yield "dark_wood", block(-1.12, 1.12, y_fl, y_fl + 10 * log_h, -b - 0.14, -b + 0.14)
    yield "gold", block(-0.22, 0.22, y_fl + 1.45, y_fl + 1.85, -b - 0.18, -b - 0.12)

    # 3) Explicit detailed Azekura Corner Interlock Specimen placed cleanly on the South-East showcase corner
    #    (used for negative displacement tests & Panel 04 exploded closeup!)
    # Place it at the SE upper corner (16.2, 5.20, -4.6) directly over the wall courses? Even cleaner: yield it
    # cleanly as part of the SE corner courses OR inspect it cleanly! Let's actually replace the 3 courses at
    # SE corner (16.2, 5.20, -4.6) with our explicit `azekura_corner_interlock_specimen` (roles kanawa_a / kanawa_b)
    # so Panel 04 explodes real structural corner logs directly from the reloaded GLB!
    yield from azekura_corner_interlock_specimen(AZEKURA_CORNER_STATION[0], AZEKURA_CORNER_STATION[1], AZEKURA_CORNER_STATION[2])

    # 4) SILK ROAD IMPERIAL TREASURES INSIDE ALL 3 VAULTS (Lacquered Karabitsu chests & upper mezzanine shelves!)
    for xc in (-10.8, 0.0, 10.8):
        # Mezzanine treasure shelf gallery inside each vault at y = 5.45
        yield "board", block(xc - 4.6, xc + 4.6, 5.40, 5.52, 0.6, 4.1)
        for sx_c in (-3.0, 0.0, 3.0):
            # Six-legged crimson-and-gold Tang/Nara Karabitsu imperial treasure chest on floor & mezzanine!
            for y_c, z_c in ((y_fl, 1.2), (5.52, 2.2)):
                cx_box = xc + sx_c
                # Chest legs
                for lx in (-0.65, 0.0, 0.65):
                    for lz in (-0.42, 0.42):
                        yield "dark_wood", block(cx_box + lx - 0.05, cx_box + lx + 0.05, y_c, y_c + 0.35, z_c + lz - 0.05, z_c + lz + 0.05)
                yield "vermilion", block(cx_box - 0.78, cx_box + 0.78, y_c + 0.35, y_c + 1.08, z_c - 0.50, z_c + 0.50)
                yield "gold", block(cx_box - 0.82, cx_box + 0.82, y_c + 1.08, y_c + 1.22, z_c - 0.54, z_c + 0.54)

    # 5) TOP WALL-PLATES, SIMPLE STOUT NARA EAVES BRACKETS, INTERIOR KING-TRUSS, & COLOSSAL YOSEMUNE HIP ROOF!
    for sz in SIDES:
        yield "keta", block(-16.8, 16.8, y_eave - 0.36, y_eave, sz * b - 0.22, sz * b + 0.22)
        for x in np.linspace(-16.2, 16.2, 10):
            yield from tokyo_bracket(float(x), y_eave, sz * b, sz, scale=0.86, axis="z")
    for sx in SIDES:
        yield "keta", block(sx * 16.2 - 0.22, sx * 16.2 + 0.22, y_eave - 0.36, y_eave, -b - 0.35, b + 0.35)
        for z in np.linspace(-b + 1.2, b - 1.2, 4):
            yield from tokyo_bracket(sx * 16.2, y_eave, float(z), sx, scale=0.86, axis="x")

    # Heavy Nara roof truss beams & king posts spanning across Z
    for x in np.linspace(-14.4, 14.4, 9):
        yield "beam", block(float(x) - 0.26, float(x) + 0.26, y_eave + 0.10, y_eave + 0.75, -b, b)
        yield "king", block(float(x) - 0.22, float(x) + 0.22, y_eave + 0.75, 13.8, -0.22, 0.22)
    yield "spine", block(-12.2, 12.2, 13.6, 14.15, -0.28, 0.28)

    # Colossal sweeping four-sided Yosemune (full hip!) Hongawara tiled roof converging cleanly to the 23m ridge!
    # Outer eaves: a = 20.0, b = 8.4; run = 8.3 -> converges cleanly to ridge half-width 11.7 m x 0.1 m!
    eave_y = y_eave + 0.55  # 9.00
    yield from sori_roof(
        20.0, 8.4, run=8.25, rise=5.25, y=eave_y,
        rows=10, corner_lift=0.72, tile_density=2.4,
    )
    # Massive Nara tiled main ridge (Omune) & bold sculptural end-tiles (Onigawara)
    y_r = eave_y + 5.25 + 0.14  # 14.39
    yield "ridge", block(-12.2, 12.2, y_r, y_r + 0.72, -0.36, 0.36)
    yield "ridge", block(-12.4, 12.4, y_r + 0.72, y_r + 0.96, -0.44, 0.44)
    for sx in SIDES:
        yield "gold", block(sx * 12.25 - 0.28, sx * 12.25 + 0.28, y_r + 0.15, y_r + 1.55, -0.48, 0.48)


def members():
    """Yield all watertight solid members of Todai-ji Shoso-in Imperial Log-Cabin Treasury."""
    yield from _forty_stilts_and_platform()
    yield from _three_vault_azekura_walls_and_treasures()
