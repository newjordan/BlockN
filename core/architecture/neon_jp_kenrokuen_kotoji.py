"""Kenroku-en — Uchihashi-tei Lakeside Tea Pavilion, Kotoji-tōrō Lantern & Yukitsuri Pine Mast (Kanazawa, Edo).

Features Japan's celebrated Three Great Gardens masterpiece in Kanazawa:
the stilt-elevated `Uchihashi-tei` lakeside tea pavilion jutting over
Kasumigaike pond with `tatami` tea room, sunken `ro` hearth and sweeping
wood-shingle `irimoya` roof; the iconic asymmetric two-legged `Kotoji-toro`
stone lantern straddling the water's edge beside the curved granite rainbow
bridge; and the legendary Kanazawa `Yukitsuri` conical timber mast and
radiating snow-guard rope umbrella sheltering the ancient Karasaki black pine.
"""
from __future__ import annotations

import math
import numpy as np

from .neon_jp_kigumi import (
    balustrade_run,
    block,
    cylinder_y,
    ensure_outward,
    extrude_xy,
    extrude_zy,
    irimoya_upper_gable,
    solid,
    sori_roof,
    taper_cylinder_y,
)

# Signature Kanazawa Yukitsuri Conical Snow-Protection Mast Crown & Radial Rope-Ring Joinery Station
YUKITSURI_MAST_STATION = (-5.60, 7.25, -1.60)

Y_WATER = 0.06
Y_PAV_FLOOR = 1.65
Y_PAV_EAVE = 4.65


def _angled_rope_strut(p0: np.ndarray, p1: np.ndarray, radius: float = 0.032, role: str = "ari_o"):
    """Watertight slender slanted rectangular rope/spar prism connecting 3D points p0 -> p1."""
    v = p1 - p0
    L = float(np.linalg.norm(v))
    if L < 1e-4:
        return
    d = v / L
    up = np.array([0.0, 1.0, 0.0]) if abs(d[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u1 = np.cross(d, up)
    u1 = u1 / np.linalg.norm(u1) * radius
    u2 = np.cross(d, u1 / radius) * radius
    # 8 vertices of watertight oriented prism
    v0 = np.array([p0 - u1 - u2, p0 + u1 - u2, p0 + u1 + u2, p0 - u1 + u2])
    v1 = np.array([p1 - u1 - u2, p1 + u1 - u2, p1 + u1 + u2, p1 - u1 + u2])
    verts = np.vstack((v0, v1))
    faces = np.array([
        [0, 2, 1], [0, 3, 2],
        [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4],
        [1, 2, 6], [1, 6, 5],
        [2, 3, 7], [2, 7, 6],
        [3, 0, 4], [3, 4, 7],
    ])
    import trimesh

    yield role, ensure_outward(trimesh.Trimesh(vertices=verts, faces=faces, process=False))


def _yukitsuri_mast_crown_joinery(sx: float, sy: float, sz: float):
    """Explicit interlocking Kanazawa Yukitsuri Snow-Guard Mast Crown at (-5.60, 7.25, -1.60):
    tapered cypress central mast head (shinbashira) + crossed bamboo/cedar spreader cross-arms
    (kanawa_a along X, kanawa_b along Z) locked by tapered kusabi wedges + circular upper
    rope-distribution collar ring (hoop) + 12 radiating conical snow-guard tension ropes (ari_o)
    + woven conical Warabochi straw crown cap (tatami) + vertical hardwood shachi-sen apex pin!
    """
    # 1. Upper cypress central mast head (shinbashira) rising from y = sy - 1.55 to sy + 0.35
    yield "shinbashira", taper_cylinder_y(sx, sz, sy - 1.55, sy + 0.35, 0.14, 0.11, sections=14)

    # 2. Crossed orthogonal timber spreader arms (kanawa_a along X, kanawa_b along Z) piercing mast below crown!
    yield "kanawa_a", block(sx - 0.88, sx + 0.88, sy - 0.52, sy - 0.34, sz - 0.065, sz + 0.065)
    yield "kanawa_b", block(sx - 0.065, sx + 0.065, sy - 0.66, sy - 0.48, sz - 0.88, sz + 0.88)

    # 3. Four tapered hardwood kusabi clamping wedges locking the spreader cross to the mast!
    for side in (-1, 1):
        yield "kusabi", block(sx + side * 0.22 - 0.06, sx + side * 0.22 + 0.06, sy - 0.54, sy - 0.32, sz - 0.12, sz + 0.12)
        yield "kusabi", block(sx - 0.12, sx + 0.12, sy - 0.68, sy - 0.46, sz + side * 0.22 - 0.06, sz + side * 0.22 + 0.06)

    # 4. Circular lashed rope-distribution anchor collar ring (hoop) embracing the mast neck!
    yield "hoop", cylinder_y(sx, sz, sy - 0.20, sy + 0.04, 0.24, sections=16)

    # 5. Twelve upper radiating conical snow-guard rope segments (ari_o) fanning 360 deg from crown ring!
    for k in range(12):
        ang = k * (2.0 * math.pi / 12.0)
        p0 = np.array([sx + 0.18 * math.cos(ang), sy - 0.08, sz + 0.18 * math.sin(ang)])
        p1 = np.array([sx + 1.18 * math.cos(ang), sy - 1.38, sz + 1.18 * math.sin(ang)])
        yield from _angled_rope_strut(p0, p1, radius=0.030, role="ari_o")

    # 6. Woven conical Warabochi straw crown cap (tatami) & vertical hardwood shachi-sen apex lock-pin!
    yield "tatami", taper_cylinder_y(sx, sz, sy + 0.02, sy + 0.42, 0.34, 0.10, sections=16)
    yield "shachi_sen", block(sx - 0.045, sx + 0.045, sy - 0.72, sy + 0.62, sz - 0.045, sz + 0.045)


def _kasumigaike_pond_kotoji_and_yukitsuri():
    """Kasumigaike mirror pond, mossy shore, iconic 2-legged Kotoji-toro lantern, rainbow bridge & Yukitsuri pine!"""
    sx, sy, sz = YUKITSURI_MAST_STATION

    # Expansive Kasumigaike mirror pond surface
    yield "water", block(-12.5, 12.5, -0.32, Y_WATER, -9.5, 9.5)

    # Sculpted mossy shoreline peninsulas (west Karasaki Pine headland + rear shore + east approach bank)
    yield "moss", block(-12.5, -1.8, -0.18, 0.45, -5.8, 3.2)
    yield "moss", block(-12.5, 12.5, -0.18, 0.48, 3.2, 9.5)
    yield "moss", block(6.8, 12.5, -0.18, 0.45, -6.5, 3.2)
    # Natural granite shoreline boulders lining the pond edge
    for bx, bz, rad in [
        (-1.8, -4.2, 0.55), (-1.7, -1.8, 0.52), (-2.2, 1.8, 0.62),
        (-5.8, -5.8, 0.58), (-8.8, -5.6, 0.64), (6.6, -4.2, 0.58),
        (6.6, -1.2, 0.54), (2.2, 3.1, 0.62), (-1.2, 3.1, 0.58),
    ]:
        yield "ishi", taper_cylinder_y(bx, bz, -0.12, 0.58, rad, rad * 0.68, sections=9)

    # 1. Iconic World-Famous Asymmetric Two-Legged Kotoji-toro Stone Lantern straddling pond edge at (-1.75, -3.15)!
    lx, lz = -1.75, -3.15
    # Two splayed curved stone legs (one planted on mossy shore at -2.18, the longer leg standing IN THE WATER at -1.25!)
    prof_leg_l = [(lx - 0.52, 0.35), (lx - 0.34, 0.35), (lx - 0.06, 1.55), (lx - 0.24, 1.55)]
    prof_leg_r = [(lx + 0.36, -0.20), (lx + 0.54, -0.20), (lx + 0.24, 1.55), (lx + 0.06, 1.55)]
    yield "sangi", extrude_xy(prof_leg_l, lz - 0.14, lz + 0.14)
    yield "sangi", extrude_xy(prof_leg_r, lz - 0.14, lz + 0.14)
    # Sculpted stone middle platform (chudai), hexagonal firebox (hibukuro) & broad 6-sided stone umbrella (kasa)!
    yield "sangi", taper_cylinder_y(lx, lz, 1.52, 1.82, 0.28, 0.56, sections=6)
    yield "lantern", cylinder_y(lx, lz, 1.80, 2.38, 0.32, sections=6)
    yield "sangi", taper_cylinder_y(lx, lz, 2.36, 2.92, 0.88, 0.18, sections=6)
    yield "sangi", taper_cylinder_y(lx, lz, 2.90, 3.22, 0.16, 0.03, sections=8)

    # 2. Iconic Curved Single-Slab Granite Rainbow Bridge (Niji-bashi) spanning pond right behind Kotoji-toro!
    for k in range(10):
        u0 = -1.0 + 2.0 * k / 10.0
        u1 = -1.0 + 2.0 * (k + 1) / 10.0
        um = 0.5 * (u0 + u1)
        xa = -1.6 + (u0 + 1.0) * 1.45
        xb = -1.6 + (u1 + 1.0) * 1.45
        ya = 0.45 + 0.52 * (1.0 - um * um)
        yield "threshold", block(xa, xb + 0.02, ya - 0.18, ya + 0.08, -1.95, -0.75)

    # 3. Magnificent Ancient Karasaki Black Pine & Iconic Kanazawa Yukitsuri Conical Rope Umbrella at (-5.60, -1.60)!
    # Explicit Yukitsuri Mast Crown Joinery at top (y = 7.25)!
    yield from _yukitsuri_mast_crown_joinery(sx, sy, sz)
    # Lower cypress Yukitsuri mast shaft descending from y = sy - 1.52 down into mossy ground!
    yield "shinbashira", taper_cylinder_y(sx, sz, 0.35, sy - 1.52, 0.18, 0.14, sections=14)
    # Sculpted ancient spreading Karasaki Black Pine trunk & lush layered needle canopies beneath the Yukitsuri cone!
    yield "brace", taper_cylinder_y(sx + 0.35, sz + 0.25, 0.35, 3.45, 0.34, 0.22, sections=12)
    for b_dx, b_dz, b_y, b_rad in [
        (-1.45, -0.85, 2.55, 1.35), (1.55, -0.75, 2.65, 1.28),
        (-1.35, 1.15, 2.85, 1.30), (1.40, 1.05, 2.75, 1.25),
        (0.0, -1.65, 2.45, 1.22), (0.0, 1.65, 2.55, 1.22),
        (0.0, 0.0, 3.75, 1.85), (0.0, 0.0, 4.65, 1.35),
    ]:
        yield "moss", taper_cylinder_y(sx + b_dx, sz + b_dz, b_y, b_y + 0.65, b_rad, b_rad * 0.68, sections=12)
    # Iconic 24 Full-Length Conical Yukitsuri Snow-Guard Ropes fanning from mast crown (y=5.95) down to outer rim (r=3.45m, y=2.55m)!
    for k in range(24):
        ang = k * (2.0 * math.pi / 24.0)
        p0 = np.array([sx + 1.12 * math.cos(ang), sy - 1.32, sz + 1.12 * math.sin(ang)])
        p1 = np.array([sx + 3.45 * math.cos(ang), 2.55, sz + 3.45 * math.sin(ang)])
        yield from _angled_rope_strut(p0, p1, radius=0.025, role="approach")
    # Horizontal perimeter bamboo rim hoop & wooden branch crutches (hozue) supporting the heavy snow-laden pine boughs!
    for k in range(18):
        a0 = k * (2.0 * math.pi / 18.0)
        a1 = (k + 1) * (2.0 * math.pi / 18.0)
        p0 = np.array([sx + 3.45 * math.cos(a0), 2.55, sz + 3.45 * math.sin(a0)])
        p1 = np.array([sx + 3.45 * math.cos(a1), 2.55, sz + 3.45 * math.sin(a1)])
        yield from _angled_rope_strut(p0, p1, radius=0.040, role="tread")
        if k % 3 == 0:
            yield "stilt", cylinder_y(sx + 2.85 * math.cos(a0), sz + 2.85 * math.sin(a0), 0.15, 2.58, 0.065, sections=8)

    # Companion second Kanazawa Yukitsuri pine umbrella on the east shore headland (x=+9.6, z=-3.8)!
    ex, ez = 9.6, -3.8
    yield "shinbashira", taper_cylinder_y(ex, ez, 0.35, 6.25, 0.15, 0.10, sections=12)
    yield "tatami", taper_cylinder_y(ex, ez, 6.05, 6.42, 0.28, 0.08, sections=12)
    yield "brace", taper_cylinder_y(ex - 0.25, ez + 0.15, 0.35, 3.05, 0.28, 0.18, sections=10)
    for b_dx, b_dz, b_y, b_rad in [(-1.05, -0.65, 2.35, 1.05), (1.05, 0.65, 2.45, 1.05), (0.0, 0.0, 3.35, 1.45)]:
        yield "moss", taper_cylinder_y(ex + b_dx, ez + b_dz, b_y, b_y + 0.55, b_rad, b_rad * 0.65, sections=10)
    for k in range(16):
        ang = k * (2.0 * math.pi / 16.0)
        p0 = np.array([ex + 0.14 * math.cos(ang), 6.05, ez + 0.14 * math.sin(ang)])
        p1 = np.array([ex + 2.55 * math.cos(ang), 2.35, ez + 2.55 * math.sin(ang)])
        yield from _angled_rope_strut(p0, p1, radius=0.022, role="tread")

    # Stepping stones (tobi-ishi) & Kenroku-en's famous 11-slab zigzag Ganko-bashi ("Flying-Geese") stones!
    for tx, tz in [(1.8, -1.3), (3.0, -1.4), (4.2, -1.6), (5.4, -2.0), (6.5, -2.4)]:
        yield "flagstone", block(tx - 0.36, tx + 0.36, 0.10, 0.42, tz - 0.30, tz + 0.30)
    for k in range(11):
        gx = -1.6 + k * 0.32
        gz = 1.65 + (k % 2) * 0.38 - k * 0.10
        yield "flagstone", block(gx - 0.32, gx + 0.32, -0.05, 0.24, gz - 0.22, gz + 0.22)


def _uchihashi_tei_lakeside_tea_pavilion():
    """Elevated lakeside Uchihashi-tei Tea Pavilion jutting out over Kasumigaike pond (x = 1.6..9.6, z = 0.2..6.8)!"""
    x0, x1 = 1.60, 9.60
    z0, z1 = 0.20, 6.80
    cx_p, cz_p = 0.5 * (x0 + x1), 0.5 * (z0 + z1)

    # Stone water piers & cypress stilts carrying the lakeside pavilion out over Kasumigaike pond!
    pxs = (1.80, 4.40, 7.00, 9.40)
    pzs = (0.40, 2.50, 4.60, 6.60)
    for x in pxs:
        for z in pzs:
            yield "sangi", taper_cylinder_y(x, z, -0.25, 0.48, 0.28, 0.22, sections=10)
            yield "stilt", block(x - 0.10, x + 0.10, 0.46, Y_PAV_FLOOR - 0.18, z - 0.10, z + 0.10)
    for z in pzs:
        yield "keta", block(x0 - 0.15, x1 + 0.15, Y_PAV_FLOOR - 0.26, Y_PAV_FLOOR - 0.04, z - 0.10, z + 0.10)
    for x in pxs:
        yield "keta", block(x - 0.10, x + 0.10, Y_PAV_FLOOR - 0.26, Y_PAV_FLOOR - 0.04, z0 - 0.15, z1 + 0.15)
    yield "board", block(x0, x1, Y_PAV_FLOOR - 0.04, Y_PAV_FLOOR + 0.06, z0, z1)

    # Perimeter lakeside viewing veranda balustrade (koran) overlooking Kotoji-toro & Yukitsuri pine!
    yield from balustrade_run(x0 + 0.08, z0 + 0.08, x1 - 0.08, z0 + 0.08, Y_PAV_FLOOR + 0.06, height=0.68, post_step=1.9, role_rail="hashira", role_cap="sill", role_giboshi="sill")
    yield from balustrade_run(x0 + 0.08, z0 + 0.08, x0 + 0.08, z1 - 0.08, Y_PAV_FLOOR + 0.06, height=0.68, post_step=1.9, role_rail="hashira", role_cap="sill", role_giboshi="sill")

    # Black-bordered Tatami Tea Room interior + Sunken Ro Tea Hearth & Cast-Iron Chagama Kettle!
    for ix in range(3):
        for iz in range(3):
            tx0 = 2.75 + ix * 2.02
            tz0 = 1.45 + iz * 1.56
            yield "black", block(tx0, tx0 + 1.94, Y_PAV_FLOOR + 0.06, Y_PAV_FLOOR + 0.10, tz0, tz0 + 1.48)
            yield "tatami", block(tx0 + 0.05, tx0 + 1.89, Y_PAV_FLOOR + 0.07, Y_PAV_FLOOR + 0.11, tz0 + 0.05, tz0 + 1.43)
    # Sunken dark-frame Ro tea hearth & cast-iron kettle at tea-room center!
    yield "dark_wood", block(5.15, 6.05, Y_PAV_FLOOR + 0.08, Y_PAV_FLOOR + 0.18, 3.25, 4.15)
    yield "bronze", taper_cylinder_y(5.60, 3.70, Y_PAV_FLOOR + 0.16, Y_PAV_FLOOR + 0.54, 0.28, 0.22, sections=14)
    yield "gold", cylinder_y(5.60, 3.70, Y_PAV_FLOOR + 0.52, Y_PAV_FLOOR + 0.60, 0.16, sections=12)

    # Slender Sukiya columns, luminous Shoji screens & white plaster rear/east tea-room walls!
    for x in pxs:
        for z in (0.40, 1.35, 6.60):
            if z == 0.40 and x in (4.40, 7.00):
                continue
            yield "hashira", block(x - 0.09, x + 0.09, Y_PAV_FLOOR + 0.06, Y_PAV_EAVE, z - 0.09, z + 0.09)
    for z in (0.40, 1.35, 6.60):
        yield "keta", block(x0 - 0.18, x1 + 0.18, Y_PAV_EAVE - 0.24, Y_PAV_EAVE + 0.04, z - 0.11, z + 0.11)
    for x in pxs:
        yield "beam", block(x - 0.10, x + 0.10, Y_PAV_EAVE - 0.22, Y_PAV_EAVE + 0.04, z0, z1)
    # Rear & east plaster walls + glowing front shoji panels flanking open pond view!
    yield "plaster", block(x0 + 0.12, x1 - 0.12, Y_PAV_FLOOR + 0.08, Y_PAV_EAVE - 0.22, z1 - 0.18, z1 - 0.04)
    yield "plaster", block(x1 - 0.18, x1 - 0.04, Y_PAV_FLOOR + 0.08, Y_PAV_EAVE - 0.22, 1.35, z1 - 0.10)
    yield "plaster", block(x0 + 0.12, x1 - 0.12, Y_PAV_EAVE - 0.78, Y_PAV_EAVE - 0.22, 1.28, 1.42)
    for xa, xb in [(1.95, 4.28), (7.12, 9.28)]:
        yield "shoji", block(xa, xb, Y_PAV_FLOOR + 0.08, Y_PAV_EAVE - 0.78, 1.32, 1.38)
        for k in range(5):
            mx = xa + k * ((xb - xa) / 4.0)
            yield "renji", block(mx - 0.02, mx + 0.02, Y_PAV_FLOOR + 0.08, Y_PAV_EAVE - 0.78, 1.30, 1.40)

    # Attic trusses & Sweeping Wood-Shingle Irimoya Roof over Uchihashi-tei!
    for x in (2.8, 5.6, 8.4):
        yield "truss", block(x - 0.11, x + 0.11, Y_PAV_EAVE + 0.02, Y_PAV_EAVE + 0.28, z0, z1)
        yield "king", block(x - 0.10, x + 0.10, Y_PAV_EAVE + 0.28, Y_PAV_EAVE + 2.85, cz_p - 0.10, cz_p + 0.10)
    yield "spine", block(x0 - 0.3, x1 + 0.3, Y_PAV_EAVE + 2.78, Y_PAV_EAVE + 3.04, cz_p - 0.12, cz_p + 0.12)

    yield from sori_roof(
        a=5.65,
        b=4.75,
        run=2.55,
        rise=1.65,
        y=Y_PAV_EAVE + 0.02,
        rows=14,
        corner_lift=0.52,
        tile_density=6.0,
        cx=cx_p,
        cz=cz_p,
        role_tile="brace",
        role_roll="dark_wood",
        include_rolls=False,
    )
    yield from irimoya_upper_gable(
        half_x=3.25,
        half_z=2.25,
        y_base=Y_PAV_EAVE + 1.62,
        rise=1.75,
        cx=cx_p,
        cz=cz_p,
        steps=14,
        role_roof="brace",
        role_gable="plaster",
        role_barge="dark_wood",
        role_ridge="dark_wood",
        role_gegyo="sill",
        ridge_extend=0.55,
    )


def members():
    """Yield watertight `(role, trimesh.Trimesh)` pairs for Kenroku-en Uchihashi-tei, Kotoji-tōrō & Yukitsuri."""
    yield from _kasumigaike_pond_kotoji_and_yukitsuri()
    yield from _uchihashi_tei_lakeside_tea_pavilion()
