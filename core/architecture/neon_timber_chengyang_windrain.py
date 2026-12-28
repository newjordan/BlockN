"""China Guangxi Chengyang Yongji Five-Pavilion Dong Wind-and-Rain Bridge (1912) — Nail-Free Fir Masterwork.

Monumental 62-metre five-pavilion cantilevered fir timber bridge over the Linxi River in Y-up metres:
- Five stone-cutwater river piers supporting stepped multi-layer cantilevered China-fir bridge girders
- Five soaring multi-tier upturned Dong pagoda pavilions rising directly above the five piers:
  central 5-tier octagonal crown (22.5 m), flanking 4-tier hexagonal pavilions (19.2 m) & outer gatehouses
- Continuous covered wooden gallery (fengyu lang) with crimson-trimmed chuandou timber bents, outward-sloping
  riverside beauty-rest seating benches (meirenkao) & dark ceramic-tile roofs with upturned eaves!
"""
from math import cos, pi, sin

import numpy as np
import trimesh

from core.architectural_geometry import extrude_profile
from .kigumi import _U, _V, _W, block, solid


def hex_solid(vertices):
    m = solid(vertices)
    if m.volume < 0.0:
        m.invert()
    return m


def cylinder_y(radius, y0, y1, x=0.0, z=0.0, sections=10):
    m = trimesh.creation.cylinder(radius=radius, height=y1 - y0, sections=sections)
    m.apply_transform(trimesh.transformations.rotation_matrix(pi / 2.0, [1.0, 0.0, 0.0]))
    m.apply_translation([x, 0.5 * (y0 + y1), z])
    return m


def _beam_between(p0, p1, w=0.16, h=0.16):
    p0 = np.asarray(p0, dtype=float)
    p1 = np.asarray(p1, dtype=float)
    d = p1 - p0
    length = float(np.linalg.norm(d))
    ax = d / length
    up = np.array([0.0, 1.0, 0.0]) if abs(ax[1]) < 0.92 else np.array([1.0, 0.0, 0.0])
    s1 = np.cross(ax, up)
    s1 /= np.linalg.norm(s1)
    s2 = np.cross(s1, ax)
    s2 /= np.linalg.norm(s2)
    pts = (
        p0[None, :]
        + np.outer(_U * length, ax)
        + np.outer((_V - 0.5) * h, s2)
        + np.outer((_W - 0.5) * w, s1)
    )
    return hex_solid(pts)


def dong_chuandou_cantilever_joint():
    """Precision Dong nail-free chuandou column + cantilevered bridge deck beam + through-tie + curved eave rafter!

    Strictly disjoint interlocking solids:
    - Heavy China-fir pavilion column (column, y=0.0..2.42) pierced by a lower horizontal through-mortise
      along Z (y=[1.05, 1.38], x=[-0.08, 0.08]) and crowned by a top tenon (y=[2.14, 2.42])!
    - Transverse chuandou through-tie beam along Z (chuanfang, z=[-1.35, 1.35], y=[1.05, 1.38], x=[-0.08, 0.08])
    - Longitudinal eaves wall-plate along X (eave_plate, x=[-1.35, 1.35], y=[2.14, 2.50]) mortised over column tenon!
    - Sweeping upturned Dong cantilevered flying eave rafter (feiyan) seated cleanly atop eave_plate!
    - Hardwood locking peg (peg) pinning chuanfang squarely through the column cheek at (0.0, 1.215, 0.24)!
    """
    # 1. Heavy China-fir pavilion column (x=[-0.16, 0.16], z=[-0.16, 0.16], y=[0.0, 2.42])
    yield 'column', block(-0.16, 0.16, 0.00, 1.05, -0.16, 0.16)
    for sx in (-1, 1):
        x0, x1 = sorted([sx * 0.08, sx * 0.16])
        yield 'column', block(x0, x1, 1.05, 1.38, -0.16, 0.16)
    yield 'column', block(-0.16, 0.16, 1.38, 2.14, -0.16, 0.16)
    yield 'column', block(-0.08, 0.08, 2.14, 2.42, -0.08, 0.08)

    # 2. Transverse chuandou through-tie beam along Z (x=[-0.08, 0.08], y=[1.05, 1.38], z=[-1.35, 1.35])!
    yield 'chuanfang', block(-0.08, 0.08, 1.05, 1.38, -1.35, 1.35)

    # 3. Longitudinal eaves plate along X (y=[2.14, 2.50], z=[-0.16, 0.16]) notched over column tenon!
    ep_prof = [
        (-1.35, 2.14), (-0.08, 2.14), (-0.08, 2.42), (0.08, 2.42),
        (0.08, 2.14), (1.35, 2.14), (1.35, 2.50), (-1.35, 2.50),
    ]
    yield 'eave_plate', extrude_profile(ep_prof, 0.16)
    for sz in (-1, 1):
        z0, z1 = sorted([sz * 0.08, sz * 0.16])
        yield 'eave_plate', block(-1.35, 1.35, 2.14, 2.50, z0, z1)

    # 4. Sweeping upturned cantilevered Dong flying eave rafter (feiyan) seated cleanly atop eave_plate (y>=2.50)!
    fei_prof = [
        (-0.95, 2.95), (0.00, 2.50), (0.45, 2.50), (1.15, 2.74),
        (1.32, 2.98), (1.12, 3.06), (0.42, 2.74), (-0.85, 3.16),
    ]
    fei = extrude_profile(fei_prof, 0.16)
    vx, vy, vz = fei.vertices.T
    fei.vertices = np.column_stack((-vz, vy, vx))
    yield 'feiyan', fei

    # 5. Transverse hardwood locking peg pinning chuanfang cleanly outside column cheek (0.0, 1.215, 0.24)!
    pin = trimesh.creation.cylinder(radius=0.036, height=0.38, sections=10)
    pin.apply_transform(trimesh.transformations.rotation_matrix(pi / 2.0, [0.0, 1.0, 0.0]))
    pin.apply_translation([0.0, 1.215, 0.24])
    yield 'peg', pin


def _dong_pagoda_pavilion(cx, y_base, n_tiers, base_r, n_sides=8):
    """Build a soaring multi-tier upturned Dong cedar pagoda pavilion rising over a river bridge pier!"""
    # Lower open-gallery pier-pavilion columns & crimson carved fascia!
    y_curr = y_base
    r_curr = base_r
    for tier in range(n_tiers):
        h_core = 2.05 if tier == 0 else 1.55
        # Recessed painted wooden lantern drum & vertical timber columns!
        yield ('pavDrum' if tier % 2 == 0 else 'pavDrumDark'), cylinder_y(r_curr * 0.68, y_curr, y_curr + h_core, x=cx, z=0.0, sections=n_sides)
        for k in range(n_sides):
            ang = 2.0 * pi * k / n_sides + pi / n_sides
            yield 'pavCol', cylinder_y(0.14, y_curr, y_curr + h_core, x=cx + r_curr * 0.72 * cos(ang), z=r_curr * 0.72 * sin(ang), sections=6)
        # Sweeping concave upturned Dong ceramic-tile skirt roof around this tier (with crisp upturned eaves!)
        r_out = r_curr * 1.18
        r_in = r_curr * 0.66 if tier < n_tiers - 1 else 0.26
        y_eave = y_curr + h_core - 0.35
        h_roof = 1.65 if tier < n_tiers - 1 else 2.95
        for j in range(5):
            t0, t1 = j / 5.0, (j + 1) / 5.0
            t_v = t0 + (t1 - t0) * _W
            r_at_t = r_out * (1.0 - t_v) + r_in * t_v
            # Classic upturned Dong eave lip: subtle dip then upward swoop!
            y_at_t = y_eave + h_roof * (0.42 * t_v + 0.58 * t_v * t_v) + 0.28 * ((1.0 - t_v) ** 2.6) + 0.14 * _V
            for k in range(n_sides):
                a0 = 2.0 * pi * k / n_sides + pi / n_sides
                a1 = 2.0 * pi * (k + 1) / n_sides + pi / n_sides
                ca0, sa0 = cos(a0), sin(a0)
                ca1, sa1 = cos(a1), sin(a1)
                px = cx + r_at_t * (ca0 * (1.0 - _U) + ca1 * _U)
                pz = r_at_t * (sa0 * (1.0 - _U) + sa1 * _U)
                yield ('tile' if (j + k) % 2 == 0 else 'tileDark'), hex_solid(np.column_stack((px, y_at_t, pz)))
        # Crisp white-trimmed Dong hip-ridge ribs shooting gracefully out to each upturned corner!
        for k in range(n_sides):
            ang = 2.0 * pi * k / n_sides + pi / n_sides
            p0 = [cx + r_in * cos(ang), y_eave + h_roof + 0.12, r_in * sin(ang)]
            p1 = [cx + (r_out + 0.24) * cos(ang), y_eave + 0.42, (r_out + 0.24) * sin(ang)]
            yield 'ridgeWhite', _beam_between(p0, p1, 0.14, 0.16)
        y_curr = y_eave + h_roof - 0.15
        r_curr *= 0.78

    # Crowning Gilded Lotus-Gourd Baoding Finial Spire!
    yield 'gold', cylinder_y(0.32, y_curr, y_curr + 0.65, x=cx, z=0.0, sections=10)
    yield 'gold', cylinder_y(0.22, y_curr + 0.65, y_curr + 1.25, x=cx, z=0.0, sections=10)
    yield 'gold', cylinder_y(0.10, y_curr + 1.25, y_curr + 2.25, x=cx, z=0.0, sections=8)


def _linxi_river_piers_gallery_and_five_pavilions():
    """Linxi River, 5 stone cutwater piers, cantilevered fir bridge deck, covered gallery & 5 pagoda pavilions!"""
    # Shimmering green-turquoise Linxi River & lush Guangxi mountain riverbanks!
    yield 'river', block(-34.0, 34.0, -0.45, 0.0, -14.0, 14.0)
    for sx in (-1, 1):
        x0, x1 = sorted([sx * 26.8, sx * 34.0])
        yield 'bank', block(x0, x1, -0.45, 4.45, -14.0, 14.0)
        # Approach stone causeway steps leading into outer bridgehead gate pavilions!
        for k in range(5):
            st0, st1 = sorted([sx * (28.2 + k * 0.55), sx * (28.75 + k * 0.55)])
            yield 'stoneLight', block(st0, st1, 4.45, 5.15 - k * 0.14, -2.4, 2.4)

    # 1. FIVE MASSIVE STONE-CUTWATER RIVER PIERS (x = -24, -12, 0, +12, +24 m) & STEPPED FIR CANTILEVER ARMS!
    pier_xs = (-24.0, -12.0, 0.0, 12.0, 24.0)
    y_deck = 5.15
    for px in pier_xs:
        # Massive dressed-limestone rectangular river pier + twin upstream/downstream triangular cutwater noses!
        yield 'stone', block(px - 1.95, px + 1.95, -0.35, 3.65, -3.15, 3.15)
        yield 'stoneLight', block(px - 2.15, px + 2.15, 3.45, 3.85, -3.35, 3.35)
        for sz in (-1, 1):
            # Pointed stone cutwater prism breaking mountain river floods!
            cw_prof = [(-1.85, 0.0), (1.85, 0.0), (0.0, sz * 1.95)] if sz > 0 else [(1.85, 0.0), (-1.85, 0.0), (0.0, sz * 1.95)]
            cw = extrude_profile(cw_prof, 3.65)
            # Rotate extrude_profile (XY extruded along Z) so profile is in XZ and extruded along Y!
            vx, vy, vz = cw.vertices.T
            cw.vertices = np.column_stack((vx + px, vz + 1.65, vy + sz * 3.15))
            if cw.volume < 0.0:
                cw.invert()
            yield 'stoneDark', cw

        # Three stepped nail-free China-fir cantilever girder tiers projecting out symmetrically from EVERY pier!
        for tier, (half_l, ya) in enumerate(((2.9, 3.85), (4.2, 4.28), (5.5, 4.71))):
            for lz in (-2.0, -1.0, 0.0, 1.0, 2.0):
                yield ('fir' if tier % 2 == 0 else 'firDark'), block(px - half_l, px + half_l, ya, ya + 0.30, lz - 0.18, lz + 0.18)
            # Transverse fir binder-beams locking the 5 cantilever logs cleanly!
            for bx in (px - half_l + 0.45, px + half_l - 0.45):
                yield 'chuanfang', block(bx - 0.16, bx + 0.16, ya + 0.30, ya + 0.43, -2.45, 2.45)

    # 2. CONTINUOUS 58-METRE PLANKED FIR BRIDGE DECK & COVERED WIND-AND-RAIN GALLERY (FENGYU LANG)!
    for lz in (-2.0, -1.0, 0.0, 1.0, 2.0):
        yield 'fir', block(-28.4, 28.4, y_deck - 0.18, y_deck + 0.08, lz - 0.17, lz + 0.17)
    deck_xs = np.linspace(-28.0, 28.0, 72)
    for i in range(len(deck_xs) - 1):
        yield ('firLight' if i % 2 == 0 else 'fir'), block(deck_xs[i] + 0.03, deck_xs[i + 1] - 0.03, y_deck + 0.08, y_deck + 0.24, -2.55, 2.55)

    y_eave = 8.45
    y_ridge = 10.65
    # Rhythmic Dong Chuandou Gallery Columns, Outward-Sloped Beauty-Rest Benches (Meirenkao) & Corridor Roofs!
    col_xs = np.linspace(-26.4, 26.4, 23)
    for sz in (-1, 1):
        rz = sz * 2.32
        # Continuous carved crimson-and-fir gallery bench rail & overhanging eaves plate!
        yield 'firDark', block(-27.0, 27.0, y_deck + 0.45, y_deck + 0.65, rz - 0.32, rz + 0.32)
        yield 'crimson', block(-27.0, 27.0, y_deck + 0.65, y_deck + 1.25, rz + sz * 0.22 - 0.08, rz + sz * 0.22 + 0.08)
        yield 'eave_plate', block(-27.2, 27.2, y_eave - 0.14, y_eave + 0.20, rz - 0.16, rz + 0.16)
        yield 'crimson', block(-27.2, 27.2, y_eave + 0.20, y_eave + 0.44, rz - 0.20, rz + 0.20)
        for cx in col_xs:
            yield 'column', cylinder_y(0.15, y_deck + 0.24, y_eave, x=cx, z=rz, sections=8)
    # Transverse chuandou through-tie gallery roof trusses across all 23 bays!
    for cx in col_xs:
        yield 'chuanfang', block(cx - 0.12, cx + 0.12, y_eave - 0.08, y_eave + 0.18, -2.45, 2.45)
        yield 'column', block(cx - 0.10, cx + 0.10, y_eave + 0.18, y_ridge - 0.12, -0.10, 0.10)
        yield 'feiyan', _beam_between([cx, y_eave + 0.12, -2.55], [cx, y_ridge - 0.08, 0.0], 0.12, 0.15)
        yield 'feiyan', _beam_between([cx, y_eave + 0.12,  2.55], [cx, y_ridge - 0.08, 0.0], 0.12, 0.15)

    # Continuous pitched dark ceramic-tile bridge gallery roof linking all 5 pavilions!
    for sz in (-1, 1):
        for j in range(6):
            t = (j + _W) / 6.0
            zv = sz * (3.75 * (1.0 - t) + 0.12 * t)
            yv = (y_eave - 0.25) + (y_ridge + 0.15 - y_eave + 0.25) * (0.45 * t + 0.55 * t * t) + 0.14 * _V
            for i in range(32):
                xa = -27.5 + 55.0 * (i / 32.0)
                xb = -27.5 + 55.0 * ((i + 1) / 32.0)
                xv = xa + (xb - xa) * _U
                yield ('tile' if (i + j) % 2 == 0 else 'tileDark'), hex_solid(np.column_stack((xv, yv, zv)))
    yield 'ridgeWhite', block(-27.6, 27.6, y_ridge + 0.08, y_ridge + 0.38, -0.18, 0.18)

    # 3. FIVE SOARING MULTI-TIER UPTURNED DONG PAGODA PAVILIONS RISING DIRECTLY ABOVE THE 5 PIERS!
    # Symmetrical crescendo: 3-tier gatehouses (+/-24) -> 4-tier hexagons (+/-12) -> 5-tier central octagon (0)!
    pavilion_specs = (
        (-24.0, 3, 3.65, 4),
        (-12.0, 4, 4.05, 6),
        (  0.0, 5, 4.45, 8),
        ( 12.0, 4, 4.05, 6),
        ( 24.0, 3, 3.65, 4),
    )
    for px, n_t, b_r, n_s in pavilion_specs:
        yield from _dong_pagoda_pavilion(px, y_eave + 0.35, n_t, b_r, n_sides=n_s)


def members():
    """Yield all solid watertight (role, trimesh.Trimesh) members of Chengyang Five-Pavilion Wind-and-Rain Bridge."""
    yield from _linxi_river_piers_gallery_and_five_pavilions()
