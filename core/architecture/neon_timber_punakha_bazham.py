"""Bhutan Punakha Dzong Himalayan Cantilevered Timber Bridge (Bazham) & Fortress Gatehouses (Mo Chhu, 1637).

Iconic Himalayan nail-free heavy carpentry spanning a turquoise glacial river:
- Two 18-metre battered whitewashed stone-and-timber fortress bridgehead gatehouses (Bazham towers)
  with deep maroon kemar upper frieze bands, gilded brass bosses, painted carved rabsel bay windows,
  and signature Bhutanese floating double-pitched shingled roofs elevated on open attic posts (shing-ka)
- Symmetrical 7-tier stepped corbelled blue-pine log cantilever arms (shing-zam) anchored into the
  stone towers with transverse oak spacer-binders, carrying the central 14m clear-span river bridge
- Covered timber bridge gallery with crimson lotus-bracket posts (ka-zhu), decorative balustrades,
  and a central elevated pavilion lantern crowned by a gilded copper serto spire!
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


def _beam_between(p0, p1, w=0.18, h=0.18):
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


def bhutan_bazham_cantilever_joint():
    """Precision Bhutanese Bazham stepped pine-log cantilever + oak binder-keys + ka-zhu lotus-bracket post!

    Strictly disjoint interlocking solids:
    - 3 stepped blue-pine cantilever logs (cantilever_a, cantilever_b, cantilever_c) stepping outward along +X,
      interlocked by transverse notched oak spacer-binders (binder) seated in clean cross-lap seats!
    - Carved Bhutanese gallery column (post) rising squarely from the upper cantilever deck (y=0.96..2.18)
      with top central tenon (x=[-0.08, 0.08], z=[-0.08, 0.08], y=[1.92, 2.18])
    - Winged Bhutanese lotus-scroll bracket capital (zhu) mortised over the post tenon (y=1.92..2.26)
      carrying the notched longitudinal gallery eaves purlin (purlin, y=2.26..2.54)!
    """
    # 1. Stepped 3-tier blue-pine cantilever logs along X (with clean vertical clearance for oak binders!)
    yield 'cantilever_a', block(-1.35, 0.45, 0.00, 0.24, -0.14, 0.14)
    yield 'cantilever_b', block(-1.35, 0.90, 0.36, 0.60, -0.14, 0.14)
    yield 'cantilever_c', block(-1.35, 1.35, 0.72, 0.96, -0.14, 0.14)

    # 2. Transverse oak spacer-binders locking each cantilever tier across Z = [-0.85, 0.85]
    # Seated cleanly between tiers (y=0.24..0.36 and y=0.60..0.72)!
    yield 'binder', block(0.05, 0.33, 0.24, 0.36, -0.85, 0.85)
    yield 'binder', block(0.50, 0.78, 0.60, 0.72, -0.85, 0.85)

    # 3. Carved crimson Bhutanese gallery column seated on cantilever_c (centered at x=0.0, z=0.0, y=0.96..2.18)
    post_prof = [
        (-0.14, 0.96), (0.14, 0.96), (0.14, 1.92), (0.08, 1.92),
        (0.08, 2.18), (-0.08, 2.18), (-0.08, 1.92), (-0.14, 1.92),
    ]
    yield 'post', extrude_profile(post_prof, 0.16)
    for sz in (-1, 1):
        z0, z1 = sorted([sz * 0.08, sz * 0.14])
        yield 'post', block(-0.14, 0.14, 0.96, 1.92, z0, z1)

    # 4. Winged Bhutanese carved lotus-scroll bracket capital (zhu, x=[-0.68, 0.68], y=[1.92, 2.26])
    # Center plane z=[-0.08, 0.08] steps cleanly over post tenon (y=2.18..2.26); wings flare gracefully!
    zhu_prof = [
        (-0.36, 1.92), (-0.08, 1.92), (-0.08, 2.18), (0.08, 2.18),
        (0.08, 1.92), (0.36, 1.92), (0.68, 2.12), (0.68, 2.26),
        (-0.68, 2.26), (-0.68, 2.12),
    ]
    yield 'zhu', extrude_profile(zhu_prof, 0.16)
    for sz in (-1, 1):
        z0, z1 = sorted([sz * 0.08, sz * 0.14])
        yield 'zhu', block(-0.42, 0.42, 1.92, 2.26, z0, z1)

    # 5. Longitudinal bridge gallery eaves purlin seated cleanly atop the winged zhu bracket (y=2.26..2.54)
    yield 'purlin', block(-1.25, 1.25, 2.26, 2.54, -0.14, 0.14)


def _river_and_fortress_gatehouses():
    """Turquoise Mo Chhu glacial river, riverbanks & twin 18m battered white Bhutanese Dzong gatehouses."""
    # Turquoise glacial river bed & riverbanks flanking the gorge (x < -14.5 & x > +14.5)
    yield 'river', block(-27.0, 27.0, -0.45, 0.0, -14.5, 14.5)
    for sx in (-1, 1):
        x0, x1 = sorted([sx * 14.2, sx * 27.0])
        yield 'bank', block(x0, x1, -0.45, 1.25, -14.5, 14.5)
        # Battered stone river-revetment embankment walls along the river edges
        rx0, rx1 = sorted([sx * 13.6, sx * 15.2])
        yield 'stone', block(rx0, rx1, -0.20, 2.40, -10.5, 10.5)
        # Approach stone causeway steps leading into each bridgehead tower portal!
        for k in range(5):
            st_x0, st_x1 = sorted([sx * (23.0 + k * 0.65), sx * (23.65 + k * 0.65)])
            yield 'stoneLight', block(st_x0, st_x1, 1.25, 4.10 - k * 0.55, -2.6, 2.6)

    # TWIN 18-METRE BATTERED BHUTANESE FORTRESS BRIDGEHEAD GATEHOUSES (x = +/- 19.2 m)!
    for sx in (-1, 1):
        tx = sx * 19.20
        # 1. Massive Battered Whitewashed Stone-and-Earth Dzong Base & Tower Shaft (y = 0.0 .. 12.2 m)
        # Tapered gently inward with height (half-width 4.35 -> 3.45, half-depth 5.15 -> 4.25),
        # leaving a vaulted monumental pass-through bridge tunnel along X (z in [-2.05, 2.05], y in [4.1, 8.2])!
        n_courses = 10
        for j in range(n_courses):
            t0, t1 = j / n_courses, (j + 1) / n_courses
            ya = 0.0 + 11.40 * t0
            yb = 0.0 + 11.40 * t1
            hw_x = 4.35 - 0.82 * t0
            hw_z = 5.15 - 0.82 * t0
            role = 'stone' if j < 2 else ('whitewash' if j % 2 == 0 else 'whitewashWarm')
            if 4.0 <= ya < 8.4:
                # Split into North & South piers flanking the central bridge portal tunnel (z = -2.05..2.05)!
                yield role, block(tx - hw_x, tx + hw_x, ya, yb, -hw_z, -2.05)
                yield role, block(tx - hw_x, tx + hw_x, ya, yb,  2.05,  hw_z)
            else:
                yield role, block(tx - hw_x, tx + hw_x, ya, yb, -hw_z, hw_z)

        # Heavy timber-framed Bhutanese portal architraves framing both ends of the gatehouse tunnel!
        for side_x in (-1, 1):
            px = tx + side_x * 3.85
            yield 'crimson', block(px - 0.24, px + 0.24, 4.10, 8.55, -2.35, -1.95)
            yield 'crimson', block(px - 0.24, px + 0.24, 4.10, 8.55,  1.95,  2.35)
            yield 'crimson', block(px - 0.28, px + 0.28, 8.15, 8.85, -2.55,  2.55)
            yield 'gold', block(px - 0.30, px + 0.30, 8.80, 9.05, -2.65, 2.65)

        # 2. Signature Carved Bhutanese Polychrome Rabsel Bay Windows on Front (-Z), Back (+Z) & Outer flanks!
        for sz in (-1, 1):
            wz = sz * 4.55
            yield 'crimson', block(tx - 2.35, tx + 2.35, 7.65, 10.65, wz - 0.55, wz + 0.55)
            yield 'ochre', block(tx - 2.45, tx + 2.45, 7.45, 7.75, wz - 0.65, wz + 0.65)
            yield 'ochre', block(tx - 2.45, tx + 2.45, 10.55, 10.85, wz - 0.65, wz + 0.65)
            # 3 dark trefoil window bays with painted turquoise/gold mullions!
            for wx_off in (-1.35, 0.0, 1.35):
                yield 'cedarDark', block(tx + wx_off - 0.45, tx + wx_off + 0.45, 8.05, 10.25, wz - 0.62, wz + 0.62)
                yield 'turquoise', block(tx + wx_off - 0.52, tx + wx_off + 0.52, 10.15, 10.45, wz - 0.66, wz + 0.66)

        # 3. Iconic Deep Maroon-Crimson Kemar Upper Frieze Band + Gilded Brass Bosses (y = 11.4 .. 12.75 m)!
        khw_x, khw_z = 3.55, 4.35
        yield 'kemar', block(tx - khw_x - 0.14, tx + khw_x + 0.14, 11.40, 12.65, -khw_z - 0.14, khw_z + 0.14)
        yield 'ochre', block(tx - khw_x - 0.24, tx + khw_x + 0.24, 12.65, 12.92, -khw_z - 0.24, khw_z + 0.24)
        # Golden brass khorlo medallions studding the kemar frieze!
        for bx in np.linspace(tx - khw_x + 0.4, tx + khw_x - 0.4, 5):
            for sz in (-1, 1):
                yield 'gold', block(bx - 0.18, bx + 0.18, 11.82, 12.22, sz * (khw_z + 0.08), sz * (khw_z + 0.24)) if sz > 0 else block(bx - 0.18, bx + 0.18, 11.82, 12.22, -(khw_z + 0.24), -(khw_z + 0.08))
        for bz in np.linspace(-khw_z + 0.5, khw_z - 0.5, 5):
            for ex in (-1, 1):
                gx0, gx1 = sorted([tx + ex * (khw_x + 0.08), tx + ex * (khw_x + 0.24)])
                yield 'gold', block(gx0, gx1, 11.82, 12.22, bz - 0.18, bz + 0.18)

        # 4. SIGNATURE FLOATING DOUBLE-PITCHED BHUTANESE SHINGLED TOWER ROOF (Jambthog, y = 12.9 .. 18.4 m!)
        # Open short wind-ventilating attic posts (shing-ka) holding the wide overhanging lower roof aloft!
        for px in np.linspace(tx - khw_x + 0.25, tx + khw_x - 0.25, 4):
            for pz in np.linspace(-khw_z + 0.25, khw_z - 0.25, 5):
                if abs(px - tx) < khw_x - 0.5 and abs(pz) < khw_z - 0.5:
                    continue
                yield 'post', block(px - 0.14, px + 0.14, 12.92, 14.15, pz - 0.14, pz + 0.14)
        # Lower sweeping gentle Bhutanese shingle roof (y = 13.75 .. 15.85, wide overhanging eaves)
        r1_x, r1_z = 5.45, 6.25
        for side_z in (-1, 1):
            for j in range(6):
                t = (j + _W) / 6.0
                zv = side_z * (r1_z * (1.0 - t) + 0.20 * t)
                yv = 13.75 + 2.05 * t + 0.16 * _V
                for i in range(10):
                    xa = tx - r1_x + (2.0 * r1_x) * (i / 10.0)
                    xb = tx - r1_x + (2.0 * r1_x) * ((i + 1) / 10.0)
                    xv = xa + (xb - xa) * _U
                    role = 'shingle' if (i + j) % 2 == 0 else 'shingleDark'
                    yield role, hex_solid(np.column_stack((xv, yv, zv)))
        # Upper floating Bhutanese clerestory lantern roof (jambthog crown, y = 15.65 .. 17.55) + Golden Serto Finials!
        for px in (-2.2, 0.0, 2.2):
            for pz in (-1.45, 1.45):
                yield 'crimson', block(tx + px - 0.12, tx + px + 0.12, 15.20, 16.45, pz - 0.12, pz + 0.12)
        r2_x, r2_z = 3.65, 2.75
        for side_z in (-1, 1):
            for j in range(4):
                t = (j + _W) / 4.0
                zv = side_z * (r2_z * (1.0 - t) + 0.12 * t)
                yv = 16.15 + 1.35 * t + 0.15 * _V
                for i in range(8):
                    xa = tx - r2_x + (2.0 * r2_x) * (i / 8.0)
                    xb = tx - r2_x + (2.0 * r2_x) * ((i + 1) / 8.0)
                    xv = xa + (xb - xa) * _U
                    yield ('goldRoof' if (i + j) % 2 == 0 else 'gold'), hex_solid(np.column_stack((xv, yv, zv)))
        yield 'gold', block(tx - r2_x - 0.2, tx + r2_x + 0.2, 17.45, 17.85, -0.22, 0.22)
        for gx in (tx - 2.6, tx, tx + 2.6):
            yield 'gold', cylinder_y(0.18, 17.80, 19.15, x=gx, z=0.0, sections=10)


def _cantilevered_log_bridge_and_gallery():
    """7-tier stepped blue-pine cantilever arms (shing-zam), clear-span deck & covered Bhutanese bridge gallery!"""
    # 1. SYMMETRICAL 7-TIER STEPPED CORBELLED PINE-LOG CANTILEVER ARMS (x = +/- 15.5 inward to +/- 5.8 m!)
    # 5 heavy parallel longitudinal pine logs per tier + transverse oak spacer-binders!
    log_zs = (-1.95, -0.98, 0.0, 0.98, 1.95)
    n_tiers = 7
    for sx in (-1, 1):
        for tier in range(n_tiers):
            y_bot = 1.15 + tier * 0.42
            y_top = y_bot + 0.28
            # Each successive tier reaches 1.45 m further out over the glacial river!
            reach_in = 14.50 - tier * 1.45
            anchor_x = 19.20
            x0, x1 = sorted([sx * anchor_x, sx * reach_in])
            role = ('cantilever_a', 'cantilever_b', 'cantilever_c')[tier % 3]
            for lz in log_zs:
                yield role, block(x0, x1, y_bot, y_top, lz - 0.16, lz + 0.16)
            # Transverse oak spacer-binders locking the 5 logs together cleanly on top of each tier!
            for bx in (sx * (reach_in + 0.45), sx * (reach_in + 1.85)):
                yield 'binder', block(bx - 0.18, bx + 0.18, y_top, y_top + 0.14, -2.35, 2.35)

    # 2. CENTRAL CLEAR-SPAN PINE STRINGER BEAMS (x = -7.8 .. +7.8 m) & FULL TIMBER BRIDGE DECK (y = 4.10 m)!
    for lz in log_zs:
        yield 'cantilever_c', block(-8.4, 8.4, 3.82, 4.16, lz - 0.18, lz + 0.18)
    # Transverse heavy pine bridge deck planks spanning across the entire 38 m clear passage!
    deck_xs = np.linspace(-18.6, 18.6, 62)
    for i in range(len(deck_xs) - 1):
        xa, xb = deck_xs[i], deck_xs[i + 1]
        yield ('purlin' if i % 2 == 0 else 'cantilever_b'), block(xa + 0.03, xb - 0.03, 4.16, 4.34, -2.45, 2.45)

    # 3. COVERED BHUTANESE TIMBER BRIDGE GALLERY: CRIMSON KA-ZHU LOTUS-BRACKET COLONNADE & BALUSTRADE!
    post_xs = np.linspace(-14.6, 14.6, 13)
    y_deck = 4.34
    y_eave = 7.75
    for sz in (-1, 1):
        pz = sz * 2.22
        # Continuous carved crimson-and-ochre bridge rail & lower balustrade panels!
        yield 'crimson', block(-15.2, 15.2, y_deck, y_deck + 0.34, pz - 0.16, pz + 0.16)
        yield 'ochre', block(-15.2, 15.2, y_deck + 1.05, y_deck + 1.24, pz - 0.14, pz + 0.14)
        yield 'purlin', block(-15.4, 15.4, y_eave + 0.30, y_eave + 0.62, pz - 0.18, pz + 0.18)
        yield 'kemar', block(-15.4, 15.4, y_eave + 0.62, y_eave + 0.92, pz - 0.22, pz + 0.22)
        for px in post_xs:
            # Crimson lotus-bracket gallery column (ka) + winged Bhutanese scroll capital (zhu)!
            yield 'post', block(px - 0.14, px + 0.14, y_deck, y_eave, pz - 0.14, pz + 0.14)
            yield 'zhu', block(px - 0.62, px + 0.62, y_eave, y_eave + 0.30, pz - 0.16, pz + 0.16)
            yield 'ochre', block(px - 0.72, px + 0.72, y_eave + 0.18, y_eave + 0.32, pz - 0.18, pz + 0.18)
        # Balustrade pickets between posts
        for bx in np.linspace(-14.2, 14.2, 48):
            yield 'turquoise', block(bx - 0.07, bx + 0.07, y_deck + 0.34, y_deck + 1.05, pz - 0.08, pz + 0.08)

    # Transverse tie-beams & king-post trusses inside the covered bridge gallery!
    for px in post_xs:
        yield 'purlin', block(px - 0.13, px + 0.13, y_eave + 0.25, y_eave + 0.55, -2.35, 2.35)
        yield 'post', block(px - 0.11, px + 0.11, y_eave + 0.55, y_eave + 2.25, -0.11, 0.11)
        yield 'cantilever_b', _beam_between([px, y_eave + 0.55, -2.4], [px, y_eave + 2.35, 0.0], 0.14, 0.16)
        yield 'cantilever_b', _beam_between([px, y_eave + 0.55,  2.4], [px, y_eave + 2.35, 0.0], 0.14, 0.16)

    # 4. SWEEPING PITCHED PINE-SHINGLE BRIDGE GALLERY ROOF + CENTRAL ELEVATED PAVILION LANTERN!
    # Main covered bridge gallery shingle roof (x = -15.6..15.6, y = 8.40 .. 10.45 m)
    for side_z in (-1, 1):
        for j in range(9):
            t = (j + _W) / 9.0
            zv = side_z * (3.65 * (1.0 - t) + 0.15 * t)
            yv = 8.40 + 2.05 * t + 0.15 * _V
            for i in range(36):
                xa = -15.6 + 31.2 * (i / 36.0)
                xb = -15.6 + 31.2 * ((i + 1) / 36.0)
                xv = xa + (xb - xa) * _U
                role = 'shingle' if (i + j) % 2 == 0 else 'shingleDark'
                yield role, hex_solid(np.column_stack((xv, yv, zv)))
    # Ridge timber cap & traditional Himalayan shingle-weighting stones along the gallery roof!
    yield 'kemar', block(-15.7, 15.7, 10.42, 10.76, -0.22, 0.22)
    for sx_s in np.linspace(-14.0, 14.0, 15):
        for sz_s in (-2.5, -1.4, 1.4, 2.5):
            ys_s = 8.55 + 2.05 * (1.0 - abs(sz_s) / 3.65)
            yield 'stoneLight', block(sx_s - 0.16, sx_s + 0.16, ys_s, ys_s + 0.18, sz_s - 0.14, sz_s + 0.14)

    # Central Raised Mid-Span Pavilion Crown (x = -3.8..3.8, y = 10.5..13.2 m) with Golden Serto Spire!
    for cx in (-3.2, -1.1, 1.1, 3.2):
        for cz in (-1.9, 1.9):
            yield 'crimson', block(cx - 0.13, cx + 0.13, 10.1, 11.45, cz - 0.13, cz + 0.13)
    yield 'kemar', block(-3.55, 3.55, 11.35, 11.75, -2.15, 2.15)
    for side_z in (-1, 1):
        for j in range(4):
            t = (j + _W) / 4.0
            zv = side_z * (2.95 * (1.0 - t) + 0.12 * t)
            yv = 11.65 + 1.45 * t + 0.14 * _V
            for i in range(8):
                xa = -4.2 + 8.4 * (i / 8.0)
                xb = -4.2 + 8.4 * ((i + 1) / 8.0)
                xv = xa + (xb - xa) * _U
                yield ('goldRoof' if (i + j) % 2 == 0 else 'gold'), hex_solid(np.column_stack((xv, yv, zv)))
    yield 'gold', block(-4.3, 4.3, 13.05, 13.42, -0.20, 0.20)
    yield 'gold', cylinder_y(0.22, 13.40, 14.95, x=0.0, z=0.0, sections=10)


def members():
    """Yield all solid watertight (role, trimesh.Trimesh) members of Bhutan Punakha Bazham Bridge & Gatehouses."""
    yield from _river_and_fortress_gatehouses()
    yield from _cantilevered_log_bridge_and_gallery()
