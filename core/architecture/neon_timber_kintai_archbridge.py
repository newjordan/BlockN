"""Iwakuni Kintaikyo Five-Span Segmented Timber Arch Bridge (1673, Yamaguchi, Japan).

Iconic 165 m five-arch wooden bridge spanning the Nishiki River in Y-up metres:
- Four battered boat-prow dressed-granite cutwater river piers (mizukiri) + twin
  stone riverbank abutments
- Three central 35 m self-supporting nail-free segmented cypress vault arches:
    5 parallel arch ribs (keta), each built from 5 staggered stepped-cantilever layers
    locked by transverse oak saddle beams (kuraki), forged iron clamping bands (kanagu),
    tapered oak wedges (kusabi), and soffit wind-bracing
- Two outer 30 m arched timber trestle spans on braced cypress bents
- Continuous stepped cypress pedestrian stair-deck (shiki-ita) following all 5 graceful
  humps, flanked by full-length timber koran balustrades with gilded bronze giboshi finials.
"""
from math import cos, pi, sin
import numpy as np
import trimesh

from core.architectural_geometry import extrude_profile
from .kigumi import _U, _V, _W, block, solid

PIER_XS = (-52.5, -17.5, 17.5, 52.5)
RIB_ZS = (-2.0, -1.0, 0.0, 1.0, 2.0)
DECK_HALF_Z = 2.65
PIER_TOP_Y = 2.80
ARCH_RISE = 5.20  # Graceful 5.2 m arch rise above piers -> crown at y = 8.0 m


def hex_solid(vertices):
    m = solid(vertices)
    if m.volume < 0.0:
        m.invert()
    return m


def cylinder_y(radius, y0, y1, x=0.0, z=0.0, sections=12):
    m = trimesh.creation.cylinder(radius=radius, height=y1 - y0, sections=sections)
    m.apply_transform([
        [1.0, 0.0, 0.0, x],
        [0.0, 0.0, 1.0, 0.5 * (y0 + y1)],
        [0.0, -1.0, 0.0, z],
        [0.0, 0.0, 0.0, 1.0],
    ])
    return m


def span_arch_y(x_local, half_span=17.5, rise=ARCH_RISE, base_y=PIER_TOP_Y):
    """Smooth parabolic soffit profile of one Kintaikyo segmented timber vault arch."""
    t = x_local / half_span
    return base_y + rise * (1.0 - t * t)


def kintai_arch_rib_joint():
    """Precision 1673 Kintaikyo 3-layer staggered cypress arch rib + kuraki + iron kanagu + wedges.

    Local frame centered at (0, 0, 0): rib runs along X, stacked layers along Y, transverse kuraki along Z:
    1. keta_lo  — bottom cypress arch lamina (y in [-0.54, -0.18]) with stepped shear key seat on top
    2. keta_mid — middle staggered lamina (y in [-0.18, +0.18]) with conjugate bottom key & top kuraki notch
    3. keta_hi  — upper arch lamina (y in [+0.18, +0.54]) stepped cleanly over kuraki & middle rib
    4. kuraki   — transverse oak saddle cross-beam along Z locking parallel arch ribs together
    5. kanagu_b / kanagu_t / kanagu_l / kanagu_r — forged wrought-iron clamping hoop wrapping the rib pack
    6. kusabi_l / kusabi_u — twin opposed tapered oak driving wedges cinching the iron hoop tight!
    """
    # 1. Lower lamina (keta_lo): x in [-1.80, +1.50], y in [-0.54, -0.18] with central shear notch
    lo_prof = [
        (-1.80, -0.54), (1.50, -0.54), (1.50, -0.18), (0.35, -0.18),
        (0.35, -0.26), (-0.35, -0.26), (-0.35, -0.18), (-1.80, -0.18),
    ]
    yield 'ketaLo', extrude_profile(lo_prof, 0.34)

    # 2. Middle staggered lamina (keta_mid): x in [-1.50, +1.80], bottom tongue drops into keta_lo at y=-0.26,
    # top cross-slot cut at x in [-0.14, 0.14] down to y=0.06 to lock the transverse kuraki saddle beam!
    mid_prof = [
        (-1.50, -0.18), (-0.35, -0.18), (-0.35, -0.26), (0.35, -0.26),
        (0.35, -0.18), (1.80, -0.18), (1.80, 0.18), (0.14, 0.18),
        (0.14, 0.06), (-0.14, 0.06), (-0.14, 0.18), (-1.50, 0.18),
    ]
    yield 'ketaMid', extrude_profile(mid_prof, 0.34)

    # 3. Upper staggered lamina (keta_hi): x in [-1.20, +2.00], bottom cross-slot at x in [-0.14, 0.14] up to y=0.26
    hi_prof = [
        (-1.20, 0.18), (-0.14, 0.18), (-0.14, 0.26), (0.14, 0.26),
        (0.14, 0.18), (2.00, 0.18), (2.00, 0.54), (-1.20, 0.54),
    ]
    yield 'ketaHi', extrude_profile(hi_prof, 0.34)

    # 4. Transverse oak saddle beam (kuraki) passing along Z through the x=[-0.14, 0.14], y=[0.06, 0.26] slot!
    yield 'kuraki', block(-0.14, 0.14, 0.06, 0.26, -1.35, 1.35)

    # 5. Forged wrought-iron clamping band (kanagu) encircling all 3 rib layers at x in [0.55, 0.85]
    yield 'iron', block(0.55, 0.85, -0.62, -0.54, -0.25, 0.25)   # bottom bar
    yield 'iron', block(0.55, 0.85,  0.64,  0.72, -0.25, 0.25)   # top bar (leaving 0.10 m wedge pocket)
    yield 'iron', block(0.55, 0.85, -0.62,  0.72, -0.25, -0.17)  # front strap cheek
    yield 'iron', block(0.55, 0.85, -0.62,  0.72,  0.17,  0.25)  # back strap cheek

    # 6. Twin opposed tapered oak driving wedges (kusabi) seated tightly inside y=[0.54, 0.64]
    for upper in (False, True):
        w = block(0.54, 0.86, 0.54, 0.64, -0.28, 0.28)
        mask = (w.vertices[:, 1] < 0.59) if upper else (w.vertices[:, 1] > 0.59)
        w.vertices[mask, 1] = 0.59 + 0.03 * w.vertices[mask, 2]
        yield 'kusabi', w


def _river_and_granite_piers():
    """Nishiki River bed, gravel shoal banks, stone abutments, and 4 boat-prow granite cutwater piers."""
    # Turquoise-blue Nishiki River water plane (y = -3.8 .. -3.2)
    yield 'river', block(-96.0, 96.0, -3.8, -3.2, -22.0, 22.0)

    # Riverbank gravel shoals & dressed stone end abutments (|x| >= 81.5)
    for s in (-1, 1):
        lo_b, hi_b = sorted((s * 76.0, s * 96.0))
        yield 'bank', block(lo_b, hi_b, -3.4, -1.8, -22.0, 22.0)
        lo_a, hi_a = sorted((s * 81.5, s * 96.0))
        yield 'stone', block(lo_a, hi_a, -1.8, PIER_TOP_Y + 0.4, -4.6, 4.6)
        yield 'stoneLight', block(lo_a, hi_a, PIER_TOP_Y + 0.4, PIER_TOP_Y + 0.72, -4.8, 4.8)
        # Approach stone walkway & low parapets on abutments
        for sz in (-1, 1):
            yield 'stone', block(lo_a, hi_a, PIER_TOP_Y + 0.72, PIER_TOP_Y + 1.65,
                                 sz * 3.1 - 0.35, sz * 3.1 + 0.35)

    # Four iconic Kintaikyo boat-prow dressed-granite cutwater piers (mizukiri) at x in PIER_XS!
    for px in PIER_XS:
        # 8 battered masonry courses tapering gently upward from y = -3.6 to y = PIER_TOP_Y (2.8 m)
        n_c = 8
        for j in range(n_c):
            t0, t1 = j / n_c, (j + 1) / n_c
            y0 = -3.6 + (PIER_TOP_Y + 3.6) * t0
            y1 = -3.6 + (PIER_TOP_Y + 3.6) * t1
            hw_x = 2.65 - 0.55 * t0
            hw_z = 3.85 - 0.45 * t0
            prow = 2.35 - 0.35 * t0
            # Boat-prow hexagonal pier profile (pointed upstream & downstream cutwaters along +/- Z!)
            prof = [
                (-hw_x, -hw_z), (0.0, -hw_z - prow), (hw_x, -hw_z),
                (hw_x,   hw_z), (0.0,  hw_z + prow), (-hw_x,  hw_z),
            ]
            pm = extrude_profile(prof, y1 - y0)
            # Rotate XY polygon extruded along Z -> XZ plan extruded along Y!
            vx, vy, vz = pm.vertices.T
            pm.vertices = np.column_stack((vx + px, vz + 0.5 * (y0 + y1), vy))
            if pm.volume < 0.0:
                pm.invert()
            yield ('stone' if j % 2 == 0 else 'stoneLight'), pm

        # Heavy granite pier cap & angled stone skewback seats receiving the wooden arch ribs
        yield 'stoneCap', block(px - 2.35, px + 2.35, PIER_TOP_Y - 0.10, PIER_TOP_Y + 0.25, -3.65, 3.65)
        for sx in (-1, 1):
            yield 'stone', block(px + sx * 1.45 - 0.45, px + sx * 1.45 + 0.45,
                                 PIER_TOP_Y + 0.25, PIER_TOP_Y + 0.85, -2.55, 2.55)


def _central_vault_arch(x_center, half_span=17.5):
    """One 35 m self-supporting nail-free segmented cypress vault arch with 5 ribs, 5 layers & deck."""
    n_seg = 20
    seg_w = (2.0 * half_span) / n_seg
    layer_h = 0.22

    # 1. Five parallel segmented cypress arch ribs (keta), each built from 5 stepped-cantilever layers!
    for rz in RIB_ZS:
        for i in range(n_seg):
            xl0 = -half_span + i * seg_w
            xl1 = xl0 + seg_w
            # Authentic Kintaikyo thickening toward pier haunches: 5 layers near piers, 3 layers at crown!
            dist_frac = abs(0.5 * (xl0 + xl1)) / half_span
            n_layers = 5 if dist_frac > 0.45 else (4 if dist_frac > 0.20 else 3)
            y0 = span_arch_y(xl0, half_span)
            y1 = span_arch_y(xl1, half_span)
            for lay in range(n_layers):
                # Layers step downward into the haunch soffit as you approach the piers!
                dy = (2 - lay) * layer_h
                rib = hex_solid(np.column_stack((
                    x_center + xl0 + seg_w * _U,
                    y0 + (y1 - y0) * _U + dy + (layer_h - 0.015) * _V,
                    rz - 0.14 + 0.28 * _W,
                )))
                role = ('ketaLo', 'ketaMid', 'ketaHi')[(lay + i) % 3]
                yield role, rib

    # 2. Transverse oak saddle beams (kuraki), forged iron clamping hoops (kanagu) & soffit wind-braces!
    for i in range(1, n_seg):
        xl = -half_span + i * seg_w
        yc = span_arch_y(xl, half_span)
        # Transverse kuraki beam tying all 5 parallel arch ribs across z in [-2.45, +2.45]
        yield 'kuraki', block(x_center + xl - 0.11, x_center + xl + 0.11, yc + 0.12, yc + 0.34, -2.45, 2.45)
        # Forged wrought-iron clamping hoops (kanagu) cinching each rib at every cross-beam station
        for rz in RIB_ZS:
            yield 'iron', block(x_center + xl - 0.14, x_center + xl + 0.14, yc - 0.26, yc + 0.56, rz - 0.18, rz + 0.18)
        # Diagonal wind-bracing struts under the arch soffit between outer and center ribs
        if i < n_seg - 1:
            xl_next = xl + seg_w
            yn = span_arch_y(xl_next, half_span)
            for sz in (-1, 1):
                wb = hex_solid(np.column_stack((
                    x_center + xl + seg_w * _U,
                    yc - 0.16 + (yn - yc) * _U + 0.14 * _V,
                    sz * (2.0 * _U) + (-0.07 + 0.14 * _W),
                )))
                yield 'brace', wb

    # 3. Stepped Cypress Pedestrian Stair-Deck (Shiki-Ita) & Traditional Koran Balustrades!
    n_treads = 84
    tw = (2.0 * half_span) / n_treads
    for k in range(n_treads):
        xl0 = -half_span + k * tw
        xl1 = xl0 + tw
        ym = span_arch_y(0.5 * (xl0 + xl1), half_span) + 0.66
        yield ('tread' if k % 2 == 0 else 'board'), block(
            x_center + xl0, x_center + xl1 - 0.02, ym - 0.16, ym, -DECK_HALF_Z, DECK_HALF_Z
        )

    # Full-span timber koran parapet balustrades with gilded bronze giboshi post finials!
    n_rail = 14
    rw = (2.0 * half_span) / n_rail
    for sz in (-1, 1):
        gz = sz * (DECK_HALF_Z - 0.14)
        for i in range(n_rail + 1):
            xl = -half_span + i * rw
            yb = span_arch_y(xl, half_span) + 0.64
            # Vertical balustrade post (tsuka)
            yield 'railPost', block(x_center + xl - 0.08, x_center + xl + 0.08, yb, yb + 1.12, gz - 0.08, gz + 0.08)
            # Gilded bronze giboshi jewel finial at crown and pier posts
            if i in (0, n_rail // 2, n_rail):
                yield 'gold', cylinder_y(0.11, yb + 1.12, yb + 1.44, x=x_center + xl, z=gz, sections=10)
            if i < n_rail:
                xl2 = xl + rw
                yb2 = span_arch_y(xl2, half_span) + 0.64
                # Curved top kasagi handrail & mid hirageta rail following the sweeping arch curve!
                for ry_off, rh in ((0.54, 0.09), (1.06, 0.12)):
                    bar = hex_solid(np.column_stack((
                        x_center + xl + rw * _U,
                        yb + ry_off + (yb2 - yb) * _U + rh * _V,
                        gz - 0.08 + 0.16 * _W,
                    )))
                    yield 'rail', bar


def _outer_trestle_span(side):
    """Outer 30 m gently-arched timber trestle approach span on braced cypress bents (side = -1 or +1)."""
    x_pier = side * 52.5
    x_abut = side * 82.0
    x_mid = 0.5 * (x_pier + x_abut)
    half_s = 0.5 * abs(x_abut - x_pier)  # 14.75 m
    rise = 3.25

    # 1. Three river-shoal braced cypress trestle bents supporting the outer arched span
    for frac in (-0.50, 0.0, 0.50):
        bx = x_mid + frac * half_s
        y_top = span_arch_y(frac * half_s, half_s, rise=rise, base_y=PIER_TOP_Y)
        # Stone pad foundation footing in shallow riverbank
        yield 'stone', block(bx - 0.65, bx + 0.65, -3.5, -1.65, -2.75, 2.75)
        # 5 cypress trestle posts (kyakuchu) rising from stone pad up to arch ribs
        for rz in RIB_ZS:
            yield 'ketaLo', cylinder_y(0.18, -1.65, y_top + 0.25, x=bx, z=rz, sections=10)
        # Horizontal nuki cross-ties & diagonal X-braces stiffening the trestle bent
        for ny in (-0.4, 1.4, y_top - 0.35):
            if ny < y_top:
                yield 'kuraki', block(bx - 0.12, bx + 0.12, ny, ny + 0.24, -2.55, 2.55)
        for d in (-1, 1):
            xb = hex_solid(np.column_stack((
                bx - 0.08 + 0.16 * _U,
                -0.4 + (y_top - 0.35) * _W + 0.18 * _V,
                d * (-2.1 + 4.2 * _W),
            )))
            yield 'brace', xb

    # 2. Five arched cypress stringer girders, deck treads & koran balustrades matching central spans
    n_seg = 12
    seg_w = (2.0 * half_s) / n_seg
    for rz in RIB_ZS:
        for i in range(n_seg):
            xl0 = -half_s + i * seg_w
            xl1 = xl0 + seg_w
            y0 = span_arch_y(xl0, half_s, rise=rise, base_y=PIER_TOP_Y)
            y1 = span_arch_y(xl1, half_s, rise=rise, base_y=PIER_TOP_Y)
            yield ('ketaMid' if i % 2 == 0 else 'ketaHi'), hex_solid(np.column_stack((
                x_mid + xl0 + seg_w * _U,
                y0 + (y1 - y0) * _U + 0.45 * _V,
                rz - 0.14 + 0.28 * _W,
            )))
    n_treads = 64
    tw = (2.0 * half_s) / n_treads
    for k in range(n_treads):
        xl0 = -half_s + k * tw
        xl1 = xl0 + tw
        ym = span_arch_y(0.5 * (xl0 + xl1), half_s, rise=rise, base_y=PIER_TOP_Y) + 0.64
        yield ('tread' if k % 2 == 0 else 'board'), block(
            x_mid + xl0, x_mid + xl1 - 0.02, ym - 0.16, ym, -DECK_HALF_Z, DECK_HALF_Z
        )
    for sz in (-1, 1):
        gz = sz * (DECK_HALF_Z - 0.14)
        for i in range(n_seg + 1):
            xl = -half_s + i * seg_w
            yb = span_arch_y(xl, half_s, rise=rise, base_y=PIER_TOP_Y) + 0.62
            yield 'railPost', block(x_mid + xl - 0.08, x_mid + xl + 0.08, yb, yb + 1.10, gz - 0.08, gz + 0.08)
            if i in (0, n_seg // 2, n_seg):
                yield 'gold', cylinder_y(0.11, yb + 1.10, yb + 1.42, x=x_mid + xl, z=gz, sections=10)
            if i < n_seg:
                xl2 = xl + seg_w
                yb2 = span_arch_y(xl2, half_s, rise=rise, base_y=PIER_TOP_Y) + 0.62
                for ry_off, rh in ((0.54, 0.09), (1.04, 0.12)):
                    yield 'rail', hex_solid(np.column_stack((
                        x_mid + xl + seg_w * _U,
                        yb + ry_off + (yb2 - yb) * _U + rh * _V,
                        gz - 0.08 + 0.16 * _W,
                    )))


def members():
    """Yield all solid watertight (role, trimesh.Trimesh) members of Iwakuni Kintaikyo Bridge."""
    yield from _river_and_granite_piers()
    # Three soaring central 35 m self-supporting segmented timber vault arches!
    for x_center in (-35.0, 0.0, 35.0):
        yield from _central_vault_arch(x_center, half_span=17.5)
    # Two outer 30 m arched timber trestle spans!
    for side in (-1, 1):
        yield from _outer_trestle_span(side)
