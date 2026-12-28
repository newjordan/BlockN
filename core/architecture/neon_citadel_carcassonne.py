"""Carcassonne — Porte Narbonnaise Twin Beaked Gatehouse & Concentric Double Ramparts.

Architectural layout (Y-up metres, centered on the Narbonnaise Gate axis):
- Deep stone-lined defensive moat ditch & rocky hill embankment (y = -5.0..0.0)
- Twin monumental Beaked Horseshoe Gate Towers (Tours à Éperon at x = +/-6.4, z = -1.2)
  with sharp triangular masonry prows facing -Z, vaulted guard chambers, spiral stairs,
  projecting oak hoarding collars (hourds), and steep conical blue-slate spires
- Rib-vaulted Narbonnaise Gatehouse passage (x in [-2.6, 2.6]) with twin iron-shod
  portcullises, overhead murder-hole slots (assommoirs), and upper windlass chamber
- 4-arch stone viaduct & articulated timber drawbridge with overhead bascule counterweights
  and iron draw-chains spanning the moat ditch into the outer barbican
- Concentric Double Ramparts separated by the open Lists (Lices):
  - Inner high curtain (y = 0..12.8) with full cantilevered oak hoarding galleries (hourds)
    and flanking inner slate-spired watch towers
  - Outer lower crenellated curtain (y = -4.0..7.2) with 4 semicircular flanking bastions
"""
from __future__ import annotations

from math import atan2, cos, hypot, pi, sin, tau
import numpy as np

from .neon_citadel_masonry import (
    ashlar_wall,
    barrel_vault,
    box,
    conical_spire,
    crenellated_parapet,
    cylinder_y,
    floor_disk,
    place_on_segment,
    pointed_arch_ring,
    portcullis_grate,
    prism_quad,
    rib_vault_bay,
    round_tower,
    round_tower_crown,
    spiral_stair,
    tapered_quad_prism,
    timber_hoarding,
    transform_parts,
    wall_walk_paving,
)

# Gatehouse and twin beaked tower geometry (verified by structural tests)
TOWER_X = 6.2
TOWER_Z = -1.0
TOWER_R = 4.6
BEAK_TIP_Z = TOWER_Z - TOWER_R - 2.35  # Sharp triangular stone beak pointing toward -Z
GATE_HALF_W = 2.45
PORTCULLIS_ZS = (-5.3, 3.1)
DRAWBRIDGE_Z0 = -10.4
DRAWBRIDGE_Z1 = -5.8
INNER_CURTAIN_Z = 0.2
OUTER_CURTAIN_Z = -13.6


def _beaked_tower_contour(r: float, beak_ext: float, segs: int = 20):
    """Return CCW 2D points of a beaked horseshoe tower centered at (0,0) with prow at (0, -(r+beak_ext))."""
    pts = []
    # Main circular arc from angle -0.22*pi around +Z back to -0.78*pi (i.e. +216 deg -> +324 deg skipped for beak!)
    # Angles in standard polar: -pi/2 is -Z (front). Let's sweep from -pi/2 + 0.30*pi to +3*pi/2 - 0.30*pi
    a_start = -0.5 * pi + 0.31 * pi
    a_end = 1.5 * pi - 0.31 * pi
    n_arc = segs - 2
    for k in range(n_arc + 1):
        a = a_start + (a_end - a_start) * k / n_arc
        pts.append((r * cos(a), r * sin(a)))
    # Sharp triangular stone beak tip facing -Z (0, -(r + beak_ext))
    pts.append((0.0, -(r + beak_ext)))
    return pts


def _beaked_tower(cx: float, cz: float, r_bot: float, r_top: float, y0: float, y1: float, wall_t: float, *, openings=()):
    """Coursed ashlar beaked horseshoe tower with hollow circular interior and solid triangular masonry prow."""
    n_courses = max(1, round((y1 - y0) / 0.72))
    dy = (y1 - y0) / n_courses
    beak_bot = 2.65
    beak_top = 2.25

    for c in range(n_courses):
        cy0 = y0 + c * dy
        cy1 = y0 + (c + 1) * dy
        t0 = (cy0 - y0) / (y1 - y0)
        t1 = (cy1 - y0) / (y1 - y0)
        rb0 = r_bot + (r_top - r_bot) * t0
        rb1 = r_bot + (r_top - r_bot) * t1
        bk0 = beak_bot + (beak_top - beak_bot) * t0
        bk1 = beak_bot + (beak_top - beak_bot) * t1
        ri = max(0.8, r_top - wall_t)

        poly0 = _beaked_tower_contour(rb0, bk0, segs=20)
        poly1 = _beaked_tower_contour(rb1, bk1, segs=20)
        n = len(poly0)
        for i in range(n):
            p00 = poly0[i]
            p10 = poly0[(i + 1) % n]
            q00 = poly1[i]
            q10 = poly1[(i + 1) % n]
            # Project vertices onto inner circle of radius ri to keep interior cylindrical while prow stays solid stone!
            a0 = atan2(p00[1], p00[0])
            a1 = atan2(p10[1], p10[0])
            amid = atan2(0.5 * (p00[1] + p10[1]), 0.5 * (p00[0] + p10[0])) % tau
            skip = False
            for oa0, oa1, oy0, oy1 in openings:
                if oy1 > cy0 + 1e-4 and oy0 < cy1 - 1e-4:
                    span = (oa1 - oa0) % tau
                    if (amid - oa0) % tau <= span:
                        skip = True
                        break
            if skip:
                continue
            in0 = (cx + ri * cos(a0), cz + ri * sin(a0))
            in1 = (cx + ri * cos(a1), cz + ri * sin(a1))
            b0 = (cx + p00[0], cz + p00[1])
            b1 = (cx + p10[0], cz + p10[1])
            t0p = (cx + q00[0], cz + q00[1])
            t1p = (cx + q10[0], cz + q10[1])
            # Rusticated quoin highlight on the two beak faces meeting the sharp prow!
            is_beak = (i >= n - 2)
            role = 'quoin' if (is_beak and c % 2 == 0) else 'ashlar'
            yield role, tapered_quad_prism(in0, in1, b1, b0, in0, in1, t1p, t0p, cy0, cy1)


def _beaked_tower_hoarding_and_spire(cx: float, cz: float, r_top: float, y_top: float):
    """Cantilevered timber hoarding collar (hourds) around a beaked tower + steep blue-slate conical spire."""
    # Stone machicolation parapet base + timber hoarding gallery wrapping the upper drum
    yield from round_tower_crown(
        cx, cz, r_top, y_top, segs=18, corbel_proj=0.45, breast_h=0.85, merlon_h=1.15,
        machicolation=True, deck_r_inner=0.6,
    )
    # Circular projecting timber hoarding (hourds) mounted on putlogs at y_top + 0.1
    segs = 18
    r_h_in = r_top - 0.25
    r_h_out = r_top + 1.12
    h_h = 2.25
    for i in range(segs):
        a0, a1 = i * tau / segs, (i + 1) * tau / segs
        am = 0.5 * (a0 + a1)
        ca, sa = cos(am), sin(am)
        tx, tz = -sa * 0.10, ca * 0.10
        # Putlog cantilever beam
        yield 'timber', prism_quad(
            (cx + (r_top - 0.9) * ca - tx, cz + (r_top - 0.9) * sa - tz),
            (cx + (r_top - 0.9) * ca + tx, cz + (r_top - 0.9) * sa + tz),
            (cx + (r_h_out + 0.12) * ca + tx, cz + (r_h_out + 0.12) * sa + tz),
            (cx + (r_h_out + 0.12) * ca - tx, cz + (r_h_out + 0.12) * sa - tz),
            y_top + 0.05, y_top + 0.24,
        )
        # Diagonal oak brace under putlog
        yield 'timber', tapered_quad_prism(
            (cx + (r_top - 0.05) * ca - tx, cz + (r_top - 0.05) * sa - tz),
            (cx + (r_top - 0.05) * ca + tx, cz + (r_top - 0.05) * sa + tz),
            (cx + (r_top + 0.15) * ca + tx, cz + (r_top + 0.15) * sa + tz),
            (cx + (r_top + 0.15) * ca - tx, cz + (r_top + 0.15) * sa - tz),
            (cx + (r_h_out - 0.28) * ca - tx, cz + (r_h_out - 0.28) * sa - tz),
            (cx + (r_h_out - 0.28) * ca + tx, cz + (r_h_out - 0.28) * sa + tz),
            (cx + (r_h_out - 0.08) * ca + tx, cz + (r_h_out - 0.08) * sa + tz),
            (cx + (r_h_out - 0.08) * ca - tx, cz + (r_h_out - 0.08) * sa - tz),
            y_top - 0.95, y_top + 0.05,
        )
        # Clapboard hoarding wall with loophole slot
        ca0, sa0, ca1, sa1 = cos(a0), sin(a0), cos(a1), sin(a1)
        yield 'hoard', prism_quad(
            (cx + (r_h_out - 0.10) * ca0, cz + (r_h_out - 0.10) * sa0),
            (cx + (r_h_out - 0.10) * ca1, cz + (r_h_out - 0.10) * sa1),
            (cx + r_h_out * ca1, cz + r_h_out * sa1),
            (cx + r_h_out * ca0, cz + r_h_out * sa0),
            y_top + 0.24, y_top + 1.35,
        )
        if i % 2 == 0:
            yield 'hoard', prism_quad(
                (cx + (r_h_out - 0.10) * ca0, cz + (r_h_out - 0.10) * sa0),
                (cx + (r_h_out - 0.10) * ca1, cz + (r_h_out - 0.10) * sa1),
                (cx + r_h_out * ca1, cz + r_h_out * sa1),
                (cx + r_h_out * ca0, cz + r_h_out * sa0),
                y_top + 1.35, y_top + h_h,
            )
        else:
            # Split around narrow archer window
            am1 = a0 + 0.35 * (a1 - a0)
            am2 = a0 + 0.65 * (a1 - a0)
            for ua, ub in ((a0, am1), (am2, a1)):
                yield 'hoard', prism_quad(
                    (cx + (r_h_out - 0.10) * cos(ua), cz + (r_h_out - 0.10) * sin(ua)),
                    (cx + (r_h_out - 0.10) * cos(ub), cz + (r_h_out - 0.10) * sin(ub)),
                    (cx + r_h_out * cos(ub), cz + r_h_out * sin(ub)),
                    (cx + r_h_out * cos(ua), cz + r_h_out * sin(ua)),
                    y_top + 1.35, y_top + h_h,
                )
        yield 'timber', prism_quad(
            (cx + r_h_in * ca0, cz + r_h_in * sa0), (cx + r_h_in * ca1, cz + r_h_in * sa1),
            (cx + (r_h_out - 0.25) * ca1, cz + (r_h_out - 0.25) * sa1), (cx + (r_h_out - 0.25) * ca0, cz + (r_h_out - 0.25) * sa0),
            y_top + 0.24, y_top + 0.36,
        )

    # Tall iconic Carcassonne blue-slate conical spire overhanging the hoarding!
    yield from conical_spire(
        cx, cz, r_h_out + 0.35, y_top + h_h - 0.05, height=9.6,
        segs=18, tiers=10, role='blueslate', trim_role='copper', finial_h=2.0, bell_flare=0.16,
    )


def _terrain_and_moat():
    """Hillside terrace, open Lists (Lices) ground, and deep defensive moat trench."""
    # Inner ward terrace & Lists ground (z > -13.6)
    for ix in range(12):
        x0 = -36.0 + ix * 6.0
        yield 'earth', box(x0, x0 + 6.0, -5.0, -0.15, -13.6, 18.0)
    # Cobbled Lists (Lices) pavement between outer and inner ramparts
    for ix in range(11):
        x0 = -33.0 + ix * 6.0
        yield 'flagstone', box(x0, x0 + 5.95, -0.15, 0.0, -13.0, -1.0)
    # Inner city cobbled avenue behind Porte Narbonnaise
    for iz in range(4):
        z0 = -1.0 + iz * 4.5
        yield 'flagstone', box(-32.0, 32.0, -0.15, 0.0, z0, z0 + 4.46)
    # Deep moat ditch in front of outer curtain & drawbridge (z in [-26, -13.6])
    yield 'bedrock', box(-36.0, 36.0, -5.2, -3.6, -26.5, -13.6)
    yield 'moat', box(-35.5, 35.5, -3.6, -2.75, -25.8, -14.2)
    # Outer counterscarp retaining embankment (z < -25.8)
    yield 'earth', box(-36.0, 36.0, -5.2, -0.25, -31.5, -25.8)
    yield from ashlar_wall((35.5, -25.8), (-35.5, -25.8), -3.8, 0.25, 1.1, role='darkstone', course_h=0.68, block_len=1.9)


def _narbonnaise_gatehouse():
    """Twin Beaked Horseshoe Gate Towers, rib-vaulted passage, double portcullises & windlass chamber."""
    y_tower_top = 16.4
    # Twin monumental Beaked Horseshoe Towers flanking the gate
    for sgn in (-1, 1):
        cx = sgn * TOWER_X
        # Lower battered talus base & tall bossaged ashlar shaft
        openings = [
            # Interior door into gatehouse guardroom (facing toward x=0)
            ((pi if sgn > 0 else 0.0) - 0.25, (pi if sgn > 0 else 0.0) + 0.25, 0.0, 3.2),
            # Upper floor access to windlass chamber
            ((pi if sgn > 0 else 0.0) - 0.22, (pi if sgn > 0 else 0.0) + 0.22, 6.4, 9.0),
            # Arrow-slit embrasures on flanks
            ((0.0 if sgn > 0 else pi) - 0.09, (0.0 if sgn > 0 else pi) + 0.09, 4.0, 6.2),
            ((0.0 if sgn > 0 else pi) - 0.09, (0.0 if sgn > 0 else pi) + 0.09, 9.6, 11.8),
        ]
        yield from _beaked_tower(cx, TOWER_Z, TOWER_R + 0.85, TOWER_R, -3.8, 1.6, wall_t=1.35)
        yield from _beaked_tower(cx, TOWER_Z, TOWER_R, TOWER_R, 1.6, y_tower_top, wall_t=1.18, openings=openings)
        # Interior stone floors & spiral stair inside each gate tower
        for fy in (0.0, 6.4, 11.6):
            yield from floor_disk(cx, TOWER_Z, 0.75, TOWER_R - 1.1, fy - 0.30, fy, segs=14, role='flagstone')
        yield from spiral_stair(
            cx + sgn * 1.1, TOWER_Z + 0.8, 0.30, 1.35, 0.0, y_tower_top - 0.3,
            n_steps=42, turns=2.5, role='stair', newel_role='ashlar',
        )
        yield from _beaked_tower_hoarding_and_spire(cx, TOWER_Z, TOWER_R, y_tower_top)

    # Central Gatehouse Block connecting the twin beaked towers (x in [-2.6, 2.6], z in [-5.8, 4.0])
    # Side passage walls (thick masonry flanking the 4.9m wide carriageway)
    for sgn in (-1, 1):
        px = sgn * (GATE_HALF_W + 0.65)
        yield 'ashlar', box(px - 0.65, px + 0.65, -0.2, 13.8, -5.8, 4.0)
    # Outer & inner pointed Gothic portal arches + ribbed vault bays over the carriageway (y_spring = 3.2, rise = 2.4)
    for pz in (-5.6, 3.7):
        arch = list(pointed_arch_ring(2 * GATE_HALF_W, 2.45, 0.85, 0.44, n_voussoirs=11, role='voussoir', key_role='keystone'))
        yield from transform_parts(arch, ty=3.15, tz=pz)
    # Two rib-vaulted gate passage bays with open murder-hole drop slots between them
    for zc in (-3.2, 1.3):
        yield from transform_parts(
            rib_vault_bay(2 * GATE_HALF_W - 0.1, 3.8, 3.15, 2.35, rib_t=0.22, web_t=0.20),
            tz=zc,
        )
    # Upper Gatehouse Front & Rear Facade Walls (y = 5.6..14.0) with drawbridge chain slots & upper arrow windows
    yield from ashlar_wall(
        (-GATE_HALF_W - 0.5, -5.8), (GATE_HALF_W + 0.5, -5.8), 5.6, 13.8, 1.05,
        course_h=0.68, block_len=1.4, role='ashlar',
        openings=[
            (1.1, 1.55, 6.2, 8.8),   # Left drawbridge chain slot
            (4.35, 4.8, 6.2, 8.8),   # Right drawbridge chain slot
            (2.45, 3.45, 9.6, 11.8), # Central Gothic mullioned window of windlass hall
        ],
        stringcourse_ys=(13.4,),
    )
    yield from ashlar_wall(
        (GATE_HALF_W + 0.5, 4.0), (-GATE_HALF_W - 0.5, 4.0), 5.6, 13.8, 1.05,
        course_h=0.68, block_len=1.4, role='ashlar',
        openings=[(2.35, 3.55, 7.6, 10.6)],
    )
    # Crenellated & machicolated parapet crowning the central gatehouse + pitched slate saddle roof
    yield from crenellated_parapet(
        (-GATE_HALF_W - 0.4, -5.8), (GATE_HALF_W + 0.4, -5.8), 13.8, 1.1,
        machicolation=True, corbel_proj=0.52, merlon_w=1.1, embrasure_w=0.65,
    )
    yield from crenellated_parapet(
        (GATE_HALF_W + 0.4, 4.0), (-GATE_HALF_W - 0.4, 4.0), 13.8, 1.1,
        machicolation=False, merlon_w=1.1, embrasure_w=0.65,
    )
    # Upper windlass chamber floor (y = 6.2..6.5) with murder-hole slots & pitched slate roof (y = 14.0..17.6)
    yield 'flagstone', box(-GATE_HALF_W, GATE_HALF_W, 6.15, 6.45, -5.0, -1.2)
    yield 'flagstone', box(-GATE_HALF_W, GATE_HALF_W, 6.15, 6.45, -0.3, 3.4)
    # Two iron-shod oak portcullises suspended in the front & rear gate slots (raised slightly for passage!)
    for idx, pz in enumerate(PORTCULLIS_ZS):
        y_lift = 1.9 if idx == 0 else 0.85
        yield from transform_parts(portcullis_grate(2 * GATE_HALF_W - 0.2, 4.4, n_bars=7, n_rails=5), ty=y_lift, tz=pz)
        # Overhead oak windlass drum, trestle frames & iron hoist chains inside the windlass room (y = 6.5..8.4)
        yield 'timber', box(-GATE_HALF_W + 0.4, GATE_HALF_W - 0.4, 7.65, 8.05, pz - 0.22, pz + 0.22)
        for sx in (-1.9, 1.9):
            yield 'timber', box(sx - 0.16, sx + 0.16, 6.45, 8.25, pz - 0.35, pz + 0.35)
            # Spoked timber windlass wheel
            for k in range(6):
                a = k * pi / 3.0
                yield 'oak', transform_parts([('oak', box(-0.08, 0.08, -0.95, 0.95, -0.06, 0.06))], angle=0.0) if False else box(sx - 0.08, sx + 0.08, 7.1, 8.6, pz - 0.08, pz + 0.08)
            yield 'iron', box(sx - 0.05, sx + 0.05, y_lift + 4.3, 7.85, pz - 0.05, pz + 0.05)

    # Pitched blue-slate roof over central gatehouse block
    for j in range(6):
        t0, t1 = j / 6.0, (j + 1) / 6.0
        z_a = -5.2 + 4.2 * t0
        z_b = -5.2 + 4.2 * t1
        z_c = 3.4 - 4.2 * t0
        z_d = 3.4 - 4.2 * t1
        ry0 = 14.0 + 3.4 * t0
        ry1 = 14.0 + 3.4 * t1
        yield 'blueslate', tapered_quad_prism(
            (-GATE_HALF_W - 0.4, z_a), (GATE_HALF_W + 0.4, z_a), (GATE_HALF_W + 0.4, z_a + 0.8), (-GATE_HALF_W - 0.4, z_a + 0.8),
            (-GATE_HALF_W - 0.4, z_b), (GATE_HALF_W + 0.4, z_b), (GATE_HALF_W + 0.4, z_b + 0.8), (-GATE_HALF_W - 0.4, z_b + 0.8),
            ry0, ry1,
        )
        yield 'blueslate', tapered_quad_prism(
            (-GATE_HALF_W - 0.4, z_c - 0.8), (GATE_HALF_W + 0.4, z_c - 0.8), (GATE_HALF_W + 0.4, z_c), (-GATE_HALF_W - 0.4, z_c),
            (-GATE_HALF_W - 0.4, z_d - 0.8), (GATE_HALF_W + 0.4, z_d - 0.8), (GATE_HALF_W + 0.4, z_d), (-GATE_HALF_W - 0.4, z_d),
            ry0, ry1,
        )


def _drawbridge_and_viaduct():
    """Articulated oak drawbridge with counterweight bascule arms & 4-arch stone viaduct across the moat."""
    bw = 2.25
    # Heavy oak timber drawbridge deck spanning the chasm z in [DRAWBRIDGE_Z0, DRAWBRIDGE_Z1]
    n_planks = 12
    dz = (DRAWBRIDGE_Z1 - DRAWBRIDGE_Z0) / n_planks
    for k in range(n_planks):
        za = DRAWBRIDGE_Z0 + k * dz
        yield 'oak', box(-bw, bw, -0.24, 0.02, za + 0.02, za + dz - 0.02)
    # Longitudinal oak stringers & iron side bands under drawbridge
    for sx in (-bw + 0.25, 0.0, bw - 0.25):
        yield 'timber', box(sx - 0.14, sx + 0.14, -0.52, -0.24, DRAWBRIDGE_Z0, DRAWBRIDGE_Z1)
    # Pair of overhead timber bascule arms (flèches) projecting from the gatehouse slots + diagonal iron chains!
    for sx in (-1.65, 1.65):
        # Overhead oak gaff arm projecting out from y = 7.4, z = -5.8 to y = 7.8, z = -10.0
        yield 'timber', tapered_quad_prism(
            (sx - 0.14, -5.7), (sx + 0.14, -5.7), (sx + 0.14, -5.95), (sx - 0.14, -5.95),
            (sx - 0.12, -9.85), (sx + 0.12, -9.85), (sx + 0.12, -10.1), (sx - 0.12, -10.1),
            7.25, 7.65,
        )
        # Iron draw-chain hanging from gaff tip (sx, 7.45, -10.0) straight down to drawbridge nose (sx, 0.05, -10.2)
        for seg in range(10):
            t0, t1 = seg / 10.0, (seg + 1) / 10.0
            cy0 = 0.05 + 7.40 * t0
            cy1 = 0.05 + 7.40 * t1
            cz0 = -10.25 + 0.25 * t0
            cz1 = -10.25 + 0.25 * t1
            yield 'iron', tapered_quad_prism(
                (sx - 0.055, cz0 - 0.055), (sx + 0.055, cz0 - 0.055), (sx + 0.055, cz0 + 0.055), (sx - 0.055, cz0 + 0.055),
                (sx - 0.055, cz1 - 0.055), (sx + 0.055, cz1 - 0.055), (sx + 0.055, cz1 + 0.055), (sx - 0.055, cz1 + 0.055),
                cy0, cy1,
            )

    # 4-arch masonry viaduct bridge continuing outward across the moat from z = -10.4 to z = -26.4
    z_start = DRAWBRIDGE_Z0
    z_end = -26.4
    n_arches = 4
    bay_z = (z_start - z_end) / n_arches  # 4.0m per bay
    pier_t = 0.95
    viaduct_w = 5.4
    for k in range(n_arches + 1):
        pz = z_start - k * bay_z
        # Cutwater pier standing in the moat
        yield 'ashlar', box(-viaduct_w * 0.52, viaduct_w * 0.52, -4.6, -2.1, pz - pier_t * 0.55, pz + pier_t * 0.55)
        yield 'ashlar', box(-viaduct_w * 0.48, viaduct_w * 0.48, -2.1, -0.3, pz - pier_t * 0.5, pz + pier_t * 0.5)
        if k < n_arches:
            zc = pz - 0.5 * bay_z
            arch = list(pointed_arch_ring(bay_z - pier_t, 1.55, viaduct_w * 0.94, 0.36, n_voussoirs=9, pointed=False))
            yield from transform_parts(arch, angle=pi * 0.5, ty=-2.1, tz=zc)
            # Bridge roadway slab & low stone parapets
            yield 'flagstone', box(-viaduct_w * 0.48, viaduct_w * 0.48, -0.45, 0.0, pz - bay_z, pz)
            for sx in (-1, 1):
                yield 'ashlar', box(sx * (viaduct_w * 0.48 - 0.38), sx * viaduct_w * 0.48, 0.0, 1.05, pz - bay_z, pz)
                yield 'coping', box(sx * (viaduct_w * 0.48 - 0.44), sx * (viaduct_w * 0.48 + 0.04), 1.05, 1.22, pz - bay_z, pz)


def _concentric_double_ramparts():
    """Inner high hoarded curtain wall + flanking watch towers, AND outer lower crenellated rampart + 4 bastions."""
    # INNER HIGH RAMPART (y = 0..12.6) extending east & west from the Narbonnaise Gate towers
    inner_segments = [
        # West wing: walk left-to-right along -Z normal! Remember: outward normal is (uz, -ux).
        # To make outward normal point toward -Z (0, -1), we need ux = +1, uz = 0 => walk from -X to +X!
        ((-32.0, 2.8), (-20.0, INNER_CURTAIN_Z)),
        ((-20.0, INNER_CURTAIN_Z), (-TOWER_X - TOWER_R + 0.5, INNER_CURTAIN_Z)),
        ((TOWER_X + TOWER_R - 0.5, INNER_CURTAIN_Z), (20.0, INNER_CURTAIN_Z)),
        ((20.0, INNER_CURTAIN_Z), (32.0, 2.8)),
    ]
    for p0, p1 in inner_segments:
        yield from ashlar_wall(
            p0, p1, 0.0, 2.4, thick_bot=3.2, thick_top=2.4,
            course_h=0.68, block_len=1.8, role='talus',
        )
        yield from ashlar_wall(
            p0, p1, 2.4, 12.4, thick_bot=2.4, thick_top=2.2,
            course_h=0.72, block_len=1.75, role='ashlar',
            stringcourse_ys=(12.0,),
        )
        yield from wall_walk_paving(p0, p1, 12.4, 2.2)
        yield from crenellated_parapet(p0, p1, 12.4, 2.2, breast_h=0.75, merlon_h=1.10, machicolation=False, inner_parapet=True)
        # Signature Carcassonne cantilevered oak timber hoarding gallery (hourds) running along inner curtain!
        yield from timber_hoarding(p0, p1, 12.4, 2.2, proj=1.18, height=2.35, bay_w=1.85)

    # Flanking inner medieval watch towers (Tour du Trésau style) with blue-slate spires & hoarding
    inner_towers = [
        (-20.0, INNER_CURTAIN_Z, 4.1, 15.6, True),
        (20.0, INNER_CURTAIN_Z, 4.1, 15.6, True),
        (-32.0, 2.8, 4.3, 16.0, False),
        (32.0, 2.8, 4.3, 16.0, False),
    ]
    for cx, cz, r, yt, has_hoard in inner_towers:
        slits = [(-0.5 * pi + da - 0.08, -0.5 * pi + da + 0.08, y_s, y_s + 2.0) for y_s in (4.5, 9.2) for da in (-0.7, 0.0, 0.7)]
        yield from round_tower(cx, cz, r + 0.65, r, 0.0, 2.4, 1.1, segs=18, course_h=0.75, role='talus')
        yield from round_tower(cx, cz, r, r, 2.4, yt, 1.0, segs=18, course_h=0.74, role='ashlar', openings=slits, stringcourse_ys=(yt - 0.5,))
        yield from floor_disk(cx, cz, 0.35, r - 0.9, 6.2, 6.5, segs=12, role='flagstone')
        yield from floor_disk(cx, cz, 0.35, r - 0.9, 11.2, 11.5, segs=12, role='flagstone')
        if has_hoard:
            yield from _beaked_tower_hoarding_and_spire(cx, cz, r, yt)
        else:
            yield from round_tower_crown(cx, cz, r, yt, segs=18, corbel_proj=0.45, machicolation=True)
            yield from conical_spire(cx, cz, r + 0.55, yt + 2.2, height=8.4, segs=18, tiers=9, role='blueslate', trim_role='copper', finial_h=1.7)

    # OUTER LOWER CONCENTRIC CURTAIN WALL (y = -3.8..7.2) bordering the moat, split around the drawbridge viaduct!
    outer_segments = [
        ((-34.0, -9.8), (-23.0, OUTER_CURTAIN_Z)),
        ((-23.0, OUTER_CURTAIN_Z), (-11.5, OUTER_CURTAIN_Z - 1.2)),
        ((-11.5, OUTER_CURTAIN_Z - 1.2), (-3.2, OUTER_CURTAIN_Z - 1.2)),
        ((3.2, OUTER_CURTAIN_Z - 1.2), (11.5, OUTER_CURTAIN_Z - 1.2)),
        ((11.5, OUTER_CURTAIN_Z - 1.2), (23.0, OUTER_CURTAIN_Z)),
        ((23.0, OUTER_CURTAIN_Z), (34.0, -9.8)),
    ]
    for p0, p1 in outer_segments:
        yield from ashlar_wall(
            p0, p1, -3.8, 0.4, thick_bot=2.8, thick_top=2.0,
            course_h=0.70, block_len=1.8, role='talus',
        )
        yield from ashlar_wall(
            p0, p1, 0.4, 6.8, thick_bot=2.0, thick_top=1.85,
            course_h=0.72, block_len=1.75, role='ashlar',
            stringcourse_ys=(6.4,),
        )
        yield from wall_walk_paving(p0, p1, 6.8, 1.85)
        yield from crenellated_parapet(p0, p1, 6.8, 1.85, breast_h=0.80, merlon_w=1.2, embrasure_w=0.68, merlon_h=1.15)

    # Semicircular Outer Barbican Gate Piers flanking the viaduct breach + 4 Outer Flanking Bastions
    outer_towers = [
        (-34.0, -9.8, 3.6, 9.2),
        (-23.0, OUTER_CURTAIN_Z, 3.6, 9.4),
        (-11.5, OUTER_CURTAIN_Z - 1.2, 3.8, 9.8),
        (11.5, OUTER_CURTAIN_Z - 1.2, 3.8, 9.8),
        (23.0, OUTER_CURTAIN_Z, 3.6, 9.4),
        (34.0, -9.8, 3.6, 9.2),
    ]
    for cx, cz, r, yt in outer_towers:
        slits = [(-0.5 * pi + da - 0.09, -0.5 * pi + da + 0.09, 2.2, 4.4) for da in (-0.85, 0.0, 0.85)]
        yield from round_tower(cx, cz, r + 0.55, r, -3.8, 0.4, 1.0, segs=16, course_h=0.70, role='talus')
        yield from round_tower(cx, cz, r, r, 0.4, yt, 0.90, segs=16, course_h=0.72, role='ashlar', openings=slits)
        yield from round_tower_crown(cx, cz, r, yt, segs=16, corbel_proj=0.38, machicolation=False)
        # Iconic Carcassonne terracotta-tiled open-backed roof over outer bastions
        yield from conical_spire(cx, cz, r + 0.15, yt + 1.95, height=4.4, segs=16, tiers=6, role='terracotta', trim_role='copper', finial_h=0.9)

    # Outer Barbican twin guardhouse turrets tightly framing the viaduct opening at x = +/-3.5, z = -14.8
    for sgn in (-1, 1):
        cx = sgn * 3.8
        cz = OUTER_CURTAIN_Z - 1.2
        yield from round_tower(cx, cz, 2.1, 1.9, -3.8, 8.6, 0.68, segs=14, course_h=0.70, role='ashlar')
        yield from round_tower_crown(cx, cz, 1.9, 8.6, segs=14, corbel_proj=0.30, machicolation=True)
    # Outer barbican arch spanning across the viaduct
    b_arch = list(pointed_arch_ring(5.2, 2.2, 1.4, 0.36, n_voussoirs=11))
    yield from transform_parts(b_arch, ty=3.0, tz=OUTER_CURTAIN_Z - 1.2)
    yield 'ashlar', box(-3.2, 3.2, 5.2, 7.6, OUTER_CURTAIN_Z - 1.9, OUTER_CURTAIN_Z - 0.5)
    yield from crenellated_parapet((-3.2, OUTER_CURTAIN_Z - 1.2), (3.2, OUTER_CURTAIN_Z - 1.2), 7.6, 1.4, merlon_w=1.0, embrasure_w=0.6)


def members():
    """Yield `(role, trimesh.Trimesh)` watertight solid members of Carcassonne Narbonnaise Gate & Double Ramparts."""
    yield from _terrain_and_moat()
    yield from _narbonnaise_gatehouse()
    yield from _drawbridge_and_viaduct()
    yield from _concentric_double_ramparts()
