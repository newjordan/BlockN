"""Alcázar of Segovia — Castilian Ship-Prow Cliff Fortress & Torre de Juan II.

Architectural layout (Y-up metres, oriented east-west along the cliff ridge):
- Craggy narrow triangular limestone cliff prow plunging to y = -13.5m at the western
  tip (x = -34m) and widening eastward to the 12m-deep rock-cut drawbridge chasm (x = 20..29m)
- Western Ship-Prow Bastion (La Proa, x = -25.5m) with twin overhanging bartizans and a
  soaring steep blue-slate witch-hat spire rising to y = 31m
- Royal Palace Wing (x = -22..+9m) with steep blue-slate Habsburg roofs, slender cliffside
  conical turrets, two-tier arcaded Patio de Armas, and the vaulted Throne Room & Hall
  of Kings (Sala de los Reyes) with gilded Mudéjar frieze, Gothic dais & rib vaults
- Monumental Torre de Juan II Keep (x = 14.0m, y = 0..29.5m) ringed by EXACTLY TWELVE
  cantilevered corbeled bartizan watch-turrets (garitones) with witch-hat blue-slate spires
- Soaring arched viaduct & oak drawbridge spanning the deep eastern rock-cut chasm
"""
from __future__ import annotations

from math import cos, hypot, pi, sin, tau
import numpy as np

from .neon_citadel_masonry import (
    ashlar_wall,
    barrel_vault,
    bartizan_turret,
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
    transform_parts,
)

# Signature structural coordinates (verified by pytest)
JUAN_II_CX = 14.0
JUAN_II_CZ = 0.0
JUAN_II_HX = 4.6
JUAN_II_HZ = 5.4
JUAN_II_Y_TOP = 28.8
JUAN_II_BARTIZAN_Y = 26.8

# Exactly 12 bartizan watch turrets ringing Torre de Juan II (4 corners + 2 per face)
JUAN_II_BARTIZANS = [
    # 4 corner bartizans
    (JUAN_II_CX - JUAN_II_HX - 0.35, JUAN_II_CZ - JUAN_II_HZ - 0.35),
    (JUAN_II_CX + JUAN_II_HX + 0.35, JUAN_II_CZ - JUAN_II_HZ - 0.35),
    (JUAN_II_CX + JUAN_II_HX + 0.35, JUAN_II_CZ + JUAN_II_HZ + 0.35),
    (JUAN_II_CX - JUAN_II_HX - 0.35, JUAN_II_CZ + JUAN_II_HZ + 0.35),
    # 2 north + 2 south intermediate bartizans
    (JUAN_II_CX - 1.65, JUAN_II_CZ + JUAN_II_HZ + 0.48),
    (JUAN_II_CX + 1.65, JUAN_II_CZ + JUAN_II_HZ + 0.48),
    (JUAN_II_CX - 1.65, JUAN_II_CZ - JUAN_II_HZ - 0.48),
    (JUAN_II_CX + 1.65, JUAN_II_CZ - JUAN_II_HZ - 0.48),
    # 2 east + 2 west intermediate bartizans
    (JUAN_II_CX + JUAN_II_HX + 0.48, JUAN_II_CZ - 1.90),
    (JUAN_II_CX + JUAN_II_HX + 0.48, JUAN_II_CZ + 1.90),
    (JUAN_II_CX - JUAN_II_HX - 0.48, JUAN_II_CZ - 1.90),
    (JUAN_II_CX - JUAN_II_HX - 0.48, JUAN_II_CZ + 1.90),
]

PROW_TIP_X = -29.5
CHASM_X0 = 19.6
CHASM_X1 = 29.2
HALL_X0 = -19.5
HALL_X1 = -3.5
HALL_Z0 = -6.2
HALL_Z1 = 6.2


def _ship_prow_cliff():
    """Stepped craggy limestone ship-prow cliff spur plunging 13.5m below the castle + eastern chasm bank."""
    # Ship-prow rock footprint tapers sharply toward (-34, 0) on the west, widens to z = +/-13.5 at x = 19.6
    # 4 stacked craggy rock tiers stepping outward as y descends from 0.0 to -13.5
    tiers = [
        (0.0, -3.2, 1.00, 1.12),
        (-3.2, -6.6, 1.12, 1.24),
        (-6.6, -10.0, 1.24, 1.38),
        (-10.0, -13.5, 1.38, 1.54),
    ]
    # Ship-prow polygon (CCW): narrow bow at (-31.5, 0), widening along hull to stern at x = 19.6
    base_hull = [
        (-31.5, 0.0),
        (-24.0, -5.2),
        (-12.0, -8.8),
        (4.0, -10.8),
        (19.6, -11.4),
        (19.6, 11.4),
        (4.0, 10.8),
        (-12.0, 8.8),
        (-24.0, 5.2),
    ]
    for y_top, y_bot, s_top, s_bot in tiers:
        n = len(base_hull)
        for i in range(n):
            p0 = base_hull[i]
            p1 = base_hull[(i + 1) % n]
            # Keep east chasm sheer face vertical at x = 19.6!
            def scale_pt(p, s):
                if p[0] >= 19.5:
                    return (19.6, p[1] * s)
                return (-3.0 + (p[0] + 3.0) * s, p[1] * s)

            t0, t1 = scale_pt(p0, s_top), scale_pt(p1, s_top)
            b0, b1 = scale_pt(p0, s_bot), scale_pt(p1, s_bot)
            # Triangulated-radial wedge from ridge center (-2, 0)
            yield 'cliff', tapered_quad_prism(
                (-2.0, 0.0), (-1.9, 0.01), b1, b0,
                (-2.0, 0.0), (-1.9, 0.01), t1, t0,
                y_bot, y_top,
            )

    # Sheer rock-cut chasm bottom & eastern Plaza de Armas embankment (x = 29.2..38.0)
    yield 'bedrock', box(19.4, 38.0, -13.5, -11.2, -16.5, 16.5)
    yield 'cliff', box(29.2, 38.0, -11.2, -0.25, -15.5, 15.5)
    yield 'flagstone', box(29.2, 37.8, -0.25, 0.0, -15.2, 15.2)
    # Stone retaining parapet wall bordering the eastern side of the chasm (split for the bridge at z in [-2.6, 2.6])
    yield from ashlar_wall((29.2, 14.8), (29.2, 2.8), -11.2, 1.15, 1.1, role='sandstone', course_h=0.72, block_len=1.8)
    yield from ashlar_wall((29.2, -2.8), (29.2, -14.8), -11.2, 1.15, 1.1, role='sandstone', course_h=0.72, block_len=1.8)


def _torre_de_juan_ii():
    """Monumental Castilian Keep (Torre de Juan II) with sgraffito stone relief & TWELVE bartizan turrets."""
    cx, cz = JUAN_II_CX, JUAN_II_CZ
    hx, hz = JUAN_II_HX, JUAN_II_HZ
    y_top = JUAN_II_Y_TOP

    # Four monumental battered-base then vertical keep walls (CCW around keep rectangle)
    # West, South, East, North
    corners = [
        (cx - hx, cz - hz),
        (cx + hx, cz - hz),
        (cx + hx, cz + hz),
        (cx - hx, cz + hz),
    ]
    for side in range(4):
        p0 = corners[side]
        p1 = corners[(side + 1) % 4]
        L = hypot(p1[0] - p0[0], p1[1] - p0[1])
        mid = 0.5 * L
        # Openings: East gate portal (side=1, from (cx+hx,-hz) to (cx+hx,+hz)), West courtyard portal (side=3), plus upper Gothic windows!
        openings = []
        if side in (1, 3):
            openings.append((mid - 1.85, mid + 1.85, 0.0, 4.4))
        for wy in (9.2, 15.6, 21.8):
            openings.append((mid - 0.85, mid + 0.85, wy, wy + 2.8))
        # Battered lower plinth (y = 0..4.4)
        yield from ashlar_wall(
            p0, p1, 0.0, 4.4, thick_bot=2.2, thick_top=1.55,
            course_h=0.68, block_len=1.55, role='sandstone', openings=openings, quoin_ends=True,
        )
        # Tall vertical keep shaft with alternating Castilian sgraffito relief courses!
        yield from ashlar_wall(
            p0, p1, 4.4, y_top, thick_bot=1.55, thick_top=1.45,
            course_h=0.70, block_len=1.50, role='sandstone', band_role='limestone', band_every=3,
            openings=openings, stringcourse_ys=(14.4, 25.4, y_top - 0.3), quoin_ends=True,
        )
        yield from crenellated_parapet(
            p0, p1, y_top, 1.45, breast_h=0.85, merlon_w=1.15, embrasure_w=0.62,
            merlon_h=1.25, machicolation=False,
        )
        # Pointed Gothic portal arches on east & west entrance passage
        if side in (1, 3):
            arch = list(pointed_arch_ring(3.7, 2.0, 1.75, 0.38, n_voussoirs=11))
            yield from place_on_segment(transform_parts(arch, tx=mid, ty=2.55), p0, p1, 0.0)

    # Vaulted entrance carriageway & interior keep chambers + grand helical stair up to y = 28.8
    yield from transform_parts(
        barrel_vault(2 * hx - 0.8, span=3.7, rise=1.95, thick=0.34, bays=3, n_voussoirs=9, pointed=True),
        angle=-pi * 0.5, tx=cx - hx + 0.4, ty=2.55, tz=cz,
    )
    for fy in (6.4, 12.6, 18.8, 24.8, y_top):
        yield 'flagstone', box(cx - hx + 1.1, cx + hx - 1.1, fy - 0.32, fy, cz - hz + 1.1, cz + hz - 1.1)
    yield from spiral_stair(
        cx - 1.8, cz + 2.4, 0.30, 1.35, 0.0, y_top - 0.2,
        n_steps=72, turns=4.0, role='stair', newel_role='limestone',
    )
    # Central steep blue-slate hipped roof crown emerging inside the keep battlements
    for j in range(6):
        t0, t1 = j / 6.0, (j + 1) / 6.0
        r0x, r1x = (hx - 1.2) * (1.0 - 0.82 * t0), (hx - 1.2) * (1.0 - 0.82 * t1)
        r0z, r1z = (hz - 1.2) * (1.0 - 0.82 * t0), (hz - 1.2) * (1.0 - 0.82 * t1)
        ry0, ry1 = y_top + 0.5 + 4.8 * t0, y_top + 0.5 + 4.8 * t1 + 0.04
        yield 'blueslate', tapered_quad_prism(
            (cx - r0x, cz - r0z), (cx + r0x, cz - r0z), (cx + r0x, cz + r0z), (cx - r0x, cz + r0z),
            (cx - r1x, cz - r1z), (cx + r1x, cz - r1z), (cx + r1x, cz + r1z), (cx - r1x, cz + r1z),
            ry0, ry1,
        )
    yield 'gold', cylinder_y(0.14, y_top + 5.2, y_top + 7.6, cx, cz, sections=10)

    # TWELVE ICONIC CORBELED BARTIZAN WATCH TURRETS (GARITONES) WITH WITCH-HAT BLUE-SLATE SPIRES!
    for bx, bz in JUAN_II_BARTIZANS:
        yield from bartizan_turret(
            bx, bz, y_corbel=JUAN_II_BARTIZAN_Y, body_h=3.4, radius=1.05, spire_h=4.6,
            segs=10, role='limestone', corbel_role='corbel', roof_role='blueslate', trim_role='copper',
        )


def _drawbridge_chasm():
    """Soaring stone bridge pier + articulated oak drawbridge spanning the 12m-deep eastern moat chasm."""
    bw = 2.15
    # Tall slender stone cutwater pier rising from chasm floor (y = -11.2) at x = 25.0
    yield 'sandstone', box(24.0, 26.0, -11.2, -1.8, -bw - 0.4, bw + 0.4)
    yield 'trim', box(23.8, 26.2, -2.0, -1.65, -bw - 0.5, bw + 0.5)
    # Stone semicircular arch spanning eastern half of chasm (x = 25.6..29.2)
    arch_e = list(pointed_arch_ring(3.6, 1.75, 2 * bw, 0.36, n_voussoirs=9, pointed=False))
    yield from transform_parts(arch_e, tx=27.4, ty=-1.85, tz=0.0)
    yield 'flagstone', box(24.2, 29.4, -0.35, 0.05, -bw, bw)
    for sgn in (-1, 1):
        yield 'sandstone', box(24.2, 29.4, 0.05, 1.05, sgn * (bw - 0.32), sgn * bw)
        yield 'coping', box(24.2, 29.4, 1.05, 1.22, sgn * (bw - 0.38), sgn * (bw + 0.04))

    # Articulated oak drawbridge spanning western chasm gap right before Torre de Juan II (x = 18.8..24.4)
    n_p = 10
    dx = (24.4 - 18.8) / n_p
    for k in range(n_p):
        xa = 18.8 + k * dx
        yield 'oak', box(xa + 0.02, xa + dx - 0.02, -0.22, 0.04, -bw + 0.2, bw - 0.2)
    for sz in (-bw + 0.45, 0.0, bw - 0.45):
        yield 'timber', box(18.8, 24.4, -0.50, -0.22, sz - 0.14, sz + 0.14)
    # Iron drawbridge hoist chains angling up to Torre de Juan II east portal slots!
    for sz in (-1.55, 1.55):
        for seg in range(10):
            t0, t1 = seg / 10.0, (seg + 1) / 10.0
            cx0, cy0 = 24.0 - 5.2 * t0, 0.05 + 6.4 * t0
            cx1, cy1 = 24.0 - 5.2 * t1, 0.05 + 6.4 * t1
            yield 'iron', tapered_quad_prism(
                (cx0 - 0.06, sz - 0.06), (cx0 + 0.06, sz - 0.06), (cx0 + 0.06, sz + 0.06), (cx0 - 0.06, sz + 0.06),
                (cx1 - 0.06, sz - 0.06), (cx1 + 0.06, sz - 0.06), (cx1 + 0.06, sz + 0.06), (cx1 - 0.06, sz + 0.06),
                cy0, cy1,
            )
    # Iron portcullis inside Torre de Juan II east gate
    yield from transform_parts(portcullis_grate(3.5, 4.1, n_bars=6, n_rails=5), angle=pi * 0.5, tx=JUAN_II_CX + JUAN_II_HX - 0.2, ty=1.4, tz=0.0)


def _ship_prow_tower_and_palace():
    """Western Ship-Prow Keep (La Proa), steep witch-hat spires, Patio de Armas & vaulted Hall of Kings."""
    # 1. WESTERN SHIP-PROW BASTION (La Proa, tapering sharply to PROW_TIP_X = -29.5!)
    # Pointed prow wall segments converging to (-29.5, 0.0)
    prow_segs = [
        ((-19.5, -6.4), (PROW_TIP_X, 0.0)),
        ((PROW_TIP_X, 0.0), (-19.5, 6.4)),
    ]
    for p0, p1 in prow_segs:
        yield from ashlar_wall(
            p0, p1, 0.0, 5.0, thick_bot=2.4, thick_top=1.7,
            course_h=0.68, block_len=1.55, role='sandstone', quoin_ends=True,
        )
        yield from ashlar_wall(
            p0, p1, 5.0, 15.2, thick_bot=1.7, thick_top=1.5,
            course_h=0.70, block_len=1.50, role='sandstone',
            openings=[(4.2, 5.4, 8.0, 11.4)], stringcourse_ys=(14.8,),
        )
        yield from crenellated_parapet(p0, p1, 15.2, 1.5, machicolation=True, corbel_proj=0.45)

    # Soaring slender Ship-Prow Round Turret perched right on the narrow western bow (x = -26.8, z = 0)!
    yield from round_tower(-26.8, 0.0, 3.3, 3.1, 0.0, 17.8, 0.85, segs=18, course_h=0.72, role='sandstone', stringcourse_ys=(17.2,))
    yield from round_tower_crown(-26.8, 0.0, 3.1, 17.8, segs=18, corbel_proj=0.42, machicolation=True)
    # Towering fairytale witch-hat blue-slate spire on the ship prow (rising to y = 32.8m!)
    yield from conical_spire(
        -26.8, 0.0, 3.65, 19.8, height=12.6,
        segs=18, tiers=11, role='blueslate', trim_role='gold', finial_h=2.4, bell_flare=0.22,
    )
    # Twin flanking prow bartizans perched at (-22.6, +/-4.6)
    for sz in (-1, 1):
        yield from bartizan_turret(
            -22.6, sz * 4.7, y_corbel=14.6, body_h=3.2, radius=1.25, spire_h=5.6,
            segs=12, role='limestone', roof_role='blueslate', trim_role='copper',
        )

    # 2. ROYAL PALACE WING housing Vaulted Throne Room & Hall of Kings (x in [-19.5, -3.5], z in [-6.2, 6.2])
    hx0, hx1 = HALL_X0, HALL_X1
    hz0, hz1 = HALL_Z0, HALL_Z1
    y_eave = 14.4
    # North & south palace cliff-side walls with tall Gothic palace windows & sgraffito bands
    palace_openings = [(2.0, 3.4, 5.6, 9.6), (6.8, 8.2, 5.6, 9.6), (11.6, 13.0, 5.6, 9.6)]
    yield from ashlar_wall(
        (hx1, hz0), (hx0, hz0), 0.0, y_eave, thick_bot=1.8, thick_top=1.35,
        course_h=0.68, block_len=1.6, role='sandstone', band_role='limestone', band_every=4,
        openings=palace_openings, stringcourse_ys=(5.2, 13.9),
    )
    yield from ashlar_wall(
        (hx0, hz1), (hx1, hz1), 0.0, y_eave, thick_bot=1.8, thick_top=1.35,
        course_h=0.68, block_len=1.6, role='sandstone', band_role='limestone', band_every=4,
        openings=palace_openings, stringcourse_ys=(5.2, 13.9),
    )
    # East facade wall separating Hall of Kings from Patio de Armas (with grand arched portal)
    yield from ashlar_wall(
        (hx1, hz1), (hx1, hz0), 0.0, y_eave, thick_bot=1.25, thick_top=1.25,
        course_h=0.68, block_len=1.55, role='limestone',
        openings=[(4.6, 7.8, 4.4, 8.8), (4.8, 7.6, 0.0, 3.5)],
    )
    # Ground-floor vaulted basement armory (y = 0.0..4.2) beneath the Hall of Kings
    yield from transform_parts(
        barrel_vault(hx1 - hx0 - 0.8, span=2 * hz1 - 2.6, rise=2.1, thick=0.34, bays=4, n_voussoirs=9, pointed=False),
        angle=-pi * 0.5, tx=hx0 + 0.4, ty=1.85, tz=0.0,
    )
    # Upper Hall of Kings & Throne Room floor (y = 4.2..4.5) in checkered flagstones
    for ix in range(4):
        xa = hx0 + ix * (hx1 - hx0) / 4.0
        yield 'flagstone', box(xa, xa + (hx1 - hx0) / 4.0 - 0.02, 4.2, 4.5, hz0 + 0.8, hz1 - 0.8)

    # Grand Quadripartite Gothic Rib Vaults over the 4 bays of the Hall of Kings (y_spring = 9.4, rise = 3.2)!
    bay_x = (hx1 - hx0) / 4.0
    for b in range(4):
        xc = hx0 + (b + 0.5) * bay_x
        yield from transform_parts(
            rib_vault_bay(bay_x - 0.1, 2 * hz1 - 2.2, 9.4, 3.1, rib_t=0.22, web_t=0.18),
            tx=xc, tz=0.0,
        )
        # Engaged stone wall piers & GILDED MUDÉJAR FRIEZE BAND ("Frieze of the Castilian Kings")!
        for sgn in (-1, 1):
            pz = sgn * (hz1 - 1.05)
            yield 'trim', cylinder_y(0.24, 4.5, 9.5, hx0 + b * bay_x + 0.4, pz, sections=10)
            yield 'gold', box(xc - bay_x * 0.48, xc + bay_x * 0.48, 8.85, 9.40, pz - 0.16, pz + 0.16)

    # Royal Throne Dais & Twin Golden Thrones under a carved Gothic Baldachin at the west end of the Hall!
    yield 'limestone', box(hx0 + 0.8, hx0 + 4.4, 4.5, 4.95, -3.2, 3.2)
    yield 'trim', box(hx0 + 1.0, hx0 + 3.6, 4.95, 5.35, -2.4, 2.4)
    for sz in (-0.95, 0.95):
        # Royal throne seat, tall Gothic backrest & gilded crown finial
        yield 'gold', box(hx0 + 1.4, hx0 + 2.3, 5.35, 6.15, sz - 0.45, sz + 0.45)
        yield 'gold', box(hx0 + 1.35, hx0 + 1.65, 6.15, 7.65, sz - 0.48, sz + 0.48)
    # Gothic Baldachin Canopy above the thrones (4 slender columns + gilded cornice)
    for bx in (hx0 + 1.15, hx0 + 3.25):
        for bz in (-2.15, 2.15):
            yield 'trim', cylinder_y(0.11, 5.35, 8.55, bx, bz, sections=8)
    yield 'gold', box(hx0 + 1.05, hx0 + 3.35, 8.55, 8.95, -2.25, 2.25)

    # Steep Pitched Blue-Slate Habsburg Roof crowning the Royal Palace Wing (y = 14.4..22.4)!
    n_r = 8
    for j in range(n_r):
        t0, t1 = j / n_r, (j + 1) / n_r
        z0_s = (hz1 + 0.45) * (1.0 - t0)
        z1_s = (hz1 + 0.45) * (1.0 - t1)
        ry0, ry1 = y_eave + 7.8 * t0, y_eave + 7.8 * t1 + 0.04
        for sgn in (-1, 1):
            for seg in range(4):
                xa = hx0 + seg * (hx1 - hx0) / 4.0
                xb = hx0 + (seg + 1) * (hx1 - hx0) / 4.0
                yield 'blueslate', tapered_quad_prism(
                    (xa, sgn * z0_s), (xb, sgn * z0_s), (xb, sgn * max(0.08, z0_s - 0.22)), (xa, sgn * max(0.08, z0_s - 0.22)),
                    (xa, sgn * max(0.05, z1_s)), (xb, sgn * max(0.05, z1_s)), (xb, sgn * max(0.02, z1_s - 0.22)), (xa, sgn * max(0.02, z1_s - 0.22)),
                    ry0, ry1,
                )
    # Ornate copper cresting ridge & twin palace dormer spirelets along the steep roof
    yield 'copper', box(hx0, hx1, y_eave + 7.75, y_eave + 8.35, -0.18, 0.18)

    # 3. PATIO DE ARMAS (Arcaded Courtyard between Hall of Kings and Torre de Juan II, x in [-3.5, 9.4], z in [-8.2, 8.2])
    px0, px1 = hx1, JUAN_II_CX - JUAN_II_HX
    pz0, pz1 = -8.2, 8.2
    # Outer cliff-edge curtain walls bordering the Patio de Armas
    yield from ashlar_wall((px1, pz0), (px0, pz0), 0.0, 12.6, 1.8, 1.4, course_h=0.68, block_len=1.6, role='sandstone')
    yield from crenellated_parapet((px1, pz0), (px0, pz0), 12.6, 1.4, machicolation=True, corbel_proj=0.45)
    yield from ashlar_wall((px0, pz1), (px1, pz1), 0.0, 12.6, 1.8, 1.4, course_h=0.68, block_len=1.6, role='sandstone')
    yield from crenellated_parapet((px0, pz1), (px1, pz1), 12.6, 1.4, machicolation=True, corbel_proj=0.45)
    # Paved Patio de Armas floor + two-tier Renaissance stone cloister arcades along N & S edges
    yield 'flagstone', box(px0, px1, -0.25, 0.0, pz0 + 0.8, pz1 - 0.8)
    n_arc = 4
    arc_dx = (px1 - px0 - 1.2) / n_arc
    for sgn in (-1, 1):
        az = sgn * (pz1 - 2.6)
        for lvl, ay in enumerate((0.0, 4.4)):
            for k in range(n_arc + 1):
                ax = px0 + 0.6 + k * arc_dx
                yield 'limestone', cylinder_y(0.24, ay, ay + 3.0, ax, az, sections=10)
                yield 'trim', box(ax - 0.34, ax + 0.34, ay + 2.95, ay + 3.22, az - 0.34, az + 0.34)
                if k < n_arc:
                    xc = ax + 0.5 * arc_dx
                    arc = list(pointed_arch_ring(arc_dx - 0.45, 1.05, 0.48, 0.24, n_voussoirs=7, pointed=False))
                    yield from transform_parts(arc, tx=xc, ty=ay + 3.15, tz=az)
            yield 'flagstone', box(px0 + 0.4, px1 - 0.4, ay + 4.15, ay + 4.45, min(az, sgn * (pz1 - 0.8)), max(az, sgn * (pz1 - 0.8)))

    # 4. Four Slender Cliffside Conical-Spired Flanker Turrets framing the Royal Palace & Patio!
    flankers = [
        (-15.5, -7.4, 2.7, 16.5, 9.2),
        (-15.5, 7.4, 2.7, 16.5, 9.2),
        (-3.5, -8.2, 3.0, 17.4, 10.0),
        (-3.5, 8.2, 3.0, 17.4, 10.0),
    ]
    for fx, fz, fr, fyt, fsh in flankers:
        yield from round_tower(fx, fz, fr + 0.45, fr, 0.0, fyt, 0.78, segs=16, course_h=0.70, role='sandstone', stringcourse_ys=(fyt - 0.4,))
        yield from round_tower_crown(fx, fz, fr, fyt, segs=16, corbel_proj=0.38, machicolation=True)
        yield from conical_spire(fx, fz, fr + 0.55, fyt + 2.1, height=fsh, segs=16, tiers=8, role='blueslate', trim_role='copper', finial_h=1.8, bell_flare=0.18)


def members():
    """Yield `(role, trimesh.Trimesh)` watertight solid members of the Alcázar of Segovia."""
    yield from _ship_prow_cliff()
    yield from _torre_de_juan_ii()
    yield from _drawbridge_chasm()
    yield from _ship_prow_tower_and_palace()
