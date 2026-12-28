"""Château de Chambord — French Renaissance Double-Helix Keep (François I).

Architectural layout (Y-up metres, centered at origin):
- Reflecting moat terrace & stepped Loire tuffeau limestone plinth (y = -2.0..0.0)
- 30m x 30m Renaissance Keep on a Greek-cross interior plan across 3 grand storeys
  (y = 0.0, 6.2, 12.4 -> terrace y = 19.2) with coffered vaulted vestibules
- 4 massive corner drum towers (r = 6.0m at +/-15m) with horizontal slate-inlaid
  stringcourses, mullioned croisée windows, and towering blue-slate conical spires
- Iconic central interlocking Double-Helix Stone Staircase: two 180°-opposed flights
  spiraling from y = 0.0 to y = 19.2 around a pierced arched cylindrical light well
- Celebrated Chambord roofscape: 12 sculpted Renaissance chimneys, 12 pedimented
  dormer lucarnes, balustrade terrace, and the soaring central open-work Tour-Lanterne
  rising to y = 41m above the double-helix shaft
"""
from __future__ import annotations

from math import cos, pi, sin, tau
import numpy as np

from .neon_citadel_masonry import (
    ashlar_wall,
    barrel_vault,
    box,
    cone_y,
    conical_spire,
    cylinder_y,
    floor_disk,
    hex_solid,
    pointed_arch_ring,
    prism_quad,
    round_tower,
    tapered_quad_prism,
    transform_parts,
    _U,
    _V,
    _W,
)

KEEP_HALF = 15.0
TOWER_R = 5.8
TOWER_CENTERS = [(-15.0, -15.0), (15.0, -15.0), (15.0, 15.0), (-15.0, 15.0)]
FLOOR_YS = (0.0, 6.2, 12.4, 19.2)
CROSS_HALF_W = 3.9

# Double-helix staircase constants (verified by structural tests)
HELIX_R_WELL_IN = 1.15
HELIX_R_WELL_OUT = 1.62
HELIX_R_TREAD_OUT = 4.45
HELIX_Y0 = 0.0
HELIX_Y1 = 19.2
HELIX_TURNS = 3.0
HELIX_STEPS_PER_FLIGHT = 96


def _plinth_and_moat():
    """Terraced stone quay, broad reflecting Loire moat, and stepped foundation plinth."""
    # Surrounding blue reflecting moat apron
    for sgn_x in (-1, 1):
        yield 'moat', box(sgn_x * 23.0, sgn_x * 31.0, -2.0, -1.25, -31.0, 31.0)
    for sgn_z in (-1, 1):
        yield 'moat', box(-23.0, 23.0, -2.0, -1.25, sgn_z * 23.0, sgn_z * 31.0)
    # Stone moat embankment rim
    for sgn in (-1, 1):
        yield 'limestone', box(-32.0, 32.0, -2.0, -0.8, sgn * 31.0, sgn * 32.0)
        yield 'limestone', box(sgn * 31.0, sgn * 32.0, -2.0, -0.8, -31.0, 31.0)
    # Stepped tuffeau foundation island carrying the keep and 4 corner drum towers
    yield 'darkstone', box(-23.0, 23.0, -2.0, -0.55, -23.0, 23.0)
    yield 'limestone', box(-21.8, 21.8, -0.55, 0.0, -21.8, 21.8)
    # Four stone causeway bridges entering the cardinal Greek-cross portals
    for ang in (0.0, pi * 0.5, pi, 1.5 * pi):
        bridge = [
            ('flagstone', box(-3.0, 3.0, -0.55, 0.0, 21.8, 31.4)),
            ('trim', box(-3.2, -2.85, -0.55, 0.95, 21.8, 31.4)),
            ('trim', box(2.85, 3.2, -0.55, 0.95, 21.8, 31.4)),
        ]
        yield from transform_parts(bridge, angle=ang)


def _double_helix_staircase():
    """Two 180°-opposed interlocking helical stone staircases around a pierced central light well."""
    y0, y1 = HELIX_Y0, HELIX_Y1
    n_steps = HELIX_STEPS_PER_FLIGHT
    dy = (y1 - y0) / n_steps
    d_ang = HELIX_TURNS * tau / n_steps

    # Pierced cylindrical stone core wall with arched sightline openings between the two flights
    core_openings = []
    for lvl in range(6):
        oy0 = 1.4 + lvl * 3.05
        oy1 = oy0 + 1.65
        for k in range(4):
            ang = k * (pi * 0.5) + (lvl % 2) * (pi * 0.25)
            core_openings.append((ang - 0.24, ang + 0.24, oy0, oy1))
    yield from round_tower(
        0.0, 0.0, HELIX_R_WELL_OUT, HELIX_R_WELL_OUT, y0, y1 + 1.2,
        wall_t=HELIX_R_WELL_OUT - HELIX_R_WELL_IN,
        segs=20, course_h=0.64, role='limestone',
        openings=core_openings, stringcourse_ys=(6.2, 12.4, 19.2),
    )

    # Outer cage of 8 slender carved Renaissance piers framing the open stairwell
    r_cage = HELIX_R_TREAD_OUT + 0.42
    for k in range(8):
        ang = (k + 0.5) * tau / 8.0
        px, pz = r_cage * cos(ang), r_cage * sin(ang)
        yield 'trim', box(px - 0.28, px + 0.28, y0, y1, pz - 0.28, pz + 0.28)
        for fy in FLOOR_YS[1:]:
            yield 'keystone', box(px - 0.36, px + 0.36, fy - 0.36, fy + 0.04, pz - 0.36, pz + 0.36)

    # Two completely independent helices (flight=0 starts at 0, flight=1 starts at pi)
    for flight in (0, 1):
        phase = flight * pi
        tread_role = 'stair' if flight == 0 else 'quoin'
        rail_role = 'trim' if flight == 0 else 'limestone'
        for i in range(n_steps):
            a0 = phase + i * d_ang
            a1 = phase + (i + 1.15) * d_ang
            ca0, sa0, ca1, sa1 = cos(a0), sin(a0), cos(a1), sin(a1)
            sy0 = y0 + i * dy
            sy1 = y0 + (i + 1) * dy
            # Monolithic stone wedge tread spanning core to outer rail
            yield tread_role, prism_quad(
                (HELIX_R_WELL_OUT * ca0, HELIX_R_WELL_OUT * sa0),
                (HELIX_R_WELL_OUT * ca1, HELIX_R_WELL_OUT * sa1),
                (HELIX_R_TREAD_OUT * ca1, HELIX_R_TREAD_OUT * sa1),
                (HELIX_R_TREAD_OUT * ca0, HELIX_R_TREAD_OUT * sa0),
                sy0 - 0.08,
                sy1,
            )
            # Carved outer stone ramp/parapet rail climbing along the helix edge
            r_in = HELIX_R_TREAD_OUT - 0.22
            r_out = HELIX_R_TREAD_OUT + 0.04
            yield rail_role, prism_quad(
                (r_in * ca0, r_in * sa0),
                (r_in * ca1, r_in * sa1),
                (r_out * ca1, r_out * sa1),
                (r_out * ca0, r_out * sa0),
                sy1,
                sy1 + 0.92,
            )
            # Inner stone handrail ring on every 2nd step
            if i % 2 == 0:
                a2 = phase + (i + 2.05) * d_ang
                ca2, sa2 = cos(a2), sin(a2)
                yield 'darkstone', prism_quad(
                    (HELIX_R_WELL_OUT * ca0, HELIX_R_WELL_OUT * sa0),
                    (HELIX_R_WELL_OUT * ca2, HELIX_R_WELL_OUT * sa2),
                    ((HELIX_R_WELL_OUT + 0.14) * ca2, (HELIX_R_WELL_OUT + 0.14) * sa2),
                    ((HELIX_R_WELL_OUT + 0.14) * ca0, (HELIX_R_WELL_OUT + 0.14) * sa0),
                    sy1 + 0.78,
                    sy1 + 0.92,
                )


def _keep_facades_and_greek_cross():
    """Outer Renaissance facades (3 storeys with pilasters & slate friezes) + Greek-cross vaulted halls."""
    H = KEEP_HALF
    y_top = FLOOR_YS[-1]

    # Four outer square curtain walls spanning between the 4 corner drum towers (s in [4.5, 25.5] on 30m edge)
    # Walk CCW around the square so outward normal faces outward!
    corners = [(H, -H), (H, H), (-H, H), (-H, -H)]
    for side in range(4):
        p0 = corners[side]
        p1 = corners[(side + 1) % 4]
        # Only build span outside the corner drum tower footprints (from s=4.8 to s=25.2 along the 30m side)
        x0, z0 = p0
        x1, z1 = p1
        ux, uz = (x1 - x0) / 30.0, (z1 - z0) / 30.0
        q0 = (x0 + ux * 4.8, z0 + uz * 4.8)
        q1 = (x0 + ux * 25.2, z0 + uz * 25.2)
        seg_L = 20.4  # mid = 10.2
        # Openings: 3 storeys x 3 bays (central cardinal cross bay + flanking apartment windows)
        openings = []
        bay_xs = (3.4, 10.2, 17.0)
        for lvl, fy in enumerate(FLOOR_YS[:-1]):
            for bx in bay_xs:
                if lvl == 0 and bx == 10.2:
                    # Tall grand portal doorway on ground floor
                    openings.append((bx - 1.55, bx + 1.55, fy, fy + 4.1))
                else:
                    # Tall French Renaissance croisée window
                    openings.append((bx - 1.05, bx + 1.05, fy + 1.25, fy + 4.55))

        yield from ashlar_wall(
            q0, q1, 0.0, y_top, thick_bot=1.35, thick_top=1.25,
            course_h=0.68, block_len=1.70, role='limestone',
            openings=openings,
            stringcourse_ys=(6.15, 12.35, 18.85), string_role='trim',
        )

        # Horizontal dark-slate inlaid Renaissance frieze bands (coursed segments)
        nx, nz = uz, -ux
        for fy in (5.65, 11.85, 18.35):
            for k in range(6):
                a, b = seg_L * k / 6.0, seg_L * (k + 1) / 6.0
                pa = (q0[0] + ux * a, q0[1] + uz * a)
                pb = (q0[0] + ux * b, q0[1] + uz * b)
                yield 'darkstone', prism_quad(
                    (pa[0] + nx * 0.55, pa[1] + nz * 0.55),
                    (pb[0] + nx * 0.55, pb[1] + nz * 0.55),
                    (pb[0] + nx * 0.72, pb[1] + nz * 0.72),
                    (pa[0] + nx * 0.72, pa[1] + nz * 0.72),
                    fy, fy + 0.36,
                )
        # Vertical Renaissance pilasters dividing the facade bays + stone window mullions (croisées)
        for ps in (0.4, 6.8, 13.6, 20.0):
            px, pz = q0[0] + ux * ps, q0[1] + uz * ps
            yield 'trim', prism_quad(
                (px - ux * 0.35 + nx * 0.55, pz - uz * 0.35 + nz * 0.55),
                (px + ux * 0.35 + nx * 0.55, pz + uz * 0.35 + nz * 0.55),
                (px + ux * 0.35 + nx * 0.85, pz + uz * 0.35 + nz * 0.85),
                (px - ux * 0.35 + nx * 0.85, pz - uz * 0.35 + nz * 0.85),
                0.0, y_top,
            )
        for lvl, fy in enumerate(FLOOR_YS[:-1]):
            for bx in bay_xs:
                wx, wz = q0[0] + ux * bx, q0[1] + uz * bx
                if lvl == 0 and bx == 10.2:
                    # Semicircular Renaissance portal arch
                    arch = list(pointed_arch_ring(3.1, 1.45, 1.45, 0.34, n_voussoirs=9, pointed=False))
                    from .neon_citadel_masonry import place_on_segment
                    yield from place_on_segment(transform_parts(arch, tx=bx, ty=fy + 2.75), q0, q1, 0.0)
                else:
                    # Stone mullion cross (vertical + horizontal transom) inside every window
                    yield 'trim', prism_quad(
                        (wx - ux * 0.09, wz - uz * 0.09), (wx + ux * 0.09, wz + uz * 0.09),
                        (wx + ux * 0.09 + nx * 0.35, wz + uz * 0.09 + nz * 0.35),
                        (wx - ux * 0.09 + nx * 0.35, wz - uz * 0.09 + nz * 0.35),
                        fy + 1.25, fy + 4.55,
                    )
                    yield 'trim', prism_quad(
                        (wx - ux * 1.05, wz - uz * 1.05), (wx + ux * 1.05, wz + uz * 1.05),
                        (wx + ux * 1.05 + nx * 0.35, wz + uz * 1.05 + nz * 0.35),
                        (wx - ux * 1.05 + nx * 0.35, wz - uz * 1.05 + nz * 0.35),
                        fy + 3.15, fy + 3.35,
                    )

        # Roof terrace balustrade along facade crown (y = 19.2..20.5)
        n_bal = 14
        for k in range(n_bal):
            s = 0.6 + k * (seg_L - 1.2) / (n_bal - 1)
            bx, bz = q0[0] + ux * s, q0[1] + uz * s
            yield 'trim', prism_quad(
                (bx - ux * 0.12 + nx * 0.25, bz - uz * 0.12 + nz * 0.25),
                (bx + ux * 0.12 + nx * 0.25, bz + uz * 0.12 + nz * 0.25),
                (bx + ux * 0.12 + nx * 0.58, bz + uz * 0.12 + nz * 0.58),
                (bx - ux * 0.12 + nx * 0.58, bz - uz * 0.12 + nz * 0.58),
                y_top, y_top + 1.05,
            )
        for k in range(6):
            a, b = seg_L * k / 6.0, seg_L * (k + 1) / 6.0
            pa = (q0[0] + ux * a, q0[1] + uz * a)
            pb = (q0[0] + ux * b, q0[1] + uz * b)
            yield 'coping', prism_quad(
                (pa[0] + nx * 0.18, pa[1] + nz * 0.18), (pb[0] + nx * 0.18, pb[1] + nz * 0.18),
                (pb[0] + nx * 0.66, pb[1] + nz * 0.66), (pa[0] + nx * 0.66, pa[1] + nz * 0.66),
                y_top + 1.05, y_top + 1.28,
            )

    # Interior Greek-cross partition walls, gridded flagstone floor slabs (leaving central r=4.85 stairwell open!), & coffered vaults
    for lvl, fy in enumerate(FLOOR_YS):
        if lvl > 0:
            # 4 corner apartment floor decks subdivided into 3x3 stone slabs
            for sx in (-1, 1):
                for sz in (-1, 1):
                    xa, xb = sorted((sx * CROSS_HALF_W, sx * (H - 0.6)))
                    za, zb = sorted((sz * CROSS_HALF_W, sz * (H - 0.6)))
                    dx, dz = (xb - xa) / 3.0, (zb - za) / 3.0
                    for ix in range(3):
                        for iz in range(3):
                            yield 'flagstone', box(
                                xa + ix * dx, xa + (ix + 1) * dx - 0.02,
                                fy - 0.32, fy,
                                za + iz * dz, za + (iz + 1) * dz - 0.02,
                            )
            # 4 Greek-cross vestibule floor decks radiating from r = 4.85 out to H - 0.6 (subdivided)
            for sx in (-1, 1):
                xa, xb = sorted((sx * 4.85, sx * (H - 0.6)))
                dx = (xb - xa) / 3.0
                for ix in range(3):
                    for iz in range(2):
                        za = -CROSS_HALF_W + iz * CROSS_HALF_W
                        yield 'flagstone', box(xa + ix * dx, xa + (ix + 1) * dx - 0.02, fy - 0.32, fy, za, za + CROSS_HALF_W - 0.02)
            for sz in (-1, 1):
                za, zb = sorted((sz * 4.85, sz * (H - 0.6)))
                dz = (zb - za) / 3.0
                for iz in range(3):
                    for ix in range(2):
                        xa = -CROSS_HALF_W + ix * CROSS_HALF_W
                        yield 'flagstone', box(xa, xa + CROSS_HALF_W - 0.02, fy - 0.32, fy, za + iz * dz, za + (iz + 1) * dz - 0.02)
        if lvl < 3:
            # Four cardinal coffered barrel-vaulted Greek-cross arms on each storey!
            spring_y = fy + 3.45
            arm_len = H - 0.7 - 5.0  # 9.3m long arms
            for ang in (0.0, pi * 0.5, pi, 1.5 * pi):
                arm_v = list(barrel_vault(
                    arm_len, span=2 * CROSS_HALF_W - 0.5, rise=2.15, thick=0.28,
                    bays=4, n_voussoirs=9, pointed=False, role='vault', rib_role='rib',
                ))
                yield from transform_parts(arm_v, angle=ang, ty=spring_y, tz=5.0)
            # Interior Greek-cross pier walls framing the 4 apartments (with arched doorways into rooms)
            for sx in (-1, 1):
                for sz in (-1, 1):
                    # Wall along X at z = sz * CROSS_HALF_W
                    yield 'limestone', box(sx * 5.0, sx * 8.2, fy, fy + 5.8, sz * CROSS_HALF_W - 0.35, sz * CROSS_HALF_W + 0.35)
                    yield 'limestone', box(sx * 10.6, sx * (H - 0.6), fy, fy + 5.8, sz * CROSS_HALF_W - 0.35, sz * CROSS_HALF_W + 0.35)
                    yield 'limestone', box(sx * 8.2, sx * 10.6, fy + 3.6, fy + 5.8, sz * CROSS_HALF_W - 0.35, sz * CROSS_HALF_W + 0.35)
                    # Wall along Z at x = sx * CROSS_HALF_W
                    yield 'limestone', box(sx * CROSS_HALF_W - 0.35, sx * CROSS_HALF_W + 0.35, fy, fy + 5.8, sz * 5.0, sz * 8.2)
                    yield 'limestone', box(sx * CROSS_HALF_W - 0.35, sx * CROSS_HALF_W + 0.35, fy, fy + 5.8, sz * 10.6, sz * (H - 0.6))
                    yield 'limestone', box(sx * CROSS_HALF_W - 0.35, sx * CROSS_HALF_W + 0.35, fy + 3.6, fy + 5.8, sz * 8.2, sz * 10.6)


def _corner_drum_towers():
    """Four monumental corner drum towers with Renaissance fenestration and tall blue-slate spires."""
    y_top = 19.6
    for cx, cz in TOWER_CENTERS:
        # Outward corner azimuth
        a_out = np.arctan2(cz, cx)
        openings = []
        for fy in FLOOR_YS[:-1]:
            # Three tall Renaissance windows facing outward around the drum
            for da in (-0.95, 0.0, 0.95):
                openings.append((a_out + da - 0.14, a_out + da + 0.14, fy + 1.35, fy + 4.45))
            # Interior archway opening into the corner royal apartment
            a_in = a_out + pi
            openings.append((a_in - 0.34, a_in + 0.34, fy, fy + 3.8))

        # Slight plinth base + full drum shaft with horizontal dark-slate inlaid bands
        yield from round_tower(
            cx, cz, TOWER_R + 0.35, TOWER_R, 0.0, 1.8, wall_t=1.25,
            segs=20, course_h=0.60, role='limestone',
        )
        yield from round_tower(
            cx, cz, TOWER_R, TOWER_R, 1.8, y_top, wall_t=1.10,
            segs=20, course_h=0.68, role='limestone',
            band_role='darkstone', band_every=9, band_offset=2,
            openings=openings, stringcourse_ys=(6.15, 12.35, 18.85),
        )
        # Interior circular apartment floors inside each drum tower
        for fy in FLOOR_YS[1:]:
            yield from floor_disk(cx, cz, 0.2, TOWER_R - 1.0, fy - 0.30, fy, segs=16, role='flagstone')

        # Projecting Renaissance cornice collar at eaves
        yield from round_tower(
            cx, cz, TOWER_R + 0.38, TOWER_R + 0.38, y_top - 0.45, y_top + 0.15,
            wall_t=0.55, segs=20, course_h=0.60, role='trim',
        )
        # Towering blue-slate conical spire with slight bell-cast flare & gilded/copper finial!
        yield from conical_spire(
            cx, cz, TOWER_R + 0.45, y_top + 0.15, height=12.8,
            segs=20, tiers=11, role='blueslate', trim_role='copper', finial_h=2.4, bell_flare=0.14,
        )
        # Small upper dormer lucarne projecting proudly out of the slate spire
        lx = cx + (TOWER_R - 0.50) * cos(a_out)
        lz = cz + (TOWER_R - 0.50) * sin(a_out)
        yield from transform_parts(_lucarne_dormer(1.5, 2.8), angle=-a_out + pi * 0.5, tx=lx, ty=y_top + 0.4, tz=lz)


def _lucarne_dormer(width: float = 2.0, height: float = 3.8):
    """Sculpted French Renaissance pedimented dormer window (lucarne) facing +Z."""
    hw = 0.5 * width
    # Twin side pilasters & sill
    yield 'limestone', box(-hw, hw, 0.0, 0.45, -0.55, 0.55)
    yield 'trim', box(-hw, -hw + 0.36, 0.45, height * 0.65, -0.45, 0.48)
    yield 'trim', box(hw - 0.36, hw, 0.45, height * 0.65, -0.45, 0.48)
    # Recessed darkstone frame & cross mullion
    yield 'darkstone', box(-hw + 0.36, hw - 0.36, 0.45, height * 0.65, -0.42, -0.15)
    yield 'trim', box(-0.07, 0.07, 0.45, height * 0.65, -0.15, 0.20)
    yield 'trim', box(-hw + 0.36, hw - 0.36, height * 0.36, height * 0.44, -0.15, 0.20)
    # Stepped Renaissance entablature + triangular/shell gable pediment + pinnacle!
    y_ent = height * 0.65
    yield 'trim', box(-hw - 0.15, hw + 0.15, y_ent, y_ent + 0.32, -0.55, 0.58)
    for step in range(4):
        frac = 1.0 - step * 0.22
        y0 = y_ent + 0.32 + step * 0.28
        yield 'limestone', box(-hw * frac, hw * frac, y0, y0 + 0.28, -0.40, 0.40)
    # Central finial pinnacle + twin flanking candelabrum pinnacles
    yield 'keystone', cylinder_y(0.11, y_ent + 1.44, height + 0.65, 0.0, 0.0, sections=8)
    for sgn in (-1, 1):
        yield 'trim', cylinder_y(0.09, y_ent + 0.32, y_ent + 1.25, sgn * hw, 0.15, sections=8)


def _renaissance_chimney(height: float = 7.4):
    """Ornate Chambord chimney stack with dark-slate geometric inlays, pilasters & pediment cap."""
    # Molded base plinth
    yield 'limestone', box(-1.05, 1.05, 0.0, 1.2, -0.85, 0.85)
    # Tall ashlar shaft with inlaid dark-slate geometric medallions on front & back
    yield 'limestone', box(-0.88, 0.88, 1.2, height - 1.5, -0.68, 0.68)
    # Corner pilasters
    for sx in (-1, 1):
        for sz in (-1, 1):
            yield 'trim', box(sx * 0.72, sx * 0.96, 1.2, height - 1.5, sz * 0.54, sz * 0.76)
    # Inlaid slate panels (iconic Chambord dark-slate diamond/rectangle ornaments)
    for iy in (2.2, 4.0):
        if iy + 1.1 < height - 1.5:
            yield 'darkstone', box(-0.46, 0.46, iy, iy + 1.05, -0.74, 0.74)
            yield 'darkstone', box(-0.94, 0.94, iy, iy + 1.05, -0.36, 0.36)
    # Projecting cornice & twin terracotta/stone chimney pots
    yield 'trim', box(-1.12, 1.12, height - 1.5, height - 1.12, -0.92, 0.92)
    yield 'limestone', box(-0.82, 0.82, height - 1.12, height - 0.55, -0.62, 0.62)
    for sx in (-0.36, 0.36):
        yield 'trim', cylinder_y(0.22, height - 0.55, height + 0.45, sx, 0.0, sections=10)
        yield 'darkstone', cylinder_y(0.28, height + 0.35, height + 0.55, sx, 0.0, sections=10)


def _roofscape_and_lantern_tower():
    """Chambord's legendary roofscape: 4 pitched slate corner roofs, 12 chimneys, 12 dormers & central Tour-Lanterne."""
    y_terrace = FLOOR_YS[-1]  # 19.2

    # 1. Four steep hipped blue-slate roofs over the four corner apartment blocks
    for sx in (-1, 1):
        for sz in (-1, 1):
            cx = sx * 9.4
            cz = sz * 9.4
            # Layered stepped hipped slate pyramid roof (8 courses)
            w0 = 4.6
            h_roof = 6.2
            for j in range(8):
                t0, t1 = j / 8.0, (j + 1) / 8.0
                r0 = w0 * (1.0 - 0.78 * t0)
                r1 = w0 * (1.0 - 0.78 * t1)
                ry0 = y_terrace + t0 * h_roof
                ry1 = y_terrace + t1 * h_roof + 0.04
                yield 'blueslate', tapered_quad_prism(
                    (cx - r0, cz - r0), (cx + r0, cz - r0), (cx + r0, cz + r0), (cx - r0, cz + r0),
                    (cx - r1, cz - r1), (cx + r1, cz - r1), (cx + r1, cz + r1), (cx - r1, cz + r1),
                    ry0, ry1,
                )
            yield 'copper', box(cx - 1.05, cx + 1.05, y_terrace + h_roof, y_terrace + h_roof + 0.32, cz - 1.05, cz + 1.05)

    # 2. Twelve pedimented Renaissance dormer lucarnes (3 along each of the 4 keep facades)
    for side in range(4):
        ang = side * pi * 0.5
        for bx in (-6.8, 0.0, 6.8):
            yield from transform_parts(_lucarne_dormer(2.1, 4.1), angle=ang, tx=bx * cos(ang) + 14.3 * sin(ang), ty=y_terrace, tz=-bx * sin(ang) + 14.3 * cos(ang))

    # 3. Twelve monumental sculpted Renaissance chimneys across the roof terrace
    chimney_pts = [
        (-9.4, -4.4, 7.6), (9.4, -4.4, 7.6), (-9.4, 4.4, 7.6), (9.4, 4.4, 7.6),
        (-4.4, -9.4, 7.6), (4.4, -9.4, 7.6), (-4.4, 9.4, 7.6), (4.4, 9.4, 7.6),
        (-11.5, -11.5, 6.8), (11.5, -11.5, 6.8), (11.5, 11.5, 6.8), (-11.5, 11.5, 6.8),
    ]
    for cx, cz, ch in chimney_pts:
        yield from transform_parts(_renaissance_chimney(ch), tx=cx, ty=y_terrace, tz=cz)

    # 4. Central Soaring Open-Work Tour-Lanterne directly crowning the double-helix light well (y = 19.2..40.5!)
    # Lower octagonal open colonnade stage (y = 19.2..27.4) with 8 radiating stone flying buttresses
    r_lan1 = 4.6
    y_l1 = y_terrace + 7.8
    for k in range(8):
        ang = k * tau / 8.0
        px, pz = r_lan1 * cos(ang), r_lan1 * sin(ang)
        # Main octagonal pier with slate inlay
        yield 'limestone', cylinder_y(0.42, y_terrace, y_l1, px, pz, sections=10)
        yield 'trim', cylinder_y(0.54, y_l1 - 0.55, y_l1 + 0.15, px, pz, sections=10)
        # Radiating flying buttress flyer leaping outward to an outer terrace pinnacle pier
        r_out = 6.4
        ox, oz = r_out * cos(ang), r_out * sin(ang)
        yield 'limestone', cylinder_y(0.36, y_terrace, y_terrace + 5.2, ox, oz, sections=10)
        yield 'keystone', cone_y(0.32, y_terrace + 5.2, 1.4, ox, oz, sections=10)
        # Sloped stone flyer strut linking outer pinnacle to lantern drum
        ca, sa = cos(ang), sin(ang)
        tx_v, tz_v = -sa * 0.18, ca * 0.18
        yield 'trim', tapered_quad_prism(
            (ox - tx_v, oz - tz_v), (ox + tx_v, oz + tz_v), (ox + tx_v - ca * 0.45, oz + tz_v - sa * 0.45), (ox - tx_v - ca * 0.45, oz - tz_v - sa * 0.45),
            (px - tx_v + ca * 0.45, pz - tz_v + sa * 0.45), (px + tx_v + ca * 0.45, pz + tz_v + sa * 0.45), (px + tx_v, pz + tz_v), (px - tx_v, pz - tz_v),
            y_terrace + 3.8, y_l1 - 0.8,
        )
        # Round arch spanning between adjacent lantern piers
        ang_mid = (k + 0.5) * tau / 8.0
        chord = 2.0 * r_lan1 * sin(pi / 8.0) - 0.6
        arch = list(pointed_arch_ring(chord, 1.45, 0.55, 0.28, n_voussoirs=7, pointed=False))
        yield from transform_parts(
            arch,
            angle=-ang_mid + pi * 0.5,
            tx=r_lan1 * cos(pi / 8.0) * cos(ang_mid),
            ty=y_l1 - 1.75,
            tz=r_lan1 * cos(pi / 8.0) * sin(ang_mid),
        )

    # Ring cornice & solidly seated frustum dome transition (r=4.8 -> r=2.85) carrying the upper belvedere
    yield from round_tower(0.0, 0.0, r_lan1 + 0.35, r_lan1 + 0.35, y_l1, y_l1 + 0.75, 0.95, segs=16, course_h=0.75, role='trim')
    y_l2 = y_l1 + 2.6
    r_lan2 = 2.45
    yield from round_tower(0.0, 0.0, r_lan1 + 0.15, r_lan2 + 0.45, y_l1 + 0.75, y_l2, 0.85, segs=16, course_h=0.46, role='limestone')
    yield from round_tower(0.0, 0.0, r_lan2 + 0.52, r_lan2 + 0.52, y_l2 - 0.25, y_l2 + 0.22, 0.75, segs=16, course_h=0.47, role='trim')

    # Upper open belvedere lantern tier seated squarely on the r=2.95 stone drum (y_l2..y_l3)
    y_l3 = y_l2 + 5.0
    for k in range(8):
        ang = k * tau / 8.0
        px, pz = r_lan2 * cos(ang), r_lan2 * sin(ang)
        yield 'trim', cylinder_y(0.24, y_l2 + 0.15, y_l3, px, pz, sections=10)
    yield from round_tower(0.0, 0.0, r_lan2 + 0.28, r_lan2 + 0.28, y_l3, y_l3 + 0.55, 0.65, segs=16, course_h=0.55, role='trim')

    # Royal stone cupola & gilded fleur-de-lis crown rising to y ~ 41m
    yield from conical_spire(
        0.0, 0.0, r_lan2 + 0.18, y_l3 + 0.55, height=4.4,
        segs=16, tiers=6, role='blueslate', trim_role='gold', finial_h=2.8, bell_flare=0.22,
    )


def members():
    """Yield `(role, trimesh.Trimesh)` watertight solid members of Château de Chambord."""
    yield from _plinth_and_moat()
    yield from _double_helix_staircase()
    yield from _keep_facades_and_greek_cross()
    yield from _corner_drum_towers()
    yield from _roofscape_and_lantern_tower()
