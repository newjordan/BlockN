"""Château de Chenonceau — Loire Renaissance 5-Arch River-Gallery Bridge-Castle.

Architectural layout (Y-up metres, spanning north-to-south across the River Cher):
- Broad turquoise River Cher (z = -50..+14) framed by north & south embankments
- Iconic 5-Arch Renaissance Stone Bridge & Two-Storey Gallery (La Galerie, z = -47..-8):
  - Six cutwater river piers carrying five semicircular Loire tuffeau stone arches
  - Grand Ballroom Gallery with checkered black-and-white marble floor, arched river
    windows on both faces, coffered timber ceiling & upper pedimented dormer lucarnes
- Square Moated Château Keep (Château des Bohier, x in [-9.2, 9.2], z in [-8, 10]):
  - Four cantilevered corner bartizan turrets with witch-hat blue-slate spires
  - Projecting East Gothic-Renaissance Royal Chapel Apse with lancets & copper flèche
  - Central ribbed-vault vestibule & straight-flight Renaissance ceremonial staircase
- North Forecourt Drawbridge across the river moat + detached medieval cylindrical
  Tour des Marques keep (x = -12.5, z = +21.5) with conical blue-slate spire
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
    prism_quad,
    rib_vault_bay,
    round_tower,
    round_tower_crown,
    tapered_quad_prism,
    transform_parts,
)

# Signature structural coordinates (verified by pytest)
GALLERY_Z0 = -47.0
GALLERY_Z1 = -8.0
GALLERY_N_ARCHES = 5
GALLERY_HW = 3.55
GALLERY_FLOOR_Y = 3.2

KEEP_HX = 9.2
KEEP_Z0 = -8.0
KEEP_Z1 = 10.0
KEEP_Y_EAVE = 14.8

MARQUES_CENTER = (-12.5, 22.0)
MARQUES_R = 3.7
CHAPEL_CENTER = (12.8, 1.0)


def _lucarne(width: float = 1.65, height: float = 3.2):
    """Sculpted Loire Renaissance pedimented dormer window (lucarne) facing +Z."""
    hw = 0.5 * width
    yield 'limestone', box(-hw, hw, 0.0, 0.35, -0.45, 0.45)
    yield 'trim', box(-hw, -hw + 0.28, 0.35, height * 0.65, -0.38, 0.42)
    yield 'trim', box(hw - 0.28, hw, 0.35, height * 0.65, -0.38, 0.42)
    yield 'darkstone', box(-hw + 0.28, hw - 0.28, 0.35, height * 0.65, -0.34, -0.10)
    yield 'trim', box(-0.06, 0.06, 0.35, height * 0.65, -0.10, 0.18)
    yield 'trim', box(-hw + 0.28, hw - 0.28, height * 0.36, height * 0.44, -0.10, 0.18)
    ye = height * 0.65
    yield 'trim', box(-hw - 0.12, hw + 0.12, ye, ye + 0.26, -0.45, 0.48)
    for st in range(4):
        f = 1.0 - st * 0.22
        y0 = ye + 0.26 + st * 0.24
        yield 'limestone', box(-hw * f, hw * f, y0, y0 + 0.24, -0.32, 0.32)
    yield 'keystone', cylinder_y(0.09, ye + 1.22, height + 0.45, 0.0, 0.0, sections=8)


def _river_cher_and_banks():
    """Flowing turquoise River Cher, north forecourt parterre terrace & southern wooded riverbank."""
    yield 'bedrock', box(-34.0, 34.0, -4.0, -2.8, -58.0, 34.0)
    yield 'water', box(-33.5, 33.5, -2.8, -1.35, -49.5, 16.5)
    # South riverbank (z = -58..-46.5) where the 5-arch gallery bridge lands!
    yield 'earth', box(-33.5, 33.5, -2.8, 2.8, -58.0, -47.0)
    yield from ashlar_wall((-33.0, -47.0), (33.0, -47.0), -2.8, 3.0, 1.2, role='limestone', course_h=0.72, block_len=2.0)
    # North forecourt parterre terrace & stone retaining quay (z = +16.5..+34.0)
    yield 'earth', box(-33.5, 33.5, -2.8, 2.8, 16.5, 34.0)
    yield 'flagstone', box(-18.0, 18.0, 2.8, 3.15, 16.5, 33.0)
    yield from ashlar_wall((33.0, 16.5), (-33.0, 16.5), -2.8, 3.1, 1.2, role='limestone', course_h=0.72, block_len=2.0)


def _five_arch_river_gallery():
    """Catherine de' Medici's iconic 5-Arch Stone Bridge & Two-Storey Renaissance Ballroom Gallery across the Cher!"""
    z0, z1 = GALLERY_Z0, GALLERY_Z1  # -47.0 .. -8.0 (39m clear span!)
    n_ar = GALLERY_N_ARCHES          # 5 arches
    bay = (z1 - z0) / n_ar           # 7.8m per bay
    hw = GALLERY_HW                  # 3.55m half-width (7.1m wide gallery)
    pier_t = 1.55
    spring_y = -0.35
    fl1_y = GALLERY_FLOOR_Y          # 3.2m: Ballroom Gallery floor
    fl2_y = 8.6                      # 8.6m: Second-floor Gallery
    eave_y = 13.8                    # 13.8m: Cornice eaves

    # 1. Six Cutwater River Piers & FIVE Semicircular Stone Bridge Arches vaulting the River Cher!
    for k in range(n_ar + 1):
        pz = z0 + k * bay
        # Heavy travertine/tuffeau river pier with triangular upstream & downstream cutwater starlings!
        yield 'limestone', box(-hw - 0.35, hw + 0.35, -3.2, fl1_y - 0.25, pz - pier_t * 0.55, pz + pier_t * 0.55)
        for sgn in (-1, 1):
            # Pointed triangular stone cutwater prow jutting east & west into the Cher current!
            yield 'quoin', tapered_quad_prism(
                (sgn * (hw + 0.3), pz - pier_t * 0.52), (sgn * (hw + 0.3), pz + pier_t * 0.52),
                (sgn * (hw + 1.95), pz + 0.08), (sgn * (hw + 1.95), pz - 0.08),
                (sgn * (hw + 0.3), pz - pier_t * 0.45), (sgn * (hw + 0.3), pz + pier_t * 0.45),
                (sgn * (hw + 1.65), pz + 0.06), (sgn * (hw + 1.65), pz - 0.06),
                -3.0, fl1_y - 0.4,
            )
            # Stepped stone cutwater cap
            yield 'trim', box(min(sgn * (hw + 0.2), sgn * (hw + 1.75)), max(sgn * (hw + 0.2), sgn * (hw + 1.75)),
                              fl1_y - 0.4, fl1_y - 0.05, pz - pier_t * 0.48, pz + pier_t * 0.48)
        if k < n_ar:
            zc = pz + 0.5 * bay
            arc = list(pointed_arch_ring(bay - pier_t, 2.75, 2 * hw - 0.08, 0.48, n_voussoirs=13, pointed=False, role='voussoir', key_role='keystone'))
            yield from transform_parts(arc, angle=pi * 0.5, ty=spring_y, tz=zc)
            # Spandrel ashlar masonry above each river arch up to Ballroom Gallery floor
            yield 'limestone', box(-hw, hw, spring_y + 2.55, fl1_y - 0.22, pz + pier_t * 0.2, pz + bay - pier_t * 0.2)

    # 2. TWO-STOREY GALLERY WALLS (East & West facades pierced with 10 tall arched Renaissance river windows per floor!)
    n_win = 10
    win_step = (z1 - z0) / n_win
    g_openings = []
    for w in range(n_win):
        sc = (w + 0.5) * win_step
        g_openings.append((sc - 0.88, sc + 0.88, fl1_y + 0.85, fl1_y + 4.05))  # Ground ballroom river window
        g_openings.append((sc - 0.82, sc + 0.82, fl2_y + 0.95, fl2_y + 3.95))  # Upper gallery window

    yield from ashlar_wall((-hw, z1), (-hw, z0), fl1_y - 0.25, eave_y, 0.78, course_h=0.66, block_len=1.55,
                           role='limestone', openings=g_openings, stringcourse_ys=(fl1_y, fl2_y, eave_y - 0.25), string_role='trim')
    yield from ashlar_wall((hw, z0), (hw, z1), fl1_y - 0.25, eave_y, 0.78, course_h=0.66, block_len=1.55,
                           role='limestone', openings=g_openings, stringcourse_ys=(fl1_y, fl2_y, eave_y - 0.25), string_role='trim')
    # South Gallery End Facade (z = z0) with grand arched South Garden Portal
    yield from ashlar_wall((-hw, z0), (hw, z0), fl1_y - 0.25, eave_y, 0.85, course_h=0.66, block_len=1.5, role='limestone',
                           openings=[(hw - 1.35, hw + 1.35, fl1_y, fl1_y + 3.8), (hw - 0.95, hw + 0.95, fl2_y + 0.9, fl2_y + 3.9)])

    # Semicircular Renaissance window archivolts & stone mullions along BOTH river facades
    for sgn in (-1, 1):
        p0, p1 = ((-hw, z1), (-hw, z0)) if sgn < 0 else ((hw, z0), (hw, z1))
        w_parts = []
        for w in range(n_win):
            sc = (w + 0.5) * win_step
            for fy, rh in ((fl1_y, 3.25), (fl2_y, 3.15)):
                arc = list(pointed_arch_ring(1.72, 0.78, 0.82, 0.18, n_voussoirs=7, pointed=False, role='trim', key_role='keystone'))
                w_parts.extend(transform_parts(arc, tx=sc, ty=fy + rh, tz=0.05))
                w_parts.append(('trim', box(sc - 0.06, sc + 0.06, fy + 0.85, fy + rh + 0.65, 0.05, 0.25)))
                w_parts.append(('trim', box(sc - 0.86, sc + 0.86, fy + 2.45, fy + 2.60, 0.05, 0.25)))
        yield from place_on_segment(w_parts, p0, p1, 0.0)

    # 3. ICONIC CHECKERED BLACK-AND-WHITE MARBLE BALLROOM FLOOR (y = fl1_y) & COFFERED OAK CEILING!
    nx_t, nz_t = 4, 22
    dx_t, dz_t = (2 * (hw - 0.5)) / nx_t, (z1 - z0 - 1.0) / nz_t
    for ix in range(nx_t):
        for iz in range(nz_t):
            xa = -(hw - 0.5) + ix * dx_t
            za = z0 + 0.5 + iz * dz_t
            role = 'marble' if (ix + iz) % 2 == 0 else 'darkstone'
            yield role, box(xa + 0.01, xa + dx_t - 0.01, fl1_y - 0.22, fl1_y + 0.04, za + 0.01, za + dz_t - 0.01)
    # Coffered oak ceiling beams spanning the Ballroom Gallery & upper floor deck (y = fl2_y)
    for b in range(13):
        bz = z0 + 1.5 + b * ((z1 - z0 - 3.0) / 12.0)
        yield 'timber', box(-hw + 0.5, hw - 0.5, fl2_y - 0.65, fl2_y - 0.26, bz - 0.16, bz + 0.16)
    yield 'flagstone', box(-hw + 0.5, hw - 0.5, fl2_y - 0.26, fl2_y, z0 + 0.5, z1 - 0.5)

    # 4. STEEP BLUE-SLATE GALLERY ROOF + 10 SCULPTED RENAISSANCE DORMER LUCARNES & CHIMNEY STACKS!
    for j in range(6):
        t0, t1 = j / 6.0, (j + 1) / 6.0
        w0, w1 = (hw + 0.45) * (1.0 - 0.90 * t0), (hw + 0.45) * (1.0 - 0.90 * t1)
        ry0, ry1 = eave_y + 5.6 * t0, eave_y + 5.6 * t1 + 0.04
        yield 'blueslate', tapered_quad_prism(
            (-w0, z0 - 0.2), (w0, z0 - 0.2), (w0, z1 + 0.2), (-w0, z1 + 0.2),
            (-w1, z0 - 0.2), (w1, z0 - 0.2), (w1, z1 + 0.2), (-w1, z1 + 0.2),
            ry0, ry1,
        )
    yield 'copper', box(-0.14, 0.14, eave_y + 5.55, eave_y + 6.1, z0, z1)
    # 5 pedimented dormer lucarnes along EACH river side (10 total!)
    for sgn in (-1, 1):
        for k in range(5):
            lz = z0 + 4.2 + k * 7.6
            yield from transform_parts(_lucarne(1.65, 3.1), angle=(pi * 0.5 if sgn > 0 else -pi * 0.5), tx=sgn * (hw + 0.1), ty=eave_y, tz=lz)


def _chateau_des_bohier_keep_and_chapel():
    """Square Moated Renaissance Keep (Château des Bohier), 4 corner bartizans, Chapel Apse & straight stair."""
    HX = KEEP_HX
    Z0, Z1 = KEEP_Z0, KEEP_Z1  # -8 .. +10 (18m x 18.4m square keep sitting right in the river!)
    y_fl1 = GALLERY_FLOOR_Y    # 3.2
    y_fl2 = 8.8
    y_eave = KEEP_Y_EAVE       # 14.8

    # Massive stone mill-pier base rising out of the River Cher (y = -3.0..3.2)
    yield 'darkstone', box(-HX - 0.4, HX + 0.4, -3.2, y_fl1 - 0.25, Z0 - 0.4, Z1 + 0.4)
    yield 'flagstone', box(-HX, HX, y_fl1 - 0.25, y_fl1 + 0.04, Z0, Z1)

    # Four Renaissance Keep Facades (North portal, East Chapel connection, South Gallery connection, West river face)
    k_pts = [(-HX, Z0), (HX, Z0), (HX, Z1), (-HX, Z1)]
    for side in range(4):
        p0, p1 = k_pts[side], k_pts[(side + 1) % 4]
        L = hypot(p1[0] - p0[0], p1[1] - p0[1])
        mid = 0.5 * L
        openings = []
        # Ground & second floor mullioned windows + central portals on North & South!
        for off in (-5.4, 0.0, 5.4):
            if off == 0.0 and side in (0, 2):
                openings.append((mid - 1.75, mid + 1.75, y_fl1, y_fl1 + 4.2))
                openings.append((mid - 1.25, mid + 1.25, y_fl2 + 1.0, y_fl2 + 4.2))
            else:
                openings.append((mid + off - 0.95, mid + off + 0.95, y_fl1 + 1.1, y_fl1 + 4.3))
                openings.append((mid + off - 0.95, mid + off + 0.95, y_fl2 + 1.0, y_fl2 + 4.2))
        yield from ashlar_wall(p0, p1, y_fl1, y_eave, 1.15, 1.05, course_h=0.68, block_len=1.55,
                               role='limestone', openings=openings, stringcourse_ys=(y_fl2, y_eave - 0.3), string_role='trim', quoin_ends=True)

    # Central Rib-Vaulted Vestibule & Straight-Flight Renaissance Stone Staircase inside the Keep!
    for b in range(4):
        zc = Z0 + 2.25 + b * 4.5
        yield from transform_parts(
            rib_vault_bay(5.4, 4.4, y_fl1 + 3.15, 1.95, rib_t=0.18, web_t=0.15, role='vault', rib_role='trim', boss_role='keystone'),
            tx=0.0, tz=zc,
        )
    # Straight-flight Italianate Renaissance stone staircase ascending along the east vestibule wall (y = 3.2..8.8)!
    n_st = 20
    for k in range(n_st):
        za = -2.0 + k * (8.4 / n_st)
        hy = y_fl1 + (k + 1) * ((y_fl2 - y_fl1) / n_st)
        yield 'stair', box(2.8, 5.2, y_fl1, hy, za, za + 8.4 / n_st + 0.02)
    # Second-floor slab (leaving stair well clear!)
    yield 'flagstone', box(-HX + 0.8, 2.7, y_fl2 - 0.30, y_fl2, Z0 + 0.8, Z1 - 0.8)
    yield 'flagstone', box(5.3, HX - 0.8, y_fl2 - 0.30, y_fl2, Z0 + 0.8, Z1 - 0.8)

    # Steep French Renaissance Hipped Blue-Slate Roof + 8 Tall Dormer Lucarnes + 4 Sculpted Stone Chimneys!
    for j in range(7):
        t0, t1 = j / 7.0, (j + 1) / 7.0
        rx0, rx1 = (HX + 0.55) * (1.0 - 0.78 * t0), (HX + 0.55) * (1.0 - 0.78 * t1)
        rz0, rz1 = (0.5 * (Z1 - Z0) + 0.55) * (1.0 - 0.78 * t0), (0.5 * (Z1 - Z0) + 0.55) * (1.0 - 0.78 * t1)
        ry0, ry1 = y_eave + 8.2 * t0, y_eave + 8.2 * t1 + 0.04
        yield 'blueslate', tapered_quad_prism(
            (-rx0, 1.0 - rz0), (rx0, 1.0 - rz0), (rx0, 1.0 + rz0), (-rx0, 1.0 + rz0),
            (-rx1, 1.0 - rz1), (rx1, 1.0 - rz1), (rx1, 1.0 + rz1), (-rx1, 1.0 + rz1),
            ry0, ry1,
        )
    yield 'copper', box(-2.4, 2.4, y_eave + 8.15, y_eave + 8.75, -1.2, 3.2)
    for sx in (-4.8, 4.8):
        for sz in (-3.6, 5.6):
            yield 'limestone', box(sx - 0.65, sx + 0.65, y_eave + 4.0, y_eave + 10.6, sz - 0.52, sz + 0.52)
            yield 'trim', box(sx - 0.82, sx + 0.82, y_eave + 10.2, y_eave + 10.75, sz - 0.68, sz + 0.68)
    for bx in (-4.2, 4.2):
        yield from transform_parts(_lucarne(1.9, 3.6), angle=0.0, tx=bx, ty=y_eave, tz=Z1 + 0.1)
        yield from transform_parts(_lucarne(1.9, 3.6), angle=pi, tx=bx, ty=y_eave, tz=Z0 - 0.1)

    # FOUR ICONIC CANTILEVERED CORNER BARTIZAN TURRETS (Échauguettes) WITH WITCH-HAT BLUE-SLATE SPIRES!
    for sx in (-1, 1):
        for sz, zc in ((-1, Z0), (1, Z1)):
            yield from bartizan_turret(
                sx * (HX + 0.25), zc + sz * 0.25, y_corbel=12.6, body_h=3.6, radius=1.55, spire_h=6.8,
                segs=12, role='limestone', corbel_role='trim', roof_role='blueslate', trim_role='gold',
            )

    # PROJECTING EAST GOTHIC-RENAISSANCE ROYAL CHAPEL APSE jutting over the River Cher (x = +12.8, z = +1.0)!
    cx_c, cz_c = CHAPEL_CENTER
    yield 'darkstone', cylinder_y(3.6, -3.2, y_fl1, cx_c, cz_c, sections=10)
    yield from round_tower(cx_c, cz_c, 3.3, 3.3, y_fl1, y_eave - 0.6, 0.72, segs=10, course_h=0.68, role='limestone',
                           openings=[(a - 0.16, a + 0.16, y_fl1 + 1.8, y_eave - 2.4) for a in (-0.9, -0.45, 0.0, 0.45, 0.9)],
                           stringcourse_ys=(y_fl2, y_eave - 0.8))
    yield from conical_spire(cx_c, cz_c, 3.65, y_eave - 0.6, height=7.4, segs=10, tiers=8, role='blueslate', trim_role='gold', finial_h=2.4, bell_flare=0.22)


def _forecourt_drawbridge_and_tour_des_marques():
    """North moat stone-and-oak drawbridge & detached medieval cylindrical Tour des Marques keep!"""
    # Two-arch stone bridge + oak drawbridge crossing the north moat (z = 10.0..16.5)
    bw = 2.35
    yield 'limestone', box(-bw, bw, -3.0, 2.8, 12.8, 13.8)
    for zc in (11.4, 15.1):
        arc = list(pointed_arch_ring(2.6, 1.35, 2 * bw - 0.1, 0.34, n_voussoirs=7, pointed=False, role='voussoir'))
        yield from transform_parts(arc, angle=pi * 0.5, ty=1.45, tz=zc)
    yield 'oak', box(-bw + 0.2, bw - 0.2, 2.95, 3.22, 10.0, 16.5)
    for sx in (-bw, bw):
        yield 'limestone', box(sx - 0.24, sx + 0.24, 3.22, 4.18, 10.0, 16.5)

    # DETACHED MEDIEVAL CYLINDRICAL TOUR DES MARQUES KEEP on the north forecourt terrace (-12.5, +22.0)!
    mx, mz = MARQUES_CENTER
    mr = MARQUES_R
    yield from round_tower(mx, mz, mr + 0.45, mr, 2.8, 18.6, 0.92, segs=18, course_h=0.68, role='limestone',
                           openings=[(a - 0.12, a + 0.12, ys, ys + 2.4) for ys in (6.5, 12.5) for a in (-pi * 0.5, 0.0, pi * 0.5, pi)],
                           stringcourse_ys=(8.8, 14.5, 18.2))
    yield from round_tower_crown(mx, mz, mr, 18.6, segs=18, corbel_proj=0.48, role='limestone', machicolation=True)
    yield from conical_spire(mx, mz, mr + 0.58, 20.6, height=9.2, segs=18, tiers=9, role='blueslate', trim_role='gold', finial_h=2.0, bell_flare=0.20)
    # Slender attached Renaissance stair turret hugging Tour des Marques!
    yield from bartizan_turret(mx + mr + 0.55, mz - 1.2, y_corbel=9.5, body_h=9.6, radius=1.15, spire_h=4.6, segs=10, role='limestone', roof_role='blueslate', trim_role='copper')


def members():
    """Yield `(role, trimesh.Trimesh)` watertight solid members of Château de Chenonceau."""
    yield from _river_cher_and_banks()
    yield from _five_arch_river_gallery()
    yield from _chateau_des_bohier_keep_and_chapel()
    yield from _forecourt_drawbridge_and_tour_des_marques()
