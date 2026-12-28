"""Alhambra — Moorish-Andalusian Alcazaba Citadel & Nasrid Court of the Lions (Granada).

Architectural layout (Y-up metres, oriented west-east along the Sabika hill ridge):
- Terraced Sabika limestone-and-ochre hilltop spur (y = -8.0..0.0)
- Western Alcazaba Military Citadel (x = -36..-12):
  - Triangular prow bastion (Torre de la Pólvora) & double crenellated red-ochre tapial ramparts
  - Towering square Torre de la Vela watchtower (x = -28, y = 25.5m) with belfry arch
  - Torre del Homenaje & Torre Quebrada flanking the Plaza de Armas garrison ruins
- Eastern Nasrid Palace — Court of the Lions (Patio de los Leones, x = -6..+22, z = -10..+10):
  - Slender Macael marble colonnettes (single, coupled pairs & corner clusters)
  - Stilted horseshoe & stepped-muqarnas plaster arcades with pierced spandrel panels
  - Twin projecting domed Courtyard Pavilions (East & West Templetes) with tiled hip roofs
  - Four cruciform marble water channels feeding the central 12-Lion Alabaster Fountain
  - Flanking Hall of the Abencerrajes (S), Hall of the Two Sisters (N) with star cupolas,
    and the monumental square Comares Tower (Torre de Comares, y = 28.5m)
"""
from __future__ import annotations

from math import atan2, cos, hypot, pi, sin, tau
import numpy as np

from .neon_citadel_masonry import (
    ashlar_wall,
    box,
    crenellated_parapet,
    cylinder_y,
    hex_solid,
    place_on_segment,
    pointed_arch_ring,
    prism_quad,
    spiral_stair,
    tapered_quad_prism,
    transform_parts,
    wall_walk_paving,
    _U,
    _V,
    _W,
)

# Signature structural coordinates (verified by pytest)
VELA_CX = -27.5
VELA_CZ = 0.0
VELA_Y_TOP = 24.5

LIONS_CX = 8.0
LIONS_CZ = 0.0
LIONS_HX = 11.2
LIONS_HZ = 6.4
N_LIONS = 12

COMARES_CX = 8.0
COMARES_CZ = 16.5
COMARES_Y_TOP = 28.2


def _horseshoe_arch(span: float, rise: float, depth: float, ring_t: float, n_voussoirs: int = 11, role: str = 'plaster', key_role: str = 'gold'):
    """Moorish stilted horseshoe arch sweeping > 180 deg (from -22 deg to +202 deg) in local XY."""
    r_in = 0.5 * span / cos(0.12 * pi)
    yc = 0.5 * span * sin(0.12 * pi) / cos(0.12 * pi)
    a0_tot = -0.12 * pi
    a1_tot = 1.12 * pi
    z0, z1 = -0.5 * depth, 0.5 * depth
    mid = n_voussoirs // 2
    for k in range(n_voussoirs):
        a0 = a0_tot + (a1_tot - a0_tot) * k / n_voussoirs
        a1 = a0_tot + (a1_tot - a0_tot) * (k + 1) / n_voussoirs
        rt = ring_t * (1.22 if k == mid else 1.0)
        ix0, iy0 = r_in * cos(a0), yc + r_in * sin(a0) * (rise / (r_in + yc))
        ix1, iy1 = r_in * cos(a1), yc + r_in * sin(a1) * (rise / (r_in + yc))
        ox0, oy0 = (r_in + rt) * cos(a0), yc + (r_in + rt) * sin(a0) * (rise / (r_in + yc))
        ox1, oy1 = (r_in + rt) * cos(a1), yc + (r_in + rt) * sin(a1) * (rise / (r_in + yc))
        px = (1 - _U) * ((1 - _V) * ix0 + _V * ox0) + _U * ((1 - _V) * ix1 + _V * ox1)
        py = (1 - _U) * ((1 - _V) * iy0 + _V * oy0) + _U * ((1 - _V) * iy1 + _V * oy1)
        pz = z0 + (z1 - z0) * _W
        yield (key_role if k == mid else role), hex_solid(np.column_stack((px, py, pz)))


def _sabika_hill_spur():
    """Stepped craggy Sabika hill plateau carrying the Alcazaba citadel and Nasrid palaces."""
    hull = [
        (-38.0, 0.0),
        (-31.0, -10.5),
        (-13.0, -13.5),
        (25.0, -14.5),
        (27.0, 14.5),
        (16.0, 22.5),
        (-13.0, 14.0),
        (-31.0, 10.5),
    ]
    for y_top, y_bot, s_top, s_bot, role in [
        (0.0, -3.5, 1.00, 1.08, 'cliff'),
        (-3.5, -7.8, 1.08, 1.20, 'bedrock'),
    ]:
        n = len(hull)
        for i in range(n):
            p0, p1 = hull[i], hull[(i + 1) % n]
            b0 = (p0[0] * s_bot, p0[1] * s_bot)
            b1 = (p1[0] * s_bot, p1[1] * s_bot)
            t0 = (p0[0] * s_top, p0[1] * s_top)
            t1 = (p1[0] * s_top, p1[1] * s_top)
            yield role, tapered_quad_prism(
                (-5.0, 0.0), (-4.9, 0.01), b1, b0,
                (-5.0, 0.0), (-4.9, 0.01), t1, t0,
                y_bot, y_top,
            )


def _alcazaba_citadel():
    """Western red-ochre Moorish Alcazaba fortress: Torre de la Vela, Homenaje, Quebrada & double ramparts."""
    # Outer Alcazaba rampart contour (CCW around western hill prow)
    alc_pts = [
        (-35.5, 0.0),
        (-28.5, -8.5),
        (-13.0, -10.5),
        (-10.5, -10.5),
        (-10.5, 10.5),
        (-13.0, 10.5),
        (-28.5, 8.5),
    ]
    n = len(alc_pts)
    for i in range(n):
        p0, p1 = alc_pts[i], alc_pts[(i + 1) % n]
        # Skip interior east partition face opening into the palace esplanade
        if i == 3:
            yield from ashlar_wall(p0, p1, 0.0, 7.6, 1.5, course_h=0.72, block_len=1.7, role='tapial',
                                   openings=[(8.5, 12.5, 0.0, 4.2)])
            arch = list(_horseshoe_arch(4.0, 2.1, 1.65, 0.36, n_voussoirs=11, role='voussoir', key_role='keystone'))
            yield from place_on_segment(transform_parts(arch, tx=10.5, ty=2.3), p0, p1, 0.0)
            continue
        yield from ashlar_wall(p0, p1, -1.5, 2.2, thick_bot=2.8, thick_top=2.1, course_h=0.74, block_len=1.8, role='darkstone')
        yield from ashlar_wall(p0, p1, 2.2, 9.6, thick_bot=2.1, thick_top=1.8, course_h=0.72, block_len=1.75, role='tapial',
                               band_role='sandstone', band_every=4, stringcourse_ys=(9.2,))
        yield from wall_walk_paving(p0, p1, 9.6, 1.8)
        yield from crenellated_parapet(p0, p1, 9.6, 1.8, role='tapial', cap_role='sandstone', merlon_w=1.05, embrasure_w=0.68, merlon_h=1.15)

    # Low terraced triangular western prow barbican (Torre de la Pólvora / Jardín de los Adarves)
    yield 'earth', prism_quad((-35.0, 0.0), (-29.0, -7.8), (-24.0, -7.8), (-24.0, 7.8), -0.1, 0.35)
    yield 'flagstone', box(-28.5, -11.0, -0.15, 0.05, -9.5, 9.5)

    # 1. TORRE DE LA VELA (Massive square Moorish Watch Tower at x = -27.5, y = 0..24.5m!)
    vx, vz = VELA_CX, VELA_CZ
    vhw = 4.9
    v_pts = [(vx - vhw, vz - vhw), (vx + vhw, vz - vhw), (vx + vhw, vz + vhw), (vx - vhw, vz + vhw)]
    for side in range(4):
        p0, p1 = v_pts[side], v_pts[(side + 1) % 4]
        openings = [(3.8, 6.0, yw, yw + 2.8) for yw in (10.5, 17.5)]
        yield from ashlar_wall(p0, p1, 0.0, 5.2, thick_bot=2.2, thick_top=1.6, course_h=0.74, block_len=1.6, role='tapial')
        yield from ashlar_wall(p0, p1, 5.2, VELA_Y_TOP, thick_bot=1.6, thick_top=1.45, course_h=0.72, block_len=1.55,
                               role='tapial', band_role='sandstone', band_every=5, openings=openings, stringcourse_ys=(VELA_Y_TOP - 0.35,))
        yield from crenellated_parapet(p0, p1, VELA_Y_TOP, 1.45, role='tapial', cap_role='limestone', merlon_w=1.0, embrasure_w=0.62, merlon_h=1.20)
        # Horseshoe twin-arch window trim on upper storeys
        for yw in (10.5, 17.5):
            h_arch = list(_horseshoe_arch(2.2, 1.15, 0.9, 0.24, n_voussoirs=7, role='trim', key_role='keystone'))
            yield from place_on_segment(transform_parts(h_arch, tx=vhw, ty=yw + 1.65, tz=0.25), p0, p1, 0.0)
    # Interior floors, helical stair & iconic crowning stone bell-gable (Espadaña) on Torre de la Vela!
    for fy in (7.5, 15.0, VELA_Y_TOP):
        yield 'flagstone', box(vx - vhw + 1.1, vx + vhw - 1.1, fy - 0.30, fy, vz - vhw + 1.1, vz + vhw - 1.1)
    yield from spiral_stair(vx - 1.4, vz - 1.4, 0.32, 1.35, 0.0, VELA_Y_TOP - 0.2, n_steps=64, turns=3.5, role='stair', newel_role='sandstone')
    # Espadaña stone bell gable rising on the western parapet of Torre de la Vela
    yield 'limestone', box(vx - vhw - 0.2, vx - vhw + 0.65, VELA_Y_TOP + 1.1, VELA_Y_TOP + 4.2, vz - 1.5, vz - 0.65)
    yield 'limestone', box(vx - vhw - 0.2, vx - vhw + 0.65, VELA_Y_TOP + 1.1, VELA_Y_TOP + 4.2, vz + 0.65, vz + 1.5)
    yield 'limestone', box(vx - vhw - 0.2, vx - vhw + 0.65, VELA_Y_TOP + 4.1, VELA_Y_TOP + 5.2, vz - 1.65, vz + 1.65)
    yield 'gold', cylinder_y(0.38, VELA_Y_TOP + 2.4, VELA_Y_TOP + 3.4, vx - vhw + 0.2, vz, sections=10)

    # 2. TORRE DEL HOMENAJE (NE Alcazaba) & TORRE QUEBRADA (SE Alcazaba)
    for cx, cz, hw, yt in [(-13.5, 8.2, 3.8, 21.0), (-13.5, -8.2, 3.5, 18.6)]:
        t_pts = [(cx - hw, cz - hw), (cx + hw, cz - hw), (cx + hw, cz + hw), (cx - hw, cz + hw)]
        for side in range(4):
            p0, p1 = t_pts[side], t_pts[(side + 1) % 4]
            yield from ashlar_wall(p0, p1, 0.0, yt, 1.35, 1.25, course_h=0.72, block_len=1.55, role='tapial', band_role='sandstone', band_every=5)
            yield from crenellated_parapet(p0, p1, yt, 1.25, role='tapial', cap_role='limestone', merlon_w=1.0, embrasure_w=0.6)
        yield 'flagstone', box(cx - hw + 0.8, cx + hw - 0.8, yt - 0.3, yt, cz - hw + 0.8, cz + hw - 0.8)

    # 3. Low Plaza de Armas garrison barrack & cistern foundation ruins inside the Alcazaba!
    for rz in (-5.2, -1.6, 2.0, 5.2):
        yield 'sandstone', box(-21.8, -16.8, 0.0, 1.45, rz - 0.32, rz + 0.32)
    yield 'water', box(-21.2, -18.4, 0.05, 0.55, -1.2, 1.6)


def _court_of_the_lions_and_nasrid_palaces():
    """Nasrid Court of the Lions (124 marble shafts, horseshoe arcades, twin pavilions & 12-Lion Fountain) + Comares Tower."""
    cx, cz = LIONS_CX, LIONS_CZ
    hx, hz = LIONS_HX, LIONS_HZ  # Inner open courtyard: 22.4m x 12.8m
    gal_w = 2.9                  # Covered perimeter gallery width
    ox, oz = hx + gal_w, hz + gal_w  # Outer gallery enclosure: 28.2m x 18.6m
    y_col_top = 3.25
    y_eave = 6.2

    # White Macael marble courtyard pavement (+0.08m above cliff top to prevent Z-fighting) + FOUR CRUCIFORM WATER CHANNELS!
    yield 'marble', box(cx - ox, cx + ox, -0.20, 0.08, cz - oz, cz + oz)
    # Four turquoise water channels meeting cleanly at the central Fountain of the Lions
    yield 'water', box(cx - ox + 0.8, cx + ox - 0.8, 0.04, 0.14, cz - 0.24, cz + 0.24)
    yield 'water', box(cx - 0.24, cx + 0.24, 0.04, 0.14, cz - oz + 0.8, cz + oz - 0.8)
    # Marble curb rims framing the water channels
    for sgn in (-1, 1):
        yield 'trim', box(cx - hx + 0.4, cx - 2.1, 0.08, 0.20, cz + sgn * 0.24, cz + sgn * 0.38)
        yield 'trim', box(cx + 2.1, cx + hx - 0.4, 0.08, 0.20, cz + sgn * 0.24, cz + sgn * 0.38)
        yield 'trim', box(cx + sgn * 0.24, cx + sgn * 0.38, 0.08, 0.20, cz - hz + 0.4, cz - 2.1)
        yield 'trim', box(cx + sgn * 0.24, cx + sgn * 0.38, 0.08, 0.20, cz + 2.1, cz + hz - 0.4)

    # CENTRAL TWELVE-LION ALABASTER FOUNTAIN (Fuente de los Leones at (LIONS_CX, LIONS_CZ))!
    # Lower octagonal marble water basin + 12 radiating stylized sculpted alabaster lions carrying the dodecagonal bowl!
    for k in range(N_LIONS):
        a0, a1 = k * tau / N_LIONS, (k + 1) * tau / N_LIONS
        am = 0.5 * (a0 + a1)
        ca0, sa0, ca1, sa1 = cos(a0), sin(a0), cos(a1), sin(a1)
        # Outer ground-level water basin curb
        yield 'marble', prism_quad(
            (cx + 1.95 * ca0, cz + 1.95 * sa0), (cx + 1.95 * ca1, cz + 1.95 * sa1),
            (cx + 2.25 * ca1, cz + 2.25 * sa1), (cx + 2.25 * ca0, cz + 2.25 * sa0),
            0.0, 0.32,
        )
        yield 'water', prism_quad(
            (cx + 0.15 * ca0, cz + 0.15 * sa0), (cx + 0.15 * ca1, cz + 0.15 * sa1),
            (cx + 1.95 * ca1, cz + 1.95 * sa1), (cx + 1.95 * ca0, cz + 1.95 * sa0),
            0.02, 0.24,
        )
        # Sculpted stylized Alabaster Lion body, legs & head facing radially outward!
        lx, lz = cx + 1.18 * cos(am), cz + 1.18 * sin(am)
        lion = [
            ('marble', box(-0.16, 0.16, 0.22, 0.92, -0.22, 0.42)),  # Lion body
            ('trim', box(-0.14, 0.14, 0.72, 1.10, 0.28, 0.54)),    # Lion head & mane
            ('marble', box(-0.14, -0.05, 0.02, 0.48, 0.22, 0.34)), # Front left leg
            ('marble', box(0.05, 0.14, 0.02, 0.48, 0.22, 0.34)),   # Front right leg
        ]
        yield from transform_parts(lion, angle=-am + pi * 0.5, tx=lx, ty=0.0, tz=lz)
    # Central pedestal & elevated 12-sided carved Alabaster Fountain Bowl + water jet!
    yield 'marble', cylinder_y(0.55, 0.0, 1.18, cx, cz, sections=12)
    yield 'trim', cylinder_y(1.22, 1.08, 1.56, cx, cz, sections=12)
    yield 'water', cylinder_y(1.04, 1.48, 1.62, cx, cz, sections=12)
    yield 'gold', cylinder_y(0.18, 1.55, 2.05, cx, cz, sections=10)

    # SLENDER MARBLE COLONNADE & PIERCED HORSESHOE MUQARNAS ARCADES ON ALL 4 SIDES OF COURT OF THE LIONS!
    # Iconic Nasrid rhythm: alternating single and coupled double Macael marble colonnettes!
    def arcade_run(p0, p1, n_bays: int, coupled_every: int = 2):
        L = hypot(p1[0] - p0[0], p1[1] - p0[1])
        bay = L / n_bays
        parts = []
        for b in range(n_bays + 1):
            sx = b * bay
            is_coupled = (b % coupled_every == 0) or b in (0, n_bays)
            if is_coupled:
                for dz in (-0.17, 0.17):
                    parts.append(('marble', cylinder_y(0.085, 0.0, y_col_top, sx, dz, sections=10)))
                    parts.append(('gold', box(sx - 0.13, sx + 0.13, y_col_top - 0.26, y_col_top + 0.04, dz - 0.13, dz + 0.13)))
            else:
                parts.append(('marble', cylinder_y(0.09, 0.0, y_col_top, sx, 0.0, sections=10)))
                parts.append(('gold', box(sx - 0.14, sx + 0.14, y_col_top - 0.26, y_col_top + 0.04, -0.14, 0.14)))
            if b < n_bays:
                sc = sx + 0.5 * bay
                # Stilted Moorish horseshoe arch + pierced sebka stucco spandrel frame!
                parts.extend(transform_parts(
                    _horseshoe_arch(bay - 0.22, 1.25, 0.34, 0.20, n_voussoirs=9, role='plaster', key_role='gold'),
                    tx=sc, ty=y_col_top, tz=0.0,
                ))
                # Pierced stucco spandrel cornice & carved wooden eaves frieze above the arches
                parts.append(('plaster', box(sx + 0.04, sx + bay - 0.04, y_col_top + 1.32, y_eave - 0.45, -0.16, 0.16)))
                parts.append(('timber', box(sx, sx + bay, y_eave - 0.45, y_eave - 0.08, -0.26, 0.26)))
        yield from place_on_segment(parts, p0, p1, 0.0)

    # Four perimeter colonnades (North, South: 10 bays each; East, West: 6 bays each!)
    yield from arcade_run((cx - hx, cz - hz), (cx + hx, cz - hz), n_bays=10, coupled_every=2)
    yield from arcade_run((cx + hx, cz + hz), (cx - hx, cz + hz), n_bays=10, coupled_every=2)
    yield from arcade_run((cx + hx, cz - hz), (cx + hx, cz + hz), n_bays=6, coupled_every=2)
    yield from arcade_run((cx - hx, cz + hz), (cx - hx, cz - hz), n_bays=6, coupled_every=2)

    # TWIN PROJECTING COURTYARD PAVILIONS (Templetes) jutting 3.4m into East & West ends of the Court of the Lions!
    for sgn in (-1, 1):
        px = cx + sgn * (hx - 1.75)
        pw, pd = 1.75, 2.35
        # Clustered slender marble colonnettes at all 4 corners + midpoint columns (16 shafts per pavilion!)
        pav_cols = [
            (-pw, -pd), (-pw, pd), (pw, -pd), (pw, pd),
            (0.0, -pd), (0.0, pd), (-sgn * pw, -0.85), (-sgn * pw, 0.85),
        ]
        for dx_c, dz_c in pav_cols:
            for j_off in (-0.14, 0.14):
                yield 'marble', cylinder_y(0.08, 0.0, y_col_top + 0.35, px + dx_c + j_off * 0.5, cz + dz_c + j_off * 0.5, sections=8)
            yield 'gold', box(px + dx_c - 0.20, px + dx_c + 0.20, y_col_top + 0.15, y_col_top + 0.48, cz + dz_c - 0.20, cz + dz_c + 0.20)
        # Pavilion stilted horseshoe arches on all 3 projecting sides + carved stucco attic & pyramidal tiled roof!
        yield from transform_parts(_horseshoe_arch(2 * pd - 0.4, 1.45, 0.36, 0.24, n_voussoirs=9), angle=pi * 0.5, tx=px - sgn * pw, ty=y_col_top + 0.48, tz=cz)
        for sz in (-1, 1):
            yield from transform_parts(_horseshoe_arch(2 * pw - 0.3, 1.35, 0.36, 0.24, n_voussoirs=9), tx=px, ty=y_col_top + 0.48, tz=cz + sz * pd)
        yield 'plaster', box(px - pw - 0.1, px + pw + 0.1, y_col_top + 1.85, y_eave + 0.65, cz - pd - 0.1, cz + pd + 0.1)
        # Stepped pyramidal Andalusian terracotta tile pavilion roof with glazed copper-green ridge finial!
        for j in range(6):
            t0, t1 = j / 6.0, (j + 1) / 6.0
            rx0, rx1 = (pw + 0.55) * (1.0 - 0.90 * t0), (pw + 0.55) * (1.0 - 0.90 * t1)
            rz0, rz1 = (pd + 0.55) * (1.0 - 0.90 * t0), (pd + 0.55) * (1.0 - 0.90 * t1)
            ry0, ry1 = y_eave + 0.65 + 3.4 * t0, y_eave + 0.65 + 3.4 * t1 + 0.04
            yield 'terracotta', tapered_quad_prism(
                (px - rx0, cz - rz0), (px + rx0, cz - rz0), (px + rx0, cz + rz0), (px - rx0, cz + rz0),
                (px - rx1, cz - rz1), (px + rx1, cz - rz1), (px + rx1, cz + rz1), (px - rx1, cz + rz1),
                ry0, ry1,
            )
        yield 'gold', cylinder_y(0.14, y_eave + 4.0, y_eave + 4.9, px, cz, sections=8)

    # Outer Gallery Enclosure Walls & Sloped Andalusian Terracotta Tiled Gallery Roofs!
    yield from ashlar_wall((cx - ox, cz - oz), (cx + ox, cz - oz), 0.0, y_eave + 1.8, 0.85, course_h=0.70, block_len=1.6, role='tapial',
                           openings=[(ox - 2.4, ox + 2.4, 0.0, 4.4)])
    yield from ashlar_wall((cx + ox, cz + oz), (cx - ox, cz + oz), 0.0, y_eave + 1.8, 0.85, course_h=0.70, block_len=1.6, role='tapial',
                           openings=[(ox - 2.4, ox + 2.4, 0.0, 4.4)])
    yield from ashlar_wall((cx + ox, cz - oz), (cx + ox, cz + oz), 0.0, y_eave + 1.8, 0.85, course_h=0.70, block_len=1.6, role='tapial',
                           openings=[(oz - 2.2, oz + 2.2, 0.0, 4.2)])
    yield from ashlar_wall((cx - ox, cz + oz), (cx - ox, cz - oz), 0.0, y_eave + 1.8, 0.85, course_h=0.70, block_len=1.6, role='tapial',
                           openings=[(oz - 2.2, oz + 2.2, 0.0, 4.2)])

    # Sloped terracotta roofs covering all 4 courtyard galleries (sloping inward toward the courtyard eaves!)
    for sgn in (-1, 1):
        # North & South gallery roofs
        for j in range(4):
            t0, t1 = j / 4.0, (j + 1) / 4.0
            za = cz + sgn * (hz - 0.35 + (gal_w + 0.55) * t0)
            zb = cz + sgn * (hz - 0.35 + (gal_w + 0.55) * t1)
            ry0 = y_eave - 0.1 + 1.85 * t0
            ry1 = y_eave - 0.1 + 1.85 * t1
            yield 'terracotta', prism_quad(
                (cx - ox - 0.2, min(za, zb)), (cx + ox + 0.2, min(za, zb)),
                (cx + ox + 0.2, max(za, zb)), (cx - ox - 0.2, max(za, zb)),
                ry0, ry1 + 0.16,
            )
        # East & West gallery roofs
        for j in range(4):
            t0, t1 = j / 4.0, (j + 1) / 4.0
            xa = cx + sgn * (hx - 0.35 + (gal_w + 0.55) * t0)
            xb = cx + sgn * (hx - 0.35 + (gal_w + 0.55) * t1)
            ry0 = y_eave - 0.1 + 1.85 * t0
            ry1 = y_eave - 0.1 + 1.85 * t1
            yield 'terracotta', prism_quad(
                (min(xa, xb), cz - hz), (max(xa, xb), cz - hz),
                (max(xa, xb), cz + hz), (min(xa, xb), cz + hz),
                ry0, ry1 + 0.16,
            )

    # FLANKING ROYAL MUQARNAS DOMED HALLS: Hall of the Abencerrajes (South) & Hall of the Two Sisters (North)!
    for sgn in (-1, 1):
        hz_c = cz + sgn * (oz + 3.6)
        hw_h = 3.6
        # Square lower chamber + upper octagonal clerestory lantern drum + stepped muqarnas dome + tiled roof!
        for k_s, (qa, qb) in enumerate([
            ((cx - hw_h, hz_c - hw_h), (cx + hw_h, hz_c - hw_h)),
            ((cx + hw_h, hz_c - hw_h), (cx + hw_h, hz_c + hw_h)),
            ((cx + hw_h, hz_c + hw_h), (cx - hw_h, hz_c + hw_h)),
            ((cx - hw_h, hz_c + hw_h), (cx - hw_h, hz_c - hw_h)),
        ]):
            op = [(1.8, 5.4, 0.0, 4.4)] if ((sgn > 0 and k_s == 0) or (sgn < 0 and k_s == 2)) else [(2.4, 4.8, 7.6, 10.0)]
            yield from ashlar_wall(qa, qb, 0.0, 11.4, 0.85, course_h=0.70, block_len=1.5, role='tapial', openings=op, stringcourse_ys=(7.4, 11.1))
        # Interior gilded stepped muqarnas star-dome cupola (visible in section & interior cutaway!)
        for tier in range(5):
            r_m = 3.1 - tier * 0.52
            y_m = 8.4 + tier * 0.58
            for k in range(8):
                a0, a1 = k * tau / 8.0 + tier * pi / 16.0, (k + 1) * tau / 8.0 + tier * pi / 16.0
                yield ('gold' if tier % 2 == 1 else 'plaster'), prism_quad(
                    (cx + (r_m - 0.35) * cos(a0), hz_c + (r_m - 0.35) * sin(a0)),
                    (cx + (r_m - 0.35) * cos(a1), hz_c + (r_m - 0.35) * sin(a1)),
                    (cx + r_m * cos(a1), hz_c + r_m * sin(a1)),
                    (cx + r_m * cos(a0), hz_c + r_m * sin(a0)),
                    y_m, y_m + 0.56,
                )
        # Pyramidal Andalusian terracotta tiled roof over each royal hall cupola
        for j in range(5):
            t0, t1 = j / 5.0, (j + 1) / 5.0
            w0, w1 = (hw_h + 0.45) * (1.0 - 0.90 * t0), (hw_h + 0.45) * (1.0 - 0.90 * t1)
            ry0, ry1 = 11.4 + 3.8 * t0, 11.4 + 3.8 * t1 + 0.04
            yield 'terracotta', tapered_quad_prism(
                (cx - w0, hz_c - w0), (cx + w0, hz_c - w0), (cx + w0, hz_c + w0), (cx - w0, hz_c + w0),
                (cx - w1, hz_c - w1), (cx + w1, hz_c - w1), (cx + w1, hz_c + w1), (cx - w1, hz_c + w1),
                ry0, ry1,
            )

    # MONUMENTAL TORRE DE COMARES (Royal Keep of the Ambassadors overlooking the North cliff, y = 0..28.2m!)
    tcx, tcz = COMARES_CX, COMARES_CZ
    thw = 5.4
    c_pts = [(tcx - thw, tcz - thw), (tcx + thw, tcz - thw), (tcx + thw, tcz + thw), (tcx - thw, tcz + thw)]
    for side in range(4):
        p0, p1 = c_pts[side], c_pts[(side + 1) % 4]
        # Triple horseshoe balcony windows of the Hall of the Ambassadors!
        openings = [
            (2.2, 3.6, 13.5, 16.5), (4.7, 6.1, 13.5, 16.5), (7.2, 8.6, 13.5, 16.5),
            (2.2, 3.6, 20.5, 23.2), (4.7, 6.1, 20.5, 23.2), (7.2, 8.6, 20.5, 23.2),
        ]
        yield from ashlar_wall(p0, p1, 0.0, COMARES_Y_TOP, 1.55, 1.40, course_h=0.72, block_len=1.6,
                               role='tapial', band_role='sandstone', band_every=5, openings=openings, stringcourse_ys=(13.0, 20.0, COMARES_Y_TOP - 0.35))
        yield from crenellated_parapet(p0, p1, COMARES_Y_TOP, 1.40, role='tapial', cap_role='limestone', merlon_w=1.0, embrasure_w=0.62, merlon_h=1.25)
    yield 'flagstone', box(tcx - thw + 1.0, tcx + thw - 1.0, COMARES_Y_TOP - 0.35, COMARES_Y_TOP, tcz - thw + 1.0, tcz + thw - 1.0)
    yield 'flagstone', box(tcx - thw + 1.0, tcx + thw - 1.0, 12.8, 13.15, tcz - thw + 1.0, tcz + thw - 1.0)


def members():
    """Yield `(role, trimesh.Trimesh)` watertight solid members of the Alhambra Citadel & Court of the Lions."""
    yield from _sabika_hill_spur()
    yield from _alcazaba_citadel()
    yield from _court_of_the_lions_and_nasrid_palaces()
