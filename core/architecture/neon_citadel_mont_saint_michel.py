"""Mont-Saint-Michel — Fortified Normandy Tidal Granite Island Abbey-Citadel.

Architectural layout (Y-up metres, centered on the Abbey crossing peak):
- Turquoise Normandy tidal bay & southern stone causeway approach (y = -2.2..0.0)
- Stepped conical-terraced granite island mount rising from sea level (y = 0) to
  the Abbey summit crypt platform (y = 18.0)
- Lower Seaward Ramparts (r ~ 30m) with 6 machicolated round bastions (Tour Gabriel,
  Tour du Nord, Porte du Roi gateway) and cascaded Norman pilgrims' village houses
  climbing the southern & eastern rock terraces
- La Merveille (North Cliffside, z = +7..+16, y = 4..23.5): sheer 3-storey Gothic
  monastic fortress braced by 9 colossal stepped exterior buttresses housing:
  - Vaulted Cellar/Almonry (y = 4..10)
  - Rib-vaulted Knights' Hall / Salle des Chevaliers (y = 10..16.2)
  - Open-air perched Gothic Cloister (double-arcade colonnade) & Refectory (y = 16.2..23.2)
- Summit Cruciform Abbey Church (y = 18..34) with flamboyant Gothic choir, flying
  buttresses, pinnacles, crossing lantern tower, and soaring needle spire crowned
  by the gilded Archangel Michael statue at y = 55.5m
"""
from __future__ import annotations

from math import atan2, cos, hypot, pi, sin, tau
import numpy as np

from .neon_citadel_masonry import (
    ashlar_wall,
    barrel_vault,
    box,
    cone_y,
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
    wall_walk_paving,
)

# Signature structural coordinates (verified by pytest)
ABBEY_Y_BASE = 18.0
SPIRE_APEX_Y = 55.5
MERVEILLE_X0 = -13.5
MERVEILLE_X1 = 13.5
MERVEILLE_Z_SOUTH = 6.2
MERVEILLE_Z_NORTH = 15.8
MERVEILLE_Y0 = 4.2
MERVEILLE_Y_CLOISTER = 16.4
N_MERVEILLE_BUTTRESSES = 9

RAMPART_R = 30.5
RAMPART_SEGS = 12


def _tidal_bay_and_granite_mount():
    """Normandy tidal sea, southern causeway bridge, and stepped terraced granite island mount."""
    # Broad turquoise Normandy bay disk (r = 0..48m)
    segs = 28
    for i in range(segs):
        a0, a1 = i * tau / segs, (i + 1) * tau / segs
        ca0, sa0, ca1, sa1 = cos(a0), sin(a0), cos(a1), sin(a1)
        yield 'bedrock', prism_quad(
            (0.5 * ca0, 0.5 * sa0), (0.5 * ca1, 0.5 * sa1),
            (48.0 * ca1, 48.0 * sa1), (48.0 * ca0, 48.0 * sa0),
            -2.4, -1.6,
        )
        yield 'water', prism_quad(
            (29.5 * ca0, 29.5 * sa0), (29.5 * ca1, 29.5 * sa1),
            (47.5 * ca1, 47.5 * sa1), (47.5 * ca0, 47.5 * sa0),
            -1.6, -0.55,
        )
    # Southern pilgrim causeway bridge (z = -47..-30.5) approaching Porte du Roi
    yield 'flagstone', box(-2.6, 2.6, -0.4, 0.25, -47.0, -30.0)
    for sgn in (-1, 1):
        yield 'darkstone', box(sgn * 2.25, sgn * 2.75, -1.6, 1.05, -47.0, -30.0)

    # Stepped granite rock mount rising in 5 dramatic natural tiers from y = -1.6 up to y = 18.0!
    rock_tiers = [
        (31.2, 29.8, -1.6, 0.0, 'bedrock'),
        (29.8, 25.0, 0.0, 4.2, 'cliff'),
        (25.0, 20.5, 4.2, 9.2, 'cliff'),
        (20.5, 16.5, 9.2, 13.8, 'cliff'),
        (16.5, 13.5, 13.8, ABBEY_Y_BASE, 'bedrock'),
    ]
    n_rock = 18
    for r_bot, r_top, y0, y1, role in rock_tiers:
        for i in range(n_rock):
            a0, a1 = i * tau / n_rock, (i + 1) * tau / n_rock
            # Keep northern cliff slightly recessed under La Merveille (z > 6) so La Merveille's 3 vaulted storeys stand cleanly!
            def mod_r(r, ang):
                if sin(ang) > 0.35 and y0 >= 4.0:
                    return min(r, 11.5)
                return r * (1.0 + 0.05 * sin(3.0 * ang + 0.5))

            rb0, rb1 = mod_r(r_bot, a0), mod_r(r_bot, a1)
            rt0, rt1 = mod_r(r_top, a0), mod_r(r_top, a1)
            yield role, tapered_quad_prism(
                (0.3 * cos(a0), 0.3 * sin(a0)), (0.3 * cos(a1), 0.3 * sin(a1)),
                (rb1 * cos(a1), rb1 * sin(a1)), (rb0 * cos(a0), rb0 * sin(a0)),
                (0.3 * cos(a0), 0.3 * sin(a0)), (0.3 * cos(a1), 0.3 * sin(a1)),
                (rt1 * cos(a1), rt1 * sin(a1)), (rt0 * cos(a0), rt0 * sin(a0)),
                y0, y1,
            )


def _seaward_ramparts_and_village():
    """Circular fortified granite ramparts, 6 bastions (Tour Gabriel, Porte du Roi) & terraced medieval village."""
    pts = [(RAMPART_R * cos(-0.5 * pi + i * tau / RAMPART_SEGS), RAMPART_R * sin(-0.5 * pi + i * tau / RAMPART_SEGS)) for i in range(RAMPART_SEGS)]
    for i in range(RAMPART_SEGS):
        p0 = pts[i]
        p1 = pts[(i + 1) % RAMPART_SEGS]
        L = hypot(p1[0] - p0[0], p1[1] - p0[1])
        # Porte du Roi gateway on southern face (i == 11 or 0; let's put it cleanly on i == 11 right where causeway arrives)
        openings = []
        if i == 0:
            openings = [(0.5 * L - 1.9, 0.5 * L + 1.9, 0.0, 4.2)]
        yield from ashlar_wall(p0, p1, -1.2, 2.0, thick_bot=2.6, thick_top=1.9, course_h=0.68, block_len=1.8, role='darkstone', openings=openings)
        yield from ashlar_wall(p0, p1, 2.0, 6.8, thick_bot=1.9, thick_top=1.7, course_h=0.70, block_len=1.75, role='ashlar', openings=openings, stringcourse_ys=(6.4,))
        yield from wall_walk_paving(p0, p1, 6.8, 1.7)
        yield from crenellated_parapet(p0, p1, 6.8, 1.7, machicolation=(i in (0, 1, 10, 11)), corbel_proj=0.45)
        if i == 0:
            arch = list(pointed_arch_ring(3.8, 2.0, 2.1, 0.38, n_voussoirs=9))
            yield from place_on_segment(transform_parts(arch, tx=0.5 * L, ty=2.2), p0, p1, 0.0)

    # Six fortified seaward bastions at every 2nd rampart vertex (including Tour Gabriel on the West!)
    for i in range(0, RAMPART_SEGS, 2):
        cx, cz = pts[i]
        is_gabriel = (i == 9 or i == 10)
        r = 4.2 if is_gabriel else 3.6
        yt = 10.2 if is_gabriel else 8.8
        yield from round_tower(cx, cz, r + 0.5, r, -1.2, yt, 0.95, segs=16, course_h=0.72, role='ashlar', stringcourse_ys=(yt - 0.4,))
        yield from round_tower_crown(cx, cz, r, yt, segs=16, corbel_proj=0.42, machicolation=True)
        if i in (0, 2, 10):
            yield from conical_spire(cx, cz, r + 0.48, yt + 2.0, height=5.8, segs=16, tiers=6, role='blueslate', trim_role='copper', finial_h=1.2)

    # Terraced Medieval Pilgrims' Village houses cascading along the southern, western & eastern slopes!
    # 3 concentric rings of pitched-roof Norman stone houses stepping up the rock terraces!
    village_rings = [
        (25.2, 0.0, 5.2, 11, -0.88 * pi, 0.12 * pi),   # Lower Grande Rue terrace
        (20.6, 4.2, 5.0, 9, -0.86 * pi, 0.10 * pi),    # Middle village terrace
        (16.2, 9.2, 4.6, 7, -0.84 * pi, 0.08 * pi),    # Upper abbey approach houses
    ]
    for rad, y_base, h_wall, count, a_lo, a_hi in village_rings:
        for k in range(count):
            ang = a_lo + (a_hi - a_lo) * k / max(1, count - 1)
            hx, hz = rad * cos(ang), rad * sin(ang)
            bw = 2.6 + (k % 3) * 0.45
            bd = 2.1 + ((k + 1) % 2) * 0.4
            hh = h_wall + (k % 2) * 0.9
            house = [
                ('limestone' if k % 2 == 0 else 'sandstone', box(-bw, bw, -1.2, hh, -bd, bd)),
                ('darkstone', box(-0.45, 0.45, 0.4, 2.0, bd - 0.15, bd + 0.08)),
                ('darkstone', box(-bw * 0.65, -bw * 0.35, hh * 0.52, hh * 0.80, bd - 0.15, bd + 0.08)),
                ('darkstone', box(bw * 0.35, bw * 0.65, hh * 0.52, hh * 0.80, bd - 0.15, bd + 0.08)),
            ]
            # Steep Norman pitched slate/terracotta gable roof
            roof_role = 'blueslate' if (k % 3 != 1) else 'terracotta'
            for j in range(4):
                t0, t1 = j / 4.0, (j + 1) / 4.0
                z0_r, z1_r = (bd + 0.35) * (1.0 - 0.92 * t0), (bd + 0.35) * (1.0 - 0.92 * t1)
                ry0, ry1 = hh + 3.2 * t0, hh + 3.2 * t1 + 0.04
                house.append((roof_role, tapered_quad_prism(
                    (-bw - 0.25, -z0_r), (bw + 0.25, -z0_r), (bw + 0.25, z0_r), (-bw - 0.25, z0_r),
                    (-bw - 0.25, -z1_r), (bw + 0.25, -z1_r), (bw + 0.25, z1_r), (-bw - 0.25, z1_r),
                    ry0, ry1,
                )))
            yield from transform_parts(house, angle=-ang + pi * 0.5, tx=hx, ty=y_base, tz=hz)


def _la_merveille():
    """La Merveille: 3-storey sheer buttressed Gothic monastic cliff fortress + open-air Gothic Cloister."""
    x0, x1 = MERVEILLE_X0, MERVEILLE_X1
    z_s, z_n = MERVEILLE_Z_SOUTH, MERVEILLE_Z_NORTH
    y0 = MERVEILLE_Y0          # 4.2: Almonry/Cellar floor
    y1 = 10.2                  # 10.2: Knights' Hall / Guests' Hall floor
    y2 = MERVEILLE_Y_CLOISTER  # 16.4: Open-Air Gothic Cloister & Refectory floor
    y3 = 23.0                  # 23.0: Cornice / Refectory roof eaves
    L = x1 - x0  # 27.0m

    # Sheer Northern Gothic Exterior Wall of La Merveille (z = z_n) with lancet windows on all 3 storeys!
    n_bays = N_MERVEILLE_BUTTRESSES - 1  # 8 bays
    bay_w = L / n_bays
    n_openings = []
    for b in range(n_bays):
        sc = (b + 0.5) * bay_w
        n_openings.append((sc - 0.55, sc + 0.55, y0 + 1.8, y0 + 4.4))   # Cellar lancet
        n_openings.append((sc - 0.72, sc + 0.72, y1 + 1.4, y1 + 4.8))   # Knights' Hall tall lancet
        n_openings.append((sc - 0.78, sc + 0.78, y2 + 1.2, y2 + 5.2))   # Cloister/Refectory Gothic lancets

    # Walk (x0, z_n) -> (x1, z_n)? Outward normal must point +Z (North)!
    # Remember: outward normal of (p0->p1) is (uz, -ux). To get (0, +1), we need ux = -1 => walk (x1, z_n) -> (x0, z_n)!
    yield from ashlar_wall(
        (x1, z_n), (x0, z_n), y0 - 4.2, y3, thick_bot=1.85, thick_top=1.25,
        course_h=0.72, block_len=1.70, role='ashlar', openings=n_openings,
        stringcourse_ys=(y1, y2, y3 - 0.35), string_role='trim',
    )
    # East & West gable walls of La Merveille
    yield from ashlar_wall((x0, z_n), (x0, z_s), y0 - 4.2, y3, 1.35, 1.15, course_h=0.72, block_len=1.6, role='ashlar')
    yield from ashlar_wall((x1, z_s), (x1, z_n), y0 - 4.2, y3, 1.35, 1.15, course_h=0.72, block_len=1.6, role='ashlar')

    # NINE COLOSSAL STEPPED EXTERIOR GOTHIC BUTTRESSES plunging down the north cliff face of La Merveille!
    for k in range(N_MERVEILLE_BUTTRESSES):
        bx = x0 + k * bay_w
        # Three stacked tapering buttress offsets from rock base (y = 0) up to pinnacle cap (y = y3 + 1.8)!
        for t_y0, t_y1, proj0, proj1 in [
            (0.0, 9.5, 3.6, 2.7),
            (9.5, 16.5, 2.6, 1.85),
            (16.5, y3, 1.75, 1.15),
        ]:
            yield 'ashlar', tapered_quad_prism(
                (bx - 0.56, z_n + 0.2), (bx + 0.56, z_n + 0.2), (bx + 0.56, z_n + proj0), (bx - 0.56, z_n + proj0),
                (bx - 0.50, z_n + 0.2), (bx + 0.50, z_n + 0.2), (bx + 0.50, z_n + proj1), (bx - 0.50, z_n + proj1),
                t_y0, t_y1,
            )
            yield 'coping', box(bx - 0.58, bx + 0.58, t_y1 - 0.18, t_y1 + 0.08, z_n + 0.2, z_n + proj1 + 0.14)
        # Gothic buttress pinnacle spirelet crowning each buttress
        yield 'trim', cone_y(0.42, y3 + 0.05, 1.85, bx, z_n + 0.7, sections=6)

    # Interior floors & Gothic vaulted halls inside La Merveille!
    for fy in (y0, y1, y2):
        for b in range(n_bays):
            xa = x0 + b * bay_w
            yield 'flagstone', box(xa, xa + bay_w - 0.03, fy - 0.32, fy, z_s, z_n - 0.4)

    # Level 1 (Cellar/Almonry) & Level 2 (Salle des Chevaliers / Knights' Hall): double-aisle Gothic rib vaults!
    z_mid = 0.5 * (z_s + z_n)
    for b in range(n_bays):
        xc = x0 + (b + 0.5) * bay_w
        # Central spine columns dividing the Knights' Hall & Cellar into twin vaulted aisles
        if b > 0:
            px = x0 + b * bay_w
            yield 'limestone', cylinder_y(0.36, y0, y0 + 3.4, px, z_mid, sections=10)
            yield 'limestone', cylinder_y(0.30, y1, y1 + 3.5, px, z_mid, sections=10)
            yield 'trim', cylinder_y(0.44, y1 + 3.35, y1 + 3.65, px, z_mid, sections=10)
        # Level 2 Knights' Hall soaring quadripartite rib vaults (2 aisles x 8 bays = 16 vaulted bays!)
        for za in (0.5 * (z_s + z_mid), 0.5 * (z_mid + z_n)):
            yield from transform_parts(
                rib_vault_bay(bay_w - 0.08, 0.5 * (z_n - z_s) - 0.45, y1 + 3.55, 2.25, rib_t=0.18, web_t=0.16),
                tx=xc, tz=za,
            )
            # Level 1 Almonry heavy pointed transverse vaults
            yield from transform_parts(
                rib_vault_bay(bay_w - 0.08, 0.5 * (z_n - z_s) - 0.45, y0 + 3.35, 2.15, rib_t=0.20, web_t=0.18),
                tx=xc, tz=za,
            )

    # Level 3 (y2 = 16.4): THE OPEN-AIR GOTHIC CLOISTER (west half x in [-13.0, 0.5]) & MONKS' REFECTORY (east half x in [0.5, 13.0])!
    # Open-Air Cloister Garth (green turf square framed by staggered double-row slender Gothic colonnettes!)
    cl_x0, cl_x1 = x0 + 1.6, 0.0
    cl_z0, cl_z1 = z_s + 1.4, z_n - 1.8
    yield 'earth', box(cl_x0 + 1.6, cl_x1 - 1.6, y2, y2 + 0.25, cl_z0 + 1.6, cl_z1 - 1.6)
    # Four perimeter Cloister Arcade sides (double staggered slender limestone shafts + pointed arches!)
    cloister_sides = [
        ((cl_x0 + 1.5, cl_z0 + 1.5), (cl_x1 - 1.5, cl_z0 + 1.5), 7),
        ((cl_x1 - 1.5, cl_z0 + 1.5), (cl_x1 - 1.5, cl_z1 - 1.5), 5),
        ((cl_x1 - 1.5, cl_z1 - 1.5), (cl_x0 + 1.5, cl_z1 - 1.5), 7),
        ((cl_x0 + 1.5, cl_z1 - 1.5), (cl_x0 + 1.5, cl_z0 + 1.5), 5),
    ]
    for qa, qb, n_ar in cloister_sides:
        Ls = hypot(qb[0] - qa[0], qb[1] - qa[1])
        step = Ls / n_ar
        cl_parts = [
            ('limestone', box(0.0, Ls, 0.0, 0.72, -0.22, 0.22)),  # Low cloister dwarf wall
            ('trim', box(0.0, Ls, 3.65, 4.05, -0.26, 0.26)),      # Cloister entablature cornice
        ]
        for k in range(n_ar + 1):
            sx = k * step
            # Staggered double colonnettes (signature Mont-Saint-Michel cloister detail!)
            cl_parts.append(('quoin', cylinder_y(0.08, 0.72, 2.75, sx, -0.14, sections=8)))
            if k < n_ar:
                cl_parts.append(('quoin', cylinder_y(0.08, 0.72, 2.75, sx + 0.5 * step, 0.14, sections=8)))
                arc = list(pointed_arch_ring(step - 0.12, 0.85, 0.24, 0.14, n_voussoirs=5, role='voussoir'))
                cl_parts.extend(transform_parts(arc, tx=sx + 0.5 * step, ty=2.75, tz=-0.12))
        yield from place_on_segment(cl_parts, qa, qb, y2)

    # Pitched slate cloister ambulatory eaves & Monks' Refectory barrel-vaulted hall + roof (east half x in [0.5, 13.0])
    yield from transform_parts(
        barrel_vault(x1 - 0.8, span=(z_n - z_s) - 1.8, rise=2.6, thick=0.28, bays=4, n_voussoirs=9, pointed=True),
        angle=-pi * 0.5, tx=0.6, ty=y2 + 3.4, tz=z_mid,
    )
    for j in range(5):
        t0, t1 = j / 5.0, (j + 1) / 5.0
        zw0, zw1 = 4.9 * (1.0 - 0.90 * t0), 4.9 * (1.0 - 0.90 * t1)
        ry0, ry1 = y3 + 4.4 * t0, y3 + 4.4 * t1 + 0.04
        yield 'blueslate', tapered_quad_prism(
            (0.4, z_mid - zw0), (x1 + 0.2, z_mid - zw0), (x1 + 0.2, z_mid + zw0), (0.4, z_mid + zw0),
            (0.4, z_mid - zw1), (x1 + 0.2, z_mid - zw1), (x1 + 0.2, z_mid + zw1), (0.4, z_mid + zw1),
            ry0, ry1,
        )


def _summit_abbey_church_and_spire():
    """Cruciform Norman-Gothic Summit Abbey Church, Flamboyant Flying-Buttress Choir & Archangel Spire (y = 55.5m)."""
    yb = ABBEY_Y_BASE  # 18.0
    y_eave = yb + 12.6  # 30.6
    # Cruciform church aligned East-West (X from -14.5 west terrace to +15.0 east flamboyant apse), center at (0, -1.5)
    cz = -1.8
    nave_hw = 4.6
    x_w, x_e = -13.5, 14.5

    # Paved summit abbey platform & west panoramic terrace (Parvis)
    yield 'flagstone', box(-17.5, 16.5, yb - 0.45, yb, -10.5, 6.2)

    # Nave & Flamboyant Gothic Choir walls (North & South, pierced with tall lancet clerestory windows!)
    n_bays = 7
    bay_x = (x_e - x_w) / n_bays
    side_openings = [
        ((b + 0.5) * bay_x - 0.85, (b + 0.5) * bay_x + 0.85, yb + 4.2, yb + 10.6)
        for b in range(n_bays)
    ]
    yield from ashlar_wall((x_w, cz - nave_hw), (x_e, cz - nave_hw), yb, y_eave, 1.15, 1.0, course_h=0.72, block_len=1.6, role='limestone', openings=side_openings, stringcourse_ys=(yb + 4.0, y_eave - 0.3))
    yield from ashlar_wall((x_e, cz + nave_hw), (x_w, cz + nave_hw), yb, y_eave, 1.15, 1.0, course_h=0.72, block_len=1.6, role='limestone', openings=side_openings, stringcourse_ys=(yb + 4.0, y_eave - 0.3))
    # West Romanesque Facade & East Flamboyant Apse Wall
    yield from ashlar_wall((x_w, cz + nave_hw), (x_w, cz - nave_hw), yb, y_eave + 4.2, 1.25, course_h=0.72, block_len=1.5, role='limestone',
                           openings=[(nave_hw - 1.6, nave_hw + 1.6, yb, yb + 4.6), (nave_hw - 1.3, nave_hw + 1.3, yb + 6.4, yb + 10.8)])
    yield from ashlar_wall((x_e, cz - nave_hw), (x_e, cz + nave_hw), yb, y_eave + 3.2, 1.25, course_h=0.72, block_len=1.5, role='limestone',
                           openings=[(nave_hw - 1.8, nave_hw + 1.8, yb + 3.2, yb + 10.6)])

    # Quadripartite Gothic Rib Vaults spanning the entire Abbey Nave & Choir!
    for b in range(n_bays):
        xc = x_w + (b + 0.5) * bay_x
        yield from transform_parts(
            rib_vault_bay(bay_x - 0.1, 2 * nave_hw - 1.4, yb + 7.4, 3.6, rib_t=0.20, web_t=0.16),
            tx=xc, tz=cz,
        )
        # Flamboyant Gothic FLYING BUTTRESSES & PINNACLES flanking the Choir & Nave bays!
        bx = x_w + b * bay_x
        if b > 0:
            for sgn in (-1, 1):
                z_in = cz + sgn * (nave_hw + 0.2)
                z_out = cz + sgn * (nave_hw + 3.4)
                # Outer pinnacle pier
                yield 'limestone', box(bx - 0.45, bx + 0.45, yb, y_eave - 1.2, min(z_out - 0.45, z_out + 0.45), max(z_out - 0.45, z_out + 0.45))
                yield 'trim', cone_y(0.45, y_eave - 1.2, 2.8, bx, z_out, sections=6)
                # Double-tier sloping stone flyer struts leaping into the Abbey clerestory!
                for fy_o, fy_i in ((yb + 5.6, yb + 7.8), (yb + 8.6, yb + 10.8)):
                    yield 'trim', tapered_quad_prism(
                        (bx - 0.24, z_out - sgn * 0.25), (bx + 0.24, z_out - sgn * 0.25), (bx + 0.24, z_out + sgn * 0.25), (bx - 0.24, z_out + sgn * 0.25),
                        (bx - 0.24, z_in - sgn * 0.25), (bx + 0.24, z_in - sgn * 0.25), (bx + 0.24, z_in + sgn * 0.25), (bx - 0.24, z_in + sgn * 0.25),
                        fy_o, fy_i,
                    )

    # Transept Arms projecting North & South from the crossing (x in [-4.0, 4.0], z in [cz-9.2, cz+9.2])
    for sgn in (-1, 1):
        zt = cz + sgn * 8.6
        yield 'limestone', box(-3.8, 3.8, yb, y_eave, min(cz + sgn * nave_hw, zt), max(cz + sgn * nave_hw, zt))
        for j in range(5):
            t0, t1 = j / 5.0, (j + 1) / 5.0
            xw0, xw1 = 4.0 * (1.0 - 0.90 * t0), 4.0 * (1.0 - 0.90 * t1)
            ry0, ry1 = y_eave + 4.8 * t0, y_eave + 4.8 * t1 + 0.04
            yield 'blueslate', tapered_quad_prism(
                (-xw0, min(cz, zt)), (xw0, min(cz, zt)), (xw0, max(cz, zt)), (-xw0, max(cz, zt)),
                (-xw1, min(cz, zt)), (xw1, min(cz, zt)), (xw1, max(cz, zt)), (-xw1, max(cz, zt)),
                ry0, ry1,
            )

    # Steep Blue-Slate Pitched Nave & Choir Roof (y_eave = 30.6 -> 35.8)
    for j in range(6):
        t0, t1 = j / 6.0, (j + 1) / 6.0
        zw0, zw1 = (nave_hw + 0.55) * (1.0 - 0.92 * t0), (nave_hw + 0.55) * (1.0 - 0.92 * t1)
        ry0, ry1 = y_eave + 5.2 * t0, y_eave + 5.2 * t1 + 0.04
        yield 'blueslate', tapered_quad_prism(
            (x_w - 0.2, cz - zw0), (x_e + 0.2, cz - zw0), (x_e + 0.2, cz + zw0), (x_w - 0.2, cz + zw0),
            (x_w - 0.2, cz - zw1), (x_e + 0.2, cz - zw1), (x_e + 0.2, cz + zw1), (x_w - 0.2, cz + zw1),
            ry0, ry1,
        )

    # ICONIC CENTRAL CROSSING LANTERN TOWER & SOARING ARCHANGEL NEEDLE SPIRE (y = 30.6..55.5m!)
    y_c0 = y_eave
    y_c1 = y_c0 + 8.6  # 39.2: Square Norman crossing tower top
    # Square crossing tower with tall paired Gothic belfry lancets & 4 corner pinnacles
    ch = 3.9
    cross_pts = [(-ch, cz - ch), (ch, cz - ch), (ch, cz + ch), (-ch, cz + ch)]
    for side in range(4):
        p0, p1 = cross_pts[side], cross_pts[(side + 1) % 4]
        yield from ashlar_wall(
            p0, p1, y_c0, y_c1, 0.95, course_h=0.68, block_len=1.45, role='limestone',
            openings=[(2.2, 3.4, y_c0 + 2.4, y_c1 - 1.2), (4.4, 5.6, y_c0 + 2.4, y_c1 - 1.2)],
            stringcourse_ys=(y_c1 - 0.25,), string_role='trim',
        )
    for sx in (-ch, ch):
        for sz in (cz - ch, cz + ch):
            yield 'trim', box(sx - 0.45, sx + 0.45, y_c1, y_c1 + 1.6, sz - 0.45, sz + 0.45)
            yield 'trim', cone_y(0.42, y_c1 + 1.6, 2.2, sx, sz, sections=6)

    # Upper Octagonal Spire Drum + Soaring Needle Blue-Slate Spire + Gilded Archangel Michael Finial!
    yield from round_tower(0.0, cz, 2.85, 2.55, y_c1, y_c1 + 3.2, 0.65, segs=8, course_h=0.64, role='trim')
    yield from conical_spire(
        0.0, cz, 2.75, y_c1 + 3.2, height=11.0,
        segs=8, tiers=10, role='blueslate', trim_role='gold', finial_h=2.4, bell_flare=0.14,
    )
    # Golden wings of Archangel Michael at the summit apex (y ~ 55.2m)!
    yield 'gold', box(-0.65, 0.65, SPIRE_APEX_Y - 0.65, SPIRE_APEX_Y - 0.15, cz - 0.10, cz + 0.10)


def members():
    """Yield `(role, trimesh.Trimesh)` watertight solid members of Mont-Saint-Michel."""
    yield from _tidal_bay_and_granite_mount()
    yield from _seaward_ramparts_and_village()
    yield from _la_merveille()
    yield from _summit_abbey_church_and_spire()
