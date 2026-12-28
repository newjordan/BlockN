"""Monumental architectural geometry for Predjama Castle (`Predjamski grad`, Slovenia).

Pure-Python watertight (`is_volume == True`) trimesh generator in Y-up metres:
- Colossal sheer karst limestone mountain wall & yawning natural cavern arch (`y = -8 .. +36m`)
  arching dramatically right over the castle roofs, above the disappearing Lokva karst stream
- Iconic 4-storey Renaissance dressed-limestone castle facade wedged tightly inside the cavern
  mouth (`y = 6.0 .. 24.5m`) with stepped terracotta roofs, overhanging corner bartizan turret,
  cantilevered timber/stone machicolation gallery & arched mullion windows
- Steep cliffside approach viaduct & timber drawbridge climbing from the West spur through a
  fortified arched Entry Gate Tower perched on a sheer rock buttress
- Authentic vaulted interiors & Erazem's Secret Cave Stronghold: rib-vaulted Knights' Hall,
  Chapel of Our Lady of Sorrows, oak-floored Renaissance residential storeys, and the hidden
  natural cavern gallery + winding stone escape stair (`Erazem's Passage`) climbing behind the palace
"""
from __future__ import annotations

from math import cos, hypot, pi, sin, tau
import numpy as np

from .neon_citadel_masonry import (
    ashlar_wall,
    barrel_vault,
    bartizan_turret,
    box,
    cone_y,
    conical_spire,
    crenellated_parapet,
    cylinder_y,
    pointed_arch_ring,
    portcullis_grate,
    prism_quad,
    rib_vault_bay,
    round_tower,
    spiral_stair,
    tapered_quad_prism,
    transform_parts,
)

# Canonical dimensions exported for tests & plates
# Cliff face runs along Z ~ +2.0 (facing South toward -Z); cavern recesses deep into +Z (z = +2 .. +18)
PALACE_X0, PALACE_X1 = -11.5, 11.5
PALACE_Z_FRONT = 0.0
PALACE_BASE_Y = 6.0
PALACE_EAVE_Y = 20.8

CAVERN_ARCH_Y = 27.5
CLIFF_TOP_Y = 35.5

BRIDGE_X0, BRIDGE_X1 = -24.5, -13.0
BRIDGE_Y = 7.6

SECRET_STAIR_Z = 11.8


def _karst_cliff_and_overhanging_cavern():
    """Colossal overhanging Slovenian karst limestone cliff wall, yawning cavern vault,
    lower Lokva sinkhole cave & emerald mountain stream."""
    # 1. Emerald Lokva karst mountain stream flowing into the lower sinkhole chasm (y = -7.2 .. -6.2)
    yield 'water', box(-30.0, 26.0, -7.2, -6.2, -20.0, 12.0)
    # Lush forested valley floor flanking the stream banks
    yield 'earth', tapered_quad_prism(
        (-32.0, -22.0), (-8.5, -22.0), (-8.5, -6.0), (-32.0, -6.0),
        (-30.0, -20.0), (-11.0, -20.0), (-11.0, -6.0), (-30.0, -6.0),
        -6.6, -2.5,
    )
    yield 'earth', tapered_quad_prism(
        (8.5, -22.0), (30.0, -22.0), (30.0, -6.0), (8.5, -6.0),
        (11.0, -20.0), (28.0, -20.0), (28.0, -6.0), (11.0, -6.0),
        -6.6, -2.5,
    )

    # 2. Lower sheer karst cliff pedestal supporting the castle (y = -7.0 .. PALACE_BASE_Y = 6.0),
    # leaving a dramatic yawning lower Lokva stream sinkhole tunnel in the middle (x in [-4.5, +4.5], y < 0.8)!
    # West & East lower cliff piers framing the Lokva stream sinkhole
    yield 'bedrock', tapered_quad_prism(
        (-30.0, -6.5), (-4.2, -5.5), (-4.2, 19.0), (-30.0, 19.0),
        (-28.0, -3.2), (-4.2, -1.8), (-4.2, 19.0), (-28.0, 19.0),
        -7.0, 5.8,
    )
    yield 'bedrock', tapered_quad_prism(
        (4.2, -5.5), (28.0, -6.5), (28.0, 19.0), (4.2, 19.0),
        (4.2, -1.8), (26.5, -3.2), (26.5, 19.0), (4.2, 19.0),
        -7.0, 5.8,
    )
    # Natural karst rock bridge arch spanning over the Lokva sinkhole stream (y = 0.5 .. 6.0)
    yield 'bedrock', tapered_quad_prism(
        (-5.2, -3.0), (5.2, -3.0), (5.2, 19.0), (-5.2, 19.0),
        (-5.2, -1.6), (5.2, -1.6), (5.2, 19.0), (-5.2, 19.0),
        1.2, 6.0,
    )
    yield from transform_parts(
        pointed_arch_ring(8.4, 3.2, 5.0, 1.4, n_voussoirs=9, role='bedrock', key_role='cliff', pointed=False),
        tx=0.0, ty=-1.4, tz=-0.2,
    )

    # 3. Massive Flanking Karst Cliff Buttresses Left (West, x < -12.5) & Right (East, x > +12.5)
    # rising straight up to CLIFF_TOP_Y = 35.5m in finely stratified fissured Slovenian karst blocks!
    for tier in range(12):
        ty0 = 5.8 + tier * 2.475
        ty1 = ty0 + 2.475
        x_in0 = -12.6 + (0.0 if tier < 8 else (tier - 7) * 0.72)
        x_in1 = -12.6 + (0.0 if tier < 7 else (tier - 6) * 0.72)
        # Split West cliff massif into 5 fissured karst columns along X for organic rock relief
        xs_w = np.linspace(-30.0, x_in0, 6)
        xs_w1 = np.linspace(-29.4, x_in1, 6)
        for j in range(5):
            zf0 = -4.2 - 0.85 * sin(tier * 0.7 + j * 1.1) - (0.35 if j in (1, 3) else 0.0)
            zf1 = -4.2 - 0.85 * sin((tier + 1) * 0.7 + j * 1.1) - (0.35 if j in (1, 3) else 0.0)
            strata_role = 'bedrock' if (tier % 3 == 0) else 'cliff'
            yield strata_role, tapered_quad_prism(
                (xs_w[j], zf0), (xs_w[j + 1], zf0 + 0.25), (xs_w[j + 1], 20.5), (xs_w[j], 20.5),
                (xs_w1[j], zf1), (xs_w1[j + 1], zf1 + 0.25), (xs_w1[j + 1], 20.5), (xs_w1[j], 20.5),
                ty0, ty1,
            )
    for tier in range(12):
        ty0 = 5.8 + tier * 2.475
        ty1 = ty0 + 2.475
        x_in0 = 12.6 - (0.0 if tier < 8 else (tier - 7) * 0.72)
        x_in1 = 12.6 - (0.0 if tier < 7 else (tier - 6) * 0.72)
        xs_e = np.linspace(x_in0, 28.0, 6)
        xs_e1 = np.linspace(x_in1, 27.4, 6)
        for j in range(5):
            zf0 = -4.2 - 0.85 * cos(tier * 0.7 + j * 1.2) - (0.35 if j in (1, 3) else 0.0)
            zf1 = -4.2 - 0.85 * cos((tier + 1) * 0.7 + j * 1.2) - (0.35 if j in (1, 3) else 0.0)
            strata_role = 'bedrock' if (tier % 3 == 0) else 'cliff'
            yield strata_role, tapered_quad_prism(
                (xs_e[j], zf0 + 0.25), (xs_e[j + 1], zf0), (xs_e[j + 1], 20.5), (xs_e[j], 20.5),
                (xs_e1[j], zf1 + 0.25), (xs_e1[j + 1], zf1), (xs_e1[j + 1], 20.5), (xs_e1[j], 20.5),
                ty0, ty1,
            )

    # 4. THE ICONIC OVERHANGING KARST CAVERN CEILING & ARCH BROW (y = 24.4 .. CLIFF_TOP_Y = 35.5)!
    # Finely articulated natural karst arch ribs + hanging limestone stalactites over the castle roofs!
    n_arch = 20
    for k in range(n_arch):
        u0 = -1.0 + 2.0 * k / n_arch
        u1 = -1.0 + 2.0 * (k + 1) / n_arch
        x0 = u0 * 14.5
        x1 = u1 * 14.5
        yc0 = 24.4 + 4.5 * (1.0 - u0 * u0)
        yc1 = 24.4 + 4.5 * (1.0 - u1 * u1)
        y_low = min(yc0, yc1)
        zf_brow = -5.4 + 1.4 * (u0 * u0)
        for sub in range(3):
            sy0 = y_low + (CLIFF_TOP_Y - y_low) * sub / 3.0
            sy1 = y_low + (CLIFF_TOP_Y - y_low) * (sub + 1) / 3.0
            zf_s = zf_brow - 0.35 * sub
            strata_role = 'bedrock' if (sub == 1) else 'cliff'
            yield strata_role, tapered_quad_prism(
                (x0, zf_s), (x1, zf_s), (x1, 20.5), (x0, 20.5),
                (x0, zf_s - 0.30), (x1, zf_s - 0.30), (x1, 20.5), (x0, 20.5),
                sy0, sy1,
            )
        # Sculpted karst rock stalactite pendants hanging under the overhanging cavern brow
        if k % 2 == 1:
            xm = 0.5 * (x0 + x1)
            yield 'bedrock', tapered_quad_prism(
                (xm - 0.14, zf_brow + 0.6), (xm + 0.14, zf_brow + 0.6), (xm + 0.14, zf_brow + 0.9), (xm - 0.14, zf_brow + 0.9),
                (xm - 0.48, zf_brow + 0.2), (xm + 0.48, zf_brow + 0.2), (xm + 0.48, zf_brow + 1.3), (xm - 0.48, zf_brow + 1.3),
                y_low - 1.35, y_low + 0.1,
            )
    # Green alpine plateau crowning the mountain top above the cavern cliff!
    yield 'earth', tapered_quad_prism(
        (-29.5, -5.8), (27.5, -5.8), (27.5, 20.5), (-29.5, 20.5),
        (-27.5, -3.5), (25.5, -3.5), (25.5, 20.0), (-27.5, 20.0),
        CLIFF_TOP_Y, CLIFF_TOP_Y + 2.2,
    )
    # Deep rear cavern rock back-wall (z = 16.5 .. 20.5) enclosing Erazem's hidden cave gallery behind the castle!
    yield 'bedrock', box(-15.0, 15.0, 5.8, 28.0, 16.8, 20.5)
    # Natural rocky ledge inside the rear cavern supporting Erazem's secret cave fortress gallery (y = 6.0 .. 12.0)
    yield 'cliff', tapered_quad_prism(
        (-12.0, 9.2), (12.0, 9.2), (12.0, 17.0), (-12.0, 17.0),
        (-12.0, 11.2), (12.0, 11.2), (12.0, 17.0), (-12.0, 17.0),
        5.8, 12.2,
    )


def _predjama_renaissance_palace():
    """Iconic 4-storey Renaissance dressed-limestone cliff castle wedged tightly inside the cavern mouth."""
    x0, x1 = PALACE_X0, PALACE_X1
    zf = PALACE_Z_FRONT  # 0.0
    zb = 8.4             # rear palace wall meeting the natural cavern gallery!
    yb = PALACE_BASE_Y   # 6.0
    yt = PALACE_EAVE_Y   # 20.8

    # --- 1. Iconic Stepped Renaissance South Cliff-Face Facade (z = 0.0, facing -Z) ---
    # Three distinctive stepped facade bays following the real Predjama silhouette:
    # West Wing (-11.5 .. -3.5, y = 6.0..20.8), Central Main Block (-3.5 .. +5.5, y = 6.0..22.4), East Wing (+5.5 .. +11.5, y = 6.0..19.4)
    wings = [
        (-11.5, -3.5,  0.0, 20.8, 3),  # West residential wing
        ( -3.5,  5.5, -1.2, 22.4, 3),  # Proud central projecting Renaissance Palas block!
        (  5.5, 11.5,  0.4, 19.4, 2),  # East Knights' Chapel wing
    ]
    for wx0, wx1, wz_f, wy_top, n_win in wings:
        wL = wx1 - wx0
        ops = []
        # Three storeys of arched/mullioned Renaissance windows across the cliff face
        for wy_s in (yb + 2.4, yb + 6.4, yb + 10.4):
            if wy_s + 2.4 > wy_top - 0.8:
                continue
            for k in range(n_win):
                sa = wL * (k + 0.28) / n_win
                sb = wL * (k + 0.72) / n_win
                ops.append((sa, sb, wy_s, wy_s + 2.2))
        yield from ashlar_wall(
            (wx0, wz_f), (wx1, wz_f), yb, wy_top, 1.25, 1.05, course_h=0.48, block_len=1.05,
            role='limestone', quoin_ends=True, quoin_role='trim', openings=ops,
            stringcourse_ys=(yb + 5.6, yb + 9.6, yb + 13.6, wy_top - 0.3), string_role='trim',
        )
        # Window stone lintels, sills, and dark timber mullions
        for wy_s in (yb + 2.4, yb + 6.4, yb + 10.4):
            if wy_s + 2.4 > wy_top - 0.8:
                continue
            for k in range(n_win):
                xc = wx0 + wL * (k + 0.5) / n_win
                ww = wL * 0.44 / n_win
                yield 'trim', box(xc - 0.55 * ww, xc + 0.55 * ww, wy_s - 0.18, wy_s + 0.04, wz_f - 0.65, wz_f + 0.55)
                yield 'trim', box(xc - 0.55 * ww, xc + 0.55 * ww, wy_s + 2.18, wy_s + 2.42, wz_f - 0.65, wz_f + 0.55)
                yield 'timber', box(xc - 0.08, xc + 0.08, wy_s, wy_s + 2.2, wz_f - 0.12, wz_f + 0.12)
        # Side return cheeks for the proud central block (wz_f = -1.2)
        if wz_f < -0.5:
            yield from ashlar_wall((wx0, 0.2), (wx0, wz_f), yb, wy_top, 0.95, 0.90, course_h=0.66, role='limestone')
            yield from ashlar_wall((wx1, wz_f), (wx1, 0.5), yb, wy_top, 0.95, 0.90, course_h=0.66, role='limestone')
        # Warm terracotta sloped roof pitched cleanly back under the overhanging karst cavern (continuous overlapping courses + attic floor + timber rafters)!
        yield 'oak', box(wx0 + 0.3, wx1 - 0.3, wy_top - 0.38, wy_top - 0.04, wz_f + 0.3, zb - 0.2)
        n_x_tiles = max(4, round((wx1 - wx0) / 1.35))
        for t in range(10):
            f0, f1 = t / 10.0, (t + 1) / 10.0
            za0 = wz_f - 0.55 + f0 * (zb - wz_f + 0.85)
            za1 = wz_f - 0.55 + f1 * (zb - wz_f + 0.85) + 0.08
            y0_r = wy_top + f0 * 3.1
            y1_r = wy_top + f1 * 3.1
            for ix in range(n_x_tiles):
                tx0 = wx0 - 0.25 + (wx1 - wx0 + 0.50) * ix / n_x_tiles
                tx1 = wx0 - 0.25 + (wx1 - wx0 + 0.50) * (ix + 1) / n_x_tiles
                yield 'terracotta', tapered_quad_prism(
                    (tx0, za0), (tx1, za0), (tx1, za1), (tx0, za1),
                    (tx0, za0), (tx1, za0), (tx1, za1), (tx0, za1),
                    y0_r - 0.14, y1_r + 0.22,
                )
        # Solid pitched timber roof rafters running front-to-back supporting the terracotta roof deck
        for ix in range(n_x_tiles + 1):
            rx = wx0 + (wx1 - wx0) * ix / n_x_tiles
            yield 'timber', box(rx - 0.09, rx + 0.09, wy_top - 0.25, wy_top, wz_f - 0.62, zb + 0.1)
            yield 'timber', box(rx - 0.09, rx + 0.09, wy_top, wy_top + 2.9, zb - 0.45, zb - 0.15)

    # Cantilevered Renaissance Machicolated Defense Gallery & Corner Bartizan Turret on the Central Block!
    yield from crenellated_parapet(
        (-3.5, -1.2), (5.5, -1.2), 20.6, 1.05, machicolation=True,
        breast_h=0.55, merlon_h=0.45, role='limestone', cap_role='trim', corbel_role='corbel',
    )
    yield from bartizan_turret(
        -3.6, -1.4, y_corbel=18.2, body_h=3.6, radius=1.28, spire_h=3.6,
        segs=12, role='limestone', corbel_role='corbel', roof_role='terracotta', trim_role='gold',
    )
    yield from bartizan_turret(
        5.6, -1.4, y_corbel=18.2, body_h=3.6, radius=1.28, spire_h=3.6,
        segs=12, role='limestone', corbel_role='corbel', roof_role='terracotta', trim_role='gold',
    )

    # Rear palace wall (z = zb = 8.4) rising cleanly to meet the back of the pitched terracotta roof (y = 25.4)!
    yield from ashlar_wall(
        (x1, zb), (x0, zb), yb, 25.4, 1.05, 0.95, course_h=0.50, block_len=1.15, role='limestone',
        openings=[(3.5, 6.2, yb + 6.0, yb + 9.2), (10.5, 13.5, yb + 0.2, yb + 3.8), (15.5, 18.2, yb + 10.2, yb + 13.2)],
        stringcourse_ys=(yb + 5.6, yb + 9.6), string_role='trim',
    )
    # West entry wall (x = x0 = -11.5) with arched entry doorway receiving the cliffside approach bridge!
    yield from ashlar_wall(
        (x0, zb), (x0, 0.0), yb, yt, 1.15, 1.05, course_h=0.50, block_len=1.15, role='limestone',
        openings=[(2.4, 5.4, yb + 1.5, yb + 5.2)],
    )
    # Interior stone cross-walls dividing Knights' Hall, Torture Chamber & Chapel wing (with arched doorways)
    for x_part in (-3.4, 5.4):
        yield from ashlar_wall(
            (x_part, 0.4), (x_part, zb - 0.4), yb + 0.2, yt - 0.2, 0.72, 0.68, course_h=0.52, block_len=1.15,
            role='limestone', openings=[(2.6, 5.2, yb + 0.2, yb + 3.6), (2.6, 5.2, yb + 5.6, yb + 8.6), (2.6, 5.2, yb + 9.8, yb + 12.8)],
        )

    # --- 2. Authentic Interior Floors, Rib-Vaulted Knights' Hall, Chapel & Erazem's Secret Cave Staircase! ---
    # Ground floor paving (y = yb + 0.14) & 3 upper oak/flagstone palace storeys
    yield 'flagstone', box(x0 + 0.6, x1 - 0.6, yb - 0.05, yb + 0.22, 0.2, zb - 0.4)
    yield 'flagstone', box(x0 + 0.6, x1 - 0.6, yb + 5.3, yb + 5.65, 0.2, zb - 0.4)
    yield 'oak', box(x0 + 0.6, x1 - 0.6, yb + 9.4, yb + 9.75, 0.2, zb - 0.4)
    yield 'oak', box(x0 + 0.6, x1 - 0.6, yb + 13.4, yb + 13.75, 0.2, zb - 0.4)

    # Quadripartite Gothic Rib-Vaulted Undercroft & Knights' Hall (y = yb + 0.2 .. yb + 5.3)
    for k in range(4):
        kx = -8.6 + k * 5.7
        yield from transform_parts(
            rib_vault_bay(5.4, 7.2, yb + 2.2, 2.9, role='vault', rib_role='rib', boss_role='keystone'),
            tx=kx, ty=0.0, tz=4.1,
        )
    # Barrel-Vaulted Renaissance Chapel of Our Lady of Sorrows (East upper wing: x in [5.5, 11.0], y = yb + 9.7 .. yb + 13.4)
    yield from transform_parts(
        barrel_vault(7.2, 5.0, 2.2, 0.28, bays=3, n_voussoirs=9, pointed=True, role='vault', rib_role='rib', key_role='keystone'),
        tx=8.3, ty=yb + 11.2, tz=0.8,
    )
    yield 'gold', box(8.1, 8.5, yb + 10.6, yb + 11.8, 6.8, 7.2)  # Chapel gilded altar cross

    # Interior Spiral Staircase linking all 4 palace floors!
    yield from spiral_stair(
        -5.8, 6.6, 0.35, 1.55, yb + 0.2, yb + 13.8, n_steps=44,
        turns=2.6, role='stair', newel_role='trim',
    )

    # *** ERAZEM'S SECRET KARST CAVERN GALLERY & WINDING ESCAPE STAIRCASE (behind palace at z = 9.0 .. 16.5!) ***
    # Fortified medieval stone curtain wall sealing off the inner natural cavern gallery
    yield from ashlar_wall(
        (-9.5, 13.6), (9.5, 13.6), 12.2, 21.8, 1.05, 0.95, course_h=0.68, role='limestone',
        openings=[(7.5, 10.5, 12.2, 16.0)],
    )
    yield from transform_parts(
        pointed_arch_ring(3.0, 1.65, 1.15, 0.34, n_voussoirs=9, role='trim', key_role='keystone', pointed=True),
        tx=-0.5, ty=14.4, tz=13.6,
    )
    # Steep winding stone escape stair (`Erazem's Passage`) climbing from the palace upper gallery (y=12.2) up into the high cave shaft (y=24.2)!
    for st in range(36):
        sx = -8.5 + st * 0.48
        sy = 12.2 + st * 0.32
        yield 'stair', box(sx, sx + 0.52, sy - 0.28, sy, SECRET_STAIR_Z - 1.05, SECRET_STAIR_Z + 1.05)


def _cliffside_entry_gatehouse_and_drawbridge():
    """Steep West cliffside stone approach viaduct, fortified Entry Gatehouse Tower & timber drawbridge."""
    # Fortified Entry Gatehouse Tower perched on the West rock spur (x in [-17.6, -12.6], z in [-5.8, -0.4])
    gx0, gx1 = -17.6, -12.6
    gz0, gz1 = -5.6, -0.4
    yield from ashlar_wall((gx0, gz0), (gx1, gz0), 3.0, 16.6, 1.05, 0.95, course_h=0.50, block_len=1.05, role='limestone', quoin_ends=True, quoin_role='trim', openings=[(1.5, 3.5, 7.6, 10.8)], stringcourse_ys=(7.4, 13.4), string_role='trim')
    yield from ashlar_wall((gx1, gz1), (gx0, gz1), 3.0, 16.6, 1.05, 0.95, course_h=0.50, block_len=1.05, role='limestone')
    yield from ashlar_wall((gx0, gz1), (gx0, gz0), 3.0, 16.6, 1.05, 0.95, course_h=0.50, block_len=1.05, role='limestone', openings=[(1.4, 3.8, 7.6, 11.4)])
    yield from ashlar_wall((gx1, gz0), (gx1, gz1), 3.0, 16.6, 1.05, 0.95, course_h=0.50, block_len=1.05, role='limestone', openings=[(1.4, 3.8, 7.6, 11.4)])
    # Fortified West Cliff Approach Bastion & Crenellated Fore-Curtain (x = -27.5 .. -17.6, z = -4.4)
    yield from ashlar_wall((-27.5, -4.4), (-17.6, -4.4), -2.5, BRIDGE_Y + 0.1, 1.65, 1.35, course_h=0.52, block_len=1.15, role='limestone', stringcourse_ys=(BRIDGE_Y - 0.4,), string_role='trim')
    yield from crenellated_parapet((-27.5, -4.4), (-17.6, -4.4), BRIDGE_Y + 0.1, 1.35, role='limestone', cap_role='trim')
    # Round Cliffside Approach Watch Turret anchoring the West viaduct spur (-26.8, -4.4)
    yield from round_tower(-26.8, -4.4, 2.8, 2.5, -3.5, 13.5, wall_t=0.85, segs=16, course_h=0.52, role='limestone', stringcourse_ys=(BRIDGE_Y, 12.6), string_role='trim')
    yield from conical_spire(-26.8, -4.4, 2.8, 13.5, 4.4, segs=16, tiers=6, role='terracotta', trim_role='gold', finial_h=1.1, bell_flare=0.12)
    # Pointed arched entry portal & iron portcullis grate on the West Entry Gatehouse!
    yield from transform_parts(
        pointed_arch_ring(2.4, 1.35, 1.15, 0.34, n_voussoirs=9, role='trim', key_role='keystone', pointed=True),
        angle=pi * 0.5, tx=gx0, ty=9.8, tz=-3.0,
    )
    yield from transform_parts(
        portcullis_grate(2.2, 2.8, n_bars=5, n_rails=3, role='iron'),
        angle=pi * 0.5, tx=gx0 + 0.4, ty=8.0, tz=-3.0,
    )
    # Steep terracotta pyramid roof capping the Entry Gatehouse
    for t in range(6):
        f0, f1 = t / 6.0, (t + 1) / 6.0
        xa0, xb0 = gx0 - 0.35 + f0 * 2.5, gx1 + 0.35 - f0 * 2.5
        xa1, xb1 = gx0 - 0.35 + f1 * 2.5, gx1 + 0.35 - f1 * 2.5
        za0, zb0 = gz0 - 0.35 + f0 * 2.5, gz1 + 0.35 - f0 * 2.5
        za1, zb1 = gz0 - 0.35 + f1 * 2.5, gz1 + 0.35 - f1 * 2.5
        yield 'terracotta', tapered_quad_prism(
            (xa0, za0), (xb0, za0), (xb0, zb0), (xa0, zb0),
            (xa1, za1), (xb1, za1), (xb1, zb1), (xa1, zb1),
            16.6 + f0 * 3.4, 16.6 + f1 * 3.4 + 0.04,
        )

    # Timber Drawbridge & Arched Stone Cliff Viaduct climbing along the West cliff face (x = BRIDGE_X0 .. -11.5)
    # Outer arched stone cliff viaduct (x = -26.5 .. -17.6, z = -3.0)
    for px in (-25.5, -21.8, -18.0):
        yield 'limestone', tapered_quad_prism(
            (px - 0.65, -4.5), (px + 0.65, -4.5), (px + 0.65, -1.5), (px - 0.65, -1.5),
            (px - 0.52, -4.3), (px + 0.52, -4.3), (px + 0.52, -1.7), (px - 0.52, -1.7),
            -2.8, BRIDGE_Y - 1.2,
        )
    for midx in (-23.65, -19.9):
        yield from transform_parts(
            pointed_arch_ring(2.7, 1.25, 2.6, 0.38, n_voussoirs=9, role='trim', key_role='keystone', pointed=False),
            tx=midx, ty=BRIDGE_Y - 1.25, tz=-3.0,
        )
    # Continuous timber planked drawbridge & approach deck from x = BRIDGE_X0 (-24.5) through Gatehouse to Palace (-11.5)
    n_planks = 18
    dx_p = (BRIDGE_X1 - BRIDGE_X0) / n_planks
    for i in range(n_planks):
        px = BRIDGE_X0 + i * dx_p
        yield 'oak', box(px + 0.02, px + dx_p - 0.02, BRIDGE_Y - 0.14, BRIDGE_Y + 0.10, -4.15, -1.85)
    for zs in (-4.1, -2.05):
        yield 'timber', box(BRIDGE_X0, BRIDGE_X1, BRIDGE_Y - 0.42, BRIDGE_Y - 0.14, zs, zs + 0.18)
        yield 'timber', box(BRIDGE_X0, BRIDGE_X1, BRIDGE_Y + 0.95, BRIDGE_Y + 1.12, zs, zs + 0.16)
    # Stone linking bridge from Gatehouse East arch (-12.6) into the West Palace portal (-11.5)
    yield 'flagstone', box(-13.2, -10.8, BRIDGE_Y - 0.25, BRIDGE_Y + 0.10, -4.2, 4.2)


def members(**_options):
    """Yield `(role, trimesh.Trimesh)` pairs for Predjama Castle (`Predjamski grad`)."""
    yield from _karst_cliff_and_overhanging_cavern()
    yield from _predjama_renaissance_palace()
    yield from _cliffside_entry_gatehouse_and_drawbridge()
