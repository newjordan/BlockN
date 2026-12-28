"""Monumental architectural geometry for Stirling Castle (Castle Hill, Scotland).

Pure-Python watertight (`is_volume == True`) trimesh generator in Y-up metres:
- Sheer volcanic dolerite crag (`Castle Hill`) rising above green Scottish Highland foothills
- King James IV Forework Curtain & Twin-Drum Gatehouse (`1506`) with vaulted royal entry pend,
  iron portcullis, crow-stepped Scottish cap-houses & flanking Prince's & Elphinstone Towers
- The Great Hall (`1503`, largest medieval banqueting hall in Scotland): warm golden-ochre
  Scottish harling limewash, dressed sandstone quoins, projecting Renaissance oriel bay windows,
  crow-stepped gables, vaulted ground cellars & soaring interior Oak Hammerbeam Roof Trusses
- King James V Renaissance Royal Palace (`1540`) around the Upper Close with recessed arched
  statue niches on sculpted baluster pedestals & vaulted Royal Presence Chambers
- King James VI Chapel Royal (`1594`) with Renaissance triumphal entrance & paired round windows
- Grand Battery artillery spur & Nether Bailey wall-walk armed with bronze Scottish culverins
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
    floor_disk,
    pointed_arch_ring,
    portcullis_grate,
    prism_quad,
    rib_vault_bay,
    round_tower,
    round_tower_crown,
    spiral_stair,
    tapered_quad_prism,
    transform_parts,
    wall_walk_paving,
)

# Canonical dimensions exported for tests & plates
# Castle Hill oriented South (-Z = Forework Gatehouse entrance) to North (+Z = Chapel Royal & Grand Battery)
FOREWORK_Z = -16.5
FOREWORK_GATE_X = 0.0
FOREWORK_TOWERS = [(-4.8, -16.5), (4.8, -16.5)]  # Twin Forework Gatehouse Drums

# King James IV's Great Hall along the East flank of the Upper Square
GREAT_HALL_X0, GREAT_HALL_X1 = 6.2, 16.4
GREAT_HALL_Z0, GREAT_HALL_Z1 = -8.5, 11.5
GREAT_HALL_EAVE_Y = 14.8
GREAT_HALL_RIDGE_Y = 20.6

# King James V's Renaissance Royal Palace along the West-South flank
PALACE_X0, PALACE_X1 = -15.8, -4.4
PALACE_Z0, PALACE_Z1 = -10.0, 4.5

# King James VI's Chapel Royal closing the North flank
CHAPEL_X0, CHAPEL_X1 = -11.5, 4.5
CHAPEL_Z0, CHAPEL_Z1 = 9.2, 15.2


def _scottish_crowstep_gable_roof(
    x0: float, x1: float, z0: float, z1: float, y_eave: float, ridge_h: float, *,
    ridge_axis: str = 'z', role: str = 'slate', gable_role: str = 'sandstone',
    trim_role: str = 'coping', overhang: float = 0.42,
):
    """Steep Scottish blue-slate gabled roof with iconic crow-stepped sandstone gables."""
    xa, xb = x0 - overhang, x1 + overhang
    za, zb = z0 - overhang, z1 + overhang
    tiers = 8
    if ridge_axis == 'z':
        midx = 0.5 * (xa + xb)
        hx = 0.5 * (xb - xa)
        for t in range(tiers):
            f0, f1 = t / tiers, (t + 1) / tiers
            y0, y1 = y_eave + f0 * ridge_h, y_eave + f1 * ridge_h + 0.05
            dx0, dx1 = max(0.10, hx * (1.0 - f0)), max(0.06, hx * (1.0 - f1))
            yield role, tapered_quad_prism(
                (midx - dx0, za), (midx + dx0, za), (midx + dx0, zb), (midx - dx0, zb),
                (midx - dx1, za), (midx + dx1, za), (midx + dx1, zb), (midx - dx1, zb),
                y0, y1,
            )
        # Crow-stepped Scottish sandstone gables at z0 and z1
        for gz in (z0 + 0.04, z1 - 0.60):
            for s in range(7):
                f0, f1 = s / 7.0, (s + 1) / 7.0
                y0 = y_eave + f0 * ridge_h
                y1 = y_eave + f1 * ridge_h + 0.72
                dx = max(0.38, 0.5 * (x1 - x0) * (1.0 - f0 * 0.88))
                yield gable_role, box(midx - dx, midx + dx, y0, y1, gz - 0.04, gz + 0.60)
                yield trim_role, box(midx - dx - 0.05, midx + dx + 0.05, y1, y1 + 0.16, gz - 0.08, gz + 0.64)
        yield trim_role, box(midx - 0.16, midx + 0.16, y_eave + ridge_h - 0.04, y_eave + ridge_h + 0.24, za, zb)
    else:
        midz = 0.5 * (za + zb)
        hz = 0.5 * (zb - za)
        for t in range(tiers):
            f0, f1 = t / tiers, (t + 1) / tiers
            y0, y1 = y_eave + f0 * ridge_h, y_eave + f1 * ridge_h + 0.05
            dz0, dz1 = max(0.10, hz * (1.0 - f0)), max(0.06, hz * (1.0 - f1))
            yield role, tapered_quad_prism(
                (xa, midz - dz0), (xb, midz - dz0), (xb, midz + dz0), (xa, midz + dz0),
                (xa, midz - dz1), (xb, midz - dz1), (xb, midz + dz1), (xa, midz + dz1),
                y0, y1,
            )
        for gx in (x0 + 0.04, x1 - 0.60):
            for s in range(7):
                f0, f1 = s / 7.0, (s + 1) / 7.0
                y0 = y_eave + f0 * ridge_h
                y1 = y_eave + f1 * ridge_h + 0.68
                dz = max(0.38, 0.5 * (z1 - z0) * (1.0 - f0 * 0.88))
                yield gable_role, box(gx - 0.04, gx + 0.60, y0, y1, midz - dz, midz + dz)
                yield trim_role, box(gx - 0.08, gx + 0.64, y1, y1 + 0.16, midz - dz - 0.05, midz + dz + 0.05)
        yield trim_role, box(xa, xb, y_eave + ridge_h - 0.04, y_eave + ridge_h + 0.24, midz - 0.16, midz + 0.16)


def _cannon(cx: float, y: float, cz: float, angle: float):
    """Bronze Scottish royal culverin cannon on oak garrison carriage."""
    parts = [
        ('oak', box(-0.38, 0.38, 0.18, 0.66, -0.68, -0.44)),
        ('oak', box(-0.38, 0.38, 0.18, 0.66, 0.44, 0.68)),
        ('oak', box(-0.42, 0.42, 0.16, 0.44, -0.44, 0.44)),
        ('bronze', tapered_quad_prism(
            (-0.68, -0.20), (1.22, -0.13), (1.22, 0.13), (-0.68, 0.20),
            (-0.68, -0.17), (1.22, -0.11), (1.22, 0.11), (-0.68, 0.17),
            0.50, 0.82,
        )),
        ('bronze', box(-0.84, -0.66, 0.58, 0.74, -0.11, 0.11)),
    ]
    for wx in (-0.28, 0.30):
        for wz in (-0.56, 0.56):
            parts.append(('iron', box(wx - 0.16, wx + 0.16, 0.0, 0.32, wz - 0.07, wz + 0.07)))
    yield from transform_parts(parts, angle=angle, tx=cx, ty=y, tz=cz)


def _castle_hill_volcanic_crag():
    """Sheer volcanic dolerite plug (`Castle Hill`) rising above green Stirling valley slopes."""
    # Lush Highland foothills base skirt
    yield 'earth', tapered_quad_prism(
        (-30.0, -32.0), (30.0, -32.0), (30.0, 30.0), (-30.0, 30.0),
        (-25.0, -25.0), (25.0, -25.0), (25.0, 25.0), (-25.0, 25.0),
        -11.0, -5.2,
    )
    # Dark volcanic whinstone/dolerite crag pedestal plunging steeply on West, North & East
    yield 'basalt', tapered_quad_prism(
        (-24.0, -22.5), (24.0, -22.5), (24.0, 23.5), (-24.0, 23.5),
        (-20.2, -18.5), (20.2, -18.5), (20.2, 19.5), (-20.2, 19.5),
        -5.4, -0.35,
    )
    # Summit platform & South Esplanade parade ground leading into Forework Gatehouse
    yield 'cliff', box(-19.5, 19.5, -0.35, 0.0, -18.2, 19.2)
    yield 'cliff', tapered_quad_prism(
        (-13.5, -30.5), (13.5, -30.5), (15.5, -18.0), (-15.5, -18.0),
        (-11.5, -29.0), (11.5, -29.0), (13.5, -18.0), (-13.5, -18.0),
        -5.6, 0.0,
    )
    # Vertical basalt columnar rock ribs framing Castle Hill crag
    for i in range(9):
        rx = -18.0 + i * 4.5
        yield 'basalt', tapered_quad_prism(
            (rx - 2.0, 19.5), (rx + 2.0, 19.5), (rx + 2.2, 24.5), (rx - 2.2, 24.5),
            (rx - 1.4, 19.2), (rx + 1.4, 19.2), (rx + 1.5, 21.8), (rx - 1.5, 21.8),
            -10.2, -0.4,
        )
    # Cobblestone Esplanade & Inner Upper Close paving (raised +0.10m above y=0 to avoid Z-fighting)
    yield 'flagstone', box(-9.5, 9.5, 0.0, 0.14, -28.0, -17.0)
    for ix in range(-15, 15, 4):
        for iz in range(-15, 16, 4):
            yield 'flagstone', box(ix, min(16.0, ix + 3.92), -0.02, 0.12, iz, min(16.0, iz + 3.92))


def _james_iv_forework_and_curtains():
    """King James IV's monumental Forework Curtain (`1506`), Twin-Drum Gatehouse,
    Prince's & Elphinstone Flanking Towers & Grand Battery sea-facing rampart."""
    fz = FOREWORK_Z  # -16.5
    # 1. Massive Forework Curtain Wall along z = -16.5 (x = -18.0 .. +18.0) with central arched royal pend
    yield from ashlar_wall(
        (-18.0, fz), (-4.8, fz), 0.0, 12.2, 3.0, 2.4, course_h=0.60, block_len=1.50,
        role='sandstone', band_role='trim', band_every=6,
        openings=[(3.5, 5.2, 4.2, 6.4), (8.2, 9.9, 4.2, 6.4)],
        stringcourse_ys=(6.4, 11.4), string_role='trim',
    )
    yield from ashlar_wall(
        (4.8, fz), (18.0, fz), 0.0, 12.2, 3.0, 2.4, course_h=0.60, block_len=1.50,
        role='sandstone', band_role='trim', band_every=6,
        openings=[(3.2, 4.9, 4.2, 6.4), (8.0, 9.7, 4.2, 6.4)],
        stringcourse_ys=(6.4, 11.4), string_role='trim',
    )
    for p0, p1 in (((-18.0, fz), (-4.8, fz)), ((4.8, fz), (18.0, fz))):
        yield from wall_walk_paving(p0, p1, 12.2, 2.4, role='flagstone')
        yield from crenellated_parapet(p0, p1, 12.2, 2.4, role='sandstone', cap_role='coping', corbel_role='corbel', machicolation=True, inner_parapet=True)

    # 2. Central Forework Royal Gatehouse (x in [-4.8, +4.8], twin drum towers + central vaulted royal pend!)
    for tx, tz in FOREWORK_TOWERS:
        yield from round_tower(
            tx, tz, 3.55, 3.30, 0.0, 15.6, wall_t=1.05, segs=18, course_h=0.58,
            role='sandstone', band_role='trim', band_every=6,
            openings=[(pi * 1.5 - 0.14, pi * 1.5 + 0.14, 6.2, 8.6), (pi * 1.5 - 0.14, pi * 1.5 + 0.14, 11.2, 13.4)],
            stringcourse_ys=(6.4, 11.4, 14.8), string_role='trim',
        )
        yield from round_tower_crown(
            tx, tz, 3.30, 15.6, segs=18, machicolation=True,
            role='sandstone', cap_role='coping', corbel_role='corbel', deck_role='flagstone',
        )
        # Signature Scottish conical slate turret cap rising from the inner side of each Gatehouse drum!
        yield from conical_spire(tx, tz, 2.55, 16.6, 5.2, segs=16, tiers=7, role='slate', trim_role='gold', finial_h=1.2, bell_flare=0.14)
    # Central gatehouse bridge-block & vaulted royal entrance pend (x in [-2.2, +2.2], y in [0.0, 4.8])
    yield from ashlar_wall((-4.8, fz - 1.5), (4.8, fz - 1.5), 0.0, 14.8, 1.15, 1.05, course_h=0.58, role='sandstone', openings=[(2.7, 6.9, 0.0, 4.8), (3.4, 6.2, 7.6, 10.6)], stringcourse_ys=(6.4, 11.4, 14.4), string_role='trim')
    yield from ashlar_wall((4.8, fz + 2.4), (-4.8, fz + 2.4), 0.0, 14.8, 1.15, 1.05, course_h=0.58, role='sandstone', openings=[(2.7, 6.9, 0.0, 4.8)])
    yield from transform_parts(
        pointed_arch_ring(4.2, 2.0, 1.35, 0.45, n_voussoirs=11, role='trim', key_role='keystone', pointed=False),
        tx=0.0, ty=2.8, tz=fz - 1.5,
    )
    yield from transform_parts(
        barrel_vault(4.2, 4.0, 1.95, 0.30, bays=3, n_voussoirs=9, pointed=False, role='vault', rib_role='rib', key_role='keystone'),
        tx=0.0, ty=2.8, tz=fz - 1.6,
    )
    # Iron-shod royal portcullis grate in the Forework Gatehouse pend!
    yield from transform_parts(
        portcullis_grate(3.8, 3.6, n_bars=6, n_rails=4, role='iron'),
        tx=0.0, ty=1.0, tz=fz - 0.8,
    )
    # Gilded Royal Arms of Scotland panel above Forework Arch + Scottish crow-stepped gatehouse roof
    yield 'gold', box(-0.85, 0.85, 5.4, 7.0, fz - 2.25, fz - 1.85)
    yield from _scottish_crowstep_gable_roof(-2.4, 2.4, fz - 1.6, fz + 2.5, 14.8, 3.6, ridge_axis='x', role='slate', gable_role='sandstone')

    # 3. Flanking Corner Towers (SW Prince's Tower & SE Elphinstone Tower) + East/West/North Grand Battery Curtains!
    for tx, tz, rb, rt, th in (
        (-18.2, fz, 4.4, 4.0, 15.8),   # Prince's Tower (SW)
        ( 18.2, fz, 4.4, 4.0, 14.6),   # Elphinstone Tower (SE)
    ):
        yield from round_tower(tx, tz, rb, rt, -0.5, th, wall_t=1.35, segs=18, course_h=0.60, role='sandstone', stringcourse_ys=(6.4, th - 0.8), string_role='trim')
        yield from round_tower_crown(tx, tz, rt, th, segs=18, machicolation=True, role='sandstone', cap_role='coping', corbel_role='corbel', deck_role='flagstone')

    # Perimeter Crag Ramparts: East, North (Grand Battery with embrasures & bronze culverins), and West walls (CCW in XZ!)
    perim = [
        ((18.5, fz + 2.5), (18.5, 18.2), 9.4),   # East Curtain overlooking Forth Valley
        ((18.5, 18.2), (-18.5, 18.2), 8.6),      # North Grand Battery Artillery Rampart!
        ((-18.5, 18.2), (-18.5, fz + 2.5), 9.4), # West Crag Curtain
    ]
    for p0, p1, h_w in perim:
        yield from ashlar_wall(p0, p1, -0.5, h_w, 2.4, 1.9, course_h=0.62, block_len=1.65, role='sandstone', stringcourse_ys=(h_w - 0.6,), string_role='trim')
        yield from wall_walk_paving(p0, p1, h_w, 1.9, role='flagstone')
        yield from crenellated_parapet(p0, p1, h_w, 1.9, role='sandstone', cap_role='coping', inner_parapet=True)

    # Four bronze Scottish royal culverins mounted along the North Grand Battery rampart!
    for cx_gun in (-12.0, -4.0, 4.0, 12.0):
        yield from _cannon(cx_gun, 8.62, 17.5, -pi * 0.5)


def _great_hall_palace_and_chapel_royal():
    """King James IV's Great Hall (golden harling + Hammerbeam oak trusses),
    King James V's Renaissance Royal Palace (statue niches) & King James VI's Chapel Royal."""
    # --- 1. KING JAMES IV'S GREAT HALL (`1503`, East Flank: x in [6.2, 16.4], z in [-8.5, 11.5]) ---
    gx0, gx1, gz0, gz1 = GREAT_HALL_X0, GREAT_HALL_X1, GREAT_HALL_Z0, GREAT_HALL_Z1
    gh_top = GREAT_HALL_EAVE_Y  # 14.8m
    # Tall Renaissance mullioned banqueting hall windows along West (courtyard) & East (Forth) facades!
    gh_ops = [(2.2 + k * 3.6, 4.2 + k * 3.6, 5.6, 12.6) for k in range(5)]
    # West Courtyard Facade (gx0, running z1 -> z0 so outward normal faces -X into the Upper Square!)
    yield from ashlar_wall(
        (gx0, gz1), (gx0, gz0), 0.1, gh_top, 1.15, 1.05, course_h=0.58, block_len=1.45,
        role='harling', quoin_ends=True, quoin_role='sandstone', openings=gh_ops + [(8.5, 11.5, 0.1, 4.2)],
        stringcourse_ys=(4.8, 14.3), string_role='sandstone',
    )
    # East Valley Facade (gx1, running z0 -> z1)
    yield from ashlar_wall(
        (gx1, gz0), (gx1, gz1), 0.1, gh_top, 1.15, 1.05, course_h=0.58, block_len=1.45,
        role='harling', quoin_ends=True, quoin_role='sandstone', openings=gh_ops,
        stringcourse_ys=(4.8, 14.3), string_role='sandstone',
    )
    # South & North Gable Walls (with tall mullioned end windows)
    yield from ashlar_wall((gx0, gz0), (gx1, gz0), 0.1, gh_top, 1.15, 1.05, course_h=0.58, role='harling', quoin_ends=True, quoin_role='sandstone', openings=[(3.2, 7.0, 5.6, 12.6)], stringcourse_ys=(4.8, 14.3), string_role='sandstone')
    yield from ashlar_wall((gx1, gz1), (gx0, gz1), 0.1, gh_top, 1.15, 1.05, course_h=0.58, role='harling', quoin_ends=True, quoin_role='sandstone', openings=[(3.2, 7.0, 5.6, 12.6)], stringcourse_ys=(4.8, 14.3), string_role='sandstone')
    # Window sandstone mullions & transoms + twin projecting Renaissance Oriel Bay Windows on West Courtyard facade!
    for k in range(5):
        wz_c = gz0 + 3.2 + k * 3.6
        for wx_w in (gx0, gx1):
            yield 'sandstone', box(wx_w - 0.18, wx_w + 0.18, 5.6, 12.6, wz_c - 0.10, wz_c + 0.10)
            yield 'sandstone', box(wx_w - 0.22, wx_w + 0.22, 8.9, 9.25, wz_c - 1.05, wz_c + 1.05)
    # Twin projecting sandstone Oriel Bay Windows flanking the Great Hall royal dais (at z = -6.2 and z = +8.8)!
    for oz in (-6.2, 8.8):
        yield 'sandstone', tapered_quad_prism(
            (gx0 - 0.5, oz - 1.1), (gx0 + 0.2, oz - 1.1), (gx0 + 0.2, oz + 1.1), (gx0 - 0.5, oz + 1.1),
            (gx0 - 1.8, oz - 1.5), (gx0 + 0.2, oz - 1.5), (gx0 + 0.2, oz + 1.5), (gx0 - 1.8, oz + 1.5),
            3.8, 5.2,
        )
        yield 'sandstone', box(gx0 - 1.8, gx0 - 1.45, 5.2, 13.8, oz - 1.5, oz - 1.15)
        yield 'sandstone', box(gx0 - 1.8, gx0 - 1.45, 5.2, 13.8, oz + 1.15, oz + 1.5)
        yield 'sandstone', box(gx0 - 1.8, gx0 + 0.1, 13.4, 14.1, oz - 1.55, oz + 1.55)
        yield 'slate', tapered_quad_prism(
            (gx0 - 1.9, oz - 1.6), (gx0 + 0.2, oz - 1.6), (gx0 + 0.2, oz + 1.6), (gx0 - 1.9, oz + 1.6),
            (gx0 - 0.2, oz - 0.4), (gx0 + 0.2, oz - 0.4), (gx0 + 0.2, oz + 0.4), (gx0 - 0.2, oz + 0.4),
            14.1, 16.0,
        )

    # Steep Scottish Blue-Slate Roof with Crow-Stepped Sandstone Gables + Golden Thistle Finials!
    yield from _scottish_crowstep_gable_roof(
        gx0, gx1, gz0, gz1, gh_top, GREAT_HALL_RIDGE_Y - gh_top,
        ridge_axis='z', role='slate', gable_role='sandstone', trim_role='coping',
    )
    # Great Hall Vaulted Undercroft Cellars (y = 0.1 .. 4.8) & Soaring Oak Hammerbeam Roof Trusses (y = 12.2 .. 19.8)!
    yield 'flagstone', box(gx0 + 0.6, gx1 - 0.6, 4.55, 4.92, gz0 + 0.6, gz1 - 0.6)
    for kz in (-5.5, 0.0, 5.5, 9.2):
        yield from transform_parts(
            rib_vault_bay(8.6, 4.8, 2.2, 2.3, role='vault', rib_role='rib', boss_role='keystone'),
            tx=0.5 * (gx0 + gx1), ty=0.0, tz=kz,
        )
    # Raised Royal Banquet Dais at South end of Great Hall + 7 Monumental Scottish Oak Hammerbeam Trusses!
    yield 'oak', box(gx0 + 0.8, gx1 - 0.8, 4.92, 5.45, gz0 + 0.8, gz0 + 4.4)
    yield 'gold', box(0.5 * (gx0 + gx1) - 0.85, 0.5 * (gx0 + gx1) + 0.85, 5.45, 7.6, gz0 + 1.1, gz0 + 2.0)  # Royal Throne Canopy
    mid_gx = 0.5 * (gx0 + gx1)
    for k in range(7):
        tz = gz0 + 1.8 + k * 2.75
        # Left & right horizontal oak hammerbeams + curved wall braces + vertical hammer-posts + collar beam!
        yield 'timber', box(gx0 + 0.55, gx0 + 2.9, 13.6, 14.05, tz - 0.20, tz + 0.20)
        yield 'timber', box(gx1 - 2.9, gx1 - 0.55, 13.6, 14.05, tz - 0.20, tz + 0.20)
        yield 'timber', box(gx0 + 2.4, gx0 + 2.85, 14.0, 17.4, tz - 0.18, tz + 0.18)
        yield 'timber', box(gx1 - 2.85, gx1 - 2.4, 14.0, 17.4, tz - 0.18, tz + 0.18)
        yield 'timber', box(gx0 + 2.3, gx1 - 2.3, 17.1, 17.55, tz - 0.18, tz + 0.18)  # Collar beam
        yield 'timber', box(mid_gx - 0.18, mid_gx + 0.18, 17.5, 20.1, tz - 0.18, tz + 0.18)  # King-post
        # Curved arched timber braces spanning under the collar beam
        yield from transform_parts(
            pointed_arch_ring(4.8, 2.2, 0.30, 0.26, n_voussoirs=9, role='oak', key_role='gold', pointed=False),
            tx=mid_gx, ty=14.8, tz=tz,
        )
    # Projecting Cylindrical Stair Turret (`Great Hall Turnpikes`) at NW corner of Great Hall (gx0 - 1.2, gz1 - 1.5)
    yield from round_tower(gx0 - 1.1, gz1 - 1.6, 1.95, 1.85, 0.1, gh_top + 2.4, wall_t=0.48, segs=14, course_h=0.58, role='harling', stringcourse_ys=(4.8, 14.3), string_role='sandstone')
    yield from spiral_stair(gx0 - 1.1, gz1 - 1.6, 0.30, 1.35, 0.2, gh_top + 1.8, n_steps=44, turns=2.8, role='stair', newel_role='sandstone')
    yield from conical_spire(gx0 - 1.1, gz1 - 1.6, 2.15, gh_top + 2.4, 4.8, segs=14, tiers=6, role='slate', trim_role='gold', finial_h=1.2, bell_flare=0.14)

    # --- 2. KING JAMES V'S RENAISSANCE ROYAL PALACE (`1540`, West-South Flank: x in [-15.8, -4.4], z in [-10.0, 4.5]) ---
    px0, px1, pz0, pz1 = PALACE_X0, PALACE_X1, PALACE_Z0, PALACE_Z1
    p_top = 12.6
    # Sculpted sandstone Renaissance palace walls with recessed arched statue niches along East courtyard facade!
    p_ops = [(1.8 + k * 3.1, 3.3 + k * 3.1, 5.2, 8.8) for k in range(4)] + [(1.8 + k * 3.1, 3.3 + k * 3.1, 9.8, 11.8) for k in range(4)]
    yield from ashlar_wall((px1, pz0), (px1, pz1), 0.1, p_top, 1.05, 0.98, course_h=0.58, block_len=1.40, role='sandstone', quoin_ends=True, quoin_role='trim', openings=p_ops, stringcourse_ys=(4.4, 9.3, p_top - 0.3), string_role='trim')
    yield from ashlar_wall((px0, pz1), (px0, pz0), 0.1, p_top, 1.05, 0.98, course_h=0.58, block_len=1.40, role='sandstone', openings=p_ops, stringcourse_ys=(4.4, 9.3, p_top - 0.3), string_role='trim')
    yield from ashlar_wall((px0, pz0), (px1, pz0), 0.1, p_top, 1.05, 0.98, course_h=0.58, role='sandstone', openings=[(2.5, 4.5, 5.2, 8.8), (6.5, 8.5, 5.2, 8.8)], stringcourse_ys=(4.4, 9.3, p_top - 0.3), string_role='trim')
    yield from ashlar_wall((px1, pz1), (px0, pz1), 0.1, p_top, 1.05, 0.98, course_h=0.58, role='sandstone', openings=[(2.5, 4.5, 5.2, 8.8), (6.5, 8.5, 5.2, 8.8)], stringcourse_ys=(4.4, 9.3, p_top - 0.3), string_role='trim')
    # Signature James V Renaissance Statue Niches & Baluster Pedestals marching along the Palace East & South facades!
    for k in range(5):
        nz = pz0 + 1.0 + k * 3.1
        yield 'trim', cylinder_y(0.24, 4.4, 6.2, px1 + 0.58, nz, sections=10)   # Twisted baluster pedestal
        yield 'gold', cylinder_y(0.22, 6.2, 8.1, px1 + 0.58, nz, sections=10)   # Sculpted royal figure statue
        yield 'trim', cone_y(0.36, 8.1, 0.75, px1 + 0.58, nz, sections=10)      # Carved stone canopy
    # Vaulted Royal Presence Chambers inside Palace + Scottish slate roof with bartizan corner turrets!
    yield 'flagstone', box(px0 + 0.6, px1 - 0.6, 4.2, 4.55, pz0 + 0.6, pz1 - 0.6)
    yield 'oak', box(px0 + 0.6, px1 - 0.6, 9.1, 9.45, pz0 + 0.6, pz1 - 0.6)
    for kz in (-6.4, -2.2, 1.8):
        yield from transform_parts(
            rib_vault_bay(9.6, 4.0, 2.0, 2.1, role='vault', rib_role='rib', boss_role='keystone'),
            tx=0.5 * (px0 + px1), ty=0.0, tz=kz,
        )
    yield from _scottish_crowstep_gable_roof(px0, px1, pz0, pz1, p_top, 4.4, ridge_axis='z', role='slate', gable_role='sandstone')
    yield from bartizan_turret(px1 + 0.2, pz0 - 0.2, y_corbel=10.6, body_h=3.4, radius=1.18, spire_h=3.8, segs=12, role='sandstone', corbel_role='corbel', roof_role='slate', trim_role='gold')

    # --- 3. KING JAMES VI'S CHAPEL ROYAL (`1594`, North Close: x in [-11.5, 4.5], z in [9.2, 15.2]) ---
    cx0, cx1, cz0, cz1 = CHAPEL_X0, CHAPEL_X1, CHAPEL_Z0, CHAPEL_Z1
    c_top = 11.4
    # Classic Renaissance South Facade facing the Upper Square with central Triumphal Arch Portal & 6 paired round-headed windows!
    c_ops = [(6.6, 9.4, 0.1, 4.8)] + [(1.2 + k * 2.2, 2.4 + k * 2.2, 4.6, 8.8) for k in range(6) if k not in (2, 3)]
    yield from ashlar_wall((cx0, cz0), (cx1, cz0), 0.1, c_top, 0.95, 0.90, course_h=0.58, block_len=1.40, role='sandstone', quoin_ends=True, quoin_role='trim', openings=c_ops, stringcourse_ys=(4.4, 11.0), string_role='trim')
    yield from ashlar_wall((cx1, cz1), (cx0, cz1), 0.1, c_top, 0.95, 0.90, course_h=0.58, role='sandstone', openings=[(2.2 + k * 3.0, 3.8 + k * 3.0, 4.6, 8.8) for k in range(4)], stringcourse_ys=(4.4, 11.0), string_role='trim')
    yield from ashlar_wall((cx0, cz1), (cx0, cz0), 0.1, c_top, 0.95, 0.90, course_h=0.58, role='sandstone')
    yield from ashlar_wall((cx1, cz0), (cx1, cz1), 0.1, c_top, 0.95, 0.90, course_h=0.58, role='sandstone')
    # Classical Renaissance Paired Columns & Triumphal Arch Pediment framing the Chapel Royal Entrance!
    for sx_c in (-4.9, -2.1):
        yield 'trim', cylinder_y(0.24, 0.1, 5.2, sx_c, cz0 - 0.65, sections=10)
    yield from transform_parts(
        pointed_arch_ring(2.8, 1.4, 0.85, 0.34, n_voussoirs=9, role='trim', key_role='keystone', pointed=False),
        tx=-3.5, ty=3.5, tz=cz0 - 0.2,
    )
    yield 'trim', box(-5.4, -1.6, 5.2, 5.75, cz0 - 0.95, cz0 + 0.1)
    # Vaulted Chapel Royal Ceiling + Crow-stepped Scottish Slate Roof!
    yield from transform_parts(
        barrel_vault(14.8, 5.0, 2.2, 0.28, bays=4, n_voussoirs=9, pointed=False, role='vault', rib_role='rib', key_role='keystone'),
        angle=-pi * 0.5, tx=cx0 + 0.6, ty=8.6, tz=0.5 * (cz0 + cz1),
    )
    yield from _scottish_crowstep_gable_roof(cx0, cx1, cz0, cz1, c_top, 3.8, ridge_axis='x', role='slate', gable_role='sandstone')


def members(**_options):
    """Yield `(role, trimesh.Trimesh)` pairs for Stirling Castle (Scotland)."""
    yield from _castle_hill_volcanic_crag()
    yield from _james_iv_forework_and_curtains()
    yield from _great_hall_palace_and_chapel_royal()
