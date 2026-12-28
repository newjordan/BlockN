"""Monumental architectural geometry for Schloss Neuschwanstein (Bavarian Alpine Citadel).

Pure-Python watertight (`is_volume == True`) trimesh generator in Y-up metres:
- Sheer terraced Bavarian Alpine limestone crag (`cliff`, `bedrock`, `earth`)
- Distinctive warm red-brick & white-limestone East Gatehouse (`Torbau`) with arched
  carriage portal, crow-stepped gables, steep slate roof & flanking stair turret
- Soaring Square Watch Tower (`Viereckturm`) with corbeled cantilevered lookout gallery
- Two-level stepped courtyard (`Unterer Hof` -> `Oberer Hof`) flanked by the Knight's House
  (`Ritterhaus`) and Bower (`Kemenate`) with Romanesque arcaded galleries
- Monumental 5-storey white Jura-limestone Palas with steep dark-blue slate roofs,
  West Alpine Loggia, and the twin soaring cylindrical North & South Spire Towers (up to 38m)
- Authentic vaulted Palas interiors: two-storey Byzantine-Romanesque Throne Hall (`Thronsaal`)
  with marble columns, gilded apse half-dome, 9-step marble throne dais & crown chandelier,
  plus the Singers' Hall (`Sängersaal`) minstrel arcade and vaulted undercroft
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
    prism_quad,
    rib_vault_bay,
    round_tower,
    round_tower_crown,
    spiral_stair,
    tapered_quad_prism,
    transform_parts,
)

# Canonical dimensions exported for tests & plates
# Castle ridge oriented East (+X = Gatehouse entrance) to West (-X = Palas & high spire towers)
PALAS_X0, PALAS_X1 = -19.5, 2.5
PALAS_Z0, PALAS_Z1 = -6.8, 6.8
PALAS_EAVE_Y = 21.8
PALAS_RIDGE_Y = 27.2

# Twin soaring cylindrical spire towers flanking the Palas (cleanly tangent to North/South facades z = ±6.8)
NORTH_TOWER = (-4.5, 9.2, 3.0, 27.0, 8.2)    # cx, cz, r, body_top_y, spire_h -> apex ~36.8m
SOUTH_TOWER = (-12.0, -9.2, 3.2, 29.0, 9.2)  # cx, cz, r, body_top_y, spire_h -> apex ~39.8m
WEST_TURRET = (-20.8, 0.0, 2.5, 24.5, 7.8)   # slender West Bower/Alpine cliff turret

# Square Watch Tower (Viereckturm) on South-East flank
WATCH_CX, WATCH_CZ = 11.2, -8.4
WATCH_TOP_Y = 26.8

# Red-brick Gatehouse (Torbau) at East entrance
GATE_X0, GATE_X1 = 19.8, 27.6
GATE_Z0, GATE_Z1 = -5.6, 5.6

# Byzantine Throne Hall (Thronsaal) inside West half of Palas
THRONE_X0, THRONE_X1 = -18.5, -7.8
THRONE_FLOOR_Y = 10.6
THRONE_APSE_X = -17.4


def _gabled_slate_roof(
    x0: float, x1: float, z0: float, z1: float, y_eave: float, ridge_h: float, *,
    ridge_axis: str = 'x', role: str = 'slate', trim_role: str = 'copper',
    gable_role: str = 'limestone', overhang: float = 0.50,
):
    """Steep Bavarian Alpine gabled slate roof with stone gable tympana and copper ridge crest."""
    xa, xb = x0 - overhang, x1 + overhang
    za, zb = z0 - overhang, z1 + overhang
    tiers = 8
    if ridge_axis == 'x':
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
        # End stone gable walls inside eaves
        for gx in (x0 + 0.08, x1 - 0.62):
            for t in range(tiers - 1):
                f0, f1 = t / tiers, (t + 1) / tiers
                y0, y1 = y_eave + f0 * ridge_h, y_eave + f1 * ridge_h
                dz0 = max(0.20, (0.5 * (z1 - z0)) * (1.0 - f0))
                dz1 = max(0.12, (0.5 * (z1 - z0)) * (1.0 - f1))
                yield gable_role, tapered_quad_prism(
                    (gx, midz - dz0), (gx + 0.54, midz - dz0), (gx + 0.54, midz + dz0), (gx, midz + dz0),
                    (gx, midz - dz1), (gx + 0.54, midz - dz1), (gx + 0.54, midz + dz1), (gx, midz + dz1),
                    y0, y1,
                )
        # Copper ridge beam & finials
        yield trim_role, box(xa, xb, y_eave + ridge_h - 0.05, y_eave + ridge_h + 0.34, midz - 0.16, midz + 0.16)
        for fx in (xa + 0.4, xb - 0.4):
            yield 'gold', cylinder_y(0.09, y_eave + ridge_h + 0.25, y_eave + ridge_h + 1.85, fx, midz, sections=8)
    else:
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
        yield trim_role, box(midx - 0.16, midx + 0.16, y_eave + ridge_h - 0.05, y_eave + ridge_h + 0.34, za, zb)
        for fz in (za + 0.4, zb - 0.4):
            yield 'gold', cylinder_y(0.09, y_eave + ridge_h + 0.25, y_eave + ridge_h + 1.65, midx, fz, sections=8)


def _alpine_crag():
    """Sheer terraced Bavarian Alpine limestone crag ridge supporting Neuschwanstein."""
    # Deep alpine mountain skirt & pine-green lower flanks
    yield 'earth', tapered_quad_prism(
        (-33.0, -21.0), (35.0, -19.5), (35.0, 19.5), (-33.0, 21.0),
        (-28.0, -16.0), (32.0, -14.5), (32.0, 14.5), (-28.0, 16.0),
        -11.0, -5.2,
    )
    # Main rugged grey Jura-limestone cliff stratum
    yield 'bedrock', tapered_quad_prism(
        (-27.5, -15.2), (31.5, -13.5), (31.5, 13.5), (-27.5, 15.2),
        (-24.0, -11.5), (29.5, -9.8), (29.5, 9.8), (-24.0, 11.5),
        -5.4, -0.4,
    )
    # Upper limestone foundation terrace stepping up from East Gatehouse (y=0.0) to West Palas (y=3.2)
    yield 'cliff', box(3.0, 29.0, -0.4, 0.0, -9.5, 9.5)
    yield 'cliff', box(-23.0, 4.5, -0.4, 3.2, -10.5, 10.5)
    # Jagged alpine buttress rock ribs along both North and South gorge cliffs
    for i in range(11):
        rx = -23.0 + i * 5.0
        for sz in (-1.0, 1.0):
            yield 'bedrock', tapered_quad_prism(
                (rx - 2.3, sz * 15.8), (rx + 2.3, sz * 15.8), (rx + 2.0, sz * 9.6), (rx - 2.0, sz * 9.6),
                (rx - 1.4, sz * 12.2), (rx + 1.4, sz * 12.2), (rx + 1.3, sz * 9.2), (rx - 1.3, sz * 9.2),
                -10.5, -0.6,
            )
    # Winding East approach ramp climbing up to the red-brick Gatehouse portal
    yield 'cliff', tapered_quad_prism(
        (27.5, -4.4), (36.5, -5.2), (36.5, 5.2), (27.5, 4.4),
        (27.5, -3.2), (35.5, -3.8), (35.5, 3.8), (27.5, 3.2),
        -5.6, 0.0,
    )
    yield 'flagstone', box(27.5, 35.0, 0.0, 0.22, -2.8, 2.8)


def _red_brick_gatehouse_and_courtyards():
    """Iconic warm red-brick East Gatehouse (`Torbau`), Square Watch Tower (`Viereckturm`),
    Knight's House (`Ritterhaus`), Bower (`Kemenate`) & two-level stepped courtyards."""
    # --- 1. Lower & Upper Courtyard Flagstone Paving (raised +0.08m above cliff to prevent Z-fighting) ---
    for ix in range(4, 20, 4):
        for iz in range(-6, 7, 4):
            yield 'flagstone', box(ix, min(20.0, ix + 3.92), -0.02, 0.14, iz, min(6.2, iz + 3.92))
    # Monumental stone stairs climbing from Lower Courtyard (x=8.5, y=0.14) to Upper Palas Terrace (x=2.5, y=3.35)
    for st in range(12):
        sx = 8.5 - st * 0.50
        sy = 0.20 + st * 0.27
        yield 'stair', box(sx - 0.52, sx + 0.04, 0.0, sy, -5.2, 5.2)

    # --- 2. Iconic Red-Brick East Gatehouse (`Torbau`, x in [19.8, 27.6], z in [-5.6, 5.6]) ---
    gx0, gx1, gz0, gz1 = GATE_X0, GATE_X1, GATE_Z0, GATE_Z1
    # Pale limestone rusticated ground storey (y = 0.0 .. 4.6) with arched East/West carriage portal
    g_segs = [
        ((gx1, gz0), (gx1, gz1), [(3.7, 7.5, 0.0, 4.4)]),  # East entrance facade
        ((gx0, gz1), (gx0, gz0), [(3.7, 7.5, 0.0, 4.4)]),  # West courtyard facade
        ((gx0, gz0), (gx1, gz0), [(2.2, 5.4, 1.4, 3.8)]),
        ((gx1, gz1), (gx0, gz1), [(2.2, 5.4, 1.4, 3.8)]),
    ]
    for p0, p1, ops in g_segs:
        yield from ashlar_wall(p0, p1, 0.0, 4.6, 1.15, 1.10, course_h=0.66, block_len=1.45, role='limestone', openings=ops, stringcourse_ys=(4.45,), string_role='trim')
    # Warm Bavarian Red-Brick upper storeys (y = 4.6 .. 12.6) with white limestone quoins & window openings!
    u_ops_ew = [(1.8, 3.4, 6.2, 8.6), (4.6, 6.6, 6.2, 9.2), (7.8, 9.4, 6.2, 8.6)]
    u_ops_ns = [(1.6, 3.2, 6.2, 8.6), (4.6, 6.2, 6.2, 8.6)]
    for p0, p1, ops in (
        ((gx1, gz0), (gx1, gz1), u_ops_ew),
        ((gx0, gz1), (gx0, gz0), u_ops_ew),
        ((gx0, gz0), (gx1, gz0), u_ops_ns),
        ((gx1, gz1), (gx0, gz1), u_ops_ns),
    ):
        yield from ashlar_wall(
            p0, p1, 4.6, 12.6, 0.95, 0.90, course_h=0.62, block_len=1.40,
            role='brick', quoin_ends=True, quoin_role='trim', openings=ops,
            stringcourse_ys=(9.6, 12.4), string_role='trim',
        )
    # Arched limestone gate portal & vaulted carriage passage through Gatehouse
    yield from transform_parts(
        pointed_arch_ring(3.8, 1.9, 1.35, 0.44, n_voussoirs=11, role='trim', key_role='keystone', pointed=False),
        angle=pi * 0.5, tx=gx1, ty=2.55, tz=0.0,
    )
    yield from transform_parts(
        barrel_vault(7.4, 3.6, 1.85, 0.34, bays=4, n_voussoirs=9, pointed=False, role='vault', rib_role='rib', key_role='keystone'),
        angle=-pi * 0.5, tx=gx0 + 0.2, ty=2.55, tz=0.0,
    )
    # Steep Bavarian slate roof + crow-stepped red-brick gable parapets atop Gatehouse
    yield from _gabled_slate_roof(gx0, gx1, gz0, gz1, 12.6, 4.6, ridge_axis='z', role='slate', gable_role='brick')
    # Gatehouse SE cylindrical stair turret with sharp witch-hat slate spire
    yield from round_tower(gx1 - 0.6, gz1 + 0.4, 1.9, 1.85, 0.0, 14.8, wall_t=0.42, segs=14, course_h=0.64, role='brick', stringcourse_ys=(4.6, 12.4), string_role='trim')
    yield from conical_spire(gx1 - 0.6, gz1 + 0.4, 2.15, 14.8, 5.4, segs=14, tiers=6, role='slate', trim_role='gold', finial_h=1.2, bell_flare=0.14)

    # --- 3. Soaring Square Watch Tower (`Viereckturm`, x=11.2, z=-8.4, towering to y=26.8!) ---
    wx, wz, wh = WATCH_CX, WATCH_CZ, 3.35
    w_segs = [
        ((wx - wh, wz - wh), (wx + wh, wz - wh)),
        ((wx + wh, wz - wh), (wx + wh, wz + wh)),
        ((wx + wh, wz + wh), (wx - wh, wz + wh)),
        ((wx - wh, wz + wh), (wx - wh, wz - wh)),
    ]
    for p0, p1 in w_segs:
        yield from ashlar_wall(
            p0, p1, -2.5, 22.8, 1.15, 1.00, course_h=0.68, block_len=1.55,
            role='limestone', quoin_ends=True, quoin_role='trim',
            openings=[(2.6, 4.1, 8.0, 10.2), (2.6, 4.1, 14.5, 16.8), (2.0, 4.7, 19.6, 21.8)],
            stringcourse_ys=(6.8, 13.6, 22.4), string_role='trim',
        )
    # Overhanging corbeled cantilevered timber-and-stone lookout belvedere atop Square Watch Tower!
    yield from crenellated_parapet((wx - wh, wz - wh), (wx + wh, wz - wh), 22.8, 1.0, machicolation=True, breast_h=0.35, merlon_h=0.25, role='trim', cap_role='trim', corbel_role='corbel')
    yield from crenellated_parapet((wx + wh, wz - wh), (wx + wh, wz + wh), 22.8, 1.0, machicolation=True, breast_h=0.35, merlon_h=0.25, role='trim', cap_role='trim', corbel_role='corbel')
    yield from crenellated_parapet((wx + wh, wz + wh), (wx - wh, wz + wh), 22.8, 1.0, machicolation=True, breast_h=0.35, merlon_h=0.25, role='trim', cap_role='trim', corbel_role='corbel')
    yield from crenellated_parapet((wx - wh, wz + wh), (wx - wh, wz - wh), 22.8, 1.0, machicolation=True, breast_h=0.35, merlon_h=0.25, role='trim', cap_role='trim', corbel_role='corbel')
    # Cantilevered lookout storey (y = 23.2 .. 26.8) with panoramic arched watch windows + steep hipped slate roof
    bhw = wh + 0.55
    for p0, p1 in (
        ((wx - bhw, wz - bhw), (wx + bhw, wz - bhw)),
        ((wx + bhw, wz - bhw), (wx + bhw, wz + bhw)),
        ((wx + bhw, wz + bhw), (wx - bhw, wz + bhw)),
        ((wx - bhw, wz + bhw), (wx - bhw, wz - bhw)),
    ):
        yield from ashlar_wall(p0, p1, 23.2, WATCH_TOP_Y, 0.55, 0.55, course_h=0.60, role='trim', openings=[(1.5, 3.3, 24.1, 26.0), (4.5, 6.3, 24.1, 26.0)])
    yield from _gabled_slate_roof(wx - bhw, wx + bhw, wz - bhw, wz + bhw, WATCH_TOP_Y, 4.4, ridge_axis='x', role='slate', gable_role='trim')

    # --- 4. Knight's House (`Ritterhaus`, North courtyard flank) & Bower (`Kemenate`, South flank) ---
    # Knight's House (x in [2.5, 19.6], z in [5.4, 9.6], y = 0.0 .. 11.4)
    k_ops = [(2.0 + k * 3.4, 3.8 + k * 3.4, 1.2, 4.0) for k in range(4)] + [(2.0 + k * 3.4, 3.8 + k * 3.4, 6.2, 9.0) for k in range(4)]
    yield from ashlar_wall((2.5, 5.4), (19.6, 5.4), 0.0, 11.4, 0.85, 0.80, course_h=0.66, role='limestone', openings=k_ops, stringcourse_ys=(5.2, 11.2), string_role='trim')
    yield from ashlar_wall((19.6, 9.6), (2.5, 9.6), -1.5, 11.4, 1.15, 0.95, course_h=0.66, role='limestone', openings=k_ops, stringcourse_ys=(5.2, 11.2), string_role='trim')
    yield from _gabled_slate_roof(2.5, 19.6, 5.4, 9.6, 11.4, 3.6, ridge_axis='x', role='slate', gable_role='limestone')
    # Bower (`Kemenate`, x in [2.5, 8.2] & connecting curtain to Gatehouse along z = -6.8)
    yield from ashlar_wall((2.5, -8.8), (8.4, -8.8), -1.5, 12.2, 1.15, 0.95, course_h=0.66, role='limestone', openings=[(1.8, 4.0, 6.4, 9.2)], stringcourse_ys=(5.6, 12.0), string_role='trim')
    yield from ashlar_wall((8.4, -5.2), (2.5, -5.2), 0.0, 12.2, 0.80, 0.78, course_h=0.66, role='limestone', openings=[(1.8, 4.0, 6.4, 9.2)])
    yield from _gabled_slate_roof(2.5, 8.4, -8.8, -5.2, 12.2, 3.4, ridge_axis='x', role='slate', gable_role='limestone')
    # South curtain parapet linking Square Watch Tower to East Gatehouse
    yield from ashlar_wall((14.4, -7.2), (19.8, -5.6), -1.5, 8.4, 1.45, 1.25, course_h=0.68, role='limestone', stringcourse_ys=(7.8,), string_role='trim')
    yield from crenellated_parapet((14.4, -7.2), (19.8, -5.6), 8.4, 1.25, role='limestone', cap_role='trim')


def _palas_and_soaring_towers():
    """Monumental 5-storey white Jura-limestone Palas housing the Byzantine Throne Hall (`Thronsaal`),
    Singers' Hall (`Sängersaal`), West Alpine Loggia, and the twin soaring cylindrical Spire Towers!"""
    x0, x1, z0, z1 = PALAS_X0, PALAS_X1, PALAS_Z0, PALAS_Z1
    L = x1 - x0  # 22.0m

    # --- 1. Massive 5-Storey White Jura-Limestone Exterior Walls (y = 0.0 .. PALAS_EAVE_Y = 21.8) ---
    # Multi-tier Romanesque arched bifora/trifora window arrays along South (z=z0) & North (z=z1) facades!
    facade_ops = []
    for wy0, wy1 in ((4.8, 7.6), (11.2, 14.4), (16.4, 19.8)):
        for k in range(5):
            sa = 2.0 + k * 3.85
            facade_ops.append((sa, sa + 2.1, wy0, wy1))
    # South facade (x0->x1 at z0) & North facade (x1->x0 at z1)
    yield from ashlar_wall(
        (x0, z0), (x1, z0), -1.5, PALAS_EAVE_Y, 1.45, 1.20, course_h=0.68, block_len=1.65,
        role='limestone', quoin_ends=True, quoin_role='trim', openings=facade_ops,
        stringcourse_ys=(4.2, 10.6, 15.8, 21.4), string_role='trim',
    )
    yield from ashlar_wall(
        (x1, z1), (x0, z1), -1.5, PALAS_EAVE_Y, 1.45, 1.20, course_h=0.68, block_len=1.65,
        role='limestone', quoin_ends=True, quoin_role='trim', openings=facade_ops,
        stringcourse_ys=(4.2, 10.6, 15.8, 21.4), string_role='trim',
    )
    # Romanesque paired window arches & slender colonnettes on South & North facades!
    for sz_wall in (z0, z1):
        for wy1 in (7.6, 14.4, 19.8):
            for k in range(5):
                wx_c = x0 + 3.05 + k * 3.85
                yield from transform_parts(
                    pointed_arch_ring(2.05, 0.72, 1.30, 0.24, n_voussoirs=7, role='trim', key_role='keystone', pointed=False),
                    tx=wx_c, ty=wy1 - 0.72, tz=sz_wall,
                )
                yield 'trim', cylinder_y(0.11, wy1 - 3.1, wy1 - 0.72, wx_c, sz_wall, sections=8)

    # East Courtyard Gable Facade (x = x1, facing Upper Courtyard) with grand arched entrance & trifora loggia
    e_ops = [(4.8, 8.8, 3.2, 7.6), (3.8, 9.8, 11.2, 14.6), (3.2, 10.4, 16.4, 19.8)]
    yield from ashlar_wall(
        (x1, z0), (x1, z1), 0.0, PALAS_EAVE_Y, 1.30, 1.15, course_h=0.68, block_len=1.55,
        role='limestone', quoin_ends=True, quoin_role='trim', openings=e_ops,
        stringcourse_ys=(10.6, 15.8, 21.4), string_role='trim',
    )
    # West Alpine Cliff Facade (x = x0) with the iconic 2-storey Romanesque Open Arcaded Loggia overlooking the Alps!
    w_ops = [(3.4, 10.2, 11.2, 14.8), (3.4, 10.2, 16.2, 19.8)]
    yield from ashlar_wall(
        (x0, z1), (x0, z0), -1.5, PALAS_EAVE_Y, 1.45, 1.20, course_h=0.68, block_len=1.55,
        role='limestone', quoin_ends=True, quoin_role='trim', openings=w_ops,
        stringcourse_ys=(4.2, 10.6, 15.8, 21.4), string_role='trim',
    )
    # West Alpine Loggia colonnade (5 Romanesque marble columns per tier!)
    for ly0, ly1 in ((11.0, 14.8), (16.0, 19.8)):
        yield 'trim', box(x0 - 1.35, x0 + 0.2, ly0 - 0.35, ly0, -4.0, 4.0)  # projecting stone balcony
        for k in range(5):
            cz_col = -3.2 + k * 1.6
            yield 'marble', cylinder_y(0.18, ly0, ly1 - 0.75, x0 - 0.95, cz_col, sections=10)
            if k < 4:
                yield from transform_parts(
                    pointed_arch_ring(1.45, 0.65, 0.42, 0.22, n_voussoirs=7, role='trim', key_role='keystone', pointed=False),
                    angle=pi * 0.5, tx=x0 - 0.95, ty=ly1 - 0.75, tz=cz_col + 0.8,
                )

    # Steep Dark-Blue Bavarian Slate Palas Main Roof (y = 21.8 .. 27.2) + ornate gabled roof dormers!
    yield from _gabled_slate_roof(x0, x1, z0, z1, PALAS_EAVE_Y, PALAS_RIDGE_Y - PALAS_EAVE_Y, ridge_axis='x', role='slate', gable_role='limestone')
    # Four projecting slate dormers on South & North roof slopes
    for dx in (-15.0, -9.5, -4.0, 0.2):
        for sz_d in (-1.0, 1.0):
            yield 'limestone', box(dx - 0.95, dx + 0.95, PALAS_EAVE_Y - 0.2, PALAS_EAVE_Y + 2.4, sz_d * 4.4, sz_d * 6.5)
            yield from _gabled_slate_roof(dx - 1.05, dx + 1.05, min(sz_d * 4.2, sz_d * 6.7), max(sz_d * 4.2, sz_d * 6.7), PALAS_EAVE_Y + 2.4, 1.8, ridge_axis='z', role='slate', gable_role='limestone', overhang=0.18)

    # --- 2. Monumental Palas Interior: Vaulted Undercroft, Byzantine Throne Hall (`Thronsaal`) & Singers' Hall (`Sängersaal`) ---
    # Vaulted Royal Kitchen & Undercroft (y = 3.2 .. 10.6)
    yield 'flagstone', box(x0 + 0.7, x1 - 0.7, 3.05, 3.40, z0 + 0.7, z1 - 0.7)
    for kx in (-16.2, -10.8, -5.4, 0.0):
        for kz in (-2.9, 2.9):
            yield from transform_parts(
                rib_vault_bay(5.1, 5.4, 6.6, 3.4, role='vault', rib_role='rib', boss_role='keystone'),
                tx=kx, ty=0.0, tz=kz,
            )

    # *** BYZANTINE-ROMANESQUE THRONE HALL (`Thronsaal`, West half: x in [-18.5, -7.8], y = 10.6 .. 21.5) ***
    # Mosaic stone floor & dividing cross-wall separating Throne Hall from Singers' Hall (at x = -7.6)
    yield 'marble', box(THRONE_X0, THRONE_X1 + 0.4, THRONE_FLOOR_Y - 0.35, THRONE_FLOOR_Y, z0 + 0.7, z1 - 0.7)
    yield from ashlar_wall(
        (-7.6, z0 + 0.7), (-7.6, z1 - 0.7), 3.4, PALAS_EAVE_Y - 0.2, 0.85, 0.85, course_h=0.72,
        role='limestone', openings=[(4.5, 7.8, 10.6, 14.8)], stringcourse_ys=(15.8,), string_role='trim',
    )
    # Grand 9-step White Carrara Marble Royal Throne Dais ascending into the West Byzantine Apse!
    for st in range(9):
        sx = -13.6 - st * 0.42
        sy = THRONE_FLOOR_Y + (st + 1) * 0.24
        yield 'marble', box(sx - 0.44, sx, THRONE_FLOOR_Y, sy, -2.6, 2.6)
    # Gilded Byzantine Throne Canopy & Apse Half-Dome at West end (x = THRONE_APSE_X = -17.4)
    yield 'gold', box(THRONE_APSE_X - 0.9, THRONE_APSE_X + 0.3, THRONE_FLOOR_Y + 2.16, THRONE_FLOOR_Y + 4.4, -1.25, 1.25)
    for tier in range(6):
        th0 = (tier / 6.0) * (pi * 0.48)
        th1 = ((tier + 1) / 6.0) * (pi * 0.48)
        r0, r1 = 3.2 * cos(th0), max(0.25, 3.2 * cos(th1))
        y0_a, y1_a = 17.0 + 3.4 * sin(th0), 17.0 + 3.4 * sin(th1)
        for i in range(8):
            a0 = -pi * 0.5 + i * pi / 8.0
            a1 = -pi * 0.5 + (i + 1) * pi / 8.0
            ca0, sa0, ca1, sa1 = cos(a0), sin(a0), cos(a1), sin(a1)
            yield 'gold', tapered_quad_prism(
                (THRONE_APSE_X - r0 * ca0, r0 * sa0), (THRONE_APSE_X - r0 * ca1, r0 * sa1),
                (THRONE_APSE_X - (r0 + 0.28) * ca1, (r0 + 0.28) * sa1), (THRONE_APSE_X - (r0 + 0.28) * ca0, (r0 + 0.28) * sa0),
                (THRONE_APSE_X - r1 * ca0, r1 * sa0), (THRONE_APSE_X - r1 * ca1, r1 * sa1),
                (THRONE_APSE_X - (r1 + 0.28) * ca1, (r1 + 0.28) * sa1), (THRONE_APSE_X - (r1 + 0.28) * ca0, (r1 + 0.28) * sa0),
                y0_a, y1_a + 0.04,
            )
    # Double-tier porphyry/marble Romanesque Colonnade Galleries flanking North & South of the Throne Hall!
    for sz_g in (-4.1, 4.1):
        # Upper gallery deck (y = 15.4)
        za_g, zb_g = (z0 + 0.7, sz_g + 0.4) if sz_g < 0 else (sz_g - 0.4, z1 - 0.7)
        yield 'trim', box(THRONE_X0 + 1.2, THRONE_X1, 15.1, 15.5, za_g, zb_g)
        for k in range(4):
            cx_c = -16.0 + k * 2.4
            # Lower porphyry column + upper marble gallery column
            yield 'brick', cylinder_y(0.24, THRONE_FLOOR_Y, 14.3, cx_c, sz_g, sections=10)
            yield 'marble', cylinder_y(0.20, 15.5, 19.2, cx_c, sz_g, sections=10)
            if k < 3:
                yield from transform_parts(
                    pointed_arch_ring(2.2, 0.85, 0.44, 0.26, n_voussoirs=7, role='trim', key_role='gold', pointed=False),
                    tx=cx_c + 1.2, ty=14.3, tz=sz_g,
                )
                yield from transform_parts(
                    pointed_arch_ring(2.2, 0.85, 0.38, 0.24, n_voussoirs=7, role='gold', key_role='gold', pointed=False),
                    tx=cx_c + 1.2, ty=19.2, tz=sz_g,
                )
    # Barrel-vaulted gilded Throne Hall ceiling + Suspended Circular Byzantine Crown Chandelier!
    yield from transform_parts(
        barrel_vault(10.6, 8.2, 2.2, 0.32, bays=4, n_voussoirs=9, pointed=False, role='vault', rib_role='gold', key_role='gold'),
        angle=-pi * 0.5, tx=THRONE_X0 + 0.2, ty=19.6, tz=0.0,
    )
    # Circular gilded crown chandelier suspended by iron chain at (-12.4, 15.2, 0.0)
    yield 'iron', cylinder_y(0.06, 15.8, 21.4, -12.4, 0.0, sections=8)
    for k in range(12):
        a0, a1 = k * tau / 12.0, (k + 1) * tau / 12.0
        ca0, sa0, ca1, sa1 = cos(a0), sin(a0), cos(a1), sin(a1)
        yield 'gold', prism_quad(
            (-12.4 + 1.85 * ca0, 1.85 * sa0), (-12.4 + 1.85 * ca1, 1.85 * sa1),
            (-12.4 + 2.15 * ca1, 2.15 * sa1), (-12.4 + 2.15 * ca0, 2.15 * sa0),
            15.1, 15.75,
        )

    # *** SINGERS' HALL (`Sängersaal`, East upper floor: x in [-7.2, 1.8], y = 15.8 .. 21.6) ***
    yield 'flagstone', box(-7.2, 1.8, 10.3, 10.65, z0 + 0.7, z1 - 0.7)  # King's Apartments floor
    yield 'oak', box(-7.2, 1.8, 15.5, 15.85, z0 + 0.7, z1 - 0.7)        # Singers' Hall oak floor
    # Minstrel stage arcade (`Sängerlaube`) at East end of Singers' Hall + coffered timber roof trusses!
    for k in range(4):
        cz_s = -3.6 + k * 2.4
        yield 'marble', cylinder_y(0.20, 15.85, 19.6, -0.2, cz_s, sections=10)
    for tx_b in (-6.0, -4.0, -2.0, 0.0):
        yield 'timber', box(tx_b - 0.18, tx_b + 0.18, 20.6, 21.2, z0 + 0.9, z1 - 0.9)

    # --- 3. Twin Soaring Cylindrical Spire Towers (`North Tower` 36.8m & `South Tower` 39.8m) + West Turret + Bartizans! ---
    for cx, cz, r, top_y, sp_h in (NORTH_TOWER, SOUTH_TOWER, WEST_TURRET):
        yield from round_tower(
            cx, cz, r + 0.35, r, -2.5, top_y, wall_t=0.82, segs=18, course_h=0.68,
            role='limestone',
            openings=[(k * tau / 6.0 - 0.14, k * tau / 6.0 + 0.14, top_y - 3.6, top_y - 1.2) for k in range(6)],
            stringcourse_ys=(10.6, 18.2, top_y - 4.2, top_y - 0.5), string_role='trim',
        )
        # Corbeled overhanging stone watch gallery ring beneath the soaring conical witch-hat spire
        yield from round_tower_crown(
            cx, cz, r, top_y, segs=18, corbel_proj=0.45, breast_h=0.55, merlon_h=0.25,
            parapet_t=0.35, role='trim', cap_role='trim', corbel_role='corbel',
            machicolation=True, deck_role='flagstone', deck_r_inner=0.35,
        )
        # Steep needle-sharp dark-blue Bavarian slate conical spire with bell-cast flare & golden finial!
        yield from conical_spire(
            cx, cz, r + 0.65, top_y + 0.7, sp_h, segs=18, tiers=10,
            role='slate', trim_role='gold', finial_h=2.1, bell_flare=0.18,
        )
        # Helical stone stair inside North & South spire towers
        yield from spiral_stair(
            cx, cz, 0.38, r - 0.92, 3.4, top_y - 0.4, n_steps=64,
            turns=3.8, role='stair', newel_role='trim',
        )

    # Four overhanging fairytale corner bartizan turrets (`échauguettes`) on the Palas corners!
    for bx, bz in ((x0 - 0.2, z0 - 0.2), (x0 - 0.2, z1 + 0.2), (x1 + 0.2, z0 - 0.2), (x1 + 0.2, z1 + 0.2)):
        yield from bartizan_turret(
            bx, bz, y_corbel=19.2, body_h=4.0, radius=1.25, spire_h=4.4,
            segs=12, role='limestone', corbel_role='corbel', roof_role='slate', trim_role='gold',
        )


def members(**_options):
    """Yield `(role, trimesh.Trimesh)` pairs for Schloss Neuschwanstein."""
    yield from _alpine_crag()
    yield from _red_brick_gatehouse_and_courtyards()
    yield from _palas_and_soaring_towers()
