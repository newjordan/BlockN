"""Monumental architectural geometry for Burghausen Castle (`Burg zu Burghausen`, Bavaria).

Pure-Python watertight (`is_volume == True`) trimesh generator in Y-up metres:
- Elongated narrow fortified Alpine gravel/tuff ridge flanked by emerald Wöhrsee Lake (South)
  and the Salzach River (North) — the world's longest linear ridge-castle complex
- Three sequential rock-cut dry moats crossed by timber drawbridges & vaulted stone gatehouses
  (`Georgstor`, `Stephanstor`, and the `Hauptburg` Inner Gate)
- Outer & Inner Baileys with continuous crenellated tuff curtains, cantilevered timber wall-walk
  hoardings (`Wehrgang`), vaulted Bavarian Armoury (`Zeughaus`), massive cylindrical Powder/Torture
  Tower (`Folterturm`) & Gothic St. Hedwig Chapel
- Monumental West Acropolis (`Hauptburg`): 4-storey Ducal Palas with Bavarian crow-stepped gables
  (`Treppengiebel`), columned rib-vaulted Knights' Hall (`Rittersaal`), Inner St. Elizabeth Chapel,
  helical ducal stair turret & battered West Prow Artillery Bastion
"""
from __future__ import annotations

from math import cos, hypot, pi, sin, tau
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

# Canonical dimensions exported for tests & plates
# Linear ridge runs East (+X = Outer Approach) to West (-X = Hauptburg Ducal Palas & West Bastion)
PALAS_X0, PALAS_X1 = -32.5, -18.5
PALAS_Z0, PALAS_Z1 = -5.6, 5.6
PALAS_EAVE_Y = 17.6
PALAS_RIDGE_Y = 23.4

# Three sequential cross-ridge dry moats spanned by drawbridges at z = 0.0
MOAT_BRIDGES = [
    (-13.8, -9.2, 2.2),   # Inner Hauptburg Moat Bridge #1
    (  8.8, 13.4, 1.2),   # Middle Stephanstor Moat Bridge #2
    ( 30.8, 35.4, 0.2),   # Outer Georgstor Approach Bridge #3
]

# Massive Cylindrical Powder / Torture Tower (Folterturm) anchoring the Middle Bailey
TORTURE_TOWER_CX, TORTURE_TOWER_CZ = 20.5, -8.4
TORTURE_TOWER_TOP_Y = 18.8

HEDWIG_X0, HEDWIG_X1 = -5.5, 4.5
HEDWIG_Z0, HEDWIG_Z1 = 3.2, 7.6


def _bavarian_terracotta_gable_roof(
    x0: float, x1: float, z0: float, z1: float, y_eave: float, ridge_h: float, *,
    crow_stepped: bool = False, role: str = 'terracotta', gable_role: str = 'tuff',
    trim_role: str = 'coping', overhang: float = 0.44,
):
    """Steep Bavarian terracotta tiled gabled roof with optional crow-stepped stone gables (`Treppengiebel`)."""
    xa, xb = x0 - overhang, x1 + overhang
    za, zb = z0 - overhang, z1 + overhang
    midz = 0.5 * (za + zb)
    hz = 0.5 * (zb - za)
    tiers = 8
    for t in range(tiers):
        f0, f1 = t / tiers, (t + 1) / tiers
        y0, y1 = y_eave + f0 * ridge_h, y_eave + f1 * ridge_h + 0.05
        dz0, dz1 = max(0.10, hz * (1.0 - f0)), max(0.06, hz * (1.0 - f1))
        yield role, tapered_quad_prism(
            (xa, midz - dz0), (xb, midz - dz0), (xb, midz + dz0), (xa, midz + dz0),
            (xa, midz - dz1), (xb, midz - dz1), (xb, midz + dz1), (xa, midz + dz1),
            y0, y1,
        )
    # Stone gable end walls (stepped `Treppengiebel` parapet rising proud above roof tiles when crow_stepped=True!)
    for gx in (x0 + 0.04, x1 - 0.60):
        n_steps = 7 if crow_stepped else (tiers - 1)
        for s in range(n_steps):
            f0, f1 = s / n_steps, (s + 1) / n_steps
            y0 = y_eave + f0 * ridge_h
            y1 = y_eave + f1 * ridge_h + (0.68 if crow_stepped else 0.0)
            dz = max(0.35, (0.5 * (z1 - z0)) * (1.0 - f0 * 0.90))
            if crow_stepped:
                yield gable_role, box(gx - 0.04, gx + 0.60, y0, y1, midz - dz, midz + dz)
                yield trim_role, box(gx - 0.08, gx + 0.64, y1, y1 + 0.16, midz - dz - 0.05, midz + dz + 0.05)
            else:
                dz1 = max(0.15, (0.5 * (z1 - z0)) * (1.0 - f1 * 0.90))
                yield gable_role, tapered_quad_prism(
                    (gx, midz - dz), (gx + 0.56, midz - dz), (gx + 0.56, midz + dz), (gx, midz + dz),
                    (gx, midz - dz1), (gx + 0.56, midz - dz1), (gx + 0.56, midz + dz1), (gx, midz + dz1),
                    y0, y1,
                )
    yield trim_role, box(xa, xb, y_eave + ridge_h - 0.04, y_eave + ridge_h + 0.24, midz - 0.16, midz + 0.16)


def _salzach_ridge_woehrsee_and_moats():
    """Elongated Alpine ridge flanked by Wöhrsee Lake (South) and Salzach River (North),
    carved by three deep transverse rock-cut dry moats!"""
    # Deep emerald Wöhrsee Lake (South, z < -11.5) & swift Salzach River (North, z > +11.5)
    yield 'water', box(-46.0, 44.0, -7.8, -6.2, -23.0, -11.5)
    yield 'water', box(-46.0, 44.0, -7.8, -6.2, 11.5, 23.0)
    # Green wooded Alpine ridge slopes plunging down into both waters
    yield 'earth', tapered_quad_prism(
        (-45.0, -15.5), (43.0, -15.5), (43.0, 15.5), (-45.0, 15.5),
        (-42.0, -11.2), (41.0, -11.2), (41.0, 11.2), (-42.0, 11.2),
        -7.4, -3.4,
    )

    # Four discrete elevated ridge-terrace blocks separated by the three deep transverse dry moats!
    # 1. Hauptburg Summit Ridge (West: x = -40.5 .. -13.6, y = -3.6 .. +2.2)
    yield 'bedrock', tapered_quad_prism(
        (-40.5, -10.8), (-13.4, -10.2), (-13.4, 10.2), (-40.5, 10.8),
        (-38.5, -8.8), (-13.6, -8.4), (-13.6, 8.4), (-38.5, 8.8),
        -3.6, 2.2,
    )
    # 2. Inner Ducal Bailey Ridge (Center-West: x = -9.4 .. +9.0, y = -3.6 .. +1.2)
    yield 'bedrock', tapered_quad_prism(
        (-9.4, -10.2), (9.0, -10.2), (9.0, 10.2), (-9.4, 10.2),
        (-9.2, -8.4), (8.8, -8.4), (8.8, 8.4), (-9.2, 8.4),
        -3.6, 1.2,
    )
    # 3. Outer Bailey Ridge (Center-East: x = +13.2 .. +31.0, y = -3.6 .. +0.2)
    yield 'bedrock', tapered_quad_prism(
        (13.2, -10.2), (31.0, -10.2), (31.0, 10.2), (13.2, 10.2),
        (13.4, -8.4), (30.8, -8.4), (30.8, 8.4), (13.4, 8.4),
        -3.6, 0.2,
    )
    # 4. Eastern Approach Escarpment (x = +35.2 .. +41.5, y = -3.6 .. +0.2)
    yield 'bedrock', tapered_quad_prism(
        (35.2, -9.8), (41.5, -9.8), (41.5, 9.8), (35.2, 9.8),
        (35.4, -7.4), (40.5, -7.4), (40.5, 7.4), (35.4, 7.4),
        -3.6, 0.2,
    )
    yield 'flagstone', box(35.6, 40.2, 0.2, 0.42, -3.2, 3.2)


def _hauptburg_ducal_palas_and_west_bastion():
    """West Acropolis (`Hauptburg`): 4-storey Ducal Palas with crow-stepped Bavarian gables,
    columned rib-vaulted Knights' Hall, St. Elizabeth Chapel, helical stair & West Artillery Bastion."""
    y_base = 2.2
    x0, x1, z0, z1 = PALAS_X0, PALAS_X1, PALAS_Z0, PALAS_Z1

    # Raised Hauptburg courtyard flagstones (east of Palas: x = -18.5 .. -13.6)
    yield 'flagstone', box(-18.5, -13.8, y_base - 0.04, y_base + 0.16, -7.2, 7.2)

    # --- 1. Massive 4-Storey Ducal Palas (`Palas`, x in [-32.5, -18.5], z in [-5.6, 5.6], y = 2.2 .. 17.6) ---
    p_ops = []
    for wy0, wy1 in ((y_base + 4.8, y_base + 7.2), (y_base + 9.2, y_base + 11.8), (y_base + 12.8, y_base + 14.8)):
        for k in range(4):
            sa = 1.6 + k * 3.1
            p_ops.append((sa, sa + 1.65, wy0, wy1))
    # South (Wöhrsee) & North (Salzach) Palas facades
    yield from ashlar_wall(
        (x0, z0), (x1, z0), y_base, PALAS_EAVE_Y, 1.35, 1.15, course_h=0.58, block_len=1.45,
        role='tuff', quoin_ends=True, quoin_role='trim', openings=p_ops,
        stringcourse_ys=(y_base + 4.4, y_base + 8.8, y_base + 12.6, PALAS_EAVE_Y - 0.25), string_role='trim',
    )
    yield from ashlar_wall(
        (x1, z1), (x0, z1), y_base, PALAS_EAVE_Y, 1.35, 1.15, course_h=0.58, block_len=1.45,
        role='tuff', quoin_ends=True, quoin_role='trim', openings=p_ops,
        stringcourse_ys=(y_base + 4.4, y_base + 8.8, y_base + 12.6, PALAS_EAVE_Y - 0.25), string_role='trim',
    )
    # East Courtyard Gable Wall (with Gothic pointed entrance portal) & West Cliff Gable Wall
    e_ops = [(4.2, 7.0, y_base, y_base + 3.8), (4.4, 6.8, y_base + 9.2, y_base + 12.0)]
    yield from ashlar_wall(
        (x1, z0), (x1, z1), y_base, PALAS_EAVE_Y, 1.25, 1.10, course_h=0.58, block_len=1.40,
        role='tuff', quoin_ends=True, quoin_role='trim', openings=e_ops,
        stringcourse_ys=(y_base + 4.4, y_base + 8.8, PALAS_EAVE_Y - 0.25), string_role='trim',
    )
    yield from ashlar_wall(
        (x0, z1), (x0, z0), y_base, PALAS_EAVE_Y, 1.45, 1.25, course_h=0.58, block_len=1.40,
        role='tuff', quoin_ends=True, quoin_role='trim', openings=[(4.4, 6.8, y_base + 9.2, y_base + 12.0)],
        stringcourse_ys=(y_base + 4.4, y_base + 8.8, PALAS_EAVE_Y - 0.25), string_role='trim',
    )
    yield from transform_parts(
        pointed_arch_ring(2.8, 1.65, 1.35, 0.36, n_voussoirs=9, role='trim', key_role='keystone', pointed=True),
        angle=pi * 0.5, tx=x1, ty=y_base + 2.2, tz=0.0,
    )

    # Iconic Bavarian Steep Terracotta Roof with Crow-Stepped Gables (`Treppengiebel`)!
    yield from _bavarian_terracotta_gable_roof(
        x0, x1, z0, z1, PALAS_EAVE_Y, PALAS_RIDGE_Y - PALAS_EAVE_Y,
        crow_stepped=True, role='terracotta', gable_role='tuff', trim_role='coping',
    )

    # --- 2. Authentic Vaulted Palas Interiors: Columned Rib-Vaulted Knights' Hall (`Rittersaal`) & Treasury ---
    yield 'flagstone', box(x0 + 0.6, x1 - 0.6, y_base - 0.02, y_base + 0.22, z0 + 0.6, z1 - 0.6)
    yield 'flagstone', box(x0 + 0.6, x1 - 0.6, y_base + 4.2, y_base + 4.55, z0 + 0.6, z1 - 0.6)
    yield 'oak', box(x0 + 0.6, x1 - 0.6, y_base + 8.6, y_base + 8.95, z0 + 0.6, z1 - 0.6)
    yield 'oak', box(x0 + 0.6, x1 - 0.6, y_base + 12.4, y_base + 12.75, z0 + 0.6, z1 - 0.6)
    # Central row of cylindrical marble/limestone columns supporting the 6-bay rib-vaulted Knights' Hall (y = 2.4 .. 6.6)
    for cx_col in (-28.8, -25.5, -22.2):
        yield 'trim', cylinder_y(0.36, y_base + 0.2, y_base + 4.2, cx_col, 0.0, sections=12)
        yield 'trim', cylinder_y(0.32, y_base + 4.55, y_base + 8.6, cx_col, 0.0, sections=12)
    for kx in (-30.0, -25.5, -21.0):
        for kz in (-2.4, 2.4):
            # Ground-floor vaulted ducal treasury + second-floor Knights' Hall Gothic rib vaults!
            yield from transform_parts(
                rib_vault_bay(4.3, 4.6, y_base + 2.0, 2.0, role='vault', rib_role='rib', boss_role='keystone'),
                tx=kx, ty=0.0, tz=kz,
            )
            yield from transform_parts(
                rib_vault_bay(4.3, 4.6, y_base + 6.4, 2.0, role='vault', rib_role='rib', boss_role='keystone'),
                tx=kx, ty=0.0, tz=kz,
            )

    # Projecting Cylindrical Ducal Stair Turret (`Treppenturm`) on East Courtyard face of Palas (-18.2, 5.2)
    yield from round_tower(
        -18.2, 5.4, 2.45, 2.35, y_base, PALAS_EAVE_Y + 3.2, wall_t=0.58, segs=16, course_h=0.58,
        role='tuff', stringcourse_ys=(y_base + 6.2, y_base + 12.4, PALAS_EAVE_Y + 2.6), string_role='trim',
    )
    yield from spiral_stair(
        -18.2, 5.4, 0.34, 1.72, y_base + 0.2, PALAS_EAVE_Y + 2.6, n_steps=56,
        turns=3.4, role='stair', newel_role='trim',
    )
    yield from conical_spire(-18.2, 5.4, 2.65, PALAS_EAVE_Y + 3.2, 5.8, segs=16, tiers=7, role='terracotta', trim_role='gold', finial_h=1.4, bell_flare=0.14)

    # --- 3. Massive Battered West Prow Artillery Bastion (`Kanonenbastion`, cx=-36.8, cz=0.0) ---
    yield from round_tower(
        -36.8, 0.0, 6.2, 5.2, -3.4, 12.6, wall_t=1.85, segs=20, course_h=0.62,
        role='tuff', band_role='trim', band_every=6,
        openings=[(pi + k * 0.55 - 0.12, pi + k * 0.55 + 0.12, 6.4, 8.6) for k in (-1, 0, 1)],
        stringcourse_ys=(4.8, 11.8), string_role='trim',
    )
    yield from round_tower_crown(
        -36.8, 0.0, 5.2, 12.6, segs=20, machicolation=True,
        role='tuff', cap_role='coping', corbel_role='corbel', deck_role='flagstone',
    )
    # Hauptburg perimeter curtains enclosing the West Acropolis + Inner Gatehouse at x = -14.2
    for p0, p1 in (
        ((-36.0, -7.8), (-14.2, -7.8)),
        ((-14.2, 7.8), (-36.0, 7.8)),
    ):
        yield from ashlar_wall(p0, p1, 0.0, 11.4, 1.85, 1.50, course_h=0.62, role='tuff', stringcourse_ys=(10.6,), string_role='trim')
        yield from wall_walk_paving(p0, p1, 11.4, 1.50, role='flagstone')
        yield from crenellated_parapet(p0, p1, 11.4, 1.50, role='tuff', cap_role='coping', inner_parapet=True)


def _linear_baileys_chapel_gatehouses_and_bridges():
    """Two sequential fortified ridge baileys, three vaulted gatehouses with portcullises & drawbridges,
    covered timber wall-walk hoardings (`Wehrgang`), St. Hedwig Gothic Chapel, Armoury & Torture Tower."""
    # --- 1. Three Vaulted Gatehouse Towers straddling the 3 Cross-Ridge Moat Defenses! ---
    # (gate_x, y_base, height, has_portcullis)
    gatehouses = [
        (-14.6, 2.2, 14.2, True),   # Hauptburg Inner Gatehouse
        (  7.8, 1.2, 13.6, True),   # Stephanstor Middle Gatehouse
        ( 29.8, 0.2, 13.2, True),   # Georgstor Outer Gatehouse
    ]
    for gx, gy, gh, has_port in gatehouses:
        gx0, gx1 = gx - 2.2, gx + 1.8
        gz0, gz1 = -3.4, 3.4
        g_ops = [(1.7, 5.1, gy, gy + 4.2), (2.4, 4.4, gy + 6.8, gy + 9.2)]
        yield from ashlar_wall((gx1, gz0), (gx1, gz1), gy - 2.0, gy + gh, 0.95, 0.90, course_h=0.60, block_len=1.35, role='tuff', quoin_ends=True, quoin_role='trim', openings=g_ops, stringcourse_ys=(gy + 5.8, gy + gh - 0.3), string_role='trim')
        yield from ashlar_wall((gx0, gz1), (gx0, gz0), gy - 2.0, gy + gh, 0.95, 0.90, course_h=0.60, block_len=1.35, role='tuff', quoin_ends=True, quoin_role='trim', openings=g_ops, stringcourse_ys=(gy + 5.8, gy + gh - 0.3), string_role='trim')
        yield from ashlar_wall((gx0, gz0), (gx1, gz0), gy - 2.0, gy + gh, 0.90, 0.85, course_h=0.60, role='tuff')
        yield from ashlar_wall((gx1, gz1), (gx0, gz1), gy - 2.0, gy + gh, 0.90, 0.85, course_h=0.60, role='tuff')
        # Vaulted arched gate passage & iron portcullis grate
        yield from transform_parts(
            pointed_arch_ring(3.4, 1.7, 1.15, 0.38, n_voussoirs=9, role='trim', key_role='keystone', pointed=True),
            angle=pi * 0.5, tx=gx1, ty=gy + 2.55, tz=0.0,
        )
        yield from transform_parts(
            barrel_vault(3.8, 3.3, 1.65, 0.28, bays=2, n_voussoirs=9, pointed=True, role='vault', rib_role='rib', key_role='keystone'),
            angle=-pi * 0.5, tx=gx0 + 0.1, ty=gy + 2.55, tz=0.0,
        )
        if has_port:
            yield from transform_parts(
                portcullis_grate(3.1, 3.2, n_bars=5, n_rails=4, role='iron'),
                angle=pi * 0.5, tx=gx1 - 0.45, ty=gy + 0.8, tz=0.0,
            )
        # Cross-ridge shielding curtain walls flanking the Gatehouse north & south to z = ±7.8
        yield from ashlar_wall((gx + 0.8, -7.8), (gx + 0.8, gz0), gy - 2.5, gy + 8.6, 1.65, 1.40, course_h=0.62, role='tuff')
        yield from ashlar_wall((gx + 0.8, gz1), (gx + 0.8, 7.8), gy - 2.5, gy + 8.6, 1.65, 1.40, course_h=0.62, role='tuff')
        yield from crenellated_parapet((gx + 0.8, -7.8), (gx + 0.8, gz0), gy + 8.6, 1.40, role='tuff', cap_role='coping')
        yield from crenellated_parapet((gx + 0.8, gz1), (gx + 0.8, 7.8), gy + 8.6, 1.40, role='tuff', cap_role='coping')
        # Steep terracotta hipped/gabled Bavarian gatehouse roof
        yield from _bavarian_terracotta_gable_roof(gx0, gx1, gz0, gz1, gy + gh, 3.8, crow_stepped=False, role='terracotta', gable_role='tuff')

    # --- 2. Three Timber Drawbridges Spanning the 3 Rock-Cut Cross-Ridge Dry Moats! ---
    for bx0, bx1, by in MOAT_BRIDGES:
        n_p = 10
        dx_p = (bx1 - bx0) / n_p
        for i in range(n_p):
            px = bx0 + i * dx_p
            yield 'oak', box(px + 0.02, px + dx_p - 0.02, by - 0.14, by + 0.10, -1.65, 1.65)
        for zs in (-1.62, 1.44):
            yield 'timber', box(bx0, bx1, by - 0.40, by - 0.14, zs, zs + 0.18)
            yield 'timber', box(bx0, bx1, by + 0.92, by + 1.08, zs, zs + 0.16)
            for px_p in (bx0 + 0.4, 0.5 * (bx0 + bx1), bx1 - 0.4):
                yield 'timber', box(px_p - 0.09, px_p + 0.09, by + 0.10, by + 1.02, zs, zs + 0.16)
        # Central tuff masonry pier rooted in the dry moat floor
        midx = 0.5 * (bx0 + bx1)
        yield 'tuff', tapered_quad_prism(
            (midx - 0.55, -1.9), (midx + 0.55, -1.9), (midx + 0.55, 1.9), (midx - 0.55, 1.9),
            (midx - 0.42, -1.7), (midx + 0.42, -1.7), (midx + 0.42, 1.7), (midx - 0.42, 1.7),
            -3.6, by - 0.40,
        )

    # --- 3. Flanking Linear Ridge Curtain Walls & Covered Bavarian Timber Hoardings (`Wehrgang`)! ---
    bailey_spans = [
        (-9.0, 8.2, 1.2, 8.6),    # Inner Ducal Bailey (bailey 2)
        (13.6, 30.2, 0.2, 8.0),   # Outer Bailey (bailey 3)
    ]
    for sx0, sx1, sy, sh in bailey_spans:
        # Bailey cobblestone courtyard paving (raised +0.12m above bedrock to avoid Z-fighting)
        for ix in range(int(sx0) + 1, int(sx1) - 1, 4):
            yield 'flagstone', box(ix, min(sx1 - 0.4, ix + 3.92), sy - 0.02, sy + 0.14, -6.8, 6.8)
        # South (Wöhrsee) & North (Salzach) perimeter curtains with iconic Bavarian covered wooden Wehrgang hoardings!
        for p0, p1 in (((sx0, -7.8), (sx1, -7.8)), ((sx1, 7.8), (sx0, 7.8))):
            yield from ashlar_wall(p0, p1, sy - 2.2, sy + sh, 1.75, 1.40, course_h=0.62, block_len=1.60, role='tuff', stringcourse_ys=(sy + sh - 0.6,), string_role='trim')
            yield from wall_walk_paving(p0, p1, sy + sh, 1.40, role='flagstone')
            yield from timber_hoarding(p0, p1, sy + sh, 1.40, proj=0.85, height=2.15, bay_w=2.1, timber_role='timber', plank_role='oak', roof_role='terracotta')

    # --- 4. Gothic St. Hedwig's Chapel (Inner Ducal Bailey North wing: x in [-5.5, 4.5], z in [3.2, 7.6]) ---
    hx0, hx1, hz0, hz1 = HEDWIG_X0, HEDWIG_X1, HEDWIG_Z0, HEDWIG_Z1
    hy = 1.2
    h_top = hy + 9.2
    h_ops = [(1.8 + k * 2.8, 2.9 + k * 2.8, hy + 2.4, hy + 6.8) for k in range(3)]
    yield from ashlar_wall((hx1, hz0), (hx0, hz0), hy, h_top, 0.85, 0.80, course_h=0.58, role='tuff', openings=h_ops, stringcourse_ys=(hy + 2.2, h_top - 0.2), string_role='trim')
    yield from ashlar_wall((hx0, hz0), (hx0, hz1), hy, h_top, 0.85, 0.80, course_h=0.58, role='tuff', openings=[(1.2, 3.2, hy, hy + 3.4)])
    yield from ashlar_wall((hx1, hz1), (hx1, hz0), hy, h_top, 0.85, 0.80, course_h=0.58, role='tuff')
    # Soaring Quadripartite Gothic Rib Vaults inside St. Hedwig Chapel!
    for k in range(3):
        yield from transform_parts(
            rib_vault_bay(3.1, 3.8, hy + 5.2, 2.8, role='vault', rib_role='rib', boss_role='keystone'),
            tx=hx0 + 1.65 + k * 3.2, ty=0.0, tz=0.5 * (hz0 + hz1),
        )
    yield from _bavarian_terracotta_gable_roof(hx0, hx1, hz0, hz1, h_top, 3.4, crow_stepped=False, role='terracotta', gable_role='tuff')
    # Copper-clad Bavarian bell flèche rising from Chapel ridge
    yield from conical_spire(0.5 * (hx0 + hx1), 0.5 * (hz0 + hz1), 0.78, h_top + 3.1, 4.2, segs=10, tiers=5, role='copper', trim_role='gold', finial_h=1.1)

    # --- 5. Massive Cylindrical Powder / Torture Tower (`Folterturm`, South edge of Outer Bailey) ---
    tx, tz = TORTURE_TOWER_CX, TORTURE_TOWER_CZ
    yield from round_tower(
        tx, tz, 4.6, 4.15, -2.8, TORTURE_TOWER_TOP_Y, wall_t=1.45, segs=18, course_h=0.60,
        role='tuff', band_role='trim', band_every=6,
        openings=[(k * tau / 5.0 - 0.10, k * tau / 5.0 + 0.10, 12.2, 14.4) for k in range(5)],
        stringcourse_ys=(7.2, 14.8, TORTURE_TOWER_TOP_Y - 0.7), string_role='trim',
    )
    yield from round_tower_crown(
        tx, tz, 4.15, TORTURE_TOWER_TOP_Y, segs=18, machicolation=True,
        role='tuff', cap_role='coping', corbel_role='corbel', deck_role='flagstone',
    )
    yield from conical_spire(
        tx, tz, 4.55, TORTURE_TOWER_TOP_Y + 2.0, 6.4,
        segs=18, tiers=8, role='terracotta', trim_role='gold', finial_h=1.5, bell_flare=0.14,
    )

    # --- 6. Vaulted Bavarian Armoury (`Zeughaus`, Outer Bailey North wing: x in [15.5, 27.5], z in [3.2, 7.6]) ---
    yield from ashlar_wall((27.5, 3.2), (15.5, 3.2), 0.2, 8.2, 0.85, 0.80, course_h=0.60, role='tuff', openings=[(2.0, 4.4, 0.2, 3.2), (7.2, 9.6, 0.2, 3.2), (2.2, 4.2, 4.6, 6.8), (7.4, 9.4, 4.6, 6.8)], stringcourse_ys=(4.2, 8.0), string_role='trim')
    yield from ashlar_wall((15.5, 3.2), (15.5, 7.6), 0.2, 8.2, 0.85, 0.80, course_h=0.60, role='tuff')
    yield from ashlar_wall((27.5, 7.6), (27.5, 3.2), 0.2, 8.2, 0.85, 0.80, course_h=0.60, role='tuff')
    for k in range(3):
        yield from transform_parts(
            barrel_vault(3.8, 3.6, 1.8, 0.26, bays=2, n_voussoirs=9, pointed=False, role='vault', rib_role='rib', key_role='keystone'),
            tx=17.5 + k * 3.9, ty=2.4, tz=3.6,
        )
    yield from _bavarian_terracotta_gable_roof(15.5, 27.5, 3.2, 7.6, 8.2, 3.2, crow_stepped=True, role='terracotta', gable_role='tuff')


def members(**_options):
    """Yield `(role, trimesh.Trimesh)` pairs for Burghausen Castle (`Burg zu Burghausen`)."""
    yield from _salzach_ridge_woehrsee_and_moats()
    yield from _hauptburg_ducal_palas_and_west_bastion()
    yield from _linear_baileys_chapel_gatehouses_and_bridges()
