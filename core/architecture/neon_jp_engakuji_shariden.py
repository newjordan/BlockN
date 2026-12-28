"""Engaku-ji Shariden — National Treasure Pure Kamakura Zenshūyō Reliquary Hall (Kamakura, c. 1285 CE).

Features Japan's oldest and purest surviving National Treasure `Zenshuyo` (Zen-
style) Buddha-relic hall: elevated stone `kidan` podium with front granite
steps, dense continuous `tsumegumi` intercolumnar 3-tier bracket frieze atop
continuous `daiwa` architrave plates, arched Zen `katomado` cusped windows and
`san-karado` paneled double doors, sweeping steeply-curved double `kokera-buki`
wood-shingle roofs (`mokoshi` skirt + soaring upper `irimoya` crown), interior
golden `Shari-to` relic stupa altar, and curved `ebi-koryo` ("shrimp-beam")
aisle tie-beams.
"""
from __future__ import annotations

import math
import numpy as np

from .neon_jp_kigumi import (
    block,
    cylinder_y,
    ensure_outward,
    extrude_xy,
    extrude_zy,
    irimoya_upper_gable,
    katomado_bay,
    mitesaki_bracket,
    solid,
    sori_roof,
    taper_cylinder_y,
)

# Signature Kamakura Zenshuyo Curved Ebi-koryo ("Shrimp-Beam") + Daiwa + Tsumegumi Bracket Station
EBI_KORYO_STATION = (0.0, 5.25, -3.65)

Y_PODIUM = 1.15
Y_MOKOSHI = 4.65
Y_EAVE = 7.45


def _ebi_koryo_shrimp_beam_joinery(sx: float, sy: float, sz: float):
    """Explicit interlocking Kamakura Zenshuyo Ebi-koryo ("Shrimp-Beam") Aisle Tie-Beam Joint:
    outer mokoshi pillar capital (stilt) + inner main-nave pillar (hashira) + continuous Zen
    daiwa architrave collar (keta) + S-curved cambered ebi-koryo shrimp-beam (kanawa_a)
    rising dynamically from outer aisle pillar into inner nave pillar + tapered kusabi wedges +
    vertical hardwood shachi-sen lock-pin + daito & hijiki tsumegumi bracket crown (masu, hijiki)!
    """
    z_out = sz - 1.15
    z_in = sz + 0.55

    # 1. Outer mokoshi aisle pillar stub & inner main-nave sanctuary column stub (x = 0)
    yield "stilt", taper_cylinder_y(sx, z_out, sy - 1.55, sy - 0.15, 0.175, 0.155, sections=14)
    yield "hashira", taper_cylinder_y(sx, z_in, sy - 1.55, sy + 1.35, 0.22, 0.195, sections=16)

    # 2. Continuous Zen Daiwa architrave collar plate (keta) capping the outer aisle column
    yield "keta", block(sx - 0.85, sx + 0.85, sy - 0.22, sy + 0.02, z_out - 0.17, z_out + 0.17)

    # 3. Iconic S-Curved Kamakura Zenshuyo Ebi-koryo ("Shrimp-Beam", role kanawa_a) bridging outer -> inner pillar!
    n = 12
    top_pts, bot_pts = [], []
    for k in range(n + 1):
        t = k / n  # 0 at outer pillar (z_out), 1 at inner pillar (z_in)
        z = z_out - 0.22 + (z_in - z_out + 0.52) * t
        # Graceful S-curve rise characteristic of Kamakura Zen shrimp-beams!
        s_rise = 0.82 * (0.5 - 0.5 * math.cos(math.pi * t))
        depth = 0.34 - 0.06 * abs(2 * t - 1)
        top_pts.append((z, sy - 0.06 + s_rise + depth))
        bot_pts.append((z, sy - 0.06 + s_rise))
    yield "kanawa_a", extrude_zy(top_pts + list(reversed(bot_pts)), sx - 0.12, sx + 0.12)

    # 4. Twin tapered kusabi shear wedges locking the shrimp-beam tail mortise at the inner sanctuary pillar!
    for side_x in (-1, 1):
        yield "kusabi", block(sx + side_x * 0.20 - 0.06, sx + side_x * 0.20 + 0.06, sy + 0.72, sy + 1.04, z_in - 0.14, z_in + 0.14)

    # 5. Vertical hardwood shachi-sen lock-pin piercing outer pillar -> daiwa collar -> shrimp-beam foot -> daito!
    yield "shachi_sen", block(sx - 0.05, sx + 0.05, sy - 0.52, sy + 0.56, z_out - 0.05, z_out + 0.05)

    # 6. Tsumegumi Zen bracket capital (daito masu + crossed hijiki arms + makito) crowning the outer foot!
    yield "masu", block(sx - 0.22, sx + 0.22, sy + 0.24, sy + 0.44, z_out - 0.22, z_out + 0.22)
    yield "hijiki", block(sx - 0.65, sx + 0.65, sy + 0.42, sy + 0.60, z_out - 0.12, z_out + 0.12)
    yield "makito", block(sx - 0.58, sx - 0.38, sy + 0.58, sy + 0.72, z_out - 0.13, z_out + 0.13)
    yield "makito", block(sx + 0.38, sx + 0.58, sy + 0.58, sy + 0.72, z_out - 0.13, z_out + 0.13)


def _podium_and_zen_court():
    """Elevated granite Zen podium (kidan), front stone stairs & raked stone temple court."""
    for ix in range(-10, 11, 2):
        for iz in range(-10, 11, 2):
            yield "flagstone", block(ix - 0.96, ix + 0.96, -0.18, 0.0, iz - 0.96, iz + 0.96)

    hx, hz = 6.35, 6.35
    yield "ishi", block(-hx, hx, 0.0, Y_PODIUM - 0.14, -hz, hz)
    yield "sangi", block(-hx - 0.10, hx + 0.10, Y_PODIUM - 0.16, Y_PODIUM, -hz - 0.10, hz + 0.10)
    # Front & rear granite ceremonial steps
    for side in (-1, 1):
        for s in range(5):
            sy0 = s * (Y_PODIUM / 5.0)
            sy1 = (s + 1) * (Y_PODIUM / 5.0)
            d = 1.85 - s * 0.30
            z0, z1 = (hz, hz + d) if side > 0 else (-hz - d, -hz)
            yield "threshold", block(-1.65, 1.65, sy0, sy1, z0, z1)


def _zenshuyo_reliquary_hall():
    """5x5-bay outer mokoshi aisle + 3x3-bay inner nave + dense tsumegumi brackets + golden Shari-to altar!"""
    sx, sy, sz = EBI_KORYO_STATION
    r_out = 4.80
    r_in = 3.10

    # 1. Explicit signature Kamakura Zenshuyo Ebi-koryo Shrimp-Beam Joint at (0, 5.25, -3.65)!
    yield from _ebi_koryo_shrimp_beam_joinery(sx, sy, sz)

    # 2. Outer 5x5-bay Mokoshi Aisle Columns, Daiwa Collar Beams, Katomado Windows & San-karado Doors!
    oxs = (-r_out, -2.40, 0.0, 2.40, r_out)
    for ix, x in enumerate(oxs):
        for iz, z in enumerate(oxs):
            if 1 <= ix <= 3 and 1 <= iz <= 3:
                continue
            # Leave upper stub clear at signature Ebi-koryo outer station (0.0, -4.80)!
            if abs(x - sx) < 0.05 and abs(z - (sz - 1.15)) < 0.05:
                yield "sangi", taper_cylinder_y(x, z, Y_PODIUM, Y_PODIUM + 0.18, 0.28, 0.20, sections=10)
                yield "hashira", taper_cylinder_y(x, z, Y_PODIUM + 0.16, sy - 1.52, 0.185, 0.175, sections=14)
                continue
            yield "sangi", taper_cylinder_y(x, z, Y_PODIUM, Y_PODIUM + 0.18, 0.28, 0.20, sections=10)
            yield "hashira", taper_cylinder_y(x, z, Y_PODIUM + 0.16, Y_MOKOSHI - 0.15, 0.18, 0.155, sections=14)

    # Continuous perimeter Daiwa architraves + dense Zenshuyo tsumegumi brackets on columns AND mid-bays!
    for side in (-1, 1):
        z = side * r_out
        yield "keta", block(-r_out - 0.14, r_out + 0.14, Y_MOKOSHI - 0.22, Y_MOKOSHI + 0.02, z - 0.16, z + 0.16)
        x = side * r_out
        yield "keta", block(x - 0.16, x + 0.16, Y_MOKOSHI - 0.22, Y_MOKOSHI + 0.02, -r_out - 0.14, r_out + 0.14)
        for u in (-3.6, -2.4, -1.2, 1.2, 2.4, 3.6):
            yield from mitesaki_bracket(u, Y_MOKOSHI - 0.02, z, side=side, tiers=2, scale=0.62, axis="z")
            yield from mitesaki_bracket(x, Y_MOKOSHI - 0.02, u, side=side, tiers=2, scale=0.62, axis="x")

    # Iconic Zen Katomado arched bell-windows & San-karado paneled double doors around the lower walls!
    for side in (-1, 1):
        z = side * r_out
        # Outer flank bays get authentic Zen Katomado cusped bell-windows!
        for wx in (-3.60, 3.60):
            yield from katomado_bay(wx - 1.05, wx + 1.05, Y_PODIUM + 0.25, Y_MOKOSHI - 0.28, z, axis="z", role_wall="plaster")
        # Inner bays flanking central portal: heavy paneled dark cedar San-karado shutters!
        yield "plaster", block(-2.35, -1.15, Y_PODIUM + 0.25, Y_MOKOSHI - 0.28, z - 0.08, z + 0.08)
        yield "plaster", block(1.15, 2.35, Y_PODIUM + 0.25, Y_MOKOSHI - 0.28, z - 0.08, z + 0.08)
        yield "dark_wood", block(-1.12, 1.12, Y_PODIUM + 0.10, Y_MOKOSHI - 0.55, z - 0.10, z + 0.10)
        yield "gold", block(-0.18, 0.18, Y_PODIUM + 1.55, Y_PODIUM + 1.85, z - 0.13, z + 0.13)
        x = side * r_out
        for wz in (-3.60, 0.0, 3.60):
            yield from katomado_bay(wz - 1.05, wz + 1.05, Y_PODIUM + 0.25, Y_MOKOSHI - 0.28, x, axis="x", role_wall="plaster")
        yield "plaster", block(x - 0.08, x + 0.08, Y_PODIUM + 0.25, Y_MOKOSHI - 0.28, -2.55, -1.05)
        yield "plaster", block(x - 0.08, x + 0.08, Y_PODIUM + 0.25, Y_MOKOSHI - 0.28, 1.05, 2.55)

    # Sweeping Lower Mokoshi Wood-Shingle Skirt (dramatic steep upturned Zen corners!)
    yield from sori_roof(
        a=7.45,
        b=7.45,
        run=4.15,
        rise=2.15,
        y=Y_MOKOSHI + 0.42,
        rows=10,
        corner_lift=0.88,
        tile_density=4.2,
        role_tile="brace",
        role_roll="dark_wood",
        include_rolls=False,
    )

    # 3. Inner 3x3-Bay Towering Main Sanctuary Core (Moya) + Dense Tsumegumi Bracket Frieze + Golden Shari-to Altar!
    ixs = (-r_in, -1.55, 1.55, r_in)
    for ix, x in enumerate(ixs):
        for iz, z in enumerate(ixs):
            if ix in (1, 2) and iz in (1, 2):
                continue
            yield "hashira", taper_cylinder_y(x, z, Y_PODIUM + 0.15, Y_EAVE - 0.25, 0.22, 0.19, sections=14)
    # Continuous Zen upper clerestory white plaster frieze & dense 3-tier tsumegumi brackets!
    for side in (-1, 1):
        z = side * r_in
        yield "plaster", block(-r_in + 0.14, r_in - 0.14, Y_MOKOSHI + 1.15, Y_EAVE - 0.35, z - 0.08, z + 0.08)
        yield "keta", block(-r_in - 0.18, r_in + 0.18, Y_EAVE - 0.32, Y_EAVE - 0.04, z - 0.16, z + 0.16)
        x = side * r_in
        yield "plaster", block(x - 0.08, x + 0.08, Y_MOKOSHI + 1.15, Y_EAVE - 0.35, -r_in + 0.14, r_in - 0.14)
        yield "keta", block(x - 0.16, x + 0.16, Y_EAVE - 0.32, Y_EAVE - 0.04, -r_in - 0.18, r_in + 0.18)
        for u in (-3.10, -2.05, -1.00, 0.0, 1.00, 2.05, 3.10):
            yield from mitesaki_bracket(u, Y_EAVE - 0.15, z, side=side, tiers=3, scale=0.68, axis="z")
            yield from mitesaki_bracket(x, Y_EAVE - 0.15, u, side=side, tiers=3, scale=0.68, axis="x")

    # Sacred Interior Black-Lacquer Shumidan Dais & Golden Reliquary Stupa (Shari-to) in center of nave!
    yield "dais", block(-1.65, 1.65, Y_PODIUM, Y_PODIUM + 0.65, -1.35, 1.65)
    yield "black", block(-1.35, 1.35, Y_PODIUM + 0.65, Y_PODIUM + 1.12, -1.05, 1.35)
    yield "gold", block(-1.42, 1.42, Y_PODIUM + 1.10, Y_PODIUM + 1.20, -1.12, 1.42)
    # Miniature gilded crystal Reliquary Stupa (Shari-to) enshrining the Buddha's tooth relic!
    yield "lotus", taper_cylinder_y(0.0, 0.15, Y_PODIUM + 1.20, Y_PODIUM + 1.56, 0.68, 0.78, sections=14)
    yield "gold", cylinder_y(0.0, 0.15, Y_PODIUM + 1.54, Y_PODIUM + 2.45, 0.42, sections=14)
    yield "gold", taper_cylinder_y(0.0, 0.15, Y_PODIUM + 2.42, Y_PODIUM + 3.05, 0.72, 0.12, sections=12)
    yield "gold", taper_cylinder_y(0.0, 0.15, Y_PODIUM + 3.02, Y_PODIUM + 3.68, 0.10, 0.02, sections=10)

    # Interior attic tie-beams & Towering Steep Kamakura Zen Upper Irimoya Wood-Shingle Roof!
    for x in (-2.0, 0.0, 2.0):
        yield "truss", block(x - 0.13, x + 0.13, Y_EAVE + 0.08, Y_EAVE + 0.40, -r_in, r_in)
        yield "king", block(x - 0.11, x + 0.11, Y_EAVE + 0.40, Y_EAVE + 4.45, -0.11, 0.11)
    yield "spine", block(-3.4, 3.4, Y_EAVE + 4.38, Y_EAVE + 4.72, -0.14, 0.14)

    yield from sori_roof(
        a=6.35,
        b=6.15,
        run=3.15,
        rise=2.45,
        y=Y_EAVE + 0.56,
        rows=10,
        corner_lift=0.95,
        tile_density=4.4,
        role_tile="brace",
        role_roll="dark_wood",
        include_rolls=False,
    )
    yield from irimoya_upper_gable(
        half_x=3.25,
        half_z=3.05,
        y_base=Y_EAVE + 2.98,
        rise=2.75,
        steps=10,
        role_roof="brace",
        role_gable="plaster",
        role_barge="dark_wood",
        role_ridge="dark_wood",
        role_gegyo="gold",
        ridge_extend=0.75,
    )


def members():
    """Yield watertight `(role, trimesh.Trimesh)` pairs for Engaku-ji Shariden Zen Reliquary Hall."""
    yield from _podium_and_zen_court()
    yield from _zenshuyo_reliquary_hall()
