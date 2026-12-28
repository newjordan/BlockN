"""Yakushi-ji Tōtō — "Frozen Music" Six-Roof Tenpyō East Pagoda (Nara, c. 730 CE).

Features the iconic National Treasure 3-storey pagoda famed as "Frozen Music"
for its syncopated alternating rhythm of three main eaves and three cantilevered
intermediate pent skirts (`mokoshi`), built around a towering central
`shinbashira` heart mast with 3-tier `mitesaki` brackets, white plaster and
vermilion Tenpyo bays, four-sided granite podium stairs, and a soaring bronze-
gilt `sorin` spire crowned with nine `kurin` rings and open `suien` ("water-
flame") filigree fins.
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
    mitesaki_bracket,
    solid,
    sori_roof,
    taper_cylinder_y,
)

# Signature Frozen-Music Mokoshi Pent-Roof Cantilever + Main Storey Pillar Joinery Station
MOKOSHI_CANTILEVER_STATION = (4.10, 4.45, -4.10)

Y_PODIUM = 1.65


def _mokoshi_cantilever_joinery(sx: float, sy: float, sz: float):
    """Explicit interlocking Yakushi-ji Mokoshi Pent-Roof Cantilever Joint at (4.10, 4.45, -4.10):
    main storey vermilion perimeter pillar (hashira) + outer mokoshi aisle post (stilt) +
    piercing horizontal mokoshi-hari tie-beam (kanawa_a) locked by opposed tapered kusabi wedges
    + sloped cantilevered mokoshi pent rafter (kanawa_b) notched onto outer plate (keta) +
    vertical locking shachi-sen peg + upper main-eave daito & hijiki bracket capital (masu, hijiki)!
    """
    # 1. Main storey pillar stub at (sx - 0.95, sz + 0.95) & outer mokoshi corner post at (sx, sz)!
    # Actually let's align cleanly along Z at x = sx - 0.95 (inner main column at z = sz + 1.15, outer mokoshi post at z = sz)!
    mx = sx
    mz_in = sz + 1.18
    mz_out = sz

    yield "hashira", cylinder_y(mx, mz_in, sy - 1.35, sy + 1.35, 0.22, sections=16)
    yield "stilt", cylinder_y(mx, mz_out, sy - 1.35, sy - 0.04, 0.145, sections=14)

    # 2. Horizontal piercing Mokoshi-hari tie-beam (kanawa_a) connecting main pillar straight out to mokoshi post!
    yield "kanawa_a", block(mx - 0.11, mx + 0.11, sy - 0.34, sy - 0.08, mz_out - 0.34, mz_in + 0.42)

    # 3. Opposed tapered kusabi wedges locking the mokoshi-hari through-mortise at the main pillar!
    for side_z in (-1, 1):
        yield "kusabi", block(mx - 0.18, mx + 0.18, sy - 0.32, sy - 0.10, mz_in + side_z * 0.24 - 0.06, mz_in + side_z * 0.24 + 0.06)

    # 4. Outer mokoshi eaves plate (keta) & sloped cantilevered mokoshi pent-roof rafter (kanawa_b)!
    yield "keta", block(mx - 0.65, mx + 0.65, sy - 0.08, sy + 0.14, mz_out - 0.14, mz_out + 0.14)
    prof_rafter = [
        (mz_out - 0.78, sy - 0.14),
        (mz_out - 0.78, sy + 0.08),
        (mz_in + 0.22, sy + 0.74),
        (mz_in + 0.22, sy + 0.50),
    ]
    yield "kanawa_b", extrude_zy(prof_rafter, mx - 0.10, mx + 0.10)

    # 5. Vertical hardwood shachi-sen peg locking outer post -> mokoshi-hari -> eaves plate -> sloped pent rafter!
    yield "shachi_sen", block(mx - 0.045, mx + 0.045, sy - 0.52, sy + 0.38, mz_out - 0.045, mz_out + 0.045)

    # 6. Upper main-storey Tenpyo daito bearing block & hijiki arm crowning the main pillar directly above the mokoshi!
    yield "masu", block(mx - 0.26, mx + 0.26, sy + 1.24, sy + 1.46, mz_in - 0.26, mz_in + 0.26)
    yield "hijiki", block(mx - 0.68, mx + 0.68, sy + 1.44, sy + 1.64, mz_in - 0.14, mz_in + 0.14)
    yield "hijiki", block(mx - 0.14, mx + 0.14, sy + 1.44, sy + 1.64, mz_in - 0.68, mz_in + 0.68)


def _podium_and_cardinal_stairs():
    """Double-tiered Tenpyo tuff-stone podium (kidan) with 4 cardinal granite staircases & courtyard paving."""
    for ix in range(-10, 11, 2):
        for iz in range(-10, 11, 2):
            yield "flagstone", block(ix - 0.96, ix + 0.96, -0.18, 0.0, iz - 0.96, iz + 0.96)

    for hx, y0, y1 in [(6.85, 0.0, 0.82), (6.35, 0.82, Y_PODIUM)]:
        for i in range(12):
            a0 = -hx + (2 * hx) * i / 12.0
            a1 = -hx + (2 * hx) * (i + 1) / 12.0
            for side in (-1, 1):
                z0, z1 = (hx - 0.42, hx) if side > 0 else (-hx, -hx + 0.42)
                yield "ishi", block(a0 + 0.02, a1 - 0.02, y0, y1 - 0.10, z0, z1)
                x0, x1 = (hx - 0.42, hx) if side > 0 else (-hx, -hx + 0.42)
                yield "ishi", block(x0, x1, y0, y1 - 0.10, a0 + 0.02, a1 - 0.02)
        yield "sangi", block(-hx - 0.10, hx + 0.10, y1 - 0.14, y1, -hx - 0.10, hx + 0.10)
        yield "cellar", block(-hx + 0.42, hx - 0.42, y0, y1 - 0.14, -hx + 0.42, hx - 0.42)

    # Four cardinal granite stairs ascending from N/S/E/W to the podium terrace!
    for side in (-1, 1):
        for s in range(7):
            sy0 = s * (Y_PODIUM / 7.0)
            sy1 = (s + 1) * (Y_PODIUM / 7.0)
            d = 2.15 - s * 0.27
            # Z stairs
            z0, z1 = (6.35, 6.35 + d) if side > 0 else (-6.35 - d, -6.35)
            yield "threshold", block(-1.45, 1.45, sy0, sy1, z0, z1)
            # X stairs
            x0, x1 = (6.35, 6.35 + d) if side > 0 else (-6.35 - d, -6.35)
            yield "threshold", block(x0, x1, sy0, sy1, -1.45, 1.45)


def _pagoda_storey_with_mokoshi(
    tier_idx: int,
    y_bot: float,
    y_mokoshi: float,
    y_eave: float,
    r_core: float,
    r_mok: float,
    mok_roof_a: float,
    main_roof_a: float,
):
    """Build one complete Yakushi-ji East Pagoda storey: outer mokoshi pent aisle + inner main core + twin roofs!"""
    sx, sy, sz = MOKOSHI_CANTILEVER_STATION

    # 1. Outer Mokoshi Perimeter Aisle (white plaster lower walls, slender vermilion posts, pent roof!)
    m_coords = (-r_mok, -r_mok * 0.36, r_mok * 0.36, r_mok)
    for ix, x in enumerate(m_coords):
        for iz, z in enumerate(m_coords):
            if ix in (1, 2) and iz in (1, 2):
                continue
            # Leave clean clearance at the Tier-0 signature Mokoshi cantilever station (4.10, 4.45, -4.10)!
            if tier_idx == 0 and abs(x - sx) < 0.35 and abs(z - sz) < 0.35:
                yield "sangi", cylinder_y(x, z, y_bot, y_bot + 0.16, 0.20, sections=10)
                yield "vermilion", cylinder_y(x, z, y_bot + 0.14, sy - 1.32, 0.145, sections=12)
                continue
            yield "sangi", cylinder_y(x, z, y_bot, y_bot + 0.16, 0.20, sections=10)
            yield "vermilion", cylinder_y(x, z, y_bot + 0.14, y_mokoshi, 0.145, sections=12)
    # Mokoshi eaves plates & crisp white plaster walls with vermilion vertical renji grilles on outer bays!
    for side in (-1, 1):
        z = side * r_mok
        yield "keta", block(-r_mok - 0.12, r_mok + 0.12, y_mokoshi - 0.20, y_mokoshi + 0.04, z - 0.12, z + 0.12)
        yield "plaster", block(-r_mok + 0.12, r_mok - 0.12, y_bot + 0.08, y_mokoshi - 0.22, z - 0.07, z + 0.07)
        # Central dark-wood double doors on each cardinal face of the mokoshi!
        yield "dark_wood", block(-r_mok * 0.32, r_mok * 0.32, y_bot + 0.10, y_mokoshi - 0.38, z - 0.11, z + 0.11)
        yield "gold", block(-0.22, 0.22, y_bot + 1.15, y_bot + 1.45, z - 0.13, z + 0.13)
        x = side * r_mok
        yield "keta", block(x - 0.12, x + 0.12, y_mokoshi - 0.20, y_mokoshi + 0.04, -r_mok - 0.12, r_mok + 0.12)
        yield "plaster", block(x - 0.07, x + 0.07, y_bot + 0.08, y_mokoshi - 0.22, -r_mok + 0.12, r_mok - 0.12)
        yield "dark_wood", block(x - 0.11, x + 0.11, y_bot + 0.10, y_mokoshi - 0.38, -r_mok * 0.32, r_mok * 0.32)

    # Signature Syncopated Narrow Intermediate Mokoshi Pent Roof Skirt ("Frozen Music" off-beat!)
    yield from sori_roof(
        a=mok_roof_a,
        b=mok_roof_a,
        run=mok_roof_a - r_core + 0.15,
        rise=0.95,
        y=y_mokoshi - 0.04,
        rows=5,
        corner_lift=0.38,
        tile_density=3.6,
    )

    # 2. Inner Main Structural Storey Core rising proudly ABOVE the mokoshi skirt to its grand overhanging roof!
    c_coords = (-r_core, -r_core * 0.36, r_core * 0.36, r_core)
    for ix, x in enumerate(c_coords):
        for iz, z in enumerate(c_coords):
            if ix in (1, 2) and iz in (1, 2):
                continue
            yield "vermilion", cylinder_y(x, z, y_bot, y_eave - 0.32, 0.21 - tier_idx * 0.015, sections=14)
            # Rich 3-tier Tenpyo mitesaki brackets crowning every main storey perimeter column!
            sc = 0.80 - tier_idx * 0.06
            if iz == 0:
                yield from mitesaki_bracket(x, y_eave - 0.45, z, side=-1, axis="z", scale=sc, role_masu="vermilion", role_hijiki="vermilion", role_makito="gold")
            elif iz == 3:
                yield from mitesaki_bracket(x, y_eave - 0.45, z, side=1, axis="z", scale=sc, role_masu="vermilion", role_hijiki="vermilion", role_makito="gold")
            elif ix == 0:
                yield from mitesaki_bracket(x, y_eave - 0.45, z, side=-1, axis="x", scale=sc, role_masu="vermilion", role_hijiki="vermilion", role_makito="gold")
            elif ix == 3:
                yield from mitesaki_bracket(x, y_eave - 0.45, z, side=1, axis="x", scale=sc, role_masu="vermilion", role_hijiki="vermilion", role_makito="gold")

    # Upper clerestory white plaster frieze & vermilion tie rails visible between mokoshi roof and main eaves!
    for side in (-1, 1):
        z = side * r_core
        yield "plaster", block(-r_core + 0.14, r_core - 0.14, y_mokoshi + 0.45, y_eave - 0.38, z - 0.08, z + 0.08)
        yield "keta", block(-r_core - 0.16, r_core + 0.16, y_eave - 0.42, y_eave - 0.14, z - 0.16, z + 0.16)
        yield "girder", block(-r_core - 0.95, r_core + 0.95, y_eave + 0.16, y_eave + 0.42, z + side * 0.78 - 0.14, z + side * 0.78 + 0.14)
        x = side * r_core
        yield "plaster", block(x - 0.08, x + 0.08, y_mokoshi + 0.45, y_eave - 0.38, -r_core + 0.14, r_core - 0.14)
        yield "keta", block(x - 0.16, x + 0.16, y_eave - 0.42, y_eave - 0.14, -r_core - 0.16, r_core + 0.16)
        yield "girder", block(x + side * 0.78 - 0.14, x + side * 0.78 + 0.14, y_eave + 0.16, y_eave + 0.42, -r_core - 0.95, r_core + 0.95)

    # Interior floor deck & crossbeams tied around the central Shinbashira heart mast!
    for c in c_coords:
        yield "beam", block(c - 0.13, c + 0.13, y_eave - 0.32, y_eave - 0.04, -r_core, r_core)
        yield "beam", block(-r_core, r_core, y_eave - 0.32, y_eave - 0.04, c - 0.13, c + 0.13)
    yield "board", block(-r_core, r_core, y_eave - 0.04, y_eave + 0.08, -r_core, r_core)

    # Grand Sweeping Main Storey Roof ("Frozen Music" bold down-beat!)
    if tier_idx < 2:
        next_r = r_core - 0.55
        yield from sori_roof(
            a=main_roof_a,
            b=main_roof_a,
            run=main_roof_a - next_r + 0.10,
            rise=1.65 - tier_idx * 0.10,
            y=y_eave + 0.28,
            rows=7,
            corner_lift=0.68 - tier_idx * 0.05,
            tile_density=3.6,
        )
    else:
        # Top crowning pyramidal roof closing smoothly up to the bronze Sorin dew-basin!
        yield from sori_roof(
            a=main_roof_a,
            b=main_roof_a,
            run=main_roof_a - 0.92,
            rise=3.45,
            y=y_eave + 0.28,
            rows=11,
            corner_lift=0.72,
            tile_density=4.0,
        )


def _shinbashira_sanctuary_and_suien_spire():
    """Towering central Shinbashira heart mast, golden interior Buddhas & famous Suien "Water-Flame" Sorin spire!"""
    # 1. Central Granite Heart Foundation Stone (Shinso) & Towering Shinbashira Heart Mast (y = 1.65 .. 27.6)!
    yield "sangi", cylinder_y(0.0, 0.0, Y_PODIUM - 0.10, Y_PODIUM + 0.36, 0.78, sections=16)
    yield "shinbashira", taper_cylinder_y(0.0, 0.0, Y_PODIUM + 0.32, 21.8, 0.42, 0.24, sections=18)

    # Four golden seated Tenpyo sanctuary Buddhas facing N/S/E/W around the base of the Shinbashira!
    yield "dais", block(-1.75, 1.75, Y_PODIUM, Y_PODIUM + 0.65, -1.75, 1.75)
    for dx, dz in [(0.0, -1.15), (0.0, 1.15), (-1.15, 0.0), (1.15, 0.0)]:
        yield "lotus", taper_cylinder_y(dx, dz, Y_PODIUM + 0.65, Y_PODIUM + 0.98, 0.46, 0.52, sections=12)
        yield "gold", taper_cylinder_y(dx, dz, Y_PODIUM + 0.96, Y_PODIUM + 1.88, 0.42, 0.26, sections=12)
        yield "gold", taper_cylinder_y(dx, dz, Y_PODIUM + 1.86, Y_PODIUM + 2.24, 0.18, 0.16, sections=10)

    # 2. Iconic Towering Bronze-Gilt Sorin Spire crowned with 9 Kurin Rings & Open Suien "Water-Flame" Filigree!
    y_sp = 20.65
    # Roban square dew basin + Fukubachi inverted bronze bowl + Ukebana lotus collar
    yield "bronze", block(-1.05, 1.05, y_sp - 0.25, y_sp + 0.42, -1.05, 1.05)
    yield "bronze", taper_cylinder_y(0.0, 0.0, y_sp + 0.40, y_sp + 0.95, 0.88, 0.48, sections=18)
    yield "gold", taper_cylinder_y(0.0, 0.0, y_sp + 0.92, y_sp + 1.28, 0.44, 0.64, sections=16)
    # Central bronze spire shaft (satsu)
    yield "bronze", taper_cylinder_y(0.0, 0.0, y_sp + 1.25, y_sp + 7.55, 0.16, 0.08, sections=14)
    # Nine stacked sacred bronze-and-gold Kurin rings!
    for k in range(9):
        ry = y_sp + 1.55 + k * 0.42
        rad = 0.58 - k * 0.025
        yield "gold", cylinder_y(0.0, 0.0, ry, ry + 0.14, rad, sections=18)

    # Famous Open-Winged Suien ("Water-Flame") Celestial Filigree Finials radiating along ±X and ±Z!
    y_suien = y_sp + 5.45
    prof_suien = [
        (0.10, 0.0), (0.68, 0.18), (0.95, 0.68), (0.82, 1.25), (0.45, 1.55), (0.10, 1.48),
    ]
    for side in (-1, 1):
        pts_x = [(side * u, y_suien + v) for u, v in prof_suien]
        if side < 0:
            pts_x = list(reversed(pts_x))
        yield "gold", extrude_xy(pts_x, -0.05, 0.05)
        pts_z = [(side * u, y_suien + v) for u, v in prof_suien]
        if side < 0:
            pts_z = list(reversed(pts_z))
        yield "gold", extrude_zy(pts_z, -0.05, 0.05)
    # Crowning Dragon-Car (Ryusha) & Flaming Sacred Jewel (Hoju) at the pinnacle (y = 28.4m)!
    yield "gold", taper_cylinder_y(0.0, 0.0, y_sp + 7.05, y_sp + 7.45, 0.34, 0.14, sections=14)
    yield "gold", taper_cylinder_y(0.0, 0.0, y_sp + 7.42, y_sp + 7.98, 0.24, 0.02, sections=14)


def members():
    """Yield watertight `(role, trimesh.Trimesh)` pairs for Yakushi-ji Tōtō East Pagoda."""
    sx, sy, sz = MOKOSHI_CANTILEVER_STATION
    yield from _podium_and_cardinal_stairs()
    # Explicit signature Mokoshi Cantilever Joint at Tier-1 corner!
    yield from _mokoshi_cantilever_joinery(sx, sy, sz)
    # Three main storeys + three syncopated intermediate mokoshi pent skirts = Six-Roof "Frozen Music"!
    yield from _pagoda_storey_with_mokoshi(
        tier_idx=0, y_bot=Y_PODIUM, y_mokoshi=4.45, y_eave=6.45,
        r_core=3.45, r_mok=4.55, mok_roof_a=5.65, main_roof_a=6.85,
    )
    yield from _pagoda_storey_with_mokoshi(
        tier_idx=1, y_bot=6.55, y_mokoshi=9.35, y_eave=11.45,
        r_core=2.90, r_mok=3.88, mok_roof_a=4.85, main_roof_a=5.95,
    )
    yield from _pagoda_storey_with_mokoshi(
        tier_idx=2, y_bot=11.55, y_mokoshi=14.35, y_eave=16.55,
        r_core=2.35, r_mok=3.20, mok_roof_a=4.15, main_roof_a=5.15,
    )
    yield from _shinbashira_sanctuary_and_suien_spire()
