"""Mitokusan Sanbutsu-ji Nageire-dō — Heian Cliffside Cave Sanctuary ("Flung-In Hall", Tottori, c. 1090 CE).

Features Japan's most daring National Treasure Heian timber sanctuary nestled
inside a sheer recessed volcanic rock cavern high on Mount Mitoku: sculpted
overhanging cliff walls and rocky cavern brow, gravity-defying irregular
cypress cliff stilts (`kakezukuri`) socketed into stepped volcanic ledges and
braced by pierced horizontal `nuki` ties, the jewel-like elevated sanctuary
with its asymmetrical cantilevered east `Aiso` wing jutting into thin air,
interior golden `Zao Gongen` altar, and sweeping `hiwadabuki` cypress-bark
`irimoya` roof tucked tightly beneath the overhanging stone cavern canopy.
"""
from __future__ import annotations

import math
import numpy as np

from .neon_jp_kigumi import (
    balustrade_run,
    block,
    cylinder_y,
    ensure_outward,
    extrude_xy,
    extrude_zy,
    irimoya_upper_gable,
    solid,
    sori_roof,
    taper_cylinder_y,
)

# Signature Cliffside Stilt Socket + Crossed Nuki Bracing + Cantilevered Veranda Outrigger Station
NAGEIRE_STILT_STATION = (-2.40, 6.15, -1.65)

Y_DECK = 6.15
Y_EAVE = 9.05


def _nageire_cliff_stilt_joinery(sx: float, sy: float, sz: float):
    """Explicit interlocking Mitokusan Nageire-do Cliffside Stilt & Cantilevered Veranda Joint at (-2.40, 6.15, -1.65):
    stepped volcanic cliff socket stone (sangi) + tall raw cypress cliff piling (hashira) +
    orthogonal cross-pierced cliff-brace ties (kanawa_a along X, kanawa_b along Z) locked by
    opposed tapered kusabi wedges + cantilevered veranda outrigger girder (ari_o) projecting
    out over the abyss + vertical hardwood shachi-sen lock-pin + joists & veranda deck planks!
    """
    y_rock = 2.55
    # 1. Stepped volcanic rock footing ledge & tall slender cypress cliff piling rising 3.5m to deck!
    yield "sangi", taper_cylinder_y(sx, sz, y_rock - 0.35, y_rock + 0.25, 0.42, 0.30, sections=10)
    yield "hashira", taper_cylinder_y(sx, sz, y_rock + 0.22, sy - 0.14, 0.19, 0.165, sections=14)

    # 2. Orthogonal cross-pierced cliff-brace ties (nuki: kanawa_a along X, kanawa_b along Z) at mid-stilt!
    y_tie = sy - 1.55
    yield "kanawa_a", block(sx - 0.55, sx + 1.45, y_tie - 0.10, y_tie + 0.10, sz - 0.06, sz + 0.06)
    yield "kanawa_b", block(sx - 0.06, sx + 0.06, y_tie - 0.26, y_tie - 0.06, sz - 0.45, sz + 1.45)
    # Opposed tapered kusabi wedges tightening both pierced cliff-brace mortises!
    yield "kusabi", block(sx - 0.28, sx - 0.16, y_tie - 0.14, y_tie + 0.14, sz - 0.14, sz + 0.14)
    yield "kusabi", block(sx - 0.14, sx + 0.14, y_tie - 0.30, y_tie - 0.02, sz - 0.28, sz - 0.16)

    # 3. Heavy cantilevered veranda outrigger girder (ari_o) jutting boldly out over the cliff abyss (-Z)!
    yield "ari_o", block(sx - 0.12, sx + 0.12, sy - 0.32, sy - 0.06, sz - 1.05, sz + 1.35)
    # Orthogonal front eaves sill beam (keta) running X across the stilt head
    yield "keta", block(sx - 0.55, sx + 1.45, sy - 0.26, sy - 0.02, sz - 0.12, sz + 0.12)

    # 4. Vertical hardwood shachi-sen tenon pin locking stilt head -> outrigger girder -> sill beam!
    yield "shachi_sen", block(sx - 0.055, sx + 0.055, sy - 0.52, sy + 0.16, sz - 0.055, sz + 0.055)

    # 5. Veranda joists & weathered hinoki planks overhanging the cliff edge
    for k in range(3):
        jz = sz - 0.85 + k * 0.44
        yield "joist", block(sx - 0.45, sx + 1.40, sy - 0.08, sy + 0.02, jz - 0.05, jz + 0.05)
    for k in range(4):
        zb = sz - 0.96 + k * 0.32
        yield "board", block(sx - 0.48, sx + 1.42, sy + 0.02, sy + 0.09, zb, zb + 0.29)


def _volcanic_cliff_cavern_and_ledges():
    """Sheer sculpted volcanic rock cliff face, stepped talus ledges, deep cave recess & overhanging rocky brow!"""
    # Lower mossy mountain gorge slope & rocky approach boulders (y = 0.0 .. 2.8)
    for ix in range(-12, 13, 2):
        for iz in range(-7, 9, 2):
            h_slope = max(0.2, 0.4 + 0.35 * (iz + 7) - 0.02 * abs(ix))
            yield "moss" if iz < -1 else "cellar", block(ix - 0.98, ix + 0.98, -0.20, h_slope, iz - 0.98, iz + 0.98)

    # Stepped Volcanic Cliff Shelf ledges where the Kakezukuri cliff stilts socket in (z = -2.2 .. +3.2)!
    ledges = [
        (-8.5, 8.5, 0.0, 2.55, -2.1, 0.6),
        (-8.5, 8.5, 0.0, 4.15, 0.6, 2.6),
        (-8.5, 8.5, 0.0, 5.45, 2.6, 4.4),
    ]
    for x0, x1, y0, y1, z0, z1 in ledges:
        nx = 10
        for i in range(nx):
            xa = x0 + (x1 - x0) * i / nx
            xb = x0 + (x1 - x0) * (i + 1) / nx
            jitter = 0.18 * math.sin(i * 1.7 + z0)
            yield "ishi", block(xa, xb + 0.02, y0, y1 + jitter, z0, z1)

    # Towering Sheer Rear Cliff Wall behind the cavern (z = 4.2 .. 7.8, rising up to y = 16.5m!)
    for i in range(22):
        xa = -11.5 + i * (23.0 / 22.0)
        xb = -11.5 + (i + 1) * (23.0 / 22.0)
        for j in range(10):
            ya = 4.0 + j * 1.25
            yb = ya + 1.30
            z_face = 4.25 + 0.35 * math.sin(i * 0.9 + j * 1.3)
            yield "cellar" if (i + j) % 2 == 0 else "ishi", block(xa, xb + 0.04, ya, yb, z_face, 7.85)

    # Flanking Massive Cliff Buttress Walls framing the left (-X) and right (+X) sides of the cavern!
    for side in (-1, 1):
        for j in range(11):
            ya = 1.8 + j * 1.32
            yb = ya + 1.38
            x_in = side * (6.95 - 0.12 * j + 0.25 * math.sin(j * 1.4))
            x_out = side * 11.8
            xa, xb = min(x_in, x_out), max(x_in, x_out)
            yield "ishi" if j % 2 == 0 else "cellar", block(xa, xb, ya, yb, -2.6 + 0.10 * j, 7.85)

    # Dramatic Overhanging Volcanic Cavern Brow / Stone Roof Arching High Over the Nageire-do Roof (y = 13.4 .. 16.8)!
    for i in range(22):
        xa = -11.5 + i * (23.0 / 22.0)
        xb = -11.5 + (i + 1) * (23.0 / 22.0)
        for k in range(6):
            z0 = 4.2 - (k + 1) * 1.05
            z1 = 4.2 - k * 1.05 + 0.06
            # Arches slightly higher at center to reveal the full curved cypress-bark sanctuary roof!
            arch_h = 13.85 + 0.30 * k - 0.012 * (0.5 * (xa + xb)) ** 2
            yield "ishi" if (i + k) % 2 == 0 else "cellar", block(xa, xb + 0.04, arch_h, 16.85, z0, z1)

    # Lush emerald moss & mountain pines clinging to the high cliff brow & gorge edges!
    yield "moss", block(-11.4, 11.4, 16.75, 17.15, -1.8, 7.6)
    for px, pz, py, h in [(-9.4, -3.5, 1.4, 4.2), (9.4, -3.2, 1.6, 4.4), (-7.8, 0.2, 16.9, 3.2), (7.6, 0.5, 16.9, 3.0)]:
        yield "brace", taper_cylinder_y(px, pz, py, py + h * 0.62, 0.18, 0.09, sections=10)
        for dx, dz, ty, rad in [(0.0, 0.0, py + h * 0.58, 1.15), (-0.45, -0.25, py + h * 0.78, 0.88)]:
            yield "moss", taper_cylinder_y(px + dx, pz + dz, ty, ty + 0.42, rad, rad * 0.60, sections=10)


def _nageiredo_sanctuary_and_stilt_forest():
    """Elevated gravity-defying Heian Nageire-do sanctuary, cantilevered east Aiso wing & sweeping bark roof!"""
    sx, sy, sz = NAGEIRE_STILT_STATION

    # 1. Explicit signature Cliffside Stilt Socket & Cantilevered Veranda Outrigger at (-2.40, 6.15, -1.65)!
    yield from _nageire_cliff_stilt_joinery(sx, sy, sz)

    # 2. Irregular-Height Raw Cypress Cliff Stilt Forest (Kakezukuri) stepping up the volcanic rock ledges!
    # Main sanctuary stilts: x in (-4.4, -2.4, -0.4, 1.6, 3.4); z in (-1.65, 0.95, 3.15)
    # Note: the iconic east cantilevered Aiso wing (x = 3.4 .. 5.2) juts BOLDLY OUT OVER THE ABYSS with ZERO stilt at x=5.2!
    sxs = (-4.40, -2.40, -0.40, 1.60, 3.40)
    szs = (-1.65, 0.95, 3.15)
    for x in sxs:
        for iz, z in enumerate(szs):
            if abs(x - sx) < 0.05 and abs(z - sz) < 0.05:
                continue
            y_rock = (2.55, 4.15, 5.45)[iz]
            yield "sangi", taper_cylinder_y(x, z, y_rock - 0.20, y_rock + 0.22, 0.36, 0.26, sections=10)
            yield "stilt", taper_cylinder_y(x, z, y_rock + 0.20, Y_DECK - 0.16, 0.18, 0.16, sections=12)

    # Multi-tier penetrating horizontal nuki cliff-bracing ties locking the stilt forest together!
    # Front row at y = 3.65 & 4.60 (avoiding overlap with signature kanawa_a/b around sx=-2.40!)
    yield "nuki", block(-4.65, 3.65, 3.55, 3.75, -1.71, -1.59)
    yield "nuki", block(-4.65, -2.95, sy - 1.65, sy - 1.45, -1.71, -1.59)
    yield "nuki", block(-0.95, 3.65, sy - 1.65, sy - 1.45, -1.71, -1.59)
    yield "nuki", block(-4.65, 3.65, 4.85, 5.05, 0.89, 1.01)
    for x in sxs:
        if abs(x - sx) < 0.05:
            yield "nuki", block(x - 0.06, x + 0.06, sy - 1.81, sy - 1.61, sz + 1.45, 3.25)
        else:
            yield "nuki", block(x - 0.06, x + 0.06, sy - 1.81, sy - 1.61, -1.85, 3.25)

    # 3. Cantilevered Floor Framing, Hinoki Sanctuary Deck & Bold Un-Supported East Aiso Outrigger Wing!
    for z in szs:
        if abs(z - sz) < 0.05:
            yield "keta", block(-4.85, sx - 0.55, Y_DECK - 0.26, Y_DECK - 0.02, z - 0.12, z + 0.12)
            yield "keta", block(sx + 1.45, 5.15, Y_DECK - 0.26, Y_DECK - 0.02, z - 0.12, z + 0.12)
        else:
            # Cantilevers all the way out to x = +5.15 (1.75m unsupported past the last stilt at x=3.40!)
            yield "keta", block(-4.85, 5.15, Y_DECK - 0.26, Y_DECK - 0.02, z - 0.12, z + 0.12)
    for x in sxs:
        if abs(x - sx) < 0.05:
            yield "keta", block(x - 0.11, x + 0.11, Y_DECK - 0.32, Y_DECK - 0.06, sz + 1.35, 3.35)
        else:
            yield "keta", block(x - 0.11, x + 0.11, Y_DECK - 0.32, Y_DECK - 0.06, -2.65, 3.35)
    # Dramatic diagonal hanegi knee-brace under the cantilevered east Aiso wing (x = 3.40 -> 5.05)!
    for side_z in (-1.65, 0.95):
        prof_br = [(3.40, Y_DECK - 1.75), (3.62, Y_DECK - 1.85), (5.05, Y_DECK - 0.28), (4.82, Y_DECK - 0.18)]
        yield "brace", extrude_xy(prof_br, side_z - 0.09, side_z + 0.09)

    # Hinoki veranda & sanctuary floor deck (leaving clean gap for signature Engawa joinery!)
    yield "board", block(-4.85, sx - 0.48, Y_DECK + 0.02, Y_DECK + 0.09, -2.65, -0.65)
    yield "board", block(sx + 1.42, 5.15, Y_DECK + 0.02, Y_DECK + 0.09, -2.65, -0.65)
    yield "board", block(-4.85, 5.15, Y_DECK + 0.02, Y_DECK + 0.09, -0.65, 3.35)

    # Perimeter Heian balustrade (koran) guarding the dizzying cliff drop!
    yield from balustrade_run(-4.80, -2.58, 5.10, -2.58, Y_DECK + 0.09, height=0.82, post_step=1.65, role_rail="hashira", role_cap="vermilion", role_giboshi="gold")
    yield from balustrade_run(-4.80, -2.58, -4.80, 3.25, Y_DECK + 0.09, height=0.82, post_step=1.65, role_rail="hashira", role_cap="vermilion", role_giboshi="gold")
    yield from balustrade_run(5.10, -2.58, 5.10, 3.25, Y_DECK + 0.09, height=0.82, post_step=1.65, role_rail="hashira", role_cap="vermilion", role_giboshi="gold")

    # 4. Jewel-Like Heian Sanctuary Shrine Chamber (x = -4.2 .. +4.6, z = -1.4 .. +3.1) & Golden Zao Gongen Altar!
    for x in (-4.20, -2.20, -0.20, 1.80, 3.40, 4.65):
        for z in (-1.45, 3.10):
            yield "hashira", cylinder_y(x, z, Y_DECK + 0.08, Y_EAVE, 0.145, sections=14)
    # Weathered dark cedar plank walls, white plaster upper transom & hinged Heian shitomido shutters!
    yield "dark_wood", block(-4.12, 4.58, Y_DECK + 0.08, Y_EAVE - 0.18, 3.02, 3.18)
    for xe in (-4.20, 4.65):
        yield "dark_wood", block(xe - 0.08, xe + 0.08, Y_DECK + 0.08, Y_EAVE - 0.18, -1.38, 3.02)
    # Front sanctuary face: central double doors swung open to reveal gleaming golden Zao Gongen statue!
    for xa, xb in [(-4.12, -2.28), (1.88, 3.32), (3.48, 4.58)]:
        yield "dark_wood", block(xa, xb, Y_DECK + 0.08, Y_EAVE - 0.62, -1.50, -1.38)
        yield "plaster", block(xa, xb, Y_EAVE - 0.62, Y_EAVE - 0.16, -1.48, -1.40)
    yield "plaster", block(-2.12, 1.72, Y_EAVE - 0.62, Y_EAVE - 0.16, -1.48, -1.40)
    # Hinged wooden shitomido lattice shutter propped open over the central bay!
    yield "renji", block(-2.05, 1.65, Y_EAVE - 0.66, Y_EAVE - 0.54, -2.45, -1.45)
    # Sacred Golden Zao Gongen Mountain-Ascetic Deity standing on a volcanic rock dais inside the cave shrine!
    yield "dais", block(-1.35, 1.35, Y_DECK + 0.08, Y_DECK + 0.72, 1.15, 2.55)
    yield "gold", taper_cylinder_y(0.0, 1.85, Y_DECK + 0.72, Y_DECK + 1.48, 0.42, 0.32, sections=12)
    yield "gold", taper_cylinder_y(0.0, 1.85, Y_DECK + 1.45, Y_DECK + 2.15, 0.30, 0.22, sections=12)
    # Flaming golden mandorla halo behind Zao Gongen
    prof_fl = [(-0.82, 0.0), (-0.95, 0.9), (-0.65, 1.8), (0.0, 2.25), (0.65, 1.8), (0.95, 0.9), (0.82, 0.0)]
    yield "gold", extrude_xy([(u, Y_DECK + 0.65 + v) for u, v in prof_fl], 2.22, 2.34)

    # Eaves beams & attic trusses
    for z in (-1.45, 3.10):
        yield "keta", block(-4.45, 4.95, Y_EAVE - 0.22, Y_EAVE + 0.06, z - 0.14, z + 0.14)
    for x in (-4.20, -2.20, -0.20, 1.80, 3.40):
        yield "truss", block(x - 0.12, x + 0.12, Y_EAVE - 0.02, Y_EAVE + 0.26, -1.45, 3.10)
        yield "king", block(x - 0.10, x + 0.10, Y_EAVE + 0.26, Y_EAVE + 2.65, 0.72, 0.92)
    yield "spine", block(-4.8, 4.8, Y_EAVE + 2.58, Y_EAVE + 2.86, 0.70, 0.94)

    # 5. Sweeping Heian Hiwadabuki Cypress-Bark Irimoya Roof Tucked Tightly Beneath the Overhanging Cliff Brow!
    yield from sori_roof(
        a=6.65,
        b=4.15,
        run=2.25,
        rise=1.45,
        y=Y_EAVE + 0.04,
        rows=13,
        corner_lift=0.68,
        tile_density=5.8,
        cx=0.25,
        cz=0.75,
        role_tile="brace",
        role_roll="dark_wood",
        include_rolls=False,
    )
    yield from irimoya_upper_gable(
        half_x=4.45,
        half_z=1.95,
        y_base=Y_EAVE + 1.46,
        rise=1.65,
        cx=0.25,
        cz=0.75,
        steps=13,
        role_roof="brace",
        role_gable="plaster",
        role_barge="dark_wood",
        role_ridge="dark_wood",
        role_gegyo="gold",
        ridge_extend=0.55,
    )


def members():
    """Yield watertight `(role, trimesh.Trimesh)` pairs for Mitokusan Nageire-dō Cliff Sanctuary."""
    yield from _volcanic_cliff_cavern_and_ledges()
    yield from _nageiredo_sanctuary_and_stilt_forest()
