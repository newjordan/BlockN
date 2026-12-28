"""Hōryū-ji Chūmon — Asuka Four-Bay Twin-Portal Inner Gate & Cloisters (Nara, c. 607 CE).

Features the iconic 4x3-bay twin-portal Asuka gate with central entasis pillar
(`chuo-bashira`) splitting the entrance into dual portals, flanking Nio guardian
niches behind vertical `renji` grilles, Asuka `kumo-hijiki` cloud-scroll brackets,
`manji-kuzushi` upper-storey fretwork veranda, sweeping double `irimoya` roofs
crowned with `shibi` horns, and twin flanking colonnaded `Kairo` cloister wings.
"""
from __future__ import annotations

import math
import numpy as np

from .neon_jp_kigumi import (
    ari_tsugi,
    block,
    cylinder_y,
    ensure_outward,
    extrude_xy,
    extrude_zy,
    irimoya_upper_gable,
    shibi_horn,
    solid,
    sori_roof,
    taper_cylinder_y,
    translate,
)

# Signature Asuka Central-Portal Entasis Column Head + Ari-tsugi Lintel + Cloud-Scroll Bracket
ASUKA_PORTAL_STATION = (0.0, 4.60, -3.40)

GATE_XS = (-6.0, -3.0, 0.0, 3.0, 6.0)
GATE_ZS = (-3.40, -1.15, 1.15, 3.40)
Y_PODIUM = 1.60
Y_EAVE1 = 5.45
Y_FLOOR2 = 7.45
Y_EAVE2 = 10.65


def _entasis_column(cx: float, cz: float, y0: float, y1: float, r_base: float = 0.25, role: str = "vermilion"):
    """Authentic Asuka entasis timber column: swells to 1/3 height, then tapers upward."""
    h = y1 - y0
    y_swell = y0 + h * 0.34
    r_max = r_base * 1.12
    r_top = r_base * 0.84
    # Granite foundation pad (soseki) with sculpted lotus collar
    yield "sangi", taper_cylinder_y(cx, cz, y0 - 0.16, y0 + 0.06, r_base * 1.48, r_base * 1.24, sections=14)
    yield role, taper_cylinder_y(cx, cz, y0 + 0.04, y_swell, r_base, r_max, sections=16)
    yield role, taper_cylinder_y(cx, cz, y_swell - 0.02, y1, r_max, r_top, sections=16)


def _kumo_hijiki_bracket(cx: float, y: float, cz: float, axis: str = "x", scale: float = 1.0):
    """Asuka-period cloud-scroll bracket (kumo-hijiki) with daito block, curved scrolls & makito."""
    s = scale
    # Daito (main bearing block) with tapered underside (kuri)
    yield "masu", block(cx - 0.26 * s, cx + 0.26 * s, y, y + 0.22 * s, cz - 0.26 * s, cz + 0.26 * s)
    yield "masu", block(cx - 0.30 * s, cx + 0.30 * s, y + 0.20 * s, y + 0.34 * s, cz - 0.30 * s, cz + 0.30 * s)

    # Sculpted cloud-scroll arm profile (symmetric stepped scroll curve)
    prof = [
        (-1.18 * s, 0.22 * s),
        (-1.18 * s, 0.44 * s),
        (-0.88 * s, 0.56 * s),
        (-0.46 * s, 0.52 * s),
        (0.0, 0.58 * s),
        (0.46 * s, 0.52 * s),
        (0.88 * s, 0.56 * s),
        (1.18 * s, 0.44 * s),
        (1.18 * s, 0.22 * s),
        (0.86 * s, 0.24 * s),
        (0.62 * s, 0.32 * s),
        (0.28 * s, 0.26 * s),
        (-0.28 * s, 0.26 * s),
        (-0.62 * s, 0.32 * s),
        (-0.86 * s, 0.24 * s),
    ]
    pts = [(u, y + v) for u, v in prof]
    if axis == "x":
        m = extrude_xy([(cx + u, v) for u, v in pts], cz - 0.13 * s, cz + 0.13 * s)
        yield "hijiki", m
        for dx in (-0.96 * s, 0.0, 0.96 * s):
            yield "makito", block(cx + dx - 0.14 * s, cx + dx + 0.14 * s, y + 0.50 * s, y + 0.68 * s, cz - 0.15 * s, cz + 0.15 * s)
    else:
        m = extrude_zy([(cz + u, v) for u, v in pts], cx - 0.13 * s, cx + 0.13 * s)
        yield "hijiki", m
        for dz in (-0.96 * s, 0.0, 0.96 * s):
            yield "makito", block(cx - 0.15 * s, cx + 0.15 * s, y + 0.50 * s, y + 0.68 * s, cz + dz - 0.14 * s, cz + dz + 0.14 * s)


def _asuka_portal_joinery(cx: float, y: float, cz: float):
    """Explicit interlocking Asuka central-column crown:
    entasis column capital + carved hozo tenon + dovetail ari-tsugi twin-portal lintel
    + saranuki capital plate + daito block + twin crossed kumo-hijiki cloud-scroll arms + shachi-sen pin!
    """
    # 1. Upper capital drum of the central column (vermilion) with recessed mortise cheek
    yield "hashira", taper_cylinder_y(cx, cz, y - 0.95, y - 0.02, 0.255, 0.235, sections=18)
    # Saranuki capital collar plate
    yield "sill", block(cx - 0.34, cx + 0.34, y - 0.06, y + 0.04, cz - 0.34, cz + 0.34)

    # 2. Twin-portal ari-tsugi dovetail lintel scarfed directly over the central pillar (x=0)!
    # Male half runs -X (west portal lintel), female half runs +X (east portal lintel)
    yield from ari_tsugi(
        cx,
        y + 0.04,
        cz,
        half_span=1.32,
        axis="x",
        width=0.34,
        height=0.34,
        role_male="ari_o",
        role_female="ari_me",
    )

    # 3. Vertical carved hozo tenon & locking shachi-sen pin piercing column -> lintel -> daito!
    yield "shachi_sen", block(cx - 0.065, cx + 0.065, y - 0.18, y + 0.66, cz - 0.065, cz + 0.065)

    # 4. Orthogonal cross tie-beam (nuki) entering from +Z interior bay with wedged kusabi collar
    yield "nuki", block(cx - 0.14, cx + 0.14, y + 0.06, y + 0.36, cz + 0.14, cz + 1.18)
    yield "kusabi", block(cx - 0.20, cx + 0.20, y + 0.12, y + 0.30, cz - 0.32, cz - 0.16)

    # 5. Crossed Asuka kumo-hijiki cloud-scroll bracket crowning the daito above the lintel
    yield from _kumo_hijiki_bracket(cx, y + 0.38, cz, axis="x", scale=1.08)
    yield from _kumo_hijiki_bracket(cx, y + 0.38, cz, axis="z", scale=0.92)


def _podium_and_steps():
    """Double-tiered Asuka tuff-stone platform (kidan) with front & rear grand granite stairs."""
    # Courtyard flagstone apron
    for ix in range(-18, 19, 2):
        for iz in range(-9, 10, 2):
            yield "flagstone", block(ix - 0.96, ix + 0.96, -0.18, 0.0, iz - 0.96, iz + 0.96)

    # Main gate stone podium (2 stepped tiers)
    for tier, (hx, hz, y0, y1) in enumerate([
        (7.45, 4.75, 0.0, 0.78),
        (7.05, 4.35, 0.78, Y_PODIUM),
    ]):
        # Ashlar stone perimeter blocks
        nx = 14
        for i in range(nx):
            xa = -hx + (2 * hx) * i / nx
            xb = -hx + (2 * hx) * (i + 1) / nx
            for side in (-1, 1):
                z0 = side * (hz - 0.42) if side > 0 else -hz
                z1 = hz if side > 0 else -hz + 0.42
                yield "ishi", block(xa + 0.02, xb - 0.02, y0, y1 - 0.08, z0, z1)
        nz = 8
        for j in range(nz):
            za = -hz + (2 * hz) * j / nz
            zb = -hz + (2 * hz) * (j + 1) / nz
            for side in (-1, 1):
                x0 = side * (hx - 0.42) if side > 0 else -hx
                x1 = hx if side > 0 else -hx + 0.42
                yield "ishi", block(x0, x1, y0, y1 - 0.08, za + 0.02, zb - 0.02)
        # Molded granite coping slab (kazura-ishi)
        yield "sangi", block(-hx - 0.08, hx + 0.08, y1 - 0.14, y1, -hz - 0.08, hz + 0.08)
        # Solid inner core fill
        yield "cellar", block(-hx + 0.42, hx - 0.42, y0, y1 - 0.14, -hz + 0.42, hz - 0.42)

    # Grand twin-portal stairs on front (-Z) and back (+Z)
    for side in (-1, 1):
        for s in range(7):
            sy0 = s * (Y_PODIUM / 7.0)
            sy1 = (s + 1) * (Y_PODIUM / 7.0)
            depth = 2.45 - s * 0.30
            z0 = side * (4.35) if side > 0 else -(4.35 + depth)
            z1 = side * (4.35 + depth) if side > 0 else -4.35
            yield "threshold", block(-3.55, 3.55, sy0, sy1, z0, z1)
        # Stepped stone cheek balustrades (mimishi)
        for sx in (-3.80, 3.80):
            z0, z1 = (4.35, 6.85) if side > 0 else (-6.85, -4.35)
            yield "sangi", block(sx - 0.24, sx + 0.24, 0.0, Y_PODIUM + 0.12, z0, z1)


def _nio_guardian(cx: float, cz: float, y0: float, role_body: str = "vermilion"):
    """Sculpted Asuka Kongorikishi (Nio) guardian statue standing on rock lotus dais inside outer bay."""
    # Rock dais
    yield "dais", taper_cylinder_y(cx, cz, y0, y0 + 0.42, 0.72, 0.56, sections=10)
    # Legs & stance
    for dx in (-0.20, 0.20):
        yield role_body, taper_cylinder_y(cx + dx, cz, y0 + 0.40, y0 + 1.48, 0.15, 0.12, sections=10)
    # Flowing loincloth skirt (mo)
    yield "gold", taper_cylinder_y(cx, cz, y0 + 1.12, y0 + 1.62, 0.38, 0.26, sections=12)
    # Muscular torso
    yield role_body, taper_cylinder_y(cx, cz, y0 + 1.56, y0 + 2.38, 0.25, 0.35, sections=12)
    # Raised & lowered arms
    yield role_body, block(cx - 0.54, cx - 0.26, y0 + 2.08, y0 + 2.66, cz - 0.18, cz + 0.10)
    yield role_body, block(cx + 0.26, cx + 0.54, y0 + 1.66, y0 + 2.28, cz - 0.18, cz + 0.10)
    # Fierce head & topknot
    yield role_body, taper_cylinder_y(cx, cz, y0 + 2.38, y0 + 2.74, 0.17, 0.15, sections=12)
    yield "hair", taper_cylinder_y(cx, cz, y0 + 2.72, y0 + 2.94, 0.14, 0.06, sections=10)
    # Celestial billowing scarf (tenne) arch behind shoulders
    yield "gold", block(cx - 0.62, cx + 0.62, y0 + 2.76, y0 + 2.88, cz + 0.16, cz + 0.26)
    for dx in (-0.58, 0.58):
        yield "gold", block(cx + dx - 0.06, cx + dx + 0.06, y0 + 1.25, y0 + 2.82, cz + 0.14, cz + 0.24)


def _lower_storey():
    """4x3-bay lower storey: 20 entasis columns, central twin portals, Nio niches & renji grilles."""
    sx, sy, sz = ASUKA_PORTAL_STATION

    # 5x4 grid of entasis columns (20 columns)
    for ix, x in enumerate(GATE_XS):
        for iz, z in enumerate(GATE_ZS):
            # Central front portal column gets the explicit joinery head up to y=Y_EAVE1
            if abs(x - sx) < 1e-4 and abs(z - sz) < 1e-4:
                yield from _entasis_column(x, z, Y_PODIUM, sy - 0.92, r_base=0.26, role="vermilion")
                yield from _asuka_portal_joinery(sx, sy, sz)
            else:
                yield from _entasis_column(x, z, Y_PODIUM, Y_EAVE1 - 0.55, r_base=0.25, role="vermilion")
                # Perimeter columns carry Asuka kumo-hijiki brackets
                if ix in (0, 4) or iz in (0, 3):
                    yield from _kumo_hijiki_bracket(x, Y_EAVE1 - 0.58, z, axis="x", scale=0.96)
                    if iz in (0, 3):
                        yield from _kumo_hijiki_bracket(x, Y_EAVE1 - 0.58, z, axis="z", scale=0.84)

    # Perimeter horizontal beams (kashiranuki & keta) along front/back and sides
    for z in (GATE_ZS[0], GATE_ZS[-1]):
        for xa, xb in ((-6.0, -3.0), (3.0, 6.0)):
            yield "keta", block(xa, xb, Y_EAVE1 - 0.72, Y_EAVE1 - 0.38, z - 0.17, z + 0.17)
        # Rear central portals get standard lintels; front central portals use ari_tsugi!
        if z > 0:
            yield "keta", block(-3.0, 3.0, Y_EAVE1 - 0.72, Y_EAVE1 - 0.38, z - 0.17, z + 0.17)
        else:
            # Outer segments connecting the ari_tsugi span (-1.32..1.32) to x=±3.0
            yield "keta", block(-3.0, -1.32, sy + 0.04, sy + 0.38, z - 0.17, z + 0.17)
            yield "keta", block(1.32, 3.0, sy + 0.04, sy + 0.38, z - 0.17, z + 0.17)
        # Upper eaves plate (gagyu) over makito blocks
        yield "girder", block(-6.45, 6.45, Y_EAVE1 - 0.04, Y_EAVE1 + 0.24, z - 0.18, z + 0.18)

    for x in (GATE_XS[0], GATE_XS[-1]):
        yield "keta", block(x - 0.17, x + 0.17, Y_EAVE1 - 0.72, Y_EAVE1 - 0.38, -3.40, 3.40)
        yield "girder", block(x - 0.18, x + 0.18, Y_EAVE1 - 0.04, Y_EAVE1 + 0.24, -3.85, 3.85)

    # Interior rainbow crossbeams (koryo) spanning front-to-back & side-to-side
    for x in GATE_XS:
        yield "beam", block(x - 0.16, x + 0.16, Y_EAVE1 - 0.45, Y_EAVE1 - 0.05, -3.40, 3.40)
    for z in GATE_ZS[1:-1]:
        yield "beam", block(-6.0, 6.0, Y_EAVE1 - 0.50, Y_EAVE1 - 0.12, z - 0.15, z + 0.15)

    # Outer bays (x in [-6,-3] and [3,6]): white plaster side/rear walls + heavy vertical renji grilles on front!
    for side_x in (-1, 1):
        xa, xb = (3.0, 6.0) if side_x > 0 else (-6.0, -3.0)
        cx_bay = 0.5 * (xa + xb)
        # Outer gable end wall (white plaster with vermilion waist rail)
        xe = side_x * 6.0
        yield "plaster", block(xe - 0.10, xe + 0.10, Y_PODIUM + 0.15, Y_EAVE1 - 0.65, -3.20, 3.20)
        yield "nuki", block(xe - 0.16, xe + 0.16, Y_PODIUM + 1.55, Y_PODIUM + 1.78, -3.40, 3.40)
        # Rear wall of Nio bay
        yield "plaster", block(xa + 0.18, xb - 0.18, Y_PODIUM + 0.15, Y_EAVE1 - 0.65, 3.30, 3.50)
        # Inner partition separating Nio bay from central twin passages
        xi = side_x * 3.0
        yield "plaster", block(xi - 0.09, xi + 0.09, Y_PODIUM + 0.15, Y_EAVE1 - 0.65, -3.15, 3.15)
        # Front vertical timber lattice grille (renji-koshi) protecting the Nio guardian!
        yield "sill", block(xa + 0.12, xb - 0.12, Y_PODIUM, Y_PODIUM + 0.52, -3.52, -3.28)
        yield "sill", block(xa + 0.12, xb - 0.12, Y_EAVE1 - 0.92, Y_EAVE1 - 0.72, -3.52, -3.28)
        for k in range(9):
            gx = xa + 0.34 + k * (2.32 / 8.0)
            yield "renji", block(gx - 0.055, gx + 0.055, Y_PODIUM + 0.50, Y_EAVE1 - 0.90, -3.46, -3.34)
        # Nio Guardian statue inside the bay (Agyo vermilion on right, Ungyo dark bronze on left)
        yield from _nio_guardian(cx_bay, -0.45, Y_PODIUM, role_body="vermilion" if side_x > 0 else "bronze")

    # Twin heavy panelled cedar portal leaves (ajar open inward along central bays!)
    for portal_side in (-1, 1):
        # Hinged on outer jambs (±3.0) and swung open into the passage
        hinge_x = portal_side * 2.78
        yield "dark_wood", block(hinge_x - 0.10, hinge_x + 0.10, Y_PODIUM + 0.06, Y_EAVE1 - 0.85, -3.10, -1.65)
        for py in (Y_PODIUM + 0.65, Y_PODIUM + 1.85, Y_PODIUM + 3.05):
            yield "gold", block(hinge_x - 0.13, hinge_x + 0.13, py - 0.09, py + 0.09, -2.95, -1.80)


def _manji_kuzushi_balustrade(x0: float, x1: float, y: float, z: float, axis: str = "x"):
    """Asuka swastika-fret (manji-kuzushi) balcony balustrade + inverted-V cloud struts (jinji-zuka)."""
    # Supporting floor deck strip & handrails
    if axis == "x":
        yield "vermilion", block(x0, x1, y, y + 0.12, z - 0.10, z + 0.10)
        yield "vermilion", block(x0, x1, y + 0.44, y + 0.54, z - 0.08, z + 0.08)
        yield "vermilion", block(x0 - 0.25, x1 + 0.25, y + 0.84, y + 0.96, z - 0.11, z + 0.11)
        n = max(4, round((x1 - x0) / 0.85))
        for i in range(n + 1):
            px = x0 + (x1 - x0) * i / n
            yield "vermilion", block(px - 0.05, px + 0.05, y + 0.08, y + 0.88, z - 0.06, z + 0.06)
            if i < n:
                mx = px + 0.5 * (x1 - x0) / n
                # Stepped fretwork bars
                yield "vermilion", block(px + 0.08, mx + 0.04, y + 0.24, y + 0.31, z - 0.05, z + 0.05)
                yield "vermilion", block(mx - 0.04, px + (x1 - x0) / n - 0.08, y + 0.62, y + 0.69, z - 0.05, z + 0.05)
                yield "vermilion", block(mx - 0.04, mx + 0.04, y + 0.24, y + 0.69, z - 0.05, z + 0.05)
    else:
        yield "vermilion", block(z - 0.10, z + 0.10, y, y + 0.12, x0, x1)
        yield "vermilion", block(z - 0.08, z + 0.08, y + 0.44, y + 0.54, x0, x1)
        yield "vermilion", block(z - 0.11, z + 0.11, y + 0.84, y + 0.96, x0 - 0.25, x1 + 0.25)
        n = max(3, round((x1 - x0) / 0.85))
        for i in range(n + 1):
            pz = x0 + (x1 - x0) * i / n
            yield "vermilion", block(z - 0.06, z + 0.06, y + 0.08, y + 0.88, pz - 0.05, pz + 0.05)
            if i < n:
                mz = pz + 0.5 * (x1 - x0) / n
                yield "vermilion", block(z - 0.05, z + 0.05, y + 0.24, y + 0.31, pz + 0.08, mz + 0.04)
                yield "vermilion", block(z - 0.05, z + 0.05, y + 0.62, y + 0.69, mz - 0.04, pz + (x1 - x0) / n - 0.08)
                yield "vermilion", block(z - 0.05, z + 0.05, y + 0.24, y + 0.69, mz - 0.04, mz + 0.04)


def _upper_storey_and_roofs():
    """Lower sweeping sori skirt + 4x2-bay upper storey with manji-kuzushi veranda + grand irimoya roof."""
    # Lower roof skirt (deep Asuka eaves overhang)
    yield from sori_roof(
        a=9.65,
        b=6.75,
        run=4.25,
        rise=2.35,
        y=Y_EAVE1 + 0.12,
        rows=8,
        corner_lift=0.68,
        tile_density=3.6,
    )

    # Upper storey timber deck & perimeter joists
    for ix in range(-9, 10):
        yield "joist", block(ix * 0.55 - 0.08, ix * 0.55 + 0.08, Y_FLOOR2 - 0.28, Y_FLOOR2 - 0.08, -3.25, 3.25)
    yield "board", block(-5.25, 5.25, Y_FLOOR2 - 0.08, Y_FLOOR2 + 0.06, -3.25, 3.25)

    # Manji-kuzushi swastika-fret veranda railing encircling upper storey!
    yield from _manji_kuzushi_balustrade(-5.18, 5.18, Y_FLOOR2 + 0.06, -3.18, axis="x")
    yield from _manji_kuzushi_balustrade(-5.18, 5.18, Y_FLOOR2 + 0.06, 3.18, axis="x")
    yield from _manji_kuzushi_balustrade(-3.18, 3.18, Y_FLOOR2 + 0.06, -5.18, axis="z")
    yield from _manji_kuzushi_balustrade(-3.18, 3.18, Y_FLOOR2 + 0.06, 5.18, axis="z")

    # Upper storey 4x2-bay entasis columns & plaster walls
    uxs = (-4.40, -2.20, 0.0, 2.20, 4.40)
    uzs = (-2.30, 0.0, 2.30)
    for ix, x in enumerate(uxs):
        for iz, z in enumerate(uzs):
            if ix in (0, 4) or iz in (0, 2):
                yield from _entasis_column(x, z, Y_FLOOR2 + 0.04, Y_EAVE2 - 0.52, r_base=0.20, role="vermilion")
                yield from _kumo_hijiki_bracket(x, Y_EAVE2 - 0.54, z, axis="x", scale=0.84)
                if iz in (0, 2):
                    yield from _kumo_hijiki_bracket(x, Y_EAVE2 - 0.54, z, axis="z", scale=0.74)

    # Upper white plaster enclosure & renji lattice windows
    for side in (-1, 1):
        z = side * 2.30
        yield "plaster", block(-4.32, 4.32, Y_FLOOR2 + 0.08, Y_EAVE2 - 0.60, z - 0.08, z + 0.08)
        # Upper latticed clerestory windows
        for wx in (-3.30, -1.10, 1.10, 3.30):
            yield "sill", block(wx - 0.68, wx + 0.68, Y_FLOOR2 + 1.12, Y_FLOOR2 + 1.24, z - 0.14, z + 0.14)
            yield "sill", block(wx - 0.68, wx + 0.68, Y_FLOOR2 + 2.18, Y_FLOOR2 + 2.30, z - 0.14, z + 0.14)
            for k in range(5):
                gx = wx - 0.52 + k * 0.26
                yield "renji", block(gx - 0.04, gx + 0.04, Y_FLOOR2 + 1.22, Y_FLOOR2 + 2.20, z - 0.11, z + 0.11)
        # Upper eaves plates
        yield "keta", block(-4.65, 4.65, Y_EAVE2 - 0.68, Y_EAVE2 - 0.42, z - 0.14, z + 0.14)
        yield "girder", block(-4.85, 4.85, Y_EAVE2 - 0.04, Y_EAVE2 + 0.20, z - 0.15, z + 0.15)

    for side in (-1, 1):
        x = side * 4.40
        yield "plaster", block(x - 0.08, x + 0.08, Y_FLOOR2 + 0.08, Y_EAVE2 - 0.60, -2.22, 2.22)
        yield "keta", block(x - 0.14, x + 0.14, Y_EAVE2 - 0.68, Y_EAVE2 - 0.42, -2.55, 2.55)
        yield "girder", block(x - 0.15, x + 0.15, Y_EAVE2 - 0.04, Y_EAVE2 + 0.20, -2.75, 2.75)

    # Interior double-tier attic rainbow truss (niju-koryo)
    for x in (-2.20, 0.0, 2.20):
        yield "beam", block(x - 0.15, x + 0.15, Y_EAVE2 - 0.35, Y_EAVE2 + 0.05, -2.30, 2.30)
        yield "king", block(x - 0.12, x + 0.12, Y_EAVE2 + 0.05, Y_EAVE2 + 2.40, -0.12, 0.12)
        yield "beam", block(x - 0.12, x + 0.12, Y_EAVE2 + 1.45, Y_EAVE2 + 1.75, -1.55, 1.55)
        for sz in (-1.20, 1.20):
            yield "truss", block(x - 0.10, x + 0.10, Y_EAVE2 + 0.05, Y_EAVE2 + 1.48, sz - 0.10, sz + 0.10)
    yield "spine", block(-4.40, 4.40, Y_EAVE2 + 2.32, Y_EAVE2 + 2.66, -0.14, 0.14)

    # Upper main hip skirt & grand Asuka irimoya gable crown
    yield from sori_roof(
        a=7.85,
        b=5.55,
        run=3.15,
        rise=1.95,
        y=Y_EAVE2 + 0.12,
        rows=7,
        corner_lift=0.66,
        tile_density=3.8,
    )
    yield from irimoya_upper_gable(
        half_x=4.70,
        half_z=2.40,
        y_base=Y_EAVE2 + 2.02,
        rise=2.65,
        steps=9,
        ridge_extend=0.95,
    )
    # Pair of bronze-gilt Asuka shibi horns crowning the main ridge
    y_ridge = Y_EAVE2 + 2.02 + 2.65 + 0.25
    yield from shibi_horn(-5.25, y_ridge, 0.0, facing=-1, scale=1.05, role="gold")
    yield from shibi_horn(5.25, y_ridge, 0.0, facing=1, scale=1.05, role="gold")


def _kairo_cloister_wings():
    """Symmetrical flanking Asuka Kairo colonnaded cloister galleries extending along ±X."""
    y_kpod = 0.85
    y_keave = 4.25
    for side in (-1, 1):
        # 4 bays per cloister wing: x = 7.45 .. 17.85
        xs = [side * (7.6 + i * 2.55) for i in range(5)]
        x_lo, x_hi = min(xs) - 0.45, max(xs) + 0.45
        # Stone plinth
        yield "ishi", block(x_lo, x_hi, 0.0, y_kpod - 0.10, -2.25, 2.25)
        yield "sangi", block(x_lo - 0.06, x_hi + 0.06, y_kpod - 0.10, y_kpod, -2.32, 2.32)
        # Front & rear colonnade entasis columns
        for x in xs:
            for z in (-1.75, 1.75):
                yield from _entasis_column(x, z, y_kpod, y_keave - 0.42, r_base=0.18, role="vermilion")
                yield from _kumo_hijiki_bracket(x, y_keave - 0.44, z, axis="x", scale=0.72)
            # Transverse rainbow beam across cloister corridor
            yield "beam", block(x - 0.12, x + 0.12, y_keave - 0.35, y_keave - 0.05, -1.75, 1.75)
            yield "king", block(x - 0.09, x + 0.09, y_keave - 0.05, y_keave + 1.30, -0.09, 0.09)
        # Rear cloister plaster wall & front lattice rail (renji-mado)
        yield "plaster", block(x_lo + 0.20, x_hi - 0.20, y_kpod + 0.10, y_keave - 0.50, 1.68, 1.84)
        for z in (-1.75, 1.75):
            yield "keta", block(x_lo, x_hi, y_keave - 0.54, y_keave - 0.32, z - 0.13, z + 0.13)
            yield "girder", block(x_lo - 0.15, x_hi + 0.15, y_keave - 0.02, y_keave + 0.18, z - 0.14, z + 0.14)
        # Front timber window grille along the outer courtyard face
        for i in range(4):
            xa, xb = min(xs[i], xs[i + 1]), max(xs[i], xs[i + 1])
            yield "plaster", block(xa + 0.16, xb - 0.16, y_kpod + 0.08, y_kpod + 1.15, -1.82, -1.68)
            yield "sill", block(xa + 0.14, xb - 0.14, y_kpod + 1.15, y_kpod + 1.28, -1.86, -1.64)
            for k in range(7):
                gx = xa + 0.32 + k * ((xb - xa - 0.64) / 6.0)
                yield "renji", block(gx - 0.04, gx + 0.04, y_kpod + 1.26, y_keave - 0.56, -1.80, -1.70)
        # Curved pitched tiled roof over each cloister wing
        cx_w = 0.5 * (x_lo + x_hi)
        hx_w = 0.5 * (x_hi - x_lo)
        yield from irimoya_upper_gable(
            half_x=hx_w,
            half_z=3.05,
            y_base=y_keave + 0.12,
            rise=1.78,
            cx=cx_w,
            cz=0.0,
            steps=8,
            ridge_extend=0.35,
        )


def members():
    """Yield watertight `(role, trimesh.Trimesh)` pairs for Hōryū-ji Chūmon & Cloisters."""
    yield from _podium_and_steps()
    yield from _lower_storey()
    yield from _upper_storey_and_roofs()
    yield from _kairo_cloister_wings()
