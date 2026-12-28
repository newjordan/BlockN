"""Uzbekistan Khiva Juma Hypostyle Carved-Elm Silk Road Mosque & Turquoise Minaret (Itchan Kala, UNESCO).

Monumental Silk Road Central Asian hypostyle timber sanctuary in Y-up metres:
- Vast flat-roofed prayer hall (30 m x 24 m) borne on a forest of 96 turned & carved elm columns (ustun)
  with bulbous lower ko'za vases, marble tosh-kursi bases, stepped muqarnas wooden capitals & winged qosh bolsters
- Two sunlit rectangular open-sky light-well courtyards pierced straight through the beamed cedar roof deck
  illuminating an octagonal turquoise-tiled courtyard water basin (hauz) and the carved elm column forest
- Baked-ochre Khorezm brick enclosure with recessed arched blind niches, glazed turquoise-and-cobalt tiled
  entrance portal (darvoza), and sculpted wooden-and-majolica South Qibla Mihrab prayer niche
- Towering 30-metre tapering Khiva Juma Minaret banded in turquoise, cobalt & white glazed Khorezm tile rings!
"""
from math import cos, pi, sin

import numpy as np
import trimesh

from core.architectural_geometry import extrude_profile
from .kigumi import _U, _V, _W, block, solid


def hex_solid(vertices):
    m = solid(vertices)
    if m.volume < 0.0:
        m.invert()
    return m


def cylinder_y(radius, y0, y1, x=0.0, z=0.0, sections=12):
    m = trimesh.creation.cylinder(radius=radius, height=y1 - y0, sections=sections)
    m.apply_transform(trimesh.transformations.rotation_matrix(pi / 2.0, [1.0, 0.0, 0.0]))
    m.apply_translation([x, 0.5 * (y0 + y1), z])
    return m


def _beam_between(p0, p1, w=0.16, h=0.16):
    p0 = np.asarray(p0, dtype=float)
    p1 = np.asarray(p1, dtype=float)
    d = p1 - p0
    length = float(np.linalg.norm(d))
    ax = d / length
    up = np.array([0.0, 1.0, 0.0]) if abs(ax[1]) < 0.92 else np.array([1.0, 0.0, 0.0])
    s1 = np.cross(ax, up)
    s1 /= np.linalg.norm(s1)
    s2 = np.cross(s1, ax)
    s2 /= np.linalg.norm(s2)
    pts = (
        p0[None, :]
        + np.outer(_U * length, ax)
        + np.outer((_V - 0.5) * h, s2)
        + np.outer((_W - 0.5) * w, s1)
    )
    return hex_solid(pts)


def khiva_muqarnas_ustun_joint():
    """Precision Khorezm Silk Road marble base, carved elm ustun shaft, muqarnas capital, qosh bolster & ceiling beams!

    Strictly disjoint interlocking solids:
    - Carved marble pedestal (stone_base, y=0.0..0.46)
    - Turned carved black-elm column (ustun, y=0.46..2.22) with bulbous lower ko'za vase & top centering tenon
      (x=[-0.08, 0.08], z=[-0.08, 0.08], y=[1.96, 2.22])
    - Stepped 3-tier octagonal wooden muqarnas stalactite capital (muqarnas, y=1.96..2.36) mortised over tenon!
    - Broad scrolled wooden bolster corbel (qosh, x=[-0.92, 0.92], y=[2.36, 2.64]) seated squarely atop capital!
    - Primary longitudinal cedar ceiling girder (girder, along X, y=[2.64, 2.94]) & twin cross rafters (rafter, along Z)!
    """
    # 1. Carved marble base plinth (tosh-kursi, y=0.0..0.46)
    yield 'stone_base', block(-0.26, 0.26, 0.00, 0.24, -0.26, 0.26)
    yield 'stone_base', cylinder_y(0.22, 0.24, 0.46, x=0.0, z=0.0, sections=12)

    # 2. Turned carved elm column shaft (ustun, y=0.46..2.22) with bulbous ko'za vase & central top tenon!
    yield 'ustun', cylinder_y(0.24, 0.46, 0.78, x=0.0, z=0.0, sections=12)
    yield 'ustun', cylinder_y(0.16, 0.78, 1.96, x=0.0, z=0.0, sections=12)
    yield 'ustun', block(-0.08, 0.08, 1.96, 2.22, -0.08, 0.08)

    # 3. Stepped wooden muqarnas stalactite capital (y=1.96..2.36) housing the column tenon cleanly!
    # Lower flaring tier split around central tenon (x/z outside [-0.08, 0.08]) + solid crown cap (y=2.22..2.36)!
    muq_prof = [
        (-0.22, 1.96), (-0.08, 1.96), (-0.08, 2.22), (0.08, 2.22),
        (0.08, 1.96), (0.22, 1.96), (0.34, 2.24), (0.34, 2.36),
        (-0.34, 2.36), (-0.34, 2.24),
    ]
    yield 'muqarnas', extrude_profile(muq_prof, 0.16)
    for sz in (-1, 1):
        z0, z1 = sorted([sz * 0.08, sz * 0.26])
        yield 'muqarnas', block(-0.26, 0.26, 1.96, 2.36, z0, z1)

    # 4. Winged double-scrolled Khiva bolster bracket (qosh, x=[-0.92, 0.92], y=[2.36, 2.64])
    qosh_prof = [
        (-0.42, 2.36), (0.42, 2.36), (0.92, 2.52), (0.92, 2.64),
        (-0.92, 2.64), (-0.92, 2.52),
    ]
    yield 'qosh', extrude_profile(qosh_prof, 0.26)

    # 5. Primary cedar ceiling girder along X (y=[2.64, 2.94]) & twin transverse rafters along Z (y=[2.94, 3.12])!
    yield 'girder', block(-1.35, 1.35, 2.64, 2.94, -0.14, 0.14)
    for rx in (-0.52, 0.52):
        yield 'rafter', block(rx - 0.09, rx + 0.09, 2.94, 3.12, -1.15, 1.15)


def _ustun_column(cx, cz, y0, y_beam):
    """Turned carved black-elm Khiva ustun column on marble base with bulbous vase, muqarnas capital & qosh bolster."""
    yield 'stone_base', block(cx - 0.24, cx + 0.24, y0, y0 + 0.34, cz - 0.24, cz + 0.24)
    yield 'ustun', cylinder_y(0.22, y0 + 0.34, y0 + 0.72, x=cx, z=cz, sections=10)
    yield 'ustun', cylinder_y(0.14, y0 + 0.72, y_beam - 0.62, x=cx, z=cz, sections=10)
    yield 'muqarnas', cylinder_y(0.26, y_beam - 0.62, y_beam - 0.28, x=cx, z=cz, sections=8)
    yield 'qosh', block(cx - 0.68, cx + 0.68, y_beam - 0.28, y_beam, cz - 0.18, cz + 0.18)


def _hypostyle_elm_hall_and_lightwells():
    """30m x 24m Khiva Juma hypostyle carved-elm column hall, twin sunlit skylight wells, hauz pool & Qibla Mihrab."""
    # Desert courtyard & paved Itchan Kala stone floor
    yield 'ground', block(-22.0, 22.0, -0.35, 0.0, -21.0, 19.0)
    hw, hd = 14.8, 11.8
    y0 = 0.0
    y_beam = 4.95
    y_roof = 5.48
    yield 'brickFloor', block(-hw, hw, 0.0, 0.32, -hd, hd)

    # 1. FOREST OF CARVED ELM COLUMNS (USTUN, 11 x 9 grid = 99 positions, omitting twin sunlit skylight courtyards!)
    col_xs = np.linspace(-12.6, 12.6, 11)
    col_zs = np.linspace(-9.6, 9.6, 9)
    # Two iconic open-sky rectangular skylight wells (light wells) at:
    # West well: x in [-6.8, -1.6], z in [-3.4, 3.4]; East well: x in [1.6, 6.8], z in [-3.4, 3.4]!
    def _in_well(x, z):
        in_w = (-6.4 < x < -2.0) and (-3.0 < z < 3.0)
        in_e = (2.0 < x < 6.4) and (-3.0 < z < 3.0)
        return in_w or in_e

    for cx in col_xs:
        for cz in col_zs:
            if _in_well(cx, cz):
                continue
            yield from _ustun_column(cx, cz, 0.32, y_beam)

    # Twin sunken turquoise-tiled ablution courtyard basins (hauz) gleaming directly beneath the two open skylights!
    for wx in (-4.2, 4.2):
        yield 'turquoise', block(wx - 1.55, wx + 1.55, 0.32, 0.64, -1.55, 1.55)
        yield 'water', block(wx - 1.32, wx + 1.32, 0.48, 0.66, -1.32, 1.32)

    # 2. CONTINUOUS BEAMED CEDAR CEILING GRID (TO'SIN GIRDERS & RAFTERS) WITH TWIN OPEN SKYLIGHT WELLS!
    # Longitudinal girders along X (skipping open wells!)
    for cz in col_zs:
        for i in range(len(col_xs) - 1):
            xa, xb = col_xs[i], col_xs[i + 1]
            xm = 0.5 * (xa + xb)
            if _in_well(xm, cz):
                continue
            yield 'girder', block(xa - 0.14, xb + 0.14, y_beam, y_beam + 0.28, cz - 0.14, cz + 0.14)
    # Close-spaced transverse ceiling rafters along Z + flat baked-earth Khorezm roof deck tiles!
    for i in range(len(col_xs) - 1):
        xa, xb = col_xs[i], col_xs[i + 1]
        for j in range(len(col_zs) - 1):
            za, zb = col_zs[j], col_zs[j + 1]
            xm, zm = 0.5 * (xa + xb), 0.5 * (za + zb)
            if _in_well(xm, zm):
                continue
            # 3 parallel cedar rafters per bay
            for rx in np.linspace(xa + 0.35, xb - 0.35, 3):
                yield 'rafter', block(rx - 0.08, rx + 0.08, y_beam + 0.26, y_beam + 0.42, za, zb)
            # Flat mudbrick roof deck slab cleanly tiling every covered bay!
            yield ('roofEarth' if (i + j) % 2 == 0 else 'roofEarthDark'), block(xa, xb, y_beam + 0.42, y_roof, za, zb)
    # Outer perimeter roof apron bridging outer columns to enclosing Khorezm brick walls!
    for sz in (-1, 1):
        z0, z1 = sorted([sz * 9.6, sz * (hd + 0.1)])
        yield 'roofEarth', block(-hw, hw, y_beam + 0.42, y_roof, z0, z1)
    for sx in (-1, 1):
        x0, x1 = sorted([sx * 12.6, sx * (hw + 0.1)])
        yield 'roofEarth', block(x0, x1, y_beam + 0.42, y_roof, -9.6, 9.6)

    # Raised carved timber-and-turquoise skylight coaming parapets ringing both open-sky light wells!
    for wx0, wx1 in ((-7.56, -2.52), (2.52, 7.56)):
        wz0, wz1 = -2.40, 2.40
        for sz in (wz0, wz1):
            yield 'brick', block(wx0 - 0.25, wx1 + 0.25, y_roof, y_roof + 0.72, sz - 0.22, sz + 0.22)
            yield 'turquoise', block(wx0 - 0.28, wx1 + 0.28, y_roof + 0.72, y_roof + 0.90, sz - 0.24, sz + 0.24)
        for sx in (wx0, wx1):
            yield 'brick', block(sx - 0.22, sx + 0.22, y_roof, y_roof + 0.72, wz0 - 0.25, wz1 + 0.25)
            yield 'turquoise', block(sx - 0.24, sx + 0.24, y_roof + 0.72, y_roof + 0.90, wz0 - 0.28, wz1 + 0.28)

    # 3. KHOREZM BAKED-BRICK PERIMETER ENCLOSURE WALLS, BLIND NICHES, GLAZED PORTAL & QIBLA MIHRAB!
    y_wall = 6.25
    # North Front Wall (-Z = -hd) with grand turquoise-and-cobalt tiled Pishtaq Entrance Portal (Darvoza)!
    yield 'brick', block(-hw - 0.35, -2.45, 0.0, y_wall, -hd - 0.45, -hd + 0.25)
    yield 'brick', block( 2.45,  hw + 0.35, 0.0, y_wall, -hd - 0.45, -hd + 0.25)
    # Recessed blind brick arches articulating the front facade flanks!
    for bx in (-11.2, -7.8, -4.6, 4.6, 7.8, 11.2):
        yield 'brickDark', block(bx - 1.15, bx + 1.15, 0.85, 4.65, -hd - 0.52, -hd - 0.32)
        yield 'turquoise', block(bx - 1.25, bx + 1.25, 4.65, 4.92, -hd - 0.54, -hd - 0.32)
    # Monumental Khiva Glazed Pishtaq Entrance Portal (x = -2.85..2.85, y = 0..8.65, z = -hd - 0.75)
    yield 'brick', block(-2.95, -1.65, 0.0, 8.65, -hd - 0.85, -hd + 0.25)
    yield 'brick', block( 1.65,  2.95, 0.0, 8.65, -hd - 0.85, -hd + 0.25)
    yield 'brick', block(-2.95,  2.95, 4.95, 8.65, -hd - 0.85, -hd + 0.25)
    # Shimmering cobalt & turquoise majolica tile framing around the Pishtaq portal!
    yield 'cobalt', block(-3.05, 3.05, 8.15, 8.75, -hd - 0.92, -hd - 0.75)
    yield 'turquoise', block(-2.95, -2.55, 0.0, 8.15, -hd - 0.92, -hd - 0.75)
    yield 'turquoise', block( 2.55,  2.95, 0.0, 8.15, -hd - 0.92, -hd - 0.75)
    yield 'turquoise', block(-2.55,  2.55, 5.25, 5.75, -hd - 0.92, -hd - 0.75)
    # Carved ancient wooden double entrance doors (darvoza) set inside the Pishtaq niche!
    yield 'ustun', block(-1.60, -0.06, 0.32, 4.55, -hd - 0.28, -hd - 0.08)
    yield 'ustun', block( 0.06,  1.60, 0.32, 4.55, -hd - 0.28, -hd - 0.08)

    # South Qibla Wall (+Z = +hd), East (+X) & West (-X) Brick Walls with continuous turquoise crenellation band!
    yield 'brick', block(-hw - 0.35, hw + 0.35, 0.0, y_wall, hd - 0.25, hd + 0.45)
    for sx in (-1, 1):
        yield 'brick', block(sx * hw - 0.35, sx * hw + 0.35, 0.0, y_wall, -hd - 0.35, hd + 0.35)
        for bz in np.linspace(-8.8, 8.8, 6):
            yield 'brickDark', block(sx * (hw + 0.28) - 0.12, sx * (hw + 0.28) + 0.12, 0.95, 4.55, bz - 1.10, bz + 1.10)
    # Continuous cobalt-and-turquoise ceramic tile frieze running along the upper roof parapet!
    for sz in (-hd - 0.35, hd + 0.35):
        yield 'turquoise', block(-hw - 0.42, hw + 0.42, y_wall - 0.32, y_wall + 0.08, sz - 0.14, sz + 0.14)
    for sx in (-hw - 0.35, hw + 0.35):
        yield 'turquoise', block(sx - 0.14, sx + 0.14, y_wall - 0.32, y_wall + 0.08, -hd - 0.42, hd + 0.42)

    # Sculpted Turquoise-and-Cobalt Qibla Mihrab Prayer Niche & Carved Wooden Minbar Pulpit inside South Wall (+Z)!
    yield 'cobalt', block(-2.25, 2.25, 0.32, 4.75, hd - 0.62, hd - 0.24)
    yield 'turquoise', block(-1.75, 1.75, 0.55, 4.25, hd - 0.72, hd - 0.56)
    yield 'gold', block(-1.25, 1.25, 0.85, 3.65, hd - 0.76, hd - 0.68)
    # Stepped carved walnut Minbar pulpit right beside the Mihrab!
    for k in range(5):
        yield 'ustun', block(2.65, 3.85, 0.32, 0.75 + k * 0.42, hd - 2.6 + k * 0.38, hd - 2.22 + k * 0.38)
    yield 'qosh', block(2.65, 3.85, 0.32, 3.85, hd - 0.72, hd - 0.28)


def _khiva_turquoise_minaret():
    """Towering 30-metre tapering Khiva Juma Minaret banded in turquoise, cobalt & white glazed Khorezm tiles!"""
    # Positioned proudly right beside the front-right corner of the mosque (mx = 12.2, mz = -14.8)!
    mx, mz = 11.4, -14.2
    # Stepped octagonal baked-brick base plinth (y = 0.0 .. 2.8 m)
    yield 'brickDark', cylinder_y(3.35, 0.0, 1.45, x=mx, z=mz, sections=8)
    yield 'brick', cylinder_y(2.95, 1.45, 2.85, x=mx, z=mz, sections=16)

    # Tapering cylindrical minaret shaft (22 stacked decorative rings rising from y = 2.85 .. 25.2 m!)
    # Alternating warm baked Khorezm brick with shimmering turquoise, cobalt & white ceramic rings!
    n_rings = 22
    for j in range(n_rings):
        t0, t1 = j / n_rings, (j + 1) / n_rings
        ya = 2.85 + 22.35 * t0
        yb = 2.85 + 22.35 * t1
        r0 = 2.65 - 1.25 * t0
        r1 = 2.65 - 1.25 * t1
        if j in (2, 6, 10, 14, 18, 21):
            role = 'turquoise'
        elif j in (3, 11, 19):
            role = 'cobalt'
        elif j in (7, 15):
            role = 'whiteTile'
        else:
            role = 'brick' if j % 2 == 0 else 'brickDark'
        for k in range(16):
            a0 = 2.0 * pi * k / 16.0
            a1 = 2.0 * pi * (k + 1) / 16.0
            ang = a0 + (a1 - a0) * _U
            rv = (r0 + (r1 - r0) * _W) * (0.78 + 0.22 * _V)
            yv = ya + (yb - ya) * _W
            yield role, hex_solid(np.column_stack((mx + rv * np.cos(ang), yv, mz + rv * np.sin(ang))))

    # Flaring Stepped Muqarnas Cornice, 8-Arched Muezzin Lantern Gallery & Turquoise Dome Finial (y = 25.2 .. 30.8 m!)
    yield 'cobalt', cylinder_y(1.62, 25.15, 25.85, x=mx, z=mz, sections=16)
    yield 'turquoise', cylinder_y(1.82, 25.85, 26.45, x=mx, z=mz, sections=16)
    # 8 slim carved lantern columns around the elevated call-to-prayer gallery!
    for k in range(8):
        ang = 2.0 * pi * k / 8.0
        yield 'brick', cylinder_y(0.18, 26.45, 28.45, x=mx + 1.48 * cos(ang), z=mz + 1.48 * sin(ang), sections=8)
    yield 'turquoise', cylinder_y(1.75, 28.45, 29.05, x=mx, z=mz, sections=16)
    # Ribbed turquoise-glazed dome cap & golden crescent finial!
    for j in range(4):
        t0, t1 = j / 4.0, (j + 1) / 4.0
        ya = 29.05 + 1.35 * t0
        yb = 29.05 + 1.35 * t1
        r_d = max(0.22, 1.55 * cos(t0 * pi * 0.46))
        yield ('turquoise' if j % 2 == 0 else 'cobalt'), cylinder_y(r_d, ya, yb, x=mx, z=mz, sections=14)
    yield 'gold', cylinder_y(0.10, 30.35, 31.65, x=mx, z=mz, sections=8)


def members():
    """Yield all solid watertight (role, trimesh.Trimesh) members of Khiva Juma Mosque & Minaret."""
    yield from _hypostyle_elm_hall_and_lightwells()
    yield from _khiva_turquoise_minaret()
