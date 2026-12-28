"""Great Mosque of Djenne (Sudano-Sahelian Monumental Adobe-Masonry, Mali, 13th c. / 1907 CE).

Y-up, metres. Oriented with the monumental triple-towered Qibla facade facing East (+X).
Features the 3 m raised flood-protection marketplace terrace with battered staircases,
the 75 m battered Sudano-Sahelian adobe Qibla wall crowned by three stepped tapering
minaret towers topped with white ostrich-egg finials, rhythmic battered perimeter
buttress pilasters rising into pointed parapet pinnacles (saro), hundreds of projecting
palm-wood toron tie-beams, a 90-pillar arched hypostyle prayer hall with removable
terracotta roof vents and recessed mihrab, and the vast arcaded west courtyard (sahn).
"""
from math import cos, pi, sin, tau

import numpy as np

from .kigumi import _U, _V, _W
from .neon_stone_monuments import (
    block,
    cylinder_y,
    hex_solid,
    pointed_voussoir_arch,
)

# Plan dimensions: X in [-34, +34] (West courtyard -> East Qibla), Z in [-36, +36]
PLAT_Y = 3.0
WALL_H = 10.6
PRAYER_X0 = 2.0
PRAYER_X1 = 33.0


def _battered_pier(cx, cz, y0, y1, wx0, wz0, wx1, wz1):
    """Watertight tapered Sudano-Sahelian earthen pier/buttress."""
    hx = (0.5 * wx0) + (0.5 * wx1 - 0.5 * wx0) * _V
    hz = (0.5 * wz0) + (0.5 * wz1 - 0.5 * wz0) * _V
    x = cx + (-hx + 2.0 * hx * _U)
    y = y0 + (y1 - y0) * _V
    z = cz + (-hz + 2.0 * hz * _W)
    return hex_solid(np.column_stack((x, y, z)))


def _terrace_and_stairs():
    """Raised 3 m Sudano-Sahelian mudbrick flood-protection plinth & marketplace staircases."""
    # Sun-baked Sahelian marketplace ground plane
    yield 'sahel_earth', block(-46.0, 46.0, -0.8, 0.0, -48.0, 48.0)

    # Raised 3.0 m battered adobe platform (tapers slightly inward from base to top)
    yield 'adobe_dark', _battered_pier(0.0, 0.0, 0.0, 1.5, 76.0, 80.0, 74.8, 78.8)
    yield 'adobe', _battered_pier(0.0, 0.0, 1.5, PLAT_Y, 74.8, 78.8, 73.6, 77.6)

    # Courtyard earthen paving tiles (West sahn, x in [-32, +2], z in [-34, +34])
    for ix in range(8):
        x0 = -32.0 + ix * 4.25
        for iz in range(14):
            z0 = -34.0 + iz * (68.0 / 14.0)
            role = 'adobe_light' if (ix + iz) % 2 == 0 else 'adobe_warm'
            yield role, block(x0, x0 + 4.18, PLAT_Y, PLAT_Y + 0.14, z0, z0 + 4.78)

    # 6 Broad Ceremonial Marketplace Staircases (2 on East Qibla market front, 2 on North, 2 on South)
    # East front stairs (facing +X market square, at z = -18 and z = +18)
    for sz in (-18.0, 18.0):
        for s in range(6):
            sy = s * 0.50
            sx0 = 36.8 + (5 - s) * 0.68
            yield 'adobe_light' if s % 2 == 0 else 'adobe', block(sx0, sx0 + 0.72, 0.0, sy + 0.50, sz - 3.6, sz + 3.6)
        # Flanking battered mudbrick stair-cheek pylons with conical caps
        for dz in (-4.1, 4.1):
            yield 'adobe_warm', _battered_pier(38.6, sz + dz, 0.0, 4.2, 1.4, 1.1, 0.85, 0.75)
            yield 'adobe_light', cylinder_y(0.45, 4.2, 5.1, 38.6, sz + dz, sections=8, r_top=0.14)

    # North & South flanking terrace staircases (at x = -14 and x = +14)
    for side_z in (-1, 1):
        for sx in (-14.0, 14.0):
            for s in range(6):
                sy = s * 0.50
                sz0 = side_z * (38.8 + (5 - s) * 0.68)
                za, zb = min(sz0, sz0 + side_z * 0.72), max(sz0, sz0 + side_z * 0.72)
                yield 'adobe_light' if s % 2 == 0 else 'adobe', block(sx - 3.2, sx + 3.2, 0.0, sy + 0.50, za, zb)
            for dx in (-3.6, 3.6):
                yield 'adobe_warm', _battered_pier(sx + dx, side_z * 40.5, 0.0, 4.0, 1.1, 1.4, 0.75, 0.85)


def qibla_facade_and_minarets():
    """The iconic 72 m East Qibla wall with 3 soaring battered minaret towers, ostrich eggs & toron poles!"""
    # Continuous battered East Qibla Curtain Wall (x = 31.8..34.0, z in [-35.5, +35.5], y = 3.0..13.2 m)
    n_z = 26
    dz_seg = 71.0 / n_z
    for iz in range(n_z):
        z0 = -35.5 + iz * dz_seg
        z1 = z0 + dz_seg
        zm = 0.5 * (z0 + z1)
        for c in range(6):
            ya = PLAT_Y + c * (WALL_H / 6.0)
            yb = ya + (WALL_H / 6.0)
            f0, f1 = c / 6.0, (c + 1) / 6.0
            role = 'adobe_light' if (iz + c) % 3 == 0 else ('adobe_warm' if (iz + c) % 2 == 0 else 'adobe')
            yield role, _battered_pier(32.9 - 0.15 * f0, zm, ya, yb, 2.2 - 0.55 * f0, dz_seg + 0.04, 2.2 - 0.55 * f1, dz_seg + 0.04)

    # Rhythmic Battered Exterior Buttress Pilasters rising into pointed Sudano-Sahelian parapet pinnacles (`saro`)!
    n_but = 22
    for i in range(n_but):
        bz = -33.6 + i * (67.2 / (n_but - 1))
        # Skip positions directly occupied by the 3 giant minaret towers (z = 0, -24.5, +24.5)
        if any(abs(bz - tz) < 3.6 for tz in (0.0, -24.5, 24.5)):
            continue
        yield 'adobe_warm', _battered_pier(34.15, bz, PLAT_Y, PLAT_Y + WALL_H + 0.3, 1.35, 1.15, 0.72, 0.68)
        # Tapered conical Sudano-Sahelian pinnacle (`saro`) above roof parapet
        yield 'adobe_light', _battered_pier(34.10, bz, PLAT_Y + WALL_H + 0.3, PLAT_Y + WALL_H + 2.35, 0.70, 0.66, 0.18, 0.18)
        # 4 rows of projecting dark palm-wood `toron` scaffolding beams bristling from each buttress!
        for ty in (PLAT_Y + 2.8, PLAT_Y + 5.2, PLAT_Y + 7.6, PLAT_Y + 9.8):
            yield 'toron_wood', block(34.2, 35.35, ty, ty + 0.16, bz - 0.22, bz - 0.06)
            yield 'toron_wood', block(34.2, 35.35, ty, ty + 0.16, bz + 0.06, bz + 0.22)
        # Projecting ceramic rainwater drainage spout (`gargouille`) protecting the mudbrick facade from monsoon rain!
        yield 'terracotta_vent', block(33.9, 35.25, PLAT_Y + WALL_H - 0.55, PLAT_Y + WALL_H - 0.30, bz - 0.14, bz + 0.14)

    # THREE MONUMENTAL BATTERED QIBLA MINARET TOWERS (Central Mihrab Tower 18.8 m + North/South Towers 16.5 m)!
    towers = [
        (0.0, 18.8, 6.4, 5.4),     # Central Great Mihrab Minaret
        (-24.5, 16.4, 5.2, 4.6),   # North Qibla Minaret
        (24.5, 16.4, 5.2, 4.6),    # South Qibla Minaret
    ]
    for tz, h_tot, wx_base, wz_base in towers:
        cx = 34.1
        # 5 stepped battered adobe stages rising from terrace PLAT_Y
        n_st = 5
        dh = h_tot / n_st
        for st in range(n_st):
            ya = PLAT_Y + st * dh
            yb = ya + dh
            f0, f1 = st / n_st, (st + 1) / n_st
            w_x0 = wx_base * (1.0 - 0.42 * f0)
            w_z0 = wz_base * (1.0 - 0.42 * f0)
            w_x1 = wx_base * (1.0 - 0.42 * f1)
            w_z1 = wz_base * (1.0 - 0.42 * f1)
            role = 'adobe_light' if st % 2 == 0 else 'adobe_warm'
            yield role, _battered_pier(cx, tz, ya, yb, w_x0, w_z0, w_x1, w_z1)
            # Projecting recessed vertical flutes / pilasters on the east minaret face!
            for df in (-0.30, 0.0, 0.30):
                yield 'adobe', _battered_pier(
                    cx + 0.5 * w_x0, tz + df * w_z0, ya, yb, 0.45, 0.42, 0.34, 0.34
                )
            # Dense rows of bristling palm-wood `toron` beams projecting from East, North & South faces of each minaret!
            if st < n_st - 1:
                for row_f in (0.35, 0.72):
                    ty = ya + row_f * dh
                    wx_at = w_x0 + (w_x1 - w_x0) * row_f
                    wz_at = w_z0 + (w_z1 - w_z0) * row_f
                    for k in (-1, 0, 1):
                        pz = tz + k * (0.28 * wz_at)
                        yield 'toron_wood', block(cx + 0.42 * wx_at, cx + 0.5 * wx_at + 1.05, ty, ty + 0.16, pz - 0.08, pz + 0.08)
                    for side_z in (-1, 1):
                        za = tz + side_z * (0.42 * wz_at)
                        zb = tz + side_z * (0.5 * wz_at + 0.95)
                        z0_t, z1_t = min(za, zb), max(za, zb)
                        yield 'toron_wood', block(cx - 0.25 * wx_at, cx - 0.09 * wx_at, ty, ty + 0.16, z0_t, z1_t)
                        yield 'toron_wood', block(cx + 0.09 * wx_at, cx + 0.25 * wx_at, ty, ty + 0.16, z0_t, z1_t)

        # Sculpted tapered conical crown & iconic WHITE OSTRICH EGG finial crowning each minaret!
        y_top = PLAT_Y + h_tot
        r_cap = 0.24 * wz_base
        yield 'adobe_light', cylinder_y(r_cap, y_top, y_top + 1.85, cx, tz, sections=12, r_top=0.22)
        # Four small corner pinnacles around the minaret parapet
        for dx_c in (-0.36 * wx_base * 0.58, 0.36 * wx_base * 0.58):
            for dz_c in (-0.36 * wz_base * 0.58, 0.36 * wz_base * 0.58):
                yield 'adobe_warm', cylinder_y(0.32, y_top, y_top + 1.35, cx + dx_c, tz + dz_c, sections=8, r_top=0.10)
        # Iconic white ostrich-egg ceramic finial perched atop the minaret pinnacle!
        yield 'ostrich_egg', cylinder_y(0.30, y_top + 1.85, y_top + 2.25, cx, tz, sections=12, r_top=0.38)
        yield 'ostrich_egg', cylinder_y(0.38, y_top + 2.25, y_top + 2.75, cx, tz, sections=12, r_top=0.14)


def hypostyle_prayer_hall():
    """90 monumental battered mudbrick pillars linked by pointed Sahelian arches, terracotta roof vents & mihrab!"""
    # 7 x 11 grid of massive square battered mudbrick pillars inside the covered prayer hall (x in [4..29.5], z in [-30..+30])
    xs = np.linspace(4.5, 29.5, 7)
    zs = np.linspace(-30.0, 30.0, 11)
    dx_bay = float(xs[1] - xs[0])
    dz_bay = float(zs[1] - zs[0])
    y_spring = PLAT_Y + 6.4
    y_roof = PLAT_Y + WALL_H

    for ix, px in enumerate(xs):
        for iz, pz in enumerate(zs):
            # Massive battered Sahelian adobe pier tapering from 1.65 m at base to 1.25 m at springing
            role = 'adobe_light' if (ix + iz) % 2 == 0 else 'adobe_warm'
            yield role, _battered_pier(px, pz, PLAT_Y, y_spring, 1.68, 1.68, 1.26, 1.26)
            # Upper pier haunch carrying the flat earthen roof slab
            yield 'adobe', block(px - 0.65, px + 0.65, y_spring, y_roof - 0.55, pz - 0.65, pz + 0.65)
            # Pointed Sudano-Sahelian transverse arch linking pier (ix, iz) to (ix+1, iz) along X!
            if ix < len(xs) - 1:
                cx = px + 0.5 * dx_bay
                hs = 0.5 * dx_bay - 0.62
                for v_i, (_, m) in enumerate(pointed_voussoir_arch(cx, y_spring, pz, hs, 2.35, 0.55, 1.05, 4, axis='z')):
                    yield 'adobe_light' if v_i % 2 == 0 else 'adobe_warm', m
                yield 'adobe', block(px + 0.62, px + dx_bay - 0.62, y_spring + 2.75, y_roof - 0.55, pz - 0.50, pz + 0.50)
            # Pointed longitudinal arch linking pier (ix, iz) to (ix, iz+1) along Z!
            if iz < len(zs) - 1:
                cz = pz + 0.5 * dz_bay
                hs_z = 0.5 * dz_bay - 0.62
                for v_i, (_, m) in enumerate(pointed_voussoir_arch(px, y_spring, cz, hs_z, 2.45, 0.55, 1.05, 4, axis='x')):
                    yield 'adobe_warm' if v_i % 2 == 0 else 'adobe', m
                yield 'adobe', block(px - 0.50, px + 0.50, y_spring + 2.85, y_roof - 0.55, pz + 0.62, pz + dz_bay - 0.62)

    # Interior Sculpted Mudbrick Mihrab Niche & Stepped Minbar Pulpit centered on East Qibla Wall (x = 31.6, z = 0)!
    yield 'adobe_light', _battered_pier(31.2, -1.9, PLAT_Y, PLAT_Y + 6.8, 1.4, 1.1, 1.0, 0.9)
    yield 'adobe_light', _battered_pier(31.2, 1.9, PLAT_Y, PLAT_Y + 6.8, 1.4, 1.1, 1.0, 0.9)
    for _, m in pointed_voussoir_arch(31.2, PLAT_Y + 6.5, 0.0, 1.45, 2.1, 0.65, 1.25, 4, axis='x'):
        yield 'adobe_warm', m
    # Stepped mudbrick Minbar pulpit right beside the Mihrab (z = +3.2)
    for st in range(5):
        yield 'adobe_light', block(30.4 - st * 0.42, 31.5, PLAT_Y, PLAT_Y + 0.45 * (5 - st), 2.8, 4.1)

    # Flat Mudbrick Prayer Hall Roof punctured by removable terracotta roof-vent chimneys (`ceramic pots`)!
    for ix in range(len(xs) - 1):
        x0, x1 = float(xs[ix]), float(xs[ix + 1])
        for iz in range(len(zs) - 1):
            z0, z1 = float(zs[iz]), float(zs[iz + 1])
            yield 'roof_adobe' if (ix + iz) % 2 == 0 else 'roof_adobe_warm', block(
                x0 + 0.02, x1 - 0.02, y_roof - 0.55, y_roof + 0.15, z0 + 0.02, z1 - 0.02
            )
            # Authentic projecting terracotta ventilation chimney pot on alternating bays!
            if (ix + iz) % 2 == 0:
                vx, vz = 0.5 * (x0 + x1), 0.5 * (z0 + z1)
                yield 'terracotta_vent', cylinder_y(0.36, y_roof + 0.15, y_roof + 0.72, vx, vz, sections=8, r_top=0.26)


def _perimeter_walls_and_courtyard_arcades():
    """North, South & West battered adobe enclosure walls with pointed pinnacles, toron poles & shaded sahn arcades!"""
    # North (z = -35.0) & South (z = +35.0) perimeter walls (x in [-33.5, +33.0])
    n_x = 22
    dx = 66.5 / n_x
    for side_z in (-1, 1):
        wz = side_z * 35.0
        for ix in range(n_x):
            x0 = -33.5 + ix * dx
            xm = x0 + 0.5 * dx
            # Leave central North/South entrance doorways open at x ~ -14 and x ~ +14 on lower courses
            is_door = abs(xm - (-14.0)) < 2.2 or abs(xm - 14.0) < 2.2
            for c in range(5):
                if is_door and c < 3:
                    continue
                ya = PLAT_Y + c * (WALL_H / 5.0)
                yb = ya + (WALL_H / 5.0)
                role = 'adobe_light' if (ix + c) % 3 == 0 else 'adobe'
                yield role, _battered_pier(xm, wz, ya, yb, dx + 0.04, 1.85 - 0.09 * c, dx + 0.04, 1.76 - 0.09 * c)
            # Battered exterior buttress pilaster + parapet pinnacle + toron beams!
            if not is_door:
                bz_out = side_z * 35.95
                yield 'adobe_warm', _battered_pier(xm, bz_out, PLAT_Y, PLAT_Y + WALL_H + 0.2, 1.05, 1.10, 0.62, 0.65)
                yield 'adobe_light', _battered_pier(xm, bz_out, PLAT_Y + WALL_H + 0.2, PLAT_Y + WALL_H + 2.05, 0.60, 0.62, 0.16, 0.16)
                for ty in (PLAT_Y + 3.2, PLAT_Y + 6.4, PLAT_Y + 9.2):
                    yield 'toron_wood', block(xm - 0.12, xm + 0.12, ty, ty + 0.15,
                                              min(bz_out, bz_out + side_z * 1.15), max(bz_out, bz_out + side_z * 1.15))
                yield 'terracotta_vent', block(xm - 0.14, xm + 0.14, PLAT_Y + WALL_H - 0.55, PLAT_Y + WALL_H - 0.30,
                                               min(bz_out, bz_out + side_z * 1.15), max(bz_out, bz_out + side_z * 1.15))

    # West Perimeter Wall (x = -33.5, z in [-34.5, +34.5]) + buttresses & torons
    n_zw = 22
    dzw = 69.0 / n_zw
    for iz in range(n_zw):
        zm = -34.5 + (iz + 0.5) * dzw
        is_door = abs(zm) < 2.5
        for c in range(5):
            if is_door and c < 3:
                continue
            ya = PLAT_Y + c * (WALL_H / 5.0)
            yb = ya + (WALL_H / 5.0)
            yield 'adobe' if (iz + c) % 2 == 0 else 'adobe_warm', _battered_pier(
                -33.5, zm, ya, yb, 1.85 - 0.09 * c, dzw + 0.04, 1.76 - 0.09 * c, dzw + 0.04
            )
        if not is_door:
            yield 'adobe_warm', _battered_pier(-34.45, zm, PLAT_Y, PLAT_Y + WALL_H + 0.2, 1.10, 1.05, 0.65, 0.62)
            yield 'adobe_light', _battered_pier(-34.45, zm, PLAT_Y + WALL_H + 0.2, PLAT_Y + WALL_H + 2.05, 0.62, 0.60, 0.16, 0.16)
            for ty in (PLAT_Y + 3.2, PLAT_Y + 6.4, PLAT_Y + 9.2):
                yield 'toron_wood', block(-35.60, -34.35, ty, ty + 0.15, zm - 0.10, zm + 0.10)

    # Shaded Courtyard Perimeter Arcades (Riwaq galleries lining N, S & W edges of the open West Sahn!)
    # West Riwaq colonnade at x = -28.0
    w_zs = np.linspace(-28.0, 28.0, 11)
    for iz, pz in enumerate(w_zs):
        yield 'adobe_light', _battered_pier(-28.0, pz, PLAT_Y, PLAT_Y + 6.2, 1.35, 1.35, 1.05, 1.05)
        if iz < len(w_zs) - 1:
            cz = 0.5 * (pz + w_zs[iz + 1])
            for _, m in pointed_voussoir_arch(-28.0, PLAT_Y + 6.0, cz, 2.25, 2.0, 0.48, 0.90, 3, axis='x'):
                yield 'adobe_warm', m
    yield 'roof_adobe', block(-33.2, -27.4, PLAT_Y + 8.3, PLAT_Y + 9.0, -34.2, 34.2)

    # North & South Riwaq colonnades along z = -29.0 & +29.0 (x in [-28..+4])
    ns_xs = np.linspace(-23.0, 1.5, 6)
    for side_z in (-1, 1):
        rz = side_z * 29.0
        for ix, px in enumerate(ns_xs):
            yield 'adobe_light', _battered_pier(px, rz, PLAT_Y, PLAT_Y + 6.2, 1.35, 1.35, 1.05, 1.05)
            if ix < len(ns_xs) - 1:
                cx = 0.5 * (px + ns_xs[ix + 1])
                for _, m in pointed_voussoir_arch(cx, PLAT_Y + 6.0, rz, 1.95, 1.9, 0.48, 0.90, 3, axis='z'):
                    yield 'adobe_warm', m
        za, zb = min(side_z * 34.4, side_z * 28.4), max(side_z * 34.4, side_z * 28.4)
        yield 'roof_adobe', block(-27.8, 4.2, PLAT_Y + 8.3, PLAT_Y + 9.0, za, zb)


def members():
    """Yield watertight (role, Trimesh) Sudano-Sahelian adobe, palm-wood & terracotta members of Djenne."""
    yield from _terrace_and_stairs()
    yield from qibla_facade_and_minarets()
    yield from hypostyle_prayer_hall()
    yield from _perimeter_walls_and_courtyard_arcades()
