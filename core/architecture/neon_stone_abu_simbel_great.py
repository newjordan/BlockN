"""Great Temple of Ramesses II at Abu Simbel (New Kingdom Egypt, c. 1264 BCE).

Y-up, metres. Centered at X=0. Battered golden Nubian sandstone rock-cut pylon
facade at Z=0 facing -Z toward the Nile forecourt, guarded by four colossal 20 m
seated statues of Ramesses II beneath a cavetto cornice and 22 solar baboons.
Excavated 47 m deep into the living stratified cliff: 8-pillar Osiride Great
Hypostyle Hall, 4-pillar vestibule, transverse offering hall, and the Inner
Sanctuary of the Four Seated Gods aligned for the solar equinox.
"""
from math import cos, pi, sin

import numpy as np

from .kigumi import _U, _V, _W
from .neon_stone_monuments import (
    block,
    cylinder_y,
    hex_solid,
)

TERRACE_Y = 2.4
FACADE_TOP_Y = 31.2
COLOSSUS_XS = (-13.0, -6.4, 6.4, 13.0)
N_BABOONS = 22
SANCTUARY_Z_END = 46.8


def _colossal_seated_ramesses(cx, z_back, y0):
    """Monumental 20-metre seated sandstone colossus of Pharaoh Ramesses II facing -Z."""
    # Massive carved cubic sandstone throne + stepped foot plinth
    yield 'sandstone_dark', block(cx - 2.35, cx + 2.35, y0, y0 + 1.2, z_back - 5.2, z_back + 0.4)
    yield 'sandstone', block(cx - 2.20, cx + 2.20, y0 + 1.2, y0 + 7.4, z_back - 3.6, z_back + 0.4)

    # Monumental paired legs/shins & thighs (seated posture facing -Z)
    for sx in (-1, 1):
        lx = cx + sx * 0.98
        # Lower shins & feet resting on plinth
        yield 'statue', block(lx - 0.68, lx + 0.68, y0 + 1.2, y0 + 7.2, z_back - 4.9, z_back - 3.4)
        yield 'statue_light', block(lx - 0.62, lx + 0.62, y0 + 1.2, y0 + 2.1, z_back - 5.35, z_back - 4.7)
        # Upper thighs extending forward over the throne edge + carved knee caps
        yield 'statue', block(lx - 0.72, lx + 0.72, y0 + 6.4, y0 + 8.3, z_back - 4.95, z_back - 1.2)
        # Seated royal forearms & hands resting on knees
        yield 'statue_light', block(lx - 0.56, lx + 0.56, y0 + 8.3, y0 + 9.25, z_back - 4.7, z_back - 2.1)
    # Miniature standing royal family statues (Queen Nefertari & princes) flanking shins!
    for sx in (-1.85, 0.0, 1.85):
        yield 'statue_light', block(cx + sx - 0.34, cx + sx + 0.34, y0 + 1.2, y0 + 4.3, z_back - 5.05, z_back - 4.25)

    # Broad sculpted torso, waist shendyt kilt & monumental pharaonic shoulders (y = y0+7.8 .. y0+14.8)
    yield 'statue', block(cx - 1.65, cx + 1.65, y0 + 7.8, y0 + 10.6, z_back - 2.6, z_back - 0.2)
    yield 'statue_light', block(cx - 2.15, cx + 2.15, y0 + 10.6, y0 + 14.5, z_back - 2.85, z_back - 0.1)
    # Upper arms descending from broad shoulders to elbows
    for sx in (-1, 1):
        ax = cx + sx * 1.95
        yield 'statue', block(ax - 0.54, ax + 0.54, y0 + 8.6, y0 + 14.1, z_back - 2.8, z_back - 1.35)

    # Sculpted Pharaoh Head, Nemes Royal Headdress Lappets & Ceremonial False Beard (y = y0+14.5 .. y0+18.2)
    yield 'statue', block(cx - 1.15, cx + 1.15, y0 + 14.5, y0 + 17.8, z_back - 2.95, z_back - 0.6)
    # Flared pleated Nemes headdress wings draping over shoulders
    yield 'statue_light', block(cx - 1.95, cx + 1.95, y0 + 14.4, y0 + 17.6, z_back - 2.15, z_back - 0.55)
    for sx in (-1, 1):
        yield 'statue_light', block(cx + sx * 1.25 - 0.42, cx + sx * 1.25 + 0.42, y0 + 12.6, y0 + 15.0, z_back - 3.05, z_back - 2.1)
    # Ceremonial pharaonic beard & sculpted brow ridge
    yield 'sandstone_dark', block(cx - 0.28, cx + 0.28, y0 + 13.6, y0 + 15.1, z_back - 3.25, z_back - 2.75)
    yield 'statue_light', block(cx - 1.05, cx + 1.05, y0 + 16.5, y0 + 17.2, z_back - 3.15, z_back - 2.75)

    # Tall Sculpted Double Crown of Upper & Lower Egypt (Pschent: y = y0+17.8 .. y0+21.4)
    yield 'statue_light', block(cx - 1.15, cx + 1.15, y0 + 17.8, y0 + 19.1, z_back - 2.75, z_back - 0.75)
    yield 'statue', cylinder_y(0.78, y0 + 19.1, y0 + 21.5, cx, z_back - 1.75, sections=12, r_top=0.42)
    yield 'gold', cylinder_y(0.28, y0 + 17.8, y0 + 18.6, cx, z_back - 2.85, sections=8)  # royal uraeus cobra


def _forecourt_and_pylon_facade():
    """Nile forecourt terrace, battered rock-cut pylon facade, 4 colossal Ramesses statues, cavetto & 22 solar baboons."""
    # Nile sandy approach & raised stone forecourt terrace (y = 0..2.4, z = -18..+4.0)
    yield 'sand', block(-33.0, 33.0, -1.2, 0.0, -19.0, 5.0)
    yield 'sandstone_dark', block(-21.0, 21.0, 0.0, TERRACE_Y, -10.5, 4.5)
    yield 'sandstone_light', block(-21.2, 21.2, TERRACE_Y - 0.35, TERRACE_Y, -10.8, 4.5)
    # Dressed Nubian sandstone paving slabs across the Nile forecourt terrace
    for ix in range(12):
        xa = -20.4 + ix * (40.8 / 12)
        xb = xa + (40.8 / 12)
        for iz in range(4):
            za = -9.5 + iz * 2.4
            yield 'sandstone_light' if (ix + iz) % 2 == 0 else 'sandstone', block(xa + 0.04, xb - 0.04, TERRACE_Y, TERRACE_Y + 0.08, za + 0.04, za + 2.36)
    # Forecourt balustrade parapet studded with alternating Horus falcon & royal stele pedestals!
    for sx in (-1, 1):
        xa, xb = (3.4, 20.8) if sx > 0 else (-20.8, -3.4)
        yield 'sandstone', block(xa, xb, TERRACE_Y, TERRACE_Y + 1.25, -10.5, -9.5)
        for k in range(5):
            px = sx * (5.2 + k * 3.4)
            yield 'statue_light', block(px - 0.42, px + 0.42, TERRACE_Y + 1.25, TERRACE_Y + 2.45, -10.4, -9.6)
    # Central ceremonial ramp & staircase ascending to the forecourt terrace
    for s in range(7):
        ya = s * (TERRACE_Y / 7)
        yb = (s + 1) * (TERRACE_Y / 7)
        yield 'sandstone_light', block(-3.4, 3.4, ya, yb, -14.8 + s * 0.65, -10.4)

    # Battered Egyptian Rock-Cut Pylon Facade Wall (x = -19.5..+19.5, y = 2.4..28.6)
    # Slopes gracefully backward from z = 0.0 at bottom to z = +2.8 at cornice!
    # Leaves central monumental entrance portal open: x in [-2.3, +2.3], y in [2.4, 9.8]!
    n_courses = 16
    dy = (28.6 - TERRACE_Y) / n_courses
    for c in range(n_courses):
        ya = TERRACE_Y + c * dy
        yb = ya + dy
        f0 = c / n_courses
        f1 = (c + 1) / n_courses
        z_f0, z_f1 = 0.0 + 2.6 * f0, 0.0 + 2.6 * f1
        z_front = z_f0 + (z_f1 - z_f0) * _V
        # Split across X leaving central portal clear below y = 9.8 and Ra-Horakhty niche recessed at y = 11.2..19.2!
        if ya < 9.8:
            spans = [(-19.5, -10.0), (-10.0, -2.3), (2.3, 10.0), (10.0, 19.5)]
        else:
            spans = [(-19.5, -10.0), (-10.0, -2.3), (-2.3, 2.3), (2.3, 10.0), (10.0, 19.5)]
        for idx, (xa, xb) in enumerate(spans):
            # Recess central Ra-Horakhty niche slightly deeper at y = 11.2..19.2
            zf = z_front + (1.35 if (xa == -2.3 and 11.2 <= ya <= 19.2) else 0.0)
            yield 'sandstone' if (c + idx) % 2 == 0 else 'sandstone_warm', hex_solid(np.column_stack((
                xa + (xb - xa) * _U, ya + (yb - ya) * _V, zf + (4.8 - zf) * _W
            )))

    # Sculpted Portal Jambs, Winged Sun-Disk Lintel & Recessed Falcon-Headed RA-HORAKHTY Statue!
    yield 'sandstone_light', block(-3.0, -2.3, TERRACE_Y, 10.4, -0.35, 4.6)
    yield 'sandstone_light', block(2.3, 3.0, TERRACE_Y, 10.4, -0.35, 4.6)
    yield 'sandstone_light', block(-3.3, 3.3, 9.8, 11.2, -0.55, 4.6)
    yield 'gold', cylinder_y(0.55, 10.2, 10.8, 0.0, -0.55, sections=12)  # winged solar disc over portal
    # Standing falcon-headed solar god Ra-Horakhty inside upper niche (y = 11.2..18.8)
    yield 'statue_light', block(-1.1, 1.1, 11.2, 16.4, 1.0, 2.3)
    yield 'statue', cylinder_y(0.68, 16.4, 17.6, 0.0, 1.65, sections=10)
    yield 'gold', cylinder_y(0.75, 17.6, 19.0, 0.0, 1.55, sections=14)  # golden solar disk crowning Ra-Horakhty!

    # Raised Egyptian Torus Roll Moldings framing left, right, and top edges of the battered pylon!
    for sx in (-1, 1):
        z_t = 0.0 + 2.6 * _V
        yield 'sandstone_light', hex_solid(np.column_stack((
            (sx * 19.5 - 0.45) + 0.90 * _U, TERRACE_Y + (28.6 - TERRACE_Y) * _V, (z_t - 0.55) + 0.90 * _W
        )))
    yield 'sandstone_light', block(-20.2, 20.2, 28.1, 28.85, 2.0, 4.8)

    # Deeply Overhanging Curved EGYPTIAN CAVETTO CORNICE (y = 28.85..31.4, curving forward out to z = +0.5)!
    for s in range(5):
        f0, f1 = s / 5.0, (s + 1) / 5.0
        ya = 28.85 + f0 * 2.55
        yb = 28.85 + f1 * 2.55
        # Concave Egyptian cavetto outward sweep
        z0 = 2.2 - 1.85 * (f0 ** 1.6)
        z1 = 2.2 - 1.85 * (f1 ** 1.6)
        zf = z0 + (z1 - z0) * _V
        yield 'sandstone_light' if s % 2 == 0 else 'sandstone', hex_solid(np.column_stack((
            (-20.4) + 40.8 * _U, ya + (yb - ya) * _V, zf + (5.2 - zf) * _W
        )))

    # ICONIC FRIEZE OF 22 SEATED SOLAR BABOONS crowning the pylon cornice (y = 31.4..33.6 m)!
    bx_pts = np.linspace(-18.2, 18.2, N_BABOONS)
    for bx in bx_pts:
        x = float(bx)
        yield 'statue_light', block(x - 0.46, x + 0.46, 31.4, 32.8, 0.85, 2.25)
        yield 'statue', block(x - 0.36, x + 0.36, 32.8, 33.55, 0.95, 2.05)

    # FOUR COLOSSAL 20-METRE SEATED SANDSTONE STATUES OF RAMESSES II!
    for cx in COLOSSUS_XS:
        yield from _colossal_seated_ramesses(cx, 0.15, TERRACE_Y)


def _rock_cut_axial_halls_and_sanctuary():
    """Deep 47 m rock-cut Osiride Great Hypostyle Hall, 4-pillar vestibule & Sanctuary of the Four Seated Gods!"""
    y0 = TERRACE_Y  # 2.4 m interior rock-cut floor level

    # Continuous dressed rock-cut temple floor running 47 m straight into the mountain!
    yield 'sandstone_dark', block(-10.5, 10.5, 0.0, y0, 4.0, SANCTUARY_Z_END + 2.0)

    # 1. GREAT HYPOSTYLE HALL (z = 4.8..24.4, x = -8.4..+8.4, y = 2.4..12.6 m)
    # 8 Colossal 10-metre OSIRIDE PILLARS (4 left, 4 right) lining the central processional nave!
    pillar_zs = (8.2, 12.6, 17.0, 21.4)
    for pz in pillar_zs:
        for sx in (-1, 1):
            px = sx * 3.45
            # Massive square dressed sandstone structural pier behind each Osiride Pharaoh statue
            yield 'sandstone', block(px - 0.82, px + 0.82, y0, 11.8, pz - 0.82, pz + 0.82)
            # Standing 9-metre Osiride Ramesses statue facing INWARD toward the central processional axis!
            fx0, fx1 = (px - 1.55, px - 0.78) if sx > 0 else (px + 0.78, px + 1.55)
            yield 'statue_light', block(fx0, fx1, y0, y0 + 0.8, pz - 0.65, pz + 0.65)     # feet plinth
            yield 'statue', block(fx0 + 0.05 * sx, fx1, y0 + 0.8, y0 + 6.4, pz - 0.56, pz + 0.56)  # mummiform torso
            yield 'statue_light', block(fx0, fx1, y0 + 6.4, y0 + 7.6, pz - 0.68, pz + 0.68)  # nemes head & shoulders
            yield 'gold', block(fx0 + 0.1 * sx, fx1 - 0.05 * sx, y0 + 7.6, y0 + 9.0, pz - 0.32, pz + 0.32)  # double crown!
    # Massive longitudinal rock-cut sandstone architraves & carved starry ceiling beams over the hypostyle nave
    for sx in (-1, 1):
        px = sx * 3.45
        yield 'sandstone_light', block(px - 0.92, px + 0.92, 11.8, 12.65, 4.8, 24.4)
    # Coursed sandstone hieroglyphic wall ashlar lining the Great Hypostyle Hall, Vestibule & Sanctuary walls
    for c in range(7):
        ya = y0 + c * 1.45
        yb = ya + 1.45
        for k in range(10):
            za = 4.8 + k * (19.6 / 10)
            zb = za + (19.6 / 10)
            for sx in (-1, 1):
                wx0, wx1 = (8.0, 8.4) if sx > 0 else (-8.4, -8.0)
                yield 'sandstone' if (c + k) % 2 == 0 else 'sandstone_warm', block(wx0, wx1, ya, yb, za, zb)
    for c in range(6):
        ya = y0 + c * 1.32
        yb = ya + 1.32
        for k in range(8):
            za = 25.8 + k * (14.0 / 8)
            zb = za + (14.0 / 8)
            for sx in (-1, 1):
                wx0, wx1 = (6.0, 6.4) if sx > 0 else (-6.4, -6.0)
                yield 'sandstone' if (c + k) % 2 == 0 else 'sandstone_warm', block(wx0, wx1, ya, yb, za, zb)
    for c in range(5):
        ya = y0 + c * 1.24
        yb = ya + 1.24
        for k in range(5):
            za = 40.8 + k * (6.0 / 5)
            zb = za + (6.0 / 5)
            for sx in (-1, 1):
                wx0, wx1 = (3.25, 3.6) if sx > 0 else (-3.6, -3.25)
                yield 'sandstone_light' if (c + k) % 2 == 0 else 'sandstone', block(wx0, wx1, ya, yb, za, zb)
    # Recessed star-spangled ceiling coffers across Great Hypostyle Hall (y = 12.6..13.2)
    for k in range(6):
        za = 5.4 + k * 3.2
        yield 'sandstone_dark', block(-8.4, 8.4, 12.5, 13.2, za, za + 0.85)

    # Interior wall dividing Great Hypostyle Hall (z=24.4) from Second 4-Pillar Vestibule (z=25.8..34.6)
    yield 'sandstone', block(-8.6, -2.0, y0, 12.6, 24.4, 25.8)
    yield 'sandstone', block(2.0, 8.6, y0, 12.6, 24.4, 25.8)
    yield 'sandstone_light', block(-2.2, 2.2, 9.0, 12.6, 24.4, 25.8)

    # 2. SECOND FOUR-PILLAR VESTIBULE HALL (z = 25.8..34.6, x = -6.2..+6.2, y = 2.4..10.4 m)
    for pz in (28.4, 32.0):
        for sx in (-1, 1):
            yield 'sandstone_light', block(sx * 2.6 - 0.62, sx * 2.6 + 0.62, y0, 10.2, pz - 0.62, pz + 0.62)
    # Wall dividing vestibule from transverse offering chamber (z = 34.6..35.8)
    yield 'sandstone', block(-6.4, -1.7, y0, 10.4, 34.6, 35.8)
    yield 'sandstone', block(1.7, 6.4, y0, 10.4, 34.6, 35.8)
    yield 'sandstone_light', block(-1.9, 1.9, 8.2, 10.4, 34.6, 35.8)

    # 3. TRANSVERSE OFFERING CHAMBER (z = 35.8..39.8) & INNER SANCTUARY OF THE FOUR SEATED GODS (z = 40.8..46.8)!
    yield 'sandstone', block(-6.4, -1.4, y0, 9.6, 39.8, 40.8)
    yield 'sandstone', block(1.4, 6.4, y0, 9.6, 39.8, 40.8)
    yield 'sandstone_light', block(-1.6, 1.6, 7.6, 9.6, 39.8, 40.8)

    # Sacred Solar Barque Altar Pedestal centered inside the Holy of Holies!
    yield 'sandstone_light', block(-1.05, 1.05, y0, y0 + 1.35, 42.2, 43.8)
    yield 'gold', block(-0.92, 0.92, y0 + 1.35, y0 + 1.62, 42.35, 43.65)
    # THE FOUR SEATED SACRED GODS carved into the back mountain wall (z = 45.2..46.6):
    # Ptah (shadow dark), Amun-Ra, deified Ramesses II, and Ra-Horakhty (illuminated by the solar equinox!)
    yield 'sandstone_dark', block(-3.2, 3.2, y0, y0 + 1.25, 45.0, 46.8)
    for gx, grole in ((-2.25, 'cliff_d'), (-0.75, 'gold'), (0.75, 'statue_light'), (2.25, 'gold')):
        yield grole, block(gx - 0.52, gx + 0.52, y0 + 1.25, y0 + 3.45, 45.1, 46.5)
        yield grole, cylinder_y(0.32, y0 + 3.45, y0 + 4.35, gx, 45.75, sections=10)


def _nubian_sandstone_cliff_mass():
    """Living stratified golden Nubian sandstone mountain enclosing the entire 47 m rock-cut temple!"""
    # Excavated void envelopes to keep 100% clear of rock:
    # - Great Hypostyle Hall: |x| < 8.4, z in [4.6, 24.5], y in [2.4, 12.8]
    # - Second Vestibule + Offering Hall: |x| < 6.4, z in [24.5, 40.0], y in [2.4, 10.4]
    # - Inner Holy of Holies Sanctuary: |x| < 3.6, z in [40.0, 46.9], y in [2.4, 8.6]
    strata_roles = ('cliff_a', 'cliff_b', 'cliff_c', 'cliff_d', 'cliff_b', 'cliff_a')
    n_strata = 64
    dy = 0.66

    for k in range(n_strata):
        ya = k * dy
        yb = ya + dy
        role = strata_roles[k % len(strata_roles)]

        # 1. Flanking Left & Right Nubian Sandstone Canyon Cliff Walls (|x| = 19.6..32.5, projecting out to z = -7.5!)
        for sx in (-1, 1):
            for band, (x0, x1, z_base) in enumerate([
                (19.6, 23.8, -2.8),
                (23.8, 28.0, -5.2),
                (28.0, 32.5, -7.4),
            ]):
                zf = z_base + 0.85 * sin(k * 0.22 + band * 1.1 + sx) + 0.4 * cos(k * 0.46 - band) + 0.06 * k
                xa, xb = (x0, x1) if sx > 0 else (-x1, -x0)
                r_b = strata_roles[(k + band) % len(strata_roles)]
                yield r_b, block(xa, xb, ya, yb, zf, 16.0)
                yield strata_roles[(k + band + 1) % len(strata_roles)], block(xa, xb, ya, yb, 16.0, 34.0)
                yield strata_roles[(k + band + 2) % len(strata_roles)], block(xa, xb, ya, yb, 34.0, 51.5 + 0.6 * sin(k * 0.22))

        # 2. Living Rock Flanking the Excavated Interior Chambers (|x| = hall_half .. 19.6, z = 4.6..51.5)
        if ya < 12.9:
            for sx in (-1, 1):
                xa, xb = (8.4, 19.6) if sx > 0 else (-19.6, -8.4)
                yield role, block(xa, xb, ya, yb, 4.6, 25.0)
                va, vb = (6.4, 19.6) if sx > 0 else (-19.6, -6.4)
                yield strata_roles[(k + 1) % len(strata_roles)], block(va, vb, ya, yb, 25.0, 40.0)
                sa, sb = (3.6, 19.6) if sx > 0 else (-19.6, -3.6)
                yield strata_roles[(k + 2) % len(strata_roles)], block(sa, sb, ya, yb, 40.0, 51.5)
            yield role, block(-3.6, 3.6, ya, yb, SANCTUARY_Z_END, 51.5)
            if ya >= 10.4:
                yield role, block(-6.4, 6.4, ya, yb, 25.0, 40.0)
            if ya >= 8.6:
                yield role, block(-3.6, 3.6, ya, yb, 40.0, SANCTUARY_Z_END)
        else:
            # 3. Massive Living Mountain Overburden ABOVE the temple halls (y >= 12.9, x = -19.6..+19.6)
            z_front = 4.6 if ya < 33.4 else (1.8 + 0.9 * sin(k * 0.32) + 0.25 * (k - 50))
            xs = np.linspace(-19.6, 19.6, 9)
            for ix in range(8):
                yield strata_roles[(k + ix) % len(strata_roles)], block(float(xs[ix]), float(xs[ix + 1]), ya, yb, z_front, 20.0)
                yield strata_roles[(k + ix + 1) % len(strata_roles)], block(float(xs[ix]), float(xs[ix + 1]), ya, yb, 20.0, 36.0)
                yield strata_roles[(k + ix + 2) % len(strata_roles)], block(float(xs[ix]), float(xs[ix + 1]), ya, yb, 36.0, 51.5)


def members():
    """Yield watertight (role, Trimesh) Nubian sandstone cliff & temple members of Abu Simbel."""
    yield from _forecourt_and_pylon_facade()
    yield from _rock_cut_axial_halls_and_sanctuary()
    yield from _nubian_sandstone_cliff_mass()
