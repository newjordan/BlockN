"""Krak des Chevaliers Concentric Crusader Fortress (Qal'at al-Hosn, Syria, 1142-1271 CE).

Y-up, metres. Centered on the Upper Ward courtyard (y = 9.0 m) atop a volcanic basalt spur.
Features the concentric outer curtain wall ringed by semicircular drum bastions, arrow
slits and projecting stone machicolations, the great southern stone-lined water moat
(birkat), the colossal sloped stone glacis talus ("The Mountain") armoring the inner
citadel, three towering southern keeps (Warden's Tower, Square Keep, Knights' Tower),
and inside the upper courtyard, the 13th-century Gothic Loggia of the Great Hall of the
Knights with pointed traceried arches plus the barrel-vaulted Crusader Chapel.
"""
from math import cos, pi, sin, tau

import numpy as np

from .kigumi import _U, _V, _W
from .neon_stone_monuments import (
    block,
    cylinder_y,
    hex_solid,
    pointed_voussoir_arch,
    ring_wedge,
    voussoir_arch,
)

UPPER_Y = 9.0


def _battered_wall_seg(p0, p1, y0, y1, th_bot, th_top, *, outward_sign=1.0):
    """Watertight sloped/battered masonry wall segment from 2D point p0 to p1."""
    d = np.array(p1) - np.array(p0)
    L = float(np.linalg.norm(d))
    t = d / L
    # Left-hand normal; orient outward_sign so batter recedes cleanly
    n = np.array([-t[1], t[0]]) * outward_sign
    s = L * _U
    y = y0 + (y1 - y0) * _V
    th = th_bot + (th_top - th_bot) * _V
    d_off = (-0.5 * th_bot) + th * _W
    x = p0[0] + s * t[0] + d_off * n[0]
    z = p0[1] + s * t[1] + d_off * n[1]
    return hex_solid(np.column_stack((x, y, z)))


def _drum_tower(cx, cz, r_bot, r_top, y0, y1, n_courses, n_az, role_a, role_b, *,
                crenellated=True, machicolated=False, hollow_from=None):
    """Yield watertight coursed circular fortress drum tower with optional hollow interior & battlements."""
    dh = (y1 - y0) / n_courses
    da = tau / n_az
    for c in range(n_courses):
        ya = y0 + c * dh
        yb = ya + dh
        f0, f1 = c / n_courses, (c + 1) / n_courses
        r0 = r_bot + (r_top - r_bot) * f0
        r1 = r_bot + (r_top - r_bot) * f1
        ri = max(0.35, r0 - 1.35) if (hollow_from is not None and ya >= hollow_from) else 0.35
        stagger = 0.5 * da if c % 2 == 1 else 0.0
        for k in range(n_az):
            a0 = k * da + stagger
            a1 = a0 + da
            # Arrow slits on upper courses!
            if hollow_from is not None and (c in (n_courses - 4, n_courses - 3)) and (k % 3 == 0):
                continue
            role = role_a if (c + k) % 2 == 0 else role_b
            yield role, ring_wedge(ri, r0, ya, yb, a0, a1, cx=cx, cz=cz, r_top_shift=r1 - r0)
    # Stone floor deck closing top of tower
    yield 'limestone_light', cylinder_y(r_top - 0.15, y1 - 0.55, y1, cx, cz, sections=n_az)
    # Projecting stone corbel machicolation ring & alternating merlon battlements!
    if machicolated:
        for k in range(n_az):
            a0, a1 = k * da, (k + 1) * da
            yield 'limestone_dark', ring_wedge(r_top - 0.2, r_top + 0.55, y1 - 0.9, y1 - 0.2, a0 + 0.08, a1 - 0.08, cx=cx, cz=cz)
            yield 'limestone_light', ring_wedge(r_top - 0.35, r_top + 0.62, y1 - 0.2, y1 + 0.55, a0, a1, cx=cx, cz=cz)
    if crenellated:
        y_par = y1 + (0.55 if machicolated else 0.0)
        r_par = r_top + (0.55 if machicolated else 0.0)
        for k in range(n_az):
            a0, a1 = k * da, (k + 1) * da
            yield 'limestone', ring_wedge(r_par - 0.65, r_par, y_par, y_par + 0.85, a0, a1, cx=cx, cz=cz)
            if k % 2 == 0:
                yield 'limestone_light', ring_wedge(r_par - 0.65, r_par, y_par + 0.85, y_par + 1.85, a0 + 0.03, a1 - 0.03, cx=cx, cz=cz)


def _hilltop_and_outer_enceinte():
    """Basalt hilltop spur, concentric outer curtain wall with 12 semicircular bastions & great southern moat!"""
    # Volcanic basalt ridge & terraced limestone crag
    yield 'basalt_dark', cylinder_y(54.0, -4.5, -1.6, 0.0, 0.0, sections=24, r_top=49.0)
    yield 'basalt', cylinder_y(49.0, -1.6, 0.0, 0.0, 0.0, sections=24, r_top=46.0)

    # Outer Concentric Curtain Wall Perimeter (12-sided elongated oval fortress trace: A=37.5, B=30.5)
    n_sides = 12
    a_out, b_out = 37.5, 30.5
    pts = [(a_out * cos(i * tau / n_sides), b_out * sin(i * tau / n_sides)) for i in range(n_sides)]

    n_wc = 6
    wall_h = 10.2
    dh = wall_h / n_wc
    for i in range(n_sides):
        p0, p1 = pts[i], pts[(i + 1) % n_sides]
        # Subdivide each curtain stretch into 4 ashlar bays along length x 6 courses high!
        n_bays = 4
        for b in range(n_bays):
            f0, f1 = b / n_bays, (b + 1) / n_bays
            q0 = (p0[0] + f0 * (p1[0] - p0[0]), p0[1] + f0 * (p1[1] - p0[1]))
            q1 = (p0[0] + f1 * (p1[0] - p0[0]), p0[1] + f1 * (p1[1] - p0[1]))
            # Open Eastern Outer Barbican Gatehouse archway on side 0 (east, middle bay)!
            is_gate = (i == 0 and b in (1, 2))
            for c in range(n_wc):
                if is_gate and c < 3:
                    continue
                ya = c * dh
                yb = ya + dh
                role = 'limestone' if (i + b + c) % 2 == 0 else 'limestone_warm'
                yield role, _battered_wall_seg(q0, q1, ya, yb, 2.4 - 0.10 * c, 2.3 - 0.10 * c)
            # Crenellated outer battlement merlons & embrasures crowning every curtain bay!
            qm = (0.5 * (q0[0] + q1[0]), 0.5 * (q0[1] + q1[1]))
            yield 'limestone_light', _battered_wall_seg(q0, qm, wall_h, wall_h + 1.35, 0.95, 0.90)
            # Iconic Crusader projecting stone box-machicolation bartizan on middle of alternating curtain walls!
            if b == 1 and i % 2 == 1:
                yield 'limestone_dark', _battered_wall_seg(q0, q1, wall_h - 1.5, wall_h + 1.6, 2.8, 3.1)

        # 12 Semicircular/Circular Outer Bastion Drum Towers anchoring every corner of the Outer Enceinte!
        tx, tz = p0
        yield from _drum_tower(tx, tz, 4.15, 3.85, 0.0, 12.8, 7, 10, 'limestone', 'limestone_light',
                               crenellated=True, machicolated=(i % 3 == 0))

    # Great Southern Stone-Lined Water Moat Reservoir (`Birkat`) tucked between Outer South Wall & Inner Glacis!
    for k in range(10):
        a0 = 0.22 * pi + k * (0.56 * pi / 10.0)
        a1 = 0.22 * pi + (k + 1) * (0.56 * pi / 10.0)
        yield 'moat_water', ring_wedge(21.5, 30.8, 0.0, 1.45, a0, a1, cx=0.0, cz=-1.5)
    # Stone aqueduct/bridge crossing the south moat to the inner glacis spur
    yield 'limestone_dark', block(-2.2, 2.2, 0.0, 2.8, 22.0, 29.5)


def inner_citadel_glacis_and_keeps():
    """The famous 45-degree battered stone Glacis talus ("The Mountain") & 3 colossal southern Crusader keeps!"""
    # 1. MASSIVE SLOPED ASHLAR GLACIS TALUS APRON armoring the entire Inner Citadel base (y = 0.0..9.2 m)!
    # Tapers dramatically inward from (a=27.5, b=22.5) at ground y=0 up to (a=20.8, b=16.5) at upper ward y=9.2!
    n_az = 36
    da = tau / n_az
    n_gc = 9
    dy_g = UPPER_Y / n_gc
    for c in range(n_gc):
        ya = c * dy_g
        yb = ya + dy_g
        f0, f1 = c / n_gc, (c + 1) / n_gc
        # Steep battered talus slope along the South/West/East flanks!
        a0_o = 27.6 - 6.8 * f0
        b0_o = 22.8 - 6.2 * f0
        a1_o = 27.6 - 6.8 * f1
        b1_o = 22.8 - 6.2 * f1
        stagger = 0.5 * da if c % 2 == 1 else 0.0
        for k in range(n_az):
            t0 = k * da + stagger
            t1 = t0 + da
            a = (a0_o - 2.6 + 2.6 * _U) + ((a1_o - a0_o) * _V)
            b = (b0_o - 2.6 + 2.6 * _U) + ((b1_o - b0_o) * _V)
            ang = t0 + (t1 - t0) * _W
            y = ya + (yb - ya) * _V
            role = 'glacis_light' if (c + k) % 3 == 0 else 'glacis'
            yield role, hex_solid(np.column_stack((a * np.cos(ang), y, b * np.sin(ang))))

    # Solid Upper Ward Courtyard Paving Deck resting atop the Glacis substructure at y = 9.0 m!
    yield 'courtyard_stone', cylinder_y(17.5, UPPER_Y - 1.2, UPPER_Y, 0.0, 0.0, sections=24)
    for ix in range(7):
        x0 = -14.0 + ix * 4.0
        for iz in range(6):
            z0 = -11.5 + iz * 3.8
            if (x0 / 16.5) ** 2 + (z0 / 12.8) ** 2 < 0.85:
                role = 'courtyard_light' if (ix + iz) % 2 == 0 else 'courtyard_stone'
                yield role, block(x0, x0 + 3.92, UPPER_Y, UPPER_Y + 0.18, z0, z0 + 3.72)

    # 2. UPPER INNER CITADEL CURTAIN WALLS rising from the crest of the Glacis (y = 9.0..18.5 m)!
    n_ic = 24
    da_i = tau / n_ic
    for c in range(7):
        ya = UPPER_Y + c * (9.5 / 7.0)
        yb = ya + (9.5 / 7.0)
        for k in range(n_ic):
            a0 = k * da_i
            a1 = a0 + da_i
            a = (18.6 + 2.0 * _U)
            b = (14.4 + 2.0 * _U)
            ang = a0 + (a1 - a0) * _W
            y = ya + (yb - ya) * _V
            role = 'limestone' if (c + k) % 2 == 0 else 'limestone_light'
            yield role, hex_solid(np.column_stack((a * np.cos(ang), y, b * np.sin(ang))))
    # Upper citadel crenellated parapet merlons
    for k in range(n_ic):
        if k % 2 == 0:
            a0, a1 = k * da_i + 0.02, (k + 1) * da_i - 0.02
            a = 19.6 + 0.9 * _U
            b = 15.4 + 0.9 * _U
            ang = a0 + (a1 - a0) * _W
            y = 18.5 + 1.45 * _V
            yield 'limestone_light', hex_solid(np.column_stack((a * np.cos(ang), y, b * np.sin(ang))))

    # 3. THREE COLOSSAL SOUTHERN INNER CITADEL KEEPS (Dominating the Fortress Skyline!):
    # A. South-West TOWER OF THE MASTER (Warden's Circular Keep, R = 6.8 -> 6.1 m, h = 28.5 m!)
    yield from _drum_tower(-13.8, 13.0, 7.0, 6.1, 0.0, 27.2, 14, 16, 'limestone_light', 'limestone',
                           crenellated=True, machicolated=True, hollow_from=10.5)
    # B. South-East TOWER OF THE KNIGHTS (Circular Keep, R = 6.2 -> 5.5 m, h = 25.8 m!)
    yield from _drum_tower(14.0, 12.8, 6.4, 5.5, 0.0, 24.8, 12, 14, 'limestone', 'limestone_warm',
                           crenellated=True, machicolated=True, hollow_from=10.5)
    # C. South-Center SQUARE KEEP (Tower of the King's Daughter, rising 29.8 m over the southern glacis!)
    kx, kz = 0.0, 15.2
    for c in range(14):
        ya = c * (28.6 / 14.0)
        yb = ya + (28.6 / 14.0)
        hw_x = 5.4 - 0.04 * c
        hw_z = 4.6 - 0.04 * c
        if ya < 10.5:
            yield 'glacis' if c % 2 == 0 else 'limestone_warm', block(kx - hw_x - 0.6 * (1 - ya / 10.5),
                                                                     kx + hw_x + 0.6 * (1 - ya / 10.5),
                                                                     ya, yb, kz - hw_z, kz + hw_z + 1.4 * (1 - ya / 10.5))
        else:
            # Hollow upper keep chambers with arrow slits!
            th = 1.35
            role = 'limestone_light' if c % 2 == 0 else 'limestone'
            yield role, block(kx - hw_x, kx + hw_x, ya, yb, kz + hw_z - th, kz + hw_z)
            yield role, block(kx - hw_x, kx + hw_x, ya, yb, kz - hw_z, kz - hw_z + th)
            yield role, block(kx - hw_x, kx - hw_x + th, ya, yb, kz - hw_z + th, kz + hw_z - th)
            yield role, block(kx + hw_x - th, kx + hw_x, ya, yb, kz - hw_z + th, kz + hw_z - th)
    yield 'limestone_light', block(kx - 5.1, kx + 5.1, 28.0, 28.6, kz - 4.3, kz + 4.3)
    # Square Keep crenellated parapet merlons
    for mx in np.linspace(kx - 4.6, kx + 4.6, 5):
        for mz in (kz - 4.1, kz + 4.1):
            yield 'limestone_light', block(float(mx) - 0.65, float(mx) + 0.65, 28.6, 30.1, mz - 0.45, mz + 0.45)

    # D. Two Northern Inner Citadel Bastion Towers (NW & NE flanking the Gothic Great Hall & Chapel)
    yield from _drum_tower(-15.5, -10.5, 4.8, 4.3, 0.0, 21.5, 10, 12, 'limestone', 'limestone_warm',
                           crenellated=True, machicolated=False, hollow_from=10.0)
    yield from _drum_tower(15.5, -10.5, 4.8, 4.3, 0.0, 21.5, 10, 12, 'limestone', 'limestone_warm',
                           crenellated=True, machicolated=False, hollow_from=10.0)


def gothic_great_hall_and_chapel():
    """13th-c. Rayonnant Gothic Great Hall of the Knights (7-bay pointed loggia) & Barrel-Vaulted Crusader Chapel!"""
    # 1. GREAT HALL OF THE KNIGHTS & GOTHIC LOGGIA along the West side of the Upper Ward Courtyard (x = -14.5..-6.2, z in [-10.5..+8.5])!
    y0 = UPPER_Y
    # 7-bay Pointed Gothic Arched Loggia Facade facing East (+X) onto the sunlit courtyard at x = -6.2!
    n_bays = 7
    zs = np.linspace(-9.8, 8.2, n_bays + 1)
    dz_b = float(zs[1] - zs[0])
    y_spr = y0 + 3.4
    y_eave = y0 + 6.8
    for i, pz in enumerate(zs):
        # Clustered Gothic limestone loggia column + base + foliate capital
        yield 'limestone_light', block(-6.6, -5.8, y0, y0 + 0.55, pz - 0.42, pz + 0.42)
        yield 'gothic_stone', cylinder_y(0.28, y0 + 0.55, y_spr - 0.35, -6.2, float(pz), sections=10)
        yield 'limestone_light', block(-6.55, -5.85, y_spr - 0.35, y_spr, pz - 0.38, pz + 0.38)
        # Interior hall wall pier supporting transverse stone vault ribs at x = -13.6
        yield 'limestone', block(-14.2, -13.1, y0, y_eave, pz - 0.48, pz + 0.48)
        # Pointed Gothic transverse vault arch spanning across the Great Hall (x = -13.1..-6.2)!
        for _, m in pointed_voussoir_arch(-9.65, y_spr, float(pz), 3.35, 2.85, 0.42, 0.52, 4, axis='z'):
            yield 'gothic_stone', m
        # Pointed Gothic Loggia arcade arch + pierced trefoil/oculus spandrel along Z!
        if i < n_bays:
            cz = 0.5 * (float(pz) + float(zs[i + 1]))
            for v_i, (_, m) in enumerate(pointed_voussoir_arch(-6.2, y_spr, cz, 0.5 * dz_b - 0.28, 1.85, 0.38, 0.65, 4, axis='x')):
                yield 'gothic_stone' if v_i % 2 == 0 else 'limestone_light', m
            # Spandrel frieze & crenellated Gothic parapet crowning the Loggia!
            yield 'limestone_light', block(-6.55, -5.85, y_spr + 2.20, y_eave, float(pz) + 0.1, float(zs[i + 1]) - 0.1)
            # Vaulted stone ceiling bay roofing the Great Hall
            yield 'hall_roof', block(-14.0, -5.9, y_eave - 0.45, y_eave + 0.35, float(pz) + 0.02, float(zs[i + 1]) - 0.02)

    # 2. BARREL-VAULTED CRUSADER CHAPEL along the North-East Upper Ward (x in [4.5..15.5], z in [-8.5..-1.5])!
    # North & South thick Crusader stone nave walls (z = -8.2 & -1.8)
    for wz in (-8.2, -1.8):
        for k in range(5):
            xa = 4.6 + k * 2.1
            yield 'limestone_warm' if k % 2 == 0 else 'limestone', block(xa, xa + 2.06, y0, y0 + 5.2, wz - 0.55, wz + 0.55)
    # West facade with pointed Gothic portal opening onto the courtyard (x = 4.6)
    yield 'limestone_light', block(4.2, 5.1, y0, y0 + 5.4, -8.5, -6.4)
    yield 'limestone_light', block(4.2, 5.1, y0, y0 + 5.4, -3.6, -1.5)
    for _, m in pointed_voussoir_arch(4.65, y0 + 3.2, -5.0, 1.35, 1.75, 0.42, 0.90, 4, axis='x'):
        yield 'gothic_stone', m
    # True Pointed-Barrel Stone Vault roofing the Crusader Chapel (5 transverse ribs + stone barrel web)!
    for k in range(6):
        rx = 4.9 + k * 2.0
        for v_i, (_, m) in enumerate(pointed_voussoir_arch(rx, y0 + 5.0, -5.0, 2.75, 2.85, 0.46, 0.55, 5, axis='x')):
            yield 'gothic_stone' if v_i % 2 == 0 else 'limestone_light', m
    # Exterior chapel roof stone sheathing
    for k in range(5):
        xa = 4.6 + k * 2.1
        yield 'hall_roof', block(xa, xa + 2.08, y0 + 7.55, y0 + 8.35, -8.6, -1.4)
    # Semicircular Eastern Apse sanctuary niche projecting at x = 15.2, z = -5.0!
    for k in range(6):
        a0 = -0.5 * pi + k * (pi / 6.0)
        a1 = a0 + (pi / 6.0)
        yield 'limestone_light', ring_wedge(2.15, 2.95, y0, y0 + 6.4, a0, a1, cx=15.0, cz=-5.0)
    # Carved stone altar inside the Crusader Chapel apse!
    yield 'gothic_stone', block(13.6, 15.0, y0, y0 + 1.35, -6.2, -3.8)


def members():
    """Yield watertight (role, Trimesh) limestone, basalt & Gothic stone members of Krak des Chevaliers."""
    yield from _hilltop_and_outer_enceinte()
    yield from inner_citadel_glacis_and_keeps()
    yield from gothic_great_hall_and_chapel()
