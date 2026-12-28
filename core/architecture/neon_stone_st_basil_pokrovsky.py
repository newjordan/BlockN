"""Saint Basil's Cathedral (Pokrovsky Sobor, Red Square, Moscow, 1555-1561 CE).

Y-up, metres. Centered on the Church of the Intercession (central 47.5 m shatyor tower).
Features the vaulted brick & white-limestone podklet basement platform with
circumferential gulbishche gallery and tent-roofed ceremonial stairs, the hollow
soaring central octagonal brick tent-roof (shatyor) spire ringed by three tiers
of white-stone kokoshnik corbel arches, four axial major chapel towers and four
diagonal minor chapel towers crowned by eight distinct polychrome spiral-ribbed
and diamond-faceted Russian onion domes (lukovitsy), interior vaulted chapels with
iconostasis, and the southeast tent-roofed bell tower (kolokolnya).
"""
from math import cos, pi, sin, tau

import numpy as np

from .kigumi import _U, _V, _W
from .neon_stone_monuments import (
    block,
    cylinder_y,
    dome_course_block,
    hex_solid,
    ring_wedge,
    voussoir_arch,
)


def _onion_profile(t, r_drum, r_belly):
    """Authentic Russian lukovitsa (onion dome) radius curve for t in [0, 1]."""
    if t <= 0.35:
        u = t / 0.35
        return r_drum + (r_belly - r_drum) * sin(0.5 * pi * u)
    u = (t - 0.35) / 0.65
    # Inflected ogee taper pinching gracefully toward the cupola spire
    return max(0.16, r_belly * (cos(0.5 * pi * u) ** 1.38))


def _russian_onion_dome(cx, cy, cz, r_drum, r_belly, h_dome, role_a, role_b, *,
                        n_rings=10, n_az=16, spiral=0.0, ribbed=True):
    """Yield watertight hollow bulbous Russian onion dome + gilded finial & Orthodox cross."""
    da = tau / n_az
    th = max(0.16, 0.08 * r_belly)
    for ir in range(n_rings):
        t0 = (ir / n_rings) * 0.94
        t1 = ((ir + 1) / n_rings) * 0.94
        r0 = _onion_profile(t0, r_drum, r_belly)
        r1 = _onion_profile(t1, r_drum, r_belly)
        y0 = h_dome * t0
        y1 = h_dome * t1
        r0_i = max(0.05, r0 - th)
        r1_i = max(0.05, r1 - th)
        twist0 = spiral * t0
        twist1 = spiral * t1
        for k in range(n_az):
            a0 = k * da + twist0
            a1 = (k + 1) * da + twist0
            # Diagonal diamond or helical stripe color alternation!
            if spiral != 0.0:
                role = role_a if (k % 2 == 0) else role_b
            else:
                role = role_a if ((ir + k) % 2 == 0) else role_b
            boost = (0.10 if (ribbed and k % 2 == 0) else 0.0) * sin(pi * (0.5 * (t0 + t1)))
            # Use twist-sheared watertight hexahedron for true spiral ribs!
            if spiral != 0.0:
                r_in = r0_i + (r1_i - r0_i) * _V
                r_out = (r0 + boost) + ((r1 + boost) - (r0 + boost)) * _V
                r = r_in + (r_out - r_in) * _U
                y = cy + y0 + (y1 - y0) * _V
                a_lo = a0 + (a1 - a0) * _W
                a_hi = (k * da + twist1) + da * _W
                a = a_lo + (a_hi - a_lo) * _V
                yield role, hex_solid(np.column_stack((cx + r * np.cos(a), y, cz + r * np.sin(a))))
            else:
                yield role, dome_course_block(
                    cx, cy, cz, r0_i, y0, r0 + boost, y0, r1_i, y1, r1 + boost, y1, a0, a1
                )

    # Pointed ogee neck cap & gilded Orthodox three-bar cross!
    y_top = cy + h_dome * 0.94
    r_top = _onion_profile(0.94, r_drum, r_belly)
    yield 'gold', cylinder_y(r_top + 0.04, y_top - 0.12, y_top + 0.55, cx, cz, sections=12, r_top=0.14)
    # Golden orb + cross shaft + crossbars
    ch = max(1.6, 0.45 * h_dome)
    yield 'gold', cylinder_y(0.24, y_top + 0.55, y_top + 0.95, cx, cz, sections=10, r_top=0.18)
    yield 'gold', block(cx - 0.07, cx + 0.07, y_top + 0.95, y_top + 0.95 + ch, cz - 0.07, cz + 0.07)
    yield 'gold', block(cx - 0.42 * ch, cx + 0.42 * ch, y_top + 0.95 + 0.62 * ch, y_top + 0.95 + 0.72 * ch, cz - 0.06, cz + 0.06)
    yield 'gold', block(cx - 0.24 * ch, cx + 0.24 * ch, y_top + 0.95 + 0.84 * ch, y_top + 0.95 + 0.92 * ch, cz - 0.06, cz + 0.06)


def _kokoshnik_ring(cx, cy, cz, r_in, r_out, h_gable, n_gables, phase=0.0):
    """Yield a ring of sculpted Russian white-limestone kokoshnik ogee corbel-arch gables."""
    da = tau / n_gables
    for k in range(n_gables):
        a0 = k * da + phase
        am = a0 + 0.5 * da
        a1 = a0 + da
        # Left & right pitched limestone gable halves peaking sharply at `am`
        for side_a0, side_a1, peak_w in ((a0, am, 1.0), (am, a1, 0.0)):
            r = r_in + (r_out - r_in) * _U
            a = side_a0 + (side_a1 - side_a0) * _W
            w_peak = _W if peak_w == 1.0 else (1.0 - _W)
            y = cy + (0.25 * h_gable + 0.75 * h_gable * w_peak) * _V
            role = 'white_stone' if k % 2 == 0 else 'brick_light'
            yield role, hex_solid(np.column_stack((cx + r * np.cos(a), y, cz + r * np.sin(a))))


def _podklet_and_gallery():
    """Raised brick & white-stone vaulted podklet podium, circumferential gulbishche gallery & tented porches."""
    # Red Square cobblestone plaza plinth
    yield 'plaza', block(-26.0, 26.0, -1.2, 0.0, -26.0, 26.0)
    # Massive battered white-stone & brick basement terrace (Podklet, y = 0.0..4.4 m)
    yield 'white_stone', cylinder_y(16.8, 0.0, 1.1, 0.0, 0.0, sections=16, r_top=16.4)
    for c in range(4):
        ya = 1.1 + c * 0.82
        yb = ya + 0.82
        for k in range(24):
            a0, a1 = k * tau / 24.0, (k + 1) * tau / 24.0
            role = 'brick_red' if (c + k) % 2 == 0 else 'brick_dark'
            yield role, ring_wedge(12.2, 16.2 - 0.12 * c, ya, yb, a0, a1)
    # Solid gallery floor slab at y = 4.4 m
    yield 'white_stone', cylinder_y(16.0, 4.1, 4.6, 0.0, 0.0, sections=16)

    # Circumferential covered vaulted Gulbishche arcade parapet wrapping around the 8 chapels (y = 4.6..8.2 m)
    for k in range(16):
        a0, a1 = k * tau / 16.0, (k + 1) * tau / 16.0
        am = 0.5 * (a0 + a1)
        px, pz = 15.1 * cos(a0), 15.1 * sin(a0)
        yield 'white_stone', cylinder_y(0.42, 4.6, 7.6, px, pz, sections=8)
        yield 'brick_red', ring_wedge(14.6, 15.6, 4.6, 5.65, a0 + 0.04, a1 - 0.04)
        yield 'tile_green' if k % 2 == 0 else 'brick_light', ring_wedge(14.4, 15.8, 7.6, 8.25, a0, a1)

    # Two Iconic Ceremonial Tent-Roofed Porch Staircases (North-West & South-West entrances)!
    for px, pz, sx_dir in ((-15.5, -9.5, -1), (-15.5, 9.5, -1)):
        # Solid masonry porch podium supporting the four tent pavilion columns!
        yield 'brick_red', block(px - 1.7, px + 1.7, 0.0, 4.1, pz - 1.7, pz + 1.7)
        yield 'white_stone', block(px - 1.8, px + 1.8, 4.1, 4.6, pz - 1.8, pz + 1.8)
        # Stepped brick stair ramp ascending smoothly from Red Square up to the porch landing (y = 4.6)!
        for s in range(7):
            sy = (6 - s) * 0.65
            x0 = px + sx_dir * (1.7 + s * 0.65)
            xa, xb = min(x0, x0 + sx_dir * 0.70), max(x0, x0 + sx_dir * 0.70)
            yield 'white_stone' if s % 2 == 0 else 'brick_red', block(xa, xb, 0.0, sy + 0.65, pz - 1.5, pz + 1.5)
        # Porch tent pavilion crowning the stair landing!
        for dx in (-1.35, 1.35):
            for dz in (-1.35, 1.35):
                yield 'white_stone', cylinder_y(0.28, 4.6, 8.0, px + dx, pz + dz, sections=8)
        yield 'brick_red', block(px - 1.75, px + 1.75, 8.0, 9.0, pz - 1.75, pz + 1.75)
        # Steep glazed green & white tent spire atop the entrance porch
        for t_i in range(6):
            ya = 9.0 + t_i * 0.75
            r0 = 1.85 * (1.0 - t_i / 6.6)
            r1 = 1.85 * (1.0 - (t_i + 1) / 6.6)
            yield 'tile_green' if t_i % 2 == 0 else 'white_stone', cylinder_y(r0, ya, ya + 0.75, px, pz, sections=8, r_top=r1)
        yield 'gold', cylinder_y(0.42, 13.5, 14.7, px, pz, sections=10, r_top=0.14)


def central_shatyor_tower():
    """The hollow 47.5 m central Church of the Intercession with octagonal drum, 3-tier kokoshniks & brick shatyor spire!"""
    # 1. Lower Hollow Masonry Core (y = 4.6..14.8 m) with 4 open axial arched passages into the surrounding chapels!
    n_c = 10
    dy = 10.2 / n_c
    for c in range(n_c):
        ya = 4.6 + c * dy
        yb = ya + dy
        for k in range(16):
            a0, a1 = k * tau / 16.0, (k + 1) * tau / 16.0
            # Open 4 axial doorways on lower 5 courses!
            if c < 5 and (k % 4 == 0):
                continue
            role = 'brick_red' if (c + k) % 2 == 0 else 'brick_light'
            yield role, ring_wedge(4.25, 5.55, ya, yb, a0, a1)
            # Projecting white-stone corner pilasters at octagon vertices
            if k % 2 == 0:
                px, pz = 5.65 * cos(a0), 5.65 * sin(a0)
                yield 'white_stone', cylinder_y(0.28, ya, yb, px, pz, sections=6)

    # Interior Gilded Orthodox Iconostasis Screen inside the central nave!
    for r_i in range(4):
        iy0 = 4.6 + r_i * 1.45
        yield 'gold' if r_i % 2 == 0 else 'dome_crimson', block(2.6, 3.0, iy0, iy0 + 1.38, -2.6, 2.6)

    # 2. High Octagonal Brick Clerestory Drum (y = 14.8..24.4 m) pierced by 8 tall arched windows!
    for c in range(9):
        ya = 14.8 + c * (9.6 / 9.0)
        yb = ya + (9.6 / 9.0)
        for k in range(16):
            a0, a1 = k * tau / 16.0, (k + 1) * tau / 16.0
            # 8 open clerestory windows on mid-height courses
            if 2 <= c <= 6 and (k % 2 == 1):
                continue
            role = 'white_stone' if c in (0, 8) else ('brick_red' if (c + k) % 2 == 0 else 'brick_dark')
            yield role, ring_wedge(4.15, 5.25, ya, yb, a0, a1)

    # 3. THREE CONCENTRIC STEPPED TIERS OF WHITE-STONE KOKOSHNIK CORBEL ARCHES (y = 24.4..29.6 m)!
    yield from _kokoshnik_ring(0.0, 24.4, 0.0, 4.3, 5.65, 2.1, 8, phase=0.0)
    yield from _kokoshnik_ring(0.0, 26.2, 0.0, 3.9, 5.15, 2.0, 8, phase=pi / 8.0)
    yield from _kokoshnik_ring(0.0, 27.9, 0.0, 3.5, 4.65, 1.9, 8, phase=0.0)

    # 4. SOARING HOLLOW OCTAGONAL BRICK TENT SPIRE (`SHATYOR`, y = 29.5..41.8 m) with green ceramic ribs!
    n_sh = 14
    y_sh0, y_sh1 = 29.5, 41.8
    r_sh_bot, r_sh_top = 4.25, 1.42
    for s in range(n_sh):
        f0, f1 = s / n_sh, (s + 1) / n_sh
        ya = y_sh0 + f0 * (y_sh1 - y_sh0)
        yb = y_sh0 + f1 * (y_sh1 - y_sh0)
        ro0 = r_sh_bot + (r_sh_top - r_sh_bot) * f0
        ro1 = r_sh_bot + (r_sh_top - r_sh_bot) * f1
        ri0 = max(0.55, ro0 - 0.55)
        ri1 = max(0.55, ro1 - 0.55)
        for k in range(8):
            a0, a1 = k * (tau / 8.0), (k + 1) * (tau / 8.0)
            role = 'tile_green' if (s % 3 == 1) else ('brick_red' if (s + k) % 2 == 0 else 'white_stone')
            yield role, dome_course_block(0.0, 0.0, 0.0, ri0, ya, ro0, ya, ri1, yb, ro1, yb, a0, a1)
            # Projecting glazed emerald-green corner rib climbing the octagonal tent edge!
            yield 'tile_green', dome_course_block(
                0.0, 0.0, 0.0, ro0 - 0.04, ya, ro0 + 0.18, ya, ro1 - 0.04, yb, ro1 + 0.18, yb, a0 - 0.04, a0 + 0.04
            )

    # Crown collar of miniature kokoshniks + tall gilded cupola drum + central GOLDEN ONION DOME (y = 41.8..48.2 m)!
    yield from _kokoshnik_ring(0.0, 41.4, 0.0, 1.25, 1.85, 1.15, 8, phase=pi / 8.0)
    yield 'white_stone', cylinder_y(1.22, 41.8, 43.4, 0.0, 0.0, sections=12)
    yield from _russian_onion_dome(0.0, 43.4, 0.0, 1.18, 1.82, 3.2, 'gold', 'gold_bright', n_rings=8, n_az=14, ribbed=True)


def _eight_satellite_chapels():
    """Four axial major chapels + four diagonal minor chapels crowned by 8 iconic polychrome onion domes!"""
    # 1. FOUR AXIAL MAJOR OCTAGONAL CHAPELS (N, S, E, W at R = 10.6 m, tower height ~25 m + 6.5 m polychrome onion dome!)
    axial_specs = [
        (0.0, 'dome_cobalt', 'white_stone', 1.35),       # East: swirling blue & white spiral dome
        (0.5 * pi, 'dome_crimson', 'white_stone', 0.0),  # South: diamond-faceted red & white dome
        (pi, 'tile_green', 'dome_crimson', 0.0),         # West: pineapple emerald & crimson dome
        (1.5 * pi, 'tile_green', 'gold_bright', -1.45),  # North: spiral-twisted emerald & yellow dome
    ]
    for ang, role_a, role_b, spiral in axial_specs:
        cx, cz = 10.6 * cos(ang), 10.6 * sin(ang)
        # Octagonal hollow brick chapel shaft (y = 4.6..17.6 m)
        for c in range(10):
            ya = 4.6 + c * 1.30
            yb = ya + 1.30
            for k in range(8):
                a0, a1 = k * (tau / 8.0), (k + 1) * (tau / 8.0)
                if c < 4 and k in (0, 4):
                    continue  # arched chapel interior passages
                role = 'white_stone' if c in (0, 9) else ('brick_red' if (c + k) % 2 == 0 else 'brick_light')
                yield role, ring_wedge(2.45, 3.25, ya, yb, a0, a1, cx=cx, cz=cz)
        # Two stepped tiers of white-stone kokoshnik gables (y = 17.6..21.2 m)
        yield from _kokoshnik_ring(cx, 17.6, cz, 2.55, 3.55, 1.95, 8, phase=0.0)
        yield from _kokoshnik_ring(cx, 19.3, cz, 2.20, 3.05, 1.75, 8, phase=pi / 8.0)
        # Pierced cylindrical cupola drum (y = 20.6..25.0 m)
        for c in range(4):
            ya = 20.6 + c * 1.10
            for k in range(8):
                a0, a1 = k * (tau / 8.0), (k + 1) * (tau / 8.0)
                if c in (1, 2) and k % 2 == 1:
                    continue  # drum windows!
                yield 'white_stone' if c == 3 else 'brick_red', ring_wedge(1.75, 2.25, ya, ya + 1.10, a0, a1, cx=cx, cz=cz)
        # Iconic Polychrome Russian Onion Dome (`Lukovitsa`, y = 25.0..32.0 m)!
        yield from _russian_onion_dome(cx, 25.0, cz, 2.15, 3.35, 5.8, role_a, role_b,
                                       n_rings=10, n_az=16, spiral=spiral, ribbed=True)

    # 2. FOUR DIAGONAL MINOR CHAPELS (NE, NW, SE, SW at R = 10.2 m, height ~18 m + 4.4 m jewel-toned onion dome!)
    diag_specs = [
        (0.25 * pi, 'gold', 'tile_green', 1.25),
        (0.75 * pi, 'dome_cobalt', 'gold_bright', 0.0),
        (1.25 * pi, 'dome_crimson', 'tile_green', -1.25),
        (1.75 * pi, 'dome_turquoise', 'white_stone', 0.0),
    ]
    for ang, role_a, role_b, spiral in diag_specs:
        cx, cz = 10.2 * cos(ang), 10.2 * sin(ang)
        for c in range(8):
            ya = 4.6 + c * 1.25
            yb = ya + 1.25
            for k in range(8):
                a0, a1 = k * (tau / 8.0), (k + 1) * (tau / 8.0)
                role = 'white_stone' if c in (0, 7) else ('brick_red' if (c + k) % 2 == 0 else 'brick_dark')
                yield role, ring_wedge(1.70, 2.35, ya, yb, a0, a1, cx=cx, cz=cz)
        yield from _kokoshnik_ring(cx, 14.6, cz, 1.80, 2.55, 1.55, 8, phase=pi / 8.0)
        yield 'white_stone', cylinder_y(1.65, 15.8, 18.8, cx, cz, sections=12)
        yield from _russian_onion_dome(cx, 18.8, cz, 1.62, 2.52, 4.4, role_a, role_b,
                                       n_rings=9, n_az=14, spiral=spiral, ribbed=True)


def _kolokolnya_bell_tower():
    """Iconic 17th-century Southeast Tent-Roofed Bell Tower (Kolokolnya) with arched belfry & bronze bells!"""
    bx, bz = 14.8, 13.8
    # Square white-and-brick bell tower base (y = 0.0..11.5 m)
    for c in range(8):
        ya = c * (11.5 / 8.0)
        yb = ya + (11.5 / 8.0)
        hw = 2.95 - 0.08 * c
        role = 'white_stone' if c in (0, 7) else ('brick_red' if c % 2 == 0 else 'brick_light')
        yield role, block(bx - hw, bx + hw, ya, yb, bz - hw, bz + hw)
    # Open Octagonal Arched Belfry Gallery (y = 11.5..16.2 m) with 8 white piers & suspended bronze bells!
    for k in range(8):
        a0 = k * (tau / 8.0)
        a1 = (k + 1) * (tau / 8.0)
        px, pz = bx + 2.25 * cos(a0), bz + 2.25 * sin(a0)
        yield 'white_stone', cylinder_y(0.32, 11.5, 15.6, px, pz, sections=8)
        yield 'white_stone', ring_wedge(1.75, 2.65, 15.6, 16.4, a0, a1, cx=bx, cz=bz)
    # Suspended bronze cathedral bells inside open belfry!
    yield 'gold', cylinder_y(0.82, 12.6, 14.2, bx, bz, sections=12, r_top=0.38)
    # Steep Green-Tiled Octagonal Bell-Tower Tent Spire (`Shatyor`, y = 16.4..26.0 m) + gilded cupola!
    for s in range(9):
        ya = 16.4 + s * (9.6 / 9.0)
        yb = ya + (9.6 / 9.0)
        r0 = 2.45 * (1.0 - s / 10.2)
        r1 = 2.45 * (1.0 - (s + 1) / 10.2)
        role = 'tile_green' if s % 2 == 0 else 'white_stone'
        yield role, cylinder_y(r0, ya, yb, bx, bz, sections=8, r_top=r1)
    yield from _russian_onion_dome(bx, 26.0, bz, 0.55, 0.92, 1.9, 'gold', 'gold_bright', n_rings=6, n_az=10, ribbed=False)


def members():
    """Yield watertight (role, Trimesh) brick, white-stone, glazed-tile & gold members of Saint Basil's Cathedral."""
    yield from _podklet_and_gallery()
    yield from central_shatyor_tower()
    yield from _eight_satellite_chapels()
    yield from _kolokolnya_bell_tower()
