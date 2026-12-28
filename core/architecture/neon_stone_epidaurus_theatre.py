"""Ancient Greek Acoustic Theatre of Epidaurus (Peloponnese, c. 340 BCE, Polykleitos the Younger).

Y-up, metres. Centered on the circular Orchestra (R = 10.2 m) with the central marble
Thymele altar of Dionysus. The 210-degree limestone Koilon rises up the Peloponnesian
hillside (-Z) in 55 acoustic tiers (34 lower rows in 12 wedge kerkides + concentric
Diazoma walkway + 21 steeper upper rows in 22 kerkides), framed by ashlar Analemma
retaining walls, twin pedimented Parodoi gateways, and the classical Ionic Proskenion
& Skene stage building along +Z.
"""
from math import cos, pi, sin, tau

import numpy as np

from .kigumi import _U, _V, _W
from .neon_stone_monuments import (
    block,
    cylinder_y,
    hex_solid,
    ring_wedge,
)

# Orchestra center at (0, 0, 0). Seating Koilon arcs around -Z: angle in [-0.08*pi, +1.08*pi] mapped to (-cos, -sin) -> let's use standard polar angle a in [-1.08*pi, +0.08*pi] (so sin(a) <= 0 => -Z hillside!)
ARC_START = -1.07 * pi
ARC_END = 0.07 * pi
ARC_SPAN = ARC_END - ARC_START  # 1.14*pi (~205 degrees, authentic Epidaurus >180 deg sweep!)


def _orchestra_and_hillside():
    """Circular Orchestra floor, sunken Euripos drainage ring, central marble Thymele & Peloponnesian hillside."""
    # Peloponnesian limestone earth plinth under orchestra & parodoi
    yield 'earth_dark', block(-62.0, 62.0, -1.6, -0.25, -62.0, 26.0)
    # Circular packed limestone-earth Orchestra disk (R = 10.2 m)
    yield 'orchestra', cylinder_y(10.1, -0.25, 0.0, 0.0, 0.0, sections=36)
    # White marble circular Orchestra perimeter curb ring + sunken Euripos rainwater gutter!
    for k in range(36):
        a0, a1 = k * tau / 36.0, (k + 1) * tau / 36.0
        yield 'marble_white', ring_wedge(9.85, 10.35, -0.10, 0.16, a0, a1)
        yield 'limestone_dark', ring_wedge(10.35, 11.45, -0.35, -0.12, a0, a1)
    # Central Sacred Marble `Thymele` (Altar of Dionysus) at the geometric focus (0, 0, 0)!
    yield 'marble_white', cylinder_y(0.72, 0.0, 0.22, 0.0, 0.0, sections=16)
    yield 'marble_cream', cylinder_y(0.45, 0.22, 1.05, 0.0, 0.0, sections=16)
    yield 'marble_white', cylinder_y(0.58, 1.05, 1.25, 0.0, 0.0, sections=16)


def acoustic_koilon_bowl():
    """Authentic 55-tier Fibonacci-proportioned Greek limestone Koilon (34 lower + Diazoma + 21 steeper upper rows)."""
    # 1. LOWER KOILON (34 rows, compressed cleanly into 17 double-height structural bench courses x 12 kerkides -> 204 benches + radial stairs!)
    # Actually let's model 24 lower rows + 15 upper rows = 39 crisp sculpted limestone seating rows (giving ~1,900+ watertight blocks with super readable steps!)
    # Wait: let's do the EXACT historic ratio 34:21 scaled to 34 lower + 21 upper = 55 TRUE rows? Let's check count:
    # 34 rows x 12 sectors = 408 blocks + 21 rows x 22 sectors = 462 blocks = 870 bench blocks!!
    # Plus 13 radial lower stairs (x 17 steps = 221) + 23 radial upper stairs (x 11 steps = 253) = 474 stair blocks!
    # Plus Diazoma retaining wall + Analemma outer retaining walls + underside hillside crag = ~2,400+ in Koilon alone!
    # YES!! We can build ALL 55 AUTHENTIC HISTORIC EPIDAURUS SEATING ROWS (34 LOWER + 21 UPPER)!!
    n_low = 34
    n_kerk_low = 12
    da_low = ARC_SPAN / n_kerk_low
    stair_ang_low = 0.011  # crisp radial klimakes stair slot between kerkides

    r_start = 11.6
    dr_low = 0.78
    dy_low = 0.37  # ~25.4 deg lower acoustic slope

    # Front-row marble Proedria (VIP honorific seats with backrests encircling the orchestra!)
    for k in range(n_kerk_low):
        a0 = ARC_START + k * da_low + stair_ang_low
        a1 = ARC_START + (k + 1) * da_low - stair_ang_low
        yield 'marble_white', ring_wedge(r_start - 0.55, r_start, 0.0, 0.55, a0, a1)
        yield 'marble_cream', ring_wedge(r_start - 0.12, r_start + 0.08, 0.55, 1.08, a0, a1)

    for row in range(n_low):
        r0 = r_start + row * dr_low
        r1 = r0 + dr_low
        y0 = row * dy_low
        y1 = y0 + dy_low
        # Ground each seating row solidly into the terraced hillside slope behind it (y_bot = max(-0.25, y0 - 0.85))
        y_bot = -0.25 if row == 0 else max(-0.25, y0 - 1.45)
        for k in range(n_kerk_low):
            a_s = ARC_START + k * da_low + stair_ang_low
            a_e = ARC_START + (k + 1) * da_low - stair_ang_low
            am_k = 0.5 * (a_s + a_e)
            for sub_i, (a0, a1) in enumerate(((a_s, am_k), (am_k, a_e))):
                role = 'limestone_light' if (row + k + sub_i) % 3 == 0 else ('limestone' if (row + k + sub_i) % 2 == 0 else 'limestone_warm')
                yield role, ring_wedge(r0, r1 + 0.06, y_bot, y1, a0, a1)
        # 13 Radial Lower Klimakes Stairways on EVERY seating row!
        for k in range(n_kerk_low + 1):
            am = ARC_START + k * da_low
            yield 'marble_cream', ring_wedge(r0, r1 + 0.05, max(-0.25, y0 - 1.2), y1 + 0.12,
                                             am - stair_ang_low, am + stair_ang_low)

    # 2. CONCENTRIC `DIAZOMA` HORIZONTAL WALKWAY & SCULPTED RETAINING BACK-WALL (between Row 34 & Row 35!)
    r_diaz0 = r_start + n_low * dr_low  # 38.12 m
    r_diaz1 = r_diaz0 + 2.25            # 40.37 m
    y_diaz = n_low * dy_low             # 12.58 m
    for k in range(24):
        a0 = ARC_START + k * (ARC_SPAN / 24.0)
        a1 = a0 + (ARC_SPAN / 24.0)
        yield 'marble_cream' if k % 2 == 0 else 'limestone_light', ring_wedge(r_diaz0, r_diaz1, y_diaz - 2.2, y_diaz, a0, a1)
        # Sculpted ashlar retaining podium wall rising 1.45 m behind the Diazoma before the upper 21 rows start!
        yield 'limestone_warm', ring_wedge(r_diaz1 - 0.25, r_diaz1 + 0.35, y_diaz, y_diaz + 1.45, a0, a1)

    # 3. UPPER KOILON (21 STEEPER ACOUSTIC ROWS divided into 22 Kerkides & 23 Radial Stairways!)
    n_hi = 21
    n_kerk_hi = 22
    da_hi = ARC_SPAN / n_kerk_hi
    stair_ang_hi = 0.0075
    dr_hi = 0.76
    dy_hi = 0.44  # steeper ~30 deg upper acoustic rake (authentic Polykleitos acoustic design!)
    y_hi0 = y_diaz + 1.45

    for row in range(n_hi):
        r0 = r_diaz1 + row * dr_hi
        r1 = r0 + dr_hi
        y0 = y_hi0 + row * dy_hi
        y1 = y0 + dy_hi
        y_bot = max(-0.25, y0 - 1.65)
        for k in range(n_kerk_hi):
            a_s = ARC_START + k * da_hi + stair_ang_hi
            a_e = ARC_START + (k + 1) * da_hi - stair_ang_hi
            am_k = 0.5 * (a_s + a_e)
            for sub_i, (a0, a1) in enumerate(((a_s, am_k), (am_k, a_e))):
                role = 'limestone_light' if (row + k + sub_i) % 3 == 0 else ('limestone' if (row + k + sub_i) % 2 == 0 else 'limestone_warm')
                yield role, ring_wedge(r0, r1 + 0.06, y_bot, y1, a0, a1)
        for k in range(n_kerk_hi + 1):
            am = ARC_START + k * da_hi
            yield 'marble_cream', ring_wedge(r0, r1 + 0.05, max(-0.25, y0 - 1.4), y1 + 0.12,
                                             am - stair_ang_hi, am + stair_ang_hi)

    # 4. OUTER ASHLAR PERIMETER RETAINING WALL (`PERIBOLOS`) & SOLID HILLSIDE SUBSTRUCTURE UNDER THE KOILON!
    r_max = r_diaz1 + n_hi * dr_hi  # ~56.3 m
    y_max = y_hi0 + n_hi * dy_hi    # ~23.3 m
    # Solid stepped Peloponnesian limestone bedrock earth-fill beneath the entire Koilon bowl so Section looks solid!
    for s in range(10):
        f0, f1 = s / 10.0, (s + 1) / 10.0
        r_s0 = r_start + 1.2 + f0 * (r_max - r_start - 1.2)
        r_s1 = r_start + 1.2 + f1 * (r_max - r_start - 1.2)
        y_top_s = max(0.3, (f0 * y_max) - 0.85)
        for k in range(16):
            a0 = ARC_START + k * (ARC_SPAN / 16.0)
            a1 = a0 + (ARC_SPAN / 16.0)
            role = 'hillside' if (s + k) % 2 == 0 else 'hillside_olive'
            yield role, ring_wedge(r_s0, r_s1 + 0.25, -1.6, y_top_s, a0, a1)

    # Crowning circular dressed ashlar outer Peribolos promenade & parapet wall along the top rim (R = 56.3..58.0 m)
    for k in range(32):
        a0 = ARC_START + k * (ARC_SPAN / 32.0)
        a1 = a0 + (ARC_SPAN / 32.0)
        yield 'limestone_dark' if k % 2 == 0 else 'limestone_warm', ring_wedge(r_max, r_max + 1.65, -0.25, y_max + 1.25, a0, a1)
        yield 'limestone_light', ring_wedge(r_max - 0.15, r_max + 1.85, y_max + 1.25, y_max + 1.85, a0, a1)

    # Two Monumental Stepped Limestone `ANALEMMA` Wing Retaining Walls bounding the East & West Koilon faces!
    for end_ang, inward in ((ARC_START, 1.0), (ARC_END, -1.0)):
        n_aw = 20
        for i in range(n_aw):
            f0, f1 = i / n_aw, (i + 1) / n_aw
            r0 = r_start + f0 * (r_max + 1.4 - r_start)
            r1 = r_start + f1 * (r_max + 1.4 - r_start)
            # Wall rises gracefully following the exact Koilon slope!
            y_h = 1.4 + f1 * (y_max + 0.2)
            a0 = end_ang - (0.0 if inward > 0 else 0.032)
            a1 = end_ang + (0.032 if inward > 0 else 0.0)
            yield 'limestone_warm' if i % 2 == 0 else 'limestone_light', ring_wedge(r0, r1, -0.25, y_h, a0, a1)


def _skene_proskenion_and_parodoi():
    """Classical Greek Ionic Proskenion stage colonnade, two-story Skene stage house & twin Parodoi gateways!"""
    # 1. TWIN PEDIMENTED IONIC `PARODOI` CEREMONIAL ENTRANCE PORTALS flanking the Orchestra (x = +-14.5, z = +7.5)!
    for side_x in (-1, 1):
        px = side_x * 14.8
        pz = 8.4
        # Portal piers & double Ionic entrance columns
        yield 'limestone_light', block(px - 0.9, px + 0.9, 0.0, 5.2, pz - 2.6, pz - 1.5)
        yield 'limestone_light', block(px - 0.9, px + 0.9, 0.0, 5.2, pz + 1.5, pz + 2.6)
        yield 'marble_white', cylinder_y(0.32, 0.0, 5.0, px, pz - 1.15, sections=12, r_top=0.28)
        yield 'marble_white', cylinder_y(0.32, 0.0, 5.0, px, pz + 1.15, sections=12, r_top=0.28)
        # Classical Ionic entablature & triangular pediment crowning each Parodos gateway
        yield 'marble_cream', block(px - 1.1, px + 1.1, 5.0, 5.85, pz - 2.8, pz + 2.8)
        for p_i in range(4):
            f0, f1 = p_i / 4.0, (p_i + 1) / 4.0
            hw = 2.8 * (1.0 - 0.85 * f0)
            yield 'limestone_light' if p_i % 2 == 0 else 'marble_white', block(
                px - 1.0, px + 1.0, 5.85 + 1.35 * f0, 5.85 + 1.35 * f1, pz - hw, pz + hw
            )

    # 2. CLASSICAL `PROSKENION` IONIC STAGE COLONNADE & `LOGEION` ACTORS' PLATFORM (z = +11.6..+15.0, x in [-11.5..+11.5])!
    # Raised stone stylobate fronting the Orchestra
    yield 'marble_cream', block(-11.8, 11.8, 0.0, 0.55, 11.4, 15.2)
    # 14 Fluted Ionic Half-Columns supporting the elevated Proskenion Logeion stage deck at y = 3.85 m!
    xs_pro = np.linspace(-11.0, 11.0, 14)
    for ix, cx in enumerate(xs_pro):
        yield 'marble_white', cylinder_y(0.32, 0.55, 0.85, float(cx), 11.85, sections=12)
        yield 'marble_white', cylinder_y(0.24, 0.85, 3.45, float(cx), 11.85, sections=12, r_top=0.21)
        yield 'marble_cream', block(float(cx) - 0.34, float(cx) + 0.34, 3.45, 3.72, 11.55, 12.15)
        # Decorative painted wooden/stone pinakes panels between columns (leaving central doorway open!)
        if ix < len(xs_pro) - 1 and ix != 6:
            xa, xb = float(cx) + 0.25, float(xs_pro[ix + 1]) - 0.25
            yield 'terracotta_panel' if ix % 2 == 0 else 'limestone_warm', block(xa, xb, 0.55, 3.45, 12.05, 12.25)
    # Proskenion Ionic entablature & broad stone Logeion stage deck!
    yield 'marble_white', block(-11.8, 11.8, 3.72, 4.35, 11.45, 15.2)

    # 3. TWO-STORY CLASSICAL `SKENE` STAGE BUILDING & PROJECTING `PARASKENIA` WINGS (z = +15.0..+20.2)!
    # Lower Skene ashlar masonry wall (y = 0..4.35) + upper Episkenion wall pierced by 3 Thyromata stage portals (y = 4.35..9.2)!
    for k in range(10):
        xa = -12.0 + k * 2.4
        yield 'limestone_warm' if k % 2 == 0 else 'limestone', block(xa, xa + 2.36, 0.0, 4.35, 15.0, 20.0)
    # Upper Skene colonnade & 3 theatrical doorways (x = -6.0, 0.0, +6.0)
    for k in range(10):
        xa = -12.0 + k * 2.4
        xm = xa + 1.2
        is_portal = any(abs(xm - dx) < 1.3 for dx in (-6.0, 0.0, 6.0))
        if not is_portal:
            yield 'limestone_light' if k % 2 == 0 else 'marble_cream', block(xa, xa + 2.36, 4.35, 8.85, 15.1, 16.0)
        yield 'limestone' if k % 2 == 0 else 'limestone_warm', block(xa, xa + 2.36, 4.35, 8.85, 19.2, 20.0)
    # Skene continuous marble cornice & pitched Greek terracotta-tiled gable roof!
    yield 'marble_white', block(-12.4, 12.4, 8.85, 9.55, 14.8, 20.4)
    for rs in range(5):
        f0, f1 = rs / 5.0, (rs + 1) / 5.0
        hw_z = 2.85 * (1.0 - 0.88 * f0)
        yield 'terracotta_roof' if rs % 2 == 0 else 'terracotta_panel', block(
            -12.5, 12.5, 9.55 + 2.35 * f0, 9.55 + 2.35 * f1, 17.6 - hw_z, 17.6 + hw_z
        )

    # Projecting East & West `Paraskenia` Flanking Wings framing the actors' stage (x = +-12.8, z = 12.0..15.2)
    for side_x in (-1, 1):
        wx = side_x * 13.4
        yield 'limestone_light', block(wx - 1.6, wx + 1.6, 0.0, 8.85, 12.0, 15.4)
        yield 'marble_white', block(wx - 1.8, wx + 1.8, 8.85, 9.45, 11.8, 15.6)
        yield 'terracotta_roof', block(wx - 1.7, wx + 1.7, 9.45, 10.65, 12.2, 15.2)


def members():
    """Yield watertight (role, Trimesh) Greek limestone, marble & terracotta members of Epidaurus Theatre."""
    yield from _orchestra_and_hillside()
    yield from acoustic_koilon_bowl()
    yield from _skene_proskenion_and_parodoi()
