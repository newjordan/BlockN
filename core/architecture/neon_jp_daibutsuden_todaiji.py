"""Todai-ji Daibutsuden (Great Buddha Hall, Nara): colossal double-eaved timber hall
with golden shibi ridge horns, central observation karahafu gable, towering six-tier
daibutsuyo through-bracket (sashi-hijiki) truss interior, octagonal bronze forecourt
lantern (Hakkaku-toro), and Vairocana Buddha seated on a golden lotus dais.
"""
from __future__ import annotations

from math import cos, pi, sin, tau
import numpy as np
import trimesh

from .neon_jp_kigumi import (
    SIDES,
    block,
    cylinder_y,
    daibutsuyo_mast,
    ensure_outward,
    irimoya_upper_gable,
    karahafu_gable,
    shibi_horn,
    sori_roof,
    taper_cylinder_y,
    translate,
    turn90,
)

# Reference mast coordinates for tests and exploded Panel 04 joinery closeup
JOINERY_MAST_POS = (16.8, 1.6, -12.0)


def _podium_and_forecourt():
    """Stepped Nara stone podium (kidan), broad paved approach, and octagonal bronze lantern."""
    # Broad paved precinct plaza
    yield "flagstone", block(-36.0, 36.0, -0.45, 0.0, -34.0, 28.0)
    # Two-tier dressed granite podium
    yield "ishi", block(-28.5, 28.5, 0.0, 0.85, -22.0, 22.0)
    yield "sangi", block(-27.2, 27.2, 0.85, 1.60, -20.8, 20.8)
    # Three monumental south approach stone stairways + rear stair
    for sx in (-11.0, 0.0, 11.0):
        hw = 3.8 if sx == 0.0 else 2.2
        for i in range(8):
            z = -22.0 - (8 - i) * 0.42
            yield "approach", block(sx - hw, sx + hw, 0.0, 1.60 * (i + 1) / 8, z, z + 0.42)
        for s in SIDES:
            yield "sangi", block(sx + s * (hw + 0.25) - 0.25, sx + s * (hw + 0.25) + 0.25, 0.0, 1.78, -25.4, -20.8)
    # Paved stone lantern walk axis
    yield "approach", block(-3.2, 3.2, 0.0, 0.14, -33.5, -25.4)

    # Iconic Hakkaku-toro (Octagonal Bronze Lantern) at (0, 0.14, -29.2)
    lx, lz = 0.0, -29.2
    y = 0.14
    # Tiered octagonal stone plinth
    yield "ishi", taper_cylinder_y(lx, lz, y, y + 0.55, 2.35, 2.15, sections=8)
    yield "sangi", taper_cylinder_y(lx, lz, y + 0.55, y + 1.05, 1.85, 1.60, sections=8)
    # Bronze lotus base, shaft, and firebox platform
    yield "bronze", taper_cylinder_y(lx, lz, y + 1.05, y + 1.55, 1.15, 0.65, sections=8)
    yield "bronze", cylinder_y(lx, lz, y + 1.55, y + 3.45, 0.46, sections=8)
    yield "bronze", taper_cylinder_y(lx, lz, y + 3.45, y + 4.10, 0.52, 1.32, sections=8)
    # Eight corner firebox mullions & open lattice
    for k in range(8):
        ang = k * tau / 8
        px, pz = lx + 1.02 * cos(ang), lz + 1.02 * sin(ang)
        yield "bronze", cylinder_y(px, pz, y + 4.10, y + 5.55, 0.09, sections=8)
    yield "gold", cylinder_y(lx, lz, y + 4.35, y + 5.25, 0.48, sections=8)  # glowing sacred flame core
    # Sweeping octagonal umbrella roof (kasa) with upturned corner scrolls + hoju finial
    yield "bronze", taper_cylinder_y(lx, lz, y + 5.55, y + 6.55, 1.88, 0.35, sections=8)
    for k in range(8):
        ang = k * tau / 8
        px, pz = lx + 1.78 * cos(ang), lz + 1.78 * sin(ang)
        yield "gold", block(px - 0.14, px + 0.14, y + 5.52, y + 5.88, pz - 0.14, pz + 0.14)
    yield "gold", taper_cylinder_y(lx, lz, y + 6.55, y + 7.25, 0.36, 0.08, sections=10)


def _daibutsuyo_hall_structure():
    """Lower mokoshi peristyle + towering upper moya core with 6-tier daibutsuyo through-brackets."""
    y_floor = 1.60

    # --- LOWER PERISTYLE (Mokoshi): a = 22.8, b = 17.6, head = 13.6 ---
    la, lb, l_head = 22.8, 17.6, 13.6
    # Perimeter Daibutsuyo 4-tier columns along all 4 walls
    xs_low = np.linspace(-la, la, 9)   # 8 bays wide (7 historic + corner rhythm)
    zs_low = np.linspace(-lb, lb, 7)   # 6 bays deep

    for x in xs_low:
        for side in SIDES:
            yield from daibutsuyo_mast(
                x, y_floor, side * lb, l_head, side=side, tiers=4, axis="z",
                radius=0.48, step_y=0.58, role_column="vermilion",
            )
    for z in zs_low[1:-1]:
        for side in SIDES:
            yield from daibutsuyo_mast(
                side * la, y_floor, z, l_head, side=side, tiers=4, axis="x",
                radius=0.48, step_y=0.58, role_column="vermilion",
            )

    # Continuous penetrating horizontal tie beams (nuki) & eaves purlins (keta) on lower ring
    for yn in (6.4, 9.6, l_head - 0.55):
        for s in SIDES:
            yield "nuki", block(-la - 0.6, la + 0.6, yn, yn + 0.36, s * lb - 0.16, s * lb + 0.16)
            yield "nuki", block(s * la - 0.16, s * la + 0.16, yn, yn + 0.36, -lb - 0.6, lb + 0.6)
    for s in SIDES:
        yield "keta", block(-la - 2.6, la + 2.6, l_head, l_head + 0.52, s * (lb + 2.4) - 0.24, s * (lb + 2.4) + 0.24)
        yield "keta", block(s * (la + 2.4) - 0.24, s * (la + 2.4) + 0.24, l_head, l_head + 0.52, -lb - 2.6, lb + 2.6)

    # Lower exterior plaster walls, renji clerestory grilles, and grand open south portal bays
    for s in SIDES:
        z = s * lb
        for i, (x0, x1) in enumerate(zip(xs_low[:-1], xs_low[1:])):
            # Keep central 2 south bays open so Vairocana Buddha is framed from the approach
            if s == -1 and i in (3, 4):
                yield "vermilion", block(x0 + 0.5, x1 - 0.5, 9.6, 10.15, z - 0.24, z + 0.24)
                yield "plaster", block(x0 + 0.5, x1 - 0.5, 10.15, l_head - 1.6, z - 0.12, z + 0.12)
                continue
            # Dark timber lower wainscoting / sanctuary doors + crisp white plaster + renji lattice
            if s == -1 and i in (2, 5):
                yield "dark_wood", block(x0 + 0.52, x1 - 0.52, y_floor, 7.6, z - 0.14, z + 0.14)
                yield "plaster", block(x0 + 0.52, x1 - 0.52, 7.6, l_head - 1.8, z - 0.12, z + 0.12)
            else:
                yield "plaster", block(x0 + 0.52, x1 - 0.52, y_floor, 7.4, z - 0.13, z + 0.13)
                yield "plaster", block(x0 + 0.52, x1 - 0.52, 10.2, l_head - 1.8, z - 0.13, z + 0.13)
                for mx in np.linspace(x0 + 0.72, x1 - 0.72, 11):
                    yield "renji", block(mx - 0.045, mx + 0.045, 7.4, 10.2, z - 0.09, z + 0.09)

    for s in SIDES:
        x = s * la
        for z0, z1 in zip(zs_low[:-1], zs_low[1:]):
            yield "plaster", block(x - 0.13, x + 0.13, y_floor, 7.4, z0 + 0.52, z1 - 0.52)
            yield "plaster", block(x - 0.13, x + 0.13, 10.2, l_head - 1.8, z0 + 0.52, z1 - 0.52)
            for mz in np.linspace(z0 + 0.72, z1 - 0.72, 10):
                yield "renji", block(x - 0.09, x + 0.09, 7.4, 10.2, mz - 0.045, mz + 0.045)

    # Lower sweeping hip roof skirt (mokoshi eave)
    yield from sori_roof(
        la + 4.4, lb + 4.4, run=8.4, rise=5.2, y=l_head - 0.45,
        rows=8, corner_lift=0.92, tile_density=2.4,
    )

    # --- UPPER CLERESTORY CORE (Moya): a = 16.8, b = 12.0, head = 27.6 ---
    ua, ub, u_head = 16.8, 12.0, 27.6
    xs_up = np.linspace(-ua, ua, 7)    # 6 great bays
    zs_up = np.linspace(-ub, ub, 5)    # 4 great bays

    # Towering 6-tier Daibutsuyo through-bracket masts rising full height from podium (26 m tall!)
    for x in xs_up:
        for side in SIDES:
            yield from daibutsuyo_mast(
                x, y_floor, side * ub, u_head, side=side, tiers=6, axis="z",
                radius=0.62, step_y=0.64, role_column="hashira",
            )
    for z in zs_up[1:-1]:
        for side in SIDES:
            yield from daibutsuyo_mast(
                side * ua, y_floor, z, u_head, side=side, tiers=6, axis="x",
                radius=0.62, step_y=0.64, role_column="hashira",
            )

    # Massive interior Daibutsuyo penetrating tie beams (tsunagi-koryo) linking lower and upper columns
    for x in xs_up:
        for side in SIDES:
            yield "beam", block(x - 0.28, x + 0.28, 12.4, 13.15, min(side * ub, side * lb), max(side * ub, side * lb))
    for z in zs_up:
        for side in SIDES:
            yield "beam", block(min(side * ua, side * la), max(side * ua, side * la), 12.4, 13.15, z - 0.28, z + 0.28)

    # Upper perimeter nuki ties, wall band, gilded kanmado observation window, and eaves purlins
    for yn in (18.4, 21.8, u_head - 0.65):
        for s in SIDES:
            yield "nuki", block(-ua - 0.7, ua + 0.7, yn, yn + 0.42, s * ub - 0.20, s * ub + 0.20)
            yield "nuki", block(s * ua - 0.20, s * ua + 0.20, yn, yn + 0.42, -ub - 0.7, ub + 0.7)
    for s in SIDES:
        yield "keta", block(-ua - 3.6, ua + 3.6, u_head, u_head + 0.65, s * (ub + 3.3) - 0.28, s * (ub + 3.3) + 0.28)
        yield "keta", block(s * (ua + 3.3) - 0.28, s * (ua + 3.3) + 0.28, u_head, u_head + 0.65, -ub - 3.6, ub + 3.6)

    # Upper clerestory walls (y = 18.2..24.4)
    for s in SIDES:
        z = s * ub
        for i, (x0, x1) in enumerate(zip(xs_up[:-1], xs_up[1:])):
            if s == -1 and i in (2, 3):
                # Central observation window (kanmado) framed in vermilion & gold above the karahafu!
                yield "vermilion", block(x0 + 0.65, x1 - 0.65, 18.2, 18.75, z - 0.24, z + 0.24)
                yield "gold", block(x0 + 0.65, x1 - 0.65, 22.8, 23.35, z - 0.24, z + 0.24)
                for mx in np.linspace(x0 + 0.85, x1 - 0.85, 8):
                    yield "gold", block(mx - 0.05, mx + 0.05, 18.75, 22.8, z - 0.08, z + 0.08)
                continue
            yield "plaster", block(x0 + 0.65, x1 - 0.65, 18.2, 20.0, z - 0.15, z + 0.15)
            yield "plaster", block(x0 + 0.65, x1 - 0.65, 22.6, 24.0, z - 0.15, z + 0.15)
            for mx in np.linspace(x0 + 0.85, x1 - 0.85, 10):
                yield "renji", block(mx - 0.05, mx + 0.05, 20.0, 22.6, z - 0.10, z + 0.10)
    for s in SIDES:
        x = s * ua
        for z0, z1 in zip(zs_up[:-1], zs_up[1:]):
            yield "plaster", block(x - 0.15, x + 0.15, 18.2, 20.0, z0 + 0.65, z1 - 0.65)
            yield "plaster", block(x - 0.15, x + 0.15, 22.6, 24.0, z0 + 0.65, z1 - 0.65)
            for mz in np.linspace(z0 + 0.85, z1 - 0.85, 10):
                yield "renji", block(x - 0.10, x + 0.10, 20.0, 22.6, mz - 0.05, mz + 0.05)

    # Signature monumental south central KARAHAFU gable arching over the observation window!
    yield from karahafu_gable(
        cx=0.0, y=17.35, z=-lb - 4.25, half_w=6.8, rise=4.85, depth=9.5,
        side=-1, axis="z", steps=28,
        role_gable="plaster", role_barge="vermilion", role_cap="kawara", role_gegyo="gold",
    )
    # Gilded frame trim inside the karahafu arch
    yield "gold", block(-5.2, 5.2, 17.35, 17.75, -lb - 4.35, -lb - 4.00)

    # Colossal Daibutsuyo interior roof truss (transverse great rainbow beams, king/queen posts, ridge spine)
    for x in xs_up[1:-1]:
        yield "beam", block(x - 0.42, x + 0.42, u_head + 0.65, u_head + 1.85, -ub - 0.4, ub + 0.4)
        yield "beam", block(x - 0.36, x + 0.36, u_head + 4.8, u_head + 5.75, -7.2, 7.2)
        yield "king", block(x - 0.32, x + 0.32, u_head + 1.85, 39.6, -0.32, 0.32)
        for sz in (-6.2, 6.2):
            yield "truss", block(x - 0.26, x + 0.26, u_head + 1.85, u_head + 4.8, sz - 0.26, sz + 0.26)
        for sz in (-3.2, 3.2):
            yield "truss", block(x - 0.24, x + 0.24, u_head + 5.75, 37.2, sz - 0.24, sz + 0.24)
    yield "spine", block(-12.5, 12.5, 39.4, 40.3, -0.40, 0.40)

    # Coffered ceiling beams framing the sacred nave above the Buddha
    for x in np.linspace(-13.5, 13.5, 10):
        yield "coffer", block(x - 0.14, x + 0.14, u_head + 0.10, u_head + 0.42, -10.5, 10.5)
    for z in np.linspace(-10.5, 10.5, 8):
        yield "coffer", block(-13.5, 13.5, u_head + 0.10, u_head + 0.42, z - 0.14, z + 0.14)

    # Monumental upper sweeping sori roof skirt + soaring irimoya hip-and-gable crown
    yield from sori_roof(
        ua + 5.0, ub + 5.0, run=9.2, rise=6.8, y=u_head - 0.35,
        rows=9, corner_lift=1.25, tile_density=2.4,
    )
    crown_y = u_head - 0.35 + 6.8
    yield from irimoya_upper_gable(
        half_x=12.6, half_z=7.8, y_base=crown_y, rise=6.6,
        steps=12, ridge_extend=1.1,
    )
    # Massive golden shibi owl-tail horns crowning both ends of the 27-metre ridge!
    ridge_top = crown_y + 6.6 + 0.82
    yield "gold", block(-13.5, 13.5, ridge_top - 0.18, ridge_top + 0.08, -0.38, 0.38)
    for sx in SIDES:
        yield from shibi_horn(sx * 13.4, ridge_top, 0.0, facing=sx, scale=1.62)


def _great_buddha_and_lotus_dais():
    """Colossal seated Vairocana Buddha (Daibutsu) on a tiered stone & golden lotus dais with halo."""
    def oval(cx, cy, cz, rx, ry, rz, sub=2):
        m = trimesh.creation.icosphere(subdivisions=sub)
        m.apply_scale([rx, ry, rz])
        m.apply_translation([cx, cy, cz])
        return ensure_outward(m)

    y0 = 1.60
    # Octagonal stepped stone altar dais (Shumidan)
    yield "dais", taper_cylinder_y(0.0, 1.0, y0, y0 + 1.4, 8.6, 8.2, sections=8)
    yield "dais", taper_cylinder_y(0.0, 1.0, y0 + 1.4, y0 + 2.6, 7.6, 7.2, sections=8)
    yield "gold", taper_cylinder_y(0.0, 1.0, y0 + 2.6, y0 + 3.2, 7.35, 7.05, sections=16)

    # Double ring of sculpted golden lotus petals (Rengeza)
    for ring, (n_pet, rx, rz, py, sy) in enumerate([(32, 6.75, 5.45, y0 + 3.55, 1.05), (24, 5.65, 4.45, y0 + 4.15, 0.90)]):
        for i in range(n_pet):
            t = (i + 0.5 * ring) * tau / n_pet
            yield "lotus", oval(rx * cos(t), py, 1.0 + rz * sin(t), 0.72, sy, 0.58, sub=1)

    # Seated Great Bronze Buddha (y = 5.6..21.4)
    yb = y0 + 4.2
    # Crossed lotus knees & draped robes
    yield "robe", oval(0.0, yb + 1.8, 1.0, 6.2, 2.2, 4.1, sub=2)
    yield "robe", oval(0.0, yb + 5.6, 1.0, 4.3, 4.8, 2.9, sub=2)
    # Broad shoulders & arms
    for s in SIDES:
        yield "robe", oval(s * 3.65, yb + 6.4, 0.6, 1.45, 3.1, 1.75, sub=2)
    # Right hand raised (Abhaya-mudra) & Left hand resting (Varada-mudra)
    yield "bronze", oval(-4.1, yb + 6.8, -1.8, 0.95, 1.45, 0.55, sub=2)
    for f in range(5):
        yield "bronze", oval(-4.75 + 0.32 * f, yb + 8.0, -1.8, 0.18, 0.85 - 0.10 * abs(f - 2), 0.22, sub=1)
    yield "bronze", oval(3.1, yb + 3.4, -2.0, 1.95, 0.52, 1.05, sub=2)
    # Neck, serene head, elongated ears, brow jewel (urna) & spiral curls (rahotsu)
    yield "bronze", cylinder_y(0.0, 1.0, yb + 9.4, yb + 10.6, 1.35, sections=14)
    yield "bronze", oval(0.0, yb + 12.2, 1.0, 2.45, 2.95, 2.45, sub=2)
    yield "gold", oval(0.0, yb + 12.9, -1.38, 0.20, 0.20, 0.16, sub=1)
    for s in SIDES:
        yield "bronze", oval(s * 2.38, yb + 11.8, 1.0, 0.42, 1.25, 0.45, sub=1)
    for row in range(5):
        n_curls = 26 - 4 * row
        r_row = 2.25 * cos(0.30 * row)
        for i in range(n_curls):
            t = i * tau / n_curls
            yield "hair", oval(r_row * cos(t), yb + 13.6 + 0.45 * row, 1.0 + r_row * sin(t), 0.34, 0.34, 0.34, sub=1)
    # Topknot (ushnisha)
    yield "hair", oval(0.0, yb + 15.8, 1.0, 1.05, 0.85, 1.05, sub=1)

    # Towering golden halo mandorla (Kohai) behind the Buddha with 16 golden medallions
    for s in SIDES:
        yield "bronze", block(s * 4.5 - 0.18, s * 4.5 + 0.18, y0 + 2.6, yb + 4.5, 4.6, 5.0)
    for i in range(64):
        t = i * tau / 64
        rx, ry = 8.4, 10.4
        yield "gold", oval(rx * cos(t), yb + 8.6 + ry * sin(t), 5.2, 0.42, 0.42, 0.24, sub=1)
    for i in range(16):
        t = i * tau / 16
        yield "lotus", oval(6.8 * cos(t), yb + 8.6 + 8.4 * sin(t), 5.0, 0.62, 0.72, 0.28, sub=1)


def members():
    """Yield all watertight solid members of Todai-ji Daibutsuden Great Buddha Hall."""
    yield from _podium_and_forecourt()
    yield from _daibutsuyo_hall_structure()
    yield from _great_buddha_and_lotus_dais()
