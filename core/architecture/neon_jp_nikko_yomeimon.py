"""Nikko Yomeimon Sunlight Gate & Sacred Shinkyo Bridge: lavishly detailed two-storey
ceremonial Toshogu gate with white gofun-lacquered columns, polychrome three-tier
mitesaki-tokyo bracketry, four undulating karahafu gables, flanking carved Kairo
cloisters, stone staircase & torii approach, and the crimson arched Shinkyo bridge
spanning the Daiya river ravine on granite piers.
"""
from __future__ import annotations

from math import pi, sin
import numpy as np

from .neon_jp_kigumi import (
    SIDES,
    balustrade_run,
    block,
    cylinder_y,
    ensure_outward,
    irimoya_upper_gable,
    kanawa_tsugi,
    karahafu_gable,
    mitesaki_bracket,
    shachihoko,
    solid,
    sori_roof,
    taper_cylinder_y,
    tokyo_bracket,
)
from .kigumi import _U, _V, _W

# Reference 3-tier Mitesaki bracket station on the Yomeimon upper south eave for tests & Panel 04 closeup
MITESAKI_STATION = (0.0, 11.75, -3.2)


def _ravine_terrace_and_shinkyo_bridge():
    """Daiya river gorge, crimson arched Shinkyo sacred bridge on granite torii piers, and stone terrace."""
    # Upper temple sanctuary terrace supporting Yomeimon & flanking Kairo cloisters (y = 0..3.2, z in [-5.5, 10.5])
    yield "ishi", block(-26.5, 26.5, 0.0, 2.95, -5.5, 10.5)
    yield "flagstone", block(-26.2, 26.2, 2.95, 3.20, -5.2, 10.2)
    # Stone retaining parapet along terrace front edge (split for the grand central staircase)
    for sx in SIDES:
        x0, x1 = (4.2, 26.0) if sx > 0 else (-26.0, -4.2)
        yield "sangi", block(x0, x1, 3.20, 4.05, -5.5, -4.8)

    # Grand ceremonial stone stairway rising from forecourt (y=0.0, z=-11.8) to Yomeimon terrace (y=3.20, z=-5.5)
    n_steps = 16
    for i in range(n_steps):
        z0 = -11.8 + (6.3 * i) / n_steps
        z1 = -11.8 + (6.3 * (i + 1)) / n_steps
        yield "approach", block(-3.8, 3.8, 0.0, 3.20 * (i + 1) / n_steps, z0, z1)
    for sx in SIDES:
        yield "sangi", block(sx * 4.0 - 0.30, sx * 4.0 + 0.30, 0.0, 3.65, -11.8, -5.2)

    # Paved middle landing & ceremonial crimson/black Myojin Torii gate at z = -12.6
    yield "flagstone", block(-26.5, 26.5, -0.40, 0.0, -14.2, -5.5)
    tz = -12.8
    for sx in SIDES:
        yield "ishi", cylinder_y(sx * 3.1, tz, 0.0, 0.65, 0.42, sections=12)
        yield "vermilion", taper_cylinder_y(sx * 3.1, tz, 0.65, 6.25, 0.30, 0.24, sections=12)
        yield "black", cylinder_y(sx * 3.1, tz, 0.65, 1.35, 0.33, sections=12)
    yield "vermilion", block(-4.4, 4.4, 4.95, 5.38, tz - 0.16, tz + 0.16)
    yield "vermilion", block(-4.9, 4.9, 6.10, 6.52, tz - 0.24, tz + 0.24)
    yield "black", block(-5.2, 5.2, 6.52, 6.82, tz - 0.30, tz + 0.30)
    yield "gold", block(-0.42, 0.42, 5.38, 6.10, tz - 0.18, tz + 0.18)  # gilded shrine tablet (gakuzuka)

    # Daiya mountain river gorge (z in [-26.0, -14.2]) & southern approach embankment (z in [-29.0, -26.0])
    yield "water", block(-26.5, 26.5, -2.40, -1.55, -26.2, -14.0)
    yield "ishi", block(-26.5, 26.5, -2.40, 0.0, -29.0, -25.8)
    yield "moss", block(-26.2, -4.0, 0.0, 0.24, -28.6, -26.0)
    yield "moss", block(4.0, 26.2, 0.0, 0.24, -28.6, -26.0)
    yield "flagstone", block(-4.0, 4.0, 0.0, 0.16, -28.8, -25.8)
    # Steep mossy gorge banks flanking the river
    for z_bank in (-25.8, -14.2):
        yield "ishi", block(-26.5, 26.5, -2.40, -0.35, z_bank - 0.85, z_bank + 0.85)

    # Iconic Crimson SHINKYO Sacred Arched Bridge spanning the Daiya river ravine (z in [-26.2, -14.0])!
    za, zb = -26.2, -14.0
    bw = 2.45
    # Two massive pairs of granite torii-framed bridge piers standing in the river gorge
    for pz in (-22.6, -17.6):
        for sx in SIDES:
            yield "ishi", taper_cylinder_y(sx * 2.05, pz, -2.35, 1.35, 0.48, 0.36, sections=10)
        yield "sangi", block(-2.6, 2.6, 0.65, 1.15, pz - 0.26, pz + 0.26)
        yield "sangi", block(-2.3, 2.3, -0.65, -0.25, pz - 0.22, pz + 0.22)

    # Graceful soaring crimson bow-arch bridge deck, lacquered box-beam stringers, & gilded giboshi rails
    n_seg = 28
    for i in range(n_seg):
        t0, t1 = i / n_seg, (i + 1) / n_seg
        z0 = za + (zb - za) * t0
        z1 = za + (zb - za) * t1
        h0 = 0.15 + 2.35 * sin(pi * t0)
        h1 = 0.15 + 2.35 * sin(pi * t1)
        hm = 0.5 * (h0 + h1)
        # Planked deck
        zs = z0 + (z1 - z0) * _W
        ys_deck = h0 + (h1 - h0) * _W + 0.16 * _V
        xs_deck = -bw + (2 * bw) * _U
        yield "dark_wood", solid(np.column_stack((xs_deck, ys_deck, zs)))
        # Flanking crimson arch girder, mid-rail, top handrail & black cap rail
        for sx in SIDES:
            px = sx * (bw - 0.12)
            for dy, th, half_w, role in [
                (-0.42, 0.42, 0.14, "vermilion"),
                (0.58, 0.10, 0.08, "vermilion"),
                (1.06, 0.13, 0.11, "vermilion"),
                (1.19, 0.07, 0.12, "black"),
            ]:
                xs = (px - half_w) + 2.0 * half_w * _U
                ys = (h0 + dy) + (h1 - h0) * _W + th * _V
                yield role, solid(np.column_stack((xs, ys, zs)))
        # Bridge rail posts & gleaming golden giboshi finials!
        if i % 4 == 0 or i == n_seg - 1:
            z_post = z0 if i < n_seg - 1 else z1
            h_post = h0 if i < n_seg - 1 else h1
            for sx in SIDES:
                px = sx * (bw - 0.12)
                yield "vermilion", block(px - 0.09, px + 0.09, h_post + 0.14, h_post + 1.32, z_post - 0.09, z_post + 0.09)
                yield "gold", taper_cylinder_y(px, z_post, h_post + 1.32, h_post + 1.66, 0.11, 0.035, sections=10)
        else:
            for sx in SIDES:
                px = sx * (bw - 0.12)
                yield "vermilion", block(px - 0.04, px + 0.04, hm + 0.14, hm + 1.06, 0.5 * (z0 + z1) - 0.04, 0.5 * (z0 + z1) + 0.04)


def _yomeimon_gate():
    """Two-storey ceremonial Yomeimon Sunlight Gate with white lacquer columns, 3-tier mitesaki, & 4 karahafu gables."""
    y0 = 3.20
    a, b = 5.4, 3.2
    y_mid = 7.40
    y_bal = 8.45
    y_top = 11.75

    # 12 Gleaming white gofun-lacquered columns (4 x 3 bay grid) on black-lacquered plinths with gold collars!
    xs = np.linspace(-a, a, 4)    # -5.4, -1.8, +1.8, +5.4
    zs = np.linspace(-b, b, 3)    # -3.2, 0.0, +3.2
    for x in xs:
        for z in zs:
            # Ground-storey columns (all 12 positions, open central portal at x in [-1.8, 1.8])
            yield "ishi", cylinder_y(x, z, y0, y0 + 0.25, 0.36, sections=12)
            yield "black", cylinder_y(x, z, y0 + 0.25, y0 + 0.58, 0.30, sections=12)
            yield "white_lacquer", cylinder_y(x, z, y0 + 0.58, y_mid - 0.38, 0.25, sections=14)
            # Decorative golden metal collar bands (kanagu) at base, mid-shaft, and capital!
            for yg in (y0 + 0.62, y0 + 2.15, y_mid - 0.68):
                yield "gold", cylinder_y(x, z, yg, yg + 0.16, 0.275, sections=14)
            # Upper-storey perimeter white-lacquered columns
            if abs(x) == a or abs(z) == b:
                yield "white_lacquer", cylinder_y(x, z, y_bal, y_top - 0.36, 0.22, sections=14)
                for yg in (y_bal + 0.15, y_top - 0.62):
                    yield "gold", cylinder_y(x, z, yg, yg + 0.14, 0.245, sections=14)

    # Lower storey guardian niches (outer bays |x| in [1.8, 5.4]) with gilded carved screens & vermilion lattice
    for s in SIDES:
        x_lo, x_hi = (1.8, 5.4) if s > 0 else (-5.4, -1.8)
        xc = 0.5 * (x_lo + x_hi)
        # Floor dais & seated guardian shrine pedestal in each side bay
        yield "black", block(x_lo + 0.25, x_hi - 0.25, y0, y0 + 0.72, -b + 0.25, b - 0.25)
        yield "gold", taper_cylinder_y(xc, 0.0, y0 + 0.72, y0 + 2.65, 0.55, 0.32, sections=10)
        # Side carved polychrome end walls & rear/front lattice grilles
        yield "gold", block(s * a - 0.12, s * a + 0.12, y0 + 0.72, y_mid - 0.55, -b + 0.25, b - 0.25)
        for sz in SIDES:
            for mx in np.linspace(x_lo + 0.42, x_hi - 0.42, 7):
                yield "vermilion", block(mx - 0.04, mx + 0.04, y0 + 0.72, y_mid - 0.85, sz * b - 0.05, sz * b + 0.05)
            yield "gold", block(x_lo + 0.25, x_hi - 0.25, y_mid - 0.85, y_mid - 0.38, sz * b - 0.12, sz * b + 0.12)

    # Central portal richly carved transom (koryo rainbow beam + gilded dragon carving panel!)
    for sz in SIDES:
        yield "white_lacquer", block(-1.8, 1.8, y_mid - 0.95, y_mid - 0.40, sz * b - 0.18, sz * b + 0.18)
        yield "gold", block(-1.55, 1.55, y_mid - 0.82, y_mid - 0.52, sz * b - 0.23, sz * b + 0.23)
    # Coffered ceiling over the central gateway passage
    for x in np.linspace(-1.6, 1.6, 5):
        yield "coffer", block(x - 0.08, x + 0.08, y_mid - 0.38, y_mid - 0.12, -b + 0.2, b - 0.2)
    for z in np.linspace(-b + 0.4, b - 0.4, 6):
        yield "coffer", block(-1.6, 1.6, y_mid - 0.38, y_mid - 0.12, z - 0.08, z + 0.08)

    # Lower-storey eaves beams (kanawa-tsugi scarfed front/rear girders) + 2-tier polychrome brackets!
    for sz in SIDES:
        yield from kanawa_tsugi(0.0, y_mid - 0.38, sz * b, a + 0.25, axis="x", width=0.36, height=0.38,
                                role_a="white_lacquer", role_b="white_lacquer", role_pin="gold")
    for sx in SIDES:
        yield "white_lacquer", block(sx * a - 0.18, sx * a + 0.18, y_mid - 0.38, y_mid, -b - 0.25, b + 0.25)

    for sz in SIDES:
        for x in np.linspace(-a, a, 7):
            yield from mitesaki_bracket(
                x, y_mid, sz * b, sz, tiers=2, step=0.36, scale=0.64, axis="z", include_odaruki=False,
                role_masu="gold", role_hijiki="vermilion", role_makito="white_lacquer",
            )
    for sx in SIDES:
        for z in np.linspace(-b, b, 5):
            yield from mitesaki_bracket(
                sx * a, y_mid, z, sx, tiers=2, step=0.36, scale=0.64, axis="x", include_odaruki=False,
                role_masu="gold", role_hijiki="vermilion", role_makito="white_lacquer",
            )

    # --- UPPER STOREY BALCONY (y = 8.45..11.75) ---
    ba, bb = a + 1.05, b + 1.05
    yield "black", block(-ba, ba, y_bal - 0.24, y_bal, -bb, bb)
    yield "gold", block(-ba - 0.06, ba + 0.06, y_bal - 0.30, y_bal - 0.18, -bb - 0.06, bb + 0.06)
    # Ornate vermilion, black & gold koran balcony balustrade wrapping all 4 sides
    yield from balustrade_run(-ba, -bb, ba, -bb, y_bal, height=1.02)
    yield from balustrade_run(-ba, bb, ba, bb, y_bal, height=1.02)
    yield from balustrade_run(-ba, -bb, -ba, bb, y_bal, height=1.02)
    yield from balustrade_run(ba, -bb, ba, bb, y_bal, height=1.02)

    # Lavishly carved gold, white-lacquer, and vermilion upper-storey sanctuary walls & central tablet!
    for sz in SIDES:
        z = sz * b
        for i, (x0, x1) in enumerate(zip(xs[:-1], xs[1:])):
            yield "white_lacquer", block(x0 + 0.22, x1 - 0.22, y_bal, y_bal + 0.85, z - 0.10, z + 0.10)
            yield "gold", block(x0 + 0.24, x1 - 0.24, y_bal + 0.85, y_top - 0.95, z - 0.11, z + 0.11)
            yield "vermilion", block(x0 + 0.22, x1 - 0.22, y_top - 0.95, y_top - 0.36, z - 0.12, z + 0.12)
            # Carved relief gold trim bars
            for mx in np.linspace(x0 + 0.45, x1 - 0.45, 5):
                yield "black", block(mx - 0.035, mx + 0.035, y_bal + 0.85, y_top - 0.95, z - 0.13, z + 0.13)
    for sx in SIDES:
        x = sx * a
        for z0, z1 in zip(zs[:-1], zs[1:]):
            yield "white_lacquer", block(x - 0.10, x + 0.10, y_bal, y_bal + 0.85, z0 + 0.22, z1 - 0.22)
            yield "gold", block(x - 0.11, x + 0.11, y_bal + 0.85, y_top - 0.95, z0 + 0.24, z1 - 0.24)
            yield "vermilion", block(x - 0.12, x + 0.12, y_top - 0.95, y_top - 0.36, z0 + 0.22, z1 - 0.22)
    # Iconic Imperial Gold-and-Black Name Plaque ("To-sho-Dai-Gongen") centered on south upper facade!
    yield "black", block(-0.62, 0.62, y_bal + 1.35, y_top - 0.25, -b - 0.26, -b - 0.10)
    yield "gold", block(-0.48, 0.48, y_bal + 1.48, y_top - 0.38, -b - 0.30, -b - 0.22)

    # Upper eaves perimeter girders + interior roof truss
    for sz in SIDES:
        yield "white_lacquer", block(-a - 0.25, a + 0.25, y_top - 0.36, y_top, sz * b - 0.18, sz * b + 0.18)
    for sx in SIDES:
        yield "white_lacquer", block(sx * a - 0.18, sx * a + 0.18, y_top - 0.36, y_top, -b - 0.25, b + 0.25)
    for x in (-3.6, 0.0, 3.6):
        yield "beam", block(x - 0.22, x + 0.22, y_top + 0.20, y_top + 0.72, -b, b)
        yield "king", block(x - 0.18, x + 0.18, y_top + 0.72, 17.5, -0.18, 0.18)
    yield "spine", block(-4.4, 4.4, 17.3, 17.7, -0.22, 0.22)

    # Signature THREE-TIER Polychrome MITESAKI-TOKYO Bracketry crowning all four upper eaves!
    for sz in SIDES:
        for x in np.linspace(-a, a, 7):
            yield from mitesaki_bracket(
                x, y_top, sz * b, sz, tiers=3, step=0.40, scale=0.68, axis="z", include_odaruki=True,
                role_masu="gold", role_hijiki="vermilion", role_makito="white_lacquer", role_odaruki="odaruki",
            )
    for sx in SIDES:
        for z in (-2.0, 0.0, 2.0):
            yield from mitesaki_bracket(
                sx * a, y_top, z, sx, tiers=3, step=0.40, scale=0.68, axis="x", include_odaruki=True,
                role_masu="gold", role_hijiki="vermilion", role_makito="white_lacquer", role_odaruki="odaruki",
            )

    # Monumental Copper-Dark Irimoya Roof + FOUR Curved KARAHAFU Gables (front, rear, AND both sides)!
    eave_y = y_top + 1.15  # 12.90
    yield from sori_roof(
        a + 2.95, b + 2.95, run=3.4, rise=2.25, y=eave_y,
        rows=7, corner_lift=0.88, tile_density=3.8,
        role_tile="copper", role_roll="kawara_roll", role_rafter="taruki", role_fascia="black",
    )
    crown_y = eave_y + 2.25
    yield from irimoya_upper_gable(
        half_x=4.9, half_z=2.75, y_base=crown_y, rise=2.65,
        steps=10, role_roof="copper", role_gable="gold", role_barge="black", role_ridge="black",
        role_gegyo="gold", ridge_extend=0.80,
    )
    # Four signature undulating KARAHAFU gables: Front & Rear + East & West Side Gables!
    for sz in SIDES:
        yield from karahafu_gable(
            0.0, eave_y + 0.18, sz * (b + 2.90), half_w=3.25, rise=2.15, depth=3.1,
            side=sz, axis="z", steps=24,
            role_gable="gold", role_barge="black", role_cap="copper", role_gegyo="gold",
        )
    for sx in SIDES:
        yield from karahafu_gable(
            sx * (a + 2.90), eave_y + 0.18, 0.0, half_w=2.55, rise=1.75, depth=2.8,
            side=sx, axis="x", steps=22,
            role_gable="gold", role_barge="black", role_cap="copper", role_gegyo="gold",
        )
    # Gilded ridge spine & sculpted dragon-shachihoko finials
    ridge_top = crown_y + 2.65 + 0.82
    yield "gold", block(-5.6, 5.6, ridge_top - 0.14, ridge_top + 0.06, -0.34, 0.34)
    for sx in SIDES:
        yield from shachihoko(sx * 5.25, ridge_top, 0.0, facing=sx, scale=0.95, role="gold")


def _flanking_carved_kairo_cloisters():
    """Symmetrical flanking polychrome Kairo sacred cloister galleries extending east & west from Yomeimon."""
    y0 = 3.20
    y_eave = 7.35
    wb = 2.05

    for side in SIDES:
        xa = side * 6.0
        xb = side * 24.5
        lo, hi = min(xa, xb), max(xa, xb)
        xs = np.linspace(lo, hi, 8)
        # Raised lacquered gallery floor deck
        yield "black", block(lo, hi, y0, y0 + 0.55, -wb - 0.25, wb + 0.25)
        yield "board", block(lo, hi, y0 + 0.55, y0 + 0.68, -wb - 0.20, wb + 0.20)
        for x in xs:
            for sz in SIDES:
                yield "ishi", cylinder_y(x, sz * wb, y0 + 0.55, y0 + 0.72, 0.24, sections=10)
                yield "vermilion", cylinder_y(x, sz * wb, y0 + 0.72, y_eave - 0.28, 0.17, sections=10)
                yield from tokyo_bracket(x, y_eave, sz * wb, sz, scale=0.66, axis="z", role_masu="gold", role_hijiki="vermilion")
        for sz in SIDES:
            yield "vermilion", block(lo, hi, y_eave - 0.28, y_eave, sz * wb - 0.14, sz * wb + 0.14)
        # Lavishly carved polychrome wall bays (black base + gilded flower-and-bird frieze + crimson lattice!)
        for x0, x1 in zip(xs[:-1], xs[1:]):
            # South outer wall: black waist + golden carved relief panel + red/white upper frieze
            yield "black", block(x0 + 0.18, x1 - 0.18, y0 + 0.68, y0 + 1.85, -wb - 0.09, -wb + 0.09)
            yield "gold", block(x0 + 0.22, x1 - 0.22, y0 + 1.85, y0 + 3.25, -wb - 0.11, -wb + 0.11)
            yield "vermilion", block(x0 + 0.18, x1 - 0.18, y0 + 3.25, y_eave - 0.28, -wb - 0.10, -wb + 0.10)
            # Carved diamond-mullion grid over the gold frieze
            for mx in np.linspace(x0 + 0.40, x1 - 0.40, 5):
                yield "copper", block(mx - 0.04, mx + 0.04, y0 + 1.85, y0 + 3.25, -wb - 0.13, -wb + 0.13)
            # North inner cloister open with crimson balustrade facing the inner shrine court
            yield "white_lacquer", block(x0 + 0.18, x1 - 0.18, y_eave - 0.85, y_eave - 0.28, wb - 0.08, wb + 0.08)
        yield from balustrade_run(lo, wb + 0.15, hi, wb + 0.15, y0 + 0.68, height=0.88)

        # Sweeping copper-patina tiled cloister roof
        yield from irimoya_upper_gable(
            half_x=(hi - lo) / 2.0 + 0.25, half_z=wb + 1.55, y_base=y_eave + 0.30, rise=2.35,
            cx=(lo + hi) / 2.0, cz=0.0, steps=8,
            role_roof="copper", role_gable="gold", role_barge="black", role_ridge="black",
            role_gegyo="gold", ridge_extend=0.45,
        )


def members():
    """Yield all watertight solid members of Nikko Yomeimon Sunlight Gate & Sacred Shinkyo Bridge."""
    yield from _ravine_terrace_and_shinkyo_bridge()
    yield from _yomeimon_gate()
    yield from _flanking_carved_kairo_cloisters()
