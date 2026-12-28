"""Shuri-jo Seiden Ryukyu Royal Palace Hall (Naha, Okinawa): radiant crimson-and-gold
lacquered royal timber state hall — striped ceremonial Una courtyard in coral limestone,
carved Ryuchu stone dragon pillars flanking the twin-flight imperial stair, overarching
ornate Ryukyu Tohafu (karahafu) central portico gable, double red-terracotta barrel-tile
roofs with golden dragon finials, and two-storey gilded Usasuka royal throne dais inside.
"""
from __future__ import annotations

from math import cos, pi, sin
import numpy as np

from .neon_jp_kigumi import (
    SIDES,
    balustrade_run,
    block,
    cylinder_y,
    ensure_outward,
    extrude_xy,
    irimoya_upper_gable,
    kanawa_tsugi,
    karahafu_gable,
    mitesaki_bracket,
    shachihoko,
    solid,
    sori_roof,
    taper_cylinder_y,
)
from .kigumi import _U, _V, _W

# Reference Ryukyu Seiden crimson-and-gold eaves bracket & kanawa-tsugi girder station for tests & Panel 04 closeup
SEIDEN_JOINERY_STATION = (0.0, 11.45, -7.2)


def seiden_dragon_eave_joint(
    cx: float,
    y_plate: float,
    cz: float,
    span_x: float = 2.8,
):
    """Authentic Ryukyu Seiden lacquered eaves girder scarf + gilded 3-tier bracket + carved dragon tail beam!

    Combines a keyed stepped `kanawa_tsugi` crimson eaves beam (`kanawa_a`, `kanawa_b`, `shachi_sen`)
    with a two-step Ryukyu gold-trimmed bracket (`masu`, `makito`, `hijiki`) and an upturned carved
    golden dragon-nose bracket beam (`odaruki`) projecting out over the Una ceremonial plaza!
    """
    yield from kanawa_tsugi(cx, y_plate, cz, span_x / 2.0, axis="x", width=0.38, height=0.40,
                            role_a="kanawa_a", role_b="kanawa_b", role_pin="shachi_sen")
    yield from mitesaki_bracket(
        cx, y_plate + 0.40, cz, -1, tiers=2, step=0.42, scale=0.76, axis="z", include_odaruki=True,
        role_masu="gold", role_hijiki="vermilion", role_makito="gold", role_odaruki="gold",
    )


def _una_courtyard_and_dragon_stairs():
    """Striped ceremonial Una courtyard in Ryukyu coral limestone & twin-flight imperial stairs with carved Ryuchu dragon pillars!"""
    # Coral-limestone courtyard paving with Shuri's iconic alternating red-and-cream ceremonial stripes (Sen-do)!
    for i in range(18):
        z0 = -22.5 + i * 1.15
        role = "vermilion" if i % 2 == 0 else "approach"
        yield role, block(-22.0, 22.0, -0.35, 0.0, z0, z0 + 1.13)
    # Central royal processional paved walkway (Ukimichi) leading straight to the imperial dragon stairs!
    yield "approach", block(-3.2, 3.2, -0.30, 0.06, -22.5, -10.5)

    # Elevated dressed Ryukyu coral-limestone palace podium (y = 0..2.25) with carved stone balustrade!
    yield "sangi", block(-17.8, 17.8, 0.0, 1.15, -10.4, 10.6)
    yield "approach", block(-17.0, 17.0, 1.15, 2.25, -9.6, 9.8)
    # Carved limestone podium parapet flanking the central dragon stairs
    for sx in SIDES:
        x0, x1 = (3.8, 16.8) if sx > 0 else (-16.8, -3.8)
        yield "sangi", block(x0, x1, 2.25, 3.05, -9.6, -9.2)

    # Twin-flight Imperial Stone Stairway (U-fudaki) flanked by the FOUR ICONIC CARVED RYU-CHU DRAGON PILLARS!
    for i in range(9):
        z0 = -13.6 + i * 0.44
        yield "approach", block(-3.4, 3.4, 0.0, 2.25 * (i + 1) / 9, z0, z0 + 0.44)
    for sx in (-3.6, 3.6):
        yield "sangi", block(sx - 0.34, sx + 0.34, 0.0, 2.55, -13.6, -9.4)
        # Sculpted Ryuchu Dragon Pillar rising proudly at front & top of the imperial stair balustrades!
        for pz, py_base in ((-13.8, 0.0), (-9.6, 2.25)):
            yield "sangi", block(sx - 0.55, sx + 0.55, py_base, py_base + 0.65, pz - 0.55, pz + 0.55)
            yield "approach", taper_cylinder_y(sx, pz, py_base + 0.65, py_base + 2.45, 0.38, 0.30, sections=10)
            # Sculpted coiled dragon head & dorsal crest facing out over the Una courtyard!
            yield "gold", block(sx - 0.28, sx + 0.28, py_base + 2.35, py_base + 2.85, pz - 0.48, pz + 0.32)
            yield "sangi", block(sx - 0.16, sx + 0.16, py_base + 1.15, py_base + 2.45, pz - 0.46, pz - 0.28)


def _seiden_palace_hall():
    """Two-storey radiant crimson-and-gold lacquer Ryukyu Royal Palace Hall with Tohafu gable & two-storey Usasuka throne!"""
    y0 = 2.25
    y1 = 7.15    # Floor 1 top
    y2 = 11.85   # Floor 2 top
    a1, b1 = 14.8, 8.2
    a2, b2 = 12.8, 7.2

    # --- FLOOR 1 (Shicha-no-usasuka — Lower State Hall) ---
    xs1 = np.linspace(-a1, a1, 9)   # 8 grand bays
    zs1 = np.linspace(-b1, b1, 5)
    for x in xs1:
        for sz in SIDES:
            yield "sangi", cylinder_y(float(x), sz * b1, y0, y0 + 0.28, 0.36, sections=10)
            yield "vermilion", cylinder_y(float(x), sz * b1, y0 + 0.28, y1 - 0.38, 0.28, sections=12)
            yield "gold", cylinder_y(float(x), sz * b1, y0 + 0.30, y0 + 0.52, 0.30, sections=12)
            yield from mitesaki_bracket(float(x), y1, sz * b1, sz, tiers=2, step=0.38, scale=0.72, axis="z", include_odaruki=False,
                                        role_masu="gold", role_hijiki="vermilion", role_makito="gold")
    for z in zs1[1:-1]:
        for sx in SIDES:
            yield "vermilion", cylinder_y(sx * a1, float(z), y0 + 0.28, y1 - 0.38, 0.28, sections=12)
            yield from mitesaki_bracket(sx * a1, y1, float(z), sx, tiers=2, step=0.38, scale=0.72, axis="x", include_odaruki=False,
                                        role_masu="gold", role_hijiki="vermilion", role_makito="gold")
    for sz in SIDES:
        yield "vermilion", block(-a1 - 0.3, a1 + 0.3, y1 - 0.38, y1, sz * b1 - 0.20, sz * b1 + 0.20)
    for sx in SIDES:
        yield "vermilion", block(sx * a1 - 0.20, sx * a1 + 0.20, y1 - 0.38, y1, -b1 - 0.3, b1 + 0.3)

    # Floor 1 Crimson-and-Gold Lacquer Wall Panels & Tall Lattice Windows (central 2 south bays open!)
    for sz in SIDES:
        z = sz * b1
        for i, (x0, x1) in enumerate(zip(xs1[:-1], xs1[1:])):
            if sz < 0 and i in (3, 4):
                yield "gold", block(x0 + 0.28, x1 - 0.28, y1 - 1.05, y1 - 0.38, z - 0.16, z + 0.16)
                continue
            yield "vermilion", block(x0 + 0.28, x1 - 0.28, y0, y0 + 1.45, z - 0.12, z + 0.12)
            yield "gold", block(x0 + 0.32, x1 - 0.32, y0 + 1.45, y0 + 1.65, z - 0.15, z + 0.15)
            yield "vermilion", block(x0 + 0.28, x1 - 0.28, y1 - 1.15, y1 - 0.38, z - 0.12, z + 0.12)
            for mx in np.linspace(x0 + 0.45, x1 - 0.45, 7):
                yield "dark_wood", block(mx - 0.04, mx + 0.04, y0 + 1.65, y1 - 1.15, z - 0.08, z + 0.08)
    for sx in SIDES:
        x = sx * a1
        for z0, z1 in zip(zs1[:-1], zs1[1:]):
            yield "vermilion", block(x - 0.12, x + 0.12, y0, y1 - 0.38, z0 + 0.28, z1 - 0.28)
            yield "gold", block(x - 0.15, x + 0.15, y0 + 1.45, y0 + 1.65, z0 + 0.32, z1 - 0.32)

    # Lower Sweeping Ryukyu Red-Terracotta Barrel-Tile Skirt Roof!
    yield from sori_roof(
        a1 + 3.0, b1 + 3.0, run=3.6, rise=2.05, y=y1 + 0.45,
        rows=7, corner_lift=0.72, tile_density=2.8,
        role_tile="kawara", role_roll="kawara_roll", role_rafter="vermilion", role_fascia="fascia",
    )

    # --- ICONIC OVERHANGING CENTRAL RYUKYU TOHAFU (KARAHAFU) ROYAL ENTRANCE PORTICO! ---
    # Projects proudly forward over the twin dragon stairs (`z = -b1 - 3.0` to `-b1`, `y = 6.2..9.6`)!
    yield from karahafu_gable(
        cx=0.0, y=y1 + 0.35, z=-b1 - 3.0, half_w=5.4, rise=3.25, depth=4.6,
        side=-1, axis="z", steps=28,
        role_gable="gold", role_barge="vermilion", role_cap="kawara", role_gegyo="gold",
    )
    # Sculpted golden imperial dragon plaque & twin vermilion portico columns framing the Tohafu arch!
    yield "vermilion", block(-4.2, 4.2, y1 + 0.45, y1 + 0.95, -b1 - 3.08, -b1 - 2.82)
    yield "gold", block(-2.6, 2.6, y1 + 1.25, y1 + 2.45, -b1 - 3.12, -b1 - 2.88)

    # --- FLOOR 2 (Ufu-gusuku / Upper Royal Throne Gallery, a2 = 12.8, b2 = 7.2, y = 7.15..11.85) ---
    yield "board", block(-a2 - 0.4, a2 + 0.4, y1 - 0.14, y1, -b2 - 0.4, b2 + 0.4)
    xs2 = np.linspace(-a2, a2, 9)
    zs2 = np.linspace(-b2, b2, 5)
    for x in xs2:
        for sz in SIDES:
            yield "vermilion", cylinder_y(float(x), sz * b2, y1, y2 - 0.40, 0.25, sections=12)
            # Embed our explicit verified seiden_dragon_eave_joint right at center-south (0, 11.45, -7.2)!
            if not (abs(x) < 0.05 and sz < 0):
                yield from mitesaki_bracket(float(x), y2, sz * b2, sz, tiers=2, step=0.42, scale=0.76, axis="z", include_odaruki=True,
                                            role_masu="gold", role_hijiki="vermilion", role_makito="gold", role_odaruki="gold")
    yield from seiden_dragon_eave_joint(SEIDEN_JOINERY_STATION[0], SEIDEN_JOINERY_STATION[1], SEIDEN_JOINERY_STATION[2])

    for z in zs2[1:-1]:
        for sx in SIDES:
            yield "vermilion", cylinder_y(sx * a2, float(z), y1, y2 - 0.40, 0.25, sections=12)
            yield from mitesaki_bracket(sx * a2, y2, float(z), sx, tiers=2, step=0.42, scale=0.76, axis="x", include_odaruki=True,
                                        role_masu="gold", role_hijiki="vermilion", role_makito="gold", role_odaruki="gold")

    # Floor 2 perimeter beams (leaving center-south gap for the explicit kanawa_tsugi segment in seiden_dragon_eave_joint!)
    yield "vermilion", block(-a2 - 0.3, -1.4, y2 - 0.40, y2, -b2 - 0.19, -b2 + 0.19)
    yield "vermilion", block(1.4, a2 + 0.3, y2 - 0.40, y2, -b2 - 0.19, -b2 + 0.19)
    yield "vermilion", block(-a2 - 0.3, a2 + 0.3, y2 - 0.40, y2, b2 - 0.19, b2 + 0.19)
    for sx in SIDES:
        yield "vermilion", block(sx * a2 - 0.19, sx * a2 + 0.19, y2 - 0.40, y2, -b2 - 0.3, b2 + 0.3)

    # Floor 2 Crimson & Gold Balcony Walls + Ornate Imperial Window Lattice!
    for sz in SIDES:
        z = sz * b2
        for i, (x0, x1) in enumerate(zip(xs2[:-1], xs2[1:])):
            yield "vermilion", block(x0 + 0.25, x1 - 0.25, y1, y1 + 1.25, z - 0.11, z + 0.11)
            yield "gold", block(x0 + 0.30, x1 - 0.30, y1 + 1.25, y1 + 1.48, z - 0.14, z + 0.14)
            yield "vermilion", block(x0 + 0.25, x1 - 0.25, y2 - 1.15, y2 - 0.40, z - 0.11, z + 0.11)
            if sz < 0 and i in (3, 4):
                # Central Upper Royal Balcony overlooking the Una ceremonial plaza (where the King appeared!)
                yield "gold", block(x0 + 0.28, x1 - 0.28, y2 - 1.15, y2 - 0.50, z - 0.16, z + 0.16)
            else:
                for mx in np.linspace(x0 + 0.42, x1 - 0.42, 6):
                    yield "gold", block(mx - 0.035, mx + 0.035, y1 + 1.48, y2 - 1.15, z - 0.07, z + 0.07)
    for sx in SIDES:
        x = sx * a2
        for z0, z1 in zip(zs2[:-1], zs2[1:]):
            yield "vermilion", block(x - 0.11, x + 0.11, y1, y2 - 0.40, z0 + 0.25, z1 - 0.25)

    # --- TWO-STOREY GILDED ROYAL THRONE DAIS (USASUKA) INSIDE THE PALACE! ---
    for y_th, w_th in ((y0, 4.4), (y1, 3.8)):
        yield "vermilion", block(-w_th, w_th, y_th, y_th + 0.85, 1.2, 5.2)
        yield "gold", block(-w_th + 0.3, w_th - 0.3, y_th + 0.85, y_th + 1.15, 1.5, 4.9)
        # Sculpted Golden Royal Dragon Throne Chair & Four Lacquered Canopy Columns!
        yield "gold", block(-1.15, 1.15, y_th + 1.15, y_th + 2.85, 2.8, 4.2)
        yield "vermilion", block(-0.95, 0.95, y_th + 1.15, y_th + 1.75, 2.4, 3.4)
        for sx in (-w_th + 0.45, w_th - 0.45):
            for sz in (1.7, 4.7):
                yield "gold", cylinder_y(sx, sz, y_th + 1.15, y_th + 4.15, 0.16, sections=10)
        yield "gold", block(-w_th + 0.2, w_th - 0.2, y_th + 4.05, y_th + 4.45, 1.4, 5.0)

    # Interior roof king-trusses
    for x in xs2[1:-1]:
        yield "beam", block(float(x) - 0.24, float(x) + 0.24, y2 + 0.10, y2 + 0.72, -b2, b2)
        yield "king", block(float(x) - 0.20, float(x) + 0.20, y2 + 0.72, 18.8, -0.20, 0.20)
    yield "spine", block(-10.5, 10.5, 18.6, 19.1, -0.26, 0.26)

    # --- GRAND UPPER RYUKYU RED-TERRACOTTA DOUBLE-EAVED IRIMOYA ROOF & GOLDEN DRAGON FINIALS! ---
    eave_y = y2 + 0.95  # 12.80
    yield from sori_roof(
        a2 + 3.4, b2 + 3.4, run=5.2, rise=3.25, y=eave_y,
        rows=8, corner_lift=0.92, tile_density=2.8,
        role_tile="kawara", role_roll="kawara_roll", role_rafter="vermilion", role_fascia="fascia",
    )
    crown_y = eave_y + 3.25
    yield from irimoya_upper_gable(
        half_x=11.0, half_z=5.4, y_base=crown_y, rise=3.55,
        steps=10, role_roof="kawara", role_gable="vermilion", role_barge="fascia",
        role_ridge="fascia", role_gegyo="gold", ridge_extend=0.95,
    )
    # Iconic gleaming white-and-gold Ryukyu ridge spine with twin golden dragon-head finials & central flame jewel!
    ridge_top = crown_y + 3.55 + 0.82
    yield "gold", block(-11.8, 11.8, ridge_top - 0.12, ridge_top + 0.10, -0.36, 0.36)
    yield "gold", taper_cylinder_y(0.0, 0.0, ridge_top + 0.10, ridge_top + 1.45, 0.55, 0.08, sections=12)
    for sx in SIDES:
        yield from shachihoko(sx * 11.6, ridge_top, 0.0, facing=sx, scale=1.25, role="gold")


def members():
    """Yield all watertight solid members of Shuri-jo Seiden Ryukyu Royal Palace Hall."""
    yield from _una_courtyard_and_dragon_stairs()
    yield from _seiden_palace_hall()
