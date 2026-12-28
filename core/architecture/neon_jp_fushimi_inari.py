"""Fushimi Inari-taisha — Vermilion Rōmon Gate, Kitsune Guardians & Senbon Torii Mountain Tunnel (Kyoto, 1589 CE).

Features Hideyoshi's monumental two-storey vermilion `Romon` shrine gate flanked
by sculpted stone `Kitsune` fox messengers on granite pedestals, leading up a
mossy terraced Mount Inari stone stairway (`sando`) into the iconic diverging
twin tunnels of closely spaced crimson `Senbon Torii` ("Thousand Gates") with
black `daiwa` pillar rings, curved `kasagi` lintels, `gakuzuka` tablets, and
traditional `kusabi`-wedged `Myojin-torii` crown joinery.
"""
from __future__ import annotations

import math
import numpy as np

from .neon_jp_kigumi import (
    balustrade_run,
    block,
    cylinder_y,
    ensure_outward,
    extrude_xy,
    irimoya_upper_gable,
    solid,
    sori_roof,
    taper_cylinder_y,
    tokyo_bracket,
)

# Signature Myojin-torii Crown Joinery Station (Front Gate of West Senbon Torii Tunnel!)
MYOJIN_TORII_STATION = (-2.35, 5.10, 1.40)

Y_TERRACE = 1.20


def _curved_torii_lintel(cx: float, y0: float, cz: float, half_w: float, lift: float, height: float, thick: float, role: str):
    """Curved upturned Myojin-torii kasagi/shimaki lintel extruded watertight along Z."""
    n = 10
    top_pts, bot_pts = [], []
    for i in range(n + 1):
        u = -1.0 + 2.0 * i / n
        x = cx + u * half_w
        sori = lift * (u * u * u * u)
        top_pts.append((x, y0 + sori + height))
        bot_pts.append((x, y0 + sori))
    yield role, extrude_xy(top_pts + list(reversed(bot_pts)), cz - thick / 2.0, cz + thick / 2.0)


def _myojin_torii_signature_joinery(sx: float, sy: float, sz: float):
    """Explicit interlocking Myojin-torii Crown Joinery at (-2.35, 5.10, 1.40):
    twin tapered vermilion pillars (hashira) with black daiwa base/capital collars (hoop) +
    piercing horizontal nuki tie-beam (kanawa_a) locked by four tapered kusabi wedges +
    central gakuzuka tablet strut (king) + curved shimaki under-lintel (kanawa_b) +
    sweeping upturned black kasagi top cap (ari_o) + twin vertical hardwood shachi-sen tenon pins!
    """
    half_p = 1.18
    y_bot = sy - 3.65

    # 1. Twin slightly inward-battered vermilion pillars + black nemaki base shoes + black daiwa capital rings!
    for side in (-1, 1):
        px = sx + side * half_p
        yield "sangi", taper_cylinder_y(px, sz, y_bot - 0.14, y_bot + 0.12, 0.28, 0.24, sections=12)
        yield "hoop", taper_cylinder_y(px, sz, y_bot + 0.10, y_bot + 0.62, 0.22, 0.19, sections=14)
        yield "hashira", taper_cylinder_y(px, sz, y_bot + 0.60, sy - 0.12, 0.18, 0.155, sections=14)
        # Characteristic black daiwa capital collar embracing pillar neck right beneath shimaki!
        yield "hoop", cylinder_y(px, sz, sy - 0.26, sy - 0.08, 0.19, sections=14)
        # Twin opposed tapered kusabi wedges locking the nuki through-mortise on both sides of each pillar!
        yield "kusabi", block(px - 0.25, px + 0.25, sy - 0.94, sy - 0.64, sz - 0.13, sz + 0.13)
        # Vertical hardwood shachi-sen tenon pin locking pillar top -> shimaki -> kasagi!
        yield "shachi_sen", block(px - 0.055, px + 0.055, sy - 0.42, sy + 0.48, sz - 0.055, sz + 0.055)

    # 2. Horizontal piercing Nuki tie-beam (kanawa_a) projecting cleanly beyond both pillars!
    yield "kanawa_a", block(sx - half_p - 0.65, sx + half_p + 0.65, sy - 0.90, sy - 0.68, sz - 0.09, sz + 0.09)

    # 3. Central Gakuzuka vertical crest strut (king) & gilded shrine name tablet between nuki & shimaki!
    yield "king", block(sx - 0.14, sx + 0.14, sy - 0.70, sy - 0.02, sz - 0.10, sz + 0.10)
    yield "gold", block(sx - 0.24, sx + 0.24, sy - 0.68, sy - 0.06, sz - 0.15, sz - 0.08)

    # 4. Curved lower vermilion Shimaki lintel (kanawa_b) & sweeping black Kasagi top cap (ari_o)!
    yield from _curved_torii_lintel(sx, sy - 0.10, sz, half_w=1.82, lift=0.22, height=0.22, thick=0.26, role="kanawa_b")
    yield from _curved_torii_lintel(sx, sy + 0.10, sz, half_w=1.96, lift=0.26, height=0.20, thick=0.34, role="ari_o")


def _compact_senbon_torii(cx: float, y_base: float, cz: float, half_p: float = 1.15, height: float = 3.55):
    """Single crisp vermilion Myojin-torii gate along the ascending Mount Inari Senbon Torii tunnel."""
    y_top = y_base + height
    for side in (-1, 1):
        px = cx + side * half_p
        # Black nemaki stone/lacquer base shoe + vermilion column + black daiwa collar
        yield "black", cylinder_y(px, cz, y_base - 0.06, y_base + 0.45, 0.17, sections=10)
        yield "vermilion", cylinder_y(px, cz, y_base + 0.42, y_top - 0.06, 0.145, sections=10)
        yield "black", cylinder_y(px, cz, y_top - 0.20, y_top - 0.04, 0.175, sections=10)
    # Horizontal nuki tie + kusabi collar + gakuzuka strut + curved shimaki & black kasagi cap
    yield "vermilion", block(cx - half_p - 0.48, cx + half_p + 0.48, y_top - 0.78, y_top - 0.58, cz - 0.075, cz + 0.075)
    yield "vermilion", block(cx - 0.11, cx + 0.11, y_top - 0.60, y_top - 0.04, cz - 0.08, cz + 0.08)
    yield "vermilion", block(cx - half_p - 0.56, cx + half_p + 0.56, y_top - 0.08, y_top + 0.12, cz - 0.11, cz + 0.11)
    yield "black", block(cx - half_p - 0.68, cx + half_p + 0.68, y_top + 0.10, y_top + 0.26, cz - 0.15, cz + 0.15)


def _kitsune_fox_statue(cx: float, y0: float, cz: float, facing_x: int = 1, holds_key: bool = True):
    """Sculpted stone Kitsune (Inari fox messenger) seated on a stepped granite pedestal with vermilion bib!"""
    # Stepped granite pedestal
    yield "sangi", block(cx - 0.68, cx + 0.68, y0, y0 + 0.42, cz - 0.68, cz + 0.68)
    yield "ishi", block(cx - 0.52, cx + 0.52, y0 + 0.42, y0 + 1.25, cz - 0.52, cz + 0.52)
    yield "sangi", block(cx - 0.62, cx + 0.62, y0 + 1.25, y0 + 1.44, cz - 0.62, cz + 0.62)
    yf = y0 + 1.44
    # Seated stone fox haunches, upright chest & erect bushy tail!
    yield "approach", taper_cylinder_y(cx, cz + 0.08, yf, yf + 0.58, 0.34, 0.24, sections=10)
    yield "approach", taper_cylinder_y(cx, cz - 0.10, yf + 0.28, yf + 1.05, 0.24, 0.16, sections=10)
    # Upright sculpted fox tail behind haunches
    yield "approach", taper_cylinder_y(cx, cz + 0.34, yf + 0.15, yf + 1.22, 0.14, 0.08, sections=10)
    # Sacred vermilion votive bib (yodarekake) draped over fox chest!
    yield "vermilion", block(cx - 0.18, cx + 0.18, yf + 0.58, yf + 0.88, cz - 0.28, cz - 0.12)
    # Fox head, pointed snout & twin tall pointed ears
    yield "approach", block(cx - 0.14, cx + 0.14, yf + 1.02, yf + 1.28, cz - 0.32, cz + 0.04)
    for dx in (-0.09, 0.09):
        yield "approach", taper_cylinder_y(cx + dx, cz - 0.04, yf + 1.26, yf + 1.54, 0.055, 0.015, sections=8)
    # Sacred golden treasure in mouth (granary key on left Kitsune, wish-granting jewel on right Kitsune!)
    if holds_key:
        yield "gold", block(cx - 0.04, cx + 0.04, yf + 0.96, yf + 1.14, cz - 0.54, cz - 0.26)
    else:
        yield "gold", taper_cylinder_y(cx, cz - 0.36, yf + 1.00, yf + 1.22, 0.09, 0.04, sections=10)


def _romon_grand_gate_and_terrace():
    """Stepped granite shrine plaza, twin Kitsune guardians & Hideyoshi's vermilion 2-storey Romon Gate."""
    # Lower arrival plaza (z = -12.5 .. -7.5) & elevated Romon shrine terrace (z = -7.5 .. 0.6)
    for ix in range(-10, 11, 2):
        for iz in (-12, -10, -8):
            yield "flagstone", block(ix - 0.96, ix + 0.96, -0.18, 0.0, iz - 0.96, iz + 0.96)
        for iz in (-6, -4, -2, 0):
            yield "flagstone", block(ix - 0.96, ix + 0.96, 0.0, Y_TERRACE, iz - 0.96, iz + 0.96)
    yield "ishi", block(-10.8, 10.8, 0.0, Y_TERRACE - 0.14, -7.25, -6.85)
    yield "sangi", block(-10.9, 10.9, Y_TERRACE - 0.16, Y_TERRACE, -7.30, -6.80)
    # Broad granite stairs ascending from arrival plaza to the Romon gate
    for s in range(6):
        sy0 = s * (Y_TERRACE / 6.0)
        sy1 = (s + 1) * (Y_TERRACE / 6.0)
        z0 = -7.25 - (6 - s) * 0.34
        z1 = -7.25 - (5 - s) * 0.34 + 0.06
        yield "threshold", block(-3.45, 3.45, sy0, sy1, z0, z1)

    # Twin sculpted Kitsune Fox Messenger Statues guarding the front of the Romon Gate!
    yield from _kitsune_fox_statue(-4.65, 0.0, -8.85, facing_x=1, holds_key=True)
    yield from _kitsune_fox_statue(4.65, 0.0, -8.85, facing_x=-1, holds_key=False)

    # Monumental Two-Storey Vermilion Romon Shrine Gate (z_center = -4.20, 3x2 bays)!
    zg = -4.20
    y_f2 = Y_TERRACE + 4.05
    y_eave = y_f2 + 2.85
    gxs = (-4.50, -1.65, 1.65, 4.50)
    gzs = (zg - 1.85, zg, zg + 1.85)

    # 12 massive vermilion lower pillars on granite soseki bases + lower ceiling beams
    for ix, x in enumerate(gxs):
        for iz, z in enumerate(gzs):
            if ix in (1, 2) and iz == 1:
                continue
            yield "sangi", taper_cylinder_y(x, z, Y_TERRACE, Y_TERRACE + 0.24, 0.36, 0.26, sections=12)
            yield "vermilion", cylinder_y(x, z, Y_TERRACE + 0.22, y_f2 - 0.15, 0.23, sections=14)
            if iz in (0, 2):
                yield from tokyo_bracket(x, y_f2 - 0.45, z, side=-1 if iz == 0 else 1, scale=0.82, role_masu="vermilion", role_hijiki="vermilion")

    # White plaster outer guardian bays (Zuijin niches) with vermilion vertical renji grilles!
    for side in (-1, 1):
        xa, xb = (1.65, 4.50) if side > 0 else (-4.50, -1.65)
        xe = side * 4.50
        yield "plaster", block(xe - 0.10, xe + 0.10, Y_TERRACE + 0.12, y_f2 - 0.35, zg - 1.75, zg + 1.75)
        yield "plaster", block(xa + 0.18, xb - 0.18, Y_TERRACE + 0.12, y_f2 - 0.35, zg + 1.75, zg + 1.92)
        for k in range(7):
            gx = xa + 0.36 + k * ((xb - xa - 0.72) / 6.0)
            yield "vermilion", block(gx - 0.045, gx + 0.045, Y_TERRACE + 0.55, y_f2 - 0.65, zg - 1.90, zg - 1.80)
        yield "sill", block(xa + 0.14, xb - 0.14, Y_TERRACE + 0.12, Y_TERRACE + 0.58, zg - 1.94, zg - 1.76)

    # Second-storey deck, cantilevered vermilion veranda (koran) & gilded giboshi!
    for z in gzs:
        yield "keta", block(-4.85, 4.85, y_f2 - 0.32, y_f2 + 0.04, z - 0.16, z + 0.16)
    for x in gxs:
        yield "beam", block(x - 0.15, x + 0.15, y_f2 - 0.30, y_f2 + 0.02, zg - 2.15, zg + 2.15)
    yield "board", block(-5.25, 5.25, y_f2 - 0.02, y_f2 + 0.10, zg - 2.55, zg + 2.55)
    yield from balustrade_run(-5.18, zg - 2.48, 5.18, zg - 2.48, y_f2 + 0.10, height=0.92, post_step=1.6, role_rail="vermilion", role_cap="black", role_giboshi="gold")
    yield from balustrade_run(-5.18, zg + 2.48, 5.18, zg + 2.48, y_f2 + 0.10, height=0.92, post_step=1.6, role_rail="vermilion", role_cap="black", role_giboshi="gold")
    yield from balustrade_run(-5.18, zg - 2.48, -5.18, zg + 2.48, y_f2 + 0.10, height=0.92, post_step=1.6, role_rail="vermilion", role_cap="black", role_giboshi="gold")
    yield from balustrade_run(5.18, zg - 2.48, 5.18, zg + 2.48, y_f2 + 0.10, height=0.92, post_step=1.6, role_rail="vermilion", role_cap="black", role_giboshi="gold")

    # Upper storey vermilion columns, white plaster walls, gilded central doors & 2-tier brackets!
    for ix, x in enumerate(gxs):
        for side_z, z in [(-1, zg - 1.70), (1, zg + 1.70)]:
            yield "vermilion", cylinder_y(x, z, y_f2 + 0.08, y_eave - 0.25, 0.19, sections=14)
            yield from tokyo_bracket(x, y_eave - 0.45, z, side=side_z, scale=0.88, role_masu="vermilion", role_hijiki="vermilion")
    for z in (zg - 1.70, zg + 1.70):
        yield "plaster", block(-4.42, 4.42, y_f2 + 0.12, y_eave - 0.35, z - 0.08, z + 0.08)
        yield "vermilion", block(-1.45, 1.45, y_f2 + 0.15, y_eave - 0.55, z - 0.13, z + 0.13)
        yield "gold", block(-0.42, 0.42, y_f2 + 1.15, y_f2 + 1.95, z - 0.16, z + 0.16)
    for side in (-1, 1):
        yield "plaster", block(side * 4.42 - 0.08, side * 4.42 + 0.08, y_f2 + 0.12, y_eave - 0.35, zg - 1.65, zg + 1.65)
    # Attic roof trusses & Sweeping Romon Cypress-Bark Irimoya Roof!
    for x in (-3.0, 0.0, 3.0):
        yield "truss", block(x - 0.14, x + 0.14, y_eave - 0.05, y_eave + 0.28, zg - 1.75, zg + 1.75)
        yield "king", block(x - 0.12, x + 0.12, y_eave + 0.28, y_eave + 3.45, zg - 0.12, zg + 0.12)
    yield "spine", block(-4.6, 4.6, y_eave + 3.38, y_eave + 3.72, zg - 0.15, zg + 0.15)
    yield from sori_roof(
        a=7.45,
        b=4.85,
        run=2.85,
        rise=1.95,
        y=y_eave + 0.06,
        rows=10,
        corner_lift=0.72,
        tile_density=4.8,
        cx=0.0,
        cz=zg,
        role_tile="brace",
        role_roll="dark_wood",
        include_rolls=False,
    )
    yield from irimoya_upper_gable(
        half_x=4.65,
        half_z=2.05,
        y_base=y_eave + 1.96,
        rise=2.35,
        cx=0.0,
        cz=zg,
        steps=11,
        role_roof="brace",
        role_gable="plaster",
        role_barge="dark_wood",
        role_ridge="dark_wood",
        role_gegyo="gold",
        ridge_extend=0.85,
    )


def _ascending_senbon_torii_tunnels():
    """Mossy terraced Mount Inari hillside stairway & iconic twin diverging Senbon Torii vermilion tunnels!"""
    sx, sy, sz = MYOJIN_TORII_STATION

    # Ascending terraced mossy Mount Inari slope & granite stone stairway (z = 0.6 .. 17.5, rising y = 1.2 .. 5.2!)
    n_steps = 28
    for s in range(n_steps):
        z0 = 0.60 + s * (16.8 / n_steps)
        z1 = 0.60 + (s + 1) * (16.8 / n_steps)
        y_step = Y_TERRACE + s * (3.85 / n_steps)
        # Mossy mountain embankment terraces on outer flanks (±X)
        yield "moss", block(-10.8, -4.4, 0.0, y_step + 0.35, z0, z1 + 0.04)
        yield "moss", block(4.4, 10.8, 0.0, y_step + 0.35, z0, z1 + 0.04)
        # Central mossy spine dividing the twin parallel Senbon Torii tunnels!
        yield "moss", block(-0.62, 0.62, 0.0, y_step + 0.25, z0, z1 + 0.04)
        # Twin parallel granite stairways climbing inside the left (-2.35) & right (+2.35) tunnels!
        for lane_x in (-2.35, 2.35):
            yield "threshold", block(lane_x - 1.55, lane_x + 1.55, 0.0, y_step + 0.16, z0, z1 + 0.02)

    # 1. Explicit signature Myojin-torii Crown Joinery right at the entrance of the West Tunnel (-2.35, 5.10, 1.40)!
    yield from _myojin_torii_signature_joinery(sx, sy, sz)

    # 2. Iconic dense twin parallel tunnels of closely spaced vermilion Senbon Torii marching up Mount Inari!
    # 32 gates in the East tunnel (+2.35) + 31 remaining gates in the West tunnel (-2.35) = 64 total Torii gates!
    for k in range(32):
        tz = 1.40 + k * 0.51
        frac = (tz - 0.60) / 16.8
        y_base = Y_TERRACE + frac * 3.85 + 0.14
        # East tunnel gate
        yield from _compact_senbon_torii(2.35, y_base, tz, half_p=1.18, height=3.55)
        # West tunnel gate (skip k=0 since explicit signature joinery stands at k=0!)
        if k > 0:
            yield from _compact_senbon_torii(-2.35, y_base, tz, half_p=1.18, height=3.55)

    # Flanking mountain cypress/cedar trees & granite shrine lanterns lining the misty mountain slope!
    for tx, tz, y_t, h in [
        (-7.8, 3.5, 1.9, 5.8), (7.8, 3.5, 1.9, 5.5),
        (-8.2, 8.8, 3.1, 6.2), (8.2, 8.8, 3.1, 6.0),
        (-7.5, 14.2, 4.3, 6.4), (7.5, 14.2, 4.3, 6.1),
    ]:
        yield "brace", taper_cylinder_y(tx, tz, y_t, y_t + h * 0.68, 0.24, 0.12, sections=10)
        for dy, rad in [(0.55, 1.45), (0.72, 1.18), (0.88, 0.85)]:
            yield "moss", taper_cylinder_y(tx, tz, y_t + h * dy, y_t + h * dy + 0.72, rad, rad * 0.42, sections=10)

    # Four votive stone shrine lanterns flanking the entrance to the twin Senbon Torii tunnels
    for lx, lz, y_l in [(-4.2, 0.2, Y_TERRACE), (4.2, 0.2, Y_TERRACE), (0.0, 0.4, Y_TERRACE)]:
        yield "sangi", taper_cylinder_y(lx, lz, y_l, y_l + 0.30, 0.38, 0.26, sections=6)
        yield "ishi", cylinder_y(lx, lz, y_l + 0.28, y_l + 1.25, 0.13, sections=10)
        yield "lantern", cylinder_y(lx, lz, y_l + 1.24, y_l + 1.72, 0.22, sections=6)
        yield "sangi", taper_cylinder_y(lx, lz, y_l + 1.70, y_l + 2.08, 0.46, 0.08, sections=6)


def members():
    """Yield watertight `(role, trimesh.Trimesh)` pairs for Fushimi Inari-taisha & Senbon Torii."""
    yield from _romon_grand_gate_and_terrace()
    yield from _ascending_senbon_torii_tunnels()
