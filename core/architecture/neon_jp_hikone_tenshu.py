"""Hikone Castle (Hikone-jō) — National Treasure Gabled Jewel Keep & Rōkabashi Bridge (Shiga, 1607 CE).

Features one of Japan's five National Treasure original wooden keeps, famed for
its exuberant cascade of overlapping `karahafu` undulating gables, triangular
`chidori-hafu` dormers, Zen arched `katomado` cusped windows, black-lacquered
watchtower gallery, twin golden `shachihoko` finials, adjoining `Tsuke-yagura`
annex turret, battered `gobo-zumi` curved stone bastion, and the defensive
elevated covered timber `Rokabashi` ("Corridor Bridge") spanning the dry moat.
"""
from __future__ import annotations

import math
import numpy as np

from .neon_jp_kigumi import (
    balustrade_run,
    block,
    chidori_hafu,
    curved_ishigaki,
    cylinder_y,
    ensure_outward,
    extrude_xy,
    extrude_zy,
    irimoya_upper_gable,
    karahafu_gable,
    katomado_bay,
    shachihoko,
    solid,
    sori_roof,
    taper_cylinder_y,
)

# Signature Tier-2 Karahafu Undulating Barge-Arch + Katomado Cusped Window Frame Joinery Station
KATOU_KARAHAFU_STATION = (0.0, 14.55, -4.65)

Y_BASTION = 6.20
Y_T2 = 10.60
Y_T3 = 15.20
Y_CROWN = 18.85


def _karahafu_katomado_joinery(sx: float, sy: float, sz: float):
    """Explicit interlocking Hikone Castle Tier-2 Karahafu Undulating Barge-Arch + Katomado Frame:
    twin vertical window jamb posts (hashira) + sill (sill) + arched cusped katomado header
    (kanawa_a) + piercing eaves purlin (kanawa_b) + twin sculpted undulating S-curve karahafu
    barge ribs (ari_o left, ari_me right) meeting at apex + tapered kusabi collar wedges +
    vertical hardwood shachi-sen apex lock-pin + gilded pendant gegyo ornament (gold)!
    """
    # 1. Window sill & twin vertical cypress jamb posts (x = ±1.05)
    yield "sill", block(sx - 1.38, sx + 1.38, sy - 1.65, sy - 1.42, sz - 0.16, sz + 0.16)
    for side in (-1, 1):
        px = sx + side * 1.08
        yield "hashira", block(px - 0.12, px + 0.12, sy - 1.46, sy + 0.18, sz - 0.13, sz + 0.13)

    # 2. Sculpted cusped Zen Katomado header beam (kanawa_a) spanning cleanly across both jamb posts!
    prof_arch = [
        (sx - 1.26, sy - 0.42),
        (sx - 1.26, sy + 0.16),
        (sx + 1.26, sy + 0.16),
        (sx + 1.26, sy - 0.42),
        (sx + 0.96, sy - 0.42),
        (sx + 0.82, sy - 0.16),
        (sx + 0.48, sy - 0.04),
        (sx, sy + 0.04),
        (sx - 0.48, sy - 0.04),
        (sx - 0.82, sy - 0.16),
        (sx - 0.96, sy - 0.42),
    ]
    yield "kanawa_a", extrude_xy(prof_arch, sz - 0.13, sz + 0.13)

    # 3. Piercing horizontal eaves purlin (kanawa_b) & twin tapered kusabi wedges above jamb heads!
    yield "kanawa_b", block(sx - 1.65, sx + 1.65, sy + 0.12, sy + 0.36, sz - 0.16, sz + 0.16)
    for side in (-1, 1):
        kx = sx + side * 1.08
        yield "kusabi", block(kx - 0.18, kx + 0.18, sy + 0.10, sy + 0.28, sz - 0.26, sz - 0.14)

    # 4. Twin sculpted undulating S-curve Karahafu barge-arch halves (ari_o left, ari_me right)!
    def _kara_half(sign_x: int, role: str):
        n = 12
        top_pts, bot_pts = [], []
        for k in range(n + 1):
            t = k / n  # 0 at apex (x=0), 1 at outer tip (x=±1.72)
            x = sx + sign_x * t * 1.72
            y = sy + 0.24 + 1.15 * 0.5 * (1.0 + math.cos(math.pi * t))
            top_pts.append((x, y + 0.22))
            bot_pts.append((x, y))
        pts = top_pts + list(reversed(bot_pts))
        if sign_x < 0:
            pts = list(reversed(pts))
        yield role, extrude_xy(pts, sz - 0.15, sz + 0.15)

    yield from _kara_half(-1, "ari_o")
    yield from _kara_half(1, "ari_me")

    # 5. Vertical hardwood apex lock-pin (shachi_sen) piercing purlin -> karahafu apex -> gilded gegyo!
    yield "shachi_sen", block(sx - 0.06, sx + 0.06, sy - 0.06, sy + 1.72, sz - 0.06, sz + 0.06)

    # 6. Sculpted gilded Karahafu pendant gable ornament (gegyo, role gold) hanging from the apex!
    prof_geg = [
        (sx - 0.16, sy + 1.38),
        (sx + 0.16, sy + 1.38),
        (sx + 0.26, sy + 0.96),
        (sx + 0.14, sy + 0.68),
        (sx, sy + 0.52),
        (sx - 0.14, sy + 0.68),
        (sx - 0.26, sy + 0.96),
    ]
    yield "gold", extrude_xy(prof_geg, sz - 0.22, sz - 0.12)


def _bastion_moat_and_rokabashi_bridge():
    """Curved Gobo-zumi stone bastion, rock-cut defensive moat, west gate rampart & covered Rokabashi bridge."""
    # Surrounding castle hill terrace & defensive rock-cut dry moat floor
    for ix in range(-18, 17, 2):
        for iz in range(-11, 11, 2):
            yield "flagstone", block(ix - 0.96, ix + 0.96, -0.22, 0.0, iz - 0.96, iz + 0.96)

    # Main Keep curved stone bastion (ishigaki: top 7.1 x 6.1 m at y = 6.20)
    yield from curved_ishigaki(
        a=7.10,
        b=6.10,
        y0=0.0,
        y1=Y_BASTION,
        courses=10,
        batter_max=2.45,
        power=2.0,
        cx=0.0,
        cz=0.0,
    )
    yield "sangi", block(-7.18, 7.18, Y_BASTION - 0.16, Y_BASTION + 0.04, -6.18, 6.18)

    # East Annex Turret (Tsuke-yagura) secondary stone bastion (x = +7.0 .. +12.2, z = -3.8 .. +3.8)
    yield from curved_ishigaki(
        a=2.85,
        b=3.85,
        y0=0.0,
        y1=Y_BASTION - 0.45,
        courses=9,
        batter_max=1.65,
        power=2.0,
        cx=9.45,
        cz=0.0,
    )
    yield "sangi", block(6.55, 12.35, Y_BASTION - 0.60, Y_BASTION - 0.42, -3.90, 3.90)

    # West Rampart Pier across the defensive rock-cut moat (x = -16.8 .. -12.4, z = -3.6 .. +3.6)
    yield from curved_ishigaki(
        a=2.35,
        b=3.65,
        y0=0.0,
        y1=Y_BASTION - 0.45,
        courses=9,
        batter_max=1.55,
        power=2.0,
        cx=-14.65,
        cz=0.0,
    )
    yield "sangi", block(-17.05, -12.25, Y_BASTION - 0.60, Y_BASTION - 0.42, -3.72, 3.72)

    # Iconic Elevated Covered Timber Rokabashi ("Corridor Bridge") spanning x = -12.4 .. -7.0 across the dry moat!
    y_br = Y_BASTION - 0.45
    # Heavy diagonal timber knee-braces & twin deep bridge girders spanning the moat gap
    for side_z in (-1, 1):
        gz = side_z * 1.45
        yield "girder", block(-12.6, -6.8, y_br - 0.55, y_br - 0.04, gz - 0.16, gz + 0.16)
        # Diagonal defensive timber struts braced down into both stone bastion walls!
        prof_bl = [(-12.5, y_br - 2.35), (-12.2, y_br - 2.48), (-10.1, y_br - 0.45), (-10.4, y_br - 0.32)]
        prof_br = [(-6.9, y_br - 2.35), (-7.2, y_br - 2.48), (-9.3, y_br - 0.45), (-9.0, y_br - 0.32)]
        yield "brace", extrude_xy(prof_bl, gz - 0.12, gz + 0.12)
        yield "brace", extrude_xy(prof_br, gz - 0.12, gz + 0.12)
    # Bridge timber deck planks & side defensive white-plaster parapet walls with arrow loopholes!
    for k in range(14):
        xa = -12.4 + k * (5.4 / 14.0)
        xb = -12.4 + (k + 1) * (5.4 / 14.0)
        yield "board", block(xa + 0.01, xb - 0.01, y_br - 0.04, y_br + 0.08, -1.62, 1.62)
    for side_z in (-1, 1):
        wz = side_z * 1.55
        yield "plaster", block(-12.4, -7.0, y_br + 0.08, y_br + 1.35, wz - 0.09, wz + 0.09)
        for px in (-12.2, -10.5, -8.8, -7.2):
            yield "hashira", block(px - 0.10, px + 0.10, y_br + 0.08, y_br + 2.85, wz - 0.10, wz + 0.10)
        yield "keta", block(-12.5, -6.9, y_br + 2.65, y_br + 2.92, wz - 0.12, wz + 0.12)
    # Covered pitched tiled roof over the Rokabashi corridor bridge!
    yield from irimoya_upper_gable(
        half_x=2.85,
        half_z=2.15,
        y_base=y_br + 2.88,
        rise=1.38,
        cx=-9.70,
        cz=0.0,
        steps=6,
        ridge_extend=0.25,
    )

    # Small White-Plaster Gatehouse Turret (Tenbin-style West Gatehouse) crowning the west pier (-14.65)!
    yield "plaster", block(-16.5, -12.8, y_br, y_br + 3.25, -2.8, 2.8)
    for px in (-16.4, -14.65, -12.9):
        for pz in (-2.7, 2.7):
            yield "hashira", block(px - 0.11, px + 0.11, y_br, y_br + 3.30, pz - 0.11, pz + 0.11)
    yield from sori_roof(
        a=3.15,
        b=4.15,
        run=1.65,
        rise=1.25,
        y=y_br + 3.25,
        rows=5,
        corner_lift=0.35,
        tile_density=3.2,
        cx=-14.65,
        cz=0.0,
    )
    yield from irimoya_upper_gable(
        half_x=1.55,
        half_z=2.20,
        y_base=y_br + 4.45,
        rise=1.25,
        cx=-14.65,
        cz=0.0,
        steps=5,
        ridge_extend=0.35,
    )


def _hikone_three_tier_gabled_keep():
    """Hikone National Treasure 3-tier Keep + Tsuke-yagura annex with cascade of Karahafu, Chidori-hafu & Katomado!"""
    sx, sy, sz = KATOU_KARAHAFU_STATION

    # 1. Structural Interior Timber Core (4 towering central shinbashira masts, 3 timber floor decks & stairs!)
    for mx in (-2.2, 2.2):
        for mz in (-1.8, 1.8):
            yield "shinbashira", block(mx - 0.22, mx + 0.22, Y_BASTION, Y_CROWN + 0.20, mz - 0.22, mz + 0.22)
    # Floor decks & joists at Tier 1, Tier 2, Tier 3!
    for fy, hx, hz in [(Y_T2, 5.45, 4.65), (Y_T3, 4.15, 3.55), (Y_CROWN, 3.45, 2.85)]:
        for ix in range(-6, 7):
            jx = ix * (hx / 6.0)
            yield "joist", block(jx - 0.07, jx + 0.07, fy - 0.24, fy - 0.06, -hz, hz)
        yield "board", block(-hx, hx, fy - 0.06, fy + 0.06, -hz, hz)
    # Interior wooden castle stair flights ascending through all 3 stories!
    for fl_idx, (y0, y1, sx_st) in enumerate([(Y_BASTION, Y_T2, -1.0), (Y_T2, Y_T3, 0.8), (Y_T3, Y_CROWN, -0.6)]):
        for s in range(10):
            ty = y0 + (s + 0.5) * ((y1 - y0) / 10.0)
            tz = -1.6 + s * 0.30
            yield "tread", block(sx_st - 0.55, sx_st + 0.55, ty - 0.05, ty + 0.05, tz - 0.13, tz + 0.13)

    # 2. Tier 1 (y = 6.20 .. 10.60, 6.45 x 5.45 m): Crisp White Plaster + Grand Chidori-hafu Gables!
    t1x, t1z = 6.45, 5.45
    for x in (-t1x, -3.2, 0.0, 3.2, t1x):
        for z in (-t1z, t1z):
            yield "hashira", block(x - 0.15, x + 0.15, Y_BASTION, Y_T2, z - 0.15, z + 0.15)
    for z in (-2.7, 0.0, 2.7):
        for x in (-t1x, t1x):
            yield "hashira", block(x - 0.15, x + 0.15, Y_BASTION, Y_T2, z - 0.15, z + 0.15)
    # White shikkui plaster perimeter walls with dark wooden renji defensive windows!
    for side in (-1, 1):
        z = side * t1z
        yield "plaster", block(-t1x, t1x, Y_BASTION + 0.08, Y_T2 - 0.10, z - 0.10, z + 0.10)
        for wx in (-4.4, -1.8, 1.8, 4.4):
            yield "sill", block(wx - 0.72, wx + 0.72, Y_BASTION + 1.55, Y_BASTION + 1.70, z - 0.18, z + 0.18)
            yield "sill", block(wx - 0.72, wx + 0.72, Y_BASTION + 3.05, Y_BASTION + 3.20, z - 0.18, z + 0.18)
            for k in range(5):
                gx = wx - 0.52 + k * 0.26
                yield "renji", block(gx - 0.04, gx + 0.04, Y_BASTION + 1.68, Y_BASTION + 3.06, z - 0.14, z + 0.14)
        x = side * t1x
        yield "plaster", block(x - 0.10, x + 0.10, Y_BASTION + 0.08, Y_T2 - 0.10, -t1z, t1z)
        for wz in (-3.0, 0.0, 3.0):
            yield "sill", block(x - 0.18, x + 0.18, Y_BASTION + 1.55, Y_BASTION + 1.70, wz - 0.72, wz + 0.72)
            yield "sill", block(x - 0.18, x + 0.18, Y_BASTION + 3.05, Y_BASTION + 3.20, wz - 0.72, wz + 0.72)
            for k in range(5):
                gz = wz - 0.52 + k * 0.26
                yield "renji", block(x - 0.14, x + 0.14, Y_BASTION + 1.68, Y_BASTION + 3.06, gz - 0.04, gz + 0.04)

    # Tier 1 sweeping sori eaves roof + Dramatic Hikone Front & Rear Chidori-hafu Triangular Dormer Gables!
    yield from sori_roof(a=8.65, b=7.55, run=3.15, rise=2.05, y=Y_T2 - 0.15, rows=8, corner_lift=0.65, tile_density=3.6)
    yield from chidori_hafu(cx=0.0, y=Y_T2 + 0.55, z=-6.65, half_w=3.25, rise=2.35, depth=2.15, side=-1)
    yield from chidori_hafu(cx=0.0, y=Y_T2 + 0.55, z=6.65, half_w=3.25, rise=2.35, depth=2.15, side=1)
    yield from chidori_hafu(cx=-7.65, y=Y_T2 + 0.55, z=0.0, half_w=2.85, rise=2.15, depth=2.05, side=-1, axis="x")

    # 3. Tier 2 (y = 10.60 .. 15.20, 5.45 x 4.65 m): Famous Overlapping Karahafu Gables & Cusped Katomado Windows!
    t2x, t2z = 5.45, 4.65
    for x in (-t2x, -2.7, 2.7, t2x):
        for z in (-t2z, t2z):
            yield "hashira", block(x - 0.14, x + 0.14, Y_T2, Y_T3, z - 0.14, z + 0.14)
    for z in (-2.2, 2.2):
        for x in (-t2x, t2x):
            yield "hashira", block(x - 0.14, x + 0.14, Y_T2, Y_T3, z - 0.14, z + 0.14)
    # Tier 2 white plaster walls (leaving clean recess at front center x in [-1.05..1.05] for signature Karahafu+Katomado!)
    yield "plaster", block(-t2x, -1.12, Y_T2 + 0.08, Y_T3 - 0.10, -t2z - 0.10, -t2z + 0.10)
    yield "plaster", block(1.12, t2x, Y_T2 + 0.08, Y_T3 - 0.10, -t2z - 0.10, -t2z + 0.10)
    yield "plaster", block(-1.15, 1.15, Y_T2 + 0.08, sy - 1.55, -t2z - 0.10, -t2z + 0.10)
    yield "plaster", block(-t2x, t2x, Y_T2 + 0.08, Y_T3 - 0.10, t2z - 0.10, t2z + 0.10)
    for side in (-1, 1):
        x = side * t2x
        yield "plaster", block(x - 0.10, x + 0.10, Y_T2 + 0.08, Y_T3 - 0.10, -t2z, t2z)
    # Flanking Zen Katomado arched bell-windows on Tier 2 front & sides!
    for wx in (-3.45, 3.45):
        yield from katomado_bay(wx - 0.95, wx + 0.95, Y_T2 + 1.55, Y_T3 - 0.25, -t2z - 0.04, axis="z", role_wall="plaster")
    for side in (-1, 1):
        yield from katomado_bay(-1.05, 1.05, Y_T2 + 1.55, Y_T3 - 0.25, side * (t2x + 0.04), axis="x", role_wall="plaster")

    # Explicit Signature Tier-2 Karahafu Undulating Barge-Arch & Katomado Cusped Window Frame at (0, 14.55, -4.65)!
    yield from _karahafu_katomado_joinery(sx, sy, sz)

    # Tier 2 sweeping sori roof + Signature Front/Rear/Side Undulating Karahafu Gables!
    yield from sori_roof(a=7.45, b=6.45, run=2.95, rise=1.95, y=Y_T3 - 0.12, rows=8, corner_lift=0.68, tile_density=3.8)
    yield from karahafu_gable(cx=0.0, y=Y_T3 + 0.45, z=5.85, half_w=2.85, rise=1.85, depth=2.15, side=1)
    yield from karahafu_gable(cx=-6.75, y=Y_T3 + 0.45, z=0.0, half_w=2.55, rise=1.75, depth=2.05, side=-1, axis="x")
    yield from karahafu_gable(cx=6.75, y=Y_T3 + 0.45, z=0.0, half_w=2.55, rise=1.75, depth=2.05, side=1, axis="x")

    # 4. Tier 3 Watchtower Crown (y = 15.20 .. 18.85, 3.75 x 3.15 m): Black-Vermilion Gallery, Katomado & Shachihoko!
    t3x, t3z = 3.75, 3.15
    # Perimeter black-and-vermilion cantilevered watchtower veranda (mawari-en) with gilded giboshi!
    yield "dark_wood", block(-4.45, 4.45, Y_T3 + 1.48, Y_T3 + 1.66, -3.85, 3.85)
    yield from balustrade_run(-4.38, -3.78, 4.38, -3.78, Y_T3 + 1.66, height=0.88, post_step=1.6, role_rail="black", role_cap="vermilion", role_giboshi="gold")
    yield from balustrade_run(-4.38, 3.78, 4.38, 3.78, Y_T3 + 1.66, height=0.88, post_step=1.6, role_rail="black", role_cap="vermilion", role_giboshi="gold")
    yield from balustrade_run(-4.38, -3.78, -4.38, 3.78, Y_T3 + 1.66, height=0.88, post_step=1.6, role_rail="black", role_cap="vermilion", role_giboshi="gold")
    yield from balustrade_run(4.38, -3.78, 4.38, 3.78, Y_T3 + 1.66, height=0.88, post_step=1.6, role_rail="black", role_cap="vermilion", role_giboshi="gold")

    # Watchtower columns, white plaster walls & iconic Zen Katomado arched bell-windows on all 4 facades!
    for x in (-t3x, 0.0, t3x):
        for z in (-t3z, t3z):
            yield "hashira", block(x - 0.13, x + 0.13, Y_T3, Y_CROWN, z - 0.13, z + 0.13)
    for side in (-1, 1):
        z = side * t3z
        yield "plaster", block(-t3x, t3x, Y_T3 + 0.08, Y_CROWN - 0.08, z - 0.09, z + 0.09)
        for wx in (-1.75, 1.75):
            yield from katomado_bay(wx - 0.90, wx + 0.90, Y_T3 + 1.66, Y_CROWN - 0.14, z + side * 0.04, axis="z", role_wall="plaster")
        x = side * t3x
        yield "plaster", block(x - 0.09, x + 0.09, Y_T3 + 0.08, Y_CROWN - 0.08, -t3z, t3z)
        yield from katomado_bay(-1.05, 1.05, Y_T3 + 1.66, Y_CROWN - 0.14, x + side * 0.04, axis="x", role_wall="plaster")

    # Attic king-post crown truss & Soaring Top Irimoya Roof crowned by Twin Golden Shachihoko!
    for x in (-2.4, 0.0, 2.4):
        yield "truss", block(x - 0.13, x + 0.13, Y_CROWN - 0.08, Y_CROWN + 0.24, -t3z, t3z)
        yield "king", block(x - 0.11, x + 0.11, Y_CROWN + 0.24, Y_CROWN + 3.65, -0.11, 0.11)
    yield "spine", block(-3.8, 3.8, Y_CROWN + 3.58, Y_CROWN + 3.92, -0.14, 0.14)
    yield from sori_roof(a=5.85, b=5.15, run=2.45, rise=1.65, y=Y_CROWN - 0.05, rows=7, corner_lift=0.72, tile_density=4.0)
    yield from irimoya_upper_gable(half_x=3.55, half_z=2.70, y_base=Y_CROWN + 1.56, rise=2.65, steps=9, ridge_extend=0.75)
    y_ridge = Y_CROWN + 1.56 + 2.65 + 0.30
    yield from shachihoko(-4.05, y_ridge, 0.0, facing=-1, scale=1.15)
    yield from shachihoko(4.05, y_ridge, 0.0, facing=1, scale=1.15)

    # 5. Linked East Tsuke-yagura Annex Turret (x = +7.0 .. +12.0, z = -3.4 .. +3.4)!
    y_a0 = Y_BASTION - 0.45
    y_a1 = y_a0 + 3.65
    yield "plaster", block(7.1, 11.9, y_a0, y_a1, -3.3, 3.3)
    for px in (7.2, 9.5, 11.8):
        for pz in (-3.2, 3.2):
            yield "hashira", block(px - 0.12, px + 0.12, y_a0, y_a1 + 0.08, pz - 0.12, pz + 0.12)
    # Lattice defensive window on front of Tsuke-yagura
    yield "sill", block(8.3, 10.7, y_a0 + 1.35, y_a0 + 1.50, -3.42, -3.22)
    yield "sill", block(8.3, 10.7, y_a0 + 2.65, y_a0 + 2.80, -3.42, -3.22)
    for k in range(7):
        gx = 8.5 + k * (2.0 / 6.0)
        yield "renji", block(gx - 0.04, gx + 0.04, y_a0 + 1.48, y_a0 + 2.66, -3.38, -3.26)
    yield from sori_roof(a=3.65, b=4.55, run=1.85, rise=1.35, y=y_a1 - 0.05, rows=6, corner_lift=0.45, tile_density=3.4, cx=9.5, cz=0.0)
    yield from irimoya_upper_gable(half_x=1.85, half_z=2.45, y_base=y_a1 + 1.26, rise=1.35, cx=9.5, cz=0.0, steps=6, ridge_extend=0.35)


def members():
    """Yield watertight `(role, trimesh.Trimesh)` pairs for Hikone Castle & Rōkabashi Bridge."""
    yield from _bastion_moat_and_rokabashi_bridge()
    yield from _hikone_three_tier_gabled_keep()
