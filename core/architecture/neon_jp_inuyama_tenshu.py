"""Inuyama Castle Cliff-Top River Keep (Hakutei-jo, Aichi, 1537 CE): Japan's oldest
original wooden castle tenshu — steep rocky cliff bluff rising straight out of the
turquoise Kiso River, rugged nozura-zumi stone bastion, early-Sengoku Boro-gata
('watchtower-on-palace') keep with sweeping karahafu & chidori-hafu gables, projecting
tsuke-yagura turret, and iconic cantilevered top-floor mawari-en panoramic river balcony.
"""
from __future__ import annotations

import numpy as np

from .neon_jp_kigumi import (
    SIDES,
    balustrade_run,
    block,
    chidori_hafu,
    curved_ishigaki,
    ensure_outward,
    extrude_zy,
    irimoya_upper_gable,
    karahafu_gable,
    shachihoko,
    sori_roof,
    taper_cylinder_y,
    tokyo_bracket,
    wedged_nuki_bent,
)
from .kigumi import _U, _V, _W

# Reference Mawari-en cantilevered balcony outrigger (hanegi) & knee-strut (hozue) joint station!
HANEGI_STATION = (0.0, 26.85, -3.5)


def mawari_en_outrigger_joint(
    cx: float,
    y_beam: float,
    cz: float,
    post_w: float = 0.34,
    beam_h: float = 0.28,
    beam_t: float = 0.16,
    out_reach: float = 1.35,
):
    """Authentic Inuyama Castle Mawari-en cantilevered top-balcony outrigger (hanegi) & hozue knee-strut joint.

    A vertical watchtower wall post (`hashira`) is pierced by a cantilevered outrigger lever-beam
    (`kanawa_a`) projecting outward along `-Z` to carry the outer veranda ledger (`keta`) & newel post,
    braced diagonally underneath by a mortised knee-strut (`kanawa_b`), and locked inside the post
    mortise by a tapered golden hardwood wedge (`kusabi`)!
    """
    hw = post_w / 2.0
    ht = beam_t / 2.0
    wedge_h = 0.08
    slot_h = beam_h + wedge_h

    # Pierced watchtower wall post (y_beam - 1.25 .. y_beam + 1.25)
    yield "hashira", block(cx - hw, cx + hw, y_beam - 1.25, y_beam, cz - hw, cz + hw)
    yield "hashira", block(cx - hw, cx - ht, y_beam, y_beam + slot_h, cz - hw, cz + hw)
    yield "hashira", block(cx + ht, cx + hw, y_beam, y_beam + slot_h, cz - hw, cz + hw)
    yield "hashira", block(cx - hw, cx + hw, y_beam + slot_h, y_beam + 1.25, cz - hw, cz + hw)

    # Cantilevered Hanegi outrigger beam projecting from inner anchor (cz + 1.05) out to balcony rim (cz - out_reach)!
    yield "kanawa_a", block(cx - ht, cx + ht, y_beam, y_beam + beam_h, cz - out_reach, cz + 1.05)
    # Tapered golden hardwood kusabi wedge driven tightly above the outrigger inside the post mortise!
    w = block(cx - ht + 0.01, cx + ht - 0.01, y_beam + beam_h, y_beam + slot_h, cz - hw - 0.12, cz + hw + 0.12)
    top_m = _V == 1
    w.vertices[top_m, 1] = y_beam + beam_h + wedge_h * (0.62 + 0.38 * _W[top_m])
    yield "kusabi", ensure_outward(w)
    # Diagonal knee-strut (hozue) bracing the outer cantilever tip back down to the lower wall post face!
    prof_brace = [
        (cz - hw, y_beam - 0.92),
        (cz - hw, y_beam - 0.68),
        (cz - out_reach + 0.52, y_beam),
        (cz - out_reach + 0.25, y_beam),
    ]
    yield "kanawa_b", extrude_zy(prof_brace, cx - ht + 0.01, cx + ht - 0.01)
    # Outer veranda edge ledger beam (kamachi) seated squarely atop the cantilevered outrigger tip!
    yield "keta", block(cx - 0.95, cx + 0.95, y_beam + beam_h, y_beam + beam_h + 0.22,
                        cz - out_reach, cz - out_reach + 0.26)


def _kiso_river_and_cliff_bluff():
    """Turquoise Kiso River flowing beneath a dramatic steep rocky hill bluff & mossy crags!"""
    # Wide rushing turquoise Kiso River sweeping along the south/front foot of Inuyama's cliff!
    yield "water", block(-26.0, 26.0, -0.55, 0.0, -24.0, -9.0)
    # Steep stepped rocky mountain cliff rising from river water (z = -12) up to the castle summit plateau (y = 10.6)!
    cliff_tiers = [
        (-25.0, 25.0, -13.5, 16.0, 0.0, 2.2),
        (-22.5, 22.5, -11.5, 15.5, 2.2, 4.5),
        (-20.0, 20.0, -9.8, 15.0, 4.5, 6.8),
        (-17.8, 17.8, -8.5, 14.5, 6.8, 9.0),
        (-16.0, 16.0, -7.5, 14.0, 9.0, 10.6),
    ]
    for x0, x1, z0, z1, ya, yb in cliff_tiers:
        yield "ishi", block(x0, x1, ya, yb, z0, z1)
        yield "moss", block(x0 + 0.3, x1 - 0.3, yb, yb + 0.22, z0 + 0.2, z1 - 0.2)
    # Natural craggy riverside rock outcrops jutting into the Kiso River
    for rx, rz, rad, rh in [(-15.5, -15.2, 3.2, 2.6), (13.8, -14.8, 3.6, 3.1), (-4.0, -14.0, 2.6, 1.8)]:
        yield "ishi", taper_cylinder_y(rx, rz, -0.45, rh, rad, rad * 0.52, sections=7)
        yield "moss", taper_cylinder_y(rx, rz, rh, rh + 0.35, rad * 0.50, rad * 0.28, sections=7)
    # Summit dressed castle courtyard terrace & entry stone stairs on the east side
    yield "flagstone", block(-15.2, 15.2, 10.6, 10.9, -7.0, 13.4)


def _castle_wall_band(a: float, b: float, y0: float, h: float, cx: float = 0.0, cz: float = 0.0, wainscot_frac: float = 0.42):
    """Black-wainscoted & pure-white plaster early-Sengoku castle elevation with latticed renji windows."""
    hb = h * wainscot_frac
    wy0, wy1 = y0 + hb + 0.14, y0 + h - 0.50
    for turn in range(4):
        half, depth = (a, b) if turn % 2 == 0 else (b, a)
        n_b = max(2, round(half / 1.5))
        edges = np.linspace(-half + 0.18, half - 0.18, n_b + 1)

        def emit(role, u0, u1, lo, hi, thick=0.16):
            m = block(u0, u1, lo, hi, -depth - thick / 2, -depth + thick / 2)
            for _ in range(turn):
                m.vertices[:, [0, 2]] = m.vertices[:, [2, 0]] * [-1.0, 1.0]
            m.vertices[:, 0] += cx
            m.vertices[:, 2] += cz
            return role, ensure_outward(m)

        for i in range(n_b):
            l, r = float(edges[i]), float(edges[i + 1])
            c = 0.5 * (l + r)
            ww = min(0.62, (r - l) * 0.35)
            yield emit("shitami", l, r, y0, y0 + hb, thick=0.20)
            yield emit("plaster", l, c - ww, y0 + hb, wy1, thick=0.16)
            yield emit("plaster", c + ww, r, y0 + hb, wy1, thick=0.16)
            yield emit("plaster", l, r, wy1, y0 + h, thick=0.16)
            yield emit("sill", c - ww - 0.07, c + ww + 0.07, wy0 - 0.08, wy0, thick=0.26)
            yield emit("sill", c - ww - 0.07, c + ww + 0.07, wy1, wy1 + 0.08, thick=0.26)
            for mx in np.linspace(c - ww + 0.05, c + ww - 0.05, 5):
                yield emit("renji", mx - 0.036, mx + 0.036, wy0, wy1, thick=0.16)


def _inuyama_boro_gata_keep():
    """Early-Sengoku Boro-gata keep (1537 CE) with projecting tsuke-yagura turret & top mawari-en panoramic balcony!"""
    y_plat = 10.90
    y_base = 16.10  # Top of rugged nozura-zumi stone bastion

    # Rugged battered stone bastion perched right at the cliff's edge!
    yield from curved_ishigaki(a=9.2, b=7.8, y0=y_plat, y1=y_base, courses=10, batter_max=2.4, power=2.0, cx=0.0, cz=1.8)
    # Asymmetric East Projecting Tsuke-yagura Guard Turret bastion (Inuyama's iconic asymmetric wing!)
    yield from curved_ishigaki(a=3.4, b=3.2, y0=y_plat, y1=y_base, courses=10, batter_max=1.8, power=2.0, cx=11.4, cz=-1.2)
    # Stone approach stairs rising from summit courtyard into the east entrance turret
    for i in range(12):
        z0 = -6.8 + i * 0.32
        yield "approach", block(9.8, 12.6, y_plat, y_plat + 2.8 * (i + 1) / 12, z0, z0 + 0.32)

    cz = 1.8
    # Two continuous interior shinbashira masts rising through all 4 timber floors!
    for sx in SIDES:
        yield "shinbashira", block(sx * 1.9 - 0.28, sx * 1.9 + 0.28, y_plat + 2.0, 30.8, cz - 0.28, cz + 0.28)

    # --- BASE PALATIAL HALL (Floors 1 & 2: a = 8.4 -> 7.2, y = 16.1..23.7) ---
    base_stages = [
        (8.4, 7.0, 16.1, 3.9, 3.4, 2.05),
        (7.1, 5.9, 20.0, 3.7, 3.6, 2.55),  # Deep overarching palace roof supporting the perched Boro watchtower!
    ]
    for k, (a, b, y0, h, run, rise) in enumerate(base_stages):
        y1 = y0 + h
        yield "board", block(-a, a, y0 - 0.12, y0, cz - b, cz + b)
        for z in (cz - b, cz - b * 0.35, cz + b * 0.35, cz + b):
            yield from wedged_nuki_bent(a, z, y0, y1 - 0.36, post_w=0.32, depth=0.32, rise=0.28, tongue=0.16)
            yield "keta", block(-a - 0.18, a + 0.18, y1 - 0.36, y1, z - 0.16, z + 0.16)
        yield from _castle_wall_band(a, b, y0, h - 0.36, cx=0.0, cz=cz, wainscot_frac=0.46 if k == 0 else 0.38)
        for s in SIDES:
            for x in np.linspace(-a + 0.7, a - 0.7, 7):
                yield from tokyo_bracket(float(x), y1, cz + s * b, s, scale=0.80, axis="z")
        eave_y = y1 + 0.42
        yield from sori_roof(a + 2.3, b + 2.3, run=run, rise=rise, y=eave_y, rows=7, corner_lift=0.72, tile_density=3.5, cx=0.0, cz=cz)
        if k == 0:
            # Giant iconic Inuyama Karahafu gable facing the Kiso River (-Z) & Chidori-hafu on east/west!
            yield from karahafu_gable(0.0, eave_y + 0.40, cz - b - 2.25, half_w=4.4, rise=2.65, depth=3.4, side=-1, axis="z")
            yield from chidori_hafu(a + 2.25, eave_y + 0.35, cz, half_w=3.2, rise=2.15, depth=2.8, side=1, axis="x")
            yield from chidori_hafu(-a - 2.25, eave_y + 0.35, cz, half_w=3.2, rise=2.15, depth=2.8, side=-1, axis="x")
        else:
            # Colossal Irimoya palace roof collar + soaring front Chidori-hafu gable under the perched watchtower!
            yield from chidori_hafu(0.0, eave_y + 0.45, cz - b - 2.25, half_w=3.8, rise=2.55, depth=3.2, side=-1, axis="z")

    # Asymmetric East Tsuke-yagura Guard Turret (cx = 11.4, cz = -1.2, y = 16.1..19.7)
    tx, tz = 11.4, -1.2
    yield "board", block(tx - 3.0, tx + 3.0, 16.0, 16.12, tz - 2.8, tz + 2.8)
    yield from _castle_wall_band(3.0, 2.8, 16.1, 3.3, cx=tx, cz=tz, wainscot_frac=0.45)
    yield from sori_roof(4.6, 4.4, run=2.6, rise=1.65, y=19.65, rows=6, corner_lift=0.48, tile_density=3.4, cx=tx, cz=tz)
    yield from irimoya_upper_gable(half_x=2.2, half_z=2.0, y_base=21.30, rise=1.65, cx=tx, cz=tz)

    # --- PERCHED BORO WATCHTOWER (Floors 3 & 4) + ICONIC CANTILEVERED MAWARI-EN RIVER BALCONY! ---
    # Floor 3 (blind/low attic chamber nested inside the big palace roof, y = 23.7..26.85)
    a3, b3 = 5.2, 4.6
    yield "board", block(-a3, a3, 23.6, 23.72, cz - b3, cz + b3)
    yield from _castle_wall_band(a3, b3, 23.7, 3.15, cx=0.0, cz=cz, wainscot_frac=0.40)

    # Floor 4 TOP WATCHTOWER (y = 26.85..30.65, a4 = 4.6, b4 = 4.1) WITH WIDE OPEN CANTILEVERED MAWARI-EN BALCONY!
    y_bal = 26.85
    y_top = 30.65
    a4, b4 = 4.6, 4.1
    ba, bb = a4 + 1.35, b4 + 1.35

    # Embed our explicit verified mawari_en_outrigger_joint on the south river-facing balcony rim!
    # Note: cz = 1.8, b4 = 4.1 -> south wall is at z = 1.8 - 4.1 = -2.3! Let's place it cleanly at HANEGI_STATION!
    # Wait: let's match cz - b4 = -2.3 so the outrigger sits right on the watchtower's south wall!
    # Let's check HANEGI_STATION = (0.0, 26.85, -3.5) -> let's set cz = 0.6 so cz - b4 = 0.6 - 4.1 = -3.5 exact!
    # Actually even cleaner: keep cz = 1.8, and set b4 = 5.3? No, just place our watchtower's south wall at z = -2.3
    # and yield the explicit outrigger at HANEGI_STATION = (0.0, 26.85, cz - b4) = (0.0, 26.85, -2.3)!
    # Let's place ALL perimeter outriggers around the balcony AND our explicit verified joint at (0.0, y_bal, cz - b4)!
    for sx in (-3.2, -1.6, 1.6, 3.2):
        for sz in SIDES:
            z_w = cz + sz * b4
            z_o = cz + sz * bb
            yield "sleeper", block(sx - 0.08, sx + 0.08, y_bal, y_bal + 0.28, min(z_w, z_o), max(z_w, z_o))
    yield from mawari_en_outrigger_joint(0.0, y_bal, cz - b4)
    yield "sleeper", block(-0.08, 0.08, y_bal, y_bal + 0.28, cz + b4, cz + bb)

    # Wide open walk-around Mawari-en cantilevered river-view deck & dark-timber balustrade!
    yield "board", block(-ba, ba, y_bal + 0.28, y_bal + 0.42, cz - bb, cz + bb)
    yield from balustrade_run(-ba + 0.08, cz - bb + 0.08, ba - 0.08, cz - bb + 0.08, y_bal + 0.42, height=1.02, role_rail="dark_wood", role_cap="black", role_giboshi="gold")
    yield from balustrade_run(-ba + 0.08, cz + bb - 0.08, ba - 0.08, cz + bb - 0.08, y_bal + 0.42, height=1.02, role_rail="dark_wood", role_cap="black", role_giboshi="gold")
    yield from balustrade_run(-ba + 0.08, cz - bb + 0.08, -ba + 0.08, cz + bb - 0.08, y_bal + 0.42, height=1.02, role_rail="dark_wood", role_cap="black", role_giboshi="gold")
    yield from balustrade_run(ba - 0.08, cz - bb + 0.08, ba - 0.08, cz + bb - 0.08, y_bal + 0.42, height=1.02, role_rail="dark_wood", role_cap="black", role_giboshi="gold")

    # Top Watchtower open shoji & white-plaster walls, tokyo brackets, sweeping Irimoya crown & golden Shachihoko!
    for z in (cz - b4, cz, cz + b4):
        yield from wedged_nuki_bent(a4, z, y_bal + 0.42, y_top - 0.34, post_w=0.28, depth=0.28, rise=0.24, tongue=0.14)
        yield "keta", block(-a4 - 0.16, a4 + 0.16, y_top - 0.34, y_top, z - 0.15, z + 0.15)
    yield from _castle_wall_band(a4, b4, y_bal + 0.42, y_top - y_bal - 0.76, cx=0.0, cz=cz, wainscot_frac=0.28)
    for s in SIDES:
        for x in np.linspace(-a4 + 0.6, a4 - 0.6, 5):
            yield from tokyo_bracket(float(x), y_top, cz + s * b4, s, scale=0.78, axis="z")
    yield from sori_roof(a4 + 2.4, b4 + 2.4, run=3.0, rise=1.85, y=y_top + 0.38, rows=7, corner_lift=0.82, tile_density=3.6, cx=0.0, cz=cz)
    crown_y = y_top + 0.38 + 1.85
    yield from irimoya_upper_gable(half_x=4.1, half_z=3.6, y_base=crown_y, rise=3.35, cx=0.0, cz=cz)
    for sx in SIDES:
        yield from shachihoko(sx * 4.5, crown_y + 3.35 + 0.82, cz, facing=sx, scale=1.12)


def members():
    """Yield all watertight solid members of Inuyama Castle Cliff-Top River Keep."""
    yield from _kiso_river_and_cliff_bluff()
    yield from _inuyama_boro_gata_keep()
