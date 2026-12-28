"""Kumamoto Castle Musha-gaeshi Twin Keeps & Honmaru Goten Palace: dramatically sweeping
steep musha-gaeshi defensive stone embankments, black-boarded Dai-tenshu & Sho-tenshu
keeps with layered chidori-hafu & karahafu gables and overhanging watchtower gallery,
plus the adjacent Honmaru Goten state palace & gilded Shokun-no-ma audience chamber
bridging directly over the sunken Kuragari-tsuro stone tunnel passage.
"""
from __future__ import annotations

import numpy as np

from .neon_jp_kigumi import (
    SIDES,
    block,
    chidori_hafu,
    curved_ishigaki,
    ensure_outward,
    irimoya_upper_gable,
    kanawa_tsugi,
    karahafu_gable,
    shachihoko,
    sori_roof,
    tokyo_bracket,
    wedged_nuki_bent,
)

# Signature wedged through-tenon (hozo + kusabi) bent station for tests and Panel 04 closeup
NUKI_JOINERY_STATION = (-8.5, 10.5, -7.2)


def _black_armored_walls(
    a: float,
    b: float,
    y0: float,
    h: float,
    cx: float = 0.0,
    cz: float = 0.0,
    plaster_band: float = 0.24,
):
    """Kumamoto's formidable dark shitami-ita armor boarding with high white shikkui plaster frieze."""
    h_black = h * (1.0 - plaster_band)
    for turn in range(4):
        half, depth = (a, b) if turn % 2 == 0 else (b, a)
        n_bays = max(2, round(half / 1.5))
        edges = np.linspace(-half + 0.18, half - 0.18, n_bays + 1)

        def emit(role, u0, u1, lo, hi, thick=0.18, z_off=0.0):
            m = block(u0, u1, lo, hi, -depth - thick / 2 + z_off, -depth + thick / 2 + z_off)
            for _ in range(turn):
                m.vertices[:, [0, 2]] = m.vertices[:, [2, 0]] * [-1.0, 1.0]
            m.vertices[:, 0] += cx
            m.vertices[:, 2] += cz
            return role, ensure_outward(m)

        for i in range(n_bays):
            l, r = float(edges[i]), float(edges[i + 1])
            c = 0.5 * (l + r)
            # Dominant dark black armor planking + raised vertical battens
            yield emit("shitami", l, r, y0, y0 + h_black, thick=0.22)
            for bx in np.linspace(l + 0.14, r - 0.14, 4):
                yield emit("soot", bx - 0.04, bx + 0.04, y0, y0 + h_black, thick=0.07, z_off=-0.13)
            # Defensive gun/arrow loopholes (sama) & latticed windows framed in dark timber
            ww = min(0.62, (r - l) * 0.34)
            wy0 = y0 + h_black * 0.48
            wy1 = y0 + h_black * 0.88
            if wy1 > wy0 + 0.35 and ww > 0.25:
                yield emit("sill", c - ww - 0.07, c + ww + 0.07, wy0 - 0.08, wy0, thick=0.30)
                yield emit("sill", c - ww - 0.07, c + ww + 0.07, wy1, wy1 + 0.08, thick=0.30)
                for mx in np.linspace(c - ww + 0.05, c + ww - 0.05, 5):
                    yield emit("renji", mx - 0.036, mx + 0.036, wy0, wy1, thick=0.25)
            # High crisp white shikkui plaster frieze under eaves
            yield emit("plaster", l, r, y0 + h_black, y0 + h, thick=0.16)


def _floor_deck(a: float, b: float, y: float, cx: float, cz: float, role_board: str = "board"):
    for x in np.linspace(-a + 0.3, a - 0.3, max(4, round(a * 1.2))):
        yield "joist", block(cx + x - 0.09, cx + x + 0.09, y - 0.34, y - 0.10, cz - b + 0.2, cz + b - 0.2)
    zs = np.linspace(-b + 0.15, b - 0.15, max(6, round(b * 2.0)) + 1)
    for z0, z1 in zip(zs[:-1], zs[1:]):
        yield role_board, block(cx - a + 0.15, cx + a - 0.15, y - 0.10, y, cz + z0, cz + z1)


def _dai_tenshu_and_sho_tenshu():
    """Twin black-armored keeps rising from dramatically steep sweeping musha-gaeshi stone walls."""
    # --- DAI-TENSHU (Main Keep at cx = -8.5, cz = 0.0) ---
    dx, dz = -8.5, 0.0
    # Steep warrior-repelling musha-gaeshi stone wall (y = 0..10.5, power = 3.2!)
    yield from curved_ishigaki(
        a=9.6, b=8.2, y0=0.0, y1=10.5, courses=16, batter_max=5.6, power=3.2,
        cx=dx, cz=dz,
    )
    # Four continuous interior shinbashira masts
    for sx in SIDES:
        for sz in SIDES:
            yield "shinbashira", block(dx + sx * 2.3 - 0.30, dx + sx * 2.3 + 0.30, 5.0, 29.8, dz + sz * 1.7 - 0.30, dz + sz * 1.7 + 0.30)

    # 5 receding timber tiers + Kumamoto's signature cantilevered top-story overhang!
    dai_stages = [
        (8.8, 7.2, 10.5, 4.0, 3.3, 1.85),
        (7.6, 6.2, 14.5, 3.9, 3.1, 1.75),
        (6.4, 5.2, 18.4, 3.7, 2.9, 1.65),
        (5.2, 4.3, 22.1, 3.6, 2.6, 1.50),
        # Top watchtower cantilevers slightly outward (ishi-otoshi overhang gallery!)
        (5.5, 4.6, 25.7, 4.1, 2.8, 1.65),
    ]
    for k, (a, b, y0, h, run, rise) in enumerate(dai_stages):
        y1 = y0 + h
        yield from _floor_deck(a, b, y0, dx, dz)
        if k == 4:
            # Diagonal cantilevered overhang struts (ishi-otoshi brackets) under the jutting top gallery!
            for s in SIDES:
                for x in np.linspace(dx - 4.8, dx + 4.8, 7):
                    yield "sleeper", block(x - 0.14, x + 0.14, y0 - 0.55, y0 - 0.10, dz + s * (b - 0.6) - 0.55, dz + s * (b - 0.6) + 0.55)
                for z in np.linspace(dz - 3.8, dz + 3.8, 5):
                    yield "sleeper", block(dx + s * (a - 0.6) - 0.55, dx + s * (a - 0.6) + 0.55, y0 - 0.55, y0 - 0.10, z - 0.14, z + 0.14)

        for z in (dz - b, dz - b * 0.35, dz + b * 0.35, dz + b):
            yield from wedged_nuki_bent(
                a, z, y0, y1 - 0.38, cx=dx, post_w=0.36, depth=0.36, rise=0.32, tongue=0.18, seat_drop=0.62,
            )
            if abs(abs(z - dz) - b) < 1e-6 and k in (0, 2):
                yield from kanawa_tsugi(dx, y1 - 0.38, z, a + 0.22, axis="x", width=0.36, height=0.38)
            else:
                yield "keta", block(dx - a - 0.18, dx + a + 0.18, y1 - 0.38, y1, z - 0.18, z + 0.18)
        for sx in SIDES:
            yield "keta", block(dx + sx * a - 0.18, dx + sx * a + 0.18, y1 - 0.38, y1, dz - b - 0.18, dz + b + 0.18)

        yield from _black_armored_walls(a, b, y0, h - 0.38, cx=dx, cz=dz, plaster_band=0.22 if k < 4 else 0.30)

        for s in SIDES:
            for x in np.linspace(dx - a + 0.7, dx + a - 0.7, max(5, round(a * 0.9))):
                yield from tokyo_bracket(x, y1, dz + s * b, s, scale=0.85, axis="z")
            for z in np.linspace(dz - b + 0.7, dz + b - 0.7, max(4, round(b * 0.85))):
                yield from tokyo_bracket(dx + s * a, y1, z, s, scale=0.85, axis="x")

        eave_y = y1 + 0.44
        yield from sori_roof(
            a + 2.3, b + 2.3, run=run, rise=rise, y=eave_y,
            rows=7 if k < 4 else 6, corner_lift=0.72, tile_density=3.4, cx=dx, cz=dz,
        )

        # Layered signature Kumamoto chidori-hafu & karahafu gables on multiple tiers!
        if k == 0:
            yield from chidori_hafu(dx, eave_y + 0.30, dz - b - 2.25, half_w=4.4, rise=2.75, depth=3.2, side=-1, axis="z")
            yield from chidori_hafu(dx, eave_y + 0.30, dz + b + 2.25, half_w=4.4, rise=2.75, depth=3.2, side=1, axis="z")
        elif k == 1:
            yield from karahafu_gable(dx, eave_y + 0.35, dz - b - 2.25, half_w=3.5, rise=2.25, depth=3.0, side=-1, axis="z")
            yield from chidori_hafu(dx + a + 2.25, eave_y + 0.30, dz, half_w=3.0, rise=2.05, depth=2.6, side=1, axis="x")
            yield from chidori_hafu(dx - a - 2.25, eave_y + 0.30, dz, half_w=3.0, rise=2.05, depth=2.6, side=-1, axis="x")
        elif k == 2:
            yield from chidori_hafu(dx, eave_y + 0.25, dz - b - 2.25, half_w=2.9, rise=1.95, depth=2.6, side=-1, axis="z")
        elif k == 3:
            yield from karahafu_gable(dx, eave_y + 0.25, dz - b - 2.25, half_w=2.4, rise=1.55, depth=2.3, side=-1, axis="z")

    # Dai-tenshu Irimoya crown & twin fierce golden Shachihoko
    top_y = 29.8 + 0.44 + 1.65
    yield from irimoya_upper_gable(half_x=4.9, half_z=4.0, y_base=top_y, rise=3.65, cx=dx, cz=dz)
    for sx in SIDES:
        yield from shachihoko(dx + sx * 5.3, top_y + 3.65 + 0.82, dz, facing=sx, scale=1.22)

    # --- SHO-TENSHU (Twin Minor Keep at cx = -23.5, cz = 1.6) ---
    sx0, sz0 = -23.5, 1.6
    yield from curved_ishigaki(
        a=6.0, b=5.6, y0=0.0, y1=10.5, courses=16, batter_max=5.2, power=3.2,
        cx=sx0, cz=sz0,
    )
    # Stone linking bridge bastion between Dai-tenshu and Sho-tenshu
    yield from curved_ishigaki(
        a=3.8, b=3.8, y0=0.0, y1=10.5, courses=16, batter_max=4.6, power=3.2,
        cx=-16.5, cz=1.0,
    )
    for s in SIDES:
        yield "shinbashira", block(sx0 + s * 1.4 - 0.25, sx0 + s * 1.4 + 0.25, 5.0, 22.0, sz0 - 0.25, sz0 + 0.25)

    sho_stages = [
        (5.4, 5.0, 10.5, 3.9, 2.5, 1.55),
        (4.4, 4.1, 14.4, 3.8, 2.3, 1.45),
        (3.8, 3.6, 18.2, 3.8, 2.2, 1.40),
    ]
    for k, (a, b, y0, h, run, rise) in enumerate(sho_stages):
        y1 = y0 + h
        yield from _floor_deck(a, b, y0, sx0, sz0)
        for z in (sz0 - b, sz0, sz0 + b):
            yield from wedged_nuki_bent(a, z, y0, y1 - 0.34, cx=sx0, post_w=0.30, depth=0.30, rise=0.26, tongue=0.15)
            yield "keta", block(sx0 - a - 0.16, sx0 + a + 0.16, y1 - 0.34, y1, z - 0.16, z + 0.16)
        yield from _black_armored_walls(a, b, y0, h - 0.34, cx=sx0, cz=sz0)
        for s in SIDES:
            for x in np.linspace(sx0 - a + 0.6, sx0 + a - 0.6, 5):
                yield from tokyo_bracket(x, y1, sz0 + s * b, s, scale=0.76, axis="z")
        yield from sori_roof(a + 1.9, b + 1.9, run=run, rise=rise, y=y1 + 0.38, rows=6, corner_lift=0.62, tile_density=3.4, cx=sx0, cz=sz0)
        if k == 0:
            yield from chidori_hafu(sx0, y1 + 0.65, sz0 - b - 1.85, half_w=2.6, rise=1.80, depth=2.3, side=-1, axis="z")
        elif k == 1:
            yield from karahafu_gable(sx0, y1 + 0.60, sz0 - b - 1.85, half_w=2.1, rise=1.40, depth=2.0, side=-1, axis="z")

    sho_top = 22.0 + 0.38 + 1.40
    yield from irimoya_upper_gable(half_x=3.5, half_z=3.3, y_base=sho_top, rise=2.85, cx=sx0, cz=sz0)
    for sx in SIDES:
        yield from shachihoko(sx0 + sx * 3.85, sho_top + 2.85 + 0.82, sz0, facing=sx, scale=0.95)


def _honmaru_goten_and_kuragari_tsuro():
    """Honmaru Goten Palace & gilded Shokun-no-ma audience chamber spanning the sunken Kuragari-tsuro stone tunnel!"""
    px, pz = 16.5, 0.0
    pa, pb = 10.2, 8.0
    y_palace = 7.40

    # --- SUNKEN STONE PASSAGE (Kuragari-tsuro: clear vaulted stone tunnel through x in [14.2, 18.8], z in [-12, +12]) ---
    # West stone bastion pier (top x in [6.0, 12.6], flared bottom <= 14.2) & East pier (top x in [20.4, 27.0], bottom >= 18.8)
    yield from curved_ishigaki(a=3.3, b=8.4, y0=0.0, y1=y_palace, courses=12, batter_max=1.55, power=2.6, cx=9.3, cz=0.0)
    yield from curved_ishigaki(a=3.3, b=8.4, y0=0.0, y1=y_palace, courses=12, batter_max=1.55, power=2.6, cx=23.7, cz=0.0)

    # Paved stone floor of the sunken Kuragari-tsuro tunnel (x in [14.0, 19.0], z in [-13.5, 13.5])
    for i in range(18):
        z0 = -13.5 + i * 1.5
        yield "flagstone", block(13.8, 19.2, 0.0, 0.25, z0, z0 + 1.46)
    # Stone tunnel timber posts along tunnel walls & heavy bridge transfer girders carrying Honmaru Goten overhead!
    for z in np.linspace(-8.2, 8.2, 9):
        for sx in (14.1, 18.9):
            yield "hashira", block(sx - 0.24, sx + 0.24, 0.25, y_palace - 0.85, z - 0.24, z + 0.24)
        # Massive bridge transfer girders spanning cleanly from west stone bastion to east stone bastion!
        yield "beam", block(12.2, 20.8, y_palace - 0.85, y_palace - 0.25, z - 0.26, z + 0.26)
        # Diagonal knee braces framing the upper tunnel ceiling
        for s_in, sx in ((1, 14.1), (-1, 18.9)):
            yield "brace", block(min(sx, sx + s_in * 1.15), max(sx, sx + s_in * 1.15), y_palace - 1.25, y_palace - 0.85, z - 0.16, z + 0.16)
    # Heavy stone coping lintels at the tunnel mouths (south & north portals)
    for sz in SIDES:
        yield "sangi", block(12.4, 20.6, y_palace - 0.85, y_palace, sz * 8.4 - 0.45, sz * 8.4 + 0.45)

    # --- HONMARU GOTEN PALACE FLOOR & GOLD-SCREENED SHOKUN-NO-MA STATE AUDIENCE HALL ---
    yield from _floor_deck(pa, pb, y_palace, px, pz, role_board="tatami")
    y_eave = y_palace + 4.40  # 11.80

    # Shoin palace colonnade & perimeter tie beams
    xs = np.linspace(px - pa, px + pa, 9)
    zs = np.linspace(pz - pb, pz + pb, 7)
    for z in zs:
        yield from wedged_nuki_bent(pa, z, y_palace, y_eave - 0.36, cx=px, post_w=0.28, depth=0.28, rise=0.26, tongue=0.14)
        yield "keta", block(px - pa - 0.20, px + pa + 0.20, y_eave - 0.36, y_eave, z - 0.16, z + 0.16)
    for x in xs[1:-1]:
        for sz in SIDES:
            yield "hashira", block(x - 0.14, x + 0.14, y_palace, y_eave - 0.36, pz + sz * pb - 0.14, pz + sz * pb + 0.14)
    for sx in SIDES:
        yield "keta", block(px + sx * pa - 0.16, px + sx * pa + 0.16, y_eave - 0.36, y_eave, pz - pb - 0.20, pz + pb + 0.20)

    # Exterior Shoin palace walls: white plaster + warm hinoki shoji veranda screens + black lower skirt
    for s in SIDES:
        z = pz + s * pb
        for i, (x0, x1) in enumerate(zip(xs[:-1], xs[1:])):
            yield "shitami", block(x0 + 0.15, x1 - 0.15, y_palace, y_palace + 0.95, z - 0.10, z + 0.10)
            if s == -1 and i in (2, 3, 4, 5):
                # Open veranda & bright sliding shoji screens facing south
                yield "shoji", block(x0 + 0.18, x1 - 0.18, y_palace + 0.95, y_eave - 0.95, z - 0.05, z + 0.05)
                yield "plaster", block(x0 + 0.15, x1 - 0.15, y_eave - 0.95, y_eave - 0.36, z - 0.09, z + 0.09)
            else:
                yield "plaster", block(x0 + 0.15, x1 - 0.15, y_palace + 0.95, y_eave - 0.36, z - 0.09, z + 0.09)
    for s in SIDES:
        x = px + s * pa
        for z0, z1 in zip(zs[:-1], zs[1:]):
            yield "shitami", block(x - 0.10, x + 0.10, y_palace, y_palace + 0.95, z0 + 0.15, z1 - 0.15)
            yield "shoji", block(x - 0.05, x + 0.05, y_palace + 0.95, y_eave - 1.05, z0 + 0.20, z1 - 0.20)
            yield "plaster", block(x - 0.09, x + 0.09, y_eave - 1.05, y_eave - 0.36, z0 + 0.15, z1 - 0.15)

    # Lavish Gilded SHOKUN-NO-MA State Audience Hall inside the palace (spanning directly above Kuragari-tsuro!)
    # Raised Jodan-no-ma shogunal dais (x in [12.5, 21.5], z in [-0.5, 5.8])
    yield "tatami", block(12.2, 21.8, y_palace, y_palace + 0.42, -0.5, 6.2)
    yield "dark_wood", block(12.2, 21.8, y_palace, y_palace + 0.44, -0.65, -0.5)
    # Recessed gilded Tokonoma alcove & staggered Chigaidana lacquer shelves on north wall (z = 5.4..6.2)
    yield "gold", block(13.0, 21.0, y_palace + 0.42, y_eave - 0.55, 5.95, 6.18)
    yield "screen", block(13.2, 17.8, y_palace + 0.72, y_eave - 0.85, 5.75, 5.95)  # golden Kano-school mural screen
    yield "dark_wood", block(13.0, 18.0, y_palace + 0.42, y_palace + 0.72, 5.10, 6.18)
    # Staggered Chigaidana shelves
    yield "dark_wood", block(18.2, 20.6, y_palace + 1.45, y_palace + 1.56, 5.35, 6.00)
    yield "dark_wood", block(19.0, 21.2, y_palace + 2.05, y_palace + 2.16, 5.35, 6.00)
    # Flanking golden folding screens (fusuma-e) framing the grand audience hall!
    for sx in (12.2, 21.8):
        yield "screen", block(sx - 0.08, sx + 0.08, y_palace + 0.42, y_eave - 0.75, -0.5, 5.9)
        yield "gold", block(sx - 0.12, sx + 0.12, y_eave - 0.75, y_eave - 0.40, -0.5, 5.9)
    # Double-tier coffered gold ceiling (oriage-gotenjo) directly above Shokun-no-ma
    for x in np.linspace(12.4, 21.6, 8):
        yield "coffer", block(x - 0.09, x + 0.09, y_eave - 0.45, y_eave - 0.12, -4.5, 5.9)
    for z in np.linspace(-4.5, 5.9, 8):
        yield "coffer", block(12.4, 21.6, y_eave - 0.45, y_eave - 0.12, z - 0.09, z + 0.09)
    yield "gold", block(13.2, 20.8, y_eave - 0.12, y_eave + 0.08, -3.5, 5.2)

    # Grand Shoin-Palace Roof with sweeping eaves + ceremonial Karahafu portico facing south!
    for s in SIDES:
        for x in np.linspace(px - pa + 0.8, px + pa - 0.8, 9):
            yield from tokyo_bracket(x, y_eave, pz + s * pb, s, scale=0.76, axis="z")
    yield from sori_roof(
        pa + 2.4, pb + 2.4, run=4.6, rise=2.85, y=y_eave + 0.38,
        rows=7, corner_lift=0.62, tile_density=3.2, cx=px, cz=pz,
    )
    yield from irimoya_upper_gable(
        half_x=pa - 2.0, half_z=pb - 2.0, y_base=y_eave + 0.38 + 2.85, rise=3.25,
        cx=px, cz=pz, steps=9, ridge_extend=0.85,
    )
    # Ceremonial south Karahafu palace entrance gable over the Kuragari-tsuro approach!
    yield from karahafu_gable(
        cx=px, y=y_eave + 0.65, z=pz - pb - 2.35, half_w=4.2, rise=2.45, depth=3.6,
        side=-1, axis="z", steps=24, role_gable="gold", role_barge="dark_wood", role_cap="kawara", role_gegyo="gold",
    )


def _castle_grounds():
    """Broad fortress plaza & outer low defensive parapet wall framing the twin keeps and palace."""
    yield "flagstone", block(-36.0, 34.0, -0.45, 0.0, -20.0, 18.0)
    # Courtyard stone steps rising toward the palace terrace on the west side of Honmaru Goten
    for i in range(14):
        z = -12.5 - (14 - i) * 0.32
        yield "approach", block(7.2, 11.8, 0.0, 3.6 * (i + 1) / 14, z, z + 0.32)


def members():
    """Yield all watertight solid members of Kumamoto Castle & Honmaru Goten Palace."""
    yield from _castle_grounds()
    yield from _dai_tenshu_and_sho_tenshu()
    yield from _honmaru_goten_and_kuragari_tsuro()
