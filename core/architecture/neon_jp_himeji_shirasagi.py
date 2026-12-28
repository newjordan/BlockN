"""Himeji White Heron Castle (Shirasagi-jo, Hyogo): pure-white shikkui lime-plaster
renritsu-shiki four-keep linked fortress complex — towering 5-tier Dai-tenshu with
twin giant shinbashira masts (west mast spliced via authentic vertical okkake-daisen-tsugi
rabbeted oblique scarf with dual draw-pins), linked via covered watari-yagura galleries
to East, Inui, and West minor keeps enclosing the fortified courtyard on sweeping
ogi-no-kobai stone ramparts.
"""
from __future__ import annotations

import numpy as np

from .neon_jp_kigumi import (
    SIDES,
    block,
    chidori_hafu,
    curved_ishigaki,
    ensure_outward,
    extrude_xy,
    irimoya_upper_gable,
    karahafu_gable,
    shachihoko,
    sori_roof,
    tokyo_bracket,
    wedged_nuki_bent,
)

# Signature Okkake-daisen-tsugi rabbeted oblique scarf splice on the West Shinbashira mast!
OKKAKE_STATION = (-2.6, 17.5, 2.0)


def okkake_daisen_tsugi_vertical(
    cx: float,
    cy: float,
    cz: float,
    y_bot: float,
    y_top: float,
    width: float = 0.72,
    depth: float = 0.72,
    lap_half: float = 0.92,
):
    """Authentic Japanese Okkake-daisen-tsugi (rabbeted oblique scarf joint) on a vertical great mast.

    Lower mast (`kanawa_a`) and upper mast (`kanawa_b`) meet along a diagonally-sloped
    rebated scarf with opposing square abutment shoulders (daisen-kuchi) that lock against
    axial compression & bending, pinned rigidly across the oblique face by TWO transverse
    hardwood draw-pins (`shachi_sen`)!
    """
    hw = width / 2.0
    hd = depth / 2.0
    # Stepped oblique abutment geometry in (X, Y) centered at (cx, cy)
    x_step = hw * 0.42
    y_lo = cy - lap_half
    y_hi = cy + lap_half
    # Diagonal seam runs from (cx - x_step, y_lo) up to (cx + x_step, y_hi) with end abutments!
    # Lower mast owns the left side + lower abutment; upper mast owns the right side + upper abutment
    prof_lo = [
        (cx - hw, y_bot),
        (cx + hw, y_bot),
        (cx + hw, y_lo),
        (cx + x_step, y_lo),
        (cx - x_step, y_hi),
        (cx - hw, y_hi),
    ]
    prof_hi = [
        (cx - hw, y_top),
        (cx - hw, y_hi),
        (cx - x_step, y_hi),
        (cx + x_step, y_lo),
        (cx + hw, y_lo),
        (cx + hw, y_top),
    ]
    yield "kanawa_a", extrude_xy(prof_lo, cz - hd, cz + hd)
    yield "kanawa_b", extrude_xy(prof_hi, cz - hd, cz + hd)
    # Twin transverse hardwood draw-pins (shachi_sen) piercing both halves across the oblique scarf!
    for dy_p in (-lap_half * 0.42, lap_half * 0.42):
        yield "shachi_sen", block(
            cx - hw - 0.14, cx + hw + 0.14,
            cy + dy_p - 0.08, cy + dy_p + 0.08,
            cz - hd * 0.35, cz + hd * 0.35,
        )


def _shirasagi_white_walls(
    a: float,
    b: float,
    y0: float,
    h: float,
    cx: float = 0.0,
    cz: float = 0.0,
    open_sides: tuple[int, ...] = (),
):
    """Dazzling pure-white shikkui lime-plaster Himeji walls with fine plastered renji lattice windows."""
    for turn in range(4):
        if turn in open_sides:
            continue
        half, depth = (a, b) if turn % 2 == 0 else (b, a)
        n_bays = max(2, round(half / 1.55))
        edges = np.linspace(-half + 0.18, half - 0.18, n_bays + 1)

        def emit(role, u0, u1, lo, hi, thick=0.18, z_off=0.0):
            m = block(u0, u1, lo, hi, -depth - thick / 2 + z_off, -depth + thick / 2 + z_off)
            for _ in range(turn):
                m.vertices[:, [0, 2]] = m.vertices[:, [2, 0]] * [-1.0, 1.0]
            m.vertices[:, 0] += cx
            m.vertices[:, 2] += cz
            return role, ensure_outward(m)

        win_y0 = y0 + h * 0.36
        win_y1 = y0 + h * 0.78
        for i in range(n_bays):
            l, r = float(edges[i]), float(edges[i + 1])
            c = 0.5 * (l + r)
            ww = min(0.68, (r - l) * 0.35)
            # Full-height radiant white shikkui plaster wall surrounding recessed latticed windows
            yield emit("white_lacquer", l, r, y0, win_y0, thick=0.20)
            yield emit("white_lacquer", l, c - ww, win_y0, win_y1, thick=0.20)
            yield emit("white_lacquer", c + ww, r, win_y0, win_y1, thick=0.20)
            yield emit("white_lacquer", l, r, win_y1, y0 + h, thick=0.20)
            # White-plastered renji window sills & vertical lattice bars (Himeji plasters even the mullions!)
            yield emit("plaster", c - ww - 0.09, c + ww + 0.09, win_y0 - 0.10, win_y0, thick=0.30)
            yield emit("plaster", c - ww - 0.09, c + ww + 0.09, win_y1, win_y1 + 0.10, thick=0.30)
            for mx in np.linspace(c - ww + 0.06, c + ww - 0.06, 6):
                yield emit("renji", mx - 0.036, mx + 0.036, win_y0, win_y1, thick=0.14)


def _floor_deck(a: float, b: float, y: float, cx: float, cz: float):
    for x in np.linspace(-a + 0.35, a - 0.35, max(4, round(a * 1.1))):
        yield "joist", block(cx + x - 0.09, cx + x + 0.09, y - 0.32, y - 0.10, cz - b + 0.2, cz + b - 0.2)
    zs = np.linspace(-b + 0.18, b - 0.18, max(5, round(b * 1.8)) + 1)
    for z0, z1 in zip(zs[:-1], zs[1:]):
        yield "board", block(cx - a + 0.18, cx + a - 0.18, y - 0.10, y, cz + z0, cz + z1)


def _himeji_dai_tenshu():
    """Grand 5-tier, 6-floor pure-white Dai-tenshu rising on soaring fan-sloped ogi-no-kobai ramparts."""
    dx, dz = 0.0, 2.0
    # Tall sweeping fan-sloped stone bastion (y = 0..10.2)
    yield from curved_ishigaki(a=10.4, b=8.8, y0=0.0, y1=10.2, courses=15, batter_max=4.6, power=2.6, cx=dx, cz=dz)

    # Twin Legendary Himeji Great Pillars (Shinbashira):
    # East mast: single massive continuous cypress column;
    # West mast: authentic spliced two-log column united by Okkake-daisen-tsugi rabbeted oblique scarf at y = 17.5!
    yield "shinbashira", block(2.6 - 0.36, 2.6 + 0.36, 4.5, 31.8, dz - 0.36, dz + 0.36)
    yield from okkake_daisen_tsugi_vertical(OKKAKE_STATION[0], OKKAKE_STATION[1], OKKAKE_STATION[2], 4.5, 31.8)

    # 5 receding pure-white exterior tiers (hosting 6 interior levels)
    stages = [
        (9.6, 8.0, 10.2, 4.3, 3.6, 2.05),
        (8.2, 6.8, 14.5, 4.1, 3.3, 1.95),
        (6.9, 5.7, 18.6, 3.9, 3.1, 1.80),
        (5.7, 4.7, 22.5, 3.7, 2.8, 1.65),
        (4.6, 3.8, 26.2, 4.2, 2.7, 1.65),
    ]
    for k, (a, b, y0, h, run, rise) in enumerate(stages):
        y1 = y0 + h
        yield from _floor_deck(a, b, y0, dx, dz)
        for z in (dz - b, dz - b * 0.35, dz + b * 0.35, dz + b):
            yield from wedged_nuki_bent(a, z, y0, y1 - 0.38, cx=dx, post_w=0.34, depth=0.34, rise=0.30, tongue=0.16)
            yield "keta", block(dx - a - 0.18, dx + a + 0.18, y1 - 0.38, y1, z - 0.18, z + 0.18)
        for sx in SIDES:
            yield "keta", block(dx + sx * a - 0.18, dx + sx * a + 0.18, y1 - 0.38, y1, dz - b - 0.18, dz + b + 0.18)

        yield from _shirasagi_white_walls(a, b, y0, h - 0.38, cx=dx, cz=dz)

        # White-plastered fireproof tokyo eaves brackets!
        for s in SIDES:
            for x in np.linspace(dx - a + 0.8, dx + a - 0.8, max(5, round(a * 0.9))):
                yield from tokyo_bracket(x, y1, dz + s * b, s, scale=0.84, axis="z",
                                         role_masu="white_lacquer", role_hijiki="plaster")

        eave_y = y1 + 0.45
        yield from sori_roof(
            a + 2.35, b + 2.35, run=run, rise=rise, y=eave_y,
            rows=7 if k < 4 else 6, corner_lift=0.78, tile_density=3.4, cx=dx, cz=dz,
            role_fascia="white_lacquer",
        )

        # Iconic Himeji symphony of monumental pure-white chidori-hafu & karahafu gables!
        if k == 0:
            yield from chidori_hafu(dx, eave_y + 0.35, dz - b - 2.30, half_w=5.0, rise=3.15, depth=3.5, side=-1, axis="z",
                                    role_gable="white_lacquer", role_barge="white_lacquer", role_gegyo="white_lacquer")
            yield from chidori_hafu(dx, eave_y + 0.35, dz + b + 2.30, half_w=5.0, rise=3.15, depth=3.5, side=1, axis="z",
                                    role_gable="white_lacquer", role_barge="white_lacquer", role_gegyo="white_lacquer")
        elif k == 1:
            yield from karahafu_gable(dx, eave_y + 0.40, dz - b - 2.30, half_w=3.8, rise=2.45, depth=3.2, side=-1, axis="z",
                                      role_gable="white_lacquer", role_barge="white_lacquer", role_gegyo="gold")
            yield from chidori_hafu(dx + a + 2.30, eave_y + 0.35, dz, half_w=3.2, rise=2.25, depth=2.8, side=1, axis="x",
                                    role_gable="white_lacquer", role_barge="white_lacquer", role_gegyo="white_lacquer")
            yield from chidori_hafu(dx - a - 2.30, eave_y + 0.35, dz, half_w=3.2, rise=2.25, depth=2.8, side=-1, axis="x",
                                    role_gable="white_lacquer", role_barge="white_lacquer", role_gegyo="white_lacquer")
        elif k == 2:
            # Twin flanking small chidori-hafu gables (Himeji signature!)
            for sx in (-2.9, 2.9):
                yield from chidori_hafu(dx + sx, eave_y + 0.25, dz - b - 2.30, half_w=2.1, rise=1.55, depth=2.3, side=-1, axis="z",
                                        role_gable="white_lacquer", role_barge="white_lacquer", role_gegyo="white_lacquer")
        elif k == 3:
            yield from karahafu_gable(dx, eave_y + 0.25, dz - b - 2.30, half_w=2.6, rise=1.70, depth=2.4, side=-1, axis="z",
                                      role_gable="white_lacquer", role_barge="white_lacquer", role_gegyo="gold")

    # Soaring White-Crested Irimoya Crown & Shachihoko finials
    top_y = 30.4 + 0.45 + 1.65
    yield from irimoya_upper_gable(
        half_x=4.4, half_z=3.4, y_base=top_y, rise=3.55, cx=dx, cz=dz,
        role_gable="white_lacquer", role_barge="white_lacquer", role_gegyo="gold",
    )
    ridge_top = top_y + 3.55 + 0.82
    yield "white_lacquer", block(-4.8, 4.8, ridge_top - 0.14, ridge_top + 0.04, dz - 0.30, dz + 0.30)
    for sx in SIDES:
        yield from shachihoko(dx + sx * 4.75, ridge_top, dz, facing=sx, scale=1.18, role="sangi")


def _minor_keep(cx: float, cz: float, base_a: float, base_b: float, n_tiers: int = 3):
    """Reusable pure-white minor keep (ko-tenshu) for the Renritsu-shiki 4-keep loop."""
    yield from curved_ishigaki(a=base_a + 0.6, b=base_b + 0.6, y0=0.0, y1=10.2, courses=15, batter_max=3.8, power=2.5, cx=cx, cz=cz)
    y_cur = 10.2
    for s in SIDES:
        yield "shinbashira", block(cx + s * 1.3 - 0.22, cx + s * 1.3 + 0.22, 5.0, 10.2 + n_tiers * 3.8, cz - 0.22, cz + 0.22)
    for k in range(n_tiers):
        a = base_a - 0.9 * k
        b = base_b - 0.85 * k
        h = 3.8
        y1 = y_cur + h
        yield from _floor_deck(a, b, y_cur, cx, cz)
        for z in (cz - b, cz, cz + b):
            yield from wedged_nuki_bent(a, z, y_cur, y1 - 0.34, cx=cx, post_w=0.28, depth=0.28, rise=0.26, tongue=0.14)
            yield "keta", block(cx - a - 0.15, cx + a + 0.15, y1 - 0.34, y1, z - 0.15, z + 0.15)
        yield from _shirasagi_white_walls(a, b, y_cur, h - 0.34, cx=cx, cz=cz)
        yield from sori_roof(
            a + 1.85, b + 1.85, run=2.3, rise=1.45, y=y1 + 0.35,
            rows=6, corner_lift=0.58, tile_density=3.3, cx=cx, cz=cz, role_fascia="white_lacquer",
        )
        if k == 0:
            yield from chidori_hafu(cx, y1 + 0.65, cz - b - 1.80, half_w=2.3, rise=1.65, depth=2.1, side=-1, axis="z",
                                    role_gable="white_lacquer", role_barge="white_lacquer", role_gegyo="white_lacquer")
        y_cur = y1
    top_y = y_cur + 0.35 + 1.45
    yield from irimoya_upper_gable(
        half_x=base_a - 0.9 * (n_tiers - 1) - 0.2, half_z=base_b - 0.85 * (n_tiers - 1) - 0.2,
        y_base=top_y, rise=2.55, cx=cx, cz=cz,
        role_gable="white_lacquer", role_barge="white_lacquer", role_gegyo="gold",
    )
    for sx in SIDES:
        yield from shachihoko(cx + sx * (base_a - 0.9 * (n_tiers - 1) + 0.15), top_y + 2.55 + 0.82, cz, facing=sx, scale=0.86, role="sangi")


def _watari_gallery(cx: float, cz: float, half_x: float, half_z: float, along_z: bool = False, open_sides=None):
    """Covered two-storey pure-white Watari-yagura defensive corridor linking the four keeps."""
    yield from curved_ishigaki(a=half_x + 0.3, b=half_z + 0.3, y0=0.0, y1=10.2, courses=15, batter_max=3.2, power=2.5, cx=cx, cz=cz)
    for lvl in range(2):
        y0 = 10.2 + lvl * 3.6
        h = 3.6
        yield from _floor_deck(half_x, half_z, y0, cx, cz)
        open_s = open_sides if open_sides is not None else ((0, 2) if along_z else (1, 3))
        yield from _shirasagi_white_walls(half_x, half_z, y0, h - 0.32, cx=cx, cz=cz, open_sides=open_s)
        yield "keta", block(cx - half_x, cx + half_x, y0 + h - 0.32, y0 + h, cz - half_z, cz - half_z + 0.28)
        yield "keta", block(cx - half_x, cx + half_x, y0 + h - 0.32, y0 + h, cz + half_z - 0.28, cz + half_z)
    if not along_z:
        yield from irimoya_upper_gable(
            half_x=half_x + 0.6, half_z=half_z + 1.35, y_base=17.45, rise=2.25,
            cx=cx, cz=cz, steps=7, role_gable="white_lacquer", role_barge="white_lacquer",
        )
    else:
        r_parts = list(irimoya_upper_gable(
            half_x=half_z + 0.6, half_z=half_x + 1.35, y_base=17.45, rise=2.25,
            cx=0.0, cz=0.0, steps=7, role_gable="white_lacquer", role_barge="white_lacquer",
        ))
        for role, m in r_parts:
            v = m.vertices.copy()
            m.vertices = np.column_stack((-v[:, 2] + cx, v[:, 1], v[:, 0] + cz))
            yield role, ensure_outward(m)


def _linked_keeps_and_courtyard():
    """Higashi, Inui, and Nishi minor keeps linked by Watari-yagura galleries around the Koshi-kuruwa courtyard."""
    # Broad dressed castle hill plateau & approach steps
    yield "flagstone", block(-36.0, 36.0, -0.45, 0.0, -28.0, 18.0)

    # 1) Higashi-ko-tenshu (East Keep) at (19.5, 2.0) + I-watari link at (13.0, 2.0)
    yield from _minor_keep(19.5, 2.0, 4.8, 4.6, n_tiers=3)
    yield from _watari_gallery(12.8, 2.0, 3.0, 2.6, along_z=False)

    # 2) Inui-ko-tenshu (North-West Keep) at (-18.5, 2.0) + Ro-watari link at (-12.5, 2.0)
    yield from _minor_keep(-18.5, 2.0, 5.2, 5.0, n_tiers=3)
    yield from _watari_gallery(-12.2, 2.0, 2.8, 2.6, along_z=False)

    # 3) Nishi-ko-tenshu (South-West Keep) at (-18.5, -14.5) + Ha-watari link at (-18.5, -6.5)
    yield from _minor_keep(-18.5, -14.5, 4.6, 4.4, n_tiers=3)
    yield from _watari_gallery(-18.5, -6.5, 2.5, 3.8, along_z=True)

    # 4) South-East Courtyard Curtain Gallery (Ni-watari-yagura) enclosing the central Koshi-kuruwa bailey!
    # Leaves a grand fortified stone gateway opening at x in [5.5, 16.0] approached by a stone stair!
    yield from _watari_gallery(-4.5, -14.5, 9.2, 2.4, along_z=False, open_sides=(1,))
    yield from _watari_gallery(19.5, -6.5, 2.5, 4.2, along_z=True, open_sides=(2,))
    # Stone stair rising into the fortified South-East courtyard portal
    for i in range(16):
        z = -17.5 - (16 - i) * 0.36
        yield "approach", block(7.5, 13.5, 0.0, 3.6 * (i + 1) / 16, z, z + 0.36)
    # Elevated courtyard stone terrace floor inside the 4-keep ring
    yield "ishi", block(-14.0, 15.5, 0.0, 3.6, -12.0, -5.0)
    yield "flagstone", block(-13.6, 15.1, 3.6, 3.8, -11.6, -5.2)


def members():
    """Yield all watertight solid members of Himeji White Heron Castle (Shirasagi-jo)."""
    yield from _himeji_dai_tenshu()
    yield from _linked_keeps_and_courtyard()
