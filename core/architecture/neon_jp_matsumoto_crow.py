"""Matsumoto Crow Castle (Karasu-jo): 5-tier Dai-tenshu with hidden 3rd mezzanine,
linked Watari-yagura & Inui-ko-tenshu north keep, Tatsumi wing, and vermilion-railed
Tsukimi-yagura moon-viewing turret overhanging the moat on curved ishigaki stone walls.
"""
from __future__ import annotations

import numpy as np

from core.architectural_geometry import extrude_profile
from .neon_jp_kigumi import (
    SIDES,
    balustrade_run,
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
    translate,
    wedged_nuki_bent,
)

# Signature Kanawa-tsugi splice station (verified by tests and shown exploded in plate 04)
KANAWA_STATION = (0.0, 11.40, -7.80)


def _black_white_wall_band(
    a: float,
    b: float,
    y0: float,
    h: float,
    cx: float = 0.0,
    cz: float = 0.0,
    wainscot_frac: float = 0.44,
    open_sides: tuple[int, ...] = (),
    include_chutes: bool = False,
):
    """Characteristic Matsumoto black charred-cedar shitami wainscoting + white shikkui plaster."""
    h_black = h * wainscot_frac
    win_y0 = y0 + h_black + 0.14
    win_y1 = y0 + h - 0.58
    for turn in range(4):
        if turn in open_sides:
            continue
        half, depth = (a, b) if turn % 2 == 0 else (b, a)
        n_bays = max(2, round(half / 1.55))
        edges = np.linspace(-half + 0.20, half - 0.20, n_bays + 1)

        def emit(role, u0, u1, lo, hi, thick=0.16, z_off=0.0):
            m = block(u0, u1, lo, hi, -depth - thick / 2 + z_off, -depth + thick / 2 + z_off)
            for _ in range(turn):
                m.vertices[:, [0, 2]] = m.vertices[:, [2, 0]] * [-1.0, 1.0]
            m.vertices[:, 0] += cx
            m.vertices[:, 2] += cz
            return role, ensure_outward(m)

        for i in range(n_bays):
            l, r = float(edges[i]), float(edges[i + 1])
            c = 0.5 * (l + r)
            # Lower black shitami-ita clapboard with vertical battens (osae-buchi)
            yield emit("shitami", l, r, y0, y0 + h_black, thick=0.20)
            for bx in np.linspace(l + 0.15, r - 0.15, 4):
                yield emit("soot", bx - 0.04, bx + 0.04, y0, y0 + h_black, thick=0.07, z_off=-0.12)
            # Horizontal drip molding separating black timber from white plaster
            yield emit("sill", l, r, y0 + h_black, y0 + h_black + 0.10, thick=0.25)

            if include_chutes and turn in (0, 2) and abs(abs(c) - 5.2) < 1.2:
                # Recessed opening for stone-drop machicolation chute
                yield emit("plaster", l, r, y0 + h_black + 0.10, y0 + h, thick=0.16)
                continue

            # Upper white shikkui plaster framing renji-mado wooden lattice windows
            ww = min(0.68, (r - l) * 0.36)
            if win_y1 > win_y0 + 0.35 and ww > 0.28:
                yield emit("plaster", l, c - ww, y0 + h_black + 0.10, win_y1, thick=0.16)
                yield emit("plaster", c + ww, r, y0 + h_black + 0.10, win_y1, thick=0.16)
                yield emit("plaster", l, r, win_y1, y0 + h, thick=0.16)
                # Window sill, lintel & vertical renji mullions
                yield emit("sill", c - ww - 0.08, c + ww + 0.08, win_y0 - 0.09, win_y0, thick=0.28)
                yield emit("sill", c - ww - 0.08, c + ww + 0.08, win_y1, win_y1 + 0.10, thick=0.28)
                for mx in np.linspace(c - ww + 0.06, c + ww - 0.06, 6):
                    yield emit("renji", mx - 0.038, mx + 0.038, win_y0, win_y1, thick=0.18)
            else:
                yield emit("plaster", l, r, y0 + h_black + 0.10, y0 + h, thick=0.16)


def _stone_drop_chutes(y0: float, depth: float):
    """Projecting armored ishi-otoshi stone-drop chutes on Dai-tenshu south & north flanks."""
    for side in (-1, 1):
        z_wall = side * depth
        z_out = side * (depth + 1.45)
        z_lo, z_hi = min(z_wall, z_out), max(z_wall, z_out)
        for x in (-5.2, 5.2):
            for s in SIDES:
                ux = x + s * 0.95
                yield "sleeper", block(ux - 0.12, ux + 0.12, y0 - 0.25, y0 + 0.10, z_lo, z_hi)
                yield "shitami", block(ux - 0.10, ux + 0.10, y0 + 0.10, y0 + 2.30, z_lo, z_hi)
            # Outer face (black lower + white upper)
            z_face = z_out - side * 0.10
            zf0, zf1 = min(z_out, z_face), max(z_out, z_face)
            yield "shitami", block(x - 0.85, x + 0.85, y0 + 0.10, y0 + 1.40, zf0, zf1)
            yield "plaster", block(x - 0.85, x + 0.85, y0 + 1.40, y0 + 2.30, zf0, zf1)
            # Sloped tiled hood
            steps = 5
            for j in range(steps):
                t0, t1 = j / steps, (j + 1) / steps
                za = z_out + (z_wall - z_out) * t0
                zb = z_out + (z_wall - z_out) * t1
                ya = y0 + 2.28 + 0.52 * t0
                yb = y0 + 2.28 + 0.52 * t1
                yield "kawara", block(x - 1.25, x + 1.25, min(ya, yb), max(ya, yb) + 0.16, min(za, zb), max(za, zb))


def _floor_deck(a: float, b: float, y: float, cx: float = 0.0, cz: float = 0.0, stair_hole: bool = True):
    """Timber floor joists and planked deck leaving a clear stairwell opening."""
    # Main joists along Z
    n_joists = max(4, round(a * 1.4))
    for x in np.linspace(-a + 0.3, a - 0.3, n_joists):
        if stair_hole and abs(x) < 1.35:
            yield "joist", block(cx + x - 0.09, cx + x + 0.09, y - 0.34, y - 0.10, cz - b + 0.2, cz - 2.2)
            yield "joist", block(cx + x - 0.09, cx + x + 0.09, y - 0.34, y - 0.10, cz + 2.2, cz + b - 0.2)
        else:
            yield "joist", block(cx + x - 0.09, cx + x + 0.09, y - 0.34, y - 0.10, cz - b + 0.2, cz + b - 0.2)
    # Floor boards laid across X
    n_boards = max(6, round(b * 2.2))
    zs = np.linspace(-b + 0.15, b - 0.15, n_boards + 1)
    for z0, z1 in zip(zs[:-1], zs[1:]):
        if stair_hole and -2.15 < 0.5 * (z0 + z1) < 2.15:
            yield "board", block(cx - a + 0.15, cx - 1.35, y - 0.10, y, cz + z0, cz + z1)
            yield "board", block(cx + 1.35, cx + a - 0.15, y - 0.10, y, cz + z0, cz + z1)
        else:
            yield "board", block(cx - a + 0.15, cx + a - 0.15, y - 0.10, y, cz + z0, cz + z1)


def _switchback_stair(y0: float, y1: float, sign: int, cx: float = 0.0, cz: float = 0.0):
    """Steep castle timber stair flight with notched stringers."""
    steps = max(8, round((y1 - y0) / 0.22))
    dy = (y1 - y0) / steps
    dz = 3.8 / steps
    x_c = cx + 0.65 * sign
    for i in range(steps):
        zc = cz + sign * (-1.9 + (i + 0.5) * dz)
        yield "tread", block(x_c - 0.55, x_c + 0.55, y0 + i * dy + 0.08, y0 + (i + 1) * dy, zc - dz * 0.52, zc + dz * 0.52)
    for sx in (-0.48, 0.48):
        prof = [(-1.9, 0.0)]
        for i in range(steps):
            prof.append((-1.9 + i * dz, i * dy + 0.08))
            prof.append((-1.9 + (i + 1) * dz, i * dy + 0.08))
        prof.extend([(1.9, y1 - y0 - 0.15), (-1.65, 0.0)])
        m = extrude_profile(prof, 0.14)
        m.vertices[:] = m.vertices[:, [2, 1, 0]] * [-sign, 1.0, sign] + [x_c + sx, y0, cz]
        yield "string", ensure_outward(m)


def _dai_tenshu():
    """Five-tier, six-floor main keep (including hidden 3rd mezzanine floor)."""
    # Sweeping stone bastion
    yield from curved_ishigaki(
        a=10.5, b=8.8, y0=0.0, y1=7.2, courses=12, batter_max=3.8, power=2.2,
        gate_turn=0, gate_half=1.45, gate_courses=(4, 9),
    )
    # Stone approach stair into south cellar portal
    for i in range(14):
        z = -12.6 - (14 - i) * 0.34
        yield "approach", block(-1.6, 1.6, 0.0, 2.4 * (i + 1) / 14, z, z + 0.34)
    yield "threshold", block(-1.6, 1.6, 2.2, 2.5, -12.6, -8.2)

    # Four continuous great hinoki through-pillars (shinbashira)
    for sx in SIDES:
        for sz in SIDES:
            yield "shinbashira", block(sx * 2.6 - 0.32, sx * 2.6 + 0.32, 2.5, 28.8, sz * 1.8 - 0.32, sz * 1.8 + 0.32)

    # Cellar support posts
    for x in (-8.8, -4.4, 4.4, 8.8):
        for z in (-7.2, -3.2, 3.2, 7.2):
            yield "hashira", block(x - 0.22, x + 0.22, 2.5, 6.85, z - 0.22, z + 0.22)
    for z in (-7.2, -3.2, 3.2, 7.2):
        yield "sleeper", block(-9.2, 9.2, 6.85, 7.20, z - 0.22, z + 0.22)

    # 6 interior storeys inside 5 exterior roof stages:
    # (a, b, y0, h, is_hidden_mezzanine, roof_run, roof_rise)
    stages = [
        (9.6, 7.8, 7.2, 4.2, False, 3.4, 1.85),   # Floor 1 (Tier 1 roof)
        (8.3, 6.7, 11.4, 4.0, False, 3.8, 2.85),  # Floor 2 (Deep Tier 2 roof concealing Floor 3!)
        (7.1, 5.7, 15.4, 2.2, True, 0.0, 0.0),    # Floor 3 — HIDDEN MEZZANINE (blind samurai chamber)
        (6.8, 5.4, 17.6, 3.8, False, 3.2, 1.75),  # Floor 4 (Tier 3 roof)
        (5.6, 4.5, 21.4, 3.6, False, 2.9, 1.65),  # Floor 5 (Tier 4 roof)
        (4.5, 3.6, 25.0, 3.8, False, 2.6, 1.50),  # Floor 6 (Tier 5 watchtower + irimoya crown)
    ]

    for idx, (a, b, y0, h, hidden, run, rise) in enumerate(stages):
        y1 = y0 + h
        yield from _floor_deck(a, b, y0, stair_hole=(idx < 5))
        if idx > 0:
            prev_y0 = stages[idx - 1][2]
            yield from _switchback_stair(prev_y0, y0, 1 if idx % 2 == 0 else -1)

        # Structural timber frame: wedged through-tenon bents + perimeter girders
        z_lines = (-b, -b * 0.36, b * 0.36, b)
        for z in z_lines:
            yield from wedged_nuki_bent(
                a, z, y0, y1 - 0.40, post_w=0.36, depth=0.36,
                rise=0.32 if not hidden else 0.24, tongue=0.18,
                seat_drop=0.62 if not hidden else 0.42,
            )
            # Use authentic keyed stepped kanawa-tsugi scarf joints on main exterior perimeter beams!
            if abs(abs(z) - b) < 1e-6 and idx in (0, 1, 3):
                yield from kanawa_tsugi(0.0, y1 - 0.40, z, a + 0.25, axis="x", width=0.38, height=0.40)
            else:
                yield "keta", block(-a - 0.20, a + 0.20, y1 - 0.40, y1, z - 0.19, z + 0.19)

        # Cross tie girders along Z
        for sx in SIDES:
            yield "keta", block(sx * a - 0.19, sx * a + 0.19, y1 - 0.40, y1, -b - 0.20, b + 0.20)

        if hidden:
            # Blind dark timber sheathing inside the sweeping roof cavity
            for turn in range(4):
                half, depth = (a, b) if turn % 2 == 0 else (b, a)
                m = block(-half, half, y0, y1, -depth - 0.08, -depth + 0.08)
                for _ in range(turn):
                    m.vertices[:, [0, 2]] = m.vertices[:, [2, 0]] * [-1.0, 1.0]
                yield "dark_wood", ensure_outward(m)
            continue

        # Black-wainscoted & white-plaster exterior walls
        yield from _black_white_wall_band(
            a, b, y0, h - 0.40,
            wainscot_frac=0.48 if idx < 4 else 0.36,
            include_chutes=(idx == 0),
        )
        if idx == 0:
            yield from _stone_drop_chutes(y0 + 0.2, b)

        # Exposed tokyo eaves bracketry along all four elevations
        for s in SIDES:
            for x in np.linspace(-a + 0.8, a - 0.8, max(5, round(a * 0.9))):
                yield from tokyo_bracket(x, y1, s * b, s, scale=0.88, axis="z")
            for z in np.linspace(-b + 0.8, b - 0.8, max(4, round(b * 0.85))):
                yield from tokyo_bracket(s * a, y1, z, s, scale=0.88, axis="x")

        # Sweeping sori curved hip roof skirt
        eave_y = y1 + 0.48
        yield from sori_roof(
            a + 2.25, b + 2.25, run=run, rise=rise, y=eave_y,
            rows=7 if idx < 5 else 6, corner_lift=0.68 if idx < 5 else 0.78,
            tile_density=3.6,
        )

        # Iconic Matsumoto ornamental gables (chidori-hafu & karahafu)
        if idx == 0:
            yield from chidori_hafu(0.0, eave_y + 0.35, -b - 2.20, half_w=3.6, rise=2.35, depth=3.0, side=-1, axis="z")
            yield from chidori_hafu(0.0, eave_y + 0.35, b + 2.20, half_w=3.6, rise=2.35, depth=3.0, side=1, axis="z")
        elif idx == 1:
            yield from karahafu_gable(0.0, eave_y + 0.55, -b - 2.20, half_w=3.4, rise=2.15, depth=3.2, side=-1, axis="z")
            yield from chidori_hafu(a + 2.20, eave_y + 0.45, 0.0, half_w=2.8, rise=1.95, depth=2.6, side=1, axis="x")
            yield from chidori_hafu(-a - 2.20, eave_y + 0.45, 0.0, half_w=2.8, rise=1.95, depth=2.6, side=-1, axis="x")
        elif idx == 3:
            yield from chidori_hafu(0.0, eave_y + 0.30, -b - 2.20, half_w=2.6, rise=1.80, depth=2.4, side=-1, axis="z")

    # Top-tier watchtower Irimoya crown, interior king truss, and twin golden Shachihoko
    top_eave = 28.8 + 0.48 + 1.50
    yield "crown", block(-4.2, 4.2, 28.8, 29.35, -0.30, 0.30)
    for sx in SIDES:
        yield "king", block(sx * 2.6 - 0.24, sx * 2.6 + 0.24, 29.35, top_eave + 3.0, -0.24, 0.24)
    yield "spine", block(-4.2, 4.2, top_eave + 2.90, top_eave + 3.25, -0.24, 0.24)

    yield from irimoya_upper_gable(half_x=4.15, half_z=3.25, y_base=top_eave, rise=3.25)
    ridge_top = top_eave + 3.25 + 0.82
    for sx in SIDES:
        yield from shachihoko(sx * 4.55, ridge_top, 0.0, facing=sx, scale=1.18)


def _inui_ko_tenshu_and_link():
    """North-west minor 3-tier keep (Inui-ko-tenshu) linked via covered Watari-yagura."""
    # Watari-yagura connecting gallery spanning x in [-16.0, -10.2], cz = 1.5
    wx, wz = -13.1, 1.5
    wa, wb = 3.1, 3.0
    yield from curved_ishigaki(a=wa + 0.3, b=wb + 0.3, y0=0.0, y1=7.2, courses=12, batter_max=2.8, cx=wx, cz=wz)
    for lvl in range(2):
        y0 = 7.2 + lvl * 3.8
        h = 3.8
        yield from _floor_deck(wa, wb, y0, cx=wx, cz=wz, stair_hole=False)
        for z in (wz - wb, wz, wz + wb):
            yield from wedged_nuki_bent(wa, z, y0, y0 + h - 0.36, cx=wx, post_w=0.30, depth=0.30, rise=0.26, tongue=0.14)
            yield "keta", block(wx - wa - 0.15, wx + wa + 0.15, y0 + h - 0.36, y0 + h, z - 0.16, z + 0.16)
        yield from _black_white_wall_band(wa, wb, y0, h - 0.36, cx=wx, cz=wz, open_sides=(1, 3))
    # Gabled tiled link roof
    yield from irimoya_upper_gable(half_x=wa + 0.6, half_z=wb + 1.4, y_base=14.95, rise=2.35, cx=wx, cz=wz)

    # Inui-ko-tenshu minor 3-tier keep at cx = -21.2, cz = 1.5
    ix, iz = -21.2, 1.5
    yield from curved_ishigaki(a=5.6, b=5.4, y0=0.0, y1=7.2, courses=12, batter_max=3.2, cx=ix, cz=iz)
    for sx in SIDES:
        yield "shinbashira", block(ix + sx * 1.5 - 0.25, ix + sx * 1.5 + 0.25, 2.5, 18.8, iz - 0.25, iz + 0.25)

    minor_tiers = [
        (5.2, 5.0, 7.2, 4.0, 2.5, 1.55),
        (4.3, 4.1, 11.2, 3.8, 2.2, 1.45),
        (3.4, 3.2, 15.0, 3.6, 2.0, 1.35),
    ]
    for k, (a, b, y0, h, run, rise) in enumerate(minor_tiers):
        y1 = y0 + h
        yield from _floor_deck(a, b, y0, cx=ix, cz=iz, stair_hole=(k < 2))
        for z in (iz - b, iz, iz + b):
            yield from wedged_nuki_bent(a, z, y0, y1 - 0.36, cx=ix, post_w=0.32, depth=0.32, rise=0.28, tongue=0.16)
            yield "keta", block(ix - a - 0.15, ix + a + 0.15, y1 - 0.36, y1, z - 0.16, z + 0.16)
        yield from _black_white_wall_band(a, b, y0, h - 0.36, cx=ix, cz=iz)
        for s in SIDES:
            for x in np.linspace(ix - a + 0.7, ix + a - 0.7, 5):
                yield from tokyo_bracket(x, y1, iz + s * b, s, scale=0.78, axis="z")
        yield from sori_roof(a + 1.85, b + 1.85, run=run, rise=rise, y=y1 + 0.40, rows=6, corner_lift=0.58, tile_density=3.5, cx=ix, cz=iz)
        if k == 0:
            yield from chidori_hafu(ix, y1 + 0.70, iz - b - 1.80, half_w=2.4, rise=1.65, depth=2.2, side=-1, axis="z")
    top_y = 18.6 + 0.40 + 1.35
    yield from irimoya_upper_gable(half_x=3.25, half_z=3.05, y_base=top_y, rise=2.65, cx=ix, cz=iz)
    for sx in SIDES:
        yield from shachihoko(ix + sx * 3.55, top_y + 2.65 + 0.82, iz, facing=sx, scale=0.92)


def _tatsumi_and_tsukimi_yagura():
    """East Tatsumi-tsukeyagura wing + iconic vermilion-railed Tsukimi-yagura overhanging the moat."""
    # Tatsumi-tsukeyagura two-storey east wing (cx = 13.8, cz = -1.2)
    tx, tz = 13.8, -1.2
    ta, tb = 3.8, 4.4
    yield from curved_ishigaki(a=ta + 0.3, b=tb + 0.3, y0=0.0, y1=7.2, courses=12, batter_max=2.8, cx=tx, cz=tz)
    for lvl in range(2):
        y0 = 7.2 + lvl * 3.8
        h = 3.8
        yield from _floor_deck(ta, tb, y0, cx=tx, cz=tz, stair_hole=False)
        for z in (tz - tb, tz, tz + tb):
            yield from wedged_nuki_bent(ta, z, y0, y0 + h - 0.36, cx=tx, post_w=0.30, depth=0.30, rise=0.26, tongue=0.14)
            yield "keta", block(tx - ta - 0.15, tx + ta + 0.15, y0 + h - 0.36, y0 + h, z - 0.16, z + 0.16)
        yield from _black_white_wall_band(ta, tb, y0, h - 0.36, cx=tx, cz=tz, open_sides=(3,) if lvl == 0 else ())
    yield from sori_roof(ta + 1.8, tb + 1.8, run=2.6, rise=1.65, y=15.05, rows=6, corner_lift=0.52, tile_density=3.4, cx=tx, cz=tz)
    yield from irimoya_upper_gable(half_x=ta - 0.7, half_z=tb - 0.7, y_base=16.70, rise=2.10, cx=tx, cz=tz)

    # Tsukimi-yagura Moon-Viewing Pavilion (cx = 21.4, cz = -2.6) overhanging the moat!
    mx, mz = 21.4, -2.6
    ma, mb = 4.2, 3.8
    # Stone piers rising straight out of the moat + heavy hinoki cantilever stilts & cross braces
    for sx in (-3.6, 0.0, 3.6):
        for sz in (-3.2, 0.0, 3.2):
            yield "ishi", block(mx + sx - 0.65, mx + sx + 0.65, -0.35, 2.2, mz + sz - 0.65, mz + sz + 0.65)
            yield "stilt", block(mx + sx - 0.24, mx + sx + 0.24, 2.2, 6.75, mz + sz - 0.24, mz + sz + 0.24)
    for y_b in (3.4, 5.2):
        for sx in (-3.6, 0.0, 3.6):
            yield "brace", block(mx + sx - 0.14, mx + sx + 0.14, y_b, y_b + 0.26, mz - 3.4, mz + 3.4)
        for sz in (-3.2, 0.0, 3.2):
            yield "brace", block(mx - 3.8, mx + 3.8, y_b + 0.26, y_b + 0.52, mz + sz - 0.14, mz + sz + 0.14)
    # Heavy overhanging floor sleepers & plank deck
    for sx in (-3.6, -1.8, 0.0, 1.8, 3.6):
        yield "sleeper", block(mx + sx - 0.22, mx + sx + 0.22, 6.75, 7.12, mz - mb - 0.65, mz + mb + 0.65)
    yield from _floor_deck(ma + 0.55, mb + 0.55, 7.25, cx=mx, cz=mz, stair_hole=False)

    # Signature open-air vermilion-lacquered koran balustrades on South, East, and North faces!
    yield from balustrade_run(mx - ma - 0.45, mz - mb - 0.45, mx + ma + 0.45, mz - mb - 0.45, 7.25, height=1.08)
    yield from balustrade_run(mx + ma + 0.45, mz - mb - 0.45, mx + ma + 0.45, mz + mb + 0.45, 7.25, height=1.08)
    yield from balustrade_run(mx - ma - 0.45, mz + mb + 0.45, mx + ma + 0.45, mz + mb + 0.45, 7.25, height=1.08)

    # Open colonnade (no lower walls on 3 moon-viewing sides!) with high vermilion-trimmed lintels & kanawa splice
    for z in (mz - mb + 0.3, mz, mz + mb - 0.3):
        yield from wedged_nuki_bent(ma - 0.3, z, 7.25, 11.0, cx=mx, post_w=0.30, depth=0.30, rise=0.28, tongue=0.14)
    yield from kanawa_tsugi(mx, 11.0, mz - mb + 0.3, ma, axis="x", width=0.34, height=0.38)
    yield "keta", block(mx - ma, mx + ma, 11.0, 11.38, mz + mb - 0.46, mz + mb - 0.14)
    for sx in SIDES:
        yield "keta", block(mx + sx * (ma - 0.3) - 0.16, mx + sx * (ma - 0.3) + 0.16, 11.0, 11.38, mz - mb, mz + mb)
        for z in np.linspace(mz - mb + 0.6, mz + mb - 0.6, 5):
            yield from tokyo_bracket(mx + sx * (ma - 0.3), 11.38, z, sx, scale=0.80, axis="x")
    for s in SIDES:
        for x in np.linspace(mx - ma + 0.7, mx + ma - 0.7, 5):
            yield from tokyo_bracket(x, 11.38, mz + s * (mb - 0.3), s, scale=0.80, axis="z")

    # Sweeping moon-viewing hip roof + graceful karahafu facing the moat
    yield from sori_roof(ma + 2.1, mb + 2.1, run=3.4, rise=2.35, y=11.80, rows=7, corner_lift=0.68, tile_density=3.6, cx=mx, cz=mz)
    yield from irimoya_upper_gable(half_x=2.8, half_z=2.5, y_base=14.15, rise=2.15, cx=mx, cz=mz)
    yield from karahafu_gable(mx, 12.15, mz - mb - 2.05, half_w=2.5, rise=1.55, depth=2.3, side=-1, axis="z")
    for sx in SIDES:
        yield from shachihoko(mx + sx * 3.15, 14.15 + 2.15 + 0.82, mz, facing=sx, scale=0.72)


def _moat_and_embankment():
    """Tranquil dark castle moat surrounding the ishigaki bastions + outer stone embankment."""
    yield "water", block(-35.0, 34.0, -0.45, -0.02, -22.0, 18.0)
    # Stone quays framing the moat perimeter
    yield "flagstone", block(-36.5, 35.5, -0.45, 0.85, -24.0, -22.0)
    yield "flagstone", block(-36.5, 35.5, -0.45, 0.85, 18.0, 20.0)
    yield "flagstone", block(-36.5, -35.0, -0.45, 0.85, -22.0, 18.0)
    yield "flagstone", block(34.0, 35.5, -0.45, 0.85, -22.0, 18.0)
    # Vermilion-railed timber causeway bridge crossing the south moat to the main keep portal
    for x in (-1.65, 1.65):
        yield "sleeper", block(x - 0.16, x + 0.16, 0.0, 0.35, -22.2, -16.8)
        for z in (-21.0, -19.0, -17.2):
            yield "stilt", block(x - 0.18, x + 0.18, -0.45, 0.0, z - 0.18, z + 0.18)
    for i in range(22):
        z = -22.2 + i * 0.25
        yield "walk", block(-1.85, 1.85, 0.35, 0.48, z, z + 0.24)
    yield from balustrade_run(-1.75, -22.0, -1.75, -17.0, 0.48, height=0.95)
    yield from balustrade_run(1.75, -22.0, 1.75, -17.0, 0.48, height=0.95)


def members():
    """Yield all watertight solid members of Matsumoto Crow Castle (Karasu-jo)."""
    yield from _moat_and_embankment()
    yield from _dai_tenshu()
    yield from _inui_ko_tenshu_and_link()
    yield from _tatsumi_and_tsukimi_yagura()
