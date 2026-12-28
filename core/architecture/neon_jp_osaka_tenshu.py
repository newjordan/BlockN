"""Osaka Castle Golden-Tiger Keep (Osaka-jo, Toyotomi/Tokugawa grand synthesis):
monumental megalithic granite ramparts rising from a broad moat, four soaring pure-white
shikkui tiers with emerald-patina copper roofs and gilded karahafu/chidori-hafu gables,
crowned by Toyotomi Hideyoshi's dazzling jet-black lacquer & gold-leaf tiger-frieze
top watchtower, golden veranda gallery, and colossal golden shachihoko finials.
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
    irimoya_upper_gable,
    karahafu_gable,
    shachihoko,
    sori_roof,
    tokyo_bracket,
    wedged_nuki_bent,
)

# Reference Castle Double-Pinned Corner Eaves Plate (Sumi-keta) & Corner Post Joint station!
SUMI_KETA_STATION = (8.8, 16.05, -7.4)


def sumi_keta_corner_joint(
    cx: float,
    y_plate: float,
    cz: float,
    arm_len: float = 2.0,
    w: float = 0.36,
    h: float = 0.42,
):
    """Authentic Osaka Castle corner eaves beam crossing (Sumi-keta) locked over a corner post!

    Lower X eaves beam (`kanawa_a`) and upper Z eaves beam (`kanawa_b`) half-lap cleanly at
    90 degrees over the corner column (`hashira`), locked against typhoon uplift by a vertical
    hardwood corner dowel (`shachi_sen`) AND a diagonal 45-degree corner tension brace (`kusabi`)!
    """
    hw = w / 2.0
    hh = h / 2.0
    # Corner column stub supporting the corner lap
    yield "hashira", block(cx - hw, cx + hw, y_plate - 1.20, y_plate, cz - hw, cz + hw)
    # Lower half-lap eaves girder running along X (cx - arm_len .. cx + hw + 0.28)
    yield "kanawa_a", block(cx - arm_len, cx + hw + 0.28, y_plate, y_plate + hh, cz - hw, cz + hw)
    # Upper half-lap eaves girder running along Z (cz - hw - 0.28 .. cz + arm_len)
    yield "kanawa_b", block(cx - hw, cx + hw, y_plate + hh, y_plate + h, cz - hw - 0.28, cz + arm_len)
    # Vertical locking dowel piercing both half-lapped girders straight down into the corner column!
    yield "shachi_sen", block(cx - 0.06, cx + 0.06, y_plate - 0.20, y_plate + h + 0.18, cz - 0.06, cz + 0.06)
    # Diagonal 45-degree corner tie-brace (hiuchi-bari) locking the 90-degree square corner against racking!
    from .neon_jp_kigumi import extrude_xy
    # Build diagonal beam in XZ plan extruded vertically across [y_plate + 0.06, y_plate + h - 0.06]
    p0 = (cx - 1.35, cz + 0.18)
    p1 = (cx - 0.18, cz + 1.35)
    dx, dz = p1[0] - p0[0], p1[1] - p0[1]
    L = (dx * dx + dz * dz) ** 0.5
    nx, nz = -dz / L * 0.11, dx / L * 0.11
    pts_plan = [(p0[0] - nx, p0[1] - nz), (p0[0] + nx, p0[1] + nz), (p1[0] + nx, p1[1] + nz), (p1[0] - nx, p1[1] - nz)]
    m_diag = extrude_xy(pts_plan, y_plate + 0.06, y_plate + h - 0.06)
    v = m_diag.vertices.copy()
    m_diag.vertices = np.column_stack((v[:, 0], v[:, 2], v[:, 1]))
    yield "kusabi", ensure_outward(m_diag)


def _megalithic_ramparts_and_moat():
    """Broad castle moat, monumental battered granite ramparts (11.8 m tall!), & famous megalithic Takoishi boulders!"""
    # Wide tranquil castle moat surrounding the keep bastion
    yield "water", block(-26.0, 26.0, -0.55, 0.0, -25.0, 22.0)
    # Stone outer moat quay coping
    yield "flagstone", block(-27.5, 27.5, -0.55, 0.85, -26.5, -24.8)
    yield "flagstone", block(-27.5, 27.5, -0.55, 0.85, 21.8, 23.5)

    # Colossal battered Osaka Castle granite bastion (y = 0..11.8, a = 11.4, b = 9.8, batter_max = 4.8!)
    yield from curved_ishigaki(
        a=11.4, b=9.8, y0=0.0, y1=11.8, courses=16, batter_max=4.8, power=2.5,
        gate_turn=0, gate_half=1.8, gate_courses=(4, 10),
    )
    # Famous Megalithic Takoishi ("Octopus Stone") & Higoishi giant granite blocks flanking the south portal!
    for sx in (-4.4, 4.4):
        yield "sangi", block(sx - 1.9, sx + 1.9, 1.8, 5.2, -13.6, -12.1)
    # Grand stone bridge & fortified approach steps crossing the south moat right to the portal!
    yield "flagstone", block(-2.4, 2.4, 0.0, 1.05, -25.0, -16.8)
    yield from balustrade_run(-2.3, -24.8, -2.3, -16.8, 1.05, height=0.95, role_rail="sangi", role_cap="dark_wood", role_giboshi="gold")
    yield from balustrade_run(2.3, -24.8, 2.3, -16.8, 1.05, height=0.95, role_rail="sangi", role_cap="dark_wood", role_giboshi="gold")
    for i in range(14):
        z0 = -16.8 + i * 0.34
        yield "approach", block(-1.8, 1.8, 0.0, 1.05 + 2.6 * (i + 1) / 14, z0, z0 + 0.34)
    # Lower defensive flanking stone turret wing (Tamon-yagura gatehouse) on the west flank (-X)!
    yield from curved_ishigaki(a=4.2, b=4.0, y0=0.0, y1=8.2, courses=12, batter_max=3.2, power=2.4, cx=-17.2, cz=-2.5)
    yield "white_lacquer", block(-21.0, -13.4, 8.2, 11.6, -6.0, 1.0)
    yield from sori_roof(5.4, 5.2, run=2.6, rise=1.65, y=11.75, rows=6, corner_lift=0.45, tile_density=3.2,
                         cx=-17.2, cz=-2.5, role_tile="copper", role_roll="kawara_roll", role_fascia="gold")
    yield from irimoya_upper_gable(half_x=3.0, half_z=2.8, y_base=13.40, rise=1.85, cx=-17.2, cz=-2.5,
                                   role_roof="copper", role_gable="white_lacquer", role_barge="black", role_ridge="black", role_gegyo="gold")


def _osaka_wall_tier(a: float, b: float, y0: float, h: float, is_black_gold_top: bool = False):
    """Tiers 1-4: pure-white shikkui with golden frieze trim; Tier 5: dazzling black urushi lacquer with golden tiger/crane panels!"""
    for turn in range(4):
        half, depth = (a, b) if turn % 2 == 0 else (b, a)
        n_b = max(3, round(half / 1.5))
        edges = np.linspace(-half + 0.18, half - 0.18, n_b + 1)

        def emit(role, u0, u1, lo, hi, thick=0.18, z_off=0.0):
            m = block(u0, u1, lo, hi, -depth - thick / 2 + z_off, -depth + thick / 2 + z_off)
            for _ in range(turn):
                m.vertices[:, [0, 2]] = m.vertices[:, [2, 0]] * [-1.0, 1.0]
            return role, ensure_outward(m)

        for i in range(n_b):
            l, r = float(edges[i]), float(edges[i + 1])
            c = 0.5 * (l + r)
            if is_black_gold_top:
                # Iconic Toyotomi Hideyoshi jet-black lacquer top storey gleaming with gilded tiger & crane relief panels!
                yield emit("black", l, r, y0, y0 + h, thick=0.20)
                yield emit("gold", l + 0.18, r - 0.18, y0 + 0.65, y0 + h - 0.65, thick=0.08, z_off=-0.12)
                yield emit("gold", l, r, y0 + h - 0.28, y0 + h - 0.08, thick=0.24)
            else:
                ww = min(0.66, (r - l) * 0.34)
                wy0, wy1 = y0 + h * 0.36, y0 + h * 0.78
                yield emit("white_lacquer", l, r, y0, wy0, thick=0.20)
                yield emit("white_lacquer", l, c - ww, wy0, wy1, thick=0.20)
                yield emit("white_lacquer", c + ww, r, wy0, wy1, thick=0.20)
                yield emit("white_lacquer", l, r, wy1, y0 + h, thick=0.20)
                yield emit("gold", c - ww - 0.08, c + ww + 0.08, wy0 - 0.09, wy0, thick=0.28)
                yield emit("gold", c - ww - 0.08, c + ww + 0.08, wy1, wy1 + 0.09, thick=0.28)
                for mx in np.linspace(c - ww + 0.06, c + ww - 0.06, 5):
                    yield emit("renji", mx - 0.036, mx + 0.036, wy0, wy1, thick=0.16)


def _osaka_five_tier_keep():
    """Soaring 5-tier Osaka Keep with emerald-patina copper roofs, gilded gables, & black-and-gold tiger watchtower!"""
    # Four continuous interior shinbashira masts rising from ramparts to watchtower crown
    for sx in SIDES:
        for sz in SIDES:
            yield "shinbashira", block(sx * 2.5 - 0.32, sx * 2.5 + 0.32, 6.0, 32.8, sz * 1.9 - 0.32, sz * 1.9 + 0.32)

    # 5 Grand Receding Stages (Tiers 1-4 radiant white plaster + copper-green roofs; Tier 5 jet-black & gold tiger tower!)
    stages = [
        (10.0, 8.4, 11.8, 4.4, 3.6, 2.05, False),
        (8.8, 7.4, 16.2, 4.2, 3.4, 1.95, False),
        (7.5, 6.3, 20.4, 4.0, 3.2, 1.85, False),
        (6.3, 5.3, 24.4, 3.9, 3.0, 1.75, False),
        (5.2, 4.4, 28.3, 4.5, 2.9, 1.85, True),   # Iconic Black-and-Gold Tiger Watchtower!
    ]

    # Embed our explicit verified sumi_keta_corner_joint at Tier-1/2 SE corner (8.8, 16.05, -7.4)!
    yield from sumi_keta_corner_joint(SUMI_KETA_STATION[0], SUMI_KETA_STATION[1], SUMI_KETA_STATION[2])

    for k, (a, b, y0, h, run, rise, is_top) in enumerate(stages):
        y1 = y0 + h
        # Timber floor joists & deck
        for x in np.linspace(-a + 0.4, a - 0.4, max(5, round(a * 1.1))):
            yield "joist", block(float(x) - 0.09, float(x) + 0.09, y0 - 0.32, y0 - 0.10, -b + 0.2, b - 0.2)
        yield "board", block(-a, a, y0 - 0.10, y0, -b, b)

        for z in (-b, -b * 0.35, b * 0.35, b):
            yield from wedged_nuki_bent(a, z, y0, y1 - 0.38, post_w=0.34, depth=0.34, rise=0.30, tongue=0.16)
            yield "keta", block(-a - 0.18, a + 0.18, y1 - 0.38, y1, z - 0.18, z + 0.18)

        yield from _osaka_wall_tier(a, b, y0, h - 0.38, is_black_gold_top=is_top)

        if is_top:
            # Iconic Golden-Railed Open Observation Veranda wrapping the black-and-gold tiger watchtower!
            ba, bb = a + 1.15, b + 1.15
            yield "black", block(-ba, ba, y0 - 0.12, y0 + 0.08, -bb, bb)
            yield from balustrade_run(-ba + 0.08, -bb + 0.08, ba - 0.08, -bb + 0.08, y0 + 0.08, height=1.02, role_rail="gold", role_cap="black", role_giboshi="gold")
            yield from balustrade_run(-ba + 0.08, bb - 0.08, ba - 0.08, bb - 0.08, y0 + 0.08, height=1.02, role_rail="gold", role_cap="black", role_giboshi="gold")
            yield from balustrade_run(-ba + 0.08, -bb + 0.08, -ba + 0.08, bb - 0.08, y0 + 0.08, height=1.02, role_rail="gold", role_cap="black", role_giboshi="gold")
            yield from balustrade_run(ba - 0.08, -bb + 0.08, ba - 0.08, bb - 0.08, y0 + 0.08, height=1.02, role_rail="gold", role_cap="black", role_giboshi="gold")

        # Gilded eaves brackets
        for s in SIDES:
            for x in np.linspace(-a + 0.8, a - 0.8, max(5, round(a * 0.85))):
                yield from tokyo_bracket(float(x), y1, s * b, s, scale=0.84, axis="z",
                                         role_masu="gold" if is_top else "masu",
                                         role_hijiki="black" if is_top else "hijiki")

        # Sweeping Emerald-Patina Copper Roofs (Osaka Castle's signature green-copper sheen!) trimmed in gold!
        eave_y = y1 + 0.45
        yield from sori_roof(
            a + 2.4, b + 2.4, run=run, rise=rise, y=eave_y,
            rows=7 if k < 4 else 6, corner_lift=0.82, tile_density=3.4,
            role_tile="copper", role_roll="kawara_roll", role_rafter="taruki", role_fascia="gold",
        )

        # Opulent Gilded Chidori-hafu & Karahafu Gables on all four lower tiers!
        if k == 0:
            yield from chidori_hafu(0.0, eave_y + 0.35, -b - 2.35, half_w=4.8, rise=3.05, depth=3.5, side=-1, axis="z",
                                    role_gable="gold", role_barge="black", role_cap="copper", role_gegyo="gold")
            yield from chidori_hafu(0.0, eave_y + 0.35, b + 2.35, half_w=4.8, rise=3.05, depth=3.5, side=1, axis="z",
                                    role_gable="gold", role_barge="black", role_cap="copper", role_gegyo="gold")
        elif k == 1:
            yield from karahafu_gable(0.0, eave_y + 0.40, -b - 2.35, half_w=4.0, rise=2.55, depth=3.2, side=-1, axis="z",
                                      role_gable="gold", role_barge="black", role_cap="copper", role_gegyo="gold")
            yield from chidori_hafu(a + 2.35, eave_y + 0.35, 0.0, half_w=3.2, rise=2.25, depth=2.8, side=1, axis="x",
                                    role_gable="gold", role_barge="black", role_cap="copper", role_gegyo="gold")
            yield from chidori_hafu(-a - 2.35, eave_y + 0.35, 0.0, half_w=3.2, rise=2.25, depth=2.8, side=-1, axis="x",
                                    role_gable="gold", role_barge="black", role_cap="copper", role_gegyo="gold")
        elif k == 2:
            yield from chidori_hafu(0.0, eave_y + 0.30, -b - 2.35, half_w=3.4, rise=2.25, depth=2.8, side=-1, axis="z",
                                    role_gable="gold", role_barge="black", role_cap="copper", role_gegyo="gold")
        elif k == 3:
            yield from karahafu_gable(0.0, eave_y + 0.30, -b - 2.35, half_w=2.9, rise=1.95, depth=2.6, side=-1, axis="z",
                                      role_gable="gold", role_barge="black", role_cap="copper", role_gegyo="gold")

    # Soaring Emerald-Copper Irimoya Crown & Colossal Golden Shachihoko Finials!
    crown_y = 32.8 + 0.45 + 1.85
    yield from irimoya_upper_gable(
        half_x=4.8, half_z=3.8, y_base=crown_y, rise=3.85,
        role_roof="copper", role_gable="gold", role_barge="black", role_ridge="black", role_gegyo="gold",
    )
    ridge_top = crown_y + 3.85 + 0.82
    yield "gold", block(-5.4, 5.4, ridge_top - 0.14, ridge_top + 0.08, -0.36, 0.36)
    for sx in SIDES:
        yield from shachihoko(sx * 5.2, ridge_top, 0.0, facing=sx, scale=1.35, role="gold")


def members():
    """Yield all watertight solid members of Osaka Castle Golden-Tiger Keep (Osaka-jo)."""
    yield from _megalithic_ramparts_and_moat()
    yield from _osaka_five_tier_keep()
