"""Kiyomizu-dera Butai Cliffside Timber Stage & Main Hall (Hondo, Kyoto): nail-free
kakezukuri cliff-truss scaffold descending a steep terraced mountain slope, carrying
the cantilevered wooden panoramic stage, flanking wing porches, inner sanctuary shrine,
and colossal sweeping hiwadabuki cypress-bark irimoya roof above Otowa Valley.
"""
from __future__ import annotations

import numpy as np

from core.architectural_geometry import extrude_profile
from .neon_jp_kigumi import (
    SIDES,
    balustrade_run,
    block,
    cylinder_y,
    ensure_outward,
    irimoya_upper_gable,
    mitesaki_bracket,
    sori_roof,
    taper_cylinder_y,
    tokyo_bracket,
)
from .kigumi import _U, _V

# Reference Kakezukuri 3-axis cross-pierced cliff-pillar joint for tests & Panel 04 closeup
KAKEZUKURI_STATION = (7.2, 8.0, -10.8)


def kakezukuri_cross_joint(
    cx: float,
    y_x: float,
    cz: float,
    y_foot: float,
    y_head: float,
    span_x: float = 3.2,
    span_z: float = 3.2,
    post_w: float = 0.56,
    tie_h: float = 0.34,
    tie_t: float = 0.20,
    z_offset_y: float = 0.44,
):
    """Authentic nail-free Kakezukuri 3-axis cross-pierced cliff-pillar joint (shihou-nuki).

    A stout vertical zelkova pillar (`hashira`) is built around two orthogonal through-mortises
    stacked vertically (`y_x` for the X-axis tie `kanawa_a`, and `y_x + z_offset_y` for the
    Z-axis tie `kanawa_b`), each locked tightly inside its mortise by a tapered hardwood `kusabi`
    wedge above the tenon! Every piece is a strictly watertight solid (`is_volume == True`).
    """
    hw = post_w / 2.0
    ht = tie_t / 2.0
    y_z = y_x + z_offset_y
    wedge_h = 0.09
    slot_h = tie_h + wedge_h

    # Build the pierced vertical column out of watertight laminar segments around both orthogonal mortises:
    # 1) Solid lower shaft below y_x
    if y_x > y_foot + 0.02:
        yield "hashira", block(cx - hw, cx + hw, y_foot, y_x, cz - hw, cz + hw)
    # 2) X-mortise zone (y_x .. y_x + slot_h): front & back cheek blocks leaving clear X-channel in Z in [-ht, ht]
    yield "hashira", block(cx - hw, cx + hw, y_x, y_x + slot_h, cz - hw, cz - ht)
    yield "hashira", block(cx - hw, cx + hw, y_x, y_x + slot_h, cz + ht, cz + hw)
    # 3) Solid collar block between X-mortise top and Z-mortise bottom
    if y_z > y_x + slot_h + 0.01:
        yield "hashira", block(cx - hw, cx + hw, y_x + slot_h, y_z, cz - hw, cz + hw)
    # 4) Z-mortise zone (y_z .. y_z + slot_h): left & right cheek blocks leaving clear Z-channel in X in [-ht, ht]
    yield "hashira", block(cx - hw, cx - ht, y_z, y_z + slot_h, cz - hw, cz + hw)
    yield "hashira", block(cx + ht, cx + hw, y_z, y_z + slot_h, cz - hw, cz + hw)
    # 5) Solid upper shaft above Z-mortise to y_head
    if y_head > y_z + slot_h + 0.02:
        yield "hashira", block(cx - hw, cx + hw, y_z + slot_h, y_head, cz - hw, cz + hw)

    # X-axis penetrating nuki tie beam passing squarely through the lower mortise
    yield "kanawa_a", block(cx - span_x / 2, cx + span_x / 2, y_x, y_x + tie_h, cz - ht, cz + ht)
    # Tapered hardwood kusabi wedge driven above the X-tie inside the lower mortise
    wx = block(cx - hw - 0.10, cx + hw + 0.10, y_x + tie_h, y_x + slot_h, cz - ht + 0.01, cz + ht - 0.01)
    top_mask = _V == 1
    wx.vertices[top_mask, 1] = y_x + tie_h + wedge_h * (0.65 + 0.35 * _U[top_mask])
    yield "kusabi", ensure_outward(wx)

    # Z-axis penetrating nuki tie beam passing squarely through the upper mortise
    yield "kanawa_b", block(cx - ht, cx + ht, y_z, y_z + tie_h, cz - span_z / 2, cz + span_z / 2)
    # Tapered hardwood kusabi wedge driven above the Z-tie inside the upper mortise
    wz = block(cx - ht + 0.01, cx + ht - 0.01, y_z + tie_h, y_z + slot_h, cz - hw - 0.10, cz + hw + 0.10)
    top_mask_z = _V == 1
    # Taper along Z using _W
    from .kigumi import _W
    wz.vertices[top_mask_z, 1] = y_z + tie_h + wedge_h * (0.65 + 0.35 * _W[top_mask_z])
    yield "kusabi", ensure_outward(wz)


def _cliff_terrain_y(z: float) -> float:
    """Steep terraced Mount Otowa hillside profile: y=0 in valley (z <= -10), rising to y=12.6 at z >= 2.0."""
    if z <= -10.5:
        return 0.0
    if z >= 1.5:
        return 12.4
    t = (z + 10.5) / 12.0
    # Stepped natural terrace curve
    return 12.4 * (0.35 * t + 0.65 * t * t)


def _mountain_cliff_and_otowa_valley():
    """Terraced stone & mossy mountain cliffside plunging below the wooden stage to Otowa Valley."""
    # Valley floor & Otowa sacred stream pool below the towering stage
    yield "flagstone", block(-24.0, 24.0, -0.60, 0.0, -21.0, -10.0)
    yield "water", block(-15.0, 15.0, -0.55, -0.04, -19.5, -13.5)
    yield "ishi", block(-16.0, 16.0, -0.55, 0.45, -20.5, -19.5)

    # Stepped hillside rock terraces climbing from z = -10.5 (y = 0) up to z = 14.0 (y = 12.4)
    n_steps = 14
    zs = np.linspace(-10.5, 2.0, n_steps + 1)
    for i, (za, zb) in enumerate(zip(zs[:-1], zs[1:])):
        yh = _cliff_terrain_y(zb)
        yield "ishi", block(-24.0, 24.0, -0.50, yh, za, zb + 0.25)
        yield "moss", block(-23.8, 23.8, yh, yh + 0.22, za + 0.12, zb + 0.18)
    # High mountain plateau under the rear of the Main Hall (z in [2.0, 14.5])
    yield "ishi", block(-24.0, 24.0, -0.50, 12.4, 2.0, 14.5)
    yield "sangi", block(-19.0, 19.0, 12.4, 12.65, 2.0, 13.8)
    yield "moss", block(-23.8, -19.0, 12.4, 12.68, 2.0, 14.2)
    yield "moss", block(19.0, 23.8, 12.4, 12.68, 2.0, 14.2)

    # Stone retaining cliff wall buttresses framing the flanks
    for sx in SIDES:
        x0, x1 = (16.5, 23.8) if sx > 0 else (-23.8, -16.5)
        for i in range(6):
            z0 = -10.0 + i * 2.0
            yh = _cliff_terrain_y(z0 + 2.0) + 0.6
            yield "sangi", block(x0, x1, 0.0, yh, z0, z0 + 2.05)


def _kakezukuri_cliff_scaffold():
    """Iconic 13-metre nail-free zelkova lattice scaffold supporting Kiyomizu-dera's Butai stage."""
    y_stage = 12.60
    xs = np.linspace(-10.8, 10.8, 7)    # -10.8, -7.2, -3.6, 0.0, 3.6, 7.2, 10.8
    zs = np.linspace(-10.8, -0.8, 5)    # -10.8, -8.3, -5.8, -3.3, -0.8
    tie_levels = (2.4, 5.2, 8.0, 10.6)

    # Vertical towering keyaki pillars grounded on dressed stone plinths embedded in the hillside!
    for x in xs:
        for z in zs:
            y_ground = max(0.0, _cliff_terrain_y(z) - 0.15)
            # Dressed stone foundation pad (soseki)
            yield "sangi", block(x - 0.48, x + 0.48, max(-0.2, y_ground - 0.35), y_ground + 0.45, z - 0.48, z + 0.48)
            # Use the authentic 3-axis pierced Kakezukuri joint at the signature front-right mast!
            if abs(x - KAKEZUKURI_STATION[0]) < 0.05 and abs(z - KAKEZUKURI_STATION[2]) < 0.05:
                yield from kakezukuri_cross_joint(
                    x, KAKEZUKURI_STATION[1], z,
                    y_foot=y_ground + 0.45, y_head=y_stage - 0.55,
                    span_x=3.5, span_z=2.6, post_w=0.56, tie_h=0.34, tie_t=0.20, z_offset_y=0.44,
                )
            else:
                yield "hashira", cylinder_y(x, z, y_ground + 0.45, y_stage - 0.55, 0.28, sections=12)

    # Four horizontal interlocking nuki through-tie lattices (both X-ties & Z-ties + protruding kusabi wedges!)
    for yt in tie_levels:
        for z in zs:
            if yt > _cliff_terrain_y(z) + 0.5:
                # Skip the X-tie segment right across the signature kakezukuri joint (already emitted there!)
                if abs(yt - KAKEZUKURI_STATION[1]) < 0.05 and abs(z - KAKEZUKURI_STATION[2]) < 0.05:
                    yield "nuki", block(-11.4, 5.45, yt, yt + 0.34, z - 0.10, z + 0.10)
                    yield "nuki", block(8.95, 11.4, yt, yt + 0.34, z - 0.10, z + 0.10)
                else:
                    yield "nuki", block(-11.4, 11.4, yt, yt + 0.34, z - 0.10, z + 0.10)
                for x in xs:
                    if not (abs(x - KAKEZUKURI_STATION[0]) < 0.05 and abs(z - KAKEZUKURI_STATION[2]) < 0.05 and abs(yt - KAKEZUKURI_STATION[1]) < 0.05):
                        yield "kusabi", block(x - 0.36, x + 0.36, yt + 0.34, yt + 0.43, z - 0.08, z + 0.08)
        for x in xs:
            # Find furthest uphill z where this tie clears terrain
            z_start = -11.3
            z_end = -0.5
            for z_chk in reversed(zs):
                if yt + 0.44 > _cliff_terrain_y(z_chk) + 0.45:
                    z_end = z_chk + 0.6
                    break
            if z_end > z_start + 1.2:
                if abs(x - KAKEZUKURI_STATION[0]) < 0.05 and abs(yt - KAKEZUKURI_STATION[1]) < 0.05:
                    yield "nuki", block(x - 0.10, x + 0.10, yt + 0.44, yt + 0.78, -9.5, z_end)
                else:
                    yield "nuki", block(x - 0.10, x + 0.10, yt + 0.44, yt + 0.78, z_start, z_end)

    # Heavy double-layer cantilevered floor sleepers & stage joists carrying the Butai platform
    for x in xs:
        yield "sleeper", block(x - 0.24, x + 0.24, y_stage - 0.55, y_stage - 0.16, -12.1, 2.2)
    for z in np.linspace(-11.8, -0.5, 16):
        yield "joist", block(-12.2, 12.2, y_stage - 0.16, y_stage - 0.02, z - 0.12, z + 0.12)

    # Wide planked panoramic Butai wooden stage deck (x in [-12.2, 12.2], z in [-12.0, -3.2])
    n_planks = 28
    xs_p = np.linspace(-12.2, 12.2, n_planks + 1)
    for xa, xb in zip(xs_p[:-1], xs_p[1:]):
        yield "board", block(xa, xb - 0.02, y_stage - 0.02, y_stage + 0.12, -12.0, 11.6)

    # Iconic open-cliff wooden koran balustrades framing the panoramic Butai overlook!
    yield from balustrade_run(-12.1, -11.9, 12.1, -11.9, y_stage + 0.12, height=1.12, role_rail="hashira", role_cap="dark_wood", role_giboshi="gold")
    yield from balustrade_run(-12.1, -11.9, -12.1, -3.6, y_stage + 0.12, height=1.12, role_rail="hashira", role_cap="dark_wood", role_giboshi="gold")
    yield from balustrade_run(12.1, -11.9, 12.1, -3.6, y_stage + 0.12, height=1.12, role_rail="hashira", role_cap="dark_wood", role_giboshi="gold")


def _hondo_main_hall_and_wings():
    """Monumental Kiyomizu-dera Hondo Main Hall, flanking wing porches, inner sanctuary, and sweeping hiwadabuki roof."""
    y0 = 12.72
    y_eave = 19.15
    a, b_front, b_back = 14.4, -3.6, 11.2
    cz = 0.5 * (b_front + b_back)   # 3.8
    hb = 0.5 * (b_back - b_front)   # 7.4

    # Flanking East & West Wing Stage Terraces (Tsubasa-ro) projecting cleanly at x in [±12.2, ±17.8]
    for sx in SIDES:
        xa, xb = (12.2, 17.8) if sx > 0 else (-17.8, -12.2)
        for x_st in (sx * 14.6, sx * 17.2):
            for z_st in (-6.6, -3.6, 0.2):
                yg = max(0.0, _cliff_terrain_y(z_st))
                yield "sangi", block(x_st - 0.40, x_st + 0.40, yg - 0.2, yg + 0.35, z_st - 0.40, z_st + 0.40)
                if y0 - 0.5 > yg + 0.35:
                    yield "hashira", cylinder_y(x_st, z_st, yg + 0.35, y0 - 0.35, 0.22, sections=10)
        yield "board", block(xa, xb, y0 - 0.14, y0, -7.2, 4.0)
        yield from balustrade_run(xa, -7.1, xb, -7.1, y0, height=1.05, role_rail="vermilion", role_cap="black", role_giboshi="gold")
        edge_x = xb if sx > 0 else xa
        yield from balustrade_run(edge_x, -7.1, edge_x, 3.8, y0, height=1.05, role_rail="vermilion", role_cap="black", role_giboshi="gold")

    # Grand Hondo Outer Colonnade (Gejin) — thick round cypress & vermilion-trimmed columns
    xs = np.linspace(-a, a, 9)      # 8 monumental bays
    zs = np.linspace(b_front, b_back, 6)
    for x in xs:
        for z in (b_front, b_front + 3.2, b_back - 3.2, b_back):
            yield "hashira", cylinder_y(x, z, y0, y_eave - 0.42, 0.30, sections=12)
    for z in zs[1:-1]:
        for sx in SIDES:
            yield "hashira", cylinder_y(sx * a, z, y0, y_eave - 0.42, 0.30, sections=12)

    # Perimeter penetrating nuki ties & heavy eaves girders
    for yn in (y0 + 3.8, y_eave - 0.42):
        for z in (b_front, b_back):
            yield "keta", block(-a - 0.35, a + 0.35, yn, yn + 0.42, z - 0.22, z + 0.22)
        for sx in SIDES:
            yield "keta", block(sx * a - 0.22, sx * a + 0.22, yn, yn + 0.42, b_front - 0.35, b_back + 0.35)

    # Rear & side sanctuary walls (white plaster upper + dark timber wainscot + open south bays facing the Butai stage!)
    for i, (x0, x1) in enumerate(zip(xs[:-1], xs[1:])):
        # Rear wall (north): solid timber & white plaster sanctuary enclosure
        yield "dark_wood", block(x0 + 0.30, x1 - 0.30, y0, y0 + 3.8, b_back - 0.14, b_back + 0.14)
        yield "plaster", block(x0 + 0.30, x1 - 0.30, y0 + 3.8, y_eave - 0.42, b_back - 0.12, b_back + 0.12)
        # Front (south) facing Butai: keep wide open colonnade with carved vermilion lintel frieze above!
        yield "vermilion", block(x0 + 0.30, x1 - 0.30, y_eave - 1.35, y_eave - 0.42, b_front - 0.14, b_front + 0.14)
        for mx in np.linspace(x0 + 0.55, x1 - 0.55, 7):
            yield "gold", block(mx - 0.04, mx + 0.04, y_eave - 1.25, y_eave - 0.52, b_front - 0.18, b_front + 0.18)
    for sx in SIDES:
        x = sx * a
        for i, (z0, z1) in enumerate(zip(zs[:-1], zs[1:])):
            if i == 0:
                continue  # open wing-veranda entrance
            yield "dark_wood", block(x - 0.14, x + 0.14, y0, y0 + 3.8, z0 + 0.30, z1 - 0.30)
            yield "plaster", block(x - 0.12, x + 0.12, y0 + 3.8, y_eave - 0.42, z0 + 0.30, z1 - 0.30)

    # Sacred Inner Sanctuary (Naijin) Shrine Altar (Zushi) housing the Eleven-Faced Kannon!
    yield "dais", block(-5.2, 5.2, y0, y0 + 1.15, 4.6, 8.8)
    yield "black", block(-2.6, 2.6, y0 + 1.15, y0 + 5.10, 5.4, 8.2)
    yield "gold", block(-2.1, 2.1, y0 + 1.45, y0 + 4.75, 5.25, 5.55)
    yield "gold", taper_cylinder_y(0.0, 6.2, y0 + 1.35, y0 + 4.25, 0.55, 0.30, sections=12)
    # Flanking gilded guardian statues
    for sx in (-3.8, 3.8):
        yield "gold", taper_cylinder_y(sx, 6.4, y0 + 1.15, y0 + 3.45, 0.42, 0.24, sections=10)

    # Rich two-tier Mitesaki & Tokyo eaves brackets + interior heavy transverse roof trusses
    for x in xs:
        for side, z in ((-1, b_front), (1, b_back)):
            yield from mitesaki_bracket(x, y_eave, z, side, tiers=2, step=0.45, scale=0.80, axis="z")
    for z in zs[1:-1]:
        for sx in SIDES:
            yield from tokyo_bracket(sx * a, y_eave, z, sx, scale=0.88, axis="x")

    for x in xs[1:-1]:
        yield "beam", block(x - 0.32, x + 0.32, y_eave + 0.15, y_eave + 1.05, b_front, b_back)
        yield "king", block(x - 0.26, x + 0.26, y_eave + 1.05, 27.6, cz - 0.26, cz + 0.26)
        for sz in (-3.6, 3.6):
            yield "truss", block(x - 0.22, x + 0.22, y_eave + 1.05, 24.4, cz + sz - 0.22, cz + sz + 0.22)
    yield "spine", block(-11.5, 11.5, 27.4, 28.0, cz - 0.32, cz + 0.32)

    # Colossal sweeping Kiyomizu-dera Hiwadabuki (layered dark cypress-bark) Irimoya Roof!
    # Projects generously out over the Butai stage edge!
    eave_y = y_eave + 0.85  # 20.0
    yield from sori_roof(
        a + 4.8, hb + 5.2, run=7.6, rise=4.85, y=eave_y,
        rows=9, corner_lift=1.15, tile_density=2.8, cx=0.0, cz=cz,
        role_tile="dark_wood", role_roll="soot", role_rafter="taruki", role_fascia="hashira",
        include_rolls=False,
    )
    crown_y = eave_y + 4.85
    yield from irimoya_upper_gable(
        half_x=11.6, half_z=5.0, y_base=crown_y, rise=4.25,
        cx=0.0, cz=cz, steps=10,
        role_roof="dark_wood", role_gable="plaster", role_barge="dark_wood",
        role_ridge="soot", role_gegyo="gold", ridge_extend=1.0,
    )
    # Flanking East & West covered wing-porch roofs tying cleanly into the main roof
    for sx in SIDES:
        wx = sx * 15.6
        yield from sori_roof(
            3.6, 5.2, run=2.8, rise=1.65, y=y_eave - 0.65,
            rows=5, corner_lift=0.45, tile_density=3.0, cx=wx, cz=-1.8,
            role_tile="dark_wood", role_roll="soot", role_rafter="taruki", role_fascia="hashira",
            include_rolls=False,
        )


def members():
    """Yield all watertight solid members of Kiyomizu-dera Butai Cliffside Stage & Main Hall."""
    yield from _mountain_cliff_and_otowa_valley()
    yield from _kakezukuri_cliff_scaffold()
    yield from _hondo_main_hall_and_wings()
