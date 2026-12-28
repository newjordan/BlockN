"""Chichen Itza Temple of Kukulcan (El Castillo, Maya-Toltec Yucatan, c. 1050 CE).

Y-up, metres. Centered at (0, 0). North grand plumed-serpent staircase faces -Z.
Features 9 battered stepped limestone tiers with recessed Maya tablero panels,
four 91-step radial staircases (364 steps + 1 top temple platform = 365 solar days),
twin sculpted Kukulcan serpent heads, corbel-vaulted upper sanctuary with almenas
roof battlements, AND the authentic buried earlier inner pyramid housing the
Chac Mool & Red Jaguar Throne sanctuary exposed in section/cutaway!
"""
from math import pi

import numpy as np

from .kigumi import _U, _V, _W
from .neon_stone_monuments import (
    block,
    cylinder_y,
    hex_solid,
    rotate_y,
)

OUTER_TIERS = 9
STEPS_PER_STAIR = 91
PYRAMID_TOP_Y = 24.0
TEMPLE_TOP_Y = 30.8
INNER_PYRAMID_TOP_Y = 16.2


def _battered_terrace_ring(r_bot, r_top, y0, y1, *, r_inner_void=0.0, role='limestone', trim_role='limestone_light'):
    """One battered Maya limestone terrace tier coursed in dressed stone blocks with recessed tablero panels."""
    def south_wall():
        z_in = max(0.0, r_inner_void)
        n_courses = 4
        n_seg = 12
        for c in range(n_courses):
            f_y0, f_y1 = c / n_courses, (c + 1) / n_courses
            ya = y0 + f_y0 * (y1 - y0)
            yb = y0 + f_y1 * (y1 - y0)
            rb = r_bot + (r_top - r_bot) * f_y0
            rt = r_bot + (r_top - r_bot) * f_y1
            z_out = rb + (rt - rb) * _V
            x_lim = rb + (rt - rb) * _V
            for i in range(n_seg):
                f0 = -1.0 + 2.0 * i / n_seg
                f1 = -1.0 + 2.0 * (i + 1) / n_seg
                x_a = f0 * x_lim
                x_b = f1 * x_lim
                za = np.full_like(_U, z_in) if z_in > 0.0 else (z_out - 2.6)
                zb = z_out
                x_lo = (f0 * z_in) + (x_a - f0 * z_in) * _W if z_in > 0.0 else x_a
                x_hi = (f1 * z_in) + (x_b - f1 * z_in) * _W if z_in > 0.0 else x_b
                verts = np.column_stack((
                    x_lo + (x_hi - x_lo) * _U,
                    ya + (yb - ya) * _V,
                    za + (zb - za) * _W,
                ))
                blk_role = role if (c + i) % 2 == 0 else 'limestone_warm'
                yield blk_role, hex_solid(verts)

                # Iconic Maya projecting TABLERO cornice frames on bottom & top courses (c=0 and c=3)!
                if c in (0, n_courses - 1) and 1 <= i <= n_seg - 2:
                    yield trim_role, hex_solid(np.column_stack((
                        x_a + (x_b - x_a) * _U,
                        ya + (yb - ya) * _V,
                        (z_out - 0.05) + 0.30 * _W,
                    )))

    wall = list(south_wall())
    for side in range(4):
        yield from rotate_y(wall, side * 0.5 * pi)


def _serpent_head(x, z, y0):
    """Sculpted Maya-Toltec plumed-serpent (Kukulcan) monolithic stone head at the North balustrade foot."""
    # Pedestal & open jaws facing -Z
    yield 'limestone_dark', block(x - 1.15, x + 1.15, y0, y0 + 0.55, z - 2.4, z + 0.5)
    # Lower jaw & projecting stone tongue
    yield 'limestone_light', block(x - 0.95, x + 0.95, y0 + 0.55, y0 + 1.05, z - 2.3, z + 0.35)
    yield 'carving', block(x - 0.45, x + 0.45, y0 + 0.65, y0 + 0.88, z - 2.75, z - 2.15)
    # Upper snout, fangs, and carved brow ridge
    yield 'limestone_light', block(x - 1.02, x + 1.02, y0 + 1.55, y0 + 2.35, z - 2.35, z + 0.45)
    for sx in (-1, 1):
        yield 'carving', block(x + sx * 0.72 - 0.14, x + sx * 0.72 + 0.14, y0 + 1.12, y0 + 1.60, z - 2.25, z - 1.95)
        # Carved circular eye boss
        yield 'jade', block(x + sx * 0.88 - 0.16, x + sx * 0.88 + 0.16, y0 + 1.85, y0 + 2.22, z - 1.35, z - 0.95)
    # Flared feathered plume ruff framing the back of the serpent head
    yield 'carving', block(x - 1.32, x + 1.32, y0 + 0.55, y0 + 2.75, z - 0.55, z + 0.55)


def _radial_staircase_91(r_bot, r_top, y_bot, y_top, width, *, has_serpents=False):
    """Authentic 91-step steep Maya limestone staircase on canonical -Z face with sloped alfarda balustrades."""
    hw = width * 0.5
    n = STEPS_PER_STAIR  # exact 91 steps!
    dy = (y_top - y_bot) / n
    # Staircase projects outward ~5.2 m beyond the pyramid base at y_bot, landing cleanly at r_top at y_top
    z_foot = -(r_bot + 4.8)
    z_head = -(r_top - 0.4)
    dz = (z_head - z_foot) / n

    # Solid sloped masonry stair carriage under the 91 limestone risers
    z_slope = z_foot + (z_head - z_foot) * _V
    y_slope = y_bot + (y_top - y_bot) * _V
    yield 'limestone_dark', hex_solid(np.column_stack((
        (-hw) + (2.0 * hw) * _U,
        y_bot + np.maximum(0.15, y_slope - y_bot) * _V,
        z_slope + (z_head - z_slope + 2.4) * _W,
    )))

    # Exact 91 individual dressed-limestone steps!
    for k in range(n):
        ya = y_bot + k * dy
        yb = ya + dy
        za = z_foot + k * dz
        zb = za + dz + 0.25
        role = 'stair_light' if k % 2 == 0 else 'stair'
        yield role, block(-hw, hw, ya, yb, za, zb)

    # Sloped Maya balustrades (alfardas) flanking both sides of the 91 steps (built in 10 dressed segments)
    alf_w = 1.25
    n_seg = 10
    for sx in (-1, 1):
        xa, xb = (hw, hw + alf_w) if sx > 0 else (-hw - alf_w, -hw)
        for s in range(n_seg):
            f0, f1 = s / n_seg, (s + 1) / n_seg
            z0 = z_foot + f0 * (z_head - z_foot)
            z1 = z_foot + f1 * (z_head - z_foot)
            y0 = y_bot + f0 * (y_top - y_bot)
            y1 = y_bot + f1 * (y_top - y_bot)
            z_cur = z0 + (z1 - z0) * _W
            y_cur = y0 + (y1 - y0) * _W
            # Sloped balustrade stone block rising 1.15 m above the step nosing line
            verts = np.column_stack((
                xa + (xb - xa) * _U,
                (y_cur - 0.55) + 1.65 * _V,
                (z_cur - 0.35) + 1.65 * _W,
            ))
            # Make clean sloping beam along W
            y_beam = (y0 + (y1 - y0) * _W) + (-0.55 + 1.65 * _V)
            z_beam = (z0 + (z1 - z0) * _W) - 0.25 * _V
            yield 'limestone_light' if s % 2 == 0 else 'carving', hex_solid(np.column_stack((
                xa + (xb - xa) * _U,
                np.maximum(y_bot, y_beam),
                z_beam,
            )))
            # Support masonry cheek beneath balustrade flush behind the sloped ramp face
            if y0 > y_bot + 0.3:
                yield 'limestone', block(xa + 0.04, xb - 0.04, y_bot, y0 - 0.2, z1, min(0.0, z1 + 4.2))

    if has_serpents:
        yield from _serpent_head(-(hw + alf_w * 0.5), z_foot - 0.2, y_bot)
        yield from _serpent_head(hw + alf_w * 0.5, z_foot - 0.2, y_bot)


def _outer_pyramid_and_staircases():
    """9 battered stepped limestone pyramid tiers + four 91-step radial staircases (365 solar steps!)."""
    # Broad flat ceremonial limestone plaza floor (Sacbe courtyard)
    yield 'plaza', block(-44.0, 44.0, -1.2, 0.0, -44.0, 44.0)

    # 9 battered stepped limestone tiers rising from y = 0.0 to y = 24.0 m
    # Base half-width = 27.6 m (55.2 m square), top half-width = 10.6 m (21.2 m square)
    dh = PYRAMID_TOP_Y / OUTER_TIERS  # 2.667 m per tier
    for k in range(OUTER_TIERS):
        ya = k * dh
        yb = (k + 1) * dh
        r_b = 27.6 - k * 1.92
        r_t = r_b - 0.72  # authentic Maya ~74-degree battered talud slope!
        # Leave generous inner void around the buried earlier inner pyramid (|x|, |z| < r_void)
        r_void = max(0.0, 18.2 - k * 1.35) if k < 7 else 0.0
        yield from _battered_terrace_ring(r_b, r_t, ya, yb, r_inner_void=r_void,
                                          role='limestone', trim_role='limestone_light')
        # Horizontal step terrace cap bridging from r_t inward to next tier's base
        r_next = 27.6 - (k + 1) * 1.92 if k < OUTER_TIERS - 1 else 0.0
        if k < OUTER_TIERS - 1:
            yield 'limestone_light', block(-r_t, r_t, yb - 0.25, yb, r_next - 0.4, r_t)
            yield 'limestone_light', block(-r_t, r_t, yb - 0.25, yb, -r_t, -r_next + 0.4)
            yield 'limestone_light', block(r_next - 0.4, r_t, yb - 0.25, yb, -r_next, r_next)
            yield 'limestone_light', block(-r_t, -r_next + 0.4, yb - 0.25, yb, -r_next, r_next)
        else:
            # Top 365th solar platform slab supporting the crowning Kukulcan temple!
            yield 'limestone_light', block(-r_t, r_t, yb - 0.45, yb, -r_t, r_t)

    # Four steep 91-step radial staircases (North -Z has twin carved Kukulcan plumed-serpent heads!)
    stair_north = list(_radial_staircase_91(27.6, 10.6, 0.0, PYRAMID_TOP_Y, 8.8, has_serpents=True))
    stair_other = list(_radial_staircase_91(27.6, 10.6, 0.0, PYRAMID_TOP_Y, 8.6, has_serpents=False))
    yield from stair_north
    for side in (1, 2, 3):
        yield from rotate_y(stair_other, side * 0.5 * pi)


def _buried_inner_pyramid_and_jaguar_throne():
    """Authentic earlier buried inner pyramid (Substructure) with interior tunnel stairs, Chac Mool & Red Jaguar Throne!"""
    # 7-tier inner earlier limestone pyramid rising from y = 0.0 to y = 16.2 m inside the outer shell!
    n_in = 7
    dh = INNER_PYRAMID_TOP_Y / n_in
    for k in range(n_in):
        ya = k * dh
        yb = (k + 1) * dh
        r_b = 15.8 - k * 1.48
        r_t = r_b - 0.48
        # Solid earlier-phase darker stone masonry
        yield 'inner_stone' if k % 2 == 0 else 'inner_stone_dark', block(-r_b, r_b, ya, yb, -r_b, r_b)
        yield 'limestone_warm', block(-r_t - 0.15, r_t + 0.15, yb - 0.22, yb, -r_t - 0.15, r_t + 0.15)

    # Steep interior archaeological staircase climbing the North (-Z) face of the buried inner pyramid!
    for s in range(28):
        ya = s * (INNER_PYRAMID_TOP_Y / 28)
        yb = ya + (INNER_PYRAMID_TOP_Y / 28)
        za = -17.4 + s * (11.2 / 28)
        yield 'stair', block(-1.6, 1.6, ya, yb, za, za + 0.55)

    # Buried Inner Sanctuary Chamber atop the earlier pyramid (y = 16.2..21.2, hollow corbelled room!)
    yc = INNER_PYRAMID_TOP_Y
    yield 'inner_stone', block(-5.2, 5.2, yc, yc + 0.4, -4.8, 4.8)
    # Chamber side & rear walls (open North doorway facing -Z)
    yield 'inner_stone_dark', block(-5.2, -3.8, yc + 0.4, yc + 3.6, -4.6, 4.6)
    yield 'inner_stone_dark', block(3.8, 5.2, yc + 0.4, yc + 3.6, -4.6, 4.6)
    yield 'inner_stone_dark', block(-5.2, 5.2, yc + 0.4, yc + 3.6, 3.4, 4.6)
    yield 'inner_stone_dark', block(-5.2, -1.5, yc + 0.4, yc + 3.6, -4.6, -3.5)
    yield 'inner_stone_dark', block(1.5, 5.2, yc + 0.4, yc + 3.6, -4.6, -3.5)
    # Corbelled Maya vault ceiling capping the buried chamber
    for step in range(4):
        ins = step * 0.85
        yield 'inner_stone', block(-5.2 + ins, -1.2 + ins if step < 3 else 5.2 - ins, yc + 3.6 + step * 0.42,
                                   yc + 4.02 + step * 0.42, -4.6, 4.6)
        if step < 3:
            yield 'inner_stone', block(1.2 - ins, 5.2 - ins, yc + 3.6 + step * 0.42,
                                       yc + 4.02 + step * 0.42, -4.6, 4.6)

    # ICONIC RED JAGUAR THRONE (Trono del Jaguar Rojo) encrusted with jade spots inside the buried sanctuary!
    yield 'jaguar_red', block(-1.1, 1.1, yc + 0.4, yc + 1.35, 0.8, 2.5)
    yield 'jaguar_red', block(-0.65, 0.65, yc + 1.35, yc + 1.95, 0.35, 1.15)
    yield 'jade', block(-0.45, 0.45, yc + 1.35, yc + 1.52, 1.35, 2.15)  # turquoise/jade mosaic seat disc
    # Sculpted Chac Mool reclining stone figure in the antechamber directly before the Jaguar Throne!
    yield 'carving', block(-0.95, 0.95, yc + 0.4, yc + 1.15, -2.4, -1.2)


def _upper_kukulcan_temple():
    """Crowning corbel-vaulted Maya temple sanctuary (y = 24.0..30.8) with serpent columns & almenas roof comb."""
    y0 = PYRAMID_TOP_Y  # 24.0
    hw = 6.2            # 12.4 x 12.4 m temple footprint
    y_ent = y0 + 4.0    # 28.0
    y_roof = y0 + 5.8   # 29.8

    # Molded battered talud base plinth
    yield 'limestone_light', block(-hw - 0.35, hw + 0.35, y0, y0 + 0.55, -hw - 0.35, hw + 0.35)

    # Outer sanctuary walls with cardinal doorways (triple-bay feathered-serpent portal on North -Z!)
    # Corner solid L-piers
    for sx in (-1, 1):
        for sz in (-1, 1):
            xa, xb = (3.4, hw) if sx > 0 else (-hw, -3.4)
            za, zb = (2.2, hw) if sz > 0 else (-hw, -2.2)
            yield 'limestone', block(xa, xb, y0 + 0.55, y_ent, za, zb)
            # Side doorway jambs (East/West doors span z = -1.3..+1.3; South door spans x = -1.3..+1.3)
            if sz > 0:
                px0, px1 = (1.3, 3.4) if sx > 0 else (-3.4, -1.3)
                yield 'limestone', block(px0, px1, y0 + 0.55, y_ent, hw - 1.2, hw)
            px0, px1 = (hw - 1.2, hw) if sx > 0 else (-hw, -hw + 1.2)
            pz0, pz1 = (1.3, 2.2) if sz > 0 else (-2.2, -1.3)
            yield 'limestone', block(px0, px1, y0 + 0.55, y_ent, pz0, pz1)

    # Twin Carved Feathered-Serpent Portal Columns in the grand North (-Z) triple doorway!
    for sx in (-1, 1):
        cx = sx * 1.15
        yield 'carving', block(cx - 0.52, cx + 0.52, y0 + 0.55, y0 + 1.05, -hw - 0.55, -hw + 0.65)  # serpent head base
        yield 'limestone_light', cylinder_y(0.38, y0 + 1.05, y_ent - 0.25, cx, -hw + 0.35, sections=12)
        yield 'carving', block(cx - 0.45, cx + 0.45, y_ent - 0.35, y_ent + 0.1, -hw - 0.15, -hw + 0.85)

    # Inner Sanctuary Chamber Columns & True Stepped Corbelled Maya Vault Ceiling!
    for sx in (-1, 1):
        yield 'limestone_light', block(sx * 1.8 - 0.42, sx * 1.8 + 0.42, y0 + 0.55, y_ent, -0.42, 0.42)
    # Recessed sculptural frieze + triple projecting Maya medial & upper cornices (y = 28.0..29.8)
    yield 'limestone_light', block(-hw - 0.45, hw + 0.45, y_ent, y_ent + 0.42, -hw - 0.45, hw + 0.45)
    # Hollow corbelled vault ceiling framing the upper sanctuary interior!
    for step in range(4):
        ya = y_ent + 0.42 + step * 0.34
        yb = ya + 0.34
        ins = 1.2 + step * 0.95
        if step < 3:
            yield 'carving' if step == 1 else 'limestone', block(-hw, hw, ya, yb, -hw, -hw + ins)
            yield 'carving' if step == 1 else 'limestone', block(-hw, hw, ya, yb, hw - ins, hw)
            yield 'carving' if step == 1 else 'limestone', block(-hw, -hw + ins, ya, yb, -hw + ins, hw - ins)
            yield 'carving' if step == 1 else 'limestone', block(hw - ins, hw, ya, yb, -hw + ins, hw - ins)
        else:
            yield 'limestone_light', block(-hw - 0.48, hw + 0.48, ya, y_roof, -hw - 0.48, hw + 0.48)

    # Iconic Carved Maya Roof-Comb Battlements (Almenas) ringing all 4 sides of the temple roof!
    def roof_almenas():
        for k in range(7):
            ax = -5.4 + k * 1.8
            yield 'carving', block(ax - 0.42, ax + 0.42, y_roof, y_roof + 0.55, -hw - 0.25, -hw + 0.25)
            yield 'limestone_light', block(ax - 0.26, ax + 0.26, y_roof + 0.55, y_roof + 0.98, -hw - 0.20, -hw + 0.20)

    alm = list(roof_almenas())
    for side in range(4):
        yield from rotate_y(alm, side * 0.5 * pi)


def members():
    """Yield watertight (role, Trimesh) limestone masonry members of Chichen Itza El Castillo."""
    yield from _outer_pyramid_and_staircases()
    yield from _buried_inner_pyramid_and_jaguar_throne()
    yield from _upper_kukulcan_temple()
