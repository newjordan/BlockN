"""Angkor Wat Five-Lotus Temple Mountain (Khmer Empire, c. 1113-1150 CE).

Y-up, metres. Centered on the Mount Meru central prasat at (0, 0).
West grand causeway & Preah Poan cruciform cloister lie along -X.
"""
from math import cos, pi, sin, tau

import numpy as np

from .kigumi import _U, _V, _W
from .neon_stone_monuments import (
    block,
    cylinder_y,
    hex_solid,
    mirror_parts,
    ring_wedge,
)

CENTRAL_TOWER_BASE_Y = 16.4
CENTRAL_TOWER_TIERS = 9
CORNER_TOWER_TIERS = 7
CORNER_TOWER_OFFSET = 14.5


def _redented_tier(cx, cz, y0, y1, r_outer, *, hollow_r=0.0, role='sandstone', trim_role='sandstone_light'):
    """Single Khmer redented (stepped-cruciform) masonry course with optional hollow corbelled interior."""
    # Redented square footprint composed of 3 overlapping orthogonal bars (central cross + corner inset square)
    # To support a true hollow interior cavity cleanly without overlapping blocks, build 4 symmetric sides
    # around the square perimeter!
    r_mid = r_outer * 0.78
    r_proj = r_outer * 0.44
    t_wall = max(0.55, r_outer - hollow_r) if hollow_r > 0.0 else r_outer

    if hollow_r <= 0.0:
        # Solid redented tier: 3 crisp interlocking sandstone slabs
        yield role, block(cx - r_mid, cx + r_mid, y0, y1, cz - r_mid, cz + r_mid)
        yield trim_role, block(cx - r_outer, cx + r_outer, y0, y1, cz - r_proj, cz + r_proj)
        yield trim_role, block(cx - r_proj, cx + r_proj, y0, y1, cz - r_outer, cz + r_outer)
    else:
        # Hollow corbelled chamber walls around central shaft |x| < hollow_r, |z| < hollow_r
        in_r = min(hollow_r, r_mid - 0.35)
        # Four perimeter corner-to-corner walls
        yield role, block(cx - r_mid, cx + r_mid, y0, y1, cz + in_r, cz + r_mid)
        yield role, block(cx - r_mid, cx + r_mid, y0, y1, cz - r_mid, cz - in_r)
        yield role, block(cx + in_r, cx + r_mid, y0, y1, cz - in_r, cz + in_r)
        yield role, block(cx - r_mid, cx - in_r, y0, y1, cz - in_r, cz + in_r)
        # Four cardinal redented projections outside r_mid
        if r_outer > r_mid + 0.08:
            yield trim_role, block(cx + r_mid, cx + r_outer, y0, y1, cz - r_proj, cz + r_proj)
            yield trim_role, block(cx - r_outer, cx - r_mid, y0, y1, cz - r_proj, cz + r_proj)
            yield trim_role, block(cx - r_proj, cx + r_proj, y0, y1, cz + r_mid, cz + r_outer)
            yield trim_role, block(cx - r_proj, cx + r_proj, y0, y1, cz - r_outer, cz - r_mid)


def _antefix_petal(x, y0, z, h, w, lean_x, lean_z):
    """Carved upturned Khmer lotus-petal corner antefix tapering upward."""
    dx = (1.0 - 0.55 * _V) * w * 0.5
    dz = (1.0 - 0.55 * _V) * w * 0.5
    vx = x + (-dx + 2.0 * dx * _U) + lean_x * _V
    vy = y0 + h * _V
    vz = z + (-dz + 2.0 * dz * _W) + lean_z * _V
    return hex_solid(np.column_stack((vx, vy, vz)))


def prasat_tower(cx, cz, y_base, r_base, height, n_tiers, *, hollow=False):
    """Corbelled Khmer lotus-bud prasat tower with redented masonry tiers and corner antefixes."""
    # Molded base sanctum chamber (y_base .. y_base + cella_h) with 4 cardinal arched portals
    cella_h = height * 0.24
    door_w = r_base * 0.34
    door_h = cella_h * 0.72
    in_r = r_base * 0.46 if hollow else 0.0

    # Cella plinth moldings
    yield from _redented_tier(cx, cz, y_base, y_base + 0.75, r_base * 1.12, hollow_r=in_r,
                              role='plinth', trim_role='plinth')
    yield from _redented_tier(cx, cz, y_base + 0.75, y_base + 1.35, r_base * 1.05, hollow_r=in_r,
                              role='sandstone_dark', trim_role='sandstone')

    # Cella walls pierced by 4 cardinal portal doorways
    y_w0 = y_base + 1.35
    y_w1 = y_base + cella_h
    r_mid = r_base * 0.80
    # Four solid L-shaped corner piers leaving cardinal doors open
    for sx in (-1, 1):
        for sz in (-1, 1):
            xa, xb = (door_w, r_mid) if sx > 0 else (-r_mid, -door_w)
            za, zb = (door_w, r_mid) if sz > 0 else (-r_mid, -door_w)
            yield 'sandstone', block(cx + xa, cx + xb, y_w0, y_w1, cz + za, cz + zb)
            # Corner pilaster buttress
            px0, px1 = (r_mid - 0.45, r_mid + 0.25) if sx > 0 else (-r_mid - 0.25, -r_mid + 0.45)
            pz0, pz1 = (r_mid - 0.45, r_mid + 0.25) if sz > 0 else (-r_mid - 0.25, -r_mid + 0.45)
            yield 'sandstone_light', block(cx + px0, cx + px1, y_w0, y_w1, cz + pz0, cz + pz1)
    # Lintels & carved triangular Khmer frontons above the 4 cardinal doorways
    for side in range(4):
        ang = side * 0.5 * pi
        ca, sa = cos(ang), sin(ang)
        # Cardinal porch projection & stepped triangular pediment
        for step in range(4):
            pw = door_w * (1.35 - step * 0.24)
            ya = y_base + door_h + step * 0.55
            yb = ya + 0.55
            if side in (0, 2):
                s = 1 if side == 0 else -1
                x0, x1 = (r_mid - 0.2, r_base * 1.06 - step * 0.14) if s > 0 else (-r_base * 1.06 + step * 0.14, -r_mid + 0.2)
                yield 'carving' if step > 0 else 'sandstone_light', block(cx + x0, cx + x1, ya, yb, cz - pw, cz + pw)
            else:
                s = 1 if side == 1 else -1
                z0, z1 = (r_mid - 0.2, r_base * 1.06 - step * 0.14) if s > 0 else (-r_base * 1.06 + step * 0.14, -r_mid + 0.2)
                yield 'carving' if step > 0 else 'sandstone_light', block(cx - pw, cx + pw, ya, yb, cz + z0, cz + z1)

    # Upper cella entablature cornice ring
    yield from _redented_tier(cx, cz, y_w1 - 0.5, y_w1 + 0.35, r_base * 1.04, hollow_r=in_r,
                              role='sandstone_light', trim_role='carving')

    # Parabolic corbelled lotus-bud superstructure (n_tiers diminishing redented tiers)
    super_h = height - cella_h
    y_cur = y_w1 + 0.35
    # Non-uniform tier heights: slightly taller lower tiers, compressing gracefully toward lotus crown
    weights = np.array([1.18 - 0.42 * (k / max(1, n_tiers - 1)) for k in range(n_tiers)])
    tier_hs = super_h * (weights / weights.sum())

    for k in range(n_tiers):
        t = k / float(n_tiers)
        th = float(tier_hs[k])
        # Authentic Khmer ogival/parabolic lotus-bud curve
        scale = 0.94 * (1.0 - 0.72 * (t ** 1.38))
        r_t = r_base * scale
        # Interior corbelled sanctuary chimney steps inward cleanly until near the top
        hol = max(0.0, in_r * (1.0 - 0.85 * ((k + 1) / float(n_tiers)))) if (hollow and k < n_tiers - 2) else 0.0

        # Recessed shadow dado + projecting lotus cornice + upper step
        y_a = y_cur
        y_b = y_cur + th * 0.34
        y_c = y_cur + th * 0.72
        y_d = y_cur + th
        yield from _redented_tier(cx, cz, y_a, y_b, r_t * 0.86, hollow_r=hol,
                                  role='sandstone_dark', trim_role='sandstone_dark')
        yield from _redented_tier(cx, cz, y_b, y_c, r_t, hollow_r=hol,
                                  role='sandstone', trim_role='sandstone_light')
        yield from _redented_tier(cx, cz, y_c, y_d, r_t * 0.90, hollow_r=hol,
                                  role='carving', trim_role='sandstone')

        # 12 upturned lotus-petal antefixes ringing the redented corners of each tier
        pet_h = th * 0.88
        pet_w = max(0.32, r_t * 0.16)
        r_m = r_t * 0.78
        r_p = r_t * 0.44
        for sx in (-1, 1):
            for sz in (-1, 1):
                # Outer diagonal corner antefix
                yield 'antefix', _antefix_petal(
                    cx + sx * r_m * 0.94, y_b + th * 0.15, cz + sz * r_m * 0.94,
                    pet_h, pet_w, -sx * 0.14 * r_t, -sz * 0.14 * r_t
                )
                # Flanking redent shoulder antefixes
                yield 'antefix', _antefix_petal(
                    cx + sx * r_t * 0.95, y_b + th * 0.18, cz + sz * r_p * 0.85,
                    pet_h * 0.85, pet_w * 0.88, -sx * 0.16 * r_t, 0.0
                )
                yield 'antefix', _antefix_petal(
                    cx + sx * r_p * 0.85, y_b + th * 0.18, cz + sz * r_t * 0.95,
                    pet_h * 0.85, pet_w * 0.88, 0.0, -sz * 0.16 * r_t
                )
        y_cur = y_d

    # Crowning lotus bud (padma) + golden/sandstone kalasha spire
    r_crown = r_base * 0.24
    for i in range(12):
        a0, a1 = i * tau / 12, (i + 1) * tau / 12
        yield 'carving', ring_wedge(r_crown * 0.35, r_crown * 1.15, y_cur, y_cur + 0.65, a0, a1, cx=cx, cz=cz)
    yield 'sandstone_light', cylinder_y(r_crown * 0.95, y_cur + 0.65, y_cur + 1.85, cx, cz, sections=12, r_top=r_crown * 0.42)
    yield 'gold', cylinder_y(r_crown * 0.40, y_cur + 1.85, y_cur + 3.4, cx, cz, sections=12, r_top=r_crown * 0.12)
    yield 'gold', cylinder_y(r_crown * 0.28, y_cur + 2.4, y_cur + 2.8, cx, cz, sections=12, r_top=r_crown * 0.18)


def _corbel_vault_gallery_segment(x0, x1, z0, z1, y_floor, h_wall, h_roof, *,
                                  axis='x', open_side='both', n_bays=6):
    """Khmer vaulted sandstone gallery with square pillars on open side(s) and corbelled ogival stone roof."""
    span = (x1 - x0) if axis == 'x' else (z1 - z0)
    width = (z1 - z0) if axis == 'x' else (x1 - x0)
    # Floor plinth & cornice
    yield 'sandstone', block(x0, x1, y_floor - 0.45, y_floor, z0, z1)

    # Colonnade or solid bas-relief wall along the two longitudinal edges
    bay_len = span / max(1, n_bays)
    p_w = min(0.62, bay_len * 0.22)
    wall_t = 0.65
    y_ent = y_floor + h_wall

    for side in (-1, 1):
        is_open = (open_side == 'both') or (open_side == 'outer' and side == 1) or (open_side == 'inner' and side == -1)
        if is_open:
            # Square Khmer sandstone pillars + capitals + continuous architrave beam
            for k in range(n_bays + 1):
                pos = (x0 if axis == 'x' else z0) + k * bay_len
                if k == 0:
                    pos += p_w * 0.5
                elif k == n_bays:
                    pos -= p_w * 0.5
                if axis == 'x':
                    zc = z1 - p_w * 0.5 if side == 1 else z0 + p_w * 0.5
                    yield 'sandstone_light', block(pos - p_w * 0.62, pos + p_w * 0.62, y_floor, y_floor + 0.35, zc - p_w * 0.62, zc + p_w * 0.62)
                    yield 'sandstone', block(pos - p_w * 0.46, pos + p_w * 0.46, y_floor + 0.35, y_ent - 0.42, zc - p_w * 0.46, zc + p_w * 0.46)
                    yield 'carving', block(pos - p_w * 0.68, pos + p_w * 0.68, y_ent - 0.42, y_ent, zc - p_w * 0.68, zc + p_w * 0.68)
                else:
                    xc = x1 - p_w * 0.5 if side == 1 else x0 + p_w * 0.5
                    yield 'sandstone_light', block(xc - p_w * 0.62, xc + p_w * 0.62, y_floor, y_floor + 0.35, pos - p_w * 0.62, pos + p_w * 0.62)
                    yield 'sandstone', block(xc - p_w * 0.46, xc + p_w * 0.46, y_floor + 0.35, y_ent - 0.42, pos - p_w * 0.46, pos + p_w * 0.46)
                    yield 'carving', block(xc - p_w * 0.68, xc + p_w * 0.68, y_ent - 0.42, y_ent, pos - p_w * 0.68, pos + p_w * 0.68)
            # Continuous carved architrave lintel
            if axis == 'x':
                za, zb = (z1 - p_w * 1.15, z1 + 0.15) if side == 1 else (z0 - 0.15, z0 + p_w * 1.15)
                yield 'sandstone_light', block(x0, x1, y_ent, y_ent + 0.52, za, zb)
            else:
                xa, xb = (x1 - p_w * 1.15, x1 + 0.15) if side == 1 else (x0 - 0.15, x0 + p_w * 1.15)
                yield 'sandstone_light', block(xa, xb, y_ent, y_ent + 0.52, z0, z1)
        else:
            # Solid bas-relief sandstone wall with horizontal dado + cornice
            if axis == 'x':
                za, zb = (z1 - wall_t, z1) if side == 1 else (z0, z0 + wall_t)
                yield 'sandstone_dark', block(x0, x1, y_floor, y_floor + 0.7, za, zb)
                yield 'bas_relief', block(x0, x1, y_floor + 0.7, y_ent - 0.3, za, zb)
                yield 'sandstone_light', block(x0, x1, y_ent - 0.3, y_ent + 0.52, za - 0.1, zb + 0.1)
            else:
                xa, xb = (x1 - wall_t, x1) if side == 1 else (x0, x0 + wall_t)
                yield 'sandstone_dark', block(xa, xb, y_floor, y_floor + 0.7, z0, z1)
                yield 'bas_relief', block(xa, xb, y_floor + 0.7, y_ent - 0.3, z0, z1)
                yield 'sandstone_light', block(xa - 0.1, xb + 0.1, y_ent - 0.3, y_ent + 0.52, z0, z1)

    # Corbelled ogival Khmer barrel-vault sandstone roof (5 stepped corbel courses + lotus ridge crest)
    y_r0 = y_ent + 0.52
    n_courses = 5
    dh = h_roof / n_courses
    for c in range(n_courses):
        t0 = c / float(n_courses)
        t1 = (c + 1) / float(n_courses)
        # Ogival profile narrowing smoothly inward
        inset = (width * 0.44) * (t0 ** 1.35)
        ya, yb = y_r0 + c * dh, y_r0 + (c + 1) * dh
        rrole = 'roof_tile' if c % 2 == 0 else 'sandstone_dark'
        if c == n_courses - 1:
            # Capstone ridge course closing the vault
            if axis == 'x':
                yield 'roof_ridge', block(x0 - 0.1, x1 + 0.1, ya, yb + 0.28, z0 + inset, z1 - inset)
            else:
                yield 'roof_ridge', block(x0 + inset, x1 - inset, ya, yb + 0.28, z0 - 0.1, z1 + 0.1)
        else:
            # Paired left/right hollow corbel ledges leaving interior vault ceiling open underneath
            thick = max(0.55, width * 0.22 - c * 0.04)
            if axis == 'x':
                yield rrole, block(x0 - 0.12, x1 + 0.12, ya, yb, z0 + inset - 0.12, z0 + inset + thick)
                yield rrole, block(x0 - 0.12, x1 + 0.12, ya, yb, z1 - inset - thick, z1 - inset + 0.12)
            else:
                yield rrole, block(x0 + inset - 0.12, x0 + inset + thick, ya, yb, z0 - 0.12, z1 + 0.12)
                yield rrole, block(x1 - inset - thick, x1 - inset + 0.12, ya, yb, z0 - 0.12, z1 + 0.12)


def _gopura_pavilion(cx, cz, y_base, size, h_wall, h_roof):
    """Cardinal or corner Khmer gopura entry pavilion with tiered corbelled roof & pediments."""
    hs = size * 0.5
    door = size * 0.24
    # Four corner masonry piers leaving cruciform axial passages open
    for sx in (-1, 1):
        for sz in (-1, 1):
            xa, xb = (door, hs) if sx > 0 else (-hs, -door)
            za, zb = (door, hs) if sz > 0 else (-hs, -door)
            yield 'sandstone', block(cx + xa, cx + xb, y_base, y_base + h_wall, cz + za, cz + zb)
    # Molded cornice
    yield 'sandstone_light', block(cx - hs - 0.3, cx + hs + 0.3, y_base + h_wall, y_base + h_wall + 0.55,
                                   cz - hs - 0.3, cz + hs + 0.3)
    # Three-tiered redented Khmer pyramid roof with carved frontons
    y_c = y_base + h_wall + 0.55
    for tier in range(4):
        sc = 1.0 - tier * 0.21
        th = h_roof * (0.32 - tier * 0.04)
        yield from _redented_tier(cx, cz, y_c, y_c + th, hs * sc * 1.08,
                                  role='roof_tile' if tier % 2 == 0 else 'carving',
                                  trim_role='sandstone_light')
        y_c += th
    yield 'gold', cylinder_y(0.32, y_c, y_c + 1.4, cx, cz, sections=10, r_top=0.08)


def _steep_staircase(x_top, z_top, y_bot, y_top, run, width, direction):
    """Steep Khmer temple-mountain stone staircase with stepped cheek balustrades.

    direction is one of ('+x', '-x', '+z', '-z') pointing DOWNWARD away from the upper terrace.
    """
    n_steps = max(8, int((y_top - y_bot) * 2.1))
    dy = (y_top - y_bot) / n_steps
    dr = run / n_steps
    hw = width * 0.5
    cw = 0.58  # cheek balustrade width

    for k in range(n_steps):
        ya = y_bot
        yb = y_top - k * dy
        r0 = k * dr
        r1 = (k + 1) * dr
        role = 'sandstone_light' if k % 2 == 0 else 'sandstone'
        if direction == '+x':
            yield role, block(x_top + r0, x_top + r1, ya, yb, z_top - hw, z_top + hw)
            for sz in (-1, 1):
                zc = z_top + sz * (hw + cw * 0.5)
                yield 'carving', block(x_top + r0, x_top + r1, ya, yb + 0.72, zc - cw * 0.5, zc + cw * 0.5)
        elif direction == '-x':
            yield role, block(x_top - r1, x_top - r0, ya, yb, z_top - hw, z_top + hw)
            for sz in (-1, 1):
                zc = z_top + sz * (hw + cw * 0.5)
                yield 'carving', block(x_top - r1, x_top - r0, ya, yb + 0.72, zc - cw * 0.5, zc + cw * 0.5)
        elif direction == '+z':
            yield role, block(x_top - hw, x_top + hw, ya, yb, z_top + r0, z_top + r1)
            for sx in (-1, 1):
                xc = x_top + sx * (hw + cw * 0.5)
                yield 'carving', block(xc - cw * 0.5, xc + cw * 0.5, ya, yb + 0.72, z_top + r0, z_top + r1)
        elif direction == '-z':
            yield role, block(x_top - hw, x_top + hw, ya, yb, z_top - r1, z_top - r0)
            for sx in (-1, 1):
                xc = x_top + sx * (hw + cw * 0.5)
                yield 'carving', block(xc - cw * 0.5, xc + cw * 0.5, ya, yb + 0.72, z_top - r1, z_top - r0)


def _outer_terrace_and_tier1():
    """Broad laterite/sandstone platform, West Naga causeway, and Tier 1 outer bas-relief gallery."""
    # Broad stepped base platform
    yield 'laterite', block(-52.0, 52.0, -2.0, -0.8, -52.0, 52.0)
    yield 'plinth', block(-50.0, 50.0, -0.8, 0.0, -50.0, 50.0)
    # Tier 1 raised gallery podium (44.8 x 44.8 m, y = 0.0..2.2 m) with lotus plinth moldings
    yield 'laterite', block(-45.4, 45.4, 0.0, 0.9, -45.4, 45.4)
    yield 'sandstone_dark', block(-44.8, 44.8, 0.9, 1.65, -44.8, 44.8)
    yield 'sandstone_light', block(-45.1, 45.1, 1.65, 2.2, -45.1, 45.1)

    # Grand West Naga Causeway approaching Tier 1 West Gopura (x = -62..-45)
    yield 'sandstone', block(-62.0, -45.0, -0.8, 0.6, -5.2, 5.2)
    yield 'sandstone_light', block(-62.0, -45.0, 0.6, 1.0, -4.4, 4.4)
    for sz in (-1, 1):
        zc = sz * 4.8
        yield 'carving', block(-62.0, -45.0, 1.0, 1.75, zc - 0.42, zc + 0.42)
        # Rising seven-headed Naga hood terminals at causeway entrance
        yield 'antefix', block(-62.4, -60.8, 1.0, 3.6, zc - 0.85, zc + 0.85)
    # Steps up from West causeway to Tier 1 podium
    yield from _steep_staircase(-45.1, 0.0, 0.6, 2.2, 3.2, 5.4, '-x')
    yield from _steep_staircase(45.1, 0.0, 0.0, 2.2, 3.6, 4.8, '+x')
    yield from _steep_staircase(0.0, -45.1, 0.0, 2.2, 3.6, 4.8, '-z')
    yield from _steep_staircase(0.0, 45.1, 0.0, 2.2, 3.6, 4.8, '+z')

    # Tier 1 Outer Concentric Gallery (r_out = 44.0, r_in = 39.0, y_floor = 2.2)
    r_out, r_in = 44.0, 39.0
    gop = 4.6
    # Four sides split around cardinal gopuras and corner pavilions
    for s in (-1, 1):
        za, zb = (r_in, r_out) if s > 0 else (-r_out, -r_in)
        o_side = 'outer' if s > 0 else 'inner'
        yield from _corbel_vault_gallery_segment(-r_in, -gop, za, zb, 2.2, 4.2, 2.6, axis='x', open_side=o_side, n_bays=12)
        yield from _corbel_vault_gallery_segment(gop, r_in, za, zb, 2.2, 4.2, 2.6, axis='x', open_side=o_side, n_bays=12)

        xa, xb = (r_in, r_out) if s > 0 else (-r_out, -r_in)
        yield from _corbel_vault_gallery_segment(xa, xb, -r_in, -gop, 2.2, 4.2, 2.6, axis='z', open_side=o_side, n_bays=12)
        yield from _corbel_vault_gallery_segment(xa, xb, gop, r_in, 2.2, 4.2, 2.6, axis='z', open_side=o_side, n_bays=12)

    # 4 cardinal gopuras + 4 corner pavilions on Tier 1
    for gx, gz in ((41.5, 0.0), (-41.5, 0.0), (0.0, 41.5), (0.0, -41.5)):
        yield from _gopura_pavilion(gx, gz, 2.2, 9.2, 4.8, 5.2)
    for sx in (-1, 1):
        for sz in (-1, 1):
            yield from _gopura_pavilion(sx * 41.5, sz * 41.5, 2.2, 7.6, 4.5, 4.6)

    # Preah Poan Cruciform Cloister on West terrace connecting Tier 1 (-39.0) to Tier 2 (-27.8)
    # Framing 4 sunken square reflection basins!
    yield from _corbel_vault_gallery_segment(-39.0, -27.8, -2.4, 2.4, 2.2, 4.0, 2.3, axis='x', open_side='both', n_bays=5)
    yield from _corbel_vault_gallery_segment(-35.4, -31.2, -14.5, -2.4, 2.2, 4.0, 2.3, axis='z', open_side='both', n_bays=5)
    yield from _corbel_vault_gallery_segment(-35.4, -31.2, 2.4, 14.5, 2.2, 4.0, 2.3, axis='z', open_side='both', n_bays=5)
    yield from _gopura_pavilion(-33.3, 0.0, 2.2, 6.4, 4.4, 3.8)
    # Twin freestanding sandstone Library pavilions in the outer courtyard
    for sz in (-1, 1):
        yield from _gopura_pavilion(-22.0, sz * 32.5, 2.2, 5.8, 3.8, 3.6)


def _tier2_middle_gallery():
    """Tier 2 raised sandstone terrace (28 x 28 m, y = 2.2..6.8) and middle concentric gallery."""
    # Molded stepped retaining terrace (3 courses)
    for k, (pad, ya, yb, role) in enumerate([
        (28.6, 2.2, 3.6, 'laterite'),
        (28.0, 3.6, 5.8, 'sandstone_dark'),
        (28.3, 5.8, 6.8, 'sandstone_light'),
    ]):
        yield role, block(-pad, pad, ya, yb, -pad, pad)

    # Steep axial staircases climbing from Tier 1 court (y=2.2) up to Tier 2 (y=6.8)
    yield from _steep_staircase(-28.3, 0.0, 2.2, 6.8, 4.2, 4.4, '-x')
    yield from _steep_staircase(28.3, 0.0, 2.2, 6.8, 4.2, 4.2, '+x')
    yield from _steep_staircase(0.0, -28.3, 2.2, 6.8, 4.2, 4.2, '-z')
    yield from _steep_staircase(0.0, 28.3, 2.2, 6.8, 4.2, 4.2, '+z')

    # Tier 2 Concentric Gallery (r_out = 27.6, r_in = 23.4, y_floor = 6.8)
    r_out, r_in = 27.6, 23.4
    gop = 3.8
    for s in (-1, 1):
        za, zb = (r_in, r_out) if s > 0 else (-r_out, -r_in)
        o_side = 'inner' if s > 0 else 'outer'  # Tier 2 opens inward onto the Bakan court
        yield from _corbel_vault_gallery_segment(-r_in, -gop, za, zb, 6.8, 4.0, 2.4, axis='x', open_side=o_side, n_bays=8)
        yield from _corbel_vault_gallery_segment(gop, r_in, za, zb, 6.8, 4.0, 2.4, axis='x', open_side=o_side, n_bays=8)

        xa, xb = (r_in, r_out) if s > 0 else (-r_out, -r_in)
        yield from _corbel_vault_gallery_segment(xa, xb, -r_in, -gop, 6.8, 4.0, 2.4, axis='z', open_side=o_side, n_bays=8)
        yield from _corbel_vault_gallery_segment(xa, xb, gop, r_in, 6.8, 4.0, 2.4, axis='z', open_side=o_side, n_bays=8)

    # 4 cardinal Tier 2 gopuras + 4 corner Tier 2 miniature prasat turrets
    for gx, gz in ((25.5, 0.0), (-25.5, 0.0), (0.0, 25.5), (0.0, -25.5)):
        yield from _gopura_pavilion(gx, gz, 6.8, 7.6, 4.6, 4.6)
    for sx in (-1, 1):
        for sz in (-1, 1):
            yield from prasat_tower(sx * 25.5, sz * 25.5, 6.8, 3.0, 12.2, 4, hollow=False)


def _bakan_pyramid_and_quincunx():
    """Steep Bakan upper temple-mountain pyramid (y=6.8..16.4), 12 staircases, cruciform cloister, and 5 Lotus Prasats."""
    # Steeply stepped Bakan sandstone pyramid base (4 richly molded terrace levels)
    tiers = [
        (19.2, 6.8, 8.8, 'laterite', 'sandstone_dark'),
        (18.4, 8.8, 11.4, 'sandstone', 'sandstone_dark'),
        (17.7, 11.4, 14.2, 'sandstone', 'carving'),
        (17.2, 14.2, 16.4, 'sandstone_light', 'carving'),
    ]
    for r, ya, yb, role, trim in tiers:
        yield role, block(-r, r, ya, yb - 0.45, -r, r)
        yield trim, block(-r - 0.35, r + 0.35, yb - 0.45, yb, -r - 0.35, r + 0.35)
        # Decorative redented corner pilasters along pyramid walls
        for sx in (-1, 1):
            for sz in (-1, 1):
                yield 'sandstone_light', block(sx * (r - 1.2) - 0.7, sx * (r - 1.2) + 0.7, ya, yb,
                                               sz * (r - 0.1) - 0.5, sz * (r - 0.1) + 0.5)
                yield 'sandstone_light', block(sx * (r - 0.1) - 0.5, sx * (r - 0.1) + 0.5, ya, yb,
                                               sz * (r - 1.2) - 0.7, sz * (r - 1.2) + 0.7)

    # 12 Dramatic Steep Bakan Staircases (central axial + 2 flanking staircases on each of 4 sides!)
    for offset, w in ((0.0, 3.8), (-9.2, 2.4), (9.2, 2.4)):
        yield from _steep_staircase(-17.4, offset, 6.8, 16.4, 5.4, w, '-x')
        yield from _steep_staircase(17.4, offset, 6.8, 16.4, 5.4, w, '+x')
        yield from _steep_staircase(offset, -17.4, 6.8, 16.4, 5.4, w, '-z')
        yield from _steep_staircase(offset, 17.4, 6.8, 16.4, 5.4, w, '+z')

    # Upper Bakan perimeter gallery (r_out = 16.4, r_in = 12.8, y_floor = 16.4)
    r_out, r_in = 16.4, 12.8
    gop = 3.2
    for s in (-1, 1):
        za, zb = (r_in, r_out) if s > 0 else (-r_out, -r_in)
        yield from _corbel_vault_gallery_segment(-10.5, -gop, za, zb, CENTRAL_TOWER_BASE_Y, 3.8, 2.2, axis='x', open_side='both', n_bays=4)
        yield from _corbel_vault_gallery_segment(gop, 10.5, za, zb, CENTRAL_TOWER_BASE_Y, 3.8, 2.2, axis='x', open_side='both', n_bays=4)
        xa, xb = (r_in, r_out) if s > 0 else (-r_out, -r_in)
        yield from _corbel_vault_gallery_segment(xa, xb, -10.5, -gop, CENTRAL_TOWER_BASE_Y, 3.8, 2.2, axis='z', open_side='both', n_bays=4)
        yield from _corbel_vault_gallery_segment(xa, xb, gop, 10.5, CENTRAL_TOWER_BASE_Y, 3.8, 2.2, axis='z', open_side='both', n_bays=4)

    # Cruciform axial galleries linking the 4 Bakan gopuras straight into the Central Sanctuary Shrine
    yield from _corbel_vault_gallery_segment(5.6, 12.8, -2.2, 2.2, CENTRAL_TOWER_BASE_Y, 3.8, 2.2, axis='x', open_side='both', n_bays=3)
    yield from _corbel_vault_gallery_segment(-12.8, -5.6, -2.2, 2.2, CENTRAL_TOWER_BASE_Y, 3.8, 2.2, axis='x', open_side='both', n_bays=3)
    yield from _corbel_vault_gallery_segment(-2.2, 2.2, 5.6, 12.8, CENTRAL_TOWER_BASE_Y, 3.8, 2.2, axis='z', open_side='both', n_bays=3)
    yield from _corbel_vault_gallery_segment(-2.2, 2.2, -12.8, -5.6, CENTRAL_TOWER_BASE_Y, 3.8, 2.2, axis='z', open_side='both', n_bays=3)

    # 4 cardinal Bakan gopura entry portals
    for gx, gz in ((14.6, 0.0), (-14.6, 0.0), (0.0, 14.6), (0.0, -14.6)):
        yield from _gopura_pavilion(gx, gz, CENTRAL_TOWER_BASE_Y, 6.4, 4.4, 4.2)

    # Sacred Vishnu sandstone pedestal shrine inside the hollow central sanctuary chamber
    yield 'sandstone_light', block(-1.7, 1.7, CENTRAL_TOWER_BASE_Y, CENTRAL_TOWER_BASE_Y + 0.65, -1.7, 1.7)
    yield 'carving', block(-1.2, 1.2, CENTRAL_TOWER_BASE_Y + 0.65, CENTRAL_TOWER_BASE_Y + 1.45, -1.2, 1.2)
    yield 'gold', cylinder_y(0.65, CENTRAL_TOWER_BASE_Y + 1.45, CENTRAL_TOWER_BASE_Y + 3.4, 0.0, 0.0, sections=12, r_top=0.35)

    # QUINCUNX OF FIVE CORBELLED LOTUS-BUD PRASAT TOWERS
    # 1. Colossal Central Mount Meru Prasat (hollow corbelled interior, 9 lotus tiers, crown ~53 m)
    yield from prasat_tower(0.0, 0.0, CENTRAL_TOWER_BASE_Y, 6.6, 33.5, CENTRAL_TOWER_TIERS, hollow=True)
    # 2-5. Four Symmetric Corner Prasat Towers (7 lotus tiers each, crown ~41 m)
    for sx in (-1, 1):
        for sz in (-1, 1):
            yield from prasat_tower(
                sx * CORNER_TOWER_OFFSET, sz * CORNER_TOWER_OFFSET,
                CENTRAL_TOWER_BASE_Y, 4.4, 21.8, CORNER_TOWER_TIERS, hollow=False
            )


def members():
    """Yield watertight (role, Trimesh) sandstone masonry members of Angkor Wat."""
    yield from _outer_terrace_and_tier1()
    yield from _tier2_middle_gallery()
    yield from _bakan_pyramid_and_quincunx()
