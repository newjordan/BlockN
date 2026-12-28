"""Isfahan Shah Mosque Four-Iwan Turquoise Court (Safavid Persia, 1611-1629 CE).

Y-up, metres. Centered on the central reflecting-pool courtyard (sahn).
North entrance pishtaq at -X; South Qibla iwan, twin turquoise minarets,
and double-shell bulbous sanctuary dome along +X; lateral iwans along ±Z.
"""
from math import cos, pi, sin, tau

import numpy as np

from .kigumi import _U, _V, _W
from .neon_stone_monuments import (
    block,
    cylinder_y,
    dome_course_block,
    hex_solid,
    mirror_parts,
    pointed_voussoir_arch,
    ring_wedge,
    rotate_y,
)

COURT_HALF = 24.0
DOME_CX = 43.0
INNER_DOME_TOP_Y = 33.5
OUTER_DOME_TOP_Y = 51.5


def muqarnas_half_vault(cx, cy, cz, r_outer, rise, *, facing='+x', n_tiers=7):
    """Cascading 7-tier geometric honeycomb muqarnas stalactite half-dome vault.

    Built from staggered tapered corbel prisms stepping inward as they ascend,
    with hanging stalactite pendants and a fluted sunburst crown conch.
    facing in ('+x', '-x', '+z', '-z') indicates the open mouth direction.
    """
    # Build in canonical frame opening toward -X (so semicircular back sits in +X, angle in [-pi/2, +pi/2])
    def canonical():
        dy = rise / n_tiers
        cell_counts = [max(4, 14 - k) for k in range(n_tiers)]
        for k in range(n_tiers):
            t0 = k / float(n_tiers)
            t1 = (k + 1) / float(n_tiers)
            # Pointed-ogival vault profile shrinking smoothly from r_outer down to crown
            r_bot = r_outer * (1.0 - 0.80 * (t0 ** 1.25))
            r_top = r_outer * (1.0 - 0.80 * (t1 ** 1.25))
            ya = k * dy
            yb = (k + 1) * dy
            n_cells = cell_counts[k]
            span_a = pi
            da = span_a / n_cells
            # Stagger alternating courses by half a cell to produce true honeycomb muqarnas geometry
            phase = 0.5 * da if (k % 2 == 1) else 0.0
            for i in range(n_cells):
                a0 = -0.5 * pi + i * da + phase
                a1 = a0 + da
                # Clamp to [-pi/2, +pi/2]
                a0c = max(-0.5 * pi, a0)
                a1c = min(0.5 * pi, a1)
                if a1c - a0c < 0.06:
                    continue
                am = 0.5 * (a0c + a1c)
                # Outer faceted stalactite corbel shell: flares outward at top, hangs to crisp point at bottom
                r_in_bot = max(0.35, r_bot)
                r_in_top = max(0.25, r_top)
                r_back = r_outer + 0.55
                # Taper angular width slightly at bottom to form crisp faceted honeycomb shadows
                aw_bot = 0.36 * (a1c - a0c)
                aw_top = 0.48 * (a1c - a0c)
                ang = (am + (-aw_bot + 2.0 * aw_bot * _W) * (1.0 - _V)
                       + (-aw_top + 2.0 * aw_top * _W) * _V)
                r_in = r_in_bot + (r_in_top - r_in_bot) * _V
                r = r_in + (r_back - r_in) * _U
                y = ya + (yb - ya) * _V
                verts = np.column_stack((r * np.cos(ang), y, r * np.sin(ang)))
                role = ('muqarnas_gold' if (k + i) % 3 == 0 else
                        ('muqarnas_cobalt' if (k + i) % 3 == 1 else 'muqarnas_turq'))
                yield role, hex_solid(verts)

                # Hanging stalactite prism pendant dropping from the corbel lip of each cell
                if k > 0:
                    pr = max(0.32, r_in_bot + 0.12)
                    p_drop = dy * 0.42
                    paw = 0.20 * (a1c - a0c)
                    pa = am + (-paw + 2.0 * paw * _W) * (0.35 + 0.65 * _V)
                    prad = (pr - 0.24 * (0.25 + 0.75 * _V)) + 0.32 * _U
                    py = (ya - p_drop) + p_drop * _V
                    yield 'muqarnas_gold' if k % 2 else 'muqarnas_turq', hex_solid(
                        np.column_stack((prad * np.cos(pa), py, prad * np.sin(pa)))
                    )

        # Sunburst fluted crown conch closing the apex
        r_cap = max(0.45, r_outer * 0.22)
        for i in range(6):
            a0 = -0.5 * pi + i * (pi / 6)
            a1 = -0.5 * pi + (i + 1) * (pi / 6)
            yield 'muqarnas_gold' if i % 2 == 0 else 'muqarnas_cobalt', ring_wedge(
                0.15, r_cap + 0.65, rise - 0.35, rise + 0.45, a0, a1
            )

    rot_map = {'-x': 0.0, '+x': pi, '-z': 0.5 * pi, '+z': -0.5 * pi}
    ang = rot_map[facing]
    yield from rotate_y(canonical(), ang, origin=(0.0, 0.0, 0.0), shift=(cx, cy, cz))


def _pishtaq_iwan(cx, cz, width, height, depth, *, facing='-x', grand=False):
    """Monumental Safavid Persian pishtaq frame with pointed portal arch, muqarnas vault, and spandrel mosaic."""
    # Build in canonical frame: front pishtaq face at x = 0 opening toward -X, recess going into +X (0..depth)
    def canonical():
        hw = width * 0.5
        arch_half = width * 0.34
        arch_spring = height * (0.44 if grand else 0.42)
        arch_rise = height * (0.34 if grand else 0.33)
        pier_w = hw - arch_half

        # Left & right flanking brick/tile pishtaq piers with two-tier recessed niches
        for sz in (-1, 1):
            za, zb = (arch_half, hw) if sz > 0 else (-hw, -arch_half)
            # Lower and upper masonry piers
            yield 'brick', block(0.0, depth, 0.0, height, za, zb)
            # Front recessed cobalt & turquoise tile mosaic panels on pier faces
            zm = 0.5 * (za + zb)
            pw = (zb - za) * 0.36
            yield 'cobalt', block(-0.22, 0.05, 1.4, arch_spring - 0.6, zm - pw, zm + pw)
            yield 'turquoise', block(-0.22, 0.05, arch_spring + 0.8, height - 2.4, zm - pw, zm + pw)
            # Projecting braided turquoise corner cable molding framing the pishtaq
            zc_edge = hw if sz > 0 else -hw
            yield 'turquoise', cylinder_y(0.42, 0.0, height, 0.0, zc_edge, sections=10)
            yield 'gold', cylinder_y(0.46, height - 1.2, height + 0.15, 0.0, zc_edge, sections=10)

        # Grand pointed pishtaq entrance arch voussoirs (front face at x = 0)
        yield from pointed_voussoir_arch(
            0.35, arch_spring, 0.0, arch_half, arch_rise, 0.85, 1.35, 9,
            axis='x', role='turquoise', keystone_role='gold'
        )
        # Spandrel masonry above the pointed arch up to the rectangular pishtaq parapet
        crown_y = arch_spring + arch_rise + 0.65
        n_sp = 6
        for k in range(n_sp):
            ya = arch_spring + k * ((crown_y - arch_spring) / n_sp)
            yb = arch_spring + (k + 1) * ((crown_y - arch_spring) / n_sp)
            # Approximate arch width at ya to keep arch opening clear!
            frac = min(1.0, max(0.0, (ya - arch_spring) / arch_rise))
            open_z = arch_half * ((1.0 - frac ** 1.35) ** 0.55)
            if open_z < arch_half - 0.15:
                for sz in (-1, 1):
                    za, zb = (open_z, arch_half + 0.2) if sz > 0 else (-arch_half - 0.2, -open_z)
                    yield 'cobalt' if k % 2 == 0 else 'spandrel_gold', block(-0.08, 1.1, ya, yb, za, zb)
        # Rectangular epigraphic frieze header & projecting cornice across top of pishtaq
        yield 'cobalt', block(-0.18, 1.4, crown_y, height - 1.35, -hw + 0.3, hw - 0.3)
        yield 'gold', block(-0.28, 1.5, height - 1.35, height - 0.55, -hw - 0.1, hw + 0.1)
        yield 'turquoise', block(-0.35, depth * 0.45, height - 0.55, height + 0.2, -hw - 0.25, hw + 0.25)

        # Back wall of iwan with inner pointed sanctuary doorway opening!
        door_w = arch_half * 0.54
        door_h = arch_spring * 0.72
        for sz in (-1, 1):
            za, zb = (door_w, arch_half + 0.2) if sz > 0 else (-arch_half - 0.2, -door_w)
            yield 'brick', block(depth - 1.1, depth, 0.0, arch_spring + 1.5, za, zb)
            yield 'cobalt', block(depth - 1.25, depth - 1.05, 1.0, arch_spring, za + 0.2, zb - 0.2)
        yield from pointed_voussoir_arch(
            depth - 0.65, door_h, 0.0, door_w, door_w * 0.95, 0.65, 1.25, 7,
            axis='x', role='turquoise', keystone_role='gold'
        )
        yield 'brick', block(depth - 1.1, depth, door_h + door_w * 0.85, crown_y + 1.0, -arch_half, arch_half)

        # Side walls inside the iwan recess with decorative recessed ceramic dado panels
        for sz in (-1, 1):
            za, zb = (arch_half - 0.15, arch_half + 0.15) if sz > 0 else (-arch_half - 0.15, -arch_half + 0.15)
            yield 'marble', block(0.4, depth - 1.1, 0.0, 1.8, za, zb)
            yield 'turquoise', block(0.4, depth - 1.1, 1.8, arch_spring, za, zb)

        # Cascading 7-tier geometric honeycomb MUQARNAS vault filling the upper iwan half-dome!
        yield from muqarnas_half_vault(
            0.55, arch_spring - 0.3, 0.0,
            min(arch_half - 0.1, depth - 1.3),
            arch_rise + 0.2,
            facing='-x',
            n_tiers=7 if grand else 6,
        )
        # Outer brick roof deck capping behind the pishtaq screen
        yield 'brick', block(1.1, depth, crown_y - 0.4, crown_y + 0.8, -hw + 0.4, hw - 0.4)

    rot_map = {'-x': 0.0, '+x': pi, '-z': 0.5 * pi, '+z': -0.5 * pi}
    yield from rotate_y(canonical(), rot_map[facing], origin=(0.0, 0.0, 0.0), shift=(cx, 0.0, cz))


def _safavid_minaret(cx, cz, y_base, height, r_base):
    """Slender turquoise-tiled Safavid Persian minaret with diamond tile bands & corbelled lantern."""
    # Octagonal marble/brick socle
    yield 'marble', cylinder_y(r_base * 1.18, y_base, y_base + 1.8, cx, cz, sections=8, r_top=r_base * 1.06)
    shaft_h = height - 8.5
    n_bands = 10
    dh = shaft_h / n_bands
    for b in range(n_bands):
        ya = y_base + 1.8 + b * dh
        yb = ya + dh
        r0 = r_base * (1.0 - 0.14 * (b / n_bands))
        r1 = r_base * (1.0 - 0.14 * ((b + 1) / n_bands))
        role = 'turquoise' if b % 3 == 0 else ('cobalt' if b % 3 == 1 else 'minaret_tile')
        yield role, cylinder_y(r0, ya, yb, cx, cz, sections=16, r_top=r1)
        # Raised gold-and-cobalt calligraphy collar every 3 courses
        if b % 3 == 2:
            yield 'gold', cylinder_y(r1 + 0.09, yb - 0.38, yb, cx, cz, sections=16)

    # Cantilevered muqarnas-corbelled balcony (guldasta)
    by = y_base + 1.8 + shaft_h
    br = r_base * 0.86
    for k in range(12):
        a0 = k * tau / 12
        a1 = a0 + 0.62 * (tau / 12)
        yield 'muqarnas_cobalt', ring_wedge(br - 0.05, br + 0.45, by - 1.1, by - 0.45, a0, a1, cx=cx, cz=cz)
        yield 'muqarnas_gold', ring_wedge(br - 0.05, br + 0.88, by - 0.45, by + 0.1, a0, a1, cx=cx, cz=cz)
    yield 'turquoise', cylinder_y(br + 0.96, by + 0.1, by + 0.48, cx, cz, sections=16)
    # Carved wooden/tiled balcony parapet + open pavilion columns
    for k in range(16):
        a0 = k * tau / 16
        a1 = (k + 1) * tau / 16 - 0.04
        yield 'cobalt', ring_wedge(br + 0.76, br + 0.94, by + 0.48, by + 1.75, a0, a1, cx=cx, cz=cz)
    # Top cylindrical lantern pavilion (guldasta) + turquoise cupola + golden finial
    for k in range(8):
        ang = k * tau / 8
        yield 'gold', cylinder_y(0.14, by + 0.48, by + 3.8, cx + (br * 0.72) * cos(ang), cz + (br * 0.72) * sin(ang), sections=8)
    yield 'turquoise', cylinder_y(br * 0.96, by + 3.8, by + 4.35, cx, cz, sections=16)
    for j in range(4):
        p0, p1 = j * (0.45 * pi / 4), (j + 1) * (0.45 * pi / 4)
        for i in range(12):
            a0, a1 = i * tau / 12, (i + 1) * tau / 12
            yield 'turquoise', dome_course_block(
                cx, by + 4.35, cz,
                br * 0.72 * cos(p0), 1.6 * sin(p0), br * 0.88 * cos(p0), 1.75 * sin(p0),
                br * 0.72 * cos(p1), 1.6 * sin(p1), br * 0.88 * cos(p1), 1.75 * sin(p1),
                a0, a1,
            )
    yield 'gold', cylinder_y(0.14, by + 5.9, by + 7.9, cx, cz, sections=10, r_top=0.05)


def _courtyard_and_arcades():
    """Sahn pavement, reflecting pool (howz), and four-sided two-story pointed-arch courtyard arcades."""
    # Base terrace plinth supporting entire mosque complex
    yield 'plinth', block(-37.0, 58.0, -1.6, -0.5, -35.0, 35.0)
    yield 'pavement', block(-35.5, 56.5, -0.5, 0.0, -33.5, 33.5)

    # Central axial reflecting pool (howz) with marble coping & serene turquoise water
    yield 'marble', block(-11.8, 11.8, 0.0, 0.55, -6.4, -5.7)
    yield 'marble', block(-11.8, 11.8, 0.0, 0.55, 5.7, 6.4)
    yield 'marble', block(-11.8, -11.1, 0.0, 0.55, -5.7, 5.7)
    yield 'marble', block(11.1, 11.8, 0.0, 0.55, -5.7, 5.7)
    yield 'water', block(-11.1, 11.1, 0.0, 0.34, -5.7, 5.7)
    # Central marble fountain basin inside the reflecting pool
    yield 'marble', cylinder_y(1.35, 0.0, 0.95, 0.0, 0.0, sections=12, r_top=1.55)
    yield 'turquoise', cylinder_y(0.45, 0.95, 1.55, 0.0, 0.0, sections=10, r_top=0.18)

    # Four-sided courtyard paving channels & garden beds framing the pool
    for sx in (-1, 1):
        for sz in (-1, 1):
            yield 'marble', block(sx * 16.5 - 3.2, sx * 16.5 + 3.2, 0.0, 0.12, sz * 15.0 - 4.2, sz * 15.0 + 4.2)

    # Two-story pointed-arch courtyard arcades between the four axial iwans
    # Each side has 4 bays on left of iwan and 4 bays on right of iwan (x or z in [9.2..24.0] and [-24.0..-9.2])
    def arcade_run(start, end, depth_pos, *, axis='x', inward_sign=-1):
        n_bays = 4
        bay = (end - start) / n_bays
        d_out = depth_pos - inward_sign * 4.8
        d0, d1 = min(depth_pos, d_out), max(depth_pos, d_out)
        # Back enclosure wall, gallery floor slab, and roof deck
        if axis == 'x':
            bz0, bz1 = (d1 - 0.9, d1) if inward_sign < 0 else (d0, d0 + 0.9)
            yield 'brick', block(start, end, 0.0, 11.4, bz0, bz1)
            yield 'brick', block(start, end, 5.4, 6.0, d0, d1)
            yield 'brick', block(start, end, 10.6, 11.3, d0, d1)
            # Epigraphic turquoise parapet frieze along courtyard edge
            fz0, fz1 = (depth_pos - 0.15, depth_pos + 0.85) if inward_sign < 0 else (depth_pos - 0.85, depth_pos + 0.15)
            yield 'cobalt', block(start, end, 10.4, 11.4, fz0, fz1)
            yield 'turquoise', block(start, end, 11.4, 11.95, fz0 - 0.1, fz1 + 0.1)
        else:
            bx0, bx1 = (d1 - 0.9, d1) if inward_sign < 0 else (d0, d0 + 0.9)
            yield 'brick', block(bx0, bx1, 0.0, 11.4, start, end)
            yield 'brick', block(d0, d1, 5.4, 6.0, start, end)
            yield 'brick', block(d0, d1, 10.6, 11.3, start, end)
            fx0, fx1 = (depth_pos - 0.15, depth_pos + 0.85) if inward_sign < 0 else (depth_pos - 0.85, depth_pos + 0.15)
            yield 'cobalt', block(fx0, fx1, 10.4, 11.4, start, end)
            yield 'turquoise', block(fx0 - 0.1, fx1 + 0.1, 11.4, 11.95, start, end)

        for k in range(n_bays):
            pa = start + k * bay
            pb = pa + bay
            pm = 0.5 * (pa + pb)
            pw = 0.52
            span_h = 0.5 * bay - pw
            if axis == 'x':
                pz0, pz1 = (depth_pos, depth_pos + 1.2) if inward_sign < 0 else (depth_pos - 1.2, depth_pos)
                pzc = 0.5 * (pz0 + pz1)
                # Pier + transverse partition wall
                yield 'brick', block(pa, pa + pw, 0.0, 10.6, pz0, pz1)
                yield 'brick', block(pb - pw, pb, 0.0, 10.6, pz0, pz1)
                yield 'brick', block(pa, pa + 0.45, 0.0, 10.6, d0, d1)
                # Lower & upper pointed arches with turquoise/gold spandrels
                yield from pointed_voussoir_arch(pm, 3.1, pzc, span_h, 2.0, 0.42, 1.15, 5, axis='z', role='turquoise')
                yield from pointed_voussoir_arch(pm, 8.2, pzc, span_h, 1.85, 0.40, 1.15, 5, axis='z', role='cobalt')
                yield 'spandrel_gold', block(pa + pw, pb - pw, 5.1, 5.8, pz0, pz1)
                yield 'cobalt', block(pa + pw, pb - pw, 9.9, 10.6, pz0, pz1)
            else:
                px0, px1 = (depth_pos, depth_pos + 1.2) if inward_sign < 0 else (depth_pos - 1.2, depth_pos)
                pxc = 0.5 * (px0 + px1)
                yield 'brick', block(px0, px1, 0.0, 10.6, pa, pa + pw)
                yield 'brick', block(px0, px1, 0.0, 10.6, pb - pw, pb)
                yield 'brick', block(d0, d1, 0.0, 10.6, pa, pa + 0.45)
                yield from pointed_voussoir_arch(pxc, 3.1, pm, span_h, 2.0, 0.42, 1.15, 5, axis='x', role='turquoise')
                yield from pointed_voussoir_arch(pxc, 8.2, pm, span_h, 1.85, 0.40, 1.15, 5, axis='x', role='cobalt')
                yield 'spandrel_gold', block(px0, px1, 5.1, 5.8, pa + pw, pb - pw)
                yield 'cobalt', block(px0, px1, 9.9, 10.6, pa + pw, pb - pw)

    # North (-X), South (+X), East (+Z), West (-Z) courtyard arcades framing the 4 iwans
    for seg in ((-COURT_HALF, -9.2), (9.2, COURT_HALF)):
        yield from arcade_run(seg[0], seg[1], COURT_HALF, axis='x', inward_sign=-1)
        yield from arcade_run(seg[0], seg[1], -COURT_HALF, axis='x', inward_sign=1)
        yield from arcade_run(seg[0], seg[1], COURT_HALF, axis='z', inward_sign=-1)
        yield from arcade_run(seg[0], seg[1], -COURT_HALF, axis='z', inward_sign=1)

    # Four chamfered corner courtyard bays closing the 4 arcade junctions cleanly
    for sx in (-1, 1):
        for sz in (-1, 1):
            xa, xb = (COURT_HALF, COURT_HALF + 4.8) if sx > 0 else (-COURT_HALF - 4.8, -COURT_HALF)
            za, zb = (COURT_HALF, COURT_HALF + 4.8) if sz > 0 else (-COURT_HALF - 4.8, -COURT_HALF)
            yield 'brick', block(xa, xb, 0.0, 11.4, za, zb)
            yield 'turquoise', block(xa - 0.1, xb + 0.1, 11.4, 11.95, za - 0.1, zb + 0.1)


def _double_shell_sanctuary_dome():
    """Square Qibla sanctuary chamber, corner squinches, mihrab, and iconic double-shell bulbous turquoise dome."""
    cx = DOME_CX  # +43.0
    half = 10.2   # interior prayer hall 20.4 x 20.4 m
    wall_t = 2.2
    y_wall = 20.5

    # Massive sanctuary chamber perimeter walls with wide pointed arches opening to flanking shabestans
    # Qibla East wall (+X = cx + half) with carved turquoise & gold Mihrab niche!
    qx = cx + half
    yield 'brick', block(qx, qx + wall_t, 0.0, y_wall, -half - wall_t, -2.6)
    yield 'brick', block(qx, qx + wall_t, 0.0, y_wall, 2.6, half + wall_t)
    yield 'brick', block(qx + 1.0, qx + wall_t, 0.0, y_wall, -2.6, 2.6)
    yield 'brick', block(qx, qx + wall_t, 10.5, y_wall, -2.8, 2.8)
    # Recessed Mihrab prayer niche on Qibla wall
    yield 'gold', block(qx - 0.15, qx + 1.0, 0.0, 0.5, -2.8, 2.8)
    yield 'turquoise', block(qx + 0.6, qx + 1.05, 0.5, 9.6, -2.4, 2.4)
    yield from pointed_voussoir_arch(qx + 0.35, 6.2, 0.0, 2.2, 3.0, 0.55, 0.9, 7, axis='x', role='gold')

    # North & South sanctuary walls (z = ±half) pierced by grand pointed arches into flanking prayer halls
    for sz in (-1, 1):
        za, zb = (half, half + wall_t) if sz > 0 else (-half - wall_t, -half)
        zc = 0.5 * (za + zb)
        yield 'brick', block(cx - half - wall_t, cx - 4.8, 0.0, y_wall, za, zb)
        yield 'brick', block(cx + 4.8, cx + half + wall_t, 0.0, y_wall, za, zb)
        yield from pointed_voussoir_arch(cx, 8.2, zc, 4.8, 5.8, 0.95, wall_t, 9, axis='z', role='turquoise', keystone_role='gold')
        yield 'brick', block(cx - 5.0, cx + 5.0, 14.4, y_wall, za, zb)
        yield 'cobalt', block(cx - 9.5, cx + 9.5, 18.2, 20.0, za - 0.1 * sz, zb + 0.1 * sz)

    # West sanctuary wall adjoining the back of the Qibla Iwan (x = cx - half - wall_t .. cx - half)
    wx = cx - half
    yield 'brick', block(wx - wall_t, wx, 0.0, y_wall, -half - wall_t, -4.4)
    yield 'brick', block(wx - wall_t, wx, 0.0, y_wall, 4.4, half + wall_t)
    yield from pointed_voussoir_arch(wx - 0.5 * wall_t, 8.2, 0.0, 4.4, 5.4, 0.9, wall_t, 9, axis='x', role='turquoise')
    yield 'brick', block(wx - wall_t, wx, 13.8, y_wall, -4.6, 4.6)

    # Interior octagonal squinch transition zone (y = 14.5..21.2) carrying the circular drum
    for k in range(4):
        ang = (k + 0.5) * 0.5 * pi
        sx, sz = cos(ang), sin(ang)
        # Stepped triangular corbelled squinch arches bridging each square corner
        for step in range(4):
            ya = 14.5 + step * 1.65
            yb = ya + 1.65
            r_sq = 13.4 - step * 0.95
            yield 'cobalt' if step % 2 == 0 else 'muqarnas_gold', ring_wedge(
                r_sq - 1.3, r_sq + 0.4, ya, yb, ang - 0.28, ang + 0.28, cx=cx, cz=0.0
            )

    # Square-to-drum exterior collar deck at y = 20.5..22.0
    for i in range(24):
        a0, a1 = i * tau / 24, (i + 1) * tau / 24
        yield 'brick', ring_wedge(9.4, 11.4, 20.2, 22.0, a0, a1, cx=cx)
        yield 'gold', ring_wedge(10.8, 11.55, 21.6, 22.15, a0, a1, cx=cx)

    # Tall Cylindrical Epigraphic Dome Drum (y = 22.0..30.6, R_in = 9.4, R_out = 10.6)
    # Pierced by 12 arched clerestory windows!
    n_seg = 24  # 12 windows + 12 piers
    for i in range(n_seg):
        a0, a1 = i * tau / n_seg, (i + 1) * tau / n_seg
        if i % 2 == 1:
            # Open window slot: lower epigraphic sill + upper turquoise lintel
            yield 'cobalt', ring_wedge(9.4, 10.6, 22.0, 24.4, a0, a1, cx=cx)
            yield 'cobalt', ring_wedge(9.4, 10.6, 28.4, 30.6, a0, a1, cx=cx)
        else:
            yield 'cobalt', ring_wedge(9.4, 10.6, 22.0, 25.0, a0, a1, cx=cx)
            yield 'turquoise', ring_wedge(9.4, 10.6, 25.0, 28.4, a0, a1, cx=cx)
            yield 'cobalt', ring_wedge(9.4, 10.6, 28.4, 30.6, a0, a1, cx=cx)
        # Golden-white Safavid calligraphy frieze ringing the top of the drum
        yield 'gold', ring_wedge(10.52, 10.75, 28.8, 29.8, a0, a1, cx=cx)

    # INNER STRUCTURAL BRICK & GOLD-MOSAIC DOME SHELL (y = 21.5..33.5, R = 9.4)
    n_in_rings = 9
    n_az = 32
    phis_in = np.linspace(0.0, 0.465 * pi, n_in_rings + 1)
    for j in range(n_in_rings):
        p0, p1 = float(phis_in[j]), float(phis_in[j + 1])
        r0, y0 = 9.4 * cos(p0), 11.8 * sin(p0)
        r1, y1 = 9.4 * cos(p1), 11.8 * sin(p1)
        th = 0.72
        for i in range(n_az):
            a0, a1 = i * tau / n_az, (i + 1) * tau / n_az
            role = 'muqarnas_gold' if (i + j) % 2 == 0 else 'cobalt'
            yield role, dome_course_block(
                cx, 21.5, 0.0,
                r0, y0, r0 + th * cos(p0), y0 + th * sin(p0),
                r1, y1, r1 + th * cos(p1), y1 + th * sin(p1),
                a0, a1,
            )
    yield 'gold', cylinder_y(1.3, 33.1, 33.8, cx, 0.0, sections=16)

    # AUTHENTIC PERSIAN DOUBLE-SHELL STRUCTURAL STIFFENING WEBS (khashkhashi) in the void y = 30.5..46.0!
    for k in range(8):
        ang = k * tau / 8
        for step in range(4):
            ya = 30.8 + step * 3.4
            yb = ya + 3.4
            r_in = max(1.2, 6.2 - step * 1.2)
            r_out = max(r_in + 1.4, 9.6 - step * 1.45)
            yield 'brick', ring_wedge(r_in, r_out, ya, yb, ang - 0.04, ang + 0.04, cx=cx)
    # Central timber/brick lantern post bracing inner crown to outer apex finial
    yield 'brick', cylinder_y(0.65, 33.6, 50.8, cx, 0.0, sections=12, r_top=0.42)

    # OUTER BULBOUS TURQUOISE-TILED SAFAVID DOME (y = 30.6..51.5)
    # Swells gently outward to R=10.65 at t=0.22 before curving smoothly to a pointed Safavid crown!
    def bulbous_profile(t):
        # t in [0, 1]
        if t <= 0.25:
            # Bulbous outward swell above cylindrical drum
            s = t / 0.25
            r = 9.95 + 0.85 * sin(0.5 * pi * s)
        else:
            # Pointed Persian ogival curve converging cleanly to apex
            s = (t - 0.25) / 0.75
            r = 10.80 * (cos(0.47 * pi * s) ** 0.88)
        y = 20.9 * (t ** 0.94)
        return r, y

    n_out_rings = 14
    ts = np.linspace(0.0, 0.965, n_out_rings + 1)
    for j in range(n_out_rings):
        t0, t1 = float(ts[j]), float(ts[j + 1])
        r0, y0 = bulbous_profile(t0)
        r1, y1 = bulbous_profile(t1)
        th0 = 0.88 - 0.34 * t0
        th1 = 0.88 - 0.34 * t1
        for i in range(n_az):
            a0, a1 = i * tau / n_az, (i + 1) * tau / n_az
            # Rhythmic Safavid turquoise + cobalt arabesque spiral bands!
            spiral = (i + j) % 4
            role = 'cobalt' if spiral == 0 else ('spandrel_gold' if (j in (1, 2) and i % 2 == 0) else 'turquoise')
            yield role, dome_course_block(
                cx, 30.6, 0.0,
                max(0.35, r0 - th0), y0, r0, y0,
                max(0.35, r1 - th1), y1, r1, y1,
                a0, a1,
            )

    # Outer dome apex cap & tall gleaming gilded bronze alem finial (y = 50.8..56.8)
    r_top, y_top = bulbous_profile(float(ts[-1]))
    apex_y = 30.6 + y_top
    yield 'turquoise', cylinder_y(r_top + 0.15, apex_y - 0.4, apex_y + 0.55, cx, 0.0, sections=16, r_top=0.45)
    yield 'gold', cylinder_y(0.42, apex_y + 0.55, apex_y + 1.5, cx, 0.0, sections=12, r_top=0.18)
    yield 'gold', cylinder_y(0.14, apex_y + 1.5, apex_y + 6.0, cx, 0.0, sections=10, r_top=0.06)
    for gy, gr in ((2.3, 0.54), (3.5, 0.42), (4.6, 0.28)):
        yield 'gold', cylinder_y(gr, apex_y + gy, apex_y + gy + 0.45, cx, 0.0, sections=12, r_top=gr * 0.7)


def _flanking_shabestans():
    """East and West domed winter prayer halls (shabestans) flanking the central Qibla sanctuary."""
    def south_wing():
        # Prayer hall wing spanning x = 32.8..55.2, z = 12.4..29.6
        # Exterior walls & rhythmic 3x2 grid of vaulted brick bays crowned by 6 shallow saucer domes!
        yield 'brick', block(32.8, 55.2, 0.0, 11.4, 28.4, 29.8)
        yield 'brick', block(53.8, 55.2, 0.0, 11.4, 12.2, 29.8)
        yield 'brick', block(32.8, 34.2, 0.0, 11.4, 12.2, 29.8)
        yield 'brick', block(32.8, 55.2, 10.6, 11.4, 12.2, 29.8)
        yield 'turquoise', block(32.7, 55.3, 11.4, 11.9, 28.4, 29.9)
        yield 'turquoise', block(53.8, 55.3, 11.4, 11.9, 12.2, 29.9)

        # Interior stone/brick piers supporting the 6 vaulted bays
        for px in (40.2, 47.6):
            yield 'brick', block(px - 0.7, px + 0.7, 0.0, 10.6, 20.2, 21.6)
        # 6 shallow brick-and-turquoise saucer domes on the shabestan roof
        for bx in (37.0, 44.0, 51.0):
            for bz in (16.4, 24.4):
                for j in range(4):
                    p0, p1 = j * (0.44 * pi / 4), (j + 1) * (0.44 * pi / 4)
                    for i in range(12):
                        a0, a1 = i * tau / 12, (i + 1) * tau / 12
                        yield 'brick' if j < 3 else 'turquoise', dome_course_block(
                            bx, 11.3, bz,
                            2.6 * cos(p0), 2.2 * sin(p0), 3.05 * cos(p0), 2.55 * sin(p0),
                            2.6 * cos(p1), 2.2 * sin(p1), 3.05 * cos(p1), 2.55 * sin(p1),
                            a0, a1,
                        )
                yield 'gold', cylinder_y(0.28, 13.7, 14.6, bx, bz, sections=8, r_top=0.08)

    wing = list(south_wing())
    yield from mirror_parts(wing, mz=False)
    yield from mirror_parts(wing, mz=True)


def members():
    """Yield watertight (role, Trimesh) masonry and glazed-tile members of Isfahan Shah Mosque."""
    yield from _courtyard_and_arcades()

    # 1. South Qibla Sanctuary Iwan (x = +24..+32.2, opening -X toward courtyard) — grandest iwan!
    yield from _pishtaq_iwan(COURT_HALF, 0.0, 18.6, 27.5, 8.2, facing='-x', grand=True)
    # Twin towering turquoise sanctuary minarets flanking the Qibla Iwan
    for sz in (-1, 1):
        yield from _safavid_minaret(COURT_HALF + 1.2, sz * 10.0, 12.0, 34.5, 1.55)

    # 2. North Entrance Pishtaq Portal (x = -24..-32.2):
    # Courtyard-facing North Iwan (+X) + grand outer entrance portal facing -X!
    yield from _pishtaq_iwan(-COURT_HALF, 0.0, 17.6, 23.5, 5.2, facing='+x', grand=False)
    yield from _pishtaq_iwan(-COURT_HALF - 9.4, 0.0, 18.4, 25.5, 4.6, facing='-x', grand=True)
    # Twin slender turquoise entrance minarets flanking the outer entrance pishtaq
    for sz in (-1, 1):
        yield from _safavid_minaret(-COURT_HALF - 8.2, sz * 9.8, 11.5, 29.0, 1.38)

    # 3. East & West Lateral Courtyard Iwans (z = ±24, opening inward toward the reflecting pool!)
    yield from _pishtaq_iwan(0.0, COURT_HALF, 15.2, 20.5, 6.8, facing='-z', grand=False)
    yield from _pishtaq_iwan(0.0, -COURT_HALF, 15.2, 20.5, 6.8, facing='+z', grand=False)

    # 4. Double-Shell Bulbous Turquoise Sanctuary Dome & Flanking Domed Shabestan Prayer Halls
    yield from _double_shell_sanctuary_dome()
    yield from _flanking_shabestans()
