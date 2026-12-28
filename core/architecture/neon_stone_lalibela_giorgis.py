"""Bete Giyorgis (Church of Saint George) Monolithic Rock-Cut Cruciform Church (Lalibela, Ethiopia, c. 1200 CE).

Y-up, metres. Centered at (0, 0) at the bottom of the 24 x 24 x 13 m square
excavated volcanic-scoria tuff pit. Features a monolithic Greek-cross church on a
triple-stepped cruciform plinth, Aksumite corner-bossed blind lower windows,
ogee-arched upper windows, the world-famous triple nested relief Greek-cross roof,
hollow rock-cut cruciform sanctuary with carved crossing arches & Maqdas altar,
and the surrounding stratified crimson volcanic-tuff bedrock pit & entry trench.
"""
from math import cos, pi, sin, tau

import numpy as np

from .kigumi import _U, _V, _W
from .neon_stone_monuments import (
    block,
    cylinder_y,
    dome_course_block,
    hex_solid,
    rotate_y,
    voussoir_arch,
)

PIT_HALF = 12.2        # 24.4 x 24.4 m excavated square trench pit
PIT_DEPTH = 13.4       # rim of surrounding volcanic tuff plateau
ARM_HALF = 3.15        # half-width of each Greek-cross arm (6.3 m wide arms)
ARM_LEN = 6.30         # outer reach of each Greek-cross arm (12.6 m total span)
PLINTH_Y = 2.1
ROOF_Y = 12.8


def _greek_cross_slab(arm_l, arm_w, y0, y1, *, hollow_l=0.0, hollow_w=0.0, role='tuff'):
    """Greek-cross horizontal masonry layer (solid or hollow cruciform wall)."""
    if hollow_l <= 0.0:
        yield role, block(-arm_l, arm_l, y0, y1, -arm_w, arm_w)
        yield role, block(-arm_w, arm_w, y0, y1, -arm_l, -arm_w)
        yield role, block(-arm_w, arm_w, y0, y1, arm_w, arm_l)
    else:
        # Hollow Greek-cross walls built symmetrically from 4 rotated arm shells!
        t = arm_l - hollow_l
        def one_arm():
            # End wall at +Z (z = hollow_l..arm_l, x = -arm_w..+arm_w)
            yield role, block(-arm_w, arm_w, y0, y1, hollow_l, arm_l)
            # Side cheeks of +Z arm (x = ±hollow_w..±arm_w, z = arm_w..hollow_l)
            yield role, block(hollow_w, arm_w, y0, y1, hollow_w, hollow_l)
            yield role, block(-arm_w, -hollow_w, y0, y1, hollow_w, hollow_l)
        arm = list(one_arm())
        for k in range(4):
            yield from rotate_y(arm, k * 0.5 * pi)


def _aksumite_lower_window(x, y0, z_face, *, facing='+z'):
    """Iconic Ethiopian Aksumite 'monkey-head' blind window with 4 projecting corner bosses & relief cross."""
    def canonical():
        w, h = 0.56, 0.88
        # Recessed dark frame + inner carved Aksumite cross
        yield 'tuff_dark', block(-w, w, 0.0, h, -0.05, 0.14)
        yield 'tuff_light', block(-0.14, 0.14, 0.08, h - 0.08, 0.06, 0.24)
        yield 'tuff_light', block(-w + 0.08, w - 0.08, 0.34, 0.54, 0.06, 0.24)
        # Outer rectangular timber-imitating Aksumite frame bars + 4 projecting square corner bosses!
        yield 'carving', block(-w - 0.14, w + 0.14, -0.14, 0.04, 0.0, 0.22)
        yield 'carving', block(-w - 0.14, w + 0.14, h - 0.04, h + 0.14, 0.0, 0.22)
        yield 'carving', block(-w - 0.14, -w + 0.04, 0.0, h, 0.0, 0.22)
        yield 'carving', block(w - 0.04, w + 0.14, 0.0, h, 0.0, 0.22)
        for sx in (-1, 1):
            for sy in (0.0, h):
                yield 'tuff_light', block(sx * (w + 0.14) - 0.13, sx * (w + 0.14) + 0.13,
                                          sy - 0.13, sy + 0.13, 0.0, 0.32)

    rot_map = {'+z': 0.0, '-z': pi, '+x': -0.5 * pi, '-x': 0.5 * pi}
    yield from rotate_y(canonical(), rot_map[facing], shift=(x, y0, z_face))


def _ogee_upper_window(x, y0, z_face, *, facing='+z'):
    """Lalibela ogee-arched carved upper window crowned by sculpted floral finial."""
    def canonical():
        w, h = 0.48, 1.45
        # Deep window reveal + pierced cross tracery inside
        yield 'tuff_dark', block(-w, w, 0.0, h, -0.35, 0.12)
        yield 'tuff_light', block(-0.08, 0.08, 0.05, h - 0.1, -0.18, 0.08)
        yield 'tuff_light', block(-w + 0.05, w - 0.05, 0.65, 0.80, -0.18, 0.08)
        # Flanking carved stone jambs
        yield 'carving', block(-w - 0.18, -w, 0.0, h, 0.0, 0.24)
        yield 'carving', block(w, w + 0.18, 0.0, h, 0.0, 0.24)
        yield 'tuff_light', block(-w - 0.24, w + 0.24, -0.18, 0.04, 0.0, 0.28)
        # Ogee pointed hood molding + Lalibela trefoil finial crest!
        for step in range(4):
            sw = (w + 0.24) * (1.0 - step * 0.24)
            ya = h + step * 0.22
            yield 'tuff_light', block(-sw, sw, ya, ya + 0.22, 0.0, 0.28)
        yield 'carving', block(-0.18, 0.18, h + 0.88, h + 1.32, 0.04, 0.26)
        yield 'carving', block(-0.36, 0.36, h + 1.02, h + 1.18, 0.04, 0.26)

    rot_map = {'+z': 0.0, '-z': pi, '+x': -0.5 * pi, '-x': 0.5 * pi}
    yield from rotate_y(canonical(), rot_map[facing], shift=(x, y0, z_face))


def monolithic_cruciform_church():
    """Monolithic Greek-cross church of Bete Giyorgis with stepped plinth, Aksumite windows, interior & triple-cross roof!"""
    # 1. Triple-Stepped Cruciform Monolithic Plinth (y = 0.0..2.1 m)
    for step in range(3):
        pad = (2 - step) * 0.62
        ya = step * (PLINTH_Y / 3)
        yb = (step + 1) * (PLINTH_Y / 3)
        role = 'tuff_dark' if step == 0 else ('tuff' if step == 1 else 'tuff_light')
        yield from _greek_cross_slab(ARM_LEN + pad, ARM_HALF + pad, ya, yb, role=role)

    # West entry rock-cut stone steps ascending into the main West doorway (-X)
    for s in range(6):
        ya = s * (PLINTH_Y / 6)
        yield 'tuff_light', block(-ARM_LEN - 2.6 + s * 0.32, -ARM_LEN - 0.6, ya, ya + PLINTH_Y / 6, -1.35, 1.35)

    # 2. Monolithic Slightly-Battered Hollow Cruciform Walls (y = 2.1..12.8 m)
    # 12 horizontal carved courses with subtle inward batter + 3 projecting Aksumite stringcourses!
    wall_t = 1.05
    n_c = 12
    dh = (ROOF_Y - PLINTH_Y) / n_c
    for c in range(n_c):
        ya = PLINTH_Y + c * dh
        yb = ya + dh
        # Authentic subtle inward batter of 0.32 m from base to roof cornice!
        bat = 0.32 * (c / n_c)
        al = ARM_LEN - bat
        aw = ARM_HALF - bat
        hl = al - wall_t
        hw = aw - wall_t
        role = 'tuff' if c % 2 == 0 else 'tuff_warm'

        # Leave West main doorway open on lower 4 courses (c < 4, x = -al..-hl, z in [-0.95, +0.95])!
        if c < 4:
            for k in range(4):
                def one_arm_door(has_door=(k == 1)):
                    if has_door:
                        yield role, block(-aw, -0.95, ya, yb, hl, al)
                        yield role, block(0.95, aw, ya, yb, hl, al)
                    else:
                        yield role, block(-aw, aw, ya, yb, hl, al)
                    yield role, block(hw, aw, ya, yb, hw, hl)
                    yield role, block(-aw, -hw, ya, yb, hw, hl)
                # Note: rotate_y(angle=+pi/2) maps +Z to -X (West)!
                yield from rotate_y(one_arm_door(), k * 0.5 * pi)
        else:
            yield from _greek_cross_slab(al, aw, ya, yb, hollow_l=hl, hollow_w=hw, role=role)

        # Three bold projecting horizontal Aksumite stringcourse bands wrapping all 12 corners of the cross!
        if c in (2, 6, 11):
            yield from _greek_cross_slab(al + 0.24, aw + 0.24, yb - 0.24, yb + 0.04,
                                         hollow_l=al - 0.15, hollow_w=aw - 0.15, role='tuff_light')

    # Sculpted Aksumite Monkey-Head Doorframe around the West Portal (-X)
    yield 'tuff_light', block(-ARM_LEN - 0.25, -ARM_LEN + 0.2, PLINTH_Y, PLINTH_Y + 3.65, -1.22, -0.92)
    yield 'tuff_light', block(-ARM_LEN - 0.25, -ARM_LEN + 0.2, PLINTH_Y, PLINTH_Y + 3.65, 0.92, 1.22)
    yield 'tuff_light', block(-ARM_LEN - 0.28, -ARM_LEN + 0.2, PLINTH_Y + 3.55, PLINTH_Y + 3.92, -1.45, 1.45)

    # 3. AKSUMITE LOWER WINDOWS & LALIBELA OGEE UPPER WINDOWS on ALL 4 Cross Arm Ends & 8 Flanks!
    for k in range(4):
        def arm_windows():
            # End face (+Z at z = ARM_LEN - 0.12): 3 upper ogee windows + 2 lower Aksumite blind windows (skip center if West door)
            for wx in (-1.65, 0.0, 1.65):
                yield from _ogee_upper_window(wx, 8.65, ARM_LEN - 0.22, facing='+z')
                if not (k == 1 and wx == 0.0):
                    yield from _aksumite_lower_window(wx, 4.95, ARM_LEN - 0.12, facing='+z')
            # Left & right flank faces of each cross arm (x = ±ARM_HALF, z = 4.65)
            yield from _ogee_upper_window(ARM_HALF - 0.22, 8.65, 4.65, facing='+x')
            yield from _ogee_upper_window(-(ARM_HALF - 0.22), 8.65, 4.65, facing='-x')
            yield from _aksumite_lower_window(ARM_HALF - 0.12, 4.95, 4.65, facing='+x')
            yield from _aksumite_lower_window(-(ARM_HALF - 0.12), 4.95, 4.65, facing='-x')
        yield from rotate_y(arm_windows(), k * 0.5 * pi)

    # 4. WORLD-FAMOUS TRIPLE NESTED RELIEF GREEK-CROSS ROOF (y = 12.6..13.55 m)!
    # Roof base closing the hollow monolithic sanctuary cleanly
    al_r, aw_r = ARM_LEN - 0.32, ARM_HALF - 0.32
    yield from _greek_cross_slab(al_r, aw_r, ROOF_Y - 0.65, ROOF_Y, role='tuff_warm')
    # Three nested concentric relief Greek-Cross ribs carved proud of the flat monolithic roof crown!
    # Outer cross rib -> Middle cross rib -> Inner cross rib with recessed rainwater drainage channels between them!
    for rib_idx, (rl, rw, thick, h_rib, rrole) in enumerate([
        (al_r, aw_r, 0.52, 0.42, 'roof_cross'),
        (al_r - 1.15, aw_r - 0.92, 0.46, 0.56, 'tuff_light'),
        (al_r - 2.25, aw_r - 1.78, 0.42, 0.68, 'roof_cross'),
    ]):
        yield from _greek_cross_slab(rl, rw, ROOF_Y, ROOF_Y + h_rib,
                                     hollow_l=max(0.2, rl - thick), hollow_w=max(0.15, rw - thick), role=rrole)
    # Central Greek-cross boss carved at the very heart of the nested roof crosses
    yield 'tuff_light', block(-0.45, 0.45, ROOF_Y, ROOF_Y + 0.72, -1.15, 1.15)
    yield 'tuff_light', block(-1.15, 1.15, ROOF_Y, ROOF_Y + 0.72, -0.45, 0.45)
    # Projecting monolithic stone rainwater spouts at the 4 re-entrant corners of the roof
    for sx in (-1, 1):
        for sz in (-1, 1):
            yield 'tuff_light', block(sx * aw_r - 0.35, sx * aw_r + 0.35, ROOF_Y - 0.35, ROOF_Y + 0.05,
                                      sz * aw_r - 0.35, sz * aw_r + 0.35)

    # 5. HOLLOW ROCK-CUT INTERIOR CRUCIFORM SANCTUARY: 4 Crossing Piers, Carved Arches & Sacred Maqdas Altar!
    # Four monolithic inner crossing piers at (±1.85, ±1.85) carrying 4 semicircular rock-cut crossing arches!
    for sx in (-1, 1):
        for sz in (-1, 1):
            px, pz = sx * 1.85, sz * 1.85
            yield 'tuff_light', block(px - 0.45, px + 0.45, PLINTH_Y, PLINTH_Y + 0.5, pz - 0.45, pz + 0.45)
            yield 'tuff_warm', block(px - 0.35, px + 0.35, PLINTH_Y + 0.5, 7.6, pz - 0.35, pz + 0.35)
            yield 'carving', block(px - 0.48, px + 0.48, 7.6, 8.05, pz - 0.48, pz + 0.48)
    for sz in (-1, 1):
        yield from voussoir_arch(0.0, 8.05, sz * 1.85, 1.45, 1.92, 0.68, 9, axis='z', role='tuff_light')
    for sx in (-1, 1):
        yield from voussoir_arch(sx * 1.85, 8.05, 0.0, 1.45, 1.92, 0.68, 9, axis='x', role='tuff_light')
    # Carved rock-cut central crossing cupola vault (y = 9.8..12.1) over the sanctuary
    for j in range(5):
        p0, p1 = j * (0.45 * pi / 5), (j + 1) * (0.45 * pi / 5)
        for i in range(16):
            a0, a1 = i * tau / 16, (i + 1) * tau / 16
            yield 'tuff_light' if j % 2 == 0 else 'tuff_warm', dome_course_block(
                0.0, 9.8, 0.0,
                1.85 * cos(p0), 2.1 * sin(p0), 2.25 * cos(p0), 2.35 * sin(p0),
                1.85 * cos(p1), 2.1 * sin(p1), 2.25 * cos(p1), 2.35 * sin(p1),
                a0, a1,
            )
    # Sacred Ethiopian Maqdas / Tabot Sanctuary Altar in the East arm (+X)
    yield 'tuff_light', block(2.6, 4.6, PLINTH_Y, PLINTH_Y + 0.45, -1.4, 1.4)
    yield 'gold', block(3.1, 4.2, PLINTH_Y + 0.45, PLINTH_Y + 1.65, -0.75, 0.75)


def _sunken_volcanic_tuff_pit():
    """Excavated 24 x 24 x 13.4 m square crimson volcanic-scoria pit, baptismal pool, caves & West approach trench!"""
    ph = PIT_HALF   # 12.2 m
    outer = 23.5    # outer volcanic plateau massif edge

    # Excavated rock pit courtyard floor (y = -1.2..0.0) + sunken rectangular baptismal pool in NE corner!
    yield 'pit_floor', block(-outer, outer, -1.2, 0.0, -outer, outer)
    yield 'tuff_dark', block(6.8, 10.6, -0.02, 0.35, -10.4, -7.2)
    yield 'water', block(7.2, 10.2, 0.02, 0.28, -10.0, -7.6)

    # Living Stratified Crimson-Terracotta Ethiopian Volcanic Scoria Bedrock Walls framing the 13.4 m deep pit!
    # Built in 24 fine volcanic tuff strata beds (0.56 m thick) segmented cleanly around all 4 sides,
    # leaving a narrow deep West (-X) rock-cut entry trench (z in [-1.5, +1.5]) and recessed hermit caves!
    strata = ('rock_a', 'rock_b', 'rock_c', 'rock_d', 'rock_b', 'rock_a')
    n_s = 36
    dy = PIT_DEPTH / n_s

    for k in range(n_s):
        ya = k * dy
        yb = ya + dy
        role = strata[k % len(strata)]
        wave = 0.28 * sin(k * 0.42)

        # North (-Z) and South (+Z) full-width bedrock flanks (x = -outer..+outer, |z| = ph..outer)
        xs = np.linspace(-outer, outer, 17)
        for sz in (-1, 1):
            for ix in range(16):
                xa, xb = float(xs[ix]), float(xs[ix + 1])
                xm = 0.5 * (xa + xb)
                # Carve recessed hermit burial cave niches along the lower East/North pit wall (y = 0.6..3.8)!
                cave_recess = 1.6 if (sz < 0 and 0.6 <= ya <= 3.6 and abs(abs(xm) - 5.0) < 2.2) else 0.0
                z_in = sz * (ph + cave_recess + 0.14 * cos(ix * 1.1 + k * 0.35))
                z_mid = sz * (0.5 * (ph + outer))
                z_out = sz * (outer + wave)
                za, zb = min(z_in, z_mid), max(z_in, z_mid)
                yield strata[(k + ix) % len(strata)], block(xa, xb, ya, yb, za, zb)
                za2, zb2 = min(z_mid, z_out), max(z_mid, z_out)
                yield strata[(k + ix + 2) % len(strata)], block(xa, xb, ya, yb, za2, zb2)

        # East (+X) and West (-X) bedrock flanks (|x| = ph..outer, z = -ph..+ph)
        zs = np.linspace(-ph, ph, 11)
        for sx in (-1, 1):
            for iz in range(10):
                za, zb = float(zs[iz]), float(zs[iz + 1])
                zm = 0.5 * (za + zb)
                # Carve the deep narrow rock-cut West ceremonial approach trench through the West cliff (sx < 0, |z| < 1.6)!
                if sx < 0 and abs(zm) < 1.65 and ya < PIT_DEPTH - 2.4:
                    continue
                x_in = sx * (ph + 0.14 * sin(iz * 1.2 + k * 0.35))
                x_out = sx * (outer + wave)
                xa, xb = min(x_in, x_out), max(x_in, x_out)
                yield strata[(k + iz + 1) % len(strata)], block(xa, xb, ya, yb, za, zb)

    # Low rock-cut stone safety parapet rim & top weathered volcanic plateau cap around the pit mouth
    for sx in (-1, 1):
        xa, xb = (ph, ph + 0.85) if sx > 0 else (-ph - 0.85, -ph)
        yield 'rock_c', block(xa, xb, PIT_DEPTH, PIT_DEPTH + 0.55, -ph - 0.85, ph + 0.85)
    for sz in (-1, 1):
        za, zb = (ph, ph + 0.85) if sz > 0 else (-ph - 0.85, -ph)
        yield 'rock_c', block(-ph, ph, PIT_DEPTH, PIT_DEPTH + 0.55, za, zb)


def members():
    """Yield watertight (role, Trimesh) crimson volcanic-tuff members of Bete Giyorgis, Lalibela."""
    yield from monolithic_cruciform_church()
    yield from _sunken_volcanic_tuff_pit()
