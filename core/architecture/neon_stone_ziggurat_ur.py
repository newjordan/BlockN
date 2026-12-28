"""Great Ziggurat of Ur (Etemenniguru, Neo-Sumerian Mesopotamia, King Ur-Nammu, c. 2100 BCE).

Y-up, metres. Oriented with the monumental Triple Converging Ceremonial Stairway
facing +X (Northeast). Features three battered kiln-baked-brick stages articulated by
rhythmic vertical buttresses and drainage weeping slots over a coursed mudbrick core,
the iconic three converging baked-brick staircases meeting at a vaulted gate-bastion
atop Stage 1, the upper axial flight ascending through Stages 2 and 3, and the
crowning blue-glazed-brick Temple of Nanna (Moon God Shrine) at the summit.
"""
from math import pi

import numpy as np

from .kigumi import _U, _V, _W
from .neon_stone_monuments import (
    block,
    hex_solid,
    voussoir_arch,
)

# Three Ziggurat stage specs: (y0, y1, hx_bot, hz_bot, hx_top, hz_top, n_courses, n_x, n_z)
STAGE1 = (0.0, 11.2, 23.0, 32.5, 20.2, 29.7, 14, 14, 20)
STAGE2 = (11.2, 17.2, 14.8, 22.8, 13.2, 21.2, 8, 10, 16)
STAGE3 = (17.2, 21.4, 9.6, 15.2, 8.6, 14.2, 6, 8, 12)


def _battered_face_block(x0_b, x1_b, x0_t, x1_t, y0, y1, z0_b, z1_b, z0_t, z1_t):
    """Watertight battered Sumerian brick block interpolating cleanly between bottom (y0) and top (y1)."""
    x0 = x0_b + (x0_t - x0_b) * _V
    x1 = x1_b + (x1_t - x1_b) * _V
    z0 = z0_b + (z0_t - z0_b) * _V
    z1 = z1_b + (z1_t - z1_b) * _V
    x = x0 + (x1 - x0) * _U
    y = y0 + (y1 - y0) * _V
    z = z0 + (z1 - z0) * _W
    return hex_solid(np.column_stack((x, y, z)))


def _battered_stage(y0, y1, hx_b, hz_b, hx_t, hz_t, n_c, n_x, n_z, *, with_buttresses=True, core_hollow=False):
    """Yield watertight coursed battered kiln-baked-brick casing + buttresses + mudbrick core for one Ziggurat stage."""
    dh = (y1 - y0) / n_c
    th = 2.4  # thick kiln-baked brick casing laid in bitumen mortar!
    for c in range(n_c):
        ya = y0 + c * dh
        yb = ya + dh
        f0, f1 = c / n_c, (c + 1) / n_c
        hxa = hx_b + (hx_t - hx_b) * f0
        hxb = hx_b + (hx_t - hx_b) * f1
        hza = hz_b + (hz_t - hz_b) * f0
        hzb = hz_b + (hz_t - hz_b) * f1

        # East (+X) & West (-X) long battered baked-brick facades subdivided into n_z coursed blocks
        for sx in (-1, 1):
            for iz in range(n_z):
                u0, u1 = -1.0 + 2.0 * iz / n_z, -1.0 + 2.0 * (iz + 1) / n_z
                xa0, xa1 = (hxa - th, hxa) if sx > 0 else (-hxa, -hxa + th)
                xb0, xb1 = (hxb - th, hxb) if sx > 0 else (-hxb, -hxb + th)
                # Leave rhythmic narrow drainage weeping slots every 4th block on mid courses? No, keep solid + projecting buttress!
                role = 'brick_ochre' if (c + iz) % 3 == 0 else ('brick_baked' if (c + iz) % 2 == 0 else 'brick_warm')
                yield role, _battered_face_block(xa0, xa1, xb0, xb1, ya, yb,
                                                 u0 * hza, u1 * hza, u0 * hzb, u1 * hzb)
                # Projecting vertical Sumerian mudbrick buttress pilaster every 2nd bay!
                if with_buttresses and (iz % 2 == 0):
                    um = 0.5 * (u0 + u1)
                    du = 0.24 * (u1 - u0)
                    pa0, pa1 = (hxa - 0.05, hxa + 0.55) if sx > 0 else (-hxa - 0.55, -hxa + 0.05)
                    pb0, pb1 = (hxb - 0.05, hxb + 0.55) if sx > 0 else (-hxb - 0.55, -hxb + 0.05)
                    yield 'brick_light' if c % 2 == 0 else 'brick_ochre', _battered_face_block(
                        pa0, pa1, pb0, pb1, ya, yb, (um - du) * hza, (um + du) * hza, (um - du) * hzb, (um + du) * hzb
                    )

        # North (-Z) & South (+Z) battered baked-brick facades subdivided into n_x coursed blocks
        for sz in (-1, 1):
            for ix in range(n_x):
                u0, u1 = -1.0 + 2.0 * ix / n_x, -1.0 + 2.0 * (ix + 1) / n_x
                # Span cleanly between East & West inner faces (-hxa+th .. +hxa-th)
                x0_a = u0 * (hxa - th)
                x1_a = u1 * (hxa - th)
                x0_b = u0 * (hxb - th)
                x1_b = u1 * (hxb - th)
                za0, za1 = (hza - th, hza) if sz > 0 else (-hza, -hza + th)
                zb0, zb1 = (hzb - th, hzb) if sz > 0 else (-hzb, -hzb + th)
                role = 'brick_ochre' if (c + ix) % 3 == 0 else ('brick_baked' if (c + ix) % 2 == 0 else 'brick_warm')
                yield role, _battered_face_block(x0_a, x1_a, x0_b, x1_b, ya, yb, za0, za1, zb0, zb1)
                if with_buttresses and (ix % 2 == 0):
                    um = 0.5 * (u0 + u1)
                    du = 0.24 * (u1 - u0)
                    pa0, pa1 = (hza - 0.05, hza + 0.55) if sz > 0 else (-hza - 0.55, -hza + 0.05)
                    pb0, pb1 = (hzb - 0.05, hzb + 0.55) if sz > 0 else (-hzb - 0.55, -hzb + 0.05)
                    yield 'brick_light' if c % 2 == 0 else 'brick_ochre', _battered_face_block(
                        (um - du) * (hxa - th), (um + du) * (hxa - th), (um - du) * (hxb - th), (um + du) * (hxb - th),
                        ya, yb, pa0, pa1, pb0, pb1
                    )

    # Interior Sun-Dried Mudbrick Core + Paved Baked-Brick Terrace Deck!
    if core_hollow:
        # Leave a vaulted royal foundation chamber inside Stage 1 (x in [-6..+6], z in [-5..+5], y in [0..5.6]) visible in Section!
        yield 'mudbrick_core', block(-(hx_t - th), -6.0, y0, y1 - 0.45, -(hz_t - th), hz_t - th)
        yield 'mudbrick_core', block(6.0, hx_t - th, y0, y1 - 0.45, -(hz_t - th), hz_t - th)
        yield 'mudbrick_core', block(-6.0, 6.0, y0, y1 - 0.45, -(hz_t - th), -5.0)
        yield 'mudbrick_core', block(-6.0, 6.0, y0, y1 - 0.45, 5.0, hz_t - th)
        yield 'mudbrick_core', block(-6.0, 6.0, 5.8, y1 - 0.45, -5.0, 5.0)
        # Corbelled Sumerian baked-brick barrel vault arches roofing the interior foundation chamber!
        for k in range(5):
            vz = -4.2 + k * 2.1
            for _, m in voussoir_arch(0.0, 3.0, vz, 3.8, 4.6, 1.85, 9, axis='z'):
                yield 'brick_ochre', m
    else:
        yield 'mudbrick_core', block(-(hx_t - th), hx_t - th, y0, y1 - 0.45, -(hz_t - th), hz_t - th)
    # Baked-brick paved terrace floor & low crenellated Sumerian parapet rim
    yield 'brick_light', block(-hx_t, hx_t, y1 - 0.45, y1, -hz_t, hz_t)
    # Low parapet blocks along all 4 terrace edges!
    for k in range(n_z):
        za = -hz_t + k * (2.0 * hz_t / n_z)
        zb = za + (2.0 * hz_t / n_z) - 0.08
        if k % 2 == 0:
            yield 'brick_light', block(-hx_t, -hx_t + 0.65, y1, y1 + 0.72, za, zb)
            yield 'brick_light', block(hx_t - 0.65, hx_t, y1, y1 + 0.72, za, zb)
    for k in range(n_x):
        xa = -hx_t + k * (2.0 * hx_t / n_x)
        xb = xa + (2.0 * hx_t / n_x) - 0.08
        if k % 2 == 0:
            yield 'brick_light', block(xa, xb, y1, y1 + 0.72, -hz_t, -hz_t + 0.65)
            yield 'brick_light', block(xa, xb, y1, y1 + 0.72, hz_t - 0.65, hz_t)


def ziggurat_three_stages():
    """Three battered Sumerian baked-brick Ziggurat stages + crowning blue-glazed-brick Temple of Nanna!"""
    # Mesopotamian desert alluvial earth & sacred temenos court
    yield 'desert', block(-42.0, 62.0, -1.2, 0.0, -48.0, 48.0)

    yield from _battered_stage(*STAGE1, with_buttresses=True, core_hollow=True)
    yield from _battered_stage(*STAGE2, with_buttresses=True, core_hollow=False)
    yield from _battered_stage(*STAGE3, with_buttresses=True, core_hollow=False)

    # CROWNING BLUE-GLAZED-BRICK TEMPLE OF NANNA (MOON GOD SHRINE) atop Stage 3 (y = 21.4..27.4 m)!
    y_sh = 21.4
    hx_s, hz_s = 6.2, 9.4
    # Stepped bitumen-and-brick shrine plinth
    yield 'brick_dark', block(-hx_s - 0.6, hx_s + 0.6, y_sh, y_sh + 0.75, -hz_s - 0.6, hz_s + 0.6)
    # Hollow shrine walls clad in royal Neo-Sumerian cobalt/lapis-blue glazed brick with recessed vertical niches!
    n_sc = 6
    dy_s = 4.8 / n_sc
    for c in range(n_sc):
        ya = y_sh + 0.75 + c * dy_s
        yb = ya + dy_s
        # West rear wall + North & South niche walls
        for k in range(8):
            za = -hz_s + k * (2.0 * hz_s / 8.0)
            zb = za + (2.0 * hz_s / 8.0) - 0.03
            role = 'lapis_blue' if (c + k) % 2 == 0 else 'lapis_dark'
            yield role, block(-hx_s, -hx_s + 1.15, ya, yb, za, zb)
            # East shrine facade with tall central ceremonial sanctuary portal (z in [-2.0..+2.0], c < 4)!
            if not (c < 4 and abs(0.5 * (za + zb)) < 2.2):
                yield role, block(hx_s - 1.15, hx_s, ya, yb, za, zb)
        for k in range(6):
            xa = -hx_s + 1.15 + k * ((2.0 * hx_s - 2.3) / 6.0)
            xb = xa + ((2.0 * hx_s - 2.3) / 6.0) - 0.03
            role = 'lapis_blue' if (c + k) % 2 == 0 else 'lapis_dark'
            yield role, block(xa, xb, ya, yb, -hz_s, -hz_s + 1.15)
            yield role, block(xa, xb, ya, yb, hz_s - 1.15, hz_s)
    # Recessed vertical lapis-blue shrine pilasters + gilded frieze & flat crenellated roof!
    for pz in np.linspace(-hz_s + 0.8, hz_s - 0.8, 7):
        yield 'lapis_light', block(hx_s - 0.05, hx_s + 0.35, y_sh + 0.75, y_sh + 5.55, float(pz) - 0.42, float(pz) + 0.42)
        yield 'lapis_light', block(-hx_s - 0.35, -hx_s + 0.05, y_sh + 0.75, y_sh + 5.55, float(pz) - 0.42, float(pz) + 0.42)
    yield 'gold_frieze', block(-hx_s - 0.25, hx_s + 0.25, y_sh + 5.55, y_sh + 6.05, -hz_s - 0.25, hz_s + 0.25)
    yield 'brick_light', block(-hx_s - 0.1, hx_s + 0.1, y_sh + 5.15, y_sh + 5.65, -hz_s - 0.1, hz_s + 0.1)
    # Sacred Nanna Moon-God Altar Pedestal inside the summit shrine!
    yield 'gold_frieze', block(-3.2, -1.4, y_sh + 0.75, y_sh + 2.15, -1.4, 1.4)


def triple_converging_stairway():
    """The iconic Ur-Nammu Triple Converging Baked-Brick Stairway, Gate-House Bastion & Upper Axial Flights!"""
    # 1. CENTRAL MONUMENTAL PERPENDICULAR STAIRCASE projecting +28 m straight East (+X) from x = 21.0 to x = 49.0!
    n_csteps = 28
    y_s1 = STAGE1[1]  # 11.2 m
    for s in range(n_csteps):
        sy = (s + 1) * (y_s1 / n_csteps)
        x0 = 49.0 - (s + 1) * (28.0 / n_csteps)
        x1 = 49.0 - s * (28.0 / n_csteps)
        # Solid baked-brick stair step block grounded all the way to y = 0!
        yield 'brick_light' if s % 2 == 0 else 'brick_ochre', block(x0, x1 + 0.05, 0.0, sy, -3.1, 3.1)
        # Thick battered baked-brick stair cheek-walls (balustrades) rising 1.15 m above each tread!
        for sz in (-1, 1):
            za, zb = (3.1, 4.35) if sz > 0 else (-4.35, -3.1)
            yield 'brick_baked' if s % 2 == 0 else 'brick_warm', block(x0, x1 + 0.05, 0.0, sy + 1.15, za, zb)

    # 2. TWIN CONVERGING LATERAL STAIRCASES hugging the battered Northeast facade from z = +-31.5 inward to z = +-4.4!
    n_lsteps = 28
    for side_z in (-1, 1):
        for s in range(n_lsteps):
            sy = (s + 1) * (y_s1 / n_lsteps)
            f = (s + 0.5) / n_lsteps
            # Wall face at height sy sits around x ~ 23.0 - 2.8*(sy/11.2); stair hugs right outside it!
            x_in = 20.2
            x_out = 25.8
            za = side_z * (31.8 - s * (27.4 / n_lsteps))
            zb = side_z * (31.8 - (s + 1) * (27.4 / n_lsteps))
            z0_s, z1_s = min(za, zb), max(za, zb)
            yield 'brick_light' if s % 2 == 0 else 'brick_ochre', block(x_in, x_out, 0.0, sy, z0_s, z1_s + 0.04)
            # Outer balustrade parapet guarding each lateral staircase!
            yield 'brick_baked' if s % 2 == 0 else 'brick_warm', block(x_out, x_out + 1.15, 0.0, sy + 1.15, z0_s, z1_s + 0.04)

    # 3. TOWERING CENTRAL GATE-HOUSE BASTION where all THREE staircases converge atop Stage 1 (x = 18..26, z in [-5..+5])!
    # Massive corner gate piers + arched Sumerian portal crowning the Stage 1 landing (y = 11.2..16.8 m)!
    yield 'brick_ochre', block(19.5, 26.8, 0.0, y_s1, -4.8, 4.8)
    for sz in (-1, 1):
        za, zb = (2.6, 5.2) if sz > 0 else (-5.2, -2.6)
        yield 'brick_baked', block(19.6, 25.6, y_s1, y_s1 + 5.2, za, zb)
        yield 'brick_light', block(19.4, 25.8, y_s1 + 5.2, y_s1 + 5.9, za - 0.15, zb + 0.15)
    # Vaulted Sumerian baked-brick arch spanning the Gate-House convergence portal!
    for _, m in voussoir_arch(22.6, y_s1 + 2.6, 0.0, 2.5, 3.3, 5.6, 9, axis='x'):
        yield 'brick_ochre', m
    yield 'brick_light', block(19.5, 25.7, y_s1 + 5.4, y_s1 + 6.4, -5.3, 5.3)

    # 4. UPPER AXIAL CEREMONIAL STAIRCASES climbing cleanly from Gate-House across Stage 2 & Stage 3 to Temple of Nanna!
    # Flight 2 (Stage 1 y=11.2 -> Stage 2 y=17.2, x from 20.0 -> 13.0)
    for s in range(14):
        sy = y_s1 + (s + 1) * (6.0 / 14.0)
        x0 = 20.0 - (s + 1) * (7.0 / 14.0)
        x1 = 20.0 - s * (7.0 / 14.0)
        yield 'brick_light' if s % 2 == 0 else 'brick_ochre', block(x0, x1 + 0.05, y_s1, sy, -2.4, 2.4)
        for sz in (-1, 1):
            za, zb = (2.4, 3.25) if sz > 0 else (-3.25, -2.4)
            yield 'brick_baked', block(x0, x1 + 0.05, y_s1, sy + 0.95, za, zb)
    # Flight 3 (Stage 2 y=17.2 -> Stage 3 y=21.4, x from 13.0 -> 8.2)
    for s in range(10):
        sy = 17.2 + (s + 1) * (4.2 / 10.0)
        x0 = 13.0 - (s + 1) * (4.8 / 10.0)
        x1 = 13.0 - s * (4.8 / 10.0)
        yield 'brick_light' if s % 2 == 0 else 'brick_ochre', block(x0, x1 + 0.05, 17.2, sy, -2.0, 2.0)
        for sz in (-1, 1):
            za, zb = (2.0, 2.75) if sz > 0 else (-2.75, -2.0)
            yield 'brick_baked', block(x0, x1 + 0.05, 17.2, sy + 0.85, za, zb)


def members():
    """Yield watertight (role, Trimesh) baked-brick, mudbrick & lapis-glazed members of the Great Ziggurat of Ur."""
    yield from ziggurat_three_stages()
    yield from triple_converging_stairway()
