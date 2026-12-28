"""China Fujian Chengqilou ("King of Tulou", 1709, UNESCO) — Four-Ring Concentric Circular Timber Fortress.

Monumental 54-metre concentric Hakka circular collective timber-and-rammed-earth fortress in Y-up metres:
- Four concentric nested architectural rings culminating in the central Hakka Ancestral Hall (Zutang):
  * Ring 1 (Outer 4-story defensive rammed-earth fortress ring, r = 24.5 m, 14 m high) with 36 radial
    China-fir timber gallery frames, 4 stacked circular open veranda balconies & sweeping circular tile roof
  * Ring 2 (2-story concentric circular timber apartment & veranda ring, r = 15.8 m)
  * Ring 3 (1-story circular granary & scholars' timber gallery ring, r = 9.8 m)
  * Ring 4 (Central crimson-and-gold ancestral hall pavilion with sweeping tiled roof in the courtyard heart!)
- Precision Hakka circular Tulou radial gallery beam, through-mortised fir column, ring sill & pin joinery!
"""
from math import cos, pi, sin

import numpy as np
import trimesh

from core.architectural_geometry import extrude_profile
from .kigumi import _U, _V, _W, block, solid


def hex_solid(vertices):
    m = solid(vertices)
    if m.volume < 0.0:
        m.invert()
    return m


def cylinder_y(radius, y0, y1, x=0.0, z=0.0, sections=10):
    m = trimesh.creation.cylinder(radius=radius, height=y1 - y0, sections=sections)
    m.apply_transform(trimesh.transformations.rotation_matrix(pi / 2.0, [1.0, 0.0, 0.0]))
    m.apply_translation([x, 0.5 * (y0 + y1), z])
    return m


def _beam_between(p0, p1, w=0.16, h=0.16):
    p0 = np.asarray(p0, dtype=float)
    p1 = np.asarray(p1, dtype=float)
    d = p1 - p0
    length = float(np.linalg.norm(d))
    ax = d / length
    up = np.array([0.0, 1.0, 0.0]) if abs(ax[1]) < 0.92 else np.array([1.0, 0.0, 0.0])
    s1 = np.cross(ax, up)
    s1 /= np.linalg.norm(s1)
    s2 = np.cross(s1, ax)
    s2 /= np.linalg.norm(s2)
    pts = (
        p0[None, :]
        + np.outer(_U * length, ax)
        + np.outer((_V - 0.5) * h, s2)
        + np.outer((_W - 0.5) * w, s1)
    )
    return hex_solid(pts)


def tulou_radial_gallery_joint():
    """Precision Hakka Tulou veranda fir column + radial through-beam + circumferential ring sill + rail post + pin!

    Strictly disjoint interlocking solids:
    - Continuous vertical China-fir circular-gallery column (column, y=0.0..2.52) pierced by a radial
      through-mortise along Z (y=[1.10, 1.44], x=[-0.08, 0.08]) and a circumferential slot along X (y=[1.54, 1.84])!
    - Radial cantilevered veranda floor girder along Z (radial_beam, z=[-1.35, 1.35], y=[1.10, 1.44], x=[-0.08, 0.08])
      anchoring the timber interior galleries directly into the thick outer rammed-earth fortress wall!
    - Circumferential veranda ring-beam along X (ring_beam, x=[-1.35, 1.35], y=[1.54, 1.84], z=[-0.08, 0.08])!
    - Cantilevered veranda balustrade post (rail_post, z=[0.88, 1.08], y=[1.44, 2.38]) seated on radial_beam!
    - Hardwood shear-pin (pin) pinning radial_beam cleanly through column at (0.0, 1.27, 0.24)!
    """
    # 1. Continuous vertical China-fir gallery column (x=[-0.16, 0.16], z=[-0.16, 0.16], y=[0.0, 2.52])
    yield 'column', block(-0.16, 0.16, 0.00, 1.10, -0.16, 0.16)
    for sx in (-1, 1):
        x0, x1 = sorted([sx * 0.08, sx * 0.16])
        yield 'column', block(x0, x1, 1.10, 1.44, -0.16, 0.16)
    yield 'column', block(-0.16, 0.16, 1.44, 1.54, -0.16, 0.16)
    for sz in (-1, 1):
        z0, z1 = sorted([sz * 0.08, sz * 0.16])
        yield 'column', block(-0.16, 0.16, 1.54, 1.84, z0, z1)
    yield 'column', block(-0.16, 0.16, 1.84, 2.52, -0.16, 0.16)

    # 2. Radial cantilevered floor girder threading straight through Z-mortise (y=[1.10, 1.44])!
    yield 'radial_beam', block(-0.08, 0.08, 1.10, 1.44, -1.35, 1.35)

    # 3. Circumferential gallery ring-beam threading straight through X-mortise (y=[1.54, 1.84])!
    yield 'ring_beam', block(-1.35, 1.35, 1.54, 1.84, -0.08, 0.08)

    # 4. Veranda balustrade post rising squarely from overhanging cantilever end of radial_beam (z=0.98)!
    yield 'rail_post', block(-0.09, 0.09, 1.44, 2.38, 0.88, 1.08)

    # 5. Hardwood locking pin pinning radial_beam tightly against the column face at (0.0, 1.27, 0.24)!
    pin = trimesh.creation.cylinder(radius=0.036, height=0.38, sections=10)
    pin.apply_transform(trimesh.transformations.rotation_matrix(pi / 2.0, [0.0, 1.0, 0.0]))
    pin.apply_translation([0.0, 1.27, 0.24])
    yield 'pin', pin


def _annular_ring_segment(r_in, r_out, y0, y1, a0, a1):
    """Build a watertight annular cylindrical wall/floor sector between radii [r_in, r_out] and angles [a0, a1]."""
    ang = a0 + (a1 - a0) * _U
    rv = r_in + (r_out - r_in) * _W
    yv = y0 + (y1 - y0) * _V
    return hex_solid(np.column_stack((rv * np.cos(ang), yv, rv * np.sin(ang))))


def _annular_pitched_roof_ring(r_in, r_mid, r_out, y_in, y_ridge, y_out, n_sec=36, n_slope=4):
    """Build a classic Hakka Tulou double-pitched circular dark-ceramic tile umbrella roof over an annular ring!"""
    # Outer slope (r_mid -> r_out) and Inner courtyard slope (r_mid -> r_in)!
    for side_in in (False, True):
        r_target = r_in if side_in else r_out
        y_target = y_in if side_in else y_out
        for j in range(n_slope):
            t = (j + _W) / n_slope
            rv = r_mid + (r_target - r_mid) * t
            yv = y_ridge + (y_target - y_ridge) * (0.65 * t + 0.35 * t * t) + 0.16 * _V
            for i in range(n_sec):
                a0 = 2.0 * pi * i / n_sec
                a1 = 2.0 * pi * (i + 1) / n_sec
                ang = a0 + (a1 - a0) * _U
                role = 'tile' if (i + j) % 2 == 0 else 'tileDark'
                yield role, hex_solid(np.column_stack((rv * np.cos(ang), yv, rv * np.sin(ang))))
    # Continuous circular ridge crest ring at r_mid!
    for i in range(n_sec):
        a0 = 2.0 * pi * i / n_sec
        a1 = 2.0 * pi * (i + 1) / n_sec
        yield 'ridge', _annular_ring_segment(r_mid - 0.22, r_mid + 0.22, y_ridge + 0.08, y_ridge + 0.38, a0, a1)


def _outer_4story_fortress_ring():
    """Ring 1: Colossal 4-story circular rammed-earth fortress wall (r=24.5m, 14m high) + 36 radial timber galleries!"""
    # Lush Fujian mountain valley terrace & stone courtyard paving!
    yield 'ground', block(-32.0, 32.0, -0.35, 0.0, -32.0, 32.0)
    yield 'courtyard', cylinder_y(25.2, 0.0, 0.32, x=0.0, z=0.0, sections=36)

    n_sec = 36
    r_wall_out = 24.6
    r_wall_in = 23.0
    r_room_in = 19.6
    r_gal_in = 18.2
    story_h = 3.15
    y_top = 0.32 + 4.0 * story_h  # 12.92 m wall plate!

    # 1. MASSIVE BATTERED GOLDEN-OCHRE RAMMED-EARTH OUTER DEFENSIVE RING WALL (36 sectors x 4 stories!)
    # Gate opening strictly at Front sector (ang around -pi/2, i.e., i == 27 where z = -24.6) on Story 0!
    for s_i in range(4):
        ya = 0.32 + s_i * story_h
        yb = ya + story_h
        # Gentle defensive inward batter from bottom to top!
        ro = r_wall_out - 0.22 * s_i
        for i in range(n_sec):
            a0 = 2.0 * pi * i / n_sec
            a1 = 2.0 * pi * (i + 1) / n_sec
            am = 0.5 * (a0 + a1)
            # Leave fortified main gateway open at z = -24.6 (sector i == 27) on ground story!
            if s_i == 0 and i == 27:
                # Stone gateway frame & heavy dark-ironwood fortress doors recessed inside!
                yield 'stone', _annular_ring_segment(r_wall_in, ro + 0.25, ya, yb, a0, a0 + 0.04)
                yield 'stone', _annular_ring_segment(r_wall_in, ro + 0.25, ya, yb, a1 - 0.04, a1)
                yield 'firDark', _annular_ring_segment(r_wall_in + 0.2, r_wall_in + 0.5, ya, yb - 0.3, a0 + 0.04, a1 - 0.04)
                continue
            role = 'earth' if (s_i + i) % 2 == 0 else 'earthWarm'
            yield role, _annular_ring_segment(r_wall_in, ro, ya, yb, a0, a1)
            # Defensive small upper-story timber watch-windows on Stories 2 & 3 (3rd & 4th floors)!
            if s_i >= 2 and i % 2 == 0:
                wx, wz = (ro + 0.04) * cos(am), (ro + 0.04) * sin(am)
                yield 'firDark', cylinder_y(0.42, ya + 1.15, ya + 2.25, x=wx, z=wz, sections=6)

    # 2. FOUR STACKED CIRCULAR OPEN TIMBER VERANDA GALLERIES (36 RADIAL CHINA-FIR BENTS AROUND THE COURTYARD!)
    for i in range(n_sec):
        ang = 2.0 * pi * i / n_sec
        a_next = 2.0 * pi * (i + 1) / n_sec
        # Inner gallery column & mid apartment column rising cleanly through all 4 stories!
        yield 'column', cylinder_y(0.16, 0.32, y_top + 0.15, x=r_gal_in * cos(ang), z=r_gal_in * sin(ang), sections=8)
        yield 'column', cylinder_y(0.16, 0.32, y_top + 0.45, x=r_room_in * cos(ang), z=r_room_in * sin(ang), sections=8)
        for s_i in range(1, 4):
            yf = 0.32 + s_i * story_h
            # Radial cantilevered timber floor beam anchoring into outer rammed-earth wall!
            yield 'radial_beam', _beam_between([r_gal_in * cos(ang), yf, r_gal_in * sin(ang)], [r_wall_in * cos(ang), yf, r_wall_in * sin(ang)], 0.14, 0.22)
            # Circular timber veranda deck plank & carved crimson-and-fir balustrade rail!
            yield 'firLight', _annular_ring_segment(r_gal_in - 0.10, r_room_in + 0.10, yf, yf + 0.16, ang, a_next)
            yield 'ring_beam', _annular_ring_segment(r_gal_in - 0.12, r_gal_in + 0.08, yf + 0.85, yf + 1.05, ang, a_next)
            # Recessed interior apartment wooden partition wall with warm door/window bay!
            if i % 2 == 0:
                yield 'fir', _annular_ring_segment(r_room_in - 0.08, r_room_in + 0.08, yf - story_h + 0.18, yf - 0.15, ang + 0.02, a_next - 0.02)
        # Glowing crimson Hakka festival lanterns hanging from the 4th-story circular gallery eaves!
        if i % 3 == 0:
            lx, lz = (r_gal_in - 0.35) * cos(ang), (r_gal_in - 0.35) * sin(ang)
            yield 'crimson', cylinder_y(0.24, y_top - 1.15, y_top - 0.45, x=lx, z=lz, sections=8)

    # 3. SWEEPING CIRCULAR DOUBLE-PITCHED CERAMIC-TILE UMBRELLA ROOF OVER RING 1 (y = 12.6 .. 16.4 m)!
    yield from _annular_pitched_roof_ring(
        r_in=16.85, r_mid=21.8, r_out=26.2,
        y_in=12.45, y_ridge=16.15, y_out=12.25,
        n_sec=36, n_slope=6,
    )


def _three_nested_inner_rings_and_ancestral_hall():
    """Rings 2, 3 & 4: Two-story inner circle, 1-story scholars' ring & central crimson-and-gold Zutang pavilion!"""
    # 1. RING 2: TWO-STORY CONCENTRIC CIRCULAR TIMBER GALLERY RING (r = 12.6 .. 15.6 m, y = 0.32 .. 6.45 m!)
    n_s2 = 24
    for i in range(n_s2):
        a0 = 2.0 * pi * i / n_s2
        a1 = 2.0 * pi * (i + 1) / n_s2
        # Skip front axial processional gate at i == 18 (z = -15.0) on ground story!
        yield 'column', cylinder_y(0.14, 0.32, 6.25, x=12.8 * cos(a0), z=12.8 * sin(a0), sections=8)
        yield 'column', cylinder_y(0.14, 0.32, 6.25, x=15.3 * cos(a0), z=15.3 * sin(a0), sections=8)
        if i != 18:
            yield 'earthWarm', _annular_ring_segment(14.8, 15.5, 0.32, 6.15, a0, a1)
        else:
            yield 'earthWarm', _annular_ring_segment(14.8, 15.5, 3.35, 6.15, a0, a1)
        # 2nd-story circular veranda deck & balustrade!
        yield 'firLight', _annular_ring_segment(12.6, 15.0, 3.25, 3.42, a0, a1)
        yield 'ring_beam', _annular_ring_segment(12.6, 12.8, 4.10, 4.30, a0, a1)
    yield from _annular_pitched_roof_ring(
        r_in=11.65, r_mid=14.1, r_out=16.45,
        y_in=6.05, y_ridge=8.25, y_out=6.05,
        n_sec=24, n_slope=3,
    )

    # 2. RING 3: SINGLE-STORY CONCENTRIC SCHOLARS' & GRANARY GALLERY RING (r = 7.6 .. 9.8 m, y = 0.32 .. 3.45 m!)
    n_s3 = 18
    for i in range(n_s3):
        a0 = 2.0 * pi * i / n_s3
        a1 = 2.0 * pi * (i + 1) / n_s3
        yield 'column', cylinder_y(0.12, 0.32, 3.35, x=7.8 * cos(a0), z=7.8 * sin(a0), sections=6)
        if i not in (13, 14):  # Processional entrance opening to central Ancestral Hall!
            yield 'fir', _annular_ring_segment(9.2, 9.7, 0.32, 3.25, a0, a1)
    yield from _annular_pitched_roof_ring(
        r_in=6.85, r_mid=8.7, r_out=10.45,
        y_in=3.15, y_ridge=4.65, y_out=3.15,
        n_sec=18, n_slope=2,
    )

    # 3. RING 4: CENTRAL HAKKA ANCESTRAL HALL PAVILION (ZUTANG, bullseye r = 4.6 m, crimson & gold!)
    yield 'stone', cylinder_y(4.65, 0.32, 0.85, x=0.0, z=0.0, sections=12)
    # 12 crimson sanctuary columns surrounding the sacred ancestral shrine altar!
    for k in range(12):
        ang = 2.0 * pi * k / 12.0
        yield 'crimson', cylinder_y(0.16, 0.85, 4.85, x=3.85 * cos(ang), z=3.85 * sin(ang), sections=8)
    # Sacred Ancestral Tablet Altar inside the central Zutang Pavilion!
    yield 'crimson', block(-1.45, 1.45, 0.85, 2.25, 0.45, 1.65)
    yield 'gold', block(-1.15, 1.15, 2.25, 3.45, 0.85, 1.35)
    # Sweeping circular dark-tile conical pagoda roof crowning the central Ancestral Hall!
    for j in range(5):
        t = (j + _W) / 5.0
        rv = 5.35 * (1.0 - t) + 0.25 * t
        yv = 4.55 + 3.45 * (0.45 * t + 0.55 * t * t) + 0.15 * _V
        for k in range(12):
            a0 = 2.0 * pi * k / 12.0
            a1 = 2.0 * pi * (k + 1) / 12.0
            ang = a0 + (a1 - a0) * _U
            yield ('tile' if (j + k) % 2 == 0 else 'tileDark'), hex_solid(np.column_stack((rv * np.cos(ang), yv, rv * np.sin(ang))))
    yield 'gold', cylinder_y(0.24, 7.95, 9.25, x=0.0, z=0.0, sections=10)


def members():
    """Yield all solid watertight (role, trimesh.Trimesh) members of Fujian Chengqilou Tulou Fortress."""
    yield from _outer_4story_fortress_ring()
    yield from _three_nested_inner_rings_and_ancestral_hall()
