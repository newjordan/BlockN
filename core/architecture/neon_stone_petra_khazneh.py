"""Petra Al-Khazneh Rock-Cut Treasury (Nabataean Kingdom, 1st century CE).

Y-up, metres. Centered at X=0. Carved rose-red sandstone Hellenistic facade
at Z=0 facing -Z into the canyon plaza, recessed inside a stratified desert
sandstone cliff extending into +Z with deep rock-cut ceremonial chambers behind.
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
    ring_wedge,
)

LOWER_Y0 = 2.2
LOWER_ENT_Y = 14.8
UPPER_Y0 = 21.6
THOLOS_R = 3.15
THOLOS_Z = 1.15
URN_BASE_Y = 37.2


def corinthian_column(x, z, y0, y1, r, *, flutes=12):
    """Sculpted rose-red sandstone Corinthian column with Attic base, fluted shaft, and acanthus capital."""
    pl = r * 1.44
    # Square plinth + double-torus Attic base
    yield 'rose_light', block(x - pl, x + pl, y0, y0 + 0.36, z - pl, z + pl)
    yield 'rose', cylinder_y(r * 1.26, y0 + 0.36, y0 + 0.58, x, z, sections=14, r_top=r * 1.10)
    yield 'rose_light', cylinder_y(r * 1.14, y0 + 0.58, y0 + 0.78, x, z, sections=14, r_top=r * 1.02)

    cap_h = max(1.15, r * 2.15)
    cap_y0 = y1 - cap_h
    r_top = r * 0.87
    # Core shaft + projecting sculpted flute fillets for crisp Hellenistic light-and-shadow fluting
    yield 'rose', cylinder_y(r * 0.94, y0 + 0.78, cap_y0, x, z, sections=16, r_top=r_top * 0.94)
    for k in range(flutes):
        a0 = k * tau / flutes
        a1 = a0 + 0.38 * (tau / flutes)
        yield 'rose_light', ring_wedge(
            r * 0.92, r * 1.01, y0 + 0.82, cap_y0 - 0.04, a0, a1,
            cx=x, cz=z, r_top_shift=-(r - r_top) * 0.98
        )

    # Astragal necking collar
    yield 'carving', cylinder_y(r_top * 1.06, cap_y0 - 0.14, cap_y0 + 0.04, x, z, sections=14)
    # Nabataean-Corinthian bell core + two tiers of projecting sculpted acanthus leaves + corner volutes
    bell_y1 = y1 - 0.32
    yield 'carving', cylinder_y(r_top * 0.95, cap_y0 + 0.04, bell_y1, x, z, sections=12, r_top=r_top * 1.30)
    for tier, (fy0, fy1, r_out_f, phase) in enumerate([
        (0.06, 0.48, 1.26, 0.0),
        (0.42, 0.86, 1.44, pi / 8),
    ]):
        ya = cap_y0 + cap_h * fy0
        yb = cap_y0 + cap_h * fy1
        for k in range(8):
            ang = k * tau / 8 + phase
            yield 'rose_light', ring_wedge(
                r_top * 0.92, r_top * r_out_f, ya, yb, ang - 0.16, ang + 0.16, cx=x, cz=z
            )
    # Concave-profiled molded abacus slab
    ab = r_top * 1.52
    yield 'rose_light', block(x - ab, x + ab, bell_y1, y1, z - ab, z + ab)


def _raking_pediment_wing(x0, x1, y_low, y_high, z0, z1, *, slope_dir=1):
    """Sloping carved stone pediment raking cornice + tympanum fill + dentils.

    slope_dir = +1 means y rises from x0 (y_low) to x1 (y_high);
    slope_dir = -1 means y rises from x1 (y_low) to x0 (y_high).
    """
    n_seg = 10
    dx = (x1 - x0) / n_seg
    for i in range(n_seg):
        xa = x0 + i * dx
        xb = xa + dx
        f0 = i / n_seg if slope_dir > 0 else 1.0 - i / n_seg
        f1 = (i + 1) / n_seg if slope_dir > 0 else 1.0 - (i + 1) / n_seg
        ya = y_low + f0 * (y_high - y_low)
        yb = y_low + f1 * (y_high - y_low)
        # Tympanum triangular backing block (inset slightly from front cornice)
        yt_top = ya + (yb - ya) * _U
        if max(ya, yb) > y_low + 0.08:
            verts_t = np.column_stack((
                xa + (xb - xa) * _U,
                y_low + np.maximum(0.05, yt_top - y_low) * _V,
                (z0 + 0.55) + (z1 - z0 - 0.55) * _W,
            ))
            yield 'rose_deep', hex_solid(verts_t)
        # Projecting raking geison cornice block
        verts_c = np.column_stack((
            xa + (xb - xa) * _U,
            yt_top + 0.62 * _V,
            (z0 - 0.32) + (z1 - z0 + 0.32) * _W,
        ))
        yield 'rose_light', hex_solid(verts_c)
        # Underside raking dentil block
        yield 'carving', block(xa + 0.08 * dx, xb - 0.08 * dx, min(ya, yb) - 0.24, min(ya, yb) + 0.02,
                               z0 - 0.05, z0 + 0.38)


def _lower_order_portico():
    """Stylobate steps, 6 colossal Corinthian columns, carved entablature, dentils, and central pediment."""
    # Sandy canyon plaza floor in front of Al-Khazneh (z = -18..+2.0)
    yield 'sand', block(-27.0, 27.0, -1.2, 0.0, -18.0, 4.0)
    # Carved rose-red sandstone stylobate podium (x = -13.5..+13.5, y = 0..2.2)
    yield 'rose_deep', block(-13.6, -4.4, 0.0, LOWER_Y0, -2.6, 2.6)
    yield 'rose_deep', block(4.4, 13.6, 0.0, LOWER_Y0, -2.6, 2.6)
    yield 'rose', block(-4.4, 4.4, 0.0, LOWER_Y0, -0.4, 2.6)
    # Central ceremonial stone stairs ascending into the pronaos vestibule
    for s in range(7):
        ya = s * (LOWER_Y0 / 7)
        yb = (s + 1) * (LOWER_Y0 / 7)
        yield 'rose_light', block(-4.4, 4.4, ya, yb, -3.5 + s * 0.46, -0.4)
    # Flanking sculpted pedestal blocks
    yield 'carving', block(-5.3, -4.3, 0.0, LOWER_Y0 + 0.55, -3.5, -2.4)
    yield 'carving', block(4.3, 5.3, 0.0, LOWER_Y0 + 0.55, -3.5, -2.4)

    # 6 Colossal Lower Corinthian Columns (height 12.6 m)
    col_xs = (-10.6, -6.7, -2.8, 2.8, 6.7, 10.6)
    for cx in col_xs:
        yield from corinthian_column(cx, -0.85, LOWER_Y0, LOWER_ENT_Y, 0.66, flutes=12)

    # Flanking outer rock-cut anta pilasters & recessed Dioscuri relief panels
    for sx in (-1, 1):
        xa, xb = (11.8, 13.2) if sx > 0 else (-13.2, -11.8)
        yield 'rose', block(xa, xb, LOWER_Y0, LOWER_ENT_Y, -1.6, 2.4)
        yield 'carving', block(xa - 0.15, xb + 0.15, LOWER_ENT_Y - 0.9, LOWER_ENT_Y, -1.8, 2.5)
        # Carved equestrian relief figures set in recessed outer side bays (x = ±8.65, z = 1.6)
        rx = sx * 8.65
        yield 'carving', block(rx - 1.15, rx + 1.15, LOWER_Y0 + 1.4, LOWER_Y0 + 2.2, 1.35, 2.2)
        yield 'rose_light', block(rx - 0.85, rx + 0.85, LOWER_Y0 + 2.2, LOWER_Y0 + 6.4, 1.55, 2.2)
        yield 'carving', block(rx - 1.1, rx + 1.1, LOWER_Y0 + 6.4, LOWER_Y0 + 7.1, 1.45, 2.2)

    # Continuous Classical Lower Entablature (y = 14.8..18.2): architrave, sculptural frieze, 48 dentils, cornice
    # Inner 4-column projection (x = -8.4..+8.4) steps slightly forward of outer bays!
    for xa, xb, zf in ((-13.3, -8.3, -1.55), (-8.3, 8.3, -1.95), (8.3, 13.3, -1.55)):
        yield 'rose', block(xa, xb, LOWER_ENT_Y, LOWER_ENT_Y + 0.95, zf, 2.8)
        yield 'rose_deep', block(xa, xb, LOWER_ENT_Y + 0.95, LOWER_ENT_Y + 2.15, zf + 0.12, 2.8)
        yield 'rose_light', block(xa - 0.12, xb + 0.12, LOWER_ENT_Y + 2.55, LOWER_ENT_Y + 3.25, zf - 0.52, 2.8)
    # Carved relief bosses along the frieze & 48 individual stone dentils
    for k in range(24):
        bx = -12.2 + k * (24.4 / 23)
        zf = -1.95 if abs(bx) < 8.2 else -1.55
        yield 'carving', block(bx - 0.24, bx + 0.24, LOWER_ENT_Y + 1.18, LOWER_ENT_Y + 1.92, zf - 0.08, zf + 0.18)
    for k in range(48):
        dx = -12.8 + k * (25.6 / 47)
        zf = -1.95 if abs(dx) < 8.3 else -1.55
        yield 'rose_light', block(dx - 0.14, dx + 0.14, LOWER_ENT_Y + 2.15, LOWER_ENT_Y + 2.55, zf - 0.28, zf + 0.15)

    # Central Classical Triangular Pediment spanning inner 4 columns (x = -8.4..+8.4, y = 18.05..21.25)
    yield from _raking_pediment_wing(-8.4, 0.0, 18.05, 21.15, -2.15, 2.2, slope_dir=1)
    yield from _raking_pediment_wing(0.0, 8.4, 18.05, 21.15, -2.15, 2.2, slope_dir=-1)
    # Central tympanum solar rosette medallion & apex acroterion
    yield 'carving', cylinder_y(0.75, 19.0, 19.6, 0.0, -1.65, sections=12)
    yield 'carving', block(-0.65, 0.65, 21.15, 22.35, -2.25, -1.45)

    # Attic transition frieze & stepped upper order plinth (y = 18.05..23.2)
    yield 'rose_deep', block(-13.2, 13.2, 18.05, 21.6, 1.4, 4.6)
    yield 'rose', block(-13.0, -4.6, 18.05, 21.6, -1.2, 1.4)
    yield 'rose', block(4.6, 13.0, 18.05, 21.6, -1.2, 1.4)
    yield 'rose_light', block(-13.3, 13.3, 21.6, 22.55, -1.6, 4.6)
    yield 'rose', block(-13.1, 13.1, 22.55, 23.3, -1.2, 4.6)

    # Deep Rock-Cut Pronaos Vestibule Front Wall (z = +2.0..+5.4) & Monumental Sanctuary Portal
    # Central portal opening: x = -2.2..+2.2, y = 2.2..10.4
    yield 'rose_deep', block(-13.4, -2.2, LOWER_Y0, LOWER_ENT_Y + 3.2, 2.0, 5.4)
    yield 'rose_deep', block(2.2, 13.4, LOWER_Y0, LOWER_ENT_Y + 3.2, 2.0, 5.4)
    yield 'rose_deep', block(-2.4, 2.4, 10.4, LOWER_ENT_Y + 3.2, 2.0, 5.4)
    # Sculpted interior portal jambs, lintel & triangular hood pediment framing the grand sanctuary doorway
    yield 'rose_light', block(-2.75, -2.15, LOWER_Y0, 10.6, 1.55, 2.25)
    yield 'rose_light', block(2.15, 2.75, LOWER_Y0, 10.6, 1.55, 2.25)
    yield 'carving', block(-3.05, 3.05, 10.4, 11.25, 1.35, 2.35)
    yield from _raking_pediment_wing(-3.05, 0.0, 11.25, 12.65, 1.45, 2.25, slope_dir=1)
    yield from _raking_pediment_wing(0.0, 3.05, 11.25, 12.65, 1.45, 2.25, slope_dir=-1)
    # Vestibule coffered ceiling slab connecting front entablature to portal wall (16 sculpted coffer bays)
    for ix in range(16):
        xa = -13.2 + ix * (26.4 / 16)
        xb = xa + (26.4 / 16)
        yield 'rose', block(xa, xb, LOWER_ENT_Y + 0.6, LOWER_ENT_Y + 1.5, -1.2, 2.2)
        yield 'carving', block(xa + 0.14, xb - 0.14, LOWER_ENT_Y + 0.38, LOWER_ENT_Y + 0.6, -0.95, 1.85)


def _upper_order_tholos_and_broken_pediments():
    """Upper tier flanking broken-pediment pavilions + central cylindrical Corinthian Tholos & Treasury Urn."""
    y0 = 23.3
    y_ent = 32.6

    # 1. Left and Right Flanking Pavilions with Iconic Outward-Rising BROKEN PEDIMENTS!
    for sx in (-1, 1):
        # Outer & inner Corinthian columns of each flanking pavilion
        yield from corinthian_column(sx * 10.6, -0.55, y0, y_ent, 0.52, flutes=12)
        yield from corinthian_column(sx * 6.6, -0.55, y0, y_ent, 0.52, flutes=12)
        # Back wall & recessed relief niche housing winged Nike sculpture
        xa, xb = (5.4, 12.4) if sx > 0 else (-12.4, -5.4)
        yield 'rose_deep', block(xa, xb, y0, y_ent + 2.4, 1.6, 4.8)
        # Outer corner pilaster
        px0, px1 = (11.5, 12.6) if sx > 0 else (-12.6, -11.5)
        yield 'rose', block(px0, px1, y0, y_ent, -0.8, 1.8)
        # Carved winged Nike relief panel inside pavilion bay
        nx = sx * 8.6
        yield 'carving', block(nx - 0.9, nx + 0.9, y0 + 0.8, y0 + 1.6, 1.0, 1.7)
        yield 'rose_light', block(nx - 0.72, nx + 0.72, y0 + 1.6, y0 + 6.2, 1.15, 1.7)
        # Pavilion entablature + dentils
        ex0, ex1 = (5.4, 12.7) if sx > 0 else (-12.7, -5.4)
        yield 'rose', block(ex0, ex1, y_ent, y_ent + 0.75, -1.25, 2.2)
        yield 'rose_deep', block(ex0, ex1, y_ent + 0.75, y_ent + 1.55, -1.15, 2.2)
        yield 'rose_light', block(ex0 - 0.15, ex1 + 0.15, y_ent + 1.85, y_ent + 2.42, -1.65, 2.2)
        for k in range(12):
            dx = ex0 + 0.35 + k * ((ex1 - ex0 - 0.7) / 11)
            yield 'carving', block(dx - 0.12, dx + 0.12, y_ent + 1.55, y_ent + 1.85, -1.42, -1.05)

        # BROKEN PEDIMENT: rises outward toward the outer corners (high at ±12.7, low at ±5.4)!
        if sx > 0:
            yield from _raking_pediment_wing(5.4, 12.7, y_ent + 2.42, y_ent + 5.65, -1.55, 2.1, slope_dir=1)
            yield 'carving', block(11.9, 12.9, y_ent + 5.65, y_ent + 6.95, -1.65, -0.75)
        else:
            yield from _raking_pediment_wing(-12.7, -5.4, y_ent + 2.42, y_ent + 5.65, -1.55, 2.1, slope_dir=-1)
            yield 'carving', block(-12.9, -11.9, y_ent + 5.65, y_ent + 6.95, -1.65, -0.75)

    # 2. Central Cylindrical Corinthian THOLOS (R = 3.15 m, centered at x=0, z=THOLOS_Z)
    cz = THOLOS_Z
    # Stepped circular drum podium
    yield 'rose_light', cylinder_y(THOLOS_R + 0.78, y0, y0 + 0.55, 0.0, cz, sections=24)
    yield 'rose', cylinder_y(THOLOS_R + 0.45, y0 + 0.55, y0 + 1.15, 0.0, cz, sections=24)
    # Sculpted cylindrical inner tholos core drum with recessed Isis/Tyche figure facing -Z
    yield 'rose_deep', cylinder_y(THOLOS_R - 0.85, y0 + 1.15, y_ent, 0.0, cz, sections=20)
    yield 'carving', block(-0.68, 0.68, y0 + 2.2, y0 + 7.2, cz - THOLOS_R + 0.45, cz - THOLOS_R + 1.05)
    # 6 Freestanding Corinthian Columns ringing the circular tholos!
    for k in range(6):
        ang = -0.5 * pi + (k + 0.5) * (tau / 6)
        yield from corinthian_column(
            THOLOS_R * cos(ang), cz + THOLOS_R * sin(ang),
            y0 + 1.15, y_ent, 0.44, flutes=10
        )

    # Circular entablature, frieze, 32 radial dentils, and projecting circular tholos cornice
    for i in range(24):
        a0, a1 = i * tau / 24, (i + 1) * tau / 24
        yield 'rose', ring_wedge(THOLOS_R - 0.9, THOLOS_R + 0.48, y_ent, y_ent + 0.65, a0, a1, cz=cz)
        yield 'rose_deep', ring_wedge(THOLOS_R - 0.8, THOLOS_R + 0.40, y_ent + 0.65, y_ent + 1.35, a0, a1, cz=cz)
        yield 'rose_light', ring_wedge(THOLOS_R - 0.9, THOLOS_R + 0.88, y_ent + 1.65, y_ent + 2.15, a0, a1, cz=cz)
    for k in range(32):
        a0 = k * tau / 32
        a1 = a0 + 0.52 * (tau / 32)
        yield 'carving', ring_wedge(THOLOS_R + 0.35, THOLOS_R + 0.68, y_ent + 1.35, y_ent + 1.65, a0, a1, cz=cz)

    # Concave-curved conical stone-shingle Tholos Tent Roof (y = 34.75..37.25)
    y_roof0 = y_ent + 2.15
    n_rings, n_az = 7, 24
    for j in range(n_rings):
        t0, t1 = j / n_rings, (j + 1) / n_rings
        # Graceful concave curve tapering from THOLOS_R+0.7 down to 0.72
        r0 = 0.72 + (THOLOS_R + 0.05) * ((1.0 - t0) ** 1.42)
        r1 = 0.72 + (THOLOS_R + 0.05) * ((1.0 - t1) ** 1.42)
        ya = y_roof0 + 2.55 * t0
        yb = y_roof0 + 2.55 * t1
        for i in range(n_az):
            a0, a1 = i * tau / n_az, (i + 1) * tau / n_az
            role = 'rose_light' if (i + j) % 2 == 0 else 'rose'
            yield role, dome_course_block(
                0.0, 0.0, cz,
                max(0.25, r0 - 0.55), ya, r0, ya,
                max(0.25, r1 - 0.48), yb, r1, yb,
                a0, a1,
            )

    # Iconic Carved Nabataean TREASURY URN (y = 37.3..40.8 m) crowning the tholos!
    uy = y_roof0 + 2.55
    urn_profile = [
        (0.82, 0.62, 0.45, 'carving'),      # acanthus pedestal base
        (0.55, 0.44, 0.45, 'rose_light'),   # turned urn stem
        (0.46, 1.02, 0.72, 'carving'),      # lower bulbous belly
        (1.02, 0.96, 0.65, 'rose_light'),   # widest sculpted belly
        (0.96, 0.46, 0.58, 'carving'),      # tapered neck shoulder
        (0.46, 0.64, 0.35, 'rose_light'),   # flared urn rim
        (0.48, 0.14, 0.55, 'carving'),      # conical finial bud
    ]
    for rb, rt, dh, role in urn_profile:
        yield role, cylinder_y(rb, uy, uy + dh, 0.0, cz, sections=16, r_top=rt)
        uy += dh
    # Sculpted vertical flutes & floral ring around the Nabataean Treasury Urn belly
    for k in range(16):
        a0 = k * tau / 16
        a1 = a0 + 0.42 * (tau / 16)
        yield 'rose_light', ring_wedge(0.95, 1.07, y_roof0 + 4.15, y_roof0 + 4.82, a0, a1, cz=cz)
    # Sculptural frieze rosettes along the upper broken-pediment pavilion friezes
    for sx in (-1, 1):
        for k in range(7):
            rx = sx * (5.9 + k * 1.05)
            yield 'carving', block(rx - 0.18, rx + 0.18, y_ent + 0.88, y_ent + 1.42, -1.28, -1.05)


def _rock_cut_cliff_and_chambers():
    """Stratified desert sandstone canyon cliff mass with deep excavated interior ceremonial chambers."""
    # Excavation blueprint behind the facade (z = +5.4..+26.0, y = 2.2..14.4):
    # - Central grand square sanctuary chamber: x in [-6.2, +6.2], z in [5.4, 18.6], y in [2.2, 13.8]
    # - Rear axial inner shrine chamber: x in [-2.8, +2.8], z in [18.6, 23.8], y in [2.6, 10.6]
    # - Left & right lateral funerary chambers: |x| in [6.2, 12.4], z in [8.2, 15.8], y in [2.6, 10.4]
    # - Flanking vestibule side chambers: |x| in [6.6, 11.4], z in [2.8, 7.6], y in [2.2, 9.6]

    # Interior dressed sandstone chamber floors, raised funerary daises & carved inner doorway frames
    yield 'rose_deep', block(-13.4, 13.4, 0.0, LOWER_Y0, 2.0, 26.0)
    # Raised inner rear funerary dais & rock-cut sarcophagus plinth
    yield 'rose', block(-2.6, 2.6, LOWER_Y0, LOWER_Y0 + 0.55, 18.6, 23.8)
    yield 'carving', block(-1.4, 1.4, LOWER_Y0 + 0.55, LOWER_Y0 + 1.55, 20.6, 22.8)
    # Left & right lateral chamber floors + benches
    for sx in (-1, 1):
        xa, xb = (6.2, 12.4) if sx > 0 else (-12.4, -6.2)
        yield 'rose', block(xa, xb, LOWER_Y0, LOWER_Y0 + 0.45, 8.2, 15.8)
        # Sculpted interior doorframes opening off the central chamber into left/right funerary rooms
        dx0, dx1 = (5.8, 6.5) if sx > 0 else (-6.5, -5.8)
        yield 'rose_light', block(dx0, dx1, LOWER_Y0, 8.8, 10.2, 10.8)
        yield 'rose_light', block(dx0, dx1, LOWER_Y0, 8.8, 13.2, 13.8)
        yield 'carving', block(dx0 - 0.1, dx1 + 0.1, 8.6, 9.3, 9.9, 14.1)
    # Rear chamber doorway frame at z = 18.6
    yield 'rose_light', block(-2.6, -2.0, LOWER_Y0, 9.0, 18.2, 18.9)
    yield 'rose_light', block(2.0, 2.6, LOWER_Y0, 9.0, 18.2, 18.9)
    yield 'carving', block(-2.9, 2.9, 8.8, 9.6, 18.0, 19.0)

    # Interior dressed sandstone chamber ashlar wall courses & coffered rock-cut ceiling
    # Lining central ceremonial chamber (x = ±6.2, z = 5.4..18.6, y = 2.2..13.8)
    for c in range(8):
        ya = LOWER_Y0 + c * 1.45
        yb = ya + 1.45
        for k in range(6):
            za = 5.4 + k * (13.2 / 6)
            zb = za + (13.2 / 6)
            if c < 5 and 10.6 < 0.5 * (za + zb) < 13.4:
                continue  # leave lateral chamber doorway clear
            for sx in (-1, 1):
                wx0, wx1 = (6.2, 6.7) if sx > 0 else (-6.7, -6.2)
                yield 'rose' if (c + k) % 2 == 0 else 'rose_deep', block(wx0, wx1, ya, yb, za, zb)
    # Coffered rock-cut ceiling beams across the central ceremonial chamber (y = 13.5..14.0)
    for ix in range(4):
        xa = -6.2 + ix * 3.1
        for iz in range(4):
            za = 5.4 + iz * 3.3
            yield 'carving', block(xa + 0.25, xa + 2.85, 13.6, 14.0, za + 0.25, za + 3.05)

    # Interior partition rock walls separating central chamber from lateral & rear chambers (leaving doors open!)
    for sx in (-1, 1):
        # Wall between central chamber (|x|=6.2) and lateral chamber (|x|=6.2..12.4), doorway at z = 10.8..13.2
        wx0, wx1 = (6.2, 7.1) if sx > 0 else (-7.1, -6.2)
        yield 'cliff_a', block(wx0, wx1, LOWER_Y0, 14.0, 5.4, 10.8)
        yield 'cliff_a', block(wx0, wx1, LOWER_Y0, 14.0, 13.2, 18.8)
        yield 'cliff_a', block(wx0, wx1, 9.0, 14.0, 10.8, 13.2)
        # Solid rock mass around lateral chambers (z=5.4..8.2 and z=15.8..26.0)
        ox0, ox1 = (7.1, 13.6) if sx > 0 else (-13.6, -7.1)
        yield 'cliff_b', block(ox0, ox1, LOWER_Y0, 14.0, 5.4, 8.2)
        yield 'cliff_b', block(ox0, ox1, LOWER_Y0, 14.0, 15.8, 26.5)
        yield 'cliff_a', block(ox0, ox1, 10.4, 14.0, 8.2, 15.8)

    # Rear sanctuary wall at z = 18.6..19.5 (doorway at x = -2.0..+2.0, y = 2.2..9.0)
    yield 'cliff_a', block(-6.2, -2.0, LOWER_Y0, 14.0, 18.6, 19.6)
    yield 'cliff_a', block(2.0, 6.2, LOWER_Y0, 14.0, 18.6, 19.6)
    yield 'cliff_a', block(-2.2, 2.2, 9.0, 14.0, 18.6, 19.6)
    # Solid rock flanking and behind rear shrine (z = 19.6..26.5)
    yield 'cliff_b', block(-7.2, -2.8, LOWER_Y0, 14.0, 19.6, 26.5)
    yield 'cliff_b', block(2.8, 7.2, LOWER_Y0, 14.0, 19.6, 26.5)
    yield 'cliff_c', block(-2.8, 2.8, 10.6, 14.0, 19.6, 26.5)
    yield 'cliff_c', block(-13.6, 13.6, LOWER_Y0, 14.0, 23.8, 26.5)

    # Stratified Living Desert Sandstone Cliff Mass framing and crowning Al-Khazneh!
    # Built in 64 fine geological sedimentary sandstone strata beds (each 0.68 m thick)
    # producing authentic Wadi Musa rose-terracotta-apricot canyon banding!
    strata_roles = ('cliff_a', 'cliff_b', 'cliff_c', 'cliff_d', 'cliff_b', 'cliff_a', 'cliff_c')
    n_strata = 64
    dy = 0.685
    for k in range(n_strata):
        ya = k * dy
        yb = ya + dy
        role = strata_roles[k % len(strata_roles)]

        # 1. Flanking Left & Right Canyon Cliff Walls (|x| = 13.3..27.0) in 4 stepped geological terraces
        for sx in (-1, 1):
            for band, (x_in, x_out, z_base) in enumerate([
                (13.3, 15.8, -3.2),
                (15.8, 19.0, -5.0),
                (19.0, 22.8, -6.8),
                (22.8, 26.8, -8.2),
            ]):
                z_face = z_base + 0.65 * sin(k * 0.24 + band * 1.1 + sx) + 0.35 * cos(k * 0.51 - band)
                xa, xb = (x_in, x_out) if sx > 0 else (-x_out, -x_in)
                r_band = strata_roles[(k + band) % len(strata_roles)]
                yield r_band, block(xa, xb, ya, yb, z_face, 9.0 + 0.4 * sin(k * 0.6 + band))
                yield strata_roles[(k + band + 1) % len(strata_roles)], block(
                    xa, xb, ya, yb, 9.0 + 0.4 * sin(k * 0.6 + band), 26.5 + 0.6 * cos(k * 0.28)
                )

        # 2. Solid Living Rock Mountain Backing ABOVE the excavated chambers (y >= 14.0, x = -13.5..+13.5)
        if ya >= 13.9:
            z_back = 4.6 if ya < 40.9 else (-2.6 + 0.85 * sin(k * 0.35))
            xs = np.linspace(-13.5, 13.5, 9)
            for ix in range(8):
                r_use = strata_roles[(k + ix) % len(strata_roles)]
                yield r_use, block(float(xs[ix]), float(xs[ix + 1]), ya, yb, z_back, 15.5)
                yield strata_roles[(k + ix + 2) % len(strata_roles)], block(
                    float(xs[ix]), float(xs[ix + 1]), ya, yb, 15.5, 26.5 + 0.5 * cos(k * 0.2 + ix)
                )

    # Overhanging natural desert sandstone brow cap above the facade & urn (y = 43.8..48.4)
    for layer in range(4):
        ya = 43.84 + layer * 1.12
        yb = ya + 1.12
        for ix in range(16):
            xa = -26.8 + ix * (53.6 / 16)
            xb = xa + (53.6 / 16)
            z_brow = -3.2 + 1.3 * sin(ix * 0.65 + layer * 0.7) + layer * 0.75
            yield strata_roles[(ix + layer) % len(strata_roles)], block(xa, xb, ya, yb, z_brow, 26.8)


def members():
    """Yield watertight (role, Trimesh) rose-red sandstone & cliff members of Petra Al-Khazneh."""
    yield from _lower_order_portico()
    yield from _upper_order_tholos_and_broken_pediments()
    yield from _rock_cut_cliff_and_chambers()
