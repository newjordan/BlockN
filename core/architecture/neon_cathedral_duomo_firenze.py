"""Santa Maria del Fiore (Florence Duomo) — Brunelleschi's Double-Shell Octagonal Dome & Drum.

Authentic *quinto acuto* pointed octagonal dome with separate inner herringbone
brickwork shell (*spina pesce*), hollow inter-shell cavity with 8 corner spurs,
16 intermediate meridian ribs and tension chain rings, outer terracotta tile
shell with 8 white Carrara marble corner ribs, polychrome Florentine marble
octagonal drum with 8 circular stained-glass oculi, 3 radiating polygonal
tribune apses, 4 corner Renaissance exedrae semi-domes, Bandinelli's choir
enclosure, and Brunelleschi's flying-buttressed marble lantern with gilded orb.
"""
from math import asin, cos, pi, sin, sqrt, tan, tau
import numpy as np

from .neon_cathedral_craft import (
    block,
    cylinder,
    frustum,
    hexa,
    pointed_arch_points,
    regular_ring_block,
    rib_chain,
    rot_y,
    strut,
)

# Primary geometric constants (metres, Y-up, centered at crossing (0, 0))
R_IN_BASE = 15.6   # inner octagonal apothem at springing
R_OUT_BASE = 17.6  # outer octagonal apothem at springing
R_IN_TOP = 3.2     # inner oculus apothem at lantern seat
R_OUT_TOP = 4.0    # outer oculus apothem at lantern seat
Y_FLOOR = 0.8
Y_DRUM_BASE = 24.5
Y_SPRING = 36.0
Y_DOME_TOP = 61.0
Y_LANTERN_TOP = 82.8
OCT_SEC = 1.0 / cos(pi / 8.0)  # corner radius = apothem * OCT_SEC
OCT_TAN = tan(pi / 8.0)        # half-face width = apothem * OCT_TAN


def _arc_params(a0, a1, height):
    """Exact circular-arc meridian parameters for Brunelleschi's pointed fifth dome."""
    da = a0 - a1
    R = 0.5 * da + (height * height) / (2.0 * da)
    rc = a0 - R
    phi_max = asin(height / R)
    return R, rc, phi_max


def dome_profile(t, outer=False):
    """Return (apothem, y) along the inner or outer dome meridian for t in [0, 1]."""
    a0 = R_OUT_BASE if outer else R_IN_BASE
    a1 = R_OUT_TOP if outer else R_IN_TOP
    R, rc, phi_max = _arc_params(a0, a1, Y_DOME_TOP - Y_SPRING)
    phi = t * phi_max
    return rc + R * cos(phi), Y_SPRING + R * sin(phi)


def _oct_pt(face_idx, apothem, u):
    """World (x, z) on octagon face `face_idx` (0..7) at apothem and lateral fraction u in [-1, 1]."""
    ang = face_idx * pi / 4.0
    # Face outward normal = (cos(ang), sin(ang)), tangent = (-sin(ang), cos(ang))
    nx, nz = cos(ang), sin(ang)
    tx, tz = -sin(ang), cos(ang)
    lat = u * apothem * OCT_TAN
    return apothem * nx + lat * tx, apothem * nz + lat * tz


def _crossing_podium_and_choir():
    """Octagonal marble pavement, Bandinelli's marble choir enclosure, and 8 crossing piers."""
    # Stepped octagonal base plinth
    for step, (r_pad, y0, y1) in enumerate(((26.8, 0.0, 0.40), (25.6, 0.40, Y_FLOOR))):
        yield "plinth", frustum(r_pad, r_pad, y0, y1, 0.0, 0.0, sections=8, phase=pi / 8.0)

    # Radial inlaid Florentine marble crossing pavement
    for face in range(8):
        a0 = face * pi / 4.0 - pi / 8.0
        a1 = a0 + pi / 4.0
        for ir in range(5):
            r0 = 1.2 + ir * 3.1
            r1 = r0 + 3.1
            role = "marble_white" if (face + ir) % 2 == 0 else "marble_pink" if ir == 2 else "floor_dark"
            yield role, regular_ring_block(r0, r1, Y_FLOOR, Y_FLOOR + 0.14, a0, a1)
    yield "marble_white", frustum(1.3, 1.3, Y_FLOOR, Y_FLOOR + 0.16, 0.0, 0.0, sections=8, phase=pi / 8.0)

    # Bandinelli's octagonal marble choir balustrade & high altar under the dome
    r_choir = 9.8
    for face in range(8):
        # Leave western entry opening on face 4 (angle = pi, -X)
        if face == 4:
            continue
        x0, z0 = _oct_pt(face, r_choir, -0.92)
        x1, z1 = _oct_pt(face, r_choir, 0.92)
        yield from strut((x0, Y_FLOOR + 0.65, z0), (x1, Y_FLOOR + 0.65, z1), 0.45, 1.15, "marble_white")
        yield from strut((x0, Y_FLOOR + 2.35, z0), (x1, Y_FLOOR + 2.35, z1), 0.52, 0.28, "marble_green")
        for k in range(5):
            u = -0.82 + k * 0.41
            px, pz = _oct_pt(face, r_choir, u)
            yield "marble_white", cylinder(0.14, Y_FLOOR + 1.15, Y_FLOOR + 2.30, px, pz, sections=8)
    # Central domed high altar
    yield "marble_white", frustum(2.8, 2.4, Y_FLOOR + 0.14, Y_FLOOR + 0.72, 0.0, 0.0, sections=8, phase=pi / 8.0)
    yield "marble_pink", block(-1.3, 1.3, Y_FLOOR + 0.72, Y_FLOOR + 1.95, -0.9, 0.9)
    yield "gold", block(-1.42, 1.42, Y_FLOOR + 1.92, Y_FLOOR + 2.12, -1.0, 1.0)

    # 8 monumental crossing corner piers supporting the octagonal drum
    for corner in range(8):
        ang = corner * pi / 4.0 + pi / 8.0
        r_pier = (R_IN_BASE + 1.6) * OCT_SEC
        px, pz = r_pier * cos(ang), r_pier * sin(ang)
        # Massive chamfered pier shaft with green/white Florentine marble bands
        yield "travertine", frustum(2.85, 2.75, Y_FLOOR, Y_FLOOR + 2.2, px, pz, sections=8, phase=pi / 8.0)
        yield "marble_white", frustum(2.65, 2.60, Y_FLOOR + 2.2, Y_DRUM_BASE - 1.2, px, pz, sections=8, phase=pi / 8.0)
        for by in (6.5, 12.5, 18.5, Y_DRUM_BASE - 1.3):
            yield "marble_green", frustum(2.74, 2.74, by, by + 0.55, px, pz, sections=8, phase=pi / 8.0)
        yield "marble_white", frustum(2.85, 3.15, Y_DRUM_BASE - 0.85, Y_DRUM_BASE + 0.4, px, pz, sections=8, phase=pi / 8.0)

    # 8 monumental crossing pointed arches spanning between corner piers
    for face in range(8):
        half_span = R_IN_BASE * OCT_TAN
        arch_pts = pointed_arch_points(2.0 * half_span, 7.6, n_half=8)
        pts_3d = []
        for u_lat, y_off in arch_pts:
            x, z = _oct_pt(face, R_IN_BASE + 1.0, u_lat / half_span)
            pts_3d.append((x, 16.2 + y_off, z))
        ang = face * pi / 4.0
        yield from rib_chain(pts_3d, 2.4, 1.35, "travertine", ref_normal=(cos(ang), 0.0, sin(ang)))
        # Spandrel wall above crossing arch up to drum cornice
        for iu in range(8):
            u0 = -1.0 + iu * 0.25
            u1 = u0 + 0.25
            um = abs(0.5 * (u0 + u1))
            y_arch = 16.2 + 7.6 * sqrt(max(0.0, 1.0 - (um * 0.92) ** 2))
            if y_arch < Y_DRUM_BASE - 0.25:
                xa0, za0 = _oct_pt(face, R_IN_BASE + 0.2, u0)
                xb0, zb0 = _oct_pt(face, R_OUT_BASE + 0.2, u0)
                xa1, za1 = _oct_pt(face, R_IN_BASE + 0.2, u1)
                xb1, zb1 = _oct_pt(face, R_OUT_BASE + 0.2, u1)
                yield "marble_white", hexa(
                    (xa0, y_arch, za0), (xb0, y_arch, zb0),
                    (xa0, Y_DRUM_BASE + 0.1, za0), (xb0, Y_DRUM_BASE + 0.1, zb0),
                    (xa1, y_arch, za1), (xb1, y_arch, zb1),
                    (xa1, Y_DRUM_BASE + 0.1, za1), (xb1, Y_DRUM_BASE + 0.1, zb1),
                )


def _tribune_apses_and_exedrae():
    """Three 5-sided radiating tribune apses (East, North, South), four corner exedrae, and west nave stub."""
    # 3 Polygonal Tribune Apses at faces 0 (+X East), 2 (+Z South), 6 (-Z North)
    for face in (0, 2, 6):
        ang = face * pi / 4.0

        def _tribune_local():
            # Built along +X local axis, centered at (R_OUT_BASE - 1.2, 0, 0)
            cx = R_OUT_BASE - 0.8
            r_trib = 10.6
            y_eave = 22.8
            y_apex = 28.4
            n_sides = 5
            # 5 radiating facets spanning -75 deg to +75 deg around +X
            angs = np.linspace(-0.46 * pi, 0.46 * pi, n_sides + 1)
            # Base plinth & floor
            for k in range(n_sides):
                a0, a1 = angs[k], angs[k + 1]
                for r_in, r_out, ya, yb, role in (
                    (0.5, r_trib + 1.4, 0.0, Y_FLOOR, "plinth"),
                    (r_trib - 0.8, r_trib + 0.4, Y_FLOOR, y_eave, "marble_white"),
                ):
                    c0, s0 = cos(a0), sin(a0)
                    c1, s1 = cos(a1), sin(a1)
                    yield role, hexa(
                        (cx + r_in * c0, ya, r_in * s0),
                        (cx + r_out * c0, ya, r_out * s0),
                        (cx + r_in * c0, yb, r_in * s0),
                        (cx + r_out * c0, yb, r_out * s0),
                        (cx + r_in * c1, ya, r_in * s1),
                        (cx + r_out * c1, ya, r_out * s1),
                        (cx + r_in * c1, yb, r_in * s1),
                        (cx + r_out * c1, yb, r_out * s1),
                    )
                # Florentine green & pink marble decorative paneling + lancet window on each tribune facet
                am = 0.5 * (a0 + a1)
                cm, sm = cos(am), sin(am)
                tx, tz = -sm, cm
                # Corner buttress pilasters
                for aa in (a0, a1):
                    px, pz = cx + (r_trib + 0.5) * cos(aa), (r_trib + 0.5) * sin(aa)
                    yield "marble_green", frustum(0.65, 0.60, Y_FLOOR, y_eave + 0.4, px, pz, sections=6)
                # Green marble frieze bands & tall stained glass window
                for band_y in (6.5, 13.5, y_eave - 1.1):
                    yield from strut(
                        (cx + (r_trib + 0.45) * cos(a0), band_y, (r_trib + 0.45) * sin(a0)),
                        (cx + (r_trib + 0.45) * cos(a1), band_y, (r_trib + 0.45) * sin(a1)),
                        0.28,
                        0.52,
                        "marble_green",
                    )
                wx, wz = cx + (r_trib + 0.42) * cm, (r_trib + 0.42) * sm
                yield "glass_blue" if k % 2 == 0 else "glass_gold", hexa(
                    (wx - tx * 0.85, 14.5, wz - tz * 0.85),
                    (wx + tx * 0.85, 14.5, wz + tz * 0.85),
                    (wx - tx * 0.85, 20.4, wz - tz * 0.85),
                    (wx + tx * 0.85, 20.4, wz + tz * 0.85),
                    (wx - tx * 0.85 + cm * 0.14, 14.5, wz - tz * 0.85 + sm * 0.14),
                    (wx + tx * 0.85 + cm * 0.14, 14.5, wz + tz * 0.85 + sm * 0.14),
                    (wx - tx * 0.85 + cm * 0.14, 20.4, wz - tz * 0.85 + sm * 0.14),
                    (wx + tx * 0.85 + cm * 0.14, 20.4, wz + tz * 0.85 + sm * 0.14),
                )
                # Stepped terracotta semi-dome roof over each tribune facet
                for jc in range(5):
                    t0, t1 = jc / 5.0, (jc + 1) / 5.0
                    ra = max(0.3, (r_trib + 0.9) * (1.0 - t0))
                    rb = max(0.15, (r_trib + 0.9) * (1.0 - t1))
                    ya = y_eave + (y_apex - y_eave) * sin(0.5 * pi * t0)
                    yb = y_eave + (y_apex - y_eave) * sin(0.5 * pi * t1)
                    yield "terracotta", hexa(
                        (cx + ra * cos(a0), ya, ra * sin(a0)),
                        (cx + rb * cos(a0), yb, rb * sin(a0)),
                        (cx + ra * cos(a0), ya + 0.45, ra * sin(a0)),
                        (cx + rb * cos(a0), yb + 0.45, rb * sin(a0)),
                        (cx + ra * cos(a1), ya, ra * sin(a1)),
                        (cx + rb * cos(a1), yb, rb * sin(a1)),
                        (cx + ra * cos(a1), ya + 0.45, ra * sin(a1)),
                        (cx + rb * cos(a1), yb + 0.45, rb * sin(a1)),
                    )
                # White marble semi-dome rib along facet arris
                rib_pts = [
                    (
                        cx + (r_trib + 0.95) * (1.0 - t) * cos(a0),
                        y_eave + 0.45 + (y_apex - y_eave) * sin(0.5 * pi * t),
                        (r_trib + 0.95) * (1.0 - t) * sin(a0),
                    )
                    for t in np.linspace(0.0, 0.96, 6)
                ]
                yield from rib_chain(rib_pts, 0.38, 0.32, "marble_white")

        yield from rot_y(_tribune_local(), -ang)

    # 4 Diagonal Renaissance Tribune Exedrae (Brunelleschi's famous semi-circular buttress shells!)
    for face in (1, 3, 5, 7):
        ang = face * pi / 4.0

        def _exedra_local():
            cx = R_OUT_BASE + 0.4
            r_ex = 5.4
            y_base = 17.5
            y_top = 25.8
            y_dome = 29.8
            # Supporting lower buttress masonry drum
            yield "marble_white", frustum(r_ex + 0.4, r_ex + 0.2, 0.0, y_base, cx, 0.0, sections=12)
            yield "marble_green", frustum(r_ex + 0.52, r_ex + 0.52, y_base - 0.5, y_base + 0.2, cx, 0.0, sections=12)
            # Semicircular exedra drum wall with 5 paired Corinthian half-columns & scalloped niches
            n_seg = 10
            angs = np.linspace(-0.55 * pi, 0.55 * pi, n_seg + 1)
            for k in range(n_seg):
                a0, a1 = angs[k], angs[k + 1]
                yield "marble_white", regular_ring_block(r_ex - 0.7, r_ex, y_base, y_top, a0, a1, cx=cx)
                if k % 2 == 0:
                    # Paired classical engaged columns
                    for da in (-0.06, 0.06):
                        aa = a0 + da
                        yield "marble_pink", cylinder(0.24, y_base + 0.4, y_top - 0.5, cx + (r_ex + 0.22) * cos(aa), (r_ex + 0.22) * sin(aa), sections=8)
                else:
                    # Dark niche shadow panel between paired columns
                    am = 0.5 * (a0 + a1)
                    yield "marble_green", regular_ring_block(r_ex - 0.10, r_ex + 0.08, y_base + 1.2, y_top - 1.4, a0 + 0.05, a1 - 0.05, cx=cx)
            # Classical entablature cornice
            yield "marble_white", frustum(r_ex + 0.65, r_ex + 0.75, y_top - 0.25, y_top + 0.65, cx, 0.0, sections=12)
            # Conical terracotta half-dome cap
            for jc in range(5):
                t0, t1 = jc / 5.0, (jc + 1) / 5.0
                ra = max(0.25, (r_ex + 0.55) * (1.0 - t0))
                rb = max(0.12, (r_ex + 0.55) * (1.0 - t1))
                ya = y_top + 0.6 + (y_dome - y_top - 0.6) * sin(0.5 * pi * t0)
                yb = y_top + 0.6 + (y_dome - y_top - 0.6) * sin(0.5 * pi * t1)
                for k in range(n_seg):
                    a0, a1 = angs[k], angs[k + 1]
                    yield "terracotta", hexa(
                        (cx + ra * cos(a0), ya, ra * sin(a0)),
                        (cx + rb * cos(a0), yb, rb * sin(a0)),
                        (cx + ra * cos(a0), ya + 0.35, ra * sin(a0)),
                        (cx + rb * cos(a0), yb + 0.35, rb * sin(a0)),
                        (cx + ra * cos(a1), ya, ra * sin(a1)),
                        (cx + rb * cos(a1), yb, rb * sin(a1)),
                        (cx + ra * cos(a1), ya + 0.35, ra * sin(a1)),
                        (cx + rb * cos(a1), yb + 0.35, rb * sin(a1)),
                    )

        yield from rot_y(_exedra_local(), -ang)

    # Western Nave Choir Junction Bay (-X, face 4) so the crossing integrates into the cathedral nave
    nx0, nx1 = -28.0, -R_OUT_BASE + 0.6
    yield "plinth", block(nx0 - 0.8, nx1, 0.0, Y_FLOOR, -10.4, 10.4)
    for sz in (-1.0, 1.0):
        wz = sz * 8.8
        yield "marble_white", block(nx0, nx1, Y_FLOOR, 23.0, wz - 0.8, wz + 0.8)
        for by in (6.5, 13.5, 22.0):
            yield "marble_green", block(nx0 - 0.08, nx1 + 0.08, by, by + 0.55, wz - 0.88, wz + 0.88)
        # Pitched terracotta nave roof slopes
        for jc in range(5):
            t0, t1 = jc / 5.0, (jc + 1) / 5.0
            z0 = sz * (9.8 * (1.0 - t0))
            z1 = sz * (9.8 * (1.0 - t1))
            y0 = 23.0 + t0 * 5.6
            y1 = 23.0 + t1 * 5.6
            yield "terracotta", hexa(
                (nx0, y0, z0), (nx0, y1, z1),
                (nx0, y0 + 0.42, z0), (nx0, y1 + 0.42, z1),
                (nx1 + 1.0, y0, z0), (nx1 + 1.0, y1, z1),
                (nx1 + 1.0, y0 + 0.42, z0), (nx1 + 1.0, y1 + 0.42, z1),
            )


def _octagonal_drum_and_oculi():
    """Florentine polychrome marble octagonal drum pierced by 8 monumental circular stained-glass oculi."""
    y_oc = 30.6
    r_oc = 2.65
    y_bot = Y_DRUM_BASE
    y_top = Y_SPRING
    half_face = R_OUT_BASE * OCT_TAN

    for face in range(8):
        ang = face * pi / 4.0

        def _drum_face_local():
            # Local coords: +X is outward radial normal, Z is lateral along face [-half_face, +half_face]
            r_in = R_IN_BASE
            r_out = R_OUT_BASE
            # Wall around circular oculus opening built as 20 radial masonry wedges clamping to the rectangle
            n_w = 20
            for k in range(n_w):
                a0 = k * tau / n_w
                a1 = (k + 1) * tau / n_w
                z0_i, y0_i = r_oc * cos(a0), y_oc + r_oc * sin(a0)
                z1_i, y1_i = r_oc * cos(a1), y_oc + r_oc * sin(a1)
                # Project ray onto rectangular face bounds
                def _clamp_box(a):
                    ca, sa = cos(a), sin(a)
                    tz = (half_face / abs(ca)) if abs(ca) > 1e-4 else 1e6
                    ty = ((y_top - y_oc) / sa if sa > 0 else (y_oc - y_bot) / (-sa)) if abs(sa) > 1e-4 else 1e6
                    r_box = min(tz, ty)
                    return r_box * ca, y_oc + r_box * sa

                z0_o, y0_o = _clamp_box(a0)
                z1_o, y1_o = _clamp_box(a1)
                yield "marble_white", hexa(
                    (r_in, y0_i, z0_i), (r_out, y0_i, z0_i),
                    (r_in, y0_o, z0_o), (r_out, y0_o, z0_o),
                    (r_in, y1_i, z1_i), (r_out, y1_i, z1_i),
                    (r_in, y1_o, z1_o), (r_out, y1_o, z1_o),
                )

            # Florentine dark Prato green marble geometric inlay borders on the exterior drum face
            yield "marble_green", block(r_out - 0.05, r_out + 0.14, y_bot + 0.2, y_bot + 0.9, -half_face + 0.3, half_face - 0.3)
            yield "marble_green", block(r_out - 0.05, r_out + 0.14, y_top - 0.9, y_top - 0.2, -half_face + 0.3, half_face - 0.3)
            for sz in (-1.0, 1.0):
                yield "marble_green", block(
                    r_out - 0.05, r_out + 0.14, y_bot + 0.8, y_top - 0.8,
                    sz * (half_face - 1.1) - 0.32, sz * (half_face - 1.1) + 0.32,
                )

            # Concentric white & green marble carved oculus frame rings
            n_ring = 24
            for r_r, w_r, d_r, role in (
                (r_oc + 0.38, 0.42, 2.35, "marble_green"),
                (r_oc + 0.06, 0.34, 2.55, "marble_white"),
                (r_oc * 0.48, 0.16, 0.45, "marble_white"),
            ):
                pts = [(r_in + 1.0, y_oc + r_r * sin(i * tau / n_ring), r_r * cos(i * tau / n_ring)) for i in range(n_ring)]
                yield from rib_chain(pts, w_r, d_r, role, closed=True, ref_normal=(1, 0, 0))

            # Glowing stained-glass oculus medallion (8 radial jewel wedges)
            g_roles = ("glass_blue", "glass_gold", "glass_red", "glass_emerald")
            for k in range(8):
                a0 = k * tau / 8.0
                a1 = (k + 1) * tau / 8.0
                yield from strut(
                    (r_in + 1.0, y_oc + 0.3 * sin(a0), 0.3 * cos(a0)),
                    (r_in + 1.0, y_oc + r_oc * sin(a0), r_oc * cos(a0)),
                    0.12,
                    0.28,
                    "tracery",
                    ref_normal=(1, 0, 0),
                )
                r0, r1 = 0.25, r_oc * 0.94
                yield g_roles[(k + face) % len(g_roles)], hexa(
                    (r_in + 0.94, y_oc + r0 * sin(a0 + 0.05), r0 * cos(a0 + 0.05)),
                    (r_in + 0.94, y_oc + r1 * sin(a0 + 0.05), r1 * cos(a0 + 0.05)),
                    (r_in + 0.94, y_oc + r0 * sin(a1 - 0.05), r0 * cos(a1 - 0.05)),
                    (r_in + 0.94, y_oc + r1 * sin(a1 - 0.05), r1 * cos(a1 - 0.05)),
                    (r_in + 1.06, y_oc + r0 * sin(a0 + 0.05), r0 * cos(a0 + 0.05)),
                    (r_in + 1.06, y_oc + r1 * sin(a0 + 0.05), r1 * cos(a0 + 0.05)),
                    (r_in + 1.06, y_oc + r0 * sin(a1 - 0.05), r0 * cos(a1 - 0.05)),
                    (r_in + 1.06, y_oc + r1 * sin(a1 - 0.05), r1 * cos(a1 - 0.05)),
                )

            # Exterior drum gallery cornice & Baccio d'Agnolo marble arcade balustrade (y = 35.4 to 38.2)
            yield "marble_white", block(r_out - 0.2, r_out + 1.25, y_top - 0.7, y_top + 0.25, -half_face - 0.4, half_face + 0.4)
            yield "marble_green", block(r_out + 0.1, r_out + 1.32, y_top + 0.25, y_top + 0.55, -half_face - 0.4, half_face + 0.4)
            # Gallery arcade columns along face
            for j in range(9):
                gz = -half_face + 0.8 + j * ((2 * half_face - 1.6) / 8.0)
                yield "marble_white", cylinder(0.15, y_top + 0.55, y_top + 2.35, r_out + 0.92, gz, sections=8)
                yield "marble_pink", block(r_out + 0.72, r_out + 1.12, y_top + 2.30, y_top + 2.75, gz - 0.28, gz + 0.28)
            yield "marble_white", block(r_out + 0.55, r_out + 1.25, y_top + 2.70, y_top + 3.10, -half_face - 0.35, half_face + 0.35)
            # Interior stone walkway cornice inside the drum base
            yield "travertine", block(r_in - 1.05, r_in + 0.1, y_bot - 0.3, y_bot + 0.65, -half_face, half_face)

        yield from rot_y(_drum_face_local(), -ang)


def _double_shell_dome():
    """Brunelleschi's self-supporting double-shell pointed dome with herringbone inner masonry, spurs & marble ribs."""
    n_rings = 16
    # 1. INNER STRUCTURAL SHELL — authentic herringbone (*spina pesce*) coursed brickwork rings!
    for face in range(8):
        for ir in range(n_rings):
            t0, t1 = ir / n_rings, (ir + 1) / n_rings
            a0, y0 = dome_profile(t0, outer=False)
            a1, y1 = dome_profile(t1, outer=False)
            shell_t = 0.92 - 0.38 * t0  # thick at base, tapering gracefully near oculus
            # Horizontal brick panels divided into discrete herringbone segments
            n_u = 8 if ir < 10 else 6
            for iu in range(n_u):
                u0 = -1.0 + 2.0 * iu / n_u
                u1 = -1.0 + 2.0 * (iu + 1) / n_u
                # Alternate horizontal flat brick courses with upright locking *spina pesce* vertical bricks!
                is_upright = (iu + ir) % 3 == 0
                role = "brick_header" if is_upright else "brick"
                # Upright locking bricks stand slightly proud into the cavity to reveal herringbone craft
                extra_t = 0.24 if is_upright else 0.0
                p00 = _oct_pt(face, a0, u0)
                p10 = _oct_pt(face, a0 + shell_t + extra_t, u0)
                p01 = _oct_pt(face, a1, u0)
                p11 = _oct_pt(face, a1 + shell_t + extra_t, u0)
                q00 = _oct_pt(face, a0, u1)
                q10 = _oct_pt(face, a0 + shell_t + extra_t, u1)
                q01 = _oct_pt(face, a1, u1)
                q11 = _oct_pt(face, a1 + shell_t + extra_t, u1)
                yield role, hexa(
                    (p00[0], y0, p00[1]), (p10[0], y0, p10[1]),
                    (p01[0], y1, p01[1]), (p11[0], y1, p11[1]),
                    (q00[0], y0, q00[1]), (q10[0], y0, q10[1]),
                    (q01[0], y1, q01[1]), (q11[0], y1, q11[1]),
                )

    # 2. OUTER PROTECTIVE TERRACOTTA SHELL — coursed Florentine clay tiles on all 8 faces
    for face in range(8):
        for ir in range(n_rings):
            t0, t1 = ir / n_rings, (ir + 1) / n_rings
            a0, y0 = dome_profile(t0, outer=True)
            a1, y1 = dome_profile(t1, outer=True)
            t_out = 0.52 - 0.14 * t0
            n_u = 6 if ir < 11 else 4
            for iu in range(n_u):
                u0 = -0.96 + 1.92 * iu / n_u
                u1 = -0.96 + 1.92 * (iu + 1) / n_u
                p00 = _oct_pt(face, a0 - t_out, u0)
                p10 = _oct_pt(face, a0, u0)
                p01 = _oct_pt(face, a1 - t_out, u0)
                p11 = _oct_pt(face, a1, u0)
                q00 = _oct_pt(face, a0 - t_out, u1)
                q10 = _oct_pt(face, a0, u1)
                q01 = _oct_pt(face, a1 - t_out, u1)
                q11 = _oct_pt(face, a1, u1)
                yield "terracotta", hexa(
                    (p00[0], y0, p00[1]), (p10[0], y0, p10[1]),
                    (p01[0], y1, p01[1]), (p11[0], y1, p11[1]),
                    (q00[0], y0, q00[1]), (q10[0], y0, q10[1]),
                    (q01[0], y1, q01[1]), (q11[0], y1, q11[1]),
                )

    # 3. STRUCTURAL CAVITY SYSTEM: 8 Corner Stone Spurs + 16 Intermediate Meridian Ribs + Tension Chain Rings
    # 8 Primary Corner Spurs linking inner shell to outer shell & carrying the 8 exterior white marble ribs!
    for corner in range(8):
        ang = corner * pi / 4.0 + pi / 8.0
        cn, sn = cos(ang), sin(ang)
        tx, tz = -sn, cn
        # Corner radial spur blocks bridging the cavity between shells
        for ir in range(n_rings):
            t0, t1 = ir / n_rings, (ir + 1) / n_rings
            ai0, y0 = dome_profile(t0, outer=False)
            ao0, _ = dome_profile(t0, outer=True)
            ai1, y1 = dome_profile(t1, outer=False)
            ao1, _ = dome_profile(t1, outer=True)
            ri0, ro0 = (ai0 + 0.5) * OCT_SEC, (ao0 - 0.1) * OCT_SEC
            ri1, ro1 = (ai1 + 0.5) * OCT_SEC, (ao1 - 0.1) * OCT_SEC
            hw = 0.58 - 0.18 * t0
            yield "travertine", hexa(
                (ri0 * cn - hw * tx, y0, ri0 * sn - hw * tz),
                (ro0 * cn - hw * tx, y0, ro0 * sn - hw * tz),
                (ri1 * cn - hw * tx, y1, ri1 * sn - hw * tz),
                (ro1 * cn - hw * tx, y1, ro1 * sn - hw * tz),
                (ri0 * cn + hw * tx, y0, ri0 * sn + hw * tz),
                (ro0 * cn + hw * tx, y0, ro0 * sn + hw * tz),
                (ri1 * cn + hw * tx, y1, ri1 * sn + hw * tz),
                (ro1 * cn + hw * tx, y1, ro1 * sn + hw * tz),
            )
        # Iconic Exterior White Carrara Marble Corner Rib sweeping proudly up the octagon arris!
        rib_pts = []
        for k in range(n_rings + 1):
            t = k / n_rings
            ao, y = dome_profile(t, outer=True)
            r_rib = (ao + 0.24) * OCT_SEC
            rib_pts.append((r_rib * cn, y, r_rib * sn))
        yield from rib_chain(rib_pts, 1.18, 0.85, "marble_white", ref_normal=(tx, 0.0, tz))

    # 16 Intermediate Meridian Ribs (2 per face inside the inter-shell hollow cavity)
    for face in range(8):
        for u_rib in (-0.36, 0.36):
            for ir in range(n_rings):
                t0, t1 = ir / n_rings, (ir + 1) / n_rings
                ai0, y0 = dome_profile(t0, outer=False)
                ao0, _ = dome_profile(t0, outer=True)
                ai1, y1 = dome_profile(t1, outer=False)
                ao1, _ = dome_profile(t1, outer=True)
                du = 0.045
                p00 = _oct_pt(face, ai0 + 0.65, u_rib - du)
                p10 = _oct_pt(face, ao0 - 0.40, u_rib - du)
                p01 = _oct_pt(face, ai1 + 0.65, u_rib - du)
                p11 = _oct_pt(face, ao1 - 0.40, u_rib - du)
                q00 = _oct_pt(face, ai0 + 0.65, u_rib + du)
                q10 = _oct_pt(face, ao0 - 0.40, u_rib + du)
                q01 = _oct_pt(face, ai1 + 0.65, u_rib + du)
                q11 = _oct_pt(face, ao1 - 0.40, u_rib + du)
                yield "limestone", hexa(
                    (p00[0], y0, p00[1]), (p10[0], y0, p10[1]),
                    (p01[0], y1, p01[1]), (p11[0], y1, p11[1]),
                    (q00[0], y0, q00[1]), (q10[0], y0, q10[1]),
                    (q01[0], y1, q01[1]), (q11[0], y1, q11[1]),
                )

    # 4 Concentric Sandstone & Chestnut-Timber Tension Chain Rings inside the hollow cavity!
    for t_ring, role in ((0.14, "limestone"), (0.30, "timber"), (0.50, "limestone"), (0.68, "timber"), (0.84, "limestone")):
        ai, yr = dome_profile(t_ring, outer=False)
        ao, _ = dome_profile(t_ring, outer=True)
        rm = 0.5 * (ai + ao) + 0.1
        for face in range(8):
            # Split each tension ring face into 2 scarf-joined beams
            for u0, u1 in ((-0.96, 0.0), (0.0, 0.96)):
                p0 = _oct_pt(face, rm, u0)
                p1 = _oct_pt(face, rm, u1)
                yield from strut((p0[0], yr, p0[1]), (p1[0], yr, p1[1]), 0.42, 0.48, role)


def _brunelleschi_lantern():
    """Octagonal white marble compression ring, flying-buttressed lantern, fluted cone & gilded Verrocchio orb."""
    y0 = Y_DOME_TOP
    # Massive octagonal marble compression ring (serraglio) capping both shells around the central oculus
    for k in range(8):
        a0 = k * pi / 4.0 - pi / 8.0
        a1 = a0 + pi / 4.0
        yield "marble_white", regular_ring_block(R_IN_TOP - 0.2, R_OUT_TOP + 1.35, y0 - 0.4, y0 + 1.9, a0, a1)
        yield "marble_green", regular_ring_block(R_OUT_TOP + 1.15, R_OUT_TOP + 1.48, y0 + 1.65, y0 + 2.05, a0, a1)

    # Lantern body: 8 tall arched openings framed by 8 Classical flying-buttress scroll piers!
    y_lan0 = y0 + 1.9
    y_lan1 = y_lan0 + 10.6
    r_lan = 3.55
    for k in range(8):
        ang = k * pi / 4.0 + pi / 8.0
        cn, sn = cos(ang), sin(ang)
        tx, tz = -sn, cn
        # Corner lantern pier
        px, pz = r_lan * cn, r_lan * sn
        yield "marble_white", frustum(0.64, 0.60, y_lan0, y_lan1, px, pz, sections=8, phase=pi / 8.0)
        # Signature Brunelleschi radiating classical flying buttress with arched cutout & volute scroll!
        bx, bz = (r_lan + 1.55) * cn, (r_lan + 1.55) * sn
        yield "marble_white", frustum(0.55, 0.48, y_lan0 - 0.2, y_lan0 + 6.4, bx, bz, sections=8, phase=pi / 8.0)
        yield "marble_green", frustum(0.62, 0.62, y_lan0 + 6.2, y_lan0 + 6.55, bx, bz, sections=8, phase=pi / 8.0)
        # Sloping marble scroll strut leaning from outer buttress to upper lantern pier
        yield from strut(
            ((r_lan + 1.50) * cn, y_lan0 + 6.3, (r_lan + 1.50) * sn),
            ((r_lan + 0.15) * cn, y_lan1 - 0.8, (r_lan + 0.15) * sn),
            0.52,
            0.68,
            "marble_white",
            ref_normal=(tx, 0.0, tz),
        )
        # Lower tie arch connecting buttress to pier
        yield from strut(
            ((r_lan + 1.45) * cn, y_lan0 + 3.2, (r_lan + 1.45) * sn),
            ((r_lan + 0.20) * cn, y_lan0 + 4.4, (r_lan + 0.20) * sn),
            0.40,
            0.46,
            "marble_white",
            ref_normal=(tx, 0.0, tz),
        )
        # Classical pinnacle finial atop each flying buttress
        yield "marble_white", frustum(0.42, 0.08, y_lan0 + 6.55, y_lan0 + 8.6, bx, bz, sections=8, phase=pi / 8.0)

        # Tall arched lantern window glazing between piers
        ang_next = (k + 1) * pi / 4.0 + pi / 8.0
        am = 0.5 * (ang + ang_next)
        cm, sm = cos(am), sin(am)
        tmx, tmz = -sm, cm
        wx, wz = (r_lan - 0.22) * cm, (r_lan - 0.22) * sm
        yield "glass_gold" if k % 2 == 0 else "glass_blue", hexa(
            (wx - tmx * 0.72, y_lan0 + 0.8, wz - tmz * 0.72),
            (wx + tmx * 0.72, y_lan0 + 0.8, wz + tmz * 0.72),
            (wx - tmx * 0.72, y_lan1 - 1.2, wz - tmz * 0.72),
            (wx + tmx * 0.72, y_lan1 - 1.2, wz + tmz * 0.72),
            (wx - tmx * 0.72 + cm * 0.10, y_lan0 + 0.8, wz - tmz * 0.72 + sm * 0.10),
            (wx + tmx * 0.72 + cm * 0.10, y_lan0 + 0.8, wz + tmz * 0.72 + sm * 0.10),
            (wx - tmx * 0.72 + cm * 0.10, y_lan1 - 1.2, wz - tmz * 0.72 + sm * 0.10),
            (wx + tmx * 0.72 + cm * 0.10, y_lan1 - 1.2, wz + tmz * 0.72 + sm * 0.10),
        )

    # Lantern entablature cornice & attic frieze
    yield "marble_white", frustum(r_lan + 0.65, r_lan + 0.85, y_lan1 - 0.3, y_lan1 + 0.85, 0.0, 0.0, sections=8, phase=pi / 8.0)
    yield "marble_green", frustum(r_lan + 0.35, r_lan + 0.35, y_lan1 + 0.85, y_lan1 + 1.55, 0.0, 0.0, sections=8, phase=pi / 8.0)

    # Ribbed white marble conical lantern spire
    y_sp0 = y_lan1 + 1.55
    y_sp1 = y_sp0 + 5.6
    yield "marble_white", frustum(r_lan + 0.15, 0.35, y_sp0, y_sp1, 0.0, 0.0, sections=8, phase=pi / 8.0)
    for k in range(8):
        ang = k * pi / 4.0 + pi / 8.0
        yield from strut(
            ((r_lan + 0.18) * cos(ang), y_sp0, (r_lan + 0.18) * sin(ang)),
            (0.36 * cos(ang), y_sp1, 0.36 * sin(ang)),
            0.24,
            0.26,
            "marble_white",
        )

    # Verrocchio's Gilded Bronze Orb (Palla) & Cross crowning the dome at ~85 m!
    y_orb = y_sp1 + 1.15
    yield "gold", frustum(0.46, 0.30, y_sp1 - 0.1, y_orb - 0.85, 0.0, 0.0, sections=12)
    # Faceted gilded orb sphere (4 stacked frustums)
    r_orb = 1.05
    for j in range(6):
        a0 = -0.5 * pi + j * pi / 6.0
        a1 = -0.5 * pi + (j + 1) * pi / 6.0
        r0 = max(0.08, r_orb * cos(a0))
        r1 = max(0.08, r_orb * cos(a1))
        yield "gold", frustum(r0, r1, y_orb + r_orb * sin(a0), y_orb + r_orb * sin(a1), 0.0, 0.0, sections=16)
    # Crowning gilt cross
    y_cr = y_orb + r_orb
    yield "gold", cylinder(0.11, y_cr - 0.1, y_cr + 2.5, 0.0, 0.0, sections=8)
    yield "gold", block(-0.85, 0.85, y_cr + 1.35, y_cr + 1.58, -0.10, 0.10)


def members():
    """Yield all watertight solid (role, trimesh.Trimesh) members of Florence Duomo."""
    yield from _crossing_podium_and_choir()
    yield from _tribune_apses_and_exedrae()
    yield from _octagonal_drum_and_oculi()
    yield from _double_shell_dome()
    yield from _brunelleschi_lantern()
