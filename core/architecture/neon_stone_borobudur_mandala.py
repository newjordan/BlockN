"""Borobudur Volcanic-Andesite Stepped Stupa Mandala (Sailendra Central Java, c. 800 CE).

Y-up, metres. Centered on the Great Central Stupa at (0, 0).
Five redented square narrative-gallery terraces (Rupadhatu) pierced by 4 cardinal
Kala-Makara arched stairways transition to three concentric circular terraces
(Arupadhatu) ringed by exactly 32 + 24 + 16 = 72 perforated bell-shaped dagoba
stupas enclosing seated Buddha statues beneath the monumental central bell stupa.
"""
from math import cos, pi, sin, tau

import numpy as np

from .neon_stone_monuments import (
    block,
    cylinder_y,
    dome_course_block,
    ring_wedge,
    rotate_y,
)

SQUARE_TERRACE_RADII = (41.0, 35.6, 30.4, 25.4, 20.6)
CIRCULAR_TERRACES = (
    (18.6, 18.8, 32),  # (ring radius for stupas, terrace floor y, exact stupa count)
    (14.5, 21.0, 24),
    (10.6, 23.2, 16),
)
CENTRAL_BASE_Y = 25.4
CENTRAL_TOP_Y = 38.4


def perforated_dagoba_stupa(cx, cz, y0, r=1.18):
    """Perforated Javanese volcanic-andesite bell stupa (dagoba) enclosing a seated stone Buddha."""
    # Molded circular lotus pedestal (padmasana)
    yield 'andesite_light', cylinder_y(r * 1.15, y0, y0 + 0.38, cx, cz, sections=12, r_top=r * 1.02)
    yield 'andesite', cylinder_y(r * 1.02, y0 + 0.38, y0 + 0.72, cx, cz, sections=12, r_top=r * 0.94)
    # Seated stone Buddha figure visible inside the perforated bell lattice!
    yield 'buddha', cylinder_y(r * 0.38, y0 + 0.72, y0 + 1.48, cx, cz, sections=8, r_top=r * 0.22)
    yield 'buddha', cylinder_y(r * 0.20, y0 + 1.48, y0 + 1.82, cx, cz, sections=8, r_top=r * 0.14)

    # Perforated lattice bell dome (6 radial stone lattice ribs + mid hoop leaving diamond/square apertures!)
    y_bell = y0 + 0.72
    bell_h = r * 1.52
    for k in range(6):
        a0 = k * tau / 6
        a1 = a0 + 0.42 * (tau / 6)
        # Lower bell rib curving slightly inward
        yield 'dagoba', ring_wedge(r * 0.72, r * 0.94, y_bell, y_bell + bell_h * 0.55, a0, a1,
                                   cx=cx, cz=cz, r_top_shift=-r * 0.14)
        # Upper bell rib converging to harmika neck (staggered by half-bay for authentic lattice perforation!)
        b0 = a0 + 0.5 * (tau / 6)
        b1 = b0 + 0.46 * (tau / 6)
        yield 'dagoba', ring_wedge(r * 0.54, r * 0.78, y_bell + bell_h * 0.52, y_bell + bell_h, b0, b1,
                                   cx=cx, cz=cz, r_top_shift=-r * 0.22)
    # Molded equatorial lattice hoop ring tying the 6 ribs together
    yield 'andesite_light', cylinder_y(r * 0.84, y_bell + bell_h * 0.46, y_bell + bell_h * 0.58, cx, cz, sections=12)

    # Crowning square harmika box & tapering octagonal umbrella pinnacle (chattra)
    y_h = y_bell + bell_h
    hs = r * 0.44
    yield 'andesite_light', block(cx - hs, cx + hs, y_h, y_h + 0.42, cz - hs, cz + hs)
    yield 'andesite', cylinder_y(r * 0.24, y_h + 0.42, y_h + 1.28, cx, cz, sections=8, r_top=r * 0.08)


def _niche_shrine_pinnacle(cx, cz, y0):
    """Carved Buddha-niche shrine & miniature bell stupa crowning the Rupadhatu gallery balustrades."""
    yield 'andesite_light', block(cx - 0.62, cx + 0.62, y0, y0 + 1.05, cz - 0.55, cz + 0.55)
    yield 'andesite_dark', block(cx - 0.36, cx + 0.36, y0 + 0.15, y0 + 0.88, cz - 0.60, cz - 0.48)
    yield 'andesite', block(cx - 0.70, cx + 0.70, y0 + 1.05, y0 + 1.38, cz - 0.62, cz + 0.62)
    yield 'andesite_light', cylinder_y(0.42, y0 + 1.38, y0 + 2.05, cx, cz, sections=8, r_top=0.14)


def _kala_makara_gateway(r_edge, y0, h=3.4):
    """Stepped Javanese Kala-Makara arched stairway portal gate on canonical -Z cardinal axis."""
    # Flanking sculpted makara jamb piers leaving a 2.2 m stairway passage open
    for sx in (-1, 1):
        xa, xb = (1.15, 2.35) if sx > 0 else (-2.35, -1.15)
        yield 'andesite_light', block(xa, xb, y0, y0 + h, -r_edge - 0.85, -r_edge + 1.25)
        yield 'carving', block(xa - 0.12, xb + 0.12, y0 + h - 0.55, y0 + h + 0.1, -r_edge - 1.05, -r_edge + 1.35)
    # Stepped corbelled Kala lintel crown & miniature stupa finial over the gateway!
    for step in range(3):
        hw = 2.45 - step * 0.52
        ya = y0 + h + step * 0.55
        yield 'carving' if step == 0 else 'andesite_light', block(-hw, hw, ya, ya + 0.55, -r_edge - 0.95 + step * 0.15, -r_edge + 1.30 - step * 0.15)
    yield 'andesite', cylinder_y(0.55, y0 + h + 1.65, y0 + h + 2.65, 0.0, -r_edge + 0.18, sections=8, r_top=0.14)


def _square_rupadhatu_terraces():
    """Hidden-foot Kamadhatu base + 5 redented square circumambulation gallery terraces & 4 axial stairways."""
    # Broad stepped Kamadhatu volcanic-andesite foundation platform (y = -1.4..2.8 m)
    yield 'andesite_dark', block(-50.0, 50.0, -1.4, 0.0, -50.0, 50.0)
    yield 'andesite', block(-46.8, 46.8, 0.0, 1.8, -46.8, 46.8)
    yield 'andesite_light', block(-47.2, 47.2, 1.8, 2.8, -47.2, 47.2)

    # Five rising redented square gallery terraces (y = 2.8..18.8 m, each tier 3.2 m tall)
    dh = 3.2
    for t_idx, r_out in enumerate(SQUARE_TERRACE_RADII):
        y0 = 2.8 + t_idx * dh
        y1 = y0 + dh
        # Authentic Javanese redented (20-corner) cruciform plan: central projecting face + stepped corner wings!
        r_mid = r_out * 0.88
        r_proj = r_out * 0.62

        # Solid stepped terrace core & recessed bas-relief retaining wall
        yield 'andesite_dark', block(-r_mid, r_mid, y0, y1 - 0.35, -r_mid, r_mid)
        yield 'andesite', block(-r_out, r_out, y0, y1 - 0.35, -r_proj, r_proj)
        yield 'andesite', block(-r_proj, r_proj, y0, y1 - 0.35, -r_out, r_out)
        # Projecting carved lotus cornice ledge capping each retaining terrace!
        yield 'andesite_light', block(-r_mid - 0.35, r_mid + 0.35, y1 - 0.35, y1, -r_mid - 0.35, r_mid + 0.35)
        yield 'andesite_light', block(-r_out - 0.35, r_out + 0.35, y1 - 0.35, y1, -r_proj - 0.35, r_proj + 0.35)
        yield 'andesite_light', block(-r_proj - 0.35, r_proj + 0.35, y1 - 0.35, y1, -r_out - 0.35, r_out + 0.35)

        # Outer Carved Gallery Balustrade Walls + Rhythmic Row of Miniature Buddha Niche Shrines on all 4 sides!
        def one_balustrade_side():
            # Outer balustrade parapet rising 1.45 m along z = -r_out (leaving open stairway gap |x| < 2.2)
            for sx in (-1, 1):
                xa, xb = (2.3, r_proj) if sx > 0 else (-r_proj, -2.3)
                yield 'andesite', block(xa, xb, y1, y1 + 1.35, -r_out, -r_out + 0.85)
                yield 'carving', block(xa, xb, y1 + 1.35, y1 + 1.62, -r_out - 0.12, -r_out + 0.95)
                # Stepped corner wing balustrade at z = -r_mid
                wa, wb = (r_proj, r_mid) if sx > 0 else (-r_mid, -r_proj)
                yield 'andesite', block(wa, wb, y1, y1 + 1.35, -r_mid, -r_mid + 0.85)
                yield 'carving', block(wa, wb, y1 + 1.35, y1 + 1.62, -r_mid - 0.12, -r_mid + 0.95)
                # Return jog connecting -r_out to -r_mid at x = ±r_proj
                jx0, jx1 = (r_proj - 0.85, r_proj) if sx > 0 else (-r_proj, -r_proj + 0.85)
                yield 'andesite', block(jx0, jx1, y1, y1 + 1.35, -r_out, -r_mid)

            # Rhythmic Buddha-niche shrine pinnacles marching along the balustrade top!
            n_shrines = max(3, int((r_proj - 3.6) / 3.2))
            for sx in (-1, 1):
                for k in range(n_shrines):
                    sx_pos = sx * (3.8 + k * ((r_proj - 4.8) / max(1, n_shrines - 1)))
                    yield from _niche_shrine_pinnacle(sx_pos, -r_out + 0.42, y1 + 1.62)
                # Corner wing pinnacle shrine
                yield from _niche_shrine_pinnacle(sx * (r_mid - 1.2), -r_mid + 0.42, y1 + 1.62)

            # Kala-Makara arched gateway portal + steep stone staircase climbing from y0 to y1!
            yield from _kala_makara_gateway(r_out - 0.2, y1, h=3.1)
            n_st = 7
            for s in range(n_st):
                ya = y0 + s * (dh / n_st)
                yb = ya + (dh / n_st)
                za = -(r_out + 4.4) + s * (4.6 / n_st)
                yield 'andesite_light', block(-1.25, 1.25, ya, yb, za, za + 0.78)
            for sx in (-1, 1):
                cx0, cx1 = (1.25, 1.85) if sx > 0 else (-1.85, -1.25)
                yield 'carving', block(cx0, cx1, y0, y1 + 0.4, -(r_out + 4.4), -r_out + 0.3)

        side_parts = list(one_balustrade_side())
        for rot_k in range(4):
            yield from rotate_y(side_parts, rot_k * 0.5 * pi)

    # Four grand entry staircases climbing from ground plaza (y=0) up to Kamadhatu terrace (y=2.8)
    def ground_stair():
        for s in range(7):
            ya = s * (2.8 / 7)
            yb = (s + 1) * (2.8 / 7)
            yield 'andesite_light', block(-2.4, 2.4, ya, yb, -50.6 + s * 0.55, -46.6)
        yield from _kala_makara_gateway(46.8, 2.8, h=3.4)
    gst = list(ground_stair())
    for rot_k in range(4):
        yield from rotate_y(gst, rot_k * 0.5 * pi)


def _circular_arupadhatu_and_central_stupa():
    """Three concentric circular Arupadhatu terraces with 32+24+16 = 72 perforated dagoba stupas & Central Great Stupa!"""
    # 1. Three Concentric Circular Volcanic-Andesite Terraces (y = 18.8..25.4 m)
    for r_ring, y_floor, n_stupas in CIRCULAR_TERRACES:
        r_terrace = r_ring + 1.85
        # Circular molded terrace drum + cornice ring
        yield 'andesite_dark', cylinder_y(r_terrace, y_floor - 2.2, y_floor - 0.45, 0.0, 0.0, sections=48)
        yield 'andesite_light', cylinder_y(r_terrace + 0.32, y_floor - 0.45, y_floor, 0.0, 0.0, sections=48)
        # Cardinal stone steps bridging between circular terraces (4 sides)
        for rot_k in range(4):
            def cstep():
                for s in range(5):
                    ya = (y_floor - 2.2) + s * (2.2 / 5)
                    yb = ya + (2.2 / 5)
                    yield 'andesite_light', block(-1.15, 1.15, ya, yb, -(r_terrace + 1.8) + s * 0.38, -r_terrace + 0.2)
            yield from rotate_y(cstep(), rot_k * 0.5 * pi)

        # EXACT 32 / 24 / 16 PERFORATED BELL-SHAPED DAGOBA STUPAS ringing each circular terrace!
        # Offset phase by half a step so cardinal staircases pass cleanly between stupas!
        for i in range(n_stupas):
            ang = (i + 0.5) * (tau / n_stupas)
            yield from perforated_dagoba_stupa(r_ring * cos(ang), r_ring * sin(ang), y_floor, r=1.18)

    # 2. COLOSSAL CENTRAL GREAT BELL STUPA (y = 25.4..38.4 m, R = 6.8 m)
    # Double-stepped circular lotus pedestal with hollow sealed relic vault inside (visible in section/cutaway!)
    y0 = CENTRAL_BASE_Y
    for i in range(32):
        a0, a1 = i * tau / 32, (i + 1) * tau / 32
        yield 'andesite_dark', ring_wedge(3.2, 7.2, y0 - 2.2, y0, a0, a1)
        yield 'andesite_light', ring_wedge(3.2, 7.45, y0, y0 + 0.65, a0, a1)
        yield 'andesite', ring_wedge(3.2, 6.75, y0 + 0.65, y0 + 1.85, a0, a1)
        yield 'andesite_light', ring_wedge(3.2, 6.95, y0 + 1.85, y0 + 2.35, a0, a1)
    # Floor of the sealed inner relic chamber inside the Great Stupa
    yield 'andesite', cylinder_y(3.3, y0 - 0.5, y0 + 0.2, 0.0, 0.0, sections=24)
    yield 'buddha', cylinder_y(1.05, y0 + 0.2, y0 + 2.6, 0.0, 0.0, sections=12, r_top=0.45)

    # Monumental smooth dressed-andesite bell dome (anda, y = 27.75..33.8 m, R = 6.35 m)
    y_dome0 = y0 + 2.35  # 27.75
    n_rings, n_az = 9, 32
    phis = np.linspace(0.0, 0.455 * pi, n_rings + 1)
    for j in range(n_rings):
        p0, p1 = float(phis[j]), float(phis[j + 1])
        r0, yy0 = 6.35 * cos(p0), 6.25 * sin(p0)
        r1, yy1 = 6.35 * cos(p1), 6.25 * sin(p1)
        th = 1.65 - 0.45 * (j / n_rings)
        for i in range(n_az):
            a0, a1 = i * tau / n_az, (i + 1) * tau / n_az
            yield 'andesite' if (i + j) % 2 == 0 else 'andesite_light', dome_course_block(
                0.0, y_dome0, 0.0,
                max(0.45, r0 - th), yy0, r0, yy0,
                max(0.45, r1 - th), yy1, r1, yy1,
                a0, a1,
            )

    # Crown square Harmika relic box & soaring octagonal Stupa Spire (y = 33.6..38.8 m)
    y_h = y_dome0 + 6.05
    yield 'andesite_light', block(-1.75, 1.75, y_h - 0.2, y_h + 1.25, -1.75, 1.75)
    yield 'carving', block(-1.95, 1.95, y_h + 1.25, y_h + 1.65, -1.95, 1.95)
    # Stepped octagonal chattra spire shaft
    for step in range(5):
        rs = 1.05 - step * 0.16
        ya = y_h + 1.65 + step * 0.65
        yield 'andesite' if step % 2 == 0 else 'andesite_light', cylinder_y(rs, ya, ya + 0.65, 0.0, 0.0, sections=8, r_top=rs * 0.85)
    yield 'andesite_light', cylinder_y(0.28, y_h + 4.9, y_h + 5.7, 0.0, 0.0, sections=8, r_top=0.06)


def members():
    """Yield watertight (role, Trimesh) volcanic-andesite masonry members of Borobudur."""
    yield from _square_rupadhatu_terraces()
    yield from _circular_arupadhatu_and_central_stupa()
