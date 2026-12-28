"""Chartres High-Gothic Choir, Double Ambulatory, Spoked Flying Buttresses & Labyrinth (1194-1220).

Archetypal High-Gothic three-storey cathedral elevation:
  - Alternating Chartres *piliers cantonnés* (cylindrical/octagonal core piers
    with 4 engaged shafts) supporting tall pointed main arcades, continuous
    arcaded triforium gallery, and monumental Chartres-blue rose-topped
    double-lancet clerestory windows.
  - Iconic Chartres spoked-wheel double-tier flying buttresses (twin concentric
    flyer arches joined by radiating stone colonnette spokes + upper flyer)
    leaping across double vaulted side aisles and the double ambulatory.
  - Semicircular 7-bay apse hemicycle, double ambulatory, and 5 radiating
    polygonal chevet chapels beneath Chartres' signature verdigris copper roof.
  - Inlaid concentric floor Labyrinth (R = 6.2 m) in the central nave pavement.
"""
from math import cos, pi, sin, sqrt, tau
import numpy as np

from .neon_cathedral_craft import (
    block,
    clustered_pier,
    cylinder,
    frustum,
    gothic_lancet_window,
    hexa,
    pinnacle,
    pointed_arch_points,
    pointed_arch_y,
    quadripartite_vault,
    regular_ring_block,
    rib_chain,
    rose_window,
    rot_y,
    strut,
)

# Primary dimensions (metres, Y-up; Z longitudinal nave/choir -24..+6, apse center at z=+6)
BAY_ZS = (-24.0, -18.0, -12.0, -6.0, 0.0, 6.0)
APSE_CZ = 6.0
HALF_N = 7.2        # central choir/nave half-width (14.4 m clear vault span)
AISLE1_X = 12.6     # inner aisle pier line
AISLE2_X = 18.0     # outer aisle wall line
BUTTRESS_X = 19.6   # outer flying-buttress pier centerline

Y_FLOOR = 0.8
Y_ARCADE_SPR = 11.4
Y_AISLE_CROWN = 14.8
Y_TRIF_BOT = 15.6
Y_TRIF_TOP = 19.8
Y_CLER_BOT = 20.0
Y_HIGH_SPR = 26.6
Y_HIGH_CROWN = 35.8
Y_EAVE = 35.6
Y_RIDGE = 46.8
APSE_BAYS = 7


def _apse_angles():
    """8 radial angles from -pi/2 (-X) through 0 (+Z east) to +pi/2 (+X)."""
    return [-0.5 * pi + k * pi / APSE_BAYS for k in range(APSE_BAYS + 1)]


def _apse_pt(ang, r):
    return r * sin(ang), APSE_CZ + r * cos(ang)


def _podium_floor_and_labyrinth():
    """Stepped limestone plinth, checkered nave/aisle floors, and iconic inlaid Chartres Floor Labyrinth."""
    # Stepped rectangular podium for nave/choir + semicircular chevet podium
    for pad, y0, y1 in ((3.2, 0.0, 0.40), (2.4, 0.40, Y_FLOOR)):
        yield "plinth", block(-BUTTRESS_X - pad, BUTTRESS_X + pad, y0, y1, BAY_ZS[0] - 2.0, APSE_CZ + 0.5)
        for k in range(14):
            a0 = k * pi / 14.0
            a1 = (k + 1) * pi / 14.0
            yield "plinth", regular_ring_block(0.5, AISLE2_X + 6.8 + pad * 0.5, y0, y1, a0, a1, cx=0.0, cz=APSE_CZ)
        yield "plinth", frustum(0.8, 0.8, y0, y1, 0.0, APSE_CZ, sections=12)

    # Stone pavement under nave, choir, and aisles
    yield "floor_light", block(-AISLE2_X - 0.3, AISLE2_X + 0.3, Y_FLOOR, Y_FLOOR + 0.12, BAY_ZS[0] - 0.3, APSE_CZ + 0.2)
    for k in range(14):
        a0 = k * pi / 14.0
        a1 = (k + 1) * pi / 14.0
        yield "floor_light", regular_ring_block(0.4, AISLE2_X + 5.8, Y_FLOOR, Y_FLOOR + 0.12, a0, a1, cx=0.0, cz=APSE_CZ)

    # ICONIC CHARTRES INLAID FLOOR LABYRINTH centered at (0, -15.0) in the nave!
    lz = -15.0
    ly0, ly1 = Y_FLOOR + 0.12, Y_FLOOR + 0.24
    # 11 concentric inlaid black/white stone paths + 4 cardinal turn walls + central rosette + outer lunations!
    n_rings = 9
    r_inner = 1.25
    r_outer = 6.15
    dr = (r_outer - r_inner) / n_rings
    n_seg = 24
    for ir in range(n_rings):
        ra = r_inner + ir * dr
        rb = ra + dr * 0.86
        for iseg in range(n_seg):
            a0 = iseg * tau / n_seg
            a1 = (iseg + 1) * tau / n_seg
            # Leave narrow walking channel breaks along cardinal axes to form the authentic labyrinth path!
            if (ir % 2 == 0 and iseg in (0, 12)) or (ir % 2 == 1 and iseg in (6, 18)):
                role = "floor_light"
            else:
                role = "floor_dark" if ir % 2 == 0 else "limestone"
            yield role, regular_ring_block(ra, rb, ly0, ly1, a0, a1, cx=0.0, cz=lz)
    # 4 cardinal radial turn dividers across labyrinth bands
    for ang in (0.0, 0.5 * pi, pi, 1.5 * pi):
        ca, sa = cos(ang), sin(ang)
        yield from strut(
            ((r_inner + 0.3) * ca, ly0 + 0.06, lz + (r_inner + 0.3) * sa),
            ((r_outer - 0.1) * ca, ly0 + 0.06, lz + (r_outer - 0.1) * sa),
            0.22,
            0.14,
            "floor_dark",
        )
    # Central six-lobed Chartres labyrinth rosette & gilded bronze center plaque
    yield "floor_dark", frustum(r_inner * 0.96, r_inner * 0.96, ly0, ly1, 0.0, lz, sections=12)
    yield "gold", frustum(0.62, 0.58, ly1 - 0.02, ly1 + 0.08, 0.0, lz, sections=6)
    # Outer serrated stone lunations around the labyrinth circumference
    for k in range(36):
        a = k * tau / 36.0
        yield "floor_dark", frustum(0.22, 0.16, ly0, ly1 + 0.02, (r_outer + 0.18) * cos(a), lz + (r_outer + 0.18) * sin(a), sections=6)

    # Raised Sanctuary Altar Platform in the eastern choir hemicycle (z = 2..9)
    for s in range(3):
        y0 = Y_FLOOR + 0.12 + s * 0.24
        yield "marble_white", frustum(5.8 - s * 0.45, 5.8 - s * 0.45, y0, y0 + 0.24, 0.0, APSE_CZ, sections=12)
    ay = Y_FLOOR + 0.84
    yield "marble_white", block(-1.8, 1.8, ay, ay + 1.15, APSE_CZ - 0.9, APSE_CZ + 0.9)
    yield "gold", block(-1.92, 1.92, ay + 1.12, ay + 1.30, APSE_CZ - 1.0, APSE_CZ + 1.0)


def _three_storey_nave_and_choir():
    """Alternating piliers cantonnés, tall ground arcade, dark triforium, rose-topped clerestory, double aisles & vaults."""
    # Main arcade piers (piliers cantonnés), inner aisle piers, and outer aisle wall responds
    for k, z in enumerate(BAY_ZS):
        for sx in (-1.0, 1.0):
            # Chartres Pilier Cantonné at x = ±HALF_N (alternating cylindrical/octagonal styling via shaft phase)
            yield from clustered_pier(
                sx * HALF_N,
                z,
                Y_FLOOR + 0.12,
                Y_ARCADE_SPR,
                r_core=0.68,
                n_shafts=4,
                r_shaft=0.22,
                shaft_phase=0.0 if k % 2 == 0 else pi / 4.0,
                role_stone="limestone",
                role_shaft="shaft",
                role_cap="carving",
                annulet_ys=(5.8,),
            )
            # Continuous High-Vault Wall Respond Shafts rising past triforium & clerestory to Y_HIGH_SPR!
            yield from clustered_pier(
                sx * (HALF_N - 0.12),
                z,
                Y_ARCADE_SPR,
                Y_HIGH_SPR,
                r_core=0.30,
                n_shafts=3,
                r_shaft=0.11,
                shaft_phase=pi if sx > 0 else 0.0,
                role_stone="limestone",
                role_shaft="shaft",
                role_cap="carving",
                annulet_ys=(Y_TRIF_BOT, Y_TRIF_TOP),
            )
            # Intermediate aisle pier (between inner and outer side aisles at x = ±AISLE1_X)
            yield from clustered_pier(
                sx * AISLE1_X,
                z,
                Y_FLOOR + 0.12,
                Y_ARCADE_SPR,
                r_core=0.46,
                n_shafts=4,
                r_shaft=0.14,
                role_stone="limestone",
                role_shaft="shaft",
                role_cap="carving",
            )
            # Outer aisle wall buttress pier
            yield "buttress", block(
                sx * (AISLE2_X - 0.3) if sx > 0 else sx * (AISLE2_X + 0.9),
                sx * (AISLE2_X + 0.9) if sx > 0 else sx * (AISLE2_X - 0.3),
                Y_FLOOR,
                Y_AISLE_CROWN + 1.4,
                z - 0.65,
                z + 0.65,
            )

    # 5 longitudinal bays of the 3-storey elevation + double side aisles + high quadripartite vaults
    for ib in range(len(BAY_ZS) - 1):
        z0, z1 = BAY_ZS[ib], BAY_ZS[ib + 1]
        zm = 0.5 * (z0 + z1)

        # High central quadripartite ribbed vault spanning 14.4 m (y_spring=26.6 -> y_crown=35.8)
        yield from quadripartite_vault(
            -HALF_N,
            HALF_N,
            z0,
            z1,
            Y_HIGH_SPR,
            Y_HIGH_CROWN,
            role_rib="rib",
            role_web="vault",
            role_boss="gold",
            n_seg=9,
            n_courses=6,
            rib_w=0.30,
            rib_h=0.38,
            web_t=0.22,
            include_transverse=(ib == 0, True),
            include_formeret=(True, True),
            include_ridge=False,
        )

        for sx in (-1.0, 1.0):
            # 1. GROUND ARCADE ARCH & SPANDREL (y = 11.4 to 15.6)
            arc = pointed_arch_points(z1 - z0, 3.6, n_half=7)
            yield from rib_chain([(sx * HALF_N, Y_ARCADE_SPR + y, zm + u) for u, y in arc], 0.55, 0.72, "carving", ref_normal=(1, 0, 0))
            yield "ashlar", block(sx * HALF_N - 0.38, sx * HALF_N + 0.38, 14.6, Y_TRIF_BOT, z0 + 0.45, z1 - 0.45)
            yield "carving", block(sx * HALF_N - 0.52, sx * HALF_N + 0.52, Y_TRIF_BOT - 0.20, Y_TRIF_BOT + 0.16, z0 + 0.35, z1 - 0.35)

            # 2. TRIFORIUM GALLERY (y = 15.6 to 19.8): shadowed back wall + rhythmic 4-arch colonnade screen!
            tx_back = sx * (HALF_N + 0.85)
            xa_t = min(sx * HALF_N - 0.35, tx_back + sx * 0.2)
            xb_t = max(sx * HALF_N + 0.35, tx_back + sx * 0.2)
            yield "plinth", block(tx_back - 0.22, tx_back + 0.22, Y_TRIF_BOT, Y_TRIF_TOP, z0 + 0.3, z1 - 0.3)
            yield "ashlar", block(xa_t, xb_t, Y_TRIF_BOT, Y_TRIF_BOT + 0.28, z0 + 0.3, z1 - 0.3)
            yield "ashlar", block(xa_t, xb_t, Y_TRIF_TOP - 0.32, Y_TRIF_TOP + 0.22, z0 + 0.3, z1 - 0.3)
            yield "carving", block(sx * HALF_N - 0.54, sx * HALF_N + 0.54, Y_TRIF_TOP - 0.10, Y_TRIF_TOP + 0.24, z0 + 0.35, z1 - 0.35)
            n_trif = 4
            dt = (z1 - z0 - 0.8) / n_trif
            for kt in range(n_trif + 1):
                zt = z0 + 0.4 + kt * dt
                yield "shaft", cylinder(0.095, Y_TRIF_BOT + 0.28, Y_TRIF_TOP - 1.15, sx * HALF_N, zt, sections=8)
                if kt < n_trif:
                    t_arc = pointed_arch_points(dt, 0.88, n_half=4)
                    yield from rib_chain(
                        [(sx * HALF_N, Y_TRIF_TOP - 1.15 + y, zt + 0.5 * dt + u) for u, y in t_arc],
                        0.16,
                        0.26,
                        "carving",
                        ref_normal=(1, 0, 0),
                    )

            # 3. MONUMENTAL CHARTRES ROSE-TOPPED CLERESTORY BAY (y = 20.0 to 33.4 m!)
            # Twin tall lancets (20.0..27.2) topped by a giant circular stained-glass plate-tracery Rose (r=2.1m at y=30.0)!
            wx = sx * (HALF_N + 0.20)
            yield from gothic_lancet_window(
                wx,
                Y_CLER_BOT,
                zm,
                4.9,
                7.4,
                n_lancets=2,
                depth=0.45,
                axis="x",
                n_transoms=3,
                glass_roles=("glass_blue", "glass_red", "glass_gold"),
            )
            # Giant circular Clerestory Rose Window crowning the twin lancets!
            yield from rose_window(
                wx,
                30.1,
                zm,
                radius=2.15,
                depth=0.46,
                axis="x",
                n_spokes=8,
                glass_roles=("glass_blue", "glass_gold", "glass_red", "glass_violet"),
            )
            # Flanking clerestory spandrel piers & cornice parapet above rose
            yield "ashlar", block(wx - 0.36, wx + 0.36, 32.5, Y_EAVE + 0.6, z0 + 0.4, z1 - 0.4)
            yield "carving", block(wx - 0.55, wx + 0.55, Y_EAVE + 0.25, Y_EAVE + 0.72, z0 + 0.3, z1 - 0.3)

            # 4. DOUBLE SIDE AISLE VAULTS (Inner aisle |x| in [7.2, 12.6], Outer aisle |x| in [12.6, 18.0])
            for xa_r, xb_r in ((HALF_N, AISLE1_X), (AISLE1_X, AISLE2_X)):
                xa, xb = (xa_r, xb_r) if sx > 0 else (-xb_r, -xa_r)
                yield from quadripartite_vault(
                    xa,
                    xb,
                    z0,
                    z1,
                    Y_ARCADE_SPR,
                    Y_AISLE_CROWN,
                    role_rib="rib",
                    role_web="vault",
                    role_boss="carving",
                    n_seg=6,
                    n_courses=4,
                    rib_w=0.20,
                    rib_h=0.26,
                    web_t=0.16,
                    include_transverse=(ib == 0, True),
                    include_formeret=(True, True),
                    include_ridge=False,
                )
            # Sloped verdigris copper lean-to roof over both side aisles
            x_in_r, x_out_r = sx * (HALF_N + 0.8), sx * (AISLE2_X + 0.5)
            yield "copper", hexa(
                (x_in_r, Y_TRIF_TOP - 0.2, z0), (x_out_r, Y_AISLE_CROWN + 0.8, z0),
                (x_in_r, Y_TRIF_TOP + 0.1, z0), (x_out_r, Y_AISLE_CROWN + 1.1, z0),
                (x_in_r, Y_TRIF_TOP - 0.2, z1), (x_out_r, Y_AISLE_CROWN + 0.8, z1),
                (x_in_r, Y_TRIF_TOP + 0.1, z1), (x_out_r, Y_AISLE_CROWN + 1.1, z1),
            )
            # Outer aisle masonry wall & Chartres-blue lancet aisle window
            ox = sx * AISLE2_X
            yield "ashlar", block(ox - 0.35, ox + 0.35, Y_FLOOR, 3.6, z0 + 0.5, z1 - 0.5)
            yield "ashlar", block(ox - 0.35, ox + 0.35, 13.4, Y_AISLE_CROWN + 1.1, z0 + 0.5, z1 - 0.5)
            yield from gothic_lancet_window(
                ox,
                3.6,
                zm,
                4.4,
                9.6,
                n_lancets=2,
                depth=0.38,
                axis="x",
                n_transoms=4,
                glass_roles=("glass_blue", "glass_red", "glass_gold"),
            )


def _spoked_flying_buttress(p_in_xz, p_out_xz, y_lo_in, y_lo_out, y_hi_in, y_hi_out, y_top_in, y_top_out):
    """Iconic Chartres spoked-wheel double-tier flying buttress with radiating colonnette spokes + upper flyer!"""
    ix, iz = p_in_xz
    ox, oz = p_out_xz
    dx, dz = ox - ix, oz - iz
    span = sqrt(dx * dx + dz * dz)
    # Normal perpendicular to vertical flyer plane
    nx, nz = -dz / span, dx / span

    def _arc_pt(t, ya, yb, bow):
        # Smooth rising segmental flyer arch from outer pier (t=0) to high clerestory wall (t=1)
        x = ox + t * (ix - ox)
        z = oz + t * (iz - oz)
        y = yb + t * (ya - yb) + bow * sin(pi * t)
        return (x, y, z)

    n_seg = 10
    ts = np.linspace(0.0, 1.0, n_seg + 1)
    # 1. Lower concentric flyer arch & 2. Middle concentric flyer arch (forming the wheel rim!)
    pts_lo = [_arc_pt(t, y_lo_in, y_lo_out, 2.3) for t in ts]
    pts_hi = [_arc_pt(t, y_hi_in, y_hi_out, 2.4) for t in ts]
    yield from rib_chain(pts_lo, 0.58, 0.68, "buttress", ref_normal=(nx, 0.0, nz))
    yield from rib_chain(pts_hi, 0.58, 0.68, "buttress", ref_normal=(nx, 0.0, nz))

    # Radiating stone colonnette SPOKES linking lower & middle flyer arches (Chartres' signature wheel arcade!)
    for k in range(1, n_seg):
        p0 = pts_lo[k]
        p1 = pts_hi[k]
        # Connect each node on the lower arch to the corresponding node on the upper arch!
        yield from strut(p0, p1, 0.24, 0.26, "shaft", ref_normal=(nx, 0.0, nz))
        # Carved miniature arcade capital/ring at each spoke head
        pm = (0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1]), 0.5 * (p0[2] + p1[2]))
        yield "carving", frustum(0.22, 0.28, p1[1] - 0.55, p1[1] - 0.15, p1[0], p1[2], sections=8)

    # 3. Third soaring upper flyer bracing the high clerestory cornice & roof thrust!
    pts_top = [_arc_pt(t, y_top_in, y_top_out, 1.9) for t in ts]
    yield from rib_chain(pts_top, 0.52, 0.60, "buttress", ref_normal=(nx, 0.0, nz))


def _flying_buttresses():
    """Massive stepped outer piers with pinnacles & spoked-wheel flying buttresses along all nave/choir bays & apse."""
    # Straight nave & choir bays
    for z in BAY_ZS:
        for sx in (-1.0, 1.0):
            # Massive outer stepped buttress pier at x = ±BUTTRESS_X (rising to y = 32 m!)
            bx = sx * BUTTRESS_X
            for y0, y1, hw in ((Y_FLOOR, 16.0, 1.75), (16.0, 26.5, 1.45), (26.5, 32.0, 1.15)):
                yield "buttress", block(bx - hw, bx + hw, y0, y1, z - 0.88, z + 0.88)
                yield "carving", block(bx - hw - 0.1, bx + hw + 0.1, y1 - 0.25, y1 + 0.08, z - 0.96, z + 0.96)
            # Intermediate aisle buttress pier rising through the aisle roof at x = ±AISLE1_X
            yield "buttress", block(sx * AISLE1_X - 0.65, sx * AISLE1_X + 0.65, Y_AISLE_CROWN, 27.5, z - 0.60, z + 0.60)
            # Crocketed pinnacle atop outer buttress pier!
            yield from pinnacle(bx, z, 32.0, shaft_h=2.8, spire_h=4.6, width=1.45)
            # Iconic Chartres Spoked-Wheel Flying Buttresses leaping 12.2 m from outer pier to clerestory wall!
            yield from _spoked_flying_buttress(
                (sx * (HALF_N + 0.35), z),
                (bx - sx * 0.9, z),
                y_lo_in=24.6,
                y_lo_out=18.2,
                y_hi_in=28.2,
                y_hi_out=21.8,
                y_top_in=34.2,
                y_top_out=29.2,
            )


def _chevet_double_ambulatory_and_chapels():
    """Semicircular 7-bay apse hemicycle, double ambulatory, radiating chevet chapels & radial spoked buttresses."""
    angs = _apse_angles()

    # 1. Apse Hemicycle Piers, Three-Storey Curved Elevation, Apse Umbrella Vault & Radial Spoked Buttresses
    for k in range(APSE_BAYS + 1):
        a = angs[k]
        if 0 < k < APSE_BAYS:
            # Inner hemicycle pier & soaring respond
            px, pz = _apse_pt(a, HALF_N)
            yield from clustered_pier(px, pz, Y_FLOOR + 0.12, Y_ARCADE_SPR, r_core=0.58, n_shafts=4, r_shaft=0.18)
            yield from clustered_pier(px, pz, Y_ARCADE_SPR, Y_HIGH_SPR, r_core=0.28, n_shafts=3, r_shaft=0.10)
            # Middle ambulatory pier
            mx, mz = _apse_pt(a, AISLE1_X)
            yield from clustered_pier(mx, mz, Y_FLOOR + 0.12, Y_ARCADE_SPR, r_core=0.45, n_shafts=4, r_shaft=0.14)
            # Outer chevet flying-buttress pier + pinnacle + radial spoked-wheel flying buttress!
            bx, bz = _apse_pt(a, BUTTRESS_X)
            yield "buttress", frustum(1.55, 1.35, Y_FLOOR, 24.0, bx, bz, sections=8, phase=pi / 8.0)
            yield "buttress", frustum(1.30, 1.12, 24.0, 31.8, bx, bz, sections=8, phase=pi / 8.0)
            yield from pinnacle(bx, bz, 31.8, shaft_h=2.5, spire_h=4.2, width=1.35)
            ix, iz = _apse_pt(a, HALF_N + 0.35)
            ox, oz = _apse_pt(a, BUTTRESS_X - 0.8)
            yield from _spoked_flying_buttress(
                (ix, iz), (ox, oz),
                y_lo_in=24.6, y_lo_out=18.2,
                y_hi_in=28.2, y_hi_out=21.8,
                y_top_in=34.2, y_top_out=29.2,
            )

    # Apse umbrella ribs & vaulted severies radiating from (0, Y_HIGH_CROWN, APSE_CZ)
    yield "gold", frustum(0.55, 0.42, Y_HIGH_CROWN - 0.45, Y_HIGH_CROWN + 0.25, 0.0, APSE_CZ, sections=8)
    rise = Y_HIGH_CROWN - Y_HIGH_SPR
    for k in range(APSE_BAYS + 1):
        a = angs[k]
        pts = [(t * HALF_N * sin(a), Y_HIGH_SPR + pointed_arch_y(t * HALF_N, HALF_N, rise), APSE_CZ + t * HALF_N * cos(a)) for t in np.linspace(0.0, 1.0, 9)]
        yield from rib_chain(pts, 0.28, 0.34, "rib")

    for k in range(APSE_BAYS):
        a0, a1 = angs[k], angs[k + 1]
        am = 0.5 * (a0 + a1)
        # Apse clerestory stained-glass facet (y = 20..33.4) + triforium band (y = 15.6..19.8)
        x0, z0 = _apse_pt(a0, HALF_N + 0.15)
        x1, z1 = _apse_pt(a1, HALF_N + 0.15)
        fw = sqrt((x1 - x0) ** 2 + (z1 - z0) ** 2)
        cx_f, cz_f = 0.5 * (x0 + x1), 0.5 * (z0 + z1)

        def _apse_facet():
            # Ground arcade arch
            arc = pointed_arch_points(fw, 3.2, n_half=5)
            yield from rib_chain([(u, Y_ARCADE_SPR + y, 0.0) for u, y in arc], 0.45, 0.58, "carving", ref_normal=(0, 0, 1))
            yield "ashlar", block(-fw * 0.52, fw * 0.52, 14.3, Y_TRIF_BOT + 0.2, -0.32, 0.32)
            # Triforium band
            yield "plinth", block(-fw * 0.50, fw * 0.50, Y_TRIF_BOT, Y_TRIF_TOP, 0.15, 0.45)
            for j in range(3):
                u = -fw * 0.32 + j * fw * 0.32
                yield "shaft", cylinder(0.085, Y_TRIF_BOT + 0.25, Y_TRIF_TOP - 0.9, u, -0.05, sections=6)
            yield "carving", block(-fw * 0.54, fw * 0.54, Y_TRIF_TOP - 0.15, Y_TRIF_TOP + 0.22, -0.38, 0.38)
            # Tall Chartres-blue clerestory lancets + upper oculus
            yield from gothic_lancet_window(
                0.0,
                Y_CLER_BOT,
                0.0,
                fw * 0.82,
                12.8,
                n_lancets=2,
                depth=0.40,
                axis="z",
                n_transoms=5,
                glass_roles=("glass_blue", "glass_red", "glass_gold"),
            )
            yield "ashlar", block(-fw * 0.52, fw * 0.52, 32.8, Y_EAVE + 0.6, -0.34, 0.34)
            yield "carving", block(-fw * 0.56, fw * 0.56, Y_EAVE + 0.25, Y_EAVE + 0.70, -0.48, 0.48)

        for role, m in rot_y(_apse_facet(), -am):
            m.vertices += np.array([cx_f, 0.0, cz_f])
            yield role, m

        # Apse umbrella vault web panels
        u_grid = np.linspace(0.09, 1.0, 6)
        for iu in range(5):
            r0, r1 = u_grid[iu] * HALF_N, u_grid[iu + 1] * HALF_N
            y0 = Y_HIGH_SPR + pointed_arch_y(r0, HALF_N, rise) + 0.16
            y1 = Y_HIGH_SPR + pointed_arch_y(r1, HALF_N, rise) + 0.16
            yield "vault", hexa(
                (r0 * sin(a0), y0, APSE_CZ + r0 * cos(a0)),
                (r1 * sin(a0), y1, APSE_CZ + r1 * cos(a0)),
                (r0 * sin(a0), y0 + 0.22, APSE_CZ + r0 * cos(a0)),
                (r1 * sin(a0), y1 + 0.22, APSE_CZ + r1 * cos(a0)),
                (r0 * sin(a1), y0, APSE_CZ + r0 * cos(a1)),
                (r1 * sin(a1), y1, APSE_CZ + r1 * cos(a1)),
                (r0 * sin(a1), y0 + 0.22, APSE_CZ + r0 * cos(a1)),
                (r1 * sin(a1), y1 + 0.22, APSE_CZ + r1 * cos(a1)),
            )

        # Double Ambulatory curved vaulting slabs + sloped verdigris copper ambulatory roof
        for r_in, r_out in ((HALF_N, AISLE1_X), (AISLE1_X, AISLE2_X)):
            yield "vault", hexa(
                (r_in * sin(a0), Y_AISLE_CROWN - 0.35, APSE_CZ + r_in * cos(a0)),
                (r_out * sin(a0), Y_AISLE_CROWN - 0.35, APSE_CZ + r_out * cos(a0)),
                (r_in * sin(a0), Y_AISLE_CROWN, APSE_CZ + r_in * cos(a0)),
                (r_out * sin(a0), Y_AISLE_CROWN, APSE_CZ + r_out * cos(a0)),
                (r_in * sin(a1), Y_AISLE_CROWN - 0.35, APSE_CZ + r_in * cos(a1)),
                (r_out * sin(a1), Y_AISLE_CROWN - 0.35, APSE_CZ + r_out * cos(a1)),
                (r_in * sin(a1), Y_AISLE_CROWN, APSE_CZ + r_in * cos(a1)),
                (r_out * sin(a1), Y_AISLE_CROWN, APSE_CZ + r_out * cos(a1)),
            )
        # Let's place the copper ambulatory roof with explicit _apse_pt hexahedra so angles match 100%!
        yield "copper", hexa(
            (HALF_N * sin(a0), Y_TRIF_TOP - 0.2, APSE_CZ + HALF_N * cos(a0)),
            ((AISLE2_X + 0.5) * sin(a0), Y_AISLE_CROWN + 0.8, APSE_CZ + (AISLE2_X + 0.5) * cos(a0)),
            (HALF_N * sin(a0), Y_TRIF_TOP + 0.12, APSE_CZ + HALF_N * cos(a0)),
            ((AISLE2_X + 0.5) * sin(a0), Y_AISLE_CROWN + 1.12, APSE_CZ + (AISLE2_X + 0.5) * cos(a0)),
            (HALF_N * sin(a1), Y_TRIF_TOP - 0.2, APSE_CZ + HALF_N * cos(a1)),
            ((AISLE2_X + 0.5) * sin(a1), Y_AISLE_CROWN + 0.8, APSE_CZ + (AISLE2_X + 0.5) * cos(a1)),
            (HALF_N * sin(a1), Y_TRIF_TOP + 0.12, APSE_CZ + HALF_N * cos(a1)),
            ((AISLE2_X + 0.5) * sin(a1), Y_AISLE_CROWN + 1.12, APSE_CZ + (AISLE2_X + 0.5) * cos(a1)),
        )

    # 2. FIVE RADIATING POLYGONAL CHEVET CHAPELS bursting around the eastern double ambulatory!
    chapel_angles = (-0.40 * pi, -0.20 * pi, 0.0, 0.20 * pi, 0.40 * pi)
    for ic, ca in enumerate(chapel_angles):
        r_ch = 4.2 if ic in (0, 2, 4) else 3.4  # alternating deep & shallow Chartres chevet chapels!
        cx_c, cz_c = _apse_pt(ca, AISLE2_X + 0.8)

        def _chevet_chapel_local():
            # Built protruding along +Z local axis around (0, 0)
            y_c_eave = 14.2
            y_c_apex = 19.6
            n_f = 5
            fangs = np.linspace(-0.55 * pi, 0.55 * pi, n_f + 1)
            for j in range(n_f):
                fa0, fa1 = fangs[j], fangs[j + 1]
                fam = 0.5 * (fa0 + fa1)
                x0, z0 = r_ch * sin(fa0), r_ch * cos(fa0)
                x1, z1 = r_ch * sin(fa1), r_ch * cos(fa1)
                fw = sqrt((x1 - x0) ** 2 + (z1 - z0) ** 2)
                mx, mz = 0.5 * (x0 + x1), 0.5 * (z0 + z1)

                def _sub_wall():
                    yield "ashlar", block(-fw * 0.52, fw * 0.52, Y_FLOOR, 3.4, -0.32, 0.32)
                    yield "ashlar", block(-fw * 0.52, fw * 0.52, 12.6, y_c_eave, -0.32, 0.32)
                    yield "carving", block(-fw * 0.56, fw * 0.56, y_c_eave - 0.2, y_c_eave + 0.25, -0.45, 0.45)
                    yield from gothic_lancet_window(
                        0.0,
                        3.4,
                        0.0,
                        fw * 0.78,
                        9.0,
                        n_lancets=2,
                        depth=0.30,
                        axis="z",
                        n_transoms=4,
                        glass_roles=("glass_blue", "glass_red", "glass_gold"),
                    )

                for role, m in rot_y(_sub_wall(), -fam):
                    m.vertices += np.array([mx, 0.0, mz])
                    yield role, m
                # Chapel corner buttress
                yield "buttress", frustum(0.42, 0.34, Y_FLOOR, y_c_eave + 0.6, x0 * 1.08, z0 * 1.08, sections=6)
                # Conical verdigris copper roof over each radiating chapel!
                for jc in range(4):
                    t0, t1 = jc / 4.0, (jc + 1) / 4.0
                    ra = max(0.18, (r_ch + 0.45) * (1.0 - t0))
                    rb = max(0.08, (r_ch + 0.45) * (1.0 - t1))
                    ya = y_c_eave + t0 * (y_c_apex - y_c_eave)
                    yb = y_c_eave + t1 * (y_c_apex - y_c_eave)
                    yield "copper", hexa(
                        (ra * sin(fa0), ya, ra * cos(fa0)),
                        (rb * sin(fa0), yb, rb * cos(fa0)),
                        (ra * sin(fa0), ya + 0.24, ra * cos(fa0)),
                        (rb * sin(fa0), yb + 0.24, rb * cos(fa0)),
                        (ra * sin(fa1), ya, ra * cos(fa1)),
                        (rb * sin(fa1), yb, rb * cos(fa1)),
                        (ra * sin(fa1), ya + 0.24, ra * cos(fa1)),
                        (rb * sin(fa1), yb + 0.24, rb * cos(fa1)),
                    )
            yield "gold", frustum(0.18, 0.05, y_c_apex - 0.1, y_c_apex + 1.2, 0.0, 0.0, sections=6)

        for role, m in rot_y(_chevet_chapel_local(), -ca):
            m.vertices += np.array([cx_c, 0.0, cz_c])
            yield role, m


def _verdigris_copper_roof():
    """Steep Chartres oxidized green copper roof over high choir & apse with timber trusses & gilt ridge."""
    eave_x = HALF_N + 0.85
    # High oak roof trusses above the high stone vaults
    for z in np.linspace(BAY_ZS[0] + 1.5, APSE_CZ - 1.0, 12):
        yield "timber", block(-HALF_N, HALF_N, Y_EAVE + 0.4, Y_EAVE + 0.72, z - 0.14, z + 0.14)
        yield "timber", block(-0.14, 0.14, Y_EAVE + 0.7, Y_RIDGE - 0.25, z - 0.14, z + 0.14)
        for sx in (-1.0, 1.0):
            yield from strut((sx * HALF_N, Y_EAVE + 0.55, z), (0.0, Y_RIDGE - 0.2, z), 0.22, 0.26, "timber")

    # Pitched verdigris copper roof slopes
    n_c = 7
    n_b = 10
    dz = (APSE_CZ - BAY_ZS[0]) / n_b
    for sx in (-1.0, 1.0):
        for jc in range(n_c):
            t0, t1 = jc / n_c, (jc + 1) / n_c
            xa = sx * eave_x * (1.0 - t0)
            xb = sx * eave_x * (1.0 - t1)
            ya = Y_EAVE + 0.4 + t0 * (Y_RIDGE - Y_EAVE - 0.4)
            yb = Y_EAVE + 0.4 + t1 * (Y_RIDGE - Y_EAVE - 0.4)
            for ib in range(n_b):
                za = BAY_ZS[0] + ib * dz
                zb = za + dz
                yield "copper", hexa(
                    (xa, ya, za), (xb, yb, za),
                    (xa, ya + 0.26, za), (xb, yb + 0.26, za),
                    (xa, ya, zb), (xb, yb, zb),
                    (xa, ya + 0.26, zb), (xb, yb + 0.26, zb),
                )

    # Conical 7-sided copper roof over the apse hemicycle
    angs = _apse_angles()
    r_eave = HALF_N + 0.85
    for k in range(APSE_BAYS):
        a0, a1 = angs[k], angs[k + 1]
        for jc in range(n_c):
            t0, t1 = jc / n_c, (jc + 1) / n_c
            r0 = max(0.15, r_eave * (1.0 - t0))
            r1 = max(0.06, r_eave * (1.0 - t1))
            ya = Y_EAVE + 0.4 + t0 * (Y_RIDGE - Y_EAVE - 0.4)
            yb = Y_EAVE + 0.4 + t1 * (Y_RIDGE - Y_EAVE - 0.4)
            yield "copper", hexa(
                (r0 * sin(a0), ya, APSE_CZ + r0 * cos(a0)),
                (r1 * sin(a0), yb, APSE_CZ + r1 * cos(a0)),
                (r0 * sin(a0), ya + 0.26, APSE_CZ + r0 * cos(a0)),
                (r1 * sin(a0), yb + 0.26, APSE_CZ + r1 * cos(a0)),
                (r0 * sin(a1), ya, APSE_CZ + r0 * cos(a1)),
                (r1 * sin(a1), yb, APSE_CZ + r1 * cos(a1)),
                (r0 * sin(a1), ya + 0.26, APSE_CZ + r0 * cos(a1)),
                (r1 * sin(a1), yb + 0.26, APSE_CZ + r1 * cos(a1)),
            )

    # Gilded ridge cresting & Angel finial at the apse apex!
    yield "lead", block(-0.28, 0.28, Y_RIDGE - 0.1, Y_RIDGE + 0.45, BAY_ZS[0], APSE_CZ + 0.2)
    for z in np.linspace(BAY_ZS[0] + 0.8, APSE_CZ - 0.4, 24):
        yield "gold", block(-0.08, 0.08, Y_RIDGE + 0.45, Y_RIDGE + 1.15, z - 0.16, z + 0.16)
    yield "gold", frustum(0.32, 0.08, Y_RIDGE + 0.2, Y_RIDGE + 3.2, 0.0, APSE_CZ, sections=8)

    # Western section-framing cross-gable wall with giant Chartres West Rose Window at z = BAY_ZS[0]
    zf = BAY_ZS[0]
    for sx in (-1.0, 1.0):
        yield "ashlar", block(sx * 3.0 if sx > 0 else -HALF_N - 0.5, HALF_N + 0.5 if sx > 0 else -3.0, Y_FLOOR, 16.5, zf - 0.5, zf + 0.4)
    # Royal Portal arch + 3 tall west lancets + West Rose Window!
    arc = pointed_arch_points(5.8, 3.4, n_half=7)
    yield from rib_chain([(u, 5.2 + y, zf - 0.3) for u, y in arc], 0.45, 0.55, "carving", ref_normal=(0, 0, 1))
    yield from gothic_lancet_window(0.0, 9.2, zf, 10.6, 10.2, n_lancets=3, depth=0.45, axis="z", n_transoms=4, glass_roles=("glass_blue", "glass_red", "glass_gold"))
    yield from rose_window(0.0, 26.8, zf - 0.1, radius=5.6, depth=0.52, axis="z", n_spokes=12, glass_roles=("glass_blue", "glass_red", "glass_gold", "glass_violet"))
    # Gable triangle above west rose
    for j in range(8):
        t0, t1 = j / 8.0, (j + 1) / 8.0
        w0 = (HALF_N + 0.4) * (1.0 - t0)
        w1 = max(0.25, (HALF_N + 0.4) * (1.0 - t1))
        ya = Y_EAVE + t0 * (Y_RIDGE - Y_EAVE + 1.0)
        yb = Y_EAVE + t1 * (Y_RIDGE - Y_EAVE + 1.0)
        yield "ashlar", hexa(
            (-w0, ya, zf - 0.45), (w0, ya, zf - 0.45),
            (-w1, yb, zf - 0.45), (w1, yb, zf - 0.45),
            (-w0, ya, zf + 0.45), (w0, ya, zf + 0.45),
            (-w1, yb, zf + 0.45), (w1, yb, zf + 0.45),
        )


def members():
    """Yield all watertight solid (role, trimesh.Trimesh) members of Chartres High-Gothic Choir."""
    yield from _podium_floor_and_labyrinth()
    yield from _three_storey_nave_and_choir()
    yield from _flying_buttresses()
    yield from _chevet_double_ambulatory_and_chapels()
    yield from _verdigris_copper_roof()
