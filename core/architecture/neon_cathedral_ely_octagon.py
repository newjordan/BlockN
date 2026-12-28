"""Ely Cathedral — Great Timber Octagon & Suspended Star-Vaulted Lantern Tower (1322-1342).

The supreme triumph of medieval timber-and-stone structural engineering by Alan
of Walsingham and master carpenter William Hurley:
  - A 22 m-wide octagonal stone crossing spanning nave AND side aisles, with
    8 massive clustered piers, 4 giant cardinal arches, and 4 diagonal bays
    filled with soaring Decorated Gothic stained-glass windows.
  - Hidden above the gilded wooden octagonal star vault: **8 gigantic
    cantilevered oak hammer-beam trusses** and a double-ring timber tension
    frame anchored in the stone octagon walls.
  - Suspended mid-air at a **22.5-degree rotation** (corners landing on the
    midpoints of the octagon below): the 400-ton timber-framed **Gothic
    Lantern Tower** with 8 huge vertical oak corner posts (19 m tall), sunlit
    clerestory lancet windows, gilded star ceiling with central Christ-in-Majesty
    boss, exterior flying buttress struts, and crocketed lantern pinnacles.
  - Flanking vaulted Norman-Gothic Nave, Choir, and Transept bays.
"""
from math import cos, pi, sin, sqrt, tan, tau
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
    quadripartite_vault,
    regular_ring_block,
    rib_chain,
    rot_y,
    strut,
)

# Primary dimensions (metres, Y-up; Octagon centered at (0, 0))
R_OCT = 11.2        # Stone octagon apothem (22.4 m flat-to-flat clear width!)
OCT_SEC = 1.0 / cos(pi / 8.0)
OCT_TAN = tan(pi / 8.0)
R_LAN = 5.2         # Suspended rotated timber lantern radius (~10.4 m wide!)

Y_FLOOR = 0.8
Y_SPRING = 18.8
Y_VAULT_RING = 29.8  # Base of the suspended lantern oculus
Y_OCT_PARAPET = 32.8
Y_LAN_WIN0 = 33.6
Y_LAN_WIN1 = 44.2
Y_LAN_CROWN = 46.8
Y_LAN_PARAPET = 49.5


def _oct_pt(face_idx, apothem, u, phase=0.0):
    ang = face_idx * pi / 4.0 + phase
    nx, nz = cos(ang), sin(ang)
    tx, tz = -sin(ang), cos(ang)
    lat = u * apothem * OCT_TAN
    return apothem * nx + lat * tx, apothem * nz + lat * tz


def _stone_octagon_crossing():
    """22.4 m octagonal stone crossing with 8 piers, 4 diagonal stained-glass bays, turrets & star floor."""
    # Podium plinth & radial inlaid stone crossing pavement
    yield "plinth", block(-27.0, 27.0, 0.0, Y_FLOOR, -27.0, 27.0)
    for face in range(8):
        a0 = face * pi / 4.0 - pi / 8.0
        a1 = a0 + pi / 4.0
        for ir in range(4):
            r0, r1 = 1.2 + ir * 2.5, 3.7 + ir * 2.5
            role = "floor_light" if (face + ir) % 2 == 0 else "floor_dark"
            yield role, regular_ring_block(r0, r1, Y_FLOOR, Y_FLOOR + 0.14, a0, a1)
    yield "gold", frustum(1.25, 1.25, Y_FLOOR, Y_FLOOR + 0.16, 0.0, 0.0, sections=8, phase=pi / 8.0)

    # 8 Monumental Clustered Stone Crossing Piers & Exterior Octagonal Turret Pinnacles!
    for corner in range(8):
        ang = corner * pi / 4.0 + pi / 8.0
        r_p = R_OCT * OCT_SEC
        px, pz = r_p * cos(ang), r_p * sin(ang)
        yield from clustered_pier(
            px, pz, Y_FLOOR + 0.14, Y_SPRING,
            r_core=1.12, n_shafts=8, r_shaft=0.22,
            role_stone="limestone", role_shaft="shaft", role_cap="carving",
            annulet_ys=(7.0, 13.0),
        )
        # Upper stone buttress pier & soaring corner octagon turret rising to 39.5 m!
        bx, bz = (r_p + 1.05) * cos(ang), (r_p + 1.05) * sin(ang)
        yield "buttress", frustum(1.55, 1.42, Y_FLOOR, Y_OCT_PARAPET, bx, bz, sections=8, phase=pi / 8.0)
        yield "carving", frustum(1.65, 1.65, Y_OCT_PARAPET - 0.5, Y_OCT_PARAPET + 0.3, bx, bz, sections=8, phase=pi / 8.0)
        yield from pinnacle(bx, bz, Y_OCT_PARAPET + 0.3, shaft_h=2.4, spire_h=4.4, width=1.35)

    # 8 Octagon Faces:
    # - Cardinal faces (0, 2, 4, 6) open with giant 20 m-tall crossing arches into Nave, Choir, North/South Transepts!
    # - Diagonal faces (1, 3, 5, 7) contain lower aisle arches, triforium niches, and giant 4-light Decorated stained glass!
    half_face = R_OCT * OCT_TAN
    for face in range(8):
        ang = face * pi / 4.0
        is_cardinal = (face % 2 == 0)

        def _face_local():
            # Built in local Y-Z plane at X = R_OCT (outward normal +X)
            if is_cardinal:
                # Colossal main crossing arch (spanning Z in [-half_face, +half_face], rising from y=14.5 to 23.2!)
                arc = pointed_arch_points(2.0 * half_face, 8.2, n_half=8)
                yield from rib_chain([(R_OCT, 14.8 + y, u) for u, y in arc], 1.35, 1.65, "carving", ref_normal=(1, 0, 0))
                # Spandrel masonry above crossing arch up to Octagon parapet
                yield "ashlar", block(R_OCT - 0.5, R_OCT + 1.0, 22.8, Y_OCT_PARAPET, -half_face - 0.3, half_face + 0.3)
            else:
                # Diagonal octagon wall: lower pointed aisle doorway, triforium niche arcade & huge 4-light stained glass!
                yield "ashlar", block(R_OCT - 0.4, R_OCT + 0.9, Y_FLOOR, 8.2, -half_face, half_face)
                # Decorative carved Gothic hooded niche trio at mid-level (y = 8.2..12.2)
                yield "carving", block(R_OCT - 0.55, R_OCT + 1.05, 8.0, 8.5, -half_face, half_face)
                for nz in (-2.4, 0.0, 2.4):
                    yield "carving", block(R_OCT - 0.52, R_OCT - 0.25, 8.5, 12.2, nz - 0.75, nz + 0.75)
                yield "ashlar", block(R_OCT - 0.4, R_OCT + 0.9, 8.5, 12.6, -half_face, half_face)
                # Giant 4-light Decorated Gothic diagonal stained-glass window (y = 12.6..27.4 m!)
                yield from gothic_lancet_window(
                    R_OCT + 0.25, 12.6, 0.0, 2.0 * half_face - 1.2, 14.6,
                    n_lancets=4, depth=0.58, axis="x", n_transoms=5,
                    glass_roles=("glass_blue", "glass_gold", "glass_red", "glass_emerald"),
                )
                yield "ashlar", block(R_OCT - 0.45, R_OCT + 0.95, 27.0, Y_OCT_PARAPET, -half_face - 0.3, half_face + 0.3)

            # Pierced Decorated openwork parapet crowning all 8 stone octagon faces (y = 31.8..34.4)
            yield "carving", block(R_OCT - 0.4, R_OCT + 1.25, Y_OCT_PARAPET - 0.6, Y_OCT_PARAPET + 0.25, -half_face - 0.3, half_face + 0.3)
            for j in range(9):
                pz = -half_face + 0.6 + j * ((2.0 * half_face - 1.2) / 8.0)
                yield "tracery", block(R_OCT + 0.85, R_OCT + 1.15, Y_OCT_PARAPET + 0.25, Y_OCT_PARAPET + 1.55, pz - 0.09, pz + 0.09)
            yield "carving", block(R_OCT + 0.75, R_OCT + 1.25, Y_OCT_PARAPET + 1.50, Y_OCT_PARAPET + 1.85, -half_face - 0.2, half_face + 0.2)

        yield from rot_y(_face_local(), -ang)


def _hurley_timber_octagon_and_lantern():
    """William Hurley's colossal cantilevered oak hammer-beam trusses, gilded wooden star vault & rotated Lantern Tower!"""
    # =========================================================================
    # 1. WILLIAM HURLEY'S CANTILEVERED OAK HAMMER-BEAM TRUSS STRUCTURE (y = 20..34 m)
    #    8 giant structural oak corner posts (19 m tall!) rotated by 22.5 deg (phase = 0 vs stone corners at pi/8)!
    # =========================================================================
    # Stone octagon corners are at angle = k*pi/4 + pi/8 (22.5, 67.5, ...).
    # Rotated Timber Lantern corners are at angle = k*pi/4 (0, 45, 90, ... — aligned with the MIDPOINTS of the stone octagon faces!)
    for k in range(8):
        ang_l = k * pi / 4.0  # Lantern corner angle!
        ang_prev = ang_l - pi / 8.0  # Adjacent stone pier angle -22.5 deg
        ang_next = ang_l + pi / 8.0  # Adjacent stone pier angle +22.5 deg

        lx, lz = R_LAN * cos(ang_l), R_LAN * sin(ang_l)
        # Massive 19 m-tall single-trunk English oak corner post of the suspended Lantern (y = 29.2 to 48.2 m!)
        yield "oak", block(lx - 0.42, lx + 0.42, Y_VAULT_RING - 0.6, Y_LAN_PARAPET - 0.8, lz - 0.42, lz + 0.42)

        # Pair of colossal diagonal cantilevered oak hammer-beam struts thrusting from the 2 adjacent stone piers up to the lantern post!
        for ang_pier in (ang_prev, ang_next):
            r_pier = R_OCT * OCT_SEC - 0.2
            px, pz = r_pier * cos(ang_pier), r_pier * sin(ang_pier)
            # Lower diagonal main oak shore beam (sits cleanly ABOVE the wooden star vault in the attic void!)
            yield from strut((px, 25.6, pz), (lx, Y_VAULT_RING + 0.6, lz), 0.54, 0.64, "timber")
            # Upper horizontal hammer-beam tie collar (y = 31.0 from outer stone wall -> lantern post!)
            yield from strut((px, 31.0, pz), (lx, 31.0, lz), 0.48, 0.54, "timber")
            # Upper raking compression strut bracing lantern clerestory mid-height (y = 31.2 at outer wall -> y = 36.2 at lantern post!)
            yield from strut((px, 31.2, pz), (lx, 36.2, lz), 0.44, 0.52, "timber")
            # Vertical timber queen-post connecting lower shore to upper hammer-beam at mid-span
            mx, mz = 0.5 * (px + lx), 0.5 * (pz + lz)
            yield from strut((mx, 28.0, mz), (mx, 31.0, mz), 0.34, 0.36, "timber")

        # Octagonal oak tension collar ring tying all 8 lantern posts together at base & top!
        ang_l2 = (k + 1) * pi / 4.0
        lx2, lz2 = R_LAN * cos(ang_l2), R_LAN * sin(ang_l2)
        for yr in (Y_VAULT_RING - 0.2, Y_LAN_WIN0 - 0.2, Y_LAN_WIN1 + 0.4, Y_LAN_PARAPET - 1.0):
            yield from strut((lx, yr, lz), (lx2, yr, lz2), 0.52, 0.58, "oak")

    # =========================================================================
    # 2. GILDED & AZURE WOODEN OCTAGONAL STAR FAN VAULT (y = 18.8..29.2 m)
    #    8 concave fan-ribbed conoids sweeping from the 8 stone piers up to the rotated octagonal lantern ring!
    # =========================================================================
    v_top = Y_VAULT_RING - 0.55
    for corner in range(8):
        ang_c = corner * pi / 4.0 + pi / 8.0
        r_p = R_OCT * OCT_SEC
        px, pz = r_p * cos(ang_c), r_p * sin(ang_c)
        # 5 gilded fan ribs spraying proudly below the starry azure wooden vault!
        for j in range(5):
            a_target = ang_c - pi / 8.0 + j * (pi / 16.0)
            tx, tz = R_LAN * cos(a_target), R_LAN * sin(a_target)
            pts = []
            for s in range(7):
                t = s / 6.0
                x = px + t * (tx - px)
                z = pz + t * (tz - pz)
                # Gently domed Gothic vault curve sitting cleanly below the timber shore beams!
                y = Y_SPRING + (v_top - Y_SPRING) * (0.65 * t + 0.35 * sin(0.5 * pi * t)) - 0.16
                pts.append((x, y, z))
            yield from rib_chain(pts, 0.24, 0.32, "gold" if j in (0, 2, 4) else "carving")

        # Deep starry azure wooden vault panels spanning cleanly on the extrados of the gilded ribs
        a0 = corner * pi / 4.0
        a1 = (corner + 1) * pi / 4.0
        for ir in range(5):
            t0, t1 = ir / 5.0, (ir + 1) / 5.0
            r0 = R_OCT * OCT_SEC * (1.0 - t0) + R_LAN * t0
            r1 = R_OCT * OCT_SEC * (1.0 - t1) + R_LAN * t1
            y0 = Y_SPRING + (v_top - Y_SPRING) * (0.65 * t0 + 0.35 * sin(0.5 * pi * t0)) + 0.16
            y1 = Y_SPRING + (v_top - Y_SPRING) * (0.65 * t1 + 0.35 * sin(0.5 * pi * t1)) + 0.16
            yield "paint_blue", hexa(
                (r0 * cos(a0), y0, r0 * sin(a0)), (r1 * cos(a0), y1, r1 * sin(a0)),
                (r0 * cos(a0), y0 + 0.22, r0 * sin(a0)), (r1 * cos(a0), y1 + 0.22, r1 * sin(a0)),
                (r0 * cos(a1), y0, r0 * sin(a1)), (r1 * cos(a1), y1, r1 * sin(a1)),
                (r0 * cos(a1), y0 + 0.22, r0 * sin(a1)), (r1 * cos(a1), y1 + 0.22, r1 * sin(a1)),
            )

    # Sloped lead-sheathed exterior octagon skirt roof concealing Hurley's timber trusses (from stone parapet up to lantern base)
    for k in range(8):
        a0 = k * pi / 4.0 - pi / 8.0
        a1 = a0 + pi / 4.0
        r_out = R_OCT * OCT_SEC + 0.2
        r_in = R_LAN + 0.4
        yield "lead", hexa(
            (r_out * cos(a0), Y_OCT_PARAPET - 0.6, r_out * sin(a0)),
            (r_in * cos(a0), Y_LAN_WIN0 + 0.4, r_in * sin(a0)),
            (r_out * cos(a0), Y_OCT_PARAPET - 0.3, r_out * sin(a0)),
            (r_in * cos(a0), Y_LAN_WIN0 + 0.7, r_in * sin(a0)),
            (r_out * cos(a1), Y_OCT_PARAPET - 0.6, r_out * sin(a1)),
            (r_in * cos(a1), Y_LAN_WIN0 + 0.4, r_in * sin(a1)),
            (r_out * cos(a1), Y_OCT_PARAPET - 0.3, r_out * sin(a1)),
            (r_in * cos(a1), Y_LAN_WIN0 + 0.7, r_in * sin(a1)),
        )

    # =========================================================================
    # 3. THE ROTATED SUNLIT TIMBER LANTERN TOWER (y = 33.6..49.5 m + pinnacles to 56 m!)
    # =========================================================================
    # 8 sunlit 4-light stained-glass Lantern Clerestory windows + exterior flying buttress struts & pinnacles!
    for k in range(8):
        a0 = k * pi / 4.0
        a1 = (k + 1) * pi / 4.0
        am = 0.5 * (a0 + a1)
        x0, z0 = R_LAN * cos(a0), R_LAN * sin(a0)
        x1, z1 = R_LAN * cos(a1), R_LAN * sin(a1)
        fw = sqrt((x1 - x0) ** 2 + (z1 - z0) ** 2)
        mx, mz = 0.5 * (x0 + x1), 0.5 * (z0 + z1)

        # Exterior lead-clad corner buttress & soaring lantern pinnacle at corner a0!
        yield "lead", frustum(0.68, 0.58, Y_LAN_WIN0 - 0.8, Y_LAN_PARAPET, (R_LAN + 0.45) * cos(a0), (R_LAN + 0.45) * sin(a0), sections=6)
        yield from pinnacle((R_LAN + 0.45) * cos(a0), (R_LAN + 0.45) * sin(a0), Y_LAN_PARAPET, shaft_h=1.8, spire_h=3.8, width=0.68, role_stone="lead", role_trim="gold")
        # Exterior flying timber-and-lead buttress strut bracing each lantern corner down to the octagon roof!
        yield from strut(
            ((R_LAN + 3.4) * cos(a0), Y_OCT_PARAPET + 0.8, (R_LAN + 3.4) * sin(a0)),
            ((R_LAN + 0.5) * cos(a0), Y_LAN_WIN1 - 0.8, (R_LAN + 0.5) * sin(a0)),
            0.34,
            0.46,
            "lead",
        )

        # Sunlit 4-light Gothic stained-glass lantern window face + pierced wooden parapet
        def _lan_face():
            yield "oak", block(-fw * 0.50, fw * 0.50, Y_VAULT_RING, Y_LAN_WIN0, -0.35, 0.35)
            yield from gothic_lancet_window(
                0.0, Y_LAN_WIN0, 0.0, fw * 0.82, Y_LAN_WIN1 - Y_LAN_WIN0,
                n_lancets=4, depth=0.36, axis="z", n_transoms=4,
                glass_roles=("glass_gold", "glass_blue", "glass_red", "glass_emerald"),
            )
            yield "lead", block(-fw * 0.52, fw * 0.52, Y_LAN_WIN1, Y_LAN_PARAPET, -0.42, 0.42)
            # Crown pierced wooden-and-gold parapet
            yield "gold", block(-fw * 0.54, fw * 0.54, Y_LAN_PARAPET - 0.25, Y_LAN_PARAPET + 0.15, -0.50, 0.50)
            for j in range(5):
                u = -fw * 0.36 + j * (fw * 0.18)
                yield "gold", block(u - 0.07, u + 0.07, Y_LAN_PARAPET + 0.15, Y_LAN_PARAPET + 1.15, 0.15, 0.38)

        for role, m in rot_y(_lan_face(), am - 0.5 * pi):
            m.vertices += np.array([mx, 0.0, mz])
            yield role, m

        # High Star-Vaulted Lantern Ceiling converging on the Gilded Christ-in-Majesty Boss!
        pts_top = [
            (R_LAN * (1.0 - t) * cos(a0), Y_LAN_WIN1 + (Y_LAN_CROWN - Y_LAN_WIN1) * sin(0.5 * pi * t), R_LAN * (1.0 - t) * sin(a0))
            for t in np.linspace(0.0, 1.0, 6)
        ]
        yield from rib_chain(pts_top, 0.20, 0.24, "gold")
        yield "paint_blue", hexa(
            (0.6 * cos(a0), Y_LAN_CROWN, 0.6 * sin(a0)), (R_LAN * cos(a0), Y_LAN_WIN1 + 0.2, R_LAN * sin(a0)),
            (0.6 * cos(a0), Y_LAN_CROWN + 0.22, 0.6 * sin(a0)), (R_LAN * cos(a0), Y_LAN_WIN1 + 0.42, R_LAN * sin(a0)),
            (0.6 * cos(a1), Y_LAN_CROWN, 0.6 * sin(a1)), (R_LAN * cos(a1), Y_LAN_WIN1 + 0.2, R_LAN * sin(a1)),
            (0.6 * cos(a1), Y_LAN_CROWN + 0.22, 0.6 * sin(a1)), (R_LAN * cos(a1), Y_LAN_WIN1 + 0.42, R_LAN * sin(a1)),
        )
    # Central Gilded Christ-in-Majesty Oak Star Boss (y = 46.8 m) + Lantern Roof Cap!
    yield "gold", frustum(1.05, 0.72, Y_LAN_CROWN - 0.65, Y_LAN_CROWN + 0.25, 0.0, 0.0, sections=8)
    yield "lead", frustum(R_LAN + 0.3, 0.4, Y_LAN_PARAPET - 0.5, Y_LAN_PARAPET + 2.2, 0.0, 0.0, sections=8)
    yield "gold", frustum(0.35, 0.08, Y_LAN_PARAPET + 2.0, Y_LAN_PARAPET + 4.2, 0.0, 0.0, sections=8)


def _flanking_cathedral_arms():
    """Four vaulted Norman-Gothic arms (Nave, Choir, North/South Transepts) with side aisles framing the Octagon."""
    half_arm = R_OCT * OCT_TAN  # 4.64 m central arm half-width (9.3 m nave)
    aisle_out = half_arm + 4.4  # 9.0 m including side aisles!
    bay_l = 5.4
    for k in range(4):
        ang = k * 0.5 * pi
        n_b = 2

        def _arm_local():
            # Arm starts at X = R_OCT and extends outward along +X
            for ib in range(n_b):
                xa = R_OCT + ib * bay_l
                xb = xa + bay_l
                xm = 0.5 * (xa + xb)
                for sz in (-1.0, 1.0):
                    # Arcade pier & outer aisle buttress at xb
                    yield from clustered_pier(xb, sz * half_arm, Y_FLOOR, 10.6, r_core=0.45, n_shafts=4, r_shaft=0.14)
                    yield "buttress", block(xb - 0.55, xb + 0.55, Y_FLOOR, 13.5, sz * aisle_out - 0.7, sz * aisle_out + 0.7)
                    # High clerestory stained-glass bay (y = 14.2..21.5) + arcade arch
                    arc = pointed_arch_points(bay_l, 3.0, n_half=6)
                    yield from rib_chain([(xm + u, 10.4 + y, sz * half_arm) for u, y in arc], 0.48, 0.60, "carving", ref_normal=(0, 0, 1))
                    yield "ashlar", block(xa + 0.3, xb - 0.3, 13.0, 14.4, sz * half_arm - 0.35, sz * half_arm + 0.35)
                    yield from gothic_lancet_window(
                        xm, 14.4, sz * (half_arm + 0.2), 4.4, 7.2, n_lancets=3, depth=0.38, axis="z", n_transoms=3,
                        glass_roles=("glass_blue", "glass_gold", "glass_red"),
                    )
                    yield "ashlar", block(xa + 0.3, xb - 0.3, 21.4, 24.4, sz * half_arm - 0.38, sz * half_arm + 0.38)
                    # Outer aisle wall & lean-to lead roof
                    yield "ashlar", block(xa + 0.3, xb - 0.3, Y_FLOOR, 11.8, sz * aisle_out - 0.38, sz * aisle_out + 0.38)
                    yield "lead", hexa(
                        (xa, 14.2, sz * (half_arm + 0.3)), (xa, 11.6, sz * (aisle_out + 0.4)),
                        (xa, 14.5, sz * (half_arm + 0.3)), (xa, 11.9, sz * (aisle_out + 0.4)),
                        (xb, 14.2, sz * (half_arm + 0.3)), (xb, 11.6, sz * (aisle_out + 0.4)),
                        (xb, 14.5, sz * (half_arm + 0.3)), (xb, 11.9, sz * (aisle_out + 0.4)),
                    )
                    # Pitched lead high arm roof
                    for jc in range(4):
                        t0, t1 = jc / 4.0, (jc + 1) / 4.0
                        za = sz * (half_arm + 0.6) * (1.0 - t0)
                        zb = sz * (half_arm + 0.6) * (1.0 - t1)
                        ya = 24.2 + t0 * 5.6
                        yb = 24.2 + t1 * 5.6
                        yield "lead", hexa(
                            (xa, ya, za), (xb, ya, za),
                            (xa, ya + 0.24, za), (xb, ya + 0.24, za),
                            (xa, yb, zb), (xb, yb, zb),
                            (xa, yb + 0.24, zb), (xb, yb + 0.24, zb),
                        )
                # High quadripartite vault over arm bay
                yield from quadripartite_vault(
                    xa, xb, -half_arm, half_arm, 16.5, 22.8,
                    role_rib="rib", role_web="vault", role_boss="gold",
                    n_seg=6, n_courses=4, rib_w=0.22, rib_h=0.26, web_t=0.16,
                    include_transverse=(False, True), include_ridge=True,
                )
            # Arm end gable wall + corner buttress turrets + 5-light stained-glass window
            x_end = R_OCT + n_b * bay_l
            for sz in (-1.0, 1.0):
                yield "buttress", block(x_end - 0.65, x_end + 1.05, Y_FLOOR, 24.5, sz * (half_arm + 0.4) - 0.65, sz * (half_arm + 0.4) + 0.65)
                yield from pinnacle(x_end + 0.2, sz * (half_arm + 0.4), 24.5, shaft_h=1.5, spire_h=2.8, width=0.85)
            yield "ashlar", block(x_end - 0.4, x_end + 0.4, Y_FLOOR, 6.2, -aisle_out, aisle_out)
            yield from gothic_lancet_window(
                x_end, 6.2, 0.0, 2.0 * half_arm - 1.0, 15.0, n_lancets=5, depth=0.42, axis="x", n_transoms=4,
                glass_roles=("glass_blue", "glass_red", "glass_gold"),
            )
            yield "ashlar", block(x_end - 0.4, x_end + 0.4, 21.2, 24.5, -half_arm - 0.4, half_arm + 0.4)
            for j in range(5):
                t0, t1 = j / 5.0, (j + 1) / 5.0
                hw0 = (half_arm + 0.4) * (1.0 - t0)
                hw1 = max(0.22, (half_arm + 0.4) * (1.0 - t1))
                ya, yb = 24.5 + t0 * 5.4, 24.5 + t1 * 5.4
                yield "ashlar", hexa(
                    (x_end - 0.35, ya, -hw0), (x_end + 0.35, ya, -hw0),
                    (x_end - 0.35, yb, -hw1), (x_end + 0.35, yb, -hw1),
                    (x_end - 0.35, ya, hw0), (x_end + 0.35, ya, hw0),
                    (x_end - 0.35, yb, hw1), (x_end + 0.35, yb, hw1),
                )

        yield from rot_y(_arm_local(), -ang)


def members():
    """Yield all watertight solid (role, trimesh.Trimesh) members of Ely Cathedral Great Timber Octagon."""
    yield from _stone_octagon_crossing()
    yield from _hurley_timber_octagon_and_lantern()
    yield from _flanking_cathedral_arms()
