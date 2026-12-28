"""Wells Cathedral — Iconic Crossing Scissor Arches, Lantern Tower & Palm-Vaulted Chapter House (1175-1348).

One of the boldest structural masterpieces of English Gothic architecture:
  - Central Crossing braced on all four sides by William Joy's famous 1338
    **St. Andrew's Cross Scissor Arches** (upright pointed arch carrying an
    inverted pointed arch apex-to-apex, locked by giant pierced circular
    spandrel oculus rings).
  - Three-stage Somerset Perpendicular Crossing Lantern Tower with traceried
    belfry louvres, pierced battlements, and four corner octagonal pinnacles.
  - Vaulted Nave, Choir, and Transept arms with Early English triforium &
    lancet clerestory bays and tierceron lierne vaults.
  - Linked **Octagonal Chapter House** featuring its famous single central
    Purbeck-marble clustered palm-tree pier radiating 32 vault ribs and
    concentric star-vault liernes across an 8-window traceried polygon.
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
    rib_chain,
    rot_y,
    strut,
)

# Primary dimensions (metres, Y-up; crossing centered at (0, 0))
CROSS_H = 5.4      # Crossing half-span (10.8 m square crossing)
Y_FLOOR = 0.8
Y_ARCADE = 9.2
Y_TRIF = 12.6
Y_VAULT_SPR = 14.8
Y_VAULT_CR = 20.6
Y_TOWER_BASE = 22.0
Y_TOWER_TOP = 45.2

CH_CX = 17.5       # Octagonal Chapter House center (NE of crossing)
CH_CZ = 13.5
CH_R = 8.4         # Chapter House interior radius
CH_SPRING = 7.6
CH_CROWN = 14.2


def _scissor_arch_face():
    """William Joy's iconic 1338 St. Andrew's Cross Scissor Arch spanning X in [-5.4, +5.4] at Z = 0."""
    span = 2.0 * CROSS_H  # 10.8 m
    y_bot = Y_FLOOR + 0.8
    y_meet = 11.4         # Apex-to-apex kiss height!
    y_top = 20.2
    rise_lo = y_meet - 5.4
    rise_hi = y_top - y_meet

    # 1. Lower upright pointed strainer arch (springing from y = 5.4 up to apex at y = 11.4)
    lo_2d = pointed_arch_points(span - 0.8, rise_lo, n_half=9)
    yield from rib_chain([(u, 5.4 + y, 0.0) for u, y in lo_2d], 0.92, 1.15, "carving", ref_normal=(0, 0, 1))
    # Moulded inner order rib on lower arch
    yield from rib_chain([(u * 0.94, 5.15 + y * 0.96, 0.0) for u, y in lo_2d], 0.52, 1.32, "rib", ref_normal=(0, 0, 1))

    # 2. Upper INVERTED pointed arch resting upside-down on the lower apex (y_meet -> y_top at piers)!
    hi_2d = pointed_arch_points(span - 0.8, rise_hi, n_half=9)
    # Flip vertically: at u=0 -> y = y_meet; at u=±half -> y = y_top!
    inv_pts = [(u, y_top - y, 0.0) for u, y in hi_2d]
    yield from rib_chain(inv_pts, 0.92, 1.15, "carving", ref_normal=(0, 0, 1))
    yield from rib_chain([(u * 0.94, y_top + 0.25 - y * 0.96, 0.0) for u, y in hi_2d], 0.52, 1.32, "rib", ref_normal=(0, 0, 1))

    # 3. Massive carved stone keystone saddle locking the two apices together at (0, y_meet, 0)
    yield "carving", block(-0.95, 0.95, y_meet - 0.65, y_meet + 0.65, -0.68, 0.68)
    yield "gold", frustum(0.45, 0.45, y_meet - 0.35, y_meet + 0.35, 0.0, 0.0, sections=8)

    # 4. Giant Pierced Circular Stone Oculus Rings wedged into Left & Right spandrels (the hallmark of Wells!)
    r_oc = 1.92
    for sx in (-1.0, 1.0):
        ox = sx * 3.15
        oy = y_meet + 0.45
        # Concentric outer & inner carved stone rings
        ring_out = [(ox + r_oc * cos(j * tau / 20.0), oy + r_oc * sin(j * tau / 20.0), 0.0) for j in range(20)]
        yield from rib_chain(ring_out, 0.52, 1.05, "carving", closed=True, ref_normal=(0, 0, 1))
        ring_in = [(ox + (r_oc - 0.32) * cos(j * tau / 20.0), oy + (r_oc - 0.32) * sin(j * tau / 20.0), 0.0) for j in range(20)]
        yield from rib_chain(ring_in, 0.26, 1.24, "rib", closed=True, ref_normal=(0, 0, 1))
        # Masonry spandrel fillets wedging the oculus tightly against pier, lower arch & inverted arch
        yield "ashlar", block(sx * 4.5 - 0.55, sx * 4.5 + 0.55, oy - 1.35, oy + 1.35, -0.42, 0.42)

    # 5. Main upper crossing arch & spandrel wall carrying the lantern tower above y_top
    top_2d = pointed_arch_points(span, 3.4, n_half=8)
    yield from rib_chain([(u, y_top - 0.4 + y, 0.0) for u, y in top_2d], 1.15, 1.45, "limestone", ref_normal=(0, 0, 1))
    yield "ashlar", block(-CROSS_H, CROSS_H, y_top + 1.2, Y_TOWER_BASE + 0.4, -0.62, 0.62)


def _crossing_and_lantern_tower():
    """Four crossing piers, four St. Andrew's Cross Scissor Arches, crossing lierne vault, and 50m Somerset tower."""
    # Checkered Somerset stone pavement strictly inside the cruciform crossing & arms
    yield "plinth", block(-24.0, 29.0, 0.0, Y_FLOOR, -22.0, 24.0)
    for ix in range(14):
        for iz in range(12):
            xa, xb = -21.0 + ix * 3.0, -18.0 + ix * 3.0
            za, zb = -18.0 + iz * 3.0, -15.0 + iz * 3.0
            xm, zm = 0.5 * (xa + xb), 0.5 * (za + zb)
            if abs(xm) <= CROSS_H + 0.5 or abs(zm) <= CROSS_H + 0.5:
                if -21.5 <= xm <= 16.5 and -16.5 <= zm <= 16.5:
                    role = "floor_light" if (ix + iz) % 2 == 0 else "floor_dark"
                    yield role, block(xa, xb, Y_FLOOR, Y_FLOOR + 0.12, za, zb)

    # 4 Colossal Crossing Clustered Piers at (±5.4, ±5.4)
    for sx in (-1.0, 1.0):
        for sz in (-1.0, 1.0):
            yield from clustered_pier(
                sx * CROSS_H,
                sz * CROSS_H,
                Y_FLOOR + 0.12,
                Y_TOWER_BASE,
                r_core=1.18,
                n_shafts=8,
                r_shaft=0.24,
                role_stone="limestone",
                role_shaft="shaft",
                role_cap="carving",
                annulet_ys=(5.4, 11.4, 17.5),
            )

    # 4 Iconic St. Andrew's Cross Scissor Arches on all 4 sides of the crossing!
    for face_k in range(4):
        ang = face_k * 0.5 * pi
        def _placed():
            for r, m in _scissor_arch_face():
                m.vertices[:, 2] += CROSS_H
                yield r, m
        yield from rot_y(_placed(), ang)

    # High Crossing Lierne Star Vault at y = 24.5..28.5 (visible looking up through the crossing lantern!)
    yield from quadripartite_vault(
        -CROSS_H,
        CROSS_H,
        -CROSS_H,
        CROSS_H,
        24.2,
        28.8,
        role_rib="gold",
        role_web="vault",
        role_boss="gold",
        n_seg=8,
        n_courses=5,
        rib_w=0.26,
        rib_h=0.34,
        web_t=0.18,
        include_ridge=True,
    )
    # Extra star lierne diamond ring around crossing vault boss
    star_pts = [(2.8 * cos(k * tau / 8.0), 28.4, 2.8 * sin(k * tau / 8.0)) for k in range(8)]
    yield from rib_chain(star_pts, 0.22, 0.26, "gold", closed=True)

    # THREE-STAGE SOMERSET PERPENDICULAR CROSSING TOWER (y = 22.0 to 45.2 m + 6.5 m pinnacles!)
    tw = CROSS_H + 0.65  # 6.05 m half-width (12.1 m square tower)
    # 4 Octagonal Corner Stair Turrets flanking the tower all the way to towering crocketed pinnacles!
    for sx in (-1.0, 1.0):
        for sz in (-1.0, 1.0):
            tx, tz = sx * (tw + 0.55), sz * (tw + 0.55)
            yield "buttress", frustum(1.48, 1.40, Y_TOWER_BASE - 1.5, Y_TOWER_TOP + 0.8, tx, tz, sections=8, phase=pi / 8.0)
            for sy in (28.5, 35.5, Y_TOWER_TOP):
                yield "carving", frustum(1.62, 1.60, sy, sy + 0.42, tx, tz, sections=8, phase=pi / 8.0)
            yield from pinnacle(tx, tz, Y_TOWER_TOP + 0.4, shaft_h=2.8, spire_h=4.8, width=1.45)

    # Stage 1 (Lantern Gallery, 22..31) & Stage 2 (Bell Chamber with triple tall Perpendicular louvre windows, 31..45.2)
    for face_k in range(4):
        ang = face_k * 0.5 * pi
        def _tower_face():
            # Stage 1 blind Perpendicular panelling & lantern windows (y = 22..31)
            yield "ashlar", block(-tw, tw, Y_TOWER_BASE, 24.4, tw - 0.55, tw + 0.35)
            yield "ashlar", block(-tw, tw, 29.8, 32.0, tw - 0.55, tw + 0.35)
            yield "carving", block(-tw - 0.2, tw + 0.2, 31.4, 32.1, tw - 0.6, tw + 0.55)
            for lx in (-3.2, 0.0, 3.2):
                yield "buttress", block(lx - 1.45, lx - 1.15, 24.4, 30.0, tw - 0.5, tw + 0.45)
                yield from gothic_lancet_window(lx, 24.4, tw - 0.05, 2.2, 5.2, n_lancets=2, depth=0.36, axis="z", n_transoms=2, glass_roles=("glass_gold", "glass_blue"))
            # Stage 2 towering triple Perpendicular belfry windows (y = 32..43.8)
            yield "ashlar", block(-tw, tw, 43.2, Y_TOWER_TOP + 0.5, tw - 0.55, tw + 0.35)
            yield "carving", block(-tw - 0.25, tw + 0.25, Y_TOWER_TOP, Y_TOWER_TOP + 0.65, tw - 0.6, tw + 0.65)
            for bx in (-3.2, 0.0, 3.2):
                yield "buttress", block(bx - 1.55, bx - 1.20, 32.0, 43.4, tw - 0.5, tw + 0.52)
                yield from gothic_lancet_window(bx, 32.2, tw - 0.05, 2.3, 10.8, n_lancets=2, depth=0.40, axis="z", n_transoms=5, glass_roles=("slate", "floor_dark"))
            # Pierced openwork Somerset battlemented parapet & intermediate pinnacles (y = 45.2..48.2)
            for k in range(11):
                px = -4.5 + k * 0.90
                yield "tracery", block(px - 0.09, px + 0.09, Y_TOWER_TOP + 0.65, Y_TOWER_TOP + 2.0, tw + 0.05, tw + 0.30)
            yield "carving", block(-tw, tw, Y_TOWER_TOP + 1.95, Y_TOWER_TOP + 2.30, tw, tw + 0.38)
            for mx in (-3.6, 0.0, 3.6):
                yield from pinnacle(mx, tw + 0.18, Y_TOWER_TOP + 2.2, shaft_h=1.2, spire_h=2.4, width=0.58)
        yield from rot_y(_tower_face(), ang)
    # Flat lead tower roof behind parapet
    yield "lead", block(-tw, tw, Y_TOWER_TOP - 0.4, Y_TOWER_TOP + 0.15, -tw, tw)


def _cruciform_arms():
    """Vaulted Early-English Nave (-X), Choir (+X), North Transept (+Z), and South Transept (-Z) arms."""
    bay_l = 5.4
    # Build 2 vaulted bays on each of the 4 cardinal arms (West -X gets 3 bays for silhouette!)
    arm_specs = [
        (0.0, 2),       # +Z North Transept
        (0.5 * pi, 2),  # +X Choir
        (pi, 2),        # -Z South Transept
        (1.5 * pi, 3),  # -X Nave
    ]
    for ang, n_b in arm_specs:
        def _arm_local():
            # Arm extends along +Z from z = CROSS_H to CROSS_H + n_b * bay_l
            for ib in range(n_b):
                za = CROSS_H + ib * bay_l
                zb = za + bay_l
                zm = 0.5 * (za + zb)
                # Clustered wall piers & stepped buttresses at zb
                for sx in (-1.0, 1.0):
                    yield from clustered_pier(
                        sx * CROSS_H, zb, Y_FLOOR + 0.12, Y_VAULT_SPR,
                        r_core=0.45, n_shafts=4, r_shaft=0.14,
                        role_stone="limestone", role_shaft="shaft", role_cap="carving",
                        annulet_ys=(Y_ARCADE, Y_TRIF),
                    )
                    # Exterior buttress & pinnacle
                    bx0 = sx * (CROSS_H + 0.45)
                    bx1 = bx0 + sx * 2.1
                    xa, xb = min(bx0, bx1), max(bx0, bx1)
                    yield "buttress", block(xa, xb, Y_FLOOR, 14.5, zb - 0.55, zb + 0.55)
                    yield "buttress", block(min(bx0, bx0 + sx * 1.4), max(bx0, bx0 + sx * 1.4), 14.5, Y_TOWER_BASE - 0.6, zb - 0.50, zb + 0.50)
                    yield from pinnacle(sx * (CROSS_H + 1.15), zb, Y_TOWER_BASE - 0.6, shaft_h=1.6, spire_h=2.8, width=0.72)

                    # Side wall: arcade dado, Early-English lancet triforium & tall clerestory window
                    wx = sx * (CROSS_H + 0.32)
                    yield "ashlar", block(wx - 0.34, wx + 0.34, Y_FLOOR, Y_ARCADE, za + 0.5, zb - 0.5)
                    yield "carving", block(wx - 0.46, wx + 0.46, Y_ARCADE - 0.15, Y_ARCADE + 0.20, za + 0.4, zb - 0.4)
                    # Triforium blind arcade strip
                    yield "ashlar", block(wx - 0.34, wx + 0.34, Y_ARCADE + 0.2, Y_TRIF, za + 0.5, zb - 0.5)
                    for kt in range(4):
                        zt = za + 0.9 + kt * 1.2
                        yield "shaft", cylinder(0.08, Y_ARCADE + 0.4, Y_TRIF - 0.4, sx * (CROSS_H - 0.05), zt, sections=6)
                    # Tall 3-light clerestory stained-glass bay (12.6..19.4)
                    yield from gothic_lancet_window(
                        wx, Y_TRIF, zm, 4.4, 6.6, n_lancets=3, depth=0.38, axis="x", n_transoms=2,
                        glass_roles=("glass_blue", "glass_gold", "glass_red"),
                    )
                    yield "ashlar", block(wx - 0.36, wx + 0.36, 19.2, Y_TOWER_BASE - 0.6, za + 0.4, zb - 0.4)
                    yield "carving", block(wx - 0.52, wx + 0.52, Y_TOWER_BASE - 0.9, Y_TOWER_BASE - 0.45, za + 0.3, zb - 0.3)

                # Tierceron ribbed quadripartite vault over arm bay
                yield from quadripartite_vault(
                    -CROSS_H, CROSS_H, za, zb, Y_VAULT_SPR, Y_VAULT_CR,
                    role_rib="rib", role_web="vault", role_boss="gold",
                    n_seg=7, n_courses=5, rib_w=0.22, rib_h=0.28, web_t=0.16,
                    include_transverse=(False, True), include_ridge=True,
                )
                # Pitched dark lead/slate roof & oak roof trusses over arm bay
                y_r0, y_r1 = Y_TOWER_BASE - 0.5, Y_TOWER_BASE + 5.2
                yield "timber", block(-CROSS_H, CROSS_H, y_r0 + 0.3, y_r0 + 0.55, zm - 0.12, zm + 0.12)
                for sx in (-1.0, 1.0):
                    yield from strut((sx * CROSS_H, y_r0 + 0.4, zm), (0.0, y_r1 - 0.2, zm), 0.18, 0.22, "timber")
                    for jc in range(4):
                        t0, t1 = jc / 4.0, (jc + 1) / 4.0
                        xa = sx * (CROSS_H + 0.65) * (1.0 - t0)
                        xb = sx * (CROSS_H + 0.65) * (1.0 - t1)
                        ya = y_r0 + t0 * (y_r1 - y_r0)
                        yb = y_r0 + t1 * (y_r1 - y_r0)
                        yield "lead", hexa(
                            (xa, ya, za), (xb, yb, za),
                            (xa, ya + 0.22, za), (xb, yb + 0.22, za),
                            (xa, ya, zb), (xb, yb, zb),
                            (xa, ya + 0.22, zb), (xb, yb + 0.22, zb),
                        )

            # Gable end wall with giant 5-light stained-glass window at z_end
            z_end = CROSS_H + n_b * bay_l
            yield "ashlar", block(-CROSS_H - 0.4, CROSS_H + 0.4, Y_FLOOR, 6.2, z_end - 0.4, z_end + 0.4)
            yield from gothic_lancet_window(
                0.0, 6.2, z_end, 8.6, 13.0, n_lancets=5, depth=0.42, axis="z", n_transoms=4,
                glass_roles=("glass_blue", "glass_red", "glass_gold", "glass_violet"),
            )
            yield "ashlar", block(-CROSS_H - 0.4, CROSS_H + 0.4, 19.2, Y_TOWER_BASE - 0.4, z_end - 0.4, z_end + 0.4)
            # Triangular stone gable & finial cross
            for j in range(6):
                t0, t1 = j / 6.0, (j + 1) / 6.0
                w0 = (CROSS_H + 0.4) * (1.0 - t0)
                w1 = max(0.22, (CROSS_H + 0.4) * (1.0 - t1))
                ya = Y_TOWER_BASE - 0.4 + t0 * 6.0
                yb = Y_TOWER_BASE - 0.4 + t1 * 6.0
                yield "ashlar", hexa(
                    (-w0, ya, z_end - 0.35), (w0, ya, z_end - 0.35),
                    (-w1, yb, z_end - 0.35), (w1, yb, z_end - 0.35),
                    (-w0, ya, z_end + 0.35), (w0, ya, z_end + 0.35),
                    (-w1, yb, z_end + 0.35), (w1, yb, z_end + 0.35),
                )
            yield "carving", frustum(0.26, 0.06, Y_TOWER_BASE + 5.5, Y_TOWER_BASE + 7.2, 0.0, z_end, sections=6)

        yield from rot_y(_arm_local(), ang)


def _octagonal_chapter_house():
    """Wells' Iconic Octagonal Chapter House with Central Purbeck-Marble Palm Pier & 32-Rib Star Vault!"""
    cx, cz = CH_CX, CH_CZ
    r_in = CH_R
    y_fl = Y_FLOOR + 2.4  # Famous Wells chapter house sits elevated above its vaulted undercroft!
    y_eave = CH_CROWN + 1.4
    y_apex = y_eave + 4.8

    # Covered stone bridge passage linking the North Transept/Choir to the elevated Chapter House!
    yield "ashlar", block(CROSS_H + 0.4, cx - r_in + 1.2, Y_FLOOR, y_fl + 5.4, cz - 2.6, cz + 2.6)
    yield "lead", block(CROSS_H + 0.3, cx - r_in + 1.4, y_fl + 5.4, y_fl + 6.0, cz - 2.8, cz + 2.8)

    # Octagonal undercroft plinth & elevated Chapter House floor
    yield "plinth", frustum(r_in + 2.4, r_in + 2.2, 0.0, y_fl, cx, cz, sections=8, phase=pi / 8.0)
    yield "floor_light", frustum(r_in + 0.2, r_in + 0.2, y_fl, y_fl + 0.16, cx, cz, sections=8, phase=pi / 8.0)
    # Continuous perimeter stone bench (51 canon stalls around the octagon walls)
    for k in range(8):
        a0 = k * pi / 4.0 - pi / 8.0
        a1 = a0 + pi / 4.0
        p0 = (cx + (r_in - 0.7) * cos(a0), y_fl + 0.16, cz + (r_in - 0.7) * sin(a0))
        p1 = (cx + r_in * cos(a0), y_fl + 0.16, cz + r_in * sin(a0))
        q0 = (cx + (r_in - 0.7) * cos(a1), y_fl + 0.16, cz + (r_in - 0.7) * sin(a1))
        q1 = (cx + r_in * cos(a1), y_fl + 0.16, cz + r_in * sin(a1))
        yield "carving", hexa(
            p0, p1, (p0[0], y_fl + 0.85, p0[2]), (p1[0], y_fl + 0.85, p1[2]),
            q0, q1, (q0[0], y_fl + 0.85, q0[2]), (q1[0], y_fl + 0.85, q1[2]),
        )

    # THE FAMOUS CENTRAL PURBECK-MARBLE PALM-TREE PIER (16 dark marble colonnettes ringing the core!)
    yield from clustered_pier(
        cx, cz, y_fl + 0.16, y_fl + CH_SPRING,
        r_core=0.62, n_shafts=16, r_shaft=0.10,
        role_stone="limestone", role_shaft="floor_dark", role_cap="carving",
        annulet_ys=(y_fl + 3.8,),
    )
    # Overhanging sculpted octagonal palm-capital crowning the central pier!
    y_palm_spr = y_fl + CH_SPRING
    y_palm_cr = y_fl + CH_CROWN
    yield "carving", frustum(0.85, 1.35, y_palm_spr - 0.65, y_palm_spr + 0.15, cx, cz, sections=8, phase=pi / 8.0)

    # 32 RADIATING PALM-FROND TIERCERON RIBS exploding outward from the central pier to the 8 octagonal walls!
    n_ribs = 32
    r_oct = r_in * cos(pi / 8.0)  # apothem
    for k in range(n_ribs):
        a = k * tau / n_ribs
        # Exact distance to octagonal perimeter at angle a
        rel = ((a + pi / 8.0) % (pi / 4.0)) - pi / 8.0
        r_wall = r_oct / cos(rel)
        # Concave palm-rib curve sweeping from central pier (r=0.9, y=y_palm_spr) up to wall/ridge (r=r_wall, y=y_palm_cr)!
        pts = []
        for j in range(9):
            t = j / 8.0
            r = 0.85 + t * (r_wall - 0.85)
            # Inverted conoid arch rising steeply from center then arching down slightly toward wall corner!
            y = y_palm_spr + (y_palm_cr - y_palm_spr) * sin(0.72 * pi * t + 0.08)
            pts.append((cx + r * cos(a), y, cz + r * sin(a)))
        yield from rib_chain(pts, 0.16, 0.22, "rib")

    # Concentric Octagonal Star-Vault Lierne Ring & Bosses tying all 32 palm ribs together!
    for r_ring, y_ring in ((3.6, y_palm_cr - 0.35), (6.1, y_palm_cr - 0.12)):
        ring_pts = [(cx + r_ring * cos(k * tau / 16.0), y_ring, cz + r_ring * sin(k * tau / 16.0)) for k in range(16)]
        yield from rib_chain(ring_pts, 0.16, 0.20, "gold", closed=True)
        for k in range(0, 16, 2):
            a = k * tau / 16.0
            yield "gold", frustum(0.24, 0.20, y_ring - 0.18, y_ring + 0.16, cx + r_ring * cos(a), cz + r_ring * sin(a), sections=6)

    # Coursed stone octagonal palm-vault webs seated on the extrados of the 32 ribs
    for k in range(16):
        a0 = k * tau / 16.0
        a1 = (k + 1) * tau / 16.0
        for ir in range(5):
            t0, t1 = ir / 5.0, (ir + 1) / 5.0
            def _rw(ang):
                rel = ((ang + pi / 8.0) % (pi / 4.0)) - pi / 8.0
                return r_oct / cos(rel)
            r0a, r1a = 0.85 + t0 * (_rw(a0) - 0.85), 0.85 + t1 * (_rw(a0) - 0.85)
            r0b, r1b = 0.85 + t0 * (_rw(a1) - 0.85), 0.85 + t1 * (_rw(a1) - 0.85)
            y0 = y_palm_spr + (y_palm_cr - y_palm_spr) * sin(0.72 * pi * t0 + 0.08) + 0.14
            y1 = y_palm_spr + (y_palm_cr - y_palm_spr) * sin(0.72 * pi * t1 + 0.08) + 0.14
            yield "vault", hexa(
                (cx + r0a * cos(a0), y0, cz + r0a * sin(a0)),
                (cx + r1a * cos(a0), y1, cz + r1a * sin(a0)),
                (cx + r0a * cos(a0), y0 + 0.20, cz + r0a * sin(a0)),
                (cx + r1a * cos(a0), y1 + 0.20, cz + r1a * sin(a0)),
                (cx + r0b * cos(a1), y0, cz + r0b * sin(a1)),
                (cx + r1b * cos(a1), y1, cz + r1b * sin(a1)),
                (cx + r0b * cos(a1), y0 + 0.20, cz + r0b * sin(a1)),
                (cx + r1b * cos(a1), y1 + 0.20, cz + r1b * sin(a1)),
            )

    # 8 Octagonal Perimeter Walls, 4-Light Geometric Tracery Windows, Corner Buttresses, Pinnacles & Conical Lead Roof!
    for k in range(8):
        a0 = k * pi / 4.0 - pi / 8.0
        a1 = a0 + pi / 4.0
        am = 0.5 * (a0 + a1)
        # Exterior stepped corner buttress + pinnacle at angle a0
        bx, bz = cx + (r_in + 0.85) * cos(a0), cz + (r_in + 0.85) * sin(a0)
        yield "buttress", frustum(0.88, 0.72, 0.0, y_fl + y_eave, bx, bz, sections=6)
        yield from pinnacle(bx, bz, y_fl + y_eave, shaft_h=1.8, spire_h=3.2, width=0.82)

        # Octagonal facet wall & 4-light geometric stained-glass window
        x0, z0 = cx + r_in * cos(a0), cz + r_in * sin(a0)
        x1, z1 = cx + r_in * cos(a1), cz + r_in * sin(a1)
        fw = sqrt((x1 - x0) ** 2 + (z1 - z0) ** 2)
        mx, mz = 0.5 * (x0 + x1), 0.5 * (z0 + z1)

        def _ch_facet():
            yield "ashlar", block(-fw * 0.52, fw * 0.52, y_fl, y_fl + 3.2, -0.35, 0.35)
            yield "ashlar", block(-fw * 0.52, fw * 0.52, y_fl + 13.0, y_fl + y_eave, -0.35, 0.35)
            yield "carving", block(-fw * 0.56, fw * 0.56, y_fl + y_eave - 0.25, y_fl + y_eave + 0.32, -0.50, 0.50)
            yield from gothic_lancet_window(
                0.0, y_fl + 3.2, 0.0, fw * 0.82, 9.6, n_lancets=4, depth=0.36, axis="z", n_transoms=3,
                glass_roles=("glass_blue", "glass_gold", "glass_red", "glass_emerald"),
            )

        # Local +Z outward normal needs rotation to (cos(am), sin(am)): rot_y angle = am - pi/2!
        for role, m in rot_y(_ch_facet(), am - 0.5 * pi):
            m.vertices += np.array([mx, 0.0, mz])
            yield role, m

        # Octagonal pyramidal lead roof over Chapter House
        for jc in range(5):
            t0, t1 = jc / 5.0, (jc + 1) / 5.0
            ra = max(0.25, (r_in + 0.55) * (1.0 - t0))
            rb = max(0.10, (r_in + 0.55) * (1.0 - t1))
            ya = y_fl + y_eave + t0 * (y_apex - y_eave)
            yb = y_fl + y_eave + t1 * (y_apex - y_eave)
            yield "lead", hexa(
                (cx + ra * cos(a0), ya, cz + ra * sin(a0)),
                (cx + rb * cos(a0), yb, cz + rb * sin(a0)),
                (cx + ra * cos(a0), ya + 0.24, cz + ra * sin(a0)),
                (cx + rb * cos(a0), yb + 0.24, cz + rb * sin(a0)),
                (cx + ra * cos(a1), ya, cz + ra * sin(a1)),
                (cx + rb * cos(a1), yb, cz + rb * sin(a1)),
                (cx + ra * cos(a1), ya + 0.24, cz + ra * sin(a1)),
                (cx + rb * cos(a1), yb + 0.24, cz + rb * sin(a1)),
            )
    yield "gold", frustum(0.32, 0.06, y_fl + y_apex - 0.1, y_fl + y_apex + 2.2, cx, cz, sections=8)


def members():
    """Yield all watertight solid (role, trimesh.Trimesh) members of Wells Cathedral Crossing & Chapter House."""
    yield from _crossing_and_lantern_tower()
    yield from _cruciform_arms()
    yield from _octagonal_chapter_house()
