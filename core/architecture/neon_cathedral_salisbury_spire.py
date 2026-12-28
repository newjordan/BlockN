"""Salisbury Cathedral — Early-English Crossing Spire, Double Transepts & Medieval Oak Scaffolding (1220-1320).

Britain's tallest medieval stone spire and supreme Early English Gothic ensemble:
  - Pure Early English Gothic cruciform plan with iconic **Double Transepts**
    (Great West Transept + Eastern Choir Transept), Chilmark limestone walls,
    dark Purbeck-marble clustered piers, and rhythmic triple-lancet glazing.
  - Soaring two-stage Decorated Crossing Tower (y = 24..54 m) encrusted with
    horizontal ballflower bands, paired traceried belfry lights, 4 corner
    octagonal stair turrets with spirelets, and diagonal flying corner struts.
  - Needle **Octagonal Stone Spire** soaring to 108 m — hollow thin-shell
    coursed masonry enclosing its famous **14th-century internal oak timber
    scaffolding & central suspended oak mast** (still standing inside the
    real spire today!) with wrought-iron/timber wind-bracing collars.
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
    quadripartite_vault,
    rib_chain,
    rot_y,
    strut,
)

# Primary dimensions (metres, Y-up; Main Crossing & Spire centered at (0, 0); Z longitudinal Nave -Z -> Choir +Z)
CROSS_H = 5.4
AISLE_X = 10.6
Y_FLOOR = 0.8
Y_ARCADE = 10.2
Y_TRIF = 14.2
Y_VAULT_SPR = 16.4
Y_VAULT_CR = 22.8
Y_ROOF_EAVE = 23.4
Y_ROOF_RIDGE = 31.2

Y_TOWER_ST1 = 38.5
Y_TOWER_TOP = 54.0
Y_SPIRE_TOP = 105.0  # Towering 51 m octagonal needle spire above the 54 m tower!


def _crossing_tower_and_needle_spire():
    """Four crossing piers, two-stage ballflower tower, hollow octagonal stone spire & internal oak scaffolding!"""
    # Green Salisbury Cathedral Close plinth & checkered Purbeck/Chilmark crossing pavement
    yield "plinth", block(-26.0, 26.0, 0.0, Y_FLOOR, -28.0, 32.0)
    for ix in range(12):
        for iz in range(16):
            xa, xb = -18.0 + ix * 3.0, -15.0 + ix * 3.0
            za, zb = -24.0 + iz * 3.2, -20.8 + iz * 3.2
            xm, zm = 0.5 * (xa + xb), 0.5 * (za + zb)
            in_nave = abs(xm) <= AISLE_X and -22.5 <= zm <= 27.5
            in_tr1 = abs(zm) <= CROSS_H + 0.5 and abs(xm) <= 22.5
            in_tr2 = 12.0 <= zm <= 21.0 and abs(xm) <= 17.5
            if in_nave or in_tr1 or in_tr2:
                role = "floor_light" if (ix + iz) % 2 == 0 else "floor_dark"
                yield role, block(xa, xb, Y_FLOOR, Y_FLOOR + 0.12, za, zb)

    # 4 Colossal Purbeck-Shafted Crossing Piers carrying the 6,500-ton tower & spire!
    for sx in (-1.0, 1.0):
        for sz in (-1.0, 1.0):
            yield from clustered_pier(
                sx * CROSS_H, sz * CROSS_H, Y_FLOOR + 0.12, Y_ROOF_EAVE + 1.0,
                r_core=1.22, n_shafts=8, r_shaft=0.22,
                role_stone="limestone", role_shaft="floor_dark", role_cap="carving",
                annulet_ys=(6.5, 13.0, 19.5),
            )
    # 4 Great Crossing Arches & High Star-Lierne Crossing Vault (y = 22.8 m)
    for k in range(4):
        ang = k * 0.5 * pi
        def _c_arch():
            arc = pointed_arch_points(2.0 * CROSS_H, 5.4, n_half=7)
            yield from rib_chain([(u, 17.0 + y, CROSS_H) for u, y in arc], 1.15, 1.45, "carving", ref_normal=(0, 0, 1))
        yield from rot_y(_c_arch(), ang)
    yield from quadripartite_vault(
        -CROSS_H, CROSS_H, -CROSS_H, CROSS_H, 19.5, 24.4,
        role_rib="rib", role_web="vault", role_boss="gold",
        n_seg=7, n_courses=4, rib_w=0.24, rib_h=0.30, web_t=0.18,
    )

    # =========================================================================
    # TWO-STAGE BALLFLOWER-BANDED DECORATED CROSSING TOWER (y = 24.5..54.0 m)
    # =========================================================================
    tw = CROSS_H + 0.55  # 5.95 m half-width
    # 4 Octagonal Corner Stair Turrets rising into towering crocketed corner spirelets flanking the main spire!
    for sx in (-1.0, 1.0):
        for sz in (-1.0, 1.0):
            tx, tz = sx * (tw + 0.45), sz * (tw + 0.45)
            yield "buttress", frustum(1.42, 1.32, 23.5, Y_TOWER_TOP + 1.0, tx, tz, sections=8, phase=pi / 8.0)
            for sy in (31.5, Y_TOWER_ST1, 46.5, Y_TOWER_TOP):
                yield "carving", frustum(1.56, 1.54, sy, sy + 0.55, tx, tz, sections=8, phase=pi / 8.0)
            # Iconic Salisbury cluster of tall corner turret pinnacles hugging the spire base!
            yield from pinnacle(tx, tz, Y_TOWER_TOP + 1.0, shaft_h=3.4, spire_h=9.2, width=1.65)
            # Diagonal flying stone buttress brace thrusting squarely from each corner turret into the octagonal spire!
            yield from strut(
                (tx * 0.90, Y_TOWER_TOP + 3.2, tz * 0.90),
                (sx * 3.20, Y_TOWER_TOP + 9.4, sz * 3.20),
                0.55, 0.72, "carving",
            )

    # 4 Richly Carved Tower Faces (Stage 1: 24.5..38.5; Stage 2: 38.5..54.0) with horizontal ballflower bands!
    for face in range(4):
        ang = face * 0.5 * pi
        def _t_face():
            for y0, y1 in ((24.5, Y_TOWER_ST1), (Y_TOWER_ST1, Y_TOWER_TOP)):
                # Solid spandrel bands & carved horizontal ballflower diamond frieze!
                yield "ashlar", block(-tw, tw, y0, y0 + 2.2, tw - 0.65, tw + 0.35)
                yield "ashlar", block(-tw, tw, y1 - 2.0, y1, tw - 0.65, tw + 0.35)
                yield "carving", block(-tw - 0.25, tw + 0.25, y1 - 0.65, y1 + 0.25, tw - 0.7, tw + 0.62)
                # Horizontal carved ballflower boss beads along the frieze
                for kb in range(9):
                    bx = -4.8 + kb * 1.2
                    yield "gold", frustum(0.24, 0.16, y1 - 0.55, y1 + 0.10, bx, tw + 0.60, sections=6)
                # Central dividing pier + paired tall 2-light Decorated belfry windows!
                yield "buttress", block(-0.62, 0.62, y0 + 2.0, y1 - 1.8, tw - 0.65, tw + 0.45)
                for sx_w in (-2.75, 2.75):
                    yield from gothic_lancet_window(
                        sx_w, y0 + 2.2, tw - 0.10, 3.8, y1 - y0 - 4.4, n_lancets=2, depth=0.48, axis="z",
                        n_transoms=4, glass_roles=("slate", "oak") if y0 > 35 else ("glass_blue", "glass_gold"),
                    )
            # Pierced openwork battlement parapet & central mid-face spirelet at Y_TOWER_TOP
            for k in range(9):
                px = -4.0 + k * 1.0
                yield "tracery", block(px - 0.09, px + 0.09, Y_TOWER_TOP + 0.25, Y_TOWER_TOP + 1.85, tw + 0.05, tw + 0.35)
            yield "carving", block(-tw, tw, Y_TOWER_TOP + 1.80, Y_TOWER_TOP + 2.15, tw, tw + 0.42)
            yield from pinnacle(0.0, tw + 0.2, Y_TOWER_TOP + 2.1, shaft_h=1.4, spire_h=3.6, width=0.72)
        yield from rot_y(_t_face(), ang)

    # =========================================================================
    # THE HOLLOW OCTAGONAL NEEDLE STONE SPIRE (y = 54.0 to 105.0 m!)
    # Built as a genuine HOLLOW thin-shell stone masonry cone with decorative
    # horizontal ballflower masonry bands AND its famous 14th-century INTERNAL
    # OAK SCAFFOLDING FRAME & SUSPENDED CENTRAL TIMBER MAST!
    # =========================================================================
    r_sp0 = tw * 0.96   # 5.71 m radius at tower parapet
    r_sp1 = 0.42        # 0.42 m radius at capstone!
    n_tiers = 14
    for j in range(n_tiers):
        t0, t1 = j / n_tiers, (j + 1) / n_tiers
        ya = Y_TOWER_TOP + t0 * (Y_SPIRE_TOP - Y_TOWER_TOP)
        yb = Y_TOWER_TOP + t1 * (Y_SPIRE_TOP - Y_TOWER_TOP)
        ra = r_sp0 * (1.0 - t0) + r_sp1 * t0
        rb = r_sp0 * (1.0 - t1) + r_sp1 * t1
        wall_t = 0.52 if j < 3 else 0.24  # Authentic Salisbury spire: 60 cm base thinning to just 20 cm stone shell!
        is_band = j in (3, 7, 11)  # Salisbury's 3 famous carved horizontal ornamental bands on the spire!
        for k in range(8):
            a0 = k * pi / 4.0 - pi / 8.0
            a1 = a0 + pi / 4.0
            c0, s0, c1, s1 = cos(a0), sin(a0), cos(a1), sin(a1)
            role = "carving" if is_band else "limestone"
            yield role, hexa(
                ((ra - wall_t) * c0, ya, (ra - wall_t) * s0), (ra * c0, ya, ra * s0),
                ((rb - wall_t) * c0, yb, (rb - wall_t) * s0), (rb * c0, yb, rb * s0),
                ((ra - wall_t) * c1, ya, (ra - wall_t) * s1), (ra * c1, ya, ra * s1),
                ((rb - wall_t) * c1, yb, (rb - wall_t) * s1), (rb * c1, yb, rb * s1),
            )
            # Carved crocket rib lug climbing all 8 octagonal spire arrises!
            if j % 2 == 0 and j < n_tiers - 1:
                ym = 0.5 * (ya + yb)
                rm = 0.5 * (ra + rb) + 0.14
                yield "carving", block(rm * c0 - 0.14, rm * c0 + 0.14, ym - 0.12, ym + 0.24, rm * s0 - 0.14, rm * s0 + 0.14)

    # FAMOUS 14TH-CENTURY INTERNAL OAK TIMBER SCAFFOLDING & CENTRAL SUSPENDED MAST INSIDE THE SPIRE!
    # Vertical central oak spine mast suspended from the capstone (y = 55.0..103.5 m)
    yield "oak", cylinder(0.28, Y_TOWER_TOP + 1.0, Y_SPIRE_TOP - 1.5, 0.0, 0.0, sections=8)
    # 7 Stacked Radial Timber Staging Floors & Cross-Bracing Struts locking the mast to the hollow stone spire!
    for lvl in range(7):
        t = (lvl + 0.6) / 7.5
        y_st = Y_TOWER_TOP + t * (Y_SPIRE_TOP - Y_TOWER_TOP - 4.0)
        r_st = (r_sp0 * (1.0 - t) + r_sp1 * t) - 0.45
        if r_st > 0.85:
            # 4 radial horizontal oak floor joists & 4 diagonal X-bracing timber shores per staging level!
            for k in range(4):
                a = k * pi / 4.0
                ca, sa = cos(a), sin(a)
                yield from strut((-r_st * ca, y_st, -r_st * sa), (r_st * ca, y_st, r_st * sa), 0.22, 0.26, "timber")
                # Diagonal timber wind-braces rising from central mast to outer stone ring at next level
                if lvl < 6:
                    t_next = (lvl + 1.6) / 7.5
                    y_next = Y_TOWER_TOP + t_next * (Y_SPIRE_TOP - Y_TOWER_TOP - 4.0)
                    r_next = (r_sp0 * (1.0 - t_next) + r_sp1 * t_next) - 0.45
                    for sgn in (-1.0, 1.0):
                        yield from strut((0.0, y_st, 0.0), (sgn * r_next * ca, y_next, sgn * r_next * sa), 0.16, 0.18, "timber")
            # Timber staging walkway ring
            ring_pts = [(r_st * 0.65 * cos(k * tau / 8.0), y_st + 0.18, r_st * 0.65 * sin(k * tau / 8.0)) for k in range(8)]
            yield from rib_chain(ring_pts, 0.22, 0.14, "oak", closed=True)

    # Capstone & Gilded Weathervane Cross soaring at y = 105..110.5 m!
    yield "carving", frustum(0.68, 0.24, Y_SPIRE_TOP - 0.2, Y_SPIRE_TOP + 1.4, 0.0, 0.0, sections=8)
    yield "gold", cylinder(0.11, Y_SPIRE_TOP + 1.2, Y_SPIRE_TOP + 5.2, 0.0, 0.0, sections=8)
    yield "gold", block(-1.15, 1.15, Y_SPIRE_TOP + 3.2, Y_SPIRE_TOP + 3.45, -0.10, 0.10)


def _early_english_double_transept_cathedral():
    """Nave (-Z), Choir (+Z), Great West Transept (z=0), and Eastern Choir Transept (z=+16.2) with triple lancets!"""
    bay_l = 5.4
    # 1. NAVE (3 bays toward -Z: z = -5.4..-21.6) & CHOIR (4 bays toward +Z: z = +5.4..+27.0)
    z_segments = [
        (-21.6, -16.2), (-16.2, -10.8), (-10.8, -5.4),  # 3 Nave bays
        (5.4, 10.8), (10.8, 16.2), (16.2, 21.6), (21.6, 27.0),  # 4 Choir bays (Eastern Transept crosses at 10.8..21.6!)
    ]
    for za, zb in z_segments:
        zm = 0.5 * (za + zb)
        is_east_tr_bay = (10.7 <= za <= 16.3)
        # High quadripartite vault over central vessel
        yield from quadripartite_vault(
            -CROSS_H, CROSS_H, za, zb, Y_VAULT_SPR, Y_VAULT_CR,
            role_rib="rib", role_web="vault", role_boss="gold",
            n_seg=7, n_courses=4, rib_w=0.22, rib_h=0.28, web_t=0.16,
            include_transverse=(True, True), include_ridge=False,
        )
        # Pitched lead high roof + oak roof trusses
        yield "timber", block(-CROSS_H, CROSS_H, Y_ROOF_EAVE + 0.3, Y_ROOF_EAVE + 0.58, zm - 0.14, zm + 0.14)
        for sx in (-1.0, 1.0):
            yield from strut((sx * CROSS_H, Y_ROOF_EAVE + 0.4, zm), (0.0, Y_ROOF_RIDGE - 0.2, zm), 0.18, 0.22, "timber")
            for jc in range(4):
                t0, t1 = jc / 4.0, (jc + 1) / 4.0
                xa = sx * (CROSS_H + 0.6) * (1.0 - t0)
                xb = sx * (CROSS_H + 0.6) * (1.0 - t1)
                ya, yb = Y_ROOF_EAVE + t0 * (Y_ROOF_RIDGE - Y_ROOF_EAVE), Y_ROOF_EAVE + t1 * (Y_ROOF_RIDGE - Y_ROOF_EAVE)
                yield "lead", hexa(
                    (xa, ya, za), (xb, yb, za),
                    (xa, ya + 0.22, za), (xb, yb + 0.22, za),
                    (xa, ya, zb), (xb, yb, zb),
                    (xa, ya + 0.22, zb), (xb, yb + 0.22, zb),
                )

            # Purbeck-shafted clustered arcade pier at zb (or za for -Z)
            zp = za if za < 0 else zb
            yield from clustered_pier(
                sx * CROSS_H, zp, Y_FLOOR + 0.12, Y_ARCADE,
                r_core=0.52, n_shafts=4, r_shaft=0.14,
                role_stone="limestone", role_shaft="floor_dark", role_cap="carving",
            )
            if not is_east_tr_bay:
                # Ground arcade arch, Purbeck triforium band, Early-English triple-lancet clerestory & vaulted side aisle!
                arc = pointed_arch_points(bay_l, 3.0, n_half=6)
                yield from rib_chain([(sx * CROSS_H, Y_ARCADE + y, zm + u) for u, y in arc], 0.48, 0.60, "carving", ref_normal=(1, 0, 0))
                yield "ashlar", block(sx * CROSS_H - 0.32, sx * CROSS_H + 0.32, Y_ARCADE + 2.4, Y_TRIF, za + 0.4, zb - 0.4)
                yield from gothic_lancet_window(
                    sx * (CROSS_H + 0.2), Y_TRIF + 0.2, zm, 4.4, 7.6, n_lancets=3, depth=0.38, axis="x",
                    n_transoms=2, glass_roles=("glass_blue", "glass_gold", "glass_red"),
                )
                yield "ashlar", block(sx * CROSS_H - 0.35, sx * CROSS_H + 0.35, 21.8, Y_ROOF_EAVE + 0.2, za + 0.4, zb - 0.4)
                # Side aisle vault, outer wall triple lancets, stepped buttress & lean-to lead roof
                xa_a, xb_a = (CROSS_H, AISLE_X) if sx > 0 else (-AISLE_X, -CROSS_H)
                yield from quadripartite_vault(
                    xa_a, xb_a, za, zb, Y_ARCADE, 13.0,
                    role_rib="rib", role_web="vault", role_boss="carving",
                    n_seg=5, n_courses=3, rib_w=0.18, rib_h=0.22, web_t=0.14,
                    include_transverse=(True, True), include_ridge=False,
                )
                ox = sx * AISLE_X
                yield "buttress", block(ox - 0.65, ox + 0.65, Y_FLOOR, 14.2, zp - 0.55, zp + 0.55)
                yield "ashlar", block(ox - 0.35, ox + 0.35, Y_FLOOR, 3.4, za + 0.45, zb - 0.45)
                yield "ashlar", block(ox - 0.35, ox + 0.35, 11.4, 13.8, za + 0.45, zb - 0.45)
                yield from gothic_lancet_window(
                    ox, 3.4, zm, 4.0, 8.0, n_lancets=3, depth=0.34, axis="x", n_transoms=2,
                    glass_roles=("glass_blue", "glass_gold", "glass_emerald"),
                )
                yield "lead", hexa(
                    (sx * (CROSS_H + 0.4), Y_TRIF + 0.4, za), (sx * (AISLE_X + 0.4), 13.2, za),
                    (sx * (CROSS_H + 0.4), Y_TRIF + 0.7, za), (sx * (AISLE_X + 0.4), 13.5, za),
                    (sx * (CROSS_H + 0.4), Y_TRIF + 0.4, zb), (sx * (AISLE_X + 0.4), 13.2, zb),
                    (sx * (CROSS_H + 0.4), Y_TRIF + 0.7, zb), (sx * (AISLE_X + 0.4), 13.5, zb),
                )

    # 2. ICONIC SALISBURY DOUBLE TRANSEPTS: Great West Transept (z=0, projecting to x=±22.0) & Eastern Choir Transept (z=+16.2, x=±17.2)!
    transept_specs = [
        (0.0, CROSS_H, 22.0, 3),         # Great Main Transept (3 bays each side!)
        (16.2, 4.6, 17.0, 2),            # Secondary Eastern Choir Transept (2 bays each side!)
    ]
    for z_tr, hw_tr, x_tip, n_tb in transept_specs:
        step_x = (x_tip - CROSS_H) / n_tb
        for sx in (-1.0, 1.0):
            for it in range(n_tb):
                xa = sx * (CROSS_H + it * step_x)
                xb = sx * (CROSS_H + (it + 1) * step_x)
                x0, x1 = min(xa, xb), max(xa, xb)
                xm = 0.5 * (x0 + x1)
                yield from quadripartite_vault(
                    x0, x1, z_tr - hw_tr, z_tr + hw_tr, Y_VAULT_SPR, Y_VAULT_CR,
                    role_rib="rib", role_web="vault", role_boss="gold",
                    n_seg=6, n_courses=4, rib_w=0.22, rib_h=0.26, web_t=0.16,
                    include_transverse=(True, True), include_ridge=False,
                )
                for sz in (-1.0, 1.0):
                    wz = z_tr + sz * hw_tr
                    yield "ashlar", block(x0 + 0.3, x1 - 0.3, Y_FLOOR, 13.6, wz - 0.35, wz + 0.35)
                    yield from gothic_lancet_window(
                        xm, 13.6, wz, step_x - 0.9, 8.2, n_lancets=3, depth=0.36, axis="z",
                        n_transoms=2, glass_roles=("glass_blue", "glass_gold", "glass_red"),
                    )
                    yield "ashlar", block(x0 + 0.3, x1 - 0.3, 21.8, Y_ROOF_EAVE + 0.2, wz - 0.35, wz + 0.35)
                    yield "buttress", block(xb - 0.55, xb + 0.55, Y_FLOOR, Y_ROOF_EAVE + 0.4, wz - 0.9, wz + 0.9)
                    yield from pinnacle(xb, wz + sz * 0.4, Y_ROOF_EAVE + 0.4, shaft_h=1.2, spire_h=2.4, width=0.68)
                    # Pitched lead transept roof
                    for jc in range(4):
                        t0, t1 = jc / 4.0, (jc + 1) / 4.0
                        za_r = z_tr + sz * (hw_tr + 0.55) * (1.0 - t0)
                        zb_r = z_tr + sz * (hw_tr + 0.55) * (1.0 - t1)
                        ya, yb = Y_ROOF_EAVE + t0 * (Y_ROOF_RIDGE - Y_ROOF_EAVE), Y_ROOF_EAVE + t1 * (Y_ROOF_RIDGE - Y_ROOF_EAVE)
                        yield "lead", hexa(
                            (x0, ya, za_r), (x1, ya, za_r),
                            (x0, ya + 0.22, za_r), (x1, ya + 0.22, za_r),
                            (x0, yb, zb_r), (x1, yb, zb_r),
                            (x0, yb + 0.22, zb_r), (x1, yb + 0.22, zb_r),
                        )
            # Transept Gable End Wall with Triple Graduated Early-English Lancets!
            xe = sx * x_tip
            yield "ashlar", block(xe - 0.4, xe + 0.4, Y_FLOOR, 5.2, z_tr - hw_tr - 0.3, z_tr + hw_tr + 0.3)
            yield from gothic_lancet_window(
                xe, 5.2, z_tr, 2.0 * hw_tr - 1.4, 15.8, n_lancets=3, depth=0.42, axis="x",
                n_transoms=4, glass_roles=("glass_blue", "glass_gold", "glass_red"),
            )
            yield "ashlar", block(xe - 0.4, xe + 0.4, 21.0, Y_ROOF_EAVE + 0.2, z_tr - hw_tr - 0.3, z_tr + hw_tr + 0.3)
            for j in range(5):
                t0, t1 = j / 5.0, (j + 1) / 5.0
                w0, w1 = (hw_tr + 0.3) * (1.0 - t0), max(0.22, (hw_tr + 0.3) * (1.0 - t1))
                ya, yb = Y_ROOF_EAVE + 0.2 + t0 * 7.8, Y_ROOF_EAVE + 0.2 + t1 * 7.8
                yield "ashlar", hexa(
                    (xe - 0.35, ya, z_tr - w0), (xe + 0.35, ya, z_tr - w0),
                    (xe - 0.35, yb, z_tr - w1), (xe + 0.35, yb, z_tr - w1),
                    (xe - 0.35, ya, z_tr + w0), (xe + 0.35, ya, z_tr + w0),
                    (xe - 0.35, yb, z_tr + w1), (xe + 0.35, yb, z_tr + w1),
                )

    # 3. West Screen Facade (z = -21.6) & Square East Lady Chapel End (z = +27.0) with Triple Lancets!
    for z_end in (-21.6, 27.0):
        yield "ashlar", block(-AISLE_X - 0.4, AISLE_X + 0.4, Y_FLOOR, 5.6, z_end - 0.4, z_end + 0.4)
        yield from gothic_lancet_window(
            0.0, 5.6, z_end, 9.2, 15.6, n_lancets=3, depth=0.44, axis="z", n_transoms=4,
            glass_roles=("glass_blue", "glass_gold", "glass_red"),
        )
        yield "ashlar", block(-CROSS_H - 0.4, CROSS_H + 0.4, 21.2, Y_ROOF_EAVE + 0.2, z_end - 0.4, z_end + 0.4)
        for sx in (-1.0, 1.0):
            yield "buttress", block(sx * (AISLE_X + 0.5) - 0.85, sx * (AISLE_X + 0.5) + 0.85, Y_FLOOR, 24.5, z_end - 0.85, z_end + 0.85)
            yield from pinnacle(sx * (AISLE_X + 0.5), z_end, 24.5, shaft_h=2.0, spire_h=4.2, width=1.15)
        for j in range(6):
            t0, t1 = j / 6.0, (j + 1) / 6.0
            w0, w1 = (CROSS_H + 0.4) * (1.0 - t0), max(0.22, (CROSS_H + 0.4) * (1.0 - t1))
            ya, yb = Y_ROOF_EAVE + 0.2 + t0 * 7.8, Y_ROOF_EAVE + 0.2 + t1 * 7.8
            yield "ashlar", hexa(
                (-w0, ya, z_end - 0.35), (w0, ya, z_end - 0.35),
                (-w1, yb, z_end - 0.35), (w1, yb, z_end - 0.35),
                (-w0, ya, z_end + 0.35), (w0, ya, z_end + 0.35),
                (-w1, yb, z_end + 0.35), (w1, yb, z_end + 0.35),
            )


def members():
    """Yield all watertight solid (role, trimesh.Trimesh) members of Salisbury Cathedral."""
    yield from _crossing_tower_and_needle_spire()
    yield from _early_english_double_transept_cathedral()
