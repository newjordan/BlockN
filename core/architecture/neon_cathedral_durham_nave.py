"""Durham Cathedral (1093-1133) — Anglo-Norman Ribbed Nave, Incised Spiral/Chevron Drum Piers & Hidden Quadrant Arches.

The birthplace of European ribbed vaulting and Romanesque monumental power:
  - **Colossal Alternating Incised Drum Piers**: massive 2.2 m-diameter
    cylindrical sandstone drums deeply carved in 3D with Durham's signature
    **helical spiral flutes**, **chevron zigzag bands**, and **lozenge diamond
    lattices**, alternating with compound clustered piers.
  - **Earliest Pointed Ribbed Stone Nave Vaults** (1093-1133) springing over a
    robust three-storey Anglo-Norman elevation (heavy semicircular chevron-
    moulded ground arcades, twin-arched Norman gallery triforium, and arched
    clerestory walkway).
  - **Hidden Proto-Flying Quadrant Arches**: Europe's earliest flying-buttress
    quadrant arches concealed inside the dark loft beneath the sloped aisle
    roofs (revealed cleanly in transverse section!).
  - Twin Norman West Bell Towers, western **Galilee Lady Chapel** overlooking
    the rocky Wear gorge, and towering central Perpendicular crossing tower.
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

# Primary dimensions (metres, Y-up; West Galilee & Twin Towers at z=-24..-18, 6-bay Nave z=-18..+12, Crossing Tower at z=+18)
BAY_ZS = (-18.0, -13.0, -8.0, -3.0, 2.0, 7.0, 12.0)
CROSS_Z = 18.0
HALF_N = 5.4         # 10.8 m clear nave vault span
AISLE_X = 10.8       # Outer aisle wall
Y_FLOOR = 0.8
Y_ARCADE = 8.4
Y_TRIF_TOP = 14.8
Y_VAULT_SPR = 16.0
Y_VAULT_CR = 22.8
Y_EAVE = 23.4
Y_RIDGE = 30.2
Y_WEST_TOWER = 44.5
Y_CROSS_TOWER = 62.0


def _incised_norman_drum_pier(x, z, y0, y1, r=1.06, pattern="spiral"):
    """Durham's world-famous colossal incised cylindrical drum pier (spiral, chevron, or lozenge 3D carving)!"""
    # Heavy square & stepped octagonal Norman plinth base
    yield "plinth", block(x - r * 1.32, x + r * 1.32, y0, y0 + 0.55, z - r * 1.32, z + r * 1.32)
    yield "travertine", frustum(r * 1.24, r * 1.06, y0 + 0.52, y0 + 1.10, x, z, sections=12)
    # Core sandstone drum cylinder
    y_sh0 = y0 + 1.05
    y_sh1 = y1 - 1.15
    yield "travertine", cylinder(r, y_sh0, y_sh1, x, z, sections=16)

    # BOLD 3D INCISED GEOMETRIC NORMAN CARVING WRAPPING THE DRUM!
    r_carve = r + 0.06
    if pattern == "spiral":
        # 8 bold helical spiral flutes twisting 180 degrees up the drum!
        for k in range(8):
            a_base = k * tau / 8.0
            pts = [
                (x + r_carve * cos(a_base + t * pi), y_sh0 + 0.2 + t * (y_sh1 - y_sh0 - 0.4), z + r_carve * sin(a_base + t * pi))
                for t in np.linspace(0.0, 1.0, 9)
            ]
            yield from rib_chain(pts, 0.14, 0.14, "carving")
    elif pattern == "chevron":
        # 4 stacked horizontal chevron zigzag rings marching up the drum!
        for lvl in range(4):
            yb = y_sh0 + 0.65 + lvl * ((y_sh1 - y_sh0 - 1.2) / 3.5)
            pts = []
            for j in range(16):
                a = j * tau / 16.0
                dy = 0.48 if j % 2 == 0 else -0.48
                pts.append((x + r_carve * cos(a), yb + dy, z + r_carve * sin(a)))
            yield from rib_chain(pts, 0.14, 0.15, "carving", closed=True)
    else:
        # Lozenge (double criss-cross diamond lattice!) wrapping the entire drum!
        for sgn in (-1.0, 1.0):
            for k in range(6):
                a_base = k * tau / 6.0
                pts = [
                    (x + r_carve * cos(a_base + sgn * t * pi * 0.85), y_sh0 + 0.2 + t * (y_sh1 - y_sh0 - 0.4), z + r_carve * sin(a_base + sgn * t * pi * 0.85))
                    for t in np.linspace(0.0, 1.0, 8)
                ]
                yield from rib_chain(pts, 0.12, 0.12, "carving")

    # Heavy Norman cushion capital & overhanging square chamfered abacus!
    yield "carving", frustum(r * 1.02, r * 1.38, y_sh1 - 0.05, y1 - 0.35, x, z, sections=12)
    yield "travertine", block(x - r * 1.32, x + r * 1.32, y1 - 0.38, y1 + 0.05, z - r * 1.32, z + r * 1.32)


def _norman_nave_and_proto_flyers():
    """6-bay alternating-pier Anglo-Norman nave, earliest pointed ribbed vaults & hidden quadrant proto-flyers!"""
    # Rocky Wear-gorge sandstone plinth & checkered flagstone nave floor
    yield "cliff", block(-AISLE_X - 4.5, AISLE_X + 4.5, 0.0, 0.40, -32.0, CROSS_Z + 10.0)
    yield "plinth", block(-AISLE_X - 2.6, AISLE_X + 2.6, 0.40, Y_FLOOR, -30.5, CROSS_Z + 8.5)
    for ix in range(10):
        for iz in range(16):
            role = "floor_light" if (ix + iz) % 2 == 0 else "floor_dark"
            yield role, block(-10.0 + ix * 2.0, -8.0 + ix * 2.0, Y_FLOOR, Y_FLOOR + 0.12, -18.0 + iz * 2.6, -15.4 + iz * 2.6)

    # Alternating Pier Rhythm along the 6-bay nave (compound pier -> incised drum -> compound -> incised drum...)!
    patterns = ("spiral", "chevron", "lozenge")
    for k, z in enumerate(BAY_ZS):
        is_drum = (k % 2 == 1)
        for sx in (-1.0, 1.0):
            if is_drum:
                pat = patterns[(k // 2) % len(patterns)]
                yield from _incised_norman_drum_pier(sx * HALF_N, z, Y_FLOOR + 0.12, Y_ARCADE, r=1.06, pattern=pat)
            else:
                # Massive Norman compound clustered pier carrying the main vaulting shafts all the way up!
                yield from clustered_pier(
                    sx * HALF_N, z, Y_FLOOR + 0.12, Y_ARCADE,
                    r_core=0.88, n_shafts=4, r_shaft=0.24,
                    role_stone="travertine", role_shaft="limestone", role_cap="carving",
                )
                yield from clustered_pier(
                    sx * (HALF_N - 0.15), z, Y_ARCADE, Y_VAULT_SPR,
                    r_core=0.34, n_shafts=3, r_shaft=0.12,
                    role_stone="travertine", role_shaft="carving", role_cap="carving",
                )
                # HIDDEN PROTO-FLYING QUADRANT ARCH tucked inside the dark gallery loft beneath the aisle roof!
                # (Durham's famous 1104 invention — revealed straight in our transverse section!)
                pts_q = [
                    (
                        sx * (AISLE_X - 0.4) + t * (sx * (HALF_N + 0.45) - sx * (AISLE_X - 0.4)),
                        11.6 + 5.6 * sin(0.5 * pi * t),
                        z,
                    )
                    for t in np.linspace(0.0, 1.0, 8)
                ]
                yield from rib_chain(pts_q, 0.72, 0.85, "carving", ref_normal=(0, 0, 1))

            # Heavy Norman exterior pilaster buttress along outer aisle wall
            yield "buttress", block(sx * (AISLE_X + 0.25) - 0.55, sx * (AISLE_X + 0.25) + 0.55, Y_FLOOR, 13.8, z - 0.65, z + 0.65)

    # 6 Vaulted Anglo-Norman Nave Bays: semicircular chevron arcade arches, twin-arched gallery, clerestory & ribbed vaults!
    for ib in range(len(BAY_ZS) - 1):
        za, zb = BAY_ZS[ib], BAY_ZS[ib + 1]
        zm = 0.5 * (za + zb)
        # Earliest Pointed Ribbed Stone Nave Vault (bold heavy Norman transverse & diagonal ribs!)
        yield from quadripartite_vault(
            -HALF_N, HALF_N, za, zb, Y_VAULT_SPR, Y_VAULT_CR,
            role_rib="carving", role_web="vault", role_boss="gold",
            n_seg=8, n_courses=5, rib_w=0.36, rib_h=0.42, web_t=0.22,
            include_transverse=(ib == 0, True), include_ridge=False,
        )
        for sx in (-1.0, 1.0):
            # Heavy Semicircular Norman Arcade Arch (alternating carved chevron voussoirs!)
            r_a = 0.5 * (zb - za)
            pts_a = [(sx * HALF_N, Y_ARCADE + r_a * sin(pi * j / 10.0), zm - r_a * cos(pi * j / 10.0)) for j in range(11)]
            for j in range(10):
                yield from strut(pts_a[j], pts_a[j + 1], 0.82, 0.92, "carving" if j % 2 == 0 else "travertine", ref_normal=(1, 0, 0))
            yield "travertine", block(sx * HALF_N - 0.42, sx * HALF_N + 0.42, Y_ARCADE + 2.1, Y_ARCADE + 3.2, za + 0.4, zb - 0.4)
            yield "carving", block(sx * HALF_N - 0.58, sx * HALF_N + 0.58, Y_ARCADE + 3.0, Y_ARCADE + 3.4, za + 0.3, zb - 0.3)

            # Norman Twin-Arched Gallery Triforium (y = 11.8..15.2) opening into the dark loft with hidden quadrant arches!
            yield "travertine", cylinder(0.24, Y_ARCADE + 3.4, Y_TRIF_TOP - 0.9, sx * HALF_N, zm, sections=8)
            for s_t in (-1.0, 1.0):
                zt = zm + s_t * 1.15
                pts_t = [(sx * HALF_N, Y_TRIF_TOP - 1.1 + 1.05 * sin(pi * j / 8.0), zt - 1.05 * cos(pi * j / 8.0)) for j in range(9)]
                yield from rib_chain(pts_t, 0.34, 0.48, "carving", ref_normal=(1, 0, 0))
            yield "travertine", block(sx * HALF_N - 0.42, sx * HALF_N + 0.42, Y_TRIF_TOP, Y_TRIF_TOP + 1.0, za + 0.4, zb - 0.4)

            # High Norman Round-Arched Clerestory Window (y = 16.0..21.8)
            wx = sx * (HALF_N + 0.25)
            yield "travertine", block(wx - 0.42, wx + 0.42, 15.8, 22.8, za + 0.4, zm - 1.15)
            yield "travertine", block(wx - 0.42, wx + 0.42, 15.8, 22.8, zm + 1.15, zb - 0.4)
            yield "travertine", block(wx - 0.42, wx + 0.42, 21.4, Y_EAVE + 0.3, zm - 1.2, zm + 1.2)
            yield "glass_gold" if ib % 2 == 0 else "glass_blue", block(wx - 0.12, wx + 0.12, 16.4, 21.4, zm - 1.12, zm + 1.12)

            # Side Aisle Ribbed Groin Vault + Outer Norman Round-Arched Window + Sloped Lead Roof concealing Quadrant Arches!
            xa_a, xb_a = (HALF_N, AISLE_X) if sx > 0 else (-AISLE_X, -HALF_N)
            yield from quadripartite_vault(
                xa_a, xb_a, za, zb, Y_ARCADE, 11.4,
                role_rib="carving", role_web="vault", role_boss="carving",
                n_seg=5, n_courses=3, rib_w=0.22, rib_h=0.26, web_t=0.16,
                include_transverse=(ib == 0, True), include_ridge=False,
            )
            ox = sx * AISLE_X
            yield "travertine", block(ox - 0.5, ox + 0.5, Y_FLOOR, 4.2, za + 0.5, zb - 0.5)
            yield "travertine", block(ox - 0.5, ox + 0.5, 4.2, 13.6, za + 0.5, zm - 1.1)
            yield "travertine", block(ox - 0.5, ox + 0.5, 4.2, 13.6, zm + 1.1, zb - 0.5)
            yield "travertine", block(ox - 0.5, ox + 0.5, 11.2, 13.6, zm - 1.1, zm + 1.1)
            yield "glass_blue" if ib % 2 == 0 else "glass_red", block(ox - 0.14, ox + 0.14, 4.4, 11.2, zm - 1.08, zm + 1.08)
            # Sloped lead aisle roof rising high over the hidden quadrant proto-flying arches!
            yield "lead", hexa(
                (sx * (HALF_N + 0.4), 17.6, za), (sx * (AISLE_X + 0.5), 13.4, za),
                (sx * (HALF_N + 0.4), 17.9, za), (sx * (AISLE_X + 0.5), 13.7, za),
                (sx * (HALF_N + 0.4), 17.6, zb), (sx * (AISLE_X + 0.5), 13.4, zb),
                (sx * (HALF_N + 0.4), 17.9, zb), (sx * (AISLE_X + 0.5), 13.7, zb),
            )
            # Pitched dark lead nave roof + oak roof trusses
            for jc in range(4):
                t0, t1 = jc / 4.0, (jc + 1) / 4.0
                xa, xb = sx * (HALF_N + 0.6) * (1.0 - t0), sx * (HALF_N + 0.6) * (1.0 - t1)
                ya, yb = Y_EAVE + t0 * (Y_RIDGE - Y_EAVE), Y_EAVE + t1 * (Y_RIDGE - Y_EAVE)
                yield "lead", hexa(
                    (xa, ya, za), (xb, yb, za),
                    (xa, ya + 0.24, za), (xb, yb + 0.24, za),
                    (xa, ya, zb), (xb, yb, zb),
                    (xa, ya + 0.24, zb), (xb, yb + 0.24, zb),
                )
        yield "timber", block(-HALF_N, HALF_N, Y_EAVE + 0.3, Y_EAVE + 0.58, zm - 0.14, zm + 0.14)


def _west_towers_galilee_and_crossing_tower():
    """Twin Norman West Towers, Western Galilee Chapel porch, and towering 62 m Central Crossing Lantern Tower!"""
    # 1. TWIN NORMAN WEST BELL TOWERS flanking the West Front (x = ±8.8, z = -20.8, y = 0.8..44.5 m)!
    zt = -20.8
    tw = 3.6
    for sx in (-1.0, 1.0):
        tx = sx * 9.0
        yield "travertine", block(tx - tw, tx + tw, Y_FLOOR, Y_WEST_TOWER, zt - tw, zt + tw)
        # Stacked Norman arcaded stringcourses & paired round-arched belfry windows
        for sy in (14.5, 23.5, 33.5, Y_WEST_TOWER - 0.6):
            yield "carving", block(tx - tw - 0.35, tx + tw + 0.35, sy, sy + 0.65, zt - tw - 0.35, zt + tw + 0.35)
        for y_w0, y_w1 in ((24.6, 32.2), (34.8, 42.6)):
            for fz in (zt - tw - 0.12, zt + tw + 0.12):
                for off in (-1.4, 1.4):
                    yield "slate", block(tx + off - 0.72, tx + off + 0.72, y_w0, y_w1, fz - 0.18, fz + 0.18)
            for fx in (tx - tw - 0.12, tx + tw + 0.12):
                for off in (-1.4, 1.4):
                    yield "slate", block(fx - 0.18, fx + 0.18, y_w0, y_w1, zt + off - 0.72, zt + off + 0.72)
        # 4 Corner Octagonal Pinnacles & Openwork Battlements atop each West Tower!
        for cx_s in (-1.0, 1.0):
            for cz_s in (-1.0, 1.0):
                yield from pinnacle(tx + cx_s * tw, zt + cz_s * tw, Y_WEST_TOWER, shaft_h=1.8, spire_h=4.0, width=1.15, role_stone="travertine", role_trim="carving")

    # Central West Gable Wall + Great West Perpendicular Window + Projecting Western Galilee Lady Chapel (z = -24..-30)!
    yield "travertine", block(-5.4, 5.4, Y_FLOOR, 9.6, -24.0, -23.0)
    yield from gothic_lancet_window(0.0, 9.6, -23.5, 9.2, 13.8, n_lancets=5, depth=0.45, axis="z", n_transoms=4, glass_roles=("glass_blue", "glass_gold", "glass_red"))
    yield "travertine", block(-5.4, 5.4, 23.4, Y_EAVE + 1.0, -24.0, -23.0)
    # West gable triangle closing the nave roof cleanly between the twin West Towers
    for k in range(6):
        t0, t1 = k / 6.0, (k + 1) / 6.0
        w0 = (HALF_N + 0.2) * (1.0 - t0)
        y0 = Y_EAVE + t0 * (Y_RIDGE - Y_EAVE)
        y1 = Y_EAVE + t1 * (Y_RIDGE - Y_EAVE)
        if w0 > 0.35:
            yield "travertine", block(-w0, w0, y0, y1 + 0.15, -24.0, -23.0)
    # Short lead nave roof connecting West Front gable (-23.6) to first nave bay (-18.0)
    for sx in (-1.0, 1.0):
        for jc in range(4):
            t0, t1 = jc / 4.0, (jc + 1) / 4.0
            xa, xb = sx * (HALF_N + 0.6) * (1.0 - t0), sx * (HALF_N + 0.6) * (1.0 - t1)
            ya, yb = Y_EAVE + t0 * (Y_RIDGE - Y_EAVE), Y_EAVE + t1 * (Y_RIDGE - Y_EAVE)
            yield "lead", hexa(
                (xa, ya, -23.6), (xb, yb, -23.6),
                (xa, ya + 0.24, -23.6), (xb, yb + 0.24, -23.6),
                (xa, ya, -18.0), (xb, yb, -18.0),
                (xa, ya + 0.24, -18.0), (xb, yb + 0.24, -18.0),
            )
    # Galilee Chapel projecting west over the cliff edge with slender Purbeck-shafted arcades!
    yield "travertine", block(-9.4, 9.4, Y_FLOOR, 8.8, -30.2, -24.0)
    yield "lead", block(-9.6, 9.6, 8.8, 9.5, -30.4, -23.8)
    for gx in (-6.0, -2.0, 2.0, 6.0):
        yield "glass_blue", block(gx - 1.1, gx + 1.1, 3.0, 7.6, -30.35, -30.05)

    # 2. TOWERING 62 m CENTRAL PERPENDICULAR CROSSING LANTERN TOWER at (0, CROSS_Z = +18.0)!
    cz = CROSS_Z
    chw = CROSS_H + 0.65  # 6.05 m half-width
    # Solid Anglo-Norman Crossing Arches, Transept Stubs & East Choir Bay grounding the 62 m Crossing Tower!
    for sx in (-1.0, 1.0):
        # North & South Transept bays (|x| = 5.4..13.4, z = 12.6..23.4) with round-arched Norman windows & pitched lead roofs
        x_in, x_out = sorted((sx * CROSS_H, sx * 13.4))
        yield "travertine", block(x_in, x_out, Y_FLOOR, Y_EAVE, cz - chw, cz - chw + 1.1)
        yield "travertine", block(x_in, x_out, Y_FLOOR, Y_EAVE, cz + chw - 1.1, cz + chw)
        # Transept end gable wall with Norman window triad
        tx_end = sx * 13.4
        yield "travertine", block(tx_end - 0.55, tx_end + 0.55, Y_FLOOR, 8.0, cz - chw, cz + chw)
        yield "travertine", block(tx_end - 0.55, tx_end + 0.55, 8.0, Y_EAVE, cz - chw, cz - 3.6)
        yield "travertine", block(tx_end - 0.55, tx_end + 0.55, 8.0, Y_EAVE, cz + 3.6, cz + chw)
        yield "travertine", block(tx_end - 0.55, tx_end + 0.55, 20.4, Y_EAVE + 0.6, cz - 3.7, cz + 3.7)
        yield from gothic_lancet_window(tx_end, 8.0, cz, 7.0, 12.6, n_lancets=3, depth=0.45, axis="x", n_transoms=3, glass_roles=("glass_blue", "glass_gold", "glass_red"))
        for k in range(5):
            t0, t1 = k / 5.0, (k + 1) / 5.0
            hw = chw * (1.0 - t0)
            y0, y1 = Y_EAVE + t0 * (Y_RIDGE - Y_EAVE), Y_EAVE + t1 * (Y_RIDGE - Y_EAVE)
            if hw > 0.35:
                yield "travertine", block(tx_end - 0.55, tx_end + 0.55, y0, y1 + 0.15, cz - hw, cz + hw)
        for sz in (-1.0, 1.0):
            for jc in range(4):
                t0, t1 = jc / 4.0, (jc + 1) / 4.0
                za, zb = cz + sz * (chw + 0.3) * (1.0 - t0), cz + sz * (chw + 0.3) * (1.0 - t1)
                ya, yb = Y_EAVE + t0 * (Y_RIDGE - Y_EAVE), Y_EAVE + t1 * (Y_RIDGE - Y_EAVE)
                yield "lead", hexa(
                    (x_in, ya, za), (x_in, yb, zb),
                    (x_in, ya + 0.24, za), (x_in, yb + 0.24, zb),
                    (x_out, ya, za), (x_out, yb, zb),
                    (x_out, ya + 0.24, za), (x_out, yb + 0.24, zb),
                )
        # Transept corner pilaster buttresses
        for sz in (-1.0, 1.0):
            yield "buttress", block(tx_end - 0.8, tx_end + 0.8, Y_FLOOR, Y_EAVE + 1.4, cz + sz * chw - 0.8, cz + sz * chw + 0.8)

    # Solid East Choir Bay stub (z = 23.4..26.5) closing the east side of the crossing!
    yield "travertine", block(-chw, chw, Y_FLOOR, Y_EAVE, cz + chw, cz + chw + 1.8)
    for gx in (-3.2, 0.0, 3.2):
        yield "glass_gold" if gx == 0.0 else "glass_blue", block(gx - 0.9, gx + 0.9, 9.0, 19.5, cz + chw + 1.65, cz + chw + 1.95)
    # 4 Colossal Crossing Piers & Arches carrying the 62 m central lantern tower
    for sx in (-1.0, 1.0):
        for sz in (-1.0, 1.0):
            yield from clustered_pier(
                sx * CROSS_H, cz + sz * CROSS_H, Y_FLOOR + 0.12, Y_EAVE + 1.0,
                r_core=1.15, n_shafts=8, r_shaft=0.22,
                role_stone="travertine", role_shaft="carving", role_cap="carving",
            )
            # 4 Stepped Octagonal Tower Corner Turrets rising to 64 m!
            tx, tz = sx * (chw + 0.45), cz + sz * (chw + 0.45)
            yield "buttress", frustum(1.45, 1.32, Y_EAVE, Y_CROSS_TOWER, tx, tz, sections=8, phase=pi / 8.0)
            yield from pinnacle(tx, tz, Y_CROSS_TOWER, shaft_h=2.0, spire_h=4.6, width=1.42, role_stone="travertine", role_trim="carving")
    # Heavy Norman crossing spandrels connecting the 4 crossing piers into the tower base (y = 18.5..24.4)
    yield "travertine", block(-chw, chw, 18.5, 24.4, cz - chw, cz - chw + 1.1)
    yield "travertine", block(-chw, chw, 18.5, 24.4, cz + chw - 1.1, cz + chw)
    yield "travertine", block(-chw, -chw + 1.1, 18.5, 24.4, cz - chw, cz + chw)
    yield "travertine", block(chw - 1.1, chw, 18.5, 24.4, cz - chw, cz + chw)
    # Two-stage Perpendicular Crossing Tower (Lower Lantern 24..44 m + Upper Belfry 44..62 m!)
    for face in range(4):
        ang = face * 0.5 * pi
        def _ct_face():
            for y0, y1 in ((24.0, 43.5), (43.5, Y_CROSS_TOWER)):
                yield "travertine", block(-chw, chw, y0, y0 + 2.4, chw - 0.65, chw + 0.35)
                yield "travertine", block(-chw, chw, y1 - 2.2, y1, chw - 0.65, chw + 0.35)
                yield "carving", block(-chw - 0.3, chw + 0.3, y1 - 0.6, y1 + 0.35, chw - 0.7, chw + 0.65)
                yield "buttress", block(-0.65, 0.65, y0 + 2.2, y1 - 2.0, chw - 0.65, chw + 0.45)
                for sx_w in (-2.7, 2.7):
                    yield from gothic_lancet_window(
                        sx_w, y0 + 2.4, chw - 0.1, 3.8, y1 - y0 - 4.6, n_lancets=2, depth=0.45, axis="z",
                        n_transoms=4, glass_roles=("glass_gold", "glass_blue") if y0 < 40 else ("slate", "oak"),
                    )
            # Pierced battlement parapet atop the 62 m central tower
            for km in range(5):
                mx = -4.2 + km * 2.1
                yield "carving", block(mx - 0.55, mx + 0.55, Y_CROSS_TOWER + 0.3, Y_CROSS_TOWER + 1.55, chw, chw + 0.38)
        for role, m in rot_y(_ct_face(), ang):
            m.vertices[:, 2] += cz
            yield role, m
    yield "lead", block(-chw, chw, Y_CROSS_TOWER - 0.5, Y_CROSS_TOWER + 0.1, cz - chw, cz + chw)


CROSS_H = HALF_N


def members():
    """Yield all watertight solid (role, trimesh.Trimesh) members of Durham Cathedral."""
    yield from _norman_nave_and_proto_flyers()
    yield from _west_towers_galilee_and_crossing_tower()
