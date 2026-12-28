"""King's College Perpendicular Fan-Vaulted Chapel (Cambridge, 1446-1515).

Twelve tall buttressed Perpendicular Gothic bays with low chantry side-chapels,
four soaring octagonal corner turrets with ogee cupolas, monumental 5-light and
9-light stained-glass bays, full carved inverted-conoid fan-vaulted ceiling with
concentric tracery rings and central Tudor Rose pendant bosses, Henrician carved
oak rood screen & gilded-pipe Great Organ loft, choir stalls, and pierced Tudor
crenellated parapet.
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
    rib_chain,
    strut,
)

# Primary dimensions (metres, Y-up, Z longitudinal across 12 bays)
N_BAYS = 12
BAY_L = 6.4
HALF_L = 0.5 * BAY_L
TOTAL_L = N_BAYS * BAY_L  # 76.8 m
Z_START = -0.5 * TOTAL_L  # -38.4 m
PIER_ZS = [Z_START + k * BAY_L for k in range(N_BAYS + 1)]
HALF_W = 6.1              # 12.2 m clear interior vault span
Y_FLOOR = 0.8
Y_SILL = 6.8
Y_SPRING = 17.6
Y_CROWN = 24.2
Y_EAVE = 26.8
Y_PARAPET = 29.2
Y_TURRET_TOP = 44.2


def _fan_conoid_ry(r):
    """Concave four-centered Tudor fan-conoid height y(r) for radial distance r in [0.3, HALF_W]."""
    r_min = 0.30
    u = min(max((r - r_min) / (HALF_W - r_min), 0.0), 1.0)
    # Smooth concave circular quadrant: vertical tangent at u=0, horizontal at u=1
    s = sqrt(max(0.0, 2.0 * u - u * u))
    return Y_SPRING + (Y_CROWN - Y_SPRING) * s


def _podium_and_floor():
    """Stepped Cambridge limestone plinth and black-and-white marble checkered chapel pavement."""
    yield "plinth", block(-HALF_W - 5.2, HALF_W + 5.2, 0.0, 0.40, Z_START - 2.6, -Z_START + 2.6)
    yield "plinth", block(-HALF_W - 4.7, HALF_W + 4.7, 0.40, Y_FLOOR, Z_START - 2.1, -Z_START + 2.1)

    # Checkered marble pavement across all 12 bays
    nx = 6
    dx = (2.0 * HALF_W) / nx
    for ib in range(N_BAYS):
        z0 = PIER_ZS[ib]
        for iz in range(2):
            za = z0 + iz * HALF_L
            zb = za + HALF_L
            for ix in range(nx):
                role = "floor_light" if (ix + ib * 2 + iz) % 2 == 0 else "floor_dark"
                yield role, block(-HALF_W + ix * dx, -HALF_W + (ix + 1) * dx, Y_FLOOR, Y_FLOOR + 0.14, za, zb)

    # Raised sanctuary marble steps & high altar reredos at East end (bay 11, z = 32..38.4)
    for s in range(4):
        y0 = Y_FLOOR + 0.14 + s * 0.22
        yield "marble_white", block(-HALF_W + 0.3, HALF_W - 0.3, y0, y0 + 0.22, 31.8 + s * 0.75, 38.2)
    ay = Y_FLOOR + 1.02
    yield "oak", block(-2.8, 2.8, ay, ay + 1.25, 35.8, 37.1)
    yield "gold", block(-2.9, 2.9, ay + 1.22, ay + 1.38, 35.7, 37.2)
    # Carved oak sanctuary reredos below the Great East Window
    yield "oak", block(-4.4, 4.4, ay, Y_SILL - 0.1, 37.4, 38.1)
    yield "gold", block(-2.2, 2.2, ay + 1.6, Y_SILL - 0.5, 37.25, 37.45)


def _corner_turrets():
    """Four iconic octagonal corner turrets rising to 44.2 m with pierced lanterns & ogee cupolas."""
    for sx in (-1.0, 1.0):
        for sz in (-1.0, 1.0):
            tx = sx * (HALF_W + 1.45)
            tz = sz * (0.5 * TOTAL_L + 0.95)
            # Moulded base & tall octagonal panelled masonry shaft with horizontal Tudor string courses
            yield "buttress", frustum(2.35, 2.25, Y_FLOOR, 4.2, tx, tz, sections=8, phase=pi / 8.0)
            yield "limestone", frustum(2.12, 2.04, 4.2, Y_EAVE + 1.4, tx, tz, sections=8, phase=pi / 8.0)
            for sy in (9.2, 16.5, 23.0, Y_EAVE + 1.2):
                yield "carving", frustum(2.26, 2.24, sy, sy + 0.42, tx, tz, sections=8, phase=pi / 8.0)
            # 8 slender corner angle shafts on the upper turret drum
            y_lan0 = Y_EAVE + 1.6
            y_lan1 = y_lan0 + 6.4
            for k in range(8):
                a = k * tau / 8.0 + pi / 8.0
                yield "shaft", cylinder(0.20, y_lan0, y_lan1, tx + 1.85 * cos(a), tz + 1.85 * sin(a), sections=8)
                # Pierced Perpendicular lantern mullion between corner shafts
                am = a + pi / 8.0
                yield "tracery", cylinder(0.09, y_lan0 + 0.4, y_lan1 - 0.4, tx + 1.72 * cos(am), tz + 1.72 * sin(am), sections=6)
                yield "glass_blue" if k % 2 == 0 else "glass_gold", block(
                    tx + 1.55 * cos(am) - 0.14, tx + 1.55 * cos(am) + 0.14,
                    y_lan0 + 0.6, y_lan1 - 0.7,
                    tz + 1.55 * sin(am) - 0.14, tz + 1.55 * sin(am) + 0.14,
                )
            # Crown parapet & 8 miniature turret corner pinnacles
            yield "carving", frustum(2.15, 2.22, y_lan1 - 0.25, y_lan1 + 0.55, tx, tz, sections=8, phase=pi / 8.0)
            for k in range(8):
                a = k * tau / 8.0 + pi / 8.0
                yield "carving", frustum(0.24, 0.05, y_lan1 + 0.55, y_lan1 + 2.4, tx + 1.92 * cos(a), tz + 1.92 * sin(a), sections=6)
            # Iconic Tudor ribbed ogee cupola dome!
            y_og0 = y_lan1 + 0.45
            y_og1 = y_og0 + 6.6
            # S-curve ogee profile in 6 stacked octagonal frustums
            og_profile = [(0.0, 1.82), (0.20, 1.92), (0.42, 1.68), (0.64, 1.12), (0.84, 0.56), (1.0, 0.16)]
            for j in range(len(og_profile) - 1):
                t0, r0 = og_profile[j]
                t1, r1 = og_profile[j + 1]
                ya = y_og0 + t0 * (y_og1 - y_og0)
                yb = y_og0 + t1 * (y_og1 - y_og0)
                yield "limestone" if j % 2 == 0 else "carving", frustum(r0, r1, ya, yb, tx, tz, sections=8, phase=pi / 8.0)
            # Gilt Tudor crown & weathervane finial
            yield "gold", frustum(0.32, 0.08, y_og1 - 0.05, y_og1 + 1.45, tx, tz, sections=8)
            yield "gold", cylinder(0.06, y_og1 + 1.2, y_og1 + 2.8, tx, tz, sections=8)
            yield "gold", block(tx - 0.55, tx + 0.55, y_og1 + 1.9, y_og1 + 2.35, tz - 0.05, tz + 0.05)


def _walls_buttresses_and_windows():
    """Twelve buttressed Perpendicular bays, low vaulted side-chapels, 5-light windows, Great East/West windows."""
    # Deep stepped side buttresses, interior wall responds, and soaring pinnacles at all 13 pier lines
    for k, z in enumerate(PIER_ZS):
        for sx in (-1.0, 1.0):
            # Interior clustered Perpendicular wall respond carrying the fan conoid springer!
            yield from clustered_pier(
                sx * (HALF_W - 0.12),
                z,
                Y_FLOOR + 0.14,
                Y_SPRING,
                r_core=0.34,
                n_shafts=5,
                r_shaft=0.11,
                shaft_phase=pi if sx > 0 else 0.0,
                role_stone="limestone",
                role_shaft="shaft",
                role_cap="carving",
                annulet_ys=(Y_SILL, 12.2),
            )
            # Massive deep exterior buttresses (skip outer projection on end lines k=0, 12 which merge with turrets)
            if 0 < k < N_BAYS:
                bx0 = sx * (HALF_W + 0.15)
                for y0, y1, proj in (
                    (Y_FLOOR, 9.6, 4.35),
                    (9.6, 17.5, 3.15),
                    (17.5, 24.4, 2.25),
                    (24.4, Y_PARAPET - 0.2, 1.55),
                ):
                    bx1 = bx0 + sx * proj
                    xa, xb = min(bx0, bx1), max(bx0, bx1)
                    yield "buttress", block(xa, xb, y0, y1, z - 0.62, z + 0.62)
                    yield "carving", block(xa - 0.08, xb + 0.08, y1 - 0.24, y1 + 0.06, z - 0.70, z + 0.70)
                # Soaring crocketed Perpendicular buttress pinnacle above parapet
                px = sx * (HALF_W + 0.92)
                yield from pinnacle(px, z, Y_PARAPET - 0.2, shaft_h=2.5, spire_h=4.3, width=0.98)

    # 12 side bays: low chantry side-chapels + giant 5-light stained-glass Perpendicular windows + pierced parapet
    for ib in range(N_BAYS):
        z0, z1 = PIER_ZS[ib], PIER_ZS[ib + 1]
        zm = 0.5 * (z0 + z1)
        for sx in (-1.0, 1.0):
            wx = sx * (HALF_W + 0.35)
            # Lower dado wall with royal Tudor heraldic stone carving (y = 0.8 to 6.8)
            yield "ashlar", block(wx - 0.36, wx + 0.36, Y_FLOOR, Y_SILL, z0 + 0.55, z1 - 0.55)
            yield "carving", block(wx - 0.48, wx + 0.48, Y_SILL - 0.28, Y_SILL + 0.12, z0 + 0.45, z1 - 0.45)

            # Low Chantry Side-Chapel nestled between the deep buttresses (bays 1..10)
            if 1 <= ib <= N_BAYS - 2:
                cx_out = sx * (HALF_W + 4.05)
                xa_c, xb_c = min(wx, cx_out), max(wx, cx_out)
                # Chantry roof slab & battlement parapet
                yield "lead", block(xa_c, xb_c, 8.3, 8.75, z0 + 0.60, z1 - 0.60)
                # Outer chantry wall pierced by a 3-light Tudor window
                yield "ashlar", block(cx_out - 0.30, cx_out + 0.30, Y_FLOOR, 3.0, z0 + 0.58, z1 - 0.58)
                yield "ashlar", block(cx_out - 0.30, cx_out + 0.30, 7.6, 9.25, z0 + 0.58, z1 - 0.58)
                # Mini chantry battlements
                for mb in range(4):
                    mz = z0 + 1.0 + mb * 1.45
                    yield "carving", block(cx_out - 0.34, cx_out + 0.34, 9.25, 9.78, mz - 0.38, mz + 0.38)
                yield from gothic_lancet_window(
                    cx_out,
                    3.0,
                    zm,
                    4.2,
                    4.5,
                    n_lancets=3,
                    depth=0.28,
                    axis="x",
                    n_transoms=2,
                    glass_roles=("glass_blue", "glass_gold", "glass_red"),
                )

            # Monumental 5-light Perpendicular stained-glass window (y = 6.9 to 23.6 m!)
            yield from gothic_lancet_window(
                wx,
                Y_SILL + 0.12,
                zm,
                5.25,
                16.4,
                n_lancets=5,
                depth=0.44,
                axis="x",
                n_transoms=5,
                glass_roles=("glass_blue", "glass_red", "glass_gold", "glass_emerald", "glass_violet"),
            )
            # Upper spandrel masonry, moulded string course & pierced openwork Tudor crenellated parapet
            yield "ashlar", block(wx - 0.42, wx + 0.42, 23.3, Y_EAVE, z0 + 0.55, z1 - 0.55)
            yield "carving", block(wx - 0.60, wx + 0.60, Y_EAVE - 0.20, Y_EAVE + 0.28, z0 + 0.40, z1 - 0.40)
            # Pierced openwork Tudor parapet with 6 vertical tracery mullions & stepped battlements
            px_p = sx * (HALF_W + 0.55)
            for m in range(7):
                mz = z0 + 0.85 + m * 0.78
                yield "tracery", block(px_p - 0.12, px_p + 0.12, Y_EAVE + 0.28, Y_PARAPET - 0.32, mz - 0.08, mz + 0.08)
            yield "carving", block(px_p - 0.18, px_p + 0.18, Y_PARAPET - 0.36, Y_PARAPET - 0.08, z0 + 0.60, z1 - 0.60)
            # Crenellated merlons
            for mb in range(3):
                mz = z0 + 1.45 + mb * 1.75
                yield "carving", block(px_p - 0.16, px_p + 0.16, Y_PARAPET - 0.08, Y_PARAPET + 0.48, mz - 0.48, mz + 0.48)

    # Colossal Great East Window (z = +38.4) and Great West Window + Tudor Portal (z = -38.4)
    for is_east, z_end in ((True, -Z_START), (False, Z_START)):
        s_out = 1.0 if is_east else -1.0
        wz = z_end + s_out * 0.35
        if is_east:
            # Solid lower sanctuary wall behind high altar reredos
            yield "ashlar", block(-HALF_W - 0.4, HALF_W + 0.4, Y_FLOOR, Y_SILL, wz - 0.42, wz + 0.42)
        else:
            # Monumental Tudor West Portal flanked by masonry piers
            for sx in (-1.0, 1.0):
                xa, xb = (2.1, HALF_W + 0.4) if sx > 0 else (-HALF_W - 0.4, -2.1)
                yield "ashlar", block(xa, xb, Y_FLOOR, Y_SILL, wz - 0.45, wz + 0.45)
            # Tudor carved portal arch & heavy double oak doors
            arc = pointed_arch_points(4.2, 2.2, n_half=7)
            yield from rib_chain([(u, 4.4 + y, wz - 0.25) for u, y in arc], 0.34, 0.45, "carving", ref_normal=(0, 0, 1))
            yield "oak", block(-1.95, -0.08, Y_FLOOR, 4.5, wz - 0.10, wz + 0.15)
            yield "oak", block(0.08, 1.95, Y_FLOOR, 4.5, wz - 0.10, wz + 0.15)
            yield "ashlar", block(-2.2, 2.2, 5.8, Y_SILL, wz - 0.42, wz + 0.42)

        # Monumental 9-light Perpendicular Great Window!
        yield from gothic_lancet_window(
            0.0,
            Y_SILL + 0.15,
            wz,
            10.6,
            16.6,
            n_lancets=9,
            depth=0.52,
            axis="z",
            n_transoms=6,
            glass_roles=("glass_blue", "glass_red", "glass_gold", "glass_emerald", "glass_violet"),
        )
        # Upper gable spandrel & low-pitched Tudor gable parapet
        yield "ashlar", block(-HALF_W - 0.4, HALF_W + 0.4, 23.4, Y_EAVE + 0.4, wz - 0.45, wz + 0.45)
        yield "carving", block(-HALF_W - 0.5, HALF_W + 0.5, Y_EAVE + 0.2, Y_EAVE + 0.65, wz - 0.62, wz + 0.62)
        # Low Tudor gable coping & central finial cross
        g_pts = [(-HALF_W - 0.2, Y_EAVE + 0.6, wz), (0.0, Y_PARAPET + 2.2, wz), (HALF_W + 0.2, Y_EAVE + 0.6, wz)]
        yield from rib_chain(g_pts, 0.36, 0.55, "carving", ref_normal=(0, 0, 1))
        yield "carving", frustum(0.28, 0.06, Y_PARAPET + 2.1, Y_PARAPET + 3.8, 0.0, wz, sections=6)


def _fan_vault_ceiling():
    """Authentic Perpendicular carved conoid fan-vault ceiling with 26 half-conoids, transverse ribs & pendant bosses."""
    # 1. Heavy four-centered transverse Tudor ribs spanning 12.2 m across the chapel at each interior pier line
    for k, z in enumerate(PIER_ZS):
        if 0 < k < N_BAYS:
            pts = []
            for j in range(17):
                u = -1.0 + 2.0 * j / 16.0
                x = u * HALF_W
                r_dist = HALF_W - abs(x)
                y = _fan_conoid_ry(max(0.30, r_dist)) - 0.16
                pts.append((x, y, z))
            yield from rib_chain(pts, 0.38, 0.42, "rib", ref_normal=(0, 0, 1))

    # 2. 26 Inverted Carved Conoids springing from every wall respond (sx in (-1, 1), k = 0..12)
    r_steps = np.linspace(0.32, HALF_W, 7)
    for k, zk in enumerate(PIER_ZS):
        # End walls get quarter-conoids; interior piers get full half-conoids
        th0 = 0.0 if k == 0 else -0.5 * pi
        th1 = 0.0 if k == N_BAYS else 0.5 * pi
        n_fan = 5 if k in (0, N_BAYS) else 10
        thetas = np.linspace(th0, th1, n_fan + 1)

        for sx in (-1.0, 1.0):
            x_sp = sx * HALF_W

            def _conoid_r_limit(th):
                s = abs(sin(th))
                return min(HALF_W, HALF_L / s) if s > 1e-4 else HALF_W

            def _conoid_pt(r, th, dy=0.0):
                return (x_sp - sx * r * cos(th), _fan_conoid_ry(r) + dy, zk + r * sin(th))

            # Radial fan ribs fanning out from the pier capital!
            for idx_t, th in enumerate(thetas):
                r_lim = _conoid_r_limit(th)
                rs = [min(r, r_lim) for r in r_steps]
                # Deduplicate clipped tail
                clean_rs = [rs[0]]
                for rv in rs[1:]:
                    if rv > clean_rs[-1] + 0.06:
                        clean_rs.append(rv)
                if len(clean_rs) >= 2:
                    pts = [_conoid_pt(rv, th, dy=-0.04) for rv in clean_rs]
                    yield from rib_chain(pts, 0.14, 0.18, "rib")

            # 3 Concentric carved tracery ring arcs across the fan conoid (signature fan-vault motif!)
            for r_ring in (2.15, 3.95, 5.75):
                ring_pts = []
                for th in thetas:
                    r_lim = _conoid_r_limit(th)
                    if r_ring <= r_lim + 0.05:
                        ring_pts.append(_conoid_pt(min(r_ring, r_lim), th, dy=-0.03))
                    else:
                        if len(ring_pts) >= 2:
                            yield from rib_chain(ring_pts, 0.13, 0.16, "carving")
                        ring_pts = []
                if len(ring_pts) >= 2:
                    yield from rib_chain(ring_pts, 0.13, 0.16, "carving")

            # Concave coursed stone conoid shell panels behind the ribs
            for it in range(n_fan):
                ta, tb = thetas[it], thetas[it + 1]
                r_lim_a = _conoid_r_limit(ta)
                r_lim_b = _conoid_r_limit(tb)
                for ir in range(len(r_steps) - 1):
                    ra0, ra1 = min(r_steps[ir], r_lim_a), min(r_steps[ir + 1], r_lim_a)
                    rb0, rb1 = min(r_steps[ir], r_lim_b), min(r_steps[ir + 1], r_lim_b)
                    if max(ra1 - ra0, rb1 - rb0) < 0.08:
                        continue
                    # Avoid degenerate collapsed edge if one side hit clip
                    if ra1 <= ra0 + 0.03:
                        ra0 = max(0.32, ra1 - 0.12)
                    if rb1 <= rb0 + 0.03:
                        rb0 = max(0.32, rb1 - 0.12)
                    p00 = _conoid_pt(ra0, ta, dy=0.06)
                    p10 = _conoid_pt(ra1, ta, dy=0.06)
                    p01 = _conoid_pt(rb0, tb, dy=0.06)
                    p11 = _conoid_pt(rb1, tb, dy=0.06)
                    t_shell = 0.20
                    yield "vault", hexa(
                        p00, p10,
                        (p00[0], p00[1] + t_shell, p00[2]), (p10[0], p10[1] + t_shell, p10[2]),
                        p01, p11,
                        (p01[0], p01[1] + t_shell, p01[2]), (p11[0], p11[1] + t_shell, p11[2]),
                    )

    # 3. Central Bay Spandrel Lozenges, Concentric Carved Boss Rings & Hanging Tudor Rose Pendant Bosses!
    for ib in range(N_BAYS):
        zm = 0.5 * (PIER_ZS[ib] + PIER_ZS[ib + 1])
        # Horizontal spandrel masonry cap sealing the diamond between 4 conoid rims
        yield "vault", block(-1.65, 1.65, Y_CROWN + 0.04, Y_CROWN + 0.28, zm - 1.75, zm + 1.75)
        # Carved octagonal framing ring around the central spandrel
        ring_pts = [(1.15 * cos(j * tau / 8.0), Y_CROWN - 0.05, zm + 1.15 * sin(j * tau / 8.0)) for j in range(8)]
        yield from rib_chain(ring_pts, 0.18, 0.22, "carving", closed=True)
        # Iconic Hanging Carved Tudor Rose & Portcullis Pendant Boss (dropping proudly below Y_CROWN!)
        yield "carving", frustum(0.72, 0.92, Y_CROWN - 0.42, Y_CROWN + 0.08, 0.0, zm, sections=8, phase=pi / 8.0)
        yield "gold", frustum(0.28, 0.66, Y_CROWN - 0.88, Y_CROWN - 0.40, 0.0, zm, sections=8, phase=pi / 8.0)
        yield "gold", frustum(0.08, 0.26, Y_CROWN - 1.10, Y_CROWN - 0.86, 0.0, zm, sections=8)


def _rood_screen_organ_and_stalls():
    """Henrician carved oak Rood Screen, soaring Great Organ Case with gilded pipes, and Choir Stalls."""
    z_scr = -HALF_L  # Between bay 5 (Ante-Chapel) and bay 6 (Choir), at z = -3.2
    y_loft = 5.4
    # Lower carved oak rood screen bays with central arched choir passage
    for sx in (-1.0, 1.0):
        xa, xb = (1.65, HALF_W - 0.15) if sx > 0 else (-HALF_W + 0.15, -1.65)
        yield "oak", block(xa, xb, Y_FLOOR + 0.14, y_loft, z_scr - 1.35, z_scr + 1.35)
        # Panelled Renaissance pilasters on both faces of the rood screen
        for px in np.linspace(xa + 0.4, xb - 0.4, 4):
            for sz in (-1.40, 1.40):
                yield "carving", block(px - 0.10, px + 0.10, Y_FLOOR + 0.4, y_loft - 0.3, z_scr + sz - 0.06, z_scr + sz + 0.06)
    # Central vaulted choir entry arch through the rood screen
    yield "oak", block(-1.75, 1.75, y_loft - 0.9, y_loft, z_scr - 1.40, z_scr + 1.40)
    # Overhanging gallery loft floor & carved Renaissance balustrade
    yield "oak", block(-HALF_W + 0.1, HALF_W - 0.1, y_loft, y_loft + 0.42, z_scr - 1.85, z_scr + 1.85)
    for sz in (-1.78, 1.78):
        yield "oak", block(-HALF_W + 0.1, HALF_W - 0.1, y_loft + 0.42, y_loft + 1.52, z_scr + sz - 0.10, z_scr + sz + 0.10)
        yield "gold", block(-HALF_W + 0.1, HALF_W - 0.1, y_loft + 1.48, y_loft + 1.64, z_scr + sz - 0.14, z_scr + sz + 0.14)

    # Iconic Great Organ Case perched atop the Rood Screen Loft (y = 5.8 to 15.6 m!)
    y_org0 = y_loft + 0.42
    # Main dark oak organ case body & twin projecting pipe towers + central tallest tower
    yield "oak", block(-3.55, 3.55, y_org0, y_org0 + 2.4, z_scr - 1.15, z_scr + 1.15)
    for tx, tw, th in ((-2.9, 0.85, 8.2), (0.0, 1.05, 9.4), (2.9, 0.85, 8.2)):
        yield "oak", block(tx - tw, tx + tw, y_org0 + 2.2, y_org0 + th, z_scr - 1.25, z_scr + 1.25)
        yield "gold", block(tx - tw * 1.12, tx + tw * 1.12, y_org0 + th - 0.15, y_org0 + th + 0.35, z_scr - 1.38, z_scr + 1.38)
        # Crown trumpet finial atop each organ tower
        yield "gold", frustum(0.32, 0.08, y_org0 + th + 0.35, y_org0 + th + 1.55, tx, z_scr, sections=8)
        # Rank of gleaming gilded vertical organ pipes on both west & east facades!
        for sz in (-1.30, 1.30):
            for ip in range(5):
                px = tx - tw * 0.72 + ip * (1.44 * tw / 4.0)
                pipe_h = (th - 2.8) * (1.0 - 0.12 * abs(ip - 2))
                yield "gold", cylinder(0.085, y_org0 + 2.4, y_org0 + 2.4 + pipe_h, px, z_scr + sz, sections=8)
    # Intermediate lower organ pipe flats between towers
    for fx in (-1.55, 1.55):
        yield "oak", block(fx - 0.75, fx + 0.75, y_org0 + 2.2, y_org0 + 6.8, z_scr - 0.95, z_scr + 0.95)
        for sz in (-1.00, 1.00):
            for ip in range(5):
                px = fx - 0.52 + ip * 0.26
                yield "gold", cylinder(0.065, y_org0 + 2.5, y_org0 + 6.4, px, z_scr + sz, sections=6)

    # Carved dark oak Choir Stalls lining North & South walls of the Choir (bays 6..10, z = 0..31)
    for sx in (-1.0, 1.0):
        # Back panelled canopies & seating tiers
        x_wall = sx * (HALF_W - 0.35)
        x_bench = sx * (HALF_W - 1.85)
        xa, xb = min(x_wall, x_bench), max(x_wall, x_bench)
        for ib in range(6, 11):
            z0, z1 = PIER_ZS[ib] + 0.4, PIER_ZS[ib + 1] - 0.4
            yield "oak", block(xa, xb, Y_FLOOR + 0.14, Y_FLOOR + 1.15, z0, z1)
            yield "oak", block(x_wall - 0.25, x_wall + 0.25, Y_FLOOR + 1.15, Y_SILL - 0.35, z0, z1)
            # Overhanging carved stall canopy cornice
            yield "oak", block(xa, xb, Y_SILL - 0.55, Y_SILL - 0.22, z0, z1)
            for kp in range(4):
                pz = z0 + 0.7 + kp * 1.4
                yield "carving", cylinder(0.06, Y_FLOOR + 1.15, Y_SILL - 0.5, x_bench, pz, sections=6)


def _roof_and_trusses():
    """Low-pitched English Perpendicular lead roof and heavy oak king-post trusses above the fan vaults."""
    y_tie = Y_CROWN + 0.95
    y_ridge = Y_PARAPET + 0.65
    # Oak roof trusses at every pier & mid-bay line
    for z in np.linspace(Z_START + 1.6, -Z_START - 1.6, 23):
        yield "timber", block(-HALF_W, HALF_W, y_tie, y_tie + 0.32, z - 0.14, z + 0.14)
        yield "timber", block(-0.14, 0.14, y_tie + 0.28, y_ridge - 0.18, z - 0.14, z + 0.14)
        for sx in (-1.0, 1.0):
            yield from strut((sx * HALF_W, y_tie + 0.20, z), (0.0, y_ridge - 0.15, z), 0.20, 0.24, "timber")
    # Low-pitched lead-sheathed roof bays tucked cleanly behind the pierced parapet
    for ib in range(N_BAYS):
        z0, z1 = PIER_ZS[ib], PIER_ZS[ib + 1]
        for sx in (-1.0, 1.0):
            for ic in range(3):
                t0, t1 = ic / 3.0, (ic + 1) / 3.0
                xa = sx * (HALF_W + 0.3) * (1.0 - t0)
                xb = sx * (HALF_W + 0.3) * (1.0 - t1)
                ya = Y_EAVE + 0.15 + t0 * (y_ridge - Y_EAVE)
                yb = Y_EAVE + 0.15 + t1 * (y_ridge - Y_EAVE)
                yield "lead", hexa(
                    (xa, ya, z0), (xb, yb, z0),
                    (xa, ya + 0.22, z0), (xb, yb + 0.22, z0),
                    (xa, ya, z1), (xb, yb, z1),
                    (xa, ya + 0.22, z1), (xb, yb + 0.22, z1),
                )


def members():
    """Yield all watertight solid (role, trimesh.Trimesh) members of King's College Chapel."""
    yield from _podium_and_floor()
    yield from _corner_turrets()
    yield from _walls_buttresses_and_windows()
    yield from _fan_vault_ceiling()
    yield from _rood_screen_organ_and_stalls()
    yield from _roof_and_trusses()
