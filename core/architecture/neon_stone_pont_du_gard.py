"""Pont du Gard Three-Tier Roman Aqueduct Bridge (Roman Gaul, c. 19 BCE).

Y-up, metres. Longitudinal aqueduct axis along X crossing the Gardon River gorge.
Three diminishing tiers of true radial stone voussoir arches (6 -> 11 -> 35),
rusticated ashlar piers with projecting scaffolding bosses and upstream cutwaters,
and covered limestone water specus channel at the crown.
"""
from math import cos, pi, sin, sqrt

import numpy as np

from .kigumi import _U, _V, _W
from .neon_stone_monuments import (
    block,
    hex_solid,
    prism_y,
    voussoir_arch,
)

TIER1_ARCH_COUNT = 6
TIER2_ARCH_COUNT = 11
TIER3_ARCH_COUNT = 35

# Authentic Tier-2 bay layout (11 arches):
# Index 0..1 on West limestone bank; 2..7 directly over the 6 Tier-1 arches (index 3 is the wide 24.4 m river arch!);
# Index 8..10 on East limestone bank!
PIER_W = 4.2
BAY_SPANS = (18.4, 18.4, 18.4, 24.4, 18.4, 18.4, 18.4, 18.4, 18.4, 18.4, 18.4)
TIER1_INDICES = (2, 3, 4, 5, 6, 7)  # 6 lower arches aligned directly beneath middle arches 2..7

TIER1_TOP_Y = 21.8
TIER2_TOP_Y = 41.2
TIER3_TOP_Y = 46.8
SPECUS_TOP_Y = 49.6


def _bay_layout():
    """Return list of (x_pier_left, x_arch_left, x_arch_right, span) for all 11 Tier-2 bays, centered at X=0."""
    total = sum(BAY_SPANS) + (len(BAY_SPANS) + 1) * PIER_W
    x = -0.5 * total
    bays = []
    for sp in BAY_SPANS:
        x_pl = x
        x_al = x + PIER_W
        x_ar = x_al + sp
        bays.append((x_pl, x_al, x_ar, sp))
        x = x_ar
    x_end = x + PIER_W
    return bays, x_end


def _coursed_pier(x0, x1, y0, y1, half_z, *, n_courses=8, bosses=True, cutwater=False):
    """Rusticated dressed-stone Roman pier built from coursed ashlar blocks + projecting scaffolding bosses."""
    dy = (y1 - y0) / n_courses
    xm = 0.5 * (x0 + x1)
    for c in range(n_courses):
        ya = y0 + c * dy
        yb = ya + dy
        # Running-bond staggered ashlar stone joints across both X and Z faces
        if c % 2 == 0:
            splits = [(x0, xm), (xm, x1)]
            z_splits = [(-half_z, 0.0), (0.0, half_z)]
        else:
            q1 = x0 + 0.30 * (x1 - x0)
            q2 = x0 + 0.70 * (x1 - x0)
            splits = [(x0, q1), (q1, q2), (q2, x1)]
            z_splits = [(-half_z, half_z)]
        for idx, (xa, xb) in enumerate(splits):
            for zidx, (za, zb) in enumerate(z_splits):
                role = 'limestone' if (c + idx + zidx) % 3 != 0 else 'limestone_warm'
                yield role, block(xa, xb, ya, yb, za, zb)

        # Authentic projecting Roman scaffolding / lifting bosses jutting from front & back faces!
        if bosses and c in (2, 5, n_courses - 2):
            bx_c = x0 + (0.32 if c % 2 == 0 else 0.68) * (x1 - x0)
            for sz in (-1, 1):
                zb0, zb1 = (half_z, half_z + 0.52) if sz > 0 else (-half_z - 0.52, -half_z)
                yield 'boss', block(bx_c - 0.34, bx_c + 0.34, ya + 0.18 * dy, yb - 0.18 * dy, zb0, zb1)

    # Triangular upstream cutwater (starling) on -Z river-facing side of Tier-1 piers!
    if cutwater:
        cw_h = min(10.0, (y1 - y0) * 0.85)
        n_cw = 6
        cdy = cw_h / n_cw
        for c in range(n_cw):
            ya = y0 + c * cdy
            yb = ya + cdy
            proj = 2.6 - 0.18 * c
            poly = [(x0, -half_z), (x1, -half_z), (xm, -half_z - proj)]
            yield 'limestone_dark' if c < 2 else 'limestone', prism_y(poly, ya, yb)
        # Sloped cutwater stone hood cap
        poly_cap = [(x0 - 0.12, -half_z + 0.1), (x1 + 0.12, -half_z + 0.1), (xm, -half_z - 1.55)]
        yield 'cornice', prism_y(poly_cap, y0 + cw_h, y0 + cw_h + 0.55)


def _spandrel_courses(x_al, x_ar, y_spring, y_top, r_out, half_z, *, n_courses=5, bosses=False):
    """Coursed ashlar spandrel masonry filling cleanly above the circular arch extrados up to y_top."""
    xc = 0.5 * (x_al + x_ar)
    dy = (y_top - y_spring) / n_courses
    for c in range(n_courses):
        ya = y_spring + c * dy
        yb = ya + dy
        # Compute horizontal clearance outside arch extrados circle (x - xc)^2 + (y - y_spring)^2 = r_out^2
        dy_arch = max(0.0, ya - y_spring)
        if dy_arch < r_out - 0.08:
            dx_arch = sqrt(max(0.0, r_out * r_out - dy_arch * dy_arch))
            # Left and right triangular spandrel pockets between pier line and arch extrados
            for side in (-1, 1):
                if side < 0:
                    xa, xb = x_al - 0.05, xc - dx_arch + 0.18
                else:
                    xa, xb = xc + dx_arch - 0.18, x_ar + 0.05
                if xb - xa > 0.25:
                    n_sub = max(1, int((xb - xa) / 2.2))
                    sub_w = (xb - xa) / n_sub
                    for s_i in range(n_sub):
                        role = 'limestone_warm' if (c + s_i) % 2 == 0 else 'limestone'
                        yield role, block(xa + s_i * sub_w, xa + (s_i + 1) * sub_w, ya, yb, -half_z, half_z)
                    # Projecting Roman centering scaffolding boss on arch haunch spandrel
                    if bosses and c == 1 and (xb - xa) > 1.2:
                        bx = 0.5 * (xa + xb)
                        for sz in (-1, 1):
                            zb0, zb1 = (half_z, half_z + 0.48) if sz > 0 else (-half_z - 0.48, -half_z)
                            yield 'boss', block(bx - 0.30, bx + 0.30, ya + 0.2 * dy, yb - 0.2 * dy, zb0, zb1)
        else:
            # Continuous horizontal spandrel crown course above the arch keystone
            n_bl = max(2, int((x_ar - x_al) / 4.2))
            bw = (x_ar - x_al) / n_bl
            for k in range(n_bl):
                role = 'limestone' if (c + k) % 2 == 0 else 'limestone_warm'
                yield role, block(x_al + k * bw, x_al + (k + 1) * bw, ya, yb, -half_z, half_z)


def _tier1_lower_arcade(bays):
    """Tier 1: 6 colossal dry-laid Roman semicircular arches (including 24.4 m river arch) & cutwater piers."""
    hz = 3.18  # 6.36 m wide lower tier
    t1_bays = [bays[i] for i in TIER1_INDICES]

    # 7 colossal lower piers (indices 0..6 around the 6 Tier-1 arches)
    pier_xs = [(b[0], b[1]) for b in t1_bays] + [(t1_bays[-1][2], t1_bays[-1][2] + PIER_W)]
    for idx, (x0, x1) in enumerate(pier_xs):
        # River channel passes through arch 1 (between pier 1 and pier 2), so piers 1..4 get cutwaters!
        has_cw = idx in (1, 2, 3, 4)
        # Springing height is 9.0 m on the wide river arch, 10.6 m on standard flanking arches
        y_base = -1.6 if has_cw else 0.0
        yield from _coursed_pier(x0, x1, y_base, 11.2, hz, n_courses=10, bosses=True, cutwater=has_cw)
        # Molded Roman impost cornice ledge (supported timber arch centering frames!)
        yield 'cornice', block(x0 - 0.38, x1 + 0.38, 10.7, 11.35, -hz - 0.35, hz + 0.35)
        # Upper pier spandrel strip rising cleanly to Tier-1 cornice (y = 11.35..21.1)
        yield from _coursed_pier(x0, x1, 11.35, TIER1_TOP_Y - 0.7, hz, n_courses=6, bosses=True, cutwater=False)

    # 6 colossal lower arches: each built from 3 INDEPENDENT PARALLEL RINGS of radial stone voussoirs!
    for b_idx, (x_pl, x_al, x_ar, sp) in enumerate(t1_bays):
        xc = 0.5 * (x_al + x_ar)
        r_in = 0.5 * sp
        r_out = r_in + (1.65 if sp > 20.0 else 1.50)
        # Adjust springing height so all 6 arch crowns meet gracefully below y = 21.1!
        y_sp = (TIER1_TOP_Y - 1.35) - r_out
        n_v = 21 if sp > 20.0 else 17
        ring_d = (2.0 * hz) / 3.0 - 0.03
        for ring_i in range(3):
            zc = -hz + (ring_i + 0.5) * (2.0 * hz / 3.0)
            yield from voussoir_arch(
                xc, y_sp, zc, r_in, r_out, ring_d, n_v,
                axis='z', role='voussoir', keystone_role='cornice', keystone_boost=0.14
            )
        # Projecting Roman scaffolding bosses directly on the arch intrados/ring faces!
        for ang_deg in (38.0, 142.0):
            ang = ang_deg * pi / 180.0
            bx = xc + (r_in + 0.75) * cos(ang)
            by = y_sp + (r_in + 0.75) * sin(ang)
            for sz in (-1, 1):
                zb0, zb1 = (hz, hz + 0.52) if sz > 0 else (-hz - 0.52, -hz)
                yield 'boss', block(bx - 0.35, bx + 0.35, by - 0.28, by + 0.28, zb0, zb1)
        # Coursed ashlar spandrel masonry above each lower arch
        yield from _spandrel_courses(x_al, x_ar, y_sp, TIER1_TOP_Y - 0.7, r_out, hz, n_courses=6, bosses=True)

    # Continuous projecting molded Tier-1 walkway cornice deck (y = 21.1..21.8)
    x_left = t1_bays[0][0] - 0.4
    x_right = t1_bays[-1][2] + PIER_W + 0.4
    n_c = 26
    dx = (x_right - x_left) / n_c
    for k in range(n_c):
        yield 'cornice', block(x_left + k * dx, x_left + (k + 1) * dx,
                               TIER1_TOP_Y - 0.7, TIER1_TOP_Y, -hz - 0.52, hz + 0.52)


def _tier2_middle_arcade(bays, x_end):
    """Tier 2: 11 colossal semicircular Roman arches marching from gorge rim to gorge rim."""
    hz = 2.28  # 4.56 m wide middle tier (steps cleanly back from 6.36 m Tier 1!)
    y0 = TIER1_TOP_Y  # 21.8

    # 12 middle piers aligned coaxially over Tier-1 piers (plus outer cliff abutment piers grounded into bedrock!)
    pier_xs = [(b[0], b[1]) for b in bays] + [(bays[-1][2], x_end)]
    for idx, (x0, x1) in enumerate(pier_xs):
        # Outer cliff-bank piers extend all the way down into the limestone gorge bedrock (zero daylight gap!)
        y_foot = y0 if (2 <= idx <= 8) else 0.0
        n_c = 7 if (2 <= idx <= 8) else 14
        yield from _coursed_pier(x0 + 0.15, x1 - 0.15, y_foot, 31.2, hz, n_courses=n_c, bosses=True, cutwater=False)
        yield 'cornice', block(x0 - 0.22, x1 + 0.22, 30.7, 31.3, -hz - 0.32, hz + 0.32)
        yield from _coursed_pier(x0 + 0.15, x1 - 0.15, 31.3, TIER2_TOP_Y - 0.65, hz, n_courses=6, bosses=True, cutwater=False)

    # 11 middle arches: each built from 3 INDEPENDENT PARALLEL RINGS of radial dressed limestone voussoirs!
    for b_idx, (x_pl, x_al, x_ar, sp) in enumerate(bays):
        xc = 0.5 * (x_al + x_ar)
        r_in = 0.5 * sp + 0.15
        r_out = r_in + (1.42 if sp > 20.0 else 1.28)
        y_sp = (TIER2_TOP_Y - 1.2) - r_out
        n_v = 19 if sp > 20.0 else 15
        ring_d = (2.0 * hz) / 3.0 - 0.03
        for ring_i in range(3):
            zc = -hz + (ring_i + 0.5) * (2.0 * hz / 3.0)
            yield from voussoir_arch(
                xc, y_sp, zc, r_in, r_out, ring_d, n_v,
                axis='z', role='voussoir', keystone_role='cornice', keystone_boost=0.12
            )
        yield from _spandrel_courses(x_al - 0.15, x_ar + 0.15, y_sp, TIER2_TOP_Y - 0.65, r_out, hz, n_courses=5, bosses=True)

    # Projecting Tier-2 molded walkway cornice deck (y = 40.55..41.2)
    x_left = bays[0][0] - 0.5
    x_right = x_end + 0.5
    n_c = 42
    dx = (x_right - x_left) / n_c
    for k in range(n_c):
        yield 'cornice', block(x_left + k * dx, x_left + (k + 1) * dx,
                               TIER2_TOP_Y - 0.65, TIER2_TOP_Y, -hz - 0.45, hz + 0.45)


def _tier3_upper_arcade_and_specus(bays, x_end):
    """Tier 3: 35 rhythmic small radial-voussoir arches carrying the covered trapezoidal limestone water specus."""
    hz = 1.53  # 3.06 m wide upper aqueduct tier
    y0 = TIER2_TOP_Y  # 41.2
    x_start = bays[0][0] + 0.2
    x_stop = x_end - 0.2
    total_len = x_stop - x_start

    # Exact 35 rhythmic Roman upper aqueduct arches!
    n_arches = TIER3_ARCH_COUNT  # 35
    pitch = total_len / n_arches
    p_w = pitch * 0.34
    span = pitch - p_w
    r_in = 0.5 * span
    r_out = r_in + 0.68
    y_sp = y0 + 2.45

    # 36 coursed ashlar Tier-3 piers + impost blocks
    for i in range(n_arches + 1):
        px0 = x_start + i * pitch - (0.5 * p_w if 0 < i < n_arches else (p_w if i == n_arches else 0.0))
        px1 = px0 + p_w
        if i == 0:
            px0, px1 = x_start, x_start + p_w
        elif i == n_arches:
            px0, px1 = x_stop - p_w, x_stop
        yield 'limestone', block(px0, px1, y0, y0 + 1.15, -hz, hz)
        yield 'limestone_warm', block(px0, px1, y0 + 1.15, y_sp - 0.22, -hz, hz)
        yield 'cornice', block(px0 - 0.14, px1 + 0.14, y_sp - 0.22, y_sp + 0.12, -hz - 0.18, hz + 0.18)
        yield 'limestone', block(px0, px1, y_sp + 0.12, TIER3_TOP_Y, -hz, hz)

    # 35 true radial voussoir arches + spandrel blocks!
    for i in range(n_arches):
        ax0 = x_start + i * pitch + (p_w if i == 0 else 0.5 * p_w)
        ax1 = x_start + (i + 1) * pitch - (p_w if i == n_arches - 1 else 0.5 * p_w)
        xc = 0.5 * (ax0 + ax1)
        ri = 0.5 * (ax1 - ax0)
        ro = ri + 0.68
        yield from voussoir_arch(xc, y_sp, 0.0, ri, ro, 2.0 * hz, 9, axis='z', role='voussoir', keystone_role='cornice')
        yield from _spandrel_courses(ax0, ax1, y_sp, TIER3_TOP_Y, ro, hz, n_courses=2, bosses=False)

    # COVERED TRAPEZOIDAL LIMESTONE WATER SPECUS CHANNEL (y = 46.8..49.6 m)!
    # Hydraulic opus-signinum lined floor, sloping inner trapezoidal limestone cheek walls,
    # flowing turquoise aqueduct water, and 96 massive removable limestone capstone slabs!
    n_seg = 96
    seg_dx = total_len / n_seg
    y_bed = TIER3_TOP_Y + 0.42  # 47.22
    y_rim = SPECUS_TOP_Y - 0.48  # 49.12
    for k in range(n_seg):
        xa = x_start + k * seg_dx
        xb = xa + seg_dx
        # Channel floor slab (hydraulic mortar bed)
        yield 'specus_mortar', block(xa, xb, TIER3_TOP_Y, y_bed, -hz - 0.18, hz + 0.18)
        # Left & right trapezoidal limestone specus walls (wider at base, slightly beveled inward at channel floor)
        for sz in (-1, 1):
            z_in_bot = sz * 0.58
            z_in_top = sz * 0.72
            z_out = sz * (hz + 0.08)
            z_lo = z_in_bot + (z_in_top - z_in_bot) * _V
            za = np.minimum(z_lo, z_out)
            zb = np.maximum(z_lo, z_out)
            verts = np.column_stack((xa + (xb - xa) * _U, y_bed + (y_rim - y_bed) * _V, za + (zb - za) * _W))
            yield 'limestone_warm' if k % 2 == 0 else 'limestone', hex_solid(verts)
        # Cool flowing Roman aqueduct water inside the specus channel!
        yield 'water', block(xa, xb, y_bed, y_bed + 1.15, -0.58, 0.58)
        # Massive removable dressed limestone capstone slabs bridging the specus (leave 3 inspection slabs off
        # near x = -42 to reveal the hollow trapezoidal water channel & water stream inside!)
        if not (28 <= k <= 30):
            yield 'cornice', block(xa + 0.04, xb - 0.04, y_rim, SPECUS_TOP_Y, -hz - 0.34, hz + 0.34)


def _gardon_gorge_and_river(bays, x_end):
    """Stratified Provencal limestone Gardon river gorge banks and flowing river passing through the wide arch."""
    # Gardon River water surface flowing through the lower valley (between river arch piers)
    river_bay = bays[3]  # wide 24.4 m river arch!
    r_x0 = bays[2][1] - 2.0
    r_x1 = bays[5][2] + 4.0
    yield 'water', block(r_x0, r_x1, -2.0, 0.25, -26.0, 26.0)
    # Gravelly river shoal/bank beneath the dry eastern floodplain arches (bays 6..7)
    yield 'gorge_light', block(r_x1, bays[7][2] + 8.0, -2.0, 1.2, -26.0, 26.0)

    # Stratified limestone gorge cliffs rising on BOTH West (-X) and East (+X) banks up to Tier-2 abutment height!
    gorge_roles = ('gorge_a', 'gorge_b', 'gorge_light', 'gorge_a')
    # West limestone cliff bank (supporting Tier-2 bays 0..1, x = -142 .. bays[2][0])
    wx_lim = bays[2][0] + 1.2
    for layer in range(11):
        ya = -2.0 + layer * 2.25
        yb = ya + 2.25
        # Slope cleanly down toward the river valley edge!
        x_edge = wx_lim - layer * 2.4 + 1.1 * sin(layer * 0.9)
        for iz in range(5):
            za = -26.0 + iz * 10.4
            zb = za + 10.4
            z_jig = 1.4 * cos(layer * 0.7 + iz)
            yield gorge_roles[(layer + iz) % len(gorge_roles)], block(
                bays[0][0] - 12.0, x_edge + z_jig, ya, yb, za, zb
            )

    # East limestone cliff bank (supporting Tier-2 bays 8..10, x = bays[8][0] .. x_end + 12)
    ex_lim = bays[8][0] - 1.2
    for layer in range(11):
        ya = -2.0 + layer * 2.25
        yb = ya + 2.25
        x_edge = ex_lim + layer * 2.5 - 1.1 * sin(layer * 0.85)
        for iz in range(5):
            za = -26.0 + iz * 10.4
            zb = za + 10.4
            z_jig = 1.4 * sin(layer * 0.65 + iz)
            yield gorge_roles[(layer + iz + 1) % len(gorge_roles)], block(
                x_edge + z_jig, x_end + 12.0, ya, yb, za, zb
            )


def members():
    """Yield watertight (role, Trimesh) dressed-limestone masonry members of Pont du Gard."""
    bays, x_end = _bay_layout()
    yield from _gardon_gorge_and_river(bays, x_end)
    yield from _tier1_lower_arcade(bays)
    yield from _tier2_middle_arcade(bays, x_end)
    yield from _tier3_upper_arcade_and_specus(bays, x_end)
