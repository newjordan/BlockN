"""Court of the Lions (Patio de los Leones) & Hall of the Two Sisters, Alhambra (Nasrid Granada, 1370-1391 CE).

Y-up, metres. Centered on the 12-Lion Alabaster Fountain (0, 0).
Longitudinal court axis along X with twin projecting Mocarabe Templete pavilions
at East (+X) and West (-X), 124 slender rhythmic Nasrid marble colonnettes
supporting pierced sebka stucco arcades, four axial marble water channels,
and the soaring 8-pointed star honeycomb muqarnas lantern dome over the
Hall of the Two Sisters (+Z) and Hall of the Abencerrajes (-Z).
"""
from math import cos, pi, sin, tau

import numpy as np

from .kigumi import _U, _V, _W
from .neon_stone_monuments import (
    block,
    cylinder_y,
    hex_solid,
    ring_wedge,
    rotate_y,
    voussoir_arch,
)

COURT_HX = 14.4    # 28.8 m long marble courtyard
COURT_HZ = 7.8     # 15.6 m wide marble courtyard
CLOISTER_D = 3.4   # perimeter cloister depth
ARCADE_H = 5.6
N_LIONS = 12
DOS_HERMANAS_CZ = 15.6


def _nasrid_colonnette(x, z, y0=0.0, h=3.25):
    """Slender white Macael marble Nasrid colonnette with attic base, collared neck & cubic carved capital."""
    yield 'marble', block(x - 0.17, x + 0.17, y0, y0 + 0.16, z - 0.17, z + 0.17)
    yield 'marble_bright', cylinder_y(0.11, y0 + 0.16, y0 + h - 0.52, x, z, sections=10)
    yield 'gold', cylinder_y(0.13, y0 + h - 0.56, y0 + h - 0.44, x, z, sections=10)
    yield 'stucco', cylinder_y(0.11, y0 + h - 0.44, y0 + h - 0.22, x, z, sections=8, r_top=0.17)
    yield 'stucco_light', block(x - 0.18, x + 0.18, y0 + h - 0.22, y0 + h, z - 0.18, z + 0.18)


def _sculpted_fountain_lion(ang, r_base=1.18, y0=0.12):
    """One of the 12 stylized white-marble Alhambra fountain lions radiating around the central alabaster basin."""
    def canonical():
        # Lion facing radially outward along +Z
        yield 'marble_bright', block(-0.22, 0.22, 0.44, 0.92, -0.45, 0.45)  # torso
        for sx in (-0.15, 0.15):
            for sz in (-0.32, 0.32):
                yield 'marble', block(sx - 0.07, sx + 0.07, 0.0, 0.48, sz - 0.07, sz + 0.07)  # 4 legs
        yield 'marble_bright', block(-0.20, 0.20, 0.68, 1.06, 0.35, 0.72)  # stylized carved lion head & mane
        yield 'water', block(-0.04, 0.04, 0.20, 0.76, 0.72, 0.88)          # water jet spouting from mouth!

    yield from rotate_y(canonical(), ang, shift=(r_base * sin(ang), y0, r_base * cos(ang)))


def _twelve_lion_fountain_and_channels():
    """Central 12-Lion Alabaster Fountain and Four Axial Marble Water Channels (Four Rivers of Paradise)."""
    # White Macael marble courtyard pavement slab grid (x = -18..+18, z = -11..+11)
    yield 'plinth', block(-26.0, 26.0, -1.2, -0.25, -24.0, 24.0)
    pxs = np.linspace(-COURT_HX - 4.0, COURT_HX + 4.0, 17)
    pzs = np.linspace(-COURT_HZ - 3.8, COURT_HZ + 3.8, 11)
    for ix in range(len(pxs) - 1):
        for iz in range(len(pzs) - 1):
            xm = 0.5 * (pxs[ix] + pxs[ix + 1])
            zm = 0.5 * (pzs[iz] + pzs[iz + 1])
            if abs(xm) < 0.45 or abs(zm) < 0.45:
                continue  # leave crisp recessed marble water channels clear!
            yield 'marble_bright' if (ix + iz) % 2 == 0 else 'marble', block(
                float(pxs[ix]) + 0.02, float(pxs[ix + 1]) - 0.02, -0.25, 0.0,
                float(pzs[iz]) + 0.02, float(pzs[iz + 1]) - 0.02,
            )

    # Four Axial Recessed Marble Water Channels radiating along +X, -X, +Z, -Z into the 4 palace halls!
    yield 'marble', block(-COURT_HX - 6.0, COURT_HX + 6.0, -0.25, -0.08, -0.45, 0.45)
    yield 'water', block(-COURT_HX - 5.8, COURT_HX + 5.8, -0.08, 0.02, -0.32, 0.32)
    yield 'marble', block(-0.45, 0.45, -0.25, -0.08, -COURT_HZ - 9.0, COURT_HZ + 9.0)
    yield 'water', block(-0.32, 0.32, -0.08, 0.02, -COURT_HZ - 8.8, COURT_HZ + 8.8)

    # Circular marble drainage ring surrounding the 12 lions (r = 2.05 m)
    for i in range(24):
        a0, a1 = i * tau / 24, (i + 1) * tau / 24
        yield 'marble_bright', ring_wedge(1.95, 2.25, 0.0, 0.22, a0, a1)
        yield 'water', ring_wedge(0.25, 1.95, -0.04, 0.08, a0, a1)

    # TWELVE SCULPTED MARBLE LIONS supporting the 12-sided carved Alabaster Fountain Basin!
    for k in range(N_LIONS):
        yield from _sculpted_fountain_lion(k * tau / N_LIONS, r_base=1.12, y0=0.08)
    # Central pedestal & 12-sided carved alabaster water bowl (y = 1.05..2.05 m)
    yield 'marble', cylinder_y(0.55, 0.08, 1.15, 0.0, 0.0, sections=12)
    yield 'marble_bright', cylinder_y(1.25, 1.15, 1.55, 0.0, 0.0, sections=12, r_top=1.68)
    yield 'marble_bright', cylinder_y(1.68, 1.55, 1.88, 0.0, 0.0, sections=12, r_top=1.62)
    yield 'water', cylinder_y(1.48, 1.75, 1.90, 0.0, 0.0, sections=12)
    yield 'marble_bright', cylinder_y(0.32, 1.88, 2.45, 0.0, 0.0, sections=10, r_top=0.14)


def _cloister_arcade_and_templete_pavilions():
    """Rhythmic coupled/triple Nasrid marble colonnette cloisters, pierced sebka arcades & twin projecting pavilions!"""
    # 1. North (+Z) and South (-Z) Long Courtyard Arcades (x = -14.4..+14.4, z = ±7.8)
    # Authentic Alhambra syncopated rhythm: alternating wide bays & slender coupled-column bays!
    bay_xs = np.linspace(-COURT_HX, COURT_HX, 13)  # 12 bays along each long side (2.4 m pitch)
    for sz in (-1, 1):
        zc = sz * COURT_HZ
        z_wall = sz * (COURT_HZ + CLOISTER_D)
        for k, bx in enumerate(bay_xs):
            x = float(bx)
            # Coupled twin marble columns at alternating stations (classic Patio de los Leones syncopation!)
            if k in (2, 4, 6, 8, 10):
                yield from _nasrid_colonnette(x - 0.16, zc, 0.0, 3.25)
                yield from _nasrid_colonnette(x + 0.16, zc, 0.0, 3.25)
            else:
                yield from _nasrid_colonnette(x, zc, 0.0, 3.25)
            # Stilted scalloped Nasrid stucco arch + pierced sebka diamond-lattice spandrel panel above every bay!
            if k < len(bay_xs) - 1:
                xm = 0.5 * float(bay_xs[k] + bay_xs[k + 1])
                span_h = 0.5 * float(bay_xs[k + 1] - bay_xs[k]) - 0.18
                yield from voussoir_arch(xm, 3.45, zc, span_h - 0.25, span_h + 0.12, 0.36, 9, axis='z', role='stucco_light')
                # Pierced sebka diamond-lattice spandrel wall rising from arch haunch to wooden eave cornice (y=4.4..5.6)
                for s_i in range(5):
                    sx_p = xm - 0.84 + s_i * 0.42
                    for sy_i in range(2):
                        ya_s = 4.42 + sy_i * 0.52
                        yield 'sebka' if (k + s_i + sy_i) % 2 == 0 else 'stucco', block(
                            sx_p - 0.17, sx_p + 0.17, ya_s, ya_s + 0.46, zc - 0.16, zc + 0.16
                        )
        # Continuous carved cedarwood eave fascia & sloping Andalusi terracotta cloister roof!
        yield 'cedar', block(-COURT_HX - 0.4, COURT_HX + 0.4, 5.45, 5.85, zc - 0.35, zc + 0.35)
        # Terracotta cloister roof with rhythmic curved Andalusi barrel roof-tile courses (imbrices)!
        za_r, zb_r = (zc - 0.65, z_wall + 0.2) if sz > 0 else (z_wall - 0.2, zc + 0.65)
        y_cl = (5.75 + 1.55 * _W) if sz > 0 else (7.30 - 1.55 * _W)
        for k in range(36):
            xa = -COURT_HX + k * (2.0 * COURT_HX / 36)
            xb = xa + (2.0 * COURT_HX / 36)
            yield 'terracotta' if k % 2 == 0 else 'terracotta_warm', hex_solid(np.column_stack((
                xa + (xb - xa) * _U, y_cl + 0.34 * _V, za_r + (zb_r - za_r) * _W
            )))
        # Inner gallery back wall with polychrome azulejo tile dado & open central hall portal (|x| < 2.2)!
        za_w, zb_w = (z_wall, z_wall + 0.75) if sz > 0 else (z_wall - 0.75, z_wall)
        for side_x in (-1, 1):
            wx0, wx1 = (2.2, COURT_HX + CLOISTER_D) if side_x > 0 else (-COURT_HX - CLOISTER_D, -2.2)
            yield 'azulejo', block(wx0, wx1, 0.0, 1.55, za_w, zb_w)
            yield 'stucco', block(wx0, wx1, 1.55, 7.2, za_w, zb_w)
        yield 'stucco_light', block(-2.4, 2.4, 5.2, 7.2, za_w, zb_w)

    # 2. East (+X) and West (-X) End Cloisters + TWIN ICONIC PROJECTING TEMPLETE PAVILIONS!
    end_zs = np.linspace(-COURT_HZ, COURT_HZ, 7)  # 6 bays across each short side
    for sx in (-1, 1):
        xc = sx * COURT_HX
        x_wall = sx * (COURT_HX + CLOISTER_D)
        for k, bz in enumerate(end_zs):
            z = float(bz)
            yield from _nasrid_colonnette(xc, z, 0.0, 3.25)
            if k < len(end_zs) - 1:
                zm = 0.5 * float(end_zs[k] + end_zs[k + 1])
                sh = 0.5 * float(end_zs[k + 1] - end_zs[k]) - 0.16
                yield from voussoir_arch(xc, 3.45, zm, sh - 0.25, sh + 0.12, 0.36, 9, axis='x', role='stucco_light')
                yield 'sebka', block(xc - 0.16, xc + 0.16, 4.45, 5.45, zm - 0.9, zm + 0.9)
        yield 'cedar', block(xc - 0.35, xc + 0.35, 5.45, 5.85, -COURT_HZ - 0.4, COURT_HZ + 0.4)
        # End cloister terracotta roof & back palace wall (Hall of the Kings on +X, Hall of the Mocarabes on -X!)
        xa_r, xb_r = (xc - 0.6, x_wall + 0.2) if sx > 0 else (x_wall - 0.2, xc + 0.6)
        y_er = (5.75 + 1.55 * _U) if sx > 0 else (7.30 - 1.55 * _U)
        for k in range(6):
            za, zb = float(end_zs[k]), float(end_zs[k + 1])
            yield 'terracotta' if k % 2 == 0 else 'terracotta_warm', hex_solid(np.column_stack((
                xa_r + (xb_r - xa_r) * _U, y_er + 0.34 * _V, za + (zb - za) * _W
            )))
        xa_w, xb_w = (x_wall, x_wall + 0.85) if sx > 0 else (x_wall - 0.85, x_wall)
        yield 'azulejo', block(xa_w, xb_w, 0.0, 1.55, -COURT_HZ - CLOISTER_D, COURT_HZ + CLOISTER_D)
        yield 'stucco', block(xa_w, xb_w, 1.55, 7.6, -COURT_HZ - CLOISTER_D, COURT_HZ + CLOISTER_D)

        # PROJECTING TEMPLETE KIOSK PAVILION thrusting 4.4 m into the marble courtyard on East & West!
        tx_in = sx * (COURT_HX - 4.4)
        tx_out = xc
        # Triple-grouped corner marble columns & slender projecting arches on all 3 open faces!
        for sz_p in (-1, 1):
            pz = sz_p * 2.55
            # Iconic Alhambra TRIPLE corner marble column cluster!
            yield from _nasrid_colonnette(tx_in, pz, 0.0, 3.45)
            yield from _nasrid_colonnette(tx_in + sx * 0.26, pz, 0.0, 3.45)
            yield from _nasrid_colonnette(tx_in, pz - sz_p * 0.26, 0.0, 3.45)
            # Mid-span coupled columns
            yield from _nasrid_colonnette(0.5 * (tx_in + tx_out), pz, 0.0, 3.45)
            # Side pavilion arches
            yield from voussoir_arch(0.5 * (tx_in + tx_out) - sx * 1.05, 3.65, pz, 0.82, 1.15, 0.34, 7, axis='z', role='stucco_light')
            yield from voussoir_arch(0.5 * (tx_in + tx_out) + sx * 1.05, 3.65, pz, 0.82, 1.15, 0.34, 7, axis='z', role='stucco_light')
            yield 'sebka', block(min(tx_in, tx_out), max(tx_in, tx_out), 4.65, 6.25, pz - 0.16, pz + 0.16)
        # Front triple-arch screen of Templete pavilion facing the 12-Lion Fountain!
        yield from _nasrid_colonnette(tx_in, -1.05, 0.0, 3.45)
        yield from _nasrid_colonnette(tx_in, 1.05, 0.0, 3.45)
        yield from voussoir_arch(tx_in, 3.85, 0.0, 0.92, 1.32, 0.38, 7, axis='x', role='stucco_light')
        yield 'sebka', block(tx_in - 0.18, tx_in + 0.18, 4.75, 6.45, -2.65, 2.65)
        # Steep pyramidal Andalusi terracotta hip roof crowning each projecting Templete pavilion (y = 6.45..9.6)!
        tx_c = 0.5 * (tx_in + tx_out)
        for step in range(6):
            sc = 1.0 - step * 0.15
            ya = 6.45 + step * 0.48
            yield 'terracotta' if step % 2 == 0 else 'terracotta_warm', block(
                tx_c - 2.65 * sc, tx_c + 2.65 * sc, ya, ya + 0.48, -3.1 * sc, 3.1 * sc
            )
        yield 'gold', cylinder_y(0.18, 9.3, 10.6, tx_c, 0.0, sections=10, r_top=0.05)


def star_muqarnas_lantern_dome(cx, cz, y_base, half_w=4.4, rise=8.2):
    """World-famous Hall of the Two Sisters 8-pointed star honeycomb muqarnas dome & 16-window lantern!"""
    # 1. Square Hall Lower Walls (y = 0..y_base) with polychrome azulejo dado & ivory stucco arabesques
    # Leave axial portal opening toward courtyard (|x| < 2.2)!
    for side in range(4):
        def hwall(is_portal=(side == 2 if cz > 0 else side == 0)):
            if is_portal:
                yield 'azulejo', block(-half_w, -2.2, 0.0, 1.65, half_w, half_w + 0.9)
                yield 'azulejo', block(2.2, half_w, 0.0, 1.65, half_w, half_w + 0.9)
                yield 'stucco', block(-half_w, -2.2, 1.65, y_base, half_w, half_w + 0.9)
                yield 'stucco', block(2.2, half_w, 1.65, y_base, half_w, half_w + 0.9)
                yield 'stucco_light', block(-2.4, 2.4, 5.2, y_base, half_w, half_w + 0.9)
            else:
                yield 'azulejo', block(-half_w, half_w, 0.0, 1.65, half_w, half_w + 0.9)
                yield 'stucco', block(-half_w, half_w, 1.65, y_base, half_w, half_w + 0.9)
        yield from rotate_y(hwall(), side * 0.5 * pi, shift=(cx, 0.0, cz))

    # 2. Octagonal 16-Window Lantern Clerestory Drum (y = y_base..y_base + 3.2 m)
    y_d0 = y_base
    y_d1 = y_base + 3.2
    n_win = 16
    da = tau / n_win
    for i in range(n_win):
        a0, a1 = i * da, (i + 1) * da
        # Pierced lantern mullions between 16 arched clerestory windows!
        yield 'stucco_light', ring_wedge(half_w - 0.45, half_w + 0.45, y_d0, y_d1, a0, a0 + 0.36 * da, cx=cx, cz=cz)
        yield 'stucco', ring_wedge(half_w - 0.45, half_w + 0.45, y_d0, y_d0 + 0.55, a0, a1, cx=cx, cz=cz)
        yield 'stucco_light', ring_wedge(half_w - 0.45, half_w + 0.45, y_d1 - 0.65, y_d1, a0, a1, cx=cx, cz=cz)

    # 3. 8-POINTED STAR HONEYCOMB MUQARNAS CEILING VAULT (8 cascading radial star tiers, y = y_d1..y_d1 + rise)!
    n_tiers = 8
    dy = (rise - 3.2) / n_tiers
    for k in range(n_tiers):
        t0, t1 = k / float(n_tiers), (k + 1) / float(n_tiers)
        r0 = (half_w - 0.35) * (1.0 - 0.82 * (t0 ** 1.18))
        r1 = (half_w - 0.35) * (1.0 - 0.82 * (t1 ** 1.18))
        ya = y_d1 + k * dy
        yb = ya + dy
        n_pts = 24  # intricate 12-star / 24-facet Nasrid geometric muqarnas vault!
        dp = tau / n_pts
        phase = 0.5 * dp if k % 2 == 1 else 0.0
        for i in range(n_pts):
            a0 = i * dp + phase
            a1 = a0 + dp
            am = 0.5 * (a0 + a1)
            # Alternating 8-pointed star cusp depth (star tip vs valley!)
            star_push = 0.42 * (1.0 - 0.5 * t0) if (i % 2 == 0) else 0.0
            r_in0 = max(0.32, r0 - star_push)
            r_in1 = max(0.24, r1 - star_push * 0.85)
            r_out = max(r_in0 + 0.42, r0 + 0.35)
            aw_b, aw_t = 0.36 * dp, 0.48 * dp
            ang = am + (-aw_b + 2.0 * aw_b * _W) * (1.0 - _V) + (-aw_t + 2.0 * aw_t * _W) * _V
            r_in = r_in0 + (r_in1 - r_in0) * _V
            r = r_in + (r_out - r_in) * _U
            y = ya + (yb - ya) * _V
            role = 'muqarnas_ivory' if (k + i) % 3 == 0 else ('muqarnas_gold' if (k + i) % 3 == 1 else 'muqarnas_blue')
            yield role, hex_solid(np.column_stack((cx + r * np.cos(ang), y, cz + r * np.sin(ang))))
            # Delicate hanging stalactite prism pendant dropping below every star facet!
            if k > 0:
                pr = max(0.28, r_in0 + 0.12)
                paw = 0.18 * dp
                pa = am + (-paw + 2.0 * paw * _W) * (0.35 + 0.65 * _V)
                prad = (pr - 0.18 * (0.25 + 0.75 * _V)) + 0.24 * _U
                py = (ya - dy * 0.42) + (dy * 0.42) * _V
                yield 'muqarnas_gold' if i % 2 == 0 else 'muqarnas_ivory', hex_solid(
                    np.column_stack((cx + prad * np.cos(pa), py, cz + prad * np.sin(pa)))
                )

    # Exterior Andalusi terracotta pyramidal lantern roof shielding the delicate interior stucco muqarnas dome!
    y_roof0 = y_d1 + 0.4
    for step in range(7):
        sc = 1.0 - step * 0.12
        ya = y_roof0 + step * 0.82
        r_e = (half_w + 1.18) * sc
        for i in range(8):
            a0, a1 = i * tau / 8 + pi / 8, (i + 1) * tau / 8 + pi / 8
            yield 'terracotta' if step % 2 == 0 else 'terracotta_warm', ring_wedge(
                max(0.25, r_e - 0.72), r_e, ya, ya + 0.82, a0, a1, cx=cx, cz=cz
            )
    yield 'gold', cylinder_y(0.16, y_roof0 + 5.7, y_roof0 + 7.2, cx, cz, sections=8, r_top=0.05)


def members():
    """Yield watertight (role, Trimesh) marble, stucco, azulejo & terracotta members of Alhambra Court of the Lions."""
    yield from _twelve_lion_fountain_and_channels()
    yield from _cloister_arcade_and_templete_pavilions()
    # Hall of the Two Sisters (+Z) & Hall of the Abencerrajes (-Z) crowned by soaring star muqarnas lantern domes!
    yield from star_muqarnas_lantern_dome(0.0, DOS_HERMANAS_CZ, 7.2, half_w=4.4, rise=8.2)
    yield from star_muqarnas_lantern_dome(0.0, -DOS_HERMANAS_CZ, 7.2, half_w=4.4, rise=8.2)
    # Hall of the Kings (+X) & Hall of the Mocarabes (-X) vaulted pavilions completing the 4-hall palace court!
    yield from star_muqarnas_lantern_dome(COURT_HX + CLOISTER_D + 4.0, 0.0, 6.8, half_w=3.8, rise=6.8)
    yield from star_muqarnas_lantern_dome(-(COURT_HX + CLOISTER_D + 4.0), 0.0, 6.8, half_w=3.8, rise=6.8)
