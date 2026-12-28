"""Mont-Saint-Michel Fortified Granite Tidal Abbey Mount (La Merveille, Normandy, 11th-16th c.).

Y-up, metres. Centered on the granite island summit beneath the Abbey Church crossing.
Features the tidal Normandy bay flat & terraced granite crag, shoreline medieval fortified
ramparts with semicircular watchtowers and machicolations, terraced stone village houses
climbing the southern slope, the sheer 3-story Gothic 'La Merveille' north cliff block with
18 tall exterior buttresses, vaulted Knights' Hall and high Cloister, the cruciform Abbey
Church with Flamboyant Gothic flying-buttressed choir, and the soaring crossing spire
crowned by the gilded Archangel Saint Michael statue at y = 68 m.
"""
from math import cos, pi, sin, tau

import numpy as np

from .kigumi import _U, _V, _W
from .neon_stone_monuments import (
    block,
    cylinder_y,
    dome_course_block,
    hex_solid,
    pointed_voussoir_arch,
    ring_wedge,
)

ABBEY_Y = 26.0


def _tidal_crag_and_ramparts():
    """Tidal sandbar, sculpted granite island crag, medieval shoreline ramparts & climbing village terraces."""
    # Normandy tidal bay waters / wet tidal sandflats
    yield 'tidal_bay', cylinder_y(54.0, -1.8, 0.0, 0.0, 0.0, sections=36)

    # Multi-tiered organic sculpted Normandy granite island crag rising from y=0 to y=26 m!
    n_tiers = 16
    n_az = 40
    da = tau / n_az
    for t in range(n_tiers):
        f0, f1 = t / n_tiers, (t + 1) / n_tiers
        ya = f0 * ABBEY_Y
        yb = f1 * ABBEY_Y
        # Organic crag taper from R~38 m at shoreline to R~16.5 m under Abbey crypts
        r_base0 = 38.5 - 22.0 * (f0 ** 0.86)
        r_base1 = 38.5 - 22.0 * (f1 ** 0.86)
        stagger = 0.5 * da if t % 2 == 1 else 0.0
        for k in range(n_az):
            a0 = k * da + stagger
            a1 = a0 + da
            am = 0.5 * (a0 + a1)
            # Natural rocky outcrop lobes
            undul = 1.0 + 0.08 * cos(3 * am + 0.4) + 0.05 * sin(5 * am - 0.3)
            ro0 = r_base0 * undul
            ro1 = r_base1 * undul
            ri0 = 1.2
            role = 'crag_dark' if (t + k) % 3 == 0 else ('crag' if (t + k) % 2 == 0 else 'crag_moss')
            yield role, ring_wedge(ri0, ro0, ya, yb, a0, a1, r_top_shift=ro1 - ro0)
    # Solid granite summit rock core beneath the Abbey Church crypt
    yield 'crag_dark', cylinder_y(2.5, 0.0, ABBEY_Y - 0.5, 0.0, 0.0, sections=16, r_top=2.2)

    # Medieval Shoreline Fortified Ramparts, Curtain Walls & 16 Semicircular Watchtowers (y = 0..8.8 m)!
    n_rw = 48
    da_r = tau / n_rw
    r_ramp = 40.5
    for k in range(n_rw):
        a0 = k * da_r
        a1 = a0 + da_r
        # Keep the grand South Barbican Gate archway open at k == 12 (z ~ +40.5)
        is_gate = (k == 12)
        for c in range(6):
            if is_gate and c < 3:
                continue
            ya = c * 1.30
            role = 'granite' if (c + k) % 2 == 0 else 'granite_warm'
            yield role, ring_wedge(r_ramp - 2.0, r_ramp, ya, ya + 1.30, a0, a1)
        # Crenellated machicolation parapet along the shoreline ramparts
        if k % 2 == 0:
            yield 'granite_light', ring_wedge(r_ramp - 0.9, r_ramp + 0.35, 7.8, 9.1, a0 + 0.02, a1 - 0.02)
        # 16 iconic medieval semicircular bastions (Tour du Roi, Tour Gabriel, Tour Claudine...)
        if k % 3 == 0:
            tx, tz = (r_ramp + 0.6) * cos(a0), (r_ramp + 0.6) * sin(a0)
            for tc in range(6):
                ya = tc * 1.75
                for tk in range(6):
                    ta0 = tk * (tau / 6.0)
                    ta1 = ta0 + (tau / 6.0)
                    yield 'granite_light' if (tc + tk) % 2 == 0 else 'granite', ring_wedge(
                        1.8, 3.2 - 0.07 * tc, ya, ya + 1.75, ta0, ta1, cx=tx, cz=tz
                    )
            yield 'granite_light', cylinder_y(2.85, 10.1, 10.5, tx, tz, sections=10)
            # Conical dark Normandy slate turret roof crowning selected bastion towers!
            if k % 6 == 0:
                yield 'slate_roof', cylinder_y(3.05, 10.5, 14.8, tx, tz, sections=10, r_top=0.22)

    # Terraced Stone Medieval Abbey-Village Houses climbing the South & East Granite Slopes (Grande Rue)!
    for tier_i, (r_v, y_v, n_h) in enumerate(((36.0, 3.8, 20), (31.5, 9.2, 18), (26.8, 14.8, 15), (22.5, 19.8, 12))):
        for h in range(n_h):
            # Cluster village houses mainly on the sunlit South/East/West slopes (-0.15*pi..1.15*pi), leaving North for La Merveille!
            ang = -0.10 * pi + h * (1.20 * pi / max(1, n_h - 1))
            hx, hz = r_v * cos(ang), r_v * sin(ang)
            hw = 1.9 + 0.35 * ((tier_i + h) % 2)
            hh = 4.0 + 0.8 * ((tier_i + h) % 3)
            # Solid granite foundation plinth down into crag so zero houses ever float!
            yield 'granite_warm' if h % 2 == 0 else 'granite', block(hx - hw, hx + hw, y_v - 3.5, y_v + hh, hz - hw, hz + hw)
            yield 'granite_light', block(hx - hw - 0.15, hx + hw + 0.15, y_v + hh - 0.35, y_v + hh, hz - hw - 0.15, hz + hw + 0.15)
            # Steep pitched Normandy blue-slate gable roof + stone chimney
            for rs in range(3):
                f0, f1 = rs / 3.0, (rs + 1) / 3.0
                yield 'slate_roof' if rs % 2 == 0 else 'slate_dark', block(
                    hx - hw * (1.0 - 0.72 * f0), hx + hw * (1.0 - 0.72 * f0),
                    y_v + hh + 2.4 * f0, y_v + hh + 2.4 * f1,
                    hz - hw * (1.0 - 0.35 * f0), hz + hw * (1.0 - 0.35 * f0)
                )
            yield 'granite_dark', block(hx + 0.25 * hw, hx + 0.55 * hw, y_v + hh + 0.8, y_v + hh + 2.9, hz - 0.25, hz + 0.25)


def la_merveille_north_block():
    """Iconic 3-story Gothic 'La Merveille' cliffside monastery block on the North flank (z = -20..-8 m)!"""
    # Grounded deep into the north granite crag (y = 8.0..30.5 m), x in [-16.5, +14.5]
    x0, x1 = -16.5, 14.5
    z_north = -19.5
    z_south = -9.5
    # Massive granite cliffside foundation plinth descending all the way to bedrock y = 0.0!
    yield 'crag_dark', block(x0 - 0.5, x1 + 0.5, 0.0, 12.0, z_north, z_south)

    # 3 Stacked Vaulted Gothic Floors: Almonry (y=12..18), Knights' Hall (y=18..24.5), Roof Cloister (y=24.5..30.5)!
    n_bays = 15
    xs = np.linspace(x0, x1, n_bays + 1)
    dx_b = float(xs[1] - xs[0])
    # North sheer facade wall pierced by tall Gothic lancet windows & framed by 16 soaring buttress piers!
    for i, px in enumerate(xs):
        # Soaring exterior Gothic buttress pier climbing straight up from bedrock to the cornice of La Merveille!
        yield 'granite_light', block(px - 0.52, px + 0.52, 0.0, 16.5, z_north - 2.35, z_north + 0.25)
        yield 'granite_light', block(px - 0.44, px + 0.44, 16.5, 25.0, z_north - 1.75, z_north + 0.25)
        yield 'granite_light', block(px - 0.36, px + 0.36, 25.0, 31.2, z_north - 1.25, z_north + 0.25)
        yield 'granite_light', cylinder_y(0.32, 31.2, 33.4, float(px), z_north - 0.6, sections=6, r_top=0.08)  # pinnacle

        # Interior vaulted Knights' Hall piers & transverse pointed stone ribs!
        yield 'granite_warm', cylinder_y(0.36, 18.0, 22.0, float(px), -14.5, sections=10)
        for _, m in pointed_voussoir_arch(float(px), 21.8, -12.0, 2.25, 2.15, 0.34, 0.42, 4, axis='x'):
            yield 'granite_light', m
        for _, m in pointed_voussoir_arch(float(px), 21.8, -17.0, 2.25, 2.15, 0.34, 0.42, 4, axis='x'):
            yield 'granite_light', m

        if i < n_bays:
            xm = 0.5 * (float(px) + float(xs[i + 1]))
            # Solid spandrel & lower wall between buttresses + tall Gothic lancet openings on floors 2 & 3!
            yield 'granite', block(float(px) + 0.35, float(xs[i + 1]) - 0.35, 12.0, 19.2, z_north, z_north + 1.05)
            # Upper Gothic lancet window arch on Knights' Hall & Refectory
            for _, m in pointed_voussoir_arch(xm, 22.4, z_north + 0.45, 0.5 * dx_b - 0.45, 1.35, 0.32, 0.95, 3, axis='z'):
                yield 'granite_light', m
            yield 'granite_warm', block(float(px) + 0.35, float(xs[i + 1]) - 0.35, 24.0, 26.2, z_north, z_north + 1.05)
            # Top Cloister delicate Gothic lancet arcade!
            for _, m in pointed_voussoir_arch(xm, 28.4, z_north + 0.45, 0.5 * dx_b - 0.45, 1.25, 0.28, 0.85, 3, axis='z'):
                yield 'granite_light', m
            yield 'granite_light', block(float(px), float(xs[i + 1]), 29.9, 31.0, z_north - 0.25, z_north + 1.15)

    # Interior floor slabs of La Merveille (Almonry floor, Knights' Hall floor, Cloister garden terrace!)
    yield 'granite_dark', block(x0, x1, 11.6, 12.2, z_north + 0.5, z_south)
    yield 'granite_warm', block(x0, x1, 17.6, 18.2, z_north + 0.5, z_south)
    yield 'granite_light', block(x0, x1, 24.4, 25.0, z_north + 0.5, z_south)
    # Steep Normandy slate gabled roof crowning the Refectory & Cloister wings of La Merveille
    for rs in range(4):
        f0, f1 = rs / 4.0, (rs + 1) / 4.0
        yield 'slate_roof' if rs % 2 == 0 else 'slate_dark', block(
            x0 - 0.2, x1 + 0.2, 31.0 + 3.6 * f0, 31.0 + 3.6 * f1,
            z_north + 3.8 * f0, z_south - 3.8 * f0
        )


def abbey_church_and_archangel_spire():
    """Cruciform Granite Abbey Church atop the summit, Flamboyant flying-buttress Choir & 68 m Archangel Spire!"""
    y0 = ABBEY_Y  # 26.0 m
    y_eave = y0 + 13.5  # 39.5 m

    # Massive Crypt Podium Deck leveling the granite peak under the Abbey Church & West Parvis Terrace!
    yield 'granite_dark', block(-20.5, 19.5, y0 - 2.4, y0, -10.5, 10.5)
    yield 'granite_light', block(-20.8, 19.8, y0 - 0.45, y0 + 0.15, -10.8, 10.8)
    # West Parvis granite parapet merlons & Grand Degre ceremonial Abbey staircase climbing the South cliff!
    for pz in np.linspace(-10.0, 10.0, 11):
        yield 'granite_light', block(-20.7, -19.9, y0 + 0.15, y0 + 1.45, float(pz) - 0.42, float(pz) + 0.42)
    for st in range(28):
        sy = 8.5 + st * ((y0 - 8.5) / 28.0)
        sx = 18.0 - st * 1.15
        sz = 12.2 + 0.25 * (28 - st)
        yield 'granite_light' if st % 2 == 0 else 'granite', block(sx - 0.65, sx + 0.65, 0.0, sy, sz - 1.6, sz + 1.6)
        yield 'granite_warm', block(sx - 0.55, sx + 0.55, sy, sy + 1.15, sz + 1.25, sz + 1.65)
        yield 'granite_warm', block(sx - 0.55, sx + 0.55, sy, sy + 1.15, sz - 1.65, sz - 1.25)

    # 1. CRUCIFORM GRANITE ABBEY NAVE (West: x = -15.5..-3.5) & FLAMBOYANT GOTHIC CHOIR (East: x = +3.5..+17.5)!
    # Nave + Choir clerestory side walls & interior rib-vaulted bays
    xs_nave = np.linspace(-15.5, 16.5, 9)
    dx_n = float(xs_nave[1] - xs_nave[0])
    for i, px in enumerate(xs_nave):
        # Skip crossing square interior piers where 4 giant crossing piers stand
        in_crossing = abs(px) < 3.6
        for side_z in (-1, 1):
            pz = side_z * 4.6
            # Interior clustered granite nave/choir pier!
            yield 'granite_light', cylinder_y(0.55 if in_crossing else 0.38, y0, y_eave - 3.2, float(px), pz, sections=10)
            if not in_crossing:
                # Outer aisle wall + soaring Flamboyant Gothic FLYING BUTTRESSES on the East Choir & Nave!
                pz_out = side_z * 8.4
                yield 'granite_warm', block(float(px) - 0.55, float(px) + 0.55, y0, y_eave - 1.5, pz_out - 0.75, pz_out + 0.75)
                # Tall Gothic pinnacle crowning every outer flying-buttress pier!
                yield 'granite_light', cylinder_y(0.45, y_eave - 1.5, y_eave + 3.2, float(px), pz_out, sections=6, r_top=0.08)
                # Twin stacked sloped stone FLYING BUTTRESS flyers leaping inward from pz_out to clerestory wall pz!
                for fy in (y0 + 7.2, y0 + 10.6):
                    z_a, z_b = (pz, pz_out) if side_z > 0 else (pz_out, pz)
                    # Watertight sloped flyer bar rising toward the clerestory wall
                    u_in = _U if side_z < 0 else (1.0 - _U)
                    zv = z_a + (z_b - z_a) * _U
                    yv = fy + 1.85 * u_in + 0.65 * _V
                    xv = float(px) - 0.28 + 0.56 * _W
                    yield 'granite_light', hex_solid(np.column_stack((xv, yv, zv)))
        # Transverse Gothic vault arch spanning across the high Nave/Choir vault!
        if not in_crossing:
            for _, m in pointed_voussoir_arch(float(px), y_eave - 3.4, 0.0, 4.25, 3.6, 0.42, 0.48, 5, axis='x'):
                yield 'granite_light', m
        # Longitudinal clerestory bay wall + pointed lancet window arch
        if i < len(xs_nave) - 1 and not (abs(px) < 2.0 or abs(xs_nave[i + 1]) < 2.0):
            xm = 0.5 * (float(px) + float(xs_nave[i + 1]))
            for side_z in (-1, 1):
                pz = side_z * 4.6
                for _, m in pointed_voussoir_arch(xm, y0 + 5.8, pz, 0.5 * dx_n - 0.35, 1.85, 0.35, 0.72, 4, axis='z'):
                    yield 'granite_light', m
                yield 'granite', block(float(px) + 0.2, float(xs_nave[i + 1]) - 0.2, y0 + 7.9, y_eave, pz - 0.42, pz + 0.42)

    # Polygonal Flamboyant Gothic Eastern Chevet Apse & Radiating Chapels at x = +16.5!
    for k in range(6):
        a0 = -0.5 * pi + k * (pi / 6.0)
        a1 = a0 + (pi / 6.0)
        for c in range(5):
            ya = y0 + c * 2.7
            if c in (2, 3) and k % 2 == 0:
                continue  # tall Flamboyant choir stained-glass lancets!
            yield 'granite_light' if c % 2 == 0 else 'granite', ring_wedge(4.1, 4.9, ya, ya + 2.7, a0, a1, cx=16.5, cz=0.0)

    # North & South Cruciform Transepts (x in [-4.0, +4.0], z in [-11.0, +11.0])
    for side_z in (-1, 1):
        za, zb = (4.6, 10.6) if side_z > 0 else (-10.6, -4.6)
        yield 'granite', block(-4.2, -3.3, y0, y_eave, za, zb)
        yield 'granite', block(3.3, 4.2, y0, y_eave, za, zb)
        tz_end = side_z * 10.6
        yield 'granite_light', block(-4.2, 4.2, y0, y_eave, tz_end - 0.55, tz_end + 0.55)

    # Steep Pitched Normandy Blue-Slate Roofs crowning Nave, Choir & Transepts!
    for rs in range(6):
        f0, f1 = rs / 6.0, (rs + 1) / 6.0
        hw_z = 4.95 * (1.0 - 0.88 * f0)
        yield 'slate_roof' if rs % 2 == 0 else 'slate_dark', block(
            -15.8, 17.2, y_eave + 4.8 * f0, y_eave + 4.8 * f1, -hw_z, hw_z
        )
        hw_x = 4.45 * (1.0 - 0.88 * f0)
        yield 'slate_roof' if rs % 2 == 0 else 'slate_dark', block(
            -hw_x, hw_x, y_eave + 4.8 * f0, y_eave + 4.8 * f1, -10.8, 10.8
        )

    # 2. SOARING CROSSING LANTERN TOWER, NEEDLE SPIRE & GILDED ARCHANGEL SAINT MICHAEL (y = 39.5..68.5 m)!
    # Square Romanesque-Gothic Crossing Tower (y = 39.5..48.8 m)
    for c in range(5):
        ya = y_eave + c * 1.85
        yb = ya + 1.85
        hw = 4.35 - 0.06 * c
        # Hollow crossing tower walls pierced by twin belfry lancets on c in (2, 3)!
        for side in range(4):
            ang = side * 0.5 * pi
            ca, sa = cos(ang), sin(ang)
            for seg in (-1, 0, 1):
                if c in (2, 3) and seg == 0:
                    continue
                sx = hw * ca - (seg * 2.4) * sa
                sz = hw * sa + (seg * 2.4) * ca
                wx = 0.85 if abs(ca) > 0.5 else 2.45
                wz = 2.45 if abs(ca) > 0.5 else 0.85
                yield 'granite_light' if (c + side) % 2 == 0 else 'granite', block(
                    sx - 0.5 * wx, sx + 0.5 * wx, ya, yb, sz - 0.5 * wz, sz + 0.5 * wz
                )
    # 4 Gothic Corner Pinnacles flanking the Crossing Tower parapet
    y_t1 = y_eave + 5 * 1.85  # 48.75 m
    for sx in (-3.95, 3.95):
        for sz in (-3.95, 3.95):
            yield 'granite_light', cylinder_y(0.58, y_t1, y_t1 + 4.8, sx, sz, sections=6, r_top=0.10)

    # Octagonal Gothic Lantern Drum (y = 48.75..53.5 m)
    for k in range(8):
        a0, a1 = k * (tau / 8.0), (k + 1) * (tau / 8.0)
        yield 'granite_light' if k % 2 == 0 else 'granite', ring_wedge(2.45, 3.25, y_t1, y_t1 + 4.75, a0, a1)
        px, pz = 3.35 * cos(a0), 3.35 * sin(a0)
        yield 'granite_light', cylinder_y(0.32, y_t1 + 4.2, y_t1 + 7.2, px, pz, sections=6, r_top=0.07)

    # Soaring Needle Spire (`Fleche`, y = 53.5..65.5 m) & Gleaming Golden ARCHANGEL SAINT MICHAEL STATUE (y = 65.5..68.8 m)!
    y_sp0 = y_t1 + 4.75  # 53.5 m
    n_sp = 12
    for s in range(n_sp):
        f0, f1 = s / n_sp, (s + 1) / n_sp
        ya = y_sp0 + 12.0 * f0
        yb = y_sp0 + 12.0 * f1
        r0 = 2.85 * (1.0 - 0.90 * f0)
        r1 = 2.85 * (1.0 - 0.90 * f1)
        yield 'spire_slate' if s % 2 == 0 else 'slate_dark', cylinder_y(r0, ya, yb, 0.0, 0.0, sections=8, r_top=r1)
        # Decorative Gothic crocket ribs climbing the needle spire edges
        if s % 2 == 1 and s < n_sp - 2:
            for k in range(8):
                ang = k * (tau / 8.0)
                yield 'granite_light', cylinder_y(0.16, ya, yb, r0 * cos(ang), r0 * sin(ang), sections=6, r_top=0.08)

    # Gilded Archangel Saint Michael Statue (outspread wings + raised sword at the 68.5 m apex!)
    y_arch = y_sp0 + 12.0  # 65.5 m
    yield 'gold_bright', cylinder_y(0.28, y_arch, y_arch + 0.55, 0.0, 0.0, sections=10, r_top=0.18)  # orb
    yield 'gold_bright', block(-0.22, 0.22, y_arch + 0.55, y_arch + 2.35, -0.18, 0.18)  # figure
    yield 'gold_bright', block(-1.15, 1.15, y_arch + 1.45, y_arch + 2.15, -0.08, 0.08)  # outspread wings
    yield 'gold_bright', block(0.15, 0.30, y_arch + 2.15, y_arch + 3.45, -0.06, 0.06)  # raised sword!


def members():
    """Yield watertight (role, Trimesh) Normandy granite, slate & gold members of Mont-Saint-Michel."""
    yield from _tidal_crag_and_ramparts()
    yield from la_merveille_north_block()
    yield from abbey_church_and_archangel_spire()
