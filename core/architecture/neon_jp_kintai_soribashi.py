"""Kintaikyo Five-Arch Brocade Bridge (Iwakuni, Yamaguchi, 1673 CE): iconic five-span
wooden bridge across the Nishiki River — four battered stone cutwater piers with pointed
upstream/downstream prows, two trestle end-arches, and three monumental self-supporting
central arches engineered from five-layer stepped cantilevered timber ribs locked by
transverse harigi cross-ties, iron binding hoops, and hardwood kusabi wedges.
"""
from __future__ import annotations

from math import cos, pi, sin
import numpy as np

from .neon_jp_kigumi import (
    SIDES,
    block,
    ensure_outward,
    extrude_xy,
    solid,
    taper_cylinder_y,
)
from .kigumi import _U, _V, _W

# Reference Kintaikyo arch-rib & transverse harigi cross-key assembly at the crown of the central arch!
ARCH_JOINERY_STATION = (0.0, 9.20, 0.0)


def _arch_profile_y(x_local: float, half_span: float, y_spring: float, arch_rise: float) -> float:
    """Smooth parabolic-sine Brocade Bridge arch curve centered at x_local = 0."""
    u = x_local / half_span
    return y_spring + arch_rise * (1.0 - u * u)


def kintai_rib_interlock_module(
    cx: float,
    y_base: float,
    cz: float,
    span_x: float = 3.6,
    rib_w: float = 0.24,
    layer_h: float = 0.26,
    n_layers: int = 4,
):
    """Authentic Kintaikyo laminated stepped arch-rib block locked by transverse harigi & kusabi wedges.

    Four staggered timber arch layers (`kanawa_a` / `kanawa_b`) stack vertically with notched
    seats receiving transverse cross-beams (`nuki`) clamped tightly by iron binding straps (`hoop`)
    and driven hardwood wedges (`kusabi`)! Used at the crown of the central arch & verified by tests.
    """
    hw = rib_w / 2.0
    # Four stacked stepped arch-rib courses with alternating timber tone
    for layer in range(n_layers):
        ya = y_base + layer * layer_h
        yb = ya + layer_h
        half_len = (span_x / 2.0) * (1.0 - 0.14 * (n_layers - 1 - layer))
        role = "kanawa_a" if layer % 2 == 0 else "kanawa_b"
        yield role, block(cx - half_len, cx + half_len, ya, yb, cz - hw, cz + hw)

    # Twin transverse harigi tie-beams locking the laminated rib stack at x = cx ± 0.72
    total_h = n_layers * layer_h
    for sx in SIDES:
        px = cx + sx * 0.72
        # Lower & upper clamping cross-ties spanning across the rib width
        yield "nuki", block(px - 0.14, px + 0.14, y_base - 0.22, y_base, cz - 0.95, cz + 0.95)
        yield "nuki", block(px - 0.14, px + 0.14, y_base + total_h, y_base + total_h + 0.22, cz - 0.95, cz + 0.95)
        # Iron binding hoop collar clamping all 4 arch layers & cross-ties together!
        for sz in SIDES:
            yield "hoop", block(px - 0.08, px + 0.08, y_base - 0.24, y_base + total_h + 0.24,
                                cz + sz * (hw + 0.04) - 0.03, cz + sz * (hw + 0.04) + 0.03)
        # Driven golden hardwood kusabi wedges seated atop the rib pack inside the iron collar!
        yield "kusabi", block(px - 0.12, px + 0.12, y_base + total_h - 0.04, y_base + total_h + 0.06, cz - hw - 0.18, cz + hw + 0.18)


def _cutwater_stone_pier(cx: float, y_top: float = 5.4, half_x: float = 1.65, half_z: float = 3.85):
    """Monumental battered Nishiki River stone pier with pointed upstream & downstream cutwater prows!"""
    courses = 10
    dy = (y_top + 0.8) / courses
    for k in range(courses):
        yk = -0.8 + k * dy
        t = 1.0 - k / courses
        batter = 1.05 * (t ** 2.2)
        hx = half_x + batter
        hz = half_z + batter * 1.15
        prow = 1.65 + 0.75 * t
        # Main rectangular dressed stone shaft course
        yield ("sangi" if k == courses - 1 else "ishi"), block(cx - hx, cx + hx, yk, yk + dy, -hz, hz)
        # Pointed triangular upstream (-Z) and downstream (+Z) cutwater stone prows!
        for sz in SIDES:
            z_base = sz * hz
            z_tip = sz * (hz + prow)
            prof = [(cx - hx, z_base), (cx + hx, z_base), (cx, z_tip)] if sz > 0 else [(cx - hx, z_base), (cx, z_tip), (cx + hx, z_base)]
            # Extrude horizontal plan polygon vertically from yk to yk + dy
            m = extrude_xy([(p[0], p[1]) for p in prof], yk, yk + dy)
            # Map (x, z_plan, y_extr) -> (x, y_extr, z_plan)
            v = m.vertices.copy()
            m.vertices = np.column_stack((v[:, 0], v[:, 2], v[:, 1]))
            yield ("sangi" if k % 2 == 0 else "ishi"), ensure_outward(m)
    # Stone pier abutment coping cap & heavy timber bearing sill (makura-gi)
    yield "sangi", block(cx - half_x - 0.20, cx + half_x + 0.20, y_top, y_top + 0.35, -half_z - 0.20, half_z + 0.20)
    yield "sleeper", block(cx - half_x + 0.1, cx + half_x - 0.1, y_top + 0.35, y_top + 0.72, -2.85, 2.85)


def _central_self_supporting_arch(cx: float, span: float = 24.0, y_spring: float = 5.4, rise: float = 4.35, is_center: bool = False):
    """True five-layer stepped cantilevered wooden arch (Kintaikyo's nail-free structural miracle!)."""
    half = span / 2.0
    rib_zs = (-2.2, -1.1, 0.0, 1.1, 2.2)
    n_seg = 24

    # 1) Five parallel longitudinal arched ribs, each built from 5 staggered structural timber courses!
    for rz in rib_zs:
        for layer in range(5):
            # Lower layers project progressively inward from each stone pier (classic cantilever arch buildup!)
            # Layer 0 (outermost springers): |u| in [0.42, 1.0]
            # Layer 1: |u| in [0.22, 1.0]
            # Layer 2, 3, 4: continuous across full crown [-1.0, 1.0]!
            u_min = (0.44, 0.22, 0.0, 0.0, 0.0)[layer]
            y_off = -1.25 + layer * 0.28
            for i in range(n_seg):
                u0 = -1.0 + 2.0 * i / n_seg
                u1 = -1.0 + 2.0 * (i + 1) / n_seg
                um = 0.5 * (u0 + u1)
                if abs(um) < u_min:
                    continue
                x0, x1 = cx + u0 * half, cx + u1 * half
                y0 = _arch_profile_y(u0 * half, half, y_spring, rise) + y_off
                y1 = _arch_profile_y(u1 * half, half, y_spring, rise) + y_off
                xs = x0 + (x1 - x0) * _U
                ys = y0 + (y1 - y0) * _U + 0.26 * _V
                zs = (rz - 0.12) + 0.24 * _W
                role = "beam" if layer % 2 == 0 else "keta"
                yield role, solid(np.column_stack((xs, ys, zs)))

        # Diagonal abutment thrust-struts (hōzue) bracing the arch haunches back into the stone pier base!
        for sx in SIDES:
            x_pier = cx + sx * (half - 0.25)
            x_arch = cx + sx * (half - 4.4)
            y_pier = y_spring - 1.35
            y_arch = _arch_profile_y(sx * (half - 4.4), half, y_spring, rise) - 1.05
            xs = x_pier + (x_arch - x_pier) * _U
            ys = y_pier + (y_arch - y_pier) * _U + 0.28 * _V
            zs = (rz - 0.11) + 0.22 * _W
            yield "brace", solid(np.column_stack((xs, ys, zs)))

    # 2) Transverse Harigi tie-beams, iron clamping hoops, & golden hardwood kusabi wedges along the arch!
    for i in range(1, n_seg, 2):
        u = -1.0 + 2.0 * i / n_seg
        x = cx + u * half
        yc = _arch_profile_y(u * half, half, y_spring, rise)
        # Lower & upper transverse harigi locking all 5 parallel ribs together!
        yield "nuki", block(x - 0.13, x + 0.13, yc - 0.85, yc - 0.58, -2.55, 2.55)
        yield "nuki", block(x - 0.13, x + 0.13, yc + 0.14, yc + 0.36, -2.65, 2.65)
        # Iron hoop straps & driven hardwood wedges at every rib crossing
        for rz in rib_zs:
            yield "hoop", block(x - 0.06, x + 0.06, yc - 0.88, yc + 0.38, rz - 0.15, rz + 0.15)
            yield "kusabi", block(x - 0.10, x + 0.10, yc + 0.02, yc + 0.14, rz - 0.18, rz + 0.18)

    # Embed the explicit detailed kintai_rib_interlock_module right at the crown of the central span!
    if is_center:
        yield from kintai_rib_interlock_module(ARCH_JOINERY_STATION[0], ARCH_JOINERY_STATION[1] - 0.65, ARCH_JOINERY_STATION[2])

    # 3) Stepped Hinoki Pedestrian Deck Treads & Graceful Curved Koran Bridge Balustrades!
    n_treads = 44
    for i in range(n_treads):
        u0 = -1.0 + 2.0 * i / n_treads
        u1 = -1.0 + 2.0 * (i + 1) / n_treads
        um = 0.5 * (u0 + u1)
        x0, x1 = cx + u0 * half, cx + u1 * half
        y_step = _arch_profile_y(um * half, half, y_spring, rise) + 0.38
        yield "tread", block(x0, x1 - 0.02, y_step, y_step + 0.13, -2.75, 2.75)

        # Curved railing posts, balusters, mid-rail & top handrail following the arch parabola!
        y_r0 = _arch_profile_y(u0 * half, half, y_spring, rise) + 0.50
        y_r1 = _arch_profile_y(u1 * half, half, y_spring, rise) + 0.50
        xs = x0 + (x1 - x0) * _U
        for sz in SIDES:
            rz = sz * 2.62
            for dy, th, hw, role in [
                (0.45, 0.09, 0.06, "hashira"),
                (0.95, 0.12, 0.09, "hashira"),
                (1.07, 0.05, 0.10, "dark_wood"),
            ]:
                ys = (y_r0 + dy) + (y_r1 - y_r0) * _U + th * _V
                zs = (rz - hw) + 2.0 * hw * _W
                yield role, solid(np.column_stack((xs, ys, zs)))
            if i % 6 == 0:
                yield "hashira", block(x0 - 0.08, x0 + 0.08, y_r0, y_r0 + 1.18, rz - 0.08, rz + 0.08)
                yield "bronze", taper_cylinder_y(x0, rz, y_r0 + 1.18, y_r0 + 1.44, 0.09, 0.035, sections=8)
            elif i % 2 == 0:
                yield "hashira", block(x0 - 0.035, x0 + 0.035, y_r0, y_r0 + 0.95, rz - 0.035, rz + 0.035)


def _flanking_trestle_end_span(side: int, x_pier: float = 36.0, span: float = 20.0, y_pier: float = 5.4, y_bank: float = 2.6):
    """Graceful curved wooden trestle end-span descending from outer stone pier to the river embankment!"""
    # Runs from x_in = side * x_pier outward to x_out = side * (x_pier + span)
    x_in = side * x_pier
    x_out = side * (x_pier + span)
    n_seg = 18

    def y_end(t: float) -> float:
        # t = 0 at pier (y_pier), t = 1 at river bank (y_bank), with gentle upward arch camber
        return y_pier * (1.0 - t) + y_bank * t + 1.35 * sin(pi * t)

    # Timber trestle bents standing on gravel shoal stone plinths!
    for t_b in (0.28, 0.56, 0.82):
        xb = x_in + (x_out - x_in) * t_b
        yb = y_end(t_b)
        for rz in (-2.2, -1.1, 0.0, 1.1, 2.2):
            yield "ishi", block(xb - 0.34, xb + 0.34, -0.5, 0.35, rz - 0.34, rz + 0.34)
            yield "stilt", block(xb - 0.14, xb + 0.14, 0.35, yb - 0.30, rz - 0.14, rz + 0.14)
        # Transverse bracing nuki & sleeper cap on each trestle bent
        yield "nuki", block(xb - 0.10, xb + 0.10, 1.85, 2.15, -2.45, 2.45)
        yield "sleeper", block(xb - 0.18, xb + 0.18, yb - 0.36, yb - 0.04, -2.55, 2.55)

    # Curved longitudinal girders, plank deck, & balustrades
    for i in range(n_seg):
        t0, t1 = i / n_seg, (i + 1) / n_seg
        xa = x_in + (x_out - x_in) * t0
        xb = x_in + (x_out - x_in) * t1
        x0, x1 = min(xa, xb), max(xa, xb)
        y0, y1 = (y_end(t0), y_end(t1)) if xa < xb else (y_end(t1), y_end(t0))
        xs = x0 + (x1 - x0) * _U
        for rz in (-2.2, -1.1, 0.0, 1.1, 2.2):
            ys = (y0 - 0.34) + (y1 - y0) * _U + 0.32 * _V
            yield "beam", solid(np.column_stack((xs, ys, (rz - 0.11) + 0.22 * _W)))
        ym = 0.5 * (y0 + y1)
        yield "tread", block(x0, x1 - 0.02, ym + 0.02, ym + 0.15, -2.75, 2.75)
        for sz in SIDES:
            rz = sz * 2.62
            for dy, th, hw, role in [(0.48, 0.09, 0.06, "hashira"), (0.98, 0.12, 0.09, "hashira"), (1.10, 0.05, 0.10, "dark_wood")]:
                ys = (y0 + dy) + (y1 - y0) * _U + th * _V
                yield role, solid(np.column_stack((xs, ys, (rz - hw) + 2.0 * hw * _W)))
            if i % 4 == 0:
                yield "hashira", block(x0 - 0.08, x0 + 0.08, y0 + 0.14, y0 + 1.20, rz - 0.08, rz + 0.08)
                yield "bronze", taper_cylinder_y(x0, rz, y0 + 1.20, y0 + 1.46, 0.09, 0.035, sections=8)


def _nishiki_river_and_banks():
    """Broad crystal-clear Nishiki River bed, gravel shoals, dressed stone riverbanks, and entry ramps."""
    # River water sheet
    yield "water", block(-54.0, 54.0, -0.85, 0.0, -18.0, 18.0)
    # Pebble gravel shoals under the outer trestle spans
    for sx in SIDES:
        x0, x1 = (38.0, 56.0) if sx > 0 else (-56.0, -38.0)
        yield "approach", block(x0, x1, -0.80, 0.12, -16.0, 16.0)
        # Dressed stone riverbanks & mossy park terraces at |x| in [55.5, 64.0]
        bx0, bx1 = (55.5, 64.0) if sx > 0 else (-64.0, -55.5)
        yield "ishi", block(bx0, bx1, -0.80, 2.65, -18.0, 18.0)
        yield "moss", block(bx0 + 0.3, bx1 - 0.3, 2.65, 2.88, -17.5, -3.5)
        yield "moss", block(bx0 + 0.3, bx1 - 0.3, 2.65, 2.88, 3.5, 17.5)
        yield "flagstone", block(bx0, bx1, 2.65, 2.82, -3.5, 3.5)


def members():
    """Yield all watertight solid members of Kintaikyo Five-Arch Brocade Bridge."""
    yield from _nishiki_river_and_banks()
    # Four monumental stone cutwater piers
    for px in (-36.0, -12.0, 12.0, 36.0):
        yield from _cutwater_stone_pier(px, y_top=5.4)
    # Three central self-supporting five-layer stepped timber arches!
    for cx, is_c in ((-24.0, False), (0.0, True), (24.0, False)):
        yield from _central_self_supporting_arch(cx, span=24.0, y_spring=5.4, rise=4.35, is_center=is_c)
    # Two flanking trestle end-arches descending gracefully to the stone embankments!
    for sx in SIDES:
        yield from _flanking_trestle_end_span(sx, x_pier=36.0, span=20.0, y_pier=5.4, y_bank=2.6)
