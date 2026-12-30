"""Exterior massing of Burg Eltz grounded in its Ganerbenburg rock-spur plan.

Plan coordinates are canonical metres in the default 44 x 45 x 36 m envelope:
X increases east, N increases north, and Y rises above the inner-courtyard datum
(8.8 m above the Y=0 rock base). Before returning, N is reflected into glTF -Z
so north faces -Z and east faces +X, matching the shared renderer's NNW approach.

Massing follows Franz Bock's 1875 ground plan (Platt-Eltz keep A, Kempenich B,
Rübenach C, Rodendorf D around an open Burghof, with northern Kutscherhaus,
Oberschänke, eastern Remise, outer gate and arched bridge) and OpenStreetMap
building footprints (see docs/BURG_ELTZ.md).
"""
from contextlib import contextmanager
import math
import numpy as np
import trimesh

from . import castleworks
from .historic import Voids, hull, oriented_profile


def compose(c):
    """Build the Burg Eltz exterior study onto Composer ``c`` and return its document."""
    sx, sy, sz = c.w / 44.0, c.h / 45.0, c.d / 36.0
    base = 8.8 * sy
    X = lambda x: x * sx
    N = lambda n: n * sz
    Y = lambda y: base + y * sy
    rs = min(sx, sz)

    warm = c.variant == 'warm-ivory'
    STONE_MAIN = (164, 150, 128, 255) if warm else (138, 127, 113, 255)
    STONE_DARK = (146, 132, 112, 255) if warm else (118, 108, 96, 255)
    STONE_WARM = (176, 161, 138, 255) if warm else (154, 142, 124, 255)
    OCHRE_KEEP = (212, 184, 134, 255) if warm else (196, 166, 116, 255)
    LIME_WHITE = (240, 235, 224, 255) if warm else (235, 231, 222, 255)
    CHIMNEY_BUFF = (224, 209, 178, 255) if warm else (214, 199, 169, 255)
    RED_TIMBER = (152, 42, 36, 255)
    SHUTTER_RED = (164, 44, 38, 255)
    SLATE_ROOF = (60, 71, 83, 255)
    SLATE_SPIRE = (52, 64, 78, 255)

    c.PALETTE.update(
        crag=(102, 98, 88, 255),
        terrace=(142, 136, 124, 255),
        hall=STONE_MAIN,
        tower=STONE_MAIN,
        curtain=STONE_DARK,
        gate=STONE_DARK,
        gable=LIME_WHITE,
        cornice=(164, 154, 138, 255),
        dress=(178, 168, 149, 255),
        sill=(174, 164, 146, 255),
        tracery=(198, 190, 174, 255),
        framing=RED_TIMBER,
        roof=SLATE_ROOF,
        spire=SLATE_SPIRE,
        light=(38, 46, 52, 255),
        pinnacle=(208, 166, 74, 255),
        stair=(146, 139, 126, 255),
    )

    @contextmanager
    def palette(**overrides):
        saved = {k: c.PALETTE[k] for k in overrides}
        c.PALETTE.update(overrides)
        try:
            yield
        finally:
            c.PALETTE.update(saved)

    def strut(role, p0, p1, thick=0.14):
        """Watertight rectangular beam connecting two world-space 3D points."""
        a, b = np.asarray(p0, float), np.asarray(p1, float)
        d = b - a
        length = float(np.linalg.norm(d))
        if length < 1e-4:
            return
        axis = d / length
        ref = np.array([0.0, 1.0, 0.0]) if abs(axis[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
        u = np.cross(axis, ref)
        u /= np.linalg.norm(u)
        v = np.cross(axis, u)
        half = thick * 0.5
        pts = [end + su * half * u + sv * half * v
               for end in (a, b) for su in (-1.0, 1.0) for sv in (-1.0, 1.0)]
        c.mesh(role, hull(pts))

    def cross_braces(p00, p10, p01, p11, normal, thick):
        """Half-lap St. Andrew's cross braces offset along face normal for distinct envelopes."""
        nrm = np.asarray(normal, float)
        off = nrm * 0.014
        strut('framing', np.asarray(p00, float) - off, np.asarray(p11, float) - off, thick)
        strut('framing', np.asarray(p10, float) + off, np.asarray(p01, float) + off, thick)

    def oriented_pane(cx, cy, cz, angle, width, height, thick=0.10):
        """Thin rotated glazing pane flush with a round or octagonal turret face."""
        nx, nz = math.cos(angle), math.sin(angle)
        tx, tz = -nz, nx
        hw, hh, ht = width * 0.5, height * 0.5, thick * 0.5
        pts = [(cx + sw * hw * tx + st * ht * nx, cy + sh * hh, cz + sw * hw * tz + st * ht * nz)
               for sw in (-1.0, 1.0) for sh in (-1.0, 1.0) for st in (-1.0, 1.0)]
        c.mesh('light', hull(pts))

    def plane(face, role='roof', course=0.66, piece=2.0, thickness=0.06):
        c.roof_plane(role, [(X(x), Y(y), N(n)) for x, y, n in face],
                     thickness=thickness, course=course, piece=piece)

    def shell(x0, x1, n0, n1, y0, y1, role='hall', thick=0.40, faces='fblr'):
        t = min(thick * rs, (x1 - x0) * sx * 0.35, (n1 - n0) * sz * 0.35)
        c.shell(role, X(x0), X(x1), N(n0), N(n1), Y(y0), Y(y1), t, faces=faces, grade='concept')

    def ring_drum(role, wx, wn, y0, y1, r0, r1=None, sides=10):
        """Coursed radial ring for large diameters (>1.9 m) or solid lathe drum when slender."""
        r1 = r0 if r1 is None else r1
        if max(r0, r1) > 0.96:
            th = min(0.32, min(r0, r1) * 0.42)
            if min(r0, r1) - th > 0.08:
                c.ring(role, wx, wn, r0, th, y0, y1, top_radius=r1, grade='concept')
                return
        c.lathe(role, wx, wn, [(y0, r0), (y1, r1)], sides=sides)

    def wall_with_windows(axis, a0, a1, cross, y0, y1, specs, *, role='hall', side=1, thick=0.42, ward=False, service=False):
        """Coursed ashlar wall with real recessed rectangular openings, mullions and optional shutters."""
        scale, trans = (sx, sz) if axis == 'x' else (sz, sx)
        length = (a1 - a0) * scale
        mid = (a0 + a1) * scale * 0.5
        cw = cross * trans
        t = min(thick * rs, length * 0.25)
        voids = Voids(Y(y0))
        if service:
            voids.arch(N(-10)-mid, N(.84), Y(4.58), Y(6.84), N(.24), "banquet", "rib")
        if ward:
            voids.arch(X(-3.65)-mid, .99*sx, Y(y0), Y(.05), .2*rs, 'foot', 'dress')
        valid = []
        for idx, (uf, wy0, wy1, ww, paired, shutter) in enumerate(specs):
            center_a = a0 + uf * (a1 - a0)
            w_world = min(ww * scale, length * 0.42)
            if (center_a - a0) * scale - w_world * 0.5 < 0.45 * scale:
                continue
            if (a1 - center_a) * scale - w_world * 0.5 < 0.45 * scale:
                continue
            if wy0 - y0 < 0.42 or y1 - wy1 < 0.42:
                continue
            voids.rect(center_a * scale - mid, w_world, Y(wy0), (wy1 - wy0) * sy, f'w{idx}')
            valid.append((center_a * scale, Y(wy0), Y(wy1), w_world, paired, shutter))
        c.run(role, axis, mid, cw, length, Y(y0), Y(y1), t, voids, grade='concept', **({'ward_gate': 'foot'} if ward else {}))
        for cx_a, sy0, sy1, w_world, paired, shutter in valid:
            h_world = sy1 - sy0
            ym = (sy0 + sy1) * 0.5
            glass_cross = cw - side * t * 0.14
            castleworks.casement(c, axis, cx_a, glass_cross, sy0, sy1, w_world / 2)
            sill_c = cw + side * (t * 0.5 + 0.03)
            s_dims = (w_world + 0.22 * scale, 0.14 * sy, 0.22 * trans)
            s_pos = (cx_a, sy0 - 0.06 * sy, sill_c) if axis == 'x' else (sill_c, sy0 - 0.06 * sy, cx_a)
            c.add('sill', s_pos, s_dims if axis == 'x' else (s_dims[2], s_dims[1], s_dims[0]))
            if paired:
                m_c = cw + side * t * 0.12
                m_dims = (0.11 * scale, h_world + 0.02, min(0.24, t * 0.6))
                m_pos = (cx_a, ym, m_c) if axis == 'x' else (m_c, ym, cx_a)
                c.add('tracery', m_pos, m_dims if axis == 'x' else (m_dims[2], m_dims[1], m_dims[0]))
            if shutter:
                sh_w = min(0.45 * scale, w_world * 0.46)
                sh_c = cw + side * (t * 0.5 + 0.025)
                with palette(framing=SHUTTER_RED):
                    for sgn in (-1.0, 1.0):
                        sh_a = cx_a + sgn * (w_world * 0.5 + sh_w * 0.44)
                        sh_d = (sh_w, h_world * 0.96, 0.09)
                        sh_p = (sh_a, ym, sh_c) if axis == 'x' else (sh_c, ym, sh_a)
                        c.add('framing', sh_p, sh_d if axis == 'x' else (sh_d[2], sh_d[1], sh_d[0]))

    def masonry_gable(axis, at_cross, c0, c1, y0, peak, role='hall', thick=0.34):
        """Coursed stone or plaster triangular gable end."""
        scale, trans = (sx, sz) if axis == 'x' else (sz, sx)
        width = c1 - c0
        mid = (c0 + c1) * 0.5
        rows = max(3, math.ceil((peak - y0) * sy / 0.72))
        t = thick * rs
        for j in range(rows):
            u0, u1 = j / rows, (j + 1) / rows
            w_row = width * (1.0 - u0)
            cols = max(1, math.ceil(w_row * scale / 1.45))
            for k in range(cols):
                f0, f1 = k / cols, (k + 1) / cols
                poly = [((mid + width * (1.0 - u) * (f - 0.5)) * scale, Y(y0 + (peak - y0) * u))
                        for f, u in ((f0, u0), (f1, u0), (f1, u1), (f0, u1))]
                if j == rows - 1:
                    poly.pop()
                c.mesh(role, oriented_profile(poly, t, axis, 0.0, at_cross * trans))

    def gable_fachwerk(axis, cross, c0, c1, y0, peak, side=1):
        """Red oak horizontal ties, posts and raking struts across a plastered gable."""
        mid, width = (c0 + c1) * 0.5, c1 - c0
        pt = (lambda a, y: (X(a), Y(y), N(cross))) if axis == 'x' else (lambda a, y: (X(cross), Y(y), N(a)))
        levels = 3
        for j in range(levels):
            u = j / levels
            u_next = (j + 1) / levels
            y = y0 + (peak - y0) * u
            yn = y0 + (peak - y0) * u_next
            hw = width * 0.5 * (1.0 - u)
            hwn = width * 0.5 * (1.0 - u_next)
            strut('framing', pt(mid - hw, y), pt(mid + hw, y), 0.14 * rs)
            if j < levels - 1:
                strut('framing', pt(mid, y), pt(mid, yn), 0.13 * rs)
                for sgn in (-1.0, 1.0):
                    strut('framing', pt(mid + sgn * hw * 0.72, y), pt(mid + sgn * hwn * 0.55, yn), 0.13 * rs)
                    strut('framing', pt(mid + sgn * hw * 0.34, y), pt(mid + sgn * hwn * 0.84, yn), 0.12 * rs)
            else:
                strut('framing', pt(mid, y), pt(mid, peak - 0.16), 0.13 * rs)
        strut('framing', pt(c0, y0), pt(mid, peak), 0.15 * rs)
        strut('framing', pt(c1, y0), pt(mid, peak), 0.15 * rs)

    def pitched_roof(x0, x1, n0, n1, eave, ridge, *, axis='x', hip=0.22,
                     gable_role='hall', overhang=0.28, timber_ends=()):
        """Steep Mayen slate roof: gabled (hip=0), hipped (0<hip<0.5), or pyramidal (hip=0.5)."""
        cx, cn = (x0 + x1) * 0.5, (n0 + n1) * 0.5
        w, d = x1 - x0, n1 - n0
        ox, on = overhang, overhang
        if axis == 'x':
            r0, r1 = x0 + hip * w, x1 - hip * w
            plane([(x0 - ox, eave, n0 - on), (x1 + ox, eave, n0 - on),
                   (r1, ridge, cn), (r0, ridge, cn)])
            plane([(x1 + ox, eave, n1 + on), (x0 - ox, eave, n1 + on),
                   (r0, ridge, cn), (r1, ridge, cn)])
            if hip > 1e-3:
                plane([(x0 - ox, eave, n1 + on), (x0 - ox, eave, n0 - on), (r0, ridge, cn)])
                plane([(x1 + ox, eave, n0 - on), (x1 + ox, eave, n1 + on), (r1, ridge, cn)])
            else:
                for label, ex, sgn in (('w', x0 + 0.16, -1), ('e', x1 - 0.16, 1)):
                    masonry_gable('z', ex, n0, n1, eave, ridge, role=gable_role)
                    if label in timber_ends:
                        gable_fachwerk('z', ex + sgn * 0.14, n0, n1, eave, ridge, sgn)
        else:
            r0, r1 = n0 + hip * d, n1 - hip * d
            plane([(x0 - ox, eave, n1 + on), (x0 - ox, eave, n0 - on),
                   (cx, ridge, r0), (cx, ridge, r1)])
            plane([(x1 + ox, eave, n0 - on), (x1 + ox, eave, n1 + on),
                   (cx, ridge, r1), (cx, ridge, r0)])
            if hip > 1e-3:
                plane([(x0 - ox, eave, n0 - on), (x1 + ox, eave, n0 - on), (cx, ridge, r0)])
                plane([(x1 + ox, eave, n1 + on), (x0 - ox, eave, n1 + on), (cx, ridge, r1)])
            else:
                for label, en, sgn in (('s', n0 + 0.16, -1), ('n', n1 - 0.16, 1)):
                    masonry_gable('x', en, x0, x1, eave, ridge, role=gable_role)
                    if label in timber_ends:
                        gable_fachwerk('x', en + sgn * 0.14, x0, x1, eave, ridge, sgn)

    def fachwerk_box(x0, x1, n0, n1, y0, y1, *, faces='fblr', bays_x=3, bays_n=3, windows=True):
        """One human-scale white lime-plaster storey laced with crimson Eifel oak Fachwerk."""
        with palette(gable=LIME_WHITE):
            shell(x0, x1, n0, n1, y0, y1, role='gable', thick=0.34)
        ym = y0 + (y1 - y0) * 0.45
        th = 0.14 * rs

        def frame_run(axis, a0, a1, wall_face, bays, side):
            cross = wall_face + side * 0.03
            pt = (lambda a, y: (X(a), Y(y), N(cross))) if axis == 'x' else (lambda a, y: (X(cross), Y(y), N(a)))
            nrm = (0.0, 0.0, float(side)) if axis == 'x' else (float(side), 0.0, 0.0)
            strut('framing', pt(a0, y0 + 0.07), pt(a1, y0 + 0.07), th)
            strut('framing', pt(a0, ym), pt(a1, ym), th * 0.92)
            strut('framing', pt(a0, y1 - 0.07), pt(a1, y1 - 0.07), th)
            for k in range(bays + 1):
                a = a0 + (a1 - a0) * k / bays
                strut('framing', pt(a, y0), pt(a, y1), th * 0.95)
            for k in range(bays):
                aa = a0 + (a1 - a0) * k / bays
                ab = a0 + (a1 - a0) * (k + 1) / bays
                cross_braces(pt(aa + 0.06, y0 + 0.09), pt(ab - 0.06, y0 + 0.09),
                             pt(aa + 0.06, ym - 0.06), pt(ab - 0.06, ym - 0.06), nrm, th * 0.78)
                if windows:
                    am = (aa + ab) * 0.5
                    scale = sx if axis == 'x' else sz
                    ww = min((ab - aa) * 0.54, 1.00) * scale
                    wh = min((y1 - ym) * 0.62, 1.65) * sy
                    wy = Y(ym + (y1 - ym) * 0.48)
                    # Overlap the plaster shell cleanly so envelope connectivity holds everywhere.
                    wc = (N(wall_face) if axis == 'x' else X(wall_face)) + side * 0.01
                    pos = (X(am), wy, wc) if axis == 'x' else (wc, wy, N(am))
                    dims = (ww, wh, 0.14) if axis == 'x' else (0.14, wh, ww)
                    c.add('light', pos, dims)

        if 'f' in faces:
            frame_run('x', x0, x1, n0, bays_x, -1)
        if 'b' in faces:
            frame_run('x', x0, x1, n1, bays_x, 1)
        if 'l' in faces:
            frame_run('z', n0, n1, x0, bays_n, -1)
        if 'r' in faces:
            frame_run('z', n0, n1, x1, bays_n, 1)

    def corbel_frieze(x0, x1, n0, n1, y, *, faces='fblr', step=0.72, proj=0.34, band_role='cornice'):
        """Horizontal corbelled machicolation band (Bogenfries) characteristic of Burg Eltz."""
        c_hi = y + 0.44
        ex = proj if 'l' in faces else 0.0
        er = proj if 'r' in faces else 0.0
        ef = proj if 'f' in faces else 0.0
        eb = proj if 'b' in faces else 0.0
        shell(x0 - ex, x1 + er, n0 - ef, n1 + eb, y + 0.08, c_hi, role=band_role, thick=0.36)
        if 'b' in faces:
            cnt = max(4, int(round((x1 - x0) / step)))
            for k in range(cnt + 1):
                xx = x0 + (x1 - x0) * k / cnt
                c.add('dress', (X(xx), Y(y - 0.22), N(n1 + proj * 0.44)),
                      (0.22 * sx, 0.68 * sy, (proj + 0.24) * sz))
        if 'f' in faces:
            cnt = max(4, int(round((x1 - x0) / step)))
            for k in range(cnt + 1):
                xx = x0 + (x1 - x0) * k / cnt
                c.add('dress', (X(xx), Y(y - 0.22), N(n0 - proj * 0.44)),
                      (0.22 * sx, 0.68 * sy, (proj + 0.24) * sz))
        if 'l' in faces:
            cnt = max(4, int(round((n1 - n0) / step)))
            for k in range(cnt + 1):
                nn = n0 + (n1 - n0) * k / cnt
                c.add('dress', (X(x0 - proj * 0.44), Y(y - 0.22), N(nn)),
                      ((proj + 0.24) * sx, 0.68 * sy, 0.22 * sz))
        if 'r' in faces:
            cnt = max(4, int(round((n1 - n0) / step)))
            for k in range(cnt + 1):
                nn = n0 + (n1 - n0) * k / cnt
                c.add('dress', (X(x1 + proj * 0.44), Y(y - 0.22), N(nn)),
                      ((proj + 0.24) * sx, 0.68 * sy, 0.22 * sz))

    def chimney(x, n, foot, top, w=1.02, d=0.88):
        """Tall pale buff plastered chimney stack soaring between Burg Eltz's steep slate roofs."""
        with palette(dress=CHIMNEY_BUFF, cornice=CHIMNEY_BUFF):
            shell(x - w * 0.5, x + w * 0.5, n - d * 0.5, n + d * 0.5, foot, top - 0.24,
                  role='dress', thick=0.26)
            shell(x - w * 0.58, x + w * 0.58, n - d * 0.58, n + d * 0.58, top - 0.28, top,
                  role='cornice', thick=0.26)

    def dormer(x, n, y, facing, w=1.12, h=1.70):
        """Small steep-pitched dark-slate lucarne dormer."""
        d = 1.25
        if facing in ('n', 's'):
            sgn = 1.0 if facing == 'n' else -1.0
            with palette(gable=STONE_DARK):
                shell(x - w * 0.5, x + w * 0.5, n - d * 0.5, n + d * 0.5, y - 0.35, y + h * 0.58,
                      role='gable', thick=0.22)
            c.add('light', (X(x), Y(y + h * 0.28), N(n + sgn * (d * 0.5))),
                  (w * 0.46 * sx, h * 0.42 * sy, 0.14))
            peak = y + h * 1.18
            for s in (-1.0, 1.0):
                plane([(x + s * (w * 0.58), y + h * 0.56, n - d * 0.6),
                       (x + s * (w * 0.58), y + h * 0.56, n + d * 0.6),
                       (x, peak, n + d * 0.6), (x, peak, n - d * 0.6)],
                      course=0.45, piece=1.2)
        else:
            sgn = 1.0 if facing == 'e' else -1.0
            with palette(gable=STONE_DARK):
                shell(x - d * 0.5, x + d * 0.5, n - w * 0.5, n + w * 0.5, y - 0.35, y + h * 0.58,
                      role='gable', thick=0.22)
            c.add('light', (X(x + sgn * (d * 0.5)), Y(y + h * 0.28), N(n)),
                  (0.14, h * 0.42 * sy, w * 0.46 * sz))
            peak = y + h * 1.18
            for s in (-1.0, 1.0):
                plane([(x - d * 0.6, y + h * 0.56, n + s * (w * 0.58)),
                       (x + d * 0.6, y + h * 0.56, n + s * (w * 0.58)),
                       (x + d * 0.6, peak, n), (x - d * 0.6, peak, n)],
                      course=0.45, piece=1.2)

    def oriel_turret(cx, cn, r, foot, cage_lo, eave, spire_tip, *,
                     fachwerk=True, white_drum=False, stone_shaft_lo=None,
                     pinnacle_top_world=None, sides=8):
        """Signature Burg Eltz corbelled oriel turret (Erkertürmchen) or corner turret."""
        wx, wn = X(cx), N(cn)
        rw = r * rs
        # Optional cylindrical stone shaft reaching down the corner below the corbel
        if stone_shaft_lo is not None:
            r_sh = rw * 0.88
            ring_drum('tower', wx, wn, Y(stone_shaft_lo), Y(foot + 0.18), r_sh, r_sh, sides=sides)
            ring_drum('cornice', wx, wn, Y(foot), Y(cage_lo), r_sh * 0.96, rw * 1.05, sides=sides)
        else:
            # Stepped stone corbel cone bracketing the turret out from the sheer masonry wall
            y_mid = foot + (cage_lo - foot) * 0.45
            ring_drum('cornice', wx, wn, Y(foot), Y(y_mid), rw * 0.38, rw * 0.72, sides=sides)
            ring_drum('cornice', wx, wn, Y(y_mid), Y(cage_lo), rw * 0.72, rw * 1.05, sides=sides)

        if fachwerk:
            # Bright white octagonal plaster drum wrapped in crimson Eifel Fachwerk
            with palette(gable=LIME_WHITE):
                ring_drum('gable', wx, wn, Y(cage_lo), Y(eave), rw * 0.98, rw * 0.98, sides=sides)
            ym = cage_lo + (eave - cage_lo) * 0.46
            th = 0.125 * rs
            rf = rw * 1.02
            for k in range(sides):
                a0 = k * math.tau / sides + math.pi / sides
                a1 = (k + 1) * math.tau / sides + math.pi / sides
                p0x, p0n = wx + rf * math.cos(a0), wn + rf * math.sin(a0)
                p1x, p1n = wx + rf * math.cos(a1), wn + rf * math.sin(a1)
                am = (a0 + a1) * 0.5
                ux, un = math.cos(am), math.sin(am)
                strut('framing', (p0x, Y(cage_lo + 0.08), p0n), (p1x, Y(cage_lo + 0.08), p1n), th)
                strut('framing', (p0x, Y(ym), p0n), (p1x, Y(ym), p1n), th * 0.90)
                strut('framing', (p0x, Y(eave - 0.08), p0n), (p1x, Y(eave - 0.08), p1n), th)
                strut('framing', (p0x, Y(cage_lo), p0n), (p0x, Y(eave), p0n), th * 0.95)
                cross_braces((p0x, Y(cage_lo + 0.09), p0n), (p1x, Y(cage_lo + 0.09), p1n),
                             (p0x, Y(ym - 0.05), p0n), (p1x, Y(ym - 0.05), p1n),
                             (ux, 0.0, un), th * 0.75)
                lx, ln = wx + rw * 0.96 * ux, wn + rw * 0.96 * un
                oriented_pane(lx, Y(ym + (eave - ym) * 0.48), ln, am,
                              rw * 0.44, (eave - ym) * 0.55 * sy, thick=0.10)
        else:
            role_drum = 'gable' if white_drum else 'tower'
            col = LIME_WHITE if white_drum else STONE_MAIN
            with palette(**{role_drum: col}):
                ring_drum(role_drum, wx, wn, Y(cage_lo), Y(eave), rw, rw, sides=sides)
            ring_drum('cornice', wx, wn, Y(eave - 0.30), Y(eave), rw * 1.07, rw * 1.07, sides=12)
            for k in range(4):
                a = k * math.tau / 4.0 + math.pi / 4.0
                oriented_pane(wx + rw * 0.98 * math.cos(a), Y(eave - 1.35), wn + rw * 0.98 * math.sin(a),
                              a, 0.36 * rs, 0.94 * sy, thick=0.10)

        # Flared-eave conical Mayen slate spire
        flare_y = eave + min(0.88, (spire_tip - eave) * 0.15)
        n_sp = 10 if sides <= 8 else 12
        for k in range(n_sp):
            a0 = k * math.tau / n_sp
            a1 = (k + 1) * math.tau / n_sp
            for r0, r1, ya, yb in ((1.22, 0.95, eave - 0.08, flare_y), (0.95, 0.04, flare_y, spire_tip)):
                c.roof_plane('spire', [
                    (wx + r0 * rw * math.cos(a0), Y(ya), wn + r0 * rw * math.sin(a0)),
                    (wx + r0 * rw * math.cos(a1), Y(ya), wn + r0 * rw * math.sin(a1)),
                    (wx + r1 * rw * math.cos(a1), Y(yb), wn + r1 * rw * math.sin(a1)),
                    (wx + r1 * rw * math.cos(a0), Y(yb), wn + r1 * rw * math.sin(a0)),
                ], thickness=0.04, course=0.76, piece=1.35)

        if pinnacle_top_world is not None:
            c.drum('pinnacle', wx, wn, Y(spire_tip - 0.24), pinnacle_top_world,
                   0.105 * rs, 0.025 * rs, sides=8)

    def bay_oriel(cx, cn, w, d, foot, lo, hi, cap_tip, *, facing='n', gothic=False):
        """Bright white-plastered cantilevered bay window (Erker) jutting from dark stone."""
        for j in range(3):
            u = (j + 1) / 3.0
            ya = foot + (lo - foot) * j / 3.0
            yb = foot + (lo - foot) * u
            c.ashlar('dress', (X(cx), Y((ya + yb) * 0.5), N(cn)),
                     (w * (0.45 + 0.55 * u) * sx, (yb - ya) * sy, d * (0.45 + 0.55 * u) * sz),
                     grade='concept')
        with palette(gable=LIME_WHITE):
            shell(cx - w * 0.5, cx + w * 0.5, cn - d * 0.5, cn + d * 0.5, lo, hi,
                  role='gable', thick=0.26)
        wh = (hi - lo) * 0.54
        wy = lo + (hi - lo) * 0.54
        if facing == 'n':
            if gothic:
                for sgn in (-0.23, 0.23):
                    c.add('light', (X(cx + sgn * w), Y(wy), N(cn + d * 0.5)),
                          (w * 0.30 * sx, wh * sy, 0.14))
                c.add('tracery', (X(cx), Y(wy), N(cn + d * 0.5 + 0.02)),
                      (0.14 * sx, wh * 1.08 * sy, 0.18))
                c.arch_head('tracery', 'x', X(cx), N(cn + d * 0.5), 0.24,
                            w * 0.36 * sx, Y(wy + wh * 0.22), 0.16 * rs)
            else:
                for sgn in (-0.24, 0.24):
                    c.add('light', (X(cx + sgn * w), Y(wy), N(cn + d * 0.5)),
                          (w * 0.28 * sx, wh * 0.85 * sy, 0.14))
            for sgn in (-1.0, 1.0):
                c.add('light', (X(cx + sgn * (w * 0.5)), Y(wy), N(cn)),
                      (0.14, wh * 0.80 * sy, d * 0.42 * sz))
        else:
            c.add('light', (X(cx - w * 0.5), Y(wy), N(cn)),
                  (0.14, wh * 0.85 * sy, d * 0.46 * sz))
        pitched_roof(cx - w * 0.54, cx + w * 0.54, cn - d * 0.54, cn + d * 0.54,
                     hi - 0.06, cap_tip, axis='x', hip=0.46, overhang=0.14)

    # =========================================================================
    # 1. CRAGGY ELONGATED EIFEL SLATE ROCK SPUR & ENCLOSED COURTYARD PAVING
    # =========================================================================
    n_seg = 48
    rings = []
    # Contoured rock spur cradling every wing cleanly so no rectangular slab protrudes
    stations = [
        (0.0, 24.4, 23.6),
        (0.32, 23.2, 22.6),
        (0.64, 21.6, 21.4),
        (0.86, 20.4, 20.2),
        (1.0, 19.6, 19.2),
    ]
    for j, (yf, rx, rn) in enumerate(stations):
        ring = []
        for i in range(n_seg):
            a = math.tau * i / n_seg
            ca, sa = math.cos(a), math.sin(a)
            contour = (1.0 + 0.065 * math.sin(2.0 * a - 0.35) + 0.055 * math.cos(3.0 * a + 0.7)
                       + 0.04 * math.sin(6.0 * a + 0.2) + 0.025 * math.cos(11.0 * a))
            # Broader eastern shelf for Remise & northern shoulder for Kutscherhaus/Oberschänke
            if ca > 0.0:
                contour *= 1.06
            if sa > 0.25:
                contour *= 1.08
            if sa < -0.35:
                contour *= 1.06
            contour *= c.vary(f'crag-r-{j}-{i}', 0.038)
            yy = yf if j in (0, len(stations) - 1) else yf * c.vary(f'crag-y-{j}-{i}', 0.13)
            # The north forecourt is cut *into* the rock, three metres below
            # the Burghof. A horizontal fan cap buried the outer gate passage.
            north=rn*contour*sa
            drop=3.4*sy*np.clip((north-8.0)/4.9,0,1)
            ring.append((X(rx * contour * ca), (base-drop)*yy, N(north)))
        rings.append(ring)
    verts = sum(rings, [])
    faces = []
    for j in range(len(rings) - 1):
        for i in range(n_seg):
            a0 = j * n_seg + i
            a1 = j * n_seg + (i + 1) % n_seg
            faces.extend(((a0, a0 + n_seg, a1), (a1, a0 + n_seg, a1 + n_seg)))
    prev=(len(rings)-1)*n_seg
    for ratio in (.85,.7,.55,.4,.25):
        start=len(verts)
        for x,_,n in rings[-1]:
            nn=n*ratio;drop=3.4*sy*np.clip((nn/sz-8.0)/4.9,0,1)
            verts.append((x*ratio,base-drop,nn))
        for i in range(n_seg):
            j=(i+1)%n_seg;faces.extend(((prev+i,start+i,prev+j),(prev+j,start+i,start+j)))
        prev=start
    for i in range(1,n_seg-1):faces.extend(((0,i,i+1),(prev,prev+i+1,prev+i)))
    # Withdraw the old outcrop behind the new benches. Compress along
    # northings only, preserving the northern court and the east flank.
    # A buried lap at N=-10 ties the cut face into both granite lifts.
    def quarry(x, y, n):
        retreat = np.clip(min(x/sx + 20, 15 - x/sx) / 5, 0, 1)
        return x, y, n + max(0, -10*sz - n) * .92 * retreat

    verts = [quarry(*v) for v in verts]
    crag_mesh = trimesh.Trimesh(vertices=verts, faces=faces)
    crag_mesh.fix_normals()
    if crag_mesh.volume < 0:
        crag_mesh.invert()
    c.mesh('crag', crag_mesh)

    # Two ledges below the exposed south scarp. Each convex lift retreats
    # from the one below it; clip the outer corners beyond the quoins.
    for tier, (bottom, top, spread) in enumerate(((0, 1.9, 1.25), (1.9, 3.5, .35))):
        points = []
        for level, extra in ((bottom, .42), (top, 0)):
            d = spread + extra
            outline = [(-15.5-d, -10), (-15.5-d, -20.8-d), (-14.5-d, -21.7-d),
                       (8.9+d, -21.7-d), (10.2+d, -21-d), (10.2+d, -10)]
            points.extend((X(x), level*sy, N(n)) for x, n in outline)
        with palette(crag=(91, 88, 81, 255) if not tier else (115, 108, 97, 255)):
            c.mesh('crag', hull(points), south_ledge=tier)

    # Separate continuous strip footings: low bastion and higher house walls.
    # Extend the outside toe, keeping the inside edge under the wall skin.
    with palette(curtain=STONE_DARK):
        for name, left, right, front, rear, seat in (
            ('bastion', -14.6, 9.6, -21.2, -18.8, -4.5),
            ('platt', -14.8, -6.2, -18.8, -11, -2.6),
            ('kempenich', -1.6, 8.6, -18.6, -11.6, -2.6),
        ):
            toe = .18 * rs
            c.shell('curtain', X(left)-toe, X(right)+toe, N(front), N(rear),
                    3.5*sy, Y(seat), .72*rs, grade='concept', south_foot=name)

    # Cobblestone Inner Courtyard (Burghof) paving strictly inside the enclosing castle ring
    c.slab('terrace', X(-5.8), X(6.6), N(-12.2), N(5.8), Y(-0.35), Y(0.08), module=2.0)
    # Cobblestone north forecourt ramp between Outer Gate, Kutscherhaus, Chapel & Remise
    c.slab('terrace', X(-10.8), X(12.6), N(13.2), N(20.6), Y(-3.1), Y(-2.6), module=2.0)
    with palette(curtain=STONE_DARK):
        # Battered stone retaining walls anchoring forecourt & south bastion cleanly into the rock
        shell(-10.6, 12.6, 13.4, 20.5, -8.8, -2.9, role='curtain', thick=0.52)
        shell(12.4, 20.4, 5.2, 16.4, -8.8, -2.9, role='curtain', thick=0.52)
        # Southern bastion retaining parapet wrapping Platt-Eltz & Kempenich (Aerial south view!)
        shell(-14.6, 9.6, -21.2, -18.8, -4.5, -0.2, role='curtain', thick=0.45)

    # =========================================================================
    # 2. GROß-RODENDORF (D3) — ICONIC NORTH / NORTHEAST CROWN & 3 TURRETS
    # =========================================================================
    d3_x0, d3_x1, d3_n0, d3_n1 = -1.8, 10.2, 4.6, 14.0
    d3_lo, d3_eave, d3_ridge = -2.8, 23.8, 33.8
    with palette(hall=STONE_MAIN, tower=STONE_MAIN):
        d3_n_wins = [
            (0.24, 5.6, 7.4, 1.05, False, False),
            (0.54, 7.2, 9.0, 1.05, False, False),
            (0.22, 10.2, 12.1, 1.15, True, False),
            (0.48, 10.6, 12.5, 1.15, True, False),
            (0.76, 10.2, 12.1, 1.15, True, False),
            (0.20, 14.4, 16.4, 1.25, True, False),
            (0.45, 14.4, 16.4, 1.25, True, False),
            (0.70, 14.4, 16.4, 1.25, True, False),
            (0.88, 14.8, 16.5, 0.90, False, False),
            (0.18, 18.4, 20.3, 1.25, True, False),
            (0.44, 18.4, 20.3, 1.25, True, False),
            (0.70, 18.4, 20.3, 1.25, True, False),
        ]
        wall_with_windows('x', d3_x0, d3_x1, d3_n1 - 0.21, d3_lo, d3_eave, d3_n_wins, side=1)
        d3_s_wins = [
            (0.32, 4.0, 6.2, 1.30, True, True),
            (0.68, 4.0, 6.2, 1.30, True, True),
            (0.30, 9.5, 11.6, 1.30, True, True),
            (0.68, 9.5, 11.6, 1.30, True, True),
            (0.35, 15.2, 17.2, 1.25, True, False),
            (0.70, 15.2, 17.2, 1.25, True, False),
        ]
        wall_with_windows('x', d3_x0, d3_x1, d3_n0 + 0.21, d3_lo, d3_eave, d3_s_wins, side=-1)
        d3_e_wins = [
            (0.35, 10.5, 12.4, 1.15, True, True),
            (0.72, 10.5, 12.4, 1.15, True, True),
            (0.35, 15.2, 17.2, 1.20, True, True),
            (0.72, 15.2, 17.2, 1.20, True, True),
        ]
        wall_with_windows('z', d3_n0 + 0.42, d3_n1 - 0.42, d3_x1 - 0.21, d3_lo, d3_eave, d3_e_wins, side=1)
        wall_with_windows('z', d3_n0 + 0.42, d3_n1 - 0.42, d3_x0 + 0.21, d3_lo, d3_eave,
                          [(0.45, 16.5, 18.4, 1.10, True, False)], side=-1)

        # Crisp tight horizontal corbelled machicolation band (Bogenfries) across north & east crown
        corbel_frieze(d3_x0, d3_x1, d3_n0, d3_n1, 22.3, faces='br', step=0.68, proj=0.36)
        pitched_roof(d3_x0, d3_x1, d3_n0, d3_n1, d3_eave - 0.1, d3_ridge,
                     axis='x', hip=0.22, overhang=0.34)
        # Twin tall pale buff chimney stacks shooting up between the 3 turrets
        chimney(1.2, 11.0, 24.5, 35.1, w=1.18, d=0.94)
        chimney(7.2, 10.8, 24.5, 34.5, w=1.14, d=0.90)
        if c.line('roofline') == 'dormered-ridge':
            dormer(4.2, 7.2, 26.8, 's')
            dormer(1.5, 11.7, 26.8, 'n', w=0.98, h=1.50)
            dormer(6.9, 11.7, 26.8, 'n', w=0.98, h=1.50)

        # Projecting bright white bay oriel halfway up the north-east wall of Groß-Rodendorf
        bay_oriel(7.8, 14.4, 2.2, 1.50, 6.4, 7.9, 11.9, 15.8, facing='n', gothic=False)

    # THE THREE ICONIC RED-AND-WHITE HALF-TIMBERED CROWN ORIEL TURRETS ON GROß-RODENDORF!
    # Turret 1 (NW corner on rounded stone shaft — tallest finial crowns c.h EXACTLY!)
    oriel_turret(-1.5, 13.9, 1.58, 20.6, 22.7, 26.3, 34.9,
                 fachwerk=True, stone_shaft_lo=5.5, pinnacle_top_world=c.h, sides=8)
    # Turret 2 (North center corbelled bay turret — Finial #2)
    oriel_turret(4.2, 14.2, 1.52, 21.0, 22.9, 26.2, 34.3,
                 fachwerk=True, pinnacle_top_world=Y(35.4), sides=8)
    # Turret 3 (NE corner corbelled turret — Finial #3)
    oriel_turret(9.9, 13.8, 1.50, 20.8, 22.8, 26.1, 33.9,
                 fachwerk=True, pinnacle_top_world=Y(35.0), sides=8)

    # =========================================================================
    # 3. CHAPEL / FAHNENSAAL WING & WHITE GOTHIC CHAPEL ORIEL (NW OF RODENDORF)
    # =========================================================================
    ch_x0, ch_x1, ch_n0, ch_n1 = -8.2, -1.4, 6.0, 13.6
    with palette(hall=STONE_MAIN):
        wall_with_windows('x', ch_x0, ch_x1, ch_n1 - 0.21, -2.8, 13.4, [
            (0.28, 7.6, 9.6, 1.15, True, False),
            (0.74, 4.0, 5.8, 0.95, False, False),
        ], side=1, ward=True)
        wall_with_windows('z', ch_n0 + 0.42, ch_n1 - 0.42, ch_x0 + 0.21, -2.8, 13.4, [
            (0.45, 5.2, 7.2, 1.10, True, False),
            (0.50, 9.4, 11.2, 1.25, True, False),
        ], side=-1)
        # A processional stair under the chapel, not a claim about the historic interior.
        # Solid cross sleepers carry each full-width tread and stepped cheek stones.
        for i in range(16):
            n = 13.2 - .28*i
            top = -2.6 + 2.68*(i+1)/16
            for role, tag, left, right, low, high in (
                ('dress', 'base', -4.63, -2.67, -3.55, (top-3.71)/2),
                ('dress', 'bed', -4.63, -2.67, (top-3.71)/2, top-.16),
                ('stair', 'tread', -4.63, -2.67, top-.16, top),
                ('dress', 'west', -4.63, -4.43, top, top+.84),
                ('dress', 'east', -2.87, -2.67, top, top+.84),
            ):
                c.slab(role, X(left), X(right), N(n-.28), N(n), Y(low), Y(high),
                       module=3*sx, ascent=i, course_part=tag)
        for low, high, role in [(-3.55, -1.9, 'dress'), (-1.9, -.25, 'dress'), (-.25, .08, 'terrace')]:
            c.slab(role, X(-4.63), X(-2.67), N(5.8), N(8.72), Y(low), Y(high),
                   module=1.6, ward_landing=True)

        def passage(left, right, n, bottom, roof, name):
            mid = X((left+right)/2)
            opening = Voids(Y(bottom))
            opening.arch(X(-3.65)-mid, .99*sx, Y(bottom), Y(2.45), .2*rs, name, 'dress')
            c.run('hall', 'x', mid, N(n), X(right-left), Y(bottom), Y(roof), N(.4),
                  opening, grade='concept', ward_gate=name)

        passage(ch_x0, ch_x1, 6.2, -2.8, 13.4, 'chapel')
        shell(ch_x1 - 0.45, ch_x1, ch_n0, ch_n1, -2.8, 13.4, role='hall', thick=0.38)
        pitched_roof(ch_x0, ch_x1, ch_n0, ch_n1, 13.3, 22.8, axis='x', hip=0.47, overhang=0.32)
        # Slender ridge flèche rising off the steep pyramidal chapel roof
        fx, fn = X(-4.8), N(9.8)
        with palette(framing=RED_TIMBER):
            c.drum('framing', fx, fn, Y(22.0), Y(23.7), min(0.34 * rs, .34), min(0.34 * rs, .34), sides=6)
        for k in range(6):
            a0, a1 = k * math.tau / 6.0, (k + 1) * math.tau / 6.0
            c.roof_plane('spire', [
                (fx + 0.46 * rs * math.cos(a0), Y(23.6), fn + 0.46 * rs * math.sin(a0)),
                (fx + 0.46 * rs * math.cos(a1), Y(23.6), fn + 0.46 * rs * math.sin(a1)),
                (fx + 0.04 * rs * math.cos(a1), Y(27.0), fn + 0.04 * rs * math.sin(a1)),
                (fx + 0.04 * rs * math.cos(a0), Y(27.0), fn + 0.04 * rs * math.sin(a0)),
            ], thickness=0.035, course=0.72, piece=1.0)
    # Bright white Gothic Chapel Oriel (Kapellenerker) positioned clearly visible above Kutscherhaus!
    bay_oriel(-3.7, 14.0, 2.45, 1.75, 7.6, 9.3, 13.3, 17.1, facing='n', gothic=True)

    # Tall NW tower wing linking Chapel & Rübenach with steep hipped slate roof & 3-storey Fachwerk joint
    nw_x0, nw_x1, nw_n0, nw_n1 = -9.4, -2.0, 3.0, 8.4
    with palette(hall=STONE_WARM, gable=STONE_WARM):
        shell(nw_x0, nw_x1, nw_n0, nw_n1, 0.0, 23.6, faces='lr')
        passage(nw_x0, nw_x1, 8.2, 0, 23.6, 'landing')
        passage(nw_x0, nw_x1, 3.2, 0, 23.6, 'burghof')
        pitched_roof(nw_x0, nw_x1, nw_n0, nw_n1, 23.5, 33.4, axis='z', hip=0.34,
                     gable_role='gable', overhang=0.30)
        chimney(-3.6, 5.6, 25.0, 34.2, w=1.02, d=0.86)
        if c.line('roofline') == 'dormered-ridge':
            dormer(-8.6, 5.6, 26.2, 'w', w=1.0, h=1.45)
            dormer(-5.7, 7.6, 26.4, 'n', w=0.98, h=1.45)
    # Authentic 3-storey vertical red-and-white half-timbered stair/joint facing west (Eltz_germany_23.jpg)
    for y_lo, y_hi in ((13.8, 16.9), (16.9, 20.0), (20.0, 23.1)):
        fachwerk_box(-10.0, -9.1, 5.0, 8.2, y_lo, y_hi, faces='lfb', bays_x=1, bays_n=2, windows=True)

    # =========================================================================
    # 4. KLEIN-RODENDORF (D2 / D) — EAST COURTYARD LINK BETWEEN D3 & KEMPENICH
    # =========================================================================
    kr_x0, kr_x1, kr_n0, kr_n1 = 6.2, 14.4, -2.8, 5.4
    with palette(hall=STONE_MAIN):
        kr_e_wins = [
            (0.28, 7.5, 9.5, 1.25, True, True),
            (0.72, 7.5, 9.5, 1.25, True, True),
            (0.28, 12.2, 14.2, 1.25, True, True),
            (0.72, 12.2, 14.2, 1.25, True, True),
            (0.32, 16.8, 18.8, 1.20, True, True),
            (0.70, 16.8, 18.8, 1.20, True, True),
        ]
        wall_with_windows('z', kr_n0, kr_n1, kr_x1 - 0.21, -2.0, 21.4, kr_e_wins, side=1)
        wall_with_windows('z', kr_n0, kr_n1, kr_x0 + 0.21, -1.0, 21.4, [
            (0.35, 6.0, 8.0, 1.25, True, True),
            (0.70, 11.5, 13.5, 1.25, True, True),
        ], side=-1)
        shell(kr_x0, kr_x1, kr_n0, kr_n0 + 0.44, -2.0, 21.4, role='hall', thick=0.38)
        shell(kr_x0, kr_x1, kr_n1 - 0.44, kr_n1, -2.0, 21.4, role='hall', thick=0.38)
        pitched_roof(kr_x0, kr_x1, kr_n0, kr_n1, 21.3, 31.2, axis='z', hip=0.22, overhang=0.32)
        chimney(10.6, 1.4, 23.0, 32.6, w=1.05, d=0.90)
        if c.line('roofline') == 'dormered-ridge':
            dormer(13.2, -0.4, 24.4, 'e')
            dormer(13.2, 3.0, 24.4, 'e')
    fachwerk_box(13.8, 15.2, 0.2, 4.2, 15.8, 19.6, faces='rfb', bays_x=1, bays_n=2)
    pitched_roof(13.7, 15.3, 0.1, 4.3, 19.5, 22.0, axis='z', hip=0.28, overhang=0.14)

    # =========================================================================
    # 5. RÜBENACH HOUSE (C + C2) — WEST FLANK, WHITE TOP STOREY & TWIN TURRETS
    # =========================================================================
    ru_x0, ru_x1, ru_n0, ru_n1 = -14.2, -5.2, -9.8, 6.2
    with palette(hall=STONE_MAIN):
        ru_w_wins = [
            (0.20, 5.2, 7.0, 1.05, False, False),
            (0.45, 5.2, 7.0, 1.05, False, False),
            (0.72, 5.2, 7.0, 1.05, False, False),
            (0.22, 9.6, 11.8, 1.35, True, True),
            (0.50, 9.6, 11.8, 1.35, True, True),
            (0.78, 9.6, 11.8, 1.35, True, True),
            (0.22, 14.4, 16.6, 1.35, True, True),
            (0.50, 14.4, 16.6, 1.35, True, True),
            (0.78, 14.4, 16.6, 1.35, True, True),
        ]
        wall_with_windows('z', ru_n0, ru_n1, ru_x0 + 0.21, -2.2, 19.8, ru_w_wins, side=-1)
        ru_e_wins = [
            (0.28, 4.5, 6.5, 1.30, True, True),
            (0.68, 4.5, 6.5, 1.30, True, True),
            (0.28, 10.0, 12.0, 1.30, True, True),
            (0.68, 10.0, 12.0, 1.30, True, True),
            (0.28, 15.2, 17.2, 1.30, True, False),
            (0.68, 15.2, 17.2, 1.30, True, False),
        ]
        wall_with_windows('z', ru_n0, ru_n1, ru_x1 - 0.21, -1.2, 19.8, ru_e_wins, side=1)
        shell(ru_x0, ru_x1, ru_n0, ru_n0 + 0.44, -2.2, 19.8, role='hall', thick=0.38)
        shell(ru_x0, ru_x1, ru_n1 - 0.44, ru_n1, -2.2, 19.8, role='hall', thick=0.38)
        fachwerk_box(-15.3, -14.0, 1.0, 3.2, 9.2, 12.2, faces='lfb', bays_x=1, bays_n=1, windows=True)
        pitched_roof(-15.4, -14.0, 0.9, 3.3, 12.1, 13.9, axis='z', hip=0.32, overhang=0.12)

    # Signature bright WHITE cantilevered top storey of Rübenach (unmasked west windows!)
    corbel_frieze(ru_x0, ru_x1, ru_n0, ru_n1, 19.3, faces='l', step=0.72, proj=0.36)
    with palette(hall=LIME_WHITE, gable=LIME_WHITE):
        ru_top_wins = [
            (0.24, 20.9, 22.6, 1.15, False, False),
            (0.50, 20.9, 22.6, 1.15, False, False),
            (0.76, 20.9, 22.6, 1.15, False, False),
        ]
        wall_with_windows('z', ru_n0 - 0.15, ru_n1 + 0.15, ru_x0 - 0.32 + 0.19, 19.8, 24.0,
                          ru_top_wins, role='gable', side=-1, thick=0.38)
        # Leave out 'l' face so the recessed dark windows on the white west facade stay crisp!
        shell(ru_x0 - 0.32, ru_x1 + 0.12, ru_n0 - 0.15, ru_n1 + 0.15, 19.8, 24.0,
              role='gable', thick=0.36, faces='fbr')
        pitched_roof(ru_x0 - 0.35, ru_x1 + 0.15, ru_n0 - 0.18, ru_n1 + 0.18,
                     23.9, 32.4, axis='z', hip=0.18, gable_role='gable', overhang=0.34)
        dormer(-12.6, -2.0, 26.2, 'w', w=2.2, h=2.7)
        if c.line('roofline') == 'dormered-ridge':
            dormer(-12.8, 3.0, 26.6, 'w', w=1.05, h=1.55)
            dormer(-12.8, -6.5, 26.6, 'w', w=1.05, h=1.55)
        chimney(-9.6, 4.4, 25.0, 33.4, w=1.05, d=0.88)
        chimney(-9.6, -7.8, 25.0, 33.0, w=1.05, d=0.88)

    # TWIN BRIGHT WHITE ROUND CORNER TURRETS crowning Rübenach's west parapet!
    # NW white turret gets Finial #4
    oriel_turret(-14.3, 5.8, 1.46, 18.2, 19.8, 25.5, 32.4,
                 fachwerk=False, white_drum=True, pinnacle_top_world=Y(33.7), sides=12)
    oriel_turret(-14.3, -9.3, 1.42, 18.2, 19.8, 25.2, 31.8,
                 fachwerk=False, white_drum=True, pinnacle_top_world=None, sides=12)

    # =========================================================================
    # 6. PLATT-ELTZ (A) — WARM GOLDEN-OCHRE ROMANESQUE KEEP AT SOUTHWEST
    # =========================================================================
    with palette(hall=STONE_WARM):
        shell(-13.6, -6.4, -11.4, -9.4, -1.6, 18.4, role='hall', thick=0.40)
        pitched_roof(-13.6, -6.4, -11.4, -9.4, 18.3, 22.8, axis='x', hip=0.25, overhang=0.22)

    pl_x0, pl_x1, pl_n0, pl_n1 = -14.8, -6.2, -18.8, -11.0
    with palette(hall=OCHRE_KEEP, tower=OCHRE_KEEP, gable=OCHRE_KEEP):
        pl_w_wins = [
            (0.32, 9.0, 11.2, 1.35, True, True),
            (0.68, 9.0, 11.2, 1.35, True, True),
            (0.32, 14.2, 16.4, 1.35, True, True),
            (0.68, 14.2, 16.4, 1.35, True, True),
            (0.34, 19.0, 20.6, 1.05, False, True),
            (0.68, 19.0, 20.6, 1.05, False, True),
        ]
        wall_with_windows('z', pl_n0, pl_n1, pl_x0 + 0.22, -2.6, 23.6, pl_w_wins, side=-1, thick=0.44)
        pl_s_wins = [
            (0.34, 10.5, 12.6, 1.25, True, True),
            (0.68, 10.5, 12.6, 1.25, True, True),
            (0.34, 16.0, 18.0, 1.25, True, True),
            (0.68, 16.0, 18.0, 1.25, True, True),
        ]
        wall_with_windows('x', pl_x0, pl_x1, pl_n0 + 0.22, -2.6, 23.6, pl_s_wins, side=-1, thick=0.44)
        wall_with_windows('z', pl_n0 + 0.44, pl_n1 - 0.44, pl_x1 - 0.22, -2.6, 23.6,
                          [(0.50, 14.5, 16.6, 1.25, True, True)], side=1, thick=0.44)
        shell(pl_x0, pl_x1, pl_n1 - 0.44, pl_n1, -2.6, 23.6, role='hall', thick=0.42)
        pitched_roof(pl_x0, pl_x1, pl_n0, pl_n1, 23.5, 31.8, axis='z', hip=0.24, overhang=0.34)
        chimney(-12.6, -15.0, 24.5, 32.4, w=1.02, d=0.88)
        chimney(-8.2, -14.8, 24.5, 32.0, w=0.98, d=0.85)
    oriel_turret(-14.6, -18.5, 1.18, 20.6, 22.1, 24.8, 29.8,
                 fachwerk=True, pinnacle_top_world=None, sides=8)

    # =========================================================================
    # 7. KEMPENICH HOUSES (B, B2-B6) — EAST / SOUTHEAST FACHWERK & STAIR TOWER
    # =========================================================================
    ke_x0, ke_x1, ke_n0, ke_n1 = 5.6, 14.8, -13.2, -2.4
    with palette(hall=STONE_WARM):
        ke_e_wins = [
            (0.54, 5.5, 7.6, 1.25, True, True),
            (0.80, 5.5, 7.6, 1.25, True, True),
            (0.24, 11.2, 13.3, 1.25, True, True),
            (0.54, 11.2, 13.3, 1.25, True, True),
            (0.80, 11.2, 13.3, 1.25, True, True),
        ]
        wall_with_windows('z', ke_n0, ke_n1, ke_x1 - 0.21, -2.6, 16.5, ke_e_wins, side=1, service=True)
        from .kempenich import family_house
        family_house(c, X, Y, N)
        shell(ke_x0, ke_x1, ke_n0, ke_n0 + 0.44, -2.6, 16.5, role='hall', thick=0.38)
        shell(ke_x0, ke_x1, ke_n1 - 0.44, ke_n1, -2.6, 16.5, role='hall', thick=0.38)

    # Prominent 2-storey red-and-white half-timbered upper section of Kempenich
    fachwerk_box(ke_x0 - 0.15, ke_x1 + 0.25, ke_n0 - 0.15, ke_n1 + 0.15, 16.5, 20.3,
                 faces='fblr', bays_x=3, bays_n=4, windows=True)
    fachwerk_box(ke_x0 - 0.22, ke_x1 + 0.32, ke_n0 - 0.20, ke_n1 + 0.20, 20.3, 24.0,
                 faces='fblr', bays_x=3, bays_n=4, windows=True)
    with palette(gable=LIME_WHITE):
        # Iconic south half-timbered gable only; north end joins cleanly against Klein-Rodendorf
        pitched_roof(ke_x0 - 0.22, ke_x1 + 0.32, ke_n0 - 0.20, ke_n1 + 0.20, 23.9, 32.8,
                     axis='z', hip=0.0, gable_role='gable', overhang=0.36, timber_ends=('s',))
        chimney(10.2, -7.8, 25.5, 33.8, w=1.08, d=0.90)
        if c.line('roofline') == 'dormered-ridge':
            dormer(13.6, -5.0, 26.4, 'e')
            dormer(13.6, -10.5, 26.4, 'e')
            dormer(6.8, -7.8, 26.4, 'w')

    # Kempenich South Hall (B + B5) & Stepped South Bastion Wing (B2)
    ks_x0, ks_x1, ks_n0, ks_n1 = -1.6, 8.6, -18.6, -11.6
    with palette(hall=STONE_WARM):
        wall_with_windows('x', ks_x0, ks_x1, ks_n0 + 0.21, -2.6, 18.8, [
            (0.28, 6.5, 8.6, 1.25, True, True),
            (0.68, 6.5, 8.6, 1.25, True, True),
            (0.28, 12.2, 14.3, 1.25, True, True),
            (0.68, 12.2, 14.3, 1.25, True, True),
        ], side=-1)
        shell(ks_x0, ks_x1, ks_n0 + 0.40, ks_n1, -2.6, 18.8, role='hall', thick=0.38)
        pitched_roof(ks_x0, ks_x1, ks_n0, ks_n1, 18.7, 27.0, axis='x', hip=0.22, overhang=0.30)
        chimney(3.6, -15.0, 20.0, 28.4, w=1.00, d=0.86)
        shell(2.4, 9.2, -21.0, -16.8, -3.4, 12.6, role='hall', thick=0.40)
        pitched_roof(2.4, 9.2, -21.0, -16.8, 12.5, 18.6, axis='x', hip=0.28, overhang=0.24)
        shell(-6.4, -1.4, -15.4, -12.6, -1.8, 10.6, role='curtain', thick=0.42)
        pitched_roof(-6.4, -1.4, -15.4, -12.6, 10.5, 13.6, axis='x', hip=0.25, overhang=0.18)

    # Kempenich Octagonal Courtyard Stair Tower (Treppenturm) inside the southern Burghof
    stx, stn, str_r = X(3.65), N(-7.8), 1.75 * rs
    with palette(tower=STONE_WARM):
        ring_drum('tower', stx, stn, Y(14.35), Y(22.2), str_r, str_r, sides=8)
        ring_drum('cornice', stx, stn, Y(21.8), Y(22.3), str_r * 1.07, str_r * 1.07, sides=8)
        for j in range(4, 6):
            a = j * 0.72 + 0.4
            oriented_pane(stx + str_r * 0.98 * math.cos(a), Y(3.2 + j * 3.6), stn + str_r * 0.98 * math.sin(a),
                          a, 0.42 * rs, 1.05 * sy, thick=0.10)
    for k in range(8):
        a0, a1 = k * math.tau / 8.0, (k + 1) * math.tau / 8.0
        c.roof_plane('spire', [
            (stx + 1.15 * str_r * math.cos(a0), Y(22.2), stn + 1.15 * str_r * math.sin(a0)),
            (stx + 1.15 * str_r * math.cos(a1), Y(22.2), stn + 1.15 * str_r * math.sin(a1)),
            (stx + 0.05 * str_r * math.cos(a1), Y(29.8), stn + 0.05 * str_r * math.sin(a1)),
            (stx + 0.05 * str_r * math.cos(a0), Y(29.8), stn + 0.05 * str_r * math.sin(a0)),
        ], thickness=0.04, course=0.72, piece=1.35)

    # =========================================================================
    # 8. OUTER BAILEY — NORTH GATEHOUSE (KUTSCHERHAUS), OBERSCHÄNKE & REMISE
    # =========================================================================
    # A. Kutscherhaus / North Gatehouse ([i]) — stepped lower & west to reveal Gothic Chapel Oriel
    gx = -8.8
    throat = min(1.2 * sx, 1.24)
    kh_x0, kh_x1, kh_n0, kh_n1 = -11.4, -5.8, 15.0, 20.6
    with palette(hall=STONE_DARK, gable=STONE_DARK):
        # Through carriageway: two independent arch rings under the chamber.
        for end, n in [('court', 15.2), ('bridge', 20.4)]:
            door = Voids(Y(-3.2))
            door.arch(X(gx + 8.6), throat, Y(-3.2), Y(-.25), .22*rs, end, 'dress')
            c.run('hall', 'x', X(-8.6), N(n), X(5.6), Y(-3.2), Y(1.7),
                  N(.4), door, grade='concept', carriage=end)
        wall_with_windows('x', kh_x0, kh_x1, kh_n1 - 0.20, 1.7, 8.4, [
            (0.32, 2.2, 3.8, 0.92, False, True),
            (0.68, 2.2, 3.8, 0.92, False, True),
            (0.42, 5.4, 7.0, 0.96, False, True),
        ], side=1)
        wall_with_windows('z', kh_n0 + 0.40, kh_n1 - 0.40, kh_x0 + 0.20, -3.2, 8.4, [
            (0.35, 2.6, 4.2, 0.92, False, True),
            (0.70, 5.4, 7.0, 0.92, False, True),
        ], side=-1)
        wall_with_windows('z', kh_n0 + 0.40, kh_n1 - 0.40, kh_x1 - 0.20, -3.2, 8.4, [
            (0.50, 3.6, 5.2, 0.96, False, True),
        ], side=1)
        c.run('hall', 'x', X(-8.6), N(15.2), X(5.6), Y(1.7), Y(8.4), N(.4), grade='concept')
        pitched_roof(kh_x0, kh_x1, kh_n0, kh_n1, 8.3, 14.2, axis='z', hip=0.0,
                     gable_role='gable', overhang=0.26)
        chimney(-9.6, 16.4, 9.6, 15.2, w=0.88, d=0.78)
    # Iconic Kutscherhaus NE red-and-white half-timbered corner oriel turret — Finial #5!
    oriel_turret(-6.0, 20.3, 1.18, 5.4, 6.8, 9.7, 16.6,
                 fachwerk=True, pinnacle_top_world=Y(17.7), sides=8)

    # B. Oberschänke (Northwest lower stone tower-house, OSM way 232357193)
    ob_x0, ob_x1, ob_n0, ob_n1 = -15.4, -10.4, 10.2, 15.4
    with palette(hall=STONE_DARK):
        wall_with_windows('z', ob_n0, ob_n1, ob_x0 + 0.20, -3.2, 7.4, [
            (0.34, 1.6, 3.2, 0.92, False, False),
            (0.68, 4.4, 6.0, 1.00, False, True),
        ], side=-1)
        wall_with_windows('x', ob_x0 + 0.40, ob_x1 - 0.40, ob_n1 - 0.20, -3.2, 7.4, [
            (0.50, 3.6, 5.2, 1.00, False, True),
        ], side=1)
        shell(ob_x0 + 0.40, ob_x1, ob_n0, ob_n1 - 0.40, -3.2, 7.4, role='hall', thick=0.38)
        pitched_roof(ob_x0, ob_x1, ob_n0, ob_n1, 7.3, 13.4, axis='z', hip=0.34, overhang=0.24)
        chimney(-12.9, 12.8, 8.8, 14.2, w=0.88, d=0.80)
        shell(-12.2, -10.2, 14.6, 16.4, -3.2, 5.4, role='hall', thick=0.36)
        pitched_roof(-12.2, -10.2, 14.6, 16.4, 5.3, 7.2, axis='z', hip=0.22, overhang=0.14)

    # C. East Remise / Coach House & Terrace Bastion (OSM ways 238981207 & 604621401)
    re_x0, re_x1, re_n0, re_n1 = 12.4, 19.6, 5.8, 16.2
    with palette(hall=STONE_DARK, curtain=STONE_DARK):
        wall_with_windows('x', re_x0, re_x1, re_n1 - 0.20, -3.2, 6.6, [
            (0.32, 1.6, 3.2, 1.02, False, True),
            (0.70, 1.6, 3.2, 1.02, False, True),
        ], side=1)
        wall_with_windows('z', re_n0 + 0.40, re_n1 - 0.40, re_x1 - 0.20, -3.2, 6.6, [
            (0.28, 1.6, 3.2, 1.02, False, True),
            (0.68, 1.6, 3.2, 1.02, False, True),
        ], side=1)
        shell(re_x0, re_x1 - 0.40, re_n0, re_n1 - 0.40, -3.2, 6.6, role='hall', thick=0.38)
        pitched_roof(re_x0, re_x1, re_n0, re_n1, 6.5, 13.0, axis='z', hip=0.24, overhang=0.26)
        shell(12.0, 16.6, 11.4, 16.6, -3.2, 7.8, role='hall', thick=0.38)
        pitched_roof(12.0, 16.6, 11.4, 16.6, 7.7, 14.0, axis='x', hip=0.26, overhang=0.22)
        if c.line('roofline') == 'dormered-ridge':
            dormer(18.4, 8.8, 8.9, 'e', w=0.95, h=1.42)
            dormer(18.4, 13.2, 8.9, 'e', w=0.95, h=1.42)
            dormer(14.3, 15.5, 10.1, 'n', w=0.92, h=1.38)

        # Lower terrace retaining parapet walls wrapping the east & north forecourt
        shell(19.4, 20.6, 4.2, 16.8, -3.6, 0.8, role='curtain', thick=0.36)
        shell(-6.0, 19.6, 16.4, 17.6, -3.6, 0.6, role='curtain', thick=0.36)
        # Signature small round corner bastion turret rooted cleanly into the rock cliff
        bx, bn, br = X(20.4), N(16.6), 1.42 * rs
        ring_drum('tower', bx, bn, Y(-8.8), Y(3.2), br, br, sides=10)
        ring_drum('cornice', bx, bn, Y(2.9), Y(3.3), br * 1.07, br * 1.07, sides=10)
        for k in range(10):
            a0, a1 = k * math.tau / 10.0, (k + 1) * math.tau / 10.0
            c.roof_plane('spire', [
                (bx + 1.18 * br * math.cos(a0), Y(3.2), bn + 1.18 * br * math.sin(a0)),
                (bx + 1.18 * br * math.cos(a1), Y(3.2), bn + 1.18 * br * math.sin(a1)),
                (bx + 0.05 * br * math.cos(a1), Y(6.5), bn + 0.05 * br * math.sin(a1)),
                (bx + 0.05 * br * math.cos(a0), Y(6.5), bn + 0.05 * br * math.sin(a0)),
            ], thickness=0.04, course=0.65, piece=1.1)

    # =========================================================================
    # 9. OUTER GATE PORTAL (ÄUßERES BURGTOR) & STONE ARCHED APPROACH BRIDGE
    # =========================================================================
    gw, gd = 5.4, 2.9
    gn0, gn1 = 20.6, 23.4
    gap_w = 2 * throat / sx  # arch spandrels remain hand-set at every envelope
    pier_w = (gw - gap_w) * 0.5
    gate_spring, gate_eave, gate_ridge = -0.3, 2.5, 4.9
    with palette(gate=STONE_DARK, dress=STONE_MAIN):
        for sgn in (-1.0, 1.0):
            px0 = gx + sgn * (gap_w * 0.5 + pier_w * 0.5) - pier_w * 0.5
            shell(px0, px0 + pier_w, gn0, gn1, -8.8, gate_eave, role='gate', thick=0.38)
        for en in (gn0 + 0.24, gn1 - 0.24):
            c.arch_head('gate', 'x', X(gx), N(en), 0.48 * sz, gap_w * 0.5 * sx,
                        Y(gate_spring), 0.24 * rs, voussoir_role='dress')
        shell(gx - gw * 0.5, gx + gw * 0.5, gn0, gn1, gate_spring + gap_w * 0.5 + 0.18,
              gate_eave, role='gate', thick=0.36)
        # Four equal rises from the first bridge deck to the forecourt flags.
        # A continuous stone causeway carries the three exposed treads.
        c.core(X(gx)-throat, X(gx)+throat, 0, Y(-3.4),
                      N(gn0), N(23.3), role='gate')
        for k in range(3):
            c.slab('stair', X(gx)-throat, X(gx)+throat, N(gn0+.9*k), N(gn0+.9*(k+1)),
                   Y(-3.4), Y(-2.77-.17*k), module=1.4, causeway=k)
        pitched_roof(gx - gw * 0.5, gx + gw * 0.5, gn0, gn1, gate_eave - 0.05, gate_ridge,
                     axis='x', hip=0.28, overhang=0.26)
        # Retaining stone rampart wall joining the outer gate cleanly to the north forecourt
        shell(gx + gw * 0.5 - 0.2, -4.6, 19.4, 21.2, -8.8, -0.2, role='curtain', thick=0.40)

    # Long Four-Arch Stone Parapet Approach Bridge running north along x = -8.8 (cleared road corridor)
    br_w = 3.2 * sx
    br_n0, br_n1 = 23.3, 36.1
    bays = 4
    run_n = (br_n1 - br_n0) / bays
    with palette(dress=STONE_DARK, stair=(144, 138, 126, 255)):
        for bay in range(bays):
            na = br_n0 + bay * run_n
            nb = na + run_n
            nm = (na + nb) * 0.5
            deck_y = -3.3 - 0.36 * bay
            deck_world = Y(deck_y)
            # Keep arch_r + ring <= 1.25*rs so spandrel courses stay human-scale even at 1.2x scale
            arch_r = min(run_n * sz * 0.34, 1.02 * rs, deck_world * 0.44)
            ring_w = 0.20 * rs
            spring_world = max(0.8 * sy, deck_world - arch_r - 0.36 * sy)
            for sgn in (-1.0, 1.0):
                cross_x = X(gx) + sgn * (br_w * 0.5 - 0.26 * sx)
                c.arch_head('dress', 'z', N(nm), cross_x, 0.50 * sx, arch_r, spring_world, ring_w)
                for end_s in (-1.0, 1.0):
                    p0, p1 = sorted((N(nm) + end_s * arch_r, N(nm) + end_s * run_n * sz * 0.5))
                    if p1 - p0 > 0.08:
                        c.ashlar('dress', (cross_x, spring_world * 0.5, (p0 + p1) * 0.5),
                                 (0.50 * sx, spring_world, p1 - p0), axis='z', grade='concept')
                    if run_n * sz * 0.5 > arch_r + ring_w:
                        s0, s1 = sorted((N(nm) + end_s * (arch_r + ring_w),
                                         N(nm) + end_s * run_n * sz * 0.5))
                        if s1 - s0 > 0.08:
                            c.ashlar('dress', (cross_x, (deck_world + spring_world) * 0.5, (s0 + s1) * 0.5),
                                     (0.50 * sx, deck_world - spring_world, s1 - s0),
                                     axis='z', grade='concept')
                c.ashlar('dress', (cross_x, deck_world + 0.46 * sy, N(nm)),
                         (0.38 * sx, 0.92 * sy, run_n * sz), axis='z', grade='concept')
            c.slab('stair', X(gx) - br_w * 0.5 + 0.05, X(gx) + br_w * 0.5 - 0.05,
                   N(na), N(nb), deck_world - 0.24 * sy, deck_world + 0.02 * sy, module=1.4)

            if bay:
                # Break the old 360 mm drop at each span joint.
                c.slab('stair', X(gx)-sx, X(gx)+sx, N(na), N(na+.55),
                       deck_world+.02*sy, deck_world+.20*sy, module=1.4, bridge_step=bay)

        # Stepped stone descent to Y=0 at the northern bridgehead
        end_deck = Y(-3.3 - 0.36 * (bays - 1))
        steps = max(10, math.ceil(end_deck / 0.28))
        step_d = 1.65 * sz / steps
        for k in range(steps):
            st_top = end_deck * (steps - k) / steps
            st_bot = end_deck * (steps - k - 1) / steps
            zn = N(br_n1) + (k + 0.5) * step_d
            c.slab('stair', X(gx) - br_w * 0.46, X(gx) + br_w * 0.46,
                   zn - step_d * 0.52, zn + step_d * 0.52, st_bot, st_top, module=1.4)
            if st_bot > 0.05:
                c.ashlar('dress', (X(gx), st_bot * 0.5, zn),
                         (br_w * 0.88, st_bot, step_d * 1.04), axis='x', grade='concept')

    # =========================================================================
    from .river_kitchen import cookhouse
    cookhouse(c, X, Y, N)
    from .river_gallery import gallery
    gallery(c, X, Y, N)
    from .eltz_bakery import bakery
    bakery(c, X, Y, N)
    from .eltz_toll import treasury
    treasury(c, X, Y, N, pitched_roof)
    from .eltz_banquet import banquet
    banquet(c, X, Y, N, pitched_roof)
    from .eltz_mint import mint
    mint(c, X, Y, N, pitched_roof)
    from .wollhof import exchange
    exchange(c, X, Y, N, pitched_roof)
    from .muenzhaus import strike
    strike(c, X, Y, N, pitched_roof)
    from .weinhaus import vintage
    vintage(c, X, Y, N, pitched_roof)
    from .federspiel import flight
    flight(c, X, Y, N, pitched_roof)
    from .schatz import treasury
    treasury(c, X, Y, N, pitched_roof)
    from .zeughaus import armoury
    armoury(c, X, Y, N, pitched_roof)
    from .thalermill import mint as thalermill
    thalermill(c, X, Y, N, pitched_roof)
    from .eidburg import regalia
    regalia(c, X, Y, N, pitched_roof)
    from .gericht import tribunal
    tribunal(c, X, Y, N, pitched_roof)
    from .lanzen import armoury
    armoury(c, X, Y, N, pitched_roof)
    from .kasse import accounts
    accounts(c, X, Y, N, pitched_roof)
    from .schoeffen import hearing
    hearing(c, X, Y, N, pitched_roof)
    from .herdburg import feast
    feast(c, X, Y, N, pitched_roof)

    # 10. REFLECT NORTH-POSITIVE PLAN INTO GLTF (-Z = NORTH, +X = EAST)
    # =========================================================================
    for p in c.placements:
        x, y, z = p.position
        p.position = (x, y, -z)
        if p.block_type == 'MESH':
            p.parameters['vertices'] = [[a, b, -d] for a, b, d in p.parameters['vertices']]
            p.parameters['faces'] = [f[::-1] for f in p.parameters['faces']]

    return c.document(dict(
        study=c.form.name,
        summit=base,
        plan_source='Franz Bock (1875) & OSM contributors; see docs/BURG_ELTZ.md',
    ))


def south_bearing(parts):
    """Follow the three strip foundations down to the convex ledge faces."""
    from scipy.spatial import ConvexHull
    from .grammar import Bounds, TOL, paved_below

    lifts = {p.parameters['south_ledge']: p for p in parts if 'south_ledge' in p.parameters}
    stones = [(p.parameters['south_foot'], Bounds.of(p)) for p in parts if 'south_foot' in p.parameters]
    if set(lifts) != {0, 1} or {key for key, _ in stones} != {'platt', 'kempenich', 'bastion'}:
        return False
    roof = None
    level = 0
    for tier in (0, 1):
        p = lifts[tier]
        vertices = np.asarray(p.parameters['vertices']) * p.dimensions + p.position
        if abs(vertices[:, 1].min() - level) > TOL:
            return False
        if roof is not None and not covered(vertices[abs(vertices[:, 1]-level) < TOL][:, [0, 2]], roof):
            return False
        level = vertices[:, 1].max()
        roof = ConvexHull(vertices[abs(vertices[:, 1]-level) < TOL][:, [0, 2]]).equations
    # The bastion may have just one course. Check its head joint too,
    # otherwise a missing stone need not leave another footing unsupported.
    sx = lifts[0].dimensions[0] / 29.04
    sz = lifts[0].dimensions[2] / 13.37
    sy = level / 3.5
    for key, left, right, front, rear, seat in (
        ('bastion', -14.6, 9.6, 21.2, 18.8, 4.3),
        ('platt', -14.8, -6.2, 18.8, 11, 6.2),
        ('kempenich', -1.6, 8.6, 18.6, 11.6, 6.2),
    ):
        row = [b for name, b in stones if name == key]
        x0, x1, z0, z1 = left*sx, right*sx, rear*sz, front*sz
        t = .45 * min(sx, sz)
        for a, b, c, d in ((x0,x1,z0,z0+t), (x0,x1,z1-t,z1), (x0,x0+t,z0,z1), (x1-t,x1,z0,z1)):
            if not paved_below(Bounds((a, seat*sy, c), (b, seat*sy+1, d)), row):
                return False
    beds = [b for _, b in stones]
    for b in beds:
        if abs(b.low[1]-level) < TOL:
            if not covered([(x, z) for x in (b.low[0], b.high[0]) for z in (b.low[2], b.high[2])], roof):
                return False
        elif not paved_below(b, beds):
            return False
    return True


def covered(points, equations):
    """Half-plane test on the horizontal convex bed, not its bounding box."""
    from .grammar import TOL
    return np.all(np.asarray(points) @ equations[:, :2].T + equations[:, 2] <= TOL)


def carriage_route():
    """Clear walking prisms from the bridge deck to the lower court (default metres)."""
    from .grammar import Bounds

    def lane(a, b, y):
        return Bounds((-9.55, y, -b), (-8.05, y+2.1, -a))

    yield lane(13.7, 20.6, 6.2)
    for k in range(3):
        yield lane(20.6+.9*k, 21.5+.9*k, 6.03-.17*k)
    for bay in range(4):
        n = 23.3+3.2*bay
        y = 5.52-.36*bay
        if bay:
            yield lane(n, n+.55, y+.18)
        yield lane(n+(.55 if bay else 0), n+3.2, y)


def ward_route():
    """Dogleg from carriage_route through the chapel undercroft to the Burghof."""
    from .grammar import Bounds
    yield Bounds((-9.35, 6.2, -14.85), (-3.1, 8.3, -13.75))
    yield Bounds((-4.2, 6.2, -14.85), (-3.1, 8.3, -13.2))
    for i in range(16):
        z = -13.2 + .28*i
        y = 6.2 + 2.68*(i+1)/16
        yield Bounds((-4.2, y, z), (-3.1, y+2.1, z+.28))
    yield Bounds((-4.2, 8.88, -8.72), (-3.1, 10.98, -1))
