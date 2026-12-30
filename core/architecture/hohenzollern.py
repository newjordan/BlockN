"""Reference-grounded exterior study of today's Burg Hohenzollern (1850-1867).

Plan coordinates are authored in canonical metres for the default 68 x 48 x 50 m
envelope (approx. 0.45x uniform scale of the ~159 x 114 m mountaintop fortress
and ~80 m vertical relief from Adlertor road to Bischofsturm finial):
  - X increases East, N increases North, Y increases Up from Y=0 ground plane.
  - Before returning, N is reflected into glTF -Z so +X is East and -Z is North,
    matching neuschwanstein.py and burgeltz.py.
  - The documented Zeller Horn postcard view sits at geographic azimuth ~145 deg
    (SSE, BlockN (+X, +Z)), looking NNW (~325 deg) across the south bastions,
    spiral ramp portal, inner arcade, both chapels, royal wings and crown towers.

Footprint, bastions, 4-turn Prittwitz spiral approach, U-shaped royal wings,
dual chapels (15th-c. Catholic St. Michaels-Kapelle in pale weathered limestone
vs. Stueler's Neo-Gothic Protestant Christuskapelle in warm golden sandstone),
five main towers (Bischofsturm, Kaiserturm, Markgrafenturm, Michaelsturm,
flat-crowned Wartturm) and detached four-turreted Torturm follow OpenStreetMap
outlines and photogrammetric height ratios from Zeller Horn and aerial views
(see docs/HOHENZOLLERN.md).
"""
from contextlib import contextmanager
import math
import numpy as np
import trimesh

from . import castleworks
from .historic import Voids, hull, oriented_profile

_UNIT_CUBE = trimesh.creation.box()


def compose(c):
    """Build Burg Hohenzollern onto Composer ``c`` and return its BuildDocument."""
    sx, sy, sz = c.w / 68.0, c.h / 48.0, c.d / 50.0
    rs = min(sx, sz)
    X = lambda x: x * sx
    N = lambda n: n * sz
    Y = lambda y: y * sy
    summit = Y(10.8)  # Plateau/skirt datum below lower SE ramp foot

    warm = c.variant == 'warm-ivory'
    SANDSTONE = (218, 188, 140, 255) if warm else (194, 154, 102, 255)
    SANDSTONE_WARM = (226, 196, 148, 255) if warm else (204, 164, 112, 255)
    BASTION_STONE = (184, 162, 126, 255) if warm else (162, 138, 104, 255)
    BASTION_DARK = (166, 146, 114, 255) if warm else (144, 122, 92, 255)
    MEDIEVAL_GREY = (186, 181, 168, 255) if warm else (166, 162, 150, 255)
    MEDIEVAL_TRIM = (170, 164, 152, 255) if warm else (148, 144, 134, 255)
    RED_SANDSTONE = (172, 100, 80, 255) if warm else (154, 86, 68, 255)
    PALE_BALUSTRADE = (232, 227, 214, 255) if warm else (222, 216, 202, 255)
    DRESS_BUFF = (222, 196, 152, 255) if warm else (204, 174, 128, 255)
    SLATE_ROOF = (52, 62, 74, 255)
    SLATE_SPIRE = (44, 54, 66, 255)
    PATINA_GREEN = (82, 112, 98, 255)
    FLECHE_BRONZE = (122, 102, 82, 255) if warm else (106, 88, 70, 255)
    PAVING_COURT = (172, 166, 154, 255) if warm else (158, 152, 140, 255)
    PAVING_BASTION = (160, 154, 140, 255) if warm else (146, 140, 128, 255)
    RAMP_COBBLE = (152, 146, 134, 255) if warm else (138, 132, 120, 255)
    TURF_GARDEN = (92, 110, 68, 255)

    c.PALETTE.update(
        crag=(98, 94, 84, 255),
        terrace=PAVING_BASTION,
        hall=SANDSTONE,
        tower=SANDSTONE,
        curtain=BASTION_STONE,
        gate=BASTION_STONE,
        gable=SANDSTONE_WARM,
        cornice=DRESS_BUFF,
        dress=DRESS_BUFF,
        sill=DRESS_BUFF,
        tracery=DRESS_BUFF,
        framing=(108, 70, 44, 255),
        roof=SLATE_ROOF,
        spire=SLATE_SPIRE,
        light=(32, 40, 48, 255),
        pinnacle=(188, 150, 76, 255),
        stair=RAMP_COBBLE,
    )

    @contextmanager
    def palette(**overrides):
        saved = {k: c.PALETTE[k] for k in overrides}
        c.PALETTE.update(overrides)
        try:
            yield
        finally:
            c.PALETTE.update(saved)

    # =========================================================================
    # GEOMETRY HELPERS (watertight, human-scale masonry & clean rotation)
    # =========================================================================
    def oak_deck(x0, x1, z0, z1, y0, y1):
        # Separate full-length baulks span the approach to the gate.
        count = math.ceil((x1-x0)/.27)
        for i in range(count):
            c.member('framing', x0+(x1-x0)*i/count, x0+(x1-x0)*(i+1)/count,
                     y0, y1, z0, z1, construction='gate deck')

    def rotate_slice(start, deg, cx, cn):
        """Rigidly rotate placements[start:] about canonical (cx, cn) by deg (+CCW in E-N)."""
        if abs(deg) < 1e-6:
            return
        rad = math.radians(deg)
        ca, sa = math.cos(rad), math.sin(rad)
        ox, on = X(cx), N(cn)
        for p in c.placements[start:]:
            old = np.asarray(p.position, dtype=float)
            dims = np.asarray(p.dimensions, dtype=float)
            q = p.parameters
            if p.block_type == 'MESH' and 'vertices' in q:
                verts = np.asarray(q['vertices'], dtype=float) * dims + old
            else:
                verts = _UNIT_CUBE.vertices * dims + old
                q['faces'] = _UNIT_CUBE.faces.tolist()
                p.block_type = 'MESH'
            dx = verts[:, 0] - ox
            dz = verts[:, 2] - on
            verts[:, 0] = ox + dx * ca - dz * sa
            verts[:, 2] = on + dx * sa + dz * ca
            lo, hi = verts.min(axis=0), verts.max(axis=0)
            mid = (lo + hi) * 0.5
            ext = np.maximum(hi - lo, 1e-5)
            p.position = tuple(float(v) for v in mid)
            p.dimensions = tuple(float(v) for v in ext)
            q['vertices'] = ((verts - mid) / ext).tolist()
            if q.get('unit') in {'ashlar', 'sill', 'jamb'}:
                q['unit'] = 'profile_course'
                q.pop('axis', None)

    def coursed_segment(role, p0, p1, y0, y1, thick=0.46, *, crenel=False,
                        merlon_h=0.72, merlon_w=0.68, crenel_w=0.44, coping=False):
        """Coursed running-bond stone wall between canonical 2D points p0 and p1."""
        ax, an = X(p0[0]), N(p0[1])
        bx, bn = X(p1[0]), N(p1[1])
        dx, dn = bx - ax, bn - an
        length = math.hypot(dx, dn)
        if length < 0.08 or y1 <= y0 + 0.02:
            return
        tx, tn = dx / length, dn / length
        nx, nn = -tn, tx
        ht = min(thick * rs, 0.52) * 0.5
        ya_w, yb_w = Y(y0), Y(y1)
        height_w = yb_w - ya_w
        rows = max(1, math.ceil(height_w / 0.68))
        cols = max(1, math.ceil(length / 0.96))
        host = c.host(role)

        def emit_block(r, t0, t1, lo_y, hi_y, hh=ht, unit='profile_course', course=0):
            pts = []
            for t in (t0, t1):
                px = ax + dx * t
                pn = an + dn * t
                for s in (-1.0, 1.0):
                    for yy in (lo_y, hi_y):
                        pts.append((px + s * hh * nx, yy, pn + s * hh * nn))
            c.mesh(r, hull(pts), construction='ashlar running bond', unit=unit,
                   course=course, host_id=host)

        for j in range(rows):
            lo_y = ya_w + height_w * j / rows
            hi_y = ya_w + height_w * (j + 1) / rows
            if cols == 1:
                cuts = [0.0, 1.0]
            elif j % 2 == 1:
                cuts = [0.0] + [(i + 0.5) / cols for i in range(cols)] + [1.0]
            else:
                cuts = [i / cols for i in range(cols + 1)]
            for t0, t1 in zip(cuts, cuts[1:]):
                if (t1 - t0) * length > 0.05:
                    emit_block(role, t0, t1, lo_y, hi_y, course=j)

        if coping:
            cc = max(1, math.ceil(length / 0.96))
            for k in range(cc):
                emit_block('cornice', k / cc, (k + 1) / cc, yb_w, yb_w + 0.22 * sy,
                           hh=ht * 1.18, course=rows)
        if crenel:
            pitch = (merlon_w + crenel_w) * rs
            count = max(2, int(round(length / max(pitch, 0.45))))
            mh = min(merlon_h * sy, 0.74)
            for k in range(count):
                t0 = k / count
                t1 = min(1.0, (k + 0.56) / count)
                if (t1 - t0) * length > 0.14:
                    emit_block(role, t0, t1, yb_w, yb_w + mh, hh=ht * 0.92, course=rows + 1)

    def battered_bastion_seg(role, p0, p1, y0, y1, thick=0.52, batter_out=0.45,
                             coping=True, crenel=False):
        """Battered fortress escarpment wall (foot projects outward along right-hand normal)."""
        ax, an = X(p0[0]), N(p0[1])
        bx, bn = X(p1[0]), N(p1[1])
        dx, dn = bx - ax, bn - an
        length = math.hypot(dx, dn)
        if length < 0.08 or y1 <= y0 + 0.05:
            return
        tx, tn = dx / length, dn / length
        ox, on = tn, -tx
        th = min(thick * rs, 0.50)
        bat = min(batter_out * rs, 0.46)
        ya_w, yb_w = Y(y0), Y(y1)
        height_w = yb_w - ya_w
        rows = max(2, math.ceil(height_w / 0.68))
        cols = max(1, math.ceil(length / 0.84))
        host = c.host(role)

        for j in range(rows):
            u0, u1 = j / rows, (j + 1) / rows
            lo_y = ya_w + height_w * u0
            hi_y = ya_w + height_w * u1
            out0 = bat * (1.0 - u0)
            out1 = bat * (1.0 - u1)
            if cols == 1:
                cuts = [0.0, 1.0]
            elif j % 2 == 1:
                cuts = [0.0] + [(i + 0.5) / cols for i in range(cols)] + [1.0]
            else:
                cuts = [i / cols for i in range(cols + 1)]
            for t0, t1 in zip(cuts, cuts[1:]):
                if (t1 - t0) * length <= 0.05:
                    continue
                pts = []
                for t in (t0, t1):
                    px, pn = ax + dx * t, an + dn * t
                    for yy, out_d in ((lo_y, out0), (hi_y, out1)):
                        pts.append((px + out_d * ox, yy, pn + out_d * on))
                        pts.append((px - th * ox, yy, pn - th * on))
                c.mesh(role, hull(pts), construction='ashlar running bond',
                       unit='profile_course', course=j, host_id=host)
        if coping:
            cc = max(1, math.ceil(length / 0.92))
            for k in range(cc):
                t0, t1 = k / cc, (k + 1) / cc
                pts = []
                for t in (t0, t1):
                    px, pn = ax + dx * t, an + dn * t
                    for yy in (yb_w, yb_w + 0.24 * sy):
                        pts.append((px + 0.14 * rs * ox, yy, pn + 0.14 * rs * on))
                        pts.append((px - (th + 0.08 * rs) * ox, yy, pn - (th + 0.08 * rs) * on))
                c.mesh('cornice', hull(pts), construction='ashlar running bond',
                       unit='profile_course', course=rows, host_id=host)
            coursed_segment(role, p0, p1, y1 + 0.20, y1 + 0.84, thick=0.38,
                            crenel=crenel, coping=not crenel)

    def ear_clip_tris(pts_2d):
        """Ear-clipping triangulation of a simple CCW 2D polygon."""
        n = len(pts_2d)
        idx = list(range(n))
        tris = []

        def cross2(o, a, b):
            return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

        def pt_in_tri(p, a, b, d):
            return (cross2(a, b, p) >= -1e-9 and cross2(b, d, p) >= -1e-9
                    and cross2(d, a, p) >= -1e-9)

        guard = 0
        while len(idx) > 3 and guard < n * n + 10:
            guard += 1
            clipped = False
            m = len(idx)
            for i in range(m):
                ia, ib, ic = idx[(i - 1) % m], idx[i], idx[(i + 1) % m]
                a, b, d = pts_2d[ia], pts_2d[ib], pts_2d[ic]
                if cross2(a, b, d) <= 1e-9:
                    continue
                if any(pt_in_tri(pts_2d[k], a, b, d) for k in idx if k not in (ia, ib, ic)):
                    continue
                tris.append((ia, ib, ic))
                idx.pop(i)
                clipped = True
                break
            if not clipped:
                break
        if len(idx) == 3:
            tris.append((idx[0], idx[1], idx[2]))
        return tris

    def poly_terrace(poly_2d, y0, y1, role='terrace'):
        """Watertight polygonal slab from y0 to y1 supporting concave star bastions."""
        pts = [(X(x), N(n)) for x, n in poly_2d]
        n = len(pts)
        if n < 3:
            return
        area2 = sum(pts[i][0] * pts[(i + 1) % n][1] - pts[(i + 1) % n][0] * pts[i][1] for i in range(n))
        if area2 < 0:
            pts = list(reversed(pts))
        tris = ear_clip_tris(pts)
        ya_w, yb_w = Y(y0), Y(y1)
        verts = [(x, ya_w, z) for x, z in pts] + [(x, yb_w, z) for x, z in pts]
        faces = []
        for a, b, d in tris:
            faces.append((a, d, b))
            faces.append((a + n, b + n, d + n))
        for i in range(n):
            j = (i + 1) % n
            faces.append((i, j, j + n))
            faces.append((i, j + n, i + n))
        mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=True)
        mesh.fix_normals()
        if mesh.volume < 0:
            mesh.invert()
        c.mesh(role, mesh)

    def offset_polygon_ccw(poly, dist):
        """Mitered inward (<0) or outward (>0) offset of a CCW 2D polygon, clamped safely."""
        n = len(poly)
        out = []
        for i in range(n):
            p_prev = poly[(i - 1) % n]
            p_curr = poly[i]
            p_next = poly[(i + 1) % n]
            e1x, e1y = p_curr[0] - p_prev[0], p_curr[1] - p_prev[1]
            e2x, e2y = p_next[0] - p_curr[0], p_next[1] - p_curr[1]
            l1, l2 = math.hypot(e1x, e1y), math.hypot(e2x, e2y)
            # Outward right normals for CCW polygon
            n1x, n1y = e1y / l1, -e1x / l1
            n2x, n2y = e2y / l2, -e2x / l2
            bx, by = n1x + n2x, n1y + n2y
            bl = math.hypot(bx, by)
            if bl < 1e-4:
                bx, by = n1x, n1y
                scale = dist
            else:
                bx, by = bx / bl, by / bl
                dot = max(0.45, bx * n1x + by * n1y)
                scale = dist / dot
            out.append((p_curr[0] + bx * scale, p_curr[1] + by * scale))
        return out

    def plane(face, role='roof', course=0.66, piece=1.9, thickness=0.06):
        c.roof_plane(role, [(X(x), Y(y), N(n)) for x, y, n in face],
                     thickness=thickness, course=course, piece=piece)

    def ring_drum(role, wx, wn, y0_w, y1_w, r0, r1=None, sides=12):
        """Radial coursed stone ring when wide enough, else stacked human-scale lathe drums."""
        r1 = r0 if r1 is None else r1
        if max(r0, r1) > 0.92:
            th = min(0.34, min(r0, r1) * 0.40)
            if min(r0, r1) - th > 0.08:
                c.ring(role, wx, wn, r0, th, y0_w, y1_w, top_radius=r1, grade='concept')
                return
        c.lathe(role, wx, wn, [(y0_w, r0), (y1_w, r1)], sides=sides, course=0.68)

    def pointed_pane(axis, along, cross, sill_w, spring_w, tip_w, half_w, sign):
        """Pointed Gothic glass pane recessed behind reveal; sliced to stay <= 2.2 m tall."""
        thick = 0.09
        body_h = spring_w - sill_w
        if body_h > 0.08:
            castleworks.casement(c, axis, along, cross - sign * .14, sill_w, spring_w, half_w)
        arch_h = max(0.10, tip_w - spring_w)
        poly = [(-half_w, spring_w), (half_w, spring_w)]
        for i in range(1, 4):
            u = i / 4.0
            poly.append((half_w * (1.0 - u * u), spring_w + arch_h * math.sin(u * math.pi * 0.5)))
        poly.append((0.0, tip_w))
        for i in range(3, 0, -1):
            u = i / 4.0
            poly.append((-half_w * (1.0 - u * u), spring_w + arch_h * math.sin(u * math.pi * 0.5)))
        c.mesh('light', oriented_profile(poly, thick, axis, along, cross - sign * 0.14))

    def oriented_pane(wx, wy, wn, angle, width_w, height_w, thick=0.11):
        """Thin glazing pane aligned tangent to a cylindrical/octagonal tower."""
        rows = max(1, math.ceil(height_w / 2.0))
        nx, nz = math.cos(angle), math.sin(angle)
        tx, tz = -nz, nx
        hw, ht = width_w * 0.5, thick * 0.5
        for k in range(rows):
            ya = wy - height_w * 0.5 + height_w * k / rows
            yb = wy - height_w * 0.5 + height_w * (k + 1) / rows
            pts = [(wx + sw * hw * tx + st * ht * nx, yy, wn + sw * hw * tz + st * ht * nz)
                   for sw in (-1.0, 1.0) for yy in (ya, yb) for st in (-1.0, 1.0)]
            c.mesh('light', hull(pts))

    def facade_run(axis, a0, a1, cross, y0, y1, bays, levels, *, role='hall', side=1,
                   thick=0.40, paired=False, red_trim=False, pointed=False, crenel_top=False,
                   max_win_h=2.8, sill_frac=0.26, win_frac=None, edge_margin=0.34):
        """Coursed stone wall with real recessed openings, sills, mullions and optional battlements."""
        scale, trans = (sx, sz) if axis == 'x' else (sz, sx)
        length = (a1 - a0) * scale
        mid = (a0 + a1) * scale * 0.5
        cw = cross * trans
        t = min(thick * rs, 0.44, length * 0.25)
        voids = Voids(Y(y0))
        pitch = (y1 - y0) / max(1, levels)
        bay_span = length / max(1, bays)
        wf = win_frac if win_frac is not None else (0.56 if pointed else 0.48)
        valid = []
        for j in range(levels):
            sill_c = y0 + (j + sill_frac) * pitch
            win_h = min(pitch * wf, max_win_h)
            spring_c = sill_c + win_h * 0.72
            if sill_c - y0 < 0.30 or y1 - (sill_c + win_h) < 0.32:
                continue
            for k in range(bays):
                ca = a0 + (k + 0.5) * (a1 - a0) / bays
                if paired:
                    half = min(0.24 * scale, bay_span * 0.14)
                    offs = (-half - 0.11 * scale, half + 0.11 * scale)
                else:
                    half = min((0.38 if pointed else 0.30) * scale, bay_span * 0.23)
                    offs = (0.0,)
                for off in offs:
                    at_w = ca * scale + off
                    if at_w - half < a0 * scale + edge_margin * scale or at_w + half > a1 * scale - edge_margin * scale:
                        continue
                    sill_w = Y(sill_c)
                    spr_w = Y(spring_c)
                    head_h = min(half * (1.35 if pointed else 0.85), (Y(y1) - spr_w) * 0.78)
                    if pointed:
                        voids.rect(at_w - mid, 2.0 * half, sill_w, (spr_w - sill_w) + head_h, f'w{j}-{k}-{off:.2f}')
                    else:
                        ring_w = min(0.14 * rs, half * 0.45)
                        if spr_w + half + ring_w < Y(y1) - 0.18 * sy:
                            voids.arch(at_w - mid, half, sill_w, spr_w, ring_w, f'a{j}-{k}-{off:.2f}', 'dress')
                        else:
                            voids.rect(at_w - mid, 2.0 * half, sill_w, spr_w - sill_w, f'r{j}-{k}-{off:.2f}')
                    valid.append((at_w, sill_w, spr_w, spr_w + head_h, half))
        c.run(role, axis, mid, cw, length, Y(y0), Y(y1), t, voids, grade='standard')
        trim_col = RED_SANDSTONE if red_trim else c.PALETTE['dress']
        with palette(dress=trim_col, sill=trim_col, tracery=trim_col):
            for at_w, sill_w, spr_w, tip_w, half in valid:
                pointed_pane(axis, at_w, cw, sill_w, spr_w, tip_w, half, side)
                s_c = cw + side * (t * 0.5 + 0.04)
                s_dims = (2.0 * half + 0.16 * scale, 0.14 * sy, 0.18 * trans)
                s_pos = (at_w, sill_w - 0.06 * sy, s_c) if axis == 'x' else (s_c, sill_w - 0.06 * sy, at_w)
                c.add('sill', s_pos, s_dims if axis == 'x' else (s_dims[2], s_dims[1], s_dims[0]))
                if pointed or red_trim:
                    # Slice slender mullions vertically so tall Gothic lancets stay <= 1.5 m per piece
                    h_tot = tip_w - sill_w
                    m_rows = max(1, math.ceil(h_tot / 1.45))
                    m_c = cw + side * (t * 0.22)
                    for mr in range(m_rows):
                        mya = sill_w + h_tot * mr / m_rows
                        myb = sill_w + h_tot * (mr + 1) / m_rows
                        m_dims = (0.09 * scale, myb - mya, 0.14 * trans)
                        m_pos = (at_w, (mya + myb) * 0.5, m_c) if axis == 'x' else (m_c, (mya + myb) * 0.5, at_w)
                        c.add('tracery', m_pos, m_dims if axis == 'x' else (m_dims[2], m_dims[1], m_dims[0]))
        if crenel_top:
            c.crenellate(role, axis, a0 * scale, a1 * scale, cw + side * 0.05 * trans,
                         Y(y1), min(0.32 * rs, t), merlon=0.68 * rs, crenel=0.42 * rs,
                         height=min(0.68 * sy, 0.74), grade='standard')

    def gable_wall(axis, at_cross, c0, c1, y0, peak, role='gable', thick=0.34):
        """Coursed triangular masonry gable wall."""
        scale, trans = (sx, sz) if axis == 'x' else (sz, sx)
        width = c1 - c0
        mid = (c0 + c1) * 0.5
        rows = max(3, math.ceil((peak - y0) * sy / 0.68))
        t = min(thick * rs, 0.40)
        for j in range(rows):
            u0, u1 = j / rows, (j + 1) / rows
            w_row = width * (1.0 - u0)
            cols = max(1, math.ceil(w_row * scale / 0.96))
            for k in range(cols):
                f0, f1 = k / cols, (k + 1) / cols
                poly = [((mid + width * (1.0 - u) * (f - 0.5)) * scale, Y(y0 + (peak - y0) * u))
                        for f, u in ((f0, u0), (f1, u0), (f1, u1), (f0, u1))]
                if j == rows - 1:
                    poly.pop()
                c.mesh(role, oriented_profile(poly, t, axis, 0.0, at_cross * trans))

    def pitched_roof(x0, x1, n0, n1, eave, ridge, *, axis='x', hip=0.0,
                     gable_role='gable', overhang=0.22):
        """Steep slate pitched roof (gabled when hip=0, hipped when hip>0)."""
        cx, cn = (x0 + x1) * 0.5, (n0 + n1) * 0.5
        w, d = x1 - x0, n1 - n0
        ox, on = overhang, overhang
        if axis == 'x':
            r0, r1 = x0 + hip * w, x1 - hip * w
            plane([(x0 - ox, eave, n0 - on), (x1 + ox, eave, n0 - on), (r1, ridge, cn), (r0, ridge, cn)])
            plane([(x1 + ox, eave, n1 + on), (x0 - ox, eave, n1 + on), (r0, ridge, cn), (r1, ridge, cn)])
            if hip > 1e-3:
                plane([(x0 - ox, eave, n1 + on), (x0 - ox, eave, n0 - on), (r0, ridge, cn)])
                plane([(x1 + ox, eave, n0 - on), (x1 + ox, eave, n1 + on), (r1, ridge, cn)])
            else:
                for ex in (x0 + 0.16, x1 - 0.16):
                    gable_wall('z', ex, n0, n1, eave, ridge, role=gable_role)
        else:
            r0, r1 = n0 + hip * d, n1 - hip * d
            plane([(x0 - ox, eave, n1 + on), (x0 - ox, eave, n0 - on), (cx, ridge, r0), (cx, ridge, r1)])
            plane([(x1 + ox, eave, n0 - on), (x1 + ox, eave, n1 + on), (cx, ridge, r1), (cx, ridge, r0)])
            if hip > 1e-3:
                plane([(x0 - ox, eave, n0 - on), (x1 + ox, eave, n0 - on), (cx, ridge, r0)])
                plane([(x1 + ox, eave, n1 + on), (x0 - ox, eave, n1 + on), (cx, ridge, r1)])
            else:
                for en in (n0 + 0.16, n1 - 0.16):
                    gable_wall('x', en, x0, x1, eave, ridge, role=gable_role)

    def dormer_lucarne(cx, cn, y_base, side_n, w=0.90, h=1.45):
        """Slender Neo-Gothic slate roof lucarne (active under dormered-ridge)."""
        hw, hd = w * 0.5, 0.55
        c.shell('gable', X(cx - hw), X(cx + hw), N(cn - hd), N(cn + hd),
                Y(y_base - 0.2), Y(y_base + h * 0.65), min(0.24 * rs, hw * sx * 0.4), grade='standard')
        face_n = cn + side_n * hd
        c.add('light', (X(cx), Y(y_base + h * 0.30), N(face_n)),
              (min(w * 0.42 * sx, 0.55), h * 0.48 * sy, 0.09))
        peak = y_base + h
        plane([(cx - hw - 0.08, y_base + h * 0.62, cn - hd - 0.08),
               (cx - hw - 0.08, y_base + h * 0.62, cn + hd + 0.08),
               (cx, peak, cn + hd + 0.08), (cx, peak, cn - hd - 0.08)], role='spire', course=0.55, piece=1.1)
        plane([(cx + hw + 0.08, y_base + h * 0.62, cn + hd + 0.08),
               (cx + hw + 0.08, y_base + h * 0.62, cn - hd - 0.08),
               (cx, peak, cn - hd - 0.08), (cx, peak, cn + hd + 0.08)], role='spire', course=0.55, piece=1.1)

    def chimney_stack(cx, cn, y0, y1):
        """Tall sandstone palace chimney with moulded cap."""
        hw = 0.36
        c.shell('cornice', X(cx - hw), X(cx + hw), N(cn - hw), N(cn + hw),
                Y(y0), Y(y1), min(0.22 * rs, hw * rs * 0.55), grade='standard')
        c.add('dress', (X(cx), Y(y1 + 0.10), N(cn)), (hw * 2.4 * sx, 0.22 * sy, hw * 2.4 * sz))

    def conical_spire(wx, wn, y0_w, y1_w, r_base, sides=12, role='spire', flare_h=0.55):
        """Steep slate conical/faceted spire with subtle bell-cast eave flare."""
        mid_y = y0_w + min(flare_h * sy, (y1_w - y0_w) * 0.15)
        profile = [(y0_w, r_base * 1.15), (mid_y, r_base * 0.92), (y1_w, max(0.04, r_base * 0.035))]
        for (ya, ra), (yb, rb) in zip(profile, profile[1:]):
            for k in range(sides):
                a0, a1 = k * math.tau / sides, (k + 1) * math.tau / sides
                face = [
                    (wx + ra * math.cos(a0), ya, wn + ra * math.sin(a0)),
                    (wx + ra * math.cos(a1), ya, wn + ra * math.sin(a1)),
                    (wx + rb * math.cos(a1), yb, wn + rb * math.sin(a1)),
                    (wx + rb * math.cos(a0), yb, wn + rb * math.sin(a0)),
                ]
                c.roof_plane(role, face, thickness=0.05, course=0.68, piece=1.35)

    def crown_tower(cx, cn, radius, y_foot, y_corbel, y_eave, y_spire, pinnacle_y=None,
                    *, sides=14, win_rows=3, red_frames=True):
        """Major round sandstone corner tower (Markgrafenturm, Kaiserturm)."""
        wx, wn = X(cx), N(cn)
        r = radius * rs
        ap = math.cos(math.pi / sides)
        ring_drum('tower', wx, wn, Y(y_foot), Y(y_corbel), r, r, sides=sides)
        ring_drum('cornice', wx, wn, Y(y_corbel), Y(y_corbel + 0.65), r, r * 1.13, sides=sides)
        for k in range(sides):
            ang = k * math.tau / sides
            bx, bn = wx + r * 1.03 * math.cos(ang), wn + r * 1.03 * math.sin(ang)
            c.add('dress', (bx, Y(y_corbel + 0.15), bn), (0.24 * rs, 0.62 * sy, 0.24 * rs))
        ring_drum('tower', wx, wn, Y(y_corbel + 0.65), Y(y_eave), r * 1.10, r * 1.10, sides=sides)
        ring_drum('cornice', wx, wn, Y(y_eave - 0.28), Y(y_eave), r * 1.16, r * 1.16, sides=sides)
        win_col = RED_SANDSTONE if red_frames else c.PALETTE['dress']
        with palette(dress=win_col):
            for row in range(win_rows):
                wy = Y(y_foot + 2.2 + (y_corbel - y_foot - 3.4) * (row + 0.5) / max(1, win_rows))
                for k in range(6):
                    ang = k * math.tau / 6.0 + 0.28 * (row % 2)
                    oriented_pane(wx + r * ap * math.cos(ang), wy, wn + r * ap * math.sin(ang),
                                  ang, 0.44 * rs, 0.96 * sy, thick=0.14)
                    c.add('dress', (wx + r * 1.04 * math.cos(ang), wy - 0.52 * sy, wn + r * 1.04 * math.sin(ang)),
                          (0.46 * rs, 0.14 * sy, 0.46 * rs))
            gy = Y(y_corbel + 0.65 + (y_eave - y_corbel - 0.95) * 0.5)
            for k in range(8):
                ang = k * math.tau / 8.0
                oriented_pane(wx + r * 1.10 * ap * math.cos(ang), gy, wn + r * 1.10 * ap * math.sin(ang),
                              ang, 0.30 * rs, 0.66 * sy, thick=0.14)
        conical_spire(wx, wn, Y(y_eave), Y(y_spire), r * 1.12, sides=sides)
        if pinnacle_y is not None:
            r_fin = min(0.13 * rs, 0.20)
            c.drum('pinnacle', wx, wn, Y(y_spire) - 0.22 * sy, pinnacle_y, r_fin, 0.022, sides=8)

    def slender_turret(cx, cn, radius, y_foot, y_eave, y_spire, *, pinnacle_y=None,
                       sides=8, spire_role='spire', corbel=True):
        """Slender needle stair turret / corner tourelle (Treppentuermchen / Ecktuerme)."""
        wx, wn = X(cx), N(cn)
        r = radius * rs
        if corbel:
            c.lathe('cornice', wx, wn, [(Y(y_foot), r * 0.48), (Y(y_foot + 0.95), r)], sides=sides, course=0.55)
            shaft_lo = y_foot + 0.95
        else:
            shaft_lo = y_foot
        ring_drum('tower', wx, wn, Y(shaft_lo), Y(y_eave), r, r, sides=sides)
        c.lathe('cornice', wx, wn, [(Y(y_eave - 0.22), r * 1.10), (Y(y_eave), r * 1.12)], sides=sides, course=0.45)
        ap = math.cos(math.pi / sides)
        for k in range(4):
            ang = k * math.tau / 4.0 + 0.4
            oriented_pane(wx + r * ap * math.cos(ang), Y(y_eave - 0.85), wn + r * ap * math.sin(ang),
                          ang, min(0.24 * rs, r * 0.55), 0.58 * sy, thick=0.14)
        conical_spire(wx, wn, Y(y_eave), Y(y_spire), r * 1.08, sides=sides, role=spire_role, flare_h=0.35)
        if pinnacle_y is not None:
            c.drum('pinnacle', wx, wn, Y(y_spire) - 0.16 * sy, pinnacle_y, min(0.09 * rs, 0.18), 0.02, sides=8)
        else:
            c.drum('dress', wx, wn, Y(y_spire) - 0.12 * sy, Y(y_spire) + 0.34 * sy,
                   min(0.07 * rs, 0.14), 0.02, sides=6)

    def bartizan(cx, cn, y_base, y_top, radius=0.66):
        """Slender projecting open-crenellated bastion sentry turret (Scharwachttuermchen)."""
        wx, wn = X(cx), N(cn)
        r = radius * rs
        with palette(tower=BASTION_STONE, cornice=DRESS_BUFF):
            c.lathe('cornice', wx, wn, [(Y(y_base - 1.5), r * 0.38), (Y(y_base), r)], sides=8, course=0.60)
            c.lathe('tower', wx, wn, [(Y(y_base), r), (Y(y_top - 0.25), r)], sides=8, course=0.62)
            c.lathe('cornice', wx, wn, [(Y(y_top - 0.25), r * 1.12), (Y(y_top + 0.02), r * 1.12)], sides=8, course=0.40)
            for k in range(6):
                a = k * math.tau / 6.0
                c.add('tower', (wx + r * 0.90 * math.cos(a), Y(y_top + 0.20), wn + r * 0.90 * math.sin(a)),
                      (0.24 * rs, 0.42 * sy, 0.24 * rs))
            ap = math.cos(math.pi / 8.0)
            for k in range(4):
                a = k * math.tau / 4.0 + 0.35
                oriented_pane(wx + r * ap * math.cos(a), Y((y_base + y_top) * 0.5),
                              wn + r * ap * math.sin(a), a, 0.16 * rs, 0.48 * sy, thick=0.14)

    # =========================================================================
    # 1. ZOLLERBERG BEDROCK CRAG — EXACT STAR-BASTION CONTOUR SUBSTRATE
    # =========================================================================
    # Exact scaled OSM outer fortress ring (CCW in E-N, S=0.45 around OSM centroid).
    UPPER_BASTION_RING = [
        (-35.4, -1.4),  # 0: Scharfeck-Bastei SW tip
        (-27.7, -4.1),  # 1: Scharfeck south flank
        (-26.7, -2.8),  # 2: Curtain re-entrant below Markgrafenturm
        (-15.1, -8.4),  # 3: Garten-Bastei west corner
        (-15.9, -9.5),  # 4: Garten-Bastei SW corner
        (-13.7, -12.6), # 5: Garten-Bastei south tip
        (-8.9, -12.3),  # 6: Garten-Bastei east face
        (-6.7, -12.1),  # 7: St. Michaels-Bastei NW angle (with bartizan)
        (2.4, -19.6),   # 8: St. Michaels-Bastei south salient
        (13.2, -16.8),  # 9: South bastion face west of ramp portal
        (23.5, -13.4),  # 10: South bastion face east of ramp portal
        (31.2, -11.8),  # 11: Schnarrwacht-Bastei SW neck
        (35.8, -11.3),  # 12: Schnarrwacht-Bastei SE corner (with bartizan)
        (35.6, -7.8),   # 13: Schnarrwacht-Bastei east tip
        (33.7, -4.9),   # 14: Schnarrwacht-Bastei NE corner
        (32.1, -6.0),   # 15: East curtain re-entrant
        (25.7, 3.4),    # 16: Curtain south of Neue Bastei
        (27.5, 4.9),    # 17: Neue Bastei SE angle
        (24.9, 14.7),   # 18: Neue Bastei NE tip (with bartizan)
        (15.2, 13.8),   # 19: Neue Bastei NW angle
        (15.4, 11.2),   # 20: North curtain east end
        (-8.6, 20.2),   # 21: North curtain west end (below North Wing)
        (-10.4, 23.4),  # 22: Fuchsloch-Bastei east shoulder
        (-16.9, 25.5),  # 23: Fuchsloch-Bastei north apex (with bartizan)
        (-23.3, 18.8),  # 24: Fuchsloch-Bastei west shoulder
        (-35.8, 14.2),  # 25: Spitz NW apex (with bartizan)
        (-33.5, 5.7),   # 26: West curtain between Spitz and Scharfeck
    ]

    # Build the watertight bedrock crag directly from offset contours of the exact
    # star-bastion polygon: wider below Y=11 to root into the wooded hillside,
    # tucked INSIDE (-1.4 m) above Y=11 so living rock supports every salient
    # cleanly without ever bulging out in front of the golden sandstone bastions!
    crag_poly_0 = offset_polygon_ccw(UPPER_BASTION_RING, +2.8)   # Y = 0.0 (broad hill root)
    crag_poly_1 = offset_polygon_ccw(UPPER_BASTION_RING, +1.5)   # Y = 5.5 (mid cliff)
    crag_poly_2 = offset_polygon_ccw(UPPER_BASTION_RING, +0.4)   # Y = 10.6 (bastion footing ledge)
    crag_poly_3 = offset_polygon_ccw(UPPER_BASTION_RING, -1.2)   # Y = 12.2 (tucked inside masonry)
    crag_poly_4 = offset_polygon_ccw(UPPER_BASTION_RING, -1.8)   # Y = 18.5 (courtyard substrate)
    crag_layers_pts = [
        (0.0, crag_poly_0),
        (5.5, crag_poly_1),
        (10.6, crag_poly_2),
        (12.2, crag_poly_3),
        (18.5, crag_poly_4),
    ]
    cn_pts = len(UPPER_BASTION_RING)
    crag_rings = []
    for li, (cy, poly) in enumerate(crag_layers_pts):
        ring = []
        for k, (px_c, pn_c) in enumerate(poly):
            jitter_y = 0.0 if li in (0, 3, 4) else c.vary(f'crag-y-{li}-{k}', 0.08) * cy - cy
            ring.append((X(px_c), Y(max(0.1, cy + jitter_y) if li > 0 else 0.0), N(pn_c)))
        crag_rings.append(ring)
    c_verts = sum(crag_rings, [])
    c_faces = []
    for li in range(len(crag_rings) - 1):
        for k in range(cn_pts):
            a = li * cn_pts + k
            b = li * cn_pts + (k + 1) % cn_pts
            c_faces.extend(((a, b, a + cn_pts), (b, b + cn_pts, a + cn_pts)))
    # Exact ear-clipped caps on bottom (Y=0) and top (Y=18.5) keep the concave star crag manifold!
    bot_tris = ear_clip_tris([(X(x), N(n)) for x, n in crag_poly_0])
    top_tris = ear_clip_tris([(X(x), N(n)) for x, n in crag_poly_4])
    top_off = (len(crag_rings) - 1) * cn_pts
    for a, b, d in bot_tris:
        c_faces.append((a, d, b))
    for a, b, d in top_tris:
        c_faces.append((top_off + a, top_off + b, top_off + d))
    crag_mesh = trimesh.Trimesh(vertices=c_verts, faces=c_faces, process=True)
    crag_mesh.fix_normals()
    if crag_mesh.volume < 0:
        crag_mesh.invert()
    c.mesh('crag', crag_mesh)

    # =========================================================================
    # 2. STAR-FORTRESS BASTION RING (BASTIONIERUNGSRING) & CORNER BARTIZANS
    # =========================================================================
    def bastion_top(pt):
        if pt[0] > 18.0:
            return 20.3
        if pt[0] > 8.0:
            u = (pt[0] - 8.0) / 10.0
            return 21.2 - 0.9 * u
        return 21.2

    with palette(curtain=BASTION_STONE, cornice=DRESS_BUFF):
        m_pts = len(UPPER_BASTION_RING)
        for i in range(m_pts):
            p0 = UPPER_BASTION_RING[i]
            p1 = UPPER_BASTION_RING[(i + 1) % m_pts]
            yt = min(bastion_top(p0), bastion_top(p1))
            y_foot = 10.2  # Plunges cleanly into the Y=10.6 bedrock ledge & treeline!
            if i == 9:
                def lerp(t):
                    return (p0[0] + (p1[0] - p0[0]) * t, p0[1] + (p1[1] - p0[1]) * t)
                battered_bastion_seg('curtain', p0, lerp(0.41), 10.2, 20.6, thick=0.52, batter_out=0.45)
                battered_bastion_seg('curtain', lerp(0.67), p1, 10.2, 20.4, thick=0.52, batter_out=0.45)
                # Vaulted Spiral Ramp Portal Arch + signature PALE LIMESTONE BALUSTRADE above!
                pm = lerp(0.54)
                p_ang = math.degrees(math.atan2(p1[1] - p0[1], p1[0] - p0[0]))
                p_start = len(c.placements)
                pw = math.hypot(p1[0] - p0[0], p1[1] - p0[1]) * 0.27
                px0, pn0 = pm
                voids = Voids(Y(13.8))
                arch_half = min(0.90 * sx, pw * 0.35 * sx)
                voids.arch(0.0, arch_half, Y(13.8), Y(15.9), 0.22 * rs, 'ramp-portal', 'dress')
                c.run('curtain', 'x', X(px0), N(pn0), pw * sx, Y(13.8), Y(20.4), 0.52 * rs,
                      voids, grade='standard')
                # Solid stone apron below portal threshold down to Y=10.2
                c.shell('curtain', X(px0 - pw * 0.5), X(px0 + pw * 0.5),
                        N(pn0 - 0.32), N(pn0 + 0.32), Y(10.2), Y(13.9), 0.30 * rs, grade='standard')
                pointed_pane('x', X(px0), N(pn0 + 0.14), Y(13.8), Y(15.9), Y(15.9) + arch_half,
                             arch_half * 0.96, -1)
                for sgn in (-1.0, 1.0):
                    c.shell('dress', X(px0 + sgn * pw * 0.44 - 0.26), X(px0 + sgn * pw * 0.44 + 0.26),
                            N(pn0 - 0.48), N(pn0 + 0.22), Y(13.6), Y(20.6), 0.20 * rs, grade='standard')
                with palette(dress=PALE_BALUSTRADE, cornice=PALE_BALUSTRADE):
                    c.shell('cornice', X(px0 - pw * 0.52), X(px0 + pw * 0.52),
                            N(pn0 - 0.44), N(pn0 + 0.14), Y(20.35), Y(20.65), 0.18 * rs, grade='standard')
                    c.shell('cornice', X(px0 - pw * 0.52), X(px0 + pw * 0.52),
                            N(pn0 - 0.44), N(pn0 + 0.14), Y(21.25), Y(21.48), 0.18 * rs, grade='standard')
                    for kb in range(7):
                        bx_l = px0 + pw * ((kb + 0.5) / 7.0 - 0.5) * 0.92
                        c.add('dress', (X(bx_l), Y(20.95), N(pn0 - 0.16)),
                              (0.16 * sx, 0.62 * sy, 0.22 * sz))
                rotate_slice(p_start, p_ang, px0, pn0)
            else:
                battered_bastion_seg('curtain', p0, p1, y_foot, yt, thick=0.52, batter_out=0.45)

    # Paved outer bastion promenade decks:
    # Lower east/south terrace (Y=20.25) keeps the Courtyard Arcade arches 100% unobstructed!
    with palette(terrace=PAVING_BASTION):
        poly_terrace(UPPER_BASTION_RING, 18.3, 20.25, role='terrace')
        # Higher West/North/SW bastion promenade (Y=21.15) stays behind the courtyard arcade on the south
        west_deck = [
            (-35.1, -1.2), (-27.6, -3.8), (-26.6, -2.5), (-15.0, -8.1),
            (-15.6, -9.3), (-13.6, -12.3), (-6.7, -11.9), (-4.5, -5.8),
            (14.5, 4.8), (15.2, 11.2), (-8.6, 19.9), (-10.4, 23.1),
            (-16.8, 25.1), (-23.1, 18.6), (-35.4, 14.0), (-33.2, 5.7),
        ]
        poly_terrace(west_deck, 20.0, 21.15, role='terrace')

    # Iconic slender bastion corner bartizans (Scharwachttuermchen) at the star salients
    for bx, bn, yt in [
        (-35.5, -1.4, 21.2),   # Scharfeck-Bastei SW corner
        (-35.9, 14.2, 21.2),   # Spitz NW corner
        (-16.9, 25.5, 21.2),   # Fuchsloch-Bastei N apex
        (25.0, 14.7, 20.3),    # Neue Bastei NE corner
        (35.8, -11.3, 20.3),   # Schnarrwacht-Bastei SE corner
        (35.6, -7.8, 20.3),    # Schnarrwacht-Bastei east tip
        (-6.7, -12.2, 21.2),   # St. Michaels-Bastei west salient
    ]:
        bartizan(bx, bn, yt - 0.1, yt + 2.45, radius=0.66)

    # Small conical-roofed octagonal sentry house (Wachthaeuschen) on Schnarrwacht beside Torturm
    slender_turret(26.8, -8.0, 0.85, 20.1, 22.1, 23.6, pinnacle_y=None, sides=8, corbel=False)

    # =========================================================================
    # 3. PRITTWITZ'S 4-TURN SPIRAL APPROACH (ADLERTOR, VORWERK & RAMPENTURM)
    # =========================================================================
    with palette(curtain=BASTION_DARK, gate=BASTION_STONE, cornice=DRESS_BUFF):
        # 3a. Adlertor (Eagle Gatehouse) on lower SE shoulder (OSM way 275154208)
        at_cx, at_cn, at_ang = 29.8, -13.0, 32.0
        at_start = len(c.placements)
        voids_ad = Voids(Y(10.4))
        voids_ad.arch(0.0, 0.85 * sx, Y(10.4), Y(12.2), 0.22 * rs, 'adlertor-arch', 'dress')
        c.run('gate', 'x', X(at_cx), N(at_cn - 1.5), 4.8 * sx, Y(10.4), Y(15.4), 0.46 * rs,
              voids_ad, grade='standard')
        c.run('gate', 'x', X(at_cx), N(at_cn + 1.5), 4.8 * sx, Y(10.4), Y(15.4), 0.46 * rs,
              voids_ad, grade='standard')
        c.shell('gate', X(at_cx - 2.4), X(at_cx + 2.4), N(at_cn - 1.6), N(at_cn + 1.6),
                Y(10.4), Y(15.4), 0.42 * rs, faces='lr', grade='standard')
        # Foundation plinth grounding Adlertor into lower slope
        c.shell('curtain', X(at_cx - 2.4), X(at_cx + 2.4), N(at_cn - 1.6), N(at_cn + 1.6),
                Y(8.8), Y(10.5), 0.44 * rs, grade='standard')
        pointed_pane('x', X(at_cx), N(at_cn - 1.3), Y(10.4), Y(12.2), Y(13.0), 0.80 * sx, -1)
        oak_deck(X(at_cx - 0.9), X(at_cx + 0.9), N(at_cn - 3.6), N(at_cn - 1.4),
               Y(10.35), Y(10.65))
        c.slab('terrace', X(at_cx - 2.3), X(at_cx + 2.3), N(at_cn - 1.5), N(at_cn + 1.5),
               Y(14.9), Y(15.35), module=1.6)
        for side_z in (-1.45, 1.45):
            c.crenellate('gate', 'x', X(at_cx - 2.4), X(at_cx + 2.4), N(at_cn + side_z),
                         Y(15.4), 0.34 * rs, merlon=0.65 * rs, crenel=0.40 * rs,
                         height=min(0.68 * sy, 0.72), grade='standard')
        for side_x in (-2.25, 2.25):
            c.crenellate('gate', 'z', N(at_cn - 1.5), N(at_cn + 1.5), X(at_cx + side_x),
                         Y(15.4), 0.34 * rs, merlon=0.65 * rs, crenel=0.40 * rs,
                         height=min(0.68 * sy, 0.72), grade='standard')
        rotate_slice(at_start, at_ang, at_cx, at_cn)

        # 3b. Turn 1: Curved crenellated outer SE horseshoe ramp (Wilhelmsturm loop)
        t1_cx, t1_cn, t1_r = 27.6, -19.2, 4.8
        t1_angles = np.linspace(math.radians(-145), math.radians(38), 11)
        t1_outer = [(t1_cx + t1_r * math.cos(a), t1_cn + t1_r * math.sin(a)) for a in t1_angles]
        t1_inner = [(t1_cx + (t1_r - 2.1) * math.cos(a), t1_cn + (t1_r - 2.1) * math.sin(a)) for a in t1_angles]
        for k in range(len(t1_outer) - 1):
            u = k / (len(t1_outer) - 1)
            deck_y = 10.8 + 2.6 * u
            coursed_segment('curtain', t1_outer[k], t1_outer[k + 1], 8.6, deck_y + 1.10,
                            thick=0.46, crenel=True, merlon_h=0.62)
            p00, p10, p11, p01 = t1_inner[k], t1_outer[k], t1_outer[k + 1], t1_inner[k + 1]
            c.mesh('stair', hull([
                (X(px), Y(yy), N(pn)) for (px, pn) in (p00, p10, p11, p01) for yy in (deck_y - 0.35, deck_y)
            ]))
        # Stone-walled central Wilhelmsturm inner drum with recessed earth core below coping
        ring_drum('curtain', X(t1_cx), N(t1_cn), Y(8.6), Y(13.8), 2.35 * rs, 2.35 * rs, sides=12)
        ring_drum('cornice', X(t1_cx), N(t1_cn), Y(13.75), Y(14.0), 2.42 * rs, 2.42 * rs, sides=12)
        with palette(terrace=TURF_GARDEN):
            c.lathe('terrace', X(t1_cx), N(t1_cn), [(Y(13.1), 2.15 * rs), (Y(13.55), 2.10 * rs)], sides=12)

        # 3c. Turn 2: Bold Crenellated Lower Vorwerk / Zwinger Bastion anchored cleanly to South Bastion!
        vorwerk_poly = [
            (6.2, -18.4),   # Anchored directly into St. Michaels-Bastei south cliff (no protruding fin!)
            (13.6, -23.0),
            (14.0, -24.4),
            (19.9, -25.4),
            (22.8, -21.8),
            (23.2, -13.6),
            (13.0, -16.8),
        ]
        from .vorwerk import bridgehead
        bridgehead(c, X, Y, N, coursed_segment)
        from .salient import battery
        battery(c, X, Y, N, coursed_segment)
        from .falkenstein import bastion
        bastion(c, X, Y, N, coursed_segment)
        from .adler import cliff_chapel
        cliff_chapel(c, X, Y, N, pitched_roof)
        from .panzerhof import armoury
        armoury(c, X, Y, N, pitched_roof)
        from .reitschule import riding_school
        riding_school(c, X, Y, N, pitched_roof)
        from .donner import battery as gun_decks
        gun_decks(c, X, Y, N, pitched_roof)
        from .schildrad import hall as harness_hall
        harness_hall(c, X, Y, N, pitched_roof)
        from .lazarett import infirmary
        infirmary(c, X, Y, N, pitched_roof)
        from .hirsch import lodge
        lodge(c, X, Y, N, pitched_roof)
        from .falkenhof import mews
        mews(c, X, Y, N, pitched_roof)
        from .rossburg import palace
        palace(c, X, Y, N, pitched_roof)
        from .brunnen import well
        well(c, X, Y, N)
        from .schiene import arsenal as incline
        incline(c, X, Y, N, pitched_roof)
        from .reitfels import school
        school(c, X, Y, N)
        from .gusswerk import foundry
        foundry(c, X, Y, N, pitched_roof)
        from .zugturm import batteries
        batteries(c, X, Y, N, pitched_roof)
        from .greifenring import falconry
        falconry(c, X, Y, N, pitched_roof)
        from .brueckenkapelle import chapel
        chapel(c, X, Y, N, pitched_roof)
        from .royal_library import library
        library(c, X, Y, N, pitched_roof)
        for k in range(5):
            if k == 2:
                for a, b in ((vorwerk_poly[2], (15, -24.57)), ((19, -25.25), vorwerk_poly[3])):
                    coursed_segment('curtain', a, b, 8.8, 15.6, crenel=True)
                continue
            coursed_segment('curtain', vorwerk_poly[k], vorwerk_poly[k + 1], 8.8, 15.6,
                            thick=0.52, crenel=True, merlon_h=0.72)
        with palette(terrace=PAVING_BASTION):
            poly_terrace(vorwerk_poly, 9.0, 14.0, role='terrace')
        # Subtle recessed stone-curbed planting bed inside Turn 2 loop (sits below parapet height)
        ring_drum('curtain', X(17.5), N(-19.8), Y(13.8), Y(14.85), 2.4 * rs, 2.4 * rs, sides=10)
        with palette(terrace=TURF_GARDEN):
            c.lathe('terrace', X(17.5), N(-19.8), [(Y(14.1), 2.15 * rs), (Y(14.6), 2.10 * rs)], sides=10)
        ramp_t2 = [
            (25.2, -15.6, 13.4), (21.5, -17.6, 13.6), (17.2, -21.2, 13.8),
            (14.0, -20.4, 13.9), (14.8, -17.6, 14.0), (18.6, -15.1, 14.1),
        ]
        for k in range(len(ramp_t2) - 1):
            x0, n0, y0 = ramp_t2[k]
            x1, n1, y1 = ramp_t2[k + 1]
            dx, dn = x1 - x0, n1 - n0
            L = math.hypot(dx, dn)
            nx, nn = -dn / L * 0.98, dx / L * 0.98
            segs = max(1, math.ceil(L * rs / 1.65))
            for js in range(segs):
                u0, u1 = js / segs, (js + 1) / segs
                xa, na, ya = x0 + dx * u0, n0 + dn * u0, y0 + (y1 - y0) * u0
                xb, nb, yb = x0 + dx * u1, n0 + dn * u1, y0 + (y1 - y0) * u1
                c.mesh('stair', hull([
                    (X(xa + s * nx), Y(ya + dy), N(na + s * nn)) for s in (-1, 1) for dy in (-0.34, 0.0)
                ] + [
                    (X(xb + s * nx), Y(yb + dy), N(nb + s * nn)) for s in (-1, 1) for dy in (-0.34, 0.0)
                ]))

        # 3d. Turn 4: Open Semicircular Upper Spiral Ramp Well & Ascent to Schnarrwacht-Bastei
        well_cx, well_cn = 14.2, -9.6
        ring_drum('curtain', X(well_cx), N(well_cn), Y(16.0), Y(20.9), 2.35 * rs, 2.35 * rs, sides=12)
        ring_drum('cornice', X(well_cx), N(well_cn), Y(20.85), Y(21.12), 2.48 * rs, 2.48 * rs, sides=12)
        t4_pts = [
            (11.4, -10.8, 20.1), (12.0, -7.6, 20.15), (15.0, -6.2, 20.2),
            (18.6, -6.8, 20.25), (22.6, -9.2, 20.25), (24.2, -7.2, 20.3),
        ]
        for k in range(len(t4_pts) - 1):
            p0 = (t4_pts[k][0], t4_pts[k][1])
            p1 = (t4_pts[k + 1][0], t4_pts[k + 1][1])
            ym = (t4_pts[k][2] + t4_pts[k + 1][2]) * 0.5
            coursed_segment('curtain', p0, p1, 19.8, ym + 0.92, thick=0.38, coping=True)

    # =========================================================================
    # 4. INNER COURTYARD (BURGHOF / UNTER DEN LINDEN) & POINTED-ARCH ARCADE
    # =========================================================================
    # Recessed 0.7 m behind the south-east arcade wall so all 4 pointed Gothic arches
    # stand 100% open & shadowed in front of the terrace — iconic in Zeller Horn!
    burghof_poly = [
        (-28.0, 1.5),
        (-13.0, -4.5),
        (-4.5, -5.0),
        (14.8, -0.8),
        (17.2, 4.0),
        (7.5, 9.2),
        (-17.0, 16.5),
        (-27.5, 12.2),
    ]
    with palette(terrace=PAVING_COURT):
        poly_terrace(burghof_poly, 20.1, 22.9, role='terrace')

    # Pointed-arch courtyard retaining arcade: (-4.5, -5.8) -> (15.0, -1.6)
    # Stands cleanly above the Y=20.25 lower terrace so all 4 dark Gothic arches read clearly!
    arc_p0, arc_p1 = (-4.5, -5.8), (15.0, -1.6)
    arc_cx, arc_cn = (arc_p0[0] + arc_p1[0]) * 0.5, (arc_p0[1] + arc_p1[1]) * 0.5
    arc_len = math.hypot(arc_p1[0] - arc_p0[0], arc_p1[1] - arc_p0[1])
    arc_ang = math.degrees(math.atan2(arc_p1[1] - arc_p0[1], arc_p1[0] - arc_p0[0]))
    arc_start = len(c.placements)
    with palette(curtain=SANDSTONE, dress=DRESS_BUFF):
        voids_arc = Voids(Y(20.15))
        n_arches = 4
        for k in range(n_arches):
            u = (k + 0.5) / n_arches - 0.5
            off_w = u * arc_len * 0.82 * sx
            half_w = min(1.08 * sx, arc_len * sx / n_arches * 0.34)
            voids_arc.arch(off_w, half_w, Y(20.15), Y(21.45), 0.22 * rs, f'court-arc-{k}', 'dress')
            # Deep dark vaulted shadow recess set behind the open stone arch
            pointed_pane('x', X(arc_cx) + off_w, N(arc_cn + 0.10), Y(20.15), Y(21.45),
                         Y(21.45) + half_w * 0.98, half_w * 0.96, -1)
        c.run('curtain', 'x', X(arc_cx), N(arc_cn), arc_len * sx, Y(20.15), Y(23.25),
              0.48 * rs, voids_arc, grade='standard')
        c.crenellate('curtain', 'x', X(arc_cx - arc_len * 0.5), X(arc_cx + arc_len * 0.5),
                     N(arc_cn - 0.04), Y(23.25), 0.34 * rs, merlon=0.68 * rs, crenel=0.40 * rs,
                     height=min(0.68 * sy, 0.72), grade='standard')
    rotate_slice(arc_start, arc_ang, arc_cx, arc_cn)

    # Kutschenhof north retaining wall & SW arcade bastionette
    with palette(curtain=SANDSTONE):
        coursed_segment('curtain', (9.2, 6.2), (18.8, 3.4), 20.1, 22.9, thick=0.42, crenel=True, merlon_h=0.60)
        coursed_segment('curtain', (18.8, 3.4), (20.2, 0.2), 20.1, 22.9, thick=0.42, crenel=True, merlon_h=0.60)
        ring_drum('tower', X(-4.6), N(-6.1), Y(20.0), Y(23.3), 1.15 * rs, 1.15 * rs, sides=10)
        ring_drum('cornice', X(-4.6), N(-6.1), Y(23.2), Y(23.48), 1.24 * rs, 1.24 * rs, sides=10)

    # =========================================================================
    # 5. U-SHAPED ROYAL PALACE WINGS (NORTH, WEST/GRAFENSAAL, SOUTH/MARKGRAFENBAU)
    # =========================================================================
    dormered = c.line('roofline') == 'dormered-ridge'

    # 5a. NORTH WING (Fuerstenbau / Queen's Wing / Hofbau — OSM way 296628900)
    nw_cx, nw_cn, nw_L, nw_D, nw_ang = -7.2, 9.5, 22.8, 6.4, -19.5
    nw_start = len(c.placements)
    with palette(hall=SANDSTONE, gable=SANDSTONE_WARM):
        x0, x1 = nw_cx - nw_L * 0.5, nw_cx + nw_L * 0.5
        n0, n1 = nw_cn - nw_D * 0.5, nw_cn + nw_D * 0.5
        facade_run('x', x0, x1, n0, 21.0, 30.8, bays=9, levels=3, side=-1,
                   paired=True, crenel_top=True)
        facade_run('x', x0, x1, n1, 21.0, 30.8, bays=9, levels=3, side=1,
                   paired=True, crenel_top=True)
        facade_run('z', n0, n1, x0, 21.0, 30.8, bays=2, levels=3, side=-1)
        facade_run('z', n0, n1, x1, 21.0, 30.8, bays=2, levels=3, side=1)
        for yc in (24.4, 27.6, 30.5):
            c.shell('cornice', X(x0 - 0.14), X(x1 + 0.14), N(n0 - 0.14), N(n1 + 0.14),
                    Y(yc), Y(yc + 0.26), 0.24 * rs, grade='standard')
        pitched_roof(x0 + 0.2, x1 - 0.2, n0 + 0.25, n1 - 0.25, 30.6, 33.9, axis='x', hip=0.08)
        for ch_u in (-0.30, 0.18, 0.34):
            chimney_stack(nw_cx + nw_L * ch_u, nw_cn + 0.35, 32.8, 35.4)
        # Twin slender courtyard needle stair turrets (Treppentuermchen, pinnacles #8 & #9)
        slender_turret(nw_cx - 3.0, n0 - 0.35, 0.78, 22.4, 32.1, 35.6,
                       pinnacle_y=Y(36.2), sides=8, corbel=False)
        slender_turret(nw_cx + 1.8, n0 - 0.35, 0.80, 22.4, 32.3, 35.9,
                       pinnacle_y=Y(36.5), sides=8, corbel=False)
        # North flank stair tower (Nordturm, pinnacle #5)
        slender_turret(nw_cx - 3.6, n1 + 0.55, 1.08, 21.0, 33.2, 38.0,
                       pinnacle_y=Y(38.7), sides=10, corbel=False)
        if dormered:
            for du in (-0.34, -0.04, 0.24):
                dormer_lucarne(nw_cx + nw_L * du, n0 + 1.05, 31.3, -1, w=0.88, h=1.42)
                dormer_lucarne(nw_cx + nw_L * du, n1 - 1.05, 31.3, 1, w=0.88, h=1.42)
    rotate_slice(nw_start, nw_ang, nw_cx, nw_cn)

    # 5b. WEST WING / GRAFENSAAL (Great Hall) + NW LINK WING (OSM way 296628895)
    ww_cx, ww_cn, ww_L, ww_D, ww_ang = -25.8, 6.8, 12.6, 5.8, 84.0
    ww_start = len(c.placements)
    with palette(hall=SANDSTONE, gable=SANDSTONE_WARM):
        x0, x1 = ww_cx - ww_L * 0.5, ww_cx + ww_L * 0.5
        n0, n1 = ww_cn - ww_D * 0.5, ww_cn + ww_D * 0.5
        facade_run('x', x0, x1, n0, 21.0, 32.0, bays=5, levels=3, side=-1,
                   pointed=True, crenel_top=True)
        facade_run('x', x0, x1, n1, 21.0, 32.0, bays=5, levels=3, side=1,
                   pointed=True, red_trim=True, crenel_top=True)
        facade_run('z', n0, n1, x0, 21.0, 32.0, bays=2, levels=3, side=-1)
        facade_run('z', n0, n1, x1, 21.0, 32.0, bays=2, levels=3, side=1)
        pitched_roof(x0 + 0.15, x1 - 0.15, n0 + 0.25, n1 - 0.25, 31.8, 35.1, axis='x', hip=0.10)
        if dormered:
            for du in (-0.22, 0.22):
                dormer_lucarne(ww_cx + ww_L * du, n0 + 0.95, 32.4, -1, w=0.88, h=1.40)
                dormer_lucarne(ww_cx + ww_L * du, n1 - 0.95, 32.4, 1, w=0.88, h=1.40)
    rotate_slice(ww_start, ww_ang, ww_cx, ww_cn)

    nwl_cx, nwl_cn, nwl_L, nwl_D, nwl_ang = -22.5, 13.0, 11.4, 5.6, 22.0
    nwl_start = len(c.placements)
    with palette(hall=SANDSTONE, gable=SANDSTONE_WARM):
        x0, x1 = nwl_cx - nwl_L * 0.5, nwl_cx + nwl_L * 0.5
        n0, n1 = nwl_cn - nwl_D * 0.5, nwl_cn + nwl_D * 0.5
        facade_run('x', x0, x1, n0, 21.0, 32.2, bays=4, levels=3, side=-1,
                   pointed=True, crenel_top=True)
        facade_run('x', x0, x1, n1, 21.0, 32.2, bays=4, levels=3, side=1,
                   pointed=True, red_trim=True, crenel_top=True)
        facade_run('z', n0, n1, x0, 21.0, 32.2, bays=2, levels=3, side=-1)
        facade_run('z', n0, n1, x1, 21.0, 32.2, bays=2, levels=3, side=1)
        pitched_roof(x0 + 0.15, x1 - 0.15, n0 + 0.25, n1 - 0.25, 32.0, 35.4, axis='x', hip=0.10)
        chimney_stack(nwl_cx + 1.2, nwl_cn, 34.2, 36.6)
    rotate_slice(nwl_start, nwl_ang, nwl_cx, nwl_cn)

    # 5c. SOUTH WING (Markgrafenbau / Library / Treasury + Tall SW Gabled Palas — OSM 296628898)
    sw_cx, sw_cn, sw_L, sw_D, sw_ang = -21.8, -0.5, 13.8, 5.6, -22.0
    sw_start = len(c.placements)
    with palette(hall=SANDSTONE, gable=SANDSTONE_WARM):
        x0, x1 = sw_cx - sw_L * 0.5, sw_cx + sw_L * 0.5
        n0, n1 = sw_cn - sw_D * 0.5, sw_cn + sw_D * 0.5
        facade_run('x', x0, x1, n0, 21.0, 31.4, bays=6, levels=3, side=-1,
                   red_trim=True, crenel_top=True)
        facade_run('x', x0, x1, n1, 21.0, 31.4, bays=6, levels=3, side=1,
                   red_trim=True, crenel_top=True)
        facade_run('z', n0, n1, x0, 21.0, 31.4, bays=2, levels=3, side=-1)
        facade_run('z', n0, n1, x1, 21.0, 31.4, bays=2, levels=3, side=1)
        pitched_roof(x0 + 0.15, x1 - 0.15, n0 + 0.25, n1 - 0.25, 31.2, 34.4, axis='x', hip=0.06)

        # Tall Gabled SW Palas Pavilion rising above eastern South Wing
        gx0, gx1 = sw_cx - 0.6, sw_cx + 5.2
        gn0, gn1 = n0 - 0.15, n1 + 0.35
        facade_run('x', gx0, gx1, gn0, 31.0, 33.8, bays=3, levels=1, side=-1, red_trim=True)
        facade_run('x', gx0, gx1, gn1, 31.0, 33.8, bays=3, levels=1, side=1, red_trim=True)
        facade_run('z', gn0, gn1, gx0, 31.0, 33.8, bays=2, levels=1, side=-1)
        facade_run('z', gn0, gn1, gx1, 31.0, 33.8, bays=2, levels=1, side=1)
        pitched_roof(gx0, gx1, gn0, gn1, 33.6, 36.8, axis='z', hip=0.0, gable_role='gable')
        # Twin slender corner tourelles flanking SW Palas gable (pinnacles #6 & #7)
        slender_turret(gx0 + 0.25, gn0 + 0.15, 0.56, 32.0, 34.8, 37.2,
                       pinnacle_y=Y(37.7), sides=8, corbel=True)
        slender_turret(gx1 - 0.25, gn0 + 0.15, 0.56, 32.0, 34.8, 37.2,
                       pinnacle_y=Y(37.7), sides=8, corbel=True)
        # Signature 3-storey rose-red sandstone courtyard bay oriel facing Burghof
        ox_c, on_c = sw_cx + 3.0, gn1 + 0.48
        with palette(hall=RED_SANDSTONE, dress=RED_SANDSTONE, cornice=RED_SANDSTONE):
            c.shell('hall', X(ox_c - 0.95), X(ox_c + 0.95), N(gn1 - 0.05), N(on_c + 0.55),
                    Y(24.8), Y(31.8), 0.24 * rs, grade='standard')
            for floor_y in (26.0, 28.2, 30.3):
                c.add('light', (X(ox_c), Y(floor_y), N(on_c + 0.54)), (1.15 * sx, 1.35 * sy, 0.09))
        with palette(spire=PATINA_GREEN):
            conical_spire(X(ox_c), N(on_c + 0.15), Y(31.8), Y(33.9), 0.92 * rs, sides=6,
                          role='spire', flare_h=0.25)
        if dormered:
            dormer_lucarne(sw_cx - 3.6, n0 + 0.95, 31.8, -1, w=0.84, h=1.35)
    rotate_slice(sw_start, sw_ang, sw_cx, sw_cn)

    # =========================================================================
    # 6. DUAL CHAPELS — CATHOLIC ST. MICHAELS (1454) vs. PROTESTANT CHRISTUSKAPELLE
    # =========================================================================
    # 6a. CATHOLIC ST. MICHAELS-KAPELLE (1454-1461 — medieval weathered grey limestone!)
    sm_cx, sm_cn, sm_ang = -12.4, -3.9, -22.5
    sm_start = len(c.placements)
    with palette(hall=MEDIEVAL_GREY, gable=MEDIEVAL_GREY, tower=MEDIEVAL_GREY,
                 curtain=MEDIEVAL_TRIM, dress=MEDIEVAL_TRIM, cornice=MEDIEVAL_TRIM, sill=MEDIEVAL_TRIM):
        nx0, nx1 = sm_cx - 3.2, sm_cx + 2.8
        nn0, nn1 = sm_cn - 2.05, sm_cn + 2.05
        facade_run('x', nx0, nx1, nn0, 21.0, 28.5, bays=3, levels=1, side=-1,
                   pointed=True, max_win_h=3.6, sill_frac=0.34, win_frac=0.50)
        facade_run('x', nx0, nx1, nn1, 21.0, 28.5, bays=3, levels=1, side=1,
                   pointed=True, max_win_h=3.6, sill_frac=0.34, win_frac=0.50)
        facade_run('z', nn0, nn1, nx0, 21.0, 28.5, bays=1, levels=1, side=-1)
        facade_run('z', nn0, nn1, nx1, 21.0, 28.5, bays=1, levels=1, side=1)
        pitched_roof(nx0, nx1, nn0, nn1, 28.4, 31.8, axis='x', hip=0.0, gable_role='gable')
        # Polygonal 5/8 eastern chancel apse with tall pointed lancets
        ax0 = nx1 - 0.15
        apse_r = 1.65
        apse_c = ax0 + 1.45
        apse_pts = [
            (ax0, sm_cn - apse_r),
            (apse_c + 0.35, sm_cn - apse_r),
            (apse_c + apse_r * 0.95, sm_cn - apse_r * 0.52),
            (apse_c + apse_r * 0.95, sm_cn + apse_r * 0.52),
            (apse_c + 0.35, sm_cn + apse_r),
            (ax0, sm_cn + apse_r),
        ]
        for k in range(len(apse_pts) - 1):
            coursed_segment('hall', apse_pts[k], apse_pts[k + 1], 21.0, 27.6, thick=0.38, coping=True)
            if k in (1, 2, 3):
                mx = (apse_pts[k][0] + apse_pts[k + 1][0]) * 0.5
                mn = (apse_pts[k][1] + apse_pts[k + 1][1]) * 0.5
                ang = math.atan2(apse_pts[k + 1][1] - apse_pts[k][1], apse_pts[k + 1][0] - apse_pts[k][0]) - math.pi * 0.5
                oriented_pane(X(mx) + 0.18 * math.cos(ang), Y(25.1), N(mn) + 0.18 * math.sin(ang),
                              ang, 0.52 * rs, 2.4 * sy)
        apse_peak = (apse_c + 0.15, 29.8, sm_cn)
        for k in range(len(apse_pts) - 1):
            p0, p1 = apse_pts[k], apse_pts[k + 1]
            plane([(p0[0], 27.6, p0[1]), (p1[0], 27.6, p1[1]), apse_peak],
                  role='roof', course=0.58, piece=1.3)
        # Smooth battered medieval retaining buttress apron on south flank (coursed sloped faces!)
        b_rows = 10
        for j in range(b_rows):
            u0, u1 = j / b_rows, (j + 1) / b_rows
            ya, yb = 20.8 + 5.6 * u0, 20.8 + 5.6 * u1
            d0 = 1.55 * (1.0 - 0.85 * u0)
            d1 = 1.55 * (1.0 - 0.85 * u1)
            for k in range(2):
                xa = sm_cx - 2.3 + k * 1.1
                xb = xa + 1.1
                ndep = 2 if (d0 + 0.1) * sz > 0.92 else 1
                for m in range(ndep):
                    fa, fb = m / ndep, (m + 1) / ndep
                    na0 = nn0 - d0 + (d0 + 0.1) * fa
                    nb0 = nn0 - d0 + (d0 + 0.1) * fb
                    na1 = nn0 - d1 + (d1 + 0.1) * fa
                    nb1 = nn0 - d1 + (d1 + 0.1) * fb
                    c.mesh('curtain', hull([
                        (X(xx), Y(ya), N(nn)) for xx in (xa, xb) for nn in (na0, nb0)
                    ] + [
                        (X(xx), Y(yb), N(nn)) for xx in (xa, xb) for nn in (na1, nb1)
                    ]), construction='ashlar running bond', unit='profile_course', course=j)
        # Ornate weathered-stone gable fleche (Dachreiter, pinnacle #11)
        fx, fn = X(nx1 - 0.22), N(sm_cn)
        c.lathe('dress', fx, fn, [(Y(30.8), 0.42 * rs), (Y(31.8), 0.46 * rs), (Y(32.9), 0.42 * rs)],
                sides=8, course=0.52)
        for k in range(4):
            a = k * math.tau / 4.0
            oriented_pane(fx + 0.40 * rs * math.cos(a), Y(32.35), fn + 0.40 * rs * math.sin(a),
                          a, 0.20 * rs, 0.75 * sy)
        c.lathe('dress', fx, fn, [(Y(32.9), 0.46 * rs), (Y(33.8), 0.08 * rs)], sides=8, course=0.45)
        c.drum('pinnacle', fx, fn, Y(33.7), Y(34.2), min(0.08 * rs, 0.14), 0.02, sides=8)
    rotate_slice(sm_start, sm_ang, sm_cx, sm_cn)

    # 6b. PROTESTANT CHRISTUSKAPELLE (Stueler, 1850-1867 — east end of North Wing!)
    # Tall pointed Gothic lancets rising beneath sharp Wimperge gablets, pinnacled buttresses,
    # 5/8 polygonal east apse, and iconic soaring Gothic openwork fleche (pinnacle #4!).
    ch_cx, ch_cn, ch_ang = 5.6, 5.1, -19.5
    ch_start = len(c.placements)
    with palette(hall=SANDSTONE_WARM, gable=SANDSTONE_WARM, dress=DRESS_BUFF, cornice=DRESS_BUFF):
        cx0, cx1 = ch_cx - 3.1, ch_cx + 2.6
        cn0, cn1 = ch_cn - 2.3, ch_cn + 2.3
        # SOARING tall Gothic lancet windows (Y=23.6 -> 28.6) filling each bay beneath the Wimperge!
        facade_run('x', cx0, cx1, cn0, 21.0, 29.8, bays=3, levels=1, side=-1,
                   pointed=True, max_win_h=5.2, sill_frac=0.30, win_frac=0.60, edge_margin=0.22)
        facade_run('x', cx0, cx1, cn1, 21.0, 29.8, bays=3, levels=1, side=1,
                   pointed=True, max_win_h=5.2, sill_frac=0.30, win_frac=0.60, edge_margin=0.22)
        facade_run('z', cn0, cn1, cx0, 21.0, 29.8, bays=1, levels=1, side=-1)
        # Sharp triangular Gothic gablets (Wimperge) over each bay
        for kb in range(3):
            bx = cx0 + (kb + 0.5) * (cx1 - cx0) / 3.0
            bw = (cx1 - cx0) / 3.0 * 0.86
            for fn_y in (cn0 - 0.06, cn1 + 0.06):
                gable_wall('x', fn_y, bx - bw * 0.5, bx + bw * 0.5, 29.6, 31.6, role='gable', thick=0.26)
        # Stepping Gothic buttresses with crocketed stone pinnacles between bays
        for kb in range(4):
            bx = cx0 + kb * (cx1 - cx0) / 3.0
            for fn_y in (cn0 - 0.34, cn1 + 0.34):
                c.shell('dress', X(bx - 0.22), X(bx + 0.22), N(fn_y - 0.24), N(fn_y + 0.24),
                        Y(21.0), Y(30.4), 0.16 * rs, grade='standard')
                c.lathe('dress', X(bx), N(fn_y), [(Y(30.4), 0.24 * rs), (Y(32.1), 0.04 * rs)],
                        sides=6, course=0.55)
        pitched_roof(cx0, cx1, cn0, cn1, 29.7, 33.0, axis='x', hip=0.0, gable_role='gable')

        # 5/8 Polygonal East Choir Apse with tall Gothic lancets, Wimperge & corner pinnacles
        ax0 = cx1 - 0.1
        ar = 2.15
        ac = ax0 + 1.4
        ch_apse = [
            (ax0, ch_cn - ar),
            (ac + 0.55, ch_cn - ar),
            (ac + ar * 1.02, ch_cn - ar * 0.54),
            (ac + ar * 1.02, ch_cn + ar * 0.54),
            (ac + 0.55, ch_cn + ar),
            (ax0, ch_cn + ar),
        ]
        for k in range(len(ch_apse) - 1):
            p0, p1 = ch_apse[k], ch_apse[k + 1]
            coursed_segment('hall', p0, p1, 21.0, 29.8, thick=0.40, coping=True)
            if k in (1, 2, 3):
                mx, mn = (p0[0] + p1[0]) * 0.5, (p0[1] + p1[1]) * 0.5
                ang = math.atan2(p1[1] - p0[1], p1[0] - p0[0]) - math.pi * 0.5
                oriented_pane(X(mx) + 0.18 * math.cos(ang), Y(26.2), N(mn) + 0.18 * math.sin(ang),
                              ang, 0.78 * rs, 4.4 * sy, thick=0.14)
                w_pts = [
                    (X(p0[0]), Y(29.7), N(p0[1])), (X(p1[0]), Y(29.7), N(p1[1])),
                    (X(mx), Y(31.5), N(mn)),
                    (X(p0[0]) - 0.24 * math.cos(ang), Y(29.7), N(p0[1]) - 0.24 * math.sin(ang)),
                    (X(p1[0]) - 0.24 * math.cos(ang), Y(29.7), N(p1[1]) - 0.24 * math.sin(ang)),
                    (X(mx) - 0.24 * math.cos(ang), Y(31.5), N(mn) - 0.24 * math.sin(ang)),
                ]
                c.mesh('gable', hull(w_pts))
        for px_c, pn_c in ch_apse[1:-1]:
            c.lathe('dress', X(px_c), N(pn_c), [(Y(21.0), 0.30 * rs), (Y(30.4), 0.26 * rs),
                                                (Y(32.2), 0.04 * rs)], sides=6, course=0.65)
        ch_peak = (ac + 0.25, 32.7, ch_cn)
        for k in range(len(ch_apse) - 1):
            p0, p1 = ch_apse[k], ch_apse[k + 1]
            plane([(p0[0], 29.7, p0[1]), (p1[0], 29.7, p1[1]), ch_peak],
                  role='roof', course=0.60, piece=1.35)

        # Soaring openwork Gothic ridge fleche (Dachreiter, 4th tallest spire! pinnacle #4!)
        with palette(tower=FLECHE_BRONZE, dress=FLECHE_BRONZE, spire=FLECHE_BRONZE):
            fx, fn = X(cx0 + 0.55), N(ch_cn)
            c.lathe('tower', fx, fn, [(Y(31.8), 0.76 * rs), (Y(33.5), 0.66 * rs)], sides=8, course=0.55)
            c.lathe('tower', fx, fn, [(Y(33.5), 0.56 * rs), (Y(36.2), 0.46 * rs)], sides=8, course=0.55)
            for k in range(6):
                a = k * math.tau / 6.0
                oriented_pane(fx + 0.48 * rs * math.cos(a), Y(34.85), fn + 0.48 * rs * math.sin(a),
                              a, 0.22 * rs, 1.85 * sy)
            conical_spire(fx, fn, Y(36.2), Y(39.4), 0.52 * rs, sides=8, role='spire', flare_h=0.25)
            c.drum('pinnacle', fx, fn, Y(39.3), Y(40.2), min(0.10 * rs, 0.18), 0.022, sides=8)
    rotate_slice(ch_start, ch_ang, ch_cx, ch_cn)

    # =========================================================================
    # 7. THE FIVE MAIN CASTLE TOWERS (THE ICONIC SKYLINE CROWN!)
    # =========================================================================
    # 7a. MARKGRAFENTURM (SW corner, OSM way 282888746) — 3rd tallest spire (pinnacle #3)
    crown_tower(-29.2, 1.3, radius=2.16, y_foot=21.0, y_corbel=31.6, y_eave=33.6,
                y_spire=39.9, pinnacle_y=Y(41.1), sides=14, win_rows=3, red_frames=True)

    # 7b. KAISERTURM (North knee, OSM way 282888748) — 2nd tallest spire (pinnacle #2)
    crown_tower(-17.3, 16.6, radius=2.30, y_foot=21.0, y_corbel=34.2, y_eave=36.3,
                y_spire=42.8, pinnacle_y=Y(44.1), sides=16, win_rows=3, red_frames=False)

    # 7c. BISCHOFSTURM (NW corner, OSM way 296628901) — TALLEST TOWER, EXACT c.h FINIAL (pinnacle #1!)
    # Circular lower drum -> sleek SQUARE watchtower belfry (3 slim arched lancets per face) ->
    # corbelled square machicolation cornice -> soaring steep pyramidal slate needle spire -> exact c.h!
    bt_cx, bt_cn = -27.9, 12.6
    bt_wx, bt_wn = X(bt_cx), N(bt_cn)
    bt_r = 2.04 * rs
    ring_drum('tower', bt_wx, bt_wn, Y(21.0), Y(34.6), bt_r, bt_r, sides=14)
    ring_drum('cornice', bt_wx, bt_wn, Y(34.6), Y(35.4), bt_r, bt_r * 1.08, sides=14)
    ring_drum('tower', bt_wx, bt_wn, Y(35.4), Y(36.2), bt_r * 1.06, bt_r * 1.06, sides=14)
    bt_sq_start = len(c.placements)
    sh_hw = 1.18  # Sleek square watchtower shaft matching Zeller Horn silhouette!
    c.shell('tower', X(bt_cx - sh_hw), X(bt_cx + sh_hw), N(bt_cn - sh_hw), N(bt_cn + sh_hw),
            Y(35.8), Y(40.3), 0.36 * rs, grade='standard')
    # Three crisp slim arched lancets on every face of Bischofsturm's watch belfry!
    for sgn in (-1.0, 1.0):
        for off in (-0.54, 0.0, 0.54):
            c.add('light', (X(bt_cx + off), Y(38.55), N(bt_cn + sgn * (sh_hw - 0.02))),
                  (0.24 * sx, 1.08 * sy, 0.10))
            c.add('light', (X(bt_cx + sgn * (sh_hw - 0.02)), Y(38.55), N(bt_cn + off)),
                  (0.10, 1.08 * sy, 0.24 * sz))
        # Machicolation corbel brackets beneath overhanging eaves cornice
        for kb in range(5):
            off = -0.96 + kb * 0.48
            c.add('dress', (X(bt_cx + off), Y(40.15), N(bt_cn + sgn * (sh_hw + 0.08))),
                  (0.20 * sx, 0.48 * sy, 0.24 * sz))
            c.add('dress', (X(bt_cx + sgn * (sh_hw + 0.08)), Y(40.15), N(bt_cn + off)),
                  (0.24 * sx, 0.48 * sy, 0.20 * sz))
    c.shell('cornice', X(bt_cx - sh_hw - 0.18), X(bt_cx + sh_hw + 0.18),
            N(bt_cn - sh_hw - 0.18), N(bt_cn + sh_hw + 0.18), Y(40.25), Y(40.85), 0.28 * rs, grade='standard')
    # Soaring, razor-steep 4-sided pyramidal slate spire (40.85 -> 46.80)
    sp_eave, sp_mid, sp_tip = 40.85, 41.75, 46.80
    e0, e1, e2 = sh_hw * 1.24, sh_hw * 0.90, 0.06
    for (ya, ha), (yb, hb) in ((sp_eave, e0), (sp_mid, e1)), ((sp_mid, e1), (sp_tip, e2)):
        sq_a = [(bt_cx - ha, ya, bt_cn - ha), (bt_cx + ha, ya, bt_cn - ha),
                (bt_cx + ha, ya, bt_cn + ha), (bt_cx - ha, ya, bt_cn + ha)]
        sq_b = [(bt_cx - hb, yb, bt_cn - hb), (bt_cx + hb, yb, bt_cn - hb),
                (bt_cx + hb, yb, bt_cn + hb), (bt_cx - hb, yb, bt_cn + hb)]
        for k in range(4):
            kn = (k + 1) % 4
            plane([sq_a[k], sq_a[kn], sq_b[kn], sq_b[k]], role='spire', course=0.66, piece=1.35)
    rotate_slice(bt_sq_start, -20.0, bt_cx, bt_cn)
    # TALLEST FINIAL CROWNING EXACT c.h (checked by germancastles.rule_checks to < 1e-6!)
    c.drum('pinnacle', bt_wx, bt_wn, Y(sp_tip) - 0.22 * sy, c.h, min(0.12 * rs, 0.18), 0.02, sides=8)

    # 7d. WARTTURM / FAHNENTURM (Inner Courtyard Flat-Crowned Round Stair Tower — OSM 282888749)
    wt_wx, wt_wn = X(-24.8), N(6.2)
    wt_r = 1.52 * rs
    ap12 = math.cos(math.pi / 12.0)
    ring_drum('tower', wt_wx, wt_wn, Y(22.4), Y(34.4), wt_r, wt_r, sides=12)
    ring_drum('cornice', wt_wx, wt_wn, Y(34.4), Y(34.95), wt_r, wt_r * 1.12, sides=12)
    ring_drum('tower', wt_wx, wt_wn, Y(34.95), Y(35.35), wt_r * 1.10, wt_r * 1.10, sides=12)
    c.lathe('terrace', wt_wx, wt_wn, [(Y(34.85), wt_r * 1.02), (Y(35.15), wt_r * 1.02)], sides=12)
    for k in range(12):
        arc0 = k * math.tau / 12.0
        c.ring('tower', wt_wx, wt_wn, wt_r * 1.11, 0.26 * rs, Y(35.35), Y(35.95),
               arc=(arc0, arc0 + math.tau / 22.0), grade='concept')
    for k in range(8):
        ang = k * math.tau / 8.0
        oriented_pane(wt_wx + wt_r * ap12 * math.cos(ang), Y(33.2), wt_wn + wt_r * ap12 * math.sin(ang),
                      ang, 0.36 * rs, 1.05 * sy, thick=0.14)
    for j in range(5):
        ang = j * 1.1 + 0.3
        oriented_pane(wt_wx + wt_r * ap12 * math.cos(ang), Y(24.5 + j * 1.7),
                      wt_wn + wt_r * ap12 * math.sin(ang), ang, 0.22 * rs, 0.56 * sy, thick=0.14)
    ring_drum('dress', wt_wx, wt_wn, Y(35.1), Y(38.0), 0.055 * rs, 0.03 * rs, sides=6)

    # 7e. MICHAELSTURM (South projecting red-sandstone Gothic bay/oriel tower — OSM 296628896)
    mt_wx, mt_wn = X(-18.9), N(-4.6)
    mt_r = 1.54 * rs
    ap8 = math.cos(math.pi / 8.0)
    ring_drum('tower', mt_wx, mt_wn, Y(21.0), Y(26.0), mt_r, mt_r, sides=10)
    ring_drum('cornice', mt_wx, mt_wn, Y(26.0), Y(26.4), mt_r * 1.06, mt_r * 1.08, sides=8)
    with palette(tower=RED_SANDSTONE, cornice=RED_SANDSTONE, dress=RED_SANDSTONE):
        ring_drum('tower', mt_wx, mt_wn, Y(26.4), Y(31.0), mt_r * 1.05, mt_r * 1.05, sides=8)
        ring_drum('cornice', mt_wx, mt_wn, Y(28.55), Y(28.82), mt_r * 1.11, mt_r * 1.11, sides=8)
        ring_drum('cornice', mt_wx, mt_wn, Y(30.85), Y(31.15), mt_r * 1.13, mt_r * 1.13, sides=8)
        for wy in (27.5, 29.8):
            for k in range(6):
                ang = k * math.tau / 8.0 - math.pi * 0.95
                oriented_pane(mt_wx + mt_r * 1.045 * math.cos(ang), Y(wy),
                              mt_wn + mt_r * 1.045 * math.sin(ang), ang, 0.58 * rs, 1.48 * sy, thick=0.14)
    with palette(spire=PATINA_GREEN):
        conical_spire(mt_wx, mt_wn, Y(31.12), Y(33.1), mt_r * 1.06, sides=8, role='spire', flare_h=0.28)
    c.drum('dress', mt_wx, mt_wn, Y(33.0), Y(33.55), 0.06 * rs, 0.02, sides=6)

    # =========================================================================
    # 8. DETACHED UPPER GATE TOWER (TORTURM — OSM way 275154209) & EAST ANNEX
    # =========================================================================
    # Tall sleek detached rectangular keep guarding the eastern Kutschenhof entrance:
    # pointed portal + drawbridge, projecting SE oriel balcony, corbelled machicolations,
    # steep hipped slate roof (pinnacle #10!) & FOUR slender pointed corner turrets!
    tt_cx, tt_cn, tt_L, tt_D, tt_ang = 19.2, -3.5, 4.7, 3.5, 70.0
    tt_start = len(c.placements)
    with palette(hall=SANDSTONE, tower=SANDSTONE, gate=SANDSTONE, gable=SANDSTONE_WARM):
        tx0, tx1 = tt_cx - tt_L * 0.5, tt_cx + tt_L * 0.5
        tn0, tn1 = tt_cn - tt_D * 0.5, tt_cn + tt_D * 0.5
        c.shell('curtain', X(tx0), X(tx1), N(tn0), N(tn1), Y(18.0), Y(20.2), 0.44 * rs, grade='standard')
        voids_tt = Voids(Y(20.2))
        voids_tt.arch(0.0, 0.92 * sx, Y(20.2), Y(22.1), 0.22 * rs, 'torturm-gate', 'dress')
        c.run('gate', 'x', X(tt_cx), N(tn0), tt_L * sx, Y(20.2), Y(23.8), 0.46 * rs, voids_tt, grade='standard')
        c.run('gate', 'x', X(tt_cx), N(tn1), tt_L * sx, Y(20.2), Y(23.8), 0.46 * rs, voids_tt, grade='standard')
        c.shell('gate', X(tx0), X(tx1), N(tn0), N(tn1), Y(20.2), Y(23.8), 0.44 * rs, faces='lr', grade='standard')
        pointed_pane('x', X(tt_cx), N(tn0 + 0.14), Y(20.2), Y(22.1), Y(23.0), 0.88 * sx, -1)
        oak_deck(X(tt_cx - 1.0), X(tt_cx + 1.0), N(tn0 - 2.3), N(tn0 + 0.05),
               Y(20.15), Y(20.42))
        facade_run('x', tx0, tx1, tn0, 23.8, 31.3, bays=3, levels=2, side=-1, crenel_top=True)
        facade_run('x', tx0, tx1, tn1, 23.8, 31.3, bays=3, levels=2, side=1, crenel_top=True)
        facade_run('z', tn0, tn1, tx0, 23.8, 31.3, bays=2, levels=2, side=-1, crenel_top=True)
        facade_run('z', tn0, tn1, tx1, 23.8, 31.3, bays=2, levels=2, side=1, crenel_top=True)
        # Projecting stone oriel balcony on ESE face above the gateway
        c.shell('dress', X(tt_cx - 0.68), X(tt_cx + 0.68), N(tn0 - 0.72), N(tn0 + 0.05),
                Y(25.4), Y(27.0), 0.20 * rs, grade='standard')
        c.shell('cornice', X(tx0 - 0.22), X(tx1 + 0.22), N(tn0 - 0.22), N(tn1 + 0.22),
                Y(30.85), Y(31.35), 0.28 * rs, grade='standard')
        pitched_roof(tx0 + 0.22, tx1 - 0.22, tn0 + 0.22, tn1 - 0.22, 31.3, 35.1, axis='x', hip=0.34)
        c.drum('pinnacle', X(tt_cx), N(tt_cn), Y(35.0), Y(35.8), min(0.09 * rs, 0.16), 0.02, sides=8)
        for cx_k in (tx0 + 0.05, tx1 - 0.05):
            for cn_k in (tn0 + 0.05, tn1 - 0.05):
                slender_turret(cx_k, cn_k, 0.54, 29.0, 32.0, 34.6, pinnacle_y=None, sides=8, corbel=True)
        # Low slate-roofed east gate annex attached along Torturm's north end (OSM way 290215702)
        ax0, ax1 = tx1 - 0.2, tx1 + 3.8
        an0, an1 = tn0 + 0.2, tn1 - 0.2
        facade_run('x', ax0, ax1, an0, 20.1, 24.4, bays=2, levels=1, side=-1)
        facade_run('x', ax0, ax1, an1, 20.1, 24.4, bays=2, levels=1, side=1)
        facade_run('z', an0, an1, ax1, 20.1, 24.4, bays=1, levels=1, side=1)
        pitched_roof(ax0, ax1, an0, an1, 24.3, 26.2, axis='x', hip=0.22)
    rotate_slice(tt_start, tt_ang, tt_cx, tt_cn)

    # =========================================================================
    # 9. REFLECT NORTH-POSITIVE PLAN INTO GLTF (-Z = NORTH, +X = EAST)
    # =========================================================================
    for p in c.placements:
        x, y, z = p.position
        p.position = (x, y, -z)
        if p.block_type == 'MESH':
            p.parameters['vertices'] = [[a, b, -d] for a, b, d in p.parameters['vertices']]
            p.parameters['faces'] = [f[::-1] for f in p.parameters['faces']]

    return c.document(dict(
        study=c.form.name,
        summit=summit,
        courtyard_elevation=Y(22.9),
        preferred_camera_heading_deg=325.0,
        preferred_camera_azimuth_deg=145.0,
        plan_source='OSM contributors & Zeller Horn / aerial views; see docs/HOHENZOLLERN.md',
    ))
