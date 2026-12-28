"""Helix Keep. A stair is wound around a many-sided hall, bay by bay.

The masonry is set out on the flats; the stairs and gallery are cut from the
same radial divisions. One bay of level treads returns to the wall walk.
"""
from collections import defaultdict
from itertools import pairwise
import math

import numpy as np
import trimesh

from core.architectural_geometry import mesh_parameters
from . import castle
from .castleworks import vertices
from .grammar import Bounds, TOL
from .masonry import MAX_STRETCHER, _divisions, stretcher_target
from .historic import Voids, box_mesh, choice, hull, sector_mesh
from .rainbell import point, rod

PRODUCT = 'rainbell-keep'
SOUTH = -math.pi / 2
WIDTH = 2.4
KINDS = dict(castle.KINDS, gallery_arch='arch', wheel_step='circulation', wheel_seat='pier',
             helical_string='beam', drum_cap='entablature', watch='wall', watch_arch='arch',
             lozenge='ornament', spandrel_tile='ornament')
SUBSTANCES = dict(castle.SUBSTANCES, gallery_arch='sandstone', wheel_step='marble', wheel_seat='granite',
                  helical_string='hardwood', drum_cap='sandstone', watch='limestone', watch_arch='sandstone',
                  lozenge='glazed-tile', spandrel_tile='glazed-tile')


def _facet(c, start, angle, apothem):
    """Mitre a whole arched bay, including both faces of every voussoir.

    Local X runs along the tangent. Set each course out wider on its outside
    face so the end joint is radial, not a crack at every change of bearing.
    """
    co, si = math.cos(angle), math.sin(angle)
    for p in c.placements[start:]:
        if p.block_type == 'CUBE':
            m = box_mesh(p.position, p.dimensions)
        else:
            m = trimesh.Trimesh(vertices=vertices(p), faces=p.parameters['faces'], process=False)
        x, y, z = m.vertices.T
        r = apothem - z
        t = x * r / apothem
        m.vertices = np.column_stack((co * r - si * t, y, si * r + co * t))
        p.position, p.dimensions, data = mesh_parameters(m)
        p.block_type = 'MESH'
        p.parameters.update(data)
        p.parameters.pop('axis', None)


def _inlay(c, a, r, half, y, n):
    """Fill a shallow bed above the arcade. Four triangle cuts per lozenge."""
    pitch = 2 * half / n
    for i in range(n):
        x = (i + .5) * pitch - half
        corners = [(x + sx * pitch / 2, y + sy * .31) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        mids = [((u + w) / 2, (v + z) / 2) for (u, v), (w, z) in pairwise(corners + corners[:1])]

        def lay(role, polygon):
            c.mesh(role, hull([(dist * math.cos(a) - u * math.sin(a), v,
                                dist * math.sin(a) + u * math.cos(a))
                               for u, v in polygon for dist in (r, r + .068)]),
                   construction='lozenge frieze')

        lay('lozenge', mids)
        for j, corner in enumerate(corners):
            lay('spandrel_tile', [corner, mids[j - 1], mids[j]])


def _rotunda(c, radius, count, base, walk, hand):
    delta = math.tau / count
    apothem = radius * math.cos(delta / 2) - .38
    chord = 2 * apothem * math.tan(delta / 2)
    # The last spandrel reaches the centreline. Its *outer* face grows on
    # mitring. Bound its plan diagonal before rotating the bay; any extra
    # width belongs to the jambs, not to a stone too long for the masons.
    diagonal = math.sqrt(MAX_STRETCHER ** 2 - .76 ** 2)
    half = min(.29 * chord, diagonal * apothem / (apothem + .38) - .28)
    # End stones are skewed by as much as one wythe times tan(half angle).
    # Select the tighter bond for the whole drum when it would exceed stock.
    module = chord / _divisions(chord, stretcher_target(c.grade))
    grade = 'standard' if module + .76 * math.tan(delta / 2) > diagonal else c.grade
    for i in range(count):
        a = SOUTH + i * delta
        start = len(c.placements)
        v = Voids(base)
        # A ground arcade and a continuous band of pairs of upper lights.
        v.arch(0., half, base, base + 2.62, .28, f'drum.{i}', 'gallery_arch')
        for sign in (-1, 1):
            v.arch(sign * .19 * chord, .111 * chord, walk - 4.68, walk - 2.12, .2,
                   f'light.{i}.{sign}', 'gallery_arch')
        c.run('shell_wall', 'x', 0., 0., chord, base, walk - .62, .76, v, grade=grade, facet=i)
        _facet(c, start, a, apothem)
        _inlay(c, a, apothem + .38, chord / 2, walk - 5.18, c.pick('repeat', (4, 5, 6)))
        # The open inner edge of the elevated gallery stands on a colonnade.
        joint = a - delta / 2
        x, _, z = point(radius - 2.56, 0., joint)
        c.lathe('gallery', x, z, [(base, .46), (base + .53, .3), (walk - 1.13, .25),
                                  (walk - .62, .44)], sides=10, course=.78)
        u, v = [point(radius - 2.56, walk - .46, joint + k * delta) for k in (0, 1)]
        c.mesh('beam', rod(u, v, .38, .32), construction='gallery header')
        for k in range(4):
            b, d = [joint + j * delta / 4 for j in (k, k + 1)]
            c.mesh('drum_cap', sector_mesh(0, 0, radius - .87, radius, b, d, walk - .62, walk - .30),
                   construction='drum cornice')
            c.mesh('wall_walk', sector_mesh(0, 0, radius - 2.92, radius, b, d, walk - .30, walk),
                   construction='gallery flag', facet=i, joint=k)
        a0, a1 = [point(radius - 2.78, walk, joint + k * delta) for k in (0, 1)]
        c.rail(a0, a1, end_post=False)
        # Reserve the full landing facet, not a narrow notch in a merlon.
        if i != (-2 * hand) % count:
            arc = (joint, joint + delta)
            c.ring('parapet', 0., 0., radius, .4, walk, walk + .84, arc=arc)
            for k in range(2):
                b = joint + k * delta / 2
                c.ring('merlon', 0., 0., radius, .4, walk + .84, walk + 1.58, arc=(b, b + .3 * delta))


def _spiral(c, radius, count, base, walk):
    """Leave three bays clear for the gate; add whole flights on larger drums."""
    delta = math.tau / count
    flights = count - 4
    n = max(5, math.ceil((walk - base) / (.172 * flights)))
    rise = (walk - base) / (n * flights)
    thickness = rise
    inner, outer = radius, radius + WIDTH
    rails = [[], []]
    stride = max(1, int(1.42 / (delta * outer / n)))
    for i in range(flights + 1):
        a = SOUTH + (i + 1.5) * delta
        start = base + i * n * rise
        step = rise if i < flights else 0.
        for k in range(n):
            b, d = [a + j * delta / n for j in (k, k + 1)]
            top = start + (k + 1) * step
            c.mesh('wheel_step', sector_mesh(0, 0, inner, outer, b, d, top - thickness, top),
                   construction='radial tread' if step else 'return landing', flight=i, step=k)
            # The soffit is level within a flight. Each notched string is
            # separately bedded and packed up to its own wedge.
            for side, r in enumerate((inner + .24, outer - .24)):
                low = max(base, start - .23)
                height = top - thickness - low
                if height > TOL:
                    lifts = math.ceil(height / .66)
                    for j in range(lifts):
                        y0, y1 = [low + height * level / lifts for level in (j, j + 1)]
                        c.mesh('helical_string', sector_mesh(0, 0, r - .14, r + .14, b, d, y0, y1),
                               construction='stepped string', flight=i, step=k, side=side, course=j)
        for side, r in enumerate((inner + .24, outer - .24)):
            if start - .39 > base:
                for k in range(2):
                    b, d = [a + j * delta / 2 for j in (k, k + 1)]
                    c.mesh('beam', sector_mesh(0, 0, r - .16, r + .16, b, d, start - .39, start - .23,
                                               segments=4), construction='curved stair bearer', flight=i,
                           side=side, half=k)
                x, _, z = point(r, 0., a + delta / 2)
                c.lathe('wheel_seat', x, z, [(base, .38), (base + .11, .28),
                                              (start - .5, .2), (start - .39, .38)],
                        sides=8, course=.78, flight=i, side=side)
                for sign in (-1, 1):
                    end = point(r, start - .39, a + delta * (.5 + sign * .42))
                    c.mesh('beam', rod((x, max(base, start - 1.62), z), end, .13),
                           construction='stair bracket', flight=i)
        # Posts stand on tread centres, not the line joining two nosings.
        # The inside rail ends at the return to give access to the gallery.
        for side, r in enumerate((inner + .16, outer - .14)):
            if not side and not step:
                continue
            for k in range(0, n, stride):
                rails[side].append(point(r, start + (k + 1) * step, a + (k + .5) * delta / n))
            if (n - 1) % stride:
                rails[side].append(point(r, start + step * n, a + (n - .5) * delta / n))
    end = SOUTH + (count - 1.5) * delta - .086 / outer
    rails[1][-1] = point(outer - .14, walk, end)
    rails[1].append(point(radius - .2, walk, end))
    for stations in rails:
        for i, (p, q) in enumerate(pairwise(stations)):
            c.rail(p, q, end_post=i == len(stations) - 2)
    return flights, n, rise


def watch(c, x, z, base, deck, height, name):
    """Four open pavilions on the corners. Leave room inside each parapet for a basin."""
    start = len(c.placements)
    for sign in (-1, 1):
        v = Voids(base)
        v.arch(0., 1.04, base, base + 2.22, .27, name + '.passage', 'watch_arch')
        c.run('watch', 'x', 0., sign * 2.54, 5.56, base, deck - .51, .48, v)
        v = Voids(base)
        v.arch(0., .68, base + .82, deck - 1.76, .22, name + '.light', 'watch_arch')
        c.run('watch', 'z', 0., sign * 2.54, 4.6, base, deck - .51, .48, v)
    for i in range(9):
        c.add('beam', ((i - 4) * .63, deck - .355, 0.), (.22, .31, 5.56), construction='watch joist')
    c.slab('paving', -2.78, 2.78, -2.78, 2.78, deck - .2, deck, construction='watch paving')
    c.battlement(-2.78, 2.78, -2.78, 2.78, deck, .6, .88, .63)
    c.shift(start, x, z)
    c.bell(name, x, z, deck, height, 3.13, mirror=x < 0, outlet=2 if x > 0 else 0)


def _loggia(c, left, right, z, base):
    """One covered approach. Re-divide the run between the fixed towers."""
    count = math.ceil((right - left) / 3.46)
    pitch = (right - left) / count
    eave = base + 3.94
    for sign in (-1, 1):
        v = Voids(base)
        for j in range(count):
            v.arch((j + .5 - count / 2) * pitch, .345 * pitch, base,
                   eave - .345 * pitch - .64, .22, f'portico.{j}', 'watch_arch')
        c.run('watch', 'x', (left + right) / 2, z + sign * 1.14, right - left,
              base, eave, .44, v, register='loggia')
        for j in range(count):
            a, b = left + j * pitch, left + (j + 1) * pitch
            corners = [(x, eave + lift, z + sign * off) for x, lift, off in
                       ((a, .73, 0), (b, .73, 0), (b, -.16, 1.49), (a, -.16, 1.49))]
            c.roof_plane('inlay', corners, piece=.95, course=.58, rafter='beam', construction='cloister tile')
            c.mesh('visor', rod(corners[2], corners[3], .094), construction='weather strip')
            if sign < 0:
                c.mesh('ridge', rod(*corners[:2], .14), construction='ridge roll')


def compose(c):
    c.ratio(c.d / c.w, 'depth/width', 1., 1.17)
    hand = choice(c.request.parameters.get('hand', c.pick('hand', ('east', 'west'))), 'hand', ('east', 'west'))
    base = .78
    half = c.w / 2 - .41
    front = -c.d / 2 + 1.85
    back = c.d / 2 - .5
    radius = c.w * .296
    count = 4 * math.ceil(math.tau * radius / (4 * 4.3))
    walk = .385 * c.h * c.vary('rise', .054)
    c.core(-half, half, 0., base - .24, front, back)
    # Set out a continuous flag path through the Norman gate and the first
    # arcade to the inner court. No raised threshold hides a missing stair.
    for a, b in ((-half, -.92), (.92, half)):
        c.slab('paving', a, b, front, back, base - .24, base, module=1.43, construction='ward paving')
    inside = -radius + 3.8
    flags = math.ceil((inside - front) / 1.16)
    for i in range(flags):
        run = (inside - front) / flags
        c.add('paving', (0., base - .12, front + (i + .5) * run), (1.84, .24, run),
              step=i, construction='processional flag')
    c.slab('paving', -.92, .92, inside, back, base - .24, base, construction='ward paving')
    c.stair(-c.d / 2, front, base, 3., 'south')
    c.gate_tower(0., front + .84, 6.6, 4.4, base, base + 8.17, 1.19, open_passage=True)
    for sign in (-1, 1):
        c.rail((sign * 1.57, base, front + .15), (sign * (half - .15), base, front + .15))
        c.rail((sign * (half - .15), base, front + .32), (sign * (half - .15), base, back - .15))
        a, b = sorted((sign * 3.3, sign * (half - 3.54 - 2.78)))
        _loggia(c, a, b, front + 3.54, base)
        for end in (-1, 1):
            z = front + 3.54 if end < 0 else back - 3.54
            crest = c.h * (.53 if end < 0 else .76) * c.vary(f'sentinel.{end}', .05)
            watch(c, sign * (half - 3.54), z, base, base + (5.16 if end < 0 else 7.22),
                   crest, f'watch.{sign}.{end}')
    foregate = choice(c.request.parameters.get('foregate', 'none'), 'foregate', ('none', 'siege'))
    if foregate == 'siege':
        from .siege_gate import compose as siege_gate
        siege_gate(c)
    north_range = c.w >= 40 and c.d >= c.w + 5
    if north_range:
        from .mural import range_hall
        range_hall(c, back, base)
        for sign in (-1, 1):
            c.rail((sign*11, base, back-.15), (sign*(half-.32), base, back-.15))
    else:
        c.rail((-half + .32, base, back - .15), (half - .32, base, back - .15))
    _rotunda(c, radius, count, base, walk, 1 if hand == 'east' else -1)
    start = len(c.placements)
    flights, steps, rise = _spiral(c, radius, count, base, walk)
    if hand == 'west':
        c.mirror(start)
    c.bell('court', 0., 0., base, c.h, radius * .91, principal=True)
    return dict(typology='helical shell keep', drum_radius=radius, facets=count, gallery_level=walk,
                foregate=foregate == 'siege', north_range=north_range, hand=hand, flights=flights, steps_per_flight=steps, riser=rise)


def _plan(v):
    return v[0], v[2]


def _obstructions(steps, parts):
    """Sweep a 1.4 m lane through each wedge, not its axis-aligned box.

    Cull by bounding box, then test separating planes in the local radial
    frame. The high landing opens inward across the edge of the gallery.
    """
    positions = np.array([p.position for p in parts])
    extents = np.array([p.dimensions for p in parts]) / 2
    lo, hi = positions - extents, positions + extents
    bad = set()
    for tread, cut in steps:
        a, b, mid = [np.array(_plan(cut[k])) for k in (7, 11, 9)]
        radius = np.linalg.norm(mid)
        u = mid / radius
        v = np.array([-u[1], u[0]])
        if (b - a) @ v < 0:
            v = -v
        left, right = (a @ v) / (a @ u), (b @ v) / (b @ u)
        landing = tread.parameters.get('construction') == 'return landing'
        inner = radius - .85 if landing else radius + .5
        y = cut[6][1]
        x, z = mid
        near = np.flatnonzero((lo[:, 1] < y + 2.1 - TOL) & (hi[:, 1] > y + TOL) &
                             (lo[:, 0] < x + 2.5) & (hi[:, 0] > x - 2.5) &
                             (lo[:, 2] < z + 2.5) & (hi[:, 2] > z - 2.5))
        for i in near:
            p = parts[i]
            if p.block_type == 'MESH':
                xy = np.asarray(vertices(p))[:, (0, 2)]
            else:
                xy = np.array([(cx, cz) for cx in (lo[i, 0], hi[i, 0]) for cz in (lo[i, 2], hi[i, 2])])
            r, t = xy @ u, xy @ v
            # Reserve the end post and its projecting cap only on the final wedge.
            if (r.max() <= inner + TOL or r.min() >= radius + 1.90 - TOL
                    or (t - r * left).max() <= TOL
                    or (t - r * right).min() >= (-.20 if tread is steps[-1][0] else -TOL)):
                continue
            bad.add(p.id)
    return bad


def checks(parts):
    treads = sorted((p for p in parts if p.role == 'wheel_step'),
                    key=lambda p: (p.parameters['flight'], p.parameters['step']))
    flags = sorted((p for p in parts if p.role == 'wall_walk'),
                   key=lambda p: (p.parameters['facet'], p.parameters['joint']))
    steps = [(p, vertices(p)) for p in treads]
    walk = [(p, vertices(p)) for p in flags]
    base = [Bounds.of(p).high[1] for p in parts if p.parameters.get('construction') == 'processional flag']
    bad = set()
    if not steps or not walk or not base or any(len(v) != 12 for _, v in steps + walk):
        bad.add('spiral')
    else:
        # On each tread measure both ends of the shared radial joint and
        # the going at the narrow side. A bounding box cannot prove either.
        previous, level = None, base[0]
        landing = []
        for p, v in steps:
            if (previous and any(math.dist(_plan(previous[j + 4]), _plan(v[j])) > TOL for j in (6, 7))
                    or math.dist(v[7], v[11]) < .25 or math.dist(v[6], v[7]) < WIDTH - TOL):
                bad.add(p.id)
            if p.parameters.get('construction') == 'return landing':
                landing.append(v)
                if abs(v[6][1] - level) > TOL:
                    bad.add(p.id)
            elif landing or abs(v[0][1] - level) > TOL or not 0 < v[6][1] - level <= .18:
                bad.add(p.id)
            previous, level = v, v[6][1]
        for ((p, a), (_, b)) in pairwise(walk + walk[:1]):
            if any(math.dist(a[j + 4], b[j]) > TOL for j in (6, 7)):
                bad.add(p.id)
        if not landing or not all(any(math.dist(q, v[6]) <= TOL for _, v in walk)
                                  for q in (landing[0][7], landing[-1][11])):
            bad.add(treads[-1].id)
        bad.update(_obstructions(steps, parts))
    yield ('spiral', not bad, 'The rising wedges meet an open, level gallery.',
           'Broken or obstructed spiral stair or gallery loop.', sorted(bad))

    # Under both edges of each tread, follow its stringer beds down to
    # the curved bearer. Flight zero sits directly on the ward paving.
    seats, blocks, columns = defaultdict(dict), defaultdict(list), defaultdict(list)
    for p in parts:
        if p.role == 'helical_string':
            blocks[p.parameters['flight'], p.parameters['step'], p.parameters['side']].append(p)
        if p.parameters.get('construction') == 'curved stair bearer':
            seats[p.parameters['flight'], p.parameters['side']][p.parameters['half']] = p
        if p.role == 'wheel_seat':
            columns[p.parameters['flight'], p.parameters['side']].append(p)
    bad = []
    for p, v in steps:
        if len(v) != 12 or not base:
            bad.append(p.id)
            continue
        i, k = p.parameters['flight'], p.parameters['step']
        for side, f in enumerate((.1, .9)):
            x, y, z = (a + f * (b - a) for a, b in zip(v[3], v[2]))
            pieces = sorted(blocks[i, k, side], key=lambda q: -q.position[1])
            for q in pieces:
                u = vertices(q)
                if len(u) != 12 or math.dist((x, y, z), [(a + b) / 2 for a, b in zip(u[8], u[9])]) > TOL:
                    bad.append(q.id)
                y = Bounds.of(q).low[1]
            if i == 0:
                ok = abs(y - base[0]) <= TOL
            else:
                support = seats[i, side]
                ok = set(support) == {0, 1} and all(abs(y - Bounds.of(b).high[1]) <= TOL
                                                   for b in support.values())
            if not ok:
                bad.append(p.id)
    # Bearer halves meet over the capital. Check the actual shared face
    # back down every drum, not just a count of column components.
    for key, halves in seats.items():
        if set(halves) != {0, 1} or not base:
            continue
        a, b = (vertices(halves[k]) for k in range(2))
        stack = sorted(columns[key], key=lambda p: -p.position[1])
        if (not stack or len(a) != 20 or len(b) != 20 or
                any(math.dist(a[j + 8], b[j]) > TOL for j in (0, 1, 10, 11))):
            bad.append(halves[0].id)
            continue
        x, y, z = ((u + v) / 2 for u, v in zip(b[0], b[1]))
        for p in stack:
            box = Bounds.of(p)
            if math.dist((p.position[0], box.high[1], p.position[2]), (x, y, z)) > TOL:
                bad.append(p.id)
            y = box.low[1]
        if abs(y - base[0]) > TOL:
            bad.append(stack[-1].id)
    yield ('stair_beds', bool(steps) and not bad, 'Both ends of each wedge sit on fitted strings.',
           'A stair bearer or stringer is out of bed.', sorted(set(bad)))
