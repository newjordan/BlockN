"""Specialist work shared by the Norman and German castle architects.

Fit each light in its local wall before the architect bends, turns or reflects
that wing. These are actual members, not textures or a second scene.
"""
from collections import Counter, defaultdict
from itertools import pairwise
import math

from .grammar import Bounds, TOL
from .historic import oriented_profile


def casement(c, axis, along, cross, sill, spring, half, *, transom=None):
    """The joiner cuts the frame. The glazier fills only the remaining cells."""
    h, w = spring - sill, 2 * half
    bar = min(.064, h / 8, w / 9)
    host = c.host('casement')
    # A tall light has a transom. Keep the Palas' prescribed rail where given.
    rows = max(1, math.ceil(h / (1.25 if c.detail != 'presentation' else .85)))
    levels = [sill + bar / 2]
    if transom is not None:
        levels.append(sill + transom * h)
    else:
        levels.extend(sill + k * h / rows for k in range(1, rows))
    levels.append(spring - bar / 2)
    cols = max(1, math.ceil(w / .82))
    studs = [along - half + bar / 2 + k * (w - bar) / cols for k in range(cols + 1)]

    def piece(role, x0, x1, y0, y1, part):
        pos = ((x0 + x1) / 2, (y0 + y1) / 2, cross)
        dims = (x1 - x0, y1 - y0, .028 if role == 'light' else .08)
        c.add(role, pos if axis == 'x' else pos[::-1], dims if axis == 'x' else dims[::-1],
              casement_id=host, construction=part)

    for y in levels:
        piece('casement', along - half, along + half, y - bar / 2, y + bar / 2, 'oak rail')
    for a, b in pairwise(levels):
        lo, hi = a + bar / 2, b - bar / 2
        for x in studs:
            piece('casement', x - bar / 2, x + bar / 2, lo, hi, 'oak stile')
        for u, v in pairwise(studs):
            piece('light', u + bar / 2, v - bar / 2, lo, hi, 'fitted pane')


def round_light(c, axis, along, cross, sill, spring, half, *, transom=None):
    casement(c, axis, along, cross, sill, spring, half, transom=transom)
    # Match the intrados samples of Composer.arch_head exactly.
    n = 2 * (max(5, math.ceil(math.pi * half / .42) | 1))
    arc = [(half * math.cos(i * math.pi / n), spring + half * math.sin(i * math.pi / n))
           for i in range(n + 1)]
    c.mesh('light', oriented_profile(arc, .028, axis, along, cross), construction='round fanlight')


def dress_lights(c, voids, axis, along, cross, sign):
    """Glaze chamber windows, never passage arches or the open rectangular lights."""
    sills = {v['id']: voids.base + v['sill'] for v in voids.specs}
    for at, half, spring, ring, oid, role in voids.arches:
        if role != 'window_arch':
            continue
        sill = sills[oid]
        round_light(c, axis, along + at, cross - sign * .26, sill, spring, half)
        # The two sills of a paired hall light meet at the centre of the pier.
        width = 2 * (half + ring)
        pos = (along + at, sill - .065, cross + sign * .075)
        dims = (width, .13, .15)
        c.add('light_sill', pos if axis == 'x' else pos[::-1], dims if axis == 'x' else dims[::-1],
              opening_id=oid, construction='projecting stone sill')


def chamber(c, voids, front, width, depth, crown, top):
    """Bridge the vault on side ledgers. Cut the lights from the finished floor."""
    span, run = width - 2 * c.T, depth - 2 * c.T
    z = front + depth / 2
    # Even the tallest joist must clear the extrados. Leave room for the
    # window head and a full course under the deck on low gatehouses.
    if top - crown < 2.45:
        raise ValueError('gate tower needs more height for the chamber above the vault')
    floor = max(crown + .46, voids.base + .53 * (top - voids.base))
    for side in (-1, 1):
        c.add('chamber_ledger', (side * (span - .18) / 2, floor - .375, z), (.18, .15, run),
              construction='oak wall plate')
    bays = math.ceil((run - .16) / .65)
    for i in range(bays + 1):
        c.add('chamber_joist', (0, floor - .18, z + (i / bays - .5) * (run - .16)),
              (span, .24, .16), construction='oak cross joist')
    boards = math.ceil(span / .28)
    for i in range(boards):
        c.add('chamber_board', (span * ((i + .5) / boards - .5), floor - .03, z),
              (span / boards, .06, run), construction='oak floorboard')

    count = c.pick('chamber.lights', (2, 3))
    pitch, half = 1.12, .32
    sill = floor + min(.87, .28 * (top - floor))
    spring = sill + min(1.65, (top - sill - 1.1) * .76)
    if spring - sill < .45:
        spring = top - 1.03
    for i in range(count):
        x = pitch * (i - (count - 1) / 2)
        oid = f'gate.chamber.{i}'
        voids.arch(x, half, sill, spring, .18, oid, 'window_arch')
        round_light(c, 'x', x, front + .26, sill, spring, half)
        edge = -1 if i == 0 else 1 if i == count - 1 else 0
        c.add('light_sill', (x + edge * .105, sill - .08, front - .16), (pitch + abs(edge) * .21, .16, .32),
              opening_id=oid, construction='continuous sill')
        c.arch_head('chamber_hood', 'x', x, front - .09, .18, half, spring, pitch / 2 - half,
                    opening_id=oid, voussoir_role='chamber_wedge')
        c.add('chamber_hood', (x, spring + pitch / 2 + .06, front - .135), (pitch, .12, .27),
              construction='drip course')
    for i in range(count + 1):
        x = pitch * (i - count / 2)
        for y in (sill + .065, spring - .065):
            c.add('chamber_hood', (x, y, front - .14), (.38, .13, .28), construction='cushion block')
        c.lathe('chamber_shaft', x, front - .13, [(sill + .13, .13), (spring - .13, .105)], sides=10)


def _deck(parts):
    """Measure the bearing lines and the continuity of the boarded surface."""
    def row(role, axis):
        return sorted((Bounds.of(p) for p in parts if p.role == role), key=lambda b: b.low[axis])

    plates = row('chamber_ledger', 0)
    joists = row('chamber_joist', 2)
    boards = row('chamber_board', 0)
    if len(plates) != 2 or len(joists) < 2 or not boards:
        return False
    if plates[0].high[0] > plates[1].low[0] + TOL:
        return False
    left, right = plates[0].low[0], plates[1].high[0]
    near, far = joists[0].low[2], joists[-1].high[2]
    gaps = [abs(u.high[0] - v.low[0]) for u, v in pairwise(boards)]
    gaps.extend((abs(boards[0].low[0] - left), abs(boards[-1].high[0] - right)))
    for j in joists:
        gaps.extend((abs(j.low[0] - left), abs(j.high[0] - right)))
        gaps.extend(abs(j.low[1] - p.high[1]) for p in plates)
    for p in plates + boards:
        gaps.extend((abs(p.low[2] - near), abs(p.high[2] - far)))
    # Every board crosses every joist. Check both extremes of the bearing
    # plane rather than trusting the first joist or testing the full grid.
    tops = [j.high[1] for j in joists]
    beds = [b.low[1] for b in boards]
    gaps.extend((max(tops) - min(beds), max(beds) - min(tops)))
    surface = [b.high[1] for b in boards]
    gaps.append(max(surface) - min(surface))
    return max(gaps) <= TOL and all(-TOL <= b.low[2] - a.high[2] <= .49 + TOL for a, b in pairwise(joists))


def portal(c, front, floor, spring, half):
    """Build a stepped Norman surround on the exterior face only, clear of the opening."""
    # First the plinths, shafts and spreading imposts; then two orders of
    # individually cut wedges. Each order has its own key and joint spacing.
    for side in (-1, 1):
        x = side * (half + .24)
        for lo, hi, width, depth in ((floor, floor + .20, .46, .34),
                                      (floor + .20, floor + .32, .38, .31),
                                      (spring - .33, spring - .17, .38, .31),
                                      (spring - .17, spring, .48, .36)):
            c.add('portal_dress', (x, (lo + hi) / 2, front - depth / 2), (width, hi - lo, depth),
                  construction='jamb dressing')
        c.lathe('portal_shaft', x, front - .16, [(floor + .32, .155), (spring - .33, .135)],
                sides=12, course=.48)
    detail = c.pick('portal.carving', ('billet', 'chevron'))
    courses = ((half, half + .21, .18), (half + .21, half + .48, .28))
    counts = [max(7, math.ceil(math.pi * r / .33) | 1) for r, _, _ in courses]
    # Stagger the joints, but share every chord along the common arc.
    cuts = sorted({k / (2*n) for n in counts for k in range(2*n + 1)})
    for order, ((inner, outer, depth), count) in enumerate(zip(courses, counts)):
        host = c.host('archivolt')
        for k in range(count):
            def point(r, u):
                angle = math.pi * (k + u) / count
                return r * math.cos(angle), spring + r * math.sin(angle)

            def cut(role, outline, offset, thickness, **tags):
                mesh = oriented_profile(outline, thickness, 'x', 0., front - offset - thickness / 2)
                c.mesh(role, mesh, **tags)

            shared = [v * count - k for v in cuts if k / count <= v <= (k + 1) / count]
            samples = (0., .5, 1.)
            outline = [point(outer, u) for u in (samples if order else shared)]
            outline += [point(inner, u) for u in reversed(shared if order else samples)]
            key = k == count // 2
            cut('archivolt', outline, 0., depth, construction='ashlar voussoir arch',
                unit='voussoir', host_id=host, course=k, keystone=key, opening_id='gate.front', order_index=order)
            if order == 1:
                if detail == 'billet':
                    relief = [point(r, u) for r, u in ((inner+.06,.22), (outer-.055,.22),
                                                      (outer-.055,.78), (inner+.06,.78))]
                else:
                    relief = [point(r, u) for r, u in ((inner+.04,.08), (outer-.12,.5), (inner+.04,.92),
                                                      (inner+.13,.92), (outer-.035,.5), (inner+.13,.08))]
                cut('portal_carving', relief, depth, .055, construction=detail)


def vertices(p):
    return [tuple(x + u * d for x, u, d in zip(p.position, v, p.dimensions))
            for v in p.parameters.get('vertices', ())]


def _closed(stones):
    """A closed ring has one central key and shared radial cut faces in world space."""
    stones.sort(key=lambda p: p.parameters.get('course', -1))
    mid = len(stones) // 2
    if not mid or len(stones) % 2 == 0 or any(
            p.parameters.get('course') != i or bool(p.parameters.get('keystone')) != (i == mid)
            for i, p in enumerate(stones)):
        return False
    for a, b in pairwise(map(vertices, stones)):
        if sum(any(math.dist(u, v) <= TOL for v in b) for u in a) < 4:
            return False
    return True


def _ends(p, axis):
    """Midpoints of the two narrow faces in plan, including on turned wings."""
    if p.block_type == 'CUBE':
        return [tuple(p.position[i] + (sign * p.dimensions[i] / 2 if i == axis else 0.) for i in (0, 2))
                for sign in (-1, 1)]
    corners = sorted((v for v in vertices(p) if v[1] < p.position[1]), key=lambda v: v[axis])
    if len(corners) != 4:
        return []
    return [tuple((a[i] + b[i]) / 2 for i in (0, 2)) for a, b in (corners[:2], corners[2:])]


def _fitted(parts):
    """Measure the bays between successive rails, even on a rotated wing."""
    rails = sorted((Bounds.of(p) for p in parts if p.parameters.get('construction') == 'oak rail'),
                   key=lambda r: r.low[1])
    if len(rails) < 2:
        return False
    infill = [p for p in parts if p.parameters.get('construction') != 'oak rail']
    fitted = 0
    for a, b in pairwise(rails):
        row = []
        for p in infill:
            box = Bounds.of(p)
            if abs(box.low[1] - a.high[1]) <= TOL and abs(box.high[1] - b.low[1]) <= TOL:
                if not all(r.low[i] - TOL <= box.low[i] and box.high[i] <= r.high[i] + TOL
                           for r in (a, b) for i in (0, 2)):
                    return False
                row.append(p)
        if len(row) < 3 or not len(row) % 2:
            return False
        axis = max((0, 2), key=a.span)
        row.sort(key=lambda p: p.position[axis])
        if any(p.role != ('light' if j % 2 else 'casement') for j, p in enumerate(row)):
            return False
        # Shear on the palace is not strictly affine across a whole pane.
        # Thin panes and their thicker stiles must still meet within 2 mm.
        ends = [_ends(p, axis) for p in row]
        if not all(ends) or any(math.dist(u[1], v[0]) > .002 for u, v in pairwise(ends)):
            return False
        fitted += len(row)
    return fitted == len(infill)


def checks(placements):
    if any(p.role == 'gate_tower' for p in placements):
        floor = [p for p in placements if p.role in ('chamber_board', 'chamber_ledger', 'chamber_joist')]
        ok = _deck(floor)
        yield ('chamber_floor', ok, 'Gate chamber boards span seated joists.',
               'The chamber has a gap or an unseated joist.', [] if ok else [p.id for p in floor])
    arches, frames = defaultdict(list), defaultdict(list)
    for p in placements:
        if p.parameters.get('unit') == 'voussoir':
            arches[p.parameters.get('host_id')].append(p)
        if 'casement_id' in p.parameters:
            frames[p.parameters['casement_id']].append(p)
    for code, groups, check, passed, failed in (
        ('stone_joints', arches, _closed, 'Arch rings close against their keys.', 'An arch has a missing key or open joint.'),
        ('window_fit', frames, _fitted, 'Glazing fits the oak frames.', 'A casement has missing or displaced members.'),
    ):
        if groups:
            bad = [p.id for group in groups.values() if not check(group) for p in group]
            yield code, not bad, passed, failed, bad


def work_order(placements):
    """Partition the actual bill; a slate tile belongs to the roofer, not the mason."""
    def trade(p):
        if p.role in ('crag', 'motte', 'terrace'):
            return 'earthworks'
        if p.substance == 'terracotta' or p.role in ('lozenge', 'spandrel_tile'):
            return 'potters'
        if p.kind == 'roof' or p.role in ('roof', 'spire', 'keep_roof', 'tower_roof', 'turret_roof'):
            return 'roofers'
        if p.substance in ('oak', 'hardwood', 'painted-timber', 'cedar'):
            return 'joiners'
        return {'window-glass': 'glaziers', 'painted-linen': 'painters',
                'bell-bronze': 'metalworkers'}.get(p.substance, 'stonemasons')
    return dict(sorted(Counter(trade(p) for p in placements).items()))
