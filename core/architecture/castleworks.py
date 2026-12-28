"""Specialist work shared by the Norman and German castle architects.

Fit each light in its local wall before the architect bends, turns or reflects
that wing. These are actual members, not textures or a second scene.
"""
from collections import Counter, defaultdict
from itertools import pairwise
import math

from .grammar import Bounds, TOL
from .historic import Voids, oriented_profile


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


def chamber(c, voids, front, width, depth, crown, top, patrol=None):
    """Bridge the vault on side ledgers. Cut the lights from the finished floor."""
    span, run = width - 2 * c.T, depth - 2 * c.T
    z = front + depth / 2
    # Even the tallest joist must clear the extrados. Leave room for the
    # window head and a full course under the deck on low gatehouses.
    if top - crown < 2.45:
        raise ValueError('gate tower needs more height for the chamber above the vault')
    floor = max(crown + .46, voids.base + .53 * (top - voids.base))
    if patrol is not None:
        if not crown + .75 <= patrol <= top - 3.2:
            raise ValueError('patrol must clear the vault and leave space for the arch')
        floor = patrol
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


def portal(c, front, floor, spring, half, *, dogs=False):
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
            if dogs and order == 0:
                from .historic import hull
                base = [(*point(r, u), front-depth) for r in (inner+.035, outer-.035) for u in (.19, .81)]
                apex = (*point(inner+.105, .5), front-depth-.105)
                c.mesh('portal_carving', hull(base+[apex]), construction='dogtooth', tooth=k)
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


def hoist_head(c, spring, half):
    travel = max(2.4, c.player.clearances().door_height if c.player else 0)
    return spring + half + .12 + travel + .24


def gate_slot(c, front, floor, spring, half, grille=None):
    """Stone groove backs carry a transverse oak head above the drawn grille."""
    back = front + .22
    head = spring + half + .12
    clearance = max(2.2, c.player.clearances().door_height if c.player else 0)
    foot = floor + clearance
    leaf_top = head
    if grille:
        head = hoist_head(c, spring, half)
        travel = head - leaf_top - .24 if grille == 'raised' else 0
        foot, leaf_top = floor + travel, leaf_top + travel
        for sign in (-1, 1):
            x = sign * (half + .06) * 2 / 3
            c.member('gate_chain', x-.022, x+.022, leaf_top, head, front+.058, front+.102,
                     construction='lifting chain')
    for side in (-1, 1):
        a, b = sorted((side * (half + .14), side * (half + c.T)))
        courses = math.ceil((head - floor) / .45)
        rise = (head - floor) / courses
        for i in range(courses):
            c.member('gate_guide', a, b, floor + i * rise, floor + (i + 1) * rise,
                     front, back, construction='rebated jamb')
    c.member('gate_header', -half - c.T, half + c.T, head, head + .19, front, back,
             construction='oak suspension beam')
    for i in range(7):
        x = (half + .06) * (i - 3) / 3
        c.member('portcullis', x - .04, x + .04, foot, leaf_top, front + .04, front + .12,
                 construction='iron-shod pale', **({'grille': grille} if grille else {}))
    # Rails bear on the back faces of the pales, not through their centres.
    for i in range(3):
        y = foot + (leaf_top - foot) * (i + .5) / 3
        c.member('portcullis', -half - .1, half + .1, y - .04, y + .04, front + .12, back - .04,
                 construction='oak rail')
    return back


def _drawn(parts):
    def row(role):
        return sorted((Bounds.of(p) for p in parts if p.role == role), key=lambda b: b.low[0])

    guides, beams, grate = map(row, ('gate_guide', 'gate_header', 'portcullis'))
    uprights = [b for b in grate if b.span(1) > b.span(0)]
    rails = [b for b in grate if b.span(1) <= b.span(0)]
    stacks = defaultdict(list)
    for stone in guides:
        stacks[stone.low[0]].append(stone)
    guides = []
    for stack in stacks.values():
        stack.sort(key=lambda b: b.low[1])
        if any(abs(a.high[1] - b.low[1]) > TOL or a.overlap(b, 2) < .2 for a, b in pairwise(stack)):
            return False
        guides.append(Bounds(stack[0].low, stack[-1].high))
    if (len(guides), len(beams), len(uprights), len(rails)) != (2, 1, 7, 3):
        return False
    beam, = beams
    left, right = guides
    if abs(left.low[1] - right.low[1]) > TOL:
        return False
    if any(abs(g.high[1] - beam.low[1]) > TOL or g.overlap(beam, 0) < .1 or
           g.overlap(beam, 2) < .15 for g in guides):
        return False
    if not (0 < uprights[0].low[0] - left.high[0] < .14 and
            0 < right.low[0] - uprights[-1].high[0] < .14):
        return False
    chains = row('gate_chain')
    mode = {p.parameters.get('grille') for p in parts if p.role == 'portcullis' and
            p.dimensions[1] > p.dimensions[0]}
    top, clearance = beam.low[1], 2.2
    if chains or mode != {None}:
        if len(chains) != 2 or mode not in ({'raised'}, {'lowered'}):
            return False
        top = chains[0].low[1]
        clearance = 0 if mode == {'lowered'} else 2.4
        for chain, pale in zip(chains, (uprights[1], uprights[-2])):
            if (abs(chain.high[1] - beam.low[1]) > TOL or abs(chain.low[1] - top) > TOL or
                    any(chain.overlap(pale, i) < chain.span(i) - TOL for i in (0, 2))):
                return False
        if any(abs(p.low[1] - uprights[0].low[1]) > TOL for p in uprights):
            return False
        if not clearance and abs(uprights[0].low[1] - left.low[1]) > TOL:
            return False
    return all(b.low[1] >= left.low[1] + clearance - TOL and left.low[2] < b.low[2] and
               b.high[2] < left.high[2] for b in grate) and all(
        abs(p.high[1] - top) <= TOL and abs(p.high[2] - r.low[2]) <= TOL and
        p.overlap(r, 0) > 0 and p.overlap(r, 1) > 0 for p in uprights for r in rails)


def checks(placements):
    if any("watch_ring" in p.parameters or "console" in p.parameters for p in placements):
        yield ("gate_crown", crown_intact(placements), "Vault and consoles complete.",
               "Broken roof ring or machicolation bearing.", [])
    patrol = next((p.parameters['gate_walk'] for p in placements if 'gate_walk' in p.parameters), None)
    if patrol:
        ok = gate_route(patrol, [(p.role, Bounds.of(p)) for p in placements])
        yield ('gate_walk', ok, 'Patrol crosses the gate chamber.',
               'Broken ledger seat or interrupted gate crossing.', [])
    rooms = defaultdict(list)
    for p in placements:
        if "watch" in p.parameters:
            rooms[tuple(p.parameters["watch"])].append(p)
    if rooms:
        boxes = [Bounds.of(p) for p in placements]
        bad = [p.id for layout, row in rooms.items() if not watch_route(
            layout, [(q.role, Bounds.of(q)) for q in row], boxes) for p in row]
        yield ("corner_watch", not bad, "Rear patrol turns inside.", "Broken guardroom or turn.", bad)
    crossings = defaultdict(list)
    for p in placements:
        if "crossing" in p.parameters and p.role.startswith("drum_"):
            crossings[tuple(p.parameters["crossing"])].append(p)
    if crossings:
        boxes = [Bounds.of(p) for p in placements]
        bad = [p.id for layout, row in crossings.items() if not drum_route(
            layout, [(q.role, Bounds.of(q)) for q in row], boxes) for p in row]
        yield ("drum_patrol", not bad, "Patrol crosses the drum.", "Broken drum stair or passage.", bad)
    galleries = defaultdict(list)
    for p in placements:
        if "gallery" in p.parameters:
            galleries[p.parameters["gallery"]].append(p)
    if galleries:
        curtain = [Bounds.of(p) for p in placements if p.role in ("wall_walk", "curtain_wall")]
        guards = [Bounds.of(p) for p in placements if p.role in ("parapet", "mural_tower")]
        bad = [p.id for row in galleries.values() if not _gallery_route(row, curtain, guards) for p in row]
        yield ("mural_gallery", not bad, "Seated galleries link adjacent walks.",
               "Gallery bearing, boarding or access failed.", bad)
    flights = defaultdict(list)
    for p in placements:
        if p.role in ('ward_step', 'ward_fill'):
            flights[p.parameters['flight']].append(p)
    mouths = {p.parameters["stair_access"]: p.id for p in placements if "stair_access" in p.parameters}
    if flights or mouths:
        beds = [Bounds.of(p) for p in placements if p.role in ('curtain_wall', 'wall_walk')]
        guards = [Bounds.of(p) for p in placements if p.role == 'parapet']
        bad = [p.id for row in flights.values() if not _ward_route(row, beds, guards) for p in row]
        bad.extend(mouths[key] for key in mouths.keys() - flights.keys())
        yield ('ward_access', not bad, 'Stair courses bear up to open rampart landings.',
               'A flight is broken or its landing blocked.', bad)
    slot = [p for p in placements if p.role in ('gate_guide', 'gate_header', 'portcullis', 'gate_chain')]
    if slot:
        ok = _drawn(slot)
        code = 'lowered_grille' if any(p.parameters.get('grille') == 'lowered' for p in slot) else 'raised_grille'
        yield (code, ok, 'Grille seated in its selected position under a supported header.',
               'Check the grille, its guides and header bearings.', [] if ok else [p.id for p in slot])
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


def ward_stair(c, axis, start, end, inner, sign, top, mouths=()):
    """Receding masonry courses, ending in a square turn onto the rampart."""
    from .masonry import MAX_STRETCHER
    clear = c.player.clearances() if c.player else None
    rise = min(.19, clear.stair_max_rise) if clear else .19
    going = max(.30, clear.stair_min_going) if clear else .30
    width = c.passage(1.35)
    count = math.ceil(top / rise)
    length = (count - 1) * going + width
    # Leave a level approach beyond the battered feet of the towers.
    if end - start < length + 4:
        return [(start, end)]
    foot = (start + end - length) / 2
    if any(a < foot + length and b > foot - 1 for a, b in mouths):
        return [(start, end)]
    head = foot + length
    lo, hi = sorted((inner, inner - sign * width))
    for i in range(count):
        a = foot + i * going
        blocks = math.ceil((head - a) / MAX_STRETCHER)
        length_per_block = (head - a) / blocks
        for j in range(blocks):
            left, right = a + j * length_per_block, a + (j + 1) * length_per_block
            x0, x1, z0, z1 = (left, right, lo, hi) if axis == 'x' else (lo, hi, left, right)
            c.member('ward_fill' if j else 'ward_step', x0, x1, top * i / count, top * (i + 1) / count,
                     z0, z1, construction='rampart stair course', flight=f'{axis}:{inner}:{start}',
                     axis=axis, outward=sign)
    return [(start, head - width), (head, end)]


def _ward_route(parts, beds, guards):
    """Read each bearing and exposed going, then sweep the turn across the wall."""
    from .grammar import paved_below
    along = 0 if parts[0].parameters['axis'] == 'x' else 2
    cross = 2 - along
    sign = parts[0].parameters['outward']
    courses = defaultdict(list)
    for p in parts:
        box = Bounds.of(p)
        courses[box.low[1]].append(box)
    steps = sorted((Bounds.of(p) for p in parts if p.role == 'ward_step'), key=lambda b: b.low[1])
    if not steps or len(steps) != len(courses):
        return False
    if abs(steps[0].low[1]) > TOL or any(s.span(1) > .19 + TOL for s in steps):
        return False
    for lower, upper in pairwise(steps):
        if not all(paved_below(block, courses[lower.low[1]]) for block in courses[upper.low[1]]):
            return False
        if upper.low[along] - lower.low[along] < .30 - TOL:
            return False
    landing = steps[-1]
    if min(landing.span(along), landing.span(cross)) < 1.35 - TOL:
        return False
    edge = landing.high[cross] if sign > 0 else landing.low[cross]
    lo, hi = list(landing.low), list(landing.high)
    lo[cross], hi[cross] = sorted((edge, edge + sign * 1.1))
    lo[1], hi[1] = landing.high[1], landing.high[1] + 2.1
    turn = Bounds(tuple(lo), tuple(hi))
    return paved_below(turn, beds) and not any(turn.intersects(b) for b in guards)


def gallery(c, sign, face, thick, depth, z, reach, top, grade):
    """Turn in from both curtain walks onto a timber bridge past a mural tower."""
    tag = {'gallery': f'{sign}:{z}'}
    edge = sign * (face - depth)
    width = 1.5
    span = reach + width
    for side in (-1, 1):
        at = z + side * (reach + width / 2)
        for u, v, height in ((thick, depth, top), (depth, depth + width, top - .58)):
            c.ashlar('gallery_pier', (sign * (face - (u + v) / 2), height / 2, at),
                     (v - u, height, width), grade=grade, **tag)
    def timber(role, u, v, bottom, crown, start, end):
        c.member(role, edge - sign * u, edge - sign * v, top + bottom, top + crown,
                 z + start, z + end, construction='oak mural gallery', **tag)
    for u in (.05, width - .35):
        timber('gallery_girder', u, u + .30, -.58, -.08, -span, span)
    count = math.ceil(2 * span / .28)
    pitch = 2 * span / count
    for i in range(count):
        timber('gallery_board', 0, width, -.08, 0, i * pitch - span, (i + 1) * pitch - span)
    for u, run in ((0, reach), (width - .1, span)):
        bays = math.ceil(2 * run / 1.6)
        for i in range(bays + 1):
            at = (.1 - run) * (1 - 2 * i / bays)
            timber('gallery_rail', u, u + .1, 0, .95, at - .05, at + .05)
        timber('gallery_rail', u, u + .1, .95, 1.05, -run, run)
    for side in (-1, 1):
        a, b = sorted((side * span, side * (span - .1)))
        timber('gallery_rail', thick - depth, width - .1, .95, 1.05, a, b)
        timber('gallery_rail', thick - depth, thick - depth + .1, 0, .95, a, b)


def _gallery_route(parts, curtain, guards):
    from .grammar import paved_below
    rows = defaultdict(list)
    for p in parts:
        rows[p.role].append(Bounds.of(p))
    beams = rows['gallery_girder']
    if len(beams) != 2 or not rows['gallery_board']:
        return False
    piers = rows['gallery_pier']
    beds = piers + rows['gallery_board'] + curtain
    for pier in piers:
        if pier.low[1] > TOL and not paved_below(pier, piers):
            return False
    for beam in beams:
        for z in (beam.low[2], beam.high[2] - 1.5):
            seat = Bounds((*beam.low[:2], z), (*beam.high[:2], z + 1.5))
            if not paved_below(seat, piers):
                return False
        for board in rows['gallery_board']:
            if abs(board.low[1] - beam.high[1]) > TOL or board.overlap(beam, 0) < .29:
                return False
    mid = sum(b.low[0] + b.high[0] for b in beams) / 4
    near, far = beams[0].low[2], beams[0].high[2]
    y = rows['gallery_board'][0].high[1]
    toward_wall = math.copysign(1, mid)
    wall = max((x for b in piers for x in (b.low[0], b.high[0])), key=abs) + toward_wall * 1.4
    routes = [Bounds((mid - .60, y, near + .15), (mid + .60, y + 2.1, far - .15))]
    for z in (near + .15, far - 1.35):
        routes.append(Bounds((min(mid, wall), y, z), (max(mid, wall), y + 2.1, z + 1.2)))
    return all(paved_below(r, beds) and not any(r.intersects(g) for g in guards + rows['gallery_rail'])
               for r in routes)


def hall_bridge(c, x, wall, edge, walk, hall):
    """Five oak balks span the rear stair from a freestanding pier onto the curtain."""
    count = math.ceil((hall - walk) / .19)
    rise = (hall - walk) / count
    c.ashlar('gallery_pier', (x, walk / 2, edge - 2.18), (1.8, walk, 1.36),
             register='postern pier')
    for i in range(count):
        for j in range(5):
            left = x - .9 + j * .36
            c.member('bridge', left, left + .36, walk + i * rise, walk + (i + 1) * rise,
                     wall, edge + .4 - i * .38, construction='postern tread' if i else 'postern balk')
    for side in (-1, 1):
        at = x + side * .83
        for i in range(count):
            end = edge + .4 - i * .38
            start = end - .38 if i < count - 1 else wall
            y = walk + (i + 1) * rise
            for z in (start + .06, end - .06):
                c.member('gallery_rail', at - .06, at + .06, y, y + .94, z - .06, z + .06,
                         construction='postern stanchion')
            c.member('gallery_rail', at - .06, at + .06, y + .94, y + 1.06, start, end,
                     construction='postern guard')


def drawbridge(c, front, width, depth, floor):
    """Lowered leaf over a dry ditch. Local coordinates precede the gate shift."""
    def box(role, half, bottom, top, start, end, x=0):
        c.member(role, x-half, x+half, floor+bottom, floor+top, front+start, front+end)

    # Recess the inner bank below the heel; the toe bears on the far bank.
    for half, start, end, level in ((width/2, -1.2, depth, -.55), (1.9, -6.5, -4.65, -.4)):
        c.ashlar('bridge_bed', (0, floor+(level-2)/2, front+(start+end)/2),
                 (2*half, level+2, end-start))
    box('bridge_bed', width/2, -.55, 0, -.6, depth)
    box('bridge_bed', 1.9, -.4, 0, -6.5, -5)
    for i in range(16):
        box('bridge', 1.1, -.12, 0, -5+i*.275, -5+(i+1)*.275)
    # Matching radial samples cut a true open journal, not a pin inside a block.
    ring = [(.1*math.cos(i*math.pi/12), -.26+.1*math.sin(i*math.pi/12)) for i in range(24)]
    saddle = [(-.25, -.55), (.2, -.55), (.2, -.26), ring[0], *ring[:11:-1], (-.25, -.26)]
    for sign in (-1, 1):
        box('bridge_leaf', .14, -.4, -.12, -5, -.6, sign*.86)
        box('bridge_leaf', .075, 0, .15, -5, -.6, sign*1.025)
        for role, profile, span, x in [('bridge_pin', ring, .48, 1.24),
                                       ('bridge_socket', saddle, .32, 1.26)]:
            c.mesh(role, oriented_profile([(z, floor+y) for z, y in profile], span,
                                          'z', front-.8, sign*x))


def barbican(c, front, floor):
    """Bent entrance on the drawbridge counterbank; no straight rush at the grille."""
    back = front - 6.5
    nose, center = back - 11, back - 5.5
    top = floor + 4.2
    # Continuous substructure and a separately liftable pavement.
    c.core(-5, 5, floor-2, floor-.25, nose, back)
    c.ashlar('bridge_bed', (0, floor-.125, center), (10, .25, 11))
    for axis, along, cross, length, face in (
            ('x', 0, nose+.8, 10, 'field'), ('x', 0, back-.8, 10, 'ditch'),
            ('z', center, -4.2, 7.8, 'entry'), ('z', center, 4.2, 7.8, 'flank')):
        holes = Voids(floor)
        if face in ('entry', 'ditch'):
            holes.arch(0, 1.25, floor, floor+2.3, .35, 'barbican.'+face, 'gate_arch')
        elif face == 'field':
            for i in (-1, 0, 1):
                holes.rect(i*2.6, .22, floor+1, 1.45, f'barbican.loop.{i}')
        c.run('curtain_wall', axis, along, cross, length, floor, top, 1.6, holes, face=face)
    c.battlement(-5, 5, nose, back, top, .8, 1.1, .65)
    # Successive stepped beds carry the flight directly onto the field walk.
    from .masonry import MAX_STRETCHER
    for i in range(23):
        length = (23-i)*.30
        count = math.ceil(length/MAX_STRETCHER)
        for j in range(count):
            c.member('stair', 2.05, 3.4, floor+i*4.2/23, floor+(i+1)*4.2/23,
                     nose+1.6+j*length/count, nose+1.6+(j+1)*length/count)


def drum_courses(x, z, radius, walk):
    """A spine of coursed stone carries two opposed flights and a lookout landing."""
    sign = 1 if x > 0 else -1
    left, right = sorted((x - sign*.48, x - sign*1.76))
    inner = radius - 5*.32
    for side in (-1, 1):
        for i in range(5):
            a, b = sorted((z + side*(radius-i*.32), z + side*(radius-(i+1)*.32)))
            for j in range(i+1):
                yield 'drum_step' if j == i else 'drum_bed', Bounds(
                    (left, walk+j*.17, a), (right, walk+(j+1)*.17, b))
        a, b = sorted((z, z+side*inner))
        yield 'drum_flag', Bounds((left, walk+.68, a), (right, walk+.85, b))
    # Oak balks bed on the ring at each end and a central pier.
    for i in range(4):
        yield "drum_balk", Bounds((left+i*.32, walk-.36, z-radius),
                                  (left+(i+1)*.32, walk, z+radius))
    n = math.ceil((walk-.36)/.6)
    for j in range(n):
        yield "drum_bed", Bounds((left, (walk-.36)*j/n, z-.72),
                                 (right, (walk-.36)*(j+1)/n, z+.72))
    for j in range(2):
        for a, b in ((z-inner, z), (z, z+inner)):
            yield "drum_bed", Bounds((left, walk+j*.34, a), (right, walk+(j+1)*.34, b))


def drum_crossing(c, x, z, radius, walk):
    from .historic import sector_mesh
    tag = dict(crossing=(x, z, radius, walk))
    for role, box in drum_courses(x, z, radius, walk):
        c.member(role, *[v for pair in zip(box.low, box.high) for v in pair], **tag)
    # Splayed jambs; each lintel replaces an extra .12 radians at either end.
    for side in (-1, 1):
        at = side*(math.pi/2 + math.copysign(.50, x))
        yield at, .51, walk-.36, walk+3.05
        yield at, .63, walk+3.05, walk+3.38
        c.mesh('drum_lintel', sector_mesh(x, z, radius-c.T, radius, at-.63, at+.63,
                                         walk+3.05, walk+3.38, segments=10), **tag)


def drum_route(layout, members, obstacles):
    """Compare as-built beds and sweep a metre-wide patrol through both doors."""
    from .grammar import paved_below
    x, z, radius, walk = layout
    center = x - math.copysign(1.12, x)
    available = list(members)
    lanes = []
    for role, bed in drum_courses(*layout):
        for i, (kind, actual) in enumerate(available):
            if kind == role and max(abs(a-b) for a, b in zip(
                    (*bed.low, *bed.high), (*actual.low, *actual.high))) < TOL:
                available.pop(i)
                break
        else:
            return False
        if role in ('drum_step', 'drum_flag'):
            lanes.append((bed.high[1], bed.low[2], bed.high[2]))
    if len(available) != 2 or not all(role == 'drum_lintel' and abs(b.low[1]-walk-3.05) < TOL
                                      for role, b in available):
        return False
    lanes.extend([(walk, z-radius-1, z-radius), (walk, z+radius, z+radius+1)])
    for y, a, b in lanes:
        lane = Bounds((center-.5, y, a), (center+.5, y+2.1, b))
        if not paved_below(lane, obstacles) or any(lane.intersects(p) for p in obstacles):
            return False
    return True


def watch_room(c, cx, cz, h, walk, top, grade):
    """Rear corner: two curtains meet at right angles inside a roofed guardroom."""
    sign = 1 if cx > 0 else -1
    r = h - c.T
    offset = h - 3.62  # curtain face stands 2.5 m back from the tower face
    tag = dict(watch=(cx, cz, h, walk, top))
    lower = Voids(1.6)
    lower.rect(0, .22, 2.7, 1.1, 'watch.low')
    c.shell('mural_tower', -h, h, -h, h, 1.6, walk-.42, c.T,
            dict.fromkeys(('front', 'back', 'left', 'right'), lower.specs), grade=grade)
    inward = 'left' if sign > 0 else 'right'
    for face in ('front', 'back', 'left', 'right'):
        v = Voids(walk)
        if face in ('front', inward):
            mid = sign*offset if face == 'front' else offset
            v.rect(mid, 1.24, walk, 2.16, 'watch.door')
            v.rect(mid, 1.64, walk+2.16, .32, 'watch.head')
            if face == 'front':
                box = mid-.82, mid+.82, -h, -r
            else:
                box = (-h, -r, mid-.82, mid+.82) if sign > 0 else (r, h, mid-.82, mid+.82)
            a, b, u, w = box
            c.member('watch_lintel', a, b, walk+2.16, walk+2.48, u, w, **tag)
        else:
            v.rect(0, .24, walk+.92, 1.12, 'watch.loop')
        c.shell('mural_tower', -h, h, -h, h, walk, top-.56, c.T,
                {face: v.specs}, faces=face[0], grade=grade)

    for level, skin, role in ((walk, .08, 'floor_boards'), (top, .22, 'tower_deck')):
        base = level-skin-.34
        # Through joists replace the side-wall course at their pockets.
        c.shell('mural_tower', -h, h, -h, h, base, level-skin, c.T, faces='fb', grade=grade)
        last = -r
        for i in range(8):
            z = -r + (2*r-.2)*i/7
            if i:
                for x in (-h, r):
                    c.member('mural_tower', x, x+c.T, base, level-skin, last, z)
            c.member('floor_joist', -h, h, base, level-skin, z, z+.2, **tag)
            last = z+.2
        c.shell('mural_tower', -h, h, -h, h, level-skin, level, c.T, grade=grade)
        # Break limestone flags over the third and sixth joists, not in midair.
        joint = 1.5*(2*r-.2)/7
        cuts = (-r, -joint, joint, r) if role == 'tower_deck' else (-r, r)
        for i in range(16):
            for a, b in pairwise(cuts):
                c.member(role, -r+i*r/8, -r+(i+1)*r/8, level-skin, level, a, b, **tag)


def watch_route(layout, members, obstacles):
    """Check the two deck frames, lintel end bearings and a right-angle turn."""
    from .grammar import paved_below
    x, z, h, y, top = layout
    sign = 1 if x > 0 else -1
    r = h-.5
    u, v = x+sign*(h-3.62), z+h-3.62
    end = x-sign*(h+1)
    lanes = [Bounds((u-.5, y, z-h-1), (u+.5, y+2.1, v+.5)),
             Bounds((min(end, u-.5), y, v-.5), (max(end, u+.5), y+2.1, v+.5))]
    if not all(paved_below(l, obstacles) and not any(l.intersects(b) for b in obstacles) for l in lanes):
        return False
    def seated(beam, axis, length):
        for side in (0, 1):
            lo, hi = list(beam.low), list(beam.high)
            if side:
                lo[axis] = hi[axis]-length
            else:
                hi[axis] = lo[axis]+length
            if not paved_below(Bounds(lo, hi), obstacles):
                return False
        return True
    heads = [b for role, b in members if role == 'watch_lintel']
    if len(heads) != 2 or not all(seated(b, int(b.high[2]-b.low[2] > 1)*2, .2) for b in heads):
        return False
    for level, role, skin in ((y, 'floor_boards', .08), (top, 'tower_deck', .22)):
        panels = [b for kind, b in members if kind == role]
        if not paved_below(Bounds((x-r, level, z-r), (x+r, level+1, z+r)), panels):
            return False
        beams = sorted((b for kind, b in members if kind == 'floor_joist'
                        and abs(b.high[1]-level+skin) < TOL), key=lambda b: b.low[2])
        if len(beams) != 8:
            return False
        for i, b in enumerate(beams):
            if abs(b.low[2]-(z-r+i*(2*r-.2)/7)) > TOL or not seated(b, 0, .5):
                return False
    return True


def patrol_door(c, cx, sign, front, width, depth, base, walk):
    """Opposed round heads on the front curtain axis; through-stones carry the ledgers."""
    side = Voids(base)
    mid = front + depth/2
    axis = front + 1.8 + 1.125  # curtain setback plus centre between breastworks
    side.arch(axis-mid, .65, walk, walk+2.15, .25, f'patrol.{sign}', 'door_arch')
    for i in range(5):
        z = mid + (i-2)*(depth-2*c.T-.5)/4
        side.rect(z-mid, .36, walk-.75, .30, f'seat.{sign}.{i}')
        c.add('corbel', (sign*(width/2-(c.T+.22)/2), walk-.60, z), (c.T+.22, .30, .36),
              gate_walk=(cx, front, width, depth, walk))
    return side


def gate_route(layout, members):
    """Check the entire curtain-to-curtain lane and both rows of wall sockets."""
    from .grammar import paved_below
    x, front, width, depth, y = layout
    z = front+2.925
    lane = Bounds((x-width/2-1, y, z-.55), (x+width/2+1, y+2.1, z+.55))
    boxes = [b for _, b in members]
    if any(lane.intersects(b) for b in boxes) or not paved_below(lane, boxes):
        return False
    walls = [b for r, b in members if r == 'gate_tower']
    for sign in (-1, 1):
        outer = x+sign*width/2
        inner = outer-sign*.5
        a, b = sorted((outer, inner))
        for i in range(5):
            at = front+depth/2+(i-2)*(depth-1.5)/4
            foot = Bounds((a, y-.75, at-.18), (b, y-.45, at+.18))
            if not paved_below(foot, walls):
                return False
            u, v = sorted((outer, inner-sign*.22))
            if not any(role == 'corbel' and all(abs(p-q) <= TOL for p, q in zip(
                    (*seat.low, *seat.high), (u, y-.75, at-.18, v, y-.45, at+.18)))
                    for role, seat in members):
                return False
            if not any(role == 'chamber_ledger' and abs(beam.low[1]-y+.45) <= TOL
                       and beam.low[0] >= u-TOL and beam.high[0] <= v+TOL
                       and beam.overlap(foot, 2) >= .36-TOL for role, beam in members):
                return False
    return True


def gate_crown(c, voids, front, width, depth, top):
    """Transverse segmental vault with radial beds cut level for the roof flags."""
    half = depth/2 - c.T
    rise = .81
    radius = (half**2 + rise**2)/(2*rise)
    angle = math.asin(half/radius)
    center = top - .63 - radius
    bed = top - .30
    for bay in range(9):
        dx = (width-2*c.T)/9
        x = (bay-4)*dx
        host = c.host('gate_passage')
        joints = []
        for i in range(16):
            a = angle*(2*i/15-1)
            toe = radius*math.sin(a), center+radius*math.cos(a)
            tangent = math.tan(a)
            offset = max(-half, min(half, (bed-center)*tangent))
            heel = offset, min(bed, center+half/abs(tangent))
            joints.append((toe, heel))
        for k, ((a, b), (d, e)) in enumerate(pairwise(joints)):
            profile = [a, d] if k == 14 else [a, d, e]
            if e[1] < bed and b[1] == bed:
                profile.append((half, bed))
            if b[1] < bed and e[1] == bed:
                profile.append((-half, bed))
            mesh = oriented_profile(profile if k == 0 else profile+[b], dx, 'z', front+depth/2, x)
            c.mesh('gate_passage', mesh, construction='segmental watch vault', host_id=host,
                   watch_ring=bay, course=k, unit='voussoir', keystone=k == 7)

    # Three courses bonded through the facade. The fourth bridges only the
    # outer lips, leaving the six vertical chutes open behind the parapet.
    pitch = (width-.4)/6
    for i in range(7):
        x = (i-3)*pitch
        voids.rect(x, .4, top-1.08, .81, f'console.{i}')
        c.member('corbel', x-.2, x+.2, top-.27, top, front-.69, front, bridge_cap=i)
        for j in range(3):
            y = top-1.08+j*.27
            c.member('corbel', x-.2, x+.2, y, y+.27, front-.38*(j+1), front+c.T,
                     console=i, lift=j)
    for i in range(6):
        left = -width/2 if not i else (i-3)*pitch
        right = width/2 if i == 5 else (i-2)*pitch
        c.member('corbel', left, right, top-.27, top, front-1.14, front-.69, chute=i)


def chutes_clear(boxes, front, top):
    for x in (-2.5, -1.5, -.5, .5, 1.5, 2.5):
        drop = Bounds((x-.23, .1, front-.67), (x+.23, top+.9, front-.39))
        if any(drop.intersects(b) for b in boxes):
            return False
    return True


def crown_intact(parts):
    consoles = {(p.parameters['console'], p.parameters['lift']): Bounds.of(p)
                for p in parts if 'console' in p.parameters}
    caps = {p.parameters['chute']: Bounds.of(p) for p in parts if 'chute' in p.parameters}
    if len(consoles) != 21 or len(caps) != 6:
        return False
    for i in range(7):
        stack = [consoles[i, j] for j in range(3)]
        for a, b in pairwise(stack):
            if abs(a.high[1]-b.low[1]) > TOL or a.overlap(b, 2) < .8 or a.overlap(b, 0) < .39:
                return False
        for j in {i-1, i} & set(caps):
            a, b = stack[-1], caps[j]
            if abs(a.high[1]-b.low[1]) > TOL or a.overlap(b, 2) < .44 or a.overlap(b, 0) < .19:
                return False
    return Counter(p.parameters['watch_ring'] for p in parts if 'watch_ring' in p.parameters) == {
        i: 15 for i in range(9)}
