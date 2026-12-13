"""Assembly checks for the folded roofs and the processional walk.

Addresses identify pieces, never prove contact. All tests use world-space
corners or actual tread envelopes and run on edited documents as well.
"""
from collections import defaultdict
from itertools import pairwise
from math import dist, hypot
from statistics import fmean

from .castleworks import vertices
from .grammar import Bounds, TOL, WalkSurface, WalkingRoute, paved_below
from .rainbell import TILES, lower


def ends(p):
    """Centres of a square-cut strut's two end faces."""
    corners = vertices(p)
    if len(corners) != 8:
        return None
    return [tuple(map(fmean, zip(*face))) for face in (corners[:4], corners[4:])]


def _roof(group):
    tiles = [p for p in group if p.role in TILES]
    if not tiles:
        return [group[0].id]
    grid = {(p.parameters.get('course'), p.parameters.get('strip')): p for p in tiles}
    cuts = {pos: vertices(p)[4:] for pos, p in grid.items()}
    bad = set()
    if (len(tiles) != len(grid) or any(not isinstance(v, int) or v < 0 for pos in grid for v in pos)
            or any(len(points) != 4 for points in cuts.values())):
        return [p.id for p in tiles]
    strips = max(j for k, j in grid) + 1
    bands = max(k for k, j in grid) + 1
    if len(grid) != strips * bands:
        return [p.id for p in tiles]
    # Order of the four top corners: inner left, inner right, outer right,
    # outer left. Test real joints, including the last strip against the first.
    for (k, j), (a, b, c, d) in cuts.items():
        right = cuts[k, (j + 1) % strips]
        # Both triangles must still face up: a turned-over facet can have
        # shared edges and descending heights but no catchment area.
        folded = any((u[2] - a[2]) * (v[0] - a[0]) <= (u[0] - a[0]) * (v[2] - a[2])
                     for u, v in ((b, c), (c, d)))
        if (folded or dist(b, right[0]) > TOL or dist(c, right[3]) > TOL or
                d[1] <= a[1] + TOL or c[1] <= b[1] + TOL):
            bad.add(grid[k, j].id)
        if k + 1 < bands:
            u, v, *_ = cuts[k + 1, j]
            if dist(d, u) > TOL or dist(c, v) > TOL:
                bad.add(grid[k, j].id)
    lips = [p for p in group if p.role == 'lip']
    if len(lips) != strips or {p.parameters.get('strip') for p in lips} != set(range(strips)):
        bad.add(tiles[-1].id)
    for p in lips:
        edge = cuts.get((bands - 1, p.parameters.get('strip')))
        line = ends(p)
        if not edge or not line or dist(line[0], edge[3]) > TOL or dist(line[1], edge[2]) > TOL:
            bad.add(p.id)
    return sorted(bad)


def _frame(group):
    """Each valley bears on one knee and each crest on two adjacent knees."""
    ribs, legs, forks = defaultdict(list), defaultdict(list), defaultdict(list)
    tiles = {}
    for p in group:
        params = p.parameters
        if p.role in TILES:
            tiles[params.get('course'), params.get('strip')] = vertices(p)
        elif p.role == 'keel':
            ribs[params.get('strip')].append(p)
        elif p.role == 'outrigger' and 'link' in params:
            legs[params.get('sector')].append(p)
        elif p.role == 'fork':
            forks[params.get('sector')].append(p)
    n = len(legs)
    if (n < 6 or len(ribs) != 2 * n or set(legs) != set(range(n)) or set(legs) != set(forks)
            or not all(isinstance(k, int) for k in ribs)):
        return [group[0].id]
    # The strips alternate valley, high rib, valley. Derive each bearing
    # from the cut underside of a tile, not the authored radius or pitch.
    seats = []
    for j in sorted(ribs):
        runs = ribs[j]
        if {p.parameters.get('course') for p in runs} != {k for k, strip in tiles if strip == j}:
            return [runs[0].id]
        nodes = []
        for p in runs:
            v = tiles.get((p.parameters['course'], j))
            line = ends(p)
            if (not line or not v or len(v) != 8 or dist(line[0], lower(v[0], .068)) > TOL
                    or dist(line[1], lower(v[3], .068)) > TOL):
                return [p.id]
            nodes.append(line[0])
        seats.append(nodes)
    shoulders = []
    for i in range(n):
        leg = sorted(legs[i], key=lambda p: p.parameters['link'])
        lines = [ends(p) for p in leg]
        if (len(lines) != 4 or not all(lines) or any(dist(a[1], b[0]) > TOL for a, b in pairwise(lines))
                or not any(dist(lines[-1][1], v) <= TOL for v in seats[2 * i])):
            return [p.id for p in leg]
        shoulders.append(lines[-1][0])
    for i in range(n):
        pair = sorted(forks[i], key=lambda p: p.parameters.get('side', -1))
        lines = [ends(p) for p in pair]
        if (len(lines) != 2 or not all(lines) or dist(lines[0][1], lines[1][1]) > TOL
                or any(dist(q[0], shoulders[(i + j) % n]) > TOL for j, q in enumerate(lines))
                or not any(dist(lines[0][1], v) <= TOL for v in seats[2 * i + 1])):
            return [p.id for p in pair]
    return []


def _pipe(group):
    rings = defaultdict(list)
    for p in group:
        if p.role == 'leader':
            rings[p.parameters.get('course')].append(p)
    mouth = [p for p in group if p.role in TILES and p.parameters.get('course') == 0]
    if not rings or not mouth or set(rings) != set(range(len(rings))):
        return [group[0].id]
    # A complete pottery course has the very same polygonal bore as the
    # course below it, even though the joints are offset by half a unit.
    previous = None
    for k in range(len(rings)):
        parts = sorted(rings[k], key=lambda p: p.parameters.get('joint', -1))
        blocks = [vertices(p) for p in parts]
        if len(blocks) < 4 or any(len(q) != 20 for q in blocks):
            return [p.id for p in parts]
        for a, b in pairwise(blocks + blocks[:1]):
            if any(dist(a[i + 8], b[i]) > TOL for i in (0, 1, 10, 11)):
                return [p.id for p in parts]
        if previous:
            lower = [v for q in blocks for v in q[1:9:2]]
            if (len(previous) != len(lower) or
                    any(not any(dist(u, v) <= TOL for u in previous) for v in lower)):
                return [p.id for p in parts]
        previous = [v for q in blocks for v in q[11:19:2]]
    x, y, z = map(fmean, zip(*previous))
    bore = hypot(previous[0][0] - x, previous[0][2] - z)
    bad = []
    for p in mouth:
        cut = vertices(p)
        if len(cut) != 8 or any(abs(b - y) > TOL or abs(hypot(a - x, d - z) - bore) > TOL
                                for a, b, d in cut[:2]):
            bad.append(p.id)
    return bad


def _spill(group, solids, feeds_race=False):
    """Trace a gravity path below the pipe, including the unfilled scupper.

    Use measured pipe, bed and bowl positions rather than a nominal radius,
    outlet direction or the author's saved set-out table.
    """
    roles = defaultdict(list)
    for p in group:
        roles[p.role].append(p)
    if (len(roles['spout']) != 1 or len(roles['bowl']) != int(not feeds_race) or len(roles['cheek']) != 2
            or len(roles['gate']) < 4 or (not feeds_race and len(roles['curb']) < 6) or not roles['leader']):
        return [group[0].id]
    first = [v for p in roles['leader'] if p.parameters.get('course') == 0 for v in vertices(p)[1:9:2]]
    spout = roles['spout'][0]
    corners = vertices(spout)
    base, bed = corners[:4], corners[4:]
    if not first or len(bed) != 4:
        return [spout.id]
    x, head, z = map(fmean, zip(*first))
    source, lip = [tuple(map(fmean, zip(*pair))) for pair in (bed[:2], bed[2:])]
    dx, dz = lip[0] - x, lip[2] - z
    run = hypot(dx, dz)
    if run < TOL:
        return [spout.id]
    ux, uz = dx / run, dz / run
    # Resolve the two jambs in the frame of the cast bed.

    def local(v):
        a, y, b = v
        return (a - x) * ux + (b - z) * uz, y, (b - z) * ux - (a - x) * uz

    bad = set()
    if not feeds_race:
        bowl = roles['bowl'][0]
        well = solids[bowl.id]
        if hypot(lip[0] - bowl.position[0], lip[2] - bowl.position[2]) > TOL:
            bad.add(spout.id)
    if lip[1] >= source[1] - TOL or abs(local(source)[2]) > TOL:
        bad.add(spout.id)
    for role, closed in (('gate', False), ('curb', True)):
        if closed and feeds_race:
            continue
        pieces = sorted(roles[role], key=lambda p: p.parameters.get('joint', -1))
        cuts = [vertices(p) for p in pieces]
        n = 6 if closed else 10
        if any(len(q) != 2 * n for q in cuts):
            return [p.id for p in pieces]
        for a, b in pairwise(cuts + (cuts[:1] if closed else [])):
            if any(dist(a[i + n - 2], b[i]) > TOL for i in (0, 1, n, n + 1)):
                bad.add(pieces[0].id)
        if closed:
            if any(abs(v[1] - well.high[1]) > TOL or
                   abs(hypot(v[0] - lip[0], v[2] - lip[2]) - well.span(0) / 2) > TOL or
                   q[n][1] >= lip[1] for q in cuts for v in q[:n:2]):
                bad.add(bowl.id)
        else:
            left, right = local(cuts[0][1]), local(cuts[-1][n - 1])
            if (left[2] < .13 or right[2] > -.13 or min(left[0], right[0]) < 0 or
                    any(abs(q[0][1] - source[1]) > TOL or abs(q[n][1] - head) > TOL for q in cuts)):
                bad.add(pieces[0].id)
    # Both cheeks join the bed for its full length, with no open seam.
    cheeks = [vertices(p) for p in roles['cheek']]
    for i, j in ((0, 3), (1, 2)):
        if not any(len(q) == 8 and dist(q[1-i], base[i]) <= TOL and
                   dist(q[5-j], base[j]) <= TOL for q in cheeks):
            bad.add(spout.id)
    # A different trade may have placed a block *inside* a complete conduit.
    # The few central centimetres must stay open all the way to the sump.
    top = max(solids[p.id].high[1] for p in roles['leader'])
    core = Bounds((x - .055, source[1], z - .055), (x + .055, top, z + .055))
    path = Bounds((min(x, lip[0]) - .05, source[1], min(z, lip[2]) - .05),
                  (max(x, lip[0]) + .05, source[1] + .09, max(z, lip[2]) + .05))
    # The headrace checks its own receiving cut and clear fall from the lip.
    floor = lip[1] - .08 if feeds_race else well.high[1]
    fall = Bounds((lip[0] - .05, floor, lip[2] - .05),
                  (lip[0] + .05, lip[1] - .08, lip[2] + .05))
    members = {p.id: p for p in group}
    for key, box in solids.items():
        if box.high[1] <= floor + TOL or box.low[1] >= top - TOL:
            continue
        if box.high[0] < path.low[0] or box.low[0] > path.high[0]:
            continue
        if box.high[2] < path.low[2] or box.low[2] > path.high[2]:
            continue
        if path.intersects(box) or fall.intersects(box):
            bad.add(key)
        elif core.intersects(box):
            # A quarter-annulus has the pipe axis in its bounding box.
            # Separate it from the clear square on its own radial axis.
            p = members.get(key)
            if p and p.block_type == 'MESH':
                a, b = p.position[0] - x, p.position[2] - z
                if all(a * (u - x) + b * (v - z) > .055 * (abs(a) + abs(b))
                       for u, _, v in vertices(p)):
                    continue
            bad.add(key)
    return sorted(bad)


def _route(parts, crossing, solids):
    """Measure a 1.4 m route on solid treads and a 2.1 m clear envelope."""
    horizontal = 0 if crossing else 2
    deck = [p for p in parts if p.role in ('landing', 'plank') or
            p.parameters.get('construction') == 'processional flag']
    bad = set()
    for side in (('west', 'east') if crossing else ('south',)):
        steps = sorted((p for p in parts if p.parameters.get('flight') == side),
                       key=lambda p: p.position[1])
        if not steps or not deck:
            return [parts[0].id] if parts else ['route']
        ordered = sorted(deck, key=lambda p: p.position[horizontal], reverse=side == 'east')
        path = []
        for p in steps + ordered:
            box = solids[p.id]
            outline = tuple((q[0], offset) if crossing else (offset, q[2])
                            for q, offset in ((box.low, -.7), (box.high, .7)))
            path.append(WalkSurface(p.id, outline, box.high[1], 'stair' if p.role == 'stair' else 'walk'))
        if abs(solids[steps[0].id].low[1]) > TOL:
            bad.add(steps[0].id)
        # Filter once for members near this walk, not for each stair tread.
        transverse = 2 - horizontal
        near = {k: b for k, b in solids.items() if b.low[transverse] < .7 and b.high[transverse] > -.7
                and b.low[1] < path[-1].elevation + 2.1}
        bad.update(WalkingRoute(tuple(path), width=1.4).departures(near))
    return sorted(bad)


def _bows(parts, solids):
    spans = defaultdict(list)
    supports = []
    for p in parts:
        if 'span' in p.parameters:
            spans[p.parameters['span']].append(p)
        if p.role in ('core_fill', 'pier'):
            supports.append(solids[p.id])
    if not spans:
        return ['bridge']
    bad = []
    for members in spans.values():
        planks = [p for p in members if p.role == 'plank']
        beams = sorted((p for p in members if p.role == 'beam'), key=lambda p: p.position[2])
        if not planks or len(beams) != 4:
            bad.extend(p.id for p in members)
            continue
        for p in planks:
            board = solids[p.id]
            if any(abs(board.low[1] - b.high[1]) > TOL or b.overlap(board, 0) < board.span(0) - TOL
                   or b.overlap(board, 2) < b.span(2) - TOL for b in (solids[q.id] for q in beams)):
                bad.append(p.id)
        for sign in (-1, 1):
            links = [p for p in members if p.role == 'bow' and p.parameters.get('side') == sign]
            lines = [ends(p) for p in sorted(links, key=lambda p: p.parameters.get('link', -1))]
            posts = [p for p in members if p.role == 'spandrel' and p.parameters.get('side') == sign]
            if len(lines) < 2 or not all(lines) or len(posts) != len(lines) - 1:
                bad.extend(p.id for p in members)
                continue
            beam = solids[beams[0 if sign < 0 else -1].id]
            # Each spring meets a *face* of the abutment; it is not enough
            # to find two otherwise well-joined chains floating below a deck.
            for end, (x, y, z) in ((-1, lines[0][0]), (1, lines[-1][1])):
                if not any(abs(x - (b.high[0] if end == -1 else b.low[0])) <= TOL
                           and b.low[1] - TOL <= y <= b.high[1] + TOL
                           and b.low[2] - TOL <= z <= b.high[2] + TOL for b in supports):
                    bad.append(links[0 if end == -1 else -1].id)
            posts.sort(key=lambda p: p.parameters.get('joint', -1))
            for (a, b), p in zip(pairwise(lines), posts):
                x, _, z = p.position
                box = solids[p.id]
                if (dist(a[1], b[0]) > TOL or dist(a[1], (x, box.low[1], z)) > TOL
                        or abs(box.high[1] - beam.low[1]) > TOL
                        or any(box.overlap(beam, j) < box.span(j) - TOL for j in (0, 2))):
                    bad.append(p.id)
    return bad


def _foundations(groups, parts, solids, feeder):
    """Seat the whole sump and its receiving vessel, including across joints."""
    floors = [solids[p.id] for p in parts if p.role in ('paving', 'landing') or
              p.parameters.get('construction') == 'market board']
    bad = []
    for name, group in groups.items():
        feet = [p for p in group if p.role in ('bowl', 'boot')]
        centre = [p for p in feet if p.parameters.get('construction') == 'sump centre']
        gates = [p for p in group if p.role == 'gate']
        if len(centre) != 1 or len(feet) != 2 + 2 * len(gates) - int(name == feeder):
            bad.append(group[0].id)
            continue
        top = solids[centre[0].id].high[1]
        bad.extend(p.id for p in gates if abs(solids[p.id].low[1] - top) > TOL)
        y = solids[centre[0].id].low[1]
        for p in feet:
            box = solids[p.id]
            if abs(box.low[1] - y) > TOL or not paved_below(box, floors):
                bad.append(p.id)
    return bad


def checks(parts, crossing, quay=False, *, expected=None, feeder=None):
    groups = defaultdict(list)
    for p in parts:
        if 'bell' in p.parameters:
            groups[p.parameters['bell']].append(p)
    for code, test, good, fail in (
        ('roof_fall', _roof, 'All roof seams close and fall inward.', 'Open tile, rim or reverse fall.'),
        ('rib_seating', _frame, 'Rafters meet the valley knees and ridge forks.', 'A roof bearing has failed.'),
        ('pipe_fit', _pipe, 'Hollow leaders meet the roof mouths.', 'Broken leader or displaced inlet.'),
    ):
        bad = [pid for g in groups.values() for pid in test(g)]
        yield code, bool(groups) and not bad, good, fail, bad
    solids = {p.id: Bounds.of(p) for p in parts}
    if expected is None:
        expected = 2 if quay else sum(p.role == 'landing' for p in parts) if crossing else 5
    bad = _foundations(groups, parts, solids, feeder)
    yield ('collector_seats', len(groups) == expected and not bad, 'Every sump bears on a complete deck.',
           'Missing collector, open bed or displaced sump.', bad)
    bad = [pid for name, group in groups.items() for pid in _spill(group, solids, name == feeder)]
    yield ('spillway', bool(groups) and not bad, 'Leaders drain to open, fitted basins.',
           'A conduit, spillway or basin is incomplete or obstructed.', bad)
    if not quay and not feeder:
        bad = _route(parts, crossing, solids)
        yield ('procession', not bad, 'The procession has clear headroom.',
               'A step or clear route is missing.', bad)
    if crossing:
        bad = _bows(parts, solids)
        yield 'bow_joints', not bad, 'Bow segments meet below the posts.', 'Displaced bow or post.', bad


def catchments(placements):
    """Gross horizontal roof projection; 1 mm of rain on 1 m² gives 1 L.

    Measure the two actual top triangles per tile, excluding the open eye,
    and make no claims about wind, gutter losses or the storage downstream.
    """
    panels = defaultdict(list)
    for p in placements:
        if p.role in TILES:
            panels[p.parameters.get('bell', 'unassigned')].append(p)
    records = []
    for name, group in sorted(panels.items()):
        area = 0.
        for p in group:
            corners = vertices(p)
            if len(corners) != 8:
                continue
            a, b, c, d = corners[4:]
            for u, v in ((b, c), (c, d)):
                area += abs((u[2] - a[2]) * (v[0] - a[0]) - (u[0] - a[0]) * (v[2] - a[2])) / 2
        records.append(dict(collector=name, tiles=len(group), projected_m2=round(area, 4),
                            gross_litres_per_mm=round(area, 4)))
    return records
