"""A two-bank Rainwright district. One survey sets out all the walkways.

Instead of scaling houses to the site, choose complete waterfront lots, put
one rain court on each bank and cut the railings at actual bridge landings.
The shop fronts face the water, independently of roof pitch or lot depth.
"""
from collections import defaultdict
from itertools import pairwise
import math

from . import castleworks
from .grammar import Bounds, TOL, WalkingRoute, WalkSurface, paved_below
from .historic import integer
from .rainbell import rod

PRODUCT = 'rainbell-harbour'
KINDS = dict(quay='circulation', pile='column', lintel='beam', infill='wall', casement='beam',
             light='window', floorboard='slab', ridge='beam', pennant='ornament', awning='roof',
             shutter='ornament', clasp='ornament', threshold='circulation', storey='beam', loft_step='circulation', trimmer='beam')
SUBSTANCES = dict(quay='hardwood', pile='hardwood', lintel='painted-timber', infill='cedar',
                  casement='oak', light='window-glass', floorboard='cedar', ridge='bell-bronze',
                  pennant='painted-linen', awning='painted-linen', shutter='painted-timber',
                  clasp='bell-bronze', threshold='marble', storey='hardwood', loft_step='cedar', trimmer='hardwood')
BANK = 4.
STREET = 3.4
FRONT = BANK + STREET


def colours(warm):
    dark = (114, 52, 46, 255) if warm else (25, 72, 79, 255)
    silk = (225, 74, 45, 255) if warm else (20, 157, 149, 255)
    return dict(quay=(191, 151, 100, 255), pile=dark, lintel=dark, infill=(240, 215, 173, 255),
                light=(52, 109, 125, 255), casement=(126, 79, 52, 255), floorboard=(193, 126, 75, 255),
                ridge=(244, 163, 62, 255), pennant=silk, awning=silk, shutter=dark,
                clasp=(245, 163, 60, 255), threshold=(220, 204, 165, 255), storey=dark,
                loft_step=(193, 126, 75, 255), trimmer=dark)


def compose(c):
    deck = 3.2 * c.vary('tide', .04)
    south, north = 5.8 - c.d / 2, c.d / 2
    count = math.floor((north - south) / 7.)
    pitch = (north - south) / count
    number = integer(c.request.parameters.get('bridges', 2), 'bridges', 1, min(3, count))
    centres = [south + (k + .5) * pitch for k in range(count)]
    # Keep a clear approach to every bridge. A single span may move, the
    # outer two alternate between a jetty at the end and an inland crossing.
    if number == 1:
        lots = [c.pick('crossing', tuple(range(count)))]
    else:
        lots = [0, count - 1]
        if number == 3:
            lots.insert(1, c.pick('crossing', tuple(range(1, count - 1))))
    bridges = [centres[i] for i in lots]
    for i, z in enumerate(bridges):
        start = len(c.placements)
        c.span(-BANK - 1.47, BANK + 1.47, deck, i)
        c.shift(start, 0., z)
    records = []
    temple = c.pick('court.bay', tuple(range(1, count)))
    for sign, shore in ((-1, 'west'), (1, 'east')):
        start = len(c.placements)
        c.stair(-c.d / 2, south, deck, 2.7, shore + '.stair')
        c.shift(start, sign * (BANK + STREET / 2), 0.)
        _quay(c, deck, south, north, sign, shore, bridges)
        court = temple if sign < 0 else (temple + count // 2) % count
        for i, z in enumerate(centres):
            name = f'{shore}-{i + 1}'
            start = len(c.placements)
            run = c.w / 2 - FRONT
            _stage(c, deck, sign, z, run, pitch)
            if i == court:
                # The alley reaches an open court rather than a blind facade.
                x = sign * (FRONT + run * .46)
                tip = c.h if sign < 0 else c.h * c.vary('sister', .05) * .84
                c.bell(name, x, z, deck, tip, .475 * pitch, principal=True, mirror=sign > 0,
                       outlet=2 if sign > 0 else 0)
                kind = 'rain court'
            else:
                levels = c.pick(f'{name}.tiers', (2, 1, 2))
                depth = min(9.6, run - 2.66) * c.vary(f'{name}.depth', .072)
                local = len(c.placements)
                shop(c, deck, pitch - 1.6, depth, levels, name)
                c.turn(local, 1 if sign < 0 else 3)
                c.shift(local, sign * (FRONT + 1.37 + depth / 2), z)
                kind = 'loft shop' if levels == 2 else 'market stall'
            for p in c.placements[start:]:
                p.parameters['plot'] = name
            records.append(dict(plot=name, shore=shore, use=kind, centre_z=z, frontage=pitch,
                                facing='east' if sign < 0 else 'west'))
        c.rail((sign * (c.w / 2 - .13), deck, south + .2), (sign * (c.w / 2 - .13), deck, north - .2))
        for edge in (south + .12, north - .12):
            c.rail((sign * (FRONT + .11), deck, edge), (sign * (c.w / 2 - .12), deck, edge))
    return dict(typology='two-bank trading port', deck=deck, canal_width=2 * BANK,
                bridge_stations=bridges, plots=records)


def _quay(c, deck, a, b, side, bank, bridges):
    x = side * (BANK + STREET / 2)
    n = math.ceil((b - a) / .49)
    for i in range(n):
        c.add('quay', (x, deck - .13, a + (i + .5) * (b - a) / n), (STREET, .26, (b - a) / n),
              bank=bank, construction='street plank', step=i)
    # Reserve a pocket in the inner girder for the transverse bridge beams.
    segments = math.ceil((b - a) / 3.8)
    for dx in (1.10, 2.95):
        px = side * (BANK + dx)
        for i in range(segments):
            z = a + (i + .5) * (b - a) / segments
            c.add('beam', (px, deck - .41, z), (.34, .3, (b - a) / segments), construction='quay girder')
        for i in range(segments + 1):
            z = a + .24 + (b - a - .48) * i / segments
            if dx == 1.10 and any(abs(abs(z - bridge) - 1.17) < .6 for bridge in bridges):
                continue  # the bridge abutment already carries this girder
            c.add('pile', (px, (deck - .56) / 2, z), (.41, deck - .56, .45), construction='timber pile')
    for z in bridges:
        for end in (-1, 1):
            x0, x1 = sorted((side * (BANK + .89), side * (BANK + 1.27)))
            c.core(x0, x1, 0., deck - .56, z + end * 1.17 - .36, z + end * 1.17 + .36)
    edges = [a + .16] + [t for z in bridges for t in (z - 1.58, z + 1.58)] + [b - .16]
    for z0, z1 in zip(edges[::2], edges[1::2]):
        c.rail((side * (BANK + .13), deck, z0), (side * (BANK + .13), deck, z1))
    c.rail((side * (BANK + .15), deck, b - .12), (side * (FRONT - .1), deck, b - .12))


def _stage(c, deck, sign, z, run, pitch):
    """Separate pile and joist schedule per plot, all dry floors on one datum."""
    n = math.ceil(run / 3.65)
    for i in range(n + 1):
        x = sign * (FRONT + .26 + i * (run - .52) / n)
        c.add('beam', (x, deck - .51, z), (.33, .3, pitch), construction='cross sill')
        for p in (-.43, 0., .43):
            c.add('pile', (x, (deck - .66) / 2, z + p * pitch), (.39, deck - .66, .39),
                  construction='timber pile')
    joists = math.ceil(pitch / 1.05)
    x = sign * (FRONT + run / 2)
    for j in range(joists):
        c.add('beam', (x, deck - .23, z - pitch / 2 + (j + .5) * pitch / joists),
              (run, .26, .14), construction='floor joist')
    strips = math.ceil(run / .45)
    for i in range(strips):
        for side in (-1, 1):
            c.add('floorboard', (sign * (FRONT + (i + .5) * run / strips), deck - .05, z + side * pitch / 4),
                  (run / strips, .1, pitch / 2), construction='market board')


def shop(c, deck, width, depth, levels, name):
    """Timber bents, board infill, a raised shutter and a flared tile roof."""
    x, z = width / 2, depth / 2
    pitch = 3.22 * c.vary(name + '.pitch', .055)
    bays = math.ceil(depth / 3.18)
    stations = [-z + depth * i / bays for i in range(bays + 1)]
    well = c.pick(name + '.stair', (-1, 1)) * (x - 1.05)
    for storey in range(levels):
        floor = deck + storey * pitch
        eave = floor + pitch - .39
        stair = not storey and levels == 2
        for at in stations:
            for sign in (-1, 1):
                c.add('post', (sign * x, (floor + eave) / 2, at), (.22, eave - floor, .22),
                      construction='principal post')
            # At a stair the intermediate bents stop on the trimmers. The
            # front and rear ties still cross the full width of the house.
            runs = [(-x - .22, x + .22)]
            if stair and abs(at) < z - .12:
                runs = [(-x - .22, well - .78), (well + .78, x + .22)]
            for a, b in runs:
                c.add('lintel', ((a + b) / 2, eave + .13, at), (b - a, .26, .24),
                      construction='principal tie', tier=storey)
        for sign in (-1, 1):
            for i, (a, b) in enumerate(pairwise(stations)):
                _screen(c, 'z', a + .11, b - .11, sign * x, floor, eave, window=i % 2 == storey)
        for sign in (-1, 1):
            c.add('storey', (sign * .93, (floor + eave) / 2, -z), (.18, eave - floor, .18),
                  construction='door jamb')
            a, b = sorted((sign * 1.02, sign * (x - .11)))
            _screen(c, 'x', a, b, -z, floor, eave, window=True)
        _screen(c, 'x', -x + .11, x - .11, z, floor, eave, window=False)
        if storey:
            _screen(c, 'x', -.84, .84, -z, floor, eave, window=True)
        else:
            c.add('threshold', (0., floor + .04, -z), (1.68, .08, .26), construction='shop sill')
            # Turn the two shutter leaves up to shade each side of the entry.
            for i in range(7):
                a, b = [-x + width * j / 7 for j in (i, i + 1)]
                c.mesh('awning', rod((a, eave - .16, -z - .6), (b, eave - .16, -z - .6), 1., .074),
                       construction='cloth shade')
                c.add('pennant' if i % 2 else 'clasp', ((a + b) / 2, eave - .3, -z - 1.08),
                      (b - a, .21 if i % 2 else .16, .04), construction='fringed valance')
            for sign in (-1, 1):
                mid = sign * (x + 1.02 - .11) / 2
                c.add('shutter', (mid, floor + .8, -z - .28), (x - 1.13, .105, .44),
                      construction='fold-down counter')
                for end in (-1, 1):
                    at = mid + end * .28 * (x - 1.13)
                    c.mesh('beam', rod((at, floor + .38, -z), (at, floor + .76, -z - .41), .07),
                           construction='counter bracket')
            for sign in (-1, 1):
                c.mesh('beam', rod((sign * x, eave - .92, -z), (sign * x, eave - .19, -z - 1.02), .092),
                       construction='shade bracket')
        # Boards run *across* the ties. The floor and its beams have the
        # same opening; no solid floor or hidden joist over a rising tread.
        fields = [(-x, x)]
        if stair:
            _loft_stair(c, well, z, floor, pitch)
            fields = [(-x, well - .60), (well + .60, x)]
        for a, b in fields:
            strips = math.ceil((b - a) / .39)
            for j in range(strips):
                c.add('floorboard', (a + (j + .5) * (b - a) / strips, eave + .325, 0.),
                      ((b - a) / strips, .13, depth), construction='loft board', tier=storey)
    _roof(c, x, z, deck + levels * pitch, name)


def _loft_stair(c, x, z, floor, pitch):
    count = math.ceil(pitch / .175)
    rise, going = pitch / count, .27
    half = going * count / 2
    for sign in (-1, 1):
        c.add('trimmer', (x + sign * .69, floor + pitch - .26, 0.), (.18, .26, 2 * z - .24),
              construction='well trimmer')
        c.add('storey', (x, floor + pitch - .26, sign * (half + .11)), (1.20, .26, .22),
              construction='well header')
        c.add('floorboard', (x, floor + pitch - .065, sign * (z + half) / 2),
              (1.20, .13, z - half), construction='well landing', end=sign)
    for i in range(count):
        y, at = floor + i * rise, (i + .5) * going - half
        c.add('loft_step', (x, y + rise / 2, at), (1.20, rise, going), step=i, construction='cedar tread')
        if i:
            depth = min(i, 2) * rise
            for sign in (-1, 1):
                c.add('stringer', (x + sign * .49, y - depth / 2, at), (.15, depth, going),
                      construction='loft stringer')
    # One guard around the hole, a second sloping rail along the stairs.
    c.rail((x - .68, floor + pitch, -half), (x + .68, floor + pitch, -half))
    for sign in (-1, 1):
        edge = x + sign * .68
        c.rail((edge, floor + pitch, -half + .11), (edge, floor + pitch, half))
        c.mesh('handrail', rod((edge, floor + .93, -half), (edge, floor + pitch + .93, half), .073),
               construction='stair rail')
        for i in range(0, count, 4):
            at = -half + (i + .5) * going
            c.add('post', (x + sign * .59, floor + (i + 1) * rise + .43, at), (.13, .86, .11),
                  construction='newel')


def _screen(c, axis, left, right, cross, floor, top, window):
    def boards(x0, x1, lo, hi):
        n = math.ceil((x1 - x0) / .48)
        for i in range(n):
            pos = (x0 + (i + .5) * (x1 - x0) / n, (lo + hi) / 2, cross)
            size = ((x1 - x0) / n, hi - lo, .13)
            c.add('infill', pos if axis == 'x' else pos[::-1], size if axis == 'x' else size[::-1],
                  construction='rebated cedar board')
    if not window:
        boards(left, right, floor, top)
        return
    half = min(.84, (right - left) * .38)
    mid = (left + right) / 2
    sill = floor + .91
    head = top - .42
    boards(left, mid - half, floor, top)
    boards(mid + half, right, floor, top)
    boards(mid - half, mid + half, floor, sill)
    boards(mid - half, mid + half, head, top)
    castleworks.casement(c, axis, mid, cross, sill, head, half)


def _roof(c, x, z, y, name):
    rise = c.vary(name + '.cap', .17) * 1.93
    # Raised ends of the ridge share stations with the swept eaves.
    for side in (-1, 1):
        def section(t):
            return [(side * r, y + h * rise + .65 * t ** 4, t * (z + .49)) for r, h in
                    ((0, 1), (.61 * x, .33), (x, .03), (x + .49, .12))]

        rows = math.ceil((2 * z + .98) / 2.5)
        for i in range(rows + 1):
            line = section(2 * i / rows - 1)
            for k, (a, b) in enumerate(pairwise(line)):
                c.mesh('beam', rod(a, b, .13), construction='principal rafter')
                if i:
                    c.roof_plane('inlay', [a, b, previous[k + 1], previous[k]],
                                 course=.69, piece=1.16, construction='scale tile')
            if i:
                c.mesh('ridge', rod(previous[-1], line[-1], .11), construction='gilt eave')
                if side == 1:
                    c.mesh('ridge', rod(previous[0], line[0], .16), construction='gilt ridge')
            previous = line
    # The longitudinal purlins bear at every gable instead of leaving the
    # upswept roof balanced on the single lowest rafter.
    for side in (-1, 1):
        x0 = side * x
        c.add('beam', (x0, y + .07, 0.), (.21, .14, z * 2), construction='roof plate')
        for end in (-1, 1):
            c.mesh('beam', rod((x0, y + .07, end * (z - .93)), (x0, y + .65, end * (z + .49)), .125),
                   construction='eave strut')
    for at in (-z, z):
        # The loft ceiling carries a short gable frame under the raised ridge.
        lift = .65 * (z / (z + .49)) ** 4
        c.add('post', (0., y + (rise + lift) / 2, at), (.18, rise + lift, .18), construction='ridge post')
        for side in (-1, 1):
            c.mesh('grille', rod((0., y + rise + lift, at), (side * .91 * x, y, at), .092),
                   construction='gable fan')


def _walk(parts, bank, street, solids):
    steps = [p for p in parts if p.parameters.get('flight') == bank + '.stair']
    if not steps or not street:
        return [bank]
    steps.sort(key=lambda p: p.position[2])
    x = (-1 if bank == 'west' else 1) * (BANK + STREET / 2)
    path = []
    for p in steps + street:
        b = solids[p.id]
        # Stop at the inside of the return rail, not the far edge of the
        # final board on which it is mounted.
        hi = b.high[2] - (.21 if p is street[-1] else 0.)
        plan = ((x - .7, b.low[2]), (x + .7, hi))
        path.append(WalkSurface(p.id, plan, b.high[1], 'stair' if p.role == 'stair' else 'walk'))
    near = {k: v for k, v in solids.items() if v.low[0] <= x + .7 and v.high[0] >= x - .7}
    bad = WalkingRoute(tuple(path), width=1.4).departures(near)
    if abs(solids[steps[0].id].low[1]) > TOL:
        bad.add(steps[0].id)
    return sorted(bad)


def _bridge(planks, streets, solids):
    if not planks:
        return ['bridge']
    planks.sort(key=lambda p: p.position[0])
    z = planks[0].position[2]
    walk = []
    for p in planks:
        b = solids[p.id]
        walk.append(WalkSurface(p.id, ((b.low[0], z - .7), (b.high[0], z + .7)), b.high[1]))
    # Extend the clear volume over the rail cutouts, up to the centre of
    # each street. The two banks may have different plank counts.
    y = walk[0].elevation
    crossing = Bounds((-BANK - STREET / 2, y, z - .7), (BANK + STREET / 2, y + 2.1, z + .7))
    near = {k: v for k, v in solids.items() if v.low[2] < z + .7 and v.high[2] > z - .7}
    bad = WalkingRoute(tuple(walk), width=1.4).departures(near)
    bad.update(k for k, b in near.items() if crossing.intersects(b))
    for name, side, p in (('west', -1, planks[0]), ('east', 1, planks[-1])):
        edge = solids[p.id].low[0] if side < 0 else solids[p.id].high[0]
        served = [solids[q.id] for q in streets[name] if q.id in near]
        bearing = sum(b.overlap(crossing, 2) for b in served if abs(y - b.high[1]) <= TOL and
                      abs((b.high[0] if side < 0 else b.low[0]) - edge) <= TOL)
        if bearing < 1.4 - TOL:
            bad.add(p.id)
    return sorted(bad)


def loft_check(group, solids, paving=None):
    upper = [p for p in group if p.parameters.get('tier') == 1]
    steps = sorted((p for p in group if p.role == 'loft_step'), key=lambda p: p.position[1])
    landings = [p for p in group if p.parameters.get('construction') == 'well landing']
    if not upper and not steps and not landings:
        return []
    if not steps or not upper or len(landings) != 2:
        return [group[0].id]
    # A quarter-turn of the shop makes either ascent run along world X.
    path = []
    z = steps[0].position[2]
    landing = max(landings, key=lambda p: p.parameters['end'])
    for p in steps + [landing]:
        b = solids[p.id]
        start, end = b.low[0], b.high[0]
        if p is landing:
            # Stop at the back wall rather than inside its board thickness.
            if start > 0:
                end -= .16
            else:
                start += .16
        path.append(WalkSurface(p.id, ((start, z - .45), (end, z + .45)), b.high[1],
                                'walk' if p is landing else 'stair'))
    near = {p.id: solids[p.id] for p in group}
    bad = WalkingRoute(tuple(path), width=.9).departures(near)
    floor = [near[p.id].high[1] for p in group if p.parameters.get('construction') == 'market board']
    if paving is not None:
        if not paved_below(near[steps[0].id], paving):
            bad.add(steps[0].id)
    elif not floor or abs(near[steps[0].id].low[1] - max(floor)) > TOL:
        bad.add(steps[0].id)
    # The transverse ties butt against the two trimmers at each intermediate bent.
    trimmers = [near[p.id] for p in group if p.role == 'trimmer']
    if len(trimmers) != 2:
        bad.add(landing.id)
    for t in trimmers:
        if abs(t.high[1] - near[landing.id].low[1]) > TOL or not any(
                min(abs(t.low[2] - b.high[2]), abs(t.high[2] - b.low[2])) <= TOL
                and b.overlap(t, 0) > TOL and b.overlap(t, 1) > TOL
                for p in group if p.role == 'lintel' for b in [near[p.id]]):
            bad.add(landing.id)
    return sorted(bad)


def checks(document):
    """Both banks, every bridge landing and every shop door must be usable."""
    parts = document.placements
    solids = {p.id: Bounds.of(p) for p in parts}
    streets, bridges, plots = defaultdict(list), defaultdict(list), defaultdict(list)
    for p in parts:
        if p.role == 'quay':
            streets[p.parameters.get('bank')].append(p)
        elif p.role == 'plank':
            bridges[p.parameters.get('span')].append(p)
        if 'plot' in p.parameters:
            plots[p.parameters['plot']].append(p)
    bad = []
    for bank in ('west', 'east'):
        streets[bank].sort(key=lambda p: p.position[2])
        bad.extend(_walk(parts, bank, streets[bank], solids))
    yield 'procession', not bad, 'The quay walks are clear.', 'A quay walk or approach is broken.', bad
    bad = [pid for span in bridges.values() for pid in _bridge(span, streets, solids)]
    number = document.request.parameters.get('bridges', 2)
    yield ('canal_links', not bad and len(bridges) == number, 'Bridges land on both streets.',
           'A crossing no longer connects the two banks.', bad)
    bad = []
    lofts = []
    boards = [solids[p.id] for p in parts if p.role == 'quay' or
              p.parameters.get('construction') == 'market board']
    courts = 0
    for group in plots.values():
        if any(p.role == 'leader' for p in group):
            courts += 1
            continue
        lofts.extend(loft_check(group, solids))
        doors = [p for p in group if p.role == 'threshold']
        if len(doors) != 1:
            bad.append(group[0].id)
            continue
        p = doors[0]
        x, _, z = p.position
        side = 1 if x > 0 else -1
        y = solids[p.id].high[1]
        a, b = sorted((side * (BANK + STREET / 2), x + side * .92))
        door = Bounds((a, y, z - .7), (b, y + 2.1, z + .7))
        bad.extend(k for k, box in solids.items() if door.intersects(box))
        apron = Bounds((a, solids[p.id].low[1], z - .7), (b, y, z + .7))
        if abs(abs(x) - FRONT - 1.37) > TOL or not paved_below(apron, boards):
            bad.append(p.id)
    expected = 2 * math.floor(((document.request.depth or 39) - 5.8) / 7)
    yield ('market_access', not bad and len(plots) == expected and courts == 2,
           'Shop doors open towards the canal.', 'A court, lot or entrance is missing or obstructed.', bad)
    yield ('loft_access', not lofts, 'Loft stairs rise through trimmed openings.',
           'A shop loft has a broken stair, blocked well or missing trimmer.', lofts)
