"""Rainwright civic plans. A procession, not a bounding box, orders each site."""
from collections import defaultdict
from itertools import pairwise
from math import ceil, cos, dist, floor, hypot, tau

from . import rainkeep, rainquay, rainrace
from .castleworks import vertices
from .grammar import Bounds, TOL, paved_below
from .historic import Voids
from .rainbell import lower, point, rod, solid
from .rainchecks import ends

TEMPLE = 'rainbell-temple'
CASTLE = 'rainbell-castle'
CATHEDRAL = 'rainbell-cathedral'
VILLAGE = 'rainbell-village'
COLLECTORS = {TEMPLE: 1, CASTLE: 5, CATHEDRAL: 3, VILLAGE: 1}
KINDS = dict(lotus='column', corolla='roof', petal_beam='beam', curtain='wall', great_hall='wall',
             lancet='window', choir='column', rib='beam', buttress='pier')
SUBSTANCES = dict(lotus='marble', corolla='glazed-tile', petal_beam='hardwood', curtain='limestone',
                  great_hall='marble', lancet='window-glass', choir='marble', rib='painted-timber', buttress='granite')
BASE = .94


def _lamp(c, x, z):
    c.lathe('gallery', x, z, [(BASE, .37), (BASE + .33, .31), (BASE + .49, .19),
                              (BASE + 2.27, .125), (BASE + 2.54, .42)], sides=8)
    c.drum('sun', x, z, BASE + 2.54, BASE + 3.28, .12, sides=8, construction='oil light')
    for i in range(6):
        a = i * tau / 6
        p = point(.31, BASE + 2.54, a)
        q = point(.31, BASE + 3.28, a + tau / 12)
        c.mesh('ray', rod((x + p[0], p[1], z + p[2]), (x + q[0], q[1], z + q[2]), .056),
               construction='lamp cage')
    c.drum('enamel', x, z, BASE + 3.28, BASE + 3.64, .54, .125, sides=8)
    c.drum('ray', x, z, BASE + 3.64, BASE + 4.07, .125, .016, sides=8)


def _court(c, end):
    """Leave a continuous 1.84 m band of distinct flags from the stair to the destination."""
    x = c.w / 2 - .22
    a, b = -c.d / 2 + 2.14, c.d / 2 - .22
    c.stair(-c.d / 2, a, BASE, 3.12, 'south')
    c.core(-x, x, 0., BASE - .23, a, b)
    for side in (-1, 1):
        lo, hi = sorted((side * .92, side * x))
        start = len(c.placements)
        c.slab('paving', lo, hi, a, b, BASE - .23, BASE, module=1.34, construction='court flag')
        for p in c.placements[start:]:
            u, _, z = p.position
            rim = min(x - abs(u), z - a, b - z)
            border = rim < 1.3 or (abs(u) < 2.1 and z < end)
            if c.form.name == TEMPLE:
                r = hypot(u, z) / min(c.w, c.d - 4.7)
                border |= .237 < r < .277 or .39 < r < .427
            if border:
                p.material = c.PALETTE['tie'] if rim < 1.3 else c.PALETTE['enamel']
                p.substance = 'glazed-tile'
                p.parameters['construction'] = 'enamel border'
        c.rail((side * 1.74, BASE, a + .16), (side * (x - .15), BASE, a + .16), end_post=False)
        c.rail((side * (x - .15), BASE, a + .16), (side * (x - .15), BASE, b - .16), end_post=False)
    c.rail((-x + .15, BASE, b - .16), (x - .15, BASE, b - .16))
    c.slab('paving', -.92, .92, a, end, BASE - .23, BASE, module=1.85, construction='processional flag')
    c.slab('paving', -.92, .92, end, b, BASE - .23, BASE, module=1.42, construction='court flag')
    for side in (-1, 1):
        _lamp(c, side * (5.02 if c.form.name in (CASTLE, CATHEDRAL) else 2.36), a + .72)
    return x, a, b


def _porch(c, order, radius, head, n):
    """A column stands under every fold. The gaps, not the columns, face the cardinal points."""
    pitch = tau / n
    for i in range(n):
        a = pitch * (i + .5)
        tag = dict(order=order, bay=i)
        x, _, z = point(radius, 0, a)
        c.lathe('lotus', x, z, [(BASE, .62), (BASE + .24, .62), (BASE + .56, .36),
                (head - .98, .285), (head - .65, .32), (head - .12, .66), (head, .66)],
                sides=12, **tag)
        for y, r in ((BASE + .59, .386), (head - .71, .365), (head - .16, .67)):
            c.drum('ray', x, z, y, y + .09, r, sides=12, construction='lotus collar')
        base = point(radius, head + .14, a)
        c.mesh('petal_beam', rod(base, point(radius, head + .14, a + pitch), .32, .28),
               construction='ring plate', **tag)
        for sign in (-1, 1):
            c.mesh('beam', rod((x, head - 1.42, z), point(radius, head, a + sign * .43 * pitch), .15),
                   construction='capital knee')
        # Break the swept canopy into short cuts. Both sides of the decorated
        # edge sample the same station table, so no gable fillers are needed.
        strips = 2 * ceil((radius + 1.56) * pitch / 2.4)
        for j in range(strips + 1):
            theta = a + pitch * j / strips
            fold = .5 + .5 * cos(tau * j / strips)
            row = [point(radius + offset, head + h + lift * fold, theta) for offset, h, lift in
                   ((-1.8, 2.11, .41), (-1.05, 1.1, .26), (0., .46, 0.), (.92, .42, .23), (1.56, .7, .78))]
            for k, (u, v) in enumerate(pairwise(row)):
                if not j:
                    c.mesh('beam', rod(lower(u, .17), lower(v, .17), .16, .2), construction='fold rafter')
                    c.mesh('visor', rod(u, v, .095), construction='lotus seam')
                else:
                    cut = [previous[k], previous[k+1], v, u]
                    c.mesh('corolla', solid([lower(p, .081) for p in cut], cut),
                           strip=i * strips + j - 1, band=k, construction='lotus tile', **tag)
            if j:
                for k in (0, -1):
                    c.mesh('ray', rod(previous[k], row[k], .118), construction='eave roll')
            previous = row
        tip = row[-1]
        c.mesh('ray', rod(tip, lower(tip, 1.21), .055), construction='lampholder')
        c.drum('sun', tip[0], tip[2], tip[1] - 1.7, tip[1] - 1.21, .056, .12, sides=8)


def temple(c):
    span = min(c.w, c.d - 4.7)
    x, a, b = _court(c, -3.5)
    for sx in (-1, 1):
        for z in (a + 2.44, b - 2.44):
            _lamp(c, sx * (x - 2.44), z)
    rings = []
    for i, (radius, height) in enumerate(((span * .338, .165), (span * .192, .327))):
        n = 4 * ceil(tau * radius / 16.)
        y = BASE + height * c.h * c.vary(f'portico.{i}', .06)
        _porch(c, i, radius, y, n)
        rings.append(dict(columns=n, radius=radius, capital_level=y))
    c.bell('sanctuary', 0., 0., BASE, c.h, span * .282, principal=True)
    return dict(typology='temple of the first drop', porticoes=rings)


def _wall(c, axis, start, end, cross, top, name):
    """A continuous curtain, with each cap laid from the same set-out as its wall."""
    c.run('curtain', axis, (start + end) / 2, cross, end - start, BASE, top, 1.16, wing=name)
    n = ceil((end - start) / 1.45)
    step = (end - start) / n
    for i in range(n):
        pos = start + step * (i + .5), top + .14, cross
        size = step, .28, 1.45
        c.add('wall_walk', pos if axis == 'x' else pos[::-1], size if axis == 'x' else size[::-1],
              construction='curtain cap', wing=name, course=i)
    outside = 1 if cross > 0 else -1
    c.crenellate('merlon', axis, start, end, cross + outside * .34, top + .28, .62, 1.06, .61, .89)
    count = ceil((end - start) / 4.4)
    for i in range(count):
        u = start + (end - start) * (i + .5) / count
        v = cross + outside * .64
        x, z = (u, v) if axis == 'x' else (v, u)
        c.lathe('buttress', x, z, [(BASE, .55), (BASE + .58, .5), (top - .64, .27), (top, .46)], sides=8)
        c.drum('ray', x, z, top - .52, top - .41, .35, sides=8)
        c.drum('enamel', x, z, top + .28, top + .82, .43, .13, sides=8)


def _hall(c, z, x, d, deck):
    """The cistern tower stands on a raft of joists spanning the shorter way."""
    top = deck - .64
    bays = 2 * floor(x / 3.21) + 1
    pitch = 2 * x / bays
    for side in (-1, 1):
        v = Voids(BASE)
        for j in range(bays):
            u = (j + .5 - bays / 2) * pitch
            door = side < 0 and j == bays // 2
            v.arch(u, .95 if door else .52, BASE if door else BASE + 1.18, BASE + 3.36,
                   .24, f'hall.{side}.{j}', 'watch_arch')
            v.arch(u, .57, top - 3.95, top - 1.19, .24, f'clerestory.{side}.{j}', 'gallery_arch')
            _lancet_x(c, u, z + side * (d - .31), top - 3.95, top - 1.19)
        c.run('great_hall', 'x', 0., z + side * (d - .31), x * 2, BASE, top, .62, v)
        c.run('great_hall', 'z', z, side * (x - .31), 2 * d - 1.24, BASE, top, .62)
        for j in range(bays + 1):
            u = (j - bays / 2) * pitch
            c.lathe('buttress', u, z + side * d, [(BASE, .54), (BASE + .71, .54),
                    (top - .53, .27), (top, .48)], sides=8)
    n = ceil(2 * x / .64)
    for i in range(n):
        c.add('beam', ((i + .5 - n / 2) * 2 * x / n, top + .19, z), (.27, .38, 2 * d),
              construction='hall joist', station=i)
    c.slab('paving', -x, x, z - d, z + d, deck - .26, deck, module=1.35, construction='hall roof')
    c.battlement(-x, x, z - d, z + d, deck, .74, .92, .49)
    c.bell('citadel', 0., z, deck, c.h, .184 * c.w, principal=True, outlet=3)
    return bays


def castle(c):
    x, a, b = _court(c, 1.5)
    tx = x - 3.58
    front, back = a + 3.58, b - 3.58
    walk = BASE + .13 * c.h * c.vary('ward', .055)
    c.gate_tower(0., front - 2.32, 6.6, 4.64, BASE, BASE + 8.47, 1.19, open_passage=True)
    for side in (-1, 1):
        lo, hi = sorted((side * 3.3, side * (tx - 2.78)))
        _wall(c, 'x', lo, hi, front - 1.36, walk, f'gate.{side}')
        _wall(c, 'z', front + 2.78, back - 2.78, side * (tx + 1.88), walk, f'flank.{side}')
        for end, z in enumerate((front, back)):
            deck = walk + (2.2 if not end else 4.34)
            tip = c.h * (.603 if not end else .79) * c.vary(f'tower.{end}', .048)
            rainkeep.watch(c, side * tx, z, BASE, deck, tip, f'tower.{side}.{end}')
    _wall(c, 'x', -tx + 2.78, tx - 2.78, back + 1.47, walk, 'north')
    deck = .36 * c.h * c.vary('keep', .055)
    bays = _hall(c, back - 5.86, .17 * c.w, .119 * c.d, deck)
    return dict(typology='cloudbreak castle', curtain_level=walk, hall_bays=bays, hall_deck=deck)


def _lancet_x(c, x, z, sill, head):
    c.add('light', (x, (sill + head) / 2, z), (1.14, head - sill, .052), construction='hall glazing')
    for s in (-1, 1):
        for y in (sill, head):
            c.mesh('ray', rod((x + s * .57, y, z), (x, (sill + head) / 2, z), .078), construction='hall came')


def _lancet(c, x, a, b, sill, head, bay):
    """A field of pointed lights. Each lead bead is cut between glazing nodes."""
    n = ceil((b - a) / 1.36)
    for i in range(n):
        u, v = [a + j * (b - a) / n for j in (i, i + 1)]
        mid = (u + v) / 2
        intervals = ceil((head - sill) / 2.15)
        for j in range(intervals):
            lo, hi = [sill + k * (head - sill) / intervals for k in (j, j + 1)]
            path = [(mid, lo), (u, (lo + hi) / 2), (mid, hi), (v, (lo + hi) / 2)]
            c.mesh('lancet' if (i + j) % 3 else 'sun',
                   solid(*[[(x + d, y, z) for z, y in path] for d in (-.028, .028)]),
                   construction='choir light', bay=bay)
            for (p, y), (q, h) in pairwise(path + path[:1]):
                c.mesh('ray', rod((x, y, p), (x, h, q), .075), construction='choir came')
        c.add('ray', (x, (sill + head) / 2, u), (.1, head - sill, .1), construction='mullion')


def _nave(c, front, back, n):
    x = c.w * .157
    aisle = c.w * .251
    sill, head = c.h * .21, c.h * .363
    top = c.h * .63 * c.vary('ridge', .065)
    step = (back - front) / n
    for i in range(n + 1):
        z = front + step * i
        for s in (-1, 1):
            tag = dict(station=i, side=s)
            c.lathe('choir', s * x, z, [(BASE, .59), (BASE + .56, .46), (sill, .36),
                    (head - .85, .29), (head, .55)], sides=10, **tag)
            c.lathe('buttress', s * aisle, z, [(BASE, .63), (BASE + 1.1, .57),
                    (sill - 1., .4), (sill - .47, .56)], sides=8, **tag)
            # The aisle strut forks to receive the high rib, leaving the
            # clerestory open to daylight between consecutive frames.
            knee = (s * aisle, sill - .47, z)
            seat = (s * x, head + .14, z)
            for h in (head - .22, head - 2.38):
                c.mesh('beam', rod(knee, (s * x, h, z), .255), construction='flying brace')
            c.mesh('ray', rod(knee, (s * aisle, sill + 2.5, z), .112), construction='aisle pinnacle')
            c.drum('sun', s * aisle, z, sill + 2.5, sill + 3.25, .12, .018, sides=6)
            # A segmented pointed vault. The opposite rib meets this one
            # on the same ridge station. Roof tiles stop at the rib seams.
            path = [seat, (s * x * .86, head + .35 * (top - head), z),
                    (s * x * .49, head + .73 * (top - head), z), (0., top, z)]
            for k, (p, q) in enumerate(pairwise(path)):
                c.mesh('rib', rod(p, q, .26), construction='vault rib', link=k, **tag)
                c.mesh('ray', rod(lower(p, -.21), lower(q, -.21), .098), construction='gilt seam')
            if not i:
                continue
            a, b = z - step, z
            for h in (sill, head + .14):
                c.add('beam', (s * x, h, z - step / 2), (.32, .28, step), construction='clerestory rail')
            _lancet(c, s * x, a + .35, b - .35, sill + .14, head, i)
            c.mesh('beam', rod(knee, (knee[0], knee[1], a), .28), construction='aisle plate')
            skirts = [(s * (aisle + .33), sill - .34, z), (s * x, sill + .19, z)]
            for line in (skirts, path):
                for p, q in pairwise(line):
                    corners = [(u, y + .18, d) for (u, y, _), d in ((p, a), (p, b), (q, b), (q, a))]
                    c.roof_plane('inlay', corners, course=.87, piece=1.36, construction='nave tile')
        if i:
            c.add('ridge', (0., top + .21, z - step / 2), (.19, .22, step), construction='ridge cap')
    r = x * .78
    for z in (front, back):
        rainrace.rose(c, 0., head, z, r, 2 * c.petals)
        for s in (-1, 1):
            c.mesh('ray', rod((s * r, head, z), (s * x, head, z), .26), construction='rose bearing')
            c.mesh('ray', rod((0., head + s * r, z), (0., top if s > 0 else sill, z), .15),
                   construction='rose suspension')
        c.add('beam', (0., sill, z), (2 * x, .3, .32), construction='rose lintel')


def cathedral(c):
    r = .231 * c.w
    back = c.d / 2 - r - .84
    x, a, _ = _court(c, back - 3.65)
    front, end = a + 1.2, back - r - .25
    count = ceil((end - front) / 4.48)
    _nave(c, front, end, count)
    # The western portal and the choir share a clear central aisle. Place
    # pews only between bents and leave a cross aisle before the apse.
    opening = Voids(BASE)
    opening.arch(0., 1.25, BASE, BASE + 2.9, .29, 'west', 'watch_arch')
    c.run('great_hall', 'x', 0., front, .314 * c.w - .64, BASE, .21 * c.h - .15, .59, opening)
    for i in range(1, count):
        for s in (-1, 1):
            z = front + (end - front) * i / count
            u = c.w * .083
            for at in (u - .77, u + .77):
                c.add('post', (s * at, BASE + .24, z), (.19, .48, .39), construction='stall leg')
            c.add('bench', (s * u, BASE + .54, z), (2.18, .12, .49), construction='choir stall')
            c.add('casement', (s * u, BASE + .91, z - .19), (2.18, .62, .11), construction='stall back')
    for side in (-1, 1):
        rainkeep.watch(c, side * (x - 3.58), a + 3.58, BASE, .332 * c.h, c.h * .824, f'belfry.{side}')
    c.bell('apse', 0., back, BASE, c.h, r, principal=True)
    for s in (-1, 1):
        _lamp(c, s * (x - 2.2), back)
    return dict(typology='choir of storms', nave_bays=count, bay_pitch=(end - front) / count,
                apse_radius=r, crossing_z=back)


def village(c):
    x, front, back = _court(c, -2.95)
    mid = (front + back) / 2
    lots = []

    def house(at, z, turn, width, levels):
        name = f'house.{len(lots)}'
        start = len(c.placements)
        depth = 7.46 * c.vary(name + '.depth', .052)
        rainquay.shop(c, BASE, width, depth, levels, name)
        c.turn(start, turn)
        c.shift(start, at, z)
        for p in c.placements[start:]:
            p.parameters['plot'] = name
            p.parameters['facing'] = turn
        lots.append(dict(plot=name, centre=[at, z], storeys=levels, width=width, depth=depth,
                         facing=('south', 'east', 'north', 'west')[turn]))

    # Gable streets take the corners; the shorter rows stop one lane short
    # of them. Reserve an entrance lot on the south even as the village grows.
    n = floor((back - front - .74) / 7.28)
    pitch = (back - front - .74) / n
    for s in (-1, 1):
        for i in range(n):
            levels = 2 if i == n // 2 else c.pick(f'loft.{s}.{i}', (1, 1, 2))
            house(s * (x - 5.12), mid + (i + .5 - n / 2) * pitch, 2 + s, pitch - 1.46, levels)
    length = 2 * (x - 10.72)
    for z, turn, gap in ((back - 5.12, 0, 0.), (front + 5.12, 2, 3.96)):
        n = max(2, floor((length - gap) / 6.76))
        if gap:
            n -= n % 2
        step = (length - gap) / n
        for i in range(n):
            u = (i + .5 - n / 2) * step + (-gap if i < n / 2 else gap) / 2
            house(u, z, turn, min(7.4, step - 1.28), 1)
    radius = .182 * min(c.w, c.d)
    c.bell('green', 0., mid, BASE, c.h, radius, principal=True)
    # Benches face the well, leaving the processional and cross streets clear.
    for sx in (-1, 1):
        for sz in (-1, 1):
            at = sx * radius * .71
            z = mid + sz * 3.41
            for d in (-.84, .84):
                c.add('post', (at, BASE + .22, z + d), (.31, .44, .21), construction='bench leg')
            c.add('bench', (at, BASE + .5, z), (.56, .12, 2.32), construction='green seat')
    return dict(typology='four streets round a well', plots=lots, green_radius=radius)


PROGRAMMES = {TEMPLE: temple, CASTLE: castle, CATHEDRAL: cathedral, VILLAGE: village}


def _bearing(parts, role, plate, solids):
    heads = defaultdict(list)
    index = 'order' if role == 'lotus' else 'side'
    for p in parts:
        if p.role == role:
            heads[p.parameters[index], p.parameters.get('bay', p.parameters.get('station'))].append(p)
    shoes = [p for p in parts if p.role == plate and p.parameters.get('link', 0) == 0]
    bad = []
    for p in shoes:
        group = heads.pop((p.parameters[index], p.parameters.get('bay', p.parameters.get('station'))), [])
        line = ends(p)
        if not group or not line:
            bad.append(p.id)
            continue
        group.sort(key=lambda q: q.position[1])
        x, y, z = line[0]
        level = BASE
        for q in group:
            b = solids[q.id]
            if abs(level - b.low[1]) > TOL or abs(q.position[0] - x) + abs(q.position[2] - z) > TOL:
                bad.append(q.id)
            level = b.high[1]
        if abs(level + .14 - y) > TOL:
            bad.append(p.id)
    return bad + [g[0].id for g in heads.values()] if shoes else ['bearing']


def _petals(parts):
    """Every annulus closes along the sweep as well as around the last spoke."""
    rings = defaultdict(dict)
    for p in parts:
        if p.role == 'corolla':
            t = p.parameters
            rings[t['order']][t['strip'], t['band']] = p
    bad = []
    for row in rings.values():
        count = max(i for i, _ in row) + 1
        cuts = {k: vertices(p) for k, p in row.items()}
        for (i, j), v in cuts.items():
            nxt, out = cuts.get(((i+1) % count, j)), cuts.get((i, j+1))
            if (len(v) != 8 or not nxt or dist(v[7], nxt[4]) > TOL or dist(v[6], nxt[5]) > TOL
                    or j < 3 and (not out or dist(v[5], out[4]) > TOL or dist(v[6], out[7]) > TOL)):
                bad.append(row[i, j].id)
    return bad if len(rings) == 2 else ['portico']


def _doors(parts, solids):
    plots = defaultdict(list)
    flags = [solids[p.id] for p in parts if p.role == 'paving']
    for p in parts:
        if 'plot' in p.parameters:
            plots[p.parameters['plot']].append(p)
    bad = []
    for group in plots.values():
        bad.extend(rainquay.loft_check(group, solids, flags))
        doors = [p for p in group if p.role == 'threshold']
        if len(doors) != 1:
            bad.append(group[0].id)
            continue
        p = doors[0]
        x, _, z = p.position
        turn = p.parameters['facing']
        dx, dz = ((0, -1), (1, 0), (0, 1), (-1, 0))[turn]
        jambs = [q for q in group if q.parameters.get('construction') == 'door jamb'
                 and abs(solids[q.id].low[1] - solids[p.id].low[1]) < TOL]
        if len(jambs) != 2 or any(abs(dist((x, z), (q.position[0], q.position[2])) - .93) > TOL for q in jambs):
            bad.append(p.id)
        u, v = x + .4 * dx, z + .4 * dz
        rx, rz = .68 + .38 * abs(dx), .68 + .38 * abs(dz)
        apron = Bounds((u - rx, solids[p.id].low[1], v - rz), (u + rx, solids[p.id].high[1], v + rz))
        if not paved_below(apron, flags):
            bad.append(p.id)
        clear = Bounds((apron.low[0], apron.high[1], apron.low[2]),
                       (apron.high[0], apron.high[1] + 2.1, apron.high[2]))
        bad.extend(k for k, b in solids.items() if clear.intersects(b))
    return bad if plots else ['plot']


def checks(parts, product):
    solids = {p.id: Bounds.of(p) for p in parts}
    if product == TEMPLE:
        bad = _bearing(parts, 'lotus', 'petal_beam', solids) + _petals(parts)
        yield 'lotus_beds', not bad, 'Colonnades meet the ring plates.', 'Unseated lotus or cap.', bad
    elif product == CATHEDRAL:
        bad = _bearing(parts, 'choir', 'rib', solids)
        ribs = defaultdict(list)
        for p in parts:
            if p.role == 'rib':
                ribs[p.parameters['station'], p.parameters['side']].append(p)
        for (i, side), group in ribs.items():
            row = [ends(p) for p in sorted(group, key=lambda p: p.parameters['link'])]
            if (len(row) != 3 or not all(row) or (i, -side) not in ribs or abs(row[-1][1][0]) > TOL
                    or any(dist(a[1], b[0]) > TOL for a, b in pairwise(row))):
                bad.append(group[0].id)
        yield 'vault_ribs', not bad, 'Ribs climb from shafts to ridge.', 'Open vault joint or displaced shaft.', bad
    elif product == CASTLE:
        beds = [solids[p.id] for p in parts if p.role == 'great_hall']
        bad = []
        joists = [p for p in parts if p.parameters.get('construction') == 'hall joist']
        for p in joists:
            b = solids[p.id]
            for z in (b.low[2] + .25, b.high[2] - .25):
                if not any(abs(q.high[1] - b.low[1]) <= TOL and q.low[2] <= z <= q.high[2]
                           and q.overlap(b, 0) > TOL for q in beds):
                    bad.append(p.id)
        yield 'hall_bearings', bool(joists) and not bad, 'Joists bear across the hall.', 'Missing bearing.', bad
        wings = defaultdict(list)
        for p in parts:
            if p.parameters.get('construction') == 'curtain cap':
                wings[p.parameters['wing']].append(p)
        bad = []
        for wing, row in wings.items():
            axis = 2 if wing.startswith('flank') else 0
            wall = [solids[p.id] for p in parts if p.role == 'curtain' and p.parameters['wing'] == wing]
            row.sort(key=lambda p: p.position[axis])
            if not wall:
                bad.append(row[0].id)
                continue
            edge, level = min(q.low[axis] for q in wall), max(q.high[1] for q in wall)
            for p in row:
                b = solids[p.id]
                if abs(b.low[axis] - edge) > TOL or abs(b.low[1] - level) > TOL:
                    bad.append(p.id)
                edge = b.high[axis]
            if abs(edge - max(q.high[axis] for q in wall)) > TOL:
                bad.append(row[-1].id)
        yield 'curtain_caps', len(wings) == 5 and not bad, 'Curtain cap runs close.', 'Broken wall walk.', bad
    else:
        bad = _doors(parts, solids)
        yield ('village_doors', not bad, 'Clear lanes and trimmed loft stairs.',
               'Broken sill, blocked door or obstructed loft.', bad)
