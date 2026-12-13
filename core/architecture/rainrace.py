"""The River of Hanging Suns: two orders of keyed arches and a falling leat.

Y is up. The mason works from two level string lines; only the kiln beds
are graded. The head collector empties straight into the first trough.
"""
from collections import defaultdict
from itertools import pairwise
from math import ceil, cos, dist, pi, sin, tau
from statistics import fmean

from .castleworks import vertices
from .grammar import Bounds, TOL, paved_below
from .historic import number
from .rainbell import lower, rod, solid

PRODUCT = 'rainbell-aqueduct'
FEEDER = 'spring'
KINDS = dict(current='channel', bank='channel', stop='channel', pool='slab', weir='wall',
             tide_arch='arch', key='arch', sun='window', ray='beam', enamel='ornament',
             saddle='entablature', arcade='column', tie='beam', cascade='channel', shade='roof')
SUBSTANCES = dict(current='glazed-tile', bank='glazed-tile', stop='glazed-tile', pool='marble',
                  weir='sandstone', tide_arch='marble', key='sandstone', sun='window-glass',
                  ray='bell-bronze', enamel='glazed-tile', saddle='sandstone', arcade='marble', tie='hardwood',
                  cascade='glazed-tile', shade='glazed-tile')


def rose(c, x, y, z, r, n):
    """A pierced, leaded wheel with pear-shaped lights and a double rim."""
    def pt(i, radius, off=0.):
        a = tau * i / n
        return x + radius * r * cos(a), y + radius * r * sin(a), z + off

    for i in range(n):
        for radius in (.24, .93, 1.):
            c.mesh('ray', rod(pt(i, radius), pt(i + 1, radius), .068), construction='wheel rim')
        for j in (-1, 1):
            c.mesh('ray', rod(pt(i, .24), pt(i + .39 * j, .63), .054), construction='drop came')
            c.mesh('ray', rod(pt(i + .39 * j, .63), pt(i, 1.), .054), construction='drop came')
        cut = [(i, .24), (i - .39, .63), (i, 1.), (i + .39, .63)]
        c.mesh('sun' if i % 2 else 'kite', solid(*[[pt(k, a, d) for k, a in cut] for d in (-.022, .022)]),
               construction='sun glass')


def _arch(c, a, b, spring, crown, z, tier, bay):
    """Ellipse with shared radial saw cuts. A single horizontal key at zenith."""
    x, rx, ry = (a + b) / 2, (b - a) / 2, crown - spring
    ring = .49 if not tier else .32
    n = ceil(pi * max(rx, ry) / .43) | 1
    host = f'{tier}.{bay}.{z}'
    sign = 1 if z > 0 else -1

    def pt(i, t, depth):
        theta = (i - n / 2) * pi / n
        return x + (rx - t) * sin(theta), spring + (ry - t) * cos(theta), z + sign * depth

    for i in range(n):
        def wedge(lo, hi, near, far):
            return solid(*[[pt(k, t, d) for k, t in ((i, lo), (i + 1, lo), (i + 1, hi), (i, hi))]
                           for d in (near, far)])
        key = i == n // 2
        c.mesh('key' if key else 'tide_arch', wedge(0., ring, -.39, .39),
               unit='voussoir', construction='elliptical ashlar', host_id=host, course=i,
               tier=tier, keystone=key, bay=bay)
        if not tier:
            c.mesh('enamel' if i % 2 else 'ray', wedge(.07, ring - .07, .39, .45),
                   construction='enamelled archivolt')
        # The saddles sit on the *chord*, not on the mathematical ellipse.
        if i == n // 2 or i % (2 if tier else 3):
            continue
        u, y, _ = map(fmean, zip(pt(i, 0., 0.), pt(i + 1, 0., 0.)))
        c.add('tie', (u, (y + crown) / 2, z), (.15, crown - y, .24), construction='saddle prop')
    if not tier:
        r = min(rx * .41, ry * .32)
        top = pt(n // 2, ring, 0.)[1]
        mid = top - 1.18 * r
        rose(c, x, mid, z, r, 2 * c.petals)
        c.mesh('ray', rod((x, top, z), (x, mid + r, z), .13), construction='key pendant')
        c.mesh('ray', rod((x, mid - r, z), (x, mid - 1.46 * r, z), .085), construction='sundial tail')
        c.drum('sun', x, z, mid - 1.46 * r - .49, mid - 1.46 * r, .025, .12,
               sides=8, construction='plumb jewel')


def _order(c, left, right, count, base, top, tier):
    pitch = (right - left) / count
    width = 1.38 if not tier else .82
    neck = .72 if not tier else .38
    crown = top - .34
    rise = (crown - base) * (.63 if not tier else .68) * c.vary(f'rise.{tier}', .08)
    spring = crown - rise
    for i in range(count + 1):
        x = left + i * pitch
        for z in (-1.13, 1.13):
            c.lathe('arcade', x, z, [(base, width * .57), (base + .31, width * .57),
                    (base + .55, width * .39), (spring - .31, width * .32), (spring - .2, width * .54)],
                    sides=8, tier=tier, station=i)
            c.add('saddle', (x, spring - .1, z), (width + .36, .2, 1.08), tier=tier,
                  construction='spring block', station=i)
            c.stack('arcade', x, spring, z, neck, .78, rise, tier=tier, station=i)
            if i < count:
                _arch(c, x + neck / 2, x + pitch - neck / 2, spring, crown, z, tier, i)
        c.add('tie', (x, spring - .1, 0.), (.32, .2, 1.18), construction='through tie')
    c.slab('saddle', left - .97, right + .97, -1.82, 1.82, crown, top, module=1.85,
           construction='arcade table', tier=tier)


def _lantern(c, i, x, z, datum, tip):
    """Buttress the span at a division pier and carry a side fountain there."""
    sign = 1 if z > 0 else -1
    for dx in (-.82, .82):
        c.lathe('arcade', x + dx, z, [(0., .77), (.68, .77), (1.03, .56),
                (datum - 4., .37), (datum - 1.18, .65), (datum - .53, .76)], sides=8, buttress=i)
        for h in (.3, .66):
            p = x + dx, h * datum, z
            q = x, h * datum + 1.64, sign * 1.13
            c.mesh('tie', rod(p, q, .33), construction='flying strut')
        c.add('tie', (x + dx, datum - .39, (z + sign * 1.9) / 2), (.38, .28, abs(z) + 1.9),
              construction='landing girder')
    a, b = sorted((sign * 1.82, z + sign * 1.94))
    c.slab('paving', x - 1.85, x + 1.85, a, b, datum - .25, datum, module=1.86,
           construction='fountain balcony', buttress=i)
    c.bell(f'balcony.{i}', x, z, datum, tip, 3.45, mirror=z < 0, outlet=-sign)
    end = z + sign * 1.8
    for dx in (-1.7, 1.7):
        c.rail((x + dx, datum, sign * 1.84), (x + dx, datum, end), end_post=False)
    c.rail((x - 1.7, datum, end), (x + 1.7, datum, end))


def _mantle(c, a, b, y, station):
    """A wind screen over the race. Hang a saddle of scales between split bows."""
    height = 5.24 * c.vary(f'shade.{station}', .14)
    n = 2 * ceil((b - a) / 2.18)
    for i in range(n + 1):
        x = a + (b - a) * i / n
        u = abs(1 - 2 * i / n)
        # Raise the edges on approach to each split bow.
        h = y + 3.47 + (height - 3.47) * u ** 2
        w = 1.14 + .51 * u ** 3
        row = [(x, h + rise, s * w) for s, rise in
               ((-1., .34 * u), (-.56, .14), (0., .72 + .76 * u), (.56, .14), (1., .34 * u))]
        if i in (0, n):
            for sign in (-1, 1):
                foot = x, y, sign * 1.08
                elbow = x, h - 1.34, sign * 1.08
                c.mesh('tie', rod(foot, elbow, .22), construction='screen post')
                for p in (row[2], row[2 + 2 * sign]):
                    c.mesh('ray', rod(elbow, p, .17), construction='split bow')
        for j, (p, q) in enumerate(pairwise(row)):
            c.mesh('ray', rod(p, q, .084), construction='screen rib')
            if i:
                cut = [previous[j], previous[j+1], q, p]
                c.mesh('shade' if j in (1, 2) else 'enamel', solid([lower(v, .071) for v in cut], cut),
                       construction='wind scale', station=station, strip=j, panel=i-1)
        if i:
            for k in (0, 2, 4):
                c.mesh('ray', rod(previous[k], row[k], .117), construction='swooping ridge')
        previous = row


def _cascade(c, lip, datum):
    """Three open flowers on a twisted cage. Each drains through the next eye."""
    cx = lip + .18
    c.slab('pool', cx - 1.93, cx + 1.93, -1.93, 1.93, 0., .23, module=1.34,
           construction='stilling floor')
    c.shell('weir', cx - 1.93, cx + 1.93, -1.93, 1.93, .23, 1.08, .29)
    count = 4 * c.petals

    def at(r, y, a):
        return cx + r * cos(a), y, r * sin(a)

    feet = [at(1.26, .23, j * pi / 3) for j in range(6)]
    for i, t in enumerate((.17, .44, .72)):
        y = t * datum
        radius = 1.96 - .17 * i
        shift = (i - 1) * pi / 6
        for j, p in enumerate(feet):
            a = shift + j * pi / 3
            q = at(1.24, y + .46, a)
            c.mesh('tie', rod(p, q, .18), construction='twisted drop cage')
            c.mesh('ray', rod(p, at(1.24, y + .46, a + pi / 3), .09), construction='cage brace')
            c.mesh('ray', rod(q, at(.66, y, a), .12), construction='eye bracket')
            feet[j] = q
        for j in range(count):
            def cut(k, outer):
                lift = .5 + .5 * cos(k * pi / 2)
                return at(radius if outer else .66, y + (1.09 + .67 * lift if outer else 0),
                          shift + k * tau / count)
            tile = [cut(j, False), cut(j+1, False), cut(j+1, True), cut(j, True)]
            c.mesh('cascade', solid([lower(v, .09) for v in tile], tile),
                   tier=i, leaf=j, construction='open catch bowl')
            for a, b in (tile[:2], tile[2:]):
                c.mesh('ray', rod(a, b, .096), construction='cascade bead')
            if not j % 4:
                c.mesh('ray', rod(tile[0], tile[3], .11), construction='cascade rib')


def _leat(c, x0, x1, datum, slope):
    """Cast three pieces per bed, using the same four mitres at every joint."""
    n = ceil((x1 - x0) / 1.42)
    for i in range(n):
        a, b = (x0 + (x1 - x0) * j / n for j in (i, i + 1))
        for side, low, high in ((0, -.49, .49), (-1, -.68, -.49), (1, .49, .68)):
            cut = [(a, low), (a, high), (b, high), (b, low)]
            lower = [(x, datum, z) for x, z in cut]
            upper = [(x, datum + 1.17 + .4 * abs(side) - (x - x0) * slope, z) for x, z in cut]
            c.mesh('bank' if side else 'current', solid(lower, upper), station=i, side=side,
                   construction='glazed parapet' if side else 'channel invert')
            if side:
                c.mesh('ray', rod(upper[0], upper[3], .062), construction='bronze edging')
    c.add('stop', (x0 - .07, datum + .71, 0.), (.14, 1.42, 1.36), construction='header dam')
    _cascade(c, x1, datum)
    return n


def compose(c):
    grade = number(c.request.parameters.get('grade', c.pick('grade', (7, 5, 9))), 'grade', 3, 10)
    left, right = -c.w / 2 + 5., c.w / 2 - 5.
    spans = ceil((right - left) / 13.) | 1
    pitch = (right - left) / spans
    datum = c.h * .53
    split = datum * .66
    _order(c, left, right, spans, 0., split, 0)
    _order(c, left, right, spans * 2, split, datum, 1)
    for i in range(1, spans):
        x = left + pitch * i
        sign = 1 if i % 2 else -1
        tip = c.h * (.89 if i % 3 == 0 else .78) * c.vary(f'balcony.{i}', .046)
        _lantern(c, i, x, sign * (c.d / 2 - 3.66), datum, tip)
    for i in range(spans):
        _mantle(c, left + pitch * i + (4.9 if not i else .46), left + pitch * (i+1) - .46, datum, i)
    # A raised plinth puts the spillway above the upstream stop. The bridge
    # tables continue beneath both the head and the projecting discharge lip.
    for x, a, b in ((left, left - 2.17, left - .97), (right, right + .97, right + 2.53)):
        for z in (-1.12, 1.12):
            c.add('tie', (x + (-.9 if x == left else .9), datum - .48, z),
                  (3.25, .28, .3), construction='cantilever')
        c.slab('saddle', a, b, -1.82, 1.82, datum - .34, datum, module=1.84)
    c.slab('paving', left - 2.17, left + 1.31, -1.82, 1.82, datum, datum + .99, module=1.82,
           construction='spring plinth')
    c.bell(FEEDER, left, 0., datum + .99, c.h, 4.83, principal=True, outlet=0, feeds_race=True)
    n = _leat(c, left + 1.45, right + 2.53, datum, grade / 1000)
    for sign in (-1, 1):
        for i in range(spans):
            a = left + i * pitch
            b = a + pitch
            balcony = (1 if i % 2 else -1) == sign
            gap = not balcony and i < spans - 1
            if i == 0 or balcony:
                a += 1.85
            if gap:
                b -= 1.85
            c.rail((a, datum, sign * 1.7), (b, datum, sign * 1.7), end_post=gap or i == spans - 1)
    return dict(typology='river of hanging suns', spans=spans, pitch=pitch, upper_spans=2 * spans,
                troughs=n, grade_mm_per_m=grade, spring_table=datum)


def survey(parts):
    """Longitudinal section from the delivered cuts, not the design grade."""
    beds = sorted((p for p in parts if p.role == 'current'), key=lambda p: p.position[0])
    cuts = [vertices(p) for p in beds]
    if not cuts or any(len(q) != 8 for q in cuts):
        return {}
    stations = [q[4] for q in cuts] + [cuts[-1][7]]
    run = stations[-1][0] - stations[0][0]
    fall = stations[0][1] - stations[-1][1]
    if run <= TOL:
        return {}
    return dict(run_m=round(run, 6), fall_m=round(fall, 6), grade_mm_per_m=round(1000 * fall / run, 6),
                invert_x_y_m=[[round(x, 6), round(y, 6)] for x, y, _ in stations])


def _waterway(parts):
    by_role = defaultdict(list)
    for p in parts:
        by_role[p.role].append(p)
    inlet = [p for p in by_role['spout'] if p.parameters.get('bell') == FEEDER]
    beds = sorted(by_role['current'], key=lambda p: p.position[0])
    banks = {s: sorted((p for p in by_role['bank'] if p.parameters.get('side') == s),
                       key=lambda p: p.position[0]) for s in (-1, 1)}
    if (not beds or any(len(row) != len(beds) for row in banks.values()) or len(inlet) != 1
            or len(by_role['stop']) != 1 or not by_role['pool']):
        return ['headrace']
    cuts = [vertices(p) for p in beds]
    mouth = vertices(inlet[0])
    if len(mouth) != 8 or any(len(q) != 8 for q in cuts):
        return [inlet[0].id]
    bad = set()
    lip = tuple(map(fmean, zip(*mouth[6:])))
    first, last = cuts[0], cuts[-1]
    stop = Bounds.of(by_role['stop'][0])
    if (not first[4][0] < lip[0] < first[7][0] or abs(lip[2]) > TOL or lip[1] <= first[4][1]
            or abs(stop.high[0] - first[4][0]) > TOL or stop.high[1] <= first[4][1]
            or stop.low[1] > first[4][1] or stop.low[2] > -.49 or stop.high[2] < .49):
        bad.add(inlet[0].id)
    # Any foreign solid breaking the free fall or the clear bore is a fault.
    outlet = last[7][0]
    floor = [Bounds.of(p) for p in by_role['pool']]
    if not paved_below(Bounds((outlet, .23, -.49), (outlet + .45, .24, .49)), floor):
        bad.add(beds[-1].id)
    fall = Bounds((outlet + .001, .23, -.22), (outlet + .33, last[7][1], .22))
    near = {}
    for p in parts:
        box = Bounds.of(p)
        if box.intersects(fall):
            # A diagonal cage brace can span the axis in both projections
            # while its nearest face is well clear in the radial direction.
            dx, dz = p.position[0] - outlet - .18, p.position[2]
            points = vertices(p)
            if not points or min((x - outlet - .18) * dx + z * dz for x, _, z in points) <= (
                    .18 * abs(dx) + .22 * abs(dz)):
                bad.add(p.id)
        if box.low[2] < .49 and box.high[2] > -.49 and box.high[1] > last[7][1] and box.low[1] < lip[1]:
            if p.role not in ('current', 'bank'):
                near[p.id] = box
    for i, (p, q) in enumerate(zip(beds, cuts)):
        if i and any(dist(cuts[i-1][j], q[k]) > TOL for j, k in ((2, 1), (3, 0), (6, 5), (7, 4))):
            bad.add(p.id)
        dx, dy = q[7][0] - q[4][0], q[4][1] - q[7][1]
        if (dx <= 0 or not .003 * dx - TOL <= dy <= .010 * dx + TOL or
                any(abs(q[j][k] - q[m][k]) > TOL for j, m in ((4, 5), (6, 7)) for k in (0, 1))):
            bad.add(p.id)
        for side, edge, seam in ((-1, (0, 3), (1, 2)), (1, (1, 2), (0, 3))):
            bank = banks[side][i]
            u = vertices(bank)
            if len(u) != 8 or any(dist(q[j], u[k]) > TOL or abs(q[j+4][2] - side * .49) > TOL or
                    dist((q[j+4][0], q[j+4][1] + .4, q[j+4][2]), u[k+4]) > TOL
                    for j, k in zip(edge, seam)):
                bad.add(bank.id)
        path = Bounds((q[4][0], q[7][1], -.47), (q[7][0], lip[1] - .08 if not i else q[4][1] + .24, .47))
        bad.update(key for key, box in near.items() if box.intersects(path))
    return sorted(bad)


def _eyes(parts):
    lip = max((Bounds.of(p).high[0] for p in parts if p.role == 'current'), default=0.)
    levels = defaultdict(list)
    for p in parts:
        if p.role == 'cascade':
            levels[p.parameters.get('tier')].append(p)
    bad = []
    for group in levels.values():
        row = sorted(group, key=lambda p: p.parameters.get('leaf', -1))
        for p, q in pairwise(row + row[:1]):
            a, b = vertices(p), vertices(q)
            if (len(a) != 8 or len(b) != 8 or dist(a[5], b[4]) > TOL or dist(a[6], b[7]) > TOL or
                    a[7][1] <= a[4][1] or abs(dist((a[4][0], a[4][2]), (lip + .18, 0.)) - .66) > TOL):
                bad.append(p.id)
    return bad if len(levels) == 3 else ['cascade']


def checks(parts):
    bad = _waterway(parts)
    yield 'headrace', not bad, 'Inverts fall to an open outfall.', 'Reverse grade, breach or blocked channel.', bad
    bad = _eyes(parts)
    yield 'drop_eyes', not bad, 'Three open cups share the outfall axis.', 'Misaligned or broken cascade.', bad
    pads = [Bounds.of(p) for p in parts if p.parameters.get('construction') == 'spring block']
    arches = defaultdict(list)
    for p in parts:
        if p.role in ('tide_arch', 'key'):
            arches[p.parameters['host_id']].append(p)
    bad = []
    for stones in arches.values():
        for p in (min(stones, key=lambda p: p.position[0]), max(stones, key=lambda p: p.position[0])):
            end = Bounds.of(p)
            if not any(abs(end.low[1] - b.high[1]) <= TOL and b.overlap(end, 0) > .29
                       and b.overlap(end, 2) > .75 for b in pads):
                bad.append(p.id)
    yield ('springings', len(arches) + 4 == len(pads) and bool(arches) and not bad,
           'Both arch orders bear on imposts.', 'Unseated arch or missing span.', bad)
