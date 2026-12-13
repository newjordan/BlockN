"""Vertical celestial tracery. Work in apothems, not circumradii.

Opposed wheels, shoes and stanchions then share flat bearing faces, even
when a course is re-divided or the phase of the four moons changes.
"""
from collections import defaultdict
from itertools import pairwise
from math import ceil, cos, dist, lcm, pi, sin, tan, tau

from .castleworks import vertices
from .grammar import Bounds, TOL
from .historic import oriented_profile

KINDS = dict(sky_rim='arch', orbit='arch', fillet='ornament', ray='beam',
             jewel='window', ember='window', bearing='beam', saddle='pier', index='ornament', haunch='pier')
SUBSTANCES = dict(orbit='bell-bronze', fillet='bell-bronze', ray='bell-bronze',
                  jewel='window-glass', ember='window-glass', bearing='bell-bronze', index='bell-bronze')


def _cut(c, role, polygon, depth, z=0., **tags):
    c.mesh(role, oriented_profile(polygon, depth, 'x', 0., z), **tags)


def _point(x, y, angle, r, offset=0.):
    return x + r * cos(angle) - offset * sin(angle), y + r * sin(angle) + offset * cos(angle)


def _hoop(c, name, x, y, radius, inner, count, angle, depth, outer=False):
    """Cut a complete ring with shared joints, then fix a gilt lip to each face."""
    step = tau / count
    bevel = tan(step / 2)
    for i in range(count):
        a = angle + i * step

        def tile(lo, hi):
            return [_point(x, y, a, r, sign * r * bevel)
                    for r, sign in ((lo, -1), (hi, -1), (hi, 1), (lo, 1))]

        if not outer:
            _cut(c, 'orbit', tile(inner, radius), depth, ring=name, course=i,
                 unit='bronze segment', construction='cast moon frame')
            continue
        # Two concentric ashlar orders keep even the diagonal stones below
        # one course in world Y. Bronze edge strips cover both arrises.
        mid = (radius + inner) / 2
        for ring, lo, hi in ((name, mid, radius), ('inner', inner, mid)):
            _cut(c, 'sky_rim', tile(lo, hi), depth, ring=ring, course=i,
                 unit='radial_ashlar', construction='ashlar wheel')
        for sign in (-1, 1):
            for r in (inner, radius - .12):
                _cut(c, 'fillet', tile(r, r + .12), .09, sign * (depth + .09) / 2,
                     construction='bronze edge bead')
            width = mid * bevel * .75
            inlay = [(mid - .15, 0), (mid, width), (mid + .15, 0), (mid, -width)]
            _cut(c, 'jewel' if i % 2 else 'ember', [_point(x, y, a, r, w) for r, w in inlay],
                 .05, sign * (depth + .05) / 2, construction='hour lozenge')
        # Leave the bearing faces and lower saddle free of the crest.
        if i % 3 or abs(cos(a)) > .974 or sin(a) < -.8:
            continue
        spike = 1.22 if i % 6 else .59
        _cut(c, 'index', [_point(x, y, a, r, w) for r, w in
                          ((radius, -.19), (radius + spike, 0), (radius, .19))],
             .28, construction='hour pinnacle')


def _rose(c, x, y, radius, rays, angle, name):
    """A star of open lancets with leaded, kite-cut feet. The sky shows through."""
    hub = .146 * radius
    width = min(.088, hub * tan(pi / rays) * .45)
    # Seat each rib against a facet of its hub. Break the long lozenge panes
    # across their widest chord; never stretch a sheet the size of the rose.
    for j in range(rays):
        a = angle + tau * j / rays

        def pt(r, w=0.):
            return _point(x, y, a, r, w)

        edge = hub * tan(pi / rays)
        _cut(c, 'ember' if j % 2 else 'jewel', [(x, y), pt(hub, -edge), pt(hub, edge)],
             .18, construction='faceted heart', rose=name, spoke=j)
        waist = .45 * radius
        reach = radius * (.76 if j % 2 else .68)
        spread = min(.86, .82 * waist * tan(pi / rays))
        for side in (-1, 1):
            foot = pt(hub, side * width)
            hip = pt(waist, side * spread)
            tip = pt(reach, side * width)
            for k, (p, q) in enumerate(pairwise((foot, hip, tip))):
                _cut(c, 'ray', [p, q, (q[0] - side * width * sin(a), q[1] + side * width * cos(a)),
                               (p[0] - side * width * sin(a), p[1] + side * width * cos(a))],
                     .16, construction='petal rib')
                if not k or not j % 2:
                    _cut(c, 'jewel' if (j + side) % 3 else 'ember',
                         [p, q, pt(waist, side * width)], .052, construction='kite glass')
        _cut(c, 'ray', [pt(hub, -width), pt(hub, width), pt(radius, width), pt(radius, -width)],
             .23, construction='radial stile', rose=name, spoke=j)


def build(c, pivot, radius, gap, rays, phase):
    """The main ring rests on a keystone saddle, with a bearing at each tower."""
    # A multiple of four puts complete contact faces at all four compass points.
    # Every ray also needs a complete landing chord.
    module = 4 if c.lunar else lcm(4, rays)
    count = module * ceil(tau * radius / (.693 * module))
    step = tau / count
    phase = round(phase / step) * step
    inner = radius - .66
    half_chord = radius * tan(step / 2)
    c.add('saddle', (0, pivot - radius - .23, 0), (2 * half_chord, .46, 1.18),
          construction='wheel seat')
    for sign in (-1, 1):
        c.add('bearing', (sign * (radius + gap / 2), pivot, 0), (gap, min(.54, 2 * half_chord), .64),
              construction='bronze trunnion')
        # Make the cradle from narrow, raked courses. Each top face shares
        # the exact chord of its wheel stone, not a bounding box or tangent.
        bed = pivot - radius - .46
        for i in range(1, int(.59 / step) + 1):
            a = i * step - pi / 2
            u, v = [_point(0, pivot, a, radius, w) for w in (-half_chord, half_chord)]
            cuts = ceil((u[1] - bed) / (.79 - (v[1] - u[1])))
            for k in range(cuts):
                panel = [(sign * x, bed + (y - bed) * t / cuts)
                         for (x, y), t in ((u, k), (v, k), (v, k + 1), (u, k + 1))]
                _cut(c, 'haunch', panel, 1.16, construction='raked ashlar', course=k)
    _hoop(c, 'meridian', 0, pivot, radius, inner, count, 0., .84, outer=True)
    if c.variant == 'sunwheel':
        _rose(c, 0, pivot, inner, rays, phase, 'sun')
    else:
        # Two opposed half moons meet at the centre. The other two occupy the
        # curvilinear gaps. Each sits on a full chord of the parent polygon.
        for i in range(4):
            a = phase + i * pi / 2
            r = inner * (.315 if i % 2 else .5)
            x, y = _point(0, pivot, a, inner - r)
            petals = max(5, rays // 2) if i % 2 else rays
            module = lcm(4, petals)
            # Keep the smaller wheel's tangent face inside one parent chord.
            n = module * ceil((count * r / inner + 1) / module)
            name = f'moon.{i}'
            _hoop(c, name, x, y, r, r - .22, n, a, .36)
            _rose(c, x, y, r - .22, petals, a, name)
    return dict(radius=radius, pivot=pivot, rim_stones=2 * count, phase_degrees=phase * 360 / tau,
                rays=rays, moons=4 if c.variant == 'twin-moons' else 0)


def _matches(a, b):
    return sum(any(dist(u, v) <= TOL for v in b) for u in a) == 4


def _closed(parts):
    """Require all four corners on both sides of every cut, including the last."""
    if len(parts) < 4:
        return False
    corners = [vertices(p) for p in sorted(parts, key=lambda p: p.parameters.get('course', -1))]
    return all(_matches(a, b) for a, b in pairwise(corners + corners[:1]))


def _at_axis(p, axis):
    """Midpoints of opposite edges on a pane or annular segment in elevation."""
    uv = sorted({v[:2] for v in vertices(p)}, key=lambda v: v[0] * axis[0] + v[1] * axis[1])
    return [tuple((a + b) / 2 for a, b in zip(*edge)) for edge in (uv[:2], uv[-2:])]


def _ray_fits(heart, stile, frame):
    # The triangle has one corner at the hub; its two opposite corners
    # straddle the foot of the stile. Work directly in the plane of the glass.
    if (not frame or not vertices(stile) or not vertices(heart) or
            abs(stile.position[2] - heart.position[2]) > TOL):
        return False
    cx = sum(p.position[0] for p in frame) / len(frame)
    cy = sum(p.position[1] for p in frame) / len(frame)
    axis = stile.position[0] - cx, stile.position[1] - cy
    target = min(frame, key=lambda p: dist(p.position, stile.position))
    if not vertices(target) or abs(stile.position[2] - target.position[2]) > TOL:
        return False
    foot, head = _at_axis(stile, axis)
    return (dist(foot, _at_axis(heart, axis)[1]) <= TOL and
            dist(head, _at_axis(target, axis)[0]) <= TOL)


def checks(parts, variant):
    rings = defaultdict(list)
    hearts, stiles = {}, {}
    for p in parts:
        if p.role in ('sky_rim', 'orbit'):
            rings[p.parameters.get('ring')].append(p)
        if 'spoke' in p.parameters:
            group = stiles if p.role == 'ray' else hearts
            group[p.parameters.get('rose'), p.parameters['spoke']] = p
    expected = {'meridian', 'inner'}
    if variant == 'twin-moons':
        expected.update(f'moon.{i}' for i in range(4))
    broken = [p.id for group in rings.values() if not _closed(group) for p in group]
    # Translating a whole order leaves it closed, but breaks the common bed.
    for a, b in zip(sorted(rings.get('meridian', []), key=lambda p: p.id),
                    sorted(rings.get('inner', []), key=lambda p: p.id)):
        if not _matches(vertices(a), vertices(b)):
            broken.extend((a.id, b.id))
    yield ('rim_joints', not broken and expected == rings.keys(), 'Celestial rings close on every cut.',
           'Missing orbit or separated radial joint.', broken)

    bad = []
    for key in hearts.keys() | stiles.keys():
        frame = rings.get('inner' if key[0] == 'sun' else key[0])
        if key not in hearts or key not in stiles or not _ray_fits(hearts[key], stiles[key], frame):
            bad.append((hearts.get(key) or stiles[key]).id)
    yield ('ray_fit', bool(hearts) and not bad, 'Radial stiles meet the heart and inner chords.',
           'Missing or displaced radial tracery.', sorted(bad))

    rim = [Bounds.of(p) for p in rings['meridian']]
    shoes = [p for p in parts if p.role in ('saddle', 'bearing')]
    bad = []
    for p in shoes:
        box = Bounds.of(p)
        base = p.role == 'saddle'
        axis = 1 if base else 0
        lo = base or p.position[0] < 0
        face = box.high[axis] if lo else box.low[axis]
        if not any(abs((b.low if lo else b.high)[axis] - face) <= TOL and
                   all(abs((b.low[k] + b.high[k]) / 2 - p.position[k]) <= TOL for k in (1 - axis, 2))
                   for b in rim):
            bad.append(p.id)
    yield ('wheel_seating', len(shoes) == 3 and not bad, 'Rim lands on its saddle and both trunnions.',
           'A bearing no longer meets the meridian.', bad)
