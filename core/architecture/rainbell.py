"""Construction kit for the Rainwrights: a roof laid from the drain outwards.

The glass and metalworkers share a polar cutting table. Each sector has a
valley at its edges and a high point in its middle. All of the edges fall
inward. Unlike a dome the middle is open, directly over a hollow downpipe.
"""
from dataclasses import dataclass
from itertools import pairwise
from math import asin, ceil, cos, pi, sin, tau

import numpy as np
import trimesh

from .historic import sector_mesh

KINDS = dict(funnel='roof', scale='roof', glint='roof', lip='entablature', keel='beam',
             visor='beam', drop='window', pendant='ornament', leader='column',
             boot='pier', cuff='entablature', outrigger='beam', cage='beam',
             pearl='window', vane='ornament', gate='pier', spout='channel', cheek='channel',
             bowl='slab', curb='wall', fork='beam', cinch='beam', kite='window')
SUBSTANCES = dict(funnel='glazed-tile', scale='glazed-tile', glint='glazed-tile',
                  lip='bell-bronze', keel='hardwood', visor='bell-bronze', drop='window-glass',
                  pendant='bell-bronze', leader='terracotta', boot='marble', cuff='bell-bronze',
                  outrigger='painted-timber', cage='bell-bronze', pearl='window-glass',
                  vane='bell-bronze', gate='terracotta', spout='bell-bronze', cheek='bell-bronze',
                  bowl='marble', curb='glazed-tile', fork='painted-timber', cinch='bell-bronze',
                  kite='window-glass')
TILES = ('funnel', 'scale', 'glint')
GAUGE = .082
# Both faces of a folded tile follow the same diagonal. A convex hull would
# instead put the diagonals on opposite corners and fill in the fold.
_FACES = [(0, 2, 1), (2, 0, 3), (4, 5, 6), (6, 7, 4)]
for _a in range(4):
    _b = (_a + 1) % 4
    _FACES.extend(((_a, _b, _b + 4), (_a, _b + 4, _a + 4)))


def solid(lower, upper):
    """Two ordered four-corner faces, including non-planar glazing beds."""
    mesh = trimesh.Trimesh(vertices=[*lower, *upper], faces=_FACES, process=False)
    if mesh.volume < 0:
        mesh.invert()
    return mesh


def rod(a, b, width, depth=None):
    """Square-cut strut. Works for vertical rods as well as raking ones."""
    d = np.subtract(b, a, dtype=float)
    d /= np.linalg.norm(d)
    right = np.array([d[2], 0., -d[0]])
    if np.linalg.norm(right) < 1.e-8:
        right = np.array([1., 0., 0.])
    right /= np.linalg.norm(right)
    up = np.cross(d, right) * ((depth or width) / 2)
    right *= width / 2
    section = np.array([right + up, -right + up, -right - up, right - up])
    return solid(section + a, section + b)


def point(r, y, angle):
    return r * cos(angle), y, r * sin(angle)


def lower(p, drop):
    return p[0], p[1] - drop, p[2]


@dataclass(frozen=True)
class Bell:
    """One set of datums shared by the potter, glazier and carpenter."""
    name: str
    base: float
    tip: float
    radius: float
    petals: int
    azimuth: float
    sweep: float
    curl: float
    tall: bool
    outlet: int = 1  # quarter turns from +X; point at the served court
    feeds_race: bool = False

    @property
    def bore(self):
        return .125 * self.radius + .07

    @property
    def outside(self):
        return self.bore + min(.21, .38 * self.bore)

    @property
    def waist(self):
        return self.base + (self.tip - self.base) * (.53 if self.tall else .6)

    @property
    def rise(self):
        return .37 * (self.tip - self.base) * self.curl

    def at(self, u, sector):
        """u grows outward; sector is in petals, not radians."""
        crest = .5 - .5 * cos(tau * sector)
        a = self.azimuth + (sector + self.sweep * u ** 1.6) * tau / self.petals
        r = self.bore + (self.radius - self.bore) * u * (1 - .19 * (1 - crest) * u ** 2)
        # Never let a low valley reverse the slope of a drainage line.
        y = self.waist + self.rise * (.22 * u + (.35 + .43 * crest) * u ** 2.8)
        return point(r, y, a)


def _fountain(c, bell, count):
    """Leave a real gap between two jambs, below the first closed pipe ring."""
    start = len(c.placements)
    y, r, bore = bell.base, bell.outside, bell.bore
    sill, head = y + .62, y + 1.03
    name = bell.name
    # A plug and two concentric courses rather than one enormous stone.
    c.drum('boot', 0., 0., y, sill, .28, sides=count * 4, bell=name, construction='sump centre')
    for j in range(count):
        a, b = tau * j / count, tau * (j + 1) / count
        for inner, outer, top in ((.28, r, sill), (r, r + .31, y + .38)):
            c.mesh('boot', sector_mesh(0., 0., inner, outer, a, b, y, top, segments=4),
                   bell=name, construction='sump paving')
    notch = asin(.145 / bore)
    for j in range(count):
        a, b = [notch + (tau - 2 * notch) * i / count for i in (j, j + 1)]
        c.mesh('gate', sector_mesh(0., 0., bore, r, a, b, sill, head, segments=4),
               bell=name, joint=j, construction='scupper jamb')

    # The cast bed falls 90 mm to a free lip over the centre of a separate
    # vessel. Use vertical end cuts so the checks can measure the fall.
    lip = r + .98
    for side in (0, -1, 1):
        half = .086 if not side else .022
        z = side * .108
        bed = [(x, h, z + sign * half) for x, h, sign in (
            (r - .04, sill, -1), (r - .04, sill, 1), (lip, sill - .09, 1), (lip, sill - .09, -1))]
        mesh = solid([lower(p, .08) for p in bed], [lower(p, -.095 * abs(side)) for p in bed])
        c.mesh('cheek' if side else 'spout', mesh, bell=name, side=side, construction='bronze spillway')
    if bell.feeds_race:
        # Leave the lip free above the aqueduct instead of plugging its inlet.
        c.turn(start, bell.outlet)
        return head
    radius = min(.88, .49 + .028 * bell.radius)
    c.drum('bowl', lip, 0., y, y + .15, radius, sides=2 * bell.petals,
           bell=name, construction='basin floor')
    for j in range(bell.petals):
        c.mesh('curb', sector_mesh(lip, 0., radius - .13, radius, tau * j / bell.petals,
                                   tau * (j + 1) / bell.petals, y + .15, y + .39,
                                   radius - .045, radius + .06),
               bell=name, joint=j, construction='flared basin rim')
    c.turn(start, bell.outlet)
    return head


def _shaft(c, bell):
    """Stack socketed pottery rings. The inside stays plumb through the collars."""
    neck, bore, outside = bell.waist - GAUGE, bell.bore, bell.outside
    count = max(4, ceil(tau * outside / 1.1))
    base = _fountain(c, bell, count)
    courses = ceil((neck - base) / .78)
    for k in range(courses):
        y0, y1 = [base + (neck - base) * i / courses for i in (k, k + 1)]
        for j in range(count):
            a = tau * (j + .5 * (k % 2)) / count
            mesh = sector_mesh(0, 0, bore, outside, a, a + tau / count, y0, y1, segments=4)
            c.mesh('leader', mesh, construction='fired conduit', bell=bell.name, course=k, joint=j)
    for t in (0., .26, .63, .96):
        y0 = base + (neck - base) * t
        height = min(neck - y0, .15)
        for j in range(count):
            a = j * tau / count
            c.mesh('cuff', sector_mesh(0, 0, outside, outside + .10, a,
                                       a + tau / count, y0, y0 + height, segments=4),
                   construction='split pipe collar', bell=bell.name)
    return courses


def _jewel(c, role, x, z, y, rise, r, name):
    # Flat equator, shared between the two halves of a cut crystal.
    for y0, y1, r0, r1 in ((y - rise, y, .019, r), (y, y + rise, r, .019)):
        c.drum(role, x, z, y0, y1, r0, r1, sides=6, bell=name, construction='cut crystal')


def _crown(c, bell):
    """A lantern cage arches back above the intake without plugging it."""
    h = bell.tip - bell.waist
    n = bell.petals // 2
    # The leaf ribs return to a narrow ring below the finial.
    r = min(.115, .11 * bell.bore)
    for j in range(n):
        a = bell.azimuth + (j + .25) * tau / n
        path = [point(reach * bell.bore, bell.waist + lift * h, a + turn * pi / n)
                for lift, reach, turn in ((0, 1.1, 0), (.21, 1.8, .27), (.43, 1.95, .64),
                                          (.65, 1.2, .86), (.84, .15, 1))]
        for p, q in pairwise(path):
            c.mesh('cage', rod(p, q, r), bell=bell.name, construction='twisted lantern rib')
    c.drum('vane', 0, 0, bell.waist + .835 * h, bell.tip, min(.31, .23 * bell.bore), .018,
           sides=8, bell=bell.name, construction='zenith needle')
    # The light hangs from the cage rather than standing in the drain.
    y = bell.waist + .455 * h
    rise = min(1.1, .205 * h)
    c.mesh('pendant', rod((0., y + rise, 0.), (0., bell.waist + .84 * h, 0.), .056),
           bell=bell.name, construction='suspension rod')
    _jewel(c, 'pearl', 0, 0, y, rise, .12, bell.name)


def _brace(c, bell, sector, seat):
    """The split timber under one valley runs from the foot to a keel node."""
    a = bell.azimuth + sector * tau / bell.petals
    lift = bell.waist - bell.base
    r = bell.outside
    reach = bell.radius
    # Centre a gap between the feet on the scupper even on a twisted roof.
    pitch = tau / bell.petals
    foot = a + (bell.outlet * pi / 2 - bell.azimuth) % pitch - pitch / 2
    path = [point(r + .14, bell.base + .3, foot),
            point(r + .23, bell.base + lift * .27, foot),
            point(r + .086 * reach, bell.base + lift * .57, a),
            point(r + .19 * reach, bell.base + lift * .8, a), seat]
    for k, (p, q) in enumerate(pairwise(path)):
        c.mesh('outrigger', rod(p, q, .14 + .009 * reach, .21), construction='crooked knee',
               bell=bell.name, sector=sector, link=k)
    # Tie the outer knee back to a collar on the downpipe.
    c.mesh('outrigger', rod(path[2], point(r, bell.base + lift * .64, a), .12),
           bell=bell.name, sector=sector, construction='collar tie')
    return path[3]


def _fork(c, bell, sector, a, b, crest):
    """Two adjacent knees carry the high rib between them as a triangle."""
    tag = dict(bell=bell.name, sector=sector)
    for side, end in enumerate((a, b)):
        c.mesh('fork', rod(end, crest, .13, .16), side=side, construction='ridge fork', **tag)
    c.mesh('cinch', rod(a, b, .12), construction='polygonal tie', **tag)
    # Glaze a small diamond between the branches. The top, left and right
    # points are on the truss, not suspended by an invisible parent object.
    a, b, t = map(np.array, (a, b, crest))
    mid = (a + b) / 2
    normal = np.cross(b - a, t - a)
    normal *= .022 / np.linalg.norm(normal)
    reach = min(.52, 1.10 / max(np.linalg.norm(b - a), np.linalg.norm(t - mid)))
    points = np.array([t, t + reach * (a - t), t + 1.6 * reach * (mid - t), t + reach * (b - t)])
    c.mesh('kite', solid(points - normal, points + normal), construction='openwork glazing', **tag)
    for p, q in pairwise(points[1:]):
        c.mesh('cinch', rod(p, q, .062), construction='glazing came', **tag)


def raise_bell(c, bell, x, z):
    """Lay a complete catchment in local space, then place it on the plan."""
    start = len(c.placements)
    courses = _shaft(c, bell)
    # Every petal has an even number of facets and a centre ridge. Subdivide
    # at larger spans; a bigger tree does not require bigger sheets.
    fine = c.detail == 'presentation'
    strips = max(4, 2 * ceil(tau * bell.radius / (bell.petals * (1.95 if fine else 2.55))))
    # The circumferential cut also grows vertically across a scallop. Bound
    # that rise independently of the plan chord to avoid overlong outer tiles.
    strips = max(strips, 2 * ceil(bell.rise * .43 * pi / 3.35))
    bands = max(4, ceil(max(bell.radius, bell.rise) / (1.08 if fine else 1.34)))
    # Denser stations at the turned-up ends keep the outermost pieces short.
    nodes = [1 - (1 - k / bands) ** 1.43 for k in range(bands + 1)]
    spokes = strips * bell.petals
    rows = [[bell.at(u, j / strips) for j in range(spokes)] for u in nodes]
    seat = round(.56 * bands * c.vary(bell.name + '.seat', .14))
    shoulders = [_brace(c, bell, p, lower(rows[seat][p * strips], GAUGE + .068))
                 for p in range(bell.petals)]
    for p, (a, b) in enumerate(pairwise(shoulders + shoulders[:1])):
        _fork(c, bell, p, a, b, lower(rows[seat][p * strips + strips // 2], GAUGE + .068))
    for j in range(spokes):
        nxt = (j + 1) % spokes
        v = j % strips
        for k, (a, b) in enumerate(pairwise(rows)):
            corners = [a[j], a[nxt], b[nxt], b[j]]
            role = 'glint' if k == bands - 1 else 'scale' if (k + min(v, strips - v - 1)) % 3 else 'funnel'
            c.mesh(role, solid([lower(q, GAUGE) for q in corners], corners),
                   bell=bell.name, strip=j, course=k, construction='folded roof tile')
            if v in (0, strips // 2):
                c.mesh('keel', rod(lower(a[j], GAUGE + .068), lower(b[j], GAUGE + .068), .115, .16),
                       bell=bell.name, strip=j, course=k, construction='laminated rib')
            if v == strips // 2:
                c.mesh('visor', rod(a[j], b[j], .085), bell=bell.name, construction='gilt arris')
        c.mesh('lip', rod(rows[-1][j], rows[-1][nxt], .125),
               bell=bell.name, strip=j, construction='rolled lip')
        if v == 0:
            end = rows[-1][j]
            fall = min(1.8, .23 * bell.rise)
            c.mesh('pendant', rod(end, lower(end, fall), .043), bell=bell.name, construction='rain chain')
            _jewel(c, 'drop', end[0], end[2], end[1] - fall - .23, .23, .104, bell.name)
    _crown(c, bell)
    c.shift(start, x, z)
    return dict(name=bell.name, centre=[x, z], petals=bell.petals, bands=bands, strips=spokes,
                pipe_courses=courses, intake_radius=bell.bore, rim_radius=bell.radius,
                twist_petals=bell.sweep, throat=bell.waist, tip=bell.tip,
                outlet=('east', 'north', 'west', 'south')[bell.outlet % 4])
