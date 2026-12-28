"""Four-part Gothic rib vaults over an open, repeatable aisle."""
from collections import Counter
from math import ceil, cos, hypot, pi, sqrt
import sys

import trimesh

from .historic import Composer, hull, number
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('ribvault', '1.0.0', 'Gothic Rib Vault Architect')
PRODUCT = STYLE = 'gothic-quadripartite-vault'
SIZE = {'width': (5, 9), 'height': (6, 11), 'depth': (9, 24)}
VARIANTS = ('pale-limestone', 'rose-sandstone')
KINDS = dict(plinth='wall', pier='column', impost='wall', transverse='arch',
             diagonal='arch', formeret='arch', web='roof', boss='ornament')
FORMS = {PRODUCT: form(PRODUCT, 'Open Gothic aisle with four-part stone vaults and clustered springers.',
                      (7, 8, 15), VARIANTS, KINDS, size=SIZE,
                      lines={'rib-profile': ('slender', 'bold')})}


class RibVault(Composer):
    module = sys.modules[__name__]
    SIZE = (5, 24)

    def layout(self):
        for name, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, name, *SIZE[name])
        count = max(2, ceil(self.d / (self.w * self.vary('bay-rhythm', .07))))
        # The end springers sit inside the footprint, on full-width plinths.
        stations = [-self.d/2+.54 + (self.d-1.08)*i/count for i in range(count+1)]
        return self.w/2-.54, stations, self.h*.57

    def substance(self, role, kind):
        return 'sandstone' if self.variant == VARIANTS[1] else 'limestone'

    @staticmethod
    def subdivisions(x, stations):
        return 2*ceil(max(x, (stations[1]-stations[0])/2) / .70)

    @staticmethod
    def rib_lines(x, stations):
        for i, z in enumerate(stations):
            yield 'transverse', i, 0, (-x, z), (x, z)
        for i, (a, b) in enumerate(zip(stations, stations[1:])):
            for side in (-1, 1):
                yield 'diagonal', i, side, (side*x, a), (-side*x, b)
                yield 'formeret', i, side, (side*x, a), (side*x, b)

    def compose(self):
        x, stations, spring = self.layout()
        crown = self.h-.17
        bold = verse(self.request)['rib-profile'] == 'bold'
        rib_half, rib_drop = (.15, .29) if bold else (.105, .22)
        stone, web = ((180, 123, 108, 255), (211, 161, 140, 255)) if self.variant == VARIANTS[1] else (
            (203, 189, 158, 255), (232, 219, 190, 255))
        self.PALETTE = dict.fromkeys(KINDS, stone)
        self.PALETTE.update(web=web, boss=(170, 128, 75, 255))

        def level(t):
            # Two circular halves with offset centres produce the point, not a parabola.
            offset = .42
            return spring + (crown-spring)*sqrt(max(0, ((1+offset)**2-(abs(t)+offset)**2)/(1+2*offset)))

        for z in stations:
            for side in (-1, 1):
                cx = side*x
                self.ashlar('plinth', (cx, .17, z), (1.08, .34, 1.08), axis='x')
                self.ashlar('pier', (cx, (spring-.22+.34)/2, z), (.64, spring-.56, .64), axis='x')
                for dx, dz in ((-.32, 0), (.32, 0), (0, -.32), (0, .32)):
                    self.ashlar('pier', (cx+dx, (spring-.22+.34)/2, z+dz),
                                (.23, spring-.56, .23), axis='x')
                self.ashlar('impost', (cx, spring-.15, z), (.93, .30, .93), axis='x')

        # Shared subdivision keeps rib extrados and web seams on identical chords.
        n = self.subdivisions(x, stations)
        # Cluster joints near the steep springers and snap the crown to zero.
        cuts = [round(-cos(pi*i/n), 12) for i in range(n+1)]
        for role, bay, side, (ax, az), (bx, bz) in self.rib_lines(x, stations):
            dx, dz = bx-ax, bz-az
            length = hypot(dx, dz)
            ox, oz = -dz/length*rib_half, dx/length*rib_half
            for i, (u, v) in enumerate(zip(cuts, cuts[1:])):
                self.mesh(role, hull([(ax+dx*(t+1)/2+s*ox, level(t)+dy, az+dz*(t+1)/2+s*oz)
                                      for t in (u, v) for s in (-1, 1) for dy in (-rib_drop, .05)]),
                          bay=bay, side=side, stone=i)
        for bay, (a, b) in enumerate(zip(stations, stations[1:])):
            for i, (u, v) in enumerate(zip(cuts, cuts[1:])):
                for j, (s, t) in enumerate(zip(cuts, cuts[1:])):
                    corners = ((u, s), (v, s), (v, t), (u, t))
                    # On a seam cell, put the triangle edge on the groin itself.
                    if i+j == n-1:
                        corners = corners[1:]+corners[:1]
                    vertices = [(p*x, level(min(abs(p), abs(q)))+dy, a+(b-a)*(q+1)/2)
                                for dy in (0, .17) for p, q in corners]
                    faces = [(0, 1, 2), (0, 2, 3), (4, 6, 5), (4, 7, 6)]
                    for k in range(4):
                        l = (k+1) % 4
                        faces.extend(((k, k+4, l+4), (k, l+4, l)))
                    self.mesh('web', trimesh.Trimesh(vertices=vertices, faces=faces, process=False),
                              bay=bay, panel=i*n+j)
            self.mesh('boss', hull([(sx*.23, crown-.16, (a+b)/2+sz*.23)
                                    for sx, sz in ((-1,0),(0,-1),(1,0),(0,1))] +
                                   [(0, crown-.48, (a+b)/2), (0, crown+.04, (a+b)/2)]), bay=bay)
        return self.document({'vault_bays': len(stations)-1, 'rib_profile': 'bold' if bold else 'slender',
                              'stones_per_rib': n, 'web_panels_per_bay': n*n})


def build_document(request):
    return RibVault(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def substances_for(form):
    return {'limestone', 'sandstone'}


def rule_checks(document, form):
    architect = RibVault(document.request)
    x, stations, spring = architect.layout()
    n = architect.subdivisions(x, stations)
    expected = Counter((role, bay, side, stone) for role, bay, side, _, _ in architect.rib_lines(x, stations)
                       for stone in range(n))
    ribs = [p for p in document.placements if p.role in ('transverse', 'formeret', 'diagonal')]
    actual = Counter((p.role, *(p.parameters.get(k) for k in ('bay', 'side', 'stone'))) for p in ribs)
    yield ('complete_ribs', expected == actual, 'Every rib has its full set of cut stones.',
           'A rib stone is missing or repeated.', [p.id for p in ribs])
    leaves = [p for p in document.placements if p.role == 'web']
    expected_web = Counter((bay, panel) for bay in range(len(stations)-1)
                           for panel in range(n*n))
    actual_web = Counter(tuple(p.parameters.get(k) for k in ('bay', 'panel')) for p in leaves)
    yield ('complete_webs', actual_web == expected_web, 'All four web sectors per bay are tiled.',
           'A vault web panel is missing or repeated.', [p.id for p in leaves])
    blocked = [p.id for p in document.placements if abs(p.position[0])-p.dimensions[0]/2 < x-.56
               and p.position[1]-p.dimensions[1]/2 < spring-.30]
    yield ('open_aisle', not blocked, 'The aisle is unobstructed beneath the springing.',
           'A member obstructs the aisle.', blocked)

def web_courses(profile, half_width, z0, z1, thickness):
    """Eight half-cells, bounded by the same chords as the groin ribs.

    Profile runs from spring to crown as (fraction travelled, elevation).
    Widen the extrados towards the haunches, keeping the arrises exactly
    on the diagonals and both end beds in the transverse arch planes.
    """
    from .masonry import MAX_COURSE, MAX_STRETCHER

    depth = (z1-z0)/2
    longest = max(half_width, depth)
    beds = []
    springers = {}
    for (u, y), (v, h) in zip(profile, profile[1:]):
        steps = ceil(max((h-y)/(MAX_COURSE-thickness), (v-u)*longest/(.5*MAX_STRETCHER-thickness)))
        for i in range(steps):
            beds.append((u+(v-u)*i/steps, y+(h-y)*i/steps))
    beds.append(profile[-1])
    for course, (lower, upper) in enumerate(zip(beds, beds[1:])):
        for axis, (run, span) in enumerate(((half_width, depth), (depth, half_width))):
            # Across the cell from boundary arch to diagonal. Allow for
            # the diagonal's advance when sizing the last stretcher.
            advance = (upper[0]-lower[0])*span + thickness
            count = max(1, ceil(lower[0]*span/max(.5*MAX_STRETCHER, MAX_STRETCHER-advance)))
            for side in (-1, 1):
                for end in (-1, 1):
                    for j in range(count):
                        vertices = []
                        for outer in (0, 1):
                            for (u, y), k in ((lower,j), (lower,j+1), (upper,j+1), (upper,j)):
                                f = u - outer*min(.45*u, thickness/longest)*(1-u)
                                a, b = run*(1-f), span*(1-f*k/count)
                                x, z = (a,b) if axis == 0 else (b,a)
                                vertices.append((side*x, y+outer*thickness, (z0+z1)/2+end*z))
                        # First course tapers to a triangular prism at the spring.
                        if course == 0:
                            vertices = [vertices[i] for i in (0,2,3,4,6,7)]
                        n = len(vertices)//2
                        faces = []
                        for i in range(1,n-1):
                            faces.extend(((0,i,i+1), (n,n+i+1,n+i)))
                        for i in range(n):
                            k = (i+1)%n
                            faces.extend(((i,i+n,k+n), (i,k+n,k)))
                        if side*end*(-1 if axis else 1) > 0:
                            faces = [face[::-1] for face in faces]
                        if course == 0:
                            # A single folded springer straddles the groin. Remove
                            # the internal diagonal bed before joining its wings.
                            faces = [f for f in faces if 2 in f or 5 in f]
                            if axis == 0:
                                springers[side, end] = vertices, faces
                                continue
                            wing, first = springers[side, end]
                            wing.extend((vertices[2], vertices[5]))
                            remap = (0,1,6,3,4,7)
                            faces = first + [tuple(remap[i] for i in f) for f in faces]
                            vertices = wing
                        yield course, trimesh.Trimesh(vertices, faces, process=False)
