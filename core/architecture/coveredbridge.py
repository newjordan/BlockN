"""New England covered bridge with Town's crossed plank lattice truss."""
import math
import sys
from collections import Counter

from core.architectural_geometry import extrude_profile
from .historic import Composer, number
from .schema import ArchitectInfo
from .sonnet import form, roll

ARCHITECT = ArchitectInfo('coveredbridge', '1.0.0', 'Town Lattice Covered Bridge Architect')
PRODUCT = STYLE = 'town-lattice-covered-bridge'
SIZE = {'width': (4.8, 7), 'height': (5.4, 7.4), 'depth': (12, 45)}
VARIANTS = ('barn-red', 'weathered-pine')
KINDS = dict(abutment='foundation', sill='beam', floorbeam='beam', deck='floor', chord='beam',
             lattice='beam', portal='column', siding='wall', tie='beam', rafter='beam', shingle='roof')
DEFAULT_SUBSTANCE = 'softwood'
SUBSTANCES = {'abutment': 'granite', 'shingle': 'cedar'}
FORMS = {PRODUCT: form(PRODUCT, 'A roofed crossing carried between two crossed-plank trusses.',
                       (5.8, 6.2, 24), VARIANTS, KINDS, lines={}, size=SIZE)}


class Bridge(Composer):
    module = sys.modules[__name__]
    SIZE = (4.8, 45)
    floor = .68

    def layout(self):
        w, h, d = [number(value, key, *SIZE[key]) for key, value in zip(SIZE, (self.w, self.h, self.d))]
        x, end = w/2-.37, d/2-.42
        rise = min(h-4.35, w*.30*self.vary('roof_rise', .09))
        top = h-rise-.33
        count = math.ceil(2*end/(.94*self.vary('lattice_pitch', .10)))
        return x, end, top, rise, count

    def lattice(self):
        _, end, top, _, count = self.layout()
        low = .34
        pitch = 2*end/count
        # Each sloping plank crosses three modules in the full-height lattice.
        # At the portals the same grid terminates against solid end posts.
        for direction in (-1, 1):
            for i in range(-2, count):
                a = -end+i*pitch
                lo, hi = max(-end, a), min(end, a+3*pitch)
                ya = low+(top-low)*(lo-a)/(3*pitch)
                yb = low+(top-low)*(hi-a)/(3*pitch)
                polygon = [(direction*lo, ya-.075), (direction*hi, yb-.075),
                           (direction*hi, yb+.075), (direction*lo, ya+.075)]
                yield direction, i, polygon

    def compose(self):
        x, end, top, rise, count = self.layout()
        eave = self.h-rise
        paint = (133, 58, 45, 255) if self.variant == 'barn-red' else (136, 123, 103, 255)
        self.PALETTE = dict(siding=paint, portal=(205, 192, 167, 255),
                            abutment=(121, 121, 113, 255), shingle=(91, 83, 74, 255),
                            beam=(106, 77, 54, 255), deck=(145, 118, 85, 255))
        step = 2*end/count
        stops = [-end+i*step for i in range(count+1)]
        for sign in (-1, 1):
            a, b = sorted((sign*(end-1.25), sign*end))
            self.ashlar('abutment', (0, .13, (a+b)/2), (2*x+.36, .26, b-a), axis='x')
            self.member('sill', -x-.14, x+.14, .26, .38, a, b)
        for z in stops:
            self.member('floorbeam', -x-.13, x+.13, .32, .57,
                        max(-end, z-.105), min(end, z+.105))
        for a, b in zip(stops, stops[1:]):
            n = math.ceil(2*x/.26)
            for j in range(n):
                self.member('deck', -x+2*x*j/n, -x+2*x*(j+1)/n, .57, self.floor, a, b)
        for side in (-1, 1):
            xx = side*x
            for z in (-end+.115, end-.115):
                self.member('portal', xx-.135, xx+.135, .26, eave, z-.115, z+.115)
            for level, y in enumerate((.34, top)):
                segments = math.ceil(2*end/5.6)
                for j in range(segments):
                    z = -end+j*2*end/segments
                    self.member('chord', xx-.12, xx+.12, y-.11, y+.11,
                                z, z+2*end/segments, side=side, level=level)
            for direction, i, polygon in self.lattice():
                # Crossed planks occupy adjacent layers and meet face to face.
                mesh = extrude_profile(polygon, .067)
                mesh.apply_transform([[0, 0, -1, xx+direction*.0335], [0, 1, 0, 0],
                                      [1, 0, 0, 0], [0, 0, 0, 1]])
                self.mesh('lattice', mesh, side=side, direction=direction, index=i)
            # Vertical siding leaves a continuous ventilation strip at the eaves.
            boards = math.ceil(2*end/.25)
            for j in range(boards):
                a, b = sorted((xx+side*.105, xx+side*.153))
                self.member('siding', a, b, .31, top-.46,
                            -end+j*2*end/boards, -end+(j+1)*2*end/boards)
        # Boarded gables shelter the open portals; the opening remains below the ties.
        boards = math.ceil(x/.24)
        for side in (-1, 1):
            z = side*end
            for j in range(-boards, boards):
                a, b = j*x/boards, (j+1)*x/boards
                def gable_top(at):
                    return self.h-rise*abs(at)/(self.w/2)-.18
                mesh = extrude_profile([(a, eave-.17), (b, eave-.17),
                                        (b, gable_top(b)), (a, gable_top(a))], .05)
                mesh.apply_translation((0, 0, z))
                self.mesh('siding', mesh)
        for z in stops:
            self.member('tie', -x-.12, x+.12, top-.08, eave-.08,
                        max(-end, z-.10), min(end, z+.10))
        for side in (-1, 1):
            self.roof_plane('shingle', [(0, self.h, -self.d/2), (side*self.w/2, eave, -self.d/2),
                                        (side*self.w/2, eave, self.d/2), (0, self.h, self.d/2)],
                            rafter='rafter', thickness=.065, piece=1.5, spacing=.65)
        return self.document({'lattice_modules': count, 'lattice_pitch': step,
                              'clear_deck_width': 2*(x-.135), 'roof_rise': rise})


def build_document(request):
    return Bridge(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    bridge = Bridge(document.request)
    x, _, top, _, _ = bridge.layout()
    def key(side, direction, index, position):
        return side, direction, index, tuple(round(v, 6) for v in position)

    expected = Counter(key(side, direction, i, (side*x+direction*.0335, (min(y)+max(y))/2, (min(z)+max(z))/2))
                       for direction, i, polygon in bridge.lattice() for z, y in [zip(*polygon)]
                       for side in (-1, 1))
    planks = [p for p in document.placements if p.role == 'lattice']
    actual = Counter(key(*(p.parameters.get(k) for k in ('side', 'direction', 'index')),
                         p.position) for p in planks)
    yield ('crossed_lattice', expected == actual, 'Both trusses have a complete crossed plank grid.',
           'A truss has missing or displaced lattice planks.', [p.id for p in planks])
    blockers = [p.id for p in document.placements if
                abs(p.position[0])-p.dimensions[0]/2 < x-.14 and
                p.position[1]+p.dimensions[1]/2 > bridge.floor+1e-6 and
                p.position[1]-p.dimensions[1]/2 < top-.10]
    yield ('clear_crossing', not blockers, 'Both portals open onto the clear crossing.',
           'A member obstructs the crossing.', blockers)
