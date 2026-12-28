"""An Italian Romanesque wheel-window gable with open radial lights."""
from collections import Counter
from math import ceil, cos, pi, sin
import sys

from .historic import Composer, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('wheelwindow', '1.0.0', 'Romanesque Wheel Window Architect')
PRODUCT = STYLE = 'romanesque-wheel-window-gable'
SIZE = {'width': (4, 8), 'height': (5, 9), 'depth': (.48, .85)}
VARIANTS = ('ivory-limestone', 'rose-sandstone')
KINDS = dict(plinth='wall', wall='wall', skewback='wall', ring='wall',
             hub='wall', spoke='wall', gable='wall', coping='wall')
FORMS = {PRODUCT: form(PRODUCT, 'Coursed church gable with a stone wheel and open radial lights.',
                       (6, 7, .64), VARIANTS, KINDS, size=SIZE,
                       lines={'wheel-rhythm': ('eight-lights', 'twelve-lights')})}


class WheelWindow(Composer):
    module = sys.modules[__name__]
    SIZE = (.48, 9)

    def layout(self):
        for name, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, name, *SIZE[name])
        n = 8 if verse(self.request)['wheel-rhythm'] == 'eight-lights' else 12
        radius = (1.02 + .08*(self.w-4))*self.vary('wheel-radius', .07)
        rise = min(.29*self.w, .26*self.h)
        eaves = self.h-rise
        radius = min(radius, (eaves-1.10)/2)
        return n, radius, eaves-radius-.38, eaves

    def substance(self, role, kind):
        return 'sandstone' if self.variant == VARIANTS[1] else 'limestone'

    def compose(self):
        n, radius, cy, eaves = self.layout()
        outer = radius+.22
        # Segment joints align with the spokes and the square's corner rays.
        segments = n*4
        half, skin = self.w/2, self.d-.12
        warm = self.variant == VARIANTS[1]
        self.PALETTE = dict.fromkeys(KINDS, (174, 117, 99, 255) if warm else (196, 183, 156, 255))
        self.PALETTE.update(dict.fromkeys(('ring', 'hub', 'spoke', 'coping'),
                                         (216, 159, 129, 255) if warm else (232, 219, 190, 255)))

        def masonry(role, x0, x1, y0, y1, depth=skin):
            self.ashlar(role, ((x0+x1)/2, (y0+y1)/2, 0), (x1-x0, y1-y0, depth), axis='x')

        def stone(role, points, depth=skin, **tags):
            self.mesh(role, oriented_profile(points, depth, 'x', 0, 0), **tags)

        def point(r, a):
            return r*cos(a), cy+r*sin(a)

        masonry('plinth', -half, half, 0, .30, self.d)
        masonry('wall', -half, half, .30, cy-outer)
        masonry('wall', -half, -outer, cy-outer, cy+outer)
        masonry('wall', outer, half, cy-outer, cy+outer)
        masonry('wall', -half, half, cy+outer, eaves)
        for i in range(segments):
            a, b = (2*pi*j/segments for j in (i, i+1))
            def square(t):
                return point(outer/max(abs(cos(t)), abs(sin(t))), t)
            stone('ring', [point(radius,a), point(outer,a), point(outer,b), point(radius,b)], segment=i)
            # At the middle of each face the ring touches the square: use
            # a triangular cut stone there rather than a degenerate quad.
            infill = ([point(outer,a)] + ([square(a)] if i % (segments//4) else [])
                      + ([square(b)] if (i+1) % (segments//4) else []) + [point(outer,b)])
            stone('skewback', infill)
        hub = .22
        stone('hub', [point(hub, 2*pi*i/segments) for i in range(segments)], skin-.10)
        for i in range(n):
            a = 2*pi*i/n
            # Taper the spoke toward the hub; overlap the ring at its shoe.
            def end(r, t):
                return r*cos(a)-t*sin(a), cy+r*sin(a)+t*cos(a)
            stone('spoke', [end(hub-.02,-.045), end(radius+.025,-.075),
                            end(radius+.025,.075), end(hub-.02,.045)], skin-.14, spoke=i)

        # Horizontal courses stop at the rake. The two inclined coping
        # runs are cut into stones and meet at a mitred ridge joint.
        rise = self.h-eaves
        rows = ceil((rise-.16)/.26)
        for row in range(rows):
            y0, y1 = (eaves+(rise-.16)*j/rows for j in (row, row+1))
            x0 = half*(1-row/rows)
            x1 = half*(1-(row+1)/rows)
            count = ceil(2*x0/.54)
            for j in range(count):
                a, b = (2*k/count-1 for k in (j, j+1))
                top = [(0, y1)] if row == rows-1 else [(b*x1, y1), (a*x1, y1)]
                stone('gable', [(a*x0,y0), (b*x0,y0), *top])
        count = ceil(half/.62)
        for side in (-1, 1):
            for j in range(count):
                a, b = j/count, (j+1)/count
                stone('coping', [(side*half*a, eaves+(rise-.16)*(1-a)),
                                 (side*half*b, eaves+(rise-.16)*(1-b)),
                                 (side*half*b, eaves+rise*(1-b)+.16*b),
                                 (side*half*a, eaves+rise*(1-a)+.16*a)], self.d)
        return self.document({'lights': n, 'wheel_radius': radius, 'wheel_center_height': cy})


def build_document(request):
    return WheelWindow(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def substances_for(form):
    return {'limestone', 'sandstone'}


def _occludes(p, x, y):
    """Does the member's projected geometry cover the through-light ray?"""
    u, v = ((q-c)/d for q, c, d in zip((x,y), p.position[:2], p.dimensions[:2]))
    if max(abs(u), abs(v)) > .5:
        return False
    if 'vertices' not in p.parameters:
        return True
    vertices = p.parameters['vertices']
    for face in p.parameters['faces']:
        a, b, c = (vertices[i] for i in face)
        area = (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
        if abs(area) < 1e-10:
            continue
        edges = [(q[0]-s[0])*(v-s[1])-(q[1]-s[1])*(u-s[0]) for s,q in ((a,b),(b,c),(c,a))]
        if all(edge/area >= -1e-8 for edge in edges):
            return True
    return False


def rule_checks(document, form):
    n, radius, cy, _ = WheelWindow(document.request).layout()
    for role, tag, count in (('spoke', 'spoke', n), ('ring', 'segment', n*4)):
        members = [p for p in document.placements if p.role == role]
        complete = Counter(p.parameters.get(tag) for p in members) == Counter(range(count))
        yield ('complete_'+role, complete, 'The wheel member set is complete.',
               'A wheel member is missing or duplicated.', [p.id for p in members])
    rays = [(radius*.7*cos(a), cy+radius*.7*sin(a))
            for a in (2*pi*(i+.5)/n for i in range(n))]
    blocked = [p.id for p in document.placements if any(_occludes(p, x, y) for x,y in rays)]
    yield ('open_lights', not blocked, 'Each light has an open sightline.',
           'A member blocks a light sightline.', blocked)
