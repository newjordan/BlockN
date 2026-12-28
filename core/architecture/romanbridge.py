"""Roman road bridge: full-depth masonry barrels, cutwaters and a paved deck."""
import math
import sys
from collections import Counter

from .historic import Composer, _bond, hull, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll

ARCHITECT = ArchitectInfo('romanbridge', '1.0.0', 'Roman Stone Road Bridge Architect')
PRODUCT = STYLE = 'roman-stone-road-bridge'
SIZE = {'width': (5, 9), 'height': (6, 11), 'depth': (17, 66)}
VARIANTS = ('limestone-and-basalt', 'sandstone-and-granite')
KINDS = dict(pier='foundation', cutwater='foundation', barrel='wall', fill='wall',
             pavement='floor', parapet='wall')
DEFAULT_SUBSTANCE = 'limestone'
FORMS = {PRODUCT: form(PRODUCT, 'Roman road bridge with semicircular barrels and pointed cutwaters.',
                      (6.5, 8, 32), VARIANTS, KINDS, lines={}, size=SIZE)}


class Bridge(Composer):
    module = sys.modules[__name__]
    SIZE = (5, 66)

    def layout(self):
        for name, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, name, *SIZE[name])
        bays = math.ceil((self.d - 1.4) / (6.2 * self.vary('pier-spacing', .08)))
        pitch = (self.d - 1.4) / bays
        radius = pitch / 2 - .7
        spring = self.h - 1.28 - radius - .38
        return bays, pitch, radius, spring

    def substance(self, role, kind):
        road = role == 'pavement'
        if self.variant == VARIANTS[0]:
            return 'basalt' if road else 'limestone'
        return 'granite' if road else 'sandstone'

    def compose(self):
        bays, pitch, radius, spring = self.layout()
        outer = radius + .38
        body = self.w - 1.4
        deck = self.h - .92
        start = -self.d / 2 + .7
        stone = (205, 184, 152, 255) if self.variant == VARIANTS[0] else (178, 128, 92, 255)
        self.PALETTE = dict.fromkeys(KINDS, stone)
        self.PALETTE['pavement'] = (83, 81, 78, 255)
        for i in range(bays + 1):
            z = start + i * pitch
            self.ashlar('pier', (0, spring / 2, z), (body, spring, 1.4), pier=i)
            if 0 < i < bays:
                # Pointed noses on both flow faces, with a sloped cap at the spring line.
                courses = math.ceil(spring / .38)
                for side in (-1, 1):
                    for j in range(courses):
                        points = []
                        for k in (j, j + 1):
                            y = spring * k / courses
                            projection = .7 if k < courses else .15
                            points.extend([(side * body/2, y, z-.7), (side * body/2, y, z+.7),
                                           (side * (body/2 + projection), y, z)])
                        self.mesh('cutwater', hull(points), pier=i, side=side, course=j)
        count = math.ceil(math.pi * outer / .43) | 1
        wythe_count = math.ceil(body / .95)
        for bay in range(bays):
            z = start + (bay + .5) * pitch
            for i in range(count):
                angles = [math.pi * j / count for j in (i, i+.5, i+1)]
                def edge(r):
                    return [(r*math.cos(a), spring + r*math.sin(a)) for a in angles]
                rim = edge(outer)
                left, right = rim[-1][0], rim[0][0]
                for wythe, (a, b) in enumerate(_bond(-body/2, body/2, wythe_count, i % 2)):
                    self.mesh('barrel', oriented_profile(rim + edge(radius)[::-1], b-a, 'z', z, (a+b)/2),
                              bay=bay, stone=i, wythe=wythe, unit='voussoir')
                    self.mesh('fill', oriented_profile(rim + [(left, deck-.15), (right, deck-.15)],
                                                      b-a, 'z', z, (a+b)/2), bay=bay)
        for side in (-1, 1):
            z = side * (self.d/2 - .16)
            self.ashlar('fill', (0, (spring + deck-.15)/2, z),
                        (body, deck-.15-spring, .32), axis='x', end=side)
        self.slab('pavement', -body/2, body/2, -self.d/2, self.d/2, deck-.15, deck, module=.75)
        for side in (-1, 1):
            self.ashlar('parapet', (side*(body/2-.18), (deck+self.h)/2, 0),
                        (.36, self.h-deck, self.d), axis='z', side=side)
        return self.document({'bays': bays, 'clear_span': 2*radius, 'spring_height': spring})


def substances_for(form):
    return {'limestone', 'basalt', 'sandstone', 'granite'}


def build_document(request):
    return Bridge(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    bridge = Bridge(document.request)
    bays, pitch, radius, spring = bridge.layout()
    count = math.ceil(math.pi * (radius + .38) / .43) | 1
    barrels = [p for p in document.placements if p.role == 'barrel']
    wythes = math.ceil((bridge.w - 1.4) / .95)
    actual = Counter((p.parameters.get('bay'), p.parameters.get('stone'),
                      p.parameters.get('wythe')) for p in barrels)
    expected = Counter((bay, stone, wythe) for bay in range(bays) for stone in range(count)
                       for wythe in range(wythes + stone % 2))
    yield ('complete_barrels', actual == expected, 'Each barrel has all its voussoirs.',
           'Missing or duplicate barrel stone.', [p.id for p in barrels])
    centers = [-bridge.d/2 + .7 + (i+.5)*pitch for i in range(bays)]
    blocked = [p.id for p in document.placements
               if p.position[1] - p.dimensions[1]/2 < spring - 1e-6
               and abs(p.position[0]) - p.dimensions[0]/2 < bridge.w/2
               and any(abs(p.position[2]-z) - p.dimensions[2]/2 < radius - 1e-6 for z in centers)]
    yield ('clear_waterways', not blocked, 'Every opening is clear below the spring line.',
           'A member intrudes into a waterway.', blocked)
