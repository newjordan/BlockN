"""Roman masonry drain section with a channel invert and bonded barrel vault."""
from collections import Counter
from math import ceil, cos, pi, sin
import sys

from .historic import Composer, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll
from .wheelwindow import _occludes

ARCHITECT = ArchitectInfo('cloaca', '1.0.0', 'Roman Barrel-Vaulted Drain Architect')
PRODUCT = STYLE = 'roman-barrel-vaulted-drain'
SIZE = {'width': (1.8, 3.2), 'height': (2.4, 4), 'depth': (3, 16)}
VARIANTS = ('tuff-and-basalt', 'limestone-and-brick')
KINDS = dict(invert='floor', abutment='wall', voussoir='wall')
FORMS = {PRODUCT: form(PRODUCT, 'Open section through a Roman drain with a dished invert and bonded barrel.',
                       (2.6, 3, 8), VARIANTS, KINDS, lines={}, size=SIZE)}
RING = .27
INVERT_EDGE = .34


class Cloaca(Composer):
    module = sys.modules[__name__]
    SIZE = (1.8, 16)

    def layout(self):
        for key, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, key, *SIZE[key])
        outer = self.w/2
        wedges = ceil(pi*outer/.29) | 1  # one stone straddles the crown
        spans = ceil(self.d/(.66*self.vary('vault-bed', .13)))
        return outer, self.h-outer, wedges, spans

    def substance(self, role, kind):
        if self.variant == VARIANTS[1]:
            return 'fired-clay-brick' if role == 'invert' else 'limestone'
        return 'basalt' if role == 'invert' else 'tuff'

    def compose(self):
        outer, spring, wedges, spans = self.layout()
        inner = outer-RING
        warm = self.variant == VARIANTS[0]
        self.PALETTE = dict(invert=(84, 84, 81, 255) if warm else (157, 89, 65, 255),
                            abutment=(166, 145, 113, 255) if warm else (191, 182, 158, 255),
                            voussoir=(186, 166, 132, 255) if warm else (210, 201, 177, 255))
        edge = self.d/2
        pitch = self.d/spans

        def lay(role, polygon, a, b, **tags):
            self.mesh(role, oriented_profile(polygon, b-a, 'x', 0, (a+b)/2), **tags)

        # A shallow V drains toward the middle; the outer bearings remain level.
        for side in (-1, 1):
            profile = [(0, 0), (side*outer, 0), (side*outer, INVERT_EDGE),
                       (side*inner, INVERT_EDGE), (0, .19)]
            for i in range(spans):
                lay('invert', profile, -edge+i*pitch, -edge+(i+1)*pitch, side=side, course=i)
            self.ashlar('abutment', (side*(outer-RING/2), (spring+INVERT_EDGE)/2, 0),
                        (RING, spring-INVERT_EDGE, self.d), axis='z')

        for i in range(wedges):
            a, b = pi*i/wedges, pi*(i+1)/wedges
            angles = (a, (a+b)/2, b)
            polygon = [(r*cos(t), spring+r*sin(t)) for r, arc in
                       ((outer, angles), (inner, angles[::-1])) for t in arc]
            # Adjacent angular lanes break their longitudinal joints by half a bed.
            divisions = [0, *(k+.5 for k in range(spans)), spans] if i % 2 else range(spans+1)
            for j, (u, v) in enumerate(zip(divisions, divisions[1:])):
                lay('voussoir', polygon, -edge+u*pitch, -edge+v*pitch, lane=i, bed=j,
                    keystone=i == wedges//2, construction='staggered barrel vault')
        return self.document({'vault_lanes': wedges, 'vault_beds': spans,
                              'spring_height': spring, 'clear_span': 2*inner})


def substances_for(form):
    return {'tuff', 'basalt', 'limestone', 'fired-clay-brick'}


def build_document(request):
    return Cloaca(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    arch = Cloaca(document.request)
    outer, spring, wedges, spans = arch.layout()
    stones = [p for p in document.placements if p.role == 'voussoir']
    actual = Counter((p.parameters.get('lane'), p.parameters.get('bed')) for p in stones)
    expected = Counter((i, j) for i in range(wedges) for j in range(spans+i%2))
    yield ('complete_barrel_bond', actual == expected, 'All vault beds have their wedge stones.',
           'A wedge stone is missing or duplicated.', [p.id for p in stones])
    inner = outer-RING
    rays = [(0, .27), (-.65*inner, .34), (.65*inner, .34), (0, spring+.78*inner)]
    blocked = [p.id for p in document.placements if any(_occludes(p, x, y) for x, y in rays)]
    yield ('clear_drain_bore', not blocked, 'Invert and crown sightlines remain open.',
           'A member blocks a sightline through the drain.', blocked)
