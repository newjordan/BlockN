"""Valais bisse: an open wooden irrigation flume on braced trestles."""
from collections import Counter
from math import ceil
import sys

from .historic import Composer, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('bisse', '1.0.0', 'Valais Timber Bisse Architect')
PRODUCT = STYLE = 'valais-timber-bisse'
SIZE = dict(width=(1.5, 2.8), height=(1.8, 5.), depth=(5., 22.))
VARIANTS = ('silver-timber-and-granite', 'warm-timber-and-sandstone')
PROFILES = ('knee-braced', 'raking-struts')
KINDS = dict(foot='wall', post='beam', cap='beam', sill='beam', transverse='beam',
             longitudinal='beam', invert='floor', cheek='beam', cleat='beam')
DEFAULT_SUBSTANCE = 'softwood'
FORMS = {PRODUCT: form(PRODUCT, 'Open timber irrigation channel with a continuous downhill invert.',
                       (2.2, 3.8, 14.), VARIANTS, KINDS, size=SIZE,
                       lines={'bracing': PROFILES})}


class Bisse(Composer):
    module = sys.modules[__name__]
    SIZE = (1.5, 22.)

    def substance(self, role, kind):
        if role == 'foot':
            return 'granite' if self.variant == VARIANTS[0] else 'sandstone'
        return super().substance(role, kind)

    def compose(self):
        w, h, d = (number(v, k, *SIZE[k]) for k, v in zip(SIZE, (self.w, self.h, self.d)))
        profile = verse(self.request)['bracing']
        silver = self.variant == VARIANTS[0]
        timber = (128, 119, 105, 255) if silver else (142, 94, 56, 255)
        stone = (131, 135, 134, 255) if silver else (158, 140, 111, 255)
        wet = (89, 81, 69, 255) if silver else (105, 68, 43, 255)
        self.PALETTE = dict.fromkeys(KINDS, timber)
        self.PALETTE.update(foot=stone, invert=wet, cheek=wet)
        grade = .012 * self.vary('invert-grade', .24)
        count = ceil((d-.48)/(2.6*self.vary('trestle-spacing', .12)))
        seats = [-d/2+.24+(d-.48)*i/count for i in range(count+1)]
        xpost = w/2-.24
        inner = w*.24
        outer = inner+.085

        def rim(z):
            return h-grade*(z+d/2)

        def pitched(role, x0, x1, a, b, bottom, top, **params):
            self.mesh(role, oriented_profile([(a, rim(a)+bottom), (b, rim(b)+bottom),
                                             (b, rim(b)+top), (a, rim(a)+top)],
                                            x1-x0, 'z', 0, (x0+x1)/2), **params)

        for i, z in enumerate(seats):
            y = rim(z)-.41
            for side in (-1, 1):
                x = side*xpost
                self.member('foot', x-.24, x+.24, 0, .23, z-.24, z+.24, bent=i, side=side)
                self.member('post', x-.10, x+.10, .23, y-.16, z-.09, z+.09, bent=i, side=side)
                low = y-.62 if profile == 'knee-braced' else .48
                high = y-.14
                # Braces meet beneath the cap, clear of the waterway.
                a, b = x, side*xpost*.23
                poly = [(a, low-.06), (b, high-.12), (b, high), (a, low+.06)]
                self.mesh('transverse', oriented_profile(poly, .115, 'x', 0, z), bent=i, side=side)
            self.member('sill', -xpost-.10, xpost+.10, .23, .39, z-.11, z+.11, bent=i)
            pitched('cap', -xpost-.13, xpost+.13, z-.10, z+.10, -.57, -.41, bent=i)
            for side in (-1, 1):
                # Exterior seam cleats clamp the cheeks without capping the trough.
                x0, x1 = sorted((side*outer, side*(outer+.045)))
                pitched('cleat', x0, x1, z-.075, z+.075, -.41, -.045, bent=i, side=side)

        for i, (a, b) in enumerate(zip(seats, seats[1:])):
            start = -d/2 if i == 0 else a
            end = d/2 if i == count-1 else b
            pitched('invert', -outer, outer, start, end, -.41, -.32, bay=i)
            for side in (-1, 1):
                x0, x1 = sorted((side*inner, side*outer))
                pitched('cheek', x0, x1, start, end, -.32, 0, bay=i, side=side)
                z0, z1 = (a, b) if i % 2 == 0 else (b, a)
                low, high = rim(z0)-1.14, rim(z1)-.60
                poly = [(z0, low-.065), (z1, high-.065), (z1, high+.065), (z0, low+.065)]
                self.mesh('longitudinal', oriented_profile(poly, .12, 'z', 0, side*xpost),
                          bay=i, side=side)
        return self.document(dict(bracing=profile, bays=count, invert_grade=grade,
                                  clear_waterway=2*inner, open_channel=True))


def build_document(request):
    return Bisse(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    expected = Bisse(document.request).compose().placements

    def signature(parts, roles):
        return Counter((p.role, p.position, p.dimensions,
                        tuple(tuple(v) for v in p.parameters.get('vertices', ())))
                       for p in parts if p.role in roles)

    channel = {'invert', 'cheek', 'cleat'}
    for code, roles in [('continuous_downhill_channel', channel),
                        ('complete_trestles', KINDS.keys()-channel)]:
        yield (code, signature(document.placements, roles) == signature(expected, roles),
               'All members occupy their designed seats.', 'A member is missing or misplaced.', [])
    unexpected = [p.id for p in document.placements if p.role not in KINDS]
    yield ('open_waterway', not unexpected, 'No additional members block the waterway.',
           'Unexpected members could block the waterway.', unexpected)
