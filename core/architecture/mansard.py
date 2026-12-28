"""French mansard townhouse: a shallow upper roof above a steep dormered skirt."""
from math import ceil
import sys

from .historic import Composer, _bond, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('mansard', '1.0.0', 'French Mansard Townhouse Architect')
PRODUCT = STYLE = 'french-mansard-townhouse'
SIZE = dict(width=(5., 9.), height=(7.2, 12.), depth=(6., 16.))
VARIANTS = ('limestone-and-slate', 'sandstone-and-zinc-grey-slate')
PROFILES = ('narrow-lucarnes', 'broad-lucarnes')
KINDS = dict(plinth='foundation', masonry='wall', cornice='beam', slate='roof',
             cheek='wall', trim='beam', glazing='window', cap='roof')
FORMS = {PRODUCT: form(PRODUCT, 'Coursed townhouse with a two-pitch mansard and fitted dormers.',
                       (7., 9., 10.), VARIANTS, KINDS, size=SIZE, lines={'dormers': PROFILES})}


class Townhouse(Composer):
    module = sys.modules[__name__]
    SIZE = (5., 16.)

    def substance(self, role, kind):
        stone = ('limestone', 'sandstone')[self.variant == VARIANTS[1]]
        return {'slate': 'slate', 'cap': 'slate', 'cheek': 'oak', 'glazing': 'window-glass'}.get(role, stone)

    def compose(self):
        for key, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, key, *SIZE[key])
        warm = self.variant == VARIANTS[1]
        stone = (184, 145, 103, 255) if warm else (212, 201, 179, 255)
        slate = (100, 111, 117) if warm else (63, 76, 96)
        self.PALETTE = dict.fromkeys(KINDS, stone)
        self.PALETTE.update(glazing=(44, 70, 83, 255), cheek=(112, 106, 95, 255), cap=slate+(255,))
        x, z = self.w/2, self.d/2
        eave = self.h - 3.05
        knee = x - min(1.03, .24*x)*self.vary('break-setback', .06)
        shoulder = self.h - .24*knee
        pitch = (shoulder-eave)/(x-knee)
        bays = ceil(self.d/3.05)
        bay = self.d/bays
        opening = .96 if verse(self.request)['dormers'] == PROFILES[0] else 1.35
        centers = [-z+(i+.5)*bay for i in range(bays)]
        # Dormer front and rear meet the lower pitch at the sill and cap respectively.
        front = x-.28/pitch
        back = x-2.03/pitch

        def section(role, points, a, b, axis='x', **tags):
            self.mesh(role, oriented_profile(points, b-a, axis, 0, (a+b)/2), **tags)

        def cover(a, b, c, d, ya, yb, axis, thickness=.045, **tags):
            section('slate', [(a, ya-thickness), (b, yb-thickness), (b, yb), (a, ya)],
                    c, d, axis, **tags)

        self.ashlar('plinth', (0, .16, 0), (self.w-.16, .32, self.d-.16))
        for sign in (-1, 1):
            # Long elevations have a regular order of lights directly below the lucarnes.
            lights = []
            levels = max(1, int((eave-.75)/2.5))
            for level in range(levels):
                sill = .85 + level*(eave-.65)/levels
                for i, c in enumerate(centers):
                    lights.append(dict(id=f'light-{level}-{i}', center=c, width=opening,
                                       sill=sill-.32, height=1.2))
                    self.member('glazing', sign*(x-.33), sign*(x-.29), sill, sill+1.2,
                                c-opening/2, c+opening/2)
            self.ashlar('masonry', (sign*(x-.28), (eave+.32)/2, 0),
                        (.40, eave-.32, self.d-.16), openings=lights, axis='z')
            door = [dict(id='entry', center=0, width=1.12, sill=0, height=2.16)] if sign == 1 else []
            self.ashlar('masonry', (0, (eave+.32)/2, sign*(z-.28)),
                        (self.w-.96, eave-.32, .40), openings=door, axis='x')
            for a, b in _bond(-z, z, ceil(2*z/.70), False):
                self.member('cornice', sign*(x-.53), sign*x, eave-.16, eave, a, b)
            for a, b in _bond(-x+.53, x-.53, ceil((2*x-1.06)/.70), False):
                self.member('cornice', a, b, eave-.16, eave, sign*(z-.41), sign*z)

            for i, c in enumerate(centers):
                a, b = c-opening/2-.12, c+opening/2+.12
                sill, top = eave+.28, eave+2.03
                for lo, hi in ((a, a+.12), (b-.12, b)):
                    section('cheek', [(sign*front, sill), (sign*back, top),
                                      (sign*front, top)], lo, hi, bay=i, side=sign)
                    self.member('trim', sign*(front-.08), sign*(front+.04), sill, top, lo, hi)
                self.member('trim', sign*(front-.12), sign*min(x, front+.09), sill, sill+.15, a, b)
                self.member('trim', sign*(front-.08), sign*min(x, front+.06), top-.17, top, a, b)
                self.member('glazing', sign*(front-.075), sign*(front-.04), sill+.15,
                            top-.17, a+.12, b-.12, bay=i, side=sign)
                self.member('trim', sign*(front-.07), sign*(front-.02), sill+.15,
                            top-.17, c-.027, c+.027)
                section('cap', [(sign*min(x, front+.10), top-.035), (sign*back, top-.035),
                                (sign*back, top+.055), (sign*min(x, front+.10), top+.055)],
                        a-.055, b+.055, bay=i, side=sign)

            row = 0
            for inner, outer, low, high, cut in (
                (0, knee, self.h, shoulder, False),
                (knee, back, shoulder, eave+2.03, False),
                (back, front, eave+2.03, eave+.28, True),
                (front, x, eave+.28, eave, False),
            ):
                spans = [(-z, z)]
                if cut:
                    half = opening/2+.12
                    spans = list(zip([-z]+[c+half for c in centers], [c-half for c in centers]+[z]))
                n = ceil(((outer-inner)**2+(high-low)**2)**.5/.28)
                for j in range(n):
                    a, b = inner+(outer-inner)*j/n, inner+(outer-inner)*(j+1)/n
                    ya, yb = low+(high-low)*j/n, low+(high-low)*(j+1)/n
                    for start, end in spans:
                        for k, (c, d) in enumerate(_bond(start, end, ceil((end-start)/.34), row%2)):
                            shade = (row*13+k*7)%13-6
                            self.PALETTE['slate'] = tuple(v+shade for v in slate)+(255,)
                            cover(sign*a, sign*b, c, d-.002 if d < end else d, ya, yb, 'x',
                                  row=row, side=sign, cut=cut)
                    row += 1
            # Fit each vertical end board to the roof line at the verge.
            def lower_height(u):
                if u <= knee:
                    return self.h-.24*u-.06
                return eave+pitch*(x-u)-.06

            for end in (-1, 1):
                for start, stop in ((0, knee), (knee, x-.09)):
                    for a, b in _bond(start, stop, ceil((stop-start)/.21), False):
                        section('cheek', [(sign*a, eave), (sign*b, eave),
                                          (sign*b, lower_height(b)), (sign*a, lower_height(a))],
                                end*(z-.28)-.07, end*(z-.28)+.07)
        return self.document(dict(bays=bays, eave=eave, shoulder=shoulder, lower_pitch=pitch,
                                  upper_pitch=.24, dormer_width=opening))


def build_document(request):
    return Townhouse(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def substances_for(form):
    return {'limestone', 'sandstone', 'slate', 'oak', 'window-glass'}


def rule_checks(document, form):
    expected = {p.id: p for p in build_document(document.request).placements}
    actual = {p.id: p for p in document.placements}
    bad = sorted(k for k in expected.keys() | actual.keys() if expected.get(k) != actual.get(k))
    yield ('mansard_members', not bad and len(actual) == len(document.placements),
           'Mansard slopes and dormer openings match their fitted bays.',
           'A townhouse member is missing, duplicated or altered.', bad)
