"""Roman-inspired river landing: a recessed stair between ashlar quay wings."""
from math import ceil
import sys

from .historic import Composer, _bond, number
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('quay', '1.0.0', 'Roman River Quay Architect')
PRODUCT = STYLE = 'roman-recessed-quay-stair'
SIZE = dict(width=(5., 10.), height=(1.6, 2.6), depth=(8., 12.))
VARIANTS = ('limestone-and-basalt', 'tuff-and-travertine')
PROFILES = ('narrow-landing', 'broad-landing')
KINDS = dict(ashlar='foundation', tread='floor', paving='floor', coping='floor', mooring='pillar')
FORMS = {PRODUCT: form(PRODUCT, 'Coursed river quay with a recessed stair and a lower mooring landing.',
                       (7.4, 2.2, 9.5), VARIANTS, KINDS, size=SIZE,
                       lines={'landing-profile': PROFILES})}
LOW, GOING, CAP = .24, .34, .10


class Quay(Composer):
    module = sys.modules[__name__]
    SIZE = (1.6, 12.)

    def substance(self, role, kind):
        pale = self.variant == VARIANTS[0]
        if role == 'ashlar':
            return 'limestone' if pale else 'tuff'
        if role == 'paving' and pale:
            return 'basalt'
        return 'limestone' if pale else 'travertine'

    def compose(self):
        for axis, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, axis, *SIZE[axis])
        pale = self.variant == VARIANTS[0]
        cut = (198, 185, 157, 255) if pale else (222, 199, 163, 255)
        wall = (160, 149, 125) if pale else (142, 112, 89)
        self.PALETTE = dict.fromkeys(KINDS, cut)
        if pale:
            self.PALETTE['paving'] = (80, 82, 80, 255)
        half = (.95 if verse(self.request)['landing-profile'] == PROFILES[0] else 1.48)
        half *= self.vary('stair-gauge', .06)
        x, z = self.w/2, self.d/2
        foot = -z+1.38
        n = ceil((self.h-LOW)/.175)
        rise = (self.h-LOW)/n
        top = foot+(n-1)*GOING

        def slab(role, a, b, y0, y1, c, d, index=0):
            for j, (za, zb) in enumerate(_bond(c, d, ceil((d-c)/.69), False)):
                for k, (xa, xb) in enumerate(_bond(a, b, ceil((b-a)/.62), (j+index)%2)):
                    if role == 'ashlar':
                        shade = (index*7+j*3+k*11)%19-9
                        self.PALETTE[role] = tuple(v+shade for v in wall)+(255,)
                    self.member(role, xa, xb, y0, y1, za, zb, course=index)

        slab('ashlar', -x, x, 0, LOW-CAP, -z, z)
        slab('paving', -x, x, LOW-CAP, LOW, -z, foot)
        slab('ashlar', -x, x, LOW-CAP, LOW, foot, z)
        for a, b in ((-x, -half), (half, x)):
            courses = ceil((self.h-LOW-CAP)/.28)
            for i in range(courses):
                step = (self.h-LOW-CAP)/courses
                slab('ashlar', a, b, LOW+i*step, LOW+(i+1)*step, foot, z, i)
            slab('coping', a, b, self.h-CAP, self.h, foot, z)
            u = (a+b)/2
            self.member('mooring', u-.18, u+.18, LOW, LOW+.42, foot-.80, foot-.44)
        for i in range(n):
            y, front = LOW+(i+1)*rise, foot+i*GOING
            end = front+GOING if i+1 < n else z
            slab('ashlar', -half, half, y-rise, y-CAP, front, z, i)
            # Continue the bed behind the dressed exposed tread without a void.
            if i+1 < n:
                slab('ashlar', -half, half, y-CAP, y, end, z, i)
            slab('tread' if i+1 < n else 'paving', -half, half, y-CAP, y, front, end, i)
        return self.document(dict(stair_width=2*half, risers=n, rise=rise, going=GOING,
                                  lower_landing=LOW, stair_foot=foot, stair_head=top))


def build_document(request):
    return Quay(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def substances_for(form):
    return {'limestone', 'basalt', 'tuff', 'travertine'}


def rule_checks(document, form):
    expected = {p.id: p for p in build_document(document.request).placements}
    actual = {p.id: p for p in document.placements}
    bad = sorted(k for k in expected.keys() | actual.keys() if expected.get(k) != actual.get(k))
    yield ('quay_continuous_landing_and_stair', not bad and len(actual) == len(document.placements),
           'The mooring landing, stair and retaining wings are intact.',
           'A quay member is missing, duplicated or altered.', bad)
