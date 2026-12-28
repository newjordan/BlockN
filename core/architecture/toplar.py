"""Slovenian toplar: two open hay-drying racks under a common gable."""
from math import ceil
import sys

from .historic import Composer, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('toplar', '1.0.0', 'Slovenian Double Hayrack Architect')
PRODUCT = STYLE = 'slovenian-toplar-hayrack'
SIZE = dict(width=(4., 6.5), height=(4.8, 7.), depth=(6., 20.))
VARIANTS = ('weathered-oak-and-clay', 'dark-oak-and-shingle')
PROFILES = ('close-rails', 'open-rails')
KINDS = dict(foot='foundation', post='column', tie='beam', brace='beam',
             purlin='beam', rail='beam', loft='floor', rafter='beam',
             covering='roof', ridge='roof')
FORMS = {PRODUCT: form(PRODUCT, 'Open-sided Slovenian double hayrack with a hay loft under a common gable.',
                       (5.2, 5.8, 11.), VARIANTS, KINDS, size=SIZE,
                       lines={'drying-pattern': PROFILES})}
DEFAULT_SUBSTANCE = 'oak'


class Toplar(Composer):
    module = sys.modules[__name__]
    SIZE = (4., 20.)
    TIMBER_KINDS = frozenset({'beam', 'column', 'floor'})

    def substance(self, role, kind):
        if role == 'foot':
            return 'limestone'
        if kind == 'roof' and self.variant == VARIANTS[0]:
            return 'clay-roof-tile'
        return DEFAULT_SUBSTANCE

    def compose(self):
        for name, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, name, *SIZE[name])
        clay = self.variant == VARIANTS[0]
        self.PALETTE = dict.fromkeys(KINDS, (119, 94, 68, 255) if clay else (82, 66, 53, 255))
        self.PALETTE.update(foot=(156, 151, 136, 255), rail=(151, 120, 85, 255) if clay
                            else (111, 88, 67, 255), roof=(157, 77, 54, 255) if clay
                            else (102, 96, 85, 255))
        x, z = self.w/2, self.d/2
        rack, end = x-.48, z-.42
        pitch = min(.79*self.vary('gable-pitch', .10), (self.h-3.18)/x)
        peak = self.h-.10
        seat = peak-pitch*rack-.24
        loft = seat-.20
        bays = ceil(2*end/(2.85*self.vary('bay-target', .07)))
        stations = [-end+2*end*i/bays for i in range(bays+1)]
        spacing = .30 if verse(self.request)['drying-pattern'] == PROFILES[0] else .43
        heights = [.64+i*spacing for i in range(1+int((loft-.48-.64)/spacing))]
        for i, v in enumerate(stations):
            self.member('tie', -rack-.12, rack+.12, loft-.20, loft, v-.11, v+.11, frame=i)
            self.member('post', -.09, .09, loft, peak-.34, v-.09, v+.09, frame=i)
            for sign in (-1, 1):
                u = sign*rack
                self.member('foot', u-.23, u+.23, 0, .24, v-.23, v+.23, frame=i, side=sign)
                self.member('post', u-.12, u+.12, .24, seat, v-.12, v+.12, frame=i, side=sign)
                brace = [(sign*a, y) for a, y in ((rack-.03, loft-.77), (rack-.03, loft-.59),
                                                  (rack-.69, loft-.08), (rack-.90, loft-.08))]
                self.mesh('brace', oriented_profile(brace, .13, 'x', 0, v), frame=i, side=sign)
        for i, (a, b) in enumerate(zip(stations, stations[1:])):
            for sign in (-1, 1):
                u = sign*rack
                self.member('purlin', u-.11, u+.11, seat-.04, seat+.12, a-.11, b+.11, bay=i, side=sign)
                for y in heights:
                    self.member('rail', u-.045, u+.045, y, y+.082, a+.075, b-.075, bay=i, side=sign)
            self.member('purlin', -.10, .10, peak-.36, peak-.12, a-.11, b+.11, bay=i)
            n = ceil(2*rack/.24)
            for j in range(n):
                self.member('loft', -rack+2*rack*j/n, -rack+2*rack*(j+.98)/n,
                            loft-.01, loft+.045, a, b, bay=i)
        for sign in (-1, 1):
            self.roof_plane('covering', [(0,peak,-z),(0,peak,z),
                                        (sign*x,peak-pitch*x,z),(sign*x,peak-pitch*x,-z)],
                            thickness=.05, course=.31, piece=.34 if clay else .21,
                            rafter='rafter', spacing=.53, section=(.085,.15), side=sign)
        n = ceil(self.d/.40)
        edge = peak-.13*pitch-.02
        for j in range(n):
            self.mesh('ridge', oriented_profile([(-.13,edge),(0,self.h),(.13,edge),
                                                (.10,edge-.045),(0,peak-.02),(-.10,edge-.045)],
                                               self.d/n, 'x', 0, -z+self.d*(j+.5)/n))
        return self.document(dict(bays=bays, rack_centres=2*rack, loft_height=loft,
                                  drying_rail_spacing=spacing, drying_rails_per_bay=len(heights)))


def build_document(request):
    return Toplar(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def substances_for(form):
    return {'oak', 'limestone', 'clay-roof-tile'}


def rule_checks(document, form):
    expected = {p.id: p for p in build_document(document.request).placements}
    actual = {p.id: p for p in document.placements}
    changed = sorted(k for k in expected.keys() | actual.keys() if expected.get(k) != actual.get(k))
    yield ('toplar_member_fit', not changed and len(actual) == len(document.placements),
           'Both open drying racks, the loft and roof framing match the generated layout.',
           'A hayrack member is missing, displaced, duplicated or changed.', changed)
