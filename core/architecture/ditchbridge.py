"""Fixed oak castle approach across a dry ditch, on stone abutments."""
from math import ceil
import sys

from .historic import Composer, _bond, number
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('ditchbridge', '1.0.0', 'Medieval Castle Ditch Bridge Architect')
PRODUCT = STYLE = 'medieval-castle-ditch-bridge'
SIZE = dict(width=(2.8, 5.4), height=(2.8, 5.2), depth=(5.8, 9.0))
VARIANTS = ('limestone-and-oak', 'sandstone-and-oak')
PROFILES = ('single-rail', 'double-rail')
KINDS = dict(abutment='foundation', bearing='foundation', paving='floor',
             girder='beam', plank='floor', post='beam', rail='beam')
FORMS = {PRODUCT: form(PRODUCT, 'Oak castle approach bridge with stone abutments and an open ditch.',
                       (3.8, 3.75, 7.2), VARIANTS, KINDS, size=SIZE,
                       lines={'guard-profile': PROFILES})}
GUARD, DECK, GIRDER, SEAT = .95, .10, .32, .28


class DitchBridge(Composer):
    module = sys.modules[__name__]
    SIZE = (2.8, 9.0)

    def substance(self, role, kind):
        if role in ('girder', 'plank', 'post', 'rail'):
            return 'oak'
        return 'limestone' if self.variant == VARIANTS[0] else 'sandstone'

    def compose(self):
        for axis, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, axis, *SIZE[axis])
        stone = (177, 168, 146, 255) if self.variant == VARIANTS[0] else (163, 111, 81, 255)
        self.PALETTE = dict.fromkeys(KINDS, stone)
        self.PALETTE.update(girder=(99, 65, 40, 255), plank=(141, 102, 64, 255),
                            post=(114, 77, 47, 255), rail=(121, 82, 51, 255))
        x, z = self.w/2, self.d/2
        clear = min(2.45, z-1.0, .30*self.d*self.vary('ditch-span', .09))
        end = clear+SEAT
        deck = self.h-GUARD
        soffit = deck-DECK-GIRDER
        for sign in (-1, 1):
            def run(role, a, b, y0, y1, c, d, **tags):
                self.member(role, a, b, y0, y1, *sorted((sign*c, sign*d)), side=sign, **tags)

            # Through-bond the solid abutments, staggering both joint directions.
            courses = ceil((soffit-.20)/.30)
            for i in range(courses):
                y0, y1 = ((soffit-.20)*j/courses for j in (i, i+1))
                for a, b in _bond(-x, x, ceil(self.w/.65), i % 2):
                    for c, d in _bond(clear, z, ceil((z-clear)/.62), i % 2):
                        run('abutment', a, b, y0, y1, c, d, course=i)
            # The dressed bearing bed projects under the end of every girder.
            for a, b in _bond(-x, x, ceil(self.w/.70), False):
                run('bearing', a, b, soffit-.20, soffit, clear, z)
                run('abutment', a, b, soffit, deck-DECK, end, z, course=courses)
                for c, d in _bond(end, z, ceil((z-end)/.55), False):
                    run('paving', a, b, deck-DECK, deck, c, d)

        n = ceil((self.w-.26)/.74)
        for i in range(n+1):
            u = -x+.13+(self.w-.26)*i/n
            self.member('girder', u-.11, u+.11, soffit, deck-DECK, -end, end)
        for c, d in _bond(-end, end, ceil(2*end/.26), False):
            self.member('plank', -x, x, deck-DECK, deck, c, d)

        rails = 2 if verse(self.request)['guard-profile'] == PROFILES[1] else 1
        bays = ceil((self.d-.24)/1.25)
        stations = [-z+.12+(self.d-.24)*i/bays for i in range(bays+1)]
        for side in (-1, 1):
            u = side*(x-.12)
            for c in stations:
                self.member('post', u-.075, u+.075, deck, self.h, c-.075, c+.075)
            for c, d in zip(stations, stations[1:]):
                for top in (self.h-.035,) if rails == 1 else (self.h-.035, deck+.48):
                    self.member('rail', u-.045, u+.045, top-.105, top, c+.075, d-.075)
        return self.document(dict(ditch_span=2*clear, deck_height=deck, girder_count=n+1,
                                  bearing_length=SEAT, guard_rails=rails))


def build_document(request):
    return DitchBridge(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def substances_for(form):
    return {'oak', 'limestone', 'sandstone'}


def rule_checks(document, form):
    expected = {p.id: p for p in build_document(document.request).placements}
    actual = {p.id: p for p in document.placements}
    bad = sorted(k for k in expected.keys() | actual.keys() if expected.get(k) != actual.get(k))
    yield ('ditch_bridge_bearing_and_clear_span', not bad and len(actual) == len(document.placements),
           'The clear ditch, bearing beds and member-built deck are intact.',
           'A ditch bridge member is missing, duplicated or altered.', bad)
