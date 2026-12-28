"""Lofoten hjell: a roofless, double-sided timber rack for air-drying stockfish."""
from collections import Counter
from math import ceil
import sys

import trimesh

from .historic import Composer, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('hjell', '1.0.0', 'Lofoten Stockfish Rack Architect')
PRODUCT = STYLE = 'lofoten-stockfish-hjell'
SIZE = dict(width=(3., 5.), height=(3.4, 6.), depth=(5., 20.))
VARIANTS = ('silvered-pine', 'warm-pine')
PROFILES = ('open-spaced', 'close-spaced')
KINDS = dict(foot='wall', leg='beam', collar='beam', brace='beam', rail='beam', ridge='beam')
DEFAULT_SUBSTANCE = 'softwood'
SUBSTANCES = dict(foot='granite')
FORMS = {PRODUCT: form(PRODUCT, 'Roofless Lofoten fish rack with paired inclined drying faces.',
                       (4., 4.8, 13.), VARIANTS, KINDS, size=SIZE, lines={'rails': PROFILES})}


class Hjell(Composer):
    module = sys.modules[__name__]
    SIZE = (3., 20.)

    def layout(self):
        w, h, d = (number(v, key, *SIZE[key]) for key, v in zip(SIZE, (self.w, self.h, self.d)))
        bays = ceil((d-.44)/(2.4*self.vary('bent-pitch', .12)))
        bents = [-d/2+.22+(d-.44)*i/bays for i in range(bays+1)]
        pitch = .40 if verse(self.request)['rails'] == 'close-spaced' else .64
        rows = [1.18+i*pitch for i in range(1+int((h-.39-1.18)/pitch))]
        return w, h, d, bents, rows

    def compose(self):
        w, h, d, bents, rows = self.layout()
        silver = self.variant == VARIANTS[0]
        wood, rails = ((111,105,93,255), (152,143,125,255)) if silver else (
            (111,76,48,255), (176,130,79,255))
        self.PALETTE = dict.fromkeys(KINDS, wood)
        self.PALETTE.update(foot=(114,117,119,255), rail=rails, ridge=rails)
        base, head = w/2-.22, h-.14
        foot_top = .21

        def leg_x(y):
            return base+(.09-base)*(y-foot_top)/(head-foot_top)

        for i, z in enumerate(bents):
            for side in (-1, 1):
                x = side*base
                self.member('foot', x-.22, x+.22, 0, foot_top, z-.19, z+.19, bent=i, side=side)
                polygon = [(x-.09, foot_top), (x+.09, foot_top),
                           (side*.09+.09, head), (side*.09-.09, head)]
                self.mesh('leg', oriented_profile(polygon, .16, 'x', 0, z), bent=i, side=side)
            y = h*.67
            x = leg_x(y)
            self.member('collar', -x-.052, x+.052, y-.065, y+.065, z-.058, z+.058, bent=i)

        for i, (a, b) in enumerate(zip(bents, bents[1:])):
            lo, hi = (-d/2 if i == 0 else a), (d/2 if i == len(bents)-2 else b)
            self.member('ridge', -.115, .115, head, h, lo, hi, bay=i)
            for side in (-1, 1):
                for j, y in enumerate(rows):
                    x = side*(leg_x(y)+.105)
                    self.member('rail', x-.043, x+.043, y-.037, y+.037, lo, hi,
                                bay=i, side=side, row=j)
                low, high = .50, h*.70
                z0,z1 = (a,b) if i % 2 == 0 else (b,a)
                self.mesh('brace', trimesh.creation.cylinder(
                    radius=.042, sections=8, segment=((side*(leg_x(low)-.055), low, z0),
                                                      (side*(leg_x(high)-.055), high, z1))),
                          bay=i, side=side)
        return self.document(dict(rails=verse(self.request)['rails'], bays=len(bents)-1,
                                  rail_rows=len(rows), roofless=True))


def build_document(request):
    return Hjell(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    def signature(p):
        return p.role, tuple(round(v, 7) for v in (*p.position, *p.dimensions))

    expected = Hjell(document.request).compose().placements
    for code, roles in [('complete_braced_bents', {'foot', 'leg', 'collar', 'brace', 'ridge'}),
                        ('continuous_drying_rails', {'rail'})]:
        got = Counter(signature(p) for p in document.placements if p.role in roles)
        want = Counter(signature(p) for p in expected if p.role in roles)
        yield code, got == want, 'All members are in their designed seats.', (
            'A member is missing, duplicated, or out of its designed seat.'), []
    unexpected = [p.id for p in document.placements if p.role not in KINDS or p.kind == 'roof']
    yield ('roofless_drying_faces', not unexpected, 'The rack is open to wind on both faces.',
           'An unexpected element closes the open rack.', unexpected)
