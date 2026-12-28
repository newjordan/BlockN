"""Straight abbey night stair: a masonry route from cloister to dormitory."""
from collections import Counter
from math import ceil
import sys

import numpy as np

from .historic import Composer, _bond, number
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('nightstair', '1.0.0', 'Gothic Abbey Night Stair Architect')
PRODUCT = STYLE = 'gothic-abbey-night-stair'
SIZE = {'width': (2.2, 3.8), 'height': (2.8, 4.4), 'depth': (8.5, 13.0)}
VARIANTS = ('pale-limestone', 'red-sandstone')
PROFILES = ('compact-going', 'easy-going')
KINDS = dict(paving='floor', core='wall', tread='floor', landing='floor', cheek='wall', coping='wall')
FORMS = {PRODUCT: form(PRODUCT, 'Straight monastic night stair with stepped stone cheek walls.',
                       (2.8, 3.55, 9.8), VARIANTS, KINDS, size=SIZE,
                       lines={'flight-profile': PROFILES})}
BASE, CAP, CHEEK, GUARD = .12, .08, .34, .62


class NightStair(Composer):
    module = sys.modules[__name__]
    SIZE = (2.2, 13.0)

    def layout(self):
        for name, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, name, *SIZE[name])
        rise = self.h - BASE - GUARD
        steps = ceil(rise / .18)
        profile = verse(self.request)['flight-profile']
        going = (.255 if profile == PROFILES[0] else .305) * self.vary('going', .04)
        # The final rise enters the upper landing, not another tread.
        apron = (self.d - (steps-1)*going)*.43
        return steps, rise/steps, going, apron-self.d/2

    def members(self):
        steps, riser, going, start = self.layout()
        x, z = self.w/2, self.d/2
        clear = x-CHEEK

        def flags(role, a, b, low, high, front, rear, course):
            for j, (c, d) in enumerate(_bond(front, rear, ceil((rear-front)/.72), False)):
                for u, v in _bond(a, b, ceil((b-a)/.65), (course+j)%2):
                    yield role, (u, v, low, high, c, d)

        yield from flags('paving', -x, x, 0, BASE, -z, z, 0)
        # A continuous stack of beds retreats by one going per course. The
        # exposed strip is capped independently; the deeper bed carries the next course.
        for i in range(steps):
            front = start+i*going
            rear = z if i == steps-1 else start+(i+1)*going
            low, high = BASE+i*riser, BASE+(i+1)*riser
            yield from flags('core', -clear, clear, low, high-CAP, front, z, i)
            if i < steps-1:
                yield from flags('core', -clear, clear, high-CAP, high, rear, z, i+1)
            yield from flags('landing' if i == steps-1 else 'tread',
                             -clear, clear, high-CAP, high, front, rear, i)
            for a, b in ((-x, -clear), (clear, x)):
                cheek_low = BASE if i == 0 else low+GUARD
                cheek_high = high+GUARD-CAP
                # Fill the stepped top behind this course to bed the next one.
                n = ceil((cheek_high-cheek_low)/.20)
                for part in range(n):
                    y0 = cheek_low+(cheek_high-cheek_low)*part/n
                    y1 = cheek_low+(cheek_high-cheek_low)*(part+1)/n
                    yield from flags('cheek', a, b, y0, y1, front, z, i+part)
                if i < steps-1:
                    yield from flags('cheek', a, b, cheek_high, high+GUARD, rear, z, i)
                yield from flags('coping', a, b, cheek_high, high+GUARD, front, rear, i)

    def substance(self, role, kind):
        return 'limestone' if self.variant == VARIANTS[0] else 'sandstone'

    def compose(self):
        body, trim = ((173, 159, 132, 255), (220, 209, 184, 255)) if self.variant == VARIANTS[0] else (
            (149, 92, 75, 255), (192, 132, 107, 255))
        self.PALETTE = {role: trim if role in ('coping', 'tread', 'landing') else body for role in KINDS}
        for index, (role, bounds) in enumerate(self.members()):
            self.member(role, *bounds, stone_index=index)
        steps, riser, going, start = self.layout()
        return self.document({'risers': steps, 'riser': riser, 'going': going,
                              'clear_width': self.w-2*CHEEK, 'flight_start_z': start})


def build_document(request):
    return NightStair(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def substances_for(form):
    return {'limestone', 'sandstone'}


def rule_checks(document, form):
    expected = dict(enumerate(NightStair(document.request).members()))
    actual = Counter(p.parameters.get('stone_index') for p in document.placements)
    yield ('night_stair_bond', actual == Counter(expected.keys()), 'All stair stones are present.',
           'A stair stone is missing or duplicated.', [])
    misplaced = []
    for p in document.placements:
        planned = expected.get(p.parameters.get('stone_index'))
        center, half = np.asarray(p.position), np.asarray(p.dimensions)/2
        if (planned is None or planned[0] != p.role or
                not np.allclose(np.column_stack((center-half, center+half)).ravel(),
                                planned[1], atol=1e-6, rtol=0)):
            misplaced.append(p.id)
    yield ('night_stair_clear_flight', not misplaced, 'Treads and landings follow the clear flight.',
           'A stone is outside its assigned bed or obstructs the flight.', misplaced)
