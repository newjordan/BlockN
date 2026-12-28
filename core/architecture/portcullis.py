"""Medieval gatehouse cutaway: a timber grille between masonry guide rebates."""
from collections import Counter
from math import ceil, isclose
import sys

from .historic import Composer, _bond, number
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('portcullis', '1.0.0', 'Medieval Portcullis Bay Architect')
PRODUCT = STYLE = 'medieval-portcullis-bay'
SIZE = {'width': (4.2, 7.2), 'height': (6.0, 9.0), 'depth': (1.4, 3.2)}
VARIANTS = ('limestone-and-oak', 'sandstone-and-oak')
STATES = ('raised', 'lowered')
KINDS = dict(jamb='wall', guide='wall', lintel='beam', coping='wall',
             stile='beam', rail='beam', shoe='ornament')
FORMS = {PRODUCT: form(PRODUCT, 'Coursed gatehouse cutaway with rebated jambs and an oak portcullis.',
                       (5.4, 7.3, 2.1), VARIANTS, KINDS, size=SIZE,
                       lines={'gate-position': STATES})}


class Portcullis(Composer):
    module = sys.modules[__name__]
    SIZE = (1.4, 9.0)

    def layout(self):
        for axis, size in zip(SIZE, (self.w, self.h, self.d)):
            number(size, axis, *SIZE[axis])
        half = min(self.w/2-.65, .32*self.w*self.vary('passage', .06))
        head = (self.h-.60)*.45
        lift = head+.10 if verse(self.request)['gate-position'] == 'raised' else 0
        return half, head, lift

    def members(self):
        x, z = self.w/2, self.d/2
        half, head, lift = self.layout()
        # Leave a central groove rather than scoring a line onto a solid pier.
        n = ceil((self.h-.18)/.31)
        for j in range(n):
            low, high = (self.h-.18)*j/n, (self.h-.18)*(j+1)/n
            for sign in (-1, 1):
                for a, b in _bond(half+.15, x, ceil((x-half-.15)/.56), j%2):
                    for c, d in _bond(-z, z, ceil(self.d/.65), (j+sign+1)%2):
                        yield 'jamb', (*sorted((sign*a, sign*b)), low, high, c, d)
                for a, b in ((-z, -.17), (.17, z)):
                    for c, d in _bond(a, b, ceil((b-a)/.65), j%2):
                        yield 'guide', (*sorted((sign*half, sign*(half+.15))), low, high, c, d)
        # Two lintels leave a vertical lift slot between them.
        for a, b in ((-z, -.17), (.17, z)):
            # Individual oak balks span the passage on each side of the lift slot.
            for c, d in _bond(a, b, ceil((b-a)/.30), False):
                yield 'lintel', (-half, half, head, head+.26, c, d)
            for c, d in _bond(a, b, ceil((b-a)/.65), False):
                for u, v in _bond(-x, x, ceil(self.w/.65), False):
                    yield 'coping', (u, v, self.h-.18, self.h, c, d)
        span = half+.08
        rail_top = lift+head-.28
        n = ceil(2*span/.40)
        centers = [-span+2*span*i/n for i in range(n+1)]
        for u in centers:
            yield 'stile', (u-.055, u+.055, lift+.12, rail_top, -.055, .055)
            yield 'shoe', (u-.057, u+.057, lift, lift+.12, -.057, .057)
        rows = ceil((head-.54)/.65)
        for i in range(rows+1):
            y = lift+.24+(head-.58)*i/rows
            # Back-fixed crossbars meet the stiles without occupying their volume.
            yield 'rail', (-span-.055, span+.055, y-.055, y+.055, .055, .17)

    def substance(self, role, kind):
        if role == 'shoe':
            return 'wrought-iron'
        if role in ('rail', 'stile', 'lintel'):
            return 'oak'
        return 'limestone' if self.variant == VARIANTS[0] else 'sandstone'

    def compose(self):
        stone = (182, 175, 155, 255) if self.variant == VARIANTS[0] else (169, 117, 87, 255)
        self.PALETTE = {**dict.fromkeys(KINDS, stone), 'rail': (107, 73, 45, 255),
                        'lintel': (113, 80, 51, 255), 'stile': (123, 87, 52, 255), 'shoe': (62, 63, 62, 255)}
        for i, (role, bounds) in enumerate(self.members()):
            self.member(role, *bounds, member_index=i)
        half, head, lift = self.layout()
        return self.document({'passage_width': 2*half, 'lintel_height': head, 'gate_lift': lift})


def build_document(request):
    return Portcullis(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def substances_for(form):
    return {'limestone', 'sandstone', 'oak', 'wrought-iron'}


def rule_checks(document, form):
    expected = dict(enumerate(Portcullis(document.request).members()))
    counts = Counter(p.parameters.get('member_index') for p in document.placements)
    yield ('portcullis_members', counts == Counter(expected.keys()), 'All bay members are present.',
           'A bay member is missing or duplicated.', [])
    misplaced = []
    for p in document.placements:
        plan = expected.get(p.parameters.get('member_index'))
        bounds = [v for c, d in zip(p.position, p.dimensions) for v in (c-d/2, c+d/2)]
        if plan is None or p.role != plan[0] or any(
                not isclose(a, b, abs_tol=1e-6, rel_tol=0) for a, b in zip(bounds, plan[1])):
            misplaced.append(p.id)
    yield ('portcullis_alignment', not misplaced, 'Grille and masonry stay in their assigned beds.',
           'A displaced member may block the gate or leave its bed.', misplaced)
