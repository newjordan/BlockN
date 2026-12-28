"""Roman racing circus: a single curved turn, starting stalls and stepped cavea."""
import math
import sys
from collections import Counter

from .historic import Composer, number, sector_mesh
from .schema import ArchitectInfo
from .sonnet import form, roll

ARCHITECT = ArchitectInfo('circus', '1.0.0', 'Roman Racing Circus Architect')
PRODUCT = STYLE = 'roman-racing-circus'
SIZE = {'width': (44, 74), 'height': (5.5, 10), 'depth': (95, 190)}
VARIANTS = ('limestone-and-marble', 'brick-and-limestone')
KINDS = dict(terrace='foundation', bench='floor', stair='stair', stall='wall',
             arch='wall', spine='wall', meta='column')
DEFAULT_SUBSTANCE = 'limestone'
SUBSTANCES = {'terrace': 'roman-concrete', 'meta': 'marble'}
FORMS = {PRODUCT: form(PRODUCT, 'Roman racing circus with an open U-shaped cavea and arched carceres.',
                      (56, 7.5, 132), VARIANTS, KINDS, lines={}, size=SIZE)}


class Circus(Composer):
    module = sys.modules[__name__]
    SIZE = (min(lo for lo, hi in SIZE.values()), max(hi for lo, hi in SIZE.values()))

    def layout(self):
        for name, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, name, *SIZE[name])
        radius = self.w / 2
        rows = math.ceil((self.h - .9) / .48)
        tread = .82 * self.vary('bench-tread', .07)
        start, turn = -self.d / 2 + 6, self.d / 2 - radius
        straight = math.ceil((turn - start) / (3.8 * self.vary('stand-bay', .08)))
        curved = 2 * math.ceil(math.pi * radius / 7.6)  # a joint at the exact apex
        stalls = min(12, math.floor((2 * (radius - rows * tread) - 3) / 3.1))
        return radius, rows, tread, start, turn, straight, curved, stalls

    def substance(self, role, kind):
        if self.variant == VARIANTS[1]:
            if role in ('stall', 'spine'):
                return 'fired-clay-brick'
            if role == 'meta':
                return 'limestone'
        return super().substance(role, kind)

    def compose(self):
        radius, rows, tread, start, turn, straight, curved, stalls = self.layout()
        brick = self.variant == VARIANTS[1]
        stone = (206, 192, 163, 255)
        masonry = (156, 88, 65, 255) if brick else (172, 154, 129, 255)
        self.PALETTE = dict.fromkeys(KINDS, stone)
        self.PALETTE.update(terrace=masonry, spine=masonry, stall=masonry,
                            meta=(230, 221, 198, 255))
        inner = radius - rows * tread
        rise = (self.h - .9) / rows

        for row in range(rows):
            r = inner + row * tread
            low = 0 if row == 0 else .9 + row * rise
            top = self.h if row == rows - 1 else low + rise + (.9 if row == 0 else 0)
            cap = top - .15
            for bay in range(curved):
                a, b = (math.pi * i / curved for i in (bay, bay + 1))
                self.mesh('terrace', sector_mesh(0, turn, r, radius, a, b, low, cap),
                          bank='turn', row=row, bay=bay)
                mid = (a + b) / 2
                for u, v in ((a, mid), (mid, b)):
                    self.mesh('bench', sector_mesh(0, turn, r, r+tread, u, v, cap, top, segments=1),
                              bank='turn', row=row, bay=bay)

            for side in (-1, 1):
                def strip(role, x0, x1, y0, y1, a, b, bay):
                    left, right = sorted((side * x0, side * x1))
                    self.member(role, left, right, y0, y1, a, b, bank=side, row=row, bay=bay)

                for bay in range(straight):
                    a, b = (start + (turn - start) * i / straight for i in (bay, bay + 1))
                    if bay % 4 != 1:
                        strip('terrace', r, radius, low, cap, a, b, bay)
                    if bay % 4 != 1:
                        mid = (a + b) / 2
                        strip('bench', r, r + tread, cap, top, a, mid, bay)
                        strip('bench', r, r + tread, cap, top, mid, b, bay)
                    else:
                        mid = (a + b) / 2
                        strip('bench', r, r + tread, cap, top, a, mid - .56, bay)
                        strip('bench', r, r + tread, cap, top, mid + .56, b, bay)
                        # Two treads per seating row; the entrance step starts at track grade.
                        strip('terrace', r, radius, low, cap, a, mid - .56, bay)
                        strip('terrace', r, radius, low, cap, mid + .56, b, bay)
                        front = r if row else r - 1.45
                        steps = 2 if row else 6
                        for j in range(steps):
                            x = front + (r + tread - front) * j / steps
                            end = front + (r + tread - front) * (j + 1) / steps
                            strip('stair', x, end, low, low + (top - low) * (j + 1) / steps,
                                  mid - .56, mid + .56, bay)
                        if row < rows - 1:
                            strip('terrace', r + tread, radius, low, top, mid - .56, mid + .56, bay)

        # The open start bank bounds the other end without closing the racing loop.
        pitch = min(3.18, (2 * inner - 2) / stalls)
        back = -self.d / 2
        half, spring = pitch / 2 - .35, 2.65
        span = stalls * pitch / 2
        for i in range(stalls + 1):
            x = i * pitch - span
            for j in range(7):
                self.member('stall', x - .35, x + .35, spring*j/7, spring*(j + 1)/7,
                            back, back + 1.1, pier=i)
                if j < 5:
                    for a, b in ((1.1, 2.3), (2.3, 3.5)):
                        self.member('stall', x - .25, x + .25, spring*j/7, spring*(j + 1)/7,
                                    back + a, back + b, pier=i)
        for i in range(stalls):
            x = (i + .5) * pitch - span
            self.arch_head('stall', 'x', x, back + .55, 1.1, half, spring, .35,
                           voussoir_role='arch', stall=i)

        # The spina is shorter than the straights, leaving room to round both metae.
        a, b = start + 12, turn - 3
        self.slab('spine', -1.45, 1.45, a, b, 0, .65, module=1.45)
        for end, z in enumerate((a + 1, b - 1)):
            for x in (-.79, 0, .79):
                self.mesh('meta', sector_mesh(x, z, .001, .33, 0, math.pi, .65, 2.65,
                                              outer_top=.095, segments=8), end=end)
                self.mesh('meta', sector_mesh(x, z, .001, .33, math.pi, 2*math.pi, .65, 2.65,
                                              outer_top=.095, segments=8), end=end)
        return self.document({'seating_rows': rows, 'straight_bays_per_side': straight,
                              'turn_bays': curved, 'starting_stalls': stalls,
                              'track_width_per_lane': inner - 1.45})


def substances_for(form):
    return {DEFAULT_SUBSTANCE, *SUBSTANCES.values(), 'fired-clay-brick'}


def build_document(request):
    return Circus(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    radius, rows, tread, start, turn, straight, curved, stalls = Circus(document.request).layout()
    benches = [p for p in document.placements if p.role == 'bench']
    actual = Counter((p.parameters['bank'], p.parameters['row'], p.parameters['bay']) for p in benches)
    expected = Counter({(bank, row, bay): 2
                        for bank in (-1, 1, 'turn') for row in range(rows)
                        for bay in range(curved if bank == 'turn' else straight)})
    yield ('complete_cavea', actual == expected, 'Seating follows the two straights and single turn.',
           'Missing or duplicate seating block.', [p.id for p in benches])
    keys = [p for p in document.placements if p.role == 'arch' and p.parameters.get('keystone')]
    yield ('starting_arches', Counter(p.parameters['stall'] for p in keys) == Counter(range(stalls)),
           'Every starting arch has a keystone.', 'Missing or duplicate starting arch keystone.',
           [p.id for p in keys])
    # Test the flat racing lanes outside the spine and inside the stair landings.
    limit = radius - rows * tread - 1.5
    blocked = [p.id for p in document.placements if p.position[1] - p.dimensions[1]/2 < 2
               and p.position[2] - p.dimensions[2]/2 < turn - 1e-6
               and p.position[2] + p.dimensions[2]/2 > start + 1e-6
               and abs(p.position[0]) - p.dimensions[0]/2 < limit
               and abs(p.position[0]) + p.dimensions[0]/2 > 1.46]
    yield ('clear_straights', not blocked, 'Both straight racing lanes are open.',
           'A member projects into a straight racing lane.', blocked)
