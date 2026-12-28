"""Lake Garda limonaia: permanent stonework with a seasonal timber enclosure."""
from collections import Counter
from math import ceil
import sys

from .historic import Composer, _bond, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('limonaia', '1.0.0', 'Lake Garda Lemon House Architect')
PRODUCT = STYLE = 'garda-terrace-limonaia'
SIZE = dict(width=(8., 24.), height=(4., 7.), depth=(4., 8.))
SEASONS = ('summer-open', 'winter-covered')
VARIANTS = ('honey-limestone-cedar', 'grey-limestone-painted-pine')
KINDS = dict(back='wall', cheek='wall', pier='wall', cap='wall', sill='floor',
             beam='beam', rafter='beam', shutter='wall', sash='beam', pane='window',
             roof_board='roof')
SEASONAL = frozenset({'rafter', 'shutter', 'sash', 'pane', 'roof_board'})
DEFAULT_SUBSTANCE = 'limestone'
SUBSTANCES = dict(beam='softwood', rafter='softwood', shutter='softwood',
                  sash='softwood', pane='window-glass', roof_board='softwood')
FORMS = {PRODUCT: form(PRODUCT, 'Terraced citrus shelter with permanent stone piers and removable winter panels.',
                      (14., 5.4, 5.5), VARIANTS, ('back', 'cheek', 'pier', 'cap', 'sill', 'beam'),
                      size=SIZE, lines={'season': SEASONS})}


class Limonaia(Composer):
    module = sys.modules[__name__]
    SIZE = (4., 24.)
    TIMBER_KINDS = frozenset({"beam"})

    def compose(self):
        w, h, d = (number(v, k, *SIZE[k]) for k, v in zip(SIZE, (self.w, self.h, self.d)))
        winter = verse(self.request)['season'] == SEASONS[1]
        grey = self.variant == VARIANTS[1]
        stone = (152, 151, 141, 255) if grey else (198, 177, 140, 255)
        frame = (78, 105, 87, 255) if grey else (123, 79, 46, 255)
        self.PALETTE = dict.fromkeys(KINDS, stone)
        self.PALETTE.update(dict.fromkeys(SUBSTANCES, frame))
        self.PALETTE.update(pane=(145, 192, 195, 145), roof_board=(114, 87, 63, 255))
        x0, x1, z0, z1 = -w/2, w/2, -d/2, d/2
        left, right, rear = x0+.48, x1-.48, z1-.48
        rise = min(h*.24, d*.22*self.vary('roof-pitch', .14))
        eave = h-rise
        bays = _bond(left-.24, right+.24, ceil((right-left+.48)/(3.15*self.vary('pier-spacing', .12))), False)

        def roof(z):
            return eave + rise*(z-z0)/(rear-z0)

        def sloped(role, l, r, a, b, ya, yb, bottom_a, bottom_b, **tags):
            self.mesh(role, oriented_profile([(a, bottom_a), (b, bottom_b),
                      (b, yb), (a, ya)], r-l, 'z', 0, (l+r)/2), **tags)

        self.ashlar('back', (0, h/2, z1-.24), (w, h, .48), axis='x')
        # Enclosing cheek walls climb in steps toward the uphill back wall.
        for a, b in _bond(z0, rear, ceil((rear-z0)/.77), False):
            top = roof(a)-.23
            for l, r in ((x0, left), (right, x1)):
                self.ashlar('cheek', ((l+r)/2, top/2, (a+b)/2), (r-l, top, b-a), axis='z')
                # The first ledge seats the front beam; the rest follow the roof slope.
                ya, yb = ((eave-.09, eave-.09) if a == z0 else (roof(a)-.055, roof(b)-.055))
                sloped('cap', l, r, a, b, ya, yb, top, top)
        spans = []
        for i, (a, b) in enumerate(bays):
            l, r = a+.24, b-.24
            spans.append((l, r))
            if i:
                top = eave-.20
                self.ashlar('pier', (a, top/2, z0+.24), (.48, top, .48), axis='x', station=i)
                self.member('cap', a-.24, a+.24, top, top+.11, z0, z0+.48, station=i)
            self.member('beam', a, b, eave-.09, eave+.045, z0+.22, z0+.42, bay=i)
            for lo, hi in _bond(l, r, ceil((r-l)/.7), False):
                self.member('sill', lo, hi, 0, .12, z0, z0+.48, bay=i)
            if not winter:
                continue
            for j, (lo, hi) in enumerate(_bond(l, r, ceil((r-l)/.72), False)):
                self.member('shutter', lo, hi-.006, .12, 1.05, z0+.23, z0+.278, bay=i, panel=j)
                for row, (low, high) in enumerate(_bond(1.05, eave-.09, ceil((eave-1.14)/.88), False)):
                    self.member('pane', lo+.034, hi-.034, low+.035, high-.035,
                                z0+.246, z0+.258, bay=i, panel=j, row=row)
                    self.member('sash', lo, hi, low, low+.04, z0+.22, z0+.284, bay=i)
                    self.member('sash', lo, hi, high-.04, high, z0+.22, z0+.284, bay=i)
                for u in (lo, hi-.034):
                    self.member('sash', u, u+.034, 1.05, eave-.09, z0+.22, z0+.284, bay=i)

        if winter:
            def roof_piece(role, l, r, a, b, drop, thick, **tags):
                ya, yb = roof(a)-drop, roof(b)-drop
                sloped(role, l, r, a, b, ya, yb, ya-thick, yb-thick, **tags)

            for i, (a, b) in enumerate(bays):
                for lo, hi in _bond(a, b, ceil((b-a)/.73), False):
                    mid = (lo+hi)/2
                    roof_piece('rafter', mid-.055, mid+.055, z0+.22, rear, .05, .18, bay=i)
                for lo, hi in _bond(a, b, ceil((b-a)/.23), False):
                    roof_piece('roof_board', lo, hi-.004, z0, rear, 0, .055, bay=i)

        fitted = [dict(Counter(p.role for p in self.placements if p.parameters.get('bay') == i
                               and p.role in SEASONAL)) for i in range(len(bays))] if winter else []
        return self.document(dict(season=SEASONS[int(winter)], bays=spans, fitted=fitted,
                                  eave=eave, front=z0, rear=rear))


def substances_for(form):
    return {DEFAULT_SUBSTANCE, *SUBSTANCES.values()}


def build_document(request):
    return Limonaia(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    rules = document.metadata['limonaia_rules']
    winter = rules['season'] == SEASONS[1]
    parts = [p for p in document.placements if p.role in SEASONAL]
    present = Counter((p.parameters.get('bay'), p.role) for p in parts)
    expected = {(i, role): n for i, counts in enumerate(rules['fitted'])
                for role, n in counts.items()}
    complete = present == expected
    yield ('seasonal_enclosure', complete, 'Seasonal members match the selected enclosure mode.',
           'A bay is missing winter members or contains seasonal members in summer.', [])
    if not winter:
        def blocks(p, l, r):
            return all(c-s/2 < hi-1e-6 and c+s/2 > lo+1e-6
                       for c, s, lo, hi in zip(p.position, p.dimensions,
                          (l, .13, rules['front']), (r, 2.2, rules['front']+.45)))
        blocked = [p.id for p in document.placements if any(blocks(p, l, r) for l, r in rules['bays'])]
        yield ('clear_summer_front', not blocked, 'Every summer bay opens directly to the terrace.',
               'A member blocks a summer opening.', blocked)
