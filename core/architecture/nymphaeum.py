"""Roman public fountain: blind aediculae above a common catch basin."""
from collections import Counter
import math
import sys

from .historic import Composer, arch_openings, number
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('nymphaeum', '1.0.0', 'Roman Monumental Fountain Architect')
PRODUCT = STYLE = 'roman-arcaded-nymphaeum'
SIZE = {'width': (8, 18), 'height': (4, 8), 'depth': (4, 8)}
VARIANTS = ('limestone-and-marble', 'brick-and-limestone')
KINDS = dict(paving='floor', facade='wall', backing='wall', voussoir='wall', cornice='wall',
             sill='wall', jet='wall', basin_floor='floor', basin_wall='wall', coping='wall')
DEFAULT_SUBSTANCE = 'limestone'
FORMS = {PRODUCT: form(PRODUCT, 'Roman fountain with a hierarchy of arched niches and a shared open basin.',
                       (12, 5, 6), VARIANTS, KINDS, size=SIZE,
                       lines={'niche-rhythm': ('compact', 'broad')})}


class Nymphaeum(Composer):
    module = sys.modules[__name__]
    SIZE = (4, 18)

    def layout(self):
        for key, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, key, *SIZE[key])
        target = verse(self.request)['niche-rhythm']
        pairs = max(1, math.floor((self.w - 3) / (4.15 if target == 'compact' else 5.3)))
        pitch = self.w / (2*pairs + 1.3)
        spring = self.h*.58
        span = .90 if target == 'compact' else 1.0
        niches = [(0., span*min(.38*pitch, .22*self.h), spring)]
        for i in range(1, pairs+1):
            for side in (-1, 1):
                niches.append((side*pitch*(i+.15), span*min(.30*pitch, .17*self.h), spring-.23))
        return niches

    def substance(self, role, kind):
        plain = role in ('facade', 'backing', 'basin_wall')
        if self.variant == VARIANTS[0]:
            return 'limestone' if plain else 'marble'
        return 'fired-clay-brick' if plain else 'limestone'

    def compose(self):
        niches = self.layout()
        brick = self.variant == VARIANTS[1]
        self.PALETTE = dict.fromkeys(KINDS, (225, 213, 191, 255) if not brick else (204, 187, 156, 255))
        for role in ('facade', 'backing', 'basin_wall'):
            self.PALETTE[role] = (153, 82, 60, 255) if brick else (185, 164, 132, 255)
        self.PALETTE['basin_floor'] = (153, 165, 158, 255)
        x, z = self.w/2, self.d/2
        face = z-.94
        sill = 1.29
        ring = .20

        def wall(role, l, r, low, high, near, far, **kw):
            self.ashlar(role, ((l+r)/2, (low+high)/2, (near+far)/2),
                        (r-l, high-low, far-near), axis='x', **kw)

        self.slab('paving', -x, x, -z, z, 0, .18, module=.85)
        self.slab('basin_floor', -x+.56, x-.56, -z+.56, face, .18, .29, module=.68)
        wall('basin_wall', -x+.24, x-.24, .18, .73, -z+.24, -z+.56)
        wall('coping', -x+.19, x-.19, .73, .85, -z+.19, -z+.61)
        for side in (-1, 1):
            for role, outer, inner, a, b, start in (
                ('basin_wall', .24, .56, .18, .73, -z+.56),
                ('coping', .19, .61, .73, .85, -z+.61),
            ):
                left, right = sorted((side*(x-outer), side*(x-inner)))
                self.ashlar(role, ((left+right)/2, (a+b)/2, (face+start)/2),
                            (right-left, b-a, face-start), axis='z')

        openings = [slot for i, (center, half, spring) in enumerate(niches)
                    for slot in arch_openings(center, half, sill-.18, spring-.18, ring, f'niche-{i}')]
        wall('facade', -x+.12, x-.12, .18, self.h-.27, face, face+.62, openings=openings)
        wall('backing', -x+.12, x-.12, .18, self.h-.27, face+.62, z)
        wall('cornice', -x, x, self.h-.27, self.h, face-.13, z)
        for i, (center, half, spring) in enumerate(niches):
            self.arch_head('facade', 'x', center, face+.31, .62, half, spring, ring,
                           f'niche-{i}', voussoir_role='voussoir', niche=i)
            self.slab('sill', center-half-.10, center+half+.10, face-.15, face,
                      sill-.12, sill, module=.6)
            # Projecting carved stone outlet: bed and separate cheeks leave the channel open.
            self.member('jet', center-.16, center+.16, sill, sill+.075, face-.52, face+.62, niche=i, part='bed')
            for side in (-1, 1):
                l, r = sorted((center+side*.095, center+side*.16))
                self.member('jet', l, r, sill+.075, sill+.17, face-.52, face+.62,
                            niche=i, part='left' if side < 0 else 'right')
        return self.document({'niches': len(niches), 'dry_basin': True})


def substances_for(form):
    return {'limestone', 'marble', 'fired-clay-brick'}


def build_document(request):
    return Nymphaeum(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    c = Nymphaeum(document.request)
    niches = c.layout()
    face = c.d/2-.94
    jets = [p for p in document.placements if p.role == 'jet']
    actual = Counter((p.parameters.get('niche'), p.parameters.get('part')) for p in jets)
    yield ('outlets', actual == Counter((i, part) for i in range(len(niches))
                                         for part in ('bed', 'left', 'right')),
           'Every niche has a complete outlet.', 'An outlet member is missing or duplicated.',
           [p.id for p in jets])
    arches = [p for p in document.placements if p.role == 'voussoir']
    actual = Counter((p.parameters.get('niche'), p.parameters.get('course')) for p in arches)
    expected = Counter((i, j) for i, (_, half, _) in enumerate(niches)
                       for j in range(max(5, math.ceil(math.pi*half/.42) | 1)))
    yield ('arches', actual == expected, 'The arch rings are complete.', 'A ring is incomplete.',
           [p.id for p in arches])
    probes = [((-c.w/2+.62, .29, -c.d/2+.62), (c.w/2-.62, .85, face))]
    probes.extend(((x-.095, 1.365, face-.52), (x+.095, 1.46, face+.62)) for x, _, _ in niches)
    blocked = [p.id for p in document.placements if any(
        all(v+s/2 > a+1e-6 and v-s/2 < b-1e-6
            for v, s, a, b in zip(p.position, p.dimensions, lo, hi)) for lo, hi in probes)]
    yield ('open_water_path', not blocked, 'The outlets and catch basin are clear.',
           'A member obstructs the outlet or catch basin.', blocked)
