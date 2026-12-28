"""Roman aqueduct arcade with a gently descending, lined specus."""
from math import ceil, cos, pi, sin
import sys

from .historic import Composer, _bond, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('aqueduct', '1.0.0', 'Roman Aqueduct Arcade Architect')
PRODUCT = STYLE = 'roman-aqueduct-arcade'
SIZE = dict(width=(2.1, 3.6), height=(6.0, 12.0), depth=(12.0, 36.0))
VARIANTS = ('limestone-and-red-lining', 'tuff-and-pale-lining')
PROFILES = ('open-section', 'covered-specus')
KINDS = dict(plinth='foundation', pier='wall', ring='wall', spandrel='wall',
             invert='floor', cheek='wall', lining='floor', coping='wall')
FORMS = {PRODUCT: form(PRODUCT, 'Roman masonry arcade carrying a lined gravity channel.',
                       (2.6, 8.0, 21.0), VARIANTS, KINDS, size=SIZE,
                       lines={'channel-profile': PROFILES})}
PIER = 1.0
RING = .32
GRADE = .002
LIGHT = .86


class Aqueduct(Composer):
    module = sys.modules[__name__]
    SIZE = (2.1, 36.0)

    def layout(self):
        for key, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, key, *SIZE[key])
        bays = ceil((self.d-PIER)/(4.5*self.vary('bay-pitch', .08)))
        pitch = (self.d-PIER)/bays
        outer = (pitch-PIER)/2
        base = self.h-1.57
        spring = base-.19-outer
        start = -self.d/2+PIER/2
        centers = [start+(i+.5)*pitch for i in range(bays)]
        covered = verse(self.request)['channel-profile'] == PROFILES[1]
        return pitch, outer, base, spring, start, centers, covered

    def substance(self, role, kind):
        if role == 'lining':
            return 'lime-mortar'
        return 'limestone' if self.variant == VARIANTS[0] else 'tuff'

    def compose(self):
        pitch, outer, base, spring, start, centers, covered = self.layout()
        body = self.w-.24
        lo, hi = -self.d/2, self.d/2
        pale = self.variant == VARIANTS[0]
        self.PALETTE = dict.fromkeys(KINDS, (192, 175, 146, 255) if pale else (151, 126, 99, 255))
        self.PALETTE['ring'] = (223, 207, 176, 255) if pale else (179, 153, 120, 255)
        self.PALETTE['lining'] = (164, 91, 69, 255) if pale else (209, 181, 145, 255)
        for i in range(len(centers)+1):
            z = start+i*pitch
            self.ashlar('plinth', (0, .19, z), (self.w, .38, PIER), pier=i)
            self.ashlar('pier', (0, (.38+base)/2, z), (body, base-.38, PIER), pier=i)

        stones = ceil(pi*outer/.40) | 1
        wythes = ceil(body/.90)
        for bay, z in enumerate(centers):
            for joint in range(stones):
                angles = [-pi/2+pi*j/stones for j in (joint, joint+.5, joint+1)]
                rim = [(outer*sin(a), spring+outer*cos(a)) for a in angles]
                intrados = [((outer-RING)*sin(a), spring+(outer-RING)*cos(a)) for a in angles]
                # The pier shoulder under each springer fills the short horizontal bed.
                for wythe, (x0, x1) in enumerate(_bond(-body/2, body/2, wythes, joint % 2)):
                    def wedge(role, polygon):
                        self.mesh(role, oriented_profile(polygon, x1-x0, 'z', z, (x0+x1)/2),
                                  bay=bay, joint=joint, wythe=wythe,
                                  unit='voussoir' if role == 'ring' else 'fitted_spandrel')
                    wedge('ring', rim+intrados[::-1])
                    wedge('spandrel', rim+[(rim[-1][0], base), (rim[0][0], base)])
            for side in (-1, 1):
                self.ashlar('pier', (0, (.38+spring)/2, z+side*(outer-RING/2)),
                            (body, spring-.38, RING), springer=bay)
                self.ashlar('plinth', (0, .19, z+side*(outer-RING/2)),
                            (self.w, .38, RING), springer=bay)

        def sloped(role, x0, x1, y0, y1, module):
            count = ceil(self.d/module)
            for i in range(count):
                a, b = (lo+self.d*k/count for k in (i, i+1))
                da, db = GRADE*(a-lo), GRADE*(b-lo)
                polygon = [(a, y0-da if role != 'invert' else y0),
                           (b, y0-db if role != 'invert' else y0),
                           (b, y1-db), (a, y1-da)]
                self.mesh(role, oriented_profile(polygon, x1-x0, 'z', 0, (x0+x1)/2),
                          course_member=i, unit='fitted_channel_member')

        invert = base+.28
        for a, b in zip((-body/2, -LIGHT/2, LIGHT/2), (-LIGHT/2, LIGHT/2, body/2)):
            sloped('invert', a, b, base, invert, .76)
        sloped('lining', -LIGHT/2, LIGHT/2, invert, invert+.035, .72)
        head = self.h-.19
        for side in (-1, 1):
            def side_run(role, x0, x1, y0, y1, module):
                a, b = sorted((side*x0, side*x1))
                sloped(role, a, b, y0, y1, module)
            for i in range(4):
                y0, y1 = (invert+(head-invert)*j/4 for j in (i, i+1))
                side_run('cheek', LIGHT/2+.035, body/2, y0, y1, .77 if i % 2 else .92)
            side_run('lining', LIGHT/2, LIGHT/2+.035, invert, head, .81)
            if not covered:
                side_run('coping', LIGHT/2, body/2, head, self.h, .95)
        if covered:
            # Keep the spanning slabs the same width as the masonry shoulders grow.
            bearing = LIGHT/2+.24
            for a, b in ((-body/2, -bearing), (-bearing, bearing), (bearing, body/2)):
                sloped('coping', a, b, head, self.h, .68)
        return self.document(dict(bays=len(centers), channel_grade=GRADE, channel_clear_width=LIGHT,
                                  spring_height=spring, covered=covered))


def build_document(request):
    return Aqueduct(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def substances_for(form):
    return {'limestone', 'tuff', 'lime-mortar'}


def rule_checks(document, form):
    arcade = Aqueduct(document.request)
    _, outer, base, spring, _, centers, _ = arcade.layout()
    expected = {p.id: p for p in arcade.compose().placements}
    actual = {p.id: p for p in document.placements if p.role in KINDS}
    bad = sorted(k for k in expected.keys() | actual.keys() if expected.get(k) != actual.get(k))
    complete = not bad and len(actual) == sum(p.role in KINDS for p in document.placements)
    yield ('aqueduct_fitted_members', complete, 'The arches and channel have their fitted members.',
           'Arcade or channel members are missing, duplicated or altered.', bad)

    def intersects(p, lo, hi):
        return all(c+s/2 > a+1e-6 and c-s/2 < b-1e-6 for c, s, a, b in
                   zip(p.position, p.dimensions, lo, hi))

    span = outer-RING
    voids = [((-arcade.w/2, 0, z-span), (arcade.w/2, spring, z+span)) for z in centers]
    voids.append(((-LIGHT/2, base+.315, -arcade.d/2),
                  (LIGHT/2, arcade.h-.19-GRADE*arcade.d, arcade.d/2)))
    blocked = [p.id for p in document.placements if any(intersects(p, lo, hi) for lo, hi in voids)]
    yield ('aqueduct_clear_passages', not blocked, 'The arcade openings and specus are clear.',
           'A member blocks an arcade opening or the specus.', blocked)
