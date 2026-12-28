"""English churchyard lychgate: an oak shelter over a clear processional way."""
from collections import Counter
from math import ceil
import sys

from .historic import Composer, _bond, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('lychgate', '1.0.0', 'English Oak Lychgate Architect')
PRODUCT = STYLE = 'english-oak-lychgate'
SIZE = {'width': (3.4, 5.6), 'height': (4.2, 6.1), 'depth': (3.2, 7.2)}
VARIANTS = ('limestone-and-clay', 'sandstone-and-slate')
KINDS = dict(plinth='wall', bench='beam', post='beam', plate='beam', tie='beam',
             brace='beam', rafter='beam', purlin='beam', tile='roof')
FORMS = {PRODUCT: form(PRODUCT, 'Oak churchyard gate shelter with side benches and an open passage.',
                       (4.2, 4.8, 4.6), VARIANTS, KINDS, size=SIZE,
                       lines={'roof-pitch': ('steep', 'moderate')})}


class Lychgate(Composer):
    module = sys.modules[__name__]
    SIZE = (3.2, 7.2)
    TIMBER_KINDS = frozenset({'beam'})

    def layout(self):
        for key, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, key, *SIZE[key])
        half = self.w / 2
        x = half - .52
        end = self.d / 2 - .36
        bays = ceil(2 * end / (2.55 * self.vary('bay-spacing', .10)))
        frames = [-end + 2 * end * i / bays for i in range(bays + 1)]
        target = 1.20 if verse(self.request)['roof-pitch'] == 'steep' else .90
        pitch = min(target * self.vary('pitch', .04), (self.h - 2.79) / half)
        plate = self.h - pitch*x - .34
        return half, x, frames, pitch, plate

    def substance(self, role, kind):
        stone, tile = ('limestone', 'terracotta') if self.variant == VARIANTS[0] else ('sandstone', 'slate')
        return {'plinth': stone, 'tile': tile}.get(role, 'oak')

    def compose(self):
        half, x, frames, pitch, plate = self.layout()
        clay = self.variant == VARIANTS[0]
        self.PALETTE = dict(beam=(91, 66, 44, 255),
                            plinth=(186, 176, 150, 255) if clay else (165, 132, 103, 255),
                            tile=(151, 69, 48, 255) if clay else (62, 75, 86, 255))

        def profile(role, points, a, b, **tags):
            self.mesh(role, oriented_profile(points, b-a, 'x', 0, (a+b)/2), **tags)

        def slope(role, l, r, a, b, drop, thickness, **tags):
            yl, yr = (self.h - pitch*abs(u) - drop for u in (l, r))
            profile(role, [(l, yl-thickness), (r, yr-thickness), (r, yr), (l, yl)], a, b, **tags)

        for side in (-1, 1):
            u = side*x
            self.ashlar('plinth', (u, .225, 0), (.46, .45, self.d-.30), axis='z')
            for a, b in zip(frames, frames[1:]):
                l, r = sorted((u-side*.39, u+side*.14))
                self.member('bench', l, r, .45, .53, a+.11, b-.11)
            self.member('plate', u-.11, u+.11, plate-.15, plate+.06, frames[0]-.13, frames[-1]+.13)
            for i, z in enumerate(frames):
                self.member('post', u-.11, u+.11, .45, plate, z-.11, z+.11, frame=i, side=side)
                # A short knee brace transfers the tie's end load into the post.
                points = [(u, plate-.46), (u-side*.43, plate-.14),
                          (u-side*.28, plate-.14), (u, plate-.33)]
                profile('brace', points, z-.065, z+.065, frame=i, side=side)
                l, r = sorted((0, side*half))
                slope('rafter', l, r, z-.09, z+.09, .14, .20, frame=i, side=side)
            courses = ceil(half/.27)
            for i in range(courses):
                l, r = sorted((side*half*i/courses, side*half*(i+1)/courses))
                tiles = _bond(-self.d/2, self.d/2, ceil(self.d/.34), bool(i%2))
                for j, (a, b) in enumerate(tiles):
                    end = self.d/2 if j == len(tiles)-1 else b-.003
                    slope('tile', l, r, a, end, 0, .06)
            for k in range(ceil(half/.54)):
                u = side*half*(k+.5)/ceil(half/.54)
                slope('purlin', u-.055, u+.055, -self.d/2+.05, self.d/2-.05, .06, .10)

        for i, z in enumerate(frames):
            self.member('tie', -x-.11, x+.11, plate-.16, plate+.06, z-.11, z+.11, frame=i)
        return self.document({'frames': len(frames), 'roof_pitch': pitch, 'passage_width': 2*(x-.39)})


def substances_for(form):
    return {'oak', 'limestone', 'sandstone', 'terracotta', 'slate'}


def build_document(request):
    return Lychgate(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    _, x, frames, _, _ = Lychgate(document.request).layout()
    for role in ('post', 'rafter', 'brace', 'tie'):
        parts = [p for p in document.placements if p.role == role]
        expected = Counter((i, side) for i in range(len(frames))
                           for side in ((None,) if role == 'tie' else (-1, 1)))
        actual = Counter((p.parameters.get('frame'), p.parameters.get('side')) for p in parts)
        yield (f'lychgate_{role}s', actual == expected, f'Each frame has its {role} members.',
               f'A {role} is missing or duplicated.', [p.id for p in parts])
    blocked = [p.id for p in document.placements
               if abs(p.position[0]) - p.dimensions[0]/2 < x-.39-1e-6
               and p.position[1] - p.dimensions[1]/2 < 2.2-1e-6
               and p.position[1] + p.dimensions[1]/2 > 1e-6]
    yield ('lychgate_clear_way', not blocked, 'The passage is open between the benches.',
           'A member blocks the passage.', blocked)
