"""Cutaway of a medieval mural passage with deeply splayed window reveals."""
from collections import Counter
from math import ceil
import sys

from .historic import Composer, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('muralgallery', '1.0.0', 'Medieval Mural Gallery Architect')
PRODUCT = STYLE = 'medieval-splayed-mural-gallery'
SIZE = {'width': (2.4, 3.2), 'height': (2.65, 3.9), 'depth': (4.8, 13.2)}
VARIANTS = ('grey-limestone', 'golden-sandstone')
KINDS = dict(wall='wall', reveal='wall', lintel='wall', flag='floor', joist='beam', deck='roof')
FORMS = {PRODUCT: form(PRODUCT, 'Castle wall cutaway with splayed lights and a timber-covered passage.',
                       (2.8, 3.2, 8.4), VARIANTS, KINDS, size=SIZE,
                       lines={'reveal-profile': ('narrow', 'broad')})}
SILL, HEAD, FLOOR = .87, 1.95, .15
THROAT = .19


class MuralGallery(Composer):
    module = sys.modules[__name__]
    SIZE = (2.4, 13.2)
    TIMBER_KINDS = frozenset({'beam', 'roof'})

    def layout(self):
        for key, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, key, *SIZE[key])
        bays = ceil(self.d / (2.59*self.vary('bay-length', .09)))
        mouth = .96 if verse(self.request)['reveal-profile'] == 'broad' else .66
        return bays, self.d/bays, mouth

    def substance(self, role, kind):
        if kind in self.TIMBER_KINDS:
            return 'oak'
        return 'limestone' if self.variant == VARIANTS[0] else 'sandstone'

    def compose(self):
        bays, pitch, mouth = self.layout()
        x, z = self.w/2, self.d/2
        inner = x-.81
        grey = self.variant == VARIANTS[0]
        stone = (157, 159, 151, 255) if grey else (177, 145, 103, 255)
        trim = (191, 192, 179, 255) if grey else (205, 173, 125, 255)
        self.PALETTE = dict(wall=stone, reveal=trim, lintel=trim, flag=stone,
                            joist=(101, 75, 49, 255), deck=(121, 90, 55, 255))

        def wall(a, b, y0, y1, lo, hi):
            self.ashlar('wall', ((lo+hi)/2, (y0+y1)/2, (a+b)/2),
                        (hi-lo, y1-y0, b-a), axis='z')

        wall(-z, z, 0, self.h-.12, -x, -x+.39)
        wall(-z, z, 0, SILL, inner, x)
        wall(-z, z, HEAD+.23, self.h-.12, inner, x)
        for bay in range(bays):
            a = -z+bay*pitch
            c = a+pitch/2
            flanks = ((a, c-mouth/2-.13), (c+mouth/2+.13, a+pitch))
            for side, (lo, hi) in zip((-1, 1), flanks):
                wall(lo, hi, SILL, HEAD+.23, inner, x)
                edge = hi if side < 0 else lo
                polygon = [(inner, edge), (x, edge), (x, c+side*THROAT/2),
                           (inner, c+side*mouth/2)]
                for course in range(5):
                    step = (HEAD-SILL)/5
                    # Extrude the plan vertically; swapping the axes reverses winding.
                    mesh = oriented_profile(polygon, step, 'x', 0, SILL+(course+.5)*step)
                    mesh.vertices = mesh.vertices[:, [0, 2, 1]]
                    mesh.invert()
                    self.mesh('reveal', mesh, bay=bay, side=side, course=course,
                              construction='cut ashlar reveal')
            self.member('lintel', inner, x, HEAD, HEAD+.23,
                        flanks[0][1], flanks[1][0], bay=bay, construction='monolith lintel')
        joists = ceil(self.d/.57)
        middle = (inner-x+.39)/2
        for i in range(joists):
            a, b = -z+i*self.d/joists, -z+(i+1)*self.d/joists
            for lo, hi in ((-x+.39, middle), (middle, inner)):
                self.member('flag', lo, hi, 0, FLOOR, a, b)
            center = (a+b)/2
            self.member('joist', -x+.19, inner+.20, self.h-.32, self.h-.12,
                        center-.075, center+.075)
        boards = ceil(self.w/.29)
        for i in range(boards):
            lo, hi = -x+i*self.w/boards, -x+(i+1)*self.w/boards
            for bay in range(bays):
                self.member('deck', lo, hi, self.h-.12, self.h, -z+bay*pitch, -z+(bay+1)*pitch)
        return self.document({'bays': bays, 'inner_light_width': mouth, 'outer_light_width': THROAT})


def substances_for(form):
    return {'limestone', 'sandstone', 'oak'}


def build_document(request):
    return MuralGallery(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    arch = MuralGallery(document.request)
    bays, pitch, _ = arch.layout()
    for role, keys, expected in (
        ('reveal', ('bay', 'side', 'course'), Counter((i, s, k) for i in range(bays)
                                                      for s in (-1, 1) for k in range(5))),
        ('lintel', ('bay',), Counter((i,) for i in range(bays))),
    ):
        members = [p for p in document.placements if p.role == role]
        actual = Counter(tuple(p.parameters.get(k) for k in keys) for p in members)
        yield (f'gallery_{role}s', actual == expected, f'Every bay has its {role} members.',
               f'A {role} is missing or duplicated.', [p.id for p in members])
    blocked = []
    left, right = -arch.w/2+.39, arch.w/2-.81
    for p in document.placements:
        x, y, z = p.position
        dx, dy, dz = (d/2 for d in p.dimensions)
        low, high = y-dy, y+dy
        crosses_window = x+dx > right+1e-6 and any(
            abs(z-(-arch.d/2+(i+.5)*pitch)) < dz+.04 for i in range(bays))
        if ((x+dx > left+1e-6 and x-dx < right-1e-6 and low < 2.2 and high > FLOOR+1e-6)
                or (crosses_window and low < HEAD-1e-6 and high > SILL+1e-6)):
            blocked.append(p.id)
    yield ('gallery_clear_voids', not blocked, 'Passage and light centerlines remain clear.',
           'A member blocks the passage or a light.', blocked)
