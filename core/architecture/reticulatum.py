"""Roman opus reticulatum: two net-patterned faces keyed into a rubble core."""
from math import ceil, floor
import sys

from .historic import Composer, _bond, hull, number
from .schema import ArchitectInfo
from .sonnet import form, verse
from .spicatum import area, clip

ARCHITECT = ArchitectInfo('reticulatum', '1.0.0', 'Roman Reticulate Masonry Architect')
PRODUCT = STYLE = 'roman-opus-reticulatum-wall'
SIZE = {'width': (2.2, 6), 'height': (1.4, 3.2), 'depth': (.42, .82)}
VARIANTS = ('golden-tuff-and-red-brick', 'grey-tuff-and-buff-brick')
GAUGES = ('fine-net', 'broad-net')
SKIN = .12
KINDS = dict(core_fill='wall', brick_frame='wall', tufello='wall')
FORMS = {PRODUCT: form(PRODUCT, 'A Roman concrete-cored wall with diagonal tuff facing and brick quoins.',
                       (3.8, 2.25, .56), VARIANTS, KINDS, size=SIZE,
                       lines={'net-gauge': GAUGES}, reroll_precision=dict.fromkeys(SIZE, 2))}
SUBSTANCES = dict(core_fill='roman-concrete', brick_frame='fired-clay-brick', tufello='tuff')


class Reticulatum(Composer):
    module = sys.modules[__name__]
    SIZE = (.42, 6)

    def layout(self):
        for name, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, name, *SIZE[name])
        gauge = verse(self.request)['net-gauge']
        pitch = (.073 if gauge == GAUGES[0] else .097)*self.vary('half-diagonal', .07)
        return pitch, floor((self.w/2-.24)/pitch), floor((self.h/2-.13)/pitch)

    def field(self, pitch, nx, ny):
        # Centers occupy the even parity sublattice. Integer clip limits cut only
        # through vertices or centers, so closure never produces tiny slivers.
        for j in range(-ny, ny+1):
            for i in range(-nx+((-nx+j) % 2), nx+1, 2):
                poly = [(i-1, j), (i, j-1), (i+1, j), (i, j+1)]
                for axis, bound, sign in ((0, -nx, 1), (0, nx, -1), (1, -ny, 1), (1, ny, -1)):
                    poly = clip(poly, axis, bound, sign)
                if area(poly):
                    yield i, j, [(x*pitch, self.h/2+y*pitch) for x, y in poly]

    def facing(self, pitch, nx, ny):
        z = self.d/2
        for i, j, poly in self.field(pitch, nx, ny):
            cx, cy = (sum(p[k] for p in poly)/len(poly) for k in (0, 1))
            for face in (-1, 1):
                points = [(cx+(x-cx)*scale, cy+(y-cy)*scale, face*z_plane)
                          for scale, z_plane in ((.92, z), (.60, z-SKIN)) for x, y in poly]
                yield (face, i, j), points

    def compose(self):
        pitch, nx, ny = self.layout()
        x, z = self.w/2, self.d/2
        fx, lo, hi = nx*pitch, self.h/2-ny*pitch, self.h/2+ny*pitch
        grey = self.variant == VARIANTS[1]
        self.PALETTE = {'core_fill': (153, 143, 126, 255),
                        'brick_frame': (176, 137, 101, 255) if grey else (145, 74, 54, 255)}
        self.core(-fx, fx, lo, hi, -z+SKIN, z-SKIN)
        # Brick returns make a full-depth frame around the core and both facings.
        for y0, y1 in ((0, lo), (hi, self.h)):
            self.bricks(-x, x, y0, y1)
        for a, b in ((-x, -fx), (fx, x)):
            self.bricks(a, b, lo, hi)
        for (face, i, j), points in self.facing(pitch, nx, ny):
            tone = (13*i+19*j+7*i*j+3*face) % 26
            color = (112, 111, 105) if grey else (166, 137, 92)
            self.PALETTE['tufello'] = tuple(c+tone for c in color)+(255,)
            self.mesh('tufello', hull(points), face=face, lattice_i=i, lattice_j=j,
                      construction='reticulate tuff facing', unit='tufello')
        return self.document({'net_half_diagonal': pitch, 'net_half_extents': [nx, ny],
                              'facing_depth': SKIN})

    def bricks(self, x0, x1, y0, y1):
        for j, (a, b) in enumerate(_bond(y0, y1, ceil((y1-y0)/.085), False)):
            for c, d in _bond(x0, x1, ceil((x1-x0)/.31), j % 2):
                for e, f in _bond(-self.d/2, self.d/2, ceil(self.d/.24), False):
                    self.member('brick_frame', c, d, a, b, e, f, course=j)


def substances_for(form):
    return set(SUBSTANCES.values())


def build_document(request):
    return Reticulatum(request).compose()


def random_controls(product, rng):
    return {key: rng.uniform(*span) for key, span in SIZE.items()}


def rule_checks(document, form):
    wall = Reticulatum(document.request)
    expected = {}
    for key, points in wall.facing(*wall.layout()):
        lo, hi = zip(*[(min(axis), max(axis)) for axis in zip(*points)])
        expected[key] = tuple((a+b)/2 for a, b in zip(lo, hi))+tuple(b-a for a, b in zip(lo, hi))
    seen, bad = set(), []
    for p in document.placements:
        if p.role != 'tufello':
            continue
        key = tuple(p.parameters.get(k) for k in ('face', 'lattice_i', 'lattice_j'))
        spec = expected.get(key)
        if key in seen or spec is None or any(abs(a-b) > 1e-7 for a, b in zip(p.position+p.dimensions, spec)):
            bad.append(p.id)
        seen.add(key)
    yield ('reticulate_facing', not bad and seen == expected.keys(),
           'Both tuff faces have a complete fitted diagonal net.',
           'A facing stone is missing, displaced or duplicated.', bad)
