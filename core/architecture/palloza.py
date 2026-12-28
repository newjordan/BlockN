"""Ancares-inspired palloza: a low stone capsule under a long rye-thatch hip."""
from math import ceil, cos, pi, sin
import sys

from .historic import Composer, _bond, number, sector_mesh
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('palloza', '1.0.0', 'Ancares Palloza Architect')
PRODUCT = STYLE = 'ancares-rye-thatch-palloza'
SIZE = dict(width=(6., 10.), height=(4.6, 7.5), depth=(13., 22.))
VARIANTS = ('golden-rye-and-grey-stone', 'weathered-rye-and-umber-stone')
PROFILES = ('low-eaves', 'raised-eaves')
KINDS = dict(wall='wall', lintel='beam', thatch='roof', rafter='beam')
DEFAULT_SUBSTANCE = 'granite'
SUBSTANCES = dict(lintel='oak', rafter='softwood', thatch='thatch')
FORMS = {PRODUCT: form(PRODUCT, 'Round-ended stone farmhouse with a continuous thatched hip.',
                       (8., 6.2, 16.), VARIANTS, KINDS, size=SIZE, ratios={'height/width': (.75, 1.25)}, lines={'eaves': PROFILES})}
OVERHANG, WALL, HALF_DOOR, HEAD, BEARING = .32, .46, .55, 1.78, .18


class Palloza(Composer):
    module = sys.modules[__name__]
    SIZE = (4.6, 22.)

    def layout(self):
        w, h, d = (number(v, key, *SIZE[key]) for key, v in zip(SIZE, (self.w, self.h, self.d)))
        self.ratio(h / w, 'height/width', *self.form.rules['height/width'])
        radius = w / 2 - OVERHANG
        half_run = (d - w) / 2
        raised = verse(self.request)['eaves'] == PROFILES[1]
        shoulder = (2.53 if raised else 2.16) * self.vary('wall-head', .049)
        facets = 2 * ceil(pi * radius / 1.85)
        return radius, half_run, shoulder, facets, h

    def planes(self):
        radius, run, y, facets, peak = self.layout()
        r = radius + OVERHANG
        for sign in (-1, 1):
            yield [(sign*r, y, -run), (sign*r, y, run), (0, peak, run), (0, peak, -run)]
        for sign in (-1, 1):
            rim = [(r*cos(pi*i/facets), y, sign*(run+r*sin(pi*i/facets)))
                   for i in range(facets+1)]
            for a, b in zip(rim, rim[1:]):
                yield [a, b, (0, peak, sign*run)]

    def compose(self):
        r, run, y, facets, _ = self.layout()
        aged = self.variant == VARIANTS[1]
        base = (140, 121, 106) if aged else (142, 146, 139)
        straw = (127, 115, 91) if aged else (177, 144, 85)
        self.PALETTE = dict(lintel=(88, 61, 42, 255), rafter=(104, 78, 55, 255))
        pitch = .66 * self.vary('stone-pitch', .12)
        levels = [b for a, b in _bond(0., HEAD, 7, False)] + [b for a, b in _bond(HEAD, y, ceil((y-HEAD)/.27), False)]
        for row, (lo, hi) in enumerate(zip([0.] + levels[:-1], levels)):
            self.PALETTE['wall'] = tuple(v + (0, -9, 5, -4)[row % 4] for v in base) + (255,)
            for sign in (-1, 1):
                x0, x1 = sorted((sign*r, sign*(r-WALL)))
                gap = HALF_DOOR + (BEARING if lo == HEAD else 0.)
                runs = [(-run, -gap), (gap, run)] if sign == 1 and lo <= HEAD else [(-run, run)]
                for a, b in runs:
                    for c, d in _bond(a, b, ceil((b-a)/pitch), row % 2):
                        self.member('wall', x0, x1, lo, hi, c, d, course=row)
            for sign, angle in ((1, 0.), (-1, pi)):
                n = 2*facets
                cuts = [0.] + [pi*(i + .4*(row % 2))/n for i in range(1,n)] + [pi]
                for a,b in zip(cuts, cuts[1:]):
                    self.mesh('wall', sector_mesh(0, sign*run, r-WALL, r, angle+a, angle+b,
                                                  lo, hi, segments=2), course=row)
        self.member('lintel', r-WALL, r, HEAD, next(v for v in levels if v > HEAD),
                    -HALF_DOOR-BEARING, HALF_DOOR+BEARING)
        for i, corners in enumerate(self.planes()):
            tone = (0, 3, -3, 2, -2)[i % 5]
            self.PALETTE['thatch'] = tuple(v+tone for v in straw) + (255,)
            self.roof_plane('thatch', corners, thickness=.18, course=.30, piece=.49,
                            rafter='rafter', spacing=.76, section=(.075, .13), face=i)
        return self.document({'entry': [2*HALF_DOOR, HEAD], 'eave_height': y, 'hip_facets_per_end': facets})


def build_document(request):
    return Palloza(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    hut = Palloza(document.request)
    expected = set(range(sum(1 for _ in hut.planes())))
    for role in ('thatch', 'rafter'):
        got = {p.parameters.get('face') for p in document.placements if p.role == role}
        yield (f'complete_{role}_hip', got == expected, f'Every hip plane has {role}.',
               f'Hip plane is missing {role}.', [])
    r, *_ = hut.layout()
    blocked = [p.id for p in document.placements
               if p.position[0]+p.dimensions[0]/2 > r-WALL+1e-7
               and abs(p.position[2])-p.dimensions[2]/2 < HALF_DOOR-1e-7
               and p.position[1]-p.dimensions[1]/2 < HEAD-1e-7]
    yield ('clear_side_entry', not blocked, 'The low side portal is clear.', 'The side portal is obstructed.', blocked)
