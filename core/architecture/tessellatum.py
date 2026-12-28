"""Roman opus tessellatum: repeating stone mosaics laid from square tesserae."""
from collections import Counter
from math import ceil, floor
import sys

from .historic import Composer, _bond, number
from .schema import ArchitectInfo
from .sonnet import form, verse

ARCHITECT = ArchitectInfo('tessellatum', '1.0.0', 'Roman Tessellated Mosaic Architect')
PRODUCT = STYLE = 'roman-opus-tessellatum-floor'
SIZE = {'width': (1.55, 3.5), 'height': (.10, .24), 'depth': (1.55, 4.1)}
VARIANTS = ('marble-and-basalt', 'marble-and-red-limestone')
PATTERNS = ('stepped-lozenges', 'four-petal-rosettes')
KINDS = dict(bedding='floor', margin='floor', light_tessera='floor', dark_tessera='floor')
FORMS = {PRODUCT: form(PRODUCT, 'Roman geometric mosaic with individual stone tesserae.',
                       (2.45, .16, 3.05), VARIANTS, KINDS, size=SIZE,
                       lines={'motif': PATTERNS}, reroll_precision=dict.fromkeys(SIZE, 2))}
MODULE, FRAME, THICKNESS = 12, 3, .025


def dark_cell(i, j, pattern):
    """Reflect a quadrant to make each motif symmetric on both axes."""
    u, v = (min(k % MODULE, MODULE-1-k % MODULE) for k in (i, j))
    if pattern == PATTERNS[0]:
        return u+v in (5, 6) or u+v >= 9
    # One rounded petal per quadrant and a contrasting central knot.
    return (u-2)**2+(v-2)**2 <= 4 or (u == v == 5)


class Tessellatum(Composer):
    module = sys.modules[__name__]
    SIZE = (.10, 4.1)

    def layout(self):
        for name, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, name, *SIZE[name])
        pitch = .048*self.vary('tessera-gauge', .08)
        def count(span):
            return MODULE*floor(((span-.18)/pitch-2*FRAME)/MODULE)+2*FRAME
        return pitch, count(self.w), count(self.d)

    def surface(self):
        pitch, nx, nz = self.layout()
        pattern = verse(self.request)['motif']
        x, z = nx*pitch/2, nz*pitch/2
        for j in range(nz):
            for i in range(nx):
                ring = min(i, j, nx-1-i, nz-1-j)
                dark = ring != 1 if ring < FRAME else dark_cell(i-FRAME, j-FRAME, pattern)
                yield ('dark_tessera' if dark else 'light_tessera', i, j,
                       i*pitch-x, (i+1)*pitch-x, j*pitch-z, (j+1)*pitch-z)

    def substance(self, role, kind):
        if role == 'dark_tessera':
            return 'basalt' if self.variant == VARIANTS[0] else 'limestone'
        return 'limestone' if role == 'bedding' else 'marble'

    def compose(self):
        pitch, nx, nz = self.layout()
        x, z = self.w/2, self.d/2
        fx, fz = nx*pitch/2, nz*pitch/2
        top = self.h-THICKNESS
        self.PALETTE = {'bedding': (153, 140, 119, 255), 'margin': (194, 177, 152, 255)}
        for a, b in _bond(-x, x, ceil(self.w/.55), False):
            for c, d in _bond(-z, z, ceil(self.d/.55), False):
                self.member('bedding', a, b, 0, top, c, d)
            for c, d in ((-z, -fz), (fz, z)):
                self.member('margin', a, b, top, self.h, c, d)
        for c, d in _bond(-fz, fz, ceil(2*fz/.55), False):
            for a, b in ((-x, -fx), (fx, x)):
                self.member('margin', a, b, top, self.h, c, d)
        dark = (43, 47, 48) if self.variant == VARIANTS[0] else (132, 63, 53)
        for role, i, j, a, b, c, d in self.surface():
            color = dark if role == 'dark_tessera' else (224, 215, 192)
            shade = (13*i+17*j+7*i*j) % 11
            self.PALETTE[role] = tuple(v+shade for v in color)+(255,)
            self.member(role, a, b, top, self.h, c, d, column=i, row=j)
        return self.document({'tessera_gauge': pitch, 'tessera_grid': [nx, nz],
                              'motif': verse(self.request)['motif']})


def substances_for(form):
    return {'marble', 'limestone', 'basalt'}


def build_document(request):
    return Tessellatum(request).compose()


def random_controls(product, rng):
    return {name: rng.uniform(*span) for name, span in SIZE.items()}


def rule_checks(document, form):
    mosaic = Tessellatum(document.request)
    expected = {(i, j): (role, ((a+b)/2, mosaic.h-THICKNESS/2, (c+d)/2),
                         (b-a, THICKNESS, d-c))
                for role, i, j, a, b, c, d in mosaic.surface()}
    pieces = [p for p in document.placements if p.role in ('light_tessera', 'dark_tessera')]
    actual = Counter((p.parameters.get('column'), p.parameters.get('row')) for p in pieces)
    bad = []
    for p in pieces:
        slot = (p.parameters.get('column'), p.parameters.get('row'))
        spec = expected.get(slot)
        if (actual[slot] != 1 or spec is None or p.role != spec[0]
                or any(abs(a-b) > 1e-7 for a, b in zip(p.position+p.dimensions, spec[1]+spec[2]))):
            bad.append(p.id)
    yield ('tessellatum_fitted_pattern', not bad and len(actual) == len(expected),
           'Every tessera fits its grid cell and motif.',
           'A tessera is missing, duplicated, displaced, or the wrong tone.', bad)
