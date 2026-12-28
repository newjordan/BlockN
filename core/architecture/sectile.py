"""Roman opus sectile: fitted octagonal stone panels and diamond insets."""
from collections import Counter
from math import ceil, floor, sqrt
import sys

from .historic import Composer, _bond, hull, number
from .schema import ArchitectInfo
from .sonnet import form, verse

ARCHITECT = ArchitectInfo('sectile', '1.0.0', 'Roman Cut-Stone Inlay Architect')
PRODUCT = STYLE = 'roman-opus-sectile-floor'
SIZE = {'width': (2.4, 7), 'height': (.12, .3), 'depth': (2.4, 9)}
VARIANTS = ('marble-and-basalt', 'marble-and-granite')
KINDS = dict(bedding='floor', border_flag='floor', octagonal_panel='floor', diamond_inset='floor')
FORMS = {PRODUCT: form(PRODUCT, 'A Roman cut-stone floor with octagonal panels and diamond insets.',
                       (4, .18, 5), VARIANTS, KINDS, size=SIZE,
                       lines={'inlay-rhythm': ('light-field', 'checkerboard')},
                       reroll_precision={'width': 2, 'height': 2, 'depth': 2})}


class Sectile(Composer):
    module = sys.modules[__name__]
    SIZE = (.12, 9)

    def layout(self):
        for name, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, name, *SIZE[name])
        pitch = .52*self.vary('panel-pitch', .12)
        return pitch, floor((self.w-.4)/pitch), floor((self.d-.4)/pitch)

    def panels(self, pitch, nx, nz):
        x, z = nx*pitch/2, nz*pitch/2
        cut = pitch/(2+sqrt(2))  # Straight and beveled sides have equal length.
        for j in range(nz):
            for i in range(nx):
                a, b = -x+i*pitch, -z+j*pitch
                p, c = pitch, cut
                yield 'octagonal_panel', i, j, [(a+u, b+v) for u, v in (
                    (c, 0), (p-c, 0), (p, c), (p, p-c), (p-c, p), (c, p), (0, p-c), (0, c))]
        for j in range(nz+1):
            for i in range(nx+1):
                a, b = -x+i*pitch, -z+j*pitch
                # Half diamonds along an edge; quarter diamonds at the corners.
                points = [(a+u, b+v) for u, v, keep in (
                    (-cut, 0, i>0), (0, -cut, j>0), (cut, 0, i<nx), (0, cut, j<nz)) if keep]
                if len(points) == 2:
                    points.append((a, b))
                yield 'diamond_inset', i, j, points

    def substance(self, role, kind):
        return {'bedding': 'limestone', 'border_flag': 'marble',
                'diamond_inset': self.accent, 'octagonal_panel': self.panel_stone}[role]

    def compose(self):
        pitch, nx, nz = self.layout()
        rhythm = verse(self.request)['inlay-rhythm']
        self.accent = 'granite' if self.variant == VARIANTS[1] else 'basalt'
        dark = (126, 62, 55) if self.accent == 'granite' else (49, 54, 58)
        self.panel_stone = 'marble'
        self.PALETTE = dict(bedding=(156, 142, 121, 255), border_flag=(194, 174, 143, 255))
        x, z = self.w/2, self.d/2
        fx, fz = nx*pitch/2, nz*pitch/2
        top = self.h-.045
        for a, b in _bond(-x, x, ceil(self.w/.65), False):
            for c, d in _bond(-z, z, ceil(self.d/.65), False):
                self.member('bedding', a, b, 0, top, c, d)
            for c, d in ((-z, -fz), (fz, z)):
                self.member('border_flag', a, b, top, self.h, c, d)
        for c, d in _bond(-fz, fz, ceil(2*fz/.65), False):
            for a, b in ((-x, -fx), (fx, x)):
                self.member('border_flag', a, b, top, self.h, c, d)
        for role, i, j, poly in self.panels(pitch, nx, nz):
            colored = role == 'diamond_inset' or (rhythm == 'checkerboard' and (i+j)%2 == 1)
            self.panel_stone = self.accent if colored else 'marble'
            # Keep the checkerboard accent lighter than its diamond insets.
            base = (tuple(v+38 for v in dark) if role == 'octagonal_panel' else dark) if colored else (219, 211, 190)
            shade = (i*17+j*11)%15
            self.PALETTE[role] = tuple(v+shade for v in base)+(255,)
            self.mesh(role, hull([(a, y, b) for a, b in poly for y in (top, self.h)]), panel_i=i, panel_j=j)
        return self.document({'inlay_rhythm': rhythm, 'panel_pitch': pitch, 'panel_grid': [nx, nz]})


def substances_for(form):
    return {'limestone', 'marble', 'basalt', 'granite'}


def build_document(request):
    return Sectile(request).compose()


def random_controls(product, rng):
    return {name: rng.uniform(*span) for name, span in SIZE.items()}


def rule_checks(document, form):
    arch = Sectile(document.request)
    _, nx, nz = arch.layout()
    expected = Counter((role, i, j) for role, w, d in (
        ('octagonal_panel', nx, nz), ('diamond_inset', nx+1, nz+1)) for i in range(w) for j in range(d))
    pieces = [p for p in document.placements if p.role in ('octagonal_panel', 'diamond_inset')]
    actual = Counter((p.role, p.parameters.get('panel_i'), p.parameters.get('panel_j')) for p in pieces)
    yield ('complete_stone_inlay', actual == expected, 'Each inlay position has exactly one stone.',
           'An octagon or diamond stone is missing, duplicated or in an unexpected grid position.',
           [p.id for p in pieces])
