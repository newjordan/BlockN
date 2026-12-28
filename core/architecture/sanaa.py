"""Old Sana'a-inspired brick tower house: stone base, qamariya and roof terrace."""
from collections import Counter
from math import ceil, cos, pi, sin
import sys

from .historic import Composer, _bond, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('sanaa', '1.0.0', "Sana'a Brick Tower House Architect")
PRODUCT = STYLE = 'sanaa-brick-tower-house'
SIZE = dict(width=(4.8, 8.4), height=(9., 17.), depth=(4.8, 9.6))
VARIANTS = ('russet-brick-and-white-gypsum', 'umber-brick-and-ivory-gypsum')
PROFILES = ('clear-fanlights', 'colored-fanlights')
KINDS = dict(base='wall', brick='wall', jamb='ornament', arch='ornament',
             fanlight='glazing', shutter='window', door='door', band='ornament',
             joist='beam', deck='floor', parapet='wall', tooth='ornament')
DEFAULT_SUBSTANCE = 'fired-clay-brick'
SUBSTANCES = dict(base='limestone', jamb='lime-plaster', arch='lime-plaster',
                  band='lime-plaster', fanlight='window-glass', shutter='oak', door='oak',
                  joist='oak', deck='oak')
FORMS = {PRODUCT: form(PRODUCT, 'Stone-based brick tower with gypsum-trimmed qamariya and a roof terrace.',
                       (6.4, 13., 7.2), VARIANTS, KINDS, size=SIZE,
                       lines={'fanlight': PROFILES})}
HALF, SILL, SPRING = .44, .78, 1.78
THICK = .28
ARCS = 8


class Sanaa(Composer):
    module = sys.modules[__name__]
    SIZE = (4.8, 17.)

    def layout(self):
        for key, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, key, *SIZE[key])
        top = self.h-1.08
        levels = int((top-2.48)/2.58)
        return levels, (top-2.48)/levels, top

    def faces(self):
        # Keep all decorative projections inside the requested plan envelope.
        x, z = self.w/2-.055, self.d/2-.055
        for name, axis, run, outer in (('front', 'x', x, -z), ('back', 'x', x, z),
                                       ('left', 'z', z-THICK, -x), ('right', 'z', z-THICK, x)):
            n = ceil(2*run/(2.5*self.vary('bay-target', .10)))
            yield name, axis, run, outer, n

    def compose(self):
        dark = self.variant == VARIANTS[1]
        brick = (132, 75, 54) if dark else (165, 89, 61)
        plaster = (229, 213, 184, 255) if dark else (247, 240, 222, 255)
        self.PALETTE = dict.fromkeys(KINDS, brick+(255,))
        self.PALETTE.update(dict.fromkeys(('band', 'arch', 'jamb', 'tooth'), plaster))
        self.PALETTE.update(base=(157, 146, 125, 255), shutter=(66, 85, 70, 255),
                            door=(87, 54, 32, 255), joist=(99, 71, 47, 255), deck=(144, 113, 81, 255))
        colored = verse(self.request)['fanlight'] == PROFILES[1]
        colors = ((60, 126, 146, 255), (212, 145, 69, 255), (115, 153, 119, 255))
        levels, storey, top = self.layout()
        for face, axis, run, outer, n in self.faces():
            sign = -1 if outer < 0 else 1

            def prism(role, points, a, b, **tags):
                self.mesh(role, oriented_profile(points, abs(b-a), axis, 0, (a+b)/2), face=face, **tags)

            def part(role, l, r, lo, hi, a=0, b=THICK, **tags):
                u, v = sorted((outer-sign*a, outer-sign*b))
                bounds = (l, r, lo, hi, u, v) if axis == 'x' else (u, v, lo, hi, l, r)
                self.member(role, *bounds, face=face, **tags)

            def courses(role, l, r, lo, hi, pitch, height):
                for j, (bottom, upper) in enumerate(_bond(lo, hi, ceil((hi-lo)/height), False)):
                    for k, (a, b) in enumerate(_bond(l, r, ceil((r-l)/pitch), j % 2)):
                        tone = self.pick(f'{face}-{l}-{lo}-{j}-{k}', (-7, 0, 7, 13, -12))
                        base = (157, 146, 125) if role == 'base' else brick
                        self.PALETTE[role] = tuple(c+tone for c in base)+(255,)
                        part(role, a, b, bottom, upper, course=j)

            if face == 'front':
                for l, r in ((-run, -.52), (.52, run)):
                    courses('base', l, r, 0, 1.94, .58, .29)
                part('door', -.52, .52, 0, 1.94, .12, .21)
                courses('base', -run, run, 1.94, 2.48, .58, .29)
            else:
                courses('base', -run, run, 0, 2.48, .58, .29)

            for level in range(levels):
                y = 2.48+storey*level
                part('band', -run, run, y, y+.095, -.055, .055, level=level)
                for bay, (l, r) in enumerate(_bond(-run, run, n, False)):
                    c = (l+r)/2
                    left, right = c-HALF, c+HALF
                    sill, spring = y+SILL, y+SPRING
                    courses('brick', l, left, y, y+storey, .42, .19)
                    courses('brick', right, r, y, y+storey, .42, .19)
                    courses('brick', left, right, y, sill, .42, .19)
                    part('shutter', left, right, sill, spring, .10, .17, level=level, bay=bay)
                    for edge in (left, right):
                        part('jamb', edge-.055, edge+.055, sill-.07, spring, -.027, .06)
                    part('jamb', left-.055, right+.055, sill-.07, sill, -.045, .06)
                    points = [(c+HALF*cos(pi*i/ARCS), spring+HALF*sin(pi*i/ARCS))
                              for i in range(ARCS+1)]
                    prism('brick', points+[(left, y+storey), (right, y+storey)], outer,
                          outer-sign*THICK, level=level, bay=bay)
                    for i, (a, b) in enumerate(zip(points, points[1:])):
                        def rim(p):
                            return (c+(p[0]-c)*(1+.09/HALF), spring+(p[1]-spring)*(1+.09/HALF))
                        prism('arch', [a,b,rim(b),rim(a)], outer+sign*.035, outer-sign*.035,
                              level=level, bay=bay, segment=i)
                        self.PALETTE['fanlight'] = colors[min(i, ARCS-1-i)%3] if colored else (150, 173, 166, 255)
                        prism('fanlight', [(c,spring),a,b], outer-sign*.10, outer-sign*.17,
                              level=level, bay=bay, segment=i)
            part('band', -run, run, top-.09, top+.035, -.055, .065, level=levels)
            courses('parapet', -run, run, top, top+.72, .43, .19)
            for l, r in _bond(-run, run, ceil(2*run/.62), False):
                pad = (r-l)*.18
                part('tooth', l+pad, r-pad, top+.72, self.h-.15, 0, .22)
                part('tooth', l+2*pad, r-2*pad, self.h-.15, self.h, 0, .22)

        x, z = self.w/2-.055, self.d/2-.055
        runs = _bond(-z+.16, z-.16, ceil((2*z-.32)/.68), False)
        for level in range(levels+1):
            y = 2.48+storey*level
            for t in [runs[0][0]]+[b for _, b in runs]:
                self.member('joist', -x+.12, x-.12, y-.24, y-.06, t-.055, t+.055, level=level)
            for l, r in _bond(-x+.12, x-.12, ceil((2*x-.24)/.29), False):
                for a, b in runs:
                    self.member('deck', l, r, y-.06, y, a, b, level=level)
        return self.document(dict(storeys=levels+1, upper_storey_height=storey,
                                  fanlight=verse(self.request)['fanlight'], terrace_height=top))


def build_document(request):
    return Sanaa(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    tower = Sanaa(document.request)
    levels, _, _ = tower.layout()
    expected = Counter((face, level, bay, segment) for face, _, _, _, n in tower.faces()
                       for level in range(levels) for bay in range(n) for segment in range(ARCS))
    for role in ('arch', 'fanlight'):
        members = [p for p in document.placements if p.role == role]
        actual = Counter(tuple(p.parameters.get(k) for k in ('face', 'level', 'bay', 'segment'))
                         for p in members)
        yield (f'complete_qamariya_{role}', actual == expected, 'All upper bays have complete fanlights.',
               'Missing or duplicated fanlight member.', [])
