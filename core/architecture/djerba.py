"""Djerban domestic masonry: a wing of whitewashed domed rooms."""
from math import ceil, cos, pi, sin
import sys

from .historic import Composer, _bond, hull, number
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('djerba', '1.0.0', 'Djerban Domed Wing Architect')
PRODUCT = STYLE = 'djerban-houch-wing'
SIZE = dict(width=(3.8, 5.2), height=(3.8, 5.1), depth=(7.6, 16))
PROFILES = ('shallow-cupola', 'tall-cupola')
VARIANTS = ('chalk-and-indigo', 'ivory-and-olive')
KINDS = dict(floor='floor', wall='wall', lintel='beam', squinch='roof', cupola='roof', crown='roof')
SUBSTANCES = dict(squinch='lime-plaster', cupola='lime-plaster', crown='lime-plaster')
FORMS = {PRODUCT: form(PRODUCT, 'Djerban courtyard wing with contiguous whitewashed cupolas.',
                       (4.4, 4.4, 9), VARIANTS, KINDS, size=SIZE, lines={'cupola': PROFILES})}
FLOOR, WALL, HALF_DOOR, HEAD = .12, .46, .48, 2.04
SECTORS = 16
BEARING, LINTEL = .16, .19


class HouchWing(Composer):
    module = sys.modules[__name__]
    SIZE = (3.8, 16)

    def layout(self):
        w, h, d = (number(v, k, *SIZE[k]) for k, v in zip(SIZE, (self.w, self.h, self.d)))
        count = max(2, round(d/(w*self.vary('cell-proportion', .06))))
        tall = verse(self.request)['cupola'] == PROFILES[1]
        rise = min(h-2.52, (1.52 if tall else 1.02)*self.vary('rise', .06))
        return w/2, h-rise, d/2, count

    def compose(self):
        x, spring, z, count = self.layout()
        warm = self.variant == VARIANTS[1]
        pale = (231, 217, 187) if warm else (236, 234, 221)
        self.PALETTE = {role: (*pale, 255) for role in KINDS}
        self.PALETTE.update(floor=(170, 151, 126, 255),
                            lintel=(108, 116, 73, 255) if warm else (58, 92, 142, 255))
        self.slab('floor', -x, x, -z, z, 0, FLOOR, module=.58)

        def run(a, b, c, d, low, high, face, side=False):
            u0, u1 = (c, d) if side else (a, b)
            for i, (y0,y1) in enumerate(_bond(low, high, ceil((high-low)/.29), False)):
                for j, (u,v) in enumerate(_bond(u0, u1, ceil((u1-u0)/.64), i%2)):
                    tone = self.pick(f'{face}-{a}-{c}-{i}-{j}', (0,-4,-2,2,4))
                    self.PALETTE['wall'] = tuple(k+tone for k in pale)+(255,)
                    self.member('wall', *((a,b,y0,y1,u,v) if side else (u,v,y0,y1,c,d)),
                                face=face, course=i)

        marks = [-z + 2*z*i/count for i in range(count+1)]
        for i, at in enumerate(marks):
            a = max(-z, at - (WALL/2 if i < count else WALL))
            b = min(z, at + (WALL/2 if i else WALL))
            if i == count:
                run(-x, x, a, b, FLOOR, spring, i)
                continue
            run(-x, -HALF_DOOR, a, b, FLOOR, HEAD, i)
            run(HALF_DOOR, x, a, b, FLOOR, HEAD, i)
            run(-x, -HALF_DOOR-BEARING, a, b, HEAD, HEAD+LINTEL, i)
            run(HALF_DOOR+BEARING, x, a, b, HEAD, HEAD+LINTEL, i)
            self.member('lintel', -HALF_DOOR-BEARING, HALF_DOOR+BEARING,
                        HEAD, HEAD+LINTEL, a, b, face=i)
            run(-x, x, a, b, HEAD+LINTEL, spring, i)
        for i, (a,b) in enumerate(zip(marks, marks[1:])):
            left = a + (WALL if i == 0 else WALL/2)
            right = b - (WALL if i == count-1 else WALL/2)
            run(-x, -x+WALL, left, right, FLOOR, spring, 'left', True)
            run(x-WALL, x, left, right, FLOOR, spring, 'right', True)

            # Square springing footprint, then inward corner courses and a
            # rounded upper vault. Interior bearings stop over the wall cores.
            half = (b-a)/2
            center = (a+b)/2
            rise = self.h-spring
            rings = [(0.,1.,1.), (.18,.90,.78), (.34,.79,0.)]
            rings += [(t, .79*(max(0.,1-((t-.34)/.66)**2)**.5), 0.)
                      for t in (.49,.63,.75,.85,.93,.975)]

            def point(k, ring, inside):
                t, scale, square = ring
                angle = 2*pi*k/SECTORS
                u, v = cos(angle), sin(angle)
                stretch = 1+square*(1/max(abs(u), abs(v))-1)
                inset = 1-WALL/max(x, half) if inside else 1.
                dx, dz = x*inset, half*inset
                return (dx*u*stretch*scale, spring+t*rise-(.135*t if inside else 0),
                        center+dz*v*stretch*scale)

            for j, (low, high) in enumerate(zip(rings, rings[1:])):
                role = 'squinch' if j < 2 else 'cupola'
                for k in range(SECTORS):
                    self.mesh(role, hull([point(q, r, inner) for q in (k,k+1)
                                          for r in (low,high) for inner in (False,True)]),
                              cell=i, course=j, sector=k, unit='voussoir')
            self.mesh('crown', hull([point(k,rings[-1],inner) for k in range(SECTORS)
                                     for inner in (False,True)]+[(0,self.h,center)]), cell=i)
        return self.document(dict(cells=count, dome_spring=spring, passage_width=2*HALF_DOOR))


def build_document(request):
    return HouchWing(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    count = HouchWing(document.request).layout()[-1]
    sectors = [(p.parameters['cell'], p.parameters['course'], p.parameters['sector'])
               for p in document.placements if p.role in ('squinch', 'cupola')]
    crowns = sorted(p.parameters['cell'] for p in document.placements if p.role == 'crown')
    expected = {(i,j,k) for i in range(count) for j in range(8) for k in range(SECTORS)}
    yield ('djerban_vault_cells', set(sectors) == expected and len(sectors) == len(expected)
           and crowns == list(range(count)), 'Every cell has complete courses and one cap.',
           'A vault course or cap is missing or duplicated.', [])
    blocked = [p.id for p in document.placements if p.role == 'wall'
               and isinstance(p.parameters['face'], int) and p.parameters['face'] < count
               and abs(p.position[0])-p.dimensions[0]/2 < HALF_DOOR-1e-7
               and p.position[1]-p.dimensions[1]/2 < HEAD-1e-7]
    lintels = sorted(p.parameters['face'] for p in document.placements if p.role == 'lintel'
                     and p.dimensions[0] >= 2*(HALF_DOOR+BEARING)-1e-7)
    yield ('djerban_clear_passages', not blocked and lintels == list(range(count)),
           'Fixed-width passages connect the chambers.', 'A passage is blocked or unlintelled.', blocked)
