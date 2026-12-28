"""Santorini-inspired limewashed dwelling with an elliptical masonry barrel."""
from collections import Counter
from math import ceil, cos, pi, sin
import sys

from .historic import Composer, _bond, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('santorini', '1.0.0', 'Santorini Barrel-Vault House Architect')
PRODUCT = STYLE = 'santorini-barrel-vault-house'
SIZE = dict(width=(3.6, 6.2), height=(3.5, 5.2), depth=(5., 12.))
PROFILES = ('low-barrel', 'high-barrel')
VARIANTS = ('whitewash-and-aegean-blue', 'creamwash-and-oxide-red')
KINDS = dict(footing='foundation', paving='floor', bearing='wall', endwall='wall',
             gable='wall', jamb='trim', lintel='beam', vault='roof')
SUBSTANCES = dict.fromkeys(KINDS, 'lime-plaster')
SUBSTANCES.update(footing='basalt', paving='basalt', vault='basalt', bearing='basalt', jamb='limestone', lintel='limestone')
FORMS = {PRODUCT: form(PRODUCT, 'Limewashed Santorini dwelling with a bonded barrel vault.',
                       (4.8, 4.3, 8.), VARIANTS, KINDS, size=SIZE,
                       lines={'vault-profile': PROFILES})}
WALL = .34
FLOOR = .16


class VaultHouse(Composer):
    module = sys.modules[__name__]
    SIZE = (3.5, 12.)

    def layout(self):
        for name, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, name, *SIZE[name])
        high = verse(self.request)['vault-profile'] == PROFILES[1]
        rise = min(self.h-2.48, self.w*(.36 if high else .23)*self.vary('vault-rise', .08))
        rows = ceil(pi*self.w/2/.36)
        return self.h-rise, rise, rows + rows % 2

    def geometry(self):
        spring, rise, rows = self.layout()
        x, z = self.w/2, self.d/2
        outer, inner = [], []
        for i in range(rows+1):
            t = pi*i/rows
            c, s = cos(t), sin(t) if 0 < i < rows else 0.
            outer.append((-x*c, spring+rise*s))
            inner.append((-(x-WALL)*c, spring+(rise-.24)*s))
        return outer, inner

    def vault_units(self):
        outer, inner = self.geometry()
        for i in range(len(outer)-1):
            polygon = [outer[i], outer[i+1], inner[i+1], inner[i]]
            for j, (a,b) in enumerate(_bond(-self.d/2, self.d/2, ceil(self.d/.64), i%2)):
                yield i, j, polygon, a, b

    def compose(self):
        spring, _, _ = self.layout()
        _, inner = self.geometry()
        x, z = self.w/2, self.d/2
        warm = self.variant == VARIANTS[1]
        skin = (229,215,180,255) if warm else (242,239,226,255)
        accent = (151,55,43,255) if warm else (29,88,149,255)
        self.PALETTE = dict.fromkeys(KINDS, skin)
        self.PALETTE.update(footing=(67,64,61,255), paving=(116,107,97,255),
                            jamb=accent, lintel=accent)
        self.slab('footing',-x,x,-z,z,0,.09,module=.86)
        self.slab('paving',-x,x,-z,z,.09,FLOOR,module=.55)
        courses = _bond(FLOOR,spring,ceil((spring-FLOOR)/.27),False)
        for side in (-1,1):
            l,r = sorted((side*x,side*(x-WALL)))
            for row,(y0,y1) in enumerate(courses):
                for a,b in _bond(-z,z,ceil(2*z/.71),row%2):
                    self.member('bearing',l,r,y0,y1,a,b)

        for side in (-1,1):
            za,zb = sorted((side*z,side*(z-WALL)))
            # Each end is fitted to the intrados rather than covering the barrel edge.
            for a,b in zip(inner, inner[1:]):
                points = [(a[0],spring),(b[0],spring),b,a]
                self.mesh('gable',oriented_profile(list(dict.fromkeys(points)),WALL,'x',0,(za+zb)/2))
            sill, head, opening = (FLOOR,2.18,.54) if side < 0 else (1.22,1.89,.43)
            limit = x-WALL
            for a,b,lo,hi in ((-limit, -opening-.12,FLOOR,spring),
                              (opening+.12,limit,FLOOR,spring),
                              (-opening-.12,opening+.12,head+.18,spring),
                              (-opening-.12,opening+.12,FLOOR,sill)):
                if hi <= lo:
                    continue
                for row,(y0,y1) in enumerate(_bond(lo,hi,ceil((hi-lo)/.27),False)):
                    for l,r in _bond(a,b,ceil((b-a)/.66),row%2):
                        self.member('endwall',l,r,y0,y1,za,zb)
            for a,b in ((-opening-.12,-opening),(opening,opening+.12)):
                for lo,hi in _bond(sill,head,ceil((head-sill)/.35),False):
                    self.member('jamb',a,b,lo,hi,za,zb)
            self.member('lintel',-opening-.12,opening+.12,head,head+.18,za,zb)

        # Narrow staggered wedge courses reproduce the masonry load path into the long walls.
        for i,j,poly,a,b in self.vault_units():
            self.mesh('vault',oriented_profile(poly,b-a,'x',0,(a+b)/2), course=i, stone=j)
        return self.document({'spring_height': spring, 'vault_courses': self.layout()[2]})


def substances_for(form):
    return set(SUBSTANCES.values())


def build_document(request):
    return VaultHouse(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    house = VaultHouse(document.request)
    vault = [p for p in document.placements if p.role == 'vault']

    def key(i,j,position,dimensions):
        return i,j,tuple(round(float(v),6) for v in (*position,*dimensions))

    expected = Counter()
    for i,j,poly,a,b in house.vault_units():
        xx,yy = zip(*poly)
        expected[key(i,j,((min(xx)+max(xx))/2,(min(yy)+max(yy))/2,(a+b)/2),
                     (max(xx)-min(xx), max(yy)-min(yy), b-a))] += 1
    actual = Counter(key(p.parameters.get('course'),p.parameters.get('stone'),p.position,p.dimensions)
                     for p in vault)
    yield ('barrel_bond', actual == expected, 'The staggered barrel courses are complete.',
           'The barrel has missing, repeated, or misplaced wedges.', [p.id for p in vault])
    blocked = [p.id for p in document.placements
               if abs(p.position[0]) < p.dimensions[0]/2+.53-1e-6
               and abs(p.position[1]-1.17) < p.dimensions[1]/2+1.-1e-6
               and abs(p.position[2]+house.d/4) < p.dimensions[2]/2+house.d/4-1e-6]
    yield ('clear_entry', not blocked, 'The entry into the vaulted room is open.',
           'A member blocks the entry into the vaulted room.', blocked)
