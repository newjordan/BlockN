"""Puno Altiplano putuco: a sod-walled room closed by a corbelled crown."""
from collections import Counter
from math import ceil
import sys

from .historic import Composer, _bond, number
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('putuco', '1.0.0', 'Puno Altiplano Putuco Architect')
PRODUCT = STYLE = 'puno-altiplano-putuco'
SIZE = dict(width=(3., 5.), height=(3.2, 5.6), depth=(3., 5.))
PROFILES = ('straight-corbel', 'rounded-shoulder')
VARIANTS = ('golden-sod', 'grey-brown-sod')
KINDS = dict(wall='wall', corbel='roof', cap='roof', lintel='beam')
DEFAULT_SUBSTANCE = 'earth-fill'
SUBSTANCES = dict(lintel='softwood')
FORMS = {PRODUCT: form(PRODUCT, 'Altiplano sod shelter with a low entrance and a closed corbelled crown.',
                       (4., 4.4, 4.2), VARIANTS, KINDS, size=SIZE, lines={'crown': PROFILES})}
THICKNESS = .38
DOOR_HALF = .36
DOOR_TOP = 1.42


class Putuco(Composer):
    module = sys.modules[__name__]
    SIZE = (3., 5.6)

    def rings(self):
        for key, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, key, *SIZE[key])
        shoulder = max(DOOR_TOP+.21, self.h*.43*self.vary('shoulder', .10))
        x, z = self.w/2, self.d/2
        low_rows = ceil(DOOR_TOP/.16)
        upper_rows = ceil((shoulder-DOOR_TOP)/.16)
        for i in range(low_rows):
            yield ('wall', i, x, z, DOOR_TOP*i/low_rows, DOOR_TOP*(i+1)/low_rows)
        for i in range(upper_rows):
            yield ('wall', low_rows+i, x, z, DOOR_TOP+(shoulder-DOOR_TOP)*i/upper_rows,
                   DOOR_TOP+(shoulder-DOOR_TOP)*(i+1)/upper_rows)
        exponent = 1.24 if verse(self.request)['crown'] == PROFILES[1] else 1.
        rise = self.h-.15-shoulder
        n = max(ceil(rise/.16), ceil(exponent*(max(x,z)-.47)/.135))
        for i in range(n+1):
            shrink = (i/n)**exponent
            yield ('corbel', low_rows+upper_rows+i, x-(x-.47)*shrink, z-(z-.47)*shrink,
                   shoulder+rise*i/(n+1), shoulder+rise*(i+1)/(n+1))

    def units(self):
        for role, row, x,z,lo,hi in self.rings():
            t = THICKNESS
            is_open = role == 'wall' and lo < DOOR_TOP
            # Alternate which direction owns the corners; alternate the bed joints too.
            cross_x = x-t if row % 2 and not is_open else x
            cross_z = z if row % 2 and not is_open else z-t
            for sign in (-1,1):
                z0,z1 = sorted((sign*z, sign*(z-t)))
                notch = DOOR_HALF+.13 if lo == DOOR_TOP else DOOR_HALF
                spans = ((-cross_x,-notch),(notch,cross_x)) if sign < 0 and (
                    is_open or lo == DOOR_TOP) else ((-cross_x,cross_x),)
                for a,b in spans:
                    for u,v in _bond(a,b,ceil((b-a)/.48),row % 2):
                        yield role, row, (u,v,lo,hi,z0,z1)
                if sign < 0 and lo == DOOR_TOP:
                    yield 'lintel', row, (-notch,notch,lo,hi,z0,z1)
                x0,x1 = sorted((sign*x, sign*(x-t)))
                for a,b in _bond(-cross_z,cross_z,ceil(2*cross_z/.48),row % 2):
                    yield role, row, (x0,x1,lo,hi,a,b)
        yield 'cap', -1, (-.24,.24,self.h-.15,self.h,-.24,.24)

    def compose(self):
        sod = (148,117,74) if self.variant == VARIANTS[0] else (112,103,87)
        for i, (role, row, bounds) in enumerate(self.units()):
            shade = self.vary(f'sod-unit-{i}', .10)
            self.PALETTE = {role: (85,63,42,255) if role == 'lintel' else
                            (*[round(c*shade) for c in sod],255)}
            self.member(role, *bounds, course=row)
        return self.document(dict(crown=verse(self.request)['crown'], doorway=(2*DOOR_HALF, DOOR_TOP),
                                  wall_thickness=THICKNESS))


def build_document(request):
    return Putuco(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    def key(role, position, dimensions):
        return role, tuple(round(v, 7) for v in (*position, *dimensions))

    roof = {'corbel', 'cap'}
    architect = Putuco(document.request)
    expected = Counter(key(role, ((u+v)/2, (lo+hi)/2, (a+b)/2), (v-u, hi-lo, b-a))
                       for role, _, (u,v,lo,hi,a,b) in architect.units() if role in roof)
    actual = Counter()
    blocked = []
    for p in document.placements:
        x,y,z = p.position
        a,b,c = (v/2 for v in p.dimensions)
        if p.role in roof:
            actual[key(p.role, p.position, p.dimensions)] += 1
        if abs(x)-a < DOOR_HALF-1e-6 and y-b < DOOR_TOP-1e-6 and z-c < -architect.d/2+THICKNESS-1e-6:
            blocked.append(p.id)
    yield ('closed_corbel_crown', actual == expected, 'All bearing courses and the closing cap are present.',
           'A crown unit is missing, displaced, or duplicated.', [])
    yield ('clear_low_entrance', not blocked, 'The entrance is clear below its lintel.',
           'A member crosses the entrance.', blocked)
