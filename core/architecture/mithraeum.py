"""Roman Mithraic meeting hall, exposed at the entrance in section."""
from collections import Counter
from math import ceil, cos, pi, sin
import sys

from .historic import Composer, _bond, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('mithraeum', '1.0.0', 'Roman Mithraeum Architect')
PRODUCT = STYLE = 'roman-barrel-vaulted-mithraeum'
SIZE = dict(width=(4, 6.4), height=(3.5, 5.2), depth=(6, 16))
VARIANTS = ('tuff-and-red-brick', 'limestone-and-buff-brick')
PROFILES = ('segmental', 'round-headed')
KINDS = dict(paving='floor', wall='wall', bench='wall', coping='floor',
             vault='roof', end_infill='wall', plinth='wall')
FORMS = {PRODUCT: form(PRODUCT, 'Barrel-vaulted Roman meeting hall with opposed raised benches.',
                       (5, 4.4, 10), VARIANTS, KINDS, size=SIZE,
                       lines={'vault-profile': PROFILES})}
FLOOR, WALL, SHELL, SEAT = .20, .40, .28, .56


class Mithraeum(Composer):
    module = sys.modules[__name__]
    SIZE = (3.5, 16)

    def layout(self):
        for name, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, name, *SIZE[name])
        half = self.w/2
        rounded = verse(self.request)['vault-profile'] == PROFILES[1]
        rise = min(half, self.h-2.15)*(1 if rounded else .64)
        aisle = .86*self.vary('aisle-half-width', .10)
        rings = ceil(self.d/(.48*self.vary('brick-pitch', .12)))
        sectors = 2*ceil((half+rise)/.65)
        return self.h-rise, rise, aisle, rings, sectors

    def substance(self, role, kind):
        if role in ('vault', 'end_infill'):
            return 'fired-clay-brick'
        if role in ('paving', 'coping', 'plinth') or self.variant == VARIANTS[1]:
            return 'limestone'
        return 'tuff'

    def compose(self):
        spring, rise, aisle, rings, sectors = self.layout()
        x, z = self.w/2, self.d/2
        self.PALETTE = {'vault': (165, 86, 62, 255) if self.variant == VARIANTS[0]
                        else (191, 151, 102, 255), 'coping': (175, 162, 139, 255)}
        self.PALETTE['end_infill'] = self.PALETTE['vault']
        self.slab('paving', -x, x, -z, z, 0, FLOOR, module=.70)

        def masonry(role, a, b, c, d, low, high, axis):
            self.ashlar(role, ((a+b)/2, (low+high)/2, (c+d)/2),
                        (b-a, high-low, d-c), axis=axis)

        for a, b, c, d in ((-x, WALL-x, WALL-x, -aisle), (x-WALL, x, aisle, x-WALL)):
            masonry('wall', a, b, -z, z, FLOOR, spring, 'z')
            self.slab('bench', c, d, -z+.55, z-.95, FLOOR, SEAT-.10, module=.63)
            self.slab('coping', c, d, -z+.55, z-.95, SEAT-.10, SEAT, module=.72)
        masonry('wall', WALL-x, x-WALL, z-WALL, z, FLOOR, spring, 'x')
        self.member('plinth', -.55, .55, FLOOR, .44, z-1.04, z-WALL)
        self.member('plinth', -.42, .42, .44, .83, z-.88, z-WALL)

        def points(radius, crown):
            return [(radius*cos(pi*j/sectors), spring+crown*sin(pi*j/sectors))
                    for j in range(sectors+1)]

        outer = points(x, rise)
        inner = points(x-WALL, rise-SHELL)
        host = self.host('vault')
        rear_host = self.host('end_infill')
        infill_courses = ceil(max(x-WALL, rise-SHELL)/.42)
        for j in range(sectors):
            # Adjacent radial runs break their longitudinal joints by half a unit.
            section = [inner[j], outer[j], outer[j+1], inner[j+1]]
            for k, (a, b) in enumerate(_bond(-z, z, rings, bool(j%2))):
                self.stone('vault', oriented_profile(section, b-a, 'x', 0, (a+b)/2),
                           host, j, wedge=k, unit_role='voussoir')
            # Radial brick infill closes only the far end of the section.
            def inset(point, k):
                t = k/infill_courses
                return (point[0]*t, spring+(point[1]-spring)*t)

            for k in range(infill_courses):
                panel = [inset(inner[j], k), inset(inner[j], k+1), inset(inner[j+1], k+1)]
                if k:
                    panel.append(inset(inner[j+1], k))
                self.stone('end_infill', oriented_profile(panel, WALL, 'x', 0, z-WALL/2),
                           rear_host, k, sector=j)
        return self.document(dict(spring_height=spring, vault_rise=rise, aisle_width=2*aisle,
                                  vault_sectors=sectors, vault_bond_units=rings))


def build_document(request):
    return Mithraeum(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def substances_for(form):
    return {'tuff', 'limestone', 'fired-clay-brick'}


def rule_checks(document, form):
    hall = Mithraeum(document.request)
    _, _, aisle, rings, sectors = hall.layout()
    vault = [p for p in document.placements if p.role == 'vault']
    actual = Counter((p.parameters.get('course'), p.parameters.get('wedge')) for p in vault)
    expected = Counter((j, k) for j in range(sectors) for k in range(rings+j%2))
    yield ('mithraeum_vault_bond', actual == expected, 'Every radial run has a complete brick bond.',
           'A vault wedge is missing or duplicated.', [p.id for p in vault])
    lo = (-aisle+.02, FLOOR+.02, -hall.d/2)
    hi = (aisle-.02, 2.10, hall.d/2-1.06)
    blockers = [p.id for p in document.placements if all(c+s/2 > a+1e-6 and c-s/2 < b-1e-6
                for c, s, a, b in zip(p.position, p.dimensions, lo, hi))]
    yield ('mithraeum_aisle', not blockers, 'The aisle is clear up to the sanctuary.',
           'A member obstructs the central aisle.', blockers)
