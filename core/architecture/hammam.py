"""Ottoman-inspired neighborhood bath with a pierced dome and barrel-vaulted wings."""
from math import ceil, cos, pi, sin
import sys

from .historic import Voids, _bond, hull
from .schema import ArchitectInfo
from .sonnet import Poem, controls_for, form, verse

ARCHITECT = ArchitectInfo('hammam', '1.0.0', 'Ottoman Hammam Architect')
PRODUCT = STYLE = 'ottoman-domed-hammam'
VARIANTS = ('ashlar-and-red-brick', 'striped-stone-and-umber-brick')
LIGHTS = ('four-skylights', 'eight-skylights')
DOOR = 1.20
KINDS = dict(paving='floor', wall='wall', gable='wall', transition='roof',
             barrel='roof', dome='roof', crown='roof')
FORMS = {PRODUCT: form(PRODUCT, 'Bath suite with two barrel vaults and a pierced masonry dome.',
                       (7., 7., 16.), VARIANTS, KINDS,
                       size={'width': (5., 10.), 'height': (5.5, 10.), 'depth': (12., 25.)},
                       ratios={'depth/width': (1.8, 2.8)}, lines={'dome-lights': LIGHTS})}
random_controls = controls_for(sys.modules[__name__])


class Hammam(Poem):
    module = sys.modules[__name__]
    SIZE = (5., 25.)

    def substance(self, role, kind):
        return 'fired-clay-brick' if role in ('barrel', 'dome', 'crown') else 'limestone'

    def compose(self):
        striped = self.variant == VARIANTS[1]
        stone = (199, 177, 144) if striped else (210, 193, 159)
        brick = (131, 83, 62) if striped else (170, 95, 67)
        self.PALETTE = dict.fromkeys(KINDS, (*stone, 255)) | {'paving': (146, 135, 111, 255)}
        a, b = self.w/2, self.d/2
        floor, wall = .16, .44
        spring = self.h*.49*self.vary('springing', .04)
        shift = (b-a)*self.pick('room-balance', (-.12, 0, .12))
        front, rear = shift-a, shift+a
        cuts = (-b+wall/2, front, rear, b-wall/2)
        doors = (0., .60, -.60)
        self.slab('paving', -a, a, -b, b, 0, floor, module=.68)
        for sign in (-1, 1):
            self.run('wall', 'z', 0, sign*(a-wall/2), self.d-2*wall,
                     floor, spring, wall)
        for i, z in enumerate(cuts):
            void = Voids(floor)
            if i < len(doors):
                void.rect(doors[i], DOOR, floor, 2.10, f'door-{i}')
            self.run('wall', 'x', 0, z, self.w if i in (0, 3) else self.w-2*wall,
                     floor, spring, wall, voids=void, section=i)
        if striped:
            for p in self.placements:
                if p.role == 'wall' and p.parameters.get('course', 0) % 4 in (2, 3):
                    p.material = (149, 118, 90, 255)

        # Wedge bricks sit on the long walls. Each wing has a separate run
        # of broken joints and masonry end closures, not a filled roof mass.
        r = a-.32
        n = 2*ceil(pi*(r+.22)/.56)
        rise = min(.67*r, .32*self.h)

        def arch_point(k, outer):
            t = pi*k/n
            return (-(r+.22*outer)*cos(t), spring+(rise+.22*outer)*sin(t))

        for wing, (lo, hi) in enumerate(((-b, front), (rear, b))):
            for k in range(n):
                profile = [arch_point(j, outer) for j in (k, k+1) for outer in (0, 1)]
                inner = [arch_point(j, 0) for j in (k, k+1)]
                self.PALETTE['barrel'] = (*(c+(k%4-1)*4 for c in brick), 255)
                for bay, (z0, z1) in enumerate(_bond(lo, hi, ceil((hi-lo)/.53), bool(k%2))):
                    self.mesh('barrel', hull([(x, y, z) for x, y in profile for z in (z0, z1)]),
                              wing=wing, radial_row=k, bay=bay)
                for end in (lo, hi):
                    center = max(lo+wall/2, min(hi-wall/2, end))
                    self.mesh('gable', hull([(x, y, z) for x, yp in inner for y in (spring, yp)
                                             for z in (center-wall/2, center+wall/2)]), wing=wing)

        # Cut masonry segments close the corners between square walls and
        # circular springing. Their inner edges match the dome's polygon.
        base = spring+.25
        radius = a-.19
        sectors = 8*ceil(2*pi*radius/(8*.53))
        turn = 2*pi/sectors
        for k in range(sectors):
            points = []
            for t in (k*turn, (k+1)*turn):
                x, z = cos(t), sin(t)
                edge = (a-.045)/max(abs(x), abs(z))
                points += [(x*s, y, shift+z*s) for s in (radius-.22, edge) for y in (spring, base)]
            self.mesh('transition', hull(points), sector=k)

        light_count = 4 if self.line('dome-lights') == LIGHTS[0] else 8
        rows = max(8, ceil((self.h-base)/.30))
        light_row = rows//2
        crown_base = self.h-.12

        def station(j):
            t = 1.54*j/rows
            return base+(crown_base-base)*sin(t)/sin(1.54), radius*cos(t)

        for row in range(rows):
            y0, r0 = station(row)
            y1, r1 = station(row+1)
            offset = .5*(row%2) if row < rows-1 else 0
            for k in range(sectors):
                slot = row == light_row and k % (sectors//light_count) == 0
                spans = ((0., .16), (.84, 1.)) if slot else ((0., 1.),)
                for f0, f1 in spans:
                    self.PALETTE['dome'] = (*(c+self.pick(f'brick:{row}:{k}', (-5, 0, 4, 8))
                                              for c in brick), 255)
                    self.mesh('dome', hull([(r*cos(t), y, shift+r*sin(t))
                                            for y, outer in ((y0, r0), (y1, r1))
                                            for r in (max(.023, outer-.22), outer)
                                            for t in ((k+offset+f0)*turn, (k+offset+f1)*turn)]),
                              row=row, sector=k, skylight_jamb=slot)
        self.PALETTE['crown'] = (*brick, 255)
        self.mesh('crown', hull([(radius*cos(1.54)*cos(k*turn), crown_base, shift+radius*cos(1.54)*sin(k*turn))
                                 for k in range(sectors)] + [(0, self.h, shift)]))
        return self.document(dict(door_width=DOOR, dome_lights=light_count))


def build_document(request):
    return Hammam(request).compose()


def rule_checks(document, form):
    pieces = document.placements
    lights = {(p.parameters['row'], p.parameters['sector']) for p in pieces
              if p.role == 'dome' and p.parameters['skylight_jamb']}
    expected = 4 if verse(document.request)['dome-lights'] == LIGHTS[0] else 8
    yield ('skylights', len(lights) == expected, 'Dome has the requested skylights.',
           'Dome skylight count is wrong.', [])
    yield ('vaulted_wings', {p.parameters['wing'] for p in pieces if p.role == 'barrel'} == {0, 1},
           'Both wings have barrel vaults.', 'A barrel vault is missing.', [])
