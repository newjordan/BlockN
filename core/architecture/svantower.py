"""Svan tower-house study: battered masonry and a projecting arcaded crown."""
from math import ceil
import sys

from .historic import Composer, Voids, _bond, hull, number
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('svantower', '1.0.0', 'Svan Tower House Architect')
PRODUCT = STYLE = 'svan-stone-tower-house'
SIZE = dict(width=(4.8, 7.), height=(13., 21.), depth=(4.8, 7.))
PROFILES = ('paired-lights', 'triple-lights')
VARIANTS = ('grey-limestone-and-slate', 'warm-sandstone-and-slate')
KINDS = dict(wall='wall', crown='wall', arch='wall', corbel='wall', slate='roof', cap='roof')
FORMS = {PRODUCT: form(PRODUCT, 'Battered Svan masonry tower with a projecting arcaded top storey.',
                       (5.8, 17., 6.2), VARIANTS, KINDS, size=SIZE,
                       lines={'crown': PROFILES})}


class SvanTower(Composer):
    module = sys.modules[__name__]
    SIZE = (4.8, 21.)

    def substance(self, role, kind):
        if kind == 'roof':
            return 'slate'
        return 'limestone' if self.variant == VARIANTS[0] else 'sandstone'

    def layout(self):
        w, h, d = (number(value, axis, *SIZE[axis])
                   for axis, value in zip(SIZE, (self.w, self.h, self.d)))
        taper = self.vary('batter', .10)*.82
        eave = h - self.vary('roof-rise', .13)*1.2
        crown = eave - 1.72
        return w/2, d/2, taper, crown, eave

    @staticmethod
    def faces(x, z, t):
        # The long faces own the corner stones; the returns butt into them.
        return [('x', sign*(z-t/2), x) for sign in (-1, 1)] + [
            ('z', sign*(x-t/2), z-t) for sign in (-1, 1)]

    def lights(self, reach):
        n = 2 if verse(self.request)['crown'] == PROFILES[0] else 3
        return [(2*i+1-n)*reach/n for i in range(n)]

    def compose(self):
        x, z, taper, crown, eave = self.layout()
        warm = self.variant == VARIANTS[1]
        stone = (162, 129, 104, 255) if warm else (131, 137, 133, 255)
        trim = (191, 155, 121, 255) if warm else (161, 167, 157, 255)
        self.PALETTE = dict(wall=stone, crown=stone, corbel=trim, arch=trim,
                            slate=(73, 82, 91, 255), cap=(85, 91, 98, 255))
        t = .54

        def batter(vertices):
            out = vertices.copy()
            out[:, 0] *= 1-(1-taper)*out[:, 1]/crown
            out[:, 2] *= 1-(1-taper)*out[:, 1]/crown
            return out

        for face, (axis, cross, reach) in enumerate(self.faces(x, z, t)):
            openings = Voids(0.)
            if face == 0:
                openings.rect(0, 1.10, 2.12, 1.90, 'raised-entry')
            for level in range(1, ceil((crown-5.3)/2.9)):
                openings.rect(0, .32, 4.45+2.9*level, .63, f'light-{level}')
            self.run('wall', axis, 0, cross, 2*reach, 0, crown, t, openings, warp=batter, face=face)

        cx, cz = x*taper+.18, z*taper+.18
        for face, (axis, cross, reach) in enumerate(self.faces(cx, cz, t)):
            for a,b in _bond(-reach, reach, ceil(2*reach/.63), False):
                u = (a+b)/2
                sign = 1 if cross > 0 else -1
                for row, projection in enumerate((.10,.21)):
                    low,high = sorted((cross-sign*.08, cross+sign*projection+sign*.06))
                    ya = crown-.38+row*.19
                    box = (u-.13,u+.13,ya,ya+.19,low,high) if axis == 'x' else (
                        low,high,ya,ya+.19,u-.13,u+.13)
                    self.member('corbel', *box, face=face, course=row)
            openings = Voids(crown)
            for i, u in enumerate(self.lights(reach)):
                openings.arch(u, .23, crown+.37, crown+.94, .13, f'crown-{face}-{i}', 'arch')
            self.run('crown', axis, 0, cross, 2*reach, crown, eave, t, openings, face=face)

        # Each slate course follows the four hip faces; neighboring hips share
        # their corner lines, not overlapping rectangular tile slabs.
        rows = ceil((self.h-eave)/.19)
        for face in range(4):
            for row in range(rows):
                a,b = row/rows, (row+1)/rows
                width = cx if face < 2 else cz
                for lo,hi in _bond(-1, 1, ceil(2*(width*(1-a)+.22*a)/.42), bool(row%2)):
                    vertices = []
                    for f in (a,b):
                        rx,rz = cx*(1-f)+.22*f, cz*(1-f)+.22*f
                        y = eave+(self.h-.09-eave)*f
                        for u in (lo,hi):
                            for thick in (0,.075):
                                vertices.append((u*rx,y-thick,(-1 if face == 0 else 1)*rz) if face < 2 else
                                                ((-1 if face == 2 else 1)*rx,y-thick,u*rz))
                    self.mesh('slate', hull(vertices), face=face, course=row)
        self.member('cap', -.22,.22,self.h-.09,self.h,-.22,.22)
        return self.document(dict(batter=taper, crown_base=crown, eave=eave))


def build_document(request):
    return SvanTower(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def substances_for(form):
    return {'limestone', 'sandstone', 'slate'}


def rule_checks(document, form):
    tower = SvanTower(document.request)
    x,z,taper,crown,_ = tower.layout()
    for face,(axis,cross,reach) in enumerate(tower.faces(x*taper+.18,z*taper+.18,.54)):
        u,v = (0,2) if axis == 'x' else (2,0)
        parts = [p for p in document.placements if p.role in {'crown','arch','corbel'}]
        for i,center in enumerate(tower.lights(reach)):
            clear = {u:(center-.17,center+.17),1:(crown+.40,crown+.90),v:(cross-.26,cross+.26)}
            blocked = [p.id for p in parts if all(
                p.position[k]+p.dimensions[k]/2 > a+1e-6 and
                p.position[k]-p.dimensions[k]/2 < b-1e-6 for k,(a,b) in clear.items())]
            arches = [p for p in parts if p.role == 'arch' and p.parameters.get('opening_id') == f'crown-{face}-{i}']
            yield (f'crown_light_{face}_{i}', not blocked and {p.parameters.get('course') for p in arches} == set(range(5)) and len(arches) == 5,
                   'The crown light is open beneath its masonry arch.',
                   'A crown light is blocked or its arch is incomplete.', blocked)
