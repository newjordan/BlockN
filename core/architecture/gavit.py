"""Armenian gavit: a four-pier stone vestibule lit through a central roof crown."""
from math import ceil, cos, pi, sin
import sys

from .historic import Voids, _bond, hull, oriented_profile
from .schema import ArchitectInfo
from .sonnet import Poem, controls_for, form

ARCHITECT = ArchitectInfo('gavit', '1.0.0', 'Armenian Four-Pier Gavit Architect')
PRODUCT = STYLE = 'armenian-four-pier-gavit'
VARIANTS = ('rose-tuff', 'honey-tuff-and-basalt')
CROWNS = ('flush-oculus', 'raised-oculus')
KINDS = dict(flags='floor', wall='wall', pier='column', voussoir='wall',
             roof='roof', coping='roof')
FLOOR, PORTAL_HALF = .18, .78
FORMS = {PRODUCT: form(PRODUCT, 'Four-pier Armenian vestibule with an open stone roof crown.',
                       (10., 7., 10.), VARIANTS, KINDS, lines={'crown': CROWNS},
                       size=dict(width=(8., 13.), height=(6., 8.), depth=(8., 13.)),
                       ratios={'width/depth': (.8, 1.25)})}
random_controls = controls_for(sys.modules[__name__])


class Gavit(Poem):
    module = sys.modules[__name__]
    SIZE = (6., 13.)

    def substance(self, role, kind):
        return 'basalt' if self.variant == VARIANTS[1] and role in {'flags', 'coping'} else 'tuff'

    def compose(self):
        honey = self.variant == VARIANTS[1]
        self.PALETTE = dict.fromkeys(KINDS, (185, 154, 113, 255) if honey else (165, 110, 101, 255))
        self.PALETTE.update(voussoir=(211, 178, 132, 255) if honey else (195, 132, 115, 255),
                            flags=(83, 82, 80, 255) if honey else (139, 108, 98, 255),
                            coping=(70, 71, 75, 255) if honey else (182, 126, 112, 255))
        x, z = self.w/2, self.d/2
        crown = .62 if self.line('crown') == CROWNS[1] else .16
        oculus = .72*self.vary('oculus', .12)
        roof_top = self.h-crown
        eave = roof_top-1.12
        t = .54
        self.slab('flags', -x, x, -z, z, 0, FLOOR, module=.73)
        portal = Voids(FLOOR)
        portal.arch(0, PORTAL_HALF, FLOOR, 1.96, .23, 'west-portal', 'voussoir')
        self.run('wall', 'x', 0, -z+t/2, 2*x, FLOOR, eave, t, portal)
        self.shell('wall', -x, x, -z, z, FLOOR, eave, t, faces='blr')

        # A square crossing inside the roughly square outer enclosure.
        p = .20*min(self.w, self.d)
        crossing_roof = eave+1.12*(min(x, z)-p)/(min(x, z)-oculus)
        spring = crossing_roof-.27-(p-.06)
        for i, u in enumerate((-p, p)):
            for j, v in enumerate((-p, p)):
                for lo, hi, side in ((FLOOR, FLOOR+.22, .86), (FLOOR+.22, spring-.21, .64),
                                     (spring-.21, spring, .82)):
                    self.ashlar('pier', (u, (lo+hi)/2, v), (side, hi-lo, side), pier=2*i+j)
        for axis in ('x', 'z'):
            for cross in (-p, p):
                inner, outer = p-.31, p-.06
                count = ceil(pi*outer/.37) | 1
                for k in range(count):
                    angles = [pi*j/count for j in (k, k+.5, k+1)]
                    polygon = [(r*cos(a), spring+r*sin(a))
                               for r, arc in ((outer, angles), (inner, angles[::-1])) for a in arc]
                    self.mesh('voussoir', oriented_profile(polygon, .56, axis, 0, cross),
                              crossing=True, axis=axis, cross=cross, unit='voussoir',
                              keystone=k == count//2)
                self.member('pier', -.24 if axis == 'x' else cross-.24,
                            .24 if axis == 'x' else cross+.24, crossing_roof-.28,
                            eave+1.12*((z if axis == 'x' else x)-p)/((z if axis == 'x' else x)-oculus)-.20,
                            cross-.24 if axis == 'x' else -.24, cross+.24 if axis == 'x' else .24,
                            crown_bearing=True)

        # Four trapezoidal slopes meet at mitred hips. Units share radial
        # joints in plan; alternate bands break bond along each slope.
        for face, span in enumerate((x, z, x, z)):
            def point(u, f, dy):
                a = (x+(oculus-x)*f)*(2*u-1)
                b = z+(oculus-z)*f
                y = eave+(roof_top-eave)*f+dy
                if face % 2:
                    b = (z+(oculus-z)*f)*(2*u-1)
                    a = x+(oculus-x)*f
                sign = -1 if face < 2 else 1
                return (a, y, sign*b) if face % 2 == 0 else (sign*a, y, b)

            bands = ceil(((x if face % 2 else z)-oculus)/.48)
            for row in range(bands):
                f0, f1 = row/bands, (row+1)/bands
                count = ceil(2*(span+(oculus-span)*f0)/.68)
                for a, b in _bond(0, 1, count, row % 2):
                    points = [point(u, f, dy) for u in (a, b) for f in (f0, f1) for dy in (-.22, 0)]
                    self.mesh('roof', hull(points), slope=face, course=row)
        self.shell('coping', -oculus-.26, oculus+.26, -oculus-.26, oculus+.26,
                   roof_top-.18, self.h, .26)
        return self.document(dict(crown=self.line('crown'), oculus=2*oculus, crossing_piers=4))


def build_document(request):
    return Gavit(request).compose()


def rule_checks(document, _form):
    piers = {p.parameters.get('pier') for p in document.placements if 'pier' in p.parameters}
    yield ('four_piers', piers == {0, 1, 2, 3}, 'Four piers define the crossing.',
           'The four-pier crossing is incomplete.', [])
    blocked = [p.id for p in document.placements if p.role in ('roof', 'coping')
               and all(abs(p.position[i]) < p.dimensions[i]/2-1e-7 for i in (0, 2))]
    yield ('open_oculus', not blocked, 'The centre of the roof is open to the sky.',
           'A roof member obstructs the central light.', blocked)
