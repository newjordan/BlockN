"""Haut-Doubs farm smokehouse: an open, board-built tuyé through a gable roof."""
from math import ceil
import sys

from .historic import Composer, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('tuye', '1.0.0', 'Haut-Doubs Tuyé Smokehouse Architect')
PRODUCT = STYLE = 'haut-doubs-tuye-smokehouse'
SIZE = dict(width=(6.4, 10.), height=(7.4, 10.), depth=(8., 16.))
VARIANTS = ('limewashed-stone-and-slate', 'warm-limestone-and-tile')
PROFILES = ('square-throat', 'broad-throat')
KINDS = dict(wall='wall', gable='wall', sill='beam', jamb='column', lintel='beam',
             rafter='beam', roof='roof', smoke_post='column', smoke_sill='beam',
             smoke_board='wall', smoke_rib='beam', hearth='floor')
DEFAULT_SUBSTANCE = 'softwood'
SUBSTANCES = dict(wall='limestone', sill='limestone', hearth='limestone', roof='slate')
FORMS = {PRODUCT: form(PRODUCT, 'Limestone farm smokehouse with a hollow pyramidal timber tuyé.',
                       (7.6, 8.6, 11.), VARIANTS, KINDS, size=SIZE, lines={'throat': PROFILES})}


class Tuye(Composer):
    module = sys.modules[__name__]
    SIZE = (6.4, 16.)

    def substance(self, role, kind):
        if role == 'roof' and self.variant == VARIANTS[1]:
            return 'clay-roof-tile'
        return super().substance(role, kind)

    def layout(self):
        w, h, d = (number(v, key, *SIZE[key]) for key, v in zip(SIZE, (self.w, self.h, self.d)))
        throat = .34 if verse(self.request)['throat'] == PROFILES[0] else .52
        base, start = 1.50*self.vary('hood-footprint', .095), 2.28
        eave, ridge = 2.92, (h-1.55)*self.vary('ridge', .035)
        taper = (base-throat)/(h-start)
        slope = (ridge-eave)/(w/2)
        cut = (base-taper*(ridge-start))/(1-taper*slope)
        return w, h, d, throat, base, start, eave, ridge, taper, slope, cut

    def compose(self):
        w,h,d,throat,base,start,eave,ridge,taper,slope,cut = self.layout()
        pale = self.variant == VARIANTS[0]
        timber = (102,79,60,255) if pale else (79,52,38,255)
        self.PALETTE = dict.fromkeys(KINDS, timber)
        self.PALETTE.update(wall=(201,195,176,255) if pale else (170,148,119,255),
                            roof=(68,77,85,255) if pale else (133,76,55,255),
                            smoke_board=(95,75,61,255) if pale else (116,81,53,255),
                            sill=(155,151,139,255), hearth=(119,110,95,255))
        wx, dz, stone = w/2-.32, d/2-.32, .32
        door = dict(id='entry', center=0., width=1.16, sill=0., height=2.03)
        front = -dz+stone/2
        for sign in (-1, 1):
            z = sign*(dz-stone/2)
            self.ashlar('wall', (0,eave/2,z), (2*wx,eave,stone),
                        [door] if sign < 0 else (), axis='x')
            # Vertical boarding is spliced at common horizontal framing levels.
            n = ceil(wx/.22)
            levels = ceil((ridge-.05-eave)/2.1)
            step = (ridge-.05-eave)/levels
            for side in (-1, 1):
                for course in range(levels):
                    y0, y1 = eave+course*step, eave+(course+1)*step
                    reach = (ridge-.05-y0)/slope
                    end = min(wx, reach)
                    for i in range(n):
                        a,b = wx*i/n,min(end,wx*(i+1)/n)
                        if b-a <= .003:
                            continue
                        top = lambda x: min(y1, ridge-.05-slope*x)
                        bend = (ridge-.05-y1)/slope
                        xs = [b, bend, a] if a < bend < b else [b, a]
                        poly = [(side*a,y0),(side*b,y0)]
                        poly.extend((side*x,top(x)) for x in xs if top(x)-y0 > 1e-8)
                        self.mesh('gable', oriented_profile(poly, .10, 'x', 0, z), course=course)
        self.member('lintel', -.72,.72,2.03,2.17,front-.16,front+.16)
        for s in (-1,1):
            x = s*(wx-stone/2)
            n = max(2, ceil((2*dz-.64)/3.8))
            centers = [(i+.5)*(2*dz-.64)/n-dz+.32 for i in range(n)]
            # Leave the rear half of the smoke room darker and close the side
            # bays with stone; windows occur only in the front working zone.
            lights = [dict(id=f'light-{i}', center=z, width=.70, sill=1.10, height=.84)
                      for i,z in enumerate(centers) if z < -.3]
            self.ashlar('wall', (x,eave/2,0), (stone,eave,2*dz-.64), lights, axis='z')
            for light in lights:
                z = light['center']
                self.member('sill',x-.17,x+.17,1.,1.10,z-.39,z+.39)
                self.member('lintel',x-.16,x+.16,1.94,2.07,z-.45,z+.45)
                for edge in (-1,1):
                    self.member('jamb',x-.15,x+.15,1.10,1.94,z+edge*.318-.032,z+edge*.318+.032)
        for s in (-1,1):
            end = d/2
            def roof_point(x, z):
                return (s*x, ridge-slope*x, z)

            def plane(coords):
                self.roof_plane('roof', [roof_point(*p) for p in coords], thickness=.045,
                                course=.37, piece=.41, rafter='rafter', spacing=.86)

            z_cut = base-taper*(ridge-slope*cut-start)
            z_ridge = base-taper*(ridge-start)
            plane([(w/2,-end),(cut,-end),(cut,end),(w/2,end)])
            for side in (-1,1):
                plane([(0,side*z_ridge),(cut,side*z_cut),(cut,side*end),(0,side*end)])
        for side in (-1,1):
            for axis in ('x','z'):
                def point(u, v):
                    return (u,v,side*v_radius(v)) if axis == 'x' else (side*v_radius(v),v,u)

                def v_radius(y):
                    return base-taper*(y-start)

                self.roof_plane('smoke_board', [point(-base,start),point(base,start),
                                               point(throat,h),point(-throat,h)],
                                thickness=.038, course=.29, piece=2.2,
                                rafter='smoke_rib', spacing=.44, section=(.055,.075),
                                hood_side=f'{axis}{side:+d}')
            lo, hi = sorted((side*(base-.13), side*base))
            self.member('smoke_sill', -base,base,start-.16,start,lo,hi)
            self.member('smoke_sill', lo,hi,start-.16,start,-base+.13,base-.13)
            for sign in (-1,1):
                a,b = sorted((sign*(base-.16),sign*base))
                self.member('smoke_post',a,b,0,start-.16,lo,hi)
        self.member('hearth', -.60,.60,0,.12,-.53,.53)
        return self.document(dict(throat=verse(self.request)['throat'], throat_width=2*throat, clear_throat_width=2*(throat-.13),
                                  hood_footprint=2*base, ridge=ridge, roof_cut=cut))


def build_document(request):
    return Tuye(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    _, _, _, throat, _, start, *_ = Tuye(document.request).layout()
    boards = {p.parameters.get('hood_side') for p in document.placements if p.role == 'smoke_board'}
    yield ('four_sided_tuye', boards == {'x-1','x+1','z-1','z+1'}, 'Four boarded smoke faces.',
           'A smoke face is absent or unidentified.', [])
    blockers = [p.id for p in document.placements
                if p.position[1]+p.dimensions[1]/2 > start+1e-7
                and all(abs(p.position[i])-p.dimensions[i]/2 < throat-.13 for i in (0,2))]
    yield ('open_smoke_throat', not blockers, 'The central vertical smoke path is open.',
           'Members block the central smoke path.', blockers)
