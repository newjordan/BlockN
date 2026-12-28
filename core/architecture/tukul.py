"""Ethiopian highland roundhouse: earthen drum, central mast and radial thatch."""
from math import asin, ceil, cos, hypot, pi, sin, tau
import sys

from .historic import _bond, hull, sector_mesh
from .schema import ArchitectInfo
from .sonnet import Poem, controls_for, form

ARCHITECT = ArchitectInfo('tukul', '1.0.0', 'Ethiopian Highland Tukul Architect')
PRODUCT = STYLE = 'ethiopian-highland-tukul'
ROOFS = ('straight-cone', 'flared-skirt')
VARIANTS = ('red-earth-and-gold-grass', 'pale-earth-and-silver-grass')
KINDS = dict(floor='floor', footing='foundation', earth_course='wall', jamb='column',
             lintel='beam', mast='column', rafter='beam', purlin='beam',
             thatch='roof', crown='roof')
DEFAULT_SUBSTANCE = 'hardwood'
SUBSTANCES = dict(floor='earth-fill', footing='basalt', earth_course='mud-brick',
                  thatch='thatch', crown='thatch')
FORMS = {PRODUCT: form(PRODUCT, 'Circular earthen room under a mast-supported grass roof.',
                       (7., 5.8, 7.), VARIANTS, KINDS, lines={'roof': ROOFS},
                       size=dict(width=(5., 10.), depth=(5., 10.), height=(4.8, 8.)),
                       ratios={'depth/width': (1., 1.), 'height/width': (.65, 1.04)})}
random_controls = controls_for(sys.modules[__name__])
DOOR = (.88, 1.86)
FLOOR = .12
FRONT = -pi/2


class Tukul(Poem):
    module = sys.modules[__name__]
    SIZE = (4.8, 10.)

    def layout(self):
        outer = self.w/2-.48
        eave = 2.18*self.vary('eave-height', .035)
        return outer, outer-.28, eave

    def compose(self):
        pale = self.variant == VARIANTS[1]
        earth = (193, 157, 111) if pale else (157, 85, 51)
        grass = (148, 139, 113) if pale else (174, 136, 70)
        self.PALETTE = dict.fromkeys(KINDS, (91, 63, 43, 255))
        self.PALETTE.update(floor=(*earth,255), footing=(82, 77, 71, 255),
                            earth_course=(*earth,255), thatch=(*grass,255), crown=(*grass,255))
        outer, inner, eave = self.layout()
        half, head = DOOR[0]/2, FLOOR+DOOR[1]
        cut = asin(half/inner)
        start, end = FRONT+cut, FRONT+tau-cut
        radius = self.w/2
        pitch = hypot(radius, self.h-eave)
        courses = 4*ceil(pitch/(4*.29))
        flare = .10*self.vary('skirt-drop', .18) if self.line('roof') == ROOFS[1] else 0.

        def station(t):
            kink = min(4*t, (1-t)/.75)
            return radius+(.13-radius)*t, eave+(self.h-.20-eave)*(t-flare*kink)

        wall_top = station((radius-outer)/(radius-.13))[1]-.095
        # Faceted wedges share edges; the earthen floor also forms the threshold.
        for i in range(8):
            a, b = tau*i/8, tau*(i+1)/8
            rim = [(outer*cos(a+(b-a)*k/8), outer*sin(a+(b-a)*k/8)) for k in range(9)]
            self.mesh('floor', hull([(x,y,z) for x,z in [(0.,0.), *rim] for y in (0,FLOOR)]))
        for j, (low, high, role) in enumerate([(FLOOR,.32,'footing')] + [
                (.32+(head-.32)*i/9, .32+(head-.32)*(i+1)/9,'earth_course') for i in range(9)
        ] + [(head,wall_top,'earth_course')]):
            a, b = (FRONT, FRONT+tau) if low >= head else (start,end)
            for k, (l,r) in enumerate(_bond(a,b,ceil(outer*(b-a)/.40),j%2)):
                self.mesh(role, sector_mesh(0,0,inner,outer,l,r,low,high), course=j)
                rgb = self.PALETTE[role][:3]
                shade = (-6, 0, 4, -2, 6)[(k+2*j+self.request.seed)%5]
                self.placements[-1].material = tuple(c+shade for c in rgb)+(255,)
        face = -outer*cos(cut)
        for center in (-half-.0525, half+.0525):
            self.member('jamb', center-.0525, center+.0525, FLOOR, head, face-.03, face+.16)
        self.member('lintel', -half-.16, half+.16, head, head+.14, face-.04, face+.16)
        self.member('mast', -.115,.115,FLOOR,self.h-.26,-.115,.115)

        def strip(role,a,b,t,u,drop,thickness,**tags):
            r0,y0 = station(t)
            r1,y1 = station(u)
            return self.mesh(role, hull([(r*cos(v),y-drop-d,r*sin(v))
                             for r,y in ((r0,y0),(r1,y1)) for v in (a,(a+b)/2,b)
                             for d in (0,thickness)]), **tags)

        rafters = 4*ceil(tau*radius/(4*.72))
        for k in range(rafters):
            a = tau*k/rafters
            for t,u in ((0.,.25),(.25,1.)) if flare else ((0.,1.),):
                r0,y0 = station(t)
                r1,y1 = station(u)
                # Constant-width poles, unlike the tapered thatch bundles above.
                self.mesh('rafter', hull([(r*cos(a)-s*sin(a),y-.15-d,r*sin(a)+s*cos(a))
                          for r,y in ((r0-.04,y0),(r1-.04,y1)) for s in (-.044,.044)
                          for d in (0.,.11)]), spoke=k)
        for k in range(courses):
            t = k/courses
            r,y = station(t)
            if k%2 == 0:
                for a,b in _bond(0,tau,4*ceil(tau*r/(4*.74)),False):
                    self.mesh('purlin', sector_mesh(0,0,r-.09,r-.035,a,b,y-.175,y-.107))
            for j,(a,b) in enumerate(_bond(0,tau,4*ceil(tau*r/(4*.43)),k%2)):
                strip('thatch',a,b,t,min(1,(k+1.21)/courses),0,.12,course=k)
                shade = (-13,-5,2,7,11,0)[(5*k+7*j+self.request.seed)%6]
                self.placements[-1].material = tuple(c+shade for c in grass)+(255,)
        self.mesh('crown', hull([(r*cos(tau*k/32),y,r*sin(tau*k/32))
                                 for r,y in ((.26,self.h-.34),(.18,self.h-.16),(.026,self.h))
                                 for k in range(32)]))
        return self.document(dict(doorway=list(DOOR), eave=eave, rafters=rafters))


def build_document(request):
    return Tukul(request).compose()


def rule_checks(document, _form):
    mast = [p for p in document.placements if p.role == 'mast']
    rafters = [p for p in document.placements if p.role == 'rafter']
    radial = (len(mast) == 1 and abs(mast[0].position[0])+abs(mast[0].position[2]) < 1e-6
              and len({p.parameters['spoke'] for p in rafters}) >= 20
              and sum(hypot(p.position[0],p.position[2])-hypot(p.dimensions[0],p.dimensions[2])/2
                      < .16 for p in rafters) >= 20)
    yield ('radial_frame', radial, 'Radial rafters converge at one central mast.',
           'The radial frame does not converge at one central mast.', [] if radial else [p.id for p in mast+rafters])
    outer, _, _ = Tukul(document.request).layout()
    half, head = DOOR[0]/2, FLOOR+DOOR[1]
    blockers = [p.id for p in document.placements if p.role in {'footing','earth_course','jamb','lintel'}
                and p.position[2]-p.dimensions[2]/2 < -outer+.45
                and abs(p.position[0])-p.dimensions[0]/2 < half-1e-6
                and p.position[1]-p.dimensions[1]/2 < head-1e-6
                and p.position[1]+p.dimensions[1]/2 > FLOOR+1e-6]
    yield ('clear_entry', not blockers, 'The drum leaves a clear doorway.',
           'Members obstruct the doorway.', blockers)
