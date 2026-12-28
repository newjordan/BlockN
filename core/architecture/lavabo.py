"""Open monastic wash pavilion with a fitted stone lavabo."""
from collections import Counter
from math import ceil, cos, pi, sin, tau
import sys

from .historic import Composer, hull, number, sector_mesh
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('lavabo', '1.0.0', 'Medieval Cloister Lavabo Architect')
PRODUCT = STYLE = 'medieval-cloister-lavabo'
SIZE = dict(width=(4.6, 8), height=(3.9, 6), depth=(4.6, 8))
VARIANTS = ('limestone-and-slate', 'sandstone-and-clay')
BOWLS = ('eight-sided', 'twelve-sided')
KINDS = dict(flag='wall', plinth='column', pier='column', capital='column', plate='beam',
             knee='beam', hip='beam', rafter='beam', tile='roof', finial='column',
             pedestal='wall', bowl='wall')
FORMS = {PRODUCT: form(PRODUCT, 'Open cloister wash pavilion with a polygonal stone basin.',
                       (5.6, 4.8, 6.2), VARIANTS, KINDS, size=SIZE,
                       lines={'bowl-plan': BOWLS})}
DRAIN = .085
RIM = .98


class Lavabo(Composer):
    module = sys.modules[__name__]
    SIZE = (3.9, 8)

    def layout(self):
        for name, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, name, *SIZE[name])
        half = min(self.w, self.d)/2 - .12
        post = half-.39
        radius = .85*self.vary('bowl-radius', .10)
        sides = 8 if verse(self.request)['bowl-plan'] == BOWLS[0] else 12
        peak = self.h-.21
        rise = min(peak-2.64, half*.69*self.vary('roof-rise', .12))
        return half, post, radius, sides, peak, rise

    def substance(self, role, kind):
        warm = self.variant == VARIANTS[1]
        if kind == 'beam':
            return 'oak'
        if role == 'tile':
            return 'terracotta' if warm else 'slate'
        return 'sandstone' if warm else 'limestone'

    def compose(self):
        half, post, radius, sides, peak, rise = self.layout()
        warm = self.variant == VARIANTS[1]
        stone = (198, 154, 109, 255) if warm else (211, 211, 194, 255)
        self.PALETTE = dict.fromkeys(KINDS, stone)
        self.PALETTE.update(beam=(95, 66, 45, 255), flag=(160, 153, 138, 255),
                            tile=(156, 79, 56, 255) if warm else (65, 77, 88, 255))
        for role in ('plate', 'knee', 'hip', 'rafter'):
            self.PALETTE[role] = self.PALETTE['beam']
        self.slab('flag', -self.w/2, self.w/2, -self.d/2, self.d/2, 0, .09, module=.77)
        # Roof stops at a small square stone cap. Interpolate at the post line
        # to place the wall plates directly under the rafters.
        crown = .13
        eave = peak-rise
        plate = eave+rise*(half-post)/(half-crown)-.13
        corners = [(-1,-1), (1,-1), (1,1), (-1,1)]

        def point(corner, r, y):
            return (corner[0]*r, y, corner[1]*r)

        def stick(role, a, b, width, depth, **tags):
            dx, dz = b[0]-a[0], b[2]-a[2]
            length = (dx*dx+dz*dz)**.5
            u, v = -dz*width/(2*length), dx*width/(2*length)
            self.mesh(role, hull([(x+s*u,y-drop,z+s*v) for x,y,z in (a,b)
                                  for s in (-1,1) for drop in (0,depth)]), **tags)

        for i, c in enumerate(corners):
            x, z = c[0]*post, c[1]*post
            self.member('plinth', x-.26,x+.26,.09,.28,z-.26,z+.26, pier=i)
            n = ceil((plate-.45)/.34)
            for j in range(n):
                self.member('pier', x-.146,x+.146,.28+(plate-.45)*j/n,
                            .28+(plate-.45)*(j+1)/n,z-.146,z+.146,pier=i,course=j)
            self.member('capital',x-.218,x+.218,plate-.17,plate,z-.218,z+.218,pier=i)
            nxt = corners[(i+1)%4]
            a,b = point(c,post,plate+.10),point(nxt,post,plate+.10)
            stick('plate',a,b,.19,.19,bay=i)
            for j,(p,q) in enumerate(((a,b),(b,a))):
                end = tuple(p[k]+(q[k]-p[k])*.72/(2*post) for k in range(3))
                stick('knee',(p[0],plate-.56,p[2]),end,.12,.14,bay=i,end=j)
            stick('hip',point(c,half-.04,eave-.025),point(c,crown,peak-.035),.15,.21,bay=i)
            self.roof_plane('tile', [point(c,half,eave),point(nxt,half,eave),
                            point(nxt,crown,peak),point(c,crown,peak)],
                            thickness=.045,course=.28,piece=.34,rafter='rafter',spacing=.58,bay=i)
        self.drum('finial',0,0,peak-.065,self.h,.205,.075,sides=8)

        # Each bowl segment has a sloped washing surface and a raised rim.
        # The radial drain is reserved through the bowl and hollow pedestal.
        self.mesh('pedestal', sector_mesh(0,0,DRAIN,.34,0,pi,.09,.52,segments=12),half=0)
        self.mesh('pedestal', sector_mesh(0,0,DRAIN,.34,pi,tau,.09,.52,segments=12),half=1)
        for i in range(sides):
            a,b = (i-.5)*tau/sides,(i+.5)*tau/sides
            def wedge(profile, part):
                self.mesh('bowl', hull([(r*cos(t),y,r*sin(t)) for r,y in profile for t in (a,b)]),
                          panel=i, part=part)
            wedge([(DRAIN,.52),(radius-.13,.63),(radius-.13,.81),(DRAIN,.64)], 'bed')
            wedge([(radius-.13,.63),(radius-.04,.65),(radius,RIM),
                   (radius-.13,RIM)], 'rim')
        return self.document(dict(pavilion_span=2*half, bowl_sides=sides, bowl_radius=radius,
                                  rim_height=RIM, drain_nominal_radius=DRAIN))


def build_document(request):
    return Lavabo(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def substances_for(form):
    return {'limestone', 'sandstone', 'oak', 'slate', 'terracotta'}


def rule_checks(document, form):
    model = Lavabo(document.request)
    _, post, radius, count, *_ = model.layout()
    parts = document.placements
    bowl = [p for p in parts if p.role == 'bowl']
    panels = Counter((p.parameters.get('panel'),p.parameters.get('part')) for p in bowl)
    yield ('lavabo_bowl', panels == Counter((i, part) for i in range(count) for part in ('bed','rim')),
           'The basin has a complete pitched bed and rim.', 'A basin panel is missing or duplicated.',
           [p.id for p in bowl])
    frame = [p for p in parts if p.role in ('plate','hip','knee')]
    bays = Counter((p.role,p.parameters.get('bay'),p.parameters.get('end')) for p in frame)
    yield ('lavabo_frame', bays == Counter((role,i,j) for i in range(4) for role in
           ('plate','hip','knee') for j in ((0,1) if role == 'knee' else (None,))) and
           {p.parameters.get('bay') for p in parts if p.role == 'tile'} == set(range(4)),
           'Every bay has its braced frame and tile facet.', 'A roof bay is incomplete.', [p.id for p in frame])

    # Four approaches from the pavilion edge to the outside of the bowl.
    def overlaps(p, lo, hi):
        return all(c+s/2 > a+1e-6 and c-s/2 < b-1e-6
                   for c,s,a,b in zip(p.position,p.dimensions,lo,hi))

    clearance = [((radius+.025,.10,-.45),(post+.24,2.1,.45)),
                 ((-post-.24,.10,-.45),(-radius-.025,2.1,.45)),
                 ((-.45,.10,radius+.025),(.45,2.1,post+.24)),
                 ((-.45,.10,-post-.24),(.45,2.1,-radius-.025))]
    blocked = [p.id for p in parts if any(overlaps(p,*box) for box in clearance)]
    yield ('lavabo_access', not blocked, 'Four routes reach the basin.', 'A basin approach is blocked.', blocked)
