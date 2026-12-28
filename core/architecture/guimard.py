"""Guimard-inspired Paris Métro édicule: a glazed dragonfly canopy over a stair."""
from math import ceil, sin, pi
import sys

from .historic import hull
from .schema import ArchitectInfo
from .sonnet import Poem, controls_for, form

ARCHITECT = ArchitectInfo('guimard', '1.0.0', 'Paris Guimard Métro Pavilion Architect')
PRODUCT = STYLE = 'paris-guimard-metro-pavilion'
VARIANTS = ('verdigris-and-aqua', 'deep-green-and-opal')
STEPS, RISER = 7, .18
STREET = STEPS * RISER
CANOPIES = ('low-sweep', 'high-sweep')
KINDS = dict(kerb='foundation', tread='stair', pier='column', rail='beam',
             stem='ornament', rib='beam', glazing='roof')
DEFAULT_SUBSTANCE = 'cast-iron'
SUBSTANCES = dict(kerb='granite', tread='granite', glazing='window-glass')
FORMS = {PRODUCT: form(PRODUCT, 'Cast-iron stair enclosure under a swept two-wing glass canopy.',
                       (4.6, 4.5, 6.6), VARIANTS, KINDS, lines={'canopy': CANOPIES},
                       size=dict(width=(3.6, 6.0), height=(4., 5.5), depth=(5., 9.)))}
random_controls = controls_for(sys.modules[__name__])


def grid(width, depth):
    return ceil(width / .86), ceil(depth / .94)


class Edicule(Poem):
    module = sys.modules[__name__]
    SIZE = (3.6, 9.)

    def compose(self):
        opal = self.variant == VARIANTS[1]
        iron = (34, 75, 61, 255) if opal else (73, 126, 101, 255)
        self.PALETTE = dict.fromkeys(KINDS, iron)
        self.PALETTE.update(kerb=(125, 118, 104, 255), tread=(153, 147, 133, 255),
                            glazing=(203, 218, 192, 186) if opal else (125, 189, 173, 165))
        a, b = self.w/2, self.d/2
        wings, bays = grid(a, self.d)
        xs = [a*i/wings for i in range(wings+1)]
        zs = [-b+self.d*j/bays for j in range(bays+1)]
        drop = (.46 if self.line('canopy') == CANOPIES[0] else .83) * self.vary('sweep', .13)

        def crown(x, z):
            u = abs(x)/a
            return self.h - drop*(1.65*u-1.24*u*u) - .46*(z+b)/self.d

        def sheet(role, corners, top, bottom, **tags):
            self.mesh(role, hull([(x, crown(x,z)-offset, z) for x,z in corners
                                  for offset in (top,bottom)]), **tags)

        for side in (-1, 1):
            for j, (z0,z1) in enumerate(zip(zs,zs[1:])):
                for i, (x0,x1) in enumerate(zip(xs,xs[1:])):
                    sheet('glazing', [(side*x,z) for x in (x0,x1) for z in (z0,z1)],
                          0., .022, wing=side, bay=j, light=i)
                # Purlins under every longitudinal glazing joint, including the outside rim.
                for i, x in enumerate(xs):
                    if not i and side == -1:
                        continue
                    l, r = (x-.033,x+.033) if i < wings else (x-.066,x)
                    sheet('rib', [(side*u,z) for u in (l,r) for z in (z0,z1)], .018,.085)
                for course in range(6):
                    self.member('kerb', side*(a-.34), side*(a-.09),
                                course*STREET/6, (course+1)*STREET/6, z0,z1)
                post = side*(a-.20)
                for y in (STREET+.09, STREET+1.01):
                    self.member('rail', post-.027,post+.027,y,y+.055,z0,z1)
                # S-curved cast uprights between the bottom and top rails.
                for k in (.24,.50,.76):
                    centre = z0+(z1-z0)*k
                    pts = [( STREET+.12+.91*t/6, centre+.075*sin(2*pi*t/6)) for t in range(7)]
                    for (y,z),(v,q) in zip(pts,pts[1:]):
                        self.mesh('stem', hull([(post+dx,h,p+dz) for dx in (-.021,.021)
                                               for h,p in ((y,z),(v,q)) for dz in (-.016,.016)]))
            for j,z in enumerate(zs):
                z0,z1 = max(-b,z-.034),min(b,z+.034)
                for x0,x1 in zip(xs,xs[1:]):
                    sheet('rib', [(side*x,q) for x in (x0,x1) for q in (z0,z1)], .018,.10)
                tall = j in (0,bays//2,bays)
                top = crown(post,z)-.065 if tall else STREET+1.10
                self.member('pier', post-.057,post+.057,STREET,top,max(-b,z-.068),min(b,z+.068))
                if tall:
                    # Splayed cast head supports the transverse rib inboard of the pier.
                    inner = side*(a-.62)
                    self.mesh('pier', hull([(x+dx,y,q) for dx in (-.053,.053) for q in (z0,z1)
                                            for x,y in ((post,top-.58),(inner,crown(inner,z)-.09))
                                            for y in (y-.055,y+.055)]))

        # The street entrance is at -Z; the stair descends away from the street.
        # Side strips remain open above their kerbs rather than filling the stairwell.
        steps = STEPS
        run = .31
        start = -b+.65
        divisions = ceil((self.w-.68)/1.25)
        for j in range(steps):
            z0,z1 = start+j*run, start+(j+1)*run
            y = RISER*(steps-j)
            for k in range(divisions):
                span = (self.w-.68)/divisions
                x = -a+.34+k*span
                self.member('tread', x,x+span,0.,y,z0,z1, step=j)
        for k in range(divisions):
            x = -a+.34+k*(self.w-.68)/divisions
            r = x+(self.w-.68)/divisions
            self.member('kerb', x,r,0.,STREET,-b,start, landing='street')
            for j in range(ceil(b-(start+steps*run))):
                z = start+steps*run+j
                self.member('kerb', x,r,0.,.18,z,min(z+1.,b), landing='lower')
        return self.document(dict(canopy=self.line('canopy'), roof_bays=bays, steps=steps))


def build_document(request):
    return Edicule(request).compose()


def rule_checks(document, _form):
    edicule = Edicule(document.request)
    wings,bays = grid(edicule.w/2, edicule.d)
    keys = [(p.parameters.get('wing'),p.parameters.get('bay'),p.parameters.get('light'))
            for p in document.placements if p.role == 'glazing']
    expected = {(side,j,i) for side in (-1,1) for j in range(bays) for i in range(wings)}
    yield ('glazed_wings', len(keys) == len(expected) and set(keys) == expected,
           'Both roof wings have all their glazing lights.', 'Missing or duplicate glazing lights.', [])
    heights = {}
    for p in document.placements:
        if p.role == 'tread':
            heights.setdefault(p.parameters['step'], set()).add(round(p.position[1]+p.dimensions[1]/2, 6))
    steps = STEPS
    ok = heights == {j: {round(RISER*(steps-j),6)} for j in range(steps)}
    yield ('descending_stair', ok, 'The stair descends in 180 mm risers.', 'Stair rise or count is incorrect.', [])
