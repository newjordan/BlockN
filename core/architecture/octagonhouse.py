"""American Octagon Mode: eight framed fronts, a encircling porch and roof lantern."""
from math import ceil, hypot
import sys

from .historic import Composer, hull, number
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('octagonhouse', '1.0.0', 'American Octagon House Architect')
PRODUCT = STYLE = 'american-veranda-octagon-house'
SIZE = dict(width=(10., 16.), height=(8., 11.), depth=(10., 16.))
RATIO = (.84, 1.19)
VARIANTS = ('cream-and-green', 'ochre-and-oxblood')
PROFILES = ('narrow-veranda', 'deep-veranda')
KINDS = dict(pier='foundation', sill='beam', floorboard='floor', step='stair',
             joist='beam', post='column', porch_post='column', rail='beam', baluster='column',
             siding='wall', frame='beam', sash='window', porch_rafter='beam',
             porch_slates='roof', hip='beam', rafter='beam', slate='roof',
             lantern_post='column', lantern_sash='window', lantern_cap='roof')
SUBSTANCES = dict.fromkeys(KINDS, 'oak')
SUBSTANCES.update(pier='limestone', step='limestone', sash='window-glass',
                  lantern_sash='window-glass', slate='slate', porch_slates='slate', lantern_cap='slate')
FORMS = {PRODUCT: form(PRODUCT, 'Two-storey American Octagon Mode house with an eight-sided veranda and glazed roof lantern.',
                       (12., 9., 12.), VARIANTS, KINDS, size=SIZE,
                       ratios={'depth/width': RATIO}, lines={'veranda': PROFILES})}
DECK = .57
ENTRY = 1.04


class OctagonHouse(Composer):
    module = sys.modules[__name__]
    SIZE = (8., 16.)
    TIMBER_KINDS = frozenset({'floor', 'column', 'beam', 'wall'})

    def layout(self):
        for name, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, name, *SIZE[name])
        self.ratio(self.d/self.w, 'depth/width', *RATIO)
        x, z = self.w/2, self.d/2
        cut = .58578644
        ring = [(x-cut*x,-z),(x,-z+cut*z),(x,z-cut*z),(x-cut*x,z),
                (-x+cut*x,z),(-x,z-cut*z),(-x,-z+cut*z),(-x+cut*x,-z)]
        deep = verse(self.request)['veranda'] == PROFILES[1]
        wall = 1-(1.56 if deep else 1.16)*self.vary('veranda-depth', .055)/min(x,z)
        eave = self.h-2.05*self.vary('roof-rise', .09)
        return ring, wall, eave

    def compose(self):
        ring, wall, eave = self.layout()
        warm = self.variant == VARIANTS[1]
        trim = (109, 45, 41, 255) if warm else (49, 84, 68, 255)
        self.PALETTE = dict.fromkeys(KINDS, trim)
        self.PALETTE.update(pier=(133,128,117,255), step=(160,153,139,255),
                            floorboard=(126,100,78,255), sash=(56,83,94,255), lantern_sash=(75,109,119,255))
        siding = (213,162,88) if warm else (228,216,179)
        roof = (90,85,90) if warm else (69,83,89)
        mid = DECK+(eave-DECK)/2
        lantern = .16
        lantern_base = self.h-.98
        lantern_top = self.h-.33
        porch_high = mid-.04
        porch_low = porch_high-.30
        bay_counts = []

        for face, (a,b) in enumerate(zip(ring, ring[1:]+ring[:1])):
            length = hypot(b[0]-a[0], b[1]-a[1])
            normal = ((a[1]-b[1])/length, (b[0]-a[0])/length)

            def point(t, s, y, offset=0.):
                return (s*(a[0]+t*(b[0]-a[0]))+offset*normal[0], y,
                        s*(a[1]+t*(b[1]-a[1]))+offset*normal[1])

            def piece(role, u, v, s, low, high, thickness, **tags):
                self.mesh(role, hull([point(t,s,y,n) for t in (u,v) for y in (low,high)
                                      for n in (-thickness/2,thickness/2)]), face=face, **tags)

            def skin(role, u, v, s0, s1, y0, y1, thickness, **tags):
                self.mesh(role, hull([point(t,s,y-dy) for t in (u,v)
                                      for s,y in ((s0,y0),(s1,y1)) for dy in (0,thickness)]),
                          face=face, **tags)

            def roof_tiles(role, rafter, s0, s1, y0, y1):
                courses = ceil(hypot((s0-s1)*max(self.w,self.d)/2,y0-y1)/.30)
                sticks = ceil(length*s0/.58)
                for k in range(sticks+1):
                    u = k/sticks
                    half = .042/(length*s0)
                    skin('hip' if rafter == 'rafter' and k == 0 else rafter,
                         max(0,u-half), min(1,u+half), s0,s1,y0-.045,y1-.045,.15)
                for row in range(courses):
                    f0,f1 = row/courses, (row+1)/courses
                    outer, inner = s0+(s1-s0)*f0, s0+(s1-s0)*f1
                    top, high = y0+(y1-y0)*f0, y0+(y1-y0)*f1
                    n = ceil(length*outer/.38)
                    cuts = [0]+([(j+.5)/n for j in range(n)] if row%2 else
                                [j/n for j in range(1,n)])+[1]
                    for col,(u,v) in enumerate(zip(cuts,cuts[1:])):
                        shade = ((col*7+row*3+face)%9)-4
                        self.PALETTE[role] = (*[c+shade for c in roof],255)
                        skin(role,u,v,outer,inner,top,high,.05,course=row)

            porch = .955
            door_face = face == 7
            # Odd counts put the entrance at the centre of the street face.
            bays = max(3, ceil(length*wall/(1.63*self.vary('window-bays',.055))))
            if door_face and bays%2 == 0:
                bays += 1
            bay_counts.append(bays)
            for k in range(bays):
                u,v = k/bays,(k+1)/bays
                center = (u+v)/2
                entry = door_face and k == bays//2
                s = porch-.012
                station = u+.055/length
                for radius in (wall, s):
                    piece('pier',station-.17/length,station+.17/length,radius,0,.46,.34)
                piece('post',station-.06/length,station+.06/length,wall,.46,eave-.10,.21)
                piece('porch_post',station-.062/length,station+.062/length,s,.46,porch_low-.04,.14)
                for t in (station, center):
                    half = .047/length
                    skin('joist',t-half,t+half,s,wall,.49,.49,.13)
                # Segment the bearing ring and veranda flooring by the same frame stations.
                for radius in (wall, s):
                    piece('sill',u,v,radius,.36,.49,.24)
                piece('sill',u,v,s,porch_low-.18,porch_low+.01,.17)
                piece('sill',u,v,wall,eave-.22,eave-.035,.24)
                for j in range(ceil(length*(v-u)/.19)):
                    n = ceil(length*(v-u)/.19)
                    skin('floorboard',u+(v-u)*j/n,u+(v-u)*(j+1)/n,porch,wall-.025,DECK,DECK,.08)
                if not entry:
                    for y in (.72,1.43):
                        piece('rail',u,v,s,y,y+.07,.09)
                    n = ceil(length*(v-u)/.19)
                    for j in range(n):
                        t = u+(v-u)*(j+.5)/n
                        piece('baluster',t-.024/length,t+.024/length,s,.79,1.43,.055)

                for level,(bottom,top) in enumerate(((DECK,mid),(mid,eave-.17))):
                    door = entry and level == 0
                    span = length*wall*(v-u)
                    aperture = min(ENTRY if door else .78,span-.22)
                    left,right = center-aperture/(2*length*wall),center+aperture/(2*length*wall)
                    low,high = (bottom,bottom+2.10) if door else (bottom+.68,bottom+1.94)
                    for lo,hi in ((bottom,low),(low,high),(high,top)):
                        courses = ceil((hi-lo)/.19)
                        for j in range(courses):
                            yy,zz = lo+(hi-lo)*j/courses,lo+(hi-lo)*(j+1)/courses
                            shade = (j*3+k*5+face)%7-3
                            self.PALETTE['siding'] = (*[c+shade for c in siding],255)
                            for p,q in ((u,left),(right,v)) if lo == low and hi == high else ((u,v),):
                                piece('siding',p,q,wall,yy,zz+.007,.16,storey=level)
                    trim_width = .065/(length*wall)
                    for p,q in ((left-trim_width,left),(right,right+trim_width)):
                        piece('frame',p,q,wall+.003,low,high+.08,.205,storey=level)
                    piece('frame',left,right,wall+.003,high-.012,high+.068,.205,storey=level)
                    if not door:
                        for y in (low, (low+high)/2):
                            piece('frame',left,right,wall,y-.042,y+.044,.21,storey=level)
                        for y0,y1 in ((low,(low+high)/2),((low+high)/2,high)):
                            piece('sash',left,right,wall,y0,y1,.026,storey=level)

            roof_tiles('porch_slates','porch_rafter',1.,wall,porch_low,porch_high)
            roof_tiles('slate','rafter',wall+.028,lantern,eave,lantern_base)
            for t in (0.,.5,1.):
                delta = .055/(length*lantern)
                piece('lantern_post',max(0,t-delta),min(1,t+delta),lantern,lantern_base-.07,lantern_top,.13)
            piece('lantern_sash',0,1,lantern,lantern_base+.04,lantern_top,.034)
            skin('lantern_cap',0,1,lantern+.021,0.,lantern_top,self.h,.07)

        # Interior plank floors: clip the ends of short boards at the chamfered corners.
        x,z = self.w/2*(wall+.006),self.d/2*(wall+.006)
        for level,y in enumerate((DECK,mid)):
            marks = (-z,-z*(1-.58578644),z*(1-.58578644),z)
            for lo,hi in zip(marks,marks[1:]):
                rows = ceil((hi-lo)/.28)
                for j in range(rows):
                    zz = (lo+(hi-lo)*j/rows,lo+(hi-lo)*(j+1)/rows)
                    n = ceil(2*x/2.4)
                    for k in range(n):
                        self.mesh('floorboard',hull([(x*min(1,2-.58578644-abs(v)/z)*(2*t-1),yy,v)
                                                     for v in zz for t in (k/n,(k+1)/n)
                                                     for yy in (y-.08,y)]),storey=level)
        # A straight flight interrupts only the front railing, not the veranda deck.
        z = self.d/2
        for i in range(3):
            self.member('step',-.56,.56,0,DECK*(i+1)/3,-z+i*.10,-.946*z)
        return self.document(dict(facades=8,bays=bay_counts,wall_scale=wall,eave=eave))


def build_document(request):
    return OctagonHouse(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def substances_for(form):
    return set(SUBSTANCES.values())


def rule_checks(document, form):
    model = OctagonHouse(document.request)
    _, wall, _ = model.layout()
    expected = set(range(8))
    for role in ('porch_post','slate','lantern_sash'):
        chosen = [p for p in document.placements if p.role == role]
        yield (f'octagon_{role}', {p.parameters.get('face') for p in chosen} == expected,
               'All eight faces carry this assembly.', 'An octagon face is missing an assembly.',
               [p.id for p in chosen])
    blocked = [p.id for p in document.placements if all(
        min(c+d/2,hi)-max(c-d/2,lo) > 1e-5 for c,d,(lo,hi) in zip(
            p.position,p.dimensions,((-.27,.27),(DECK,DECK+2.0),(-model.d/2,-wall*model.d/2+.06))))]
    yield ('octagon_entry', not blocked, 'The street entrance is clear.',
           'A member obstructs the street entrance.', blocked)
