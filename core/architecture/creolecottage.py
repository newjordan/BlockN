"""New Orleans Creole cottage: street-parallel gable roof with a kicked fore-eave."""
from math import ceil
import sys

from .historic import _bond, hull
from .schema import ArchitectInfo
from .sonnet import Poem, controls_for, form

ARCHITECT = ArchitectInfo('creolecottage', '1.0.0', 'New Orleans Creole Cottage Architect')
PRODUCT = STYLE = 'new-orleans-creole-cottage'
VARIANTS = ('ochre-and-cypress', 'blue-and-ivory')
FRONTS = ('doors-and-windows', 'all-french-doors')
KINDS = dict(brick='foundation', board='wall', trim='ornament', sash='window',
             threshold='stair', rafter='beam', shingle='roof')
DEFAULT_SUBSTANCE = 'softwood'
SUBSTANCES = dict(brick='fired-clay-brick', sash='window-glass', threshold='limestone')
FORMS = {PRODUCT: form(PRODUCT, 'Low Creole cottage with a street-parallel ridge and cantilevered fore-eave.',
                       (8., 5.6, 8.), VARIANTS, KINDS, lines={'front': FRONTS},
                       size=dict(width=(7., 12.), height=(5.1, 6.5), depth=(6., 11.)))}
random_controls = controls_for(sys.modules[__name__])
FLOOR, DOOR, HEAD = .20, 1.04, 2.34
FORE_EAVE = 1.10


def units(a, b, cap):
    return _bond(a, b, ceil((b-a)/cap), False) if b-a > 1e-7 else ()


def facade(w, mode):
    edge = w/2-.22
    bays = max(4, 2*int(edge/1.65))
    first = (bays-2)//2
    openings = []
    for i, (a, b) in enumerate(_bond(-edge, edge, bays, False)):
        m = (a+b)/2
        sill = FLOOR if mode == FRONTS[1] or first <= i < first+2 else 1.08
        openings.append((m-DOOR/2, m+DOOR/2, sill))
    return openings


class CreoleCottage(Poem):
    module = sys.modules[__name__]
    SIZE = (5.1, 12.)

    def compose(self):
        blue = self.variant == VARIANTS[1]
        self.PALETTE = dict(brick=(126, 72, 59, 255), trim=(231, 224, 197, 255) if blue else (49, 81, 64, 255),
                            board=(92, 135, 157, 255) if blue else (221, 174, 100, 255),
                            sash=(48, 74, 80, 255), threshold=(154, 147, 129, 255),
                            rafter=(110, 77, 52, 255), shingle=(83, 88, 90, 255) if blue else (107, 83, 68, 255))
        a, b = self.w/2, self.d/2
        x, front, back = a-.22, -b+FORE_EAVE, b-.27
        ridge = (front+back)/2
        knee = self.h-(self.h-3.03)*self.vary('roof-rise', .08)
        # A shallower kick continues the front slope over the sidewalk without posts.
        eave = knee-.30
        rear_eave = knee-.22
        rear_wall_top = rear_eave + (self.h-rear_eave)*(b-back)/(b-ridge)

        def wall(start, end, ytop, z, openings=(), axis='x', inward=1):
            def bar(role, l, r, lo, hi, p, q, **tags):
                if role == 'board':
                    # Feather the exposed course from a thick butt to a thin top.
                    section = ((lo, -.018), (hi, .012), (hi, q), (lo, q))
                    points = [(v, y, z+n*inward) if axis == 'x' else (z+n*inward, y, v)
                              for v in (l,r) for y,n in section]
                    self.mesh(role, hull(points), **tags)
                    return
                s, t = sorted((z+p*inward, z+q*inward))
                if axis == 'x':
                    self.member(role,l,r,lo,hi,s,t,**tags)
                else:
                    self.member(role,s,t,lo,hi,l,r,**tags)

            def band(role, lo, hi, blocked, cap, outside, inside):
                cursor = start
                for l, r in [*blocked, (end, end)]:
                    for p,q in units(cursor,l,cap):
                        bar(role,p,q,lo,hi,outside,inside)
                    cursor = r

            doors = [(l,r) for l,r,y in openings if y == FLOOR]
            for lo,hi in units(0,FLOOR,.10):
                band('brick',lo,hi,doors,.25,-.017,.18)
            edges = sorted({FLOOR, ytop, *(y for _,_,y in openings), *((HEAD,) if openings else ())})
            for low,high in zip(edges,edges[1:]):
                voids = [(l,r) for l,r,y in openings if y <= low and high <= HEAD]
                for lo,hi in units(low,high,.143):
                    band('board',lo,hi,voids,2.6,0,.11)
            for l,r,y in openings:
                for p,q in ((l-.067,l),(r,r+.067)):
                    bar('trim',p,q,y,HEAD,-.048,.035)
                bar('trim',l-.08,r+.08,HEAD,HEAD+.083,-.055,.04)
                if y == FLOOR:
                    bar('threshold',l,r,0,FLOOR,-.39,.12)
                else:
                    bar('trim',l-.08,r+.08,y-.062,y,-.071,.036)
                    mid = (l+r)/2
                    bar('sash',l,r,y,HEAD,.052,.068)
                    bar('trim',mid-.018,mid+.018,y,HEAD,.018,.055)
                    for v in (y+(HEAD-y)/3, y+2*(HEAD-y)/3):
                        bar('trim',l,r,v-.017,v+.017,.018,.055)

        openings = facade(self.w,self.line('front'))
        wall(-x,x,knee,front,openings)
        # The back carries divided sash bays rather than another street façade.
        rear = [(l,r,1.08) for l,r,_ in openings]
        wall(-x,x,rear_wall_top,back,rear,inward=-1)
        for sign in (-1,1):
            # Board the side gable as two slopes and a common lower wall.
            base = min(knee,rear_wall_top)-.09
            wall(front,back,base,sign*x,axis='z',inward=-sign)
            for z0,z1,y0,y1 in ((front,ridge,knee,self.h),(ridge,back,self.h,rear_wall_top)):
                for p,q in units(z0,z1,.187):
                    top = lambda z: y0+(y1-y0)*(z-z0)/(z1-z0)-.048
                    self.mesh('board',hull([(u,v,z) for z in (p+.001,q-.001)
                                            for u in (sign*x,sign*(x-.11)) for v in (base,top(z))]))

        for z0,y0,z1,y1,face in ((-b,eave,front,knee,'kick'), (front,knee,ridge,self.h,'street'),
                                 (b,rear_eave,ridge,self.h,'yard')):
            self.roof_plane('shingle',[(-a,y0,z0),(a,y0,z0),(a,y1,z1),(-a,y1,z1)],
                            thickness=.033,course=.235,piece=.30,rafter='rafter',spacing=.61,
                            section=(.07,.145),face=face)
        return self.document(dict(front=self.line('front'), door=[DOOR, HEAD-FLOOR], fore_eave=FORE_EAVE))


def build_document(request):
    return CreoleCottage(request).compose()


def rule_checks(document, _form):
    cottage = CreoleCottage(document.request)
    front = -cottage.d/2+FORE_EAVE
    doors = [(l,r) for l,r,y in facade(cottage.w,cottage.line('front')) if y == FLOOR]
    blocked = [p.id for p in document.placements
               if abs(p.position[2]-front) < .3+p.dimensions[2]/2
               and p.position[1]+p.dimensions[1]/2 > FLOOR+1e-6
               and p.position[1]-p.dimensions[1]/2 < HEAD-1e-6
               and any(p.position[0]+p.dimensions[0]/2 > l+1e-6
                       and p.position[0]-p.dimensions[0]/2 < r-1e-6 for l,r in doors)]
    yield ('clear_street_doors', not blocked, 'Street doors retain their clear openings.',
           'A member intrudes into a street doorway.', blocked)
