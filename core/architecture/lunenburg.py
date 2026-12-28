"""Lunenburg bump house: a two-storey projecting entrance bay and dormer."""
from math import ceil
import sys

from .historic import _bond, hull
from .schema import ArchitectInfo
from .sonnet import Poem, controls_for, form

ARCHITECT = ArchitectInfo('lunenburg', '1.0.0', 'Lunenburg Bump House Architect')
PRODUCT = STYLE = 'lunenburg-bump-house'
VARIANTS = ('oxblood-and-ivory', 'sea-green-and-white')
CROWNS = ('gable-bump', 'hipped-bump')
KINDS = dict(plinth='foundation', clapboard='wall', casing='ornament', pane='window',
             tread='stair', rafter='beam', shingle='roof')
DEFAULT_SUBSTANCE = 'softwood'
SUBSTANCES = dict(plinth='granite', tread='granite', pane='window-glass')
FORMS = {PRODUCT: form(PRODUCT, 'Clapboard house with a projecting entrance and upper sash.',
                       (9., 7.8, 8.), VARIANTS, KINDS, lines={'crown': CROWNS},
                       size=dict(width=(7., 13.), height=(7.2, 9.), depth=(7., 12.)))}
random_controls = controls_for(sys.modules[__name__])
DOOR = (.96, 2.08)
FLOOR = .36


def units(a, b, maximum):
    return _bond(a, b, max(1, ceil((b-a)/maximum)), False)


class BumpHouse(Poem):
    module = sys.modules[__name__]
    SIZE = (7., 13.)

    def compose(self):
        green = self.variant == VARIANTS[1]
        self.PALETTE = dict(plinth=(100, 103, 104, 255), tread=(129, 127, 121, 255),
                            clapboard=(53, 114, 101, 255) if green else (145, 52, 47, 255),
                            casing=(240, 237, 217, 255) if green else (232, 211, 174, 255),
                            pane=(47, 65, 74, 255), rafter=(90, 69, 54, 255),
                            shingle=(87, 89, 84, 255) if green else (70, 61, 61, 255))
        a, nose, tail = self.w/2, -self.d/2, self.d/2
        front, back = nose+1.65, tail-.32
        bump, x = 1.10, a-.32
        eave = max(5.62, self.h-2.25*self.vary('roof-rise', .12))
        upper = 3.62
        sill, lintel = 1.04, 2.46

        def wall(start, end, z, openings=(), side=False, reverse=False):
            def bar(role, l, r, y, t, p, q):
                if reverse:
                    p, q = 2*z-p, 2*z-q
                    p, q = q, p
                bounds = (p,q,y,t,l,r) if side else (l,r,y,t,p,q)
                self.member(role, *bounds)

            edges = sorted({FLOOR, eave, *(v for l,r,y,t in openings for v in (y,t))})
            for lo, hi in zip(edges, edges[1:]):
                cursor = start
                for l,r,y,t in sorted(openings):
                    if y <= lo and hi <= t:
                        courses(cursor,l,lo,hi,bar,z)
                        cursor = r
                courses(cursor,end,lo,hi,bar,z)
            floor_cursor = start
            for l,r,y,_ in sorted(p for p in openings if p[2] == FLOOR):
                for p,q in units(floor_cursor,l,.48):
                    bar('plinth',p,q,0,FLOOR,z-.035,z+.135)
                floor_cursor = r
            for p,q in units(floor_cursor,end,.48):
                bar('plinth',p,q,0,FLOOR,z-.035,z+.135)
            for l,r,y,t in openings:
                for p,q in ((l-.065,l),(r,r+.065)):
                    bar('casing',p,q,y,t,z-.046,z+.035)
                bar('casing',l-.065,r+.065,t,t+.07,z-.05,z+.035)
                if y == FLOOR:
                    continue
                bar('casing',l-.08,r+.08,y-.065,y,z-.07,z+.035)
                for p,q in units(l,r,.39):
                    bar('pane',p,q,y,t,z+.035,z+.048)
                    bar('casing',p,p+.027,y,t,z+.005,z+.039)
                m = (y+t)/2
                bar('casing',l,r,m-.032,m+.018,z+.005,z+.04)

        def courses(l,r,y,t,bar,z):
            if r-l < 1e-7:
                return
            for low,high in units(y,t,.145):
                for p,q in units(l,r,2.9):
                    bar('clapboard',p,q,low+.003,high,z,z+.095)

        def sash(l,r):
            return [(l,r,sill,lintel), (l,r,upper,upper+1.42)]

        for l,r in ((-x,-bump),(bump,x)):
            bays = max(1, int((r-l)/1.45))
            openings = [opening for p,q in _bond(l,r,bays,False)
                        for opening in sash((p+q)/2-.42,(p+q)/2+.42)]
            wall(l,r,front,openings)
            wall(l,r,back,openings,reverse=True)
        wall(-bump,bump,back,reverse=True)
        wall(-bump,bump,nose+.33,[(-DOOR[0]/2,DOOR[0]/2,FLOOR,FLOOR+DOOR[1]),
                                  (-.55,.55,upper,upper+1.57)])
        for side in (-1,1):
            bays = max(1, int((back-front)/2.2))
            openings = [opening for p,q in _bond(front,back,bays,False)
                        for opening in sash((p+q)/2-.42,(p+q)/2+.42)]
            wall(front,back,side*x,openings,side=True,reverse=side == 1)
            wall(nose+.33,front,side*bump,side=True,reverse=side == 1)
        for i in range(2):
            self.member('tread',-.63,.63,i*.18,(i+1)*.18,nose+i*.165,nose+.33)

        def plane(corners, roof, face="side"):
            self.roof_plane('shingle', corners, thickness=.035, course=.24, piece=.27,
                            rafter='rafter', spacing=.63, section=(.065,.15), roof=roof, face=face)

        def gable(width, z, peak):
            for l,r in ((-width,0),(0,width)):
                for p,q in units(l,r,.24):
                    def top(u):
                        return eave+.055 + (peak-eave-.055)*(1-abs(u)/width)
                    self.mesh('clapboard', hull([(u,y,v) for u in (p,q) for v in (z,z+.095)
                                                  for y in (eave,top(u))]))

        for s in (-1,1):
            # The main gable overhangs the back edge of the projecting bay.
            plane([(s*a,eave,front-.23),(s*a,eave,tail),(0,self.h,tail),
                   (0,self.h,front-.23)], 'main')
        for z in (front,back-.095):
            gable(x,z,self.h-.20)
        # The front bump has its own transverse roof, subordinate to the main ridge.
        peak = min(self.h-.35,eave+1.14)
        bw = bump+.22
        seam = front+.10
        hip = self.line('crown') == CROWNS[1]
        tip = nose+.57 if hip else nose
        for s in (-1,1):
            plane([(s*bw,eave,nose),(s*bw,eave,seam),(0,peak,seam),(0,peak,tip)], 'bump')
        if hip:
            plane([(-bw,eave,nose),(bw,eave,nose),(0,peak,tip)], 'bump', face="front")
        else:
            gable(bump,nose+.33,peak-.14)
        return self.document(dict(doorway=list(DOOR), crown=self.line('crown')))


def build_document(request):
    return BumpHouse(request).compose()


def rule_checks(document, _form):
    nose = -BumpHouse(document.request).d/2
    blocked = [p.id for p in document.placements if p.role != 'tread'
               and abs(p.position[0])-p.dimensions[0]/2 < DOOR[0]/2-1e-6
               and p.position[1]+p.dimensions[1]/2 > FLOOR+1e-6
               and p.position[1]-p.dimensions[1]/2 < FLOOR+DOOR[1]-1e-6
               and p.position[2]-p.dimensions[2]/2 < nose+.425-1e-6]
    yield ('clear_bump_entry', not blocked, 'The raised entrance is clear.',
           'A member blocks the entrance bay.', blocked)
