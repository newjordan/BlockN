"""The ziggurat of Ur-Nammu · Ur III, southern Iraq. A restoration study, not the ruin.

Read with C. L. Woolley, Ur Excavations V, pp. 98–99, 103–109, 116–120:
https://archive.org/details/ur-excavations-v.-the-ziggurat-and-its-surroundings
+Z NE (approach), +X SE, metres above the court (itself .4 m above mesh zero).

* Not three equal setbacks: the stair tower stands OUTSIDE the mountain. Its
  floor at +12 is above the +11 circuit but below the +14.2 cross-landing.
  Use 2.5 in 3.4 m to +16.7; prolonging this flight to 5 m at the same pitch
  would overshoot Woolley's proposed level. +19.6 assumes no stair cut-back.
* Courses are gangs of bricks. Approximate the two curvatures on the exposed
  lower faces; simplify the abutment behind the stair to a plane. Distinguish
  the deep rectangular 'weeper' holes (purpose uncertain) from the four open
  runoff chases. Do not infer flow or a planted grove from their presence.
* Hole sizes, horizontal pitch and extent, arcade, dome, corbelled cella,
  finishes, moon emblems and lost upper work are design hypotheses. Not a
  reconstruction of the Nabonidus rebuilding, nor a structural calculation.
"""
from collections import Counter, defaultdict
from itertools import combinations, pairwise
from math import ceil, cos, pi, sin
import sys

import numpy as np
import trimesh

from core.architectural_geometry import extrude_profile
from .compiler import compile_document
from .historic import Composer, Form, _bond
from .schema import ArchitectInfo, BuildRequest

PRODUCT = 'ur-ziggurat'
ARCHITECT = ArchitectInfo(PRODUCT, '1.0.0', 'Ur · the mountain of Nanna')
FORMS = {PRODUCT: Form(PRODUCT, ARCHITECT.title, (76,31,85), ('ur-iii',),
                       frozenset({'jacket','mud','tread','pier','arch','cupola','corbel'}))}
KINDS = {
    'court':'foundation', 'foot':'foundation', 'mud':'core', 'jacket':'wall', 'rib':'wall', 'chase':'wall',
    'paver':'slab', 'tread':'circulation', 'cheek':'wall', 'coping':'slab', 'lip':'slab',
    'bastion':'wall', 'reveal':'wall', 'pier':'column', 'jamb':'column', 'arch':'arch',
    'haunch':'wall', 'squinch':'slab', 'cupola':'roof', 'cella':'wall', 'corbel':'roof',
    'ridge':'roof', 'lapis':'ornament', 'shell':'ornament', 'sun':'ornament', 'dais':'slab',
}
DEFAULT_SUBSTANCE = 'fired-clay-brick'
SUBSTANCES = {'mud':'mud-brick', 'lapis':'glazed-tile', 'shell':'glazed-tile',
              'sun':'glazed-tile', 'dais':'limestone'}
COURT, GATE = .4, 24.75
SIGNS = (-1,1)
ROWS = tuple(i*1.2 for i in range(1,9))
EPS = 1.e-5
# Each solid is a pair of quadrilaterals. Positive XZ winding on the floor.
FACES = np.array([(0,1,2),(0,2,3),(4,6,5),(4,7,6)] +
                 [t for i,j in zip(range(4),(1,2,3,0)) for t in ((i,i+4,j+4),(i,j+4,j))])


def spans(a,b,limit,shift=False):
    return _bond(a,b,ceil((b-a)/limit-1.e-8),shift)


def setback(y):
    return .177*y-.11*4*(y/11)*(1-y/11)


def fields(side):
    """Buttress and intervening flat on each faceted lower elevation."""
    left = -15 if side else -25
    for u in (range(-12,17,7) if side else range(-21,22,7)):
        yield left,u-1.30,False
        yield u-1.30,u+1.30,True
        left = u+1.30
    yield left,21.5 if side else 25,False


class Mountain:
    def __init__(self, emit):
        self.emit = emit

    def solid(self, role, vertices, reverse=False, **tags):
        if role in ('mud','foot'):
            tags['unit'] = 'core'
        v = np.array(vertices, dtype=float)
        v[:,1] += COURT
        self.emit(role,trimesh.Trimesh(v,FACES[:,::-1] if reverse else FACES,process=False),**tags)

    def brick(self, role,x0,x1,y0,y1,z0,z1, **tags):
        self.solid(role,[(x,y,z) for y in (y0,y1) for x,z in
                         ((x0,z0),(x1,z0),(x1,z1),(x0,z1))],**tags)

    def bed(self, role,x0,x1,y0,y1,z0,z1, module=2.):
        for i,(a,b) in enumerate(spans(z0,z1,module)):
            for x,u in spans(x0,x1,module,bool(i%2)):
                self.brick(role,x,u,y0,y1,a,b)

    def lower(self):
        self.bed('court',-38,38,-COURT,0,-25,60,2.5)
        for bottom,top in spans(0,10.4,1.3):
            # Design intervention: three fired footing lifts under the tall
            # central stack; not claimed as an excavated feature.
            self.bed('foot' if top<4 else 'mud',-25,25,bottom,top,-15,19,4.)
        self.bed('paver',-25,25,10.4,11,-15,19)
        for i,(y,h) in enumerate(spans(0,11,.4)):
            for a,b in spans(-25,25,2.,i%2):
                self.brick('jacket',a,b,y,h,19,21.5)
        # A shorter lift at each tier of holes. Plan curvature and batter
        # share the very same bed vertices across the two materials.
        lifts = sorted({round(t,3) for t in (*np.arange(0,11,.4),11.,*(y+.2 for y in ROWS))})
        for j,(y,h) in enumerate(pairwise(lifts)):
            for side in (0,-1,1):
                self.elevation(side,y,h,j)
            for s in SIGNS:
                for p,q in spans(0,1,1/3):
                    for l,r in spans(0,1,1/3):
                        pts = [(s*(25+u*(6.25-setback(t))),t,-15-v*(6.5-setback(t)))
                               for t in (y,h) for u,v in ((p,l),(q,l),(q,r),(p,r))]
                        self.solid('jacket',pts,s>0)
        for side in (0,-1,1):
            self.elevation(side,11,11.56,len(lifts),cap=True)
            self.elevation(side,11.56,11.74,len(lifts)+1,cap=True)
        for s in SIGNS:
            x,z = 31.25-setback(11),-21.5+setback(11)
            for a,b in spans(25,x,1.6):
                self.brick('coping',*sorted((a*s,b*s)),11,11.74,z,z+.64)
            for a,b in spans(z+.64,-15,1.6):
                self.brick('coping',*sorted(((x-.64)*s,x*s)),11,11.74,a,b)
            # Outlet below the open chase, between two continuous kerbs.
            for edge in (-12.66,-11.54):
                for a,b in spans(32,38,1):
                    self.brick('lip',*sorted((a*s,b*s)),0,.22,edge,edge+.20)

    def elevation(self, side, y,h,j, cap=False):
        """Local (along, up, out). Leave the passage open all the way to
        the central mass, not just to the back of the fired-brick facing."""
        end,depth,sag = (25,31.25,.34) if side else (15,21.5,.50)
        for a,b,rib in fields(side):
            centre = (a+b)/2
            drain = side and rib and centre==-12
            port = not drain and any(abs(y-t)<EPS for t in ROWS)
            split = .46 if drain else .15
            runs = [(a,b,False)]
            if drain or port:
                runs = [(a,centre-split,False),(centre+split,b,False)]
                if drain:
                    runs.append((centre-split,centre+split,True))
            # Chords, not splines: linearly interpolate within each field.
            def bow(u):
                limit = 21.5 if side else 31.25
                return sag*(1-((a+b)*u-a*b)/limit**2)

            for low,high,chase in runs:
                if cap and chase:
                    continue
                for l,r in spans(low,high,1.65,j%2):
                    def point(u,t,k):
                        face = depth-setback(min(t,11))+bow(u)
                        skin = face+(-1.15 if chase else .45 if rib else 0)
                        d = (end,face-2.5,skin,skin-.64,(end+face-2.5)/2)[k]
                        return (side*d,t,u) if side else (u,t,-d)

                    def strip(role,inner,outer):
                        pts = [point(u,t,k) for t in (y,h) for u,k in
                               ((l,inner),(r,inner),(r,outer),(l,outer))]
                        self.solid(role,pts,side>=0,course=j)

                    if cap:
                        strip('coping' if y==11 else 'lip',3,2)
                    else:
                        strip('paver' if y>=10.4 else 'mud',0,4)
                        strip('paver' if y>=10.4 else 'mud',4,1)
                        strip('chase' if chase else 'rib' if rib else 'jacket',1,2)

    def platform(self,x,back,front,base,top,thick):
        """Upper trays. Leave the axial joint vertical for the next flight."""
        def panel(role,l,r,y,h,a,b):
            pts = []
            for t in (y,h):
                lean = .177*(min(t,top)-base)
                for u,v in ((l,a),(r,a),(r,b),(l,b)):
                    pts.append((u*(1-lean/x),t,v+lean*(front-v)/(front-back)))
            self.solid(role,pts)

        for i,(y,h) in enumerate(spans(base,top,.38)):
            module = 2.3 if h>top-EPS else 3.9
            for z,v in spans(back+thick,front-thick,module):
                for u,w in spans(-x+thick,x-thick,module,i%2):
                    panel('paver' if h>top-EPS else 'mud',u,w,y,h,z,v)
            for s in SIGNS:
                l,r = sorted(((x-thick)*s,x*s))
                for z,v in spans(back+thick,front-thick,1.8,i%2):
                    panel('jacket',l,r,y,h,z,v)
                for z in np.arange(back+1.4,front-1.6,4.):
                    panel('rib',*sorted((x*s,(x+.15)*s)),y,h,z,z+1.6)
            for z,v,face in ((back,back+thick,back-.15),(front-thick,front,front)):
                for u,w in spans(-x,x,1.8,i%2):
                    panel('jacket',u,w,y,h,z,v)
                for c in range(-int(x//4)*4,int(x//4)*4+1,4):
                    if face!=front or abs(c)>(12 if base==11 else 0):
                        panel('rib',c-.8,c+.8,y,h,face,face+.15)
        for y,h in ((top,top+.44),(top+.44,top+.60)):
            role = 'lip' if h>top+.45 else 'coping'
            for u,w in spans(-x,x,1.8):
                panel(role,u,w,y,h,back,back+.54)
            for s in SIGNS:
                for z,v in spans(back+.54,front-.54,1.8):
                    panel(role,*sorted((x*s,(x-.54)*s)),y,h,z,v)
                for u,w in spans(2.6,x,1.8):
                    panel(role,*sorted((u*s,w*s)),y,h,front-.54,front)

    def stair(self, side,centre,far,near,bottom,top,n,half,rail):
        """96 steps of two courses on each approach. A continuous pitched
        coping, not a stack of cubes, tops each flanking retaining wall."""
        def put(role,l,r,a,b,floor,roof,**tags):
            pts = []
            for p,q in (floor,roof):
                for u,v,t in ((l,a,p),(r,a,p),(r,b,q),(l,b,q)):
                    pts.append((side*v,t,centre+u) if side else (centre+u,t,v))
            self.solid(role,pts,side>0,**tags)

        rise,run = (top-bottom)/n,(far-near)/n
        for i in range(n):
            a,b = far-(i+1)*run,far-i*run
            y,h = bottom+i*rise,bottom+(i+1)*rise
            if i:
                for lo,hi in spans(bottom,y,3.9):
                    for l,r in spans(-half,half,4):
                        put('mud',l,r,a,b,(lo,)*2,(hi,)*2)
            for l,r in spans(-half,half,1.12,i%2):
                put('tread',l,r,a,b,(y,)*2,(h,)*2,flight=top,side=side,riser=i+1)
        if rail:
            for a,b in spans(near,far,1.17):
                heights = [bottom+(far-t)*rise/run for t in (a,b)]
                for s in SIGNS:
                    l,r = sorted((half*s,(half+rail)*s))
                    low = (bottom,)*2
                    for lo,hi in spans(bottom,min(heights)+.23,2.2):
                        put('cheek',l,r,a,b,(lo,)*2,(hi,)*2)
                        low = (hi,)*2
                    for role,d in (('cheek',.46),('coping',.68),('lip',.83)):
                        high = [t+d for t in heights]
                        put(role,l,r,a,b,low,high)
                        low = high

    def approaches(self):
        self.stair(0,0,56,28,0,12,96,2.25,1.)
        for a,b in spans(0,11.65,1.5):
            self.bed('mud',-3.25,3.25,a,b,21.5,28,2.6)
        self.bed('paver',-3.25,3.25,11.65,12,21.5,28,1.2)
        for s in SIGNS:
            self.stair(s,GATE,31.25,3.25,0,12,96,2.25,1.)
            self.bastion(s)
            # Independent returns to the lower circuit from the cross-landing.
            self.stair(s,18.6,15.9,10.5,11,14.2,18,1.55,.6)
            for a,b in spans(11,14.2,1.6):
                self.brick('cheek',*sorted((1.2*s,1.85*s)),a,b,20.8,21.5)
        for a,b in spans(11,13.9,1.5):
            self.bed('mud',-10.5,10.5,a,b,15.4,20.8)
        self.bed('paver',-10.5,10.5,13.9,14.2,15.4,20.8,1.4)
        self.brick('mud',-1.2,1.2,11,12,20.8,21.5)
        self.stair(0,0,23.8,20.8,12,14.2,12,1.2,0.)
        self.stair(0,0,18.8,15.4,14.2,16.7,14,1.55,.6)
        self.stair(0,0,13.4,9.4,16.7,19.6,16,1.55,.6)

    def bastion(self,s):
        def block(role,x,u,y,h,z,v):
            self.brick(role,*sorted((s*x,s*u)),y,h,z,v)

        for y,h in spans(0,8,1.):
            for a,b in spans(3.25,16.5,3.5):
                for z,v in spans(28,39.4,3.5):
                    block('mud',a,b,y,h,z,v)
        for i,(y,h) in enumerate(spans(0,8.3,.4)):
            for lo,hi in ((28,33.75),(34.55,39.4)):
                for a,b in spans(lo,hi,1.7,i%2):
                    block('bastion',16.5,17.25,y,h,a,b)
            block('chase',16.5,16.82,y,h,33.75,34.55)
            # Four grooved niches. The three returns are all real corners.
            for k in range(4):
                c = 5+3.5*k
                for d in SIGNS:
                    for a,b,depth in ((0,.52,.18),(.52,.72,.42),(.72,.92,.66),(.92,1.75,.9)):
                        role = 'reveal' if a<.92 else 'bastion'
                        if y<.7 or h>7.6:
                            role,depth = 'lip',.9
                        block(role,*sorted((c+d*a,c+d*b)),y,h,39.4,39.4+depth)
        for a,b in spans(3.25,16.5,2):
            for z,v in spans(28,39.4,2):
                block('paver',a,b,8,8.3,z,v)
        for y,h in ((8.3,8.72),(8.72,8.87)):
            for a,b in spans(3.25,17.25,1.5):
                block('lip',a,b,y,h,39.65,40.3)
            for lo,hi in ((28,33.75),(34.55,39.65)):
                for a,b in spans(lo,hi,1.5):
                    block('coping',16.6,17.25,y,h,a,b)
        for edge in (33.55,34.55):
            for a,b in spans(17.25,24,1.):
                block('lip',a,b,0,.22,edge,edge+.20)
        # Solid wing buttresses rise out of the two angle bastions.
        for a,b in spans(8.3,15.8,.4):
            block('pier',3.25,5.05,a,b,28,29.8)
        block('lip',3.25,5.05,15.8,16.05,28,29.8)

    def arch(self,x,z,spring,depth,turn=False):
        """The radial beds belong only to the ring. Carry the spandrel in
        vertical slices with the exact same chord on each extrados stone."""
        def place(role,outline):
            m = extrude_profile(outline,depth)
            v = m.vertices.copy()
            if turn:
                v[:,0],v[:,2] = m.vertices[:,2],-m.vertices[:,0]
            m.vertices = v+[x,spring+COURT,z]
            self.emit(role,m)

        def point(r,t):
            return r*cos(t),r*sin(t)
        for i in range(17):
            a,b = i*pi/17,(i+1)*pi/17
            u,v = point(1.55,a),point(1.55,b)
            place('arch',[point(1.20,a),u,v,point(1.20,b)])
            place('haunch',[u,(u[0],1.85),(v[0],1.85),v])

    def gate(self):
        for s in SIGNS:
            for d in SIGNS:
                for a,b in spans(12,17.7,.34):
                    self.brick('pier',*sorted((1.55*s,3.25*s)),a,b,
                               *sorted((GATE+1.55*d,GATE+3.25*d)))
                for a,b in spans(12,15.85,.3):
                    self.brick('jamb',*sorted((1.2*s,1.55*s)),a,b,
                               *sorted((GATE+1.55*d,GATE+3.25*d)))
                    self.brick('jamb',*sorted((1.55*s,3.25*s)),a,b,
                               *sorted((GATE+1.2*d,GATE+1.55*d)))
            self.arch(0,GATE+s*2.4,15.85,1.70)
            self.arch(s*2.4,GATE,15.85,1.70,True)
        # Square cornice to a circular bed; continuous intrados to the eye.
        # A ring module spans from (inner,outer) to (inner,outer) above it.
        profile = [(17.70,-1.55,-3.25),(17.98,1.48,-3.40),(18.20,1.48,2.14)]
        for i in range(1,11):
            t = 1.31*i/10
            profile.append((18.20+1.56*sin(t),1.48*cos(t),.66+1.48*cos(t)))
        for j,((a,r,o),(b,u,w)) in enumerate(pairwise(profile)):
            for i in range(32):
                p,q = i*pi/16,(i+1)*pi/16
                def v(t,y,radius):
                    if radius<0:
                        radius = -radius/max(abs(cos(t)),abs(sin(t)))
                    return radius*cos(t),y,GATE+radius*sin(t)
                pts = [v(t,y,k) for y,l,h in ((a,r,o),(b,u,w))
                       for t,k in ((p,l),(p,h),(q,h),(q,l))]
                self.solid('squinch' if j<2 else 'cupola',pts,course=j)

    def moon(self,y,z,size):
        # Horns up. Trim the underside flat to bear on the plinth.
        outline = [(cos(t),max(-1,sin(t)/.96)) for t in np.linspace(pi*.80,pi*2.20,25)]
        outline += [(.809*cos(t),.612-.93*sin(t)) for t in np.linspace(0,pi,19)[1:-1]]
        m = extrude_profile(np.asarray(outline)*size,.24)
        m.vertices = m.vertices+[0,y+COURT,z]
        self.emit('sun',m)

    def shrine(self):
        # Broad room with an inward-stepping vault spanning its SHORT axis.
        for i,(y,h) in enumerate(spans(19.6,24.8,.32)):
            for s in SIGNS:
                for a,b in spans(-3.85,6.35,1.5,i%2):
                    self.brick('cella',*sorted((s*6.5,s*7.85)),y,h,a,b)
                for a,b in spans(1.55,6.5,1.4,i%2):
                    self.brick('cella',*sorted((s*a,s*b)),y,h,5,6.35)
                for c in (2.2,4.65,7.1):
                    for half,lo,hi in ((.67,6.35,6.58),(.46,6.58,6.82),(.24,6.82,7.01)):
                        self.brick('lapis' if i not in (1,14) else 'shell',s*c-half,s*c+half,y,h,lo,hi)
                for z in (-3.85,-.80,2.25,5.30):
                    self.brick('lapis',*sorted((s*7.85,s*8.17)),y,h,z,z+1.05)
            for a,b in spans(-6.5,6.5,1.4,i%2):
                self.brick('cella',a,b,y,h,-3.85,-2.5)
        for s in SIGNS:
            for a,b in spans(19.6,22.95,.31):
                self.brick('jamb',*sorted((1.20*s,1.55*s)),a,b,5,6.35)
        self.arch(0,5.675,22.95,1.35)
        # Glazed band carried round the inside, with lozenges in relief.
        for z in (-2.43,4.93):
            for a,b in spans(-6.5,6.5,1.3):
                self.brick('lapis',a,b,23.53,24.63,z-.07,z+.07)
            for i in range(-7,8):
                m = extrude_profile([(-.32,0),(0,-.42),(.32,0),(0,.42)],.08)
                m.vertices = m.vertices+[i*.85,24.08+COURT,z+(.11 if z<0 else -.11)]
                self.emit('shell' if i%2 else 'sun',m)
        for j in range(14):
            y = 24.80+j*.28
            for s in SIGNS:
                lo,hi = sorted((1.25+s*(3.75-.24*(j+1)),1.25+s*(5.20-.24*j)))
                for a,b in spans(-7.85,7.85,1.55,j%2):
                    self.brick('corbel',a,b,y,y+.28,lo,hi,course=j)
                half = 3.75-.24*(j+1)
                for a,b in spans(1.25-half,1.25+half,2.):
                    self.brick('cella',*sorted((6.5*s,7.85*s)),y,y+.28,a,b)
        for a,b in spans(-7.85,7.85,1.2):
            self.brick('ridge',a,b,28.72,29.12,-.19,2.69)
            self.brick('lapis',a,b,29.12,29.33,.61,1.89)
        for j in range(4):
            for a,b in spans(-2+j*.26,2-j*.26,2.):
                self.brick('dais',a,b,19.6+.27*j,19.87+.27*j,-2.5,-.21-.26*j)
        self.brick('lapis',-.75,.75,20.68,21.25,-2.3,-1.4)
        self.moon(22.25,-1.88,1.)
        self.moon(30.55,1.25,1.22)

    def assemble(self):
        self.lower()
        self.platform(22,-15.6,15.4,11,16.7,1.15)
        self.platform(11.3,-5,9.4,16.7,19.6,1.30)
        self.approaches()
        self.gate()
        self.shrine()


class Ur(Composer):
    module = sys.modules[__name__]
    PALETTE = {
        'court':(170,130,87,255), 'mud':(127,88,64,255), 'wall':(184,102,59,255),
        'rib':(199,119,70,255), 'chase':(75,54,56,255), 'reveal':(153,78,42,255),
        'slab':(192,134,88,255), 'lip':(229,171,105,255), 'cheek':(152,84,51,255),
        'tread':(220,163,99,255), 'arch':(243,180,83,255), 'pier':(166,74,42,255),
        'jamb':(218,138,70,255), 'haunch':(107,50,37,255), 'squinch':(227,156,76,255),
        'roof':(199,111,61,255), 'cupola':(181,73,35,255), 'cella':(229,183,125,255),
        'lapis':(19,86,127,255), 'shell':(234,218,175,255), 'sun':(249,166,32,255),
        'dais':(214,185,147,255),
    }

    def place(self, role,mesh,**tags):
        self.mesh(role,mesh,**tags)
        p = self.placements[-1]
        delta = self.rng.randint(-12,6)
        p.material = (*(channel+delta for channel in p.material[:3]),255)

    def compose(self):
        Mountain(self.place).assemble()
        return self.document({'court_m':COURT,'stages_m':[11,16.7,19.6],'stair_gate_m':12,
                              'cross_landing_m':14.2,'study':'Ur III restoration hypothesis'})


def build():
    return compile_document(Ur(BuildRequest(architect=PRODUCT,product=PRODUCT,
                                             style='sumerian',detail='concept')).compose())


class Survey:
    """An orthographic index into world triangles; no placement tags required."""
    def __init__(self,tri):
        self.tri = tri
        self.lo = tri.min(1)
        self.hi = tri.max(1)
        self.bins = {}

    def candidates(self,i,x,j,y,w=0,h=0):
        # Bucket by the narrower reach, but include both sides of the query.
        k = (i,int(np.floor(x)))
        if k not in self.bins:
            self.bins[k] = np.flatnonzero((self.hi[:,i]>=k[1]-1)&(self.lo[:,i]<=k[1]+2))
        ids = self.bins[k]
        return ids[(self.lo[ids,i]<=x+w)&(self.hi[ids,i]>=x-w)&
                   (self.lo[ids,j]<=y+h)&(self.hi[ids,j]>=y-h)]

    def ray(self,i,x,j,y):
        ids = self.candidates(i,x,j,y)
        a,b,c = self.tri[ids].transpose(1,0,2)
        b,c = b-a,c-a
        det = b[:,i]*c[:,j]-b[:,j]*c[:,i]
        with np.errstate(invalid='ignore',divide='ignore'):
            u = ((x-a[:,i])*c[:,j]-(y-a[:,j])*c[:,i])/det
            v = ((y-a[:,j])*b[:,i]-(x-a[:,i])*b[:,j])/det
            hit = (abs(det)>1.e-10)&(u>=0)&(v>=0)&(u+v<=1.)
        d = 3-i-j
        return a[hit,d]+u[hit]*b[hit,d]+v[hit]*c[hit,d],ids[hit]

    def gauge(self,i,u,y,side):
        """Outermost contact across the entire rectangular section of a
        300 x 200 mm gauge (10 micron edge relief). Clip each triangle to the
        four sides, not just a bundle of rays. Includes off-axis debris."""
        from .projection import _clip_near
        t = self.tri[self.candidates(i,u,1,y,.15,.1)]
        for axis,x,r in ((i,u,.15),(1,y,.10)):
            t = t.copy()
            t[:,:,[axis,2]] = t[:,:,[2,axis]]
            t,_ = _clip_near(t,x-r+EPS)
            t[:,:,2] *= -1
            t,_ = _clip_near(t,-x-r+EPS)
            t[:,:,2] *= -1
            t[:,:,[axis,2]] = t[:,:,[2,axis]]
        return (side*t[:,:,2-i]).max(initial=-np.inf)

    def ports(self,owners,roles):
        """Survey nib material and core termination as well as open extent."""
        reach,thickness = [],[]
        failed,central,stops = [],[],Counter()
        for side in (0,-1,1):
            i,s = (2,side) if side else (0,-1)
            back = 25 if side else 15
            for a,b,rib in fields(side):
                u = (a+b)/2
                if u==-12 and side:
                    continue  # open vertical chase, not a row of holes
                for level in ROWS:
                    y = level+.10+COURT
                    key = (side,u,round(level,2))
                    depth,ids = self.ray(i,u+.0017,1,y+.0021)
                    front = s*depth
                    if not len(ids) or abs(front.max()-back)>EPS:
                        central.append(key)
                    else:
                        stops[str(roles[owners[ids[front.argmax()]]])] += 1
                    if abs(self.gauge(i,u,y,s)-back)>EPS:
                        failed.append(key)
                    for dx,dy in ((-.17,.021),(.17,-.013),(.007,-.12),(.009,.12)):
                        d,k = self.ray(i,u+dx,1,y+dy)
                        sleeve = s*d[roles[owners[k]]==('rib' if rib else 'jacket')]
                        sleeve = sleeve[sleeve>back]
                        support = s*d[roles[owners[k]]=='mud']
                        if (len(sleeve)!=2 or abs(np.ptp(sleeve)-(2.95 if rib else 2.5))>EPS
                                or abs(sleeve.min()-support.max(initial=-np.inf))>EPS):
                            raise ValueError(f'broken fired lining at {key}')
                        thickness.append(np.ptp(sleeve))
                        if dx==.17:
                            reach.append(sleeve.max()-back)
        return {'ports':len(reach),'rows':len(ROWS),'gauge_blocked':failed,'centre_ray_blocked':central,
                'stops':dict(stops),
                'range_to_core_stop_m':np.round([min(reach),max(reach)],5).tolist(),
                'lining_m':np.round([min(thickness),max(thickness)],5).tolist()}

    def chases(self):
        """Compare drain invert to BOTH cheeks on horizontal section lines."""
        result = []
        for z,top in ((-12,11),(34.15,8.3)):
            for s in SIGNS:
                relief = []
                for y in np.arange(.051,top,.10):
                    left,mid,right = [(s*self.ray(2,z+d,1,y+COURT)[0]).max()
                                      for d in (-.61,.013,.61)]
                    relief.append(min(left,right)-mid)
                result.append({'sections':len(relief),'min_recess_m':round(float(min(relief)),5)})
        return result

    def route(self,stations):
        """A continuous bearing column up from the court at each footfall,
        then 2 m clear. Pair crossings, NOT just the top of the visible tread:
        this also finds a lost interior lift or a completely buried station."""
        for k,(x,z,level) in enumerate(stations):
            y,_ = self.ray(0,x+.000137,2,z+.000081)
            y.sort()
            floor = level+COURT
            below = y[y<=floor+EPS]
            if (not len(below) or len(below)%2 or abs(below[0])>EPS or abs(below[-1]-floor)>EPS
                    or np.any(abs(below[2::2]-below[1:-1:2])>EPS)
                    or np.any((y>floor+EPS)&(y<floor+2-EPS))):
                yield k


def passage(name,offset):
    """Three independent approaches, a common high road and two returns."""
    def flight(start,stop,low,high,count):
        for i in range(count):
            yield start+(stop-start)*(i+.5)/count,low+(high-low)*(i+1)/count
    def axial(start,stop,low,high,count):
        for z,y in flight(start,stop,low,high,count):
            yield offset,z,y
    if name=='high':
        yield from axial(GATE,23.8,12,12,4)
        yield from axial(23.8,20.8,12,14.2,12)
        yield from axial(20.8,18.8,14.2,14.2,8)
        yield from axial(18.8,15.4,14.2,16.7,14)
        yield from axial(15.4,13.4,16.7,16.7,8)
        yield from axial(13.4,9.4,16.7,19.6,16)
        yield from axial(9.4,.4,19.6,19.6,36)
    elif name=='axial':
        yield from axial(57,56,0,0,4)
        yield from axial(56,28,0,12,96)
        yield from axial(28,GATE,12,12,13)
    elif name in ('NW','SE'):
        s = -1 if name=='NW' else 1
        for a,b,low,high,n in ((32.25,31.25,0,0,4),(31.25,3.25,0,12,96),(3.25,0,12,12,13)):
            for x,y in flight(a,b,low,high,n):
                yield s*x,GATE+offset,y
    elif name in ('return_NW','return_SE'):
        s = -1 if name=='return_NW' else 1
        for a,b,low,high,n in ((0,10.5,14.2,14.2,42),(10.5,15.9,14.2,11,18),(15.9,18,11,11,8)):
            for x,y in flight(a,b,low,high,n):
                yield s*x,19.69+offset,y+((low-high)/n if low>high else 0)
    else:
        raise ValueError(name)


def joints(tri,owners,roles):
    """Match whole four-corner beds, not overlapping bounding boxes. Check
    five jamb-to-jamb chains and the full circuit at each level of the dome."""
    selected = np.isin(roles,['arch','jamb','squinch','cupola'])[owners]
    vertices = defaultdict(set)
    points = tri[selected].astype('f')
    points[abs(points)<1.e-6] = 0
    for i,face in zip(owners[selected],points):
        for p in face:
            vertices[tuple(p)].add(i)
    counts = Counter(pair for ids in vertices.values() for pair in combinations(sorted(ids),2))
    graph = defaultdict(set)
    for (i,j),n in counts.items():
        if n==4:
            graph[i].add(j)
            graph[j].add(i)
    arches = set(np.unique(owners[selected & (roles=='arch')[owners]]))
    chains = 0
    while arches:
        group,feet = set(),set()
        todo = {next(iter(arches))}
        while todo:
            i = todo.pop()
            if len(graph[i])!=2:
                raise ValueError('split arch bed')
            group.add(i)
            feet.update(j for j in graph[i] if roles[j]=='jamb')
            todo.update((graph[i]&arches)-group)
        if len(group)!=17 or len(feet)!=2:
            raise ValueError('unseated arch')
        chains += 1
        arches -= group
    if chains!=5:
        raise ValueError('missing arch')
    # Each jamb stack must go all the way down to its floor. The bottom
    # member has just one neighbour in this subgraph, every other one two.
    jambs = np.unique(owners[selected & (roles=='jamb')[owners]])
    if Counter(len(graph[i]) for i in jambs)!={1:10,2:116}:
        raise ValueError('interrupted arch jamb')
    rings = defaultdict(set)
    for i,t in zip(owners[selected],points):
        if roles[i] in ('squinch','cupola'):
            rings[i].update(t[:,1])
    courses = defaultdict(set)
    for i,levels in rings.items():
        courses[min(levels)].add(i)
    if len(courses)!=12:
        raise ValueError('missing dome course')
    previous = set()
    beds = 0
    for _,ring in sorted(courses.items()):
        connected = set()
        todo = {next(iter(ring))}
        while todo:
            i = todo.pop()
            connected.add(i)
            neighbours = graph[i]&ring
            if len(neighbours)!=2 or (previous and len(graph[i]&previous)!=1):
                raise ValueError('split dome joint')
            todo.update(neighbours-connected)
            beds += len(graph[i]&previous)
        if connected!=ring or len(ring)!=32:
            raise ValueError('open dome course')
        previous = ring
    return {'arches':chains,'radial_beds':16*chains,'spring_beds':2*chains,
            'dome_circuits':len(courses),'dome_vertical_contacts':beds}
