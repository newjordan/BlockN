"""Pol-e Khaju, Isfahan · Safavid bridge, low-water crossing and weir study.

https://fr.wikipedia.org/wiki/Pont_Khadjou (Description) — adopt the 133 m
length, 12 m deck, 7.5 m road between two vaulted walks, 23 arches, paired
octagonal lookouts. The counts in published summaries disagree (compare
https://en.wikipedia.org/wiki/Khaju_Bridge and https://fa.wikipedia.org/wiki/پل_خواجو).
See also Chardin's view https://commons.wikimedia.org/wiki/File:58_Chardin_Khaju_Bridge.jpg .

An interpretation, not a survey. One sluice per large light; the pitch,
levels, stopboard schedule, stepped tails, arch profiles, tower roofs and
glaze pattern are conjectural. Model the crossing itself, not the banks or
approach buildings. Geometric bearing, void, connectivity and stopboard
handling checks only; no inference about forces, watertightness, flow rates
or safe passage. The lift sequence is a hypothesis, not a historical claim.
Metres, Y up, +X towards the Khaju bank, +Z downstream.
"""
from collections import deque
from dataclasses import dataclass
from functools import lru_cache
from itertools import pairwise, product
from math import ceil, cos, pi, sin, tan
import sys

import numpy as np
import trimesh

from .compiler import compile_document
from .historic import Composer, Form, _bond
from .projection import _clip_near
from .schema import ArchitectInfo, BuildRequest

PRODUCT = 'khaju-bridge'
ARCHITECT = ArchitectInfo(PRODUCT, '1.0.0', 'Isfahan · Pol-e Khaju')
KINDS = {
    'raft':'foundation', 'cheek':'wall', 'seat':'wall', 'sill':'slab', 'board':'gate',
    'prow':'pier', 'tread':'circulation', 'lintel':'beam', 'pier':'pier', 'foot':'pier',
    'groin':'arch', 'barrel':'arch', 'haunch':'wall', 'portal':'arch', 'road':'slab',
    'cap':'slab', 'rail':'wall', 'frieze':'ornament', 'star':'ornament',
    'azure':'ornament', 'ochre':'ornament', 'kiosk':'pier', 'lancet':'arch',
    'hood':'vault', 'crown':'slab', 'bench':'slab', 'band':'ornament',
}
FORMS = {PRODUCT:Form(PRODUCT, ARCHITECT.title, (133.,11.8,27.), ('abbas-ii',),
                      frozenset(('groin','board','lintel','tread','lancet','hood','road')))}
DEFAULT_SUBSTANCE = 'fired-clay-brick'
SUBSTANCES = {'raft':'granite', 'cheek':'granite', 'seat':'granite', 'sill':'granite',
              'board':'oak', 'prow':'granite', 'tread':'limestone', 'lintel':'granite',
              'foot':'limestone', 'road':'sandstone', 'bench':'marble', 'ornament':'glazed-tile'}
SIGNS = (-1, 1)
BAYS = range(-11, 12)
PITCH, END = 5.6, 66.5
BED, SILL, SOFFIT, WALK, DECK = .4, .7, 1.90, 2.27, 6.08
THROAT, SLOT, REBATE, SEAT = 1.16, -3.54, 1.32, -3.28
LEAF = .20
# Number of low boards left in place; the two wings are opened differently.
BOARDS = (6, 6, 4, 0, 0, 0, 2, 4, 6, 6, 0, 0, 0, 6, 6, 4, 2, 0, 0, 0, 4, 6, 6)
GALLERY = (END-PITCH)/22
EPS = .000025


def spans(a, b, length, shift=False):
    return _bond(a, b, ceil((b-a)/length-1.e-8), shift)


def reach(i):
    return 9.6 if abs(i) <= 1 else 6.


@lru_cache(None)
def strip_faces(n):
    """Quads on four sides of a bent strip. Same diagonal at both beds."""
    k = (n-1)*4
    faces = [(0,1,3), (0,3,2), (k,k+3,k+1), (k,k+2,k+3)]
    for j in range(0,k,4):
        for a,b in ((0,1),(1,3),(3,2),(2,0)):
            faces.extend(((j+a,j+a+4,j+b+4), (j+a,j+b+4,j+b)))
    return np.array(faces)


def strip(rows):
    """Each station: inner near/far, outer near/far. Reflect as a unit."""
    v = np.array(rows, dtype=float).reshape(-1,3)
    f = strip_faces(len(rows))
    a,b,c = v[[1,2,4]]-v[0]
    if (a[1]*b[2]-a[2]*b[1])*c[0]+(a[2]*b[0]-a[0]*b[2])*c[1]+(a[0]*b[1]-a[1]*b[0])*c[2] > 0:
        f = f[:, ::-1]
    return v,f


@lru_cache(None)
def arch(n):
    """Two circular arcs per side in the unit square. Solve the two radii
    for a vertical take-off, common tangent at 45° and 30° crown slope.
    Apply the same affine stretch to both rings, including their joints."""
    a,b = pi/4, pi/3
    r,s = np.linalg.solve([[1-cos(a),cos(a)-cos(b)], [sin(a),sin(b)-sin(a)]], [1.,1.])
    joint = n//2
    pts = [(1-r+r*cos(t),r*sin(t)) for t in np.linspace(0,a,joint*2+1)]
    pts.extend((s*(cos(t)-cos(b)),1+s*(sin(t)-sin(b)))
               for t in np.linspace(a,b,(n-joint)*2+1)[1:])
    return tuple(pts)


@dataclass(frozen=True)
class Cross:
    x: float
    z: float
    floor: float
    half: float            # half pitch
    depth: float           # to river face
    a: float               # half span of river opening
    b: float               # half width of transverse walk
    spring: float
    rise: float
    table: float
    n: int                 # blocks per half arch
    scale: float = 1.22

    @property
    def trim(self):
        return 1.8 if self.floor == WALK else .88


def crossings():
    for i in BAYS:
        yield Cross(i*PITCH,0.,WALK,PITCH/2,reach(i),1.74,1.32,3.77,1.52,5.82,6)
    for sx,sz,i in product(SIGNS,SIGNS,range(22)):
        yield Cross(sx*(PITCH+(i+.5)*GALLERY),sz*4.875,DECK,GALLERY/2,1.125,
                    1.01,.685,DECK+1.82,1.14,DECK+3.37,5)


class Bridge:
    """Emit indexed solids, independently of the scene compiler."""
    def __init__(self, emit):
        self.emit = emit

    def block(self, role, x0,x1, y0,y1, z0,z1):
        self.emit(role, *strip([[(x,y,z) for y in (y0,y1) for z in (z0,z1)] for x in (x0,x1)]))

    def sluice(self, i, count):
        x,e = i*PITCH, reach(i)
        # A sill right into the two rebates. The boards bear on the downstream
        # arris of each groove; the two centimetres of end play are intentional.
        self.block('sill',x-THROAT,x+THROAT,BED,SILL,-3.9,-2.9)
        for j in range(count):
            y = SILL+j*LEAF
            self.block('board',x-1.30,x+1.30,y,y+LEAF,SEAT-.16,SEAT)
        for a,b,n in ((-1.32,1.32,4),(e,e+1.4,2)):
            for u,v in _bond(a,b,n,False):
                self.block('lintel',x-1.5,x+1.5,SOFFIT,WALK,u,v)
        for side in SIGNS:
            end = 2.8+(2.1 if side*i==11 else 0.)

            def stone(role,a,b,c,d,u,v):
                for p,q in spans(a,b,2.1):
                    self.block(role,x+side*p,x+side*q,c,d,u,v)

            stone('sill',THROAT,REBATE,BED,SILL,SLOT,SEAT)
            # Cut the slot all the way up through the coping; house the two
            # crossing lintels *instead of* continuing the jamb through them.
            for u,v in pairwise((-e,SLOT,SEAT,-1.32,1.32,e,e+1.4)):
                inside = REBATE if u == SLOT else THROAT
                for j,(a,b) in enumerate(((BED,1.15),(1.15,SOFFIT),(SOFFIT,WALK))):
                    inset = 1.50 if j==2 and u in (-1.32,e) else inside
                    for p,q in spans(u,v,2.55,j==1):
                        stone('seat' if j==2 else 'cheek',inset,end,a,b,p,q)
            # Half of a cutwater. Two halves join except at the setback of
            # the projecting royal platform. Stop just short of a knife edge.
            for y,h in _bond(BED,WALK,3,False):
                w = min(end-THROAT,1.64)
                self.emit('prow',*strip([[(x+side*u,t,z) for t in (y,h) for u in (end-d,end)]
                                         for z,d in ((-e,w),(-e-2.16,.09))]))
                if end>3:
                    stone('prow',THROAT,end-w,y,h,-e-2.16,-e)
            # Ten projecting blocks before the final drop to the raft.
            for j in range(1,11):
                z = e+1.4+(j-1)*.36
                stone('tread',THROAT,end,BED,WALK-.17*j,z,z+.36)

    def ring(self, n, half, rise, scale, top, point, role):
        """An archivolt and the complementary spandrel in its own frame.
        point(u,h) returns the two ends of a generator of the barrel."""
        course = [(half*u,rise*h) for u,h in arch(n)]
        outer = [(scale*u,scale*h) for u,h in course]
        for j in range(0,2*n,2):
            self.emit(role,*strip([point(*course[k])+point(*outer[k]) for k in range(j,j+3)]))
        # Break the fill over the broad haunch. Follow *all* the extrados
        # chords so that there is no triangular void hidden behind the ring.
        cut = n+1 if n==6 else n
        for group in (outer[:cut+1],outer[cut:]):
            self.emit('haunch',*strip([point(u,h)+point(u,top) for u,h in group]))

    def cross(self, c):
        lower = c.floor == WALK
        a,b,k = c.a,c.b,c.scale
        for sx,sz in product(SIGNS,repeat=2):
            # Neighbouring cells share just a plane. The end abutments
            # continue the transverse vault another 2.1 m out to land.
            stop = c.half+(2.1 if lower and sx*c.x>60 else 0.)

            def box(role,x0,x1,y0,y1,z0,z1):
                self.block(role,c.x+sx*x0,c.x+sx*x1,y0,y1,c.z+sz*z0,c.z+sz*z1)

            for j,(y,h) in enumerate(_bond(c.floor,c.spring,3 if lower else 2,False)):
                for x,w in spans(a,stop,2.2):
                    for z,d in spans(b,c.depth,2.40,j%2):
                        box('foot' if j==0 else 'pier',x,w,y,h,z,d)
            for x,w in spans(k*a,stop,2.2):
                for z,d in spans(k*b,c.depth,2.3):
                    box('haunch',x,w,c.spring,c.table,z,d)

            # The groin is a full-depth mitre, not two overlapping barrels.
            # On every intrados, extrados AND fill chord, |dx|/a == |dz|/b.
            def arm(across, start, end, role):
                def point(u,h):
                    v = u*(b/a if across else a/b) if start is None else start
                    return [(c.x+sx*(u if across else w),c.spring+h,c.z+sz*(w if across else u))
                            for w in (v,end)]
                self.ring(c.n,a if across else b,c.rise,k,c.table-c.spring,point,role)

            arm(True,None,c.trim,'groin')
            arm(False,None,c.half,'groin')
            if stop>c.half:
                arm(False,c.half,stop,'barrel')
            if lower:
                for z,d in spans(c.trim,c.depth-.38,2.5):
                    arm(True,z,d,'barrel')
                arm(True,c.depth-.38,c.depth,'portal')
            else:
                arm(True,c.trim,c.depth,'portal')
                box('rail',0,a,c.floor,c.floor+.71,.93,c.depth)
                box('band',0,a,c.floor+.71,c.floor+.785,.92,c.depth)
                # The spandrel side of each pier carries a glazed lozenge.
                self.flower(c.x+sx*(c.half-.29),c.spring+.98,c.z+sz*c.depth,0,sz,.228)
        if not lower:
            for u,v in _bond(c.x-c.half,c.x+c.half,2,False):
                self.block('cap',u,v,c.table,c.table+.21,c.z-c.depth-.06,c.z+c.depth+.06)
                for s in SIGNS:
                    self.block('frieze',u,v,c.table-.117,c.table,c.z+s*c.depth,c.z+s*(c.depth+.046))

    def flower(self,x,y,z,nx,nz,r):
        """Eight-pointed tile and raised ochre heart on a dark field."""
        def relief(role,rad,start,stop,n,inner):
            points = [(0.,0.)]+[(rad*cos(pi*j/n)*(inner if j%2 else 1),
                                   rad*sin(pi*j/n)*(inner if j%2 else 1)) for j in range(2*n)]
            verts = [(x+nz*u+nx*d,y+h,z-nx*u+nz*d) for d in (start,stop) for u,h in points]
            m = len(points)
            faces = []
            for i in range(1,m):
                j = i%(m-1)+1
                faces.extend(((0,j,i),(m,i+m,j+m),(i,j,j+m),(i,j+m,i+m)))
            self.emit(role,np.array(verts),np.array(faces))
        relief('star',r,0.,.035,8,.585)
        relief('ochre',r*.38,.035,.055,4,1.)

    def pavilion(self, side):
        """Eight open lancets with splayed party faces. A folded cloister
        vault springs from the inner octagon, level coping on the outside."""
        centre = side*6.55
        slope = tan(pi/8)
        inner,outer = 2.34,2.8
        spring,table = DECK+2.5,DECK+4.18
        for i in range(8):
            nx,nz = sin(i*pi/4),cos(i*pi/4)

            def at(u,y,d):
                return nz*u+nx*d,y,centre-nx*u+nz*d

            def sector(role,d0,d1,y,h):
                self.emit(role,*strip([[at(s*d*slope,v,d) for v in (y,h) for s in SIGNS]
                                       for d in (d0,d1)]))

            for s in SIGNS:
                def pier(role,a,y,h):
                    self.emit(role,*strip([[at(s*u,v,d) for v in (y,h) for u in (a,d*slope)]
                                           for d in (inner,outer)]))
                for j,(y,h) in enumerate(_bond(DECK,spring,4,False)):
                    pier('foot' if j==0 else 'kiosk',.73,y,h)
                pier('kiosk',.73*1.24,spring,table)
                self.ring(7,.73,1.24,1.24,table-spring,
                          lambda u,h:[at(s*u,spring+h,d) for d in (inner,outer)],'lancet')
                self.flower(*at(s*.81,spring+.97,outer),nx,nz,.28)
            if i not in (0,2,4,6):
                self.emit('rail',*strip([[at(u,h,d) for h in (DECK,DECK+.76) for u in (-.73,.73)]
                                         for d in (outer-.22,outer)]))
            for j in range(3):
                sector(('frieze','azure','frieze')[j],inner,outer+.064,table+.11*j,table+.11*(j+1))
            sector('kiosk',inner,outer,table+.33,DECK+5.31)
            self.flower(*at(0,DECK+4.90,outer),nx,nz,.376)
            sector('crown',inner,outer+.13,DECK+5.31,DECK+5.52)
            sector('azure',inner,outer+.04,DECK+5.52,DECK+5.61)
            for j in range(6):
                def row(t):
                    d = .34+2*cos(t)
                    return [at(s*d*slope,v,d) for v in (table+.98*sin(t),DECK+5.52) for s in SIGNS]
                self.emit('hood',*strip([row((j+f)*pi/12) for f in (0.,.5,1.)]))
        # Octagonal centre tile closes the vault. Build it from a ring of
        # triangles rather than collapsing eight strips to a degenerate tip.
        radius = .34/cos(pi/8)
        points = [(0.,0.)]+[(radius*cos((i+.5)*pi/4),radius*sin((i+.5)*pi/4)) for i in range(8)]
        verts = [(u,h,centre+v) for h in (table+.98,DECK+5.52) for u,v in points]
        faces = []
        for i in range(1,9):
            j = i%8+1
            faces.extend(((0,i,j),(9,j+9,i+9),(i,j+9,j),(i,i+9,j+9)))
        self.emit('ochre',np.array(verts),np.array(faces))
        for s in SIGNS:
            self.block('bench',-.94,.94,DECK,DECK+.47,centre+s*1.12,centre+s*1.62)

            def coping(x0,z0,x1,z1):
                return [(s*x,y,side*z) for y in (DECK+.73,DECK+.81)
                        for x,z in ((x0,z0),(x1,z1))]

            # The rails butt, but the wider, overhanging copings need a
            # shared mitre. Continuing both to the butt doubles the corner.
            corner = coping(8.16,9.36,8.42,9.62)
            for a,b in spans(0.,8.40,1.4):
                self.block('rail',s*a,s*b,DECK,DECK+.73,side*9.39,side*9.60)
                end = corner if b>8.40-EPS else coping(b,9.36,b,9.62)
                self.emit('band',*strip([coping(a,9.36,a,9.62),end]))
            for a,b in spans(6.,9.39,1.4):
                self.block('rail',s*8.19,s*8.40,DECK,DECK+.73,side*a,side*b)
                end = corner if b>9.39-EPS else coping(8.16,b,8.42,b)
                self.emit('band',*strip([coping(8.16,a,8.42,a),end]))

    def assemble(self):
        for j,(z,w) in enumerate(spans(-12.,15.,2.45)):
            for x,v in spans(-END,END,2.8,j%2):
                self.block('raft',x,v,0.,BED,z,w)
        for i,count in zip(BAYS,BOARDS):
            self.sluice(i,count)
        for c in crossings():
            self.cross(c)
        for u,v,d in ((-END,-8.4,6.),(-8.4,8.4,9.6),(8.4,END,6.)):
            for j,(z,w) in enumerate(spans(-d,d,1.37)):
                for x,h in spans(u,v,1.86,j%2):
                    self.block('road',x,h,5.82,DECK,z,w)
        for side in SIGNS:
            self.pavilion(side)


class Isfahan(Composer):
    module = sys.modules[__name__]
    PALETTE = {
        'raft':(123,121,111,255), 'cheek':(157,146,129,255), 'sill':(149,132,106,255),
        'seat':(186,166,137,255), 'board':(94,58,35,255), 'prow':(178,161,136,255),
        'tread':(189,171,149,255), 'lintel':(182,162,142,255), 'pier':(206,147,100,255),
        'foot':(210,180,139,255), 'groin':(220,161,111,255), 'barrel':(189,120,80,255),
        'haunch':(198,136,89,255), 'portal':(234,182,127,255), 'road':(207,172,137,255),
        'cap':(219,161,109,255), 'rail':(202,136,82,255), 'frieze':(31,62,113,255),
        'star':(27,115,152,255), 'azure':(38,174,177,255), 'ochre':(237,172,48,255),
        'kiosk':(221,158,99,255), 'lancet':(46,128,161,255), 'hood':(232,180,126,255),
        'crown':(235,193,135,255), 'bench':(222,205,175,255), 'band':(36,130,147,255),
    }

    def place(self,role,v,f):
        self.mesh(role,trimesh.Trimesh(v,f,process=False))
        p = self.placements[-1]
        change = self.rng.randint(-16,14) if p.kind!='ornament' else 0
        p.material = (*(c+change for c in p.material[:3]),255)

    def compose(self):
        Bridge(self.place).assemble()
        return self.document({'weir':'low water study', 'boards':BOARDS, 'levels_m':[WALK,DECK]})


def build():
    request = BuildRequest(architect=PRODUCT,product=PRODUCT,style='safavid',detail='concept')
    return compile_document(Isfahan(request).compose())


def _ticks(values):
    """Coalesce coincident beds after a float32 round trip, not real slits."""
    v = np.sort(values)
    return v[np.r_[True,np.diff(v)>EPS]]


def _grid(low, high, bounds):
    """Arrangement of axis-aligned rectangles inside a rectangular window.
    Return X and Z cut lines and the solid multiplicity on each open cell."""
    a,b,u,v = bounds
    x = _ticks(np.r_[a,b,low[:,0],high[:,0]].clip(a,b))
    z = _ticks(np.r_[u,v,low[:,2],high[:,2]].clip(u,v))
    grid = np.zeros((len(x),len(z)),int)
    x0,x1 = (x.searchsorted(t[:,0]-EPS).clip(max=len(x)-1) for t in (low,high))
    z0,z1 = (z.searchsorted(t[:,2]-EPS).clip(max=len(z)-1) for t in (low,high))
    for p,q,s in ((x0,z0,1),(x0,z1,-1),(x1,z0,-1),(x1,z1,1)):
        np.add.at(grid,(p,q),s)
    return x,z,grid.cumsum(0).cumsum(1)[:-1,:-1]


def _passage(grid):
    """Face neighbours only. A corner kiss isn't a waterway."""
    nx,nz = grid.shape
    queue = deque((i,0) for i in range(nx) if not grid[i,0])
    parent = dict.fromkeys(queue)
    while queue:
        p = i,j = queue.popleft()
        if j==nz-1:
            path = []
            while p is not None:
                path.append(p)
                p = parent[p]
            return path[::-1]
        for q in ((i,j+1),(i+1,j),(i-1,j),(i,j-1)):
            if 0<=q[0]<nx and 0<=q[1]<nz and q not in parent and not grid[q]:
                queue.append(q)
                parent[q] = p
    return []


def routes():
    """Continuous footprints, including the doglegs round the two lookouts."""
    yield 'low',WALK,[(-END,END,-.72,.72)]
    yield 'road',DECK,[(-END,END,-3.75,3.75)]
    for s in SIGNS:
        rects = [(-4.76,4.76,6.15,6.95)]
        for a in SIGNS:
            rects.extend([(*sorted([a*3.96,a*END]),4.475,5.275),
                          (*sorted([a*3.96,a*4.76]),4.475,6.95)])
        yield 'upstream' if s<0 else 'downstream',DECK,[(a,b,*sorted([s*u,s*v])) for a,b,u,v in rects]


def _intrusion(t,lo,hi):
    """Triangle / open box SAT after the three axis tests. Test normals
    and all nine edge cross axes, including tilted faces of the groins."""
    if not len(t):
        return False
    local = t-(lo+hi)/2
    extent = (hi-lo)/2
    edges = np.roll(local,1,axis=1)-local
    axes = np.cross(edges[:,:,None],np.eye(3)).reshape(-1,9,3)
    axes = np.concatenate((axes,np.cross(edges[:,0],edges[:,1])[:,None]),axis=1)
    p = local@axes.transpose(0,2,1)
    radius = abs(axes)@extent
    return bool(np.any(np.all((p.min(1)<=radius)&(p.max(1)>=-radius),axis=1)))


def _shadow(t,axis,lo,hi):
    """Project each triangle through a rectangular window onto one axis.
    A clipped triangle is convex: even an inclined intrados or a splinter
    contributes one *continuous* forbidden interval, not just vertex hits.
    Ignore tangencies to the sides of the window within GLB precision.
    """
    u,v = (j for j in range(3) if j!=axis)
    keep = np.ones(len(t),bool)
    for j in (u,v):
        keep &= (t[:,:,j].max(1)>lo[j]+EPS)&(t[:,:,j].min(1)<hi[j]-EPS)
    # Rotate the relevant coordinate into the projection clipper's Z slot.
    t = t[keep][:,:,[axis,u,v]]
    for j in (v,u):
        t,_ = _clip_near(t,lo[j])
        t[:,:,2] *= -1
        t,_ = _clip_near(t,-hi[j])
        t[:,:,2] *= -1
        t = t[:,:,[0,2,1]]
    return t[:,:,0].min(1),t[:,:,0].max(1)


def _play(t,axis,lo,hi):
    """Signed translations available in each direction from a free pose."""
    a,b = _shadow(t,axis,lo,hi)
    if np.any((b>lo[axis]+EPS)&(a<hi[axis]-EPS)):
        raise ValueError('stopboard interference')
    return (b[b<=lo[axis]+EPS].max(initial=-np.inf)-lo[axis],
            a[a>=hi[axis]-EPS].min(initial=np.inf)-hi[axis])


def _withdrawal(t,lo,hi,rise):
    """All underside elevations allowing a straight upstream withdrawal
    after lifting by at most `rise`. Sweep the *whole width* from the back
    edge in the groove to beyond the first upstream stone. Expand each
    blocked height interval down by the thickness of the moving board.
    """
    bottom,top = lo[1],lo[1]+rise
    front = lo.copy()
    front[2] = -np.inf
    swept = (t[:,:,1].max(1)>bottom+EPS)&(t[:,:,1].min(1)<hi[1]+rise-EPS)
    a,b = _shadow(t[swept],1,front,hi)
    a -= hi[1]-lo[1]
    windows = []
    for j in np.argsort(a):
        if a[j]>=top-EPS:
            break
        if a[j]>bottom+EPS:
            windows.append((bottom,a[j]))
        bottom = max(bottom,b[j])
    if top>bottom+EPS:
        windows.append((bottom,top))
    return windows


@dataclass(frozen=True)
class Lift:
    member: int
    shift_z: float
    max_base: float
    windows: tuple[tuple[float,float], ...]


class Survey:
    """Read world triangles, not the construction parameters on the nodes."""
    def __init__(self,triangles,owners,roles):
        self.t,self.o,self.r = triangles,owners,roles
        self.lo = np.full((len(roles),3),np.inf)
        self.hi = -self.lo
        np.minimum.at(self.lo,owners,triangles.min(1))
        np.maximum.at(self.hi,owners,triangles.max(1))
        self.present = np.isfinite(self.lo[:,0])
        # Only use the rectangular sweeps below on actual cuboids. A rotated
        # panel, skewed cheek or relief is not its bounding box.
        a,b,c = triangles.transpose(1,0,2)
        normal = np.cross(b-a,c-a)
        flat = (abs(normal)>1.e-9).sum(1)==1
        self.box = self.present.copy()
        self.box[owners[~flat]] = False
        volume = np.bincount(owners,np.einsum('ij,ij->i',a-self.lo[owners],normal)/6,minlength=len(roles))
        k = self.box.copy()
        self.box[k] &= np.isclose(volume[k],np.prod(self.hi[k]-self.lo[k],axis=1),atol=1.e-8)

    def bands(self, i):
        """Exact horizontal subdivisions from sill foot to lintel soffit.
        Thickness of connected bands and straight-through area are different
        observables; a board withdrawn from its seat can hide a dog-leg path."""
        x,e = i*PITCH,reach(i)
        bounds = (x-2,x+2,-5.8,e+1.30)
        take = np.all((self.lo<[x+2,SOFFIT-EPS,e+1.30])&(self.hi>[x-2,BED+EPS,-5.8]),axis=1)
        if not self.box[take].all():
            raise ValueError('non-rectangular sluice section')
        low,high = self.lo[take],self.hi[take]
        levels = _ticks(np.r_[BED,SILL,SOFFIT,low[:,1],high[:,1]].clip(BED,SOFFIT))
        for a,b in pairwise(levels):
            y = (a+b)/2
            active = (low[:,1]<y)&(high[:,1]>y)
            u,v,grid = _grid(low[active],high[active],bounds)
            if grid.max()>1 or not grid[[0,-1]].all():
                raise ValueError('overlap or broken side of sluice')
            width = np.diff(u)[~grid.any(1)].sum()
            yield a,b,width,_passage(grid),(u,v,grid)

    def sluices(self):
        result = []
        for i in BAYS:
            area = wet = hidden = 0.
            for a,b,width,path,_ in self.bands(i):
                area += width*(b-a)
                if path:
                    wet += b-a
                    if not width:
                        hidden += b-a
            result.append([round(float(q),4) for q in (area,wet,hidden)])
        return np.array(result)

    def lifts(self,i):
        """Unseat to the middle of the rebate, lift, then take upstream
        under the barrel. Work down from the top board. A jam terminates
        the sequence: never test through an unextracted board. No tilting,
        bending, tackles or human clearance included in this envelope.
        """
        keys = np.flatnonzero(self.present&(self.r=='board'))
        x = (self.lo[keys,0]+self.hi[keys,0])/2
        keys = keys[abs(x-i*PITCH)<PITCH/2]
        if not len(keys):
            return
        if not self.box[keys].all():
            raise ValueError('non-rectangular board')
        near = (self.lo[:,0]<self.hi[keys,0].max())&(self.hi[:,0]>self.lo[keys,0].min())
        ids = np.flatnonzero(near[self.o])
        for k in keys[np.argsort(-self.lo[keys,1])]:
            ids = ids[self.o[ids]!=k]
            t = self.t[ids]
            lo,hi = self.lo[k].copy(),self.hi[k].copy()
            shift = sum(_play(t,2,lo,hi))/2
            if not np.isfinite(shift):
                raise ValueError('missing rebate')
            lo[2] += shift
            hi[2] += shift
            _,rise = _play(t,1,lo,hi)
            windows = _withdrawal(t,lo,hi,rise)
            yield Lift(int(k),shift,lo[1]+rise,tuple(windows))
            if not windows:
                return

    def _paved(self, keys, rect):
        a,b,u,v = rect
        low,high = self.lo[keys],self.hi[keys]
        ok = (low[:,0]<b-EPS)&(high[:,0]>a+EPS)&(low[:,2]<v-EPS)&(high[:,2]>u+EPS)
        return (_grid(low[ok],high[ok],rect)[2]==1).all()

    def routes(self):
        obstacles = {}
        for name,y,strips in routes():
            floor = self.box & (abs(self.hi[:,1]-y)<EPS)
            problems = []
            for a,b,u,v in strips:
                if not self._paved(floor,(a,b,u,v)):
                    problems.append('floor')
                lo,hi = np.array([a,y,u])+EPS,np.array([b,y+2.,v])-EPS
                take = np.all((self.hi>lo)&(self.lo<hi),axis=1)
                if self.box[take].any() or _intrusion(self.t[take[self.o]],lo,hi):
                    problems.append('clearance')
            obstacles[name] = problems
        return obstacles

    def apron(self):
        """Ten coursed treads and the drop to the raft on each half pier."""
        feet = self.box & (abs(self.hi[:,1]-BED)<EPS)
        count = 0
        for i,side in product(BAYS,SIGNS):
            x,e = i*PITCH,reach(i)
            a,b = sorted([x+side*THROAT,x+side*(4.9 if side*i==11 else 2.8)])
            if not self._paved(feet,(a,b,e+1.4,e+5.2)):
                raise ValueError('undermined apron')
            run = self.box & (self.r=='tread') & (self.lo[:,0]>=a-EPS)&(self.hi[:,0]<=b+EPS)
            # End flights have two blocks abreast. Check their full volumes,
            # not just points on the nosings or the silhouette of the stair.
            lo,hi = self.lo[run],self.hi[run]
            if not np.allclose(lo[:,1],BED,rtol=0,atol=EPS):
                raise ValueError('unseated step')
            for j in range(1,11):
                z = e+1.4+(j-1)*.36
                row = (abs(lo[:,2]-z)<EPS)&(abs(hi[:,2]-z-.36)<EPS)&(abs(hi[:,1]-WALK+.17*j)<EPS)
                if not (_grid(lo[row],hi[row],(a,b,z,z+.36))[2]==1).all():
                    raise ValueError(f'tread at {i}/{side}/{j}')
                count += int(row.sum())
        if count!=np.count_nonzero(self.present&(self.r=='tread')):
            raise ValueError('extra step')
        return count

    def bearing(self):
        lintels = self.box&(self.r=='lintel')
        if lintels.sum()!=138:
            raise ValueError('lost lintel')
        keys = self.box & (abs(self.hi[:,1]-SOFFIT)<EPS)
        area = 0.
        for (a,y,u),(b,h,v) in zip(self.lo[lintels],self.hi[lintels]):
            if abs(y-SOFFIT)>EPS or abs(h-WALK)>EPS or abs(b-a-3)>EPS:
                raise ValueError('unseated lintel')
            for p,q in ((a,a+.34),(b-.34,b)):
                if not self._paved(keys,(p,q,u,v)):
                    raise ValueError('lost end bearing')
                area += .34*(v-u)
        return round(float(area),4)

    def groins(self):
        """Reunite the mitres, then walk the radial joints. Each cross must
        resolve to four independent chains with a seated springer at BOTH
        ends, and every stone must also meet its orthogonal partner."""
        use = (self.r=='groin')[self.o]
        t,owner = self.t[use],self.o[use]
        # Keep consecutive crosses separate at their common upright end.
        centre = (self.lo[self.present]+self.hi[self.present])/2
        cell = np.zeros(len(self.r),int)
        x,y,z = centre.T
        cell[self.present] = np.where(y<DECK,11+np.rint(x/PITCH),
            23+np.floor((abs(x)-PITCH)/GALLERY)+22*(x>0)+44*(z>0)).astype(int)
        # Cluster coordinates before matching unordered triangle triples.
        ids = np.zeros(t.shape[:2],np.int64)
        for axis in range(3):
            ticks = _ticks(t[:,:,axis].ravel())
            ids = ids*len(ticks)+ticks.searchsorted(t[:,:,axis]-EPS)
        key = np.column_stack((cell[owner],np.sort(ids,axis=1)))
        _,idx,counts = np.unique(key,axis=0,return_inverse=True,return_counts=True)
        idx = idx.ravel()
        order = idx.argsort()
        pairs = order[counts[idx[order]]==2].reshape(-1,2)
        normal = np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0])
        if counts.max()>2 or np.max(abs(normal[pairs].sum(1)))>EPS:
            raise ValueError('overlapping webs')
        diagonal = (abs(normal[pairs[:,0],0])>EPS)&(abs(normal[pairs[:,0],2])>EPS)
        links = owner[pairs]
        # One quad per radial bed; two chords along each mitre.
        def joints(which, triangles):
            ends,n = np.unique(np.sort(links[which],axis=1),axis=0,return_counts=True)
            if not (n==triangles).all():
                raise ValueError('partial bed')
            return ends
        mitres = joints(diagonal,4)
        if not np.array_equal(np.sort(mitres.ravel()),np.unique(owner)):
            raise ValueError('open mitre')
        beds = joints(~diagonal,2)
        graph = {k:[] for k in np.unique(owner)}
        for a,b in beds:
            graph[a].append(b)
            graph[b].append(a)
        pier = self.box&(self.r=='pier')
        pl,ph = self.lo[pier],self.hi[pier]
        chains = np.zeros(111,int)
        for start in list(graph):
            if start not in graph:
                continue
            stack,chain = [start],[]
            while stack:
                k = stack.pop()
                if k in graph:
                    near = graph.pop(k)
                    stack.extend(near)
                    chain.append((k,len(near)))
            ends = [k for k,n in chain if n==1]
            j = cell[start]
            if len(ends)!=2 or len(chain)!=(12 if j<23 else 10):
                raise ValueError('broken radial chain')
            chains[j] += 1
            for k in ends:
                low = self.lo[k,1]
                bed = t[owner==k].reshape(-1,3)
                points = bed[abs(bed[:,1]-low)<EPS]
                if not np.any((abs(ph[:,1]-low)<EPS)&(pl<=points.min(0)+EPS).all(1)
                              &(ph>=points.max(0)-EPS).all(1)):
                    raise ValueError('lost springing')
        if not (chains==4).all():
            raise ValueError('incomplete cross')
        area = np.linalg.norm(normal[pairs[diagonal,0]],axis=1).sum()/2
        return {'crosses':len(chains),'chains':int(chains.sum()),'radial_joints':len(beds),
                'mitres':len(mitres),'mitre_m2':round(float(area),4)}
