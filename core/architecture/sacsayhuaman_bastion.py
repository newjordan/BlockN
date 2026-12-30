"""Saqsaywaman, Cusco · Inka stonework study, NOT a survey or the ruin today.

Garcilaso de la Vega, Royal Commentaries VII.28–29, and C. R. Markham's
*differing* account in the notes (1871, II pp.309–315):
https://archive.org/details/firstpartofroyal02vega

Read Markham's 400 yards as a straight frontage, his 22 as projecting teeth,
18/16/14 ft as retained heights and 10/8 yd as corresponding tip offsets.
Use his heights and breadths (here projected across the fold) at VIII, IX
and XI; 85 and 90 degrees at IX and XI. Restore Garcilaso's lost breastworks,
three gates and round and square towers, not his half moon plan. +Z to the
plain, number salients from the west, metres, Y up.

Conjectures include the rest of the stone schedule, exposed bosses, batteries
of stairs, court with concentric rings, wall heads, terraced limestone hill,
shaft lighting and one corbel-and-slab cross passage (not the whole reported
labyrinth). No doors, roofs or claim of engineering or seismic performance.
"""
from collections import defaultdict
from itertools import pairwise
from math import ceil, cos, pi, radians, sin, tan
from random import Random
import sys

import numpy as np
import trimesh

from .compiler import compile_document
from .historic import Composer, Form, _bond
from .schema import ArchitectInfo, BuildRequest

PRODUCT = 'sacsayhuaman-bastion'
ARCHITECT = ArchitectInfo(PRODUCT, '1.0.0', 'Cusco · Saqsaywaman')
KINDS = {
    'plain':'foundation', 'hill':'core', 'bench':'core', 'cheek':'wall', 'stair':'circulation',
    'boulder':'wall', 'salient':'wall', 'turn':'wall', 'jamb':'wall', 'lintel':'beam',
    'breast':'wall', 'cope':'slab', 'gallery':'wall', 'corbel':'slab', 'bridge':'beam',
    'square':'wall', 'drum':'wall', 'spoke':'wall', 'head':'beam', 'basin':'wall',
}
CURTAIN = ('boulder','salient','turn','jamb','lintel')
FORMS = {PRODUCT: Form(PRODUCT, ARCHITECT.title, (365.76,24,90), ('cusco',),
                       frozenset(CURTAIN+('stair','drum','square','bridge')))}
DEFAULT_SUBSTANCE = 'limestone'
# As at Lalibela, geological cuts are not units to lift. For the exceptional
# *built* pieces substitute site limits for the ordinary ashlar panel limit.
MASSIVE = {
    'plain':'the undisturbed limestone foundation', 'hill':'strata of the terraced hill',
    'bench':'in situ rock cut back to receive the polygonal revetment',
    'boulder':'through-stone with complementary sockets, Royal Commentaries VII.28',
    'salient':'single folded megalith at the point, Markham pp.310–311',
    'turn':'folded stone bonding the two flanks above the megalith',
    'lintel':'single slab over a rampart gateway', 'head':'tower lintel spanning jamb to jamb',
}
LIMITS = {
    'plain':(7,.65,6), 'hill':(7,5.5,6), 'bench':(6,5.5,14), 'boulder':(3.1,2,4.6),
    'salient':(4.1,16.5*.3048,4.2), 'turn':(3.7,1.4,3.3), 'lintel':(6,1.1,1.65), 'head':(4.7,.48,4.7),
}


def monolith_checks(document):
    from .quality import _check
    bad = [p.id for p in document.placements if p.role in MASSIVE and
           (p.substance!='limestone' or any(m>n+1.e-6 for m,n in zip(p.dimensions,LIMITS[p.role])))]
    return [_check('cusco.monoliths',not bad,'Megaliths and geological cuts fit their schedules.',
                   'Out of schedule stone or geological cut.',primitive_ids=bad)]


FT = .3048
W = 1200*FT/22
EDGE = 11*W
HEIGHTS = (18*FT,16*FT,14*FT)
BASE = (.65,.65+18*FT,.65+34*FT)
SUMMIT = BASE[2]+HEIGHTS[2]
OFF = (0,-30*FT,-54*FT)
GATES = (W,0,W)
NAMES = ('Ttiu','Acahuana','Uira-ccocha')
SPECIAL = {8:(10*FT,6*FT), 9:(16.5*FT,(6+1/12)*FT), 11:(14*FT,12*FT)}
DEPTH = (2.1,1.8,1.8)
CUT = (-7.,-15.,-23.)
STEPS = (30,27,24)
GOING = .30
BATTER = .155
SILL, HEAD = 1.36,3.46
BACK, GALLERY = -63.,-45.
SIGNS = (-1,1)
EPS = .00004


def opening(y):
    return SILL-.44*y/HEAD


def gate_z(t):
    return OFF[t]+3.35


def folds(t):
    """Plan from one retiring angle to the next. Cut a flat for the gate."""
    rand = Random(1438)
    for number in range(1,23):
        x = W*(number-11.5)
        angle = {9:85,11:90}.get(number,rand.uniform(91,116))
        peak = x, OFF[t]+W/2/tan(radians(angle/2))
        ends = []
        for s in SIGNS:
            q = x+s*W/2
            ends.append((q-s*3.,gate_z(t)) if abs(q-GATES[t])<EPS else (q,OFF[t]))
        yield number,ends[0],peak,ends[1]


def line(t,x):
    """Outermost design arris in plan, before batter and bossing."""
    for _,a,b,c in folds(t):
        if a[0]<=x<=c[0]:
            p,q = (a,b) if x<b[0] else (b,c)
            return p[1]+(q[1]-p[1])*(x-p[0])/(q[0]-p[0])
    return gate_z(t)


# Positive XZ winding below, reversed above.
BOX = np.array([(0,1,2),(0,2,3),(4,6,5),(4,7,6)] +
               [f for i,j in zip(range(4),(1,2,3,0)) for f in ((i,i+4,j+4),(i,j+4,j))])


def spans(a,b,pitch,shift=False):
    return _bond(a,b,ceil((b-a)/pitch-1.e-8),shift)


def dressed(t, patches, rise):
    """One or two CCW XY patches, each with its own linear plan. A stone at
    the nose turns the corner: weld the two fans along the fold and omit the
    internal web. Only the boss is proud. The full perimeter beds, including
    the re-entrant ones, mate triangle-for-triangle back to the hill."""
    verts,faces = [],[]
    indices = {}
    webs = {}

    def point(x,y,z):
        k = (x,y+BASE[t],z)
        if k not in indices:
            indices[k] = len(verts)
            verts.append(k)
        return indices[k]

    for profile,plan in patches:
        n = len(profile)
        cx = sum(p[0] for p in profile)/n
        cy = sum(p[1] for p in profile)/n
        # A fan requires visibility of every boundary segment from its pole.
        # For a deep socket at a turn, move towards the straight fold.
        edges = list(pairwise(profile+[profile[0]]))
        for trial in range(8):
            if all((x-cx)*(v-cy)-(y-cy)*(u-cx)>1.e-5 for (x,y),(u,v) in edges):
                break
            if len(patches)==2:
                cx = .7*cx+.3*profile[0][0]
            else:
                raise ValueError(f'inverted socket: {profile}')
        else:
            raise ValueError(f'empty corner kernel: {profile}')
        back = point(cx,cy,plan(cx)-DEPTH[t])
        boss = point(cx,cy,plan(cx)-BATTER*cy+rise)
        ring = []
        for x,y in profile:
            a = point(x,y,plan(x)-DEPTH[t])
            b = point(x,y,plan(x)-BATTER*y)
            u,v = .86*x+.14*cx,.86*y+.14*cy
            c = point(u,v,plan(u)-BATTER*v+.62*rise)
            ring.append((a,b,c))
        for (i,j,k),(a,b,c) in pairwise(ring+[ring[0]]):
            faces.extend(((back,a,i),(j,b,c),(j,c,k),(boss,k,c)))
            if (a,i) in webs:
                del webs[a,i]
            else:
                # Same diagonal even for the neighbour's reversed edge.
                webs[i,a] = ((i,a,b),(i,b,j)) if verts[i]<verts[a] else ((i,a,j),(a,b,j))
    for pair in webs.values():
        faces.extend(pair)
    return trimesh.Trimesh(verts,faces,process=False)


def divisions(t):
    return ((0,1.02,2.28,HEAD,4.39,HEIGHTS[0]),
            (0,.81,1.71,2.60,HEAD,4.16,HEIGHTS[1]),
            (0,.69,1.38,2.13,2.83,HEAD,HEIGHTS[2]))[t]


def valley(t,x):
    if abs(abs(x-GATES[t])-3)<EPS:
        return divisions(t)
    rng = Random(round(x*100)+t)
    n = len(divisions(t))-1
    return [0]+[HEIGHTS[t]*(i+rng.uniform(-.27,.27))/n for i in range(1,n)]+[HEIGHTS[t]]


def wing(t,end,peak,breadth,heights,merge,rng):
    """Unroll one flank. Split each interior four-way cross into two triple
    points; the handedness, level and offset of every joint vary independently.
    Return field cells and half profiles of the monoliths across the salient."""
    x,z = peak
    a,d = end
    sign = 1 if x>a else -1
    end_y = valley(t,a)
    n = len(end_y)-1
    m = max(3,round((abs(x-a)-breadth/2)/(1.63,1.24,1.03)[t]))
    dx,dy = (abs(x-a)-breadth/2)/m, HEIGHTS[t]/n
    nodes = {}
    for i in range(m+1):
        for j in range(n+1):
            u = a+sign*i*dx
            y = dy*j
            sx = sy = 0.
            if i==0:
                y = end_y[j]
            elif i==m:
                y = heights[j]
                if 0<j<n and j!=merge:
                    u += rng.uniform(-.125,.125)*dx
            else:
                u += rng.uniform(-.19,.19)*dx
                if 0<j<n:
                    y += rng.uniform(-.18,.18)*dy
                    sx = rng.uniform(.10,.20)*dx
                    sy = rng.choice(SIGNS)*rng.uniform(.09,.19)*dy
            # Endpoints facing local right, up, left, down respectively.
            p,q = (u+sign*sx,y+sy),(u-sign*sx,y-sy)
            nodes[i,j] = (p,p if sy>0 else q,q,q if sy>0 else p)

    def plan(u):
        return z+(d-z)*(u-x)/(a-x)

    def orient(path):
        return (path if sign==1 else [path[0],*path[:0:-1]],plan)

    field = []
    for i in range(m):
        for j in range(n):
            path = []
            for k,idx in enumerate(((i,j),(i+1,j),(i+1,j+1),(i,j+1))):
                p,q = nodes[idx][(k+1)%4],nodes[idx][k]
                path.append(p)
                if p!=q:
                    path.append(q)
            field.append(orient(path))
    turns = []
    for j in range(merge-1,n):
        k = 0 if j==merge-1 else j
        edge = [nodes[m,r][0] for r in range(j+1,k-1,-1)]
        turns.append(orient([(x,heights[k]),(x,heights[j+1]),*edge]))
    return field,turns


class Hill:
    def __init__(self,emit):
        self.emit = emit
        self.rng = Random(1536)

    def block(self,role,low,high,base,top=None):
        vertices = [(x,y,z) for y,ring in ((low,base),(high,top or base)) for x,z in ring]
        self.emit(role,trimesh.Trimesh(vertices,BOX,process=False))

    def box(self,role,a,b,y,h,c,d):
        self.block(role,y,h,[(a,c),(b,c),(b,d),(a,d)])

    def hill(self,a,b,y,h,c,d):
        # Geological benches rather than a hollow scenic shell.
        for x,u in spans(a,b,7.):
            for z,v in spans(c,d,6.):
                self.box('hill',x,u,y,h,z,v)

    def front(self,t,a,b):
        """Deep level bench into the hill, breastwork standing on the face."""
        bottom,top = BASE[t],BASE[t]+HEIGHTS[t]
        def at(u):
            return a[1]+(b[1]-a[1])*(u-a[0])/(b[0]-a[0])
        gate = abs((a[0]+b[0])/2-GATES[t])<EPS
        if not gate:
            for x,u in spans(a[0],b[0],3.2):
                bed = [(x,CUT[t]),(u,CUT[t]),(u,at(u)-DEPTH[t]),(x,at(x)-DEPTH[t])]
                self.block('bench',bottom,top,bed)
        for j in range(2):
            for x,u in spans(a[0],b[0],1.38,j):
                def edge(level):
                    f = HEIGHTS[t]*BATTER+.09*level
                    return [(v,at(v)-f-w) for v,w in ((x,.80),(u,.80),(u,0),(x,0))]
                self.block('breast' if not j else 'cope',top+j*.55,top+(j+1)*.55,edge(j),edge(j+1))

    def tooth(self,t,index,a,b,c):
        n = len(divisions(t))-1
        dy = HEIGHTS[t]/n
        height,breadth = (self.rng.uniform(1.8,3.15)*dy,self.rng.uniform(1.65,2.6)*dy)
        if not t and index in SPECIAL:
            height,breadth = SPECIAL[index]
        merge = min(n-1,round(height/dy))
        heights = [j*height/merge for j in range(merge)]+[
            height+(HEIGHTS[t]-height)*(j-merge)/(n-merge) for j in range(merge,n+1)]
        halves = []
        for end in (a,c):
            field,turns = wing(t,end,b,breadth,heights,merge,self.rng)
            halves.append(turns)
            for patch in field:
                stone = dressed(t,[patch],self.rng.uniform(.06,.16)*dy)
                self.emit('boulder',stone,tier=t,tooth=index)
        for i,pair in enumerate(zip(*halves)):
            stone = dressed(t,pair,.18 if not i else .085)
            self.emit('turn' if i else 'salient',stone,tier=t,tooth=index)
        self.front(t,a,b)
        self.front(t,b,c)

    def gate(self,t):
        x,z = GATES[t],gate_z(t)
        low,top = BASE[t],BASE[t]+HEIGHTS[t]
        back = z-DEPTH[t]
        self.front(t,(x-3,z),(x+3,z))
        for y,h in pairwise(divisions(t)):
            if y<HEAD:
                for sign in SIGNS:
                    def ends(v):
                        return sorted((x+sign*3,x+sign*opening(v)))
                    a,b = ends(y)
                    c,d = ends(h)
                    path = [(a,y),(b,y),(d,h),(c,h)]
                    self.emit('jamb',dressed(t,[(path,lambda u:z)],.055),gate=NAMES[t])
            else:
                # Split the bottom edge over the two jamb seats and soffit.
                path = [(x-3,y)]
                if y==HEAD:
                    path.extend(((x-opening(y),y),(x+opening(y),y)))
                path.extend(((x+3,y),(x+3,h),(x-3,h)))
                self.emit('lintel',dressed(t,[(path,lambda u:z)],.075),gate=NAMES[t])
        n = STEPS[t]
        for j in range(n):
            # The first treads are scribed *into* the inclined reveals.
            def bed(width):
                return [(x+p*width,z-GOING*(j+k)) for p,k in ((-1,1),(1,1),(1,0),(-1,0))]
            rise = HEIGHTS[t]*(j+1)/n
            width = opening(rise) if (j+1)*GOING<=DEPTH[t]+EPS else SILL
            for u,v in spans(0,rise,1.95):
                self.block('stair',low+u,low+v,bed(SILL),bed(width))
        bottom = z-n*GOING
        for s in SIGNS:
            for j,(y,h) in enumerate(spans(low,top,.74)):
                for a,b in spans(bottom,back,1.35,j%2):
                    self.box('cheek',*sorted((x+SILL*s,x+3*s)),y,h,a,b)
        self.box('bench',x-3,x+3,low,top,CUT[t],bottom)

    def passage(self):
        """Cut out a transverse gallery, leave actual shafts in the cover and
        run the end flights up into the two square tower courts."""
        y,z = BASE[2],GALLERY
        for a,b in ((BACK,z-2.6),(z+2.6,CUT[2])):
            self.hill(-EDGE,EDGE,y,SUMMIT,a,b)
        for s in SIGNS:
            self.hill(*sorted((W+s*66,s*EDGE)),y,SUMMIT,z-2.6,z+2.6)
            for j in range(24):
                a,b = sorted((W+s*(58.8+.30*j),W+s*(59.1+.30*j)))
                for p,q in spans(y,y+(j+1)*HEIGHTS[2]/24,1.95):
                    self.box('stair',a,b,p,q,z-1.35,z+1.35)
            for j,(u,v) in enumerate(spans(y,y+2.2,.55)):
                for a,b in spans(W-66,W+66,1.17,j%2):
                    self.box('gallery',a,b,u,v,*sorted((z+s*1.35,z+s*2.6)))
            for j in range(2):
                for a,b in spans(W-57,W+57,1.25,j):
                    p = 1.35-.22*(j+1)
                    self.box('corbel',a,b,y+2.2+j*.33,y+2.53+j*.33,*sorted((z+s*p,z+s*2.6)))
            for a,b in spans(W-57,W+57,2.5):
                self.box('gallery',a,b,y+2.86,SUMMIT,*sorted((z+s*1.55,z+s*2.6)))
            for side in SIGNS:
                for j,(u,v) in enumerate(spans(y+2.2,SUMMIT,.6)):
                    for a,b in spans(*sorted((W+side*57,W+side*66)),1.23,j%2):
                        self.box('gallery',a,b,u,v,*sorted((z+s*1.35,z+s*2.6)))
        for a,b in ((-57,-37),(-35,35),(37,57)):
            for p,q in spans(W+a,W+b,1.04):
                self.box('bridge',p,q,y+2.86,y+3.47,z-1.55,z+1.55)
                self.box('bench',p,q,y+3.47,SUMMIT,z-1.55,z+1.55)
        for s in SIGNS:
            x = W+36*s
            for a,b in ((x-1.37,x-1),(x+1,x+1.37)):
                for p,q in spans(z-1.92,z+1.92,2.):
                    self.box('cope',a,b,SUMMIT,SUMMIT+.46,p,q)
            for side in SIGNS:
                self.box('cope',x-1,x+1,SUMMIT,SUMMIT+.46,*sorted((z+side*1.55,z+side*1.92)))

    def square(self,x):
        """Open court. Return the long walls through alternate corners."""
        z = GALLERY
        for j in range(14):
            y = SUMMIT+j*.48
            for k in range(4):
                reach = 9. if (j+k)%2 else 7.65
                def wall(role,a,b,c,d):
                    def ring(p,q):
                        pts = []
                        for u,v in ((p,7.65),(q,7.65),(q,9),(p,9)):
                            for _ in range(k):
                                u,v = -v,u
                            pts.append((x+u,z+v))
                        return pts
                    self.block(role,y,y+.48,ring(a,b),ring(c,d))
                free = reach
                if j<5:
                    free = 2.
                    a = 1.22-.072*j
                    wall('square',-2,-a,-2,-a+.072)
                    wall('square',a,2,a-.072,2)
                elif j==5:
                    wall('head',-2,2,-2,2)
                    free = 2.
                elif 8<=j<=11:
                    # Three lights, with a single stone spanning each head.
                    free = 5.35
                    for centre in (-4,0,4):
                        if j==11:
                            wall('head',centre-1.35,centre+1.35,centre-1.35,centre+1.35)
                        else:
                            w = .63-.07*(j-8)
                            wall('square',centre-1.35,centre-w,centre-1.35,centre-w+.07)
                            wall('square',centre+w,centre+1.35,centre+w-.07,centre+1.35)
                    for p in (-2.65,1.35):
                        wall('square',p,p+1.3,p,p+1.3)
                else:
                    free = 0
                for s in SIGNS:
                    for a,b in spans(free,reach,1.32,j%2):
                        p,q = sorted((s*a,s*b))
                        wall('square',p,q,p,q)

    def sector(self,role,r,R,j,a,b):
        """Sector built to one chord schedule. Heads cross openings as ONE
        piece with an extra chord of bearing on each side, not floating wedges."""
        y = SUMMIT+j*.48
        vertices,faces = [],[]
        for k in range(a,b+1):
            ang = k*pi/32
            i = len(vertices)
            for radius,h in ((r,y),(r,y+.48),(R,y+.48),(R,y)):
                vertices.append((W+radius*sin(ang),h,-38+radius*cos(ang)))
            if k==a:
                faces.extend(((0,2,1),(0,3,2)))
            else:
                for u,v in zip(range(4),(1,2,3,0)):
                    faces.extend(((i+u-4,i+v-4,i+v),(i+u-4,i+v,i+u)))
            if k==b:
                faces.extend(((i,i+1,i+2),(i,i+2,i+3)))
        self.emit(role,trimesh.Trimesh(vertices,faces,process=False))

    def round(self):
        for i,(r,rows,gap) in enumerate(((4.6,8,3),(7.95,11,2),(11.3,15,1))):
            for j in range(rows):
                for centre in range(0,64,16):
                    if j==5:
                        self.sector('head',r-.96,r,j,centre-gap-1,centre+gap+1)
                    trim = gap if j<5 else gap+1 if j==5 else 0
                    for k in range(centre+trim,centre+16-trim):
                        self.sector('drum',r-.96,r,j,k,k+1)
            if i<2:
                for k in range(4,64,8):
                    for j in range(6):
                        for u,v in spans(r,r+2.39,1.2,j%2):
                            self.sector('spoke',u,v,j,k,k+1)
        for i in range(0,64,4):
            for j in range(2):
                self.sector('basin',1.08,1.55,j,i,i+4)

    def assemble(self):
        for a,b in spans(-EDGE,EDGE,7.):
            for c,d in spans(BACK,27,6.):
                self.box('plain',a,b,0,BASE[0],c,d)
        for t in range(3):
            for tooth in folds(t):
                self.tooth(t,*tooth)
            self.gate(t)
            if t<2:
                self.hill(-EDGE,EDGE,BASE[t],BASE[t+1],BACK,CUT[t])
        self.passage()
        for s in SIGNS:
            self.square(W+s*62)
        self.round()


class Cusco(Composer):
    module = sys.modules[__name__]
    SIZE = (6,400)
    PALETTE = {
        'wall':(145,137,129,255),'salient':(150,143,133,255),'turn':(151,142,137,255),
        'beam':(184,159,131,255),'jamb':(163,149,129,255),'stair':(174,152,127,255),
        'breast':(142,128,109,255),'cope':(178,159,127,255),'square':(146,125,107,255),
        'drum':(174,136,100,255),'spoke':(147,112,89,255),'basin':(192,152,98,255),
        'gallery':(142,134,131,255),'corbel':(164,148,126,255),'bridge':(177,151,122,255),
        'plain':(137,150,68,255),'bench':(136,141,71,255),'hill':(127,143,67,255),
    }

    def place(self,role,mesh,**tags):
        if role in ('hill','bench'):
            tags['unit'] = 'core'
        self.mesh(role,mesh,**tags)
        p = self.placements[-1]
        delta = self.rng.randint(-20,17) if role in CURTAIN else self.rng.randint(-10,8)
        p.material = (*(v+delta for v in p.material[:3]),255)

    def compose(self):
        Hill(self.place).assemble()
        return self.document({'study':'hypothetical Inka enceinte and tower substructures',
                              'retained_m':HEIGHTS,'gates':NAMES,'plain_y':BASE[0]})


def build():
    request = BuildRequest(architect=PRODUCT,product=PRODUCT,style='inka',detail='concept')
    return compile_document(Cusco(request).compose())


def survey(tri,owners,roles):
    """Cancel complete, opposed triangular webs, not coinciding vertices or
    overlapping bounds. Only the perimeter and the three apertures may have
    single-sided webs. Trace upward-facing beds from the foot of each wall.
    Return quantitative wounds even when a missing stone leaves the remainder
    of the wall connected. Assumes closed, consistently wound members."""
    mask = np.isin(roles,CURTAIN)[owners]
    t = tri[mask]
    member = owners[mask]
    # Horizontal beds of successive ramparts share a datum. Resolve the
    # tier by the member, never by an individual triangle on that datum.
    bottom = np.full(len(roles),np.inf)
    np.minimum.at(bottom,member,t[:,:,1].min(1))
    tier = np.searchsorted(BASE[1:],bottom[member]+EPS)
    a,b,c = t.transpose(1,0,2)
    normal = np.cross(b-a,c-a)*.5
    # Dressed front and flat back project to a polygon of the same area.
    # All webs collapse to lines in XY, even inside a fold.
    face = np.bincount(tier,weights=np.maximum(normal[:,2],0.),minlength=3)
    expected = np.array(HEIGHTS)*EDGE*2-HEAD*(SILL+opening(HEAD))
    web = np.abs(normal[:,2])<1.e-10
    t,member,tier,normal = t[web],member[web],tier[web],normal[web]
    # Match at GLB precision. Undo sub-picometre zero residue from mesh
    # normalisation/translation (especially z=0 at the retiring angles).
    xyz = np.ascontiguousarray(t,'f')
    xyz[abs(xyz)<1.e-12] = 0
    key = np.sort(xyz.view('V12').reshape(-1,3),axis=1).view('V36').ravel()
    order = key.argsort()
    _,first,count = np.unique(key[order],return_index=True,return_counts=True)
    if np.any(count>2):
        raise ValueError('multiple occupancy of joint')
    single = order[first[count==1]]
    i = first[count==2]
    l,r = order[i],order[i+1]
    if (np.any(member[l]==member[r]) or np.any(tier[l]!=tier[r]) or
            np.any((normal[l]*normal[r]).sum(1)>=0)):
        raise ValueError('non-opposing joint')
    x = t[single,:,0]
    level = tier[single]
    y = t[single,:,1]-np.array(BASE)[level,None]
    foot = (abs(y)<EPS).all(1)
    top = (abs(y-np.array(HEIGHTS)[level,None])<EPS).all(1)
    end = (abs(abs(x)-EDGE)<EPS).all(1)
    u = abs(x-np.array(GATES)[level,None])
    reveal = (y<=HEAD+EPS).all(1)&(abs(u-opening(y))<EPS).all(1)
    soffit = (abs(y-HEAD)<EPS).all(1)&(u<=opening(HEAD)+EPS).all(1)
    wound = single[~(foot|top|end|reveal|soffit)]
    # A brittle bearing *connectivity* diagnostic, not a force solution.
    graph = defaultdict(set)
    for p,q in ((l,r),(r,l)):
        up = normal[p,1]>.00001
        for lower,upper in zip(member[p[up]],member[q[up]]):
            graph[lower].add(upper)
    reached = set(member[single[foot]])
    todo = list(reached)
    while todo:
        for k in graph[todo.pop()]-reached:
            reached.add(k)
            todo.append(k)
    joints = np.unique(np.sort(np.column_stack((member[l],member[r])),axis=1),axis=0)
    return {'through_contacts':len(joints),'paired_triangles':len(l),
            'contacts_m2':round(float(np.linalg.norm(normal[l],axis=1).sum()),4),
            'reached':len(reached),'unreached':len(set(member)-reached),
            'open_faces':len(wound),'exposed_neighbours':len(set(member[wound])),
            'exposed_m2':round(float(np.linalg.norm(normal[wound],axis=1).sum()),4),
            'lost_elevation_m2':np.round(expected-face,4).tolist()}


def salients(tri,owners,roles):
    """Measure the returns from their folded stone footprints alone."""
    mask = (roles=='salient')[owners]
    t,m = tri[mask],owners[mask]
    result = defaultdict(list)
    for k in np.unique(m):
        vertices = t[m==k].reshape(-1,3)
        y = vertices[:,1].min()
        tier = int(np.argmin(abs(np.array(BASE)-y)))
        foot = vertices[abs(vertices[:,1]-y)<EPS]
        tip = foot[foot[:,2].argmax()]
        flank = []
        for x in (foot[:,0].min(),foot[:,0].max()):
            pts = foot[abs(foot[:,0]-x)<EPS]
            flank.append(pts[pts[:,2].argmax()]-tip)
        angle = np.degrees(np.arccos(np.dot(*flank)/np.prod(np.linalg.norm(flank,axis=1))))
        result[tier].append({'member':int(k),'x':float(tip[0]),'tip_z':float(tip[2]),
                             'height':float(np.ptp(vertices[:,1])),'breadth':float(np.ptp(foot[:,0])),
                             'angle':float(angle)})
    return [sorted(result[t],key=lambda p:p['x']) for t in range(3)]


def ascent(offset=0.):
    """Footfall stations to the round court, including both terrace traverses."""
    z = 9.
    for t in range(3):
        x,y = GATES[t]+offset,BASE[t]
        for a,b in spans(gate_z(t),z,.22)[::-1]:
            yield x,y,(a+b)/2
        n = STEPS[t]
        for j in range(n):
            yield x,y+HEIGHTS[t]*(j+1)/n,gate_z(t)-GOING*(j+.5)
        z = gate_z(t)-GOING*n
        if t==2:
            for a,b in spans(-35.6,z,.20)[::-1]:
                yield x,SUMMIT,(a+b)/2
        else:
            def traverse(u):
                return line(t+1,u)+1.04+.64*offset
            for a,b in spans(traverse(x),z,.2)[::-1]:
                yield x,BASE[t+1],(a+b)/2
            for u in np.linspace(x,GATES[t+1]+offset,94):
                z = traverse(u)
                yield u,BASE[t+1],z


def crossing(offset=0.):
    """Square court to square court through the corbelled gallery."""
    for i in range(-227,227):
        u = .30*(i+.5)
        n = min(24,max(0,int(abs(u)/.30)-195))
        yield W+u,BASE[2]+HEIGHTS[2]*n/24,GALLERY+offset


class Section:
    """Vertical crossings of actual triangle faces, indexed along the ridge."""
    def __init__(self,tri):
        self.tri = tri
        self.lo,self.hi = tri.min(1),tri.max(1)
        self.bins = {}

    def column(self,x,z):
        # Tiny skew off the plan grid avoids counting shared edges twice.
        x,z = x+.000127,z+.000081
        k = int(x//2)
        if k not in self.bins:
            self.bins[k] = np.flatnonzero((self.lo[:,0]<=2*k+2)&(self.hi[:,0]>=2*k))
        ix = self.bins[k]
        ix = ix[(self.lo[ix,0]<=x)&(self.hi[ix,0]>=x)&(self.lo[ix,2]<=z)&(self.hi[ix,2]>=z)]
        a,b,c = self.tri[ix].transpose(1,0,2)
        b,c = b-a,c-a
        det = b[:,0]*c[:,2]-b[:,2]*c[:,0]
        with np.errstate(invalid='ignore',divide='ignore'):
            u = ((x-a[:,0])*c[:,2]-(z-a[:,2])*c[:,0])/det
            v = ((z-a[:,2])*b[:,0]-(x-a[:,0])*b[:,2])/det
            ok = (abs(det)>1.e-10)&(u>=0)&(v>=0)&(u+v<=1.)
        y = a[ok,1]+u[ok]*b[ok,1]+v[ok]*c[ok,1]
        order = y.argsort()
        return y[order],ix[ok][order]

    def faults(self,stations):
        """Continuous stack up to the expected floor and two metres free."""
        for i,(x,y,z) in enumerate(stations):
            hits,_ = self.column(x,z)
            n = hits.searchsorted(y+EPS)
            if (not n or n%2 or abs(hits[0])>EPS or abs(hits[n-1]-y)>EPS
                    or (n<len(hits) and hits[n]<y+2.-EPS)
                    or np.any(abs(hits[1:n-1:2]-hits[2:n:2])>EPS)):
                yield i


def seats(tri,owners,roles):
    """Intersect the two horizontal seats of each spanning slab with actual
    corbel beds. The rectangular courses break joint, so one cap may sit on
    several stones per side. A strip lost from one end matters even when the
    centre of the gallery remains perfectly traversable."""
    keys = np.flatnonzero(np.isin(roles,['bridge','corbel']))
    where = np.isin(owners,keys)
    low,high = np.full((len(roles),3),np.inf),np.full((len(roles),3),-np.inf)
    np.minimum.at(low,owners[where],tri[where].min(1))
    np.maximum.at(high,owners[where],tri[where].max(1))
    corbels = keys[(roles[keys]=='corbel')&np.isfinite(low[keys,0])]
    caps = keys[(roles[keys]=='bridge')&np.isfinite(low[keys,0])]
    if len(caps)!=108:
        raise ValueError('missing gallery cover')
    area = 0.
    for k in caps:
        for side in SIGNS:
            close = (abs(high[corbels,1]-low[k,1])<EPS)&(side*(low[corbels,2]-GALLERY)>0)
            bed = corbels[close]
            edges = np.maximum(low[bed],low[k]),np.minimum(high[bed],high[k])
            widths = (edges[1]-edges[0]).clip(min=0)
            contact = np.dot(widths[:,0],widths[:,2])
            if abs(contact/(high[k,0]-low[k,0])-.64)>EPS:
                raise ValueError(f'broken corbel seat at {k}')
            area += contact
    return {'slabs':len(caps),'bearing_m2':round(float(area),3)}
