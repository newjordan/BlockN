"""Palazzetto dello Sport, Rome · Nervi & Vitellozzi, 1950s.

Construction study, not an as-built survey. A nominal 60 m spherical cap,
1,620 ferrocement pans and 36 inclined trestles. The net, joint dimensions,
lantern, facade, seating and court fit-out are interpretations. Y up, metres;
one station is half the pitch of the trestles. Concrete is a material proxy,
not a model of the reinforcement, prestress or load capacity.

The two families of ribs are *not* sticks drawn across a smooth dome. Every
pan has a thin field and a separate closed, tapered half-rib all round it.
Adjacent flanges share full-depth beds. At the eye the net halves its order
without a singularity: two diamonds rise to each node of the 36-sided curb.
"""
from collections import Counter, defaultdict
from itertools import pairwise
from math import cos, pi, sin, sqrt
import sys

import numpy as np
import trimesh

from .compiler import compile_document
from .historic import Composer, Form
from .schema import ArchitectInfo, BuildRequest

PRODUCT = 'rome-palazzetto'
ARCHITECT = ArchitectInfo(PRODUCT, '1.0.0', 'Roma · Palazzetto dello Sport')
FORMS = {PRODUCT: Form(PRODUCT, ARCHITECT.title, (79, 23, 79), ('flaminio',),
                       frozenset({'pan', 'rib', 'collar', 'rim', 'ring', 'arm', 'stem',
                                  'tie', 'tier', 'stair', 'seat', 'court', 'clerestory'}))}
KINDS = {
    'pan':'roof', 'rib':'arch', 'collar':'tie', 'rim':'tie', 'ring':'tie', 'eaves':'roof',
    'stem':'column', 'arm':'column', 'tie':'foundation', 'curb':'wall', 'fin':'column',
    'lantern':'window', 'visor':'roof', 'drum':'wall', 'mullion':'column', 'door':'window',
    'clerestory':'window', 'transom':'lintel', 'forecourt':'slab', 'floor':'slab',
    'raker':'wall', 'tier':'slab', 'stair':'circulation', 'seat':'furniture', 'rail':'tie',
    'court':'slab', 'paint':'ornament', 'basket':'ornament', 'board':'window', 'post':'column',
}
DEFAULT_SUBSTANCE = 'cast-concrete'
SUBSTANCES = {'window':'window-glass', 'mullion':'galvanized-steel', 'rail':'galvanized-steel',
              'seat':'galvanized-steel', 'basket':'galvanized-steel', 'post':'galvanized-steel',
              'forecourt':'travertine', 'paint':'stucco'}

FORKS, N, ROWS = 36, 72, 15
PITCH = 2*pi/N
GROUND, KNEE, BEARING, EAVE = .48, 3.85, 9.88, 10.9
EYE, RADIUS, RISE = 5.2, 30., 10.
SPHERE = (RADIUS**2+RISE**2)/(2*RISE)
COURSES = 22
FRONT, RUN, STEP = 17.25, .69, .36
COURT_ANGLE = -2*PITCH  # align the backboards with stair aisles, not occupied banks


def yaw(a):
    return np.array([[cos(a),0,sin(a)],[0,1,0],[-sin(a),0,cos(a)]])


def polar(r, y, s):
    return r*cos(s*PITCH), y, r*sin(s*PITCH)


def lerp(a, b, t):
    return tuple(x+(y-x)*t for x,y in zip(a,b))


def chord(r, y, s, f, half=.5):
    """f along the actual straight bed, not the arc outside it."""
    return lerp(polar(r,y,s-half), polar(r,y,s+half), f)


def bed(s, a, b, y, lo=0., hi=1., half=.5):
    return [chord(r,y,s,f,half) for f,r in ((lo,a),(lo,b),(hi,b),(hi,a))]


def level(points, y):
    return [(x,y,z) for x,_,z in points]


class Solid:
    """Join cells within a casting, keeping identical diagonals across castings."""
    def __init__(self):
        self.ids, self.skin = {}, {}

    def face(self, points):
        pts = [tuple(round(x, 8) for x in p) for p in points]
        ids = [self.ids.setdefault(p, len(self.ids)) for p in pts]
        key = tuple(sorted(ids))
        if key in self.skin:
            del self.skin[key]
            return
        i = pts.index(min(pts))
        self.skin[key] = ids[i:]+ids[:i]

    def sides(self, base, cap):
        for i in range(len(base)):
            self.face((base[i-1], cap[i-1], cap[i], base[i]))

    def loft(self, base, cap):
        # Base winds outwards. For a horizontal bed this is positive in XZ.
        self.face(base)
        self.face(cap[::-1])
        self.sides(base, cap)
        return self

    def mesh(self):
        faces = [(q[0], q[i-1], q[i]) for q in self.skin.values() for i in range(2, len(q))]
        return trimesh.Trimesh(list(self.ids), faces, process=False)


def shelf(r):
    return EAVE+RISE-SPHERE+sqrt(SPHERE**2-r*r)


def depth(r):
    return .135+.325*r/RADIUS


def net():
    """Concentric zigzags. The meridional pitch grows towards the haunch."""
    rows = []
    for k in range(COURSES+1):
        t = k/COURSES
        r = EYE+(RADIUS-EYE)*(.55*t+.45*t*t)
        # Store both arrises so even the sloping joints mate exactly.
        stations = range(0,N,2) if not k else (j+.5*((k+1)%2) for j in range(N))
        rows.append([(polar(r,shelf(r),s), polar(r,shelf(r)-depth(r),s)) for s in stations])
    for k,row in enumerate(rows):
        for j,a in enumerate(row):
            b = row[(j+1)%len(row)]
            if k == 0:
                yield k, j, [a,rows[1][2*j+1],b]
            elif k == COURSES:
                yield k, j, [a,b,rows[k-1][(j+1)%N]]
            else:
                index = (j+(k+1)%2)%N
                inner = rows[0][((j+1)//2)%FORKS] if k == 1 else rows[k-1][index]
                yield k, j, [a,rows[k+1][index],b,inner]


def coffer(corners):
    """A shallow field inside a bevel and a flat rib toe, no backing sphere."""
    top, bottom = zip(*corners)
    # The tangent diagonal is the hinge of both warped surfaces. Homotheties
    # about it keep each half of a diamond exactly in its own plane.
    def inset(points, f):
        centre = (lerp(points[0],points[2],.5) if len(points)==4 else
                  tuple(sum(v)/3 for v in zip(*points)))
        return [lerp(p,centre,f) for p in points]

    lip = inset(top, .20 if len(top)==4 else .28)
    soffit = [(x,y-.085,z) for x,y,z in lip]
    pan, rib = Solid(), Solid()
    for i in range(2, len(lip)):
        pan.loft([soffit[0],soffit[i-1],soffit[i]], [lip[0],lip[i-1],lip[i]])
    sections = list(zip(bottom, inset(bottom,.085), soffit, lip, top))
    # Closed annulus, not overlapping beams at the nodes.
    for i in range(len(sections)):
        rib.sides(sections[i-1],sections[i])
    return pan, rib


def band(s, a, b, y, seat, cuts, half=.5):
    """Ring segment. Only the bearing face is divided for the feet or arms."""
    part = Solid()
    start = bed(s,a,b,y,half=half)
    end = bed(s,a,b,seat,half=half)
    upward = seat > y
    def face(q):
        part.face(q if upward else q[::-1])
    face(start)
    for i in (1,3):
        face([start[i-1],end[i-1],end[i],start[i]])
    for u,v in pairwise(cuts):
        face(bed(s,a,b,seat,u,v,half)[::-1])
    for r in (a,b):
        line = [chord(r,seat,s,t,half) for t in cuts]
        l,h = (chord(r,y,s,t,half) for t in (0,1))
        if r == a:
            l,h,line = h,l,line[::-1]
        for p,q in pairwise(line):
            face([l,p,q])
        face([l,line[-1],h])
    return part


class Arena:
    """Stream the same castings to a fast mesh survey or the semantic compiler."""
    def __init__(self, emit):
        self.emit = emit

    def put(self, role, part, **tags):
        self.emit(role, part.mesh(), **tags)

    def slab(self, role, footprint, top, **tags):
        self.put(role, Solid().loft(footprint, level(footprint,top)), **tags)

    def bay(self, role, s, a, b, low, high, lo=0., hi=1., **tags):
        self.slab(role, bed(s,a,b,low,lo,hi), high, station=s, **tags)

    def shell(self):
        for course,j,corners in net():
            pan,rib = coffer(corners)
            self.put('pan', pan, course=course, cell=j)
            self.put('rib', rib, course=course, cell=j)
        y = shelf(EYE)
        for j in range(FORKS):
            s = 2*j+1
            for role,a,b,low,high in [('collar',4.64,EYE,y-depth(EYE),y),
                                       ('curb',4.64,EYE,y,y+.28)]:
                self.slab(role, bed(s,a,b,low,half=1),high,station=s)
            self.slab('fin', bed(s,4.66,5.16,y+.28,0,.18,1),y+1.57,station=s)
            self.slab('lantern', bed(s,4.84,4.90,y+.28,.18,1,1),y+1.57,station=s)
            # Folded conical roof and central boss over the daylight drum.
            e = [polar(5.53,y+1.57,k) for k in (s-1,s+1)]
            c = [polar(.92,y+2.12,k) for k in (s-1,s+1)]
            for q in ([c[0],e[0],e[1],c[1]], [(0,y+2.12,0),*c]):
                self.put('visor',Solid().loft(q,[(x,h+.15,z) for x,h,z in q]),station=s)

    def frame(self):
        for s in range(N):
            self.bay('rim',s,RADIUS,31.,EAVE-depth(RADIUS),EAVE)
            cuts = [0,.09,.43,.57,.91,1] if s%2 else [0,1]
            self.put('ring',band(s,RADIUS,31.,EAVE-depth(RADIUS),BEARING,cuts),station=s)
            # Two concrete folds per station; low points at paired bearings.
            for u,v in ((0,.5),(.5,1)):
                root = [chord(31.,EAVE,s,f) for f in (u,v)]
                tips = [polar(32.65,10.08+.39*cos(pi*k),k) for k in (s+u-.5,s+v-.5)]
                top = [root[0],*tips,root[1]]
                bottom = [(x,y-d,z) for (x,y,z),d in zip(top,(.24,.10,.10,.24))]
                self.put('eaves',Solid().loft(bottom,top),station=s)
        for s in range(0,N,2):
            self.put('tie',band(s,37.9,39.5,0,GROUND,[0,.44,.5,.56,1],1),station=s)
            stem = Solid()
            for side in (-1,1):
                a = .44 if side < 0 else .5
                b = 0 if side < 0 else .5
                toe = bed(s,37.9,39.5,GROUND,a,a+.06,1)
                fork = bed(s,34.84,36.05,KNEE,b,b+.5,.245)
                stem.loft(toe,fork)
                start = .57 if side < 0 else .09
                head = bed(s+side,RADIUS,31.,BEARING,start,start+.34)
                self.put('arm',Solid().loft(fork,head),station=s,side=side)
            self.put('stem',stem,station=s)

    def enclosure(self):
        for s in range(N):
            # Two different polygon orders at the inner and outer curbs.
            self.slab('floor',[(0,0,0),polar(FRONT,0,s-.5),polar(FRONT,0,s+.5)],
                      GROUND,station=s)
            self.bay('floor',s,FRONT,30,0,GROUND)
            for u,v in ((0,.5),(.5,1)):
                t = 2*((s+u+.5)//2)
                p,q = (chord(37.9,0,t,(s+f+.5-t)/2,1) for f in (u,v))
                left,right = chord(30,0,s,u),chord(30,0,s,v)
                for j in range(6):
                    a,b = j/6,(j+1)/6
                    flag = [lerp(left,p,a),lerp(left,p,b),lerp(right,q,b),lerp(right,q,a)]
                    self.slab('forecourt',flag,GROUND,station=s,course=j)
            self.bay('transom',s,29.55,30,BEARING,EAVE-depth(RADIUS))
            self.bay('transom',s,29.55,30,3.44,3.88)
            self.bay('transom',s,29.58,30,6.46,6.68)
            for base,top in ((3.88,6.46),(6.68,BEARING)):
                for i in range(3):
                    u,v = i/3,(i+1)/3
                    self.bay('mullion',s,29.65,29.97,base,top,u,u+.037)
                    self.bay('clerestory',s,29.75,29.81,base,top,u+.037,v)
            if s%6 == 1:
                for u in (0,.92):
                    self.bay('mullion',s,29.55,30,GROUND,3.44,u,u+.08)
            elif s%6 in (0,2):
                for i in range(2):
                    self.bay('mullion',s,29.59,29.99,GROUND,3.44,i/2,i/2+.05)
                    self.bay('door',s,29.7,29.78,GROUND,3.44,i/2+.05,(i+1)/2)
            else:
                self.bay('drum',s,29.56,30,GROUND,3.44)

    def stands(self):
        for s in range(N):
            if s%6 == 1:  # arena-level passage, aligned with a gap in the trestles
                continue
            for j in range(ROWS):
                a = FRONT+j*RUN
                b = a+RUN
                y = GROUND+(j+1)*STEP
                if s%6 == 4:
                    self.bay('stair',s,a,a+RUN/2,GROUND,y-STEP/2,row=2*j)
                    self.bay('stair',s,a+RUN/2,b,GROUND,y,row=2*j+1)
                    continue
                # Continuous folded rake, carried on radial webs. Only the
                # toe rests directly on the slab; the undercroft is hollow.
                lo,hi = max(GROUND,y-STEP-.20),y-.20
                def incline(u,v):
                    return [(x,h,z) for (x,_,z),h in zip(bed(s,a,b,0,u,v),(lo,hi,hi,lo))]
                self.slab('tier',incline(0,1),y,station=s,row=j)
                if j:
                    self.put('raker',Solid().loft(bed(s,a,b,GROUND,0,.085),incline(0,.085)),
                             station=s,row=j)
                n = round((a+.4)*PITCH/.445)
                for i in range(n):
                    l,r = max(.024,(i+.055)/n), min(.976,(i+.945)/n)
                    # Folded bucket: the heel shares a full face with the
                    # sitting surface and another with the inclined back.
                    seat = Solid().loft(bed(s,a+.30,b-.135,y,l,r),bed(s,a+.25,b-.135,y+.09,l,r))
                    heel = bed(s,b-.135,b-.06,y,l,r)
                    seat.loft(heel,level(heel,y+.09))
                    seat.loft(level(heel,y+.09),bed(s,b-.085,b-.03,y+.33,l,r))
                    self.put('seat',seat,station=s,row=j,place=i)
            self.bay('rail',s,b-.03,b,y,y+.91)
            if s%6 in (0,2):
                u = .978 if s%6==0 else 0
                for j in range(ROWS):
                    a = FRONT+j*RUN
                    h = GROUND+(j+1)*STEP
                    self.bay('rail',s,a,a+RUN-.06,h,h+.78,u,u+.022,row=j)

    def game(self):
        turn = yaw(COURT_ANGLE)
        def rect(role,x0,x1,z0,z1,low,high):
            q = [(x,low,z) for x,z in ((x0,z0),(x1,z0),(x1,z1),(x0,z1))]
            self.slab(role,q @ turn,high)
        y = GROUND+.025
        rect('court',-14,14,-7.5,7.5,GROUND,y)
        for c,d in ((-7.5,-1.84),(-1.75,1.75),(1.84,7.5)):
            rect('paint',-.042,.042,c,d,y,y+.009)
        for k in range(N):
            self.bay('paint',k+.5,1.75,1.84,y,y+.009)
        for sign in (-1,1):
            def strip(a,b,c,d):
                rect('paint',*sorted((sign*a,sign*b)),c,d,y,y+.009)
            strip(13.91,14,-7.5,7.5)
            for z in (-7.5,-2.44,2.35,7.41):
                strip(.042 if abs(z)>3 else 8.15,13.91,z,z+.09)
            strip(8.15,8.24,-2.35,2.35)
            for k in range(-18,18):
                for r in (1.8,6.62):
                    cx = sign*(8.2 if r<2 else 12.43)
                    q = [(cx+x,y,z) for x,_,z in bed(k+(.5 if sign<0 else 36.5),r-.045,r+.045,0)]
                    self.slab('paint',q @ turn,y+.012)
            # Two cantilever standards with glass and open rims.
            def part(role,a,b,c,d,h,t):
                rect(role,*sorted((sign*a,sign*b)),c,d,y+h,y+t)
            part('post',14.34,15.73,-.62,.62,-.025,.29)
            part('post',14.87,15.23,-.20,.20,.29,3.64)
            part('post',12.87,14.87,-.135,.135,3.33,3.64)
            part('board',12.8,12.87,-.9,.9,2.90,3.95)
            part('basket',12.65,12.80,-.06,.06,2.99,3.05)
            for k in range(24):
                q = [(x+12.42*sign,h,z) for x,h,z in bed(3*k,.211,.24,y+3.01,half=1.5)]
                self.slab('basket',q @ turn,y+3.05)

    def assemble(self):
        self.shell()
        self.frame()
        self.enclosure()
        self.stands()
        self.game()


def route():
    """Two walking lines through each radial gate and up each secondary flight."""
    for s in range(1,N,6):
        for t in (.37,.63):
            for r in np.linspace(39.1,16.4,52):
                x,_,z = chord(r,0,s,t)
                yield x,z,GROUND
            for i in range(2*ROWS):
                x,_,z = chord(FRONT+(i+.5)*RUN/2,0,s+3,t)
                yield x,z,GROUND+(i+1)*STEP/2


FRAME = {'pan','rib','collar','rim','ring','arm','stem','tie'}


def interfaces(tri):
    """Indices of *opposed*, vertex-for-vertex coincident triangles at GLB precision."""
    points = np.array(tri, dtype=np.float32, order='C')
    points[abs(points)<1e-9] = 0  # including signed zeros on the axes
    key = np.sort(points.view('V12').reshape(-1,3), axis=1).view('V36').ravel()
    order = np.argsort(key)
    same = key[order[:-1]] == key[order[1:]]
    if (same[:-1] & same[1:]).any():
        raise ValueError('triply occupied joint')
    i,j = order[:-1][same],order[1:][same]
    a,b,c = points.transpose(1,0,2)
    normals = np.cross(b-a,c-a)
    if (np.einsum('ij,ij->i',normals[i],normals[j]) >= 0).any():
        raise ValueError('coincident faces do not oppose')
    return i,j


def survey(tri, owners, roles):
    """Rebuild the bearing graph from geometry, without IDs, station or row tags.

    Count both triangles of every bearing quad, not a point or AABB contact.
    Require single closed circuits, not just the right total length of beam.
    """
    ids = np.flatnonzero(np.isin(roles,list(FRAME))[owners])
    a,b = interfaces(tri[ids])
    graph = defaultdict(Counter)
    totals = Counter()
    for i,j in zip(owners[ids[a]],owners[ids[b]]):
        graph[i][j] += 1
        graph[j][i] += 1
        totals['-'.join(sorted((roles[i],roles[j])))] += 1
    for i,role in enumerate(roles):
        if role not in FRAME:
            continue
        by_role = defaultdict(list)
        for k,count in graph[i].items():
            by_role[roles[k]].append(count)
        if role == 'pan':
            valid = by_role == {'rib':[6]} or by_role == {'rib':[8]}
        elif role == 'rib':
            valid = by_role in ({'rib':[2]*4,'pan':[8]}, {'rib':[2,2],'pan':[6],'rim':[2]},
                                {'rib':[2,2],'pan':[6],'collar':[2]})
        elif role == 'collar':
            valid = by_role == {'collar':[2,2],'rib':[2]}
        elif role == 'rim':
            valid = by_role == {'rim':[2,2],'rib':[2],'ring':[2]}
        elif role == 'ring':
            valid = by_role in ({'ring':[2,2],'rim':[2]}, {'ring':[2,2],'rim':[2],'arm':[2,2]})
        elif role == 'arm':
            valid = by_role == {'ring':[2],'stem':[2]}
        elif role == 'stem':
            valid = by_role == {'arm':[2,2],'tie':[4]}
        else:
            valid = by_role == {'tie':[2,2],'stem':[4]}
        if not valid:
            raise ValueError(f'broken {role} bearing on {i}: {dict(by_role)}')
    cycles = {}
    for role,expected in (('collar',FORKS),('rim',N),('ring',N),('tie',FORKS)):
        members = set(np.flatnonzero(roles==role))
        reached = set()
        stack = list(members)[:1]
        while stack:
            i = stack.pop()
            if i not in reached:
                reached.add(i)
                stack.extend(k for k in graph[i] if k in members)
        if reached != members or len(reached) != expected:
            raise ValueError(f'open or split {role} circuit')
        cycles[role] = len(reached)
    if totals['arm-stem'] != 4*FORKS or totals['pan-rib'] != 2*(4*N*(COURSES-1)+3*(N+FORKS)):
        raise ValueError('incomplete shell or trestles')
    return {'circuits':cycles, 'opposed_triangle_pairs':dict(sorted(totals.items())),
            'rib_beds':totals['rib-rib']//2, 'arm_bearings':totals['arm-ring']//2}


def eyes(tri, owners, roles):
    """Seat-envelope centres, at a notional seated eye 1.16 m over the tread."""
    mask = (roles=='seat')[owners]
    _,indices = np.unique(owners[mask], return_inverse=True)
    low = np.full((int(indices.max())+1,3),np.inf)
    high = -low
    np.minimum.at(low,indices,tri[mask].min(1))
    np.maximum.at(high,indices,tri[mask].max(1))
    result = (low+high)/2
    result[:,1] = low[:,1]+1.16
    return result


def obscured(tri, seats):
    """Exact segment/triangle test from centre mark to each eye, empty arena.

    Preselect by angular wedge. In the basis of the three vertex vectors
    from the mark, a ray hits if the eye has nonnegative coordinates with
    sum >= 1 (the face is at sum 1). No backface culling or depth raster.
    """
    focus = np.array([0.,GROUND+.06,0.])
    t = tri[(tri[:,:,1].max(1)>focus[1]) & (tri[:,:,1].min(1)<seats[:,1].max())]-focus
    a,b,c = t.transpose(1,0,2)
    cross = np.stack((np.cross(b,c),np.cross(c,a),np.cross(a,b)),axis=1)
    det = np.einsum('ij,ij->i',a,cross[:,0])
    sector = np.rint(np.arctan2(seats[:,2],seats[:,0])/PITCH).astype(int)%N
    blocked = np.zeros(len(seats),bool)
    for s in np.unique(sector):
        def side(k):
            return t[:,:,2]*cos(k*PITCH)-t[:,:,0]*sin(k*PITCH)
        keep = ((abs(det)>1e-10) & (side(s-.5).max(1)>=0) & (side(s+.5).min(1)<=0))
        inv = cross[keep]/det[keep,None,None]
        rays = seats[sector==s]-focus
        coord = inv.reshape(-1,3) @ rays.T
        u,v,w = coord.reshape(-1,3,len(rays)).transpose(1,0,2)
        blocked[sector==s] = ((u>=0)&(v>=0)&(w>=0)&(u+v+w>=1)).any(0)
    return blocked


class Palazzetto(Composer):
    module = sys.modules[__name__]
    PALETTE = {
        'pan':(185,175,151,255), 'rib':(239,230,204,255), 'roof':(218,216,201,255),
        'tie':(208,201,179,255), 'eaves':(233,226,204,255), 'arm':(230,220,193,255),
        'stem':(224,214,191,255), 'column':(184,178,162,255), 'drum':(164,101,72,255),
        'mullion':(55,73,71,255), 'window':(69,129,143,255), 'lantern':(164,212,211,255),
        'transom':(209,198,168,255), 'slab':(187,180,160,255), 'raker':(153,145,132,255),
        'tier':(155,150,139,255), 'stair':(220,199,157,255), 'rail':(73,101,102,255),
        'floor':(127,124,113,255), 'court':(224,152,80,255), 'paint':(255,244,203,255),
        'basket':(247,70,25,255), 'post':(31,79,96,255), 'board':(193,230,222,255),
    }

    def place(self, role, mesh, **tags):
        self.mesh(role,mesh,**tags)
        p = self.placements[-1]
        if role == 'seat':
            row = tags['row']
            p.material = ((195,60,40,255) if row<5 else (227,127,49,255) if row==5
                          else (39,108,126,255) if row<12 else (41,74,97,255))
        if role in ('pan','forecourt','seat','tier'):
            shift = self.rng.randint(-9,8)
            p.material = (*(c+shift for c in p.material[:3]),255)

    def compose(self):
        Arena(self.place).assemble()
        return self.document({'span':2*RADIUS, 'rise':RISE, 'forks':FORKS, 'pan_courses':COURSES+1,
                              'pan_field_m':.085, 'seating_rows':ROWS, 'court_m':[28,15]})


def build():
    request = BuildRequest(architect=PRODUCT, product=PRODUCT, style='modern', detail='concept')
    return compile_document(Palazzetto(request).compose())
