"""Rani-ki-Vav, Patan · a Chaulukya stepwell in working section.

Study of the *proposed original* frame, NOT the present ruins. Source: India's
nomination, https://whc.unesco.org/uploads/nominations/922.pdf (PDF pages
28–29, 44–54, 56–57). In particular table 2.2, not a repeated colonnade:
the third pavilion widens unevenly, the fourth contracts into the well, and
the two-storey prop in the kund has four additional plain pillars. The shaft
is a funnel with a flattened east face, not a cylinder. +X west, Y up, metres.

Inventions include the regular vertical module, exact flights, ashlar cuts,
abstract reliefs, port dimensions and reconstruction of lost upper levels.
Water levels are scenarios, not historic readings. No soil, flow or stress
simulation. The GLB is dry so any water plane can be investigated on reload.
"""
from functools import lru_cache
from itertools import pairwise
from math import ceil, cos, pi, sin
import sys

import numpy as np
import trimesh

from core.architectural_geometry import extrude_profile
from .compiler import compile_document
from .historic import Composer, Form, _bond
from .schema import ArchitectInfo, BuildRequest

PRODUCT = 'rani-ki-vav'
ARCHITECT = ArchitectInfo(PRODUCT, '1.0.0', 'Patan · Rani-ki-Vav')
FORMS = {PRODUCT: Form(PRODUCT, ARCHITECT.title, (73,36,23), ('udayamati',),
                       frozenset({'tread','turret','capital','shaft','lintel','liner','torana'}))}
KINDS = {
    'fill':'foundation', 'back':'wall', 'ashlar':'wall', 'plinth':'column', 'shaft':'column',
    'plain':'column', 'vase':'column', 'capital':'column', 'engaged':'column', 'lintel':'lintel',
    'joist':'tie', 'slab':'slab', 'bead':'ornament', 'tile':'slab', 'tread':'circulation',
    'turret':'circulation', 'string':'wall', 'pilaster':'column', 'recess':'wall',
    'relief':'ornament', 'halo':'ornament', 'spire':'ornament', 'crown':'ornament',
    'torana':'lintel', 'liner':'wall', 'tail':'wall', 'lip':'wall', 'bracket':'column', 'draw':'slab',
    'floor':'foundation', 'coping':'slab',
}
DEFAULT_SUBSTANCE = 'sandstone'
# Bulk brick foundations under each step, not tall isolated columns of soil.
SUBSTANCES = {'fill':'fired-clay-brick', 'back':'fired-clay-brick'}
BASE, GRADE, STOREY = .45, 30.45, 23/7
RISE, RUN = STOREY/18, 9.5/6  # six steps per run
CENTRE, OUTER, SIDES = 65.75, 5.75, 40
KUND, LAST = 45., 54.5
SIDES_OF_WALK = (-1, 1)


def level(depth):
    return GRADE-depth*STOREY


BED = level(7)


def half(depth):
    return 10.3-.8*depth


# East edge, west edge, depth in storeys, pillar rows from bottom up.
# Negative counts denote the two extra plain ends in each lower tank row.
FRAMES = {
    'I':    (11.,16.,2, [(6,6,6)]*2),
    'II':   (25.5,30.5,4, [(6,6,6)]*4),
    'III':  (40.,45.,6, [(4,4,4)]*2+[(4,4,6)]+[(6,6,8)]*3),
    'kund': (49.75,54.5,7, [(-6,-6),(6,6)]),
    'IV':   (54.5,60.,7, [(2,2,2,2)]*4+[(4,2,2,2)]*3),
}


def width(group, k):
    if group == 'IV':
        return 3.3
    return 4.7 if group == 'kund' else half(k)


# In XZ, positive order looks *down*; the bottom cap keeps this winding.
@lru_cache(None)
def skin(n, layers, fan=False):
    faces = []
    for i in range(n):
        j = (i+1)%n
        for a in range(0,(layers-1)*n,n):
            # Opposite sides of a wedge must choose the same diagonal as
            # the adjacent wedge, even at the warped tail of the funnel.
            if n==4 and i>=2:
                faces.extend(((a+i,a+i+n,a+j),(a+i+n,a+j+n,a+j)))
            else:
                faces.extend(((a+i,a+i+n,a+j+n),(a+i,a+j+n,a+j)))
        if fan or 0 < i < n-1:
            b = n*layers if fan else 0
            t = b+1 if fan else n*(layers-1)
            faces.extend(((b,i,j),(t,j+n*(layers-1),i+n*(layers-1))))
    return np.asarray(faces)


def solid(points, faces):
    return trimesh.Trimesh(points, faces, process=False)


def box(x0,x1,y0,y1,z0,z1):
    return solid([(x,y,z) for y in (y0,y1) for x,z in ((x0,z0),(x1,z0),(x1,z1),(x0,z1))],
                 skin(4,2))


@lru_cache(None)
def turning(section):
    """(height, half-width, corner cut) rings. A separate four-armed bracket."""
    pts = []
    for y,r,c in section:
        if c < 0:
            quadrant = [(r,-.19),(r,.19),(.19,.19)]
        else:
            quadrant = [(r,-r*c),(r,r*c)]
        for _ in range(4):
            pts.extend((x,y,z) for x,z in quadrant)
            quadrant = [(-z,x) for x,z in quadrant]
    n = len(pts)//len(section)
    pts.extend([(0,section[0][0],0),(0,section[-1][0],0)])
    return np.asarray(pts), skin(n,len(section),True)


# Square bhitta, a panelled stem, constricted kalasha, four ogival arms.
POST = {
    'plinth':((0,.36,.94),(.14,.36,.94),(.19,.29,.94),(.27,.29,.94),(.32,.33,.94),(.39,.33,.94)),
    'shaft':((.39,.26,.87),(.82,.26,.87),(.87,.285,.72),(.96,.285,.72),
             (1,.235,.75),(1.38,.235,.75),(1.46,.26,.55)),
    'vase':((1.46,.26,.55),(1.54,.26,.55),(1.58,.205,.414),(1.65,.205,.414),
            (1.76,.29,.414),(1.88,.27,.414),(1.95,.19,.414),(2,.19,.414),
            (2.055,.31,.92),(2.14,.31,.92)),
    'capital':((2.14,.29,-1),(2.21,.36,-1),(2.24,.47,-1),(2.36,.51,-1),
               (2.41,.61,-1),(STOREY-.59,.61,-1)),
}


def flights():
    """A run starts high at the axis (+), high in the aisles (-), or is axial (0)."""
    for stage, (x, pattern) in enumerate(((1.5,[0]*6),(16,[0,1,-1,1,-1,0]),
                                          (30.5,[1,-1,1,-1,1,-1]),(45,[1,-1,0]))):
        for i,turn in enumerate(pattern):
            yield x+i*RUN, level(stage*2)-i*6*RISE, half(min(2*stage+2,7)),turn


def stair_sections(w, turn):
    """Truncated pyramids at 4.8 m centres, with six cuts down either flank."""
    edges = {0., w}
    for c in (0.,4.8,9.6):
        for i in range(6):
            for sign in SIDES_OF_WALK:
                t = c+sign*(.60+i*.28)
                if 0 < t < w:
                    edges.add(t)
    for a,b in pairwise(sorted(edges)):
        r = abs(((a+b)/2+2.4)%4.8-2.4)
        step = max(0,min(6,1+int(np.floor((r-.60)/.28))))
        yield a,b,step if turn>0 else 6-step


@lru_cache(None)
def carving(shape):
    """Shallow reliefs in individual sunk panels, not pictures on the masonry."""
    profiles = {
        'relief': [(-.28,0),(.22,0),(.18,.10),(.11,.16),(.20,.63),(.10,.85),
                   (.16,1.05),(.29,.90),(.32,.72),(.40,.79),(.38,1.05),(.21,1.26),
                   (.065,1.30),(.14,1.43),(.10,1.61),(0,1.74),(-.13,1.56),(-.13,1.4),
                   (-.07,1.31),(-.24,1.24),(-.36,1.42),(-.35,1.61),(-.43,1.54),
                   (-.46,1.37),(-.28,1.03),(-.19,1.12),(-.09,.87),(-.22,.69),(-.12,.16)],
        'halo': [(.28*cos(i*pi/8),1.46+.28*sin(i*pi/8)) for i in range(16)],
        'spire': [(-.54,0),(.54,0),(.54,.09),(.39,.13),(.39,.21),(.24,.21),(.24,.3),
                  (.09,.3),(0,.45),(-.09,.3),(-.24,.3),(-.24,.21),(-.39,.21),(-.39,.13),(-.54,.09)],
        'bead': [(-.095,0),(0,-.097),(.095,0),(0,.097)],
    }
    m = extrude_profile(profiles[shape],1.)
    return np.asarray(m.vertices),np.asarray(m.faces)


class Vav:
    """Emit the same closed, world-space stones to the compiler or a fast survey."""
    def __init__(self, emit):
        self.emit = emit

    def block(self, role, *bounds, **tags):
        if role not in ('fill','back','ashlar','tile','coping','floor'):
            self.emit(role,box(*bounds),**tags)
            return
        # Cut deep foundations into lifts and the exposed face into smaller flags.
        core = role in ('fill','back')
        if core:
            tags['unit'] = 'core'
        spans = list(zip(bounds[::2],bounds[1::2]))
        axes = sorted(range(3),key=lambda i: spans[i][1]-spans[i][0])
        for i,limit in zip(axes,(1.7,4.2,4.2) if core else (1.4,2.5,3.2)):
            a,b = spans[i]
            spans[i] = _bond(a,b,ceil((b-a)/limit-1.e-9),False)
        for x in spans[0]:
            for y in spans[1]:
                for z in spans[2]:
                    self.emit(role,box(*x,*y,*z),**tags)

    def turned(self, role, section, x,y,z, scale=(1,1,1), **tags):
        v,f = turning(section)
        self.emit(role,solid(v*scale+[x,y,z],f),**tags)

    def relief(self, role, x,y,z, scale):
        v,f = carving(role)
        self.emit(role,solid(v*scale+[x,y,z],f[:,::-1] if scale[0]<0 else f))

    def path(self):
        def pave(role,a,b,y,c,d):
            if role!='tile':
                self.block('fill',a,b,base,y-.26,c,d)
            self.block(role,a,b,y-.26,y,c,d)

        for a,b,depth in [(-1.5,1.5,0)]+[(a,b,d) for a,b,d,_ in FRAMES.values()]:
            w = 11.5 if not depth else 3.3 if a==LAST else half(depth)
            self.block('fill',a,b,0,level(depth)-.26,-w,w)
            for i,(u,v) in enumerate(_bond(a,b,round(b-a),False)):
                for c,d in _bond(-w,w,round(2*w/1.2),i%2):
                    pave('tile',u,v,level(depth),c,d)
        for a,y,w,turn in flights():
            base = y-6*RISE-.46
            self.block('fill',a,a+RUN,0,base,-w,w)
            if turn:
                for c,d,j in stair_sections(w,turn):
                    for s in SIDES_OF_WALK:
                        pave('turret',a,a+RUN,y-j*RISE,*sorted((s*c,s*d)))
            else:
                for j in range(6):
                    for c,d in _bond(-w,w,round(2*w/1.2),j%2):
                        pave('tread',a+j*RUN/6,a+(j+1)*RUN/6,y-(j+1)*RISE,c,d)

    def niche(self, a,b,y,s,w,index):
        x = (a+b)/2
        def face(role,l,r,h,t,front):
            self.block(role,l,r,y+h,y+t,*sorted((s*(w+front),s*(w+.54))))
        # The central tablet sits back from both colonnettes and the miniature spire.
        face('recess',a+.13,b-.13,.57,2.78,.35)
        for l in (a,b-.13):
            face('pilaster',l,l+.13,.48,2.78,.075)
        face('string',a+.13,b-.13,.48,.57,.14)
        self.relief('halo',x,y+.57,s*(w+.31),(1,1,.08))
        # The raised silhouette bears on the sill and the front plane of the halo.
        self.relief('relief',x,y+.57,s*(w+.19),((-1)**index,1,.16))
        self.relief('spire',x,y+2.32,s*(w+.19),(1,1,.32))

    def walls(self):
        # Each course of wall retreats a full 80 cm, forming the side terraces.
        for a,b,depth in ((1.5,16.,2),(16.,30.5,4),(30.5,45.,6),(45.,54.5,7),(54.5,60.,7)):
            wall = (lambda k: 3.3) if a==LAST else half
            for s in SIDES_OF_WALK:
                def strip(role,l,r,y,t,c,d):
                    self.block(role,l,r,y,t,*sorted((s*c,s*d)))
                strip('fill',a,b,0,level(depth),wall(depth),11.5)
                for k in range(1,depth+1):
                    y,w = level(k),wall(k)
                    # Leave the concealed part of the revetment uncarved.
                    start = a if depth==7 else a+max(0,k+1-depth)*4.75
                    strip('back',a,b,y,y+STOREY-.18,w+.54,11.5)
                    for j,(u,v) in enumerate(_bond(a,b,round((b-a)/1.32),k%2)):
                        strip('coping',u,v,y+STOREY-.18,y+STOREY,w,11.5 if k==1 else w+.81)
                        if k>1:
                            strip('back',u,v,y+STOREY-.18,y+STOREY,w+.81,11.5)
                    for j,(lo,hi) in enumerate(((0,.23),(.23,.48),(2.78,2.94),(2.94,STOREY-.18))):
                        for u,v in _bond(a,b,round((b-a)/1.2),j%2):
                            strip('string',u,v,y+lo,y+hi,w+(j%2)*.09,w+.54)
                    if start>a:
                        strip('ashlar',a,start,y+.48,y+2.78,w,w+.54)
                    for i,(u,v) in enumerate(_bond(start,b,int((b-start)/1.43),False)):
                        self.niche(u,v,y,s,w,i+k)

    def frame(self, group):
        a,b,d,storeys = FRAMES[group]
        tank = group=='kund'
        for j,rows in enumerate(storeys):
            k = d-j
            y,h,w = level(k),level(k-1),width(group,k)
            pitch = 2*w/(1+min(map(abs,rows)))
            if group=='IV':
                pitch = 2.04 if j<4 else 1.65
            xs = [a+(b-a)*(i+.5)/len(rows) for i in range(len(rows))]
            for i,(n,x) in enumerate(zip(rows,xs)):
                count = min(abs(n),min(map(abs,rows)))
                zs = [(l-(count-1)/2)*pitch for l in range(count)]
                if count<abs(n):  # add the outer pair without losing the joist axes
                    zs = [-w+1.033,*zs,w-1.033]
                tags = dict(group=group, tier=j, row=i)
                for l,z in enumerate(zs):
                    if n<0 and l in (0,abs(n)-1):
                        self.block('plain',x-.46,x+.46,y,h-.59,z-.28,z+.28,**tags)
                    else:
                        for role,section in POST.items():
                            self.turned(role,section,x,y,z,**tags)
                    if i+1<len(xs) and (abs(rows[i+1])>=abs(n) or 0<l<len(zs)-1):
                        self.block('joist',x+.27,xs[i+1]-.27,h-.59,h-.23,z-.17,z+.17,**tags)
                for s in SIDES_OF_WALK:
                    self.block('engaged',x-.34,x+.34,y,h-.59,*sorted((s*(w-.42),s*w)),**tags)
                for c,e in pairwise([-w,*zs,w]):
                    self.block('lintel',x-.27,x+.27,h-.59,h-.23,c,e,**tags)
                    # Keep the lozenges on the exposed elevation, off the joist beds.
                    if i in (0,len(xs)-1):
                        sign = 1 if i else -1
                        for r in (.27,.5,.73):
                            v,f = carving('bead')
                            point = [x+sign*.30,h-.41,c+(e-c)*r]
                            self.emit('bead',solid(v[:,::-1]*[.06,1,1]+point,f[:,::-1]))
                dx = .43 if tank else (b-a)/len(rows)/2
                for c,e in _bond(-w,w,round(2*w/1.05),False):
                    self.block('slab',x-dx,x+dx,h-.23,h,c,e,**tags)

    def gate(self):
        for s in SIDES_OF_WALK:
            for section in POST.values():
                self.turned('torana',section,0,GRADE,2*s,(1.48,1.58,1.48))
        head = GRADE+(STOREY-.59)*1.58
        for i,(w,r,t) in enumerate(((2.62,.45,.34),(2.7,.51,.16),(2.92,.66,.22))):
            for a,b in pairwise([-w,-1.46,1.46,w]):
                self.block('torana',-r,r,head,head+t,a,b)
            head += t
        for j in range(-6,7):
            y = head-.72
            t = .18+.52*(abs(j)/6)**2
            self.block('torana',-.28,.28,y-t,y,j*.166-.083,j*.166+.083)
            self.turned('crown',((0,.18,.86),(.11,.18,.86),(.23,.09,.65),(.32,.045,.42)),
                        0,head,j*.42,(1,1+2*(j%3==0),1))

    def well(self):
        # Forty sectors, clipped east, with *through* openings into the mandapa.
        self.block('floor',60,71.5,0,BASE,-OUTER,OUTER)
        for s in SIDES_OF_WALK:
            c,d = sorted((s*OUTER,s*11.5))
            self.block('fill',60,71.5,0,GRADE-.23,c,d)
            for a,b in _bond(60,71.5,10,False):
                self.block('tile',a,b,GRADE-.23,GRADE,c,d)
        for i in range(-20,20):
            def point(j,y,offset=None):
                theta = 2*pi*(j%SIDES)/SIDES
                u,v = -cos(theta),-sin(theta)
                if offset is None:
                    r = OUTER/max(abs(u),abs(v))
                else:
                    r = 3.5+.05*(y-BASE)-offset
                    u = max(u,-cos(pi/5))
                return CENTRE+r*u,y,r*v

            def sector(role, lo,hi, low=0,high=0, front=None, **tags):
                pts = [point(j,y,r) for y,t in ((lo,low),(hi,high))
                       for j,r in ((i,t),(i,front),(i+1,front),(i+1,t))]
                if role=='liner':
                    p = np.asarray(pts)
                    mid = (p+p[[1,0,3,2,5,4,7,6]])/2
                    rear = [mid[k] if k%4 in (0,3) else pt for k,pt in enumerate(p)]
                    self.emit('tail',solid(rear,skin(4,2)),sector=i,**tags)
                    pts = [mid[k] if k%4 in (1,2) else pt for k,pt in enumerate(p)]
                self.emit(role,solid(pts,skin(4,2)),sector=i,**tags)

            for j in range(14):
                sector('liner',BASE+j*.5,BASE+(j+1)*.5,course=j)
            for k in range(1,8):
                for j in range(7):
                    if -2<=i<2 and j<5:
                        continue
                    y = level(k)+j*STOREY/7
                    sector('liner',y,y+STOREY/7,course=14+(7-k)*7+j)
                if i not in range(-2,2):
                    sector('lip',level(k),level(k)+.16,.16,.12,0)
            sector('liner',GRADE,GRADE+.44,course=63)
            sector('liner',GRADE+.44,GRADE+.61,.09,.09,course=64)
            # Eight ogee corbels on the west arc, carrying a drawing ledge.
            if i>=16 or i< -16:
                h = level(2)
                for (a,r),(b,t) in pairwise([(-1.58,.18),(-1,.32),(-.82,.80),(-.50,.94),(-.28,1.3)]):
                    sector('bracket',h+a,h+b,r,t,0)
                sector('draw',h-.28,h,1.44,1.44,0)

    def assemble(self):
        self.path()
        self.walls()
        for name in FRAMES:
            self.frame(name)
        self.gate()
        self.well()


class Patan(Composer):
    module = sys.modules[__name__]
    PALETTE = {
        'fill':(137,84,55,255), 'back':(149,77,51,255), 'wall':(183,111,72,255),
        'liner':(188,123,88,255), 'slab':(215,157,108,255), 'circulation':(214,146,96,255),
        'column':(210,135,82,255), 'capital':(228,164,97,255), 'ornament':(237,171,103,255),
        'lintel':(172,88,51,255), 'joist':(191,111,63,255), 'string':(212,141,91,255),
        'torana':(192,94,50,255), 'recess':(113,59,48,255), 'halo':(159,79,43,255),
        'relief':(227,157,99,255), 'plinth':(167,87,51,255), 'turret':(233,172,119,255),
    }

    def place(self, role, mesh, **tags):
        self.mesh(role,mesh,**tags)
        p = self.placements[-1]
        shift = self.rng.randint(-13,10)
        p.material = (*(v+shift for v in p.material[:3]),255)

    def compose(self):
        Vav(self.place).assemble()
        return self.document({'grade_m':GRADE, 'kund_m':[9.5,9.4,23], 'levels':7,
                              'well_depth_m':30, 'well_diameters_m':[7,10],
                              'study':'Reconstructed frame; abstract reliefs and hypothetical stages'})


def build():
    request = BuildRequest(architect=PRODUCT,product=PRODUCT,style='chaulukya',detail='concept')
    return compile_document(Patan(request).compose())


# Mesh surveys below use neither placement order nor the tier/row/sector tags.
EPS = 1.e-5


def bounds(tri, owners, count):
    lo = np.full((count,3),np.inf)
    hi = -lo
    np.minimum.at(lo,owners,tri.min(1))
    np.maximum.at(hi,owners,tri.max(1))
    return lo,hi


def crossings(t, x, z):
    """Vertical intersections and the Y component of each oriented area vector."""
    a,b,c = t.transpose(1,0,2)
    b,c = b-a,c-a
    det = b[:,0]*c[:,2]-b[:,2]*c[:,0]
    with np.errstate(invalid='ignore',divide='ignore'):
        u = ((x-a[:,0])*c[:,2]-(z-a[:,2])*c[:,0])/det
        v = ((z-a[:,2])*b[:,0]-(x-a[:,0])*b[:,2])/det
    keep = (abs(det)>1.e-10)&(u>=-1.e-8)&(v>=-1.e-8)&(u+v<=1+1.e-8)
    return keep,a[keep,1]+u[keep]*b[keep,1]+v[keep]*c[keep,1],-det[keep]


def bearings(tri, owners, roles):
    """Opposing bed samples on both sides of joints and at both ends of beams."""
    lo,hi = bounds(tri,owners,len(roles))
    present = np.isfinite(lo[:,0])
    flat = np.ptp(tri[:,:,1],axis=1)<EPS
    order = np.flatnonzero(flat)
    order = order[tri[order,0,1].argsort()]
    ys = tri[order,0,1]
    top,foot = [],[]
    def meet(points, below, above):
        for x,y,z in points:
            a,b = ys.searchsorted([y-EPS,y+EPS])
            ids = order[a:b]
            hit,_,sign = crossings(tri[ids],x,z)
            contact = roles[owners[ids[hit]]]
            if not (any(r in below for r in contact[sign>0]) and
                    any(r in above for r in contact[sign<0])):
                raise ValueError(f'open bearing {below}/{above} at {x:.3f},{y:.3f},{z:.3f}')

    distribution = {}
    for role,expected in [('plinth',288),('shaft',288),('vase',288),('capital',288),('plain',4),
                          ('engaged',136),('lintel',360),('joist',186)]:
        ids = np.flatnonzero((roles==role)&present)
        if len(ids)!=expected:
            raise ValueError(f'missing or extra {role} in frame')
        centre = (lo[ids]+hi[ids])/2
        centre[:,1] = lo[ids,1]
        if role in ('joist','lintel'):
            axis = 0 if role=='joist' else 2
            for side in (-1,1):
                end = centre.copy()
                end[:,axis] = (lo[ids,axis]+.105 if side<0 else hi[ids,axis]-.105)
                for sign in (-1,1):
                    q = end.copy()
                    q[:,2-axis] += sign*.12
                    meet(q,{'capital','engaged','plain'}, {role})
            top.extend(ids)
        else:
            support = {'shaft':'plinth','vase':'shaft','capital':'vase'}.get(role)
            for dx,dz in ((-.12,-.11),(.12,.11)):
                meet(centre+[dx,0,dz],{support} if support else {'slab','tile','coping'},{role})
            if role in ('plinth','plain'):
                foot.extend(ids)
    for group,(a,b,_,_) in FRAMES.items():
        distribution[group] = int(((lo[foot,0]>=a-EPS)&(hi[foot,0]<=b+EPS)).sum())
    if distribution!={'I':36,'II':72,'III':98,'kund':24,'IV':62}:
        raise ValueError('unbalanced pavilion rows')
    return {'pillars':distribution,'beam_ends':2*len(top)}


def reservoir(tri, owners, roles):
    """Recover the 14 closed courses below the first port. Integrate the void.

    Each horizontal cap has a directed edge inside the outer block. At every
    height these must trace one polygon; successive courses must mate. The
    intervening similar polygons give frusta, not a constant-area tube.
    """
    t = tri[(roles=='liner')[owners] & (tri[:,:,1].max(1)<=BED+EPS)]
    caps = t[np.ptp(t[:,:,1],axis=1)<EPS]
    a,b,c = caps.transpose(1,0,2)
    up = np.cross(b-a,c-a)[:,1]>0
    volume,prev = 0.,None
    for j in range(14):
        area = []
        for upper in (False,True):
            y = BASE+(j+upper)*.5
            band = caps[(abs(a[:,1]-y)<EPS)&(up==upper)]
            if len(band)!=2*SIDES:
                raise ValueError('breached well course')
            edges = np.stack([band,np.roll(band,-1,axis=1)],axis=2).reshape(-1,2,3)
            inside = (np.linalg.norm(edges[:,:,[0,2]]-[CENTRE,0],axis=2)<4.0).all(1)
            ring = edges[inside][:,::1 if upper else -1,::2]
            # Adjacent vertices coincide at GLB precision. Walk the ring, not
            # an angle sort that could silently bridge a missing wedge.
            ring[abs(ring)<1.e-9] = 0  # a signed zero may move on GLB normalisation
            graph = {tuple(p):tuple(q) for p,q in ring.astype('f')}
            if len(graph)!=SIDES or (not upper and prev is not None and graph!=prev):
                raise ValueError('split well bed')
            p = next(iter(graph))
            todo = graph.copy()
            while p in todo:
                p = todo.pop(p)
            if todo or p!=next(iter(graph)):
                raise ValueError('open well ring')
            prev = graph
            (x,z),(u,v) = ring.transpose(1,2,0)
            area.append(abs((x*v-u*z).sum())/2)
        base,cap = area
        if j==0:
            first_area = base
        volume += (base+cap+(base*cap)**.5)/6
    return {'closed_courses':14,'floor_m2':round(float(first_area),5),
            'below_kund_m3':round(float(volume),5)}


def path(side, axial=False):
    """Waypoints along the descent, including crossings between the short stairs."""
    def landing(start,stop):
        for x in np.arange(start+.13,stop,.26):
            yield x,.31*side
    yield from landing(-1.5,1.5)
    for i,(a,_,_,turn) in enumerate(flights()):
        if not turn or axial:
            for j in range(6):
                yield a+(j+.5)*RUN/6,.31*side
        else:
            offsets = [.31,.74,1.02,1.3,1.58,1.86,2.24][::turn]
            for t in (.1,.26,.41):
                yield a+t*RUN,offsets[0]*side
            for z in offsets:
                yield a+.5*RUN,z*side
            for t in (.59,.74,.90):
                yield a+t*RUN,offsets[-1]*side
        if i in (5,11,17):
            yield from landing(a+RUN,a+RUN+5)
        if i==20:
            yield from landing(a+RUN,59.89)


def walk(tri,owners,roles,points):
    """Find paving under each station. Check the first 2 m, including burial.

    A solid can *contain* the whole vertical segment: count signed exits to
    infinity as well as intersections inside the segment. Offset the probes
    a fraction of a mm to avoid counting both halves of a shared diagonal.
    """
    x,z = np.array(points).T+np.array([[.000073],[-.000041]])  # keep the query off exact masonry joints
    keep = (tri[:,:,2].min(1)<=max(z))&(tri[:,:,2].max(1)>=min(z))
    t = tri[keep]
    lo,hi = t.min(1),t.max(1)
    paving = np.isin(roles,['tile','turret','tread'])[owners[keep]]
    heights = np.full(len(x),np.nan)
    clear = np.zeros(len(x),bool)
    for band in np.unique(np.floor(x)):
        ids = np.flatnonzero((lo[:,0]<band+1)&(hi[:,0]>=band))
        l,h = lo[ids],hi[ids]
        for i in np.flatnonzero(np.floor(x)==band):
            near = ids[(l[:,0]<=x[i])&(h[:,0]>=x[i])&(l[:,2]<=z[i])&(h[:,2]>=z[i])]
            hit,y,sign = crossings(t[near],x[i],z[i])
            floor = y[paving[near[hit]]&(sign>0)]
            if len(floor):
                heights[i] = floor.max()
                above = y>heights[i]+EPS
                clear[i] = (not (y[above]<heights[i]+2).any() and np.sign(sign[above]).sum()==0)
    return heights,clear


def ports(tri, z):
    """Open height intervals along a level line from tank to well at offset z.

    Clip every crossing triangle to the length of the test reach, slice at
    z and union its vertical shadows. Even a thin obstruction between piers
    counts; neither a metadata pass list nor just the waterline is tested.
    """
    from .projection import _clip_near
    lo,hi = tri.min(1),tri.max(1)
    mask = (hi[:,0]>53.77)&(lo[:,0]<CENTRE)&(lo[:,2]<=z)&(hi[:,2]>=z)
    t = tri[mask][:,:,[2,1,0]]
    t,_ = _clip_near(t,53.77)
    t[:,:,2] *= -1
    t,_ = _clip_near(t,-CENTRE)
    p = np.roll(t,1,axis=1)
    crossing = (t[:,:,0]>z)!=(p[:,:,0]>z)
    a,b = t[crossing],p[crossing]
    y = a[:,1]+(b[:,1]-a[:,1])*(z-a[:,0])/(b[:,0]-a[:,0])
    top = BED
    for low,high in sorted(map(sorted,y.reshape(-1,2))):
        if low>top+EPS and top<GRADE:
            yield float(top),float(min(low,GRADE))
        top = max(top,high)
    if top<GRADE-EPS:
        yield float(top),GRADE


def stage(heights,clear,sill,head):
    """First interruption on a dry-start descent under a rising well scenario.

    Only the bore supplies water. Once any tested throat is open below the
    head, assume static equalisation; a submerged lintel is not a shut valve.
    """
    wet = (head>sill+EPS)&(heights<=head+EPS)
    high_step = np.r_[False,abs(np.diff(heights))>.20]
    n = int(np.logical_and.accumulate(clear&~wet&~high_step).sum())
    cause = 'end' if n==len(clear) else 'water' if wet[n] else 'damage'
    return {'dry_prefix':n,'stop':cause,
            'last_dry_depth_m':round(float(GRADE-heights[n-1]),5) if n else None}
