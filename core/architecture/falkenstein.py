"""Falkenstein: five rays from a common focus beyond the Zeughaus."""
import numpy as np
import trimesh
from .grammar import Bounds, paved_below
from .historic import Voids, oriented_profile


GUNS = range(24, 57, 8)
STORES = (24, 32)


def bastion(c, X, Y, N, segment):
    def bed(a, b, z, end, top):
        for x in range(a, b):
            c.run('curtain', 'z', N(-(z+end)/2), X(x+.5), N(end-z), 0, Y(top-.4), X(1), grade='concept')
        c.slab('pavement', X(a), X(b), N(-end), N(-z), Y(top-.4), Y(top))

    bed(38,42,98,103,2)
    bed(62,67,98,108,5)
    bed(38,42,103,108,8)
    for f, z in enumerate((98,103)):
        for i in range(20):
            x = 42+i
            a,b = (2+.15*i,2.15+.15*i) if not f else (8-.15*i,7.85-.15*i)
            base = min(a,b)-.5
            c.run('curtain','z',N(-z-2.5),X(x+.5),N(5),0,Y(base),X(1),grade='concept')
            for j in range(5):
                profile = [(0,Y(base)),(X(1),Y(base)),(X(1),Y(b)),(0,Y(a))]
                c.mesh('stair',oriented_profile(profile,N(1),'x',X(x),N(-z-j-.5)),haul=(f,i,j))
            for edge in (z,z+4.6):
                c.member('dress',X(x),X(x+1),Y(min(a,b)),Y(max(a,b)+.9),N(-edge-.4),N(-edge))
    for a,b,h in [((62,-98),(67,-98),5),((67,-98),(67,-108),5),((67,-108),(62,-108),5),
                  ((38,-103),(42,-103),8),((38,-103),(38,-108),8),((38,-98),(38,-103),2)]:
        segment('curtain',a,b,h,h+1,coping=True)

    def chamber(x,z,length,gun):
        for i in range(length):
            port = gun and i >= length-3
            door = i == (0 if gun else length-1)
            holes = Voids(Y(8))
            r = (1.25,.85,1.18)[i-length] if port else 1.8 if door else 3
            if gun or i:
                holes.arch(0,min(X(r),Y(3.1)),Y(8.85 if port else 8),Y(10 if port else 11.4),
                           X(.42),f'falk:{z}:{x}:{i}', 'rib' if port or door or i%3==0 else 'web')
            c.run('gate','x',X(x),N(-z-i-.5),X(8),Y(8),Y(15.6),N(1),holes,falk=True)
        c.slab('pavement',X(x-4),X(x+4),N(-z-length),N(-z),Y(15.6),Y(16))
        for edge in (z,z+length):
            segment('curtain',(x-4,-edge),(x+4,-edge),16,17,crenel=True)

    bed(20,36,98,108,8)
    for x in STORES:
        chamber(x,98,10,False)
        for side in (-2,2):
            for i in range(5):
                c.lathe('framing',X(x+side),N(-100-i*1.35),[(Y(h),X(r)) for h,r in
                        [(8,.42),(8.65,.53),(9.3,.42)]],sides=12,course=.21)
                for y in (8.2,9):
                    c.drum('roof',X(x+side),N(-100-i*1.35),Y(y),Y(y+.1),X(.48),X(.49),sides=12)
    bed(20,60,108,116,8)
    for z in (108,114):
        segment("curtain",(60,-z),(60,-z-2),8,10,crenel=True)
    for a,b in ((108,111),(115,116)):
        segment("curtain",(20,-a),(20,-b),8,10,crenel=True)
    for a,b in ((36,38),(42,60)):
        segment('curtain',(a,-108),(b,-108),8,9,coping=True)

    start = len(c.placements)
    bed(20,60,116,132,8)
    for x in GUNS:
        chamber(x,116,16,True)
        for side in (-.65,.65):
            c.run('gate','z',N(-126.9),X(x+side),N(3.8),Y(8),Y(9.35),X(.32))
        c.slab('pavement',X(x-.82),X(x+.82),N(-128.8),N(-126),Y(9.35),Y(9.7),module=.8)
        for z,length,r in ((129.5,7,.19),(132.8,.3,.46),(126.3,.4,.48),(128,.23,.43)):
            tube = trimesh.creation.annulus(r_min=X(.13),r_max=X(r),height=N(length),sections=20)
            tube.apply_translation([X(x),Y(9.9),N(-z)])
            c.mesh('cannon',tube,ordnance=(x,z))
    for x in (20,60):
        segment('curtain',(x,-116),(x,-132),16,17,crenel=True)
    # Project every joint (including the intrados) onto rays from (40,84).
    cube = trimesh.creation.box()
    # Divide long stretchers before splaying; end courses grow by up to 50%.
    # All bedding and parapet blocks here are axis-aligned before projection.
    for p in c.placements[start:]:
        q = p.parameters
        if q.get('unit') not in ('ashlar','sill','jamb','profile_course','paving'):
            continue
        x,y,n = p.position
        w,h,d = p.dimensions
        cols,rows = max(1,int(np.ceil(w/.8))),max(1,int(np.ceil(d/.65)))
        if cols*rows == 1:
            continue
        q.pop('vertices',None)
        q.pop('faces',None)
        q.pop('axis',None)
        if q['unit'] != 'paving':
            q['unit']='profile_course'
        for i in range(cols):
            for j in range(rows):
                pos = (x+w*((i+.5)/cols-.5),y,n+d*((j+.5)/rows-.5))
                dims = (w/cols,h,d/rows)
                if not (i or j):
                    p.position,p.dimensions,p.block_type = pos,dims,'CUBE'
                else:
                    c.add(p.role,pos,dims,**q)
    for p in c.placements[start:]:
        q = p.parameters
        if p.block_type != 'MESH':
            q.update(vertices=cube.vertices,faces=cube.faces.tolist())
            p.block_type = 'MESH'
        v = np.asarray(q['vertices'])*p.dimensions+p.position
        v[:,0] += (v[:,0]-X(40))*(-v[:,2]-N(116))/N(32)
        mid = (v.min(0)+v.max(0))/2
        size = np.ptp(v,axis=0)
        p.position,p.dimensions = tuple(mid),tuple(size)
        q['vertices'] = ((v-mid)/size).tolist()
        if q.get('unit') in ('ashlar','sill','jamb'):
            q['unit']='profile_course'
            q.pop('axis',None)


def intact(parts):
    keys,flags,guns = set(),set(),set()
    for p in parts:
        q = p.parameters
        if q.get('falk') and q.get('keystone'):
            keys.add(q['opening_id'])
        if 'haul' in q:
            flags.add(q['haul'])
        if 'ordnance' in q:
            guns.add(q['ordnance'])
    return (keys == {f'falk:116:{x}:{i}' for x in GUNS for i in range(16)} |
                    {f'falk:98:{x}:{i}' for x in STORES for i in range(1,10)}
            and flags == {(f,i,j) for f in range(2) for i in range(20) for j in range(5)}
            and guns == {(x,z) for x in GUNS for z in (129.5,132.8,126.3,128)})


def route():
    yield Bounds((39,2,98),(41,4.4,102))
    yield Bounds((39,2,100),(42,4.4,102))
    yield Bounds((62,5,100),(65,7.4,107))
    yield Bounds((39,8,105),(42,10.4,107))
    yield Bounds((39,8,105),(41,10.4,113))
    yield Bounds((23,8,111),(57,10.4,113))
    for i in range(20):
        for z,y in ((100,2.15+.15*i),(105,8-.15*i)):
            yield Bounds((42+i,y,z),(43+i,y+2.4,z+2))
    for x in STORES:
        yield Bounds((x-.8,8,100),(x+.8,10.4,112))
    for x in GUNS:
        yield Bounds((x-.8,8,112),(x+.8,10.4,116))
        for i in range(9):
            u = x+(x-40)*(i+.5)/32
            yield Bounds((u-.7,8,116+i),(u+.7,10.4,117+i))


def faults(boxes):
    local = [b for b in boxes if b.high[2]>98]
    for lane in route():
        near = [b for b in local if b.overlap(lane,2)>1e-5 and b.overlap(lane,0)>1e-5]
        if not paved_below(lane,near) or any(lane.intersects(b) for b in near):
            yield lane
