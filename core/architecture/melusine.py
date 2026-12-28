"""Melusine — hanging citrus parterres descending to the Swan water gate."""
from math import cos, sin, pi
from .grammar import Bounds, paved_below
from .historic import Voids, hull, oriented_profile
from .hesperides import CENTER


SIDES = (-1, 1)


def garden(c, X, Y, Z):
    c.PALETTE.update(myrtle=(44,100,74,255), citrus=(248,152,38,255), lake=(47,115,135,255))

    def x(a):
        return X(CENTER+a)

    def bed(role,a,b,l,r,h,t,**tags):
        c.slab(role,x(min(a,b)),x(max(a,b)),Z(-r),Z(-l),Y(h),Y(t),**tags)

    def arcade(z,a,w,h,t,centres,r,role='tower'):
        v = Voids(Y(h))
        radius = min(X(r), (Y(t)-Y(h))*.48)
        for j,u in enumerate(centres):
            v.arch(X(u),radius,Y(h),Y(t)-radius-.85,.38,f'garden:{a}:{z}:{h}:{j}','rib')
        c.run(role,'x',x(a),Z(-z),X(w),Y(h),Y(t),Z(.8),v,grade='concept',garden=True)

    # The two level walks continue above the falling stair flights.
    for s in SIDES:
        for j in range(10):
            z = 105+5*j
            for h,t in ((-11,0),(0,11),(11,21.65)):
                arcade(z,15*s,4,h,t,[0],1.28)
            arcade(z,15*s,4,22.05,26.65,[0],1.36,'hall')
        bed('pavement',13*s,17*s,104.4,150.4,21.65,22.05)
        for a in (13.2,16.8):
            start = 107.4 if a<15 else 104.4
            for h in (22.05,22.85,26.65):
                bed('dress',s*(a-.18),s*(a+.18),start,150.4,h,h+.2)
            for j in range(54):
                z = start+(150.4-start)*(j+.5)/54
                bed('gold',s*(a-.09),s*(a+.09),z-.09,z+.09,22.25,22.85)
        for i in range(46):
            for k in range(13):
                profile = [(X((1.8+d*.14)*cos(j*pi/13)),Y(26.65+(2+d*.14)*sin(j*pi/13)))
                           for j,d in ((k,0),(k,1),(k+1,1),(k+1,0))]
                c.mesh('gold' if i%5==0 else 'pane',oriented_profile(profile,Z(1),'x',x(s*15),Z(-104.9-i)),
                       walk_shell=(s,i,k))

    for tier in range(4):
        h = 22.05-4.5*tier
        l = 104.4 if not tier else 104.9+10*tier
        r = 114.9+10*tier if tier<3 else 137.9
        for z in (l+.5,r-.5) if tier==3 else (l+.5,l+5,r-.5):
            arcade(z,0,26,-11,0,range(-10,11,5),1.84)
            if z < l+1 or tier==3:
                arcade(z,0,26,0,h-.4,range(-10,11,5),1.84)
            else:
                arcade(z,0,18,0,h-.4,(-6,0,6),2.1)
        if tier==3:
            bed('pavement',-13,13,l,r,h-.4,h,quay=True)
            break
        start = 107.4+10*tier
        bed('pavement',-13,13,l,start,h-.4,h)
        bed('pavement',-9,9,start,r,h-.4,h)
        for s in SIDES:
            for i in range(25):
                y = h-.18*(i+1)
                z = start+i*.3
                bed('stair',9*s,13*s,z,z+.3,y-.35,y,garden_step=(s,tier,i))
                # Supporting cheeks under the flight, not across the headroom.
                for a in (9,12.6):
                    c.run('tower','x',x(s*(a+.2)),Z(-z-.15),X(.4),Y(0),Y(y-.35),Z(.3),grade='concept')
        # A glazed barrel per parterre, transverse to the fall of the cliff.
        for z in (start+.4,r-.4):
            arcade(z,0,18,h,h+4.7,(-6,-2,2,6),1.42,'hall')
        for i in range(24):
            for k in range(17):
                profile = [(Z((3.35+.14*d)*cos(pi*j/17)),Y(h+4.7+(2.5+.14*d)*sin(pi*j/17)))
                           for j,d in ((k,0),(k,1),(k+1,1),(k+1,0))]
                c.mesh('gold' if i%4==0 else 'pane',oriented_profile(profile,X(.75),'z',Z(-start-3.75),x(-8.625+.75*i)),
                       greenhouse=(tier,i,k))
        for a in range(-8,9,4):
            for row in (-1,1):
                z = start+3.75+1.65*row
                bed('gate',a-.7,a+.7,z-.7,z+.7,h,h+.55)
                bed('framing',a-.12,a+.12,z-.12,z+.12,h+.55,h+2)
                points = [(x(a+rad*cos(j*pi/4)),Y(h+y),Z(-z+rad*sin(j*pi/4)))
                          for rad,y in ((.46,1.7),(1.02,2.5),(.72,3.42),(.15,3.82)) for j in range(8)]
                for band in range(3):
                    c.mesh("myrtle",hull(points[8*band:8*band+16]),topiary=(tier,a,row,band))
                for j in range(8):
                    u,v = a+cos(j*pi/4),z+sin(j*pi/4)
                    bed('citrus',u-.13,u+.13,v-.13,v+.13,h+2.35,h+2.61)

    # Boat tunnel: successive keyed diaphragms, carrying pointed rock pendants.
    bed('lake',-5,5,137.9,156,7.7,7.95)
    for i in range(13):
        z = 138.4+i
        arcade(z,0,26,-11,7.7,[0],5,'crag')
        arcade(z,0,26,7.7,21.65,[0],5,'crag')
    bed('pavement',-13,13,137.9,150.4,21.65,22.05)
    for s in SIDES:
        bed('dress',5*s,13*s,137.9,150.4,22.05,22.55)
        bed('gold',3*s,3.4*s,137.2,137.6,8.55,9.2,bollard=s)
    # Pendant rock teeth alternate in depth, clear of the launch channel.
    for i in range(12):
        for a in range(-4,5):
            top = 20.8-5+(25-a*a)**.5
            z = 138.4+i
            c.mesh('crag',hull([(x(a+u),Y(top+.4),Z(-z+v)) for u in (-.45,.45) for v in (-.4,.4)] +
                               [(x(a),Y(top-1-(a*i%5)*.6),Z(-z))]),pendant=(i,a))


def intact(parts):
    counts = dict(walk_shell=1196,garden_step=150,greenhouse=1224,topiary=90,
                  quay=1,bollard=2,pendant=108)
    seen = {key:set() for key in counts}
    keys = set()
    for p in parts:
        q = p.parameters
        if q.get('garden') and q.get('keystone'):
            keys.add(q['opening_id'])
        for key in q.keys() & seen.keys():
            seen[key].add(q[key])
    return len(keys)==228 and all(len(seen[k])==n for k,n in counts.items())


def route():
    def lane(a,b,l,r,y):
        return Bounds((CENTER+min(a,b),12+y,l),(CENTER+max(a,b),14.1+y,r))
    for s in SIDES:
        yield lane(11*s-.55,11*s+.55,101,106.6,22.05)
        yield lane(11*s,15*s,105.8,106.8,22.05)
        yield lane(15*s-.55,15*s+.55,106,149,22.05)
        for tier in range(3):
            h = 22.05-4.5*tier
            z = 107.4+10*tier
            yield lane(11*s-.55,11*s+.55,z-2.5,z,h)
            for i in range(25):
                yield lane(11*s-.55,11*s+.55,z+.3*i,z+.3*(i+1),h-.18*(i+1))
        yield lane(11*s-.55,11*s+.55,134.9,136.9,8.55)
    for i in range(4):
        z = 106+10*i
        h = 22.05-4.5*i
        yield lane(-11,11,z,z+1,h)
        if i<3:
            yield lane(1.5,2.5,z+1,z+5.65,h)
            yield lane(-8.6,8.6,z+4.65,z+5.65,h)
    yield lane(-1,1,137,137.9,8.55)
    yield Bounds((CENTER-2,19.95,137.9),(CENTER+2,25,156))


def clear(boxes):
    from collections import defaultdict
    from math import floor

    def cells(b):
        for i in range(floor(b.low[0]/3),floor(b.high[0]/3)+1):
            for j in range(floor(b.low[2]/3),floor(b.high[2]/3)+1):
                yield i,j

    grid = defaultdict(list)
    for b in boxes:
        if b.high[2]>101 and b.high[1]>19 and b.low[1]<37:
            for cell in cells(b):
                grid[cell].append(b)
    for f in route():
        near = [b for cell in cells(f) for b in grid[cell] if b.overlap(f,1)>0 or abs(b.high[1]-f.low[1])<1e-5]
        if any(f.intersects(b) for b in near) or not paved_below(f,near):
            return False
    return True
