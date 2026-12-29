"""Reitfels: the battery road forks into a parade walk and a sunken manège."""
from .grammar import Bounds
from .historic import Voids, oriented_profile
from .panzerhof import check_routes


BAYS = range(11)


def school(c, X, Y, N):
    def floor(a,b,z,d,h,rock=True):
        if rock:
            c.core(X(a),X(b),0,Y(h-.4),N(-d),N(-z),role='crag')
        c.slab('pavement',X(a),X(b),N(-d),N(-z),Y(h-.4),Y(h),module=1)

    def run(axis,m,u,length,h,t,lights=(),role='hall',depth=1):
        A,B = (X,N) if axis=='x' else (N,X)
        v = Voids(Y(h))
        for center,r,sill,spring,key in lights:
            v.arch(A(center-m),min(A(r),Y(t-spring-.31)),Y(sill),Y(spring),A(.3),'reitfels.'+key,'rib')
        c.run(role,axis,A(m),B(u),A(length),Y(h),Y(t),B(depth),v)

    # A level outer promenade bypasses both hairpins to reach the reviewing ground.
    floor(706,756,107,113,22.4)
    floor(750,756,113,157,22.4)
    for k in range(3):
        z,h = 116+6*k,22.4-3.6*k
        for a in (706,744):
            floor(a,a+6,z-3,z+3,h-(3.6 if (a==744) != (k==1) else 0))
        for i in range(32):
            x = 743-i if k==1 else 712+i
            y = h-(i+1)*3.6/32
            c.core(X(x),X(x+1),0,Y(y-.4),N(-z-3),N(-z+3),role='crag')
            for j in range(6):
                curb = j in (0,5)
                rise = 1.1 if curb else 0
                profile = [(0,Y(y-.4)),(X(1),Y(y-.4)),
                           (X(1),Y(y+rise+(.1125 if k==1 else 0))),
                           (0,Y(y+rise+(.1125 if k!=1 else 0)))]
                c.mesh('stair',oriented_profile(profile,N(1),'x',X(x),N(-z+2.5-j)),reitfels=('grade',k,i,j))
    # Retain the exposed edges of the turn drums.
    for x,z,h in ((706.4,125,15.2),(749.6,119,18.8)):
        run('z',-z,x,12,h,h+1.2,role='tower',depth=.8)
    run('x',709,-118.6,6,22.4,23.6,role='tower',depth=.8)
    run('x',747,-124.6,6,18.8,20,role='tower',depth=.8)
    run('x',731,-112.6,38,22.4,23.6,role='tower',depth=.8)
    run('z',-122,750.4,18,22.4,23.6,role='tower',depth=.8)

    floor(706,750,131,157,11.6)
    # A continuous barrel bears on two three-course-deep arcades. The north
    # arcade has only one through bay where the final turn meets the ring.
    for i in range(3):
        run('x',728,-131.5-i,44,11.6,16.6,[(747,1.5,11.6,14.7,f'gate{i}')])
    for i in range(42):
        c.arch_head('hall','z',N(-140),X(707.5+i),X(1),N(5.55),Y(16),N(.45),f'reitfels.ring{i}','rib')
    for x in (706.5,749.5):
        run('z',-140,x,12,11.6,22,[(-140+3*j,1.14,13,19,f'end{x}.{j}') for j in (-1,0,1)])
    run('x',728,-132.5,44,16.6,22,depth=1)
    for z in (131.5,133.5):
        run('x',728,-z,44,16.6,22)
    # Deep cross-barrels terminate at barred daylight slits. Each manger has
    # two cheeks and two long lips around an open central basin.
    for i in range(11):
        lights=[]
        for j in BAYS:
            x = 708+4*j
            r,sill,spring = (.85,13.8,17) if i==10 else (1.57,11.6,16)
            lights.append((x,r,sill,spring,f'box{i}.{j}'))
        run('x',728,-146.5-i,44,11.6,22,lights,'curtain')
    for j in BAYS:
        x=708+4*j
        for i in range(5):
            u=x+.3*(i-2)
            c.member('press_iron',X(u-.04),X(u+.04),Y(13.8),Y(17),N(-156.55),N(-156.45),reitfels=('bar',j,i))
        for i,(u,v,w,d,h,t) in enumerate(((0,155,2,1,11.6,.6),(-.9,155,.2,1,12.2,.3),
                (.9,155,.2,1,12.2,.3),(0,154.6,1.6,.2,12.2,.3),(0,155.4,1.6,.2,12.2,.3))):
            c.member('dress',X(x+u-w/2),X(x+u+w/2),Y(h),Y(h+t),N(-v-d/2),N(-v+d/2),reitfels=('basin',j,i))
    floor(706,750,131,157,22.4,False)
    for axis,m,u,length in [('x',731,-107.5,50),('x',731,-156.5,50),('z',-132,755.5,48),
                            ('z',-144,706.5,24),('x',728,-131.5,44)]:
        run(axis,m,u,length,22.4,23.45,role='tower')
        A,B=(X,N) if axis=='x' else (N,X)
        c.crenellate('dress',axis,A(m-length/2),A(m+length/2),B(u),Y(23.45),B(1))
    # Reviewing loggia on the southern line of stall partitions.
    for z in (150,155.5):
        run('x',728,-z,40,22.4,31.3,[(710+4*j,1.55,22.4,26.7,f'tribune{z}.{j}') for j in range(10)])
    for i in range(40):
        run('z',-152.75,708.5+i,4.5,28.6,31.3,[(-152.75,1.91,28.6,28.9,f'canopy{i}')])
    floor(708,748,149.5,156,31.7,False)
    for i in range(11):
        for z in (150,155.5):
            c.lathe('pinnacle',X(708.5+3.9*i),N(-z),[(Y(31.7),X(.5)),(Y(34),X(.05))])


def mark(p):
    q=p.parameters
    if q.get('keystone') and str(q['opening_id']).startswith('reitfels.'):
        return ('key',q['opening_id'])
    return q.get('reitfels')


def intact(parts):
    tags=[t for p in parts if (t:=mark(p))]
    return len(tags)==len(set(tags))==3+42+6+121+60+576+110


def routes():
    def lane(a,b,z,d,h=22.4):
        return Bounds((a,h,z),(b,h+3.5,d))
    yield lane(705,710,114,116.5)
    yield lane(708,710,109,116)
    yield lane(709,754,109,111)
    yield lane(752,754,110,145)
    yield lane(709,753,137,145)
    for k in range(3):
        z,h=116+6*k,22.4-3.6*k
        for a in (706,744):
            yield lane(a+1 if a==706 else a,a+6 if a==706 else a+5,z-1.5,z+1.5,
                       h-(3.6 if (a==744)!=(k==1) else 0))
        for i in range(32):
            x=743-i if k==1 else 712+i
            yield lane(x,x+1,z-1.9,z+1.9,h-i*3.6/32)
    yield lane(745.5,748.5,116,122,18.8)
    yield lane(707.5,710.5,122,128,15.2)
    yield lane(746,748,128,141,11.6)
    yield lane(707,749,136,144,11.6)
    for j in BAYS:
        yield lane(707+4*j,709+4*j,140,154,11.6)


def faults(boxes):
    yield from check_routes([b for b in boxes if b.high[0]>704.9],routes)
