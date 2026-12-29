"""Curva — imagined Chiloé waterfront procession of alerce churches. Y up, m."""
from math import sin, cos, pi, tan
from trimesh.transformations import rotation_matrix
from .garan import place, slope
from .hida import timber
from .iza_cruce import lift
from .kigumi import block
from .mara_choir import bell
from .woolhall import cut_stock


def knee(depth=.18):
    """Grown knee in inward/downward coordinates. Drive both locks fore to aft."""
    a = [-1.4,-1.2,-1,0,.65,1.3,2,2.2,2.5,2.7,3.5]
    def keep(i,j,k):
        if min(i,j)>=3:
            return i==3 or j==3 or (i<=5 and j<=5) or (i==4 and j<=8) or (j==4 and i<=8)
        short,long = sorted((i,j))
        return 6<=long<=8 and (short,long)!=(1,7)
    m = cut_stock(a,a,[-depth,depth],keep)
    # Pare the re-entrant edge into a succession of short facets.
    for p in m.vertices:
        if tuple(p[:2]) in ((2.7,1.3),(1.3,2.7),(2,2),(.65,3.5),(3.5,.65)):
            p[:2] -= .19
    yield 'knee',m
    cheeks = [-.5,-depth,depth,.5]
    yield 'post',cut_stock([-1,0],[0,2,2.7,10],cheeks,lambda i,j,k: j!=1 or k!=1)
    yield 'tie',cut_stock([-1,2,2.7,5],[-1,0],cheeks,lambda i,j,k: i!=1 or k!=1)
    yield 'lock',block(-1.2,-1,2.2,2.5,-.68,.68)
    yield 'lock',block(2.2,2.5,-1.2,-1,-.68,.68)


def frame():
    for q in (0,2):
        for role,m in place(knee(),5*(q-1),0,q):
            m.vertices[:,1:] *= -1
            yield role,m.apply_translation([0,11,0])
    for s in (-1,1):
        yield 'principal',timber((0,17,0),(11*s,9.3,0),.19)
        yield 'aisle',block(9.8*s-.25,9.8*s+.25,1,10,-.25,.25)


def tower(paint):
    for i in range(8):
        turn = rotation_matrix(i*pi/4,[0,1,0])
        for base,h,r,t,n in [(12,7,4.2,4.2,10),(19,2,4.8,3.5,4),(21,7,3.5,3.5,10),
                              (28,2,4,2.8,4),(30,10,3,.16,18)]:
            for j in range(n):
                for k in range(6):
                    if base==21 and 1<=j<=8 and 2<=k<=3:
                        continue
                    m = block(k/3-1,(k+1)/3-1,j/n,(j+1)/n,0,.14)
                    x,y,z = m.vertices.T
                    z += r+(t-r)*y
                    x *= z*tan(pi/8)
                    y[:] = base+h*y
                    role = (paint if k not in (0,5) else 'cream') if r==t else ('ash','slate','silver')[(k+j*j)%3]
                    yield role,m.apply_transform(turn)
            yield 'mast',timber((r*tan(pi/8),base,r),(t*tan(pi/8),base+h,t),.15).apply_transform(turn)
        for y,r in [(12,4.2),(19,4.2),(21,3.5),(28,3.5),(30,2.8)]:
            yield 'cream',block(-r*.44,r*.44,y-.18,y+.18,r-.25,r+.27).apply_transform(turn)
    yield from lift(bell(),27)
    yield 'gilt',block(-.12,.12,39,43,-.12,.12)
    yield 'gilt',block(-1,1,41.5,41.74,-.12,.12)


def church(paint):
    for x in range(-10,11,2):
        for z in range(-8,41,4):
            yield 'pile',block(x-.24,x+.24,-3.4,.7,z-.24,z+.24)
    for i in range(100):
        yield 'floor',block(-10,10,.7,1,-9+i*.5,-8.5+i*.5)
    for z in range(-8,41,4):
        yield from place(frame(),0,z)
    for i in range(20):
        yield "deck",block(-5+i*.5,-4.5+i*.5,12,12.2,-8.5,.5)
    yield from place(tower(paint),0,-4)
    for s in (-1,1):
        for i in range(22):
            a = i*.5 if s>0 else -(i+1)*.5
            for j in range(50):
                if i<9 and j<9:
                    continue
                yield slope(('ash','silver','slate')[(i*i+j)%3],a,a+.5,j-9,j-8,
                            lambda x,z:17.3-.7*abs(x),.14)
        for j in range(80):
            z = j*.5
            for lo,hi in ([(1,3),(7,10)] if 2<=j%8<=5 else [(1,10)]):
                yield paint,block(10*s-.1,10*s+.1,lo,hi,z,z+.5)
            if 2<=j%8<=5:
                yield 'cream',block(10*s-.09,10*s+.09,3,7,z,z+.06)
        for z in range(4,34,2):
            x = s*2.8
            yield 'seat',block(x-1.66,x+1.66,1,1.53,z,z+.58)
            yield 'back',block(x-1.66,x+1.66,1.53,2.1,z,z+.12)
    for z in (0,40):
        for j in range(-20,20):
            x = j*.5
            yield 'cream',block(x,x+.5,6 if z==0 and -3<=j<3 else 1,17-.7*abs(x+.25),z,z+.15)
    # Planked inverted hull ceiling above the central aisle.
    for i in range(32):
        a,b = i*pi/32,(i+1)*pi/32
        plank = block(0,1,0,.12,0,40)
        for p in plank.vertices:
            angle = b if p[0] else a
            p[:2] = (4+p[1])*cos(angle),12+(3+p[1])*sin(angle)
        # Increasing angle runs right to left at the crown.
        plank.invert()
        yield 'lining' if i%4 else 'cream',plank
    yield 'altar',block(-3,3,1,2.4,36,38)
    yield 'gilt',block(-.19,.19,2.4,10,37,37.36)
    yield 'gilt',block(-2,2,7,7.4,37,37.36)


def members():
    yield 'sea',block(-66,66,-5,-2,-48,58)
    for x,z,s,paint in [(-38,6,.93,'wine'),(0,0,1.3,'blue'),(38,6,.93,'ochre')]:
        yield from place(church(paint),x,z,scale=s)
        start = z-9*s
        for i in range(1,6):
            t = i/6
            for side in (-2,2):
                yield 'pile',block(x+side-.2,x+side+.2,-3,s+t*(1-s)-.22,start+t*(-30-start)-.2,start+t*(-30-start)+.2)
        for j in range(36):
            a,b = j/36,(j+1)/36
            yield slope('board',x-3,x+3,start+b*(-30-start),start+a*(-30-start),
                        lambda u,v:s+(v-start)*(1-s)/(-30-start)-.22,.22)
    for i in range(-90,90):
        yield 'board',block(i/2,i/2+.5,.78,1,-36,-30)
        if i%6==0:
            for z in (-35,-31):
                yield 'pile',block(i/2-.2,i/2+.2,-3.4,.78,z-.2,z+.2)
