"""Imagined Dalarna midsummer court. Three stepped rings, five raising poles. Y up, m."""
from math import sin, cos, pi, tau
from trimesh.transformations import rotation_matrix
from .akita import rod
from .garan import place
from .hida_school import sector
from .kigumi import block
from .woolhall import cut_stock


BORE = .26
ARC = [BORE*cos(j*pi/16) for j in range(16,-1,-1)]


def bearing():
    """Split across the journal centre; paired vertical oak dogs through both halves."""
    z = [-.8,-.62,-.46,*ARC,.46,.62,.8]
    for sign in (-1,1):
        m = cut_stock([-.36,-.08,.08,.36],[0,.56],z,
                      lambda i,j,k: i!=1 or k not in (1,len(z)-3))
        for p in m.vertices:
            if p[1]==0 and abs(p[2])<=BORE:
                p[1] = (BORE**2-p[2]**2)**.5
        if sign<0:
            m.vertices[:,1] *= -1
            m.invert()
        yield 'cap' if sign>0 else 'seat',m
    for z in (-.54,.54):
        yield 'dog',block(-.08,.08,-.56,.72,z-.08,z+.08)


def pole(length,angle):
    turn = rotation_matrix(angle,[1,0,0])
    def move(m):
        return m.apply_transform(turn).apply_translation([0,3,0])
    yield 'pole',move(block(-.35,.35,-2.6,length,-.35,.35))
    for s in (-1,1):
        x = s*1.12
        yield 'journal',move(rod((s*.35,0,0),(s*1.7,0,0),.25))
        yield 'sill',block(x-.52,x+.52,0,.36,-2.6,2.6)
        yield 'post',block(x-.36,x+.36,.36,2.44,-.8,.8)
        for d in (-1,1):
            yield 'brace',rod((x,.36,d*2.35),(x,2,d*.8),.17)
        for role,m in bearing():
            yield role,m.apply_translation([x,3,0])
        y = length-4
        yield 'arm',move(block(*sorted((s*.35,s*5)),y,y+.38,-.2,.2))
        yield 'cord',move(rod((s*3.1,y,0),(s*3.1,y-1,0),.06))
        def leaf(j):
            a = tau*j/32
            return s*3.1+1.65*sin(a),y-2.65+1.65*cos(a),0
        for j in range(32):
            yield 'birch' if j%4 else 'bloom',move(rod(leaf(j),leaf(j+1),.24))
    for j in range(96):
        def vine(i):
            return .55*cos(i*pi/6),i*(length-5)/96,.55*sin(i*pi/6)
        yield 'vine',move(rod(vine(j),vine(j+1),.105))


def gallery(levels):
    r = 34+14*(levels-1)
    for i in range(72):
        def arc(a,b,h,t,u=0,v=1,slope=0):
            return sector(r+a,r+b,h,t,(i+u)*tau/72,(i+v)*tau/72,slope)
        head = 6*levels+1
        for p in (1,11):
            yield 'post',arc(p-.29,p+.29,0,head,.01,.11)
            yield 'plate',arc(p-.34,p+.34,head,.38)
        for floor in range(levels):
            h = 6*floor
            stair = i%12==0
            for j in range(30):
                a = j*.4
                if stair and (floor or levels>1) and 3<=j<27:
                    if floor+1<levels:
                        yield 'step',arc(a,a+.4,h+.18+.25*(j-3),.25,.14,.94)
                    if floor+1<levels and j==3:
                        for u in (.17,.84):
                            yield "stringer",arc(1.2,10.8,h-.32,.25,u,u+.07,6/9.6)
                    continue
                if j in (1,2,3,26,27,28):
                    yield "board",arc(a,a+.4,h,.18,.11,1)
                else:
                    yield "board",arc(a,a+.4,h,.18)
            if floor:
                yield 'joist',arc(0,12,h-.36,.36,.01,.11)
                for a in (.2,11.6):
                    yield 'rail',arc(a,a+.2,h+1.24,.16)
                    for j in range(9):
                        yield 'spindle',arc(a+.05,a+.15,h+.18,1.06,j/9,j/9+.026)
        yield 'tie',arc(0,12,head+.38,.36,.01,.11)
        yield 'king',arc(5.8,6.2,head+.74,4,.01,.11)
        for start,s in ((0,1),(6,-1)):
            base = head+.74+(4 if start else 0)
            yield 'rafter',arc(start,start+6,base,.28,.01,.11,s*2/3)
            for j in range(12):
                a = start+j*.5
                for k in range(6):
                    yield 'shingle' if (i+j+k)%4 else 'pine',arc(
                        a,a+.5,base+.28+s*j/3,.12,k/6,(k+1)/6,s*2/3)
        yield 'ridge',arc(5.72,6.28,head+5.14,.32)


def members():
    for i in range(72):
        for j in range(17):
            yield 'tread',sector(.5+2*j,min(34,2.5+2*j),-.24,.24,i*tau/72,(i+1)*tau/72)
    yield 'hub',rod((0,-.24,0),(0,0,0),.5)
    for i in range(-2,3):
        yield from place(pole(44-10*abs(i),abs(i)*pi/6),12*i,0)
    for levels in range(1,4):
        yield from gallery(levels)
