"""Røros-inspired ore exchange and six winding frames. Y up, metres."""
from math import pi, tan, cos, sin
from trimesh.transformations import rotation_matrix
from .bonsho import rod
from .garan import slope
from .kigumi import block, wedged_bent
from .woolhall import cut_stock, brace

A = pi/16


def turn(angle):
    return rotation_matrix(angle,[0,0,1])


def felloe():
    """Cut the rope groove and both half sockets before mitring the ends."""
    m = cut_stock([-2,-1,1,2],[4,4.31,4.49,4.8,5],[-.36,-.14,.14,.36],
                  lambda i,j,k: not (j==3 and k==1 or j==1 and i!=1))
    for p in m.vertices:
        x,y,_ = p
        s = 1 if x>0 else -1
        if abs(x)==2:
            if y in (4.31,4.49):
                p[1] = y*cos(A)
            p[0] = s*p[1]*tan(A)
        elif y in (4.31,4.49):
            r = 4.4+(.19 if y>4.4 else -.19)
            p[:2] = s*(r*sin(A)-.3*cos(A)), r*cos(A)+.3*sin(A)
        else:
            p[0] = s*(y*tan(A)-.3/cos(A))
    return m


def butterfly():
    m = cut_stock([-.3,0,.3],[4.21,4.59],[-.36,-.14,.14,.36],lambda *args: True)
    for p in m.vertices:
        if not p[0]:
            p[1] = 4.4+(.09 if p[1]>4.4 else -.09)
    return m


def wheel(phase=0):
    stock = felloe(),butterfly()
    for i in range(16):
        angle = phase+2*A*i
        yield 'felloe',stock[0].copy().apply_transform(turn(angle))
        yield 'butterfly',stock[1].copy().apply_transform(turn(angle+A))
        yield 'spoke',block(-.15,.15,1,4,-.18,.18).apply_transform(turn(angle))
        hub = block(-1,1,.45,1,-.54,.54)
        hub.vertices[:,0] *= hub.vertices[:,1]*tan(A)
        yield 'boss',hub.apply_transform(turn(angle))


def headframe(n):
    h = 6*n+6
    yield 'ishi',block(-6,6,-.5,0,-4,6)
    for j in range(n):
        y = 6*j
        for z in (-3,0,3):
            yield from wedged_bent(4,z,y,y+5.4)
            yield 'cap',block(-5,5,y+5.4,y+5.8,z-.35,z+.35)
            for s in (-1,1):
                yield 'strut',brace(4*s,y,z,-3*s,5.4)
                yield 'strut',brace(4*s,y,z,-s*8,5.4).apply_translation([0,0,.38])
            if j==n-1:
                for s in (-1,1):
                    yield 'rake',brace(4*s,h-6,z,-3*s,4.6)
                yield 'bearing',block(-1,1,h-6,h-.45,z-.48,z+.48)
        for i in range(-20,20):
            yield 'deck',block(i/4,i/4+.25,y+5.8,y+6,-3.6,3.6)
        for s in (-1,1):
            for z in (-3,0):
                for k in range(12):
                    x = s*4.28
                    yield 'red',block(x-.07,x+.07,y,y+3.6,z+k/4,z+k/4+.24)
            yield 'tie',block(4*s-.2,4*s+.2,y+4,y+4.3,-3.5,3.5)
    yield 'iron',rod([0,h,-4],[0,h,4],.45)
    for s in (-1,1):
        for role,m in wheel(A if s==1 else 0):
            yield role,m.apply_translation([0,h,1.5*s])
        yield 'stay',rod([5*s,0,5.5],[4*s,h-6,3],.31)


def hall():
    yield 'ishi',block(-48,48,-.5,0,6,24)
    for z in (7,15,23):
        yield "girder",block(-50,50,8,8.42,z-.21,z+.21)
    for x in range(-48,49,4):
        for z in (7,15,23):
            yield 'mast',block(x-.26,x+.26,0,14 if z==15 else 9,z-.26,z+.26)
            for s in (-1,1):
                yield 'knee',brace(x,5,z,2*s,3)
        yield 'tie',block(x-.24,x+.24,8,8.5,6,24)
        for s in (-1,1):
            yield slope('rafter',x-.18,x+.18,min(15,15+10*s),max(15,15+10*s),
                        lambda u,v:14-.625*abs(v-15),.3)
    for s in (-1,1):
        for j in range(32):
            z = 15+s*(j+.5)*.3125
            for i in range(-196,196):
                yield slope('kawara',i/4,i/4+.248,z-.15625,z+.15625,
                            lambda u,v:14.3-.625*abs(v-15),.11)
        z = 15+8.33*s
        for i in range(-192,192):
            if i%64 not in range(25,39):
                yield 'red',block(i/4,i/4+.245,0,5,z-.07,z+.07)
            yield 'glass',block(i/4,i/4+.25,5,8,z-.05,z+.05)
            yield 'trim',block(i/4,i/4+.05,5,8,z-.12,z+.12)
        for y in (4.8,7.9):
            yield 'trim',block(-48,48,y,y+.2,z-.15,z+.15)
    for i in range(-40,40):
        yield 'board',block(-48,48,0,.18,15+i/5,15+i/5+.2)


def members():
    yield 'snow',block(-53,53,-1,-.5,-11,30)
    yield from hall()
    for x,n in zip(range(-40,41,16),(2,3,4,5,4,3)):
        for role,m in headframe(n):
            yield role,m.apply_translation([x,0,0])
