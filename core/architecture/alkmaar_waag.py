"""Alkmaar Waagplein fantasy: five crow-stepped scales houses. Metres, Y up."""
from math import radians, sin, cos, pi
import trimesh
from .garan import slope, place
from .kigumi import block, wedged_bent
from .woolhall import cut_stock, brace


PIVOTS = (-7,0,7)


def rocker():
    """Three parallel hardened blades with square backs housed through oak."""
    xs = [-8, *(x+d for x in PIVOTS for d in (-.22,.22)),8]
    yield 'lever',cut_stock(xs,[.5,.7,1.3,1.6],[-.5,.5],lambda i,j,k: not (i%2 and j==1))
    for x in PIVOTS:
        section = [(0,0),(.22,.7),(.22,1.3),(-.22,1.3),(-.22,.7)]
        # The projecting ends carry the edge; between them trim the blade
        # to its rectangular tang so the lower mortise cheek stays continuous.
        yield 'back',block(x-.22,x+.22,.7,1.3,-1.85,1.85)
        for s in (-1,1):
            yield 'knife',trimesh.convex.convex_hull([(x+u,y,s*z) for u,y in (section[0],section[1],section[-1])
                                                       for z in (.5,1.85)])


def fork(depth):
    for s in (-1,1):
        z = 1.3*s
        m = cut_stock([-.54,0,.54],[-depth,.36],[z-.32,z+.32],lambda *p: True)
        m.vertices[(m.vertices[:,0]==0)&(m.vertices[:,1]>0),1] = 0
        yield 'socket',m


def cradle():
    yield from fork(7)
    for s in (-1,1):
        yield 'bearer',block(-2.5,2.5,-7.32,-7,1.3*s-.24,1.3*s+.24)
        for j in range(10):
            yield 'pan',block(*sorted((s*(.54+.19*j),s*(.73+.19*j))),-7,-6.8,-2,2)
        for i in range(2):
            for j in range(-1,2):
                for k in range(3-i):
                    wheel = trimesh.creation.cylinder(.42,.32,sections=16)
                    wheel.apply_transform(trimesh.transformations.rotation_matrix(pi/2,[1,0,0]))
                    yield 'gouda' if j else 'edam',wheel.apply_translation([s*(1.01+.94*i),-6.64+.32*k,j*1.1])
    yield 'pan',block(-.54,.54,-7,-6.8,-.98,.98)


def scale(degrees):
    if not -10<=degrees<=10:
        raise ValueError('outside working arc')
    a = radians(degrees)
    yield from fork(10)
    turn = trimesh.transformations.rotation_matrix(a,[0,0,1])
    for role,m in rocker():
        yield role,m.apply_transform(turn)
    for x in (-7,7):
        for role,m in cradle():
            yield role,m.apply_translation([x*cos(a),x*sin(a),0])


def hall(height):
    for j in (-1,0,1):
        for role,m in scale(8*j):
            yield role,m.apply_translation([0,10,j*16])
    for z in range(-24,25,4):
        yield from wedged_bent(10,z,0,height)
        yield 'tie',block(-11,11,height,height+.5,z-.25,z+.25)
        yield 'king',block(-.2,.2,height+.5,height+13,z-.2,z+.2)
        for s in (-1,1):
            yield 'ishi',block(10*s-.7,10*s+.7,-.6,0,z-.7,z+.7)
            yield 'knee',brace(9.8*s,height-2,z,-1.8*s,1.35)
            yield 'principal',brace(10*s,height+.5,z,-10*s,12.5)
            yield 'strut',brace(.2*s,height+.5,z,4.8*s,6.25)
    def roof(x,z):
        return height+13.5-1.25*abs(x)
    for j in range(-104,104):
        z = j/4
        yield 'board',block(-11,11,-.22,0,z,z+.25)
        for i in range(-22,22):
            yield slope('pantile' if (i+j)%5 else 'clay',i/2,i/2+.5,z,z+.25,roof,.16)
        yield 'ridge',block(-.19,.19,height+13.5,height+13.88,z,z+.25)
    for i in range(-10,11):
        yield 'purlin',block(i-.12,i+.12,roof(i,0)-.5,roof(i,0),-26,26)
    for s in (-1,1):
        z = s*26.4
        for i in range(-10,11):
            x = i
            h = height+16-1.25*abs(i)
            yield 'gable',block(x-.5,x+.5,height-.8,h,z-.4,z+.4)
            yield 'coping',block(x-.5,x+.5,h,h+.28,z-.52,z+.52)
            for k in range(1,14-int(1.25*abs(i))):
                yield 'glass' if (k+i)%4 else 'amber',block(x-.4,x+.4,height+k,height+k+.88,z+s*.44-.04,z+s*.44+.04)
        for x in (-10,10):
            yield 'pilaster',block(x-.5,x+.5,0,height-.8,z-.4,z+.4)
        for k in range(3):
            yield 'frieze',block(-10.5,10.5,height-.7+k*.31,height-.49+k*.31,z-.5,z+.5)
        for i in range(7):
            yield 'spire',block(-.75+.09*i,.75-.09*i,height+16.28+i,height+17.28+i,z-.4,z+.4)


def members():
    yield 'quay',block(-67,67,-1,-.22,-34,34)
    for i in range(-2,3):
        yield from place(hall(22-4*abs(i)),26*i,0)
