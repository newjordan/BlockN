"""Valašsko pilgrimage church study; invented folding spruce nave. Metres Y up."""
import numpy as np
from .garan import place
from .kigumi import block, solid, _U, _V, _W
from .woolhall import cut_stock


def truss():
    """Drop both pendants through one tie, then drive opposing sliding wedges."""
    yield 'tie',cut_stock([-10.25,-4.2,-3.8,3.8,4.2,10.25],[10,10.8],[-.4,-.2,.2,.4],
                          lambda i,j,k: k!=1 or i%2==0)
    for x in (-4,4):
        a = [-.36,-.2,-.12,0,.12,.2,.36]
        queen = cut_stock(a,[9.42,9.64,10,10.8,18.3],[-.36,-.2,.2,.36],
                          lambda i,j,k: j==3 or (k==1 and 1<=i<=4 and not (i in (2,3) and j==1)))
        top = queen.vertices[:,1]>18
        queen.vertices[top,1] = pitch(abs(x+queen.vertices[top,0]))-.5
        yield 'queen',queen.apply_translation([x,0,0])
        seam = 9.82+.16*_W-.08
        for role,low,high in [('heel',9.64,seam),('hare',seam,10)]:
            yield role,solid(np.column_stack((x-.12+.24*_U,low+(high-low)*_V,_W-.5)))
    yield 'strainer',block(-3.64,3.64,17.5,18.3,-.3,.3)


def pitch(x):
    return np.minimum(22-.8*x,23.6-1.2*x)


def fold(a,b,z,end,h,depth):
    x = a+(b-a)*_U
    return solid(np.column_stack((x,pitch(x)+h+depth*_V,z+(end-z)*_W)))


def slope():
    for z in range(-24,25,3):
        yield 'pad',block(9.1,10.9,0,.6,z-.8,z+.8)
        yield 'mast',block(9.6,10.4,.6,10,z-.4,z+.4)
        yield "shoe",solid(np.column_stack((9.6+.6*_U,10.8+(pitch(9.6+.6*_U)-11.3)*_V,z-.23+.46*_W)))
        for a,b in [(0,4),(4,11)]:
            yield 'principal',fold(a,b,z-.23,z+.23,-.5,.5)
        for i in range(5):
            d = .62-.06*i
            yield 'carving',block(10-d,10+d,9.8-.18*i,10-.18*i,z-d,z+d)
    for x in range(11):
        yield 'purlin',fold(x+.32,x+.68,-25,25,0,.22)
    for j in range(100):
        z = -25+.5*j
        for i in range(44):
            yield ('slate','ash','smoke')[(j*j+5*i+j//7)%3],fold(i/4,(i+1)/4,z,z+.5,.22,.14)
    for z in range(-24,24,3):
        for i in range(36):
            y = 1+.25*i
            for lo,hi in ([(.4,.8),(2.2,2.6)] if 4<=y<8 else [(.4,2.6)]):
                yield 'log',block(9.84,10.16,y,y+.244,z+lo,z+hi)
        for i in range(7):
            for j in range(8):
                t = z+.8+.2*i
                yield ('glass','honey')[(i+j)%4==0],block(9.94,10.06,4+j*.5,4.47+j*.5,t,t+.18)
        for i in range(10):
            t = z+.15+.3*i
            yield 'sill',block(10.16,10.38,8.8-abs(i-4.5)*.12,9.6,t-.14,t+.14)
    for z in range(-21,17):
        yield 'pew',block(1.6,8,1.46,1.58,z,z+.45)
        yield 'pew',block(1.6,8,1.58,2,z,z+.1)
        for x in (2,5,7.6):
            yield 'leg',block(x,x+.2,1,1.46,z,z+.45)


def belfry_face():
    for i in range(32):
        x = -5+i*10/32
        yield 'board',block(x,x+.302,1 if abs(x+.15)>2 else 6,19,-5,-4.7)
        yield 'board',block(x,x+.302,24,25,-5,-4.7)
        for j in range(24):
            t = (j+1-_W)/24
            r = .24+6.4*t
            yield ('ash','slate')[i%2],solid(np.column_stack(((2*(i+_U)/32-1)*r,43-18*t+.26*_V,-r)))
    for x in (-4.7,-3,0,3,4.7):
        yield 'mast',block(x-.27,x+.27,19,24,-5,-4.46)
    for h in (7,13,19,24):
        yield 'sill',block(-5.4,5.4,h,h+.36,-5.4,-5)
        for i in range(40):
            x = -5.4+.27*i
            yield 'gilt',block(x,x+.235,h-.46+.17*(i%2),h,-5.4,-5)


def members():
    yield 'base',block(-11,11,-.6,0,-36,25)
    for i in range(120):
        x = -9.6+i*.16
        yield 'floor',block(x,x+.158,0,1,-24,24)
    for z in range(-24,25,3):
        yield from place(truss(),0,z)
    for side in (0,2):
        yield from place(slope(),0,0,side)
        for i in range(100):
            x = -10+.2*i
            low = 6 if side==0 and abs(x+.1)<2 else 1
            yield from place([('board',block(x,x+.195,low,pitch(abs(x+.1))-.5,-24.5,-24.25))],0,0,side)
    for side in range(4):
        yield from place(belfry_face(),0,-30,side)
    for x in (-2.2,2.2):
        yield "jamb",block(x-.2,x+.2,1,6,-25,-24.5)
    yield "lintel",block(-2.4,2.4,6,19,-25,-24.5)
    yield 'floor',block(-5,5,0,1,-35,-24)
    for i in range(5):
        yield 'step',block(-3,3,0,.2*(i+1),-37+.4*i,-36.6+.4*i)
    for y,z in [(42,-30),(1,22)]:
        yield 'gilt',block(-.22,.22,y,y+5,z-.22,z+.22)
        yield 'gilt',block(-1.6,1.6,y+3,y+3.4,z-.22,z+.22)
    yield 'altar',block(-3,3,1,2.6,19,21)
