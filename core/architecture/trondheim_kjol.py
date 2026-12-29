"""Trondheim shipwrights' stave cathedral. Seven hull chapels, Y up in metres.
A design study, not a reconstruction. Square oak trenails and joggled scarfs.
"""
from math import pi, tan
import numpy as np
import trimesh
from .akita import rod
from .garan import place
from .kigumi import block
from .woolhall import cut_stock, brace


STATIONS = range(18,61,3)
ANGLE = 2*pi/7


def sheer(d):
    return 9*max(0,(d-42)/18)**2


def mould(x):
    # Straight lands between half-metre lofting marks, including across bores.
    u = x*2
    i = np.floor(u)
    return 23-10*(i*i+(2*i+1)*(u-i))/256


def futtocks():
    """Continuous bent with a return tooth resisting separation at the crown."""
    xs = sorted([i/2 for i in range(-16,17)]+[-1.36,-1.14,1.14,1.36])
    ys = [0,.32,.68,1]
    zs = [-.4,-.11,.11,.4]
    def bend(m):
        m.vertices[:,1] += mould(m.vertices[:,0])
        return m
    for side,role in enumerate(('port','starboard')):
        def keep(i,j,k):
            x = (xs[i]+xs[i+1])/2
            if k==1 and 1.14<abs(x)<1.36:
                return False
            height = 3 if x<-2 else 2 if x<-.5 else 1 if x<.5 else 2 if x<2 else 0
            return (j>=height)==side
        yield role,bend(cut_stock(xs,ys,zs,keep))
    for x in (-1.25,1.25):
        yield 'trenail',bend(block(x-.11,x+.11,-.22,1.18,-.11,.11))


def bent(d):
    lift = sheer(d)
    for role,m in futtocks():
        yield role,m.apply_translation([0,lift,0])
    yield 'tie',block(-8,8,12.4+lift,13+lift,-.4,.4)
    for s in (-1,1):
        x = s*7.55
        yield 'ishi',block(x-.66,x+.66,0,.56,-.66,.66)
        yield 'mast',rod((x,.56,0),(x,12.4+lift,0),.42)
        yield 'knee',brace(x,7.4+lift,0,-3.7*s,5)
        yield 'scissor',brace(x,13+lift,.52,-10*s,mould(2.45)-13)
        yield 'boss',rod((x,12.7+lift,-.6),(x,12.7+lift,.6),.2)
    yield 'pendant',rod((0,8,0),(0,12.4+lift,0),.048)
    yield 'lamp',rod((0,6.8,0),(0,8,0),.49)


def strakes():
    # Half-depth rebates: uphill course covers the next by 80 mm.
    for i in range(16):
        a = i*.5
        xs = [a,a+.08,a+.5,a+.58]
        for s in (-1,1):
            m = cut_stock(xs,[1,1.11,1.22],[0,3],lambda j,k,l:
                          j==1 or j==0 and (k==0 or i==0) or j==2 and k==1)
            m.vertices[:,1] += mould(m.vertices[:,0])
            if s<0:
                m.apply_scale([-1,1,1])
            yield ('tar','sea','tar','pine')[i%4],m


def chapel():
    skin = list(strakes())
    for d in STATIONS:
        yield from place(bent(d),0,-d)
        if d==60:
            break
        for role,p in skin:
            m = p.copy()
            x,y,z = m.vertices.T
            y += np.where(z==0,sheer(d+3),sheer(d))
            z -= d+3
            yield role,m
        for s in (-1,1):
            x = s*7.55
            for i in range(12):
                z = -d-.25*i
                h = 12.4+sheer(-z)
                yield 'board',block(x-.1,x+.1,.3,4,z-.25,z)
                yield 'amber' if i%3 else 'blue',block(x-.06,x+.06,4,h,z-.25,z)
                yield 'sill',block(x-.15,x+.15,4,h,z-.05,z)
            yield 'rail',block(x-.25,x+.25,3.7,4,-d-3,-d)
            for row in (1,2):
                for i in range(8):
                    u = s*(1.64+i*.58)
                    z = -d-row
                    yield 'seat',block(u-.28,u+.28,.3,.82,z-.32,z+.32)
                    yield 'back',block(u-.28,u+.28,.82,1.49,z-.32,z-.21)
        for i in range(48):
            yield 'floor',block(-8+i/3,-8+(i+1)/3,0,.3,-d-3,-d)
        for side in (-1,1):
            for j in range(6):
                x = side*(.65+j*1.25)
                yield 'purlin',rod((x,mould(x)+sheer(d)-.17,-d),
                                   (x,mould(x)+sheer(d+3)-.17,-d-3),.17)
    for i in range(-32,32):
        m = block(i/4,(i+1)/4,0,1,-60.6,-60.4)
        x,y,z = m.vertices.T
        y[:] = np.where(y>0,mould(x)+10,np.where(abs(i+.5)<8,6,0))
        yield ('red','board','red','sill')[i%4],m
    for i in range(36):
        t = i*pi/18
        a,b = np.cos(t),np.sin(t)
        yield 'boss',rod((0,20,-60.84),(5*a,20+5*b,-60.84),.092)
        yield 'amber',rod((4*a,20+4*b,-60.71),(4*a,20+4*b,-60.59),.31)
    yield 'gold',rod((0,20,-61.2),(0,20,-60.6),1.1)
    for y in (6,33):
        yield 'gold',block(-2.6,2.6,y,y+.42,-61,-60.4)
    yield 'gold',block(-.22,.22,32,38,-61,-60.4)


def sector(a,b,r,R,y,Y):
    m = block(a,b,0,1,0,1)
    x,h,z = m.vertices.T
    h[:] = y+(Y-y)*z+.22*h
    z[:] = -r-(R-r)*z
    x *= -z*tan(ANGLE/2)
    m.invert()
    return m


def crossing():
    w = 18*tan(ANGLE/2)
    yield 'mast',rod((-w,0,-18),(-w,36,-18),.61)
    yield 'mast',rod((-w/2,0,-9),(-w/2,57,-9),.51)
    for h,r in [(25,18),(35,18),(47,9),(56,9)]:
        b = r*tan(ANGLE/2)
        yield 'tie',block(-b,b,h,h+.85,-r-.45,-r+.45)
    for lo,hi,r in [(26,35,18),(48,56,9)]:
        b = r*tan(ANGLE/2)
        for i in range(40):
            x = (i/20-1)*b
            yield 'amber' if i%2 else 'red',block(x,x+b/20,lo,hi,-r-.1,-r+.1)
        for s in (-1,1):
            yield 'knee',brace(-b*s,lo,-r-.32,b*2*s,hi-lo)
    for r,R,y,Y in [(9,20,47,35),(.52,11,73,56)]:
        for j in range(20):
            for i in range(44):
                yield ('tar','sea','pine')[j%3],sector(i/22-1,(i+1)/22-1,
                    r+(R-r)*j/20,r+(R-r)*(j+1)/20,y+(Y-y)*j/20,y+(Y-y)*(j+1)/20)
    yield 'floor',sector(-1,1,.1,18,.08,.08)


def members():
    stock = list(chapel())+list(crossing())
    for i in range(7):
        turn = trimesh.transformations.rotation_matrix(i*ANGLE,[0,1,0])
        for role,m in stock:
            yield role,m.copy().apply_transform(turn)
    yield 'gold',rod((0,72,0),(0,80,0),.75)
    yield 'gold',block(-3,3,76,77,-.45,.45)
