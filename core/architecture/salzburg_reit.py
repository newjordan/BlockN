"""Salzburg winter riding school. Five oval manèges, staggered larch diamonds (m, Y up)."""
from math import tau, sin, cos
import numpy as np
from .woolhall import cut_stock
from .kigumi import block

N = 40


def scarf(length, draw=.12):
    """Double return shoulders resist tension; drive the tapered oak dog across both beds."""
    if length <= 1.12:
        raise ValueError('short lamella')
    xs = [-length/2,-.48,-.28,-.07,.07,.28,.48,length/2]
    ys = [-.21,-.08,0,.08,.21]
    beds = [4,1,2,2,2,3,0]
    for side in (True,False):
        m = cut_stock(xs,ys,[-.14,.14],lambda i,j,k:
                      (j<beds[i])==side and not (i==3 and j in (1,2)))
        yield ('heel' if side else 'nose'), taper(m,.12)
    yield 'dog',taper(block(-.07,.07,-.08,.08,-.23,.23),draw)


def taper(m,draw):
    v = m.vertices
    inner = (abs(v[:,0])<.1)&(abs(v[:,1])<.1)
    v[inner,0] *= 1+draw*v[inner,2]/.14
    return m


def frame(a,b):
    axis = np.subtract(b,a)
    length = np.linalg.norm(axis)
    axis /= length
    across = np.cross(axis,[0.,1.,0.])
    across /= np.linalg.norm(across)
    t = np.eye(4)
    t[:3,:3] = np.column_stack((axis,np.cross(across,axis),across))
    t[:3,3] = np.add(a,b)/2
    return length,t


def beam(a,b,h,w):
    length,t = frame(a,b)
    return block(-length/2,length/2,-h/2,h/2,-w/2,w/2).apply_transform(t)


def point(i,r,y):
    return np.array([19*r*cos(i*tau/N),float(y),26*r*sin(i*tau/N)])


def strip(i,r,s,y,z,d):
    """Mitered sector between elliptical courses, with vertical stock thickness d."""
    if r>s:
        r,s,y,z = s,r,z,y
    m = block(0,1,0,1,0,1)
    for v in m.vertices:
        u,h,w = v
        v[:] = point(i+w,r+(s-r)*u,y+(z-y)*u+h*d)
    return m


def curve(k,rise):
    t = 1.32*k/8
    return cos(t),rise*sin(t)


def rib(i,k,hand,rise):
    return frame(point(i+k*.5,*curve(k,rise)),point(i+(k+hand)*.5,*curve(k+1,rise)))


def arena(rise):
    # Springing is local zero. Four entrances break the kickboards and stepped seating.
    for i in range(N):
        gate = i%10 in (0,9)
        yield 'sand',strip(i,.001,.68,-10.2,-10.2,.2)
        yield 'deck',strip(i,.68,1.04,-10.2,-10.2,.2)
        for r in (.82,1):
            x,_,z = point(i,r,0)
            yield 'ishi',block(x-.51,x+.51,-11,-10.2,z-.51,z+.51)
            yield 'post',block(x-.23,x+.23,-10,0,z-.23,z+.23)
            for y in (-6,-.25):
                yield 'ring',beam(point(i,r,y),point(i+1,r,y),.5,.44)
        yield 'joist',beam(point(i,.69,-6),point(i,1.03,-6),.4,.3)
        yield 'gallery',strip(i,.71,1.02,-5.75,-5.75,.2)
        for j in range(10):
            x,_,z = point(i+j/10,.72,0)
            yield 'baluster',block(x-.046,x+.046,-5.55,-4.55,z-.046,z+.046)
        yield 'gold',beam(point(i,.72,-4.55),point(i+1,.72,-4.55),.12,.16)
        yield 'tie',beam(point(i,.8,-.26),point(i,1,-.26),.5,.32)
        stair = i in (9,29)
        if stair:
            for j in range(22):
                a = 1.02+(22-j)*.009
                yield "tread",strip(i,a-.009,a,-10,-10,(j+1)*4.45/22)
        if not gate:
            yield 'kick',strip(i,.68,.695,-10,-10,1.35)
            yield 'wall',strip(i,.98,.99,-10,-10,4)
            for j in range(5):
                r = .7+j*.057
                yield 'seat',strip(i,r,r+.057,-10,-10,(j+1)*.52)
        if not stair:
            yield 'glass',strip(i,.98,.99,-5.55,-5.55,5)
        for hand in (-1,1):
            yield 'brace',beam(point(i,1,-3),point(i+.45*hand,1,-.45),.22,.24)
        for k in range(8):
            for hand in (-1,1):
                length,t = rib(i,k,hand,rise)
                for role,m in scarf(length):
                    if (i,k,hand)==(0,3,1):
                        role = 'study'+role
                    yield role,m.apply_transform(t)
            for j in range(4):
                a,b = curve(k+j/4,rise)
                c,d = curve(k+(j+1)/4,rise)
                yield ('gilt' if k==7 and j==3 else 'kawara'),strip(i,a,c,b+.35,d+.35,.1)
        r,y = curve(8,rise)
        yield 'ring',beam(point(i,r,y),point(i+1,r,y),.65,.52)
        x,_,z = point(i,r,y)
        yield 'gold',block(x-.11,x+.11,y,y+3,z-.11,z+.11)
        yield 'light',strip(i,r-.02,r-.01,y,y,3)
        for j,(a,b,h,l) in enumerate(((.31,.18,3,4),(.18,.09,4,6),(.09,.01,6,11))):
            yield 'copper',strip(i,a,b,y+h,y+l,.18)
    yield 'gold',block(-.26,.26,y+10.8,y+12.5,-.26,.26)


def members():
    for rise,centres in [(18,[(0,0)]),(12,[(x,z) for x in (-46,46) for z in (-33,33)])]:
        for role,m in arena(rise):
            for x,z in centres:
                yield role,m.copy().apply_translation([x,10,z])
