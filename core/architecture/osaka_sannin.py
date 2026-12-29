"""Osaka Sannin — imagined giant-figure jōruri theatre, Y up, metres.
Three independent rod controls per figure; choreographed, not historical rigging.
"""
import numpy as np
from .chichibu import roundwood
from .garan import place
from .gion_ogi import box_gallery
from .kigumi import block, sori, mitesaki
from .woolhall import cut_stock


CAST = range(-24,25,6)
SIDES = (-1,1)


def bent(draft=.08):
    """Full-depth shoulders against two uprights; opposed transverse tusk keys."""
    X = [-.4,-.2,.2,.4]
    Y = [12,12.18,12.31,12.49,12.62,12.8]
    Z = [-4,-3.6,-3.4,-2.6,2.6,3.4,3.6,4]
    def taper(m):
        x,_,z = m.vertices.T
        mask = np.abs(z)==3.6
        z[mask] += draft*x[mask]
        return m
    yield 'summer',taper(cut_stock(X,Y,Z,lambda i,j,k:k==3 or i==1 and 1<=j<=3 and not (j==2 and k in (1,5))))
    for s in SIDES:
        yield 'stile',cut_stock(X,[2,12,12.18,12.62,12.8,19.5],sorted([2.6*s,3.4*s]),lambda i,j,k:not(i==1 and j==2))
        yield 'tusk',taper(block(-.72,.72,12.31,12.49,*sorted([3.4*s,3.6*s])))


def pivots():
    for x in CAST:
        yield 0,np.array([x,6.4,6]),np.array([0,1,0])
        for s in SIDES:
            yield s,np.array([x+.75*s,5.85,6]),np.array([0,0,s])


def stroke(time,index):
    actor,part = divmod(index,3)
    t = time*np.pi/2-actor*np.pi/4
    return .67*np.sin(t) if not part else .27+.83*np.cos(t+(part-1)*np.pi)


def costume(x):
    return ('scarlet','jade','violet')[int(x//6)%3]


def moving():
    for s,(x,y,z),_ in pivots():
        if not s:
            yield 'control',roundwood(.095,4,x,y-3.8,z)
            yield 'mask',roundwood(.58,1.05,x,y,z)
            yield 'ink',roundwood(.65,.34,x,y+1.05,z)
            yield 'gold',roundwood(.33,.36,x,y+1.39,z)
            for d in SIDES:
                u = x+d*.24
                yield 'ink',block(u-.1,u+.1,y+.58,y+.65,z-.58,z-.45)
            yield 'scarlet',block(x-.15,x+.15,y+.23,y+.29,z-.6,z-.55)
        else:
            u = x+1.52*s
            yield 'control',block(u-.05,u+.05,y-.05,y+.05,z+.2,z+2.2)
            yield 'mask',block(u-.21,u+.21,y-.19,y+.19,z-.2,z+.2)
            for i in range(8):
                a = x+s*(.17+i*.145)
                yield 'gold' if i in (1,7) else costume(x),block(a-.0725,a+.0725,y-.26-.07*i,y+.25,z-.34,z+.34)


def stage():
    yield 'dais',block(-30,30,0,1.8,1,12)
    for i in range(200):
        x = -30+i*.3
        yield 'board',block(x,x+.3,1.8,2,1,12)
    for x in CAST:
        for s in SIDES:
            yield "hub",block(x+s*.75-.18,x+s*.75+.18,5.67,6.03,5.84,6.16)
        for i in range(15):
            yield 'gold' if i in (1,8,9,14) else costume(x),roundwood(.93-.024*i,.25,x,2.55+.25*i,6,.102)
        for i in range(20):
            u = x-3+i*.3
            for j in range(12):
                role = 'gold' if j==round(6+2*np.sin(u*.45)) else 'night'
                yield role,block(u,u+.295,2+j*.8,2.79+j*.8,10,10.1)
    for x in range(-27,28,6):
        yield from place(bent(),x,6)
        for s in SIDES:
            yield from mitesaki(x,19.5,6+3*s,s)
    for s in SIDES:
        z = 6+3*s
        yield 'plate',block(-28,28,21,21.4,z-.25,z+.25)
        for j in range(7):
            u = z-s*(.6+.28*j)
            yield 'board',block(-27.5,27.5,12.8,13,u-.14,u+.14)
        for h in (13,14.3,16,19):
            yield 'gold',block(-27,27,h,h+.15,z-.13,z+.13)
        for i in range(216):
            x = i*.25-27
            for h,k in [(13.15,14.3),(16.15,19)]:
                yield 'renji',block(x,x+.08,h,k,z-.08,z+.08)
    for x in range(-27,28,3):
        yield 'tie',block(x-.2,x+.2,21.4,21.8,-1,13)
        if abs(x)<=21:
            yield 'king',block(x-.18,x+.18,21.8,29,5.8,6.2)
    yield from place(sori(30,8,7.98,7.2,21.8,rows=22),0,6)
    yield 'ridge',block(-22,22,29,29.7,5.68,6.32)


def members():
    yield 'court',block(-47,47,-.8,0,-28,18)
    yield from stage()
    for s in SIDES:
        yield from place(box_gallery(20,8,3),38*s,-6,1)
    yield from place(box_gallery(30,5,2),0,-21)
    for j in range(14):
        z = -1.2*j
        h = .21*(j+1)
        for a in (-27,-13,1,15):
            yield 'riser',block(a,a+12,0,h,z-1.2,z)
            for k in range(10):
                x = a+1.2*k
                yield 'mat',block(x,x+1.18,h,h+.07,z-1.18,z)
                yield 'seat',block(x+.22,x+.96,h+.07,h+.19,z-.98,z-.2)
    yield from moving()
