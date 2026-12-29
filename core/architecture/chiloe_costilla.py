"""Costilla — imagined Chiloé basilica. Four sawn alerce bends per frame, Y up, m."""
from math import pi, sin, cos, tan
import numpy as np
from .kigumi import block, solid
from .woolhall import cut_stock
from .garan import place

STEP = pi/96
STATIONS = range(-36,37,3)


def curved(mesh):
    a,r,z = mesh.vertices.copy().T
    mesh.vertices[:] = np.column_stack((r*np.sin(a*STEP),10+r*np.cos(a*STEP),z))
    return mesh


def rib():
    """Comb scarfs. Three outer fingers receive two inner; drive transverse trenails."""
    for n in range(4):
        start = -48+n*24
        lo = start-4 if n else start
        hi = start+28 if n<3 else 48
        def keep(i,j,k):
            a = lo+i
            for seam in (-24,0,24):
                if seam-4<=a<seam+4:
                    return not (a-seam in (-3,2) and j==1) and k%2==int(start==seam)
            return True
        stock = cut_stock(range(lo,hi+1),[8,8.28,8.52,8.8],[-.4,-.24,-.08,.08,.24,.4],keep)
        yield ('bow','keel')[n%2],curved(stock)
    for seam in (-24,0,24):
        for i in (seam-3,seam+2):
            yield 'peg',curved(cut_stock([i,i+1],[8.28,8.52],[-.58,-.4,-.24,-.08,.08,.24,.4,.58],lambda *p:True))


def bent():
    yield from rib()
    for s in (-1,1):
        for x in (8.4*s,13*s):
            yield 'mast',block(x-.4,x+.4,0,9,-.4,.4)
            yield 'gold',block(x-.55,x+.55,9,9.25,-.55,.55)
            yield 'shoe',block(x-.48,x+.48,9.25,10,-.48,.48)
        plate = block(13*s-.55,13*s+.55,10,11.4,-1.5,1.5)
        top = plate.vertices[:,1]>11
        plate.vertices[top,1] = 21.4-.72*abs(plate.vertices[top,0])
        yield 'plate',plate
        for i in range(48):
            role = ('cream','honey')[i%2]
            yield role,curved(block(i-48,i-47,8.8,8.96,-1.5,1.5)) if s<0 else curved(block(i,i+1,8.8,8.96,-1.5,1.5))
        def pitch(a,b,c,d,u,v):
            m = block(*sorted((s*a,s*b)),c,d,u,v)
            m.vertices[:,1] -= .72*abs(m.vertices[:,0])
            return m
        yield 'spar',pitch(0,15,21.4,22,-.2,.2)
        for j in range(30):
            yield 'rail',pitch(j*.5,j*.5+.17,22,22.16,-1.5,1.5)
            for k in range(10):
                role = ('slate','sea','fog')[(j*7+k*5+k//3)%3]
                yield role,pitch(j*.5,j*.5+.5,22.16,22.28+.04*(k%2),k*.3-1.5,k*.3-1.2)
        for j in range(42):
            for k in range(6):
                light = 11<=j<32 and k in (1,4)
                yield 'glass' if light else ('sea','blue')[j%2],block(13.7*s-.1,13.7*s+.1,j*.275,(j+1)*.275,k*.5-1.5,k*.5-1)


def beacon():
    for x in range(-12,13,4):
        yield 'cream',block(x-.38,x+.38,0,10,-45,-44)
        yield 'gold',block(x-.55,x+.55,10,10.5,-45.2,-43.8)
    yield 'blue',block(-14,14,10.5,11.5,-45,-37.5)
    for x in (-4,4):
        yield 'mast',block(x-.5,x+.5,0,11.5,-39,-38)
    for n in range(8):
        def wedge(a,b,r,R,h,H):
            return solid([(q*(sin(t)+f*cos(t)*tan(pi/8)),y,-42+q*(-cos(t)+f*sin(t)*tan(pi/8)))
                          for f in (a,b) for y,p in ((h,r),(H,R)) for q in (p,p-.12) for t in [n*pi/4]])
        for h,r,R in [(21,5,5.8),(31,3.8,4.4),(38,2.6,3.2)]:
            for i in range(round((R-r)/.1)):
                yield 'gold',wedge(-1,1,r+.1*(i+1),r+.1*(i+1),h-.25,h)
        for h,H,r,R,role in [(11.5,21,5,5,'blue'),(21,24,5.8,3.8,'slate'),(24,31,3.8,3.8,'sea'),(31,33,4.4,2.6,'slate'),(33,38,2.6,2.6,'blue'),(38,49,3.2,.16,'slate')]:
            for j in range(16):
                for k in range(8):
                    c = role
                    if r==R:
                        if j in (0,15) or k in (0,7): c='cream'
                        elif 3<=k<=4 and j>3: c=('glass','gold')[j%4==0]
                    yield c,wedge(k/4-1,k/4-.75,r+(R-r)*j/16,r+(R-r)*(j+1)/16,h+(H-h)*j/16,h+(H-h)*(j+1)/16)
    yield 'gold',block(-.14,.14,49,52,-42.14,-41.86)
    yield 'gold',block(-1,1,50.8,51,-42.12,-41.88)


def members():
    yield 'ground',block(-37,37,-1,-.45,-61,51)
    yield 'deck',block(-15,15,-.45,0,-46,38)
    for z in STATIONS:
        yield from place(bent(),0,z)
    for z in (-37.5,37.5):
        for i in range(-45,45):
            x = i*.3
            yield 'cream' if i%10==0 else 'blue',block(x,x+.3,5 if z<0 and abs(x+.15)<2 else 0,21.5-.72*abs(x+.15),z-.1,z+.1)
    yield from beacon()
    yield 'runner',block(-1.8,1.8,0,.04,-44,32)
    for z in range(-30,29,2):
        for s in (-1,1):
            a,b = sorted((2*s,7*s))
            yield 'seat',block(a,b,.55,.7,z,z+.65)
            yield 'mast',block(a,b,.7,1.35,z,z+.12)
            for x in (a+.4,b-.4):
                yield 'shoe',block(x,x+.13,0,.55,z,z+.65)
    yield 'gold',block(-.2,.2,0,12,34,34.4)
    yield 'gold',block(-3,3,9,9.4,34,34.4)
    yield 'cream',block(-3,3,0,1.4,31,33)
