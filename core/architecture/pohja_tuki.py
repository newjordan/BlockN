"""Tuki — imagined Ostrobothnian shipwrights' church. Pine, tar and copper; Y up."""
from math import pi, sin, cos, tan
import numpy as np
from .woolhall import block, cut_stock
from .garan import place, slope


def lock(draft=.08):
    """Hollow block heads. The tie traverses four cheeks; tapered tusks bear
    directly on the two outside faces. Local datum at bottom of head course.
    """
    if not .03 <= draft <= .12:
        raise ValueError('tusk draft')
    y = [0,.24,.96,1.2]
    for s in (-1,1):
        for x in (8.2,9.8):
            yield 'cheek',cut_stock([s*x-.2,s*x+.2],y,[-1,-.26,.26,1],
                                    lambda i,j,k: j!=1 or k!=1)
        for z in (-.8,.8):
            yield 'return',block(s*9-.6,s*9+.6,0,1.2,z-.2,z+.2)
    def taper(m):
        x,h,_ = m.vertices.T
        edge = np.isclose(abs(x),10.24)
        x[edge] += np.sign(x[edge])*draft*(h[edge]-.6)
        return m
    yield 'tie',taper(cut_stock([-10.7,-10.24,-10,10,10.24,10.7],y[1:3],
                               [-.26,-.13,.13,.26],lambda i,j,k:k!=1 or i not in (1,3)))
    for s in (-1,1):
        yield 'tusk',taper(cut_stock(sorted([10*s,10.24*s]),[.03,.24,.96,1.17],
                                    [-.13,.13],lambda *_:True))


def rib(u):
    return 22-.63*u-.047*u*u


def bent():
    for role,m in lock():
        yield role,m.apply_translation((0,9.8,0))
    for s in (-1,1):
        x = s*9
        yield 'ishi',block(x-1.1,x+1.1,0,.8,-1.1,1.1)
        for i in range(18):
            h = .8+i*.5
            for t in (-1,1):
                a,b = (1,.6) if i%2 else (.6,1)
                yield 'crib',block(x-a,x+a,h,h+.5,t*.8-.2,t*.8+.2)
                yield 'crib',block(x+t*.8-.2,x+t*.8+.2,h,h+.5,-b,b)
        for j in range(10):
            a,b = sorted([s*j,s*(j+1)])
            yield slope('frame',a,b,-.22,.22,lambda u,z:rib(abs(u))-.55,.55)
        for j in range(1,5):
            u = s*2*j
            yield "king",block(u-.16,u+.16,10.76,rib(abs(u))-.55,-.18,.18)
    yield 'king',block(-.25,.25,10.76,21.45,-.2,.2)


def light(x,z):
    yield 'glass',block(x-1,x+1,3,8,z-.06,z+.06)
    for i in range(-2,3):
        u = x+.5*i
        yield 'trim',block(u-.06,u+.06,2.9,8.1,z-.17,z+.17)
    for i in range(9):
        h = 3+i*.625
        yield 'trim',block(x-1.12,x+1.12,h-.06,h+.06,z-.18,z+.18)


def arm(end):
    for z in range(12,end,5):
        yield from place(bent(),0,z)
    for s in (-1,1):
        x = s*9
        yield 'plate',block(x-.32,x+.32,11,11.973,10,end)
        for z in range(12,end-4,5):
            for role,m in place(light(0,0),x,z+2.5,1):
                yield role,m.apply_translation((0,-.2,0))
            for i in range(20):
                h = .8+.5*i
                for a,b in ([(1,1.5),(3.5,4)] if 3<h<8 else [(1,4)]):
                    yield 'red',block(x-.2,x+.2,h,h+.5,z+a,z+b)
        for i in range(20):
            h = .8+.5*i
            for a,b in [(10,11),(end-2,end)]:
                yield 'red',block(x-.2,x+.2,h,h+.5,a,b)
        for j in range(20):
            a,b = sorted((s*j/2,s*(j+1)/2))
            yield slope('lining',a,b,10,end+.6,lambda u,z:rib(abs(u)),.14)
            for k in range((end-10)*5+3):
                z = 10+k*.2
                yield slope('tar' if (k+3*j)%5 else 'slate',a,b,z,z+.197,
                            lambda u,z:rib(abs(u))+.14,.08)
        for i in range(40):
            u = (i+.5)*.25
            yield 'red',block(s*u-.125,s*u+.125,5 if u<1.5 else .8,rib(u),end-.32,end)
            if u<1.5:
                yield 'door',block(s*u-.125,s*u+.125,.8,5,end-.32,end)
        for u in (1.6,9.6):
            yield 'trim',block(s*u-.13,s*u+.13,.8,rib(u),end,end+.18)
        for i in range(5):
            yield 'step',block(-2,2,0,.8-.16*i,end+i*.4,end+.4+i*.4)
        for z in range(15,end-2):
            if z%5==2:
                continue
            for h in (1.25,1.94):
                yield 'bench',block(s*4.4-3,s*4.4+3,h,h+.12,z,z+.42)
            for x in (s*2,s*6.8):
                yield 'board',block(x-.09,x+.09,.8,1.94,z,z+.14)
    yield 'trim',block(-9.7,9.7,10.8,11.1,end,end+.19)
    for i in range((end-10)*4):
        yield 'board',block(-10,10,.6,.8,10+i*.25,10.25+i*.25)


def skirt(n,r,R,y,Y):
    """Faceted roofs; each strip narrows radially to its own head width."""
    for i in range(n):
        a = 2*pi*i/n
        for j in range(48):
            m = block(j/24-1,(j+1)/24-1,0,.18,0,1)
            x,h,z = m.vertices.T
            h += y+z*(Y-y)
            z[:] = r+(R-r)*z
            x *= z*tan(pi/n)
            m.vertices[:,[0,2]] = np.column_stack((x*cos(a)-z*sin(a),x*sin(a)+z*cos(a)))
            m.invert()
            yield 'copper' if j%6 else 'seam',m


def tower():
    for x in (-9,9):
        yield 'mast',block(x-1,x+1,.8,22,8,10)
    yield "plate",block(-8,8,22.3,22.65,8.4,10)
    for i in range(-32,32):
        x = (i+.5)*.25
        yield "red",block(x-.125,x+.125,rib(abs(x))+.22,22.3,9.8,10)
    for h,r,H in [(22,9,28),(32,6,37),(40,3,45)]:
        if r<9:
            yield "mast",block(-r,r,h-(4 if r==6 else 3),h,r-.5,r)
        yield "plate",block(-r,r,H-.18,H,r-.55,r)
        yield 'trim',block(-r,r,h,h+.45,r-.6,r)
        for i in range(-r,r):
            yield 'red',block(i,i+1,h+.45,h+1.6,r-.45,r)
            yield 'trim',block(i,i+.1,h+.45,h+1.6,r,r+.09)
        for x in range(-r,r,3):
            yield 'trim',block(x,x+.55,h+1.6,H,r-.55,r)
            for i in range(10):
                b = h+1.6+i*(H-h-1.6)/10
                yield slope('louvre',x+.55,x+3,r-.5,r+.2,lambda u,z:b-.28*(z-r),.11)
        yield 'gold',block(-r,r,H-.18,H,r,r+.2)


def members():
    for i in range(4):
        yield from place(arm(40 if i%2 else 30),0,0,i)
        yield from place(tower(),0,0,i)
    for i in range(80):
        yield 'board',block(-10,10,.6,.8,-10+i*.25,-9.75+i*.25)
    for args in [(4,10,6,28,32),(4,7,3,37,40),(4,4,2.6,45,47),(8,2.6,.15,47,59)]:
        yield from skirt(*args)
    yield 'gold',block(-.15,.15,59,63,-.15,.15)
    yield 'gold',block(-1.3,1.3,61,61.3,-.14,.14)
