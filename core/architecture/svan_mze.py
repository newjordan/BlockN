"""Mze — imagined Svan highland assembly, seven stepped smoke crowns. Y up, m."""
from math import pi, sin, cos
import numpy as np
from .woolhall import block, cut_stock, brace
from .garan import place

COURT = [(0,0,1.25), *[(s*27,z,.84) for s in (-1,1) for z in (-22,0,22)]]


def crib(r,w=.105):
    """Flush corner laps. Vertical butterfly pins widen across the end grain."""
    if r<2 or not .07<=w<=.14:
        raise ValueError('short end grain')
    def flare(m):
        x,_,z = m.vertices.T
        edge = np.isclose(abs(abs(x)-r),w)
        x[edge] += np.sign(x[edge]-np.sign(x[edge])*r)*.4*abs(abs(z[edge])-r)
        return m
    for side in (-1,1):
        a = sorted(side*r+u for u in (-.55,-w,w,.55))
        b = sorted(side*r+u for u in (-.55,-.23,0,.23,.55))
        xs = sorted(s*r+u for s in (-1,1) for u in (-.55,-w,w,.55))
        zs = sorted(s*r+u for s in (-1,1) for u in (-.55,-.23,0,.23,.55))
        yield 'bed',flare(cut_stock(xs,[0,.36,.72],b,lambda i,j,k:
            i==3 or (j==0 and not (i in (1,5) and k in (1,2)))))
        yield 'caprail',flare(cut_stock(a,[0,.36,.72],zs,lambda i,j,k:
            k==4 or (j==1 and not (i==1 and k in (1,2,6,7)))))
        for t in (-1,1):
            yield 'butterfly',flare(cut_stock(a[1:3],[0,.72],[t*r+u for u in (-.23,0,.23)],
                                                lambda *_: True))


def face(door):
    for x in range(-10,10,4):
        yield 'ishi',block(x-.52,x+.52,-.2,.32,9.48,10.52)
        yield 'mast',block(x-.38,x+.38,.32,7,9.62,10.38)
        for y in (1,5.92,6.38):
            yield 'ochre',block(x-.46,x+.46,y,y+.18,9.54,10.46)
        for s in (-1,1):
            yield 'brace',brace(x+2+s*1.6,5.28,9.5,-s*1.42,1.72)
        if x==-2 and door:
            yield 'lintel',block(-1.62,1.62,4.5,5,9.65,10.35)
            continue
        for i in range(17):
            y = .32+i*.32
            if i not in range(9,14):
                yield 'log' if i%2 else 'bark',block(x+.38,x+3.62,y,y+.319,9.82,10.18)
        for i in range(13):
            yield 'lattice',brace(x+.5+i*.245,3.2,10,.0,1.6)
        for i in range(12):
            a = i*pi/6
            m = block(-.065,.065,.11,.69,-.06,.06)
            u,v,_ = m.vertices.copy().T
            m.vertices[:,0] = x+2+u*cos(a)-v*sin(a)
            m.vertices[:,1] = 2+v*cos(a)+u*sin(a)
            yield 'sun',m.apply_translation((0,0,10.24))
        if x in (-10,6):
            continue
        for i in range(2):
            z = 6.3+i*1.45
            for p in (x+.7,x+3.3):
                yield 'foot',block(p-.13,p+.13,.32,1,z-.27,z+.27)
            yield 'bench',block(x+.04,x+3.96,1,1.16,z-.38,z+.38)


def ledge(r,h):
    # Radial seams meet along each diagonal, even on the last narrow course.
    n = int(4*r)
    for i in range(n):
        m = block(2*i/n-1,2*(i+1)/n-1,h,h+.09,r+.05,r+.68)
        m.vertices[:,0] *= m.vertices[:,2]
        yield ('slate','blue','tar')[(i+int(h*10))%3],m


def hall():
    yield 'ishi',block(-11,11,-.64,0,-11,11)
    for i in range(-20,20):
        yield 'board',block(i/2,i/2+.498,0,.32,-10,10)
    for j in range(4):
        yield from place(face(j in (0,2)),0,0,j)
        yield from place([('hearth',block(-2,2,.32,.84,2,2.42))],0,0,j)
    for i in range(17):
        r,h = 10-i*.5,7+i*.72
        for role,m in crib(r):
            yield role,m.apply_translation((0,h,0))
        for j in range(4):
            yield from place(ledge(r,h+.72),0,0,j)
    for x in (-2,2):
        for z in (-2,2):
            yield 'vent',block(x-.2,x+.2,19.24,20.7,z-.2,z+.2)
    for i in range(7):
        a = 3.2-.45*i
        yield 'tar',block(-a,a,20.7+i*.29,20.99+i*.29,-a,a)
    yield 'sun',block(-.17,.17,22.73,24,-.17,.17)


def members():
    stock = list(hall())
    for x,z,s in COURT:
        for role,m in stock:
            yield role,m.copy().apply_scale(s).apply_translation((x,0,z))
