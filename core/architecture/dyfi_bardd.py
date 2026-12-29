"""Dyfi Bardd — speculative Welsh bardic theatre; scalloped horseshoe of oak crucks."""
from math import pi, cos, sin, tan
import numpy as np
from .woolhall import block, cut_stock

STEP = pi/20
F = tan(STEP/2)


def yoke(draft=.06):
    """One continuous collar through both blades. Two counter-driven tapered
    keys per crossing; cut the cheeks and eyes before bending the stock.
    """
    if not 0 < draft < .12:
        raise ValueError('key breakout')
    y = [21.4,21.8,22.2,22.6]
    z = [-.68,-.28,.28,.68]
    def form(m):
        for p in m.vertices:
            x,h,w = p
            if 0.19 < abs(h-22) < .21:
                p[1] += np.sign((h-22)*(abs(x)-6.7))*draft*w
            p[0] -= np.sign(x)*.75*(max(14,p[1])-22)
        return m
    xs = [6,6.22,6.51,6.89,7.18,7.4]
    yield 'collar',form(cut_stock([-9,*[-x for x in reversed(xs)],0,*xs,9],y,z[1:3],
                                  lambda i,j,k:j!=1 or i not in (2,4,9,11)))
    for s in (-1,1):
        xx = sorted(s*x for x in xs)
        yield 'blade',form(cut_stock(xx,[1,14,*y,30],z,lambda i,j,k:
            j not in (2,3,4) or (k!=1 and not (j==3 and i in (1,3)))))
        for i in (1,3):
            yield ('ash' if abs(xx[i])<6.7 else 'elm'),form(cut_stock(
                xx[i:i+2],y[1:3],[-1,*z,1],lambda *_:True))


def bay():
    yield from yoke()
    for s in (-1,1):
        x = s*12.7
        yield 'ishi',block(x-.98,x+.98,0,1,-.88,.88)
        for h in (1,2,12,13):
            yield 'gold',block(x-.74,x+.74,h,h+.18,-.72,.72)
    yield 'ridge',block(-.7,.7,30,32.4,-.69,.69)
    for i in range(-15,15):
        m = block(i,i+1,-.55,0,-.42,.42)
        m.vertices[:,1] += 32.4-abs(m.vertices[:,0])*1.15
        yield 'rafter',m
        for j in range(-10,10):
            m = block(i,i+1,0,.18,j/10,(j+1)/10)
            x,h,t = m.vertices.T
            h += 32.4-abs(x)*1.15+2.8*np.maximum(abs(t)-.5,0)
            t *= (28+x)*F
            yield ('gold' if i in (-15,14) else ('slate','kawara','blue')[(i+j//5)%3]),m
    for i in range(-14,15,2):
        m = cut_stock([i-.12,i,i+.12],[.18,.38],[-1,-.5,.5,1],lambda *_:True)
        x,h,t = m.vertices.T
        h += 32.4-abs(x)*1.15+2.8*np.maximum(abs(t)-.5,0)
        t *= (28+x)*F
        yield 'trim',m
    for i in range(-11,11):
        h = 1+(i+11)*.39
        for role,a,b,y,d in [('tier',0,1,0,h),('seat',.39,.91,h+.4,.13),
                             ('back',.81,.91,h+.53,.46),('foot',.54,.7,h,.4)]:
            for j in range(-3,3):
                m = block(i+a,i+b,y,y+d,j/3,(j+1)/3)
                m.vertices[:,2] *= (28+m.vertices[:,0])*F
                yield role,m


def dais():
    for i in range(-24,24):
        yield 'board',block(i*.5,i*.5+.5,0,1,-7,7)
    for i in range(5):
        yield 'tread',block(-6,6,0,1-.2*i,-7.5-.5*i,-7-.5*i)
    # Three banks of strings follow a double-curved neck.
    def neck(x):
        return 22-.48*x+2.4*sin(pi*x/8)
    yield 'pillar',block(-8.6,-7.4,1,neck(-8),-.7,.7)
    for i in range(48):
        a = -8+i/3
        for role in ('neck','soundbox'):
            m = block(a,a+1/3,0,1,-.67,.67)
            for p in m.vertices:
                p[1] += neck(p[0]) if role=='neck' else 1+(neck(8)-2)*(8+p[0])/16
            yield role,m
        for k in (-1,0,1):
            x = a+.16+k*.08
            if x > -7.35:
                yield ('ruby' if i%7==0 else 'gold'),block(x-.032,x+.032,2+(neck(8)-2)*(8+x)/16,neck(x),k*.4-.035,k*.4+.035)
    for h in range(2,26,2):
        yield 'gold',block(-8.7,-7.3,h,h+.28,-.8,.8)


def members():
    yield from dais()
    parts = list(bay())
    for i in range(-5,26):
        a = i*STEP
        c,s = cos(a),sin(a)
        for role,m in parts:
            part = m.copy()
            if i%5==0 and role in ('foot','back','seat'):
                continue
            if i%5==0 and role=='tier':
                role = 'tread'
            part.vertices = (m.vertices+[28,0,0]) @ np.array([[c,0,s],[0,1,0],[-s,0,c]])
            yield role,part
