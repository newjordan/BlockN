"""Shizuoka Kassen: conjectural kite muster. Rigid taut-line pitch, metres Y up."""
from math import pi
import numpy as np
from .bonsho import rod
from .garan import place
from .mino import sleeve
from .tenshukaku import members as keep
from .woolhall import block, cut_stock

SITES = [(s*x,z,h+((x-15)//10)*2) for z,h in ((-22,14),(-5,26))
         for s in (-1,1) for x in (15,25,35)]


def foot(draft=.04):
    """Bridle standard seated through a runner; taper key narrows to starboard."""
    X = [-.48,-.2,.2,.48]
    Y = [0,.24,.44,.68]
    Z = [-.32,-.12,.12,.32]
    def rake(m):
        x,_,z = m.vertices.T
        band = abs(z)==.12
        z[band] *= 1-draft*x[band]/.12
        return m
    yield 'runner',rake(cut_stock(X,Y,[-2,*Z,2],lambda i,j,k:
                                  not (i==1 and 1<=k<=3 or j==1 and k==2)))
    yield 'standard',rake(cut_stock([-.36,-.2,.2,.36],[*Y,2.4],[-.6,*Z,.6],
                                    lambda i,j,k:j==3 or i==1 and 1<=k<=3 and not (j==1 and k==2)))
    yield 'drift',rake(block(-.72,.72,.24,.44,-.12,.12))


def rack():
    for s in (-1,1):
        yield from place(foot(),2*s,0)
        yield 'bearing',sleeve(.72,.36,.6,False,True).apply_translation([2*s,3,0])
        yield 'stretcher',block(-1.52,1.52,.2,.6,s*1.55-.2,s*1.55+.2)


def sail(h,i):
    yield 'arbor',block(-2.6,2.6,-.2,.2,-.2,.2)
    for s in (-1,1):
        yield 'journal',sleeve(.9,.2,.35,True).apply_translation([2*s,0,0])
        yield 'flange',sleeve(.18,.2,1,True).apply_translation([1.29*s,0,0])
    for j in range(40):
        yield 'coil',sleeve(.06,.2,.68,True).apply_translation([.06*j-1.17,0,0])
    knot = [0,h-6,-.68]
    yield 'line',rod([0,0,-.68],knot,.045)
    for s in (-1,1):
        for t in (-1,1):
            yield 'bridle',rod(knot,[2*s,h+2*t,-3.7],.035)
    def bow(a,b,c,d,e,f):
        m = block(a,b,c+h,d+h,e,f)
        x,_,z = m.vertices.T
        z += -4+.075*x*x
        return m
    # 32 washi strips over a parabolic bamboo grid; white mountain and rising sun.
    for j in range(32):
        a = j/4-4
        for k in range(32):
            b = k/4-4
            u,v = a+.125,b+.125
            ink = 'sun' if (u-1.1*(-1)**i)**2+(v-1.4)**2<2.8 else 'paper'
            if v<.7-abs(u+.5):
                ink = 'foam' if v>-.4+.18*np.cos(6*u) else ('indigo','sea')[i%2]
            if j in (0,31) or k in (0,31):
                ink = 'gold'
            yield ink,bow(a,a+.25,b,b+.25,-.03,0)
        for k in range(-4,5):
            yield 'bow',bow(a,a+.25,k-.04,k+.04,0,.08)
    for j in range(-8,9):
        yield 'spine',bow(j/2-.035,j/2+.035,-4,4,.08,.16)


def pivots():
    for i,(x,z,h) in enumerate(SITES):
        yield i,np.array([x,3,z]),[1,0,0]


def stroke(time,i):
    return .18*np.sin(time*pi/2)*np.cos(time*pi/4-i*pi/3)


def moving():
    for i,(x,z,h) in enumerate(SITES):
        for role,m in sail(h,i):
            yield role,m.apply_translation([x,3,z])


def members():
    yield 'court',block(-42,42,-.5,0,-34,34)
    yield from place(keep(),0,14)
    for x,z,h in SITES:
        yield from place(rack(),x,z)
    yield from moving()
