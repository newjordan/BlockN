"""Sado-inspired festival terraces; conjectural hinoki rocking drums, Y up."""
from math import pi, sin, cos
import numpy as np
from .woolhall import block, brace, cut_stock
from .visby_vind import shaft, roll


def saddle():
    """Split journal box. Two integral ears pass through the lid; cross-drive tusks."""
    arc = [.31*sin(i*pi/24) for i in range(-12,13)]
    zs = [-1,-.8,-.72,-.58,-.5,*arc,.5,.58,.72,.8,1]
    xs = [-.28,-.11,.11,.28]
    def keep(i,j,k):
        return (1<=k<=3 or 30<=k<=32) and i==1
    base = cut_stock(xs,[-.6,0,.54,.68,.86],zs,
                     lambda i,j,k: j==0 or keep(i,j,k) and not (j==2 and k in (2,31)))
    lid = cut_stock(xs,[0,.54],zs,lambda i,j,k: not (i==1 and (1<=k<=3 or 30<=k<=32)))
    for role,m,s in [('saddle',base,-1),('lid',lid,1)]:
        x,y,z = m.vertices.T
        seam = (y==0)&(abs(z)<=.31)
        y[seam] = s*np.sqrt(np.maximum(0,.31**2-z[seam]**2))
        y[y==.68] += .3*x[y==.68]
        yield role,m
    for s in (-1,1):
        key = block(-.34,.34,.54,.68,-.07,.07)
        x,y,_ = key.vertices.T
        y[y==.68] += .3*x[y==.68]
        yield 'tusk',key.apply_translation([0,0,s*.65])


def drum(angle):
    tilt = [[1,0,0,0],[0,cos(angle),-sin(angle),0],[0,sin(angle),cos(angle),0],[0,0,0,1]]
    yield 'barrel',shaft(1.45,-1.55,1.55,1.32).apply_transform(tilt)
    yield 'girth',shaft(1.52,-.32,.32,1.45).apply_transform(tilt)
    for s in (-1,1):
        z = s*1.59
        yield 'hide',shaft(1.48,z-.04,z+.04).apply_transform(tilt)
        yield 'hoop',shaft(1.51,s*1.44-.1,s*1.44+.1,1.45).apply_transform(tilt)
        for j in range(36):
            tack = block(-.045,.045,1.33,1.42,z-.07,z+.07)
            yield 'gold',tack.apply_transform(roll(j*pi/18)).apply_transform(tilt)
        pin = shaft(.307,1.49,2.42).apply_transform([[0,0,s,0],[0,1,0,0],[-s,0,0,0],[0,0,0,1]])
        yield 'pivot',pin.apply_transform(tilt)
        for role,m in saddle():
            yield role,m.apply_translation([s*2,0,0])
        yield 'stand',block(s*2-.28,s*2+.28,-2.6,-.6,-.8,.8)


def canopy(w,d,h):
    # Quadratic eave sweep with a second lift at the four corners.
    def curve(m):
        x,y,z = m.vertices.T
        y += h+5*(1-abs(z)/d)**2+2*(x/w)**6
        return m
    for j in range(-w,w):
        for k in range(-d,d):
            yield 'kawara',curve(block(j,j+1,0,.24,k,k+1))
            yield 'taruki',curve(block(j,j+.16,-.25,0,k,k+1))
        yield 'ridge',curve(block(j,j+1,.24,.8,-.18,.18))
        for s in (-1,1):
            yield 'fascia',curve(block(j,j+1,-.48,.05,d*s-.11,d*s+.11))


def stage(n):
    h = 3+4*n
    for x in range(-12,13,6):
        for z in range(-12,13,6):
            yield 'ishi',block(x-.72,x+.72,0,.55,z-.72,z+.72)
            yield 'pile',block(x-.4,x+.4,.55,h-.68,z-.4,z+.4)
            for y in range(2,h-1,4):
                if x<12:
                    yield 'nuki',block(x,x+6,y-.16,y+.16,z-.15,z+.15)
                if z<12:
                    yield 'tie',block(x-.16,x+.16,y-.48,y-.16,z,z+6)
            if abs(x)==12 or abs(z)==12:
                yield 'mast',block(x-.35,x+.35,h,h+8,z-.35,z+.35)
                for s in (-1,1):
                    if abs(x+s*2)<14:
                        yield 'knee',brace(x,h+6,z,s*2,2)
                for k in range(4):
                    a,b = (.5+k*.36,.26) if k%2 else (.26,.5+k*.36)
                    yield 'bracket',block(x-a,x+a,h+8+k*.25,h+8.25+k*.25,z-b,z+b)
        yield 'joist',block(x-.26,x+.26,h-.68,h-.2,-13,13)
        yield 'beam',block(x-.24,x+.24,h+9,h+9.45,-13,13)
        for z in range(-12,13,3):
            yield 'strut',block(x-.16,x+.16,h+9.45,h+10+5*(1-abs(z)/15)**2+2*(x/15)**6,z-.16,z+.16)
    for z in (-12,12):
        yield 'lintel',block(-13,13,h+7.96,h+8.21,z-.2,z+.2)
    for j in range(104):
        z = j*.25-13
        yield 'board',block(-13,13,h-.2,h,z,z+.25)
    for x in (-7,0,7):
        for z in (-7,0,7):
            for role,m in drum(z*.05):
                yield role,m.apply_translation([x,h+2.6,z])
    for s in (-1,1):
        for j in range(80):
            u = j*.3-12
            yield 'rail',block(12*s-.06,12*s+.06,h,h+1.3,u,u+.08)
            if s==1:
                yield 'renji',block(u,u+.08,h,h+8,-12.08,-11.92)
        yield 'nuki',block(12*s-.1,12*s+.1,h+1.3,h+1.48,-12,12)
    for j in range(h*5):
        z = 13+j*.27
        yield 'tread',block(-3,3,h-.2*(j+1),h-.2*j,z,z+.28)
        for s in (-1,1):
            if j==h*5-1:
                continue
            yield 'string',block(s*2.6-.15,s*2.6+.15,max(0,h-.2*j-.6),h-.2*j-.2,z,z+.28)
    yield from canopy(15,15,h+10)
    for x in (-6,6):
        for z in (-6,6):
            yield 'lantern',block(x-.3,x+.3,h+12,h+17,z-.3,z+.3)
        yield 'lintel',block(x-.22,x+.22,h+17,h+17.32,-7,7)
        for z in range(-6,7,2):
            yield 'king',block(x-.16,x+.16,h+17.32,h+17+5*(1-abs(z)/9)**2+2*(x/10)**6,z-.16,z+.16)
    for j in range(-24,24):
        for s in (-1,1):
            yield 'cream',block(j*.25,j*.25+.21,h+12,h+17,6*s-.08,6*s+.08)
            yield 'red',block(6*s-.08,6*s+.08,h+12,h+17,j*.25,j*.25+.21)
    yield from canopy(10,9,h+17)


def members():
    for i in range(-3,4):
        for role,m in stage(3-abs(i)):
            yield role,m.apply_translation([31*i,0,14*abs(i)])
