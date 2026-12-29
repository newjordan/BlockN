"""Tanah Datar assembly green. Speculative bifurcating gonjong, metres Y up."""
import numpy as np
from .istano import house, panel
from .kigumi import block, solid, _U, _V, _W
from .woolhall import cut_stock


def scissors(b, rise, key=.13):
    """Cut in crossed coordinates u=z-ky, v=z+ky, then plumb the feet and heads."""
    a = [-2*b,-.4,-key,key,.4,2*b]
    def dress(m):
        x,u,v = m.vertices.T.copy()
        y = (v-u)*rise/(4*b)
        z = (u+v)/2
        for axis,other,s in [(u,v,-1),(v,u,1)]:
            end = abs(axis)==2*b
            y[end] = s*np.sign(axis[end])*rise/2
            z[end] = axis[end]/2+other[end]
        # u,v -> y,z reverses orientation.
        m.vertices = np.column_stack((x,y+rise/2,z))
        m.invert()
        return m
    for side,role in enumerate(('meranti','surian')):
        def retain(i,j,k):
            width,length = (j,k) if not side else (k,j)
            return 1<=width<=3 and (length in (0,4) or i==side and (j,k)!=(2,2))
        yield role,dress(cut_stock([-.4,0,.4],a,a,retain))
    yield 'tusk',dress(block(-.85,.85,-key,key,-key,key))


def profile(x):
    # Level one-metre bearing tables at four-metre centres.
    c = 4*np.round(x/4)
    t = abs(c+np.sign(x-c)*np.maximum(abs(x-c)-.5,0)*4/3)/36
    return 1.25+5*t**3, 9+23*t**6


def roof():
    for i in range(-72,72):
        x = .5*(i+_U)
        b,h = profile(x)
        for s in (-1,1):
            def point(j):
                if j<6:
                    return (b-.4)*j/6, h*(1-.39*(b/6.25)*(1-j/6))
                if j==6:
                    return b-.4,h
                t = (j-7)/24
                return b+.4+(13.6-b)*t, .4+(h-.4)*(1-t)**1.85
            for j in range(31):
                w = _W if s>0 else 1-_W
                z,y = [l+(r-l)*w for l,r in zip(point(j),point(j+1))]
                def strip(lo,hi):
                    return solid(np.column_stack((x,14+y+lo+(hi-lo)*_V,s*z)))
                yield ('ijuk','ink','ijuk','charcoal')[i%4],strip(0,.16)
                if j==6:
                    yield 'ridge',strip(-.4,0)
                    yield 'gilt',strip(.16,.42)
                elif i%2==0 or i==71:
                    yield 'rib',strip(-.4,0)
                if i in (-72,71):
                    yield 'gilt',strip(-.56,-.4)
    for s in (-1,1):
        for d in (-1,1):
            r = .39-.37*_V
            yield 'tip',solid(np.column_stack((s*(35.75+.9*_V)+r*(2*_U-1),
                46.42+3*_V,d*6.25+r*(2*_W-1))))


def members():
    yield from roof()
    for x in range(-32,33,4):
        for z in range(-12,13,4):
            yield 'ishi',block(x-.63,x+.63,0,.5,z-.63,z+.63)
            yield 'stilt',block(x-.36,x+.36,.5,4.2,z-.36,z+.36)
            yield 'pillar',block(x-.29,x+.29,5,13.2,z-.29,z+.29)
            for h in (1,3.6,5,12,12.75):
                yield 'gilt',block(x-.4,x+.4,h,h+.14,z-.4,z+.4)
        yield 'bearer',block(x-.37,x+.37,4.2,4.8,-12.6,12.6)
        yield 'tie',block(x-.45,x+.45,13.2,14,-14,14)
        b,h = profile(x)
        for role,m in scissors(b,h-.4):
            yield role,m.apply_translation([x,14,0])
    for j in range(-50,50):
        yield 'board',block(-32.5,32.5,4.8,5,j/4,(j+1)/4)
    for s in (-1,1):
        for x in range(-30,31,4):
            if s>0 or abs(x)!=2:
                yield from panel(x,12*s,5,13.2,s)
        for z in range(-10,11,4):
            for role,m in panel(z,-32*s,5,13.2,-s):
                m.vertices = m.vertices @ [[0,0,1],[0,1,0],[-1,0,0]]
                yield role,m
        for j in range(25):
            yield 'tread',block(2*s-1.68,2*s+1.68,4.8-j*.2,5-j*.2,-12.82-j*.32,-12.5-j*.32)
        for x in (17,31):
            for role,m in house(True):
                yield role,m.apply_translation([x*s,0,-29])
