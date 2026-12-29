"""Tallinn Laul — speculative Estonian festival fan. Metres, Y up.
Seven choirs face the centre of a common circular forestage.
"""
from math import sin, cos
import numpy as np
from .akita import rod
from .kigumi import block
from .woolhall import cut_stock, brace


def splice():
    """Two downturned teeth seated behind matching shoulders; transverse keys."""
    xs = [-2,-1.5,-1,-.78,-.52,-.2,.2,.52,.78,1,1.5,2]
    ys = [-.8,-.32,-.14,.14,.32,.8]
    for role in ('west','east'):
        def keep(i,j,k):
            if i in (3,7) and j==2:
                return False
            shoulder = (0,4,4,2,1,1,4,2,1,1,5)[i]
            return (j>=shoulder)==(role=='west')
        yield role,cut_stock(xs,ys,[-.38,.38],keep)
    for s in (-1,1):
        yield 'key',block(.65*s-.13,.65*s+.13,-.14,.14,-.61,.61)


def level(i,z):
    return 44-4*abs(i)-.39*z


def bend(m,i):
    x,y,z = m.vertices.T
    y += level(i,z)-.126*np.maximum(abs(x)-2,0)**2
    return m


def arch(i,z):
    for role,m in splice():
        yield role,bend(m.apply_translation((0,0,z)),i)
    for s in (-1,1):
        for j in range(20):
            x = 2+.5*j
            m = block(x,x+.5,-.8,.8,z-.38,z+.38)
            yield 'rib',bend(m.apply_scale((s,1,1)),i)
        x = s*11.75
        yield 'pad',block(x-.72,x+.72,0,.6,z-.72,z+.72)
        m = block(11.5,12,0,1,z-.38,z+.38)
        a,b,c = m.vertices.T
        top = b>0
        b[top] = level(i,c[top])-.126*(a[top]-2)**2-.8
        b[~top] = .6
        yield 'mast',m.apply_scale((s,1,1))
        for j in range(4):
            u = 6+j
            yield 'strut',brace(x,6+j,z,s*u-x,level(i,z)-.126*(u-2)**2-.8-6-j)


def shell(i):
    for z in range(1,32,3):
        yield from arch(i,z)
    for j in range(-25,25):
        x = j*.5
        for z in range(32):
            h = abs(j+.5)
            role = ('blue','ink','snow')[int(h+abs(z%12-6))%12//4]
            yield role,bend(block(x,x+.5,1.12,1.32,z,z+1),i)
        if j%2==0:
            yield 'purlin',bend(block(x,x+.32,.8,1.12,0,32),i)
        yield 'gold',bend(block(x,x+.5,-.95,1.32,-.18,0),i)
        for d in range(4):
            a = x+d*.125
            m = block(a,a+.123,0,1,31.8,32)
            u,v,w = m.vertices.T
            mask = v>0
            v[mask] = level(i,w[mask])-.126*np.maximum(abs(u[mask])-2,0)**2+.8
            yield 'reed' if d%2 else 'board',m
    # Hanging graduated chime rank behind the gilt lip.
    for j in range(-23,24):
        x = j*.46
        y = level(i,1)-.126*max(abs(x)-2,0)**2-.8
        yield 'chain',rod((x,y-1,1),(x,y,1),.04)
        yield 'bell',rod((x,y-4-2*cos(j*.54),1),(x,y-1,1),.16)
    for j in range(100):
        x = j*.24-12
        yield 'deck',block(x,x+.24,0,.38,0,32)
    for row in range(24):
        z,y = 6+row,.38+.32*(row+1)
        yield 'riser',block(-11,11,.38,y,z,z+1)
        for s in (-1,1):
            yield 'tread',block(s*10.5-.5,s*10.5+.5,y,y+.16,z+.5,z+1)
            for k in range(14):
                x = s*(1.35+.62*k)
                yield 'seat',block(x-.3,x+.3,y+.38,y+.49,z+.29,z+.83)
                yield 'leg',block(x-.18,x+.18,y,y+.38,z+.4,z+.68)
                yield ('blue','ink','snow')[row//8],block(x-.3,x+.3,y+.49,y+1,z+.76,z+.83)
    yield 'dais',block(-2,2,.38,1,2,5)
    yield 'stand',rod((0,1,4),(0,2.2,4),.09)
    yield 'score',block(-.64,.64,2.2,2.26,3.7,4.3)
    for s in (-1,1):
        x = s*12.1
        for z in range(1,31,3):
            for j in range(12):
                a = z+j/4
                yield 'baluster',block(x-.1,x+.1,.38,3+.26*a,a,a+.12)
            yield 'rail',block(x-.19,x+.19,2.8+.26*z,3.2+.26*z,z,z+3)
        yield 'pole',rod((x,0,.4),(x,level(i,0)+4,.4),.14)
        for j,role in enumerate(('blue','ink','snow')):
            y = level(i,0)+4-j
            yield role,block(x-.04,x+.04,y-1,y,.4,5)


def members():
    for i in range(-3,4):
        t = i*.36
        for role,m in shell(i):
            x,_,z = m.vertices.T
            x[:],z[:] = x*cos(t)+(72+z)*sin(t),(72+z)*cos(t)-x*sin(t)-72
            yield role,m
        for j in range(60):
            m = block(t-.18+j*.006,t-.18+(j+1)*.006,0,.38,54,72)
            a,_,r = m.vertices.T
            a[:],r[:] = r*np.sin(a),r*np.cos(a)-72
            yield 'apron',m
