"""Albaola-inspired Basque whaler hall: planked and in-frame sister ships, Y up."""
from itertools import product
from math import sin
import numpy as np
from .woolhall import block, cut_stock, brace


def cradle(slope=.22):
    """Opposed folding wedges slide along the slip between integral keel guides."""
    if not .1 <= slope <= .35:
        raise ValueError('wedge leaves stock')
    yield 'sleep',cut_stock([-.5,.5],[0,.5,1.72],[-3,-.7,-.44,.44,.7,3],
                            lambda i,j,k: not j or k in (1,3))
    for role,a,b in [('sole',.5,.9),('fold',.9,1.3)]:
        m = block(-.5,.5,a,b,-.44,.44)
        x,y,_ = m.vertices.T
        y[y==.9] += slope*x[y==.9]
        yield role,m


def shell(a,b,j,s,inner,outer):
    """Loft a strake or futtock between stations on a shared mould surface."""
    m = block(a,b,j,j+1,*sorted((s*inner,s*outer)))
    x,y,z = m.vertices.T
    t = y.copy()/24
    fullness = 1-(x/25)**2
    z += s*(.28+6*fullness*np.sin(2*t))
    y[:] = 2+8*t**1.65+3*t*(x/25)**4
    return m


def whaler(planked):
    yield 'keel',block(-25,25,1.3,2,-.44,.44)
    for x in range(-24,25,2):
        for role,m in cradle():
            yield role,m.apply_translation([x,0,0])
    for x in range(-25,25):
        yield 'floor',block(x,x+.22,2,2.18,-.28,.28)
        for s,j in product((-1,1),range(24)):
            yield 'rib',shell(x,x+.22,j,s,0,.25)
            if planked or j in (0,14,19,23):
                role = 'wale' if j in (0,14,19,23) else 'strake'
                for a,b in ((x,x+.22),(x+.22,x+1)):
                    yield role,shell(a,b,j,s,.25,.39)
    for x in (-25,25):
        yield 'stem',block(min(x,x*1.016),max(x,x*1.016),1.3,13,-.67,.67)
    for x in range(-24,25,2):
        m = block(x,x+.22,-.22,0,-1,1)
        u,v,w = m.vertices.T
        v += 2+8*.75**1.65+2.25*(u/25)**4
        w *= .28+6*(1-(u/25)**2)*sin(1.5)
        yield 'deckbeam',m


def nave():
    yield 'ishi',block(-34,34,-1,0,-12,12)
    for x in range(-32,33,4):
        yield 'tie',block(x-.28,x+.28,16,16.6,-11,11)
        yield 'king',block(x-.23,x+.23,16.6,26.6,-.24,.24)
        for s in (-1,1):
            z = 10*s
            yield 'oak',block(x-.34,x+.34,0,15.5,z-.34,z+.34)
            for d in (-1,1):
                if abs(x+d)<32:
                    yield 'knee',brace(x,12,z,d*1.85,3.5)
            for role,a,b,h in [('blade',0,11.8,26.6),('strut',0,5,16.6),('hammer',6,10,15.58)]:
                m = block(x-.21,x+.21,h,h+.42,*sorted((a*s,b*s)))
                m.vertices[:,1] += (1 if role=='strut' else -1)*(abs(m.vertices[:,2])-a)
                yield role,m
            yield 'queen',block(x-.18,x+.18,16.6,21.6,5*s-.18,5*s+.18)
    for s in (-1,1):
        z = s*10
        yield 'plate',block(-33,33,15.5,16,z-.34,z+.34)
        for i in range(160):
            x = i*.4-32
            if i%10 not in (0,9):
                yield 'board',block(x,x+.39,0,4,z-.12,z+.12)
                yield 'screen',block(x,x+.18,4,12,z-.12,z+.12)
        for i,j in product(range(132),range(30)):
            x = i*.5-33
            m = block(x,x+.5,27.02,27.16,*sorted((s*j*.4,s*(j+1)*.4)))
            m.vertices[:,1] -= abs(m.vertices[:,2])
            yield ('glass' if j in (6,7,8,9) else 'tile'),m
    yield 'ridge',block(-33,33,27.16,27.56,-.22,.22)


def members():
    yield 'sea',block(-50,-34,-2,-.6,-30,30)
    for z in (-12,12):
        for stream in (nave(),whaler(z<0)):
            for role,m in stream:
                yield role,m.apply_translation([0,0,z])
