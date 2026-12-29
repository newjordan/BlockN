"""Sawah — interpretive West Sumatran rice assembly court, metres Y up."""
import numpy as np
from .istano import house, panel, roof, fork
from .kigumi import block, solid, _U, _V, _W
from .woolhall import cut_stock


def scissors(pin=.055):
    """Surian cross lap in diagonal coordinates; two offset diamond drifts.

    u and v run up the two legs. Trim the four bearing ends horizontally
    while retaining the projected widths of the inclined members.
    """
    if not 0 < pin < .09:
        raise ValueError('drift half width')
    g = [-.24,-.11-pin,-.11+pin,.11-pin,.11+pin,.24]
    long = [-5,*g,1.6]
    def rake(m):
        _,u,v = m.vertices.T.copy()
        m.vertices[:,1] = np.where(abs(u)>.25,u,np.where(abs(v)>.25,v,u+v))
        m.vertices[:,2] = v-u+np.where(abs(u)>.25,v,np.where(abs(v)>.25,-u,0))
        return m
    for side in (0,1):
        def keep(i,j,k):
            a,b = (k-1,j) if side else (j-1,k)
            return a not in range(5) or i==side and (a,b) not in ((1,1),(3,3))
        yield ('sun','rain')[side],rake(cut_stock([-.38,0,.38],g if side else long,
                                                  long if side else g,keep))
    for i in (1,3):
        yield 'drift',rake(cut_stock([-.62,-.38,0,.38,.62],g[i:i+2],g[i:i+2],lambda *_: True))


def ridge(x):
    return 27+15*(abs((x+36)%18-9)/9)**4


def assembly():
    yield from roof(32,10,15,12,4,overhang=4)
    for x in range(-32,33,4):
        for z in range(-10,11,4):
            yield 'ishi',block(x-.58,x+.58,0,.3,z-.58,z+.58)
            yield from fork(x,z,5)
            yield 'pillar',block(x-.23,x+.23,6,14.4,z-.23,z+.23)
            for y in (1,1.3,4,4.4,6,13,13.4):
                yield 'gilt',block(x-.29,x+.29,y,y+.13,z-.29,z+.29)
        yield 'bearer',block(x-.15,x+.15,5,5.52,-10.6,10.6)
        yield 'tie',block(x-.4,x+.4,14.4,15,-11.9,11.9)
        for role,m in scissors():
            yield role,m.apply_translation([x,20,0])
        yield 'bridge',block(x-.39,x+.39,21.6,22.18,-2.22,2.22)
        xx = x+.32*_U-.16
        chord = ridge(x)+abs(xx-x)*2*(ridge(x+np.sign(xx-x)*.5)-ridge(x))
        yield 'king',solid(np.column_stack((xx,22.18+(chord-.32-22.18)*_V,.3*_W-.15)))
    for z in range(-10,11):
        yield 'joist',block(-32.5,32.5,5.52,5.84,z-.13,z+.13)
    for j in range(-130,130):
        yield 'board',block(j/4,(j+1)/4,5.84,6,-10.5,10.5)
    for s in (-1,1):
        for x in range(-30,31,4):
            if s>0 or abs(x)>2:
                yield from panel(x,s*10,6,14.4,s)
            for j in range(6):
                yield 'mat',block(x-1.8,x+1.8,6,6.06,s*6+j*.6-1.8,s*6+j*.6-1.22)
        for z in range(-8,9,4):
            for role,m in panel(z,-s*32,6,14.4,-s):
                m.vertices = m.vertices @ np.array([[0,0,1],[0,1,0],[-1,0,0]])
                yield role,m
        for j in range(30):
            y,z = j*.2,-19.5+j*.3
            yield 'pale',block(s*3.5-.08,s*3.5+.08,y+.2,y+1.2,z,z+.14)
            yield 'rail',block(s*3.5-.1,s*3.5+.1,y+1.2,y+1.4,z,z+.3)
    for j in range(30):
        yield 'tread',block(-3.6,3.6,j*.2,j*.2+.2,-19.5+j*.3,-19.2+j*.3)


def members():
    yield from assembly()
    stock = list(house(True))
    for s in (-1,1):
        for x,z in ((44,0),(37,-19),(24,-33),(10,-40)):
            for role,m in stock:
                yield role,m.copy().apply_translation([s*x,0,z])
