"""Satawal — imagined Carolinian canoe-building shore, metres Y up.
Rectangular bundles represent packed coconut fibre, not individual strands.
"""
import numpy as np
from .garan import place, slope
from .kigumi import block
from .woolhall import cut_stock
from .stave import _round_stock as spar


def bent(w=.12):
    """Two independent closed stitches per post, reeved before raising."""
    if not .08 <= w <= .18:
        raise ValueError('insufficient fibre or web')
    z = [-.4,-.24,-.12,.12,.24,.4]
    stations = [-8,8]
    xs = [-9]+[x+d for x in stations for d in (-.46-w,-.46,.46,.46+w)]+[9]
    yield 'tie',cut_stock(xs,[6,6.6],z,lambda i,j,k:not(i%2 and k%2))
    for x in stations:
        yield 'trunk',cut_stock([x-.4,x+.4],[0,5.4-w,5.4,6],z,
                               lambda i,j,k:not(j==1 and k%2))
        for k in (1,3):
            yield 'sennit',cut_stock([x-.46-w,x-.46,x+.46,x+.46+w],
                [5.4-w,5.4,6.6,6.6+w],z[k:k+2],lambda i,j,l:i!=1 or j!=1)


def canoe():
    # Rising ends and flared strakes on both sides of an adzed dugout.
    for i in range(-40,40):
        def plank(a,b,h):
            m = block(a,b,h,h+.24,i*.5,i*.5+.5)
            x,y,z = m.vertices.T
            x *= (1-.96*(z/20)**2)*(1+.98*y)
            y += .56+2.4*(z/20)**4
            return m
        yield 'keel',plank(-.55,.55,0)
        for s in (-1,1):
            for j in range(1,7):
                yield ('ochre' if j==5 else 'breadfruit'),plank(s*.48-.07,s*.48+.07,j*.24)
    for z in range(-16,17,4):
        yield 'cradle',block(-2,2,0,.56+2.4*(z/20)**4,z-.15,z+.15)
        yield 'float',spar((5,.48,z-2),(5,.48,z+2),.48)
        if abs(z)<=12:
            y = 2.24+2.4*(z/20)**4
            yield 'boom',spar((-1.6,y+.12,z),(5,y+.12,z),.12)
            for s in (-1,1):
                yield 'stanchion',spar((5,.88,z+s*.55),(5,y+.12,z),.08)


def loft():
    yield from canoe()
    def roof(x,z):
        return 16-.95*abs(x)+.003*np.maximum(0,abs(z)-12)**2
    for z in range(-28,29,4):
        yield from place(bent(),0,z)
        yield 'king',block(-.25,.25,6.6,roof(.25,z)-.5,z-.25,z+.25)
        for s in (-1,1):
            yield 'brace',spar((s*6.8,6.6,z),(s*2,roof(2,z)-.5,z),.16)
            yield 'seat',slope_block(s,z,roof)
    for s in (-1,1):
        for z in range(-31,31):
            yield slope('plate',s*7.1-.18,s*7.1+.18,z,z+1,lambda x,t:roof(x,t)-.85,.35)
        for z in range(-30,31):
            yield slope('rafter',*sorted((0,s*12)),z-.1,z+.1,lambda x,t:roof(x,t)-.5,.5)
        for i in range(12):
            x = (i+.5)*s
            for z in range(-31,31):
                yield slope('batten',x-.09,x+.09,z,z+1,roof,.17)
        for i in range(36):
            for z in range(-31,31):
                yield slope(('straw','leaf','palm')[(i*i+z*7+i*z)%3],
                    *sorted((s*i/3,s*(i+1)/3)),z,z+1,lambda x,t:roof(x,t)+.17,.38-i*.004)
        for end in (-28,28):
            for i in range(40):
                x = s*(i+.5)*.19
                yield 'screen',block(x-.087,x+.087,6.6,roof(x,end)-.5,end-.38,end-.27)
            for i in range(8):
                x = s*(i+.5)*.86
                y = 8.9-.27*abs(x)
                for d in (-1,1):
                    yield 'chalk',spar((x-.43,y,end-.47),(x,y+d*.63,end-.47),.08)
                    yield 'ochre',spar((x,y+d*.63,end-.47),(x+.43,y,end-.47),.08)
    for z in range(-31,31):
        yield 'ridge',spar((0,roof(0,z)+.54,z),(0,roof(0,z+1)+.54,z+1),.32)


def slope_block(s,z,roof):
    m = block(s*7.1-.18,s*7.1+.18,6.6,7,z-.1,z+.1)
    for p in m.vertices:
        if p[1]>6.6:
            p[1] = roof(p[0],p[2])-.85
    return m


def members():
    yield 'lagoon',block(-69,69,-2,-.42,-70,-32)
    yield 'sand',block(-69,69,-2,0,-32,59)
    for i in (-1,0,1):
        yield from place(loft(),32*i,12*abs(i))
