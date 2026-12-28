"""Mino washi exchange: five stepped drying houses. Invented lift-and-tip deckles, Y up."""
import numpy as np
import trimesh
from .garan import place, slope
from .kigumi import block, wedged_bent, tokyo
from .stave import _round_stock


def deckle(lift=0, tilt=0):
    if not 0 <= lift <= .75 or not abs(tilt) <= .6:
        raise ValueError('outside fork travel')
    axis = .8+lift
    turn = trimesh.transformations.rotation_matrix(tilt,[1,0,0])

    def tip(m):
        return m.apply_transform(turn).apply_translation([0,axis,0])

    for s in (-1,1):
        x = s*1.5
        yield 'heel',block(x-.13,x+.13,0,.7,-.29,.29)
        for t in (-1,1):
            yield 'prong',block(x-.13,x+.13,.7,1.65,*sorted((t*.105,t*.29)))
        yield 'bridge',block(x-.13,x+.13,1.65,1.76,-.29,.29)
        yield 'trunnion',tip(_round_stock((s*1.32,0,0),(s*1.68,0,0),.1))
        yield 'button',tip(_round_stock((s*1.68,0,0),(s*1.76,0,0),.18))
        yield 'stile',tip(block(*sorted((s*1.16,s*1.32)),-.12,.12,-.93,.93))
        yield 'rail',tip(block(-1.16,1.16,-.09,.09,*sorted((s*.81,s*.93))))
    for j in range(54):
        z = -.81+j*.03
        yield 'reed',tip(block(-1.16,1.16,-.02,.02,z,z+.026))
    yield 'sheet',tip(block(-1.16,1.16,.02,.03,-.81,.806))


def roof(h):
    def pitch(x,z):
        return h+3.5-.5*np.abs(x)
    for z in range(-32,33,4):
        for s in (-1,1):
            yield from tokyo(5*s,h,z,-np.sign(z))
        yield 'king',block(-.2,.2,h-.39,h+3.2,z-.18,z+.18)
    for s in (-1,1):
        for role,a,b,y in [('keta',4.78,5.22,h+.64),('ridge',0,.2,h+3.2)]:
            m = block(*sorted((s*a,s*b)),y,h+3.5,-33.9,33.9)
            x,v,z = m.vertices.T
            v[v>y] = pitch(x[v>y],0)
            yield role,m
        for j in range(136):
            z = -34+j*.5
            yield slope('taruki',*sorted((0,s*6.8)),z+.16,z+.34,pitch,.2)
            for k in range(17):
                yield slope('kawara',*sorted((s*k*.4,s*(k+1)*.4)),z,z+.5,
                            lambda x,z:pitch(x,z)+.2,.13)
            yield slope('cap',*sorted((0,.24*s)),z,z+.5,lambda x,z:pitch(x,z)+.33,.35)
    for z in (-32,32):
        for j in range(1,20):
            for s in (-1,1):
                x = j*s*.24
                yield 'gable',block(x-.08,x+.08,h-.39,h+3.2-.5*abs(x),z-.08,z+.08)


def house(levels):
    for i in range(levels):
        y = 6*i
        h = y+6+(.39 if i<levels-1 else 0)
        for z in range(-32,33,4):
            yield from wedged_bent(5,z,y if not i else y+.39,h)
        if i:
            for j in range(32):
                yield 'floor',block(-4.8+.3*j,-4.5+.3*j,y,y+.18,-32.25,32.25)
            for x in (-4,-2,2,4):
                for z in range(-30,31,4):
                    for t in (-1,1):
                        yield 'rack',block(x-.08,x+.08,y+.18,y+4.6,z+t*1.6-.08,z+t*1.6+.08)
                    for k in range(3):
                        b = y+1.5+1.46*k
                        yield 'rod',block(x-.06,x+.06,b,b+.1,z-1.52,z+1.52)
                        for j in range(4):
                            a = z-1.46+.74*j
                            yield 'paper',block(x-.012,x+.012,b-1.18,b,a,a+.69)
            x = -2 if i==1 else 2
            for j in range(30):
                top = y+.18-(29-j)*(.206 if i==1 else .2)
                yield 'tread',block(x-1,x+1,0,top,-41.25+j*.3,-40.95+j*.3)
            if i==2:
                yield 'landing',block(-3,1,6,6.18,-43.25,-41.25)
                yield 'landing',block(-1,1,6,6.18,-41.25,-32.25)
                yield 'landing',block(1,3,6,6.18,-43.25,-41.25)
                for a in (-2,2):
                    yield 'leg',block(a-.2,a+.2,0,6,-42.4,-42)
        else:
            for z in range(-30,31,4):
                for x in (-2.4,2.4):
                    p = (1+np.sin(x+z))/2
                    yield from place(deckle(.75*p,.6*p),x,z)
    yield from roof(h)


def members():
    yield 'ishi',block(-35,35,-1,-.2,-44,34)
    for j in range(312):
        yield 'board',block(-35,35,-.2,0,-44+j/4,-43.75+j/4)
    for i in range(-2,3):
        yield from place(house(3-abs(i)),14*i,0)
