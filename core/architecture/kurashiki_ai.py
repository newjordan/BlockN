"""Kurashiki Ai: speculative indigo guild basilicas. Y up, metres.
Tangent lift lines model paid-out length, not individual windings.
"""
from math import pi, cos, sin
import trimesh
from .garan import place, slope
from .woolhall import block, cut_stock

STATIONS = [(x,z) for x in (-24,0,24) for z in range(-32,33,8)]


def portal(t=.12):
    """Shouldered header, transverse tapered locks bearing on outer cheeks."""
    xs = [-5.6,-4.9,-4.5,-3.5,3.5,4.5,4.9,5.6]
    tie = cut_stock(xs,[17,17.25,17.75,18],[-.3,.3],
                    lambda i,j,k: not (j==1 and i in (1,5)))
    for s in (-1,1):
        x = 4*s
        yield 'pillar',cut_stock([x-.5,x+.5],[.5,14.8,15.2,17,18,20],
                                 [-.5,-.3,-.2,.2,.3,.5],
                                 lambda i,j,k:not (j==1 and k==2 or j==3 and 1<=k<=3))
        a,b = sorted([s*4.5,s*4.9])
        key = block(a,b,17.25,17.75,-.95,.95)
        for m in tie,key:
            u,v,w = m.vertices.T
            mask = u==4.9*s
            u[mask] -= s*t*w[mask]
        yield 'kusabi',key
    yield 'nuki',tie


def textile():
    yield 'batten',block(-2.8,2.8,6.8,7,.42,.58)
    for i in range(20):
        for j in range(24):
            x,y = (i-10)*.24,1.04+j*.24
            d = abs(i%10-4.5)+abs(j%12-5.5)
            role = 'plaster' if d in (2,5) else ('sky' if d<5 else 'ai')
            yield role,block(x,x+.24,y,y+.24,.48,.52)


def spindle():
    for r,a,b,role in [(.5,-3,3,'drum'),(.18,-4.8,-3,'shaft'),(.18,3,4.8,'shaft')]:
        yield role,trimesh.creation.cylinder(r,sections=48,segment=[[a,15,0],[b,15,0]])
    for i in range(8):
        a = i*pi/4
        yield 'gold',trimesh.creation.cylinder(.055,sections=10,segment=[
            [4.7,15+r*cos(a),r*sin(a)] for r in (.18,.76)])


def station():
    yield from portal()
    for s in (-1,1):
        x = s*4
        yield 'ishi',block(x-.8,x+.8,0,.5,-.8,.8)
        yield 'masu',block(x-.7,x+.7,20,20.5,-.7,.7)
        yield 'hijiki',block(x-1.6,x+1.6,20.5,21,-.48,.48)
        yield 'keta',block(x-.5,x+.5,21,21.6,-4,4)
        yield 'vat',block(s*3-.1,s*3+.1,0,3,-1.5,2.5)
        yield 'vat',block(-2.9,2.9,0,3,.5+1.9*s-.1,.5+1.9*s+.1)
        # Open slit through dye surface for the descending textile.
        yield 'ai',block(-2.9,2.9,2.6,2.7,.5+.94*s-.84,.5+.94*s+.84)
        for y in (.4,2.35,2.7):
            yield 'gold',block(-3.1,3.1,y,y+.09,.5+2.04*s-.04,.5+2.04*s+.04)
        for z in range(16):
            u = z*.5-4
            yield 'board',block(x-1,x+1,0,.15,u,u+.49)
        yield 'outer',block(s*8-.36,s*8+.36,0,15,-.36,.36)
        yield 'red',block(s*8-.46,s*8+.46,15,15.28,-4,4)
        for j in range(24):
            z = j/3-4
            yield 'renji',block(s*8-.09,s*8+.09,7,15,z,z+.12)
        yield 'red',block(s*8-.2,s*8+.2,6.7,7,-4,4)
    yield 'red',block(-5,5,21.6,22.2,-.4,.4)
    yield 'king',block(-.36,.36,22.2,27.5,-.36,.36)
    for x in (-3,3):
        yield "masu",block(x-.45,x+.45,22.2,23.35,-.45,.45)
        yield "keta",block(x-.28,x+.28,23.35,24.12,-4,4)
    yield 'keta',block(-.45,.45,27.5,28,-4,4)


def roof():
    for s in (-1,1):
        for upper in (False,True):
            start = 0 if upper else 4.5
            def height(x,z):
                return (28-abs(x)*1.2 if upper else 18.9-abs(x)*.42)+.045*(abs(z)-32).clip(0)**2
            for j in range(152):
                z = j*.5-38
                for i in range(14):
                    a,b = sorted((s*(start+i*.5),s*(start+i*.5+.5)))
                    yield slope('kawara',a,b,z,z+.49,height,.18)
                    if j%2==0:
                        role,m = slope('taruki',a,b,z,z+.2,height,.26)
                        yield role,m.apply_translation([0,-.26,0])
                if j%2==0:
                    x = s*(start+7)
                    yield slope('fascia',x-.1,x+.1,z,z+1,height,.42)
    for s in (-1,1):
        for i in range(-19,20):
            x = i*.24
            yield "plaster",block(x-.114,x+.114,22,27.65-abs(x)*1.2,s*32-.52,s*32-.41)
        yield "red",block(-5,5,21.5,22,s*32-.53,s*32-.4)
    yield 'ridge',block(-.3,.3,28,28.7,-38,38)


def members():
    yield 'ishi',block(-37,37,-.7,0,-40,40)
    for x in (-24,0,24):
        yield from place(roof(),x,0)
    for x,z in STATIONS:
        yield from place(station(),x,z)
    for x,z in STATIONS:
        yield from place(spindle(),x,z)
        for u in (-2.6,2.6):
            yield 'line',block(x+u-.04,x+u+.04,7,15,z+.46,z+.54)
        yield from place(textile(),x,z)
