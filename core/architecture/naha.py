"""Naha royal dock hall study. Two 32 m hulls on inclined launching ways."""
import numpy as np
from . import kuri
from .kigumi import block, solid, mitesaki, _U, _V, _W
from .renritsu import placed


def cradle():
    # Two mirrored pairs of folding wedges jack the fork against the keel.
    yield 'bearer',block(-2.6,2.6,.52,.88,-.32,.32)
    for s in (-1,1):
        x = .12+.88*_U
        seam = .94+.2*_U
        for role,y in [('heel',.88+(seam-.88)*_V),('drive',seam+(1.2-seam)*_V)]:
            yield role,solid(np.column_stack((x,y,.52*_W-.26))).apply_scale([s,1,1])
    from core.architectural_geometry import extrude_profile
    yield 'fork',extrude_profile([(-1,1.2),(1,1.2),(1,1.7),(.25,1.7),
                                  (.25,1.44),(-.25,1.44),(-.25,1.7),(-1,1.7)],.52)


def hull(finished):
    yield 'keel',block(-.25,.25,1.44,1.94,-16,16)
    # Shared station lines: ribs lie just inboard of the strakes. Narrow at both stems.
    for s in (-1,1):
        for i in range(-16,16):
            for j in range(12):
                t = (j+_V)/12
                for role,z,d in [('frame',i+.21*_W,-.18),('strake',i+_W,0)]:
                    if role=='strake' and not finished and 4<=j<11:
                        continue
                    flare = (1-(z/16)**4)*(2*t-t*t)
                    x = .25+d+.18*_U+3.48*flare
                    y = 1.94+t*(3.6+1.55*(z/16)**4)
                    stock = solid(np.column_stack((x,y,z)))
                    yield ('wale' if role=='strake' and j==11 else role),stock.apply_scale([s,1,1])
        yield 'stem',block(-.43,.43,1.44,7.4,s*16.12-.12,s*16.12+.12)
        for j in range(8):
            yield 'crest',block(-.24,.24,7.4+.19*j,7.59+.19*j,s*(16+.2*j)-.22,s*(16+.2*j)+.22)


def way(finished):
    for z in range(-35,18,2):
        yield 'sleeper',block(-3,3,0,.22,z-.2,z+.2)
    for x in (-2,2):
        yield 'runner',block(x-.21,x+.21,.22,.52,-35.2,17.2)
    for z in range(-15,16,2):
        yield from placed(cradle(),0,z)
    yield from hull(finished)


def gate(s):
    for i in range(96):
        x = -12+i*.25
        yield 'gable',block(x,x+.25,11.9,24.55-max(2,abs(x+.125)),s*18.33-.1,s*18.33+.1)
    for j in range(5):
        w = 12-2*j
        yield 'belt',block(-w,w,12+2*j,12.24+2*j,s*18.54-.11,s*18.54+.11)
    for x in range(-12,13,3):
        if x in (-12,0,12):
            yield 'jamb',block(x-.42,x+.42,0,9.6,s*18.94-.4,s*18.94+.4)
        yield from mitesaki(x,10.1,s*18.94,s)
    yield 'lintel',block(-13,13,9.6,10.1,s*18.94-.38,s*18.94+.38)
    for x in range(-12,13,3):
        a = x-.14+.28*_U
        b = 18.45+3.4*_W
        top = 14.1-2.05*_W+.79*(a/15)**8
        yield "outrigger",solid(np.column_stack((a,11.9+(top-11.9)*_V,b))).apply_scale([1,1,s])
    for j in range(120):
        x = -15+j*.25+.25*_U
        z = 18.45+3.4*_W
        y = 14.1-2.05*_W+.79*(x/15)**8
        yield 'canopy',solid(np.column_stack((x,y+.17*_V,z))).apply_scale([1,1,s])


def members():
    yield 'sea',block(-24,24,-3,-1.55,-39,-18)
    for x in (-6,6):
        for role,m in placed(way(x<0),x,0):
            m.vertices[:,1] += .06*m.vertices[:,2]
            yield role,m
        for z in range(-35,18,2):
            for a in (x-2,x+2):
                pile = block(a-.28,a+.28,-3,0,z-.2,z+.2)
                pile.vertices[:,1] += .06*pile.vertices[:,2]*_V
                yield 'pile',pile
    for s in (-1,1):
        yield 'ishi',block(s*12-2.8,s*12+2.8,-3,0,-20,20)
        yield from gate(s)
        for j in range(12):
            z = -18+3*j
            for k in range(15):
                a = z+.21+.17*k
                yield 'renji',block(s*12-.08,s*12+.08,1,11.35,a,a+.07)
            for y in (0,4,8):
                yield 'sill',block(s*12-.2,s*12+.2,y,y+.32,z+.2,z+2.8)
    yield 'ishi',block(-2,2,-3,0,-20,20)
    for z in range(-18,19,3):
        for role,m in kuri.bent(z):
            m.vertices[:,1] += 4*(m.vertices[:,1]>1)
            yield role,m
    for role,m in kuri.roof():
        yield role,m.apply_translation([0,4,0])
