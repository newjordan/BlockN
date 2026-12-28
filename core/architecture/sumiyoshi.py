"""Sumiyoshi-inspired four honden, straight bark pitches and drum bridge. Y up."""
import numpy as np
import trimesh
from .kigumi import block, wedged_bent, solid, _U, _V, _W


def fork(z):
    # Horizontal shoulders clear the entire crossing diamond; opposing cheeks.
    for s in (-1, 1):
        for lo,hi,a,b in [(-2.8,-.32,-.24,.24),(-.32,.32,min(0,s*.24),max(0,s*.24)),
                          (.32,2,-.24,.24),(2,2.35,-.24,.24)]:
            h = lo+(hi-lo)*_V
            yield 'gold' if lo==2 else 'chigi', solid(np.column_stack((
                s*h+.64*(_U-.5),14+h,z+a+(b-a)*_W)))


def honden():
    for z in range(-8,9,4):
        yield from wedged_bent(5,z,.4,8.4)
        yield 'bearer', block(-5.6,5.6,1.42,1.86,z-.18,z+.18)
        yield 'tie', block(-5.5,5.5,8.4,8.68,z-.18,z+.18)
        yield 'king', block(-.22,.22,8.68,12.28,z-.2,z+.2)
        for s in (-1,1):
            x = s*5
            yield 'ishi', block(x-.5,x+.5,0,.4,z-.5,z+.5)
            yield 'strut', block(s*2.5-.16,s*2.5+.16,8.68,10.28,z-.16,z+.16)
    for x in (-5,-2.5,0,2.5,5):
        y = 13-.8*abs(x)
        yield 'purlin', block(x-.17,x+.17,y-.72,y-.32,-10,10)
    for j in range(42):
        x = (j-20.5)*.28
        yield 'board', block(x-.14,x+.14,1.86,2,-9,9)
    for i in range(10):
        yield 'tread', block(-2,2,0,.2*(i+1),-13+i*.4,-12.6+i*.4)
    for s in (-1,1):
        for j in range(64):
            z = (j-31.5)*.25
            yield 'plaster', block(s*5-.08,s*5+.08,2,8.4,z-.125,z+.125)
        for h in (2,4.8,7.1,8.17):
            yield 'sill', block(s*5-.15,s*5+.15,h,h+.22,-8,8)
        for z in (-8,0,8):
            for j in range(20):
                x = s*(j+.5)*.25
                if j>=6 or z==8:
                    yield 'panel', block(x-.125,x+.125,2,7.1,z-.09,z+.09)
                yield 'gable', block(x-.125,x+.125,7.1,12.68-.8*abs(x),z-.09,z+.09)
            for x in (-1.62,1.62):
                yield 'jamb', block(x-.12,x+.12,2,7.1,z+s*.13-.04,z+s*.13+.04)
        # Split bark courses on continuous common rafters.
        for j in range(48):
            z = (j-23.5)*.44
            a,b = sorted((0,7*s))
            r = block(a,b,12.68,13,z-.09,z+.09)
            r.vertices[:,1] -= .8*abs(r.vertices[:,0])
            yield 'taruki', r
            for k in range(20):
                a,b = sorted((s*k*.35,s*(k+1)*.35))
                m = block(a,b,13,13.46,z-.22,z+.22)
                m.vertices[:,1] -= .8*abs(m.vertices[:,0])
                yield ('bark','cypress','bark')[j%3], m
        yield from fork(s*10.8)
        yield 'barge', block(-3.25,3.25,11,11.4,s*10.56-.48,s*10.56+.48)
    yield "spine", block(-.14,.14,12.68,13.46,-10.56,10.56)
    yield 'ridge', block(-.48,.48,13.46,14,-10.56,10.56)
    for z in range(-9,10,2):
        for a,b in [(-2,-1.74),(-1.74,1.74),(1.74,2)]:
            yield 'billet' if a==-1.74 else 'gold', trimesh.creation.cylinder(
                radius=.32,segment=[[a,14.32,z],[b,14.32,z]],sections=16)
    for i in range(5):
        yield 'dais', block(-3+i*.18,3-i*.18,2+i*.25,2.25+i*.25,3+i*.18,7-i*.18)


def bridge():
    for i in range(-30,30):
        z = -30+i*.4
        h = 5-((i+_W)/15)**2
        for x in (-2,0,2):
            yield 'arch', solid(np.column_stack((x+.44*(_U-.5),h-.84+.72*_V,z+.4*_W)))
            if x:
                yield 'rail', solid(np.column_stack((x+.18*(_U-.5),h+1.1+.18*_V,z+.4*_W)))
                if i%3==0:
                    top = 5-(i/15)**2
                    yield 'baluster', block(x-.12,x+.12,top-.6,top+1.4,z-.12,z+.12)
        yield 'tread', block(-2.3,2.3,h.min()-.12,h.max(),z,z+.4)
    for i in range(-30,31,10):
        z = -30+i*.4
        top = 5-(i/15)**2-.84
        yield 'cap', block(-2.5,2.5,top-.42,top,z-.22,z+.22)
        for x in (-2,0,2):
            yield 'pile', block(x-.22,x+.22,-2,top-.42,z-.22,z+.22)


def members():
    yield 'water', block(-26,43,-1.8,-1.65,-42,-18)
    for a,b in [(-50,-42),(-18,68)]:
        yield 'court', block(-26,43,-2,0,a,b)
        for j in range(5):
            z = -44+j*.4 if a==-50 else -16.4-j*.4
            yield 'approach', block(-2.3,2.3,0,.2*(j+1),z,z+.4)
    yield from bridge()
    for x,z in [(0,0),(0,25),(0,50),(19,0)]:
        for role,m in honden():
            yield role,m.apply_translation([x,0,z])
