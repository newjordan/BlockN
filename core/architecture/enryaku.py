"""Mountain root hall study, metres Y up. Gallery datum +3; earthen nave at zero."""
from math import cos, sin, pi
from .kigumi import block, wedged_bent, mitesaki, sori
from .hakama_shoro import rod
from .uto import bored


def lantern(x,z):
    # Shoulder below the rail; a transverse oak cotter seats directly on its top.
    stem = bored(-.13,.13,-4.34,.26,-.09,.09,0)
    yield 'pendant',stem.apply_translation([x,10.44,z])
    yield 'cotter',block(x-.04,x+.04,10.4,10.48,z-.47,z+.47)
    yield 'collar',block(x-.21,x+.21,9.85,10,z-.19,z+.19)
    for y,r in [(6,.61),(5,.54),(4.87,.32)]:
        yield 'gilt',rod([x,y,z],[x,y+.1,z],r)
    yield 'silk',rod([x,5.1,z],[x,6,z],.42)
    for i in range(8):
        u,v = x+.44*cos(i*pi/4),z+.44*sin(i*pi/4)
        yield 'bronze',rod([u,5.1,v],[u,6,v],.033)


def rank(z):
    for s in (-1,1):
        v = z+s*.19
        yield 'cheek',block(-18.3,18.3,10,10.4,v-.1,v+.1)
    start = -18.3
    for x in range(-16,17,2):
        yield 'rail',block(start,x-.13,10,10.4,z-.09,z+.09)
        yield from lantern(x,z)
        start = x+.13
    yield 'rail',block(start,18.3,10,10.4,z-.09,z+.09)
    for x in (-18,-9,9,18):
        yield 'pillar',rod([x,0,z],[x,10,z],.28)


def cloister(x):
    for i in range(3):
        z,y = -18-10*i,3+i
        yield 'ishi',block(x-2,x+2,-.5,y-.2,z-5,z+5)
        for j in range(40):
            a = z-5+j*.25
            yield 'board',block(x-2,x+2,y-.2,y,a,a+.25)
        for s in (-1,1):
            c = x+s*1.8
            for dz in (-4.8,0,4.8):
                yield 'hashira',block(c-.16,c+.16,y,y+4,z+dz-.16,z+dz+.16)
            yield 'sill',block(c-.2,c+.2,y+4,y+4.3,z-5,z+5)
            for j in range(40):
                a = z-5+j*.25
                tile = block(min(x,c+s),max(x,c+s),y+4,y+4.16,a,a+.25)
                tile.vertices[:,1] += 1.3*(1-abs(tile.vertices[:,0]-x)/2.8)
                yield 'kawara',tile
            for j in range(21):
                a = z-5+j*.49
                yield 'taruki',rod([x,y+5.19,a],[c+s,y+3.89,a],.11)
        yield 'ridge',block(x-.17,x+.17,y+5.3,y+5.72,z-5,z+5)
        if i<2:
            for k in range(5):
                yield 'tread',block(x-1.6,x+1.6,y,y+.2*(k+1),z-3.5-.3*(k+1),z-3.5-.3*k)


def members():
    yield 'earth',block(-25,25,-.5,0,-13,13)
    for s in (-1,1):
        for a,b,c,d in [(22*s-3,22*s+3,-13,13),(-19,19,11*s-2,11*s+2)]:
            yield 'ishi',block(a,b,0,2.8,c,d)
            yield 'board',block(a,b,2.8,3,c,d)
        yield from cloister(21*s)
        for x in range(-20,21,4):
            if x==0 and s<0:
                continue
            yield 'hashira',block(x-.26,x+.26,3,12,s*12-.26,s*12+.26)
            yield from mitesaki(x,12,12*s,s)
        for x in range(-22,23,4):
            if s<0 and abs(x) in (2,22):
                continue
            yield 'plaster',block(x-1.74,x+1.74,3,11.35,s*12-.1,s*12+.1)
            for i in range(15):
                u = x-1.54+.22*i
                yield 'renji',block(u-.05,u+.05,4,9,s*12+s*.16-.06,s*12+s*.16+.06)
        yield 'beam',block(-24,24,13.8,14.2,s*13.8-.2,s*13.8+.2)
    for k in range(15):
        z = -9+.32*k
        yield 'tread',block(-3,3,0,3-.2*k,z,z+.32)
        yield 'approach',block(-3,3,-.5,3-.2*k,-17.8+.32*(14-k),-17.48+.32*(14-k))
    for z in (-6,-2,2,6):
        yield from rank(z)
    for z in range(-12,13,4):
        yield from wedged_bent(24,z,3,12)
        for s in (-1,1):
            yield from mitesaki(24*s,12,z,1 if z>=0 else -1)
            if z<12:
                yield 'plaster',block(24*s-.1,24*s+.1,3,11.35,z+.2,z+3.8)
    for i in range(4):
        w = 7-.45*i
        yield 'gilt' if i%2 else 'altar',block(-w,w,.42*i,.42*(i+1),3+.2*i,5.5-.2*i)
    for x in range(-20,21,4):
        yield 'tie',block(x-.18,x+.18,13.8,14.2,-13.6,13.6)
        for z in range(-10,11,5):
            t = min(1,(16-abs(z))/15.8,(28-abs(x))/15.8)
            h = 13.52+10*(.48*t+.52*t*t)
            yield 'prop',block(x-.16,x+.16,14.2,h,z-.16,z+.16)
    yield from sori(28,16,15.8,10,13.7,rows=28)
    yield 'ridge',block(-12.4,12.4,23.7,24.35,-.32,.32)
