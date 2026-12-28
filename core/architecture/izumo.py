"""Conjectural high Izumo honden. Metres, Y up; approach from negative Z."""
import numpy as np
import trimesh
from .kigumi import block, solid, _U, _V, _W
from .sumiyoshi import fork

GRID = (-9, 0, 9)


def bundle(x, z):
    yield 'ishi', block(x-2.2,x+2.2,0,.8,z-2.2,z+2.2)
    # Three mutually tangent stems. Collar flats touch the outward generators.
    radius = .84
    orbit = radius*2/np.sqrt(3)
    for angle in np.arange(3)*2*np.pi/3:
        a,b = x+orbit*np.cos(angle), z+orbit*np.sin(angle)
        yield 'stem', trimesh.creation.cylinder(radius, sections=24,
                                               segment=[[a,.8,b],[a,22.4,b]])
    for y in (1,6,11,16,21):
        for j in range(24):
            t = (j+.5-_U)*np.pi/12
            r = (orbit+radius+.13*_W)/np.cos(np.pi/24)
            yield 'hoop', solid(np.column_stack((x+r*np.cos(t),y+.54*_V,z+r*np.sin(t))))
    yield 'capital', block(x-2,x+2,22.4,23.2,z-2,z+2)


def approach():
    # Continuous sloping carriage, level tread tops, matching pitched soffits.
    for i in range(120):
        z = -71.6+i*.48
        h = i*.2
        m = block(1.5,7.5,h-.22,h+.2,z,z+.48)
        m.vertices[:,1] += .2*(1-_V)*_W
        yield 'tread', m
        for x in (1.65,7.35):
            yield 'picket', block(x-.08,x+.08,h+.2,h+1.62,z+.16,z+.32)
        if i%10:
            continue
        for x in (1.9,4.5,7.1):
            m = block(x-.3,x+.3,h-.92,h-.22,z,z+4.8)
            m.vertices[:,1] += 2*_W
            yield 'string', m
        if i:
            yield 'cap', block(1,8,h-1.42,h-.92,z,z+.52)
            for x in (1.9,7.1):
                yield 'ishi', block(x-.7,x+.7,0,.32,z-.4,z+.92)
                yield 'pile', block(x-.4,x+.4,.32,h-1.42,z-.14,z+.66)
        for x in (1.65,7.35):
            for rise in (.7,1.54):
                m = block(x-.12,x+.12,h+rise,h+rise+.2,z,z+4.8)
                m.vertices[:,1] += 2*_W
                yield 'rail', m
    yield 'ishi', block(1,8,-1,0,-73,-69)


def rope():
    for x in (-2,11):
        yield 'gate', block(x-.6,x+.6,0,13,-58,-56.8)
    yield 'lintel', block(-4,13,13,14,-58.5,-56.3)
    for k in range(3):
        u = np.linspace(-1,1,181)
        phase = 8*np.pi*u+k*2*np.pi/3
        points = np.column_stack((4.5+6.5*u,10.7+1.5*u*u+.51*np.sin(phase),
                                  -58.45+.51*np.cos(phase)))
        for a,b in zip(points,points[1:]):
            yield ('straw','gold','hemp')[k], trimesh.creation.cylinder(.42,segment=[a,b],sections=10)
    for x in (1,4.5,8):
        for j in range(36):
            t = j*np.pi/18
            ends = [[x+r*np.cos(t),y,-58.45+r*np.sin(t)] for r,y in ((.14,10.8),(.83,8.5))]
            yield 'straw', trimesh.creation.cylinder(.082,segment=ends,sections=8)


def hall():
    for z in GRID:
        for x in GRID:
            yield from bundle(x,z)
            yield 'mast', block(x-.65,x+.65,24,34,z-.65,z+.65)
        yield 'tie', block(-11,11,34,34.8,z-.52,z+.52)
        for x in (-4.5,0,4.5):
            yield 'king', block(x-.38,x+.38,34.8,42-.8*abs(x),z-.38,z+.38)
    for x in (-10,-9,-8,-1,0,1,8,9,10):
        yield 'girder', block(x-.39,x+.39,23.2,23.8,-14,14)
    for j in range(100):
        z = -14+j*.28
        yield 'board', block(-13,13,23.8,24,z,z+.28)
        for s in (-1,1):
            x = 12.6*s
            yield 'picket', block(x-.09,x+.09,24,25.5,z,z+.16)
    for s in (-1,1):
        x = s*12.6
        yield 'rail', block(x-.17,x+.17,25.5,25.76,-14,14)
        for a,b in ([(-12.6,1.5),(7.5,12.6)] if s<0 else [(-12.6,12.6)]):
            yield 'rail', block(a,b,25.5,25.76,s*13.8-.17,s*13.8+.17)
            for x in np.arange(a,b,.32):
                yield 'picket', block(x-.08,x+.08,24,25.5,s*13.8-.08,s*13.8+.08)
        for j in range(90):
            x = -9+j*.2
            yield 'panel', block(9*s-.15,9*s+.15,24,34,x,x+.2)
            if s>0 or not 60<=j<75:
                yield 'panel', block(x,x+.2,24,34,9*s-.15,9*s+.15)
            yield 'gable', block(x,x+.2,34.8,42.8-.8*abs(x+.1),9*s-.15,9*s+.15)
        for y in (24,29,33.5):
            yield 'sill', block(s*9-.32,s*9+.32,y,y+.5,-9,9)
    for i in range(5):
        yield 'dais', block(-7+i*.2,-2-i*.2,24+i*.3,24.3+i*.3,2+i*.2,7-i*.2)


def roof():
    for x in (-9,-4.5,0,4.5,9):
        h = 42-.8*abs(x)
        yield 'purlin', block(x-.34,x+.34,h,h+.8,-16,16)
    for s in (-1,1):
        for j in range(112):
            z = (j-56)*.3
            for k in range(-1,36):
                a,b = (0,14.4) if k<0 else (.4*k,.4*(k+1))
                lo,hi = sorted((a*s,b*s))
                m = (block(lo,hi,42.8,43.3,z+.05,z+.25) if k<0 else
                     block(lo,hi,43.3,44,z,z+.3))
                m.vertices[:,1] -= .8*abs(m.vertices[:,0])
                yield 'taruki' if k<0 else ('bark','cedar','bark')[j%3], m
        for role,m in fork(0):
            yield role,m.apply_scale(2).apply_translation([0,17,17*s])
        yield 'barge', block(-6.4,6.4,39,39.8,s*16.8-.5,s*16.8+.5)
    yield 'ridge', block(-.7,.7,44,45,-17,17)
    for z in range(-12,13,4):
        for a,b in ((-4,-3.5),(-3.5,3.5),(3.5,4)):
            yield 'billet' if a==-3.5 else 'gold', trimesh.creation.cylinder(
                .58,segment=[[a,45.58,z],[b,45.58,z]],sections=16)


def members():
    yield from hall()
    yield from roof()
    yield from approach()
    yield from rope()
