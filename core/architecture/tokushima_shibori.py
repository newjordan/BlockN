"""Tokushima Shibori — imaginary indigo rite at the three guardian gates.
Metres, Y up. Ideal gravity hangers; cloth and bath are not simulated.
"""
import numpy as np
import trimesh
from .nandaimon import members as gate
from .woolhall import block
from .uto import bored
from .bonsho import rod

SITES = [(x,z) for z in (-17,-25,-33) for x in range(-42,43,14)]
H = 6.4


def bearing(w=.19):
    """Split standards capture square axle ends outside the round journal."""
    for a in (-.95,.45):
        m = bored(-.6,.6,.35-H,.65,a,a+.5,0)
        xy = m.vertices[:,:2]
        xy[np.isclose(abs(xy),.04)] *= w/.04
        yield 'standard',m
    for a in (-1.13,.43):
        yield 'square',block(-w,w,-w,w,a,a+.7)
    yield 'axle',rod([0,0,-.43],[0,0,.43],.29)
    m = trimesh.creation.annulus(.295,1,height=.8,sections=32)
    xy = m.vertices[:,:2]
    mask = np.linalg.norm(xy,axis=1)>.9
    xy[mask] *= np.array([3.6,.46])/np.max(abs(xy[mask]),axis=1)[:,None]
    yield 'rocker',m


def walking():
    yield list(bearing())[-1]
    for s in (-1,1):
        m = trimesh.creation.annulus(.084,1,height=.66,sections=32)
        xy = m.vertices[:,:2]
        mask = np.linalg.norm(xy,axis=1)>.9
        xy[mask] *= np.array([.4,.31])/np.max(abs(xy[mask]),axis=1)[:,None]
        yield 'socket',m.apply_translation([4*s,0,0])


def cloth(i,s):
    yield 'batten',rod([0,0,-2],[0,0,2],.08)
    for d in (-1,1):
        yield 'cord',rod([0,0,d*1.65],[0,-.56,d*1.65],.024)
    for j in range(24):
        for k in range(12):
            z = (k-6)*.3
            y = -.56-.16*j
            resist = (abs(2*k-11)+2*j+2*i*s)%16 in (1,3)
            yield ('rice' if resist else 'ai' if j>15 else 'sky'),block(-.026,.026,y-.16,y,z,z+.3)
    yield 'weight',rod([0,-4.46,-1.85],[0,-4.46,1.85],.06)


def groups():
    for i,(x,z) in enumerate(SITES):
        yield i,np.array([x,H,z]),walking()
        for s in (-1,1):
            yield i,np.array([x+4*s,H,z]),cloth(i,s)


def angle(t,i):
    return .39*np.sin(np.pi*t/2)*(-1)**i


def moving():
    for _,p,stream in groups():
        for r,m in stream:
            yield r,m.apply_translation(p)


def vat():
    yield 'bath',block(-1,1,0,1.45,-2.25,2.25)
    for s in (-1,1):
        for j in range(18):
            a = j*.25-2.25
            yield 'stave',block(s*1.07-.07,s*1.07+.07,0,1.65,a,a+.25)
        for j in range(8):
            a = j*.25-1
            yield 'stave',block(a,a+.25,0,1.65,s*2.32-.07,s*2.32+.07)
        for h in (.25,1.25):
            yield 'band',block(s*1.17-.03,s*1.17+.03,h,h+.11,-2.39,2.39)
            yield 'band',block(-1.2,1.2,h,h+.11,s*2.42-.03,s*2.42+.03)


def members():
    for x in (-36,0,36):
        for r,m in gate():
            yield r,m.apply_translation([x,0,0])
    yield 'gravel',block(-54,54,-.6,-.32,-39,11)
    for j in range(432):
        a = j/4-54
        yield 'deck',block(a,a+.25,-.32,0,-39,-10)
    for x,z in SITES:
        yield 'pad',block(x-1,x+1,0,.35,z-1.3,z+1.3)
        for r,m in list(bearing())[:-1]:
            yield r,m.apply_translation([x,H,z])
        for s in (-1,1):
            for r,m in vat():
                yield r,m.apply_translation([x+s*4,0,z])
    yield from moving()
