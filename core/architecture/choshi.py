"""Chōshi-inspired shōyu terraces. Conjectural tapered kioke, metres Y up."""
from math import tau
import numpy as np
import trimesh
from .kigumi import block, solid, _U, _V, _W
from .mino import lantern


N = 32
BANDS = (.12, .53, 1.9, 3.45)


def radius(y):
    return 2.2-.08*y


def hoop(level, lift=0):
    """Bamboo band sprung open for final 50 mm of drive; not a stress model."""
    if not 0 <= lift <= .25:
        raise ValueError('outside seating stroke')
    m = trimesh.creation.annulus(r_min=1, r_max=1.07, height=.14, sections=N)
    p = m.vertices[:, :2]
    y = level+lift+m.vertices[:, 2]
    r = np.linalg.norm(p, axis=1)
    p *= ((radius(level+m.vertices[:, 2])-.004+max(0,.004-.08*lift)+r-1)/r)[:, None]
    m.vertices[:] = np.column_stack((p[:,0], y, -p[:,1]))
    return m


def vat():
    # The floor projects 90 mm into a croze cut on every bevelled stave.
    for i in range(N):
        a = tau*(i+_W)/N
        for low, high, inner in ((0,.24,1.92),(.24,.4,2.01),(.4,3.8,1.92)):
            y = low+(high-low)*_V
            bore = inner-.08*y
            r = bore+_U*(radius(y)-bore)
            yield ('cedar' if i%2 else 'stave'), solid(np.column_stack((r*np.cos(a),y,r*np.sin(a))))
    for role, low, high, inner in [('head',.24,.4,2.01),('moromi',.4,3.15,1.92)]:
        disk = trimesh.creation.cylinder(radius=1,height=high-low,sections=N)
        p = disk.vertices
        y = p[:,2]+(low+high)/2
        r = inner-.08*y
        p[:] = np.column_stack((p[:,0]*r,y,-p[:,1]*r))
        yield role,disk
    for level in BANDS:
        yield 'hoop',hoop(level)


def brewhouse():
    for j in range(-68,68):
        yield 'board',block(-17,17,-.22,0,j/4,(j+1)/4)
    yield from lantern(16,0,True)
    stock = list(vat())
    for x in (-12,-5,5,12):
        for z in (-12,-5,5,12):
            for role,m in stock:
                yield role,m.copy().apply_translation([x,0,z])
    # High mixing walks between pairs of vats, approached from the central aisle.
    for s in (-1,1):
        for j in range(8):
            a = s*(7.625+j*.25)
            yield 'walk',block(a-.125,a+.125,2.65,2.8,-15,15)
        for z in (-14,-8,-2,2,8,14):
            for x in (s*7.8,s*9.2):
                yield 'prop',block(x-.12,x+.12,0,2.45,z-.12,z+.12)
            yield 'joist',block(*sorted((s*7.5,s*9.5)),2.45,2.65,z-.12,z+.12)
        for i in range(14):
            a = s*(3.45+.3*i)
            yield 'tread',block(a-.15,a+.15,.2*i,.2*(i+1),-1,1)


def members():
    for x,y,z in [(-21,0,-20),(21,0,-20),(0,6,22)]:
        yield 'ishi',block(x-17,x+17,-1,y-.22,z-17,z+17)
        for role,m in brewhouse():
            yield role,m.apply_translation([x,y,z])
    yield 'approach',block(-4,4,-1,0,-37,-7)
    for i in range(30):
        yield 'tread',block(-4,4,-1,.2*(i+1),-7+.4*i,-6.6+.4*i)
