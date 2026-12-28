"""Kinkaku-inspired lake villa, metres Y up. Fishing terrace faces negative Z."""
from math import pi
import numpy as np
import trimesh
from core.architectural_geometry import extrude_profile
from .kigumi import block, sori, tokyo, wedged_bent
from .phoenix import phoenix


ROWS = range(-8, 9, 4)


def fishing_stage():
    # Long central floor ribs continue unbroken across all five pile bents.
    for z in ROWS:
        for x in ROWS:
            yield 'ishi', block(x-.54,x+.54,-1.4,-.8,z-.54,z+.54)
            yield 'pile', block(x-.33,x+.33,-.8,.8,z-.33,z+.33)
        yield 'bolster', block(-9,9,.8,1.4,z-.3,z+.3)
    for i in range(-14,15):
        x = i*.62
        start = -14 if abs(i)<=6 else -9
        edge = [(start,1.26)]
        for z in ROWS:
            edge.extend([(z-.3,1.26),(z-.3,1.4),(z+.3,1.4),(z+.3,1.26)])
        rib = extrude_profile(edge+[(9,1.26),(9,1.88),(start,1.88)],.3)
        rib.vertices[:] = rib.vertices[:,[2,1,0]]*[-1,1,1]+[x,0,0]
        yield 'cantilever' if start==-14 else 'rib',rib
    for j in range(92):
        z = -14+j*.25
        a = 4 if j<20 else 9
        yield 'board', block(-a,a,1.88,2,z,z+.25)
    for s in (-1,1):
        x = s*3.9
        for z in np.linspace(-13.9,-9.1,13):
            yield 'baluster',block(x-.06,x+.06,2,2.92,z-.06,z+.06)
        for h in (2.34,2.92):
            yield 'rail',block(x-.09,x+.09,h,h+.1,-14,-9)


def facade(a,y,level):
    # Recessed screens, with open central bays at lake level.
    z = 2-a
    for j in range(-a+2,a-2,2):
        if level==0 and abs(j+1)<2:
            continue
        yield 'leaf' if level else 'paper', block(j,j+2,y,y+.84,z-.06,z+.06)
        yield 'paper' if not level else 'shadow', block(j,j+2,y+.84,y+3.35,z-.04,z+.04)
        for x in np.linspace(j,j+2,12,endpoint=False):
            yield 'gold' if level else 'renji',block(x,x+.045,y+.84,y+3.35,z-.13,z-.04)
        for h in (.84,1.65,2.5,3.35):
            yield 'leaf' if level else 'sill',block(j,j+2,y+h,y+h+.08,z-.19,z-.13)
    if level:
        for h in (.25,.76,1.04):
            yield 'leaf',block(-a-.48,a+.48,y+h,y+h+.09,-a-.6,-a-.48)
        for x in np.linspace(-a-.48,a+.48,8*a,endpoint=False):
            yield 'gold',block(x-.04,x+.04,y,y+1.04,-a-.48,-a-.4)


def hall(level):
    a = 4 if level==2 else 8
    y = 2+6*level
    grid = range(-a,a+1,4)
    if level:
        for j in range(8*(a+1)):
            z = -a-1+j*.25
            yield 'board',block(-a-1,a+1,y-.16,y,z,z+.25)
    for z in grid:
        for role,m in wedged_bent(a,z,y,y+4):
            yield 'leaf' if level and role=='hashira' else role,m
        for x in grid:
            if abs(x)<a:
                # Stop short of the through tie and resume above it.
                for lo,hi in ((0,3.35),(3.61,4)):
                    yield 'leaf' if level else 'hashira',block(x-.2,x+.2,y+lo,y+hi,z-.2,z+.2)
            yield from tokyo(x,y+4,z,1 if z>=0 else -1)
        yield 'plate',block(-a-.65,a+.65,y+4.64,y+5,z-.17,z+.17)
    for x in np.linspace(-a-.6,a+.6,4*a+1):
        yield 'joist',block(x-.09,x+.09,y+5,y+5.84,-a-.92,a+.92)
    for i in range(4):
        turn = trimesh.transformations.rotation_matrix(i*pi/2,[0,1,0])
        for role,m in facade(a,y,level):
            yield role,m.apply_transform(turn)
    run,rise,rows = [(2,1.16,10),(6,1.16,24),(6.7,3.8,32)][level]
    for role,m in sori(a+3,a+3,run,rise,y+4.68,rows):
        if role=='kawara':
            role = 'bark' if round(m.centroid[1]*16)%3 else 'cypress'
        yield role,m


def members():
    yield 'lake',block(-21,21,-.16,0,-20,20)
    yield from fishing_stage()
    for level in range(3):
        yield from hall(level)
    yield 'king',block(-.25,.25,19.84,22.64,-.25,.25)
    yield 'gold',block(-.6,.6,22.64,22.94,-.6,.6)
    for role,m in phoenix():
        yield role,m.apply_scale(1.32).apply_translation([0,22.94,0])
