"""Nagoya festival fan guild. Nine radial workshops, imagined display pivots; Y up."""
from math import tau, tan
import numpy as np
import trimesh
from .awa_ogi import eye
from .kigumi import block, tokyo
from .akita import rod

RADII = (.159,.139,.119,.099,.079)


def fan(opening=1):
    """Slide three leaves onto each journal in decreasing order; glue on end button."""
    if not 0 <= opening <= 1:
        raise ValueError('outside travel')
    profile = [(0,-.2),(.25,-.2),(.25,0)]
    for j,r in enumerate(RADII):
        profile.extend([(r,j*.24),(r,(j+1)*.24)])
    profile.extend([(.06,1.2),(.06,1.36),(0,1.36)])
    yield 'arbor',trimesh.creation.revolve(profile,sections=32)
    yield 'button',trimesh.creation.annulus(.06,.24,height=.16,sections=32).apply_translation((0,0,1.28))
    for i in range(15):
        m = eye(.072,5.6,.54)
        x,y,z = m.vertices.T
        hole = np.hypot(x,y)<.15
        m.vertices[hole,:2] *= (RADII[i//3]+.004)/.105
        angle = (i-7)*.18*opening
        m.apply_transform(trimesh.transformations.rotation_matrix(angle,[0,0,1]))
        yield ('lacquer','hinoki','gold')[i%3],m.apply_translation((0,0,.04+.08*i))


def wing(rank):
    # Inner end butts against one side of the nine-sided promenade.
    for i in range(48):
        plank = block(-1,1,.72,1,20+i*7/48,20+(i+1)*7/48)
        plank.vertices[:,0] *= plank.vertices[:,2]*tan(tau/18)
        yield 'board',plank
    for x in (-7,0,7):
        yield 'sill',block(x-.24,x+.24,.3,.72,20,59)
    for i in range(64):
        yield 'board',block(-8,8,.72,1,27+.5*i,27.5+.5*i)
    for z in (21,27,31,35,39,43,47,51,55,59):
        for x in (-7,0,7):
            yield 'ishi',block(x-.47,x+.47,0,.3,z-.47,z+.47)
        if z==21:
            continue
        for s in (-1,1):
            x = s*7
            yield 'post',block(x-.29,x+.29,1,8,z-.29,z+.29)
            yield from tokyo(x,8,z,s)
            yield 'brace',rod((x,6,z),(s*5,8.64,z),.18)
            if z<59:
                for j in range(15):
                    c = z+.6+j*.2
                    yield 'renji',block(x-.08,x+.08,1,5,c-.04,c+.04)
                yield 'nuki',block(x-.15,x+.15,5,5.3,z+.29,z+3.71)
        yield 'beam',block(-8,8,8.64,9.16,z-.26,z+.26)
        for x in (-4,0,4):
            h = 14+rank-abs(x)*(.64+rank/9)
            yield 'strut',block(x-.21,x+.21,9.16,h-.4,z-.21,z+.21)
    for x in (-8,-4,0,4,8):
        h = 14+rank-abs(x)*(.64+rank/9)
        rail = block(x-.23,x+.23,h-.4,h+.6*(abs(x)/9)**6,26,60)
        yield 'ridge',rail
    for s in (-1,1):
        for j in range(68):
            z = 26+j*.5
            def slope(m):
                x,y,d = m.vertices.T
                y += 14+rank-abs(x)*(.64+rank/9)+.6*(abs(x)/9)**6
                return m
            yield 'rafter',slope(block(min(0,9*s),max(0,9*s),0,.24,z+.15,z+.35))
            for k in range(28):
                a,b = sorted((s*k*9/28,s*(k+1)*9/28))
                yield 'gold' if k==0 else 'kawara',slope(block(a,b,.24,.37,z,z+.5))
    for j,z in enumerate((32,43,54)):
        yield 'pedestal',block(-.48,.48,1,2.8,z-.6,z-.2)
        for role,m in fan(.52+.24*j):
            yield role,m.apply_translation((0,2.45,z))
        for x in (-5,5):
            for k in range(5):
                yield 'mat',block(x-.95,x+.95,1,1.1,z-2+k,z-1+k)


def members():
    for i in range(9):
        turn = trimesh.transformations.rotation_matrix(i*tau/9,[0,1,0])
        for role,m in wing(i%3):
            yield role,m.apply_transform(turn)
