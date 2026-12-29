"""Kaifeng lantern court. Festival fantasy, extended at rest; external lift assumed."""
import numpy as np
from .chichibu import roundwood, spin
from .kigumi import block, solid, _U, _V, _W
from .nara_tokae import facet, T
from .woolhall import cut_stock

STAGES = ('standard','shuttle','runner')


def guide(stage):
    """A female rail, duplex slide and terminal tongue, cut from one prism."""
    r = 3.5+.6*stage
    z = [r-.24,r,r+.36,r+.6]
    m = cut_stock([-.4,-.11,.11,.4],[0,6],z,lambda i,j,k:
                  (stage>0 and i==1) if k==0 else not (stage<2 and k==2 and i==1))
    for p in m.vertices:
        if abs(p[0])==.11 and (p[2]==z[0] or p[2]==z[2]):
            p[0] *= .21/.11
    return m


def roof(profile):
    for (a,y,kick),(b,h,bend) in zip(profile,profile[1:]):
        for j in range(32):
            u = (j+_U)/16-1
            z = a*_W+b*(1-_W)
            v = (y+kick*u**4)*_W+(h+bend*u**4)*(1-_W)
            yield 'kawara',solid(np.column_stack((u*z*T,v+.16*_V,z)))


def screen(stage):
    r = 3.8+.6*stage
    yield STAGES[stage],guide(stage)
    for s in (-1,1):
        def panel(role,a,b,y,h,z,w):
            x = (a+(b-a)*_U) if b else .4+_U*((z+w*_W)*T-.4)
            return role,solid(np.column_stack((x,y+h*_V,z+w*_W))).apply_transform(
                np.diag([s,1,1,1]))
        yield panel(('silk','amber','silk')[stage],.4,None,.2,5.6,r,.04)
        for j in range(10):
            yield panel('fret',.4,None,.5+j*.55,.04,r+.04,.05)
        for j in range(4):
            x = .55+.24*j
            yield panel('fret',x,x+.045,.2,5.6,r+.09,.04)
        for y in (0,5.8):
            yield panel('band',.4,None,y,.2,r-.12,.26)
    if stage==2:
        yield 'cap',facet(4.73,5.36,6,.4)
        yield from roof([(8,6.8,1.5),(6.6,6.25,.54),(5,6.4,.1),(2.6,8.3,0),(.16,13,0)])


def crown():
    for stage in range(3):
        for i in range(8):
            for role,m in screen(stage):
                yield role,m.apply_transform(spin(i*np.pi/4)).apply_translation([0,4*stage,0])
    yield 'spire',roundwood(.21,5,0,20.9,0)
    for i in range(7):
        yield 'gold',roundwood(1-.12*i,.25,0,21.5+.58*i,0)


def bay(r):
    yield 'deck',facet(.01,r+1,-.35,.35)
    yield 'rail',facet(r+.7,r+.86,1.3,.18)
    for i in range(-9,10):
        x = (r+.7)*.042*i
        yield 'picket',block(x-.057,x+.057,0,1.3,r+.71,r+.85)
    yield 'mast',block(-.45,.45,0,5.45,r-.45,r+.45)
    yield 'tie',facet(r-.49,r+.49,5.45,.45)
    for j in range(3):
        y = 5.9+.8*j
        w = 1+.56*j
        yield 'dou',block(-.34,.34,y,y+.24,r-.34,r+.34)
        yield 'gong',block(-w,w,y+.24,y+.52,r-.21,r+.21)
        for x in (-w+.22,0,w-.22):
            yield 'arm',block(x-.17,x+.17,y+.52,y+.8,r-.55,r+w)
            if x and j<2:
                yield 'dou',block(x-.25,x+.25,y+.8,y+1.04,r-.24,r+.24)
        if j==0:
            for x in (-.78,.78):
                yield 'cord',block(x-.03,x+.03,4.8,6.42,r+.73,r+.79)
                yield 'silk',block(x-.36,x+.36,3.28,4.8,r+.4,r+1.12)
                for k in range(6):
                    h = 3.28+.29*k
                    yield 'gold',block(x-.38,x+.38,h,h+.045,r+1.12,r+1.16)
    yield 'purlin',facet(r-.7,r+2.12,8.3,.35)
    yield from roof([(r+4,8.32,1.55),(r+2.12,8.65,.38),(r+1,8.65,.1),(r+.52,9,0)])


def tower(n):
    for j in range(n):
        for i in range(8):
            for role,m in bay(10-.54*j):
                yield role,m.apply_transform(spin(i*np.pi/4)).apply_translation([0,j*9,0])
    for i in range(8):
        yield 'deck',facet(.01,10.5-.54*(n-1),9*n-.35,.35).apply_transform(spin(i*np.pi/4))
    for role,m in crown():
        yield role,m.apply_translation([0,9*n,0])
    yield 'plinth',roundwood(12,1.65,0,-2,0)


def members():
    yield 'court',block(-79,79,-3,-2,-40,22)
    for j in range(-2,3):
        x,z = 31*j,-11*abs(j)
        for role,m in tower((6,4,3)[abs(j)]):
            yield role,m.apply_translation([x,0,z])
        for i in range(12):
            yield 'tread',block(x-4,x+4,-2,-i/6,z-16+i*.42,z-15.58+i*.42)
