"""Hida Jōruri — imagined twin puppet theatres, metres Y up.
Six-leaf serial chains retract in mirror pairs. Driven joints, not dynamics.
"""
import numpy as np
import trimesh
from .bonsho import rod
from .kigumi import block
from .sanmon import frame, irimoya
from .nandaimon import guardian

P = 2.3
BANKS = [(x,s) for x in (-17,17) for s in (-1,1)]


def hinge(r=.075):
    """Six alternating integral strap knuckles with a shared loose spindle."""
    yield 'pin',rod([0,-.12,0],[0,6.12,0],r)
    for j in range(6):
        s = (-1)**j
        m = trimesh.creation.annulus(r+.004,.15,height=.98,sections=32)
        u,v,h = m.vertices.T
        mask = (s*u>.11)&(np.hypot(u,v)>.14)
        u[mask] = s*.39
        m.vertices[:] = np.column_stack((u,h+j+.5,-v))
        yield ('tongue' if s>0 else 'heel'),m


def leaf(i):
    for role,m in hinge():
        if role!='heel':
            yield role,m
    if i<5:
        for role,m in hinge():
            if role=='heel':
                yield role,m.apply_translation([P,0,0])
    for a in (.39,P-.52):
        yield 'stile',block(a,a+.13,0,6,-.105,.105)
    for y in (0,5.8):
        yield 'rail',block(.52,P-.52,y,y+.2,-.09,.09)
    for k in range(9):
        u = .52+.14*k
        for j in range(28):
            y = .2+.2*j
            t = 9*i+k
            crest = 16-abs(t%27-13)*.75
            sun = (t-36)**2+(j-21)**2<23
            color = ('sun' if sun else 'foil' if j>crest else 'snow' if j>crest-3
                     else 'pine' if j>6 else 'foam' if (t+j*2)%9<2 else 'lake')
            yield color,block(u,u+.14,y,y+.2,-.035,.035)


def pivot(x,s,i):
    return np.array([x+s*(14-i*P),.2,-7.6])


def moving():
    for x,s in BANKS:
        for i in range(6):
            for role,m in leaf(i):
                if s==1:
                    m.vertices[:,[0,2]] *= -1
                yield role,m.apply_translation(pivot(x,s,i))


def stage():
    yield from frame(0,16,True)
    yield from irimoya()
    for s in (-1,1):
        for role,m in guardian(4*s,s):
            if role not in ('sill','bar'):
                yield role,m
        for y in (3,5.2):
            yield 'string',rod([4*s,y,-2.4],[4*s,14,-2.4],.024)
        for role,m in hinge():
            if role=='heel':
                if s==1:
                    m.vertices[:,[0,2]] *= -1
                yield role,m.apply_translation(pivot(0,s,0))
        yield 'jamb',block(*sorted((14.39*s,14.91*s)),0,14,-7.86,-7.34)
    yield 'bridge',block(-15,15,14,14.55,-7.9,-1.8)
    for i in range(120):
        x = (i-60)*.25
        yield 'fringe',block(x,x+.249,11+.5*np.cos(x*1.25),14,-7.76,-7.65)
    for i in range(136):
        x = .25*i-17
        yield 'board',block(x,x+.248,-.3,0,-11,9)
    for x in range(-16,17,2):
        yield 'joist',block(x-.25,x+.25,-.84,-.3,-11,9)
        for z in range(-10,10,3):
            yield 'pier',block(x-.32,x+.32,-3,-.84,z-.32,z+.32)
    for j in range(15):
        z = -15-j*1.1
        for a in range(-4,4):
            x = a*4
            yield 'riser',block(x,x+4,-3,-2+.38*j,z-1.1,z)
            for k in range(5):
                u = x+.76*k
                yield 'seat',block(u,u+.73,-2+.38*j,-1.85+.38*j,z-.96,z-.18)
    for s in (-1,1):
        for j in range(15):
            yield 'step',block(13*s-1,13*s+1,-3,-.2*j,-11-.26*(j+1),-11-.26*j)


def members():
    yield 'ground',block(-39,39,-4,-3,-36,14)
    for x in (-17,17):
        for role,m in stage():
            yield role,m.apply_translation((x,0,0))
    yield from moving()
