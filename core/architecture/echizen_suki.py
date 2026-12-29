"""Echizen Suki — speculative temple paper cascade. Metres, Y up.
Two parallel eccentric shafts carry each rigid four-eye mould carriage.
"""
import numpy as np
import trimesh
from . import gojunoto, kondo
from .garan import place
from .kigumi import block
from .kiso_kujaku import turned
from .woolhall import cut_stock

SITES = [(x,4.4+1.2*k,-33+7*k) for k in range(3) for x in range(-16,17,8)]


def bearing(r=.16):
    """Square replaceable bush in a fork with two transverse locking bars."""
    yield 'fork',cut_stock([-.56,-.35,.35,.56],[-4.4,-.35,.35,.51,.68],
                           [-.3,-.23,-.07,.07,.23,.3],
                           lambda i,j,k:not j or i!=1 and not (j==2 and k in (1,3)))
    m = trimesh.creation.annulus(r+.005,.35,.6,sections=40)
    xy = m.vertices[:,:2]
    mask = np.linalg.norm(xy,axis=1)>.3
    xy[mask] *= .35/np.abs(xy[mask]).max(axis=1)[:,None]
    yield 'bush',m
    for a in (-.23,.07):
        yield 'key',block(-.72,.72,.35,.51,a,a+.16)


def shaft(r=.16):
    yield 'shaft',turned(-2.96,2.96,r)
    for s in (-1,1):
        for role,z,w,R,b in [('collar',2.855,.095,.27,r),('wheel',1.1,.13,1,r),
                               ('pin',1.45,.22,.09,None),('capnut',1.625,.045,.16,.09)]:
            yield role,turned(s*z-w,s*z+w,R,b).apply_translation([(.78 if role in ('pin','capnut') else 0),0,0])


def carriage():
    for s in (-1,1):
        z = s*1.405
        for x in (-1.65,1.65):
            m = turned(z-.145,z+.145,.205,.094)
            y = m.vertices[:,1]
            y[y<-.15] = -3
            yield 'hanger',m.apply_translation([x,0,0])
        yield 'rim',block(-2,2,-3.18,-3,z-.15,z+.15)
        x = s*1.91
        yield 'end',block(x-.09,x+.09,-3.18,-3,-1.255,1.255)
    for j in range(91):
        x = .04*(j-45)
        yield 'reed',block(x-.018,x+.018,-3.08,-3.04,-1.255,1.255)
    for j in range(-8,9):
        z = .14*j
        yield 'silk',block(-1.82,1.82,-3.11,-3.08,z-.014,z+.014)


def groups():
    for x,y,z in SITES:
        for s in (-1,1):
            yield [x+s*1.65,y,z],shaft()
        yield [x+.78,y,z],carriage()


def station():
    for s in (-1,1):
        for x in (-1.65,1.65):
            yield from place(bearing(),x,s*2.45)
        for j in range(7):
            y = -4.4+.22*j
            z = s*1.84
            yield 'stave',block(-2.65,3.35,y,y+.22,z-.12,z+.12)
            x = .35+s*2.88
            yield 'stave',block(x-.12,x+.12,y,y+.22,-1.72,1.72)
    yield 'pulp',block(-2.41,3.11,-4.4,-3.32,-1.72,1.72)


def members():
    for role,m in kondo.members():
        yield role,m.apply_translation([0,3.6,0])
    yield 'ishi',block(-20,20,0,3.6,-15.5,14)
    for s in (-1,1):
        yield from place(gojunoto.members(),32*s,-6,scale=.77)
        for j in range(24):
            z = -36.5+.875*j
            yield 'approach',block(22*s-1.6,22*s+1.6,0,.15*(j+1),z,z+.875)
    for x,y,z in SITES:
        for j in range(20):
            u = x-4+.4*j
            yield 'board',block(u,u+.4,y-4.64,y-4.4,z-3.5,z+3.5)
        if y>4.4:
            yield 'ishi',block(x-4,x+4,-.24,y-4.64,z-3.5,z+3.5)
        for role,m in station():
            yield role,m.apply_translation([x,y,z])
    for pivot,stock in groups():
        for role,m in stock:
            yield role,m.apply_translation(pivot)
