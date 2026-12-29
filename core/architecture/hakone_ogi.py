"""Hakone pass pageant, an imagined checkpoint and nesting lacquer hoods. Y up, m."""
import numpy as np
from trimesh.transformations import rotation_matrix
from .garan import place
from .kigumi import block
from .mino import sleeve
from .renritsu import turret, watari
from .sanmon import members as gate
from .woolhall import cut_stock

CENTERS = range(-42,43,12)
PITCH = np.pi/9


def bearing(w=.045):
    """Positive Z cheek, square spindle and outboard retaining peg."""
    yield 'cheekpost',cut_stock([-.26,-.1,.1,.26],[-.9,-.1,.1,.32],[.56,.9],
                                lambda i,j,k:(i,j)!=(1,1))
    yield 'spindle',cut_stock([-.1,-w,w,.1],[-.1,.1],[.51,1.61,1.61+2*w,1.83],
                              lambda i,j,k:(i,k)!=(1,1))
    yield 'peg',block(-w,w,-.28,.28,1.61,1.61+2*w)
    liner = sleeve(.71,.1,.16,True)
    liner.vertices[:] = liner.vertices[:,[1,2,0]]+[0,0,1.255]
    yield 'liner',liner


def vane(k):
    # Increasing both arm span and radius lets the leaves telescope without fabric stretch.
    z,h = .955+.1*k,1.85+.15*k
    for s in (-1,1):
        m = sleeve(.09,.165,.23,False,True)
        m.vertices[:] = m.vertices[:,[1,2,0]]+[0,0,s*z]
        yield 'eye',m
        yield 'rib',block(-.05,.05,.23,h-.06,s*z-.045,s*z+.045)
    yield 'batten',block(-.05,.05,h-.06,h,-z-.045,z+.045)
    a = h*np.tan(PITCH*.52)
    for i in range(5):
        x = -a+2*i*a/5
        yield ('gold' if i==0 else 'indigo' if k%2 else 'red'),block(x,x+2*a/5,h,h+.03,-z-.045,z+.045)


def fold(i,k,t):
    u = np.clip((np.minimum(t,10-t)-.4*i)/2,0,1)
    return -(k-3)*PITCH*.8*u*u*(3-2*u)


def moving():
    for x in CENTERS:
        for k in range(7):
            turn = rotation_matrix((k-3)*PITCH,[0,0,1])
            for r,m in vane(k):
                yield r,m.apply_transform(turn).apply_translation([x,2,0])


def litter():
    for i in range(20):
        yield 'board',block(-2+.2*i,-1.8+.2*i,.96,1.1,-.96,.96)
    for s in (-1,1):
        z = s*.73
        yield 'shaft',block(-4.7,4.7,.74,.96,z-.11,z+.11)
        for x in (-3.5,3.5):
            yield 'stand',block(x-.12,x+.12,0,.74,z-.12,z+.12)
        for j in range(-9,10):
            if abs(j)>1:
                yield 'renji',block(.2*j-.04,.2*j+.04,1.1,1.62,z-.05,z+.05)
        for a,b in ((-1.95,-.26),(.26,1.95)):
            yield 'red',block(a,b,1.62,1.74,z-.09,z+.09)
        for r,m in place(bearing(),0,0,0 if s>0 else 2):
            yield r,m.apply_translation([0,2,0])


def members():
    yield 'road',block(-55,55,-2,0,-6,59)
    yield from place(gate(),0,17)
    for s in (-1,1):
        for j in range(2):
            x,z = s*(43-18*j),16+17*j
            y = 4*j
            if y:
                yield 'bank',block(x-9,x+9,0,y,z-9,z+9)
            for r,m in place(turret(s,True,j+2),x,z):
                yield r,m.apply_translation([0,y,0])
        yield from place(watari(21),s*43,22.2,1)
    yield 'bank',block(-34,34,0,8,42,59)
    for r,m in place(turret(1,True,5),0,50.5):
        yield r,m.apply_translation([0,8,0])
    for i in range(40):
        yield 'tread',block(-5,5,0,.2*(i+1),26+.4*i,26.4+.4*i)
    for x in CENTERS:
        yield from place(litter(),x,0)
    yield from moving()
