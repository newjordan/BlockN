"""Takayama Shishi — imagined lion dance yatai, metres, Y up, faces -Z."""
import numpy as np
import trimesh
from .garan import gallery, place
from .gion_hashigo import eye
from .hikone_kaidan import journal
from .kigumi import block
from .yamahoko import float_frame

SITES = [(12*i,14.05,-7+abs(i)*1.5) for i in range(-5,6)]


def clevis(r=.14):
    yield 'axlepin',journal(-1.46,1.46,r)
    for s in (-1,1):
        yield 'prong',eye(s*1.12,.18,r,.31,3.69)
        yield 'collar',journal(s*1.38-.08,s*1.38+.08,r,.26)


def jaw(r=.14):
    # Reverse the integral tail toward the street; running clearance on pin.
    m = eye(0,.92,r+.005,.24,3.36)
    m.vertices[m.vertices[:,2]<-.17,2] *= .75
    yield 'mandible',m.apply_scale([1,-1,-1])
    yield 'tongue',block(-.63,.63,.24,.31,-3.1,-.85)
    yield 'lip',block(-.92,.92,-.24,.24,-3.73,-3.6)
    for i in range(-4,5):
        x = i*.2
        yield 'ivory',block(x-.095,x+.095,.24,.52,-3.57,-3.21)
    for i in range(-8,9):
        x = i*.105
        yield 'beard',block(x-.04,x+.04,-1.15+.07*abs(i),-.24,-3.57,-3.48)


def oval(role,pos,radii):
    return role,trimesh.creation.icosphere(subdivisions=2).apply_scale(radii).apply_translation(pos)


def mask():
    yield from clevis()
    yield 'skull',block(-1.55,1.55,.31,3.12,-2.45,1.4)
    yield 'snout',block(-1.51,1.51,.88,1.61,-3.67,-2.45)
    for i in range(-5,6):
        x = i*.23
        yield 'ivory',block(x-.11,x+.11,.56 if abs(i)<5 else .15,.88,-3.58,-3.22)
    yield oval('ink',[0,1.61,-3.38],[.71,.38,.48])
    for s in (-1,1):
        yield oval('scarlet',[s*1.62,3,-1.3],[.58,.85,.37])
        for i in range(18):
            z = -2.32+.21*i
            yield 'mane',block(s*1.7-.15,s*1.7+.15,-.85+.45*np.cos(i*.8),2.9,z-.097,z+.097)
        for i in range(9):
            x = s*(.1+.2*i)
            yield 'brow',block(x-.095,x+.095,2.82+.03*i,3.13+.045*i,-2.78,-2.16)
        yield oval('gilt',[s*.83,2.23,-2.45],[.62,.58,.35])
        yield oval('ink',[s*.75,2.23,-2.77],[.31,.31,.09])
        yield oval('silk',[s*.67,2.35,-2.85],[.095,.095,.035])


def moving():
    for site in SITES:
        for role,m in jaw():
            yield role,m.apply_translation(site)


def members():
    yield 'yard',block(-69,69,-.3,0,-19,24)
    yield from place(gallery(-68,68),0,20)
    for i,(x,h,z) in enumerate(SITES):
        yield from place(float_frame(('jade','scarlet','indigo')[i%3]),x,z+8,scale=2)
        for role,m in mask():
            yield role,m.apply_translation([x,h,z])
    yield from moving()
