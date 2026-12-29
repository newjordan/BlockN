"""Matsue Kai — speculative Hōran-enya rowing fleet. Metres, Y up.
Two-axis tholes: pinned deck shoes retain a fixed kingpost; bifurcated
turntables carry the cross journals. Prescribed strokes, no fluid dynamics.
"""
import numpy as np
import trimesh
from . import matsue, matsue_horan as festival
from .chichibu import roundwood
from .woolhall import block, cut_stock

STATIONS = np.arange(-6,7)*1.15
HEIGHT = 3.1


def shoe(pin=.04):
    """Two square hinoki drifts traverse both cheeks and the central tongue."""
    if not .025 <= pin <= .06:
        raise ValueError('insufficient relish or pin stock')
    x = [-.28,-.14,.14,.28]
    y = [2.14,2.21,2.31-pin,2.31+pin,2.42,2.55]
    z = [-.46,-.34,-.24-pin,-.24+pin,.24-pin,.24+pin,.34,.46]

    def tongue(i,j,k):
        return i==1 and j>=1 and 1<=k<=5

    def hole(j,k):
        return j==2 and k in (2,4)

    yield 'shoe',cut_stock(x,y,z,lambda i,j,k: j<4 and not tongue(i,j,k) and not hole(j,k))
    yield 'thole',cut_stock(x,y,z,lambda i,j,k: (j==4 or tongue(i,j,k)) and not hole(j,k))
    for s in (-1,1):
        yield 'drift',block(-.36,.36,y[2],y[3],s*.24-pin,s*.24+pin)
    yield 'kingpin',roundwood(.08,.21,0,2.55,0)
    yield 'button',roundwood(.10,.04,0,2.76,0)


def swivel():
    yield 'race',roundwood(.27,.21,0,2.55,0,.083)
    for s in (-1,1):
        z = s*.164
        yield 'neck',block(-.082,.082,2.76,HEIGHT-.14,z-.06,z+.06)
        ring = festival.journal(.14,.12,.063)
        xy = ring.vertices[:,:2]
        rim = np.linalg.norm(xy,axis=1)>.1
        xy[rim] *= .14/abs(xy[rim]).max(1)[:,None]
        yield 'ear',ring.apply_translation([0,HEIGHT,z])
    yield 'axle',festival.journal(.06,.52).apply_translation([0,HEIGHT,0])


def paddle(side):
    yield 'eye',festival.journal(.15,.19,.063).apply_translation([0,HEIGHT,0])
    transform = trimesh.transformations.rotation_matrix(-side*np.radians(32),[0,0,1])
    transform[1,3] = HEIGHT
    for role,a,b,w,d in [('grip',-.78,-.148,.05,.05),('loom',.148,4.2,.072,.065),
                         ('blade',4.2,5.35,.048,.21),('gold',5.35,5.48,.048,.21)]:
        l,r = sorted((side*a,side*b))
        yield role,block(l,r,-w,w,-d,d).apply_transform(transform)


def boat():
    for role,m in festival.boat():
        if role not in ('oar','blade'):
            yield role,m
    for s in (-1,1):
        for z in STATIONS:
            for parts in (shoe(),swivel(),paddle(s)):
                for role,m in parts:
                    yield role,m.apply_translation([4*s,0,z])


def members():
    yield 'water',block(-59,59,-2,0,-47,106)
    yield 'bank',block(-59,59,-2,.01,57,106)
    yield from festival.place(matsue.members(),0,84)
    for x,z in festival.FLEET:
        yield from festival.place(boat(),x,z)
