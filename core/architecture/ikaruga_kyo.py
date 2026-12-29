"""Imagined Ikaruga printing garan, not a historical press reconstruction.
The two copying cloisters face one another. Metres, Y up.
"""
import numpy as np
from . import garan, sanmon, kondo
from .kigumi import block, mitesaki, sori
from .woolhall import cut_stock
from .dalarna_resning import spindle


def yoke():
    """One hinoki lever and platen cleat. Drive a falling taper across the grain."""
    def slope(m):
        x,y,_ = m.vertices.T
        face = np.isclose(y,.32)
        y[face] -= .12*x[face]
        return m
    z = [-1.82,-1.68,-1.52,-1.38]
    yield 'cleat',slope(cut_stock([-.08,.08],[-.14,.2,.32,.43],z,
                                  lambda i,j,k:(j,k)!=(1,1)))
    lever = cut_stock([-.16,-.08,.08,.16],[-.14,.2],[-3.2,z[0],z[-1],-.22],
                            lambda i,j,k:(i,k)!=(1,1))
    yield 'lever',lever
    yield 'cotter',slope(cut_stock([-.39,-.08,.08,.35],[.2,.32],z[1:3],lambda *_:True))


def press():
    for x in (-1.42,1.42):
        for z in (-2.4,0):
            yield 'leg',block(x-.14,x+.14,-1.45,-.58,z-.14,z+.14)
        yield 'cheek',block(x-.14,x+.14,-.4,-.25,-.3,.3)
        yield 'bearing',spindle(.25,x-.14,x+.14,.166)
    yield 'table',block(-1.6,1.6,-.58,-.4,-2.7,.32)
    yield 'forme',block(-1.16,1.16,-.4,-.29,-2.58,-.42)
    yield 'washi',block(-1.15,1.15,-.29,-.28,-2.56,-.44)
    yield 'pin',spindle(.16,-1.69,1.69)
    barrel = spindle(.26,-1.18,1.18,.166)
    # Plane a landing on the barrel without disturbing its running bore.
    barrel.vertices[:,2] = np.maximum(barrel.vertices[:,2],-.22)
    yield 'barrel',barrel
    for x in (-.72,.72):
        for role,m in yoke():
            yield role,m.apply_translation([x,0,0])
    yield 'platen',block(-1.18,1.18,-.28,-.14,-2.6,-.4)
    grip = spindle(.105,-1.1,1.1)
    grip.vertices[:,1] = np.maximum(grip.vertices[:,1],-.08)
    yield 'handle',grip.apply_translation([0,.28,-3.05])


def workshop():
    for bay in range(-5,6):
        a = 5*bay-2.5
        yield 'plinth',block(a,a+5,0,.52,-6,6)
        for i in range(48):
            yield 'board',block(a,a+5,.52,.7,i/4-6,i/4-5.751)
    for s in (-1,1):
        yield 'keta',block(-28,28,8.5,8.7,6.2*s-.22,6.2*s+.22)
    for x in np.arange(-27.5,28,5):
        for s in (-1,1):
            yield 'pillar',block(x-.24,x+.24,.7,6.7,5*s-.24,5*s+.24)
            yield from mitesaki(x,6.7,5*s,s)
        yield 'beam',block(x-.2,x+.2,6.7,7.2,-5,5)
        yield 'king',block(x-.16,x+.16,7.2,12.1,-.16,.16)
        if x>27:
            break
        for j in range(15):
            u = x+.25+.3*j
            yield 'renji',block(u,u+.09,1,5.7,4.95,5.05)
            yield 'indigo',block(u,u+.29,4.9+.55*np.cos(j*np.pi/7),6.7,-5.06,-4.94)
        for y in (.7,5.7):
            yield 'sill',block(x+.24,x+4.76,y,y+.3,4.88,5.12)
        for role,m in press():
            yield role,m.apply_translation([x+2.5,2.15,1.4])
    yield from sori(30,7.5,7.46,4,8.7,10)
    yield 'ridgebeam',block(-27.7,27.7,12.1,12.52,-.16,.16)
    yield 'ridge',block(-23,23,12.86,13.42,-.25,.25)


def members():
    yield 'gravel',block(-65,65,-.7,0,-75,65)
    yield from garan.place(garan.kairo(),0,0,scale=1.5)
    yield from garan.place(sanmon.members(),0,-60,scale=1.5)
    yield from garan.place(kondo.members(),0,30,scale=1.65)
    for s in (-1,1):
        yield from garan.place(workshop(),44*s,-6,2+s)
        for i in range(11):
            z = -6+5*(i-5)
            yield 'step',block(*sorted([s*37,s*38]),0,.35,z-1.5,z+1.5)
            yield 'step',block(*sorted([s*37.5,s*38]),.35,.7,z-1.5,z+1.5)
