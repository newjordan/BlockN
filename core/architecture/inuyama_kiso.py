"""Kiso descent: conjectural river defence below Inuyama. Metres, Y up.
Rigid balance arms; not a torque model. External actuation assumed.
"""
import numpy as np
from . import inuyama, matsue_funa
from .garan import place
from .kigumi import block, sori
from .woolhall import cut_stock
from .dalarna_resning import spindle


def cheek():
    """Insert a square journal laterally; drive opposed folding wedges above it."""
    yield 'housing',cut_stock([-.25,.25],[-.65,-.32,.52,.74],[-.6,-.32,.32,.6],
                              lambda i,j,k:not(j==k==1))
    m = spindle(.32,-.25,.25,.205)
    yz = m.vertices[:,1:]
    outer = np.linalg.norm(yz,axis=1)>.3
    yz[outer] *= .32/abs(yz[outer]).max(1)[:,None]
    yield 'liner',m
    for role,a,b in [('drive',.32,.42),('returnkey',.42,.52)]:
        m = block(-.36,.36,a,b,-.32,.32)
        x,y,_ = m.vertices.T
        seam = np.isclose(y,.42)
        y[seam] += x[seam]/6
        yield role,m


def draw():
    for s in (-1,1):
        x = s*2
        yield 'abutment',block(x-.28,x+.28,-4,-.65,-.63,.63)
        yield from place(cheek(),x,0)
    yield 'balancepin',spindle(.2,-3.24,3.24)
    for s in (-1,1):
        x = 2.84*s
        m = spindle(.38,x-.29,x+.29,.2)
        m.vertices[:,2] = np.maximum(m.vertices[:,2],-.3)
        yield 'levereye',m
        yield 'tail',block(x-.22,x+.22,-.2,.2,-2.3,-.3)
        for j in range(5):
            yield 'iron',block(x-.42,x+.42,-.42,.42,-2.5-.2*j,-2.3-.2*j)
    hub = spindle(.36,-1.5,1.5,.2)
    hub.vertices[:,2] = np.minimum(hub.vertices[:,2],.30)
    yield 'barrel',hub
    for x in (-1.3,0,1.3):
        # Stair-shaped top follows the tread undersides; sloping soffit.
        m = cut_stock([x-.1,x+.1],[-2.6]+[-.2*j for j in reversed(range(12))],
                      [.3+.4*j for j in range(13)],lambda i,j,k:j+k<12)
        _,y,z = m.vertices.T
        low = y<-2.5
        y[low] = -.36-.5*(z[low]-.3)
        yield 'sawbeam',m
    for j in range(12):
        yield 'step',block(-1.5,1.5,-.2*j,.2-.2*j,.3+.4*j,.7+.4*j)
    yield 'toe',block(-1.5,1.5,-2.76,-2.2,5.1,5.32)


def run(h):
    for role,m in matsue_funa.stair():
        if role=='quay':
            break
        m.vertices[:,2] *= 1.5
        if role=='pile':
            m.vertices[m.vertices[:,1]<-11,1] = -29-h
        yield role,m


def landing(x,z,h,length):
    for i in range(round(length*4)):
        yield 'plank',block(x-3,x+3,h-.2,h,z+i/4,z+(i+1)/4)
    for u in (x-1.4,x+1.4):
        yield 'summer',block(u-.18,u+.18,h-.6,h-.2,z,z+length)
        for v in np.linspace(z+.3,z+length-.3,4):
            yield 'stilt',block(u-.18,u+.18,-29,h-.6,v-.18,v+.18)
    for v in np.arange(z+1,z+length,4):
        for u in (x-2.7,x+2.7):
            yield 'standard',block(u-.15,u+.15,h,h+4,v-.15,v+.15)
        yield 'tie',block(x-3,x+3,h+4,h+4.32,v-.14,v+.14)
    yield "ridge",block(x-.22,x+.22,h+6.32,h+6.65,z+3.4,z+length-3.4)
    yield from place(sori(3.6,length/2, 3.4,2,h+4.32,5),x,z+length/2)


def members():
    for r,m in inuyama.members():
        if r=='river' or (r in ('skirt','screen','pale') and m.bounds[0,2]>=14.79 and abs(m.centroid[0])<1):
            continue
        if r.startswith('bluff'):
            m.vertices[:,1] *= 2.5
        yield r,m
    yield 'river',block(-42,42,-30,-28.2,12,76)
    yield 'link',block(-1,1,7.3,7.6,15,23)
    yield 'walk',block(-18,1,7.3,7.6,23,25)
    for x in (-17,-13,-9,-5,-1):
        yield 'stilt',block(x-.24,x+.24,-29,7.3,23.7,24.3)
    yield from landing(-21,22,7.6,10)
    for j in range(4):
        s = (-1)**j
        h,z = 7.6-8*j,29+8*j
        for r,m in place(run(h),-18*s,z,1 if s==1 else 3):
            yield r,m.apply_translation([0,h,0])
        yield from landing(21*s,z-3 if j<3 else z-4,h-8,14 if j<3 else 7)
    yield 'threshold',block(-22.6,-19.4,-24.68,-24.4,56,59.5)
    for r,m in draw():
        yield r,m.apply_translation([-21,-24.6,60])
    yield "landinglip",block(-23,-19,-27.6,-27.36,65,66.1)
    yield "dockstep",block(-23,-19,-27.36,-26.8,65.65,66.1)
    yield 'pontoon',block(-29,29,-28.3,-26.8,66.1,71)
