"""Kiso Kawabi: imagined flood procession under a castle market. Metres, Y up.
Single-pass choreography, not hydrodynamics. Seven lanes run north (+Z).
"""
import numpy as np
from trimesh.creation import annulus
from trimesh.transformations import rotation_matrix
from . import jokamachi as town, tenshukaku
from .akita import rod
from .garan import place
from .kigumi import block
from .woolhall import cut_stock

LANES = range(-30,31,10)


def bearing(w=.07):
    """Replaceable journal shoe in a blind socket. Cross pins miss in height."""
    grid = [-.65,-.25,-w,w,.25,.65]
    y = [-3,-2.1,-1.87-w,-1.87+w,-1.42-w,-1.42+w,-1.1]
    def stock(i,j,k):
        return not (j==2 and k==2 or j==4 and i==2)
    yield 'pile',cut_stock(grid,y,grid,lambda i,j,k:stock(i,j,k) and
                          (j==0 or i in (0,4) or k in (0,4)))
    yield 'shoe',cut_stock(grid[1:-1],y[1:],grid[1:-1],lambda i,j,k:stock(i+1,j+1,k+1))
    yield 'drift',block(-.83,.83,-1.87-w,-1.87+w,-w,w)
    yield 'peg',block(-w,w,-1.42-w,-1.42+w,-.83,.83)
    yield 'journal',rod((0,-1.1,0),(0,-.42,0),.23)
    yield 'capstone',rod((0,-.42,0),(0,-.28,0),.4)


def sweep():
    eye = annulus(.245,.48,height=.68,sections=32).apply_transform(rotation_matrix(np.pi/2,[1,0,0]))
    p = eye.vertices[:,::2]
    outer = np.linalg.norm(p,axis=1)>.4
    p[outer] *= .48/np.abs(p[outer]).max(1)[:,None]
    yield 'eye',eye.apply_translation([0,-.76,0])
    yield 'boom',block(.48,9.25,-1.1,-.42,-.23,.23)
    for i in range(17):
        x = .88+i*.49
        yield 'tooth',block(x-.08,x+.08,-1.63,-1.1,-.12,.12)
        yield 'stripe' if i%2 else 'crest',block(x-.18,x+.18,-.42,-.33,-.19,.19)
    yield 'staff',block(.8,.96,-.33,3,-.07,.07)
    for i in range(12):
        for j in range(16):
            a,b = .96+i*.12,2.9-j*.12
            yield ('sun' if (i-5.5)**2+(j-7.5)**2<17 else 'silk'),block(a,a+.12,b-.12,b,-.02,.02)


def raft():
    for i in range(-4,5):
        x = i*.69
        yield 'bark',rod((x,-.8,-3),(x,-.8,3),.33)
        for s in (-1,1):
            yield 'grain',rod((x,-.8,3*s),(x,-.8,3.04*s),.31)
    for z in (-2,2):
        yield 'binding',block(-3.2,3.2,-.47,-.34,z-.07,z+.07)


def passage(t,i):
    # Open before the bow reaches the hinge, close only after the stern clears the tip.
    u = t-.5*i
    angle = np.pi/2*np.clip(np.minimum(u,11-u)/2,0,1)
    return angle, np.clip(4*u-17,-17,17)


def moving():
    for x in LANES:
        yield from place(sweep(),x-4.5,0)
        yield from place(raft(),x,-17)


def members():
    yield 'river',block(-42,42,-2.96,-.8,-22,22)
    yield 'road',block(-42,42,-3,0,22,78)
    yield from place(tenshukaku.members(),0,61)
    yield from place(town.yaguramon(),0,28)
    for s in (-1,1):
        for i in range(4):
            d = 18+i%3
            yield from place(town.stock(town.machiya,i,(6.6,6,d),loft=True,variation=.75,
                                        shutters='open'),s*(10+7*i),25+d/2)
        yield from place(town.yaguramon(),29*s,51)
    for x in LANES:
        yield from place(bearing(),x-4.5,0)
    for x in range(-35,36,10):
        for z in range(-20,21,4):
            if z:
                yield 'dolphin',rod((x,-3,z),(x,.22,z),.3)
    yield from moving()
