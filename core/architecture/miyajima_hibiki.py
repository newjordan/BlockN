"""Imagined three-stage Itsukushima festival basin. Y up, metres at low tide."""
import numpy as np
import trimesh
from . import akinoh, sanmon
from .garan import place
from .kigumi import block
from .woolhall import cut_stock
from .takamatsu_tsuki import walk


CENTRES = (-4.8,-2.4,0,2.4,4.8)


def suspension(depth):
    """Four split keys in two hanging straps; the jar bears only on the shoe."""
    for z in (-.76,.76):
        yield 'strap',cut_stock([-.12,-.055,.055,.12],[-2.54,-2.42,-2.28,-.46,-.32,-.21],
                               [z-.09,z+.09],lambda i,j,k:i!=1 or j not in (1,3))
        for y in (-2.42,-.46):
            for d in (-1,1):
                m = block(-.055,.055,y+.035*(1+d),y+.07+.035*(1+d),z-.35,z+.35)
                v = m.vertices
                mid = np.isclose(v[:,1],y+.07)
                v[mid,1] += np.sign(z)*.14*(v[mid,2]-z)
                yield 'draw' if d>0 else 'bed',m
    yield 'shoe',cut_stock([-.34,-.12,.12,.34],[-2.28,-2.1],[-1,-.85,-.67,.67,.85,1],
                           lambda i,j,k:i!=1 or k not in (1,3))
    # Turn the clay wall and hollow neck as one closed shell, open at the lip.
    profile = [(0,0),(.27,0),(.5,.28),(.53,depth-.39),(.21,depth-.13),(.24,depth),
               (.16,depth),(.14,depth-.16),(.46,depth-.42),(.43,.31),(.22,.07),(0,.07)]
    jar = trimesh.creation.revolve(profile,sections=36)
    jar.vertices[:] = jar.vertices[:,[0,2,1]]*[1,1,-1]+[0,-2.1,0]
    yield 'clay',jar


def bank(row):
    xs = [-6.3,*(x+t for x in CENTRES for t in (-.12,.12)),6.3]
    for z in (-.76,.76):
        yield 'joist',cut_stock(xs,[-.86,-.46],[z-.2,z-.09,z+.09,z+.2],
                                lambda i,j,k:i%2==0 or k!=1)
    for i,x in enumerate(CENTRES):
        yield from place(suspension(1.08+.12*((i+row)%5)),x,0)


def theatre():
    for j,z in enumerate(CENTRES):
        yield from place(bank(j),0,z)
    for u in (-6,*np.arange(-5.4,6,1.2),6):
        # Spring rails must miss the exposed heads of all tenons.
        yield 'spring',block(u-.07,u+.07,-.46,-.12,-6.3,6.3)
    for x in np.linspace(-6,6,6):
        yield 'girder',block(x-.16,x+.16,-1.3,-.86,-6.3,6.3)
        for z in (-6,-2,2,6):
            yield 'pile',block(x-.21,x+.21,-5,-1.3,z-.21,z+.21)
    for j in range(63):
        yield 'board',block(-6.3,6.3,-.12,0,j*.2-6.3,j*.2-6.1)
    yield from akinoh.roof(6,6,6,28)
    # Mirror wall with a stepped, windswept pine relief; side entrances stay clear.
    for i in range(-16,16):
        yield 'cedar',block(i/4,i/4+.25,0,5.56,5.88,6)
    for i in range(16):
        u = np.sin(i*.51)*.61
        yield 'trunk',block(u-.34,u+.34,i*.3,i*.3+.3,5.65,5.88)
        if i in (5,9,12,15):
            for k in range(i-17,18-i):
                x = u+k*.26
                yield 'pine',block(x-.13,x+.13,i*.3,i*.3+.56-.024*abs(k),5.48,5.65)


def members():
    yield 'sea',block(-58,58,-5,-3.45,-14,44)
    for x in (-42.6,0,42.6):
        yield from place(theatre(),x,0)
    for s in (-1,1):
        yield from place(akinoh.bridge(),0,2,0 if s<0 else 2)
        yield from place(akinoh.hall(10,8),42.6*s,30)
        yield from place(walk(17),42.6*s,6.3,scale=16.7/17)
        yield from place(walk(16),31.6 if s>0 else -16,30,1,15.6/16)
    for i in range(128):
        yield 'board',block(i/4-16,i/4-15.75,-.2,0,22,38)
    for z in range(23,38,2):
        yield 'beam',block(-16,16,-.85,-.2,z-.27,z+.27)
        for x in sanmon.AXES:
            yield 'pile',block(x-.36,x+.36,-5,-.85,z-.36,z+.36)
    yield from place(sanmon.members(),0,30)
