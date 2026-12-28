"""Nara lecture court study. Open south aisle; nine bays of paired kaerumata."""
import numpy as np
from core.architectural_geometry import extrude_profile
from . import garan, horyuji, kondo
from .kigumi import block, mitesaki, sori


def rainbow():
    """A cambered soffit with two open housings and shouldered frog feet."""
    soffit = [(x, .42*np.cos(np.pi*x/5)**2) for x in np.linspace(-2.5,2.5,33)]
    seats = [(3,1.02)]
    for x in (1.72,-1.72):
        seats.extend([(x+.16,1.02),(x+.16,.74),(x-.16,.74),(x-.16,1.02)])
    yield 'koryo', extrude_profile([(-3,0),*soffit,(3,0),*seats,(-3,1.02)],.56)
    # Reverse curves spring from broad heels and meet along a vertical crown seam.
    leg = [(1.56,.74),(1.88,.74),(1.88,1.02),(2.36,1.02),(2.36,1.18),
           (1.98,1.32),(1.7,1.61),(1.48,1.98),(1.19,2.19),(.75,2.26),
           (.54,2.4),(.54,2.54),(0,2.54),(0,2.03),(.32,1.9),(.84,1.86),
           (1.1,1.74),(1.31,1.43),(1.38,1.25),(1.2,1.17),(1.2,1.02),(1.56,1.02)]
    for side in (-1,1):
        yield 'frog', extrude_profile([(side*x,y) for x,y in leg],.56)
    yield 'crown', block(-.72,.72,2.54,2.8,-.42,.42)


def hall():
    axes = range(-27,28,6)
    yield 'ishi', block(-30,30,0,1.2,-15,15)
    for i in range(80):
        z = -15+i*.375
        yield 'board', block(-30,30,1.2,1.4,z,z+.375)
    for i in range(8):
        yield 'tread', block(-9,9,0,.175*(i+1),-19+i*.5,-18.5+i*.5)
    for z in range(-12,13,6):
        for x in axes:
            yield 'pad', block(x-.65,x+.65,1.4,1.7,z-.65,z+.65)
            yield 'entasis', horyuji.column(1.7,7.8).apply_translation([x,0,z])
            yield from mitesaki(x,7.8,z,1 if z>=0 else -1)
            yield 'abacus', block(x-.55,x+.55,9.6,10,z-.44,z+.44)
        for x in range(-24,25,6):
            for role,m in rainbow():
                yield role,m.apply_translation([x,10,z])
            if z in (-6,12) and (z==12 or abs(x)>6):
                yield 'paper', block(x-2.54,x+2.54,1.4,7.8,z-.1,z+.1)
                for j in range(-9,10):
                    a = x+j*.27
                    yield 'renji', block(a-.04,a+.04,1.4,7.8,z-.2,z-.1)
                for y in (2,4,6,7.6):
                    yield 'rail', block(x-2.54,x+2.54,y,y+.14,z-.3,z-.2)
        yield 'keta', block(-28,28,12.8,13.2,z-.28,z+.28)
    for side in (-1,1):
        x = side*27
        for z in (-3,3,9):
            yield 'plaster', block(x-.14,x+.14,1.4,7.8,z-2.54,z+2.54)
    # Shorten each upper purlin as the hips converge towards the ridge.
    for x in range(-24,25,6):
        yield 'tie', block(x-.24,x+.24,13.2,13.64,-14,14)
    for z in (-12,-9,-6,-3,0,3,6,9,12):
        t = min(1,(16-abs(z))/15.5)
        seat = 13.82+8*(.48*t+.52*t*t)
        half = 32-15.5*t
        for x in range(-24,25,6):
            if abs(x)<half-.5:
                yield 'strut', block(x-.18,x+.18,13.64,seat-.4,z-.18,z+.18)
        yield 'purlin', block(-half,half,seat-.4,seat,z-.22,z+.22)
    yield from sori(32,16,15.5,8,14,24)
    yield 'ridge', block(-16.5,16.5,21.82,22.9,-.5,.5)
    for i in range(5):
        w = 10-i*.45
        yield 'dais', block(-w,w,1.4+i*.2,1.6+i*.2,6.6+i*.25,11.4-i*.25)
    for x in (-6,0,6):
        for a in (-1,1):
            yield 'desk', block(x+1.5*a-.1,x+1.5*a+.1,2.4,3.3,8,9)
        yield 'gilt', block(x-2,x+2,3.3,3.48,7.8,9.2)


def members():
    yield 'gravel', block(-40,40,-.25,0,-24,56)
    yield from hall()
    yield from garan.place(kondo.members(),0,37)
    for side in (-1,1):
        yield from garan.place(garan.gallery(-32,32),side*36,14,1)
