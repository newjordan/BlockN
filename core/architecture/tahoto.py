"""Twin scripture precinct: square to round tahōtō and the revolving archive."""
from math import pi
import numpy as np
import trimesh
from . import kyozo
from .kigumi import _U, _V, _W, block, solid, mitesaki
from .yumedono import drum


def shell():
    # Kamebara: lime-plastered turtle belly, lofted with 64 radial seams.
    profile = [(12,5.6),(13,5.52),(13.9,5.24),(14.7,4.75),(15.3,4)]
    for (a,r),(b,s) in zip(profile,profile[1:]):
        radius = r+(s-r)*_V-.24*_W
        t = (_U-.5)*pi/32
        yield 'plaster',solid(np.column_stack((radius*np.sin(t),a+(b-a)*_V,-radius*np.cos(t))))
    yield 'lacquer', block(-.19,.19,15.3,16.22,-4,-3.78)
    yield "lacquer", block(-.19,.19,16.5,21,-4,-3.78)
    for y in (15.6,16.3,20.6):
        yield 'gilt',block(-.20,.20,y,y+.09,-4.06,-4)


def upper_face():
    for x in (-3,-1,1,3):
        yield 'pillar',block(x-.2,x+.2,16.5,21,-4.5,-4.1)
        yield from mitesaki(x,21,-4.3,-1)
    for i in range(-8,9):
        x = i*.65
        yield 'baluster',block(x-.065,x+.065,16.5,17.57,-5.78,-5.62)
    for y in (16.62,17,17.57):
        yield 'lacquer',block(-5.8,5.8,y,y+.12,-5.8,-5.6)
    for r in (4.3,6.1):
        yield 'plate',block(-r,r,22.8,23.12,-r-.2,-r+.2)


def tower():
    yield from kyozo.hall()
    yield 'shinbashira',drum(.52,1,31.6)
    for s in (-1,1):
        for x in (-4,4):
            yield 'corepost',block(x-.28,x+.28,1,15.8,s*3-.28,s*3+.28)
            yield 'girder',block(x-.22,x+.22,15.8,16.22,s*3-2.99,s*3+2.99)
    yield from kyozo.seated_roof(12,6.5,3.1,9.1,21,(9,10.8),9.12)
    for i in range(64):
        yield from kyozo.turn(shell(),i*pi/32)
    for i in range(4):
        yield from kyozo.turn(upper_face(),i*pi/2)
        yield 'deck',block(-6,6,16.22,16.5,i*3-6,i*3-3)
    yield from kyozo.seated_roof(8.7,8,7.8,22.45,28,(4.3,6.1),23.12)
    yield 'crown',block(-.78,.78,30.25,31.4,-.78,.78)
    yield 'spire',drum(.17,31.4,40)
    for i in range(9):
        y = 32+i*.7
        yield 'gilt',drum(1.48-.1*i,y,y+.18)
    yield 'jewel',trimesh.creation.icosphere(2,.56).apply_translation([0,40.56,0])


def members(angle=0):
    yield from tower()
    for role,m in kyozo.members(angle):
        yield role,m.apply_translation([33,0,5])
