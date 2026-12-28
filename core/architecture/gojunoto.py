"""Five-storey suspended-heart pagoda study. Metres, Y up."""
from math import pi
import numpy as np
import trimesh
from .kigumi import block, mitesaki, sori, wedged_bent
from .timberwright import through_bent
from .yumedono import drum


def suspension():
    # Use the pierced right upright as a single pendant. The pin bears on
    # both saddles; gravity closes the upper (not lower) mortise cheek.
    _, mast, _ = through_bent(1.8, 0, 1.38, 44, 41, post_width=1.2,
                             depth=1.2, rise=.65, tongue=.48)
    yield 'shinbashira', mast.apply_translation([-1.2, 0, 0])
    yield 'pin', block(-2.65, 2.65, 41, 41.65, -.24, .24)
    for x in (-2, 2):
        yield 'saddle', block(x-.34,x+.34,40.3,41,-2.45,2.45)
        for z in (-2, 2):
            yield 'heartpost', block(x-.3,x+.3,33,40.3,z-.3,z+.3)


def sorin():
    yield 'spire', drum(.19,44,55)
    yield 'lotus', drum(1.13,44,44.48)
    for i in range(9):
        h, r = 45+i*.86, 1.63-.105*i
        rim = trimesh.creation.annulus(r-.14,r,.18,sections=48)
        rim.apply_transform(trimesh.transformations.rotation_matrix(pi/2,[1,0,0]))
        yield 'kurin', rim.apply_translation([0,h,0])
        for j in range(4):
            spoke = block(.19,r-.14,h-.055,h+.055,-.05,.05)
            yield 'spoke', spoke.apply_transform(trimesh.transformations.rotation_matrix(j*pi/2,[0,1,0]))
    for h,r in ((53,.45),(53.7,.29),(54.4,.34)):
        yield 'lotus', drum(r,h,h+.24)
    yield 'hoju', trimesh.creation.icosphere(2,.61).apply_translation([0,55.5,0])


def front(a,y):
    for x in (-a/3,a/3):
        yield 'pillar', block(x-.22,x+.22,y,y+4,-a-.22,-a+.22)
    for x in (-a,-a/3,a/3):
        yield from mitesaki(x,y+4,-a,-1)
    for r in (a,a+1.8):
        yield 'keta', block(-r,r,y+5.8,y+6.16,-r-.18,-r+.18)
    for side in (-1,1):
        l,r = sorted((side*(a-.2),side*(a/3+.22)))
        yield 'plaster', block(l,r,y,y+3.35,-a-.06,-a+.06)
        for x in np.linspace(l,r-.06,15):
            yield 'renji', block(x,x+.06,y+.64,y+3,-a-.14,-a-.06)
        for h in (.52,3):
            yield 'sill', block(l,r,y+h,y+h+.12,-a-.18,-a-.06)
    for j in range(16):
        w = (a/3-.22)/8
        x = (j-8)*w
        yield 'door', block(x,x+w,y,y+3.35,-a-.08,-a+.08)
    for h in (.4,1.7,2.9):
        yield 'strap', block(-a/3+.22,a/3-.22,y+h,y+h+.11,-a-.12,-a-.08)
    for j in range(1,32):
        x = (j/16-1)*(a+.68)
        yield 'railpost', block(x-.05,x+.05,y,y+.94,-a-.73,-a-.63)
    for h in (.28,.94):
        yield 'rail', block(-a-.68,a+.68,y+h,y+h+.1,-a-.77,-a-.59)


def transfer(a,y):
    # Inner bents carry two deep longitudinal plates. Short trimmers leave
    # a continuous 1.8 m well around the hanging 1.2 m square trunk.
    for z in (-2,2):
        yield from wedged_bent(2,z,y,y+6.6)
    for x in (-2,2):
        yield 'summer', block(x-.27,x+.27,y+6.6,y+7.26,-a-.1,a+.1)
    for z in (-a,a):
        for x in (-2,2):
            yield 'stool', block(x-.22,x+.22,y+6.16,y+6.6,z-.1,z+.1)
    for j in range(-16,17):
        z = j*a/16
        spans = [(-a,-.9),(.9,a)] if abs(z)<1 else [(-a,a)]
        for l,r in spans:
            yield 'joist', block(l,r,y+7.26,y+7.8,z-.09,z+.09)
    for j in range(-20,20):
        x = j*a/20
        spans = [(-a,-.9),(.9,a)] if abs(x+a/40)<1 else [(-a,a)]
        for l,r in spans:
            yield 'board', block(x,x+a/20,y+7.8,y+8,l,r)


def members():
    for i in range(4):
        a = 10-i*.55
        yield 'ishi', block(-a,a,i*.25,(i+1)*.25,-a,a)
    yield from suspension()
    for i in range(5):
        y, a = 1+i*8, 7-i*.75
        # Two opposed through-tied bents; rotate only the infill and brackets.
        for z in (-a,a):
            yield from wedged_bent(a,z,y,y+4)
        for x in (-a,a):
            yield 'nuki', block(x-.1,x+.1,y+3.35,y+3.61,-a+.2,a-.2)
        for j in range(4):
            turn = trimesh.transformations.rotation_matrix(j*pi/2,[0,1,0])
            for role,m in front(a,y):
                yield role,m.apply_transform(turn)
        if i<4:
            yield from transfer(a,y)
            yield from sori(a+3.2,a+3.2,4.1,1.65,y+6,16)
        else:
            yield from sori(a+3.2,a+3.2,a+2.6,4.8,y+6,26)
    yield from sorin()
