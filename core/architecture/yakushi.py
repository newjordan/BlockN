"""Three true storeys, six eaves: East and West towers of a Nara court."""
from math import pi
import trimesh
from core.architectural_geometry import extrude_profile
from .gojunoto import front, transfer, sorin
from .kigumi import block, sori, wedged_bent


def mast():
    # Each log is a single concave extrusion, including both ends of the
    # middle log. The jog leaves a rectangular transverse drive in the lap.
    def end(y, sign):
        if y in (1, 28):
            return [(-.6,y),(.6,y)]
        h = y+sign*.14
        return [(-.6,y+1),(-.43,y+1),(-.43,y+1.24),(-.2,y+1.24),
                (-.2,h),(.2,h),(.2,y-1.24),(.43,y-1.24),(.43,y-1),(.6,y-1)]

    for role, foot, head in [('root',1,12),('trunk',12,20),('crown',20,28)]:
        yield role, extrude_profile(end(foot,1)+end(head,-1)[::-1],1.2)
    for h in (12,20):
        yield 'drive', block(-.2,.2,h-.14,h+.14,-.81,.81)


def facade(a,y):
    yield from front(a,y)
    # Outboard pentice supported by a separate line of short posts.
    r = a+1.12
    for i in range(-3,3):
        x = r*i/3
        yield 'veranda', block(x-.105,x+.105,y,y+2.24,-r-.105,-r+.105)
        yield 'shoe', block(x-.24,x+.24,y+2.24,y+2.4,-r-.16,-r+.16)
    yield 'plate', block(-r-.14,r-.14,y+2.4,y+2.58,-r-.14,-r+.14)
    yield 'porch', block(-r-.22,a,y-.18,y,-r-.22,-a)
    for i in range(-3,4):
        x = i*a/3
        yield 'outrigger', block(x-.09,x+.09,y-.43,y-.18,-r-.2,-a+.9)


def tower():
    for i in range(4):
        r = 10-.5*i
        yield 'ishi', block(-r,r,i*.25,(i+1)*.25,-r,r)
    yield from mast()
    for i in range(3):
        a,y = 6.5-i,1+8*i
        for z in (-a,a):
            yield from wedged_bent(a,z,y,y+4)
        for j in range(4):
            turn = trimesh.transformations.rotation_matrix(j*pi/2,[0,1,0])
            for role,m in facade(a,y):
                if i or role not in ('porch','outrigger','rail','railpost'):
                    yield role,m.apply_transform(turn)
        yield from sori(a+1.86,a+1.86,1.7,.97,y+2.5,7)
        if i<2:
            yield from transfer(a,y)
            yield from sori(a+3.25,a+3.25,4.25,1.84,y+6,16)
        else:
            yield from sori(a+3.25,a+3.25,a+2.65,4.84,y+6,24)
    for role,m in sorin():
        yield role,m.apply_translation([0,-16,0])


def members():
    for role,m in tower():
        yield role,m.copy().apply_translation([-16,0,0])
        yield role,m.apply_translation([16,0,0])
    for j in range(-24,25):
        for i in range(-3,3):
            yield 'approach', block(i,i+1,-.16,0,j,j+1)
