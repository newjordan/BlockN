"""Imagined Edo calendar academy. Open meridian court, metres, Y up."""
from math import radians
import trimesh
from .kigumi import block, sori, mitesaki, wedged_bent
from .garan import place
from .yakushi import tower
from .tenmon import arc


def rotate(deg):
    return trimesh.transformations.rotation_matrix(radians(deg), [0, 0, 1])


def carriage():
    # Fork around the outer edge of the limb. A square through-peg locks
    # both cheeks to the alidade; leave the drive open in all three layers.
    for role, a, b, z, end in [('alidade', .36, 11.6, -.76, -.5),
                                ('shoe', 10.75, 11.6, -.5, .5),
                                ('heel', 9.6, 11.6, .5, .76)]:
        for x, u, y, v in [(a,11,-.22,.22),(11.22,b,-.22,.22),
                           (11,11.22,-.22,-.11),(11,11.22,.11,.22)]:
            yield role, block(x,u,y,v,z,end)
    yield 'drawpeg', block(11,11.22,-.11,.11,-.99,.94)
    # Ten intervals over nine degrees: coincidence gives tenths of a degree.
    for i in range(10):
        yield 'vernier', arc(10.38,.72,.12,radians(.9*i),radians(.9*(i+1))).apply_translation([0,0,-.82])
    for i in range(11):
        yield 'index', block(10.02,10.64 if i%5==0 else 10.35,-.018,.018,-.94,-.88).apply_transform(rotate(.9*i))
    yield 'eye', trimesh.creation.annulus(.19,.36,.26,sections=48).apply_translation([0,0,-.63])
    for x in (1,9):
        yield 'sight', block(x,x+.12,-.045,.045,-1.25,-.76)


def quadrant(angle=36.4):
    if not 2 <= angle <= 81:
        raise ValueError('keep the shoe and full vernier on the limb')
    yield 'axle', trimesh.creation.cylinder(radius=.18,height=2.4,sections=48)
    yield 'boss', trimesh.creation.annulus(.18,.68,.5,sections=48)
    for i in range(90):
        yield 'limb', arc(10,1.4,.5,radians(i),radians(i+1))
    for i in range(91):
        yield 'graduation', block(9.36 if i%5==0 else 9.68,10,-.019,.019,-.32,-.25).apply_transform(rotate(i))
    for i in range(0,91,10):
        yield 'radius', block(.68,9.3,-.1,.1,-.15,.15).apply_transform(rotate(i))
    for role,m in carriage():
        yield role,m.apply_transform(rotate(angle))


def hall():
    # Fifteen open tiers of seats rise behind the instrument.
    for j in range(30):
        z = 2+j*.25
        y = 3+.25*(j//2)
        yield 'bench',block(-9,9,y-.16,y,z,z+.25)
        for x in range(-8,9,4):
            yield 'stool',block(x-.13,x+.13,2.8,y-.16,z+.03,z+.22)
    for j in range(56):
        yield 'board',block(-14+j*.5,-13.5+j*.5,2.6,2.8,-12,12)
    for z in range(-11,12,2):
        yield 'joist',block(-14,14,2.2,2.6,z-.2,z+.2)
        for x in range(-12,13,4):
            yield 'ishi',block(x-.6,x+.6,0,.4,z-.6,z+.6)
            yield 'pier',block(x-.3,x+.3,.4,2.2,z-.3,z+.3)
    for i in range(14):
        yield 'tread',block(-5,5,0,.2*(i+1),-17.6+.4*i,-17.2+.4*i)
    for z in (-10,10):
        yield from wedged_bent(12,z,2.8,16)
        for x in range(-12,13,4):
            if abs(x)<12:
                yield 'pillar',block(x-.27,x+.27,2.8,16,z-.27,z+.27)
            yield from mitesaki(x,16,z,1 if z>0 else -1)
        yield 'wallplate',block(-13,13,17.8,18.3,z-.24,z+.24)
    for x in (-12,12):
        yield 'tie',block(x-.22,x+.22,17.8,18.3,-9.76,9.76)
    yield from sori(15,13,6,3.2,17.62,16)
    for z in (-7,7):
        yield 'ridge',block(-9,9,20.82,21.18,z-.18,z+.18)
    for x in (-9,9):
        yield 'ridge',block(x-.18,x+.18,20.82,21.18,-6.82,6.82)


def members(angle=36.4):
    for x in (-26,26):
        yield from place(tower(),x,0)
    yield from hall()
    for x in (-5,5):
        yield 'standard',block(x-.39,x+.39,2.8,5.75,.25,1.15)
    for a,b in ((-5.5,-5.19),(-4.81,5.5)):
        yield 'rest',block(a,b,5.75,6.25,.25,1.15)
    for a,b in ((5.75,5.81),(6.19,6.25)):
        yield 'rest',block(-5.19,-4.81,a,b,.25,1.15)
    yield 'backstay',block(-5,-4.55,6.25,16.5,.25,.7)
    for role,m in quadrant(angle):
        yield role,m.apply_translation([-5,6,0])
