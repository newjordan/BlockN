"""Chichibu-inspired night kabuki avenue. Conjectural counter-sliding stage jacks.
Metres, Y up. External haulage; insert solid stops before slewing.
"""
from math import pi
from . import sanmon
from .chichibu import pavilion, roundwood, spin
from .garan import place
from .kigumi import block
from .nagahama import SIGNS, roof


def saddle(travel, angle=0):
    if not 0 <= travel <= .6 or not 0 <= angle <= pi/2 or (angle and travel != .6):
        raise ValueError('raise fully before turning')
    h = .4*travel
    yield 'bed',block(-1.1,1.1,0,.1,-1.3,1.3)
    yield 'spine',block(-.1,.1,.1,.68,-1.3,1.3)
    for s in SIGNS:
        # Local +Z is the thick end. A stopped channel doubles as a cap guide.
        def orient(m):
            m.vertices[:,[0,2]] *= s
            return m
        yield 'fence',orient(block(.84,1.1,.1,.68,-1.3,1.3))
        for t in SIGNS:
            a,b = sorted((.86*t,1.3*t))
            yield 'horn',orient(block(.84,1.1,.68,1.25,a,b))
        yield 'abutment',orient(block(.1,.84,.1,.66,1.1,1.3))
        m = block(.1,.84,.1,.39,-.5,1.1)
        top = m.vertices[:,1]>.2
        m.vertices[top,1] += .4*m.vertices[top,2]
        yield 'slide',orient(m.apply_translation([0,0,-travel]))
        m = block(.1,.84,.39+h,.86+h,-.5,.5)
        m.vertices[~top,1] += .4*m.vertices[~top,2]
        yield 'shoe',orient(m)
        if travel==.6:
            yield 'stop',orient(block(.1,.84,.1,.66,.5,1.1))
    yield 'capbeam',block(-1.1,1.1,.86+h,.96+h,-.86,.86)
    yield 'thrust',roundwood(.85,.14,0,.96+h,0)
    yield 'journal',roundwood(.26,.26,0,1.1+h,0)
    yield 'race',roundwood(.85,.26,0,1.1+h,0,.264).apply_transform(spin(angle))
    yield 'bolster',block(-2,2,1.36+h,1.76+h,-.75,.75).apply_transform(spin(angle))


def grandstand():
    for x in (-4,0,4):
        for z in (-3,0,3):
            yield 'post',block(x-.18,x+.18,0,10,z-.18,z+.18)
        yield 'tie',block(x-.2,x+.2,10,10.34,-3.6,3.6)
    for y in (.36,5.2):
        for z in (-3,0,3):
            yield 'nuki',block(-4.4,4.4,y-.36,y,z-.16,z+.16)
        for j in range(32):
            yield 'board',block(j/4-4,j/4-3.75,y,y+.14,-3.5,3.5)
        for j in range(6):
            x = j-3
            b = y+.14+j*.38
            yield 'tier',block(x,x+1,y+.14,b+.38,-3,3)
            for i in range(8):
                yield 'mat',block(x+.06,x+.94,b+.38,b+.43,.75*i-3,.75*i-2.28)
        for j in range(40):
            z = .17*j-3.32
            yield 'gold',block(-4,-3.92,y+.14,y+1,z,z+.06)
        yield 'red',block(-4.1,-3.86,y+1,y+1.18,-3.5,3.5)
    yield from roof(5.3,3.5,10.34,3.8,24,36)


def members():
    yield 'street',block(-24,24,-.32,0,-30,53)
    yield from place(sanmon.members(),0,41)
    for side in SIGNS:
        for i,z in enumerate((-21,-7,7,21)):
            x = side*6
            d = .6 if i else 0
            angle = i*pi/6
            yield from place(saddle(d,angle),x,z)
            for role,m in pavilion(i%2,('jade','plum','blue','red')[i]):
                yield role,m.apply_transform(spin(angle)).apply_translation([x,.4*d,z])
        for j in range(8):
            yield from place(grandstand(),17*side,7*j-24.5,turn=1-side)
