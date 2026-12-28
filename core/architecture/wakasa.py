"""Wakasa tide offering shrine. Imagined stepped brine procession, metres Y up."""
from math import cos, sin
import trimesh
from .garan import place
from .kigumi import block, mitesaki, sori, wedged_bent
from .shinchi import eye
from .stave import _round_stock as rod


STOPS = (-.4, 0, .4)


def gate(angle, locked=True):
    """Withdraw the round key towards -Z before rocking the open pouring lip."""
    if locked and angle not in STOPS:
        raise ValueError('between detents')
    pose = trimesh.transformations.rotation_matrix(angle,[0,0,1])
    yield 'axle',trimesh.creation.cylinder(.118,2.8,sections=24)
    for s,name in [(-1,'port'),(1,'starboard')]:
        yield name,eye(.36).apply_translation([0,0,1.1*s])
    yield 'barrel',eye(1.76).apply_transform(pose)
    yield 'lip',block(-2.9,-.32,-.32,-.12,-.88,.88).apply_transform(pose)
    for s,name in [(-1,'left'),(1,'right')]:
        yield name,block(-2.9,-.32,-.12,.32,.78*s-.1,.78*s+.1).apply_transform(pose)
    yield 'handle',block(.32,1.68,-.16,.16,-.88,-.52).apply_transform(pose)
    yield 'latch',eye(.36).apply_translation([2,0,-.7]).apply_transform(pose)
    for i,a in enumerate(STOPS):
        yield 'stop'+str(i),eye(.36).apply_translation([2*cos(a),2*sin(a),-1.1])
    if locked:
        yield 'key',trimesh.creation.cylinder(.118,1.16,sections=24).apply_translation(
            [2*cos(angle),2*sin(angle),-.94])


def terrace(level):
    y = 3+level*6
    for z in range(-36,37,4):
        yield from wedged_bent(3,z,0,y+7)
        for x in (-3,3):
            yield 'sleeper',block(x-.25,x+.25,y-.64,y-.2,z-2,z+2)
            yield 'masu',block(x-.3,x+.3,y+7,y+7.36,z-.3,z+.3)
            for k in range(level+1 if z<36 else 0):
                b = y-6*k
                yield 'brace',rod((x,b-2.75,z),(x,b-.64,z+4),.1)
        yield 'tie',block(-4,4,y+7.36,y+7.72,z-.16,z+.16)
        yield 'king',block(-.18,.18,y+7.72,y+11.82,z-.18,z+.18)
        for s in (-1,1):
            yield 'strut',rod((s*3,y+7.72,z),(0,y+10.6,z),.14)
    for i in range(240):
        z = -36+i*.3
        yield 'board',block(-4,4,y-.2,y,z,z+.3)
    for j in range(-5,6):
        z = 6*j
        for role,m in gate(STOPS[(j+level+1)%3]):
            yield role,m.apply_translation([0,y+2, z])
        for d in (-1.1,1.1):
            yield 'pedestal',block(-.32,.32,y,y+1.68,z+d-.18,z+d+.18)
        yield 'rack',block(2.32,2.6,y,y+3.4,z-1.28,z-.92)
        for k in (-1,1):
            yield 'seat',block(2*cos(.4)+.32,2.32,y+1.88+k*2*sin(.4),y+2.12+k*2*sin(.4),z-1.28,z-.92)
        # Woven screens straddle each spout, leaving the lower register open.
        for s in (-1,1):
            for i in range(16):
                d = z+s*(1.56+.09*i)
                yield 'reed',block(-3.42,-3.34,y,y+6.5,d-.033,d+.033)
            for k in range(15):
                d = z+2.24*s
                yield 'weft',block(-3.34,-3.2,y+.42*k,y+.42*k+.09,d-.76,d+.76)
    yield 'ridge',block(-.24,.24,y+11.82,y+12.54,-38,38)
    yield from place(sori(37,5,4.9,4,y+8,9),0,0,1)


def beacon():
    yield 'shinbashira',block(-.68,.68,0,73,-.68,.68)
    for i in range(5):
        r,y = 7-i,27+8*i
        for s in (-1,1):
            for j in range(-2,3):
                x = j*r/2
                yield 'pillar',block(x-.28,x+.28,y if i else 0,y+4,r*s-.28,r*s+.28)
                yield from mitesaki(x,y+4,r*s,s)
                if abs(j)<2:
                    yield 'pillar',block(r*s-.28,r*s+.28,y if i else 0,y+4,x-.28,x+.28)
                    yield from place(mitesaki(x,y+4,r*s,s),0,0,1)
            yield 'plate',block(r*s-.2,r*s+.2,y+5.8,y+6.02,-r+.2,r-.2)
            for k in range(-2,3):
                x = k*r/2
                yield 'prop',rod((x,y+6,r*s),(x*.12,y+9.52,.36*s) if i==4 else (x*.6,y+7.76,(r-.9)*s),.15)
            yield 'plate',block(-r-1,r+1,y+5.8,y+6.02,r*s-.2,r*s+.2)
        if i:
            for k in range(-2,3):
                x = k*r/2
                yield 'transfer',block(x-.24,x+.24,y-.72,y-.24,-r-1.3,r+1.3)
        for j in range(-r-1,r+1):
            yield 'board',block(-r-1,r+1,y-.24,y,j,j+1)
        yield from sori(r+3,r+3, r+2.9 if i==4 else 3.8, 4 if i==4 else 2,y+6,10)
    for i in range(9):
        yield 'gilt',rod((0,69.3+i*.4,0),(0,69.5+i*.4,0),1.48-i*.08)


def members():
    yield 'tide',block(-34,56,-1,0,-41,41)
    for i in range(5):
        yield from place(terrace(i),12*i-24,0)
    yield from place(beacon(),42,0)
    for i in range(20):
        yield 'bridge',block(28+i*.3,28.3+i*.3,26.8,27,-2,2)
    for z in (-1.7,1.7):
        yield 'beam',block(27,42,26.3,26.8,z-.2,z+.2)
