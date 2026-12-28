"""Mountain sutra press court. Imagined lever technology, not a historical replica."""
from math import radians
import trimesh
from .garan import place
from .kigumi import block
from .misogi import hall
from .toshiya import tower
from .uto import bored


def fulcrum(angle):
    # Round journal between square stubs. The rotating square eye bears
    # tangentially on the journal; transverse keys trap the two fixed cheeks.
    yield 'journal',trimesh.creation.cylinder(radius=.08,height=.24,sections=48)
    lever = bored(-.11,1.64,-.08,.08,-.11,.11,0).apply_scale([2,2,1])
    turn = trimesh.transformations.rotation_matrix(radians(angle),[0,0,1])
    yield 'lever',lever.apply_transform(turn)
    yield 'shoe',block(.78,1.22,-.52,-.16,-.11,.11).apply_transform(turn)
    for s in (-1,1):
        a,b = sorted((s*.12,s*.32))
        yield 'fork',bored(-.12,.12,-.8,.15,a,b,0).apply_scale([2,2,1])
        stub = bored(-.24,.24,-.08,.08,-.08,.08,0)
        stub.vertices[:] = stub.vertices[:,[2,1,0]]*[-1,1,1]+[0,0,s*.36]
        yield 'stub',stub
        yield 'lock',block(-.19,.19,-.04,.04,s*.36-.04,s*.36+.04)


def press(travel=0):
    if not 0 <= travel <= 1:
        raise ValueError('table outside slide')
    # Lift first, then draw the bed towards the operator.
    for role,m in fulcrum(18 if travel else 0):
        yield role,m.apply_translation([0,1.6,0])
    for x in (.56,1.44):
        for z in (-1.42,.44):
            yield 'leg',block(x-.09,x+.09,0,.68,z-.09,z+.09)
        yield 'runner',block(x-.1,x+.1,.68,.8,-1.6,.6)
        yield 'slide',block(x-.08,x+.08,.8,.86,-.55-travel,.55-travel)
        for d in (-.1,.08):
            yield 'lip',block(x+d,x+d+.02,.8,.85,-1.6,.6)
    yield 'bed',block(.36,1.64,.86,.96,-.56-travel,.56-travel)
    yield 'woodcut',block(.45,1.55,.96,1.04,-.48-travel,.48-travel)
    yield 'paper',block(.41,1.59,1.04,1.05,-.51-travel,.51-travel)
    yield 'platen',block(.48,1.52,1.05,1.08,-.47-travel,.47-travel)


def archive():
    yield from tower()
    for base,r in [(1.2,8),(12.35,6),(19.7,4)]:
        for x in range(2-r,r,3):
            for z in (-r+1,r-1):
                for d in (-.96,.96):
                    yield 'jamb',block(x+d-.04,x+d+.04,base,base+3,z-.45,z+.45)
                for k in range(6):
                    y = base+.48*k
                    yield 'shelf',block(x-.92,x+.92,y,y+.08,z-.45,z+.45)
                    for j in range(8):
                        u = x-.88+.22*j
                        yield 'folio',block(u,u+.18,y+.08,y+.42,z-.39,z+.39)
                        yield 'gilt',block(u+.05,u+.13,y+.42,y+.44,z-.39,z+.39)


def members():
    yield 'ishi',block(-43,43,-4,0,-17,19)
    for i in range(20):
        yield 'approach',block(-5,5,-4,-.2*i,-17.4-.4*i,-17-.4*i)
    for role,m in place(hall(),0,0,1):
        if role not in ('basin','water','rim','tread','landing'):
            yield role,m
    for s in (-1,1):
        yield from place(archive(),31.8*s,4,2 if s<0 else 0)
        for j in range(12):
            a = 14+.4*j
            yield 'tread',block(*sorted((s*a,s*(a+.4))),0,2.36-j*1.16/12,1,7)
        yield 'landing',block(*sorted((12*s,14*s)),2,2.36,1,7)
    for row,z in enumerate((-4,0,4)):
        for i in range(5):
            for role,m in press((i+row)%2):
                yield role,m.apply_translation([4*i-9,2.36,z])
