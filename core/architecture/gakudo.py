"""Garden music court, pond south. Performance deck and pontoon walk at +900 mm."""
import numpy as np
import trimesh
from core.architectural_geometry import extrude_profile
from .garan import place
from .itsukushima import fence
from .kigumi import block, sori, mitesaki, wedged_bent
from .phoenix import passage, pavilion, phoenix


def ceiling():
    # Mill up from below on the longitudinal family; down from above on the other.
    for cross, span, count in [(False,10,7),(True,8,9)]:
        edge = [(-span,0)]
        for j in range(1-span,span):
            edge.extend([(j-.09,0),(j-.09,.16),(j+.09,.16),(j+.09,0)])
        rib = extrude_profile(
            edge+[(span,0),(span,.32),(-span,.32)],.18)
        for i in range(-count,count+1):
            m = rib.copy()
            if cross:
                m.vertices[:] = m.vertices[:,[2,1,0]]*[1,-1,1]+[i,8.32,0]
            else:
                m.apply_translation([0,8,i])
            yield 'crossrib' if cross else 'rib',m
    for x in range(-10,10):
        for z in range(-8,8):
            yield 'paper',block(x,x+1,8.32,8.39,z,z+1)
            yield 'gilt',block(x+.4,x+.6,8.28,8.32,z+.4,z+.6)


def hall():
    for z in (-8.2,-4,0,4,8.2):
        for x in range(-10,11,5):
            yield 'ishi',block(x-.6,x+.6,0,.38,z-.6,z+.6)
        yield 'bearer',block(-11,11,.38,.6,z-.3,z+.3)
        yield from wedged_bent(10.2,z,.9,8.26)
        for x in (-10.2,10.2):
            yield from mitesaki(x,8.26,z,1 if z>=0 else -1)
    for i in range(44):
        x = -10.75+i*.5
        yield 'joist',block(x-.1,x+.1,.6,.78,-9,9)
    for i in range(72):
        z = -9+i*.25
        yield 'board',block(-11,11,.78,.9,z,z+.25)
    # Side bents support ledges just inside the posts. Interior nuki lie below lattice.
    for s in (-1,1):
        x,z = 9.88*s,7.88*s
        yield 'ledge',block(x-.12,x+.12,7.87,8,-8.4,8.4)
        yield 'ledge',block(-9.76,9.76,7.87,8,z-.12,z+.12)
        for x in (-7,-4,4,7):
            yield 'hashira',block(x-.2,x+.2,.9,7.61,s*8.2-.2,s*8.2+.2)
            yield 'hashira',block(x-.2,x+.2,7.87,8.26,s*8.2-.2,s*8.2+.2)
            yield from mitesaki(x,8.26,s*8.2,s)
        yield 'plate',block(-11,11,10.06,10.35,s*8.2-.2,s*8.2+.2)
    for x in (-9.5,9.5):
        for z in (-7.88,7.88):
            yield 'corbel',block(x-.16,x+.16,7.87,8,min(np.sign(z)*8,z*1.05),max(np.sign(z)*8,z*1.05))
    yield from ceiling()
    yield from sori(13,11,4,2.35,10.2,16)
    for x in (-8,-4,0,4,8):
        yield 'truss',block(x-.18,x+.18,10.35,10.75,-8.4,8.4)
        for z in (-6,6):
            yield 'lantern',block(x-.18,x+.18,10.75,14.5,z-.18,z+.18)
            yield from mitesaki(x,14.5,z,np.sign(z))
    for z in (-6,6):
        yield 'plate',block(-9,9,16.3,16.6,z-.2,z+.2)
        for i in range(-64,65):
            x = i*.125
            yield 'renji',block(x-.034,x+.034,12.55,14.5,z-.26,z-.18)
    yield from sori(11,9,8.7,5,15.7,26)
    yield 'ridge',block(-3,3,20.7,21.14,-.3,.3)
    for s in (-1,1):
        for role,m in place(phoenix(),s*2,0,0 if s>0 else 2):
            yield role,m.apply_translation([0,21.14,0])


def bridge():
    for z in range(-31,-9,4):
        yield 'float',block(-2.6,2.6,-.4,.34,z-.68,z+.68)
        yield 'capbeam',block(-2.3,2.3,.34,.52,z-.24,z+.24)
    for x in (-1.8,-.6,.6,1.8):
        yield 'runner',block(x-.12,x+.12,.52,.78,-33,-9)
    for i in range(96):
        z = -33+i*.25
        yield 'walk',block(-2,2,.78,.9,z,z+.25)
    for x in (-1.9,1.9):
        for role,m in place(fence(24),x,-33,1):
            yield role,m.apply_translation([0,.9,0])


def music_tower():
    yield from pavilion()
    for x in (-1.24,1.24):
        yield 'stand',block(x-.1,x+.1,4.9,7.4,-.14,.14)
        yield 'axle',block(min(np.sign(x)*1.14,np.sign(x)*1),max(np.sign(x)*1.14,np.sign(x)*1),6.9,7.1,-.1,.1)
    for z,r,d in [(0,1,.9),(-.49,1.06,.08),(.49,1.06,.08)]:
        drum = trimesh.creation.cylinder(radius=r,height=d,sections=48)
        yield 'skin' if z else 'barrel',drum.apply_translation([0,7,z])


def members():
    yield 'pond',block(-39,39,-1.1,0,-35,14)
    yield from hall()
    yield from bridge()
    for s in (-1,1):
        yield from place(passage(16,upper=False),11*s,0,0 if s>0 else 2)
        yield from place(music_tower(),31*s,0)
