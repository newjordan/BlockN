"""Owari Taka — imaginary vaulting dolls on festival towers. Metres, Y up."""
import numpy as np
from core.architectural_geometry import extrude_profile
from . import renritsu
from .garan import place
from .gion_hashigo import eye
from .inuyama_kuruma import color, oval, pin
from .kigumi import block
from .yamahoko import float_frame

SITES = [(20+20*i,13.68,-40+2*abs(i)) for i in range(-3,4)]
TIP = np.array([0,5.4,0])


def wrist(flare=.036):
    # Two axial butterflies capture both halves without piercing the bore.
    wide = .045+flare
    left = [(-.35-.045,0),(-.35-wide,.18),(-.35+wide,.18),(-.35+.045,0)]
    top = [(-.52,0),*left]
    top.extend((.175*np.cos(a),.175*np.sin(a)) for a in np.linspace(np.pi,0,25))
    top.extend([(-x,y) for x,y in reversed(left)])
    top.extend([(.52,0),(.52,.32),(-.52,.32)])
    yield 'bonnet',extrude_profile(top,.36)
    yield 'palm',extrude_profile([(x,-y) for x,y in top],.36)
    for s in (-1,1):
        key = left+[(x,-y) for x,y in reversed(left[1:3])]
        yield 'butterfly',extrude_profile([(s*x,y) for x,y in key],.44)


def poles():
    yield 'handle',pin(-1.83,1.83,.17).apply_translation(TIP)
    for s in (-1,1):
        z = s*1.53
        for h,r in [(0,.206),(5.4,.17)]:
            m = eye(z,.19,r,.33)
            m.vertices[:] = m.vertices[:,[1,2,0]]
            yield 'socket',m.apply_translation([0,h,0])
        yield 'bamboo',block(-.18,.18,.33,5.07,z-.18,z+.18)
        for y in np.linspace(.48,4.86,14):
            for side in (-1,1):
                yield 'gilt',block(-.18,.18,y,y+.06,z+side*.19-.01,z+side*.19+.01)
    for s in (-1,1):
        yield 'button',pin(*sorted([s*1.83,s*1.94]),.26).apply_translation(TIP)


def vaulter(i):
    cloth = color(i)
    for s in (-1,1):
        z = .89*s
        yield from place(wrist(),0,z)
        yield cloth,block(-.22,.22,-2.07,-.32,z-.18,z+.18)
        for y in (-.51,-.66,-.81):
            yield 'gilt',block(-.23,.23,y,y+.08,z-.19,z+.19)
        yield cloth,block(-.22,.22,-2.07,-1.65,*sorted([s*.46,s*.71]))
        yield oval('ink',[s*.16,-1.16,-.432],[.055,.065,.04])
        yield oval('blush',[s*.26,-1.3,-.36],[.072,.045,.04])
        leg = block(-.19,.19,-4.02,-2.8,-.24,.24)
        leg.vertices[:,0] += s*(.22-.36*(leg.vertices[:,1]+2.8))
        yield 'indigo',leg
        yield 'tabi',block(.66*s-.22,.66*s+.22,-4.23,-4.02,-.38,.25)
    yield oval('face',[0,-1.14,0],[.51,.56,.47])
    yield oval('ink',[0,-.85,.03],[.55,.33,.49])
    yield 'hachimaki',block(-.54,.54,-1.04,-.91,-.47,.24)
    yield cloth,block(-.43,.43,-2.58,-1.65,-.46,.46)
    yield 'obi',block(-.46,.46,-2.8,-2.58,-.48,.48)


def moving():
    for i,p in enumerate(SITES):
        for role,m in poles():
            yield role,m.apply_translation(p)
        for role,m in vaulter(i):
            yield role,m.apply_translation(p+TIP)


def members():
    yield from renritsu.members()
    yield 'street',block(-50,90,-.3,0,-46,-14)
    for i,(x,h,z) in enumerate(SITES):
        yield from place(float_frame(color(i)),x,z+8,scale=2)
        yield 'spindle',pin(-1.75,4,.2).apply_translation([x,h,z])
        yield 'button',pin(-1.89,-1.75,.29).apply_translation([x,h,z])
    yield from moving()
