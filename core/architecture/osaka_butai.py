"""Tenjin water theatres. Interpretive hinoki folding aprons, Y up, metres."""
import numpy as np
from .osaka_tenjin import stage, block
from .matsue_horan import journal
from .chichibu import roundwood

FLEET = [(27*i,14*abs(i),3-abs(i)) for i in range(-2,3)]
STATIONS = range(-8,9)


def hinge(pin=.075):
    """Integral tangs milled from the outer half of each bored blank."""
    if not .05 <= pin <= .1:
        raise ValueError('journal stock')
    yield 'spindle',journal(pin,.98)
    for s in (-1,1):
        yield 'cap',journal(.12,.03,pin).apply_translation([0,0,s*.475])
    for z,d,side in [(-.345,.23,-1),(.345,.23,-1),(0,.44,1)]:
        m = journal(.16,d,pin+.004)
        xy = m.vertices[:,:2]
        mask = (np.linalg.norm(xy,axis=1)>.14)&(side*xy[:,0]>0)
        p = xy[mask].copy()
        p /= abs(p).max(1)[:,None]
        xy[mask] = p*[.6,.16]
        yield 'knuckle' if side>0 else 'cheek',m.apply_translation([0,0,z])


def apron():
    for z in STATIONS:
        for role,m in hinge():
            # End buttons fit inside the axial pitch; spindle ends flush with caps.
            yield role,m.apply_translation([0,0,z])
        yield 'outrigger',block(.6,4.8,-.16,.04,z-.22,z+.22)
        yield 'fascia',block(4.8,4.96,-.16,.16,z-.5,z+.5)
        for i in range(14):
            yield 'gilt' if i in (0,13) else 'cedar',block(.6+i*.3,.9+i*.3,.04,.16,z-.5,z+.5)
    for z in STATIONS:
        yield 'cord',roundwood(.027,.3,4.88,-.46,z)
        yield 'paper',roundwood(.21,.55,4.88,-1.01,z)
        yield 'gilt',roundwood(.14,.06,4.88,-1.07,z)
        yield 'silk',roundwood(.052,.29,4.88,-1.36,z)


def court(levels):
    yield from stage(levels)
    # Infill between post lines; rear pine screen.
    for s in (-1,1):
        yield 'sleeper',block(*sorted([s*5.3,s*6.65]),.9,1.22,-8.5,8.5)
    for i in range(47):
        yield 'cedar',block(-4.7+i*.2,-4.5+i*.2,.9,1.22,-8.5,8.5)
    for x in (-5,5):
        for a,b in [(-8.5,-6.25),(6.25,8.5),*((z+.25,z+1.75) for z in range(-6,6,2))]:
            yield 'threshold',block(x-.3,x+.3,.9,1.22,a,b)
    for j in range(-23,24):
        yield 'screen',block(.2*j-.1,.2*j+.1,1.22,6.1,5.7,5.85)
    yield 'bark',block(-.24,.24,1.22,5.55,5.55,5.7)
    for j in range(5):
        for i in range(-5+j,6-j):
            yield 'pine',roundwood(.48,.39,i*.69,2.3+j*.72-.08*abs(i),5.47)
    for s in (-1,1):
        for role,m in apron():
            if s<0:
                m.vertices[:,0] *= -1
                m.invert()
            yield role,m.apply_translation([7.25*s,1.06,0])


def members():
    yield 'water',block(-76,76,-3,-1.35,-24,50)
    for x,z,n in FLEET:
        for role,m in court(n):
            yield role,m.apply_translation([x,0,z])
