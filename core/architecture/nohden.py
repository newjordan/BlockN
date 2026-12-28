"""Nōden: speculative open-air Noh bowl with reversible scenery. Y up, metres."""
from math import pi, tan, cos
import trimesh
from . import sanmon
from .garan import place
from .kigumi import block, sori, mitesaki, wedged_bent
from .kyozo import turn
from .uto import bored


def shoe():
    """Replaceable bearing tongue between two fixed jaws, keyed radially."""
    yield 'sole',block(-.65,.65,0,.4,-.9,.9)
    for a,b in [(-.75,-.3),(.3,.75),(-.3,.3)]:
        middle = a==-.3
        m = bored(-.28,.28,-.25,.25 if not middle else .35,a,b,0)
        v = m.vertices
        v[abs(v[:,0])<.1,1] *= 1-.4*v[abs(v[:,0])<.1,2]
        yield 'tongue' if middle else 'jaw',m.apply_scale([2,2,1]).apply_translation([0,.9,0])
    m = block(-.08,.08,-.08,.08,-1,1)
    m.vertices[:,1] *= 1-.4*m.vertices[:,2]
    yield 'draw',m.apply_translation([0,.9,0])
    yield 'pad',block(-.6,.6,1.6,1.8,-.6,.6)


def wedge(a,b,y,h,u=-1,v=1,n=48):
    m = block(u,v,y,h,-b,-a)
    m.vertices[:,0] *= -m.vertices[:,2]*tan(pi/n)
    return m


def hub(r,y,h):
    m = trimesh.creation.cylinder(r,h-y,sections=48)
    m.vertices[:] = m.vertices[:,[0,2,1]]*[1,1,-1]+[0,(y+h)/2,0]
    return m


def rotor():
    yield from turn([("pivot",hub(1/cos(pi/48),0,3.2))],pi/48)
    for i in range(48):
        def bay():
            yield 'race',wedge(7,9,1.8,2.2)
            yield 'spoke',wedge(1,10,2.2,3,-.45,.45)
            for j in range(9):
                yield 'hinoki',wedge(j+1,j+2,3,3.2)
        yield from turn(bay(),i*pi/24)
    # Gold and moon-white faces exchange places after half a revolution.
    for s in (-1,1):
        for i in range(-14,14):
            x = i*.5
            yield 'gold' if s<0 else 'paper',block(x,x+.5,3.2,8,*sorted((0,s*.085)))
            yield 'lath',block(x,x+.04,3.2,8,*sorted((s*.085,s*.15)))
        for x in (-6,6):
            yield 'witness',block(x-.2,x+.2,3.2,7.7,s*5-.2,s*5+.2)
        yield 'lintel',block(-6.4,6.4,7.7,8,s*5-.2,s*5+.2)


def bank(aisle):
    for j in range(18):
        r,h = 17+1.2*j,1+.45*j
        for t in (-.69,.69):
            yield 'stilt',wedge(r+.45,r+.75,0,h-.48,t-.1,t+.1)
        yield 'sleeper',wedge(r+.4,r+.8,h-.48,h-.24)
        yield 'terrace',wedge(r,r+1.2,h-.24,h)
        if aisle:
            for i in range(3):
                yield 'tread',wedge(r+.4*i,r+.4*(i+1),h,h+.15*(i+1))
        else:
            for i in range(4):
                yield 'tatami',wedge(r+.08,r+1.14,h,h+.06,i*.5-.49,i*.5-.01)
            yield 'rail',wedge(r+1.14,r+1.2,h,h+.36)
    for i in range(8):
        yield 'baluster',wedge(38.46,38.58,8.65,10,i*.25-.92,i*.25-.88)
    yield 'rail',wedge(38.4,38.6,10,10.16)


def members(angle=0):
    yield 'court',block(-46,46,-.5,0,-43,35)
    for i in range(24):
        yield from turn(place(shoe(),0,-8),i*pi/12)
        yield from turn(bank(i%5==1),(i-11.5)*pi/24)
    yield from turn(rotor(),angle)
    # Stage-left hashigakari; stop short of the swept deck corners.
    for z in (1.5,4.5):
        for x in range(11,26,3):
            yield 'pier',block(x-.2,x+.2,0,2.6,z-.2,z+.2)
        yield 'stringer',block(10.05,26,2.6,3,z-.18,z+.18)
    for j in range(55):
        x = 10.05+j*.29
        yield 'walk',block(x,x+.29,3,3.2,1.25,4.75)
    for i in range(16):
        yield 'approach',block(26+i*.34,26.34+i*.34,0,3.2-.2*i,1.25,4.75)
    for z in (-9,9):
        yield from wedged_bent(10,z,0,10)
        for x in (-10,10):
            yield from mitesaki(x,10,z,1 if z>0 else -1)
        yield 'keta',block(-10.3,10.3,11.8,12.2,z-.25,z+.25)
    for x in range(-10,11,2):
        yield 'tie',block(x-.16,x+.16,12.2,12.6,-9.3,9.3)
        t = min(1,(14-abs(x))/12.8)
        yield 'king',block(x-.14,x+.14,12.6,12+6*t*(.48+.52*t),-.14,.14)
    yield from sori(14,13,12.8,6,12,24)
    yield 'ridge',block(-1.5,1.5,18,18.5,-.25,.25)
    for side in (-1,1):
        yield from place(sanmon.members(),side*23,24)
