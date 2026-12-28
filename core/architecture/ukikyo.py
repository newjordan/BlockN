"""Pond scripture cloister. Two continuous screw ramps flank a hung library (Y up)."""
from math import pi, tan
import numpy as np
import trimesh
from core.architectural_geometry import extrude_profile
from .kigumi import _U, _V, _W, solid, block, sori, mitesaki
from .matsuyama import lift

PITCH = pi/48


def saddle():
    """Radial bearer, half its depth let into the tangent head at r=3.7."""
    yield 'spoke', extrude_profile([(3,0),(8.65,0),(8.65,.48),(3.86,.48),
                                    (3.86,.24),(3.54,.24),(3.54,.48),(3,.48)],.32)
    m = extrude_profile([(-.88,0),(-.16,0),(-.16,.24),(.16,.24),
                         (.16,0),(.88,0),(.88,.48),(-.88,.48)],.32)
    m.vertices[:] = m.vertices[:,[2,1,0]]*[-1,1,1]+[3.7,0,0]
    yield 'head',m


def height(i):
    return 2+12*min(184,max(0,i-8))/184


def sector(i):
    # Straight chord at both doors; adjoining wedges share their entire edge.
    door = i<8 or i>=192
    def strip(a,b,offset,h):
        r = a+(b-a)*_U
        if door and b==9:
            angle = (i-3.5)*PITCH
            r = np.where(_U,9/(np.cos(angle)-np.sin(angle)*(2*_W-1)*tan(PITCH/2)),r)
        y = height(i)+(height(i+1)-height(i))*_W
        return solid(np.column_stack((r,y+offset+h*_V,r*(2*_W-1)*tan(PITCH/2))))
    for k in range(8):
        yield 'ramp',strip(4+k/2,4.5+k/2,-.18,.18)
    if door:
        yield "threshold",strip(8,9,-.18,.18)
    for r in (4.15,6,7.85):
        yield 'runner',strip(r-.12,r+.12,-.42,.24)
        if r==6 or (door and r>7):
            continue
        yield 'rail',strip(r-.07,r+.07,1,.1)
        yield "baluster",block(r-.05,r+.05,height(i),height(i)+1,-.05,.05)
    if i%8==4:
        y = (height(i)+height(i+1))/2-.9
        yield from lift(saddle(),0,y)
        # Stack posts between successive radial arms, omitting the door jamb.
        for r in (3.7,8.4):
            if r>8 and i%96==4:
                continue
            foot = 0 if i<96 else (height(i-96)+height(i-95))/2-.42
            yield 'column',block(r-.16,r+.16,foot,y,-.16,.16)
            if i>=104:
                yield 'column',block(r-.16,r+.16,y+.48,18.5,-.16,.16)
                yield 'cap',block(r-.45,r+.45,18.5,19,-.45,.45)


def tower():
    for i in range(200):
        rot = trimesh.transformations.rotation_matrix(-(i-3.5)*PITCH,[0,1,0])
        for role,m in sector(i):
            yield role,m.apply_transform(rot)
    for s in (-1,1):
        for x in (-2,2):
            yield 'mast',block(x-.27,x+.27,0,25,s*2-.27,s*2+.27)
            yield from mitesaki(x,25,s*2,s)
        for i in range(19):
            x = .18*(i-9)
            yield 'screen',block(x-.04,x+.04,21.8,25,s*2-.08,s*2+.08)
        yield 'sill',block(-2.4,2.4,21.54,21.8,s*2-.2,s*2+.2)
    yield from sori(10,10,8,4,19,12)
    yield from sori(5,5,4.85,3.6,26.8,10)
    yield 'spire',block(-.14,.14,29.9,33,-.14,.14)
    for i in range(7):
        r = .8-.09*i
        yield 'gilt',block(-r,r,30.3+.34*i,30.42+.34*i,-r,r)


def portal():
    """Twin straps straddle the transverse crown and cradle the floor beam."""
    yield 'crown',block(-.36,.36,22,23,-9,9)
    yield 'cradle',block(-.36,.36,12.6,13.3,-6.6,6.6)
    for s in (-1,1):
        z = 8*s
        yield 'pier',block(-.42,.42,0,22,z-.42,z+.42)
        yield from mitesaki(0,23,z,s)
        z = 6*s
        for x in (-.48,.48):
            yield 'strap',block(x-.12,x+.12,12.6,23,z-.19,z+.19)
        for y in (12.3,23):
            yield 'clasp',block(-.6,.6,y,y+.3,z-.22,z+.22)


def hall():
    for x in range(-16,17,8):
        yield from lift(portal(),x,0)
    for z in range(-5,6):
        yield 'sleeper',block(-19,19,13.3,13.8,z-.14,z+.14)
    for i in range(152):
        x = -19+i*.25
        yield 'board',block(x,x+.25,13.8,14,-5.6,5.6)
    for s in (-1,1):
        for bay in range(4):
            x = bay*8-12
            z = s*4.8
            for dx in (-3.2,0,3.2):
                yield 'jamb',block(x+dx-.08,x+dx+.08,14,18,z-.39,z+.39)
            for tier in range(6):
                y = 14+.64*tier
                for dx in (-1.6,1.6):
                    yield 'shelf',block(x+dx-1.52,x+dx+1.52,y,y+.1,z-.39,z+.39)
                    for j in range(14):
                        a = x+dx+.21*(j-6.5)
                        yield ('paper','indigo','gilt')[(tier+j)%3],block(a-.094,a+.094,y+.1,y+.56,z-.29,z+.29)
            yield 'desk',block(x-3,x+3,14.74,14.9,s*2-.5,s*2+.5)
            for dx in (-2.6,2.6):
                yield 'leg',block(x+dx-.1,x+dx+.1,14,14.74,s*2-.42,s*2+.42)
        yield 'purlin',block(-18,18,24.8,25.08,s*9.2-.2,s*9.2+.2)
    yield from sori(18,10,9.7,8,25.08,16)
    yield 'ridge',block(-8.6,8.6,33.08,33.68,-.32,.32)


def members():
    yield 'pond',block(-42,42,-.4,0,-24,20)
    for x,turn in [(-28,0),(28,2)]:
        yield from lift(tower(),x,0,0,turn)
    for x in range(-18,19,3):
        for z in (-2,2):
            yield 'pile',block(x-.2,x+.2,0,1.4,z-.2,z+.2)
    for z in (-2,2):
        yield 'sleeper',block(-19,19,1.4,1.8,z-.18,z+.18)
    for i in range(152):
        x = -19+.25*i
        yield 'board',block(x,x+.25,1.8,2,-2.42,2.42)
    for x in (-1.6,1.6):
        yield "sleeper",block(x-.18,x+.18,1.4,1.8,-24,-2.42)
        for z in range(-23,-2,4):
            yield "pile",block(x-.2,x+.2,0,1.4,z-.2,z+.2)
    for i in range(72):
        z = -24+i*21.58/72
        yield "board",block(-2,2,1.8,2,z,z+21.58/72)
    yield from hall()
