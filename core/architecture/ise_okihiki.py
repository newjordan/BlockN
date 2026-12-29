"""Okihiki: speculative three-road Ise renewal festival, Y up in metres.
Prescribed hauling strokes, not a friction or rope dynamics model.
"""
import numpy as np
import trimesh
from core.architectural_geometry import extrude_profile
from .garan import place
from .ise import sanctuary
from .kigumi import block, wedged_bent


SEATS = (-3,0,3)
LANES = (-30,0,30)


def stock(draft=.025):
    # Both runners receive the same sliding dovetail. Drive the long key
    # from -X; its inner cheek follows the skewed back of the bolster.
    profile = [(0,-4),(0,4),(.36,4.75),(.72,5)]
    for z in reversed(SEATS):
        profile.extend([(.72,z+.38),(.32,z+.48),(.32,z-.48),(.72,z-.38)])
    profile.extend([(.72,-5),(.36,-4.75)])
    for x in (-1.2,1.2):
        runner = extrude_profile(profile,.48)
        runner.vertices[:] = runner.vertices[:,[2,0,1]]
        yield 'runner',runner.apply_translation([x,0,0])
    for z in SEATS:
        for key,w in ((False,1.65),(True,1.94)):
            m = block(-w,w,.32,.72,-1,1)
            for v in m.vertices:
                x,y,t = v
                edge = .38+.25*(.72-y)
                middle = .18+x*draft
                v[2] = z+((middle if t<0 else edge) if key else (-edge if t<0 else middle))
            yield ('drive' if key else 'bolster'),m


def sledge():
    yield 'hinoki',trimesh.creation.cylinder(.91,height=13,sections=48).apply_translation([0,1.63,0])
    yield from stock()
    for z in SEATS:
        for s in (-1,1):
            yield 'chock',block(*sorted((s*.91,s*1.16)),.72,1.83,z-.28,z+.15)
        for dz in (-.43,.43):
            for i in range(4):
                ring = trimesh.creation.annulus(.91,.95,.046,sections=48)
                yield 'binding',ring.apply_translation([0,1.63,z+dz+(.05*i-.075)])
    for s in (-1,1):
        yield 'seal',trimesh.creation.cylinder(.53,height=.02,sections=24).apply_translation([0,1.63,6.51*s])


def starts():
    for x in LANES:
        for i in range(4):
            yield x,-49+17*i


def moving():
    for x,z in starts():
        yield from place(sledge(),x,z)


def stroke(t,i):
    # Front row pulls first; five distinct pulls with rests.
    delay = .35*(3-i%4)+.2*abs(i//4-1)
    return sum(1.5*(1-np.cos(np.pi*np.clip((t-delay-2*j)/1.5,0,1))) for j in range(5))


def gateway(scale):
    yield from wedged_bent(3,0,0,6)
    yield 'lintel',block(-4.4,4.4,6,6.38,-.3,.3)
    yield 'cap',block(-4.6,4.6,6.38,6.57,-.38,.38)
    for s in (-1,1):
        yield 'boot',block(s*3-.23,s*3+.23,-.22/scale,0,-.23,.23)
    for j in range(32):
        a = (j-16)*.175
        m = block(a,a+.175,4.44,4.56,-.07,.07)
        m.vertices[:,1] += .105*m.vertices[:,0]**2
        yield 'binding',m
        if j%4==2:
            for k in range(4):
                m = block(a-.08,a+.08,0,.21,-.025,.025)
                m.vertices[:,0] += (-1)**k*(m.vertices[:,1]-.105)*.75
                yield 'shide',m.apply_translation([0,4.44+.105*a*a-.21*(k+1),0])


def members():
    yield 'gravel',block(-46,46,-.55,-.22,-59,60)
    for x in LANES:
        scale = 1.3 if not x else .86
        yield 'court',block(x-14,x+14,-.22,0,26,59)
        yield from place(sanctuary(),x,44,0,scale)
        for i in range(8):
            factor = (1.45+.15*i)*(1 if not x else .82)
            yield from place(gateway(factor),x,-51+10*i,0,factor)
        for j in range(340):
            z = -59+j*.25
            yield 'way',block(x-3,x+3,-.22,0,z,z+.25)
        for s in (-1,1):
            for j in range(17):
                z = -56+5*j
                a = x+s*12.6
                yield 'standard',block(a-.09,a+.09,-.22,7,z-.09,z+.09)
                yield 'gold',block(a-.14,a+.14,7,7.28,z-.14,z+.14)
                yield 'yard',block(a-.06,a+.06,6.7,6.82,z+.09,z+1.65)
                for k in range(28):
                    m = block(a-.02,a+.02,1.1+.2*k,1.3+.2*k,z+.09,z+1.59)
                    m.vertices[:,0] += .23*np.sin(3*(m.vertices[:,1]-6.7))*(m.vertices[:,2]-z-.09)
                    yield ('crest' if 12<=k<16 else ('white' if j%2 else 'beni')),m
    yield from moving()
