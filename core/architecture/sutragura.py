"""Sazae-inspired scripture tower. Square stair well in a round archive; metres Y up."""
from math import pi, cos, sin
import numpy as np
import trimesh
from .aizu import ANGLE, chord, turn
from .kigumi import block, wedged_bent


def clevis(h, upper=False):
    rot = trimesh.transformations.rotation_matrix(pi/2,[0,1,0])
    yield 'pin',trimesh.creation.cylinder(.04,.54).apply_transform(rot).apply_translation([0,h,2.15])
    for x in (-.17,.17):
        seat = trimesh.creation.annulus(.04,.1,.1,sections=32)
        for v in seat.vertices:
            if np.linalg.norm(v[:2])>.06:
                v[:2] *= .1/max(abs(v[:2]))
        yield 'eye',seat.apply_transform(rot).apply_translation([x,h,2.15])
        a,b = (h+.1,19) if upper else (h-.51,h-.1)
        yield 'lug',block(x-.05,x+.05,a,b,2.05,2.25)


def carrier(y):
    for role,m in wedged_bent(.86,2.15,y, y+2.1):
        yield role,m
    yield 'tray',block(-1.06,1.06,y-.16,y,1.35,2.95)
    for j in range(6):
        yield 'folio',block(-.58,.58,y+j*.13,y+j*.13+.13,1.6,2.7)
    yield from clevis(y+2.22)


def hoist(n):
    """Static chain falls at odd link counts: both end rings lie in YZ."""
    if not 21 <= n <= 93 or n%2==0:
        raise ValueError('chain travel')
    top = 18.4
    yield from carrier(top-(n-1)*.16-.08-2.22)
    for j in range(n):
        link = trimesh.creation.torus(.1,.02,major_sections=16,minor_sections=8)
        if j%2==0:
            link.apply_transform(trimesh.transformations.rotation_matrix(pi/2,[0,1,0]))
        yield 'chain',link.apply_translation([0,top-.04-j*.16,2.15])
    yield from clevis(top,True)


def well(y):
    for z in (-6,3.84):
        for j in range(9):
            a = z+j*.24
            yield 'landing',block(-6,6,y-.2,y,a,a+.24)
        yield 'girder',block(-6,6,y-.58,y-.2,z+.86,z+1.3)
    # Central reading bridge; side aisles leave two straight stair slots.
    for x in (-4,3):
        yield 'landing',block(x,x+1,y-.2,y,-3.84,3.84)
        yield 'joist',block(x+.32,x+.68,y-.56,y-.2,-3.84,3.84)
    for j in range(10):
        z = -1+j*.2
        yield 'bridge',block(-3,3,y-.2,y,z,z+.2)
    for z in (-.85,.55):
        yield 'joist',block(-3,3,y-.56,y-.2,z,z+.3)
    if y<13:
        for s in (-1,1):
            for i in range(32):
                a = -3.84+i*.24
                h = y+(i+1)*.1875
                yield 'tread',block(s*5-1,s*5+1,h-.1875,h,a,a+.24)
            for x in (s*5-.8,s*5+.8):
                m = block(x-.09,x+.09,y-.48,y-.1875,-3.84,3.84)
                m.vertices[:,1] += (m.vertices[:,2]+3.84)*6/7.68
                yield 'string',m


def stacks(y):
    for j in range(9):
        h = y+j*.48
        yield 'shelf',chord(9.65,10.5,h,.08)
        if j==8:
            break
        for k in range(5):
            t = k/5
            yield 'divider',chord(9.65,10.5,h+.08,.4,0,t,t+.024)
            yield 'case',chord(9.7,10.46,h+.08,.37,0,t+.032,t+.193)
            yield 'label',chord(9.68,9.7,h+.14,.25,0,t+.085,t+.14)


def bay(i):
    for y in (1,7,13):
        for j in range(16):
            m = chord(6,12,y-.2,.2,0,j/16,(j+1)/16)
            # Project the inner two edges onto the square well.
            for v in m.vertices:
                if np.linalg.norm(v[::2])<7:
                    x,z = v[::2]
                    c,s = cos(i*ANGLE),sin(i*ANGLE)
                    v[::2] *= 6/max(abs(c*x-s*z),abs(s*x+c*z))
            yield 'board',m
        yield 'beam',chord(8.65,11.88,y-.68,.48)
        yield 'outrigger',chord(11.88,13.8,y+4.15,.31,0,.42,.58)
        yield 'arm',chord(11.76,12.82,y+3.85,.3,0,.41,.59)
        yield 'shoe',chord(13.46,13.74,y+4.46,.26,0,.4,.6)
        yield 'mast',chord(8.65,9.1,y, 5.32,0,.4,.6)
        if i not in (7,8,23,24):
            yield from stacks(y)
            yield 'plaster',chord(11.48,11.65,y,5.32)
            for k in range(10):
                yield 'renji',chord(11.65,11.76,y,5.32,0,k/10,k/10+.025)
        yield 'pillar',chord(11.1,11.48,y,5.32,0,.4,.6)
        yield 'rail',chord(11.65,11.88,y+4.64,.18)
        for a,b in ((11.88,12.94),(12.94,14)):
            for j in range(8):
                for role,h,d,w in [('kawara',0,.13,1),('taruki',-.18,.18,.35)]:
                    m = chord(a,b,y+5.5+h,d,0,j/8,(j+w)/8)
                    m.vertices[:,1] -= (np.linalg.norm(m.vertices[:,::2],axis=1)-11.88)*.32
                    yield role,m
    yield 'ishi',chord(.2,12,0,.32)
    yield 'pad',chord(8.5,8.65,.32,.48)
    yield 'ring',chord(9.35,11.88,18.32,.88)
    yield 'capital',chord(8.65,9.35,18.32,.68)
    for j in range(12):
        a = .6+j*.94
        for k in range(6):
            m = chord(a,a+.94,19.2,.2,0,k/6,(k+1)/6)
            m.vertices[:,1] += 5*((11.88-np.linalg.norm(m.vertices[:,::2],axis=1))/11.28)**2
            yield 'kawara',m


def members():
    for i in range(32):
        yield from turn(bay(i),i)
    for y in (1,7,13):
        yield from well(y)
    for x in (-5.75,5.75):
        for z in (-4.92,4.92):
            yield 'foot',block(x-.22,x+.22,.32,.42,z-.22,z+.22)
            for y in (1,7):
                yield 'post',block(x-.22,x+.22,y,y+5.42,z-.22,z+.22)
    for j in range(5):
        yield 'step',block(-1.8,1.8,0,1-.2*j,-12.4-.4*j,-12-.4*j)
    yield 'header',block(-9,9,19,19.2,1.92,2.38)
    for x,n in ((-1.8,91),(1.8,23)):
        for role,m in hoist(n):
            yield role,m.apply_translation([x,0,0])
    for i in range(8):
        yield 'finial',trimesh.creation.cylinder(.8-i*.09,.45,sections=32).apply_transform(
            trimesh.transformations.rotation_matrix(pi/2,[1,0,0])).apply_translation([0,24.425+i*.45,0])
