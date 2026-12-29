"""Echizen Kine — imagined hillside washi works. Metres, Y up.
Three undershot drives; ideal eccentric contact, no hydraulic simulation.
"""
import numpy as np
from .kigumi import sori, tokyo, wedged_bent
from .woolhall import block, cut_stock
from .mino import sleeve
from .bonsho import rod
from .suisya import wheel


SITES = [(0,0,0),(-7,5,23),(4,10,46)]
BAYS = range(-14,15,2)


def stock(t=.1):
    """Split shoulder under an overhanging pillow block; key driven along Z."""
    X = [-.32,-.16,-.07,.07,.16,.32]
    Z = [-.38,-.18,.18,.38]
    leg = cut_stock(X,[0,3.12,3.56,3.72,3.92],Z,
                    lambda i,j,k: not j or k==1 and 0<i<4 and (i,j)!=(2,2))
    saddle = cut_stock([-.4,-.16,.16,.4],[3.12,3.56],Z,lambda i,j,k: i!=1 or k!=1)
    key = block(-.07,.07,3.56,3.72,-.62,.62)
    for m in (key,leg):
        _,y,z = m.vertices.T
        y[y==3.72] += t*z[y==3.72]
    for s in (-1,1):
        yield 'cheek',block(*sorted((s*.16,s*.4)),3.56,4.12,-.38,.38)
    yield 'leg',leg
    yield 'saddle',saddle
    yield 'tusk',key
    yield 'journal',sleeve(.8,.185,.38,False,True).apply_translation([0,4.5,0])


def drive():
    yield 'shaft',rod([-15.5,4.5,0],[20,4.5,0],.18)
    for r,m in wheel(0):
        if r not in ('pier','axle'):
            m.vertices[:] = m.vertices[:,[2,0,1]]+[29,0,0]
            yield r,m
    for i,x in enumerate(BAYS):
        cam = sleeve(.46,.18,.68)
        _,y,z = cam.vertices.T
        rim = np.hypot(y,z)>.5
        a = phase(i)
        y[rim] += .32*np.cos(a)
        z[rim] += .32*np.sin(a)
        yield 'cam',cam.apply_translation([x,4.5,0])


def phase(i):
    return 2*np.pi*i/len(BAYS)


def ram():
    yield 'shoe',block(-.28,.28,0,.2,-1.46,.48)
    yield 'kine',block(-.16,.16,-4.08,0,-1.46,-1.14)
    yield 'mallet',block(-.31,.31,-4.36,-4.08,-1.61,-.99)


def motion():
    for site in SITES:
        yield site,drive()
        for i,x in enumerate(BAYS):
            yield np.add(site,[x,5.18+.32*np.cos(phase(i)),0]),ram()


def hall():
    yield 'bank',block(-18,16,-6,-.25,-10,10)
    yield 'race',block(16,21,-.8,.75,-10,13)
    for i in range(85):
        x = -18+i*.4
        yield 'deck',block(x,x+.4,-.25,0,-10,10)
    for x in range(-15,16,2):
        for r,m in stock():
            yield r,m.apply_translation([x,0,0])
        yield 'guidepost',block(x-.18,x+.18,0,4.12,-1.47,-1.13)
    for h in (1.5,3.9):
        for z in (-1.68,-1.13):
            yield 'guide',block(-15,15,h,h+.22,z,z+.21)
        for x in BAYS:
            for s in (-1,1):
                yield 'guide',block(*sorted((x+s*.17,x+s*.82)),h,h+.22,-1.47,-1.13)
    for x in BAYS:
        yield 'vat',cut_stock([x-.68,x-.49,x+.49,x+.68],[0,.5,1.22],[-1.98,-1.79,-.81,-.62],
                              lambda i,j,k: (i,j,k)!=(1,1,1))
    for z in (-7,7):
        yield from wedged_bent(15,z,0,9)
        yield 'keta',block(-15.5,15.5,9,9.4,z-.25,z+.25)
        for x in range(-15,16,3):
            if abs(x)!=15:
                yield 'red',block(x-.2,x+.2,0,8.17,z-.2,z+.2)
            yield from tokyo(x,9.4,z,z//7)
        for i in range(150):
            x = -15+.2*i
            yield 'renji',block(x,x+.055,6,8.2,z-.06,z+.06)
        yield 'rail',block(-15,15,5.82,6,z-.1,z+.1)
    for x in range(-15,16,3):
        yield 'beam',block(x-.16,x+.16,9.4,9.8,-6.75,6.75)
        for z in ((-4,4) if abs(x)<=12 else ()):
            yield 'strut',block(x-.12,x+.12,9.8,12.32,z-.12,z+.12)
        if abs(x)<=6:
            yield 'tsuka',block(x-.16,x+.16,9.8,15.6,-.16,.16)
    yield from sori(17,9,8.98,5.5,10.1,rows=23)
    yield 'ridge',block(-8.3,8.3,15.6,16.2,-.27,.27)
    # Drying screens in the rear aisle.
    for x in BAYS:
        for z in (2,4,6):
            for s in (-1,1):
                yield 'rack',block(x+s*.86-.05,x+s*.86+.05,0,4,z-.08,z+.08)
            for j in range(4):
                h = .4+j*.88
                yield 'rack',block(x-.82,x+.82,h,h+.06,z-.05,z+.05)
                yield 'washi',block(x-.76,x+.76,h+.06,h+.83,z-.02,z+.02)


def members():
    for site in SITES:
        for r,m in hall():
            yield r,m.apply_translation(site)
    for origin,parts in motion():
        for r,m in parts:
            yield r,m.apply_translation(origin)
