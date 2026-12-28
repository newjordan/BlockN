"""Takagari: a five-bay hawking loggia between two castle keeps. Y up, metres."""
from math import pi
import numpy as np
import trimesh
from . import renritsu, washi
from .kigumi import block, sori, wedged_bent


def leaf():
    yield 'roller',block(-2.6,2.6,-.3,.3,-.3,.3)
    for s in (-1,1):
        pin = trimesh.creation.cylinder(.295,.68,sections=48)
        pin.apply_transform(trimesh.transformations.rotation_matrix(pi/2,[0,1,0]))
        yield 'trunnion',pin.apply_translation([s*2.94,0,0])
        x = s*2.45
        yield 'stile',block(x-.1,x+.1,-4.36,-.3,-.1,.1)
        yield 'horn',block(x-.1,x+.1,.3,1.4,-.1,.1)
    for j in range(5):
        y = -.3-j*.98
        yield 'rail',block(-2.35,2.35,y-.14,y,-.09,.09)
        if j<4:
            for i in range(-15,16):
                x = .15*i
                yield 'cane',block(x-.026,x+.026,y-.98,y-.14,-.035,.035)


def screen(angle):
    if not 0 <= angle <= pi/2:
        raise ValueError('outside quarter turn')
    for x in (-2.95,2.95):
        for role,m in washi.bearing():
            m.apply_transform(trimesh.transformations.rotation_matrix(pi/2,[0,1,0]))
            yield role,m.apply_translation([x,-4.5,0])
    moving = list(leaf())
    # Equal density timber: choose the depth of the laminated tail to cancel
    # the first moment. Both transverse moments then vanish at every angle.
    moment = -sum(m.volume*m.center_mass[1] for _,m in moving)
    depth = moment/(5.1*.6*1.7)
    for i in range(6):
        y = 1.4+i*.1
        moving.append(('tail',block(-2.55,2.55,y,y+.1,-depth/2,depth/2)))
    turn = trimesh.transformations.rotation_matrix(angle,[1,0,0])
    for role,m in moving:
        yield role,m.apply_transform(turn)


def mews():
    # Four paired perch stalls behind a keeper's aisle, open to the loggia.
    for x in (-6,-3,0,3,6):
        yield from renritsu.placed(wedged_bent(3,0,11,16),x,5,True)
        yield 'divider',block(x-.08,x+.08,11,15.6,4.2,7.8)
    for z in (2,8):
        yield 'keta',block(-6.2,6.2,16,16.35,z-.2,z+.2)
    for i in range(120):
        x = -5.95+i*.1
        if abs((x+1.5)%3-1.5)>.2:
            yield 'renji',block(x-.022,x+.022,11,16,7.95,8.05)
    for x in (-4.5,-1.5,1.5,4.5):
        for y,z in ((12,5),(13.6,7)):
            yield 'perch',block(x-1.42,x+1.42,y,y+.12,z-.08,z+.08)
            for s in (-1,1):
                yield 'pad',block(x+s*.75-.28,x+s*.75+.28,y+.12,y+.2,z-.12,z+.12)
    for role,m in sori(7.5,4.5,4.45,2.8,16.35):
        yield role,m.apply_translation([0,0,5])


def members(opening=pi/2):
    for s in (-1,1):
        mirror = np.diag([-s,1,1,1])
        mirror[0,3] = s*28
        for role,m in renritsu.main_keep():
            yield role,m.apply_transform(mirror)
        yield from renritsu.placed(mews(),s*8,0)
    for x in range(-16,17,4):
        for z in (-2,2,6,8):
            yield 'soseki',block(x-.57,x+.57,0,.5,z-.57,z+.57)
            yield 'pile',block(x-.32,x+.32,.5,9.9,z-.32,z+.32)
        yield 'beam',block(x-.34,x+.34,9.9,10.43,-3,8.5)
    for i in range(12):
        z = -2.75+i
        yield 'joist',block(-17.8,17.8,10.43,10.85,z-.14,z+.14)
    for i in range(46):
        z = -3+i*.25
        yield 'board',block(-17.8,17.8,10.85,11,z,z+.25)
    for i in range(-2,3):
        for role,m in screen(opening*(1-.5*abs(i))):
            yield role,m.apply_translation([7*i,15.5,-2])
