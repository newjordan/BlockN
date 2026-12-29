"""Uji Furui — riverside tea festival, interpretive driven sieves. Metres, Y up."""
import numpy as np
import trimesh
from .garan import place
from .kigumi import block, mitesaki, sori, wedged_bent
from .kondo import members as sanctuary

BAYS = [(x,6+5*j,18*j-18) for j in range(3) for x in (-24,-8,8,24)]


def eye(a,b,r):
    # Square the outside of a bored billet, preserving the circular journal.
    m = trimesh.creation.annulus(r_min=r,r_max=.5,height=b-a,sections=48)
    xy = m.vertices[:,:2]
    mask = np.linalg.norm(xy,axis=1)>.4
    xy[mask] *= .46/np.abs(xy[mask]).max(axis=1)[:,None]
    return m.apply_translation([0,0,(a+b)/2])


def fork(r=.18):
    for a in (-.56,.2):
        yield 'cheek',eye(a,a+.36,r)
        yield 'neck',block(-.46,.46,.46,1.4,a,a+.36)
    yield 'bridge',block(-.46,.46,1.4,1.8,-.56,.56)
    yield 'axle',trimesh.creation.cylinder(radius=r,height=1.48,sections=48)


def rocker(r=.18):
    # Running clearance exceeds the inscribed-radius loss of the polygonal bore.
    yield 'bearing',eye(-.18,.18,r+.004)
    yield 'hanger',block(-.16,.16,-4.2,-.46,-.18,.18)


def sieve():
    for s in (-1,1):
        z = 3.2*s
        yield from place(rocker(),0,z)
        yield 'rim',block(-3.6,3.6,-4.9,-4.2,z-.18,z+.18)
        x = s*3.42
        yield 'rim',block(x-.18,x+.18,-4.9,-4.2,-3.02,3.02)
    for i in range(41):
        x = (i-20)*.16
        yield 'bamboo',block(x-.04,x+.04,-4.88,-4.8,-3.02,3.02)
    for i in range(37):
        z = (i-18)*.16
        yield 'weft',block(-3.24,3.24,-4.8,-4.72,z-.045,z+.045)


def arcade():
    for x in range(-32,33,16):
        yield from place(wedged_bent(5,0,0,9),x,0,1)
        for s in (-1,1):
            yield from mitesaki(x,9,s*5,s)
        yield 'joist',block(x-.24,x+.24,-.6,-.2,-7,7)
    for s in (-1,1):
        z = 5*s
        yield 'keta',block(-33,33,7.8,8.2,z-.24,z+.24)
        yield 'keta',block(-33,33,10.8,11.2,6.2*s-.22,6.2*s+.22)
    for x in (-24,-8,8,24):
        yield 'tie',block(x-.46,x+.46,7.4,7.8,-5.3,5.3)
        for z in (-3.2,3.2):
            for role,m in place(fork(),x,z):
                yield role,m.apply_translation([0,6,0])
    for x in range(-28,29,4):
        if x%16:
            yield "joist",block(x-.24,x+.24,-.6,-.2,-7,7)
    for i in range(56):
        z = -7+i*.25
        yield 'board',block(-33,33,-.2,0,z,z+.25)
    yield from sori(35,8,7.9,5,11.2,10)
    yield 'ridge',block(-27.3,27.3,16.2,16.8,-.22,.22)


def moving():
    for x,y,z in BAYS:
        for role,m in place(sieve(),x,z):
            yield role,m.apply_translation([0,y,0])


def members():
    yield 'river',block(-48,48,-4,-3,-43,65)
    for j in range(3):
        y,z = j*5,18*j-18
        yield 'earth',block(-42,42,-3,y-.6,z-9,z+9)
        for role,m in arcade():
            yield role,m.apply_translation([0,y,z])
        for s in (-1,1):
            for row in range(4):
                x = s*(34+2*row)
                for i in range(32):
                    a = z-8+i*.5
                    yield ('tea','jade','bud')[(i+row*j)%3],block(x-.85,x+.85,y-.6,y+.4+.22*row,a,a+.5)
            for i in range(24):
                x = 16*s+i*.5-6
                yield 'ishi',block(x,x+.5,-3,y-.6,z-9.35,z-9)
    yield 'earth',block(-42,42,-3,15,27,65)
    for role,m in place(sanctuary(),0,46,scale=1.2):
        yield role,m.apply_translation([0,15,0])
    yield from moving()
