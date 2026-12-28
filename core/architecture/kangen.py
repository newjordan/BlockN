"""Kangen sea theatre. Fixed high walk, paired tide-following orchestra boats.

Metres Y up. Tide is a prescribed deck elevation, not a hydrostatic solution.
"""
from core.architectural_geometry import extrude_profile
from . import gakudo, phoenix
from .garan import place
from .itsukushima import fence
from .kigumi import block


LANDING = 1.35


def collar(h):
    """Two C jaws meet along Z=0. Butterfly splines drop in from above."""
    yield 'dolphin', block(-.33,.33,-6,2,-.33,.33)
    yield 'cap', block(-.53,.53,2,2.22,-.53,.53)

    def cut(profile, depth):
        m = extrude_profile(profile,depth)
        m.vertices[:] = m.vertices[:,[0,2,1]]*[1,-1,1]+[0,h-.45,0]
        return m

    for s in (-1,1):
        edge = [(-1,0),(-.74,0),(-.83,.32),(-.51,.32),(-.60,0),
                (-.37,0),(-.37,.37),(.37,.37),(.37,0),(.60,0),
                (.51,.32),(.83,.32),(.74,0),(1,0),(1,.8),(-1,.8)]
        yield 'jaw', cut([(x,s*z) for x,z in edge],.6)
        yield 'butterfly', cut([(.67*s+x,z) for x,z in
            [(-.16,-.32),(.16,-.32),(.07,0),(.16,.32),(-.16,.32),(-.07,0)]],.76)


def barge(h):
    # Twin flared hulls, common beams projected through to the moorings.
    for s in (-1,1):
        for i in range(10):
            m = block(-1.6,1.6,-1.6,-.6,-10+2*i,-8+2*i)
            x,y,z = m.vertices.copy().T
            m.vertices[:,0] = s*4+x*(1+.34*(y+.6))*(1-.8*(z/10)**6)
            m.vertices[:,1] += h
            yield 'hull',m
        yield from place(collar(h),8,6*s)
        for role,m in place(fence(14),-7,8.85*s):
            yield role,m.apply_translation([0,h,0])
    for z in range(-8,9,2):
        yield 'outrigger',block(-7,7,h-.6,h-.32,z-.24,z+.24)
    for i in range(28):
        x = -6.75+i*.5
        yield 'runner',block(x-.09,x+.09,h-.32,h-.12,-9,9)
    for i in range(72):
        z = -9+i*.25
        yield 'sole',block(-7,7,h-.12,h,z,z+.25)
    for role,m in phoenix.pavilion():
        if m.bounds[0,1]>=4.8999:
            yield role,m.apply_translation([0,h-4.9,0])
    # Paired ranks of graduated bronze chimes on lacquered frames.
    for s in (-1,1):
        z = s*5
        for x in (-3,3):
            yield 'stand',block(x-.1,x+.1,h,h+2.6,z-.14,z+.14)
        yield 'yoke',block(-3.2,3.2,h+2.6,h+2.8,z-.13,z+.13)
        for i in range(13):
            x = (i-6)*.43
            yield 'cord',block(x-.03,x+.03,h+2.4,h+2.6,z-.03,z+.03)
            yield 'chime',block(x-.15,x+.15,h+.6+i*.1,h+2.4,z-.15,z+.15)


def gangway(h):
    def incline(m):
        m.vertices[:,1] += LANDING+(h-LANDING)*(m.vertices[:,0]-3)/13
        return m
    for z in (-1.8,-.6,.6,1.8):
        yield 'stringer',incline(block(3,16,-.5,-.12,z-.13,z+.13))
    for i in range(52):
        x = 3+i*.25
        yield 'ramp',incline(block(x,x+.25,-.12,0,-2,2))
    for z in (-1.9,1.9):
        for role,m in place(fence(13),3,z):
            yield role,incline(m)


def members(h=1.05):
    if not .15 <= h <= 1.85:
        raise ValueError('outside mooring travel')
    for role,m in place(gakudo.hall(),0,0,scale=1.5):
        if role=='ishi':
            m.vertices[m.vertices[:,1]==0,1] = -6
        yield role,m
    for i in range(144):
        z = -49.5+i*.25
        yield 'walk',block(-3,3,1.21,LANDING,z,z+.25)
    for x in range(-2,3):
        yield 'girder',block(x-.16,x+.16,.82,1.21,-49.5,-13.5)
    for i in range(10):
        z = -49+35*i/9
        yield 'crosshead',block(-3,3,.46,.82,z-.25,z+.25)
        for x in (-2,2):
            yield 'pile',block(x-.22,x+.22,-6,.46,z-.22,z+.22)
    for s,turn in ((1,0),(-1,2)):
        for z,length in ((-49.5,20),(-25.5,12)):
            for role,m in place(fence(length),2.9*s,z,1):
                yield role,m.apply_translation([0,LANDING,0])
        yield from place(gangway(h),0,-27.5,turn)
        yield from place(barge(h),23*s,-27.5,turn)
