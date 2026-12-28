"""Tide-following Noh island before a fixed music court. Metres, Y up.

Tide prescribes freeboard, not a buoyancy or wave simulation.
"""
from math import asin, pi
import trimesh
from .garan import place
from .gakudo import hall, music_tower
from .itsukushima import platform, sanctuary, fence
from .kigumi import block
from .nohgaku import stage
from .phoenix import passage
from .umijo import journal


def guide(h):
    """Split oak slide around a fixed pile with a removable through-stop."""
    yield 'guide',block(-.3,.3,-5,.55,-.3,.3)
    for z in (-.21,.21):
        yield 'jaw',block(-.3,.3,.55,.81,z-.09,z+.09)
    yield 'stop',block(-.92,.92,.55,.81,-.12,.12)
    yield 'head',block(-.3,.3,.81,1.18,-.3,.3)
    yield 'gilt',block(-.34,.34,1.18,1.26,-.34,.34)
    # Full-height inner cheeks; projecting arms close the sleeve fore and aft.
    for s in (-1,1):
        x = .5*s
        yield 'cheek',block(x-.18,x+.18,h-.8,h,-.32,.32)
        yield 'ear',block(-1,1,h-.8,h,x-.18,x+.18)
        yield "cleat",block(-1,1,h-.98,h-.8,x-.16,x+.16)
        yield 'band',block(-.68,.68,h-.56,h-.38,s*.72-.04,s*.72+.04)


def island(h):
    for x in range(-9,10,2):
        yield 'pontoon',block(x-.78,x+.78,h-2,h-.8,-38,-22)
    for z in range(-37,-22,2):
        yield 'bearer',block(-10,10,h-.8,h-.48,z-.18,z+.18)
    for i in range(32):
        x = -10+(i+.5)*.625
        yield 'runner',block(x-.11,x+.11,h-.48,h-.12,-38,-22)
    for i in range(64):
        z = -38+i*.25
        yield 'deck',block(-10,10,h-.12,h,z,z+.25)
    for x in (-11,11):
        for z in (-36,-24):
            yield from place(guide(h),x,z)
            for offset in (-.5,.5):
                a,b = sorted((x*9.78/11,x*10/11))
                yield "lug",block(a,b,h-.98,h-.8,z+offset-.16,z+offset+.16)
        yield from place(fence(16),x* .89,-38,1)
    yield from place(fence(20),-10,-37.88)
    for role,m in place(stage(),0,-30,2):
        yield role,m.apply_translation([0,h,0])


def shaft(x,z,r,w):
    m = trimesh.creation.cylinder(r,w,sections=48)
    m.apply_transform(trimesh.transformations.rotation_matrix(pi/2,[0,1,0]))
    return m.apply_translation([x,0,z])


def ramp(h):
    """Fixed heel at -0.24. Outboard wheels roll freely on the island deck."""
    angle = asin((h+.2+.24)/12.6)
    turn = trimesh.transformations.rotation_matrix(angle,[1,0,0])
    turn[:3,3] = [0,-.24,-10.3]
    def moving():
        yield 'pin',shaft(0,0,.1,3.6)
        yield 'axle',shaft(0,-12.6,.08,3.2)
        for s in (-1,1):
            wheel = trimesh.creation.annulus(.08,.2,.26,sections=48)
            wheel.apply_transform(trimesh.transformations.rotation_matrix(pi/2,[0,1,0]))
            yield "roller",wheel.apply_translation([1.47*s,0,-12.6])
            x = s*1.08
            for z,r in [(0,.1),(-12.6,.08)]:
                boss = journal(0,.6,r*2.5).apply_scale(.4)
                yield 'boss',boss.apply_transform(trimesh.transformations.rotation_matrix(pi/2,[0,1,0])).apply_translation([x,0,z])
            yield 'stringer',block(x-.12,x+.12,-.18,.18,-12.42,-.18)
            for role,m in place(fence(12),x,-12.3,1):
                yield role,m.apply_translation([0,.24,0])
        for i in range(52):
            z = -12.8+i*.25
            yield 'walk',block(-1.3,1.3,.18,.24,z,z+.25)
    for role,m in moving():
        yield role,m.apply_transform(turn)
    for x in (-1.6,1.6):
        m = journal(0,.8,.255).apply_scale(.4)
        m.apply_transform(trimesh.transformations.rotation_matrix(pi/2,[0,1,0]))
        yield 'bearing',m.apply_translation([x,-.24,-10.3])
        yield 'stilt',block(x-.18,x+.18,-5,-.42,-10.5,-10.1)


def members(tide=.4):
    if not -.7 <= tide <= .7:
        raise ValueError('outside guided travel')
    h = tide-.8
    yield 'water',block(-44,44,h-1.24,h-1.2,-42,36)
    yield from island(h)
    for x in (-6,6):
        yield from place(ramp(h),x,0)
    for z in range(-8,33,4):
        yield from platform(-16,16,z)
    yield from place(sanctuary(),0,23)
    for role,m in hall():
        if role not in ("ishi","bearer","joist","board"):
            yield role,m.apply_translation([0,-.9,0])
    for s in (-1,1):
        for z in (-2,2):
            yield from platform(*sorted((16*s,36*s)),z)
        for stock in (place(passage(16,upper=False),12*s,0,0 if s>0 else 2),
                      place(music_tower(),32*s,0)):
            for role,m in stock:
                if m.bounds[1,1] > .901:
                    yield role,m.apply_translation([0,-.9,0])
