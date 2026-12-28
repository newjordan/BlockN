"""Mireuk-inspired five-eave sanctuary study, not a historic reconstruction."""
from math import pi, sin, cos
import trimesh
from core.architectural_geometry import extrude_profile
from .kigumi import block, sori
from .matsuyama import lift
from .sansa import gongpo


def corner():
    """A two-level saddle takes a pair of differently relieved cheek beams."""
    yield 'tail', extrude_profile([(-2.2,.22),(-1.67,0),(2,0),(2,.8),(.4,.8),
                                   (.4,.52),(0,.52),(0,.28),(-.4,.28),(-.4,.8),
                                   (-1.65,.8),(-2.2,1.1)],.8)
    for x,h in [(-.2,.28),(.2,.52)]:
        m = extrude_profile([(-2.2,.22),(-1.67,0),(-.4,0),(-.4,h),(.4,h),
                             (.4,0),(2,0),(2,.8),(-1.65,.8),(-2.2,1.1)],.4)
        m.vertices[:] = m.vertices[:,[2,1,0]]*[-1,1,1]+[x,0,0]
        yield 'cheekbeam',m


def face(a, level):
    # Local front, with the left corner owned by this quadrant.
    yield 'column',block(-a-.4,-a+.4,0,6,-a-.4,-a+.4)
    yield from lift(corner(),-a,6,-a)
    yield 'capstone',block(-a-.4,-a+.4,6.8,6.94,-a-.4,-a+.4)
    for i in range(-3,4):
        x = i*a/4
        yield 'column',block(x-.31,x+.31,0,6,-a-.31,-a+.31)
        yield from lift(gongpo(),x,6,-a)
        if level or i:
            for j in range(-4,5):
                u = x+j*.17
                yield 'lattice',block(u-.035,u+.035,.65,4.9,-a-.4,-a-.31)
            for h in (.65,1,3.7,4.55,4.9):
                yield 'band',block(x-.77,x+.77,h,h+.08,-a-.46,-a-.4)
    yield 'binder',block(-a,a,6.94,7.3,-a-.32,-a+.32)
    # Upper wall line steps back 1.5 m onto the radial outriggers.
    for i in range(-8,9):
        x = i
        yield 'outrigger',block(x-.13,x+.13,7.3,7.85,-a-.5,-5)
    for sign in (-1,1):
        # Corner infill, mitred against the neighbouring quadrant.
        for i in range(17,int(2*a)):
            x = i*.5
            beam = block(x-.13,x+.13,7.3,7.85,-a-.5,-x)
            v = beam.vertices
            inside = v[:,2] == -x
            v[inside,2] = -v[inside,0]
            if sign<0:
                beam.apply_transform(trimesh.transformations.scale_matrix(-1,direction=[1,0,0]))
            yield 'outrigger',beam
    for j in range(round((a-5)*4)):
        d = 5+j*.25
        board = block(-d,d,7.85,8,-d-.25,-d)
        v = board.vertices
        v[:,0] *= -v[:,2]/d
        yield 'board',board
    for j in range(-10,11):
        x = j*.5
        yield 'baluster',block(x-.05,x+.05,8,9.1,-5.15,-5.05)
    for y in (8.26,9.1):
        yield 'rail',block(-5.1,5.1,y,y+.12,-5.2,-5)
    yield 'coretie',block(-8,8,6.7,7.3,-8.25,-7.75)
    for x in (-8,-4,0,4):
        yield 'mast',block(x-.29,x+.29,0,6.7,-8.29,-7.71)


def aureole():
    for i in range(6):
        w = 4.2-.24*i
        yield 'altar',block(-w,w,i*.4,(i+1)*.4,-w,w)
    for x in (-1.8,1.8):
        yield 'standard',block(x-.15,x+.15,2.4,21,1.2,1.5)
    for h in (10,18):
        yield 'backing',block(-4,4,h,h+.25,1.1,1.2)
    for r in (3,3.6,4):
        halo = trimesh.creation.annulus(r-.12,r,height=.22,sections=96)
        halo.vertices[:,1] *= 3
        yield 'gold',halo.apply_translation([0,14,.99])
    for i in range(64):
        t = i*pi/32
        leaf = extrude_profile([(0,0),(.15,.45),(0,1.1),(-.15,.45)],.1)
        v = leaf.vertices
        x,y = v[:,0].copy(),v[:,1].copy()+3
        v[:,0],v[:,1] = x*cos(t)-y*sin(t),14+3*(x*sin(t)+y*cos(t))
        yield 'petal',leaf.apply_translation([0,0,.83])


def members():
    for i in range(4):
        a = 23-i
        yield 'ishi',block(-a,a,i*.45-1.8,i*.45-1.35,-a,a)
    yield from aureole()
    for level in range(5):
        a,y = 16-1.5*level,8*level
        for turn in range(4):
            yield from lift(face(a,level),0,y,0,turn)
        roof = level==4
        yield from sori(a+4,a+4,13.8 if roof else 5.45,7 if roof else 2.25,
                        y+7.6,24 if roof else 10)
    yield 'ridge',block(-.55,.55,46.6,47,-.55,.55)
    for i in range(9):
        r = 1.15-.1*i
        yield 'gold',block(-r,r,47+.5*i,47.19+.5*i,-r,r)
    yield 'finial',block(-.15,.15,47,52,-.15,.15)
