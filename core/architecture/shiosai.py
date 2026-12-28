"""Shiosai: tidal music shrine with an experimental revolving hinoki sound shell."""
from math import pi, tan, cos
import trimesh
from .garan import place
from .itsukushima import platform, sanctuary, fence
from .phoenix import passage
from .gakudo import music_tower
from .kigumi import block, _V, _W

N = 40
SPLAY = tan(pi/N)


def sector(a,b,y,h):
    m = block(-1,1,y,h,-b,-a)
    m.vertices[:,0] *= -m.vertices[:,2]*SPLAY
    return m


def joint():
    """Shouldered spoke through a built-up rim. Drive the tapered tusk down."""
    yield 'joist',block(-.155,.155,-.62,-.14,-7.7,-2.1)
    for side in (-1,1):
        m = sector(7.7,8.2,-.62,-.14)
        m.vertices[m.vertices[:,0]*side<0,0] = side*.09
        yield 'jaw',m
    yield 'tongue',block(-.09,.09,-.62,-.14,-8.2,-7.7)
    # Split end grain around the tapered keyway; the outer bridge is bevelled.
    for x in (-.09,.055):
        yield 'cheekpin',block(x,x+.035,-.62,-.14,-8.65,-8.2)
    m = block(-.055,.055,-.62,-.14,-8.65,-8.32)
    m.vertices[:,2] -= .08*_V*_W
    yield 'nose',m
    m = block(-.055,.055,-.82,-.14,-8.32,-8.2)
    m.vertices[:,2] -= (m.vertices[:,1]+.62)/6*(1-_W)
    yield 'tusk',m


def shell(i):
    # Twenty curved gores, each carried by a raised rib.
    profile = [(0,7.4),(4,7.4),(5,7.2),(6,6.7),(7,5.8),(7.8,4.5),(8.3,3),(8.5,1.4)]
    for (y,a),(h,b) in zip(profile,profile[1:]):
        for role,u,v in [('soundboard',0,.11),('rib',.11,.39)]:
            m = sector(a+u,a+v,y,h)
            m.vertices[:,2] += (a-b)*_V
            m.vertices[:,0] *= (-m.vertices[:,2])/(-m.vertices[:,2]+(a-b)*_V)
            if role=='rib':
                m.vertices[:,0] *= .34
            yield 'leaf' if role=='soundboard' and i%4==0 else role,m
    yield 'leaf',sector(1.4,1.79,8.5,8.66)


def revolve(angle):
    return trimesh.transformations.rotation_matrix(angle,[0,1,0])


def spindle():
    m = trimesh.creation.cylinder(radius=2.1/cos(pi/N),height=1.12,sections=N)
    m.apply_transform(trimesh.transformations.rotation_matrix(pi/2,[1,0,0]))
    yield 'hub',m.apply_transform(revolve(pi/N)).apply_translation([0,-.56,0])


def turntable(angle=0):
    """Radians about Y. Two banks of radial rollers remain on the pile raft."""
    yield 'pivot',block(-1,1,-1.6,-1.12,-1,1)
    for role,m in spindle():
        yield role,m.apply_transform(revolve(angle))
    for i in range(N):
        rot = revolve(angle+i*2*pi/N)
        fixed = revolve(i*2*pi/N)
        for r in (3,7):
            yield 'track',sector(r-.33,r+.33,-1.6,-1.32).apply_transform(fixed)
            roller = trimesh.creation.cylinder(radius=.22,height=.42,sections=24)
            yield 'roller',roller.apply_translation([0,-1.1,-r]).apply_transform(fixed)
            yield 'race',sector(r-.33,r+.33,-.88,-.62).apply_transform(rot)
        for role,m in joint():
            yield role,m.apply_transform(rot)
        for j in range(23):
            a = 2.1+.3*j
            yield 'board',sector(a,a+.3,-.14,0).apply_transform(rot)
        if 10<=i<30:
            for role,m in shell(i):
                yield role,m.apply_transform(rot)


def members(angle=0):
    yield 'water',block(-48,48,-2.7,-2.6,-36,14)
    for z in range(-8,9,4):
        yield from platform(-16,16,z)
        for role,m in platform(-12,12,z-20):
            yield role,m.apply_translation([0,-1.6,0])
    yield from sanctuary()
    yield from place(fence(32),-16,9.85)
    for side in (-1,1):
        for z in (-4,0,4):
            yield from platform(28*side-12,28*side+12,z)
        yield from place(passage(16),16*side,0,0 if side>0 else 2)
        yield from place(music_tower(),36*side,0)
        for i in range(5):
            x = 16*side
            yield 'tread',block(x-2+i*.32,x-1.68+i*.32,0,.18*(i+1),-1,1) if side>0 else block(x+1.68-i*.32,x+2-i*.32,0,.18*(i+1),-1,1)
    for x in (-1.3,0,1.3):
        yield 'approachbeam',block(x-.11,x+.11,-.46,-.14,-10.91,-10)
    for j in range(4):
        yield 'bridge',block(-1.5,1.5,-.14,0,-10.92+j*.23,-10.69+j*.23)
    yield from place(turntable(angle),0,-20)
