"""Mountain bell court. Y up in metres; paired parallel-pendulum shumoku."""
from math import cos, sin, pi, sqrt
import trimesh
from .garan import place
from .kigumi import block, sori, tokyo
from .uto import bored
from .yakushi import tower


def crown():
    # Splice the two ruled mortise meshes at the midplane, not the timber.
    halves = []
    for x in (-10,10):
        a,b = sorted((0,1.15*x))
        beam = bored(a/3,b/3,-.5/3,.5/3,-.4,.4,x/3)
        beam.vertices[:,:2] *= 3
        beam.update_faces(~(beam.triangles[:,:,0]==0).all(axis=1))
        halves.append(beam)
        yield 'foot',block(x-.94,x+.94,0,.6,-1,1)
        yield 'post',block(x-.64,x+.64,.6,10,-.8,.8)
        for z in (-.8,.4):
            cheek = bored(-.64/3,.64/3,-.5/3,.65/3,z,z+.4,0)
            cheek.vertices[:,:2] = cheek.vertices[:,:2]*3+[x,10.5]
            yield 'fork',cheek
        yield 'dog',block(x-.12,x+.12,10.38,10.62,-1.1,1.1)
    girder = trimesh.util.concatenate(halves)
    girder.merge_vertices()
    yield 'carrier',girder.apply_translation([0,10.5,0])


def rod(a,b,r):
    return trimesh.creation.cylinder(radius=r,segment=[a,b],sections=32)


def striker(travel):
    """Inward travel in metres. Both six-metre slings stay parallel."""
    if not -1 <= travel <= 1:
        raise ValueError('Outside striker sweep')
    y = 10-sqrt(36-travel**2)
    yield 'log',rod([3-travel,y,0],[8.5-travel,y,0],.34)
    for x in (4,8):
        yield 'crosshead',block(x-.32,x+.32,11,11.6,-2.1,2.1)
        yield 'lug',block(x-.16,x+.16,10,11,-.51,.51)
        band = trimesh.creation.annulus(.34,.43,.32,sections=32)
        band.vertices[:] = band.vertices[:,[2,0,1]]+[x-travel,y,0]
        yield 'band',band
        for z in (-.46,.46):
            yield "ear",rod([x-travel,y,z*.9],[x-travel,y,z*1.15],.09)
            yield 'sling',rod([x,10,z],[x-travel,y,z],.05)


def casting():
    # Hollow lathed shell, rolled lip and closed shoulder.
    profile = [(0,8.6),(1.15,8.6),(1.56,8.1),(1.68,3.1),(1.92,2.7),
               (1.92,2.45),(1.55,2.45),(1.39,3.1),(1.26,8),(0,8.27)]
    shell = trimesh.creation.revolve(profile[::-1],sections=96)
    shell.vertices[:] = shell.vertices[:,[1,2,0]]
    yield 'bronze',shell
    yield 'neck',rod([0,8.6,0],[0,11,0],.38)
    yield 'saddle',block(-.65,.65,11,12,-2.15,2.15)
    for s in (-1,1):
        yield 'boss',rod([s*1.47,4.08,0],[s*2,4.08,0],.53)
    for y in (3.22,4.9,6.25,7.94):
        ring = trimesh.creation.annulus(1.54,1.78-.024*(y-3),.12,sections=96)
        ring.vertices[:] = ring.vertices[:,[1,2,0]]+[0,y,0]
        yield 'rib',ring
    for j in range(3):
        for i in range(36):
            t = i*pi/18
            yield 'stud',rod([1.54*cos(t),6.6+.45*j,1.54*sin(t)],
                             [1.76*cos(t),6.6+.45*j,1.76*sin(t)],.105)


def members(travel=.8):
    for s in (-1,1):
        yield from place(tower(),s*28,4)
        yield from place(crown(),0,s*1.8)
        yield from place(striker(travel),0,0,1-s)
        for x in range(-12,13,4):
            z = 6*s
            yield 'pad',block(x-.76,x+.76,0,.48,z-.76,z+.76)
            yield 'pillar',block(x-.43,x+.43,.48,11.36,z-.43,z+.43)
            yield from tokyo(x,11.36,z,s)
        yield 'plate',block(-13,13,12,12.5,6.32*s-.35,6.32*s+.35)
    yield from casting()
    for x in range(-12,13,4):
        yield 'tie',block(x-.25,x+.25,12.5,13,-7,7)
        yield 'king',block(x/2-.18,x/2+.18,13.4,18,-.18,.18)
    yield 'bed',block(-6.4,6.4,13,13.4,-.4,.4)
    yield from sori(15,9,8.75,5,13,12)
    yield 'ridge',block(-6.5,6.5,18,18.55,-.34,.34)
    for j in range(14):
        w = 41+j*.75
        yield 'rock',block(-w,w,-j-1,-j,-12-j*.55,17+j*.45)
