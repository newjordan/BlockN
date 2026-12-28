"""Neji-mon: speculative screw-lift sea gate. Y up, travel indexed in quarter turns."""
from math import cos, sin, pi
import trimesh
from trimesh.transformations import rotation_matrix
from . import tenshukaku
from .garan import place
from .kigumi import block, sori
from .tozan import ring
from .uto import bored
from .uzushio import road, raised


def thread(start, turns, thickness):
    """Sweep a rectangular land; the follower fills the complementary pitch gap."""
    vertices, faces = [], []
    for i in range(48*turns+1):
        a = i*pi/24
        for r,h in ((.45,0),(.68,0),(.68,thickness),(.45,thickness)):
            vertices.append((r*cos(a), start+i/80+h, -r*sin(a)))
        if i:
            for j in range(4):
                p,q = 4*i-4+j,4*i-4+(j+1)%4
                faces.extend([(p,q,q+4),(q+4,p+4,p)])
    k = len(vertices)-4
    faces.extend([(0,2,1),(0,3,2),(k,k+1,k+2),(k,k+2,k+3)])
    m = trimesh.Trimesh(vertices, faces, process=False)
    if m.volume<0:
        m.invert()
    return m


def jack(stop):
    if stop not in range(65):
        raise ValueError('outside sixteen turns')
    y = .6+.15*stop
    # Positive shaft rotation brings lower lands to the datum; reverse to lift.
    spin = rotation_matrix(-stop*pi/2,[0,1,0])
    upright = rotation_matrix(-pi/2,[1,0,0])
    yield 'nut', ring(0,1.8/3.125,.68/3.125,True).apply_scale(3.125).apply_transform(
        upright).apply_translation([0,y,0])
    yield 'follower', thread(y+.24,2,.36)
    yield 'lead', thread(0,22,.24).apply_transform(spin)
    yield 'shaft', trimesh.creation.cylinder(.45,16,sections=48).apply_transform(
        upright).apply_translation([0,8,0])
    yield 'drive', bored(0,.8,-.15,.15,-.15,.15,.4).apply_scale(2).apply_transform(
        rotation_matrix(pi/2,[0,0,1])).apply_translation([0,16,0]).apply_transform(spin)
    yield 'handbar', block(-.08,.08,16.72,16.88,-2,2).apply_transform(spin)


def lift(stop):
    for x in (-14,14):
        for z in (-4,4):
            yield from place(jack(stop),x,z)
            yield 'footing', block(x-1.2,x+1.2,-6,0,z-1.2,z+1.2)
    y = 2+.15*stop
    yield from raised(road(-16,16,3),0,0,y)
    for x in (-14,14):
        yield 'carrier', block(x-.85,x+.85,y-1.4,y-.5,-3,3)
    for x in range(-14,15,2):
        yield 'binder', block(x-.14,x+.14,y+3.28,y+3.56,-2.88,2.88)


def quay():
    for i in range(8):
        yield 'quay', block(16,62,-6+i,-5+i,-20,26)
    yield from raised(tenshukaku.members(),41,3,2)
    # Roofed operators' walk overlooking the pair of drive bars.
    for z in range(-8,9,4):
        for x in (17,21):
            yield 'watchpost', block(x-.3,x+.3,2,18,z-.3,z+.3)
        for h in (6,10,14,18):
            yield 'capbeam', block(16,22,h,h+.4,z-.22,z+.22)
    for h in (6,10,14):
        for x in (16.45,19,21.55):
            for z in range(-8,8,4):
                yield "joist", block(x-.12,x+.12,h,h+.4,z+.22,z+3.78)
        for i in range(-40,40):
            if i%20 not in (0,1,18,19):
                yield 'walk', block(16,22,h+.4,h+.56,i/5,(i+1)/5)
            else:
                for a,b in ((16,16.7),(17.3,20.7),(21.3,22)):
                    yield "walk", block(a,b,h+.4,h+.56,i/5,(i+1)/5)
        for x in (17,21):
            for z in range(-8,8,4):
                yield 'rail', block(x-.1,x+.1,h+1.5,h+1.7,z+.3,z+3.7)
    for x in (17,21):
        yield 'plate', block(x-.3,x+.3,18.4,18.9,-9,9)
    yield from place(sori(10,4,3.85,3,18.9),19,0,1)
    yield "ridge", block(18.79,19.21,21.9,22.38,-6.3,6.3)


def members(stop=49):
    yield 'sea', block(-66,66,-7,-6,-32,32)
    yield from lift(stop)
    for role,m in quay():
        yield role,m.copy().apply_scale([-1,1,1])
        yield role,m
