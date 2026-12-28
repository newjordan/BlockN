"""Kōchi yosakoi proposal. A meandering parade between two banks of giant naruko."""
from math import pi, sin, cos
import numpy as np
import trimesh
from .kigumi import block, solid, _U, _V, _W


def sleeve(a,b,start,n):
    """Square outside, 32-sided running bore. Half shells split on the bed plane."""
    vertices, faces = [], []
    for i in range(n+1):
        t = (i+start)*pi/16
        y,z = sin(t),cos(t)
        r = .36/max(abs(y),abs(z))
        for x,d in ((a,.205),(b,.205),(b,r),(a,r)):
            vertices.append((x,d*y,d*z))
        if i<n:
            for j in range(4):
                u,v = 4*i+j,4*i+(j+1)%4
                faces.extend([(u,v,v+4),(u,v+4,u+4)])
    if n<32:
        k = n*4
        faces.extend([(0,2,1),(0,3,2),(k,k+1,k+2),(k,k+2,k+3)])
    mesh = trimesh.Trimesh(vertices,faces)
    if mesh.volume<0:
        mesh.invert()
    return mesh


def naruko(angle):
    """Positive swing away from the sound board; axle along local X."""
    if not 0<=angle<=pi/3:
        raise ValueError('swing')
    yield 'pin',trimesh.creation.cylinder(radius=.2,segment=[[-1.25,0,0],[1.25,0,0]],sections=32)
    for s,name in ((-1,'left'),(1,'right')):
        x = s*.88
        yield name+'Cap',sleeve(x-.2,x+.2,0,16)
        yield name+'Bed',sleeve(x-.2,x+.2,16,16)
        yield name+'Strap',block(x-.2,x+.2,.36,1.5,-.36,.36)
    rot = trimesh.transformations.rotation_matrix(angle,[1,0,0])
    yield 'hub',sleeve(-.64,.64,0,32).apply_transform(rot)
    yield 'tongue',block(-.56,.56,-3,-.36,-.13,.13).apply_transform(rot)
    yield 'hammer',block(-.62,.62,-3.38,-3,-.24,.24).apply_transform(rot)
    yield 'anvil',block(-1.08,1.08,-3.5,-2.9,.24,.52)
    for s in (-1,1):
        yield 'hanger',block(s*.88-.15,s*.88+.15,-3.5,1.5,.52,.72)


def bend(x):
    return 7*sin(pi*x/48)


def crest(x):
    return 12+2*cos(pi*x/24)


def roof(z):
    return 5*(1-abs(z)/12)**2


def bay(x):
    """Ruled courses between successive cross frames, local bank centred at Z=21."""
    def course(a,b,y,d,z,w,pitched=False):
        t = a+(b-a)*_U
        h = y
        if pitched:
            h += crest(x)+(crest(x+6)-crest(x))*t+roof(z)+(roof(z+w)-roof(z))*_W
        return solid(np.column_stack((x+6*t,h+d*_V,21+z+w*_W+bend(x)+(bend(x+6)-bend(x))*t)))

    yield 'street',course(0,1,-.36,.36,-21,12)
    for j in range(18):
        yield 'board',course(j/18,(j+1)/18,.78,.22,-9,18)
    for z in (-8,0,8):
        yield 'sill',course(0,1,.32,.46,z-.32,.64)
    for i in range(8):
        z = -5+1.5*i
        y = 1+.43*(i+1)
        yield 'tier',course(.1,.9,1,y-1,z,1.5)
        for j in range(5):
            yield 'mat' if (i+j)%3 else 'indigo',course(.1+.16*j,.26+.16*j,y,.09,z+.14,1.22)
        for a in (0,.9):
            for k in range(2):
                yield 'tread',course(a,a+.1,1,y-1-.215*(1-k),z+.75*k,.75)
    for z in range(-12,12):
        for i in range(6):
            yield 'taruki',course(i/6,i/6+.045,0,.32,z,1,True)
        for i in range(24):
            yield 'kawara',course(i/24,(i+1)/24,.32,.16,z,1,True)
    for z in (-12,11.8):
        yield 'fascia',course(0,1,-.4,.88,z,.2,True)
    yield 'ridge',course(0,1,.48,.62,-.24,.48,True)


def frame(x):
    h = crest(x)
    for z in (-8,0,8):
        yield 'ishi',block(-.65,.65,-.36,.32,z-.65,z+.65)
        yield 'hashira',block(-.36,.36,1,h-1.8,z-.36,z+.36)
        yield 'masu',block(-.55,.55,h-1.8,h-1.4,z-.55,z+.55)
        yield 'hijiki',block(-1,1,h-1.4,h-1,z-.42,z+.42)
    yield 'tie',block(-.46,.46,h-1,h-.4,-12,12)
    for z in range(-12,12):
        yield 'web',solid(np.column_stack((.54*(_U-.5),h-.4+_V*(.4+roof(z)+(roof(z+1)-roof(z))*_W),z+_W)))
    for r,m in naruko((1+sin(x*pi/24))*pi/7):
        yield r,m.apply_translation([0,h-1.5-1,-10])


def members():
    yield 'ground',block(-100,100,-.68,-.36,-40,40)
    for s in (1,-1):
        for x in range(-96,97,6):
            streams = [((r,m.apply_translation([x,0,21+bend(x)])) for r,m in frame(x))]
            if x<96:
                streams.append(bay(x))
            for parts in streams:
                for r,m in parts:
                    if s<0:
                        m.vertices[:,[0,2]] *= -1
                    yield r,m
