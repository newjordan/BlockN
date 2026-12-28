"""Echizen chrysanthemum festival: imagined folding timber parasols, metres Y up."""
from math import pi, sin, cos, tan
import numpy as np
import trimesh
from .garan import place
from .kanda import bored
from .kigumi import block
from .okamoto import bar


def pitch(mesh,a):
    return mesh.apply_transform(trimesh.transformations.rotation_matrix(a,[0,0,1]))


def truss(a):
    # Equal-length triangles: the slider travels twice the elbow's drop.
    d = 5*sin(a)
    yield 'crown',bored(-.6,.29,.29,.33,.3).apply_translation([3,16,0])
    yield 'slider',bored(-.6,.29,.29,0,.3).apply_translation([3,16-2*d,0])
    rib = bar(5)
    # Stretch only the outer end face beyond the second bore.
    rib.vertices[rib.vertices[:,0]>5.28,0] = 11
    yield 'rib',pitch(rib,-a).apply_translation([3,16,0])
    yield 'strut',pitch(bar(5),a).apply_translation([3,16-2*d,.33])
    for x,y in [(3,16),(3,16-2*d),(3+5*cos(a),16-d)]:
        yield 'pin',trimesh.creation.cylinder(.16,.8,sections=32).apply_translation([x,y,.165])


def petal(a,color):
    yield from truss(a)
    def mount(m):
        return pitch(m,-a).apply_translation([3,16,0])

    # Rigid scalloped leaves sized to clear the neighbouring folded leaf.
    def width(x):
        return (.66+.135*x)*(1-.8*(x/11)**10)
    for i in range(42):
        x = .5+i*.25
        yield 'batten',mount(block(x,x+.09,.29,.42,-width(x),width(x)))
        for j in range(12):
            m = block(x,x+.25,.42,.49,j/6-1,(j+1)/6-1)
            v = m.vertices
            v[:,1] += np.maximum(0,abs(v[:,2])-.17)**2*(.32+.65*(v[:,0]/11)**7)
            v[:,2] *= width(v[:,0])
            role = 'gold' if j in (0,11) or i==41 else 'ivory' if j in (5,6) else color
            yield role,mount(m)


def collar(y,inner):
    m = block(inner,2.4,y-.4,y+.4,-1,1)
    m.vertices[:,2] *= m.vertices[:,0]*tan(pi/12)
    return m


def blossom(a,color):
    for i in range(12):
        t = trimesh.transformations.rotation_matrix(i*pi/6,[0,1,0])
        for role,m in petal(a,color):
            yield role,m.apply_transform(t)
        for y,r in [(16,1.15),(16-10*sin(a),1.18)]:
            yield 'hoop',collar(y,r).apply_transform(t)
        stave = block(.83,1.15,0,17,-1,1)
        stave.vertices[:,2] *= stave.vertices[:,0]*tan(pi/12)
        yield 'shinbashira',stave.apply_transform(t)
        for row in range(4):
            if i%3==0:
                continue
            r = 8+row
            for z in (-1.5,1.5):
                yield 'foot',block(r-.2,r+.2,0,.48+.23*row,z-.1,z+.1).apply_transform(t)
            yield 'bench',block(r-.32,r+.32,.48+.23*row,.61+.23*row,-2,2).apply_transform(t)
    for i in range(4):
        yield 'gold',trimesh.creation.cylinder(1.6-.35*i,.42,sections=12).apply_transform(
            trimesh.transformations.rotation_matrix(pi/2,[1,0,0])).apply_translation([0,17.21+.42*i,0])
    for i in range(120):
        yield 'board',block(-15,15,-.22,0,i*.25-15,i*.25-14.75)
    for x in range(-14,15,2):
        yield 'joist',block(x-.16,x+.16,-.58,-.22,-15,15)
        for z in range(-14,15,4):
            yield 'pile',block(x-.2,x+.2,-2,-.58,z-.2,z+.2)


def members():
    for x,a,color in [(-30,.62,'rose'),(0,.24,'scarlet'),(30,.98,'amber')]:
        yield from place(blossom(a,color),x,0)
    for x in range(-44,45,4):
        for j in range(12):
            yield 'tread',block(x-1.99,x+1.99,-2.2,-(j+1)/6,15+j*.36,15.36+j*.36)
