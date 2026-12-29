"""Kiso Kujaku — imagined river procession bridge. Metres, Y up.
Nine hinoki folding fans hang upstream of the trussed bridge, clear of the piles.
"""
import numpy as np
import trimesh
from . import sanmon
from .garan import gallery, place
from .kigumi import block
from .woolhall import brace

BAYS = range(-48,49,12)
RAYS = range(-7,8)


def turned(a,b,r,bore=None):
    if bore is None:
        m = trimesh.creation.cylinder(r,height=b-a,sections=36)
    else:
        m = trimesh.creation.annulus(bore,r,height=b-a,sections=36)
    return m.apply_translation([0,0,(a+b)/2])


def ray(j,r=.18):
    # Extend one facet of a bored boss into the blade, preserving a single skin.
    m = turned(0,.08,.41,r+.003)
    m.apply_transform(trimesh.transformations.rotation_matrix(np.pi/36,[0,0,1]))
    v = m.vertices
    v[v[:,1]>.4,:2] *= 5.68/.41
    yield 'blade' if j%2 else 'ebony',m
    for a,b,role in [(1,1.12,'gold'),(3.2,3.34,'gold'),(3.34,5.52,'silk'),(5.52,5.64,'gold')]:
        p = block(-1,1,a,b,-.012,0)
        p.vertices[:,0] *= p.vertices[:,1]*.084
        yield role,p
    for k,(role,radius) in enumerate([('gold',.34),('iris',.27),('eye',.17),('glint',.065)]):
        yield role,turned(-.019-.007*k,-.012-.007*k,radius).apply_translation([0,4.88+.046*k,0])


def axle(r=.18):
    """Headed pivot and removable stepped thrust liner locked into a counterbore."""
    yield 'pin',turned(-.16,2.1,r)
    yield 'head',turned(-.16,0,.44,r)
    yield 'lip',turned(1.76,1.87,.45,r)
    yield 'liner',turned(1.87,2.1,.29,r)
    yield 'seat',turned(1.87,2.1,.54,.29)


def groups():
    for x in BAYS:
        for j in RAYS:
            yield (x,1,-10+.12*(j+7)),ray(j)


def bridge():
    for x in range(-54,55,12):
        for z in (-6,-3,0,3,6):
            yield 'pile',block(x-.44,x+.44,-3,7,z-.44,z+.44)
        yield 'bent',block(x-.56,x+.56,7,7.6,-7.9,7.9)
    for x in BAYS:
        for z in range(-7,8):
            yield 'stringer',block(x-6,x+6,7.6,8.6,z-.19,z+.19)
        for z in (-6,0,6):
            for s in (-1,1):
                toe = x+s*5.25
                yield "corbel",block(toe-.31,toe+.31,1.6,2,z-.2,z+.2)
                yield 'haunch',brace(x+s*5.45,2,z,-s*4.7,5.6)
        for i in range(40):
            a = x-6+.3*i
            yield 'deck',block(a,a+.3,8.6,9,-7.8,7.8)
        for s in (-1,1):
            for h in (9.3,10):
                yield 'rail',block(x-6,x+6,h,h+.12,s*7.6-.08,s*7.6+.08)
            for i in range(30):
                a = x-5.8+i*.4
                for a0,a1 in ((9,9.3),(9.42,10)):
                    yield 'baluster',block(a-.05,a+.05,a0,a1,s*7.6-.05,s*7.6+.05)
        yield 'anchor',block(x-.58,x+.58,-3,7.6,-7.9,-7.1)
        for role,m in axle():
            yield role,m.apply_translation([x,1,-10])


def procession():
    for x in (-42,0,42):
        yield from place(sanmon.members(),x,0,scale=.68 if x else 1)
    for x in (-30,14):
        for role,m in place(gallery(0,16),x,0):
            if role not in ('paving','plaster','sill'):
                yield role,m


def members():
    yield from bridge()
    for role,m in procession():
        yield role,m.apply_translation([0,9,0])
    for pivot,stock in groups():
        for role,m in stock:
            yield role,m.apply_translation(pivot)
