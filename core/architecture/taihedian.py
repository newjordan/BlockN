"""Hall of Supreme Harmony study. Y up, audience enters from -Z."""
from math import pi
import numpy as np
import trimesh
from . import BuildRequest, chinese
from .kigumi import block
from .kyozo import turn
from .yumedono import drum, sector, SPLAY


def request():
    return BuildRequest(product='chinese-palace-hall', variant='double-hip-roof',
                        width=72, depth=38, height=30, bays=11, seed=73)


def placement(p):
    if p.block_type == 'CUBE':
        return trimesh.creation.box(p.dimensions).apply_translation(p.position)
    assert p.block_type == 'MESH'
    v = np.array(p.parameters['vertices'])*p.dimensions+p.position
    return trimesh.Trimesh(v, p.parameters['faces'], process=False)


def podium():
    # Broad landings separate the aligned ten-riser flights. The third xumi
    # and its carved ramp belong to the hall document itself.
    for i in range(2):
        x,z,y = 47-6*i,30-6*i,1.6*i
        for j,inset in enumerate((0,.11,.24,.24,.11,0)):
            a,b = x-inset,z-inset
            lo = y+j*.24
            yield 'heart',block(-a+.6,a-.6,lo,lo+.24,-b+.6,b-.6)
            for k in range(4):
                w,d = (a,b) if k%2==0 else (b-.6,a)
                marks = np.linspace(-w,w,round(w)+1)
                yield from turn((('marble',block(l,r,lo,lo+.24,-d,-d+.6))
                                 for l,r in zip(marks,marks[1:])),k*pi/2)
        for j in range(x):
            for k in range(z):
                yield 'paving',block(2*j-x,2*j-x+2,y+1.44,y+1.6,2*k-z,2*k-z+2)
        base = chinese.Hall(request())
        base.tx,base.tz,base.cap,base.side_stairs = x,z,.16,True
        base.stairs(1.6,10,.16,.32)
        base.rails(1.6,10)
        for p in base.placements:
            yield p.role,placement(p).apply_translation([0,y,0])


def facet(r):
    # Triangular pendentive closes the square shoulder against a mitred octagon.
    points = [(x,y,z) for x,z in [(r,-r),(r*SPLAY,-r),(r,-r*SPLAY)] for y in (0,.22)]
    yield 'pendentive',trimesh.convex.convex_hull(np.array(points))
    for i in range(7):
        a,h = r-.34*i,.22*i
        yield 'well',sector(a-.5,a,h,h+.22)
        for j in range(5):
            t = -.8+j*.4
            yield 'leaf',sector(a-.48,a-.36,h-.06,h,t-.11,t+.11)
    yield 'lip',sector(r-2.38,r-2.04,1.54,1.64)


def zaojing(w,r):
    for s in (-1,1):
        x = s*(r+w)/2
        yield 'trimmer',block(x-(w-r)/2,x+(w-r)/2,0,.22,-r,r)
    for i in range(8):
        for role,m in turn(facet(r),i*pi/4):
            if role!='pendentive' or i%2==0:
                yield role,m
    yield 'mirror',drum(r-2.04,1.64,1.77)
    yield 'pearl',trimesh.creation.icosphere(2,.35).apply_translation([0,1.31,0])


def chamber(doc):
    # Replace five entire coffer rows in the middle bay. Keep both end carriers.
    rows = sorted((p for p in doc.placements if p.parameters.get('part')=='carrier'
                   and abs(p.position[0])<.01),key=lambda p:p.position[2])
    front,back = rows[6],rows[11]
    center = (front.position[2]+back.position[2])/2
    radius = back.position[2]-center-front.dimensions[2]/2
    y = front.position[1]-front.dimensions[1]/2
    for role,m in zaojing(front.dimensions[0]/2,radius):
        yield role,m.apply_translation([0,y,center])
    for p in doc.placements:
        x,_,z = p.position
        if p.role in ('coffer','ceiling_rib','boss') and abs(x)<front.dimensions[0]/2 and abs(z-center)<radius:
            continue
        yield p.parameters.get('name',p.role),placement(p)


def members():
    yield from podium()
    for role,m in chamber(chinese.build_document(request())):
        yield role,m.apply_translation([0,3.2,0])
