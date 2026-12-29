"""Sandan — imaginary three-bank Takayama lion theatre. Metres, Y up."""
import numpy as np
from trimesh.creation import extrude_triangulation
from .takayama_shishi import mask, jaw
from .hikone_kaidan import journal
from .kigumi import block, sori, tokyo
from .garan import gallery, place

SITES = [(11*i,10+10*k,17*k) for k in range(3) for i in range(k-3,4-k)]
CHIN = (0,0,-6)


def saddle(r=.22):
    """Split the bore at its diameter; cheek plates retain the lid."""
    a = np.arange(25)*np.pi/24
    ray = np.column_stack((np.sin(a),np.cos(a)))
    ray[[0,-1],0] = 0
    outer = .5*ray/abs(ray).max(1)[:,None]
    faces = [(i,i+1,i+25) for i in range(24)]+[(i+25,i+1,i+26) for i in range(24)]
    for sign,role in [(-1,'bed'),(1,'lid')]:
        m = extrude_triangulation(np.vstack((r*ray,outer)),np.array(faces),.8)
        m.vertices[:] = m.vertices[:,[2,0,1]]-[.4,0,0]
        yield role,m.apply_scale([1,sign,1])
    for s in (-1,1):
        yield 'strap',block(-.28,.28,-.94,.5,s*.57-.07,s*.57+.07)
        yield 'hook',block(-.28,.28,.5,.64,s*.44-.2,s*.44+.2)
    yield 'foot',block(-.4,.4,-1.2,-.5,-.5,.5)


def rocker(r=.22):
    yield 'barrel',journal(-2,2,r+.006,.46)
    for s in (-1,1):
        x = 1.12*s
        yield 'arm',block(x-.18,x+.18,-.31,.31,-2,-.46)
    for role,m in mask():
        yield role,m.apply_translation(CHIN)


def tower(h,k):
    for s in (-1,1):
        u = 2.4*s
        yield 'spine',block(u-.4,u+.4,0,h-1.2,-.5,.5)
        for role,m in saddle():
            yield role,m.apply_translation((u,h,0))
        for d in (-1,1):
            x,z = 4*s,d*4
            yield 'pad',block(x-.53,x+.53,0,.4,z-.53,z+.53)
            yield 'post',block(x-.28,x+.28,.4,h+4,z-.28,z+.28)
            yield from tokyo(x,h+4,z,d)
        yield 'plate',block(-4.6,4.6,h+4.64,h+5,s*4.32-.28,s*4.32+.28)
        for j in range(k+1):
            y = 1+10*j
            yield 'nuki',block(-4.56,4.56,y,y+.4,s*4-.16,s*4+.16)
            yield 'tie',block(s*4-.18,s*4+.18,y+.4,y+.75,-4.5,4.5)
            for i in range(32):
                x = -4+i/4
                yield ('jade','indigo','scarlet')[k],block(x,x+.25,y+.4,y+3.4,s*4-.09,s*4+.09)
                yield 'gilt',block(x,x+.18,y+.4,y+.62+abs(i-16)*.11,s*4-.16,s*4-.09)
    yield 'shaft',journal(-3,3,.22).apply_translation((0,h,0))
    yield 'deck',block(-4.7,4.7,h+5,h+5.2,-4.7,4.7)
    yield from sori(5.36,5.36,5.1,3,h+5.2,9)
    yield 'gilt',block(-.26,.26,h+8.36,h+9,-.26,.26)


def moving():
    for p in SITES:
        for role,m in rocker():
            yield role,m.apply_translation(p)
        for role,m in jaw():
            yield role,m.apply_translation(np.add(p,CHIN))


def members():
    yield 'yard',block(-44,44,-.4,0,-16,47)
    yield from place(gallery(-44,44),0,44)
    for x,h,z in SITES:
        yield from place(tower(h,z//17),x,z)
    yield from moving()
