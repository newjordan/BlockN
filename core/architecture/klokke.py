"""Stave minster: return galleries and detached three-bell kampanile, Y up."""
import numpy as np
import trimesh
from . import stave
from .kigumi import block, solid, _U, _V, _W


def keyed(pin):
    """Replace plain drift with headed oak bolt and transverse tapered tusk."""
    _, h, z = pin.bounds.mean(0)
    # Work in YZ, extrude along X. Flat front bears on the far blade.
    outside = [(-.07,-.24),(.07,-.24),(.07,.46),(-.07,.46)]
    slot = [(-.04,.24),(.04,.24),(.04,.34),(-.04,.34)]
    shaft = stave._pierced(outside,slot,-.07,.14)
    rim = shaft.vertices[:,1] > .33
    rim &= shaft.vertices[:,1] < .35
    shaft.vertices[rim,1] -= .2*shaft.vertices[rim,2]
    shaft.vertices = shaft.vertices[:,[2,0,1]]+[0,h,z]
    yield 'bolt', shaft
    yield 'head', block(-.14,.14,h-.14,h+.14,z-.34,z-.24)
    x = -.24+.48*_U
    yield 'tusk', solid(np.column_stack((x,h-.04+.08*_V,z+.24+(.1-.2*x)*_W)))


def returns():
    for s in (-1,1):
        for i in range(60):
            x = -12+.4*i
            yield 'board', block(x,x+.4,0,.4,s*20-2,s*20+2)
        for x in range(-12,13,3):
            if not x:
                continue
            yield 'porch', stave._round_stock((x,.4,s*22),(x,3.5,s*22),.19)
            for d in (-1,1):
                if abs(x+d)<=12:
                    yield 'knee', stave._round_stock((x,2.5,s*22),(x+d,3.5,s*22),.1)
        yield 'plate', block(-12.4,12.4,3.5,3.8,s*22-.16,s*22+.16)
        yield 'plate', block(-12,12,5.5,5.8,s*18-.18,s*18+.18)
        for i in range(-12,13):
            yield 'jack', stave._round_stock((i,5.95,s*18),(i,3.65,s*22.6),.15)
        for j in range(15):
            run = (j+_W)*.31
            for i in range(62):
                x = -12.4+.4*(i+_U)
                yield ('pine','pitch','tar')[(i+j*j)%3], solid(np.column_stack((
                    x,6.11-.5*run+(.08+.05*_W)*_V,18+run))).apply_scale([1,1,s])


def hood(base, low, high, rise, rows):
    """Four mitred faces; shingle count diminishes toward the apex."""
    for j in range(rows):
        t = (j+_W)/rows
        r = low+(high-low)*t
        n = int(np.ceil(5*r.max()))
        for i in range(n):
            v = np.column_stack((r*(2*(i+_U)/n-1),base+rise*t+(.2-.08*_W)*_V,-r))
            for side in range(4):
                yield ('tar','pitch','pine')[(side+i+j)%3], solid(v.copy())
                v = v[:,[2,1,0]]*[1,1,-1]


def tower():
    yield 'pad', block(-5,5,0,.6,-5,5)
    for s in (-1,1):
        for d in (-1,1):
            x,z = s*3,d*3
            yield 'standard', stave._round_stock((x,.6,z),(x,20,z),.36)
            for y in (1,6,11,19.6):
                if s==1:
                    yield 'belt', block(-3.5,3.5,y,y+.4,z-.22,z+.22)
                if d==1:
                    yield 'belt', block(x-.22,x+.22,y-.4,y,-3.5,3.5)
            for y in (1.4,6.4):
                yield 'saltire', stave._round_stock((x,y,z+.14*s),(-x,y+4.6,z+.14*s),.14)
                yield 'saltire', stave._round_stock((x+.14*d,y,z),(x+.14*d,y+4.6,-z),.14)
    yield 'yoke', block(-3.36,3.36,17,17.6,-.28,.28)
    for s in (-1,1):
        yield 'bearing', block(s*3-.3,s*3+.3,16.5,17,-3,3)
    for i in (-1,0,1):
        x = i*1.85
        p = np.array([[0,0],[.38,0],[.5,-.3],[.63,-1.41],[.9,-1.78],
                      [.74,-1.78],[.53,-1.43],[.38,-.32],[.29,-.14],[0,-.14]])
        bell = trimesh.creation.revolve(p[::-1]*(1-.24*abs(i)),sections=32)
        bell.apply_transform(trimesh.transformations.rotation_matrix(-np.pi/2,[1,0,0]))
        yield 'bronze', bell.apply_translation([x,17,0])
        yield 'clapper', stave._round_stock((x,16.88,0),(x,15+.4*abs(i),0),.08)
    for y,a,b,h,n in [(9,5,2.7,3,10),(18,5,2,4,13),(22,2,.09,10,26)]:
        yield from hood(y,a,b,h,n)
        for s in (-1,1):
            for d in (-1,1):
                yield 'hip', stave._round_stock((s*a,y,d*a),(s*b,y+h,d*b),.16)
    yield 'crest', block(-.1,.1,31.8,34,-.1,.1)
    yield 'crest', block(-.7,.7,33,33.18,-.1,.1)


def members():
    for role, mesh in stave.members():
        if role=='pin':
            yield from keyed(mesh)
        else:
            yield role, mesh
    yield from returns()
    for role, mesh in tower():
        yield role, mesh.apply_translation([22,0,-12])
