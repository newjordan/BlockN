"""Tōrōdō study: a suspended field of a thousand votive lights. Y up, m."""
from .garan import place
from .hakama_shoro import members as belfry
from .kigumi import block
from .misogi import hall
from .uto import bored


def hanger(x,z):
    # Twin through-eyes: upper pin rides the nuki, lower pin carries the grill.
    # Join the bored halves into a single cheek by removing their common caps.
    import trimesh
    for side in (-1,1):
        pieces = []
        for y,a,b in [(11,10.68,12.5),(13.856,12.5,14.18)]:
            m = bored(-.11,.11,(a-y)/2,(b-y)/2,-.08,.08,0)
            m.apply_scale([2,2,1]).apply_translation([x,y,z+.4*side])
            m.update_faces(~(abs(m.triangles[:,:,1]-12.5)<1e-8).all(axis=1))
            pieces.append(m)
        cheek = trimesh.util.concatenate(pieces)
        cheek.merge_vertices()
        yield 'strap',cheek
    for role,y in [('seatpin',11),('headpin',13.856)]:
        yield role,block(x-.08,x+.08,y-.08,y+.08,z-.64,z+.64)


def lantern(x,z,h):
    yield 'cord',block(x-.022,x+.022,h+.8,11.5,z-.022,z+.022)
    roof = block(x-.35,x+.35,h+.64,h+.8,z-.35,z+.35)
    v = roof.vertices
    top = v[:,1]>h+.7
    for axis,c in [(0,x),(2,z)]:
        v[top,axis] = c+(v[top,axis]-c)*.23
    yield 'hood',roof
    yield 'silk',block(x-.22,x+.22,h+.08,h+.64,z-.22,z+.22)
    for i in (-1,1):
        for j in (-1,1):
            u,w = x+i*.24,z+j*.24
            yield 'reed',block(u-.02,u+.02,h+.08,h+.64,w-.02,w+.02)
    yield 'gilt',block(x-.28,x+.28,h,h+.08,z-.28,z+.28)
    yield 'tassel',block(x-.04,x+.04,h-.24,h,z-.04,z+.04)


def ceiling():
    for j in range(-5,6):
        z = j*3.2
        for x in (-9.24,-3.08,3.08,9.24):
            yield from hanger(x,z)
        yield 'carrier',block(-11,11,11.08,11.5,z-.28,z+.28)
    for i in range(-12,13):
        x = .88*i
        yield 'lath',block(x-.09,x+.09,11.5,11.72,-16.3,16.3)
        for j in range(-20,20):
            z = .8*j+.4
            yield from lantern(x,z,9.84-.32*(max(abs(i),abs(j+.5)*.6)//3))


def members():
    yield 'ishi',block(-42,42,-4,0,-32,26)
    for j in range(20):
        yield 'approach',block(-7,7,-4,-.2*j,-32.42-.42*j,-32-.42*j)
    for role,m in place(hall(),0,0,2,1.6):
        if role not in ('basin','rim','water'):
            yield role,m
    yield from ceiling()
    for side in (-1,1):
        yield from place(belfry(),30*side,-10,side%4,1.1)
