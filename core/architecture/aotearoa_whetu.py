"""Whetū — speculative Māori-inspired navigation campus, not a reconstruction.
Four open waka workshops around a 32-bearing teaching compass. Y up, metres.
"""
from math import pi, tan
import trimesh
from .woolhall import block, cut_stock, brace


def turn(i,n):
    return trimesh.transformations.rotation_matrix(2*pi*i/n,[0,1,0])


def cradle(t=.12):
    """Fork carved from a single post; flat flax bindings through paired eyes.
    One four-metre ridge billet per bent. Bands shown closed, knots omitted.
    """
    zs = [-.55,-.26-t/2,-.26+t/2,.26-t/2,.26+t/2,.55]
    xs = [-.78,-.51,.51,.78]
    post = cut_stock(xs,[.3,13-t,13,13.4,13.84],zs,
                     lambda i,j,k: not (j==3 and i==1 or j==1 and k in (1,3)))
    yield 'totara',post
    yield 'spine',cut_stock(xs[1:3],[13.4,14,14+t,14.6],[-2,*zs[1:-1],2],
                            lambda i,j,k: not (j==1 and k in (1,3)))
    for z in (-.26,.26):
        yield 'flax',cut_stock([-.78-t,-.78,.78,.78+t],[13-t,13,14,14+t],
                               [z-t/2,z+t/2],lambda i,j,k: i!=1 or j!=1)


def waka():
    # Loft each strake between matching station profiles. The inner rib faces
    # use the same quadratic flare as the planks, offset one plank thickness.
    for s in (-1,1):
        for j in range(12):
            def strip(z0,z1,inside,outside):
                m = block(inside,outside,j,j+1,z0,z1)
                for v in m.vertices:
                    d,h,z = v
                    q = ((z-39)/17)**2
                    v[:] = s*(.28+(1-.94*q)*(2.5*h/12-.84*(h/12)**2)+d), .55+2*q+h*.16,z
                if s<0:
                    m.invert()
                return m
            for z in range(22,56):
                yield ('red' if j==11 else 'hull'),strip(z,z+1,0,.095)
            for z in range(23,56,2):
                yield 'rib',strip(z-.11,z+.11,-.15,0)
    for z in range(22,56):
        keel = block(-.375,.375,.3,.55,z,z+1)
        keel.vertices[:,1] += 2*((keel.vertices[:,2]-39)/17)**2
        yield 'keel',keel
    for z in range(23,56,2):
        q = ((z-39)/17)**2
        w,y = .28+1.66*(1-.94*q),2.47+2*q
        yield 'thwart',block(-w-.25,w+.25,y,y+.15,z-.18,z+.18)
        for x in (-w,w):
            yield 'cord',cut_stock([x-.24,x-.18,x+.18,x+.24],[y-.37,y-.31,y+.15,y+.21],
                                   [z-.05,z+.05],lambda i,j,k: i!=1 or j!=1)
        yield 'bed',block(-.8,.8,0,y-2.17,z-.16,z+.16)


def workshop():
    yield 'red',block(-.55,.55,14.6,14.98,17,61)
    joint = list(cradle())
    boat = list(waka())
    for z in range(19,60,4):
        yield 'ishi',block(-1,1,0,.3,z-.83,z+.83)
        for role,m in joint:
            yield role,m.copy().apply_translation([0,0,z])
        for s in (-1,1):
            x = s*10
            yield 'red',block(x-.31,x+.31,0,7.45,z-.32,z+.32)
            yield 'knee',brace(x,5,z,-s*2,4.21)
            for j in range(12):
                yield 'ivory' if j%3 else 'ink',brace(-s*.49,.6+j,z-.66,s*.49,.45)
    for s in (-1,1):
        for role,m in boat:
            yield role,m.copy().apply_translation([s*5,0,0])
        for j in range(16):
            x = s*(.55+(j+.5)*11.45/16)
            for k in range(44):
                z = 17+k
                tile = block(x-.357,x+.357,15.05,15.25,z,z+.996)
                tile.vertices[:,1] -= s*.68*tile.vertices[:,0]
                stripe = (j+min(k%12,12-k%12))%12
                yield ('ink' if stripe==0 else 'red' if stripe<3 else 'reed'),tile
        for z in range(17,62):
            m = block(*sorted([s*.55,s*12]),14.65,15.05,z-.14,z+.14)
            m.vertices[:,1] -= s*.68*m.vertices[:,0]
            yield 'barge' if z in (17,61) else 'rafter',m
        plate = block(s*10-.31,s*10+.31,7.45,7.85,17,61)
        top = plate.vertices[:,1]>7.5
        plate.vertices[top,1] = 14.65-s*.68*plate.vertices[top,0]
        yield 'plate',plate
        for k in range(40):
            z = 19+k
            for j in range(14):
                y = .2+j*.48
                yield ('ivory' if (j+k)%5 else 'ink'),block(s*10-.12,s*10+.12,y,y+.25,z+.32,z+.68)
            yield 'red',block(s*10-.1,s*10+.1,0,7.45,z+.45,z+.55)


def members():
    yield 'sand',block(-63,63,-.6,0,-63,63)
    lodge = list(workshop())
    for i in range(4):
        for role,m in lodge:
            yield role,m.copy().apply_transform(turn(i,4))
    for i in range(32):
        mat = turn(i,32)
        length = 16 if i%8==0 else 13 if i%4==0 else 10 if i%2==0 else 7
        for s in (-1,1):
            ray = block(0,1,0,.15,.4,length)
            ray.vertices[:,0] *= s*ray.vertices[:,2]*tan(pi/32)*.9*(length-ray.vertices[:,2]+.02)/length
            if s<0:
                ray.invert()
            yield ('ink' if s<0 else 'ivory'),ray.apply_transform(mat)
        yield 'marker',block(-.21,.21,0,length*.35,16.2,16.62).apply_transform(mat)
        yield 'star',trimesh.creation.icosphere(subdivisions=1,radius=.42).apply_translation(
            [0,length*.35+.33,16.41]).apply_transform(mat)
