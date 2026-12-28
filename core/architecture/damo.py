"""Debre Damo-inspired highland church study, not a measured reconstruction.
Y up. Double wooden wall belts with cross-lapped projecting heads.
"""
from math import pi
from trimesh.transformations import rotation_matrix
from .kigumi import block
from .woolhall import cut_stock


def belt():
    xs = [-2,-.28,-.08,.08,.28,2]
    for z in (-.4,.4):
        yield 'runner',cut_stock(xs,[0,.3,.6],[z-.2,z-.08,z+.08,z+.2],
            lambda i,j,k: i in (0,4) or (j==0 and not (i==2 and k==1)))
    yield 'head',cut_stock(xs[1:-1],[0,.3,.6],
        [-1.14,-.6,-.48,-.32,-.2,.2,.32,.48,.6,1.14],
        lambda i,j,k: k in (0,4,8) or (j==1 and not (i==1 and k in (2,6))))
    for z in (-.4,.4):
        yield 'drift',block(-.08,.08,0,.6,z-.08,z+.08)


def wall(x,z,turn,bottom,top,door=False,window=False):
    pose = rotation_matrix(turn,[0,1,0])
    stock = list(belt())
    for level in range(bottom,top):
        pose[:3,3] = [x,2*level,z]
        if door and level<3:
            for s in (-1.8,1.8):
                yield 'jamb',block(s-.2,s+.2,0,2,-.67,.67).apply_transform(pose)
            continue
        for role,m in stock:
            yield role,m.copy().apply_transform(pose)
        opening = window and level==top-2
        for j in range(4):
            for i in range(8):
                if opening and 2<=i<6:
                    continue
                a,b = -2+i*.5,.6+.35*j
                role = 'ochre' if (i+j+level)%4 else 'sand'
                yield role,block(a,a+.5,b,b+.35,-.55,.55).apply_transform(pose)
        if opening:
            for a in (-.95,0,.95):
                yield 'jamb',block(a-.05,a+.05,.6,2,-.6,.6).apply_transform(pose)
            for j in range(1,7):
                b = .6+.2*j
                yield 'grille',block(-1,1,b,b+.05,-.18,-.08).apply_transform(pose)


def coffer(x,z):
    """Stepped octagram relief on the underside of each ceiling panel."""
    yield 'panel',block(x-2,x+2,16,16.16,z-2,z+2)
    for i in range(8):
        pose = rotation_matrix(i*pi/4,[0,1,0])
        pose[:3,3] = [x,16,z]
        for radius,h,role in ((1.55,.24,'rim'),(1.34,.15,'gold')):
            m = block(radius,radius+.14,-h,0,-1,1)
            m.vertices[:,2] *= m.vertices[:,0]*(2**.5-1)
            yield role,m.apply_transform(pose)
        m = block(.24,1.32,-.18,0,-.09,.09)
        m.vertices[:,2] *= m.vertices[:,0]*2
        yield 'petal' if i%2 else 'gold',m.apply_transform(pose)
    yield 'boss',block(x-.24,x+.24,15.62,16,z-.24,z+.24)


def members():
    for i in range(23):
        for j in range(15):
            depth = 7+(7*i+11*j+i*j)%9
            yield 'ishi',block(3*j-22.5,3*j-19.5,-depth,-.6,3*i-34.5,3*i-31.5)
    yield 'plinth',block(-20,20,-.6,0,-31,31)
    for s in (-1,1):
        for z in range(-26,27,4):
            yield from wall(18.6*s,z,pi/2,0,5,window=z%8==2)
            yield from wall(8*s,z,pi/2,5,8,window=True)
        for x in range(-16,17,4):
            yield from wall(x,28.6*s,0,0,5,door=x==0,window=x%8==0)
        # Raised end screens span the full width of the nave plus corner returns.
        for x in range(-6,7,4):
            yield from wall(x,28.6*s,0,5,8,window=True)
        for side in (-1,1):
            a = side*8.3
            yield 'corner',block(a-.3,a+.3,10,16,28.6*s-.6,28.6*s+.6)
        for z in range(-24,25,4):
            yield 'sand',block(s*8-.9,s*8+.9,0,.6,z-.9,z+.9)
            yield 'mast',block(s*8-.58,s*8+.58,.6,8,z-.58,z+.58)
            for j in range(4):
                r = .7+j*.26
                yield 'capital',block(s*8-r,s*8+r,8+j*.3,8.3+j*.3,z-r,z+r)
        yield 'plate',block(s*8-1.2,s*8+1.2,9.2,10,-28,28)
        for u in (8.9,18.6):
            yield "ledger",block(u*s-.3,u*s+.3,10.6 if u<10 else 10,10.9,-28,28)
        for z in range(-24,25,4):
            yield "ledge",block(8.9*s-.3,8.9*s+.3,10,10.6,z-.4,z+.4)
        for j in range(112):
            z = -28+.5*j
            yield 'joist',block(14.3*s-5.7,14.3*s+5.7,10.9,11.28,z,z+.32)
            yield 'earth',block(14.3*s-5.7,14.3*s+5.7,11.28,11.54,z,z+.5)
    for z in range(-26,27,4):
        for x in range(-6,7,4):
            yield from coffer(x,z)
    for z in range(-28,29,4):
        yield 'beam',block(-7.4,7.4,15.35,16,z-.16,z+.16)
        if abs(z)<28:
            for s in (-1,1):
                yield "corbel",block(7.15*s-.3,7.15*s+.3,15,15.35,z-.24,z+.24)
    for j in range(140):
        z = -28+j*.4
        yield 'joist',block(-9.6,9.6,16.16,16.6,z,z+.26)
        yield 'earth',block(-9.6,9.6,16.6,16.92,-30+60*j/140,-30+60*(j+1)/140)
    for s in (-1,1):
        yield 'fascia',block(s*9.5-.1,s*9.5+.1,16.92,17.4,-30,30)
        yield 'fascia',block(-9.4,9.4,16.92,17.4,s*29.9-.1,s*29.9+.1)
        yield 'cross',block(-.17,.17,16.92,20.6,s*28-.17,s*28+.17)
        yield 'cross',block(-1,1,19,19.34,s*28-.17,s*28+.17)
