"""Akita Kantō bowl: two crescent stands around a crown of fixed festival poles.
Invented laminated bamboo couplers, metres Y up, not portable festival equipment.
"""
from math import tau
from trimesh.transformations import rotation_matrix
from .akita import lanterns, rod
from .hida_school import sector
from .kigumi import block
from .woolhall import cut_stock


def coupling():
    """One square ferrule. Opposite ends lock across perpendicular grain faces."""
    a = [-.35,-.2,-.08,.08,.2,.35]
    y = [-.8,-.53,-.37,0,.37,.53,.8]
    shell = cut_stock(a,y,a,lambda i,j,k: not (
        (1<=i<=3 and 1<=k<=3) or (j==1 and k==2) or (j==4 and i==2)))
    yield 'sleeve',shell
    for sign in (-1,1):
        plug = cut_stock(a[1:-1],y[:4],a[1:-1],lambda i,j,k: j!=1 or k!=1)
        key = block(-.56,.56,-.53,-.37,-.08,.08)
        for role,m in [('heel' if sign<0 else 'head',plug),
                       ('cross' if sign<0 else 'fore',key)]:
            if sign>0:
                m.vertices[:] = m.vertices[:,[2,1,0]]*[1,-1,1]
            yield role,m


def standard(h,field):
    yield 'ishi',block(-1,1,0,.6,-1,1)
    yield 'bamboo',rod((0,.6,0),(0,h-.8,0),.2)
    yield 'bamboo',rod((0,h+.8,0),(0,h+14,0),.16)
    for role,m in coupling():
        yield role,m.apply_translation([0,h,0])
    for j in range(4):
        yield 'brace',rod((.9,.6,0),(.2,4,0),.09).apply_transform(rotation_matrix(j*tau/4,[0,1,0]))
    yield from lanterns(h,field)


def wing(start):
    step = tau/48
    for i in range(start,start+20):
        def arc(a,b,y,t,u=0,v=1,slope=0):
            return sector(a,b,y,t,(i+u)*step,(i+v)*step,slope)
        for tier in range(3):
            r = 27+9*tier
            h = 1+6*tier
            roof = h+8
            for p in (r+.5,r+8.5):
                yield 'ishi',arc(p-.52,p+.52,0,.5,0,.16)
                yield 'post',arc(p-.3,p+.3,.5,roof-1, .025,.135)
                yield 'nuki',arc(p-.31,p+.31,roof-1,.5)
                yield 'gold',arc(p-.47,p+.47,roof-.5,.5,0,.16)
            yield 'tie',arc(r,r+9,roof,.32,.02,.14)
            for j in range(9):
                a = r+j
                b = h+.47*j
                yield 'riser',arc(a,a+.16,0,b-.2)
                yield 'tread',arc(a,a+1,b-.2,.2)
                if 0<j<8 and i%5:
                    for k in range(5):
                        u = .2+.15*k
                        yield 'seat',arc(a+.38,a+.88,b+.39,.09,u,u+.14)
                        yield 'leg',arc(a+.54,a+.72,b,.39,u+.04,u+.1)
                if i%5==0 and j<8:
                    yield 'step',arc(a,a+.5,b,.235,.16,1)
            yield "king",arc(r+8.3,r+8.7,roof+.32,2.8,.03,.13)
            yield "purlin",arc(r+8.35,r+8.65,roof+3.12,.566)
            if i%5==0 and tier<2:
                for k in range(7):
                    yield "step",arc(r+8+k/7,r+8+(k+1)/7,h+3.76,.32*(k+1),.16,1)
            yield "purlin",arc(r+.35,r+.65,roof+.32,.55)
            for k in range(7):
                u = k/7
                yield 'rafter',arc(r-1,r+9,roof+.4,.26,u,u+.04,.36)
                for j in range(20):
                    a = r-1+.5*j
                    yield 'kawara',arc(a,a+.5,roof+.66+.18*j,.13,u,u+1/7,.36)
            yield 'ridge',arc(r+8.7,r+9,roof+4.26,.32)
            yield 'fascia',arc(r-1,r-.8,roof+.06,.6)
            if i%5==0:
                if tier==0:
                    for k in range(4):
                        yield 'step',arc(r-1+k/4,r-1+(k+1)/4,0,.25*(k+1),.16,1)
                continue
            yield 'rail',arc(r+.1,r+.23,h+1,.13)
            for j in range(14):
                yield 'red',arc(r+.11,r+.21,h,1,j/14,j/14+.021)


def members():
    yield 'court',rod((0,-1,0),(0,0,0),57)
    for start in (2,26):
        yield from wing(start)
    for n,r,h in ((14,21,10),(7,11,17),(1,0,24)):
        for i in range(n):
            pose = rotation_matrix(-tau*i/n,[0,1,0])
            for role,m in standard(h,'red' if n==7 else 'amber'):
                m.apply_transform(rotation_matrix(tau/4,[0,1,0]))
                yield role,m.apply_translation([r,0,0]).apply_transform(pose)
