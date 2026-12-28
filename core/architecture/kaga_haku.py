"""Kanazawa gold-leaf guild, imagined monumental beating machines. Y up, metres."""
from math import cos, sin, tan, pi, tau
import numpy as np
from trimesh.transformations import rotation_matrix
from .akita import rod
from .garan import place
from .kigumi import block
from .woolhall import cut_stock


def rocker():
    """Square arbor through a boxed eye; vertical draw key crosses both cheeks."""
    x = [-3,-.16,-.06,.06,.16,2.7]
    y = [-.35,-.16,.16,.35]
    z = [-.24,-.07,.07,.24]
    yield 'lever',cut_stock(x,y,z,lambda i,j,k: not (1<=i<=3 and j==1 or i==2 and k==1))
    yield 'arbor',cut_stock(x[1:-1],y[1:-1],[-.55,-.07,.07,.55],lambda i,j,k: i!=1 or k!=1)
    yield 'key',block(-.06,.06,-.48,.48,-.07,.07)
    yield 'hammer',block(2.1,2.7,-1.25,-.35,-.32,.32)


CAM_Y = .35+.37*cos(pi/16)


def drive(phase):
    """Find tangency against the actual sixteen flats, not an ideal circle."""
    cam = rod((0,0,-.19),(0,0,.19),.56).apply_translation([0,-.19,0])
    cam.apply_transform(rotation_matrix(phase+pi/16,[0,0,1])).apply_translation([-2.2,CAM_Y,0])
    x,y,_ = cam.vertices.T
    lo,hi = 0.,.25
    for _ in range(40):
        a = (lo+hi)/2
        if min(y*cos(a)-x*sin(a)) < .35:
            lo = a
        else:
            hi = a
    yield 'cam',cam
    for role,m in rocker():
        yield role,m.apply_transform(rotation_matrix(hi,[0,0,1]))


def machine(phase):
    for role,m in drive(phase):
        yield role,m.apply_translation([0,2.2,0])
    yield 'anvil',block(1.8,3,0,.92,-.6,.6)
    yield 'gold',block(2,2.8,.92,.95,-.4,.4)
    for s in (-1,1):
        for x,h,d in ((0,2.2,.55),(-2.2,2.2+CAM_Y,.19)):
            yield 'journal',rod((x,h,d*s),(x,h,1.05*s),.13)
            yield 'stand',block(x-.23,x+.23,0,h-.13,*sorted((s*.6,s*.94)))
            for t in (-1,1):
                yield 'lug',block(x+t*.18-.05,x+t*.18+.05,h-.13,h+.15,*sorted((s*.6,s*.94)))


Q = tan(pi/8)


def facet(a,b,h,t,u=-1,v=1,rise=0,curl=0):
    """Across one octant, u and v are fractions of the half chord."""
    m = block(u,v,h,h+t,a,b)
    x,y,z = m.vertices.T
    y += rise*(z-a)/(b-a)+curl*x*x
    x *= Q*z
    return m


def face(levels):
    for i in range(18):
        yield 'board',facet(.5+i,1.5+i,-.24, .24)
    yield "corepost",block(-.26,.26,0,10+7*(levels-1),2.74,3.26)
    for k in range(levels-1):
        h = 10+7*k
        yield "joist",block(-.22,.22,h-.78,h-.24,3,16-3*k)
        yield "ring",facet(2.76,3.24,h-.78,.54)
    for k in range(levels):
        r,h = 16-3*k,10+7*k
        base = 0 if not k else h-7
        for u in (-1,-.5,0,.5):
            x = u*Q*r
            yield 'post',block(x-.27,x+.27,base,h,r-.27,r+.27)
            for j in range(3):
                w = .38+j*.17
                yield 'arm',block(x-w,x+w,h-1.2+j*.4,h-.8+j*.4,r-.45,r+.9+j*.7)
            if u not in (-.5,0):
                for j in range(10):
                    p = u+j*.05
                    yield 'renji',facet(r-.08,r+.08,base+.5,h-base-2,p,p+.022)
        for y in (base+.32,h-1.5):
            yield "sill",facet(r-.15,r+.15,y,.18)
        yield 'tie',facet(r-.32,r+.32,h-.55,.55)
        inner = .48 if k==levels-1 else r-3
        rows = 18 if k==levels-1 else 10
        def roof(f):
            return inner+(r+3-inner)*f,h+.34+(1-f)**1.6*(7 if k==levels-1 else 4)
        for j in range(rows):
            a,y = roof(j/rows)
            b,end = roof((j+1)/rows)
            for i in range(28):
                u,v = i/14-1,(i+1)/14-1
                yield 'gold' if not i or j==rows-1 else 'kawara',facet(a,b,y,.16,u,v,end-y,.86)
                if i%4==0:
                    yield 'rafter',facet(a,b,y-.34,.34,u,u+.044,end-y,.86)
        if k<levels-1:
            for i in range(10):
                yield 'loft',facet(3+i*(r-3)/10,3+(i+1)*(r-3)/10,h-.24,.24)


def hall(levels):
    yield 'plinth',block(-.5,.5,-.24,0,-.5,.5)
    yield 'heart',rod((0,0,0),(0,10+7*levels+1,0),.49)
    for i in range(8):
        turn = rotation_matrix(i*pi/4,[0,1,0])
        for role,m in face(levels):
            yield role,m.apply_transform(turn)
        for role,m in machine(i*pi/4):
            yield role,m.apply_translation([0,0,10]).apply_transform(turn)
    for j in range(9):
        y = 10+7*levels+j*.58
        yield 'gold',rod((0,y,0),(0,y+.58,0),1.25-.13*j)


def members():
    yield 'court',block(-72,72,-1,-.24,-54,54)
    yield from hall(5)
    for s in (-1,1):
        for t in (-1,1):
            yield from place(hall(3+t),48*s,30*t)
