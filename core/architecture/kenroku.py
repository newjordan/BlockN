"""Kenroku-inspired snow garden and concentric winter audience tower.
Invented split rope combs, static straight lines; Y up, metres.
"""
from math import pi, sin, cos
import numpy as np
from .garan import place
from .hida import timber
from .kigumi import block, solid
from .woolhall import cut_stock


STEP = pi/16


def point(a,y,r):
    return r*sin(a),y,r*cos(a)


def sector(a,b,y,r,s,h,rise=0):
    return solid([point(t,y+j+u*rise,r+u*(s-r))
                  for t in (a,b) for j in (0,h) for u in (0,1)])


def wrap(mesh):
    a,y,r = mesh.vertices.copy().T
    mesh.vertices[:] = np.column_stack((r*np.sin(a),y,r*np.cos(a)))
    return mesh


def crown():
    # Unroll the half cylinder to cut sixteen open-top rope seats per jaw.
    # Shared chord stations keep both retaining bands flush with the jaws.
    for hand in (0,1):
        angles = [(16*hand+i+u)*STEP for i in range(16) for u in (0,.26,.74)]
        angles.append((hand+1)*pi)
        for role,r,s,y,h in [('band',.88,.96,0,.16),
                             ('lid',.42,.88,.68,.12)]:
            yield role,wrap(cut_stock(angles,[y,y+h],[r,s],lambda *_:True))
        yield 'jaw',wrap(cut_stock(angles,[0,.43,.68],[.42,.88],
                                   lambda i,j,k: j==0 or i%3!=1))
        for i in range(16):
            a,b = angles[3*i+1:3*i+3]
            yield 'ferrule',sector(a,b,.43,.42,.88,.25)


def pine(h):
    yield 'island',block(-4,4,-.6,0,-4,4)
    angles = [(i+u)*STEP for i in range(32) for u in (0,.26,.74)]
    # Solid polygon shaft with a broad bearing shoulder at each comb.
    import trimesh
    for y,b,r in [(0,h-6,.88),(h-6,h-5,.42),(h-5,h,.88),(h,h+1,.42)]:
        yield 'mast',trimesh.convex.convex_hull([point(a,v,r) for a in angles for v in (y,b)])
    for tier in range(2):
        top = h-6*tier
        for role,m in crown():
            yield role,m.apply_translation([0,top,0])
        for i in range(32):
            a = (i+.5)*STEP
            r = 6.7-3.1*tier+.46*sin(5*a)
            y = 3+3*tier+.66*cos(3*a)
            end = point(a,y,r)
            yield 'cord',timber(point(a,top+.55,.87),end,.031)
            yield 'bough',timber(point(a,y-1.6,.8),end,.125)
            for side in (-1,1):
                for j in range(3):
                    tip = point(a+side*.72/r,y+.39-j*.17,r-.35-j*.59)
                    root = point(a,y-j*.17,r-j*.59)
                    yield 'pine',timber(root,tip,.24)
                    yield 'snow',timber(np.add(root,[0,.3,0]),np.add(tip,[0,.3,0]),.11)


def tower():
    yield 'plinth',block(-19,19,-.7,0,-19,19)
    for level,R in enumerate((18,13,8)):
        y = 8*level
        for i in range(32):
            a,b = i*STEP,(i+1)*STEP
            for j in range(2*R-4):
                yield 'board',sector(a,b,y,2+.5*j,2.5+.5*j,.24)
            for r in (3,8,13,18):
                if r>R:
                    continue
                yield 'pillar',timber(point(a,y+.24,r),point(a,y+6,r),.24)
                for k in range(3):
                    w = .32+.23*k
                    yield 'masu',sector(a-w/r,a+w/r,y+6+.32*k,r-.32,r+.32,.32)
                yield 'ring',sector(a,b,y+6.96,r-.24,r+.24,.52)
            yield 'tie',timber(point(a,y+7.74,2),point(a,y+7.74,R+.4),.26)
            if i not in (15,16):
                yield 'paper',sector(a,b,y+.24,R-2,R-1.94,5.76)
                for j in range(8):
                    t = a+j*STEP/8
                    yield 'renji',sector(t,t+.004,y+.24,R-1.94,R-1.85,5.76)
                    yield 'sill',sector(a,b,y+.24+j*.72,R-1.85,R-1.8,.07)
            inner = R-5 if level<2 else .4
            def roof(r):
                return y+8.5+.38*(R-r)+(.05 if level==2 else .01)*max(0,R-r)**2
            yield "prop",timber(point(a,y+8,inner if level<2 else 2),
                                point(a,roof(inner if level<2 else 2)-.13,inner if level<2 else 2),.13)
            for j in range(18):
                r = inner+(R+3-inner)*j/18
                s = inner+(R+3-inner)*(j+1)/18
                yield 'rafter',timber(point(a,roof(r)-.13,r),point(a,roof(s)-.13,s),.13)
                for k in range(12):
                    t = a+k*STEP/12
                    yield 'snow' if j<17 else 'kawara',sector(t,t+STEP/12,roof(r),r,s,.2,roof(s)-roof(r))
    yield 'spire',block(-.4,.4,-.6,37,-.4,.4)
    for j in range(9):
        for i in range(32):
            yield 'gold',sector(i*STEP,(i+1)*STEP,31+j*.6,.39,1.5-.12*j,.18)


def members():
    yield 'ice',block(-45,45,-1,-.6,-45,45)
    yield from tower()
    for i in range(12):
        a = (i+.5)*pi/6
        yield from place(pine(23+4*cos(3*a)),34*sin(a),34*cos(a))
