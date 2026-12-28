"""Sado gold stair. Invented processional mine palace, metres, Y up.
A polygonal winding drum takes up a whole side at each tangent transfer.
"""
from math import pi, sqrt, cos, sin, floor
import trimesh
from .kigumi import block, sori, wedged_bent
from .kenroku import sector
from .woolhall import cut_stock


def spindle():
    xs = [-1,-.3,-.1,.1,.3,1]
    for s in (-1,1):
        m = cut_stock(xs,[0,.3,.5,sqrt(3)/2],[-1.5,1.5],
                      lambda i,j,k: i in (0,4) or (j>0 and (i!=2 or j==2)))
        for v in m.vertices:
            if abs(v[0])==1:
                v[0] *= 1-v[1]/sqrt(3)
        yield 'shell',m.apply_scale([1,s,1])
        yield 'spline',block(-.1,.1,.2,.5,-1.7,1.7).apply_scale([1,s,1])
    yield 'shaft',cut_stock(xs[1:-1],[-.3,-.2,.2,.3],[-3.6,3.6],
                            lambda i,j,k:i!=1 or j==1)


def rot(a):
    return trimesh.transformations.rotation_matrix(a,[0,0,1])


def wheels():
    yield from spindle()
    tip = trimesh.transformations.rotation_matrix(pi/2,[1,0,0])
    for s in (-1,1):
        z = s*2.6
        yield 'hub',cut_stock([-.6,-.3,.3,.6],[-.6,-.3,.3,.6],[z-.6,z+.6],
                              lambda i,j,k:(i,j)!=(1,1))
        for i in range(64):
            a,b = i*pi/32,(i+1)*pi/32
            for role,d,w,r,h in [('rim',-.68,.16,3.9,4.2),('rim',.52,.16,3.9,4.2),
                                 ('step',-.52,1.04,3.92,4.05)]:
                yield role,sector(a,b,z+d,r,h,w).apply_transform(tip)
            if i%8==0:
                for d in (-.6,.45):
                    yield 'spoke',block(.6,3.91,-.11,.11,z+d,z+d+.15).apply_transform(rot(a))
        yield 'journal',trimesh.creation.cylinder(radius=.3,height=1.2,sections=48).apply_translation([0,0,s*4.2])


def hoist(a):
    if abs(a)>pi:
        raise ValueError('stroke')
    turn = rot(a)
    for role,m in wheels():
        yield role,m.apply_transform(turn)
    sides = floor(a/(pi/3)+.5)
    t = a-sides*pi/3
    x,y = cos(t),sin(t)
    b = y-8+sides
    yield 'fall',block(x,x+.08,b,y,-.04,.04)
    yield 'skip',block(x-.55,x+.63,b-1,b,-.6,.6)
    for j in range(4):
        yield 'gold',block(x-.45+.24*j,x-.25+.24*j,b-.15,b,-.62,.62)
    for s in (-1,1):
        yield 'bearing',block(-.45,.45,-6,-.3,s*4.2-.4,s*4.2+.4)


def headframe(a):
    for role,m in hoist(a):
        yield role,m.apply_translation([0,13,0])
    for s in (-1,1):
        for z in (-8,-4,0,4,8):
            x = 7*s
            yield 'pile',block(x-.4,x+.4,0,6.7,z-.4,z+.4)
            yield 'ishi',block(x-.72,x+.72,-.4,0,z-.72,z+.72)
        for z in (-4.2,4.2):
            yield 'sill',block(min(0,7*s),max(0,7*s),6.3,6.7,z-.4,z+.4)
    for i in range(72):
        z = i*.25-9
        for l,r in ([(-8,-.25),(2.25,8)] if -1<=z<1 else [(-8,8)]):
            yield 'board',block(l,r,6.7,7,z,z+.25)
    for z in range(-8,9,4):
        yield from wedged_bent(7,z,7,19)
    for s in (-1,1):
        yield 'plate',block(s*7-.3,s*7+.3,19,19.8,-9,9)
    yield from sori(10,10,5,3,18.7,10)
    for z in (-4,0,4):
        yield from wedged_bent(4,z,21.7,26)
        yield 'king',block(-.19,.19,25.61,30.15 if not z else 26.85,z-.2,z+.2)
    for z in range(-4,5,2):
        yield "joist",block(-5,5,21.05,21.45,z-.17,z+.17)
        for s in (-1,1):
            yield "strut",block(s*4-.16,s*4+.16,19.3,21.05,z-.16,z+.16)
    for s in (-1,1):
        yield "plate",block(s*4-.2,s*4+.2,26,26.85,-5,5)
    for i in range(40):
        yield 'board',block(-5,5,21.45,21.7,i*.25-5,i*.25-4.75)
    yield from sori(7,7,6.8,4.5,25.8,14)
    yield 'finial',trimesh.creation.icosphere(radius=.69,subdivisions=2).apply_translation([0,30.9,0])


def members(angle=.32):
    for i in range(7):
        x,h = 24*(i-3),4*i
        yield 'terrace',block(x-12,x+12,-2,h-.4,-14,14)
        for role,m in headframe(angle):
            yield role,m.apply_translation([x,h,0])
        if i<6:
            for j in range(20):
                l,y = x+8+.4*j,h+7+.2*j
                yield 'tread',block(l,l+.4,y,y+.2,-6,-2)
                for z in (-5.8,-2.2):
                    yield 'pale',block(l,l+.12,y+.2,y+1.4,z-.08,z+.08)
                    yield 'rail',block(l,l+.4,y+1.4,y+1.6,z-.1,z+.1)
                    if j%4==0:
                        yield 'pile',block(l,l+.4,h+(-.4 if j<10 else 3.6),y,z-.2,z+.2)
