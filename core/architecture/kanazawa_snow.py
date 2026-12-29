"""Kanazawa winter audience islands. Speculative yukitsuri suspended eaves, Y up."""
from math import pi, tan, sin, cos
import numpy as np
import trimesh
from .kigumi import block
from .woolhall import cut_stock
from .hida import timber
from .garan import place

N = 36
D = 2*pi/N
W = tan(D/2)


def fan(m):
    """Cut in slope, height, apothem coordinates; shared planes at each station."""
    m.vertices[:,0] *= m.vertices[:,2]
    return m


def crown():
    x = [-W,-.044,-.022,.022,.044,W]
    y = [0,.24,.62,.86]
    z = [1.6,1.98,2.12,2.55]
    yield 'socket',fan(cut_stock(x,y,z,lambda i,j,k: not (1<=i<=3 and j==1 or i==2 and k==1)))
    yield 'horn',fan(cut_stock([-.075,*x[1:-1],.075],[.13,.24,.62,.73],z+[3.3],
                               lambda i,j,k: k==3 or (1<=i<=3 and j==1 and not (i==2 and k==1))))
    yield 'key',fan(block(-.022,.022,-.09,.98,1.98,2.12))


def panel(r,s,h,k,t):
    m = fan(block(-W,W,0,t,r,s))
    m.vertices[:,1] += h+(k-h)*(m.vertices[:,2]-r)/(s-r)
    return m


def pitch(r):
    return 9.5+.035*(16.5-r)**2


def bay(h):
    yield "seat",fan(block(-W,W,-.1,0,1.6,1.94)).apply_translation([0,h,0])
    for role,m in crown():
        yield role,m.apply_translation([0,h,0])
    yield 'stay',timber([0,h+.43,3.3],[0,9.5,16.7],.061)
    yield 'shoe',block(-.19,.19,9.09,9.5,16.5,16.9)
    for j in range(13):
        r = 3.5+j
        a,b = pitch(r),pitch(r+1)
        m = block(-.15,.15,-.41,0,r,r+1)
        m.vertices[:,1] += a+(b-a)*(m.vertices[:,2]-r)
        yield 'taruki',m
        for k in range(4):
            m = panel(r,r+1,a,b,.18)
            m.vertices[:,0] = m.vertices[:,0]/4+(k-1.5)*W*m.vertices[:,2]/2
            yield 'snow' if j<12 else 'kawara',m
    yield 'bell',block(-.11,.11,8.3,9.09,16.5,16.72)
    for j in range(28):
        r = 2+j*.5
        yield 'board',panel(r,r+.497,2,2,.2)
    for r in (4,10,15):
        yield 'ishi',fan(block(-.07,.07,-1,.2,r-.43,r+.43))
        yield 'pile',block(-.21,.21,.2,1.6,r-.21,r+.21)
    yield 'joist',block(-.19,.19,1.6,2,2,16)
    top = pitch(4)-.41+.035*.25
    yield 'pillar',block(-.26,.26,2.2,top-1.4,3.74,4.26)
    for j in range(3):
        w = .28+.22*j
        yield 'masu',block(-.29,.29,top-1.4+j*.3,top-1.1+j*.3,4-w,4+w)
    yield 'ring',fan(block(-W,W,top-.5,top,3.8,4.2))
    for j in range(3):
        yield 'nuki',fan(block(-W,W,4+j*3,4.23+j*3,4.26,4.45))


def pavilion(h):
    for r,a,b in [(2,-1,h-.1),(1.6,h-.1,h+1.3)]:
        yield 'mast',trimesh.convex.convex_hull([(r*sin(i*D)+r*W*cos(i*D),y,r*cos(i*D)-r*W*sin(i*D))
                                               for i in range(N) for y in (a,b)])
    yield 'gold',block(-.6,.6,h+1.3,h+3,-.6,.6)
    stock = list(bay(h))
    for i in range(N):
        turn = trimesh.transformations.rotation_matrix(D*i,[0,1,0])
        for role,m in stock:
            yield role,m.copy().apply_transform(turn)
        if i%6 not in (0,5,1):
            for j in range(7):
                y = 2.2+j*.85
                yield 'paper',fan(block(-W,W,y,y+.8,11,11.08)).apply_transform(turn)
                yield 'sill',fan(block(-W,W,y+.8,y+.85,11,11.14)).apply_transform(turn)
            for j in range(6):
                x = W*(j/3-1)
                yield 'renji',fan(block(x,x+.007,2.2,8.15,11.08,11.14)).apply_transform(turn)
            yield 'lintel',fan(block(-W,W,8.15,8.48,10.9,11.2)).apply_transform(turn)


def members():
    yield from pavilion(43)
    for i in range(6):
        a = i*pi/3
        yield from place(pavilion(29+4*cos(3*a)),42*sin(a),42*cos(a))
        turn = trimesh.transformations.rotation_matrix(a,[0,1,0])
        for j in range(40):
            z = 16+j*.25
            yield 'tread',block(-2,2,2,2.2,z,z+.248).apply_transform(turn)
        for s in (-1,1):
            x = s*1.8
            for y in (1.6,3.2):
                yield 'rail',block(x-.12,x+.12,y,y+.4,15.8,26.2).apply_transform(turn)
            for z in range(17,26,2):
                yield 'red',block(x-.1,x+.1,2.2,3.2,z-.1,z+.1).apply_transform(turn)
    yield 'lake',block(-58,58,-1.5,-1,-61,61)
