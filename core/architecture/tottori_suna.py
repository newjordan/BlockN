"""Tottori Suna — imagined hinoki sand compass theatre. Metres, Y up.
Driven conical pendulums; a pre-scored sand circle records each orbit.
"""
from math import pi, sin, cos
import numpy as np
import trimesh
from .garan import place, slope
from .woolhall import block, cut_stock

BAYS = range(-66,67,22)


def crown(taper=.13):
    """Plumb tongue above a raked shoulder; radial tusk through the tongue."""
    xs = [-.7,-.4,-.17,.17,.4,.7]
    zs = [1.7,2,2.8,3.1]
    leg = cut_stock(xs,[.5,24,25,25.4,25.8],zs,
                    lambda i,j,k: not j or k==1 and i in (1,2,3) and (j!=2 or i!=2))
    x,y,z = leg.vertices.T
    z[y<24] += 6.6
    tusk = block(-.17,.17,25,25.4,1.35,3.45)
    for m in leg,tusk:
        x,y,z = m.vertices.T
        y[y==25.4] -= taper*(z[y==25.4]-2.4)
    yield 'leg',leg
    yield 'arm',cut_stock([-.7,-.4,.4,.7],[24,25],[.8,2,2.8,3.6],lambda i,j,k:i!=1 or k!=1)
    yield 'tusk',tusk


def turn(stock,a):
    mat = trimesh.transformations.rotation_matrix(a,[0,1,0])
    for role,m in stock:
        yield role,m.apply_transform(mat)


def drum(radius,low,high,x=0):
    return trimesh.creation.cylinder(radius,high-low,sections=36,segment=[[x,low,0],[x,high,0]])


def pendulum():
    yield 'swivel',trimesh.creation.icosphere(2,.35).apply_translation([0,23,0])
    yield 'cord',trimesh.creation.cylinder(.09,sections=16,segment=[[0,23,0],[5,2,0]])
    yield 'needle',drum(.07,.31,2,5)
    for i in range(24):
        for j in range(12):
            m = block(0,1,0,1,1.04,1.15)
            for v in m.vertices:
                a,b,r = (i+v[0])*pi/12,(j+v[1]-6)*.24,v[2]
                v[:] = 5+r*sin(a)*cos(b),2+r*sin(b),r*cos(a)*cos(b)
            yield 'gold' if j in (0,5,6,11) else ('red' if i%3 else 'amber'),m


def gallery():
    def roof(x,z):
        return 12+3*np.cos(pi*x/11)+.083*(z-18)**2
    for i in range(44):
        x = i*.5-11
        for j in range(16):
            z = j+10
            yield slope('kawara',x,x+.5,z,z+1,roof,.15)
            yield slope('taruki',x,x+.16,z,z+1,lambda u,v: roof(u,v)-.35,.35)
    for z in (12,24):
        for i in range(44):
            x = i*.5-11
            yield slope('red',x,x+.5,z-.24,z+.24,lambda u,v: roof(u,z)-.85,.5)
        for x in range(-10,11,4):
            h = roof(x,z)-.85
            yield 'pillar',block(x-.3,x+.3,0,h,z-.3,z+.3)
            yield 'gold',block(x-.44,x+.44,h-1,h-.7,z-.44,z+.44)
        for x in range(-9,10,2):
            h = roof(x,z)-1
            yield 'cord',block(x-.04,x+.04,h-2,h+.2,z-.04,z+.04)
            yield 'amber',drum(.35,h-3,h-2,x).apply_translation([0,0,z])
    for j in range(10):
        z,h = 13+j,.42*(j+1)
        for s in (-1,1):
            for k in range(5):
                yield 'board',block(*sorted([s,s*11]),0,h,z+k*.2,z+(k+1)*.2)
            for k in range(10):
                x = s*(1.5+k)
                yield 'seat',block(x-.46,x+.46,h,h+.21,z+.25,z+.9)
            yield 'stair',block(-1,1,0,h-(.21 if s<0 else 0),z+.25+s*.25,z+.75+s*.25)


def bay():
    yield 'sand',drum(7,0,.3)
    for i in range(144):
        for radius in (5,6.9):
            m = block(radius-.06,radius+.06,.3,.31,0,1)
            for v in m.vertices:
                a = (i+v[2])*pi/72
                v[0],v[2] = v[0]*cos(a),v[0]*sin(a)
            yield 'ink' if radius==5 else 'red',m
    yield 'hub',drum(1.12,23.3,25.1)
    for i in range(3):
        a = i*2*pi/3
        yield from turn(crown(),a)
        yield 'ishi',drum(1.24,0,.5).apply_translation([9*sin(a),0,9*cos(a)])
    for i in (0,2):
        yield from place(gallery(),0,0,i)
    for i in range(44):
        yield 'dune',block(i*.5-11,i*.5-10.5,-.32,0,-27,27)


def members():
    for x in BAYS:
        yield from place(bay(),x,0)
    for x in BAYS:
        yield from place(pendulum(),x,0)
