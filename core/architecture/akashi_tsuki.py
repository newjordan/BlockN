"""Akashi crescent palace. Imagined moon banquet with nine Dipper tables, Y up."""
from math import pi, sin, cos, atan2, hypot
import numpy as np
from .chichibu import roundwood, spin
from .kigumi import block, wedged_bent, tokyo, sori
from .nagahama import roof, SIGNS
from .woolhall import cut_stock

PITCH = pi/24


def sector(radii, levels, keep):
    m = cut_stock(radii,levels,[-PITCH/2,PITCH/2],keep)
    r,y,a = m.vertices.copy().T
    m.vertices = np.column_stack((r*np.cos(a),y,r*np.sin(a)))
    return m


def race(angle):
    # Two mirror rebates trap the feet after the outer curb closes.
    for s,name in zip(SIGNS,('heart','curb')):
        grid = sorted(2.4+s*d for d in (0,.12,.27,.46))
        piece = sector(grid,[0,.25,.53,.74],lambda i,j,k:
                       (i if s>0 else 2-i)>= [0,2,1][j])
        for i in range(48):
            yield name,piece.copy().apply_transform(spin(i*PITCH))
    shoe = sector([2.15,2.30,2.50,2.65],[.25,.51,.88],lambda i,j,k:not j or i==1)
    for i in range(12):
        yield 'shoe',shoe.copy().apply_transform(spin(angle+i*pi/6))


def chart(angle):
    yield from race(angle)
    yield 'night',roundwood(3.26,.18,0,.88,0).apply_transform(spin(angle))
    for r in (1,2,3):
        yield 'orbit',roundwood(r,.012,0,1.06,0,r-.025).apply_transform(spin(angle))
    for i in range(48):
        tick = block(3,3.22 if i%4==0 else 3.1,1.06,1.12,-.027,.027)
        yield 'gold',tick.apply_transform(spin(angle+i*PITCH))
    stars = [(-2.35,-.86),(-1.58,-.12),(-.74,.04),(.12,.49),(.61,1.54),(2.04,1.21),(2.23,-.03)]
    for i,(x,z) in enumerate(stars):
        yield 'star',roundwood(.128,.1,x,1.06,z).apply_transform(spin(angle))
        if i:
            a,b = stars[i-1]
            line = block(.12,hypot(x-a,z-b)-.12,1.06,1.09,-.024,.024)
            line.apply_transform(spin(atan2(b-z,x-a))).apply_translation([a,0,b])
            yield 'gold',line.apply_transform(spin(angle))


def pavilion(n):
    yield from chart(n*pi/9)
    for i in range(56):
        yield 'board',block(-7,7,-.24,0,i/4-7,i/4-6.75)
    for x in (-5,0,5):
        yield 'sill',block(x-.26,x+.26,-.7,-.24,-7,7)
        for z in (-5,0,5):
            yield 'pile',roundwood(.37,4.3,x,-5,z)
    for s in SIGNS:
        for i in range(8):
            z = (i-4)*1.22
            yield 'mat',block(3.56 if s>0 else -4.37,4.37 if s>0 else -3.56,0,.09,z,z+1.18)
    tiers = 1+(abs(n)%2==0)+2*(n==0)
    for j in range(tiers):
        r,h = 5-.8*j,8+5*j
        for z in np.linspace(-r,r,5):
            yield from wedged_bent(r,z,0 if not j else h-5.65,h)
            for s in SIGNS:
                yield from tokyo(s*r,h,z,1 if z>=0 else -1)
        for s in SIGNS:
            yield 'keta',block(s*r-.22,s*r+.22,h+.64,h+.94,-r-.6,r+.6)
        for z in (-r,0,r):
            yield 'beam',block(-r-.22,r+.22,h+.94,h+1.2,z-.15,z+.15)
        if j+1<tiers:
            yield from sori(r+2,r+2,3.2,2.65,h+.94,15)
            for i in range(32):
                yield 'board',block(-r,r,h-.65,h-.42,r*(i/16-1),r*((i+1)/16-1))
            for s in SIGNS:
                for z in (-r,0,r):
                    yield 'prop',block(s*r-.16,s*r+.16,h+1.2,h+2.28,z-.15,z+.15)
        else:
            yield from roof(r+2,r+2,h+.94,6,32,54)
            for z in (-r,0,r):
                yield 'king',block(-.17,.17,h+1.2,h+6.94,z-.16,z+.16)
            for s in SIGNS:
                for i in range(-12,13):
                    x = i*r/13
                    yield 'renji',block(x-.055,x+.055,h+1.2,h+.94+6*(1-abs(x)/(r+2))**1.55,s*r-.08,s*r+.08)


def members():
    yield 'sea',block(-68,68,-6,-5,-61,12)
    for n in range(-4,5):
        a = n*.36
        offset = [55*sin(a),0,55*(cos(a)-1)]
        for role,m in pavilion(n):
            yield role,m.apply_transform(spin(a)).apply_translation(offset)
        if n<4:
            for i in range(24):
                # Trim both ends against the rotated deck edges.
                m = block(i/12-1,(i+1)/12-1,-.23,0,52,55)
                m.vertices[:,0] *= (m.vertices[:,2]*sin(.18)-7)/cos(.18)
                yield 'bridge',m.apply_transform(spin(a+.18)).apply_translation([0,0,-55])
