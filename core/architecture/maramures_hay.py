"""Maramureș hay fair: seven imagined monumental oboroace. Metres, Y up."""
from math import pi
import trimesh
from trimesh.transformations import rotation_matrix
from .akita import rod
from .kigumi import block, solid, wedged_bent
from .woolhall import cut_stock


SEATS = range(5,11)


def lock(h):
    """Withdraw keeper, then headed bolt before lifting all four sleeves together."""
    if h not in SEATS:
        raise ValueError('no seat')
    ys = [0,*(y+d for y in SEATS for d in (-.12,.12)),11]
    yield 'mast',cut_stock([-.35,-.12,.12,.35],ys,[-.35,.35],lambda i,j,k:i!=1 or j%2==0)
    yield 'sleeve',cut_stock([-.65,-.36,-.12,.12,.36,.65],[h-.5,h-.12,h+.12,h+.5],
        [-.65,-.36,.36,.65],lambda i,j,k:not (k==1 and 0<i<4 or i==2 and j==1))
    yield 'bolt',cut_stock([-.21,-.12,-.06,.06,.12,.21],[h-.21,h-.12,h+.12,h+.21],
        [-.8,-.65,.65,.77,.94],lambda i,j,k:k==0 or (0<i<4 and j==1 and not (i==2 and k==2)))
    yield 'keeper',block(-.06,.06,h-.32,h+.32,.65,.77)


def height(r):
    return 1.1+(7.8-r)*.55+max(0,6-r)*1.6


def skin(a,b,u,v):
    return solid([(t*r,height(r)+dy,r) for t in (u,v) for dy in (0,.065) for r in (a,b)])


def crown():
    for s in (-1,1):
        z = s*8.5
        yield 'tie',block(-7.85,7.85,-.32,.32,z-.22,z+.22)
        x = s*6.5
        yield 'runner',block(x-.22,x+.22,.32,.86,-8.8,8.8)
    for j in range(-6,7,3):
        yield 'joist',block(-7.6,7.6,.86,1.1,j-.14,j+.14)
    for x in (-6,0,6):
        for z in (-6,0,6):
            if x or z:
                yield 'prop',block(x-.14,x+.14,1.1,height(6)-.45,z-.14,z+.14)
    for side in range(4):
        rot = rotation_matrix(side*pi/2,[0,1,0])
        def point(r,t):
            return (r*t,height(r)-.105,r)
        for a,b,n in ((.2,6,40),(6,7.8,8)):
            for j in range(16):
                t = j/8-1
                yield 'rafter',rod(point(a,t),point(b,t),.105).apply_transform(rot)
            for i in range(n):
                r = a+(b-a)*i/n
                count = int(10*r)+2
                for j in range(count):
                    tile = skin(r,r+(b-a)/n,2*j/count-1,2*(j+1)/count-1)
                    yield ('slate' if (i+j)%5 else 'ash'),tile.apply_transform(rot)
        for r in (2,4,6,7.6):
            yield 'ring',rod((-r,height(r)-.32,r),(r,height(r)-.32,r),.135).apply_transform(rot)
        yield 'fascia',block(-7.8,7.8,.8,1.13,7.8,7.95).apply_transform(rot)
        for j in range(-24,25):
            yield 'tooth',block(j*.31-.11,j*.31+.11,.52+.09*(j%3),.8,7.81,7.94).apply_transform(rot)
    yield 'spire',rod((0,13,0),(0,16,0),.29)
    yield 'gold',rod((0,15,0),(0,15.55,0),.46)


def barn(h):
    for s in (-1,1):
        for t in (-1,1):
            for role,m in lock(h):
                yield role,m.apply_translation([8.5*s,0,8.5*t])
        for i in range(-3,4):
            for k in range(h-3):
                x,z = s*4,i*1.8
                yield 'hay',rod((x-1.65,k+.5,z),(x+1.65,k+.5,z),.5)
                for dx in (-1,1):
                    yield 'rope',trimesh.creation.annulus(.5,.512,sections=16,
                        segment=[(x+dx-.04,k+.5,z),(x+dx+.04,k+.5,z)])
    for role,m in crown():
        yield role,m.apply_translation([0,h,0])
    for z in range(-8,9,4):
        yield from wedged_bent(8.5,z,-4,-.5)
        yield 'capbeam',block(-9,9,-.5,-.22,z-.2,z+.2)
    for i in range(72):
        yield 'board',block(-9+i/4,-8.75+i/4,-.22,0,-9,9)


def members():
    for z,levels in ((0,[5,10,5]),(22,[6,9,9,6])):
        for i,h in enumerate(levels):
            x = (2*i+1-len(levels))*11
            for role,m in barn(h):
                yield role,m.apply_translation([x,0,z])
            if i:
                for k in range(16):
                    yield 'board',block(x-13+k/4,x-12.75+k/4,-.22,0,z-3,z+3)
                for d in (-2,2):
                    yield 'beam',block(x-14,x-8,-.6,-.22,z+d-.15,z+d+.15)
    for x in (-16.5,-5.5,5.5,16.5):
        for i in range(16):
            yield 'board',block(x-2,x+2,-.22,0,9+i/4,9.25+i/4)
        for d in (-1,1):
            yield 'beam',block(x+d-.15,x+d+.15,-.55,-.22,8.25,13.75)
