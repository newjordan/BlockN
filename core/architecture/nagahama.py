"""Nagahama-inspired float workshops; conjectural three-stop theatre lifts. Y up, metres."""
from itertools import product
import numpy as np
import trimesh
from .garan import place
from .kigumi import block
from .woolhall import cut_stock


SIGNS = (-1,1)


def mast(lift, locked=True):
    """Withdraw the crossbar before raising the upper stage by one or two metres."""
    if not 0 <= lift <= 2 or locked and lift not in (0,1,2):
        raise ValueError('unregistered lift')
    grid = [-.34,-.2,.2,.34]
    depth = [-.34,-.2,-.08,.08,.2,.34]
    yield 'sleeve',cut_stock(grid,[2,5.42,5.58,6],depth,lambda i,j,k:
                             not (i==1 and 1<=k<=3 or j==1 and k==2))
    stem = cut_stock([-.2,.2],[2,3.42,3.58,4.42,4.58,5.42,5.58,6.5],depth[1:-1],
                     lambda i,j,k: k!=1 or j%2==0)
    yield 'slider',stem.apply_translation([0,lift,0])
    if locked:
        yield 'bar',block(-.54,.54,5.42,5.58,-.08,.08)


def roof(width,length,base,rise,n,rows):
    def sheet(a,b,c,d,h,t):
        m = block(a,b,h,h+t,c,d)
        x,y,z = m.vertices.T
        y += base+rise*(1-abs(x)/width)**1.55+.6*(z/length)**8
        return m
    for s in SIGNS:
        for j in range(n):
            a,b = sorted((s*width*j/n,s*width*(j+1)/n))
            for i in range(rows):
                c = length*(2*i/rows-1)
                yield 'kawara',sheet(a,b,c,c+2*length/rows,0,.11)
            for z in np.linspace(1-length,length-1,9):
                yield 'taruki',sheet(a,b,z-.1,z+.1,-.28,.17)
    yield 'ridge',block(-.22,.22,base+rise,base+rise+.75,-length,length)


def theatre(lift):
    for s in SIGNS:
        yield 'axle',block(-3.55,3.55,.8,1.2,2*s-.2,2*s+.2)
        for t in SIGNS:
            wheel = trimesh.creation.cylinder(1,.45,sections=32)
            wheel.apply_transform(trimesh.transformations.rotation_matrix(np.pi/2,[0,1,0]))
            yield 'wheel',wheel.apply_translation([3.25*t,1,2*s])
            yield from place(mast(lift),2.4*t,2.4*s)
        yield 'runner',block(2.4*s-.22,2.4*s+.22,1.2,1.8,-5,4)
    for h,w in [(1.8,3),(6.5+lift,2.85)]:
        for i in range(24):
            yield 'board',block(-w,w,h,h+.2,w*(i/12-1),w*((i+1)/12-1))
        for s in SIGNS:
            for i in range(21):
                z = (i-10)*w/10
                yield 'gold',block(s*w-.05,s*w+.05,h+.2,h+1,z-.05,z+.05)
            yield 'red',block(s*w-.09,s*w+.09,h+1,h+1.15,-w-.1,w+.1)
    y = 6.7+lift
    for s,t in product(SIGNS,repeat=2):
        x,z = 2.4*s,2.4*t
        yield 'red',block(x-.14,x+.14,y,y+3.6,z-.14,z+.14)
        yield 'gold',block(x-.38,x+.38,y+3.6,y+3.85,z-.36,z+.36)
    for s in SIGNS:
        yield 'lintel',block(-3.4,3.4,y+3.85,y+4.14,s*2.4-.16,s*2.4+.16)
    for i in range(11):
        x = .56*(i-5)
        yield 'paper',trimesh.creation.cylinder(.22,.74,sections=12).apply_transform(
            trimesh.transformations.rotation_matrix(np.pi/2,[1,0,0])).apply_translation([x,y+3.48,-2.4])
    for x,robe in [(-1.2,'red'),(0,'jade'),(1.2,'plum')]:
        yield robe,block(x-.36,x+.36,y,y+1.65,-.32,.32)
        yield 'gold',block(x-.38,x+.38,y+.85,y+1,-.34,.34)
        yield 'paper',trimesh.creation.icosphere(2,.31).apply_translation([x,y+1.94,0])
        yield 'renji',block(x-.29,x+.29,y+2.15,y+2.48,-.24,.24)
        for s in SIGNS:
            yield robe,block(x+.44*s-.12,x+.44*s+.12,y+1,y+1.54,-.75,.15)
    yield from roof(3.6,3.6,y+4,1.45,12,24)


def hall(height):
    for s in SIGNS:
        x = 7*s
        for z in range(-16,17,4):
            yield 'ishi',block(x-.65,x+.65,0,.45,z-.65,z+.65)
            yield 'post',block(x-.34,x+.34,.45,height,z-.34,z+.34)
            for i in range(3):
                w = .6+.34*i
                yield 'bracket',block(x-w,x+w,height-1.1+.25*i,height-.85+.25*i,z-.31,z+.31)
        for h in (1,6,11,height-.35):
            yield 'nuki',block(x-.24,x+.24,h-.28,h,-17,17)
        for i in range(128):
            z = i/4-16
            yield 'renji',block(x-.1,x+.1,1,11,z,z+.12)
            yield 'plaster',block(x-.12,x+.12,11,height-1.1,z,z+.25)
        for i in range(16):
            a,b = sorted((s*(3.8+i*.2),s*(4+i*.2)))
            yield 'board',block(a,b,0,height-1,-16.2,-16)
    yield 'plaster',block(-7,7,0,height-1,16,16.18)
    for z in range(-16,17,4):
        yield 'tie',block(-8,8,height-.35,height,z-.22,z+.22)
        for i in range(-3,4):
            x = 1.8*i
            yield 'strut',block(x-.15,x+.15,height,height+5*(1-abs(x)/9)**1.55,z-.15,z+.15)
    yield from roof(9,18,height,5,32,96)


def members():
    yield 'apron',block(-31,31,-.35,0,-29,20)
    for i,x in enumerate((-19,0,19)):
        yield from place(hall(18 if not x else 16),x,0)
        yield from place(theatre(i),x,-22)
        yield from place(theatre(2-i),x,0)
