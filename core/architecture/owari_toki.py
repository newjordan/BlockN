"""Owari Toki — imagined twelve-hour karakuri exchange. Metres, Y up."""
from math import sin, cos, pi
import trimesh
from .awa_fusuma import pavilion
from .bonsho import casting, rod
from .garan import place
from .nagahama import roof
from .woolhall import block, cut_stock


def carriage():
    """Two outward-opening slippers; drive keys down through both cheeks and tongue."""
    x = [-1.54,-1.42,-1.28,-1,1,1.28,1.42,1.54]
    y = [0,.22,.58,.8]
    z = [-.46,-.18,-.11,.11,.18,.46]
    yield 'yoke',cut_stock(x,y,z,lambda i,j,k:i==3 or j==1 and k in (1,2,3) and not (i in (1,5) and k==2))
    for s in (-1,1):
        fork = cut_stock([1,1.28,1.42,1.54,1.62,2.14],y,z,lambda i,j,k:
                         k in (0,4) or i<4 and not (i<3 and j==1 or i==1 and k==2))
        key = block(1.28,1.42,-.1,1.02,-.11,.11)
        for role,m in [('fork',fork),('key',key)]:
            m.vertices[:,[0,2]] *= s
            yield role,m


def chime():
    yield from carriage()
    for role,m in casting():
        if role!='saddle':
            m.vertices[:] = (m.vertices-[0,11,0])*.62
            yield role,m
    yield 'lift',block(-.13,.13,.8,6.9,-.13,.13)


def bells():
    for face in range(4):
        for x in (-5,0,5):
            for r,m in place(place(chime(),x,-9),0,0,face):
                yield r,m.apply_translation([0,26,0])


def facade():
    for x in (-5,0,5):
        for s in (-1,1):
            a = x+s*1.86
            yield 'guide',block(a-.15,a+.15,16,28,-9.16,-8.84)
        for z in (-9.6,-8.82):
            yield 'beam',block(x-2.5,x+2.5,28,29,z,z+.42)
        for a in (x-1.86,x+1.86):
            yield 'cap',block(a-.36,a+.36,28,29,-9.18,-8.82)
    yield 'red',block(-9.55,-8.45,16,39,-9.55,-8.45)
    for y in (16,28,38):
        yield 'nuki',block(-8.45,8.45,y,y+.6,-8.4,-7.8)
    for s in (-1,1):
        yield 'gold',block(8*s-.5,8*s+.5,28,29,-9.65,-8.4)
        for i in range(19):
            a = s*(4+i*.24)
            yield 'lattice',block(a-.055,a+.055,28.6,38,-8.28,-8.04)
    yield "axle",rod([0,33.5,-9.3],[0,33.5,-7.9],.75)
    yield "red",block(-.4,.4,28.6,38,-8.4,-7.8)
    yield 'dial',rod([0,33.5,-9.62],[0,33.5,-9.3],4.58)
    for i in range(60):
        t = i*pi/30
        mark = block(-.12,.12,3.42 if i%5==0 else 4,4.38,-9.77,-9.62)
        mark.apply_transform(trimesh.transformations.rotation_matrix(t,[0,0,1]))
        yield 'gold' if i%5==0 else 'red',mark.apply_translation([0,33.5,0])
    yield 'hub',rod([0,33.5,-10.25],[0,33.5,-9.62],.42)
    yield 'hand',block(-.14,.14,32.6,37.47,-10,-9.8)


def market():
    yield from pavilion(19,7,7,5,24)
    for i in range(8):
        x = -16+i*4
        yield 'counter',block(x-1.8,x+1.8,0,1,-2.6,-1.4)
        for j in range(12):
            a = x-1.8+.3*j
            yield ('indigo','red','plum','pine')[i%4],block(a,a+.288,3.6+.18*(j%2),5.4,-4.5,-4.44)
            for k in range(3):
                yield ('rice','plum','gold')[(i+k)%3],rod([a+.15,1,-2.4+.36*k],[a+.15,1.24,-2.4+.36*k],.14)
        yield 'bar',block(x-2,x+2,5.4,5.55,-4.52,-3.9)


def members():
    yield 'court',block(-40,40,-.45,0,-40,40)
    for f in range(4):
        yield from place(place(market(),0,-28,2),0,0,f)
        yield from place(facade(),0,0,f)
        for x in (-9,-4.5,0,4.5):
            for role,m in place(base(x),0,0,f):
                yield role,m
    for i in range(56):
        yield 'board',block(-14+i*.5,-13.5+i*.5,15.5,16,-14,14)
    for x in (-6,6):
        for z in (-6,6):
            yield "red",block(x-.35,x+.35,39,49,z-.35,z+.35)
    for f in range(4):
        yield from place([("beam",block(-9.5,9.5,38.6,39,-9.5,-8.5)),("beam",block(-6.5,6.5,48.5,49,-6.5,-5.5))],0,0,f)
    for y,w,r in [(39,15,8),(49,9,7)]:
        for x in range(3-w,w-2,3):
            yield 'beam',block(x-.24,x+.24,y,y+.5,1-w,w-1)
            for z in range(3-w,w-2,3):
                top = y+.62+r*(1-abs(z)/w)**1.55+.6*(x/w)**8
                yield 'strut',block(x-.2,x+.2,y+.5,top,z-.2,z+.2)
        yield from place(roof(w,w,y+.9,r,36,4*w),0,0,1)
    yield from bells()


def base(x):
    yield 'ishi',block(x-.94,x+.94,0,.72,-9.94,-8.06)
    yield 'red',block(x-.63,x+.63,.72,13.5,-9.63,-8.37)
    for j in range(5):
        a,b = (.86+.32*j,.48) if j%2==0 else (.48,1.5+j)
        yield 'gold' if j%2 else 'nuki',block(x-a,x+a,13.5+j*.4,13.9+j*.4,-9-b,-9+b)
    for y in (5,10):
        yield 'beam',block(x+.63,x+3.87,y,y+.6,-9.3,-8.7)
