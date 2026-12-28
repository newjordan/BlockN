"""Khiva-inspired walnut audience forest; speculative stepped skylight joints. Y up."""
from math import pi
import numpy as np
import trimesh
from .kigumi import block, solid, _U, _V, _W


def column():
    yield 'ishi', block(-.55,.55,0,.52,-.55,.55)
    profile = [(0,.52),(.42,.52),(.42,.66),(.31,.76),(.44,.97),(.46,1.2),
               (.32,1.53),(.39,1.57),(.39,1.68),(.31,1.72),(.24,5.55),
               (.33,5.61),(.33,5.74),(.27,5.79),(.48,6.18),(.48,6.3),(0,6.3)]
    shaft = trimesh.creation.revolve(profile, sections=16)
    yield 'walnut', shaft.apply_transform(trimesh.transformations.rotation_matrix(-pi/2,[1,0,0]))
    for i in range(4):
        a = .4+.31*(i+_V)
        yield 'bolster', solid(np.column_stack(((2*_U-1)*a,6.3+.2*(i+_V),.62*(_W-.5))))
        for s in (-1,1):
            for k in range(-i-1,i+2):
                x = .29*k
                yield 'inlay' if (i+k)%2 else 'gold',block(x-.09,x+.09,6.34+.2*i,6.46+.2*i,
                                                         *sorted((s*.31,s*.34)))


def foot(height):
    """Two mortise depths; the narrower pilot is offset outward to index the post."""
    for lo,hi,r,d in [(8.16,8.4,.09,.055),(8.4,8.7,.18,0)]:
        for s in (-1,1):
            yield 'cheek',block(*sorted((s*r,s*.38)),lo,hi,-.38,.38)
            yield 'stop',block(-r,r,lo,hi,*sorted((d+s*r,s*.38)))
        yield 'pilot' if d else 'tongue',block(-r,r,lo,hi,d-r,d+r)
    yield 'standard',block(-.25,.25,8.7,height,-.25,.25)


def frame(r,y,h,w):
    for s in (-1,1):
        yield block(-r,r,y,y+h,*sorted((s*r,s*(r-w))))
        yield block(*sorted((s*r,s*(r-w))),y,y+h,w-r,r-w)


def well(big):
    n = 3 if big else 1
    r = 2.5*n
    top = 19 if big else 12
    for s in (-1,1):
        for i in range(n+1):
            for role,m in foot(top):
                if s<0:
                    m.vertices[:,[0,2]] *= -1
                yield role,m.apply_translation([5*i-r,0,s*r])
        if big:
            for z in (-2.5,2.5):
                for role,m in foot(top):
                    yield role,m.apply_translation([s*r,0,z])
    for y in np.linspace(8.7,top-.18,5 if big else 3):
        for s in (-1,1):
            for i in range(n):
                x = i*5-r
                yield 'rail',block(x+.25,x+4.75,y,y+.18,s*r-.1,s*r+.1)
                yield 'rail',block(s*r-.1,s*r+.1,y,y+.18,x+.25,x+4.75)
    # Successive square cribs bear corner-to-side on the course below.
    for i in range(9):
        a = (r+.66)*.78**i
        for m in frame(a,top+i*.44,.44,.34*a):
            if i%2:
                m.apply_transform(trimesh.transformations.rotation_matrix(pi/4,[0,1,0]))
            yield 'azure' if i%2 else 'gold',m


def members():
    yield 'ishi',block(-45,45,-1,0,-35,35)
    stock = list(column())
    wells = {(x,z) for x in range(-30,31,15) for z in (-20,0,20)}
    for z in np.arange(-32.5,33,5):
        yield 'girder',block(-44,44,7.1,8,z-.4,z+.4)
        yield 'plate',block(-44,44,8,8.16,z-.4,z+.4)
        for i in range(18):
            for role,m in stock:
                yield role,m.copy().apply_translation([5*i-42.5,0,z])
    for x in range(-40,41,5):
        for z in range(-30,31,5):
            if (x,z) in wells:
                for role,m in well((x,z)==(0,0)):
                    yield role,m.apply_translation([x,0,z])
            if (x,z) in wells or max(abs(x),abs(z))<=5:
                continue
            for i in range(10):
                c = x-2.25+.5*i
                yield 'joist',block(c-.09,c+.09,7.7,8,z-2.1,z+2.1)
            for i in range(20):
                a = z-2.1+.21*i
                yield 'deck',block(x-2.5,x+2.5,8,8.16,a,a+.21)
    for i in range(6):
        yield 'tread',block(-7,7,-1,-i/6,-35.4-.4*i,-35-.4*i)
