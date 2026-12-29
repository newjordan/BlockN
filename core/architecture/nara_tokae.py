"""Tōkae night garden, Nara. Imagined five-tower lamp mandala, metres Y up."""
import numpy as np
from .chichibu import spin, roundwood
from .kigumi import block, solid, _U, _V, _W
from .woolhall import cut_stock

T = np.tan(np.pi/8)


def cross():
    """Complementary half laps pierced together for the square drive."""
    grid = [-.46,-.18,.18,.46]
    for d,name in enumerate(('lower','upper')):
        m = cut_stock([-5,*grid,5],[0,.31,.62],grid,
                      lambda i,j,k:i in (0,4) or j==d and (i!=2 or k!=1))
        yield name,m.apply_transform(spin(d*np.pi/2))
    yield 'drive',cut_stock([-.18,.18],[0,.62,.76,.95],[-.18,-.065,.065,.18],
                            lambda i,j,k:j!=1 or k!=1)
    yield 'pin',block(-.72,.72,.62,.76,-.065,.065)


def facet(a,b,y,h):
    r = a+(b-a)*_W
    return solid(np.column_stack(((2*_U-1)*r*T,y+h*_V,r)))


def wheel():
    yield from cross()
    yield 'boss',roundwood(.55,.33,0,-.33,0)
    yield 'journal',roundwood(.26,.54,0,-.87,0)
    for i in range(8):
        rot = spin(i*np.pi/4)
        yield 'rim',facet(4.6,5.05,-.28,.28).apply_transform(rot)
        for j in range(-2,3):
            x = j*.77
            y = -2.92+.22*abs(j)
            def lamp(role,w,a,b):
                return role,block(x-w,x+w,a,b,4.82-w,4.82+w).apply_transform(rot)
            yield lamp('cord',.025,y+1.35,-.28)
            yield lamp('amber' if j%2 else 'paper',.29,y,y+1.24)
            for a in (y-.11,y+1.24):
                yield lamp('lacquer',.33,a,a+.11)
            for k in range(5):
                a = y+.16+.22*k
                edge = [-.304,-.29,.29,.304]
                rib = cut_stock(edge,[a,a+.028],edge,lambda i,j,k:i!=1 or k!=1)
                yield 'rib',rib.apply_translation([x,0,4.82]).apply_transform(rot)
    yield 'bearing',roundwood(.63,.54,0,-.87,0,.27)
    yield 'pedestal',block(-.44,.44,-6,-.87,-.44,.44)


def face(r,top):
    yield 'mast',block(-.29,.29,0,9,r-.29,r+.29)
    yield 'sill',facet(r-.4,r+.4,9,.74)
    yield 'walk',facet(.01,r+1,-.26,0.26)
    yield 'rail',facet(r+.6,r+.78,1.28,.15)
    for j in range(-7,8):
        x = j*.052*(r+.6)
        yield 'baluster',block(x-.054,x+.054,0,1.28,r+.64,r+.74)
    for j in range(4):
        w = .47+.42*j
        yield 'arm',block(-w,w,7+.48*j,7.22+.48*j,r+.29,r+.8+.4*j)
        yield 'masu',block(-.3,.3,7.22+.48*j,7.48+.48*j,r+.34,r+.76+.4*j)
    # Tile beds follow a kicked eave, then a steep straight crown.
    profile = [(r+2.6,9),(r+1.45,8.84),(r,9.5),(.14 if top else r-.36,16 if top else 10)]
    for (a,y),(b,h) in zip(profile,profile[1:]):
        for j in range(24):
            z = a+(b-a)*(1-_W)
            u = (j+_U)/12-1
            v = y+(h-y)*(1-_W)+.18*_V+.52*u*u*(z-b)/(a-b) if a==r+2.6 else y+(h-y)*(1-_W)+.18*_V
            yield 'kawara',solid(np.column_stack((u*z*T,v,z)))


def tower(n):
    for level in range(n):
        y = 10*level
        r = 9-.36*level
        for i in range(8):
            for role,m in face(r,level==n-1):
                yield role,m.apply_transform(spin(i*np.pi/4)).apply_translation([0,y,0])
        for role,m in wheel():
            yield role,m.apply_translation([0,y+6,0])
    y = 10*n+6
    yield 'spire',roundwood(.19,7,0,y-.25,0)
    for i in range(9):
        yield 'sorin',roundwood(1.26-.1*i,.22,0,y+.5+.6*i,0)


def members():
    yield 'pond',block(-48,48,-1,-.65,-48,48)
    for x,z in [(0,0),(-32,0),(32,0),(0,-32),(0,32)]:
        for role,m in tower(4 if x or z else 7):
            yield role,m.apply_translation([x,0,z])
        yield 'dais',roundwood(10.9,1, x,-1.26,z)
    for i in range(4):
        rot = spin(i*np.pi/2)
        for s in (-1,1):
            x = 2*s
            yield 'beam',block(x-.2,x+.2,-.6,-.16,9,23).apply_transform(rot)
            yield 'rail',block(x-.1,x+.1,1,1.2,10,22).apply_transform(rot)
            for z in range(10,23):
                yield 'post',block(x-.09,x+.09,0,1,z-.09,z+.09).apply_transform(rot)
        for j in range(48):
            z = 10+j/4
            yield 'board',block(-2.3,2.3,-.16,0,z,z+.248).apply_transform(rot)
