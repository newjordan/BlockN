"""Huế Long — imagined Perfume River opera citadel. Y up, metres."""
from math import sin, pi
import numpy as np
import trimesh
from .garan import place
from .kigumi import block
from .woolhall import cut_stock


def tier(span, y, seats):
    """Slide the flared jack feet into stopped housings, then plug the mouths."""
    xs = [-span, *(c+d for c in seats for d in (-.45,.45)), span]
    ys = [y-1,y-.7,y]
    zs = [-.65,-.39,.39,.65]
    def flare(m):
        x,h,_ = m.vertices.T
        for c in seats:
            top = (h==y)&(abs(x-c)<.46)
            x[top] = c+.6*(x[top]-c)
        return m
    yield 'tie',flare(cut_stock(xs,ys,zs,lambda i,j,k: not (i%2 and j and k<2)))
    for c in seats:
        jack = cut_stock([c-.6,c-.45,c+.45,c+.6],[y-.7,y,y+2],zs[1:3],
                         lambda i,j,k: j or i==1)
        yield 'jack',flare(jack)
        yield 'plug',flare(block(c-.45,c+.45,y-.7,y,-.65,-.39))


def pitch(x):
    return 18.6-1.05*abs(x)+.03*x*x


def truss():
    for s in (-1,1):
        x = 9*s
        yield 'ishi',block(x-.82,x+.82,1,1.6,-.82,.82)
        yield 'lacquer',block(x-.55,x+.55,1.6,10,-.55,.55)
        for h in (1.6,2,8.9,9.8):
            yield 'gold',block(x-.61,x+.61,h,h+.2,-.61,.61)
    yield from tier(9.6,11,(-4,4))
    yield from tier(4.6,14,(0,))
    for c,h in ((-9,11),(-4,14),(0,16),(4,14),(9,11)):
        yield 'shoe',block(c-.55,c+.55,h,pitch(c)-.32,-.39,.39)


def roof():
    for c in (-9,-4,0,4,9):
        m = block(c-.25,c+.25,pitch(c)-.32,pitch(c),-21,21)
        x,y,_ = m.vertices.T
        top = y>pitch(c)-.1
        y[top] = (pitch(c)+pitch(2*x[top]-c))/2
        yield 'runner',m
    for s in (-1,1):
        for i in range(24):
            a,b = sorted((s*i/2,s*(i+1)/2))
            for j in range(84):
                z = j/2-21
                tile = block(a,b,.32,.48,z,z+.5)
                x,y,w = tile.vertices.T
                y[:] += pitch(x)+np.maximum(abs(w)-19,0)**2*.065*(abs(x)/12)**2
                yield ('jade' if i in (1,21,23) else ('ochre','amber','sun')[(i+2*j)%3]),tile
                if j%2==0:
                    m = block(a,b,0,.32,z+.4,z+.6)
                    x,y,w = m.vertices.T
                    y[:] += pitch(x)+np.maximum(abs(w)-19,0)**2*.065*(abs(x)/12)**2
                    yield 'gold' if j in (0,82) else 'blade',m
        # Carved ridge dragons facing a central pearl.
        def spine(t):
            return 20.4+.6*sin(t*pi/4)+max(0,4-t)*.76
        for j in range(38):
            t = 1.5+j*.5
            a,b = sorted((s*t,s*(t+.5)))
            for role,h,d in [('jade',19.08,0),('gold',0,.54),('lacquer',.54,.79)]:
                m = block(-.28,.28,h,h+.1 if not d else d,a,b)
                _,y,z = m.vertices.T
                for k in range(len(y)):
                    if d or y[k]>h:
                        y[k] += spine(abs(z[k]))-(h+.1 if not d else 0)
                yield role,m
        yield 'gold',block(-.48,.48,22,23.1,*sorted((s*.9,s*2.2)))
        for u in (-.5,.5):
            yield 'ink',block(u-.09,u+.09,22.55,22.84,*sorted((s*1.35,s*1.65)))
    yield 'pearl',trimesh.creation.icosphere(subdivisions=2,radius=.83).apply_translation([0,22.6,0])
    yield 'gold',block(-.14,.14,19.08,21.8,-.14,.14)


def opera():
    yield 'ishi',block(-11,11,0,1,-21,21)
    for i in range(-9,10):
        yield from place(truss(),0,2*i)
    yield from roof()
    for i in range(5):
        yield 'tread',block(-5,5,0,1-.2*i,-21.4-.4*i,-21-.4*i)
    for j in range(11):
        z = -16+j*1.8
        for s in (-1,1):
            x = 4*s
            yield 'bench',block(x-2.8,x+2.8,1.44,1.58,z,z+.6)
            for u in (-2.5,0,2.5):
                yield 'foot',block(x+u-.11,x+u+.11,1,1.44,z,z+.6)
    yield 'board',block(-8,8,1,2,6,18)
    for j in range(80):
        x = -8+.2*j
        yield 'lacquer' if j%4 else 'red',block(x,x+.2,2,9,17,17.2+.1*(j%2))
    for s in (-1,1):
        for i in range(4):
            x = 6*s
            yield 'tread',block(x-1,x+1,1,2-.25*i,5.6-.4*i,6-.4*i)
        for j in range(18):
            z = -18+2*j
            yield 'gold',block(9*s-.08,9*s+.08,6.9,9.6,z+.97,z+1.03)
            yield 'red',block(9*s-.32,9*s+.32,6.1,6.9,z+.68,z+1.32)
            yield 'lacquer',block(9*s-.3,9*s+.3,9.6,9.8,z+.55,z+1.45)
    for r,z,role in [(3,16.9,'gold'),(2.65,16.7,'ink'),(1,16.5,'gold')]:
        yield role,trimesh.creation.cylinder(r,.2,sections=48).apply_translation([0,5.5,z])


def members():
    yield 'river',block(-54,54,-1,-.5,-47,42)
    yield 'quay',block(-43,43,-.5,0,-29,33)
    yield from opera()
    for s in (-1,1):
        for z in (-14,14):
            yield from place(opera(),27*s,z,scale=.62)
