"""Uji fire fleet. Imagined luffing cranes under a drum bridge, metres Y up."""
from math import cos, sin, tau
from .bonsho import rod
from .chichibu import roundwood
from .garan import place
from .mino import sleeve
from .soribashi import arc, gate
from .ukai import boat, hall
from .woolhall import block, cut_stock

FLEET = [(x,z) for z in (-24,0,24) for x in range(-18,19,6)]
HEIGHT = 4.2


def fork():
    """Twin cheek beams mortised for a common crosshead; vertical oak pegs."""
    ys = [-.28,-.14,.14,.28]
    zs = [-6.6,-6.18,-6.06,-5.94,-5.82,-.28]
    xs = [-.98]
    for x in (-.6,.6):
        grid = [x+d for d in (-.18,-.06,.06,.18)]
        xs.extend(grid)
        yield 'cheek',cut_stock(grid,ys,zs,lambda i,j,k:
            not (j==1 and 1<=k<=3 or i==1 and k==2))
        yield 'peg',cut_stock(grid[1:3],[-.38,*ys,.38],zs[2:4],lambda *p:True)
    yield 'crosshead',cut_stock(xs+[.98],ys[1:3],zs[1:5],lambda i,j,k:k!=1 or i not in (2,6))
    yield 'hub',sleeve(1.56,.17,.28,False,True)
    for s in (-1,1):
        yield 'tail',block(.6*s-.18,.6*s+.18,-.28,.28,.28,2.3)
    yield 'ballast',block(-.87,.87,-.54,.54,2.3,2.96)


def basket():
    yield 'chain',rod((0,0,0),(0,-1,0),.044)
    for i in range(20):
        a = tau*i/20
        u,v = cos(a),sin(a)
        rim = (.82*u,-1.65,.82*v)
        if not i%5:
            yield 'sling',rod((0,-1,0),rim,.028)
        yield 'cage',rod(rim,(.48*u,-2.61,.48*v),.037)
        yield 'flame' if i%2 else 'ember',rod((.29*u,-2.57,.29*v),
            (.53*u,-1.37+.35*sin(7*a),.53*v),.113)
    yield 'hoop',roundwood(.89,.1,0,-1.7,0,.77)
    yield 'pan',roundwood(.54,.12,0,-2.73,0)


def cranes():
    for x,z in FLEET:
        for r,m in place(fork(),x,z):
            yield r,m.apply_translation([0,HEIGHT,0])
        for r,m in place(basket(),x,z-6):
            yield r,m.apply_translation([0,HEIGHT,0])


def members():
    yield 'river',block(-59,59,-3,0,-56,56)
    yield from arc(0,14)
    for s in (-1,1):
        x = 44*s
        yield from place(gate(),40*s,0)
        for i in range(56):
            z = 2*i-56
            yield 'ishi',block(x-12,x+12,-2,4,z,z+2)
            for j in range(5):
                yield 'deck',block(x-12,x+12,4,4.16,z+j*.4,z+(j+1)*.4)
        for z in (-42,-18,18,42):
            for r,m in place(hall(5 if abs(z)==18 else 3),x,z):
                if r not in ('pile','sleeper'):
                    yield r,m.apply_translation([0,2.36,0])
            for a in (-4.5,-1.5,1.5,4.5):
                for b in (-6,-2,2,6):
                    yield 'mat',block(x+a-1.4,x+a+1.4,4.36,4.42,z+b-1.6,z+b+1.6)
                    yield 'cushion',block(x+a-.6,x+a+.6,4.42,4.56,z+b-.6,z+b+.6)
    for x,z in FLEET:
        for r,m in place(boat(0),x,z-3):
            if r in ('sole','strake','seat','transom'):
                yield r,m
        yield 'axle',rod((x-1.42,HEIGHT,z),(x+1.42,HEIGHT,z),.16)
        for s in (-1,1):
            a = x+s*1.08
            yield 'bearing',sleeve(.46,.17,.34,False,True).apply_translation([a,HEIGHT,z])
            yield 'mast',block(a-.23,a+.23,-.2+.8*(4.45/6)**4,HEIGHT-.34,z-.34,z+.34)
    yield from cranes()
