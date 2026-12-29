"""Nagano Tanabata: imagined seven-house rolling observatory. Y up, metres."""
import numpy as np
import trimesh
from .kigumi import block, wedged_bent
from .woolhall import cut_stock
from .oji_kitsune import lantern

SIGNS = (-1,1)


def bogie(travel):
    """Local axle origin. Stationary square axle, faceted liner and free wheel."""
    wheel = trimesh.creation.annulus(.194,.6,height=.34,sections=64)
    yield 'wheel',wheel.apply_transform(trimesh.transformations.rotation_matrix(-travel/.6,[0,0,1]))
    grid = [-.19,-.11,0,.11,.19]
    bush = cut_stock(grid,grid,[-.215,.215],lambda i,j,k: i in (0,3) or j in (0,3))
    x,y,_ = bush.vertices.T
    outer = np.maximum(abs(x),abs(y))>.15
    x[outer],y[outer] = np.array([x[outer],y[outer]])*.19/np.hypot(x[outer],y[outer])
    yield 'liner',bush
    def taper(m):
        _,y,z = m.vertices.T
        mask = abs(z)==.68
        z[mask] *= 1+.18*y[mask]
        return m
    yield 'axle',taper(cut_stock([-.11,-.055,.055,.11],[-.11,.11],
                                 [-.84,-.68,-.56,.56,.68,.84],lambda i,j,k: i!=1 or k not in (1,3)))
    for s in SIGNS:
        box = cut_stock([-.4,-.11,.11,.4],[-1.06,-.88,-.11,.11,.64],[.16,.32,.56],
                        lambda i,j,k: j==0 or k==1 and not (i==1 and j==2))
        yield 'box',box.apply_scale([1,1,s])
        yield 'key',taper(block(-.055,.055,-.36,.36,*sorted((s*.56,s*.68))))
    yield 'saddle',block(-.45,.45,.64,.84,-.61,.61)


def leaf(s,gap,h):
    if not 0<=gap<=9:
        raise ValueError('off runway')
    def stock(a,b,y,t,c,d):
        return block(*sorted((s*(a+gap),s*(b+gap))),h+y,h+y+t,c,d)
    for z in (-8,8):
        for u in (1,5,9):
            for role,m in bogie(s*gap):
                yield role,m.apply_translation([s*(gap+u),h,z])
        yield 'nuki',stock(.1,9.9,.84,.46,z-.4,z+.4)
    for u in (1,3,5,7,9):
        yield 'beam',stock(u-.18,u+.18,1.3,.46,-9.8,9.8)
        for z in range(-8,9,4):
            yield 'king',stock(u-.14,u+.14,1.76,.54+5*(1-u/10)**2,z-.14,z+.14)
        yield 'purlin',stock(u-.16,u+.16,2.3+5*(1-u/10)**2,.25,-10,10)
    def sheet(a,b,c,d,level,t):
        m = stock(a,b,level,t,c,d)
        x,y,z = m.vertices.T
        y += 5*(1-(abs(x)-gap)/10)**2+.74*np.maximum(0,abs(z)-9)**2
        return m
    for i in range(30):
        a,b = i/3,(i+1)/3
        for j in range(-30,30):
            role = 'gold' if i==0 or j in (-30,29) else 'kawara'
            yield role,sheet(a,b,j/3,(j+1)/3,2.82,.14)
        for z in range(-9,10):
            yield 'taruki',sheet(a,b,z-.095,z+.095,2.55,.27)
    yield 'ridge',stock(0,.25,7.96,.5,-9,9)


def hall(h,gap):
    for z in (-8,8):
        yield 'track',block(-20,20,h-.84,h-.6,z-.28,z+.28)
        yield 'web',block(-20,20,h-1.6,h-.84,z-.12,z+.12)
        for r in (5,10,15,19):
            yield from wedged_bent(r,z,0,h-1.6) if r==5 else runway_posts(r,z,h)
    for s in SIGNS:
        yield from leaf(s,gap,h)
        for z in range(-6,7,2):
            yield 'hashira',block(s*10-.24,s*10+.24,0,h-2,z-.24,z+.24)
            yield "arm",block(*sorted((8.55*s,9.76*s)),h-3.5,h-3.3,z-.23,z+.23)
            yield from lantern(9*s,h-3.3,z,.43)
        yield 'nuki',block(s*10-.35,s*10+.35,h-2,h-1.6,-7.76,7.76)
        for i in range(80):
            z = i*.19-7.6
            yield 'renji',block(s*10.35-.05,s*10.35+.05,0,h-2,z,z+.072)
        for j in range(5):
            yield 'tread',block(-4,4,-1,-.8+j*.2,*sorted((s*(11-j*.4),s*(10.6-j*.4))))
    for i in range(88):
        yield 'board',block(-11+i/4,-10.75+i/4,-.3,0,-9,9)
    yield 'ishi',block(-11,11,-1,-.3,-9,9)
    # Armillary on a central dais with a tilted equatorial hoop.
    yield 'lacquer',trimesh.creation.cylinder(2,.8,sections=48).apply_transform(
        trimesh.transformations.rotation_matrix(np.pi/2,[1,0,0])).apply_translation([0,.4,0])
    yield 'king',block(-.23,.23,.8,2.4,-.23,.23)
    for i,angle in enumerate((0,np.pi/2,.63)):
        m = trimesh.creation.annulus(2.5-i*.24,2.64-i*.24,height=.14,sections=64)
        m.apply_transform(trimesh.transformations.rotation_matrix(angle,[1,0,0] if i==2 else [0,1,0]))
        yield 'gold' if i!=1 else 'copper',m.apply_translation([0,5.04,0])
    yield "pin",block(-.045,.045,2.54,2.78,-.045,.045)
    yield "pin",block(-.045,.045,7.3,7.54,-.045,.045)
    for s in SIGNS:
        yield "pin",block(*sorted((2.16*s,2.5*s)),5,5.08,-.04,.04)
    for x in range(-8,9,2):
        for z in range(-7,7):
            if abs(x)>=4 and abs(z+.5)<6:
                yield 'mat',block(x-.94,x+.94,0,.08,z+.02,z+.98)


def runway_posts(r,z,h):
    for s in SIGNS:
        x = s*r
        yield 'ishi',block(x-.6,x+.6,-1,0,z-.6,z+.6)
        yield 'nuki',block(x-.3,x+.3,0,h-1.6,z-.24,z+.24)


def members():
    yield 'court',block(-66,66,-1.3,-1,-39,39)
    for j in (-1,0,1):
        for i in ((-1,0,1) if not j else (-.5,.5)):
            h = 17-4*abs(i)-4*abs(j)
            for role,m in hall(h,5+4*j if j else 5-5*i if i>=0 else 9):
                yield role,m.apply_translation([44*i,0,26*j])
