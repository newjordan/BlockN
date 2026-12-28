"""Shiogura: paired four-level salt lofts on a tidal quay. Y up, metres."""
from math import pi, sin, cos
import numpy as np
import trimesh
from .kigumi import block, wedged_bent
from .suisya import shaft
from .tatara import roof
from .tomioka import pitched
from .woolhall import cut_stock, brace


def bearing():
    """Lift-out cap between two pierced horns. Z is both journal and key axis."""
    arc = [-.24*cos(i*pi/16) for i in range(17)]
    xs = [-1,-.94,-.74,-.66,*arc,.66,.74,.94,1]
    zs = [-.32,.32]
    def shape(m, sign):
        x,y,z = m.vertices.T
        lip = (abs(x)<=.24)&(y==0)
        y[lip] = sign*np.sqrt(np.maximum(0,.24**2-x[lip]**2))
        high = y==.68
        y[high] += .09*z[high]
        return m
    yield 'saddle',shape(cut_stock(xs,[-.62,0,.5,.68,.87],zs,
        lambda i,j,k: j==0 or ((i<3 or i>=21) and not (j==2 and i in (1,22)))), -1)
    yield 'lid',shape(cut_stock(xs[3:-3],[0,.5],zs,lambda *p: True),1)
    for s in (-1,1):
        yield 'key',shape(block(.84*s-.1,.84*s+.1,.5,.68,-.56,.56),1)


def windlass(lift):
    if not 0<=lift<=12:
        raise ValueError('cargo travel')
    for s in (-1,1):
        z = s*2
        for role,m in bearing():
            yield role,m.apply_translation([0,16,z])
        yield 'header',block(-3.6,3.6,14.8,15.38,z-.34,z+.34)
        for d in (-1,1):
            x = d*3
            yield 'pier',block(x-.39,x+.39,0,14.8,z-.36,z+.36)
            yield 'knee',brace(x-d*.50,12,z,-d*1.8,2.8)
            for h in (4,8,12):
                yield 'belt',block(x-.3,x+.3,h-.36,h,*sorted((0,s*1.64)))
    # Short receiving decks stop flush with the rising pallet's rear edge.
    for h in (4,8,12):
        for x in (-1.4,1.4):
            yield 'runner',block(x-.1,x+.1,h-.32,h,1.2,3.8)
        yield 'board',block(-1.6,1.6,h,h+.12,1.2,4)
    yield 'axle',shaft(0,16,-3.25,2.55,.24)
    def sleeve(r,a,b):
        return trimesh.creation.annulus(.24,r,height=b-a,sections=32).apply_translation([0,16,(a+b)/2])
    yield 'drum',sleeve(.66,-1.35,1.35)
    yield 'hub',sleeve(.48,-3.16,-2.8)
    for i in range(8):
        m = block(.48,1.92,-.075,.075,-3.08,-2.88)
        m.apply_transform(trimesh.transformations.rotation_matrix(i*pi/4-lift/.7,[0,0,1]))
        yield 'spoke',m.apply_translation([0,16,0])
    for s in (-1,1):
        z = s*.96
        yield 'rope',block(.66,.74,lift+1.6,16,z-.04,z+.04)
        yield 'yoke',block(-.55,1.95,lift+1.45,lift+1.6,z-.08,z+.08)
        for x in (-.45,1.85):
            yield 'sling',block(x-.06,x+.06,lift+.16,lift+1.45,z-.06,z+.06)
    yield 'pallet',block(-.6,2,lift,lift+.16,-1.2,1.2)
    for i in range(5):
        yield 'bale',shaft(.7,lift+.35,-.99+.4*i,-.61+.4*i,.19)


def loft():
    for z in range(-20,21,4):
        for level in range(4):
            h = 4*level
            yield from wedged_bent(8,z,h,h+3.6)
            yield 'beam',block(-8.4,8.4,h+3.6,h+4,z-.2,z+.2)
            if z==20:
                continue
            if level:
                for u in (-6,-3,3,6):
                    yield "joist",block(u-.12,u+.12,h-.32,h,z+.2,z+3.8)
                for i in range(-32,32):
                    if z==16 and -8<=i<8:
                        continue
                    yield 'board',block(i/4,(i+1)/4,h,h+.12,z,z+4)
            if z==16 and level<3:
                for i in range(20):
                    rise = .2 if level else .206
                    y = h+4.12-(20-i)*rise
                    yield 'tread',block(-2+.2*i,-1.8+.2*i,y,y+rise,17,19)
            for s in (-1,1):
                x = s*8
                yield 'sill',block(x-.15,x+.15,h+.88,h+1,z+.2,z+3.8)
                for i in range(16):
                    a = z+.24+.22*i
                    yield 'renji',block(x-.06,x+.06,h+1,h+3.6,a,a+.08)
                yield 'fascia',block(x-.12,x+.12,h+3.6,h+4,z+.2,z+3.8)
                for u in (3,6):
                    x = s*u
                    for a in (z+.46,z+3.54):
                        for d in (-1,1):
                            b = x+d*.98
                            yield 'leg',block(b-.06,b+.06,h+(.12 if level else 0),h+1.96,a-.06,a+.06)
                    for y in (h+.72,h+1.96):
                        yield 'tray',block(x-1.12,x+1.12,y,y+.09,z+.35,z+3.65)
                        yield 'salt',block(x-.88,x+.88,y+.09,y+.2,z+.5,z+3.5)
        for s in (-1,1):
            yield 'principal',pitched(0,s*8,20,.34,z-.18,z+.18)
            if abs(z)==20:
                for j in range(31):
                    a = j*.25
                    yield "plaster",block(*sorted((s*a,s*(a+.25))),16,20-(a+.25)/2,*sorted((z*1.01,z*1.015)))
            for a in (1,4,7):
                m = block(*sorted((s*a,s*(a+.32))),16,20,z-.15,z+.15)
                top = m.vertices[:,1]>19
                m.vertices[top,1] -= abs(m.vertices[top,0])*.5
                yield 'jack',m
    for role,m in roof(0,10,20.34,22):
        yield ('kawara' if role in ('cedar','bark') else role),m
    yield 'ridge',block(-.22,.22,20.86,21.22,-22,22)


def members():
    yield 'sea',block(-32,32,-2,-1.2,-38,26)
    yield 'ishi',block(-25,25,-1.2,0,-29,23)
    for side in (-1,1):
        for role,m in loft():
            yield role,m.apply_translation([14*side,0,0])
        for role,m in windlass(6+6*side):
            yield role,m.apply_translation([14*side,0,-24])
