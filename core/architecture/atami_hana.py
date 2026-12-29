"""Atami Hana — imaginary seaside hanabi theatre. Metres, Y up; sea to -Z."""
from math import sin, cos, pi
import trimesh
from .awa_fusuma import pavilion
from .bonsho import rod
from .woolhall import block, cut_stock


TIERS = [(5+10*i,17*i) for i in range(3)]
PIVOTS = [(x,h+1.6,z-6) for h,z in TIERS for x in range(-32,33,16)]
DYES = ('rose','jade','iris','sky','amber')


def fork():
    """Square spindle trapped between two removable cross tusks, cheeks on common sill."""
    xs = [-.48,-.14,-.05,.05,.14,.48]
    ys = [-1.32,-.14,.14,.48]
    zs = [-1.5,-1.31,-1.17,-.87,.87,1.17,1.31,1.5]
    yield 'sill',block(-.68,.68,-1.6,-1.32,-1.2,1.2)
    for k in (2,4):
        yield 'fork',cut_stock(xs,ys,zs[k:k+2],lambda i,j,k:j!=1 or i in (0,4))
    yield 'axle',cut_stock(xs[1:-1],ys[1:-1],zs,lambda i,j,k:not (i==1 and k in (1,5)))
    for z in (-1.24,1.24):
        yield 'tusk',block(-.05,.05,-.39,.39,z-.07,z+.07)


def leaf(dye):
    yield 'eye',trimesh.creation.annulus(.2,.36,height=.11,sections=48)
    yield 'rib',block(-.066,.066,.355,6.96,-.045,.045)
    for i in range(16):
        y = 2.9+i*.25
        m = block(-1,1,y,y+.25,-.069,-.045)
        m.vertices[:,0] *= .103*m.vertices[:,1]
        yield 'gold' if i in (0,5,14,15) else dye,m


def fans():
    for i,p in enumerate(PIVOTS):
        for r,m in fork():
            yield r,m.apply_translation(p)
        for j in range(-6,7):
            rot = trimesh.transformations.rotation_matrix(j*pi/15,[0,0,1])
            for r,m in leaf(DYES[(i+abs(j)//2)%5]):
                yield r,m.apply_transform(rot).apply_translation([*p[:2],p[2]+j*.13])


def terrace(h,z):
    yield 'hill',block(-44,44,-1,h-5,z-2,z+15)
    for x in range(-40,41,4):
        for a in (-7,-3,1,5):
            foot = h-5 if a>0 else max(0,h-15)
            yield 'ishi',block(x-.62,x+.62,foot,foot+.5,z+a-.62,z+a+.62)
            yield 'red',block(x-.38,x+.38,foot+.5,h-.8,z+a-.38,z+a+.38)
            if x<40:
                yield 'brace',rod([x,foot+.7,z+a],[x+4,h-.8,z+a],.15)
        yield 'joist',block(x-.38,x+.38,h-.8,h-.25,z-8,z+8)
    for j in range(40):
        a = z-8+.4*j
        for x in range(-42,42,4):
            yield 'board',block(x,x+4,h-.25,h,a,a+.4)
    for x in (-28,0,28):
        for r,m in pavilion(14,5,9,5,22):
            yield r,m.apply_translation([x,h,z+2])
    for row in range(5):
        for x in range(-39,40,4):
            a = z+(-3.6,-2.4,-1.2,1.2,2.4)[row]
            yield 'bench',block(x-1.8,x+1.8,h,h+.35+row*.17,a,a+.82)
            for j in (-1,0,1):
                yield 'mat',block(x+j-.45,x+j+.45,h+.35+row*.17,h+.43+row*.17,a,a+.82)


def members():
    yield 'shore',block(-44,44,-1,0,-9,-1)
    yield 'sea',block(-58,58,-1,-.3,-43,-9)
    for h,z in TIERS:
        yield from terrace(h,z)
    # Gold-tipped chrysanthemum bursts above the bay.
    for i,x in enumerate((-31,-15,5,28)):
        for j in range(36):
            t = j*pi/18
            def point(r):
                return [x+r*cos(t),19+9*(i%2)+r*sin(t),-25+3*sin(5*t)]
            d = (5+j%3)*(1+.2*(i%2))
            yield DYES[i],rod(point(1),point(d),.075)
            yield 'gold',rod(point(d),point(d+.7),.16)
    yield from fans()
