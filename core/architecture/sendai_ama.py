"""Ama no gawa: imagined Sendai Tanabata avenue of folding star parasols. Y up, m."""
from math import pi, sin, cos
import trimesh
from .awa_fusuma import pavilion
from .bonsho import rod
from .garan import place
from .sendai_star import tassel
from .woolhall import block, cut_stock


STATIONS = range(-54,55,18)
DYES = ('rose','jade','iris','sky','amber')


def hub():
    """Hinoki dropper housed in an umbrella boss; orthogonal keys at separate levels."""
    span = [-1.2,-.4,-.12,.12,.4,1.2]
    levels = [-.72,-.42,-.18,.18,.42,.72]
    def bore(i,j,k):
        return j==1 and k==2 or j==3 and i==2
    yield 'boss',cut_stock(span,levels,span,lambda i,j,k:
                           not (0<i<4 and 0<k<4 or bore(i,j,k)))
    yield 'dropper',cut_stock(span[1:-1],[-1,*levels[1:-1],3],span[1:-1],
                              lambda i,j,k:not bore(i+1,j,k+1))
    yield 'eastkey',block(-1.55,1.55,-.42,-.18,-.12,.12)
    yield 'northkey',block(-.12,.12,.18,.42,-1.55,1.55)


def petal(color):
    # Eye rotates about local Z; paper widths stay within a 72-degree sector.
    yield 'eye',trimesh.creation.annulus(.105,.24,height=.44,sections=32)
    yield 'bamboo',rod([.21,0,0],[6.45,0,0],.088)
    for i in range(24):
        a = .32+.25*i
        m = block(a,a+.25,.087,.128,-1,1)
        for p in m.vertices:
            p[2] *= .07+min((p[0]-.32)*.94,(6.32-p[0])*.47)
        yield 'gold' if i in (0,7,8,22) else color,m
        if i%2==1:
            w = .07+min((a-.32)*.94,(6.32-a)*.47)
            yield 'rib',block(a-.026,a+.026,.038,.087,-w,w)


def clevis():
    for s in (-1,1):
        z = .34*s
        yield 'cheek',trimesh.creation.annulus(.1,.25,height=.2,sections=32).apply_translation([0,0,z])
        yield 'cheek',block(-1.04,-.21,-.12,.12,z-.1,z+.1)
    yield 'axle',rod([0,0,-.54],[0,0,.54],.1)


def hinge(x,j):
    t = j*2*pi/5
    return [x+2*cos(t),19,2*sin(t)],[-sin(t),0,cos(t)]


def stars():
    for i,x in enumerate(STATIONS):
        for r,m in hub():
            yield r,m.apply_translation([x,19,0])
        for r,m in tassel(x,18,DYES[i%5]):
            yield r,m
        for j in range(5):
            p,_ = hinge(x,j)
            rot = trimesh.transformations.rotation_matrix(-j*2*pi/5,[0,1,0])
            for group in (clevis(),petal(DYES[(j+i)%5])):
                for r,m in group:
                    yield r,m.apply_transform(rot).apply_translation(p)


def arch(x):
    for s in (-1,1):
        z = s*11
        for a in (x-2,x+2):
            yield 'ishi',block(a-.94,a+.94,0,.9,z-.94,z+.94)
            yield 'red',block(a-.56,a+.56,.9,21,z-.56,z+.56)
            for y in (5,11,16):
                yield 'gold',block(a-.64,a+.64,y,y+.28,z-.64,z+.64)
            for j in range(5):
                u,v = (1.1+.24*j,.51) if j%2==0 else (.54,1.4+.5*j)
                yield 'nuki' if j%2 else 'red',block(a-u,a+u,21+.2*j,21.2+.2*j,z-v,z+v)
            yield 'brace',rod([a,14,z],[a,22,5*s],.29)
        for y in (5.28,11.28,16.28,20):
            yield 'beam',block(x-1.44,x+1.44,y,y+.54,z-.29,z+.29)
        for k in range(-5,6):
            b = x+k*.23
            yield 'lattice',block(b-.05,b+.05,16.82,20,z-.11,z+.11)
        for k in range(6):
            a = x-1.5+k*.5
            yield DYES[k%5],block(a,a+.48,11.54,15.98,z-.68,z-.62)
    for a in (x-2,x+2):
        yield 'girder',block(a-.45,a+.45,22,23,-14,14)
    yield 'saddle',block(x-1.55,x+1.55,22,23,-.7,.7)
    for z in range(-14,15,2):
        yield 'beam',block(x-3.7,x+3.7,23,23.52,z-.2,z+.2)
        yield 'strut',block(x-.26,x+.26,23.52,27.1,z-.2,z+.2)
    from .nagahama import roof
    yield from place(roof(4,15,23.9,3.5,12,52),x,0)


def members():
    yield 'court',block(-66,66,-.45,0,-31,31)
    for x in STATIONS:
        yield from arch(x)
    for s in (-1,1):
        for x in (-42,0,42):
            yield from place(pavilion(21,7,10,6,18),x,23*s)
            for j in range(-18,19,3):
                yield from place(tassel(x+j,9,DYES[j%5]),0,17*s)
    yield from stars()
