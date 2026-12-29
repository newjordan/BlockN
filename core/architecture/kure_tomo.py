"""Kure Tomo — imagined three-channel naval festival gate. Metres, Y up."""
from math import pi
import trimesh
from .awa_fusuma import pavilion
from .bonsho import rod
from .garan import place, slope
from .woolhall import block, cut_stock

LANES = (-31,0,31)
PIVOTS = [(x,13,z) for x in LANES for z in (-28,28)]


def trunnion():
    """Square axle, two closed stile eyes, vertical drop keys with overhanging heads."""
    xs = [-10.62,-8.8,-8.6,-8.4,-8.2,8.2,8.4,8.6,8.8,10.62]
    ys = [-.7,-.32,.32,.7]
    zs = [-.51,-.32,-.09,.09,.32,.51]
    yield 'axle',cut_stock(xs,ys[1:3],zs[1:5],lambda i,j,k:not(i in (2,6) and k==1))
    for start in (1,5):
        x = xs[start:start+4]
        yield 'eye',cut_stock(x,ys,zs,lambda i,j,k:
                              (j!=1 or k in (0,4)) and not(i==1 and k==2))
        yield 'key',cut_stock([x[0],x[1],x[2],x[3]],[-.7,.7,.85],zs[2:4],
                              lambda i,j,k:j==1 or i==1)


def shutter():
    yield from trunnion()
    for x in (-8.5,8.5):
        yield 'stile',block(x-.3,x+.3,-12.6,-.7,-.51,.51)
    for i in range(41):
        x = -8.2+.4*i
        yield 'board',block(x,x+.4,-12.6,-.7,-.16,.16)
    for j in range(6):
        y = -12.6+2.3*j
        for z in (-.33,.33):
            yield 'red',block(-8.2,8.2,y,y+.4,z-.17,z+.17)
    for i in range(32):
        x = -8+.5*i
        yield 'renji',block(x-.06,x+.06,-12.6,-.7,-.63,-.5)
    yield 'sun',rod((0,-6.5,-.64),(0,-6.5,-.8),3.35)
    yield 'gold',trimesh.creation.annulus(3.35,3.62,.16,sections=64).apply_translation([0,-6.5,-.72])


def flagship():
    for i in range(36):
        a = i*.5-9
        def deck(x,z):
            return .8+.019*z*z
        w = 3.4-.026*(a+.25)**2
        yield 'keel' if i==0 else 'hull',block(-w,w,-.52,deck(0,a+.25),a,a+.5)
        for s in (-1,1):
            x = s*(w-.12)
            yield slope('red',x-.12,x+.12,a,a+.5,deck,1.05)
            if i%2:
                yield 'gold',rod((x,deck(x,a)+1,a),(x,4.5,a),.06)
                yield 'lamp',rod((x,4.5,a),(x,5.3,a),.36)
    for x in (-2,2):
        for z in (-4,4):
            yield 'mast',rod((x,1,z),(x,6,z),.16)
    for s in (-1,1):
        for j in range(12):
            a,b = sorted((s*j*.25,s*(j+1)*.25))
            yield slope('silk' if j%2 else 'red',a,b,-5,5,lambda x,z:7.3-.65*abs(x),.16)
    yield 'mast',rod((0,.8,0),(0,10.2,0),.14)
    yield 'silk',block(.14,2.6,8,10.2,-.04,.04)
    yield 'sun',rod((1.35,9.1,-.09),(1.35,9.1,.09),.75)


def procession():
    for x,y,z in PIVOTS:
        yield from place(((r,m.apply_translation([0,y,0])) for r,m in shutter()),x,z,2 if z>0 else 0)
    for x in LANES:
        yield from place(flagship(),x,-55)


def members():
    yield 'water',block(-47,47,-1,0,-67,67)
    for x in LANES:
        h = 22 if not x else 17
        yield from place(pavilion(31,14,h,9,33),x,0,1)
        for s in (-1,1):
            a = x+s*12.5
            yield 'quay',block(a-3,a+3,-1,0,-33,33)
            for i in range(160):
                z = -32+.4*i
                yield 'board',block(a-2.9,a+2.9,0,.32,z,z+.4)
            for z in (-28,28):
                race = trimesh.creation.annulus(.47,.85,1.18,sections=48)
                race.apply_transform(trimesh.transformations.rotation_matrix(pi/2,[0,1,0]))
                yield 'race',race.apply_translation([x+s*10,13,z])
                yield 'pier',block(x+s*10-.55,x+s*10+.55,.32,12.22,z-.46,z+.46)
            for j in range(-14,15):
                yield 'cord',rod((a,h,2*j),(a,h-4,2*j),.04)
                yield 'lamp',rod((a,h-4,2*j),(a,h-5.6,2*j),.62)
            for j in range(13):
                y = 14+j*(h-14.5)/13
                yield 'gold' if j%4==0 else 'red',block(x-10.64,x+10.64,y,y+.2,28*s-.16,28*s+.16)
    yield from procession()
