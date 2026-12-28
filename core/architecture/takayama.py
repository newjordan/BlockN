"""Takayama festival exchange. Invented roller shutters and yatai, metres Y up."""
from math import pi
from trimesh.creation import annulus, cylinder
from trimesh.transformations import rotation_matrix
from .kigumi import block, mitesaki, sori, tokyo

SIDES = (-1,1)


def bogie(travel):
    # Positive travel to the right rolls clockwise as seen from +Z.
    wheel = annulus(.082,.28,.24,sections=64)
    wheel.apply_transform(rotation_matrix(-travel/.28,[0,0,1]))
    yield 'roller',wheel.apply_translation([0,.54,0])
    yield 'axle',cylinder(.08,.68,48).apply_translation([0,.54,0])
    for s in SIDES:
        m = annulus(.082,1,.12,sections=48)
        xy = m.vertices[:,:2]
        r = abs(xy).max(1)
        outer = r>.5
        xy[outer] *= [.32,.32]/r[outer,None]
        xy[xy[:,1]<-.319999,1] = -.49
        yield 'cheek',m.apply_translation([0,.54,s*.22])
        yield 'toe',block(-.32,.32,.05,.11,min(s*.07,s*.16),max(s*.07,s*.16))
    yield 'cap',block(-.42,.42,.86,.98,-.28,.28)


def portal(opening):
    if not 0<=opening<=4:
        raise ValueError('outside header stops')
    yield 'web',block(-8,8,0,.12,-.06,.06)
    yield 'track',block(-8,8,.12,.26,-.15,.15)
    for s in SIDES:
        x = s*(2+opening)
        yield "jamb",block(4.3*s-.3,4.3*s+.3,0,10.6,.4,1)
        for d in SIDES:
            for role,m in bogie(s*opening):
                yield role,m.apply_translation([x+1.4*d,0,0])
        yield 'sill',block(x-2,x+2,.98,1.28,-.28,.28)
        for i in range(16):
            u = x-2+i/4
            yield 'door',block(u,u+.25,1.28,10.3,-.11,.11)
            yield 'renji',block(u,u+.045,1.28,10.3,-.18,-.11)
        for j in range(7):
            y = 1.34+j*1.4
            yield 'strap',block(x-2,x+2,y,y+.16,-.24,-.18)
        yield 'guide',block(-8.5,8.5,9.99,10.6,s*.19-.06,s*.19+.06)
    yield 'header',block(-8.5,8.5,10.6,11,-.3,1.0)


def float_house():
    for z in (-1.5,1.5):
        for x in SIDES:
            wheel = cylinder(.75,.32,32).apply_transform(rotation_matrix(pi/2,[0,1,0]))
            yield 'wheel',wheel.apply_translation([x*1.56,.75,z])
            if z>0:
                yield 'runner',block(x-.15,x+.15,0.58,1.6,-2,2)
        yield 'shaft',block(-1.4,1.4,.65,.85,z-.1,z+.1)
    for k in range(2):
        h = 1.6+2.5*k
        w = 1.7-.4*k
        yield 'deck',block(-w,w,h,h+.2,-2,2)
        for s in SIDES:
            x = s*(w-.3)
            for z in SIDES:
                yield 'lacquer',block(x-.1,x+.1,h+.2,h+2.5,1.6*z-.1,1.6*z+.1)
                if k:
                    yield from tokyo(x,h+2.5,1.6*z,z)
            for i in range(20):
                z = i*.2-2
                yield 'baluster',block(x-.05,x+.05,h+.2,h+.89,z,z+.06)
            yield 'gold',block(x-.08,x+.08,h+.89,h+1,-2,2)
            yield 'brocade',block(-w+.4,w-.4,h+.2,h+1.9,1.5*s-.04,1.5*s+.04)
    yield 'canopy',block(-1.6,1.6,7.24,7.44,-2.1,2.1)
    yield from sori(1.87,2.5,1.85,1.5,7.44)
    yield 'gold',block(-.12,.12,8.94,9.18,-.8,.8)


def pavilion(tiers,opening):
    yield 'base',block(-11,11,-.5,0,-10,9)
    yield from float_house()
    for role,m in portal(opening):
        yield role,m.apply_translation([0,0,-8.7])
    for k in range(tiers):
        a,b = 10-2*k,8-2*k
        h = 11+5*k
        floor = h-3 if k else 0
        if k:
            yield 'deck',block(-a,a,floor-.4,floor,-b,b)
        for s in SIDES:
            z = s*b
            yield 'plate',block(-a-.5,a+.5,h+1.8,h+2,z-.3,z+.3)
            for x in range(-a,a+1,2):
                if k or s>0 or abs(x)>4:
                    yield 'post',block(x-.23,x+.23,floor,h-.4 if not k and s<0 and abs(x)<=8 else h,z-.23,z+.23)
                yield from mitesaki(x,h,z,s)
                if x<a and (k or s>0 or abs(x+1)>4):
                    yield 'plaster',block(x,x+2,floor,h,z-.07,z+.07)
                    for i in range(8):
                        u = x+i/4
                        yield 'renji',block(u,u+.06,h-2,h-.25,z-.14,z+.14)
            for j in range(-b,b,2):
                yield 'plaster',block(a*s-.08,a*s+.08,floor,h,j,j+2)
                if j>-b:
                    yield 'post',block(a*s-.2,a*s+.2,floor,h,j-.2,j+.2)
        for x in range(-a,a+1,2):
            yield 'tie',block(x-.16,x+.16,h+2,h+2.4,-b-2,b+2)
        last = k==tiers-1
        yield from sori(a+3,b+3,b+2.95 if last else 5,5 if last else 2.1,h+2.4,rows=12)
        if last:
            yield 'ridge',block(-2.5,2.5,h+7.4,h+7.9,-.25,.25)


def members():
    yield 'court',block(-43,43,-1,-.5,-41,22)
    for i,(x,z) in enumerate([(-28,-25),(28,-25),(-28,0),(28,0),(0,8)]):
        for role,m in pavilion(1+i//2,i):
            yield role,m.apply_translation([x,0,z])
