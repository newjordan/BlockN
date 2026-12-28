"""Pilatus snow gallery, speculative Swiss timberwork. +X uphill, Y up, metres."""
from .kigumi import block, wedged_bent
from .woolhall import cut_stock, brace


def slide():
    """Inverted jaw on a T rail. Remove crush packs downhill in sequence."""
    y = [0,.18,.34,.6,.78]
    z = [-.42,-.28,-.12,.12,.28,.42]
    def rail(j,k):
        return k==2 and j<2 or j==2 and 1<=k<=3
    yield 'spine',cut_stock([-2.85,1.5],y,z,lambda i,j,k: rail(j,k))
    yield 'jaw',cut_stock([-1.2,1.2],y,z,lambda i,j,k: j>0 and not rail(j,k))
    for a,b in ((-2.85,-2.55),(1.2,1.5)):
        yield 'abutment',block(a,b,.6,.98,-.28,.28)
    for i in range(3):
        a = -2.55+i*.45
        yield 'pack',block(a,a+.45,.6,.78,-.26,.26)


def rake():
    for z in (-2,2):
        for role,m in slide():
            yield role,m.apply_translation([0,0,z])
        yield 'standard',block(.66,1,.78,5.8,z-.17,z+.17)
        prop = brace(-1,.78,z,1.66,3.9)
        prop.vertices[:,0] = prop.vertices[:,0].clip(max=.66)
        yield 'prop',prop
    for i in range(25):
        y = .8+i*.2
        yield 'larch' if i%5 else 'stripe',block(1,1.16,y,y+.15,-2.95,2.95)


def gallery():
    yield 'bed',block(-9,9,-1,0,-49,49)
    for z in range(-48,49,4):
        yield from wedged_bent(6,z,0,8)
        for s in (-1,1):
            x = 6*s
            yield 'brace',brace(x-.31*s,4,z,-2.2*s,3.35)
            if z<48:
                for h in (.4,1.6):
                    yield 'rail',block(x-.09,x+.09,h,h+.16,z+.2,z+3.8)
                for i in range(14):
                    a = z+.31+i*.25
                    yield 'pale',block(x-.05,x+.05,.56,1.6,a,a+.09)
        for i in range(1,7):
            x = i*1.6-5
            strut = block(x-.1,x+.1,7.61,8.4,z-.1,z+.1)
            top = strut.vertices[:,1]>8
            strut.vertices[top,1] += .36*(strut.vertices[top,0]+6)
            yield 'strut',strut
    for x in (-6,6):
        plate = block(x-.2,x+.2,8,8.4,-49,49)
        if x<0:
            top = plate.vertices[:,1]>8
            plate.vertices[top,1] += .36*(plate.vertices[top,0]-x)
        yield 'plate',plate
    for z in range(-48,49,4):
        yield 'king',block(5.8,6.2,8.4,12.32,z-.2,z+.2)
    plate = block(5.8,6.2,12.32,12.72,-49,49)
    top = plate.vertices[:,1]>12.5
    plate.vertices[top,1] += .36*(plate.vertices[top,0]-6)
    yield 'plate',plate
    def slope(a,b,h,t,c,d):
        m = block(a,b,h,h+t,c,d)
        m.vertices[:,1] += .36*(m.vertices[:,0]+6)
        return m
    for z in range(-48,49):
        yield 'rafter',slope(-8,9,8.4,.42,z-.14,z+.14)
    for j in range(34):
        x = -8+j*.5
        yield 'deck',slope(x,x+.5,8.82,.16,-49,49)
        for k in range(392):
            z = -49+k*.25
            yield 'snow' if (j+k)%5 else 'ice',slope(x,x+.5,8.98,.16,z,z+.25)
    for x in (-3,3):
        yield 'track',block(x-.11,x+.11,.22,.4,-49,49)
    for i in range(147):
        z = -48.8+i*2/3
        yield 'sleeper',block(-4,4,0,.22,z,z+.25)


def members():
    yield from gallery()
    stock = list(rake())
    for row in range(5):
        x,y = 13+7*row,13+4*row
        yield 'bed',block(x-4,x+3,-1,y-.3,-49,49)
        for i in range(98):
            yield 'snow',block(x-4,x+3,y-.3,y,-49+i,-48+i)
        for bay in range(16):
            for role,m in stock:
                yield role,m.copy().apply_translation([x,y,6*bay-45])
