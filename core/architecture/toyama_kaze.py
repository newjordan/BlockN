"""Toyama wind dance avenues. Interpretive folding hinoki lantern screens, Y up."""
from math import pi, sin
from .chichibu import spin, roundwood
from .kigumi import block
from .woolhall import cut_stock, brace
from .sado_ondeko import canopy


def hinge(angle):
    """Alternate six integral knuckles; square broaches clear a round drop pin."""
    if not 0 <= angle <= .85:
        raise ValueError('screen travel')
    grid = [-.16,-.09,.09,.16]
    for side,role in enumerate(('heel','wing')):
        m = cut_stock(grid,range(7),[*grid,.34,.52],lambda i,j,k:
                      k==4 or (j%2==side and not (i==k==1)))
        yield role,m.apply_transform(spin(pi-angle if side else angle))
    yield 'pin',roundwood(.089,6.16,0,0,0)
    yield 'cap',roundwood(.15,.09,0,6.16,0)


def screen(angle):
    yield from hinge(angle)
    for turn in (angle,pi-angle):
        rot = spin(turn)
        yield 'stile',block(-.11,.11,0,6,2.42,2.56).apply_transform(rot)
        for j in range(13):
            h = .49*j
            yield 'rail',block(-.07,.07,h,h+.12,.52,2.42).apply_transform(rot)
        for j in range(9):
            z = .64+j*.2
            yield 'renji',block(-.11,-.07,0,6,z,z+.04).apply_transform(rot)
        yield 'paper',block(.07,.085,0,6,.52,2.42).apply_transform(rot)


def lantern(x,h,z,role):
    yield 'cord',block(x-.04,x+.04,h+1,h+1.8,z-.04,z+.04)
    yield role,roundwood(.45,1,x,h,z)
    for j in range(6):
        yield 'band',roundwood(.47,.04,x,h+.192*j,z,.45)


def avenue(level):
    h = 2+level*3
    for j in range(11):
        z = j*6-30
        for x in (-7,-4,4,7):
            yield 'ishi',block(x-.62,x+.62,0,.42,z-.62,z+.62)
            yield 'pile',block(x-.31,x+.31,.42,h-.46,z-.31,z+.31)
            if j<10:
                for y in range(1,h,3):
                    yield 'nuki',block(x-.12,x+.12,y-.14,y+.14,z,z+6)
            if abs(x)==4:
                continue
            yield 'mast',block(x-.32,x+.32,h,h+9,z-.32,z+.32)
            yield 'knee',brace(x,h+6.5,z,-x/3,2.5)
            for k in range(5):
                a,b = (.65+.28*k,.24) if k%2==0 else (.24,.65+.28*k)
                yield 'bracket',block(x-a,x+a,h+9+.24*k,h+9.24+.24*k,z-b,z+b)
        yield 'joist',block(-8,8,h-.46,h-.29,z-.21,z+.21)
        for x in (-4,4):
            yield "hanger",block(x-.13,x+.13,h+9.48,h+10.2,z-.13,z+.13)
        yield 'tie',block(-9,9,h+10.2,h+10.55,z-.21,z+.21)
        for x in range(-8,9,2):
            yield 'strut',block(x-.13,x+.13,h+10.55,h+11+5*(1-abs(x)/11)**2+2*(z/33)**6,z-.13,z+.13)
        if j==10:
            continue
        for s in (-1,1):
            yield 'lintel',block(7*s-.19,7*s+.19,h+8.62,h+9,z,z+6)
            angle = .45+.39*sin(j*.85+level)
            for role,m in screen(angle):
                yield role,m.apply_transform(spin(pi if s<0 else 0)).apply_translation([s*5,h,z+3])
            yield 'rack',block(s*4-.14,s*4+.14,h+9.2,h+9.48,z,z+6)
            for k in range(4):
                yield from lantern(s*4,h+7.4,z+.75+k*1.5,'red' if (k+j)%2 else 'cream')
    for x in (-7,-4,4,7):
        yield 'sill',block(x-.16,x+.16,h-.29,h-.16,-31,31)
    for j in range(248):
        z = -31+j*.25
        yield 'board',block(-8,8,h-.16,h,z,z+.25)
    for j in range(h*5):
        z = 31+.31*j
        yield 'tread',block(-4,4,h-.2*(j+1),h-.2*j,z,z+.31)
        if j<h*5-1:
            for s in (-1,1):
                yield 'string',block(s*3-.16,s*3+.16,0,h-.2*(j+1),z,z+.31)
    for role,m in canopy(33,11,h+11):
        yield role,m.apply_transform(spin(pi/2))
    # High transverse lantern crown above the dance entrance.
    for tier in range(level+1):
        y = h+14+7*tier
        w = 10-tier
        for s in (-1,1):
            x = s*5
            for z in (18,26):
                yield 'mast',block(x-.3,x+.3,y-4.5,y+5,z-.3,z+.3)
                yield 'lintel',block(-6,6,y+5,y+5.3,z-.2+.2*s,z+.2+.2*s)
            yield 'beam',block(x-.2,x+.2,y+5.3,y+5.6,16,28)
            for z in range(17,28):
                yield 'king',block(x-.13,x+.13,y+5.6,y+6+5*(1-abs(z-22)/7)**2+2*(x/w)**6,z-.13,z+.13)
        for z in (18,26):
            for j in range(-4,5):
                yield from lantern(j,y+3.2,z+.2,'gold')
                yield 'red',block(j-.42,j+.42,y,y+3.2,z-.1,z+.1)
        for role,m in canopy(w,7,y+6):
            yield role,m.apply_translation([0,0,22])


def members():
    for i in range(-3,4):
        for role,m in avenue(3-abs(i)):
            yield role,m.apply_translation([24*i,0,-abs(i)*13])
