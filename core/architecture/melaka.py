"""Melaka-inspired Malay audience palace. Long roofs over three stilt halls, Y up."""
import numpy as np
from .garan import place
from .kigumi import _U, _V, _W, block, solid


def shoulder(seat, reach):
    """Transverse plate on unequal shoulders. Square pasak driven along Z."""
    yield 'post', block(-.38,.38,4,seat,-.38,.38)
    yield 'step', block(-.38,.38,seat,seat+.2,.18,.38)
    for role,a,b,h in [('plate',-reach,-.18,0),('tongue',-.18,.18,0),('plate',.18,reach,.2)]:
        for low,high in [(h,.36),(.5,.84)]:
            yield role, block(-.38,.38,seat+low,seat+high,a,b)
        for l,r in [(-.38,-.07),(.07,.38)]:
            yield role, block(l,r,seat+.36,seat+.5,a,b)
    yield 'pasak', block(-.07,.07,seat+.36,seat+.5,-reach-.2,reach+.2)


def roof(length,r,y,rise):
    # Steep upper gable; lower skirts stop just inside the next post line.
    edge = 0 if r==4 else r-5.5
    def slope(a,b,t,height,thick):
        return solid(np.column_stack((a+(b-a)*_U,y+rise*t+height+thick*_V,-r+(r-edge)*t)))
    n = (length+4)*3
    for i in range(n):
        x = i/3-length/2-2
        for j in range(14):
            yield 'atap', slope(x,x+1/3,(j+_W)/14,.26,.13)
        if i%3==0:
            yield 'rafter', slope(x,x+.2,_W,0,.26)
        yield 'lace', solid(np.column_stack((x+1/6+(_U-.5)*(.05+.27*_V),
            y-(.52+.24*(i%2))*(1-_V),-r-.12+.12*_W)))
    yield 'trim', block(-length/2-2,length/2+2,y,y+.36,-r-.12,-r)
    for sign in (-1,1):
        x = sign*(length/2+2)
        yield 'barge', slope(x-.12,x+.12,_W,-.21,.78)
        if not edge:
            for i in range(16):
                a = sign*length/2
                yield 'gable', block(a-.1,a+.1,y-.4,y+rise*i/16,-4+i/4,-4+(i+1)/4)
            yield 'horn', solid(np.column_stack((x+sign*1.35*_V+.18*_U,y+rise-.5+2.25*_V,-.19+.19*_W)))


def screen():
    for i in range(12):
        x = 3.2*i/12
        yield 'panel', block(x,x+3.2/12,4,5.4,-.1,.1)
        yield 'spindle', block(x+.1,x+.17,5.4,8,-.06,.06)
        # Continuous zigzag vents, without a backing plane.
        for j in range(4):
            shift = (.21*_V if j%2==0 else .21*(1-_V))
            yield 'vent', solid(np.column_stack((x+shift+.055*_U,8+.5*(j+_V),-.08+.16*_W)))
    for y in (5.4,7.86,9.86):
        yield 'trim', block(0,3.2,y,y+.14,-.13,.13)


def hall(length,levels):
    for k in range(levels):
        r = 4*(levels-k)
        y = 11+5*k
        for side in (0,2):
            yield from place(roof(length,r,y,7 if r==4 else 3),0,0,side)
            z = (1-r)*(1-side)
            for x in range(-length//2,length//2+1,4):
                yield 'ishi', block(x-.72,x+.72,0,.6,z-.72,z+.72)
                yield 'pile', block(x-.4,x+.4,.6,3.3,z-.4,z+.4)
                yield from place(shoulder(y-1.2,1),x,z,side)
                if x<length//2 and not k and (side or abs(x+2)>2):
                    yield from place(screen(),x+.4,z)
            yield 'purlin', block(-length/2-2,length/2+2,y-.36,y,z-.3,z+.3)
            pitch = (7/4 if r==4 else 3/5.5)
            for i in range(length+4):
                x = i-length/2-2
                yield "seat", solid(np.column_stack((x+.2*_U,y+pitch*_V*(1+(1-side)*.6*(_W-.5)),z+.6*(_W-.5))))
            if r>4:
                inner = (5-r)*(1-side)
                yield "receiver", block(-length/2-2,length/2+2,y+2.12,y+2.72,inner-.28,inner+.28)
            yield 'sill', block(-length/2-1,length/2+1,3.3,3.8,z-.4,z+.4)
    top = 11+5*(levels-1)
    yield 'ridge', block(-length/2-2,length/2+2,top+6.6,top+7.5,-.2,.2)
    for x in range(-length//2,length//2+1,4):
        yield 'tie', block(x-.26,x+.26,top-2,top-1.2,-3,3)
        yield 'king', block(x-.22,x+.22,top-1.2,top+6.6,-.22,.22)


def members():
    yield from hall(32,3)
    for x in (-28,28):
        yield from place(hall(16,2),x,0)
    for x in range(-38,38):
        for i in range(-7,7):
            yield 'board', block(x,x+1,3.8,4,2*i,2*i+2)
    for x in (-28,0,28):
        for dx in (-3,-1,1,3):
            yield "stringer", solid(np.column_stack((x+dx+.24*_U,3.8*_W-.36*(1-_V),-22+7.6*_W)))
        for j in range(20):
            z = -22+.4*j
            yield 'tread', block(x-4,x+4,.2*j,.2*j+.2,z,z+.4)
    for i in range(4):
        yield 'dais', block(-6+.5*i,6-.5*i,4+.25*i,4.25+.25*i,4+.5*i,10)
