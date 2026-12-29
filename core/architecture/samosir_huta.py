"""Samosir Huta — imagined Batak-inspired assembly ridge and lake stairs.
Metres, Y up. Exaggerated saddle and exposed scissor joinery, not a replica.
"""
import numpy as np
from .woolhall import cut_stock, block
from .garan import slope
from .hida import timber


BENTS = range(-40,41,4)


def scissors(d=.16):
    """Cross at local origin. One metre laps each side of centre.
    Straight bore through both raking stocks, flared at the exit cheek.
    """
    if not .1 <= d <= .23:
        raise ValueError('insufficient cheek')
    xs = [-.55,0,.55]
    for i,s in enumerate((-1,1)):
        m = cut_stock(xs,[-12,-1,-d,d,1,2],[-.54,-d,d,.54],lambda a,b,c:
                      b in (0,4) or (a==i and not (b==2 and c==1)))
        x,y,z = m.vertices.T
        # Keep the bore centred in world space, shear the outside arrises only.
        wall = (np.abs(z)==.54) | (np.abs(y)>d)
        z[wall] += s*.54*y[wall]
        z[~wall] *= 1+.24*x[~wall]
        yield ('port','starboard')[i],m
    m = cut_stock([-.94,*xs,.94],[-d,d],[-d,d],lambda *p:True)
    m.vertices[:,2] *= 1+.24*m.vertices[:,0]
    yield 'drift',m


def rise(x):
    return 12*(x/44)**4


def skin(x,z):
    r = np.abs(z)
    return 24.8+rise(x)-1.6*r+.8*np.maximum(0,r-7)


def bent(x):
    h = 8+rise(x)
    for role,m in scissors():
        yield role,m.apply_translation([x,h+12,0])
    yield 'tie',block(x-.58,x+.58,h-.7,h,-8,8)
    yield 'bearer',block(x-.45,x+.45,3,3.7,-10,10)
    for z in (-9,-6.48,-3,0,3,6.48,9):
        yield 'pile',block(x-.36,x+.36,-3,3,z-.36,z+.36)
        for y in (.4,1,1.6):
            yield 'band',block(x-.4,x+.4,y,y+.14,z-.4,z+.4)
    for s in (-1,1):
        z = s*6.48
        yield 'mast',block(x-.48,x+.48,3.7,h-.7,z-.54,z+.54)
        yield 'knee',timber([x,4.2,z],[x,h-.5,3*s],.21)
        yield 'shore',timber([x,h,z],[x,h+2,11*s],.19)
        yield 'strut',timber([x,h+5,3.78*s],[x,h+6.5,6.3*s],.17)
        yield 'wing',timber([x,h+14,1.08*s],[x,h+15,1.08*s],.21)
        for j in range(14):
            a,b = sorted([s*j,s*(j+1)])
            yield slope('rafter',x-.24,x+.24,a,b,lambda u,v:skin(x,v)-.48,.48)


def members():
    yield 'lake',block(-49,49,-2,-.1,-30,30)
    for x in BENTS:
        yield from bent(x)
    for x in range(-44,44):
        for s in (-1,1):
            for j in range(14):
                a,b = sorted([s*j,s*(j+1)])
                yield slope('palm',x,x+1,a,b,skin,.29)
                yield slope('rib' if abs(x+.5)<42 else 'red',x,x+.11,a,b,
                            lambda u,v:skin(u,v)+.29,.16)
                if x%4==0:
                    yield slope('purlin',x,x+4,a,a+.16,lambda u,v:skin(u,v)-.19,.19)
            for j,role in enumerate(('ink','red','ivory','red')):
                yield slope(role,x,x+1,14*s-.12,14*s+.12,
                            lambda u,v:skin(u,14)-.8+j*.3,.3)
        yield slope('crest',x,x+1,-.28,.28,lambda u,v:skin(u,0)+.26,.62)
    for x in range(-40,40,4):
        for s in (-1,1):
            z = 6.78*s
            yield "sill",block(x,x+4,5.15,5.4,z-.2,z+.2)
            for j in range(1,4):
                yield "post",block(x+j-.1,x+j+.1,4,5.15,z-.1,z+.1)
    for x in range(-40,40):
        for i in range(4):
            a = x+i*.25
            yield 'deck',block(a,a+.25,3.7,4,-10,10)
        for s in (-1,1):
            z = s*9.8
            if abs(x+.5)%20<2 or abs(x+.5)%20>18:
                continue
            yield 'rail',block(x,x+1,5.2,5.45,z-.12,z+.12)
            for j in range(4):
                a = x+.25*j
                yield 'ivory',block(a,a+.1,4,5.2,z-.07,z+.07)
            for j in range(3):
                for t in (-1,1):
                    yield ('red','ivory','ink')[j],timber([x,5.6+.48*j,7*s],
                        [x+.5,6+.48*j,7*s],.1) if t<0 else timber(
                        [x+.5,6+.48*j,7*s],[x+1,5.6+.48*j,7*s],.1)
            yield 'panel',block(x,x+1,5.4,7,6.78*s-.1,6.78*s+.1)
    for x in (-40,40):
        for s in (-1,1):
            p = [x,skin(x,0),0]
            for j in range(1,13):
                q = [x+np.sign(x)*j*.55,p[1]+.14*j,s*6*np.sin(j*.16)]
                yield 'red' if j<10 else 'gold',timber(p,q,.56-.03*j)
                p = q
    for x in (-20,0,20):
        for s in (-1,1):
            for i in range(20):
                z = s*(10.2+.4*i)
                yield 'step',block(x-2,x+2,-.4,3.8-.2*i,z-.2,z+.2)
