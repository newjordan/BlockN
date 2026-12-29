"""Rante — speculative Toraja funeral ground, laminated bamboo ridge ladders."""
import numpy as np
from .toraja import crib, Z
from .woolhall import block, cut_stock, brace
from .garan import place, slope


def saddle(draft=.03):
    """Two longitudinal runners lap a saddle; one lateral drift binds all three."""
    if not 0 <= draft <= .06:
        raise ValueError('drift taper')
    xs = [-.8,-.65,-.21,.21,.65,.8]
    ys = [0,.36,.49,.67,.8]
    def drift(m):
        x,y,z = m.vertices.T
        bore = np.isclose(abs(z),.11)
        z[bore] += np.sign(z[bore])*draft*x[bore]
        return m
    yield 'saddle',drift(cut_stock(xs,ys,[-.38,-.11,.11,.38],
        lambda i,j,k: (not j or i%2==0) and not (j==2 and k==1)))
    for i in (1,3):
        yield 'runner',drift(cut_stock(xs[i:i+2],ys,[-.5,-.38,-.11,.11,.38,.5],
            lambda a,j,k: (j or k in (0,4)) and not (j==2 and k==2)))
    yield 'drift',drift(block(-.8,.8,.49,.67,-.11,.11))


def rise(z):
    # Flat landings over king posts; straight stock spans between them.
    return np.interp(abs(z),[0,.5,3.5,4.5,7.5,8.5,11.5,12.5,14],
                            [0,0,.4,.4,2,2,7,7,10])


def skin(x,z):
    h = rise(z)
    return 14+h-np.maximum(abs(x)-.8,0)*(1+.13*h)


def hall():
    yield from crib()
    for j in range(60):
        yield 'board',block(-5,5,3.6,3.8,-9+j*.3,-8.7+j*.3)
    for j in range(19):
        z = -9-.27*(j+1)
        yield 'tread',block(-1,1,3.6-j*.2,3.8-j*.2,z,z+.27)
    for x in (-.8,.8):
        yield slope("stringer",x-.1,x+.1,-14.13,-9,lambda a,t:(t+14.13)*.2/.27-.2,.2)
    for s in (-1,1):
        for j in range(12):
            t = j*1.4-8.4
            yield "mat",block(*sorted((1.3*s,3.7*s)),3.8,3.88,t,t+1.36)
            for u in (0,1.26):
                yield "lacquer",block(*sorted((1.3*s,3.7*s)),3.88,3.9,t+u,t+u+.1)
    for z in range(-12,13,4):
        y = 13.2+rise(z)
        for role,m in saddle():
            yield role,m.apply_translation([0,y,z])
        if z in Z:
            for x in (-4,4):
                yield 'post',block(x-.2,x+.2,3.8,skin(x,z)-.66,z-.2,z+.2)
                yield 'brace',brace(x,6,z,-x/2,2)
            yield 'tie',block(-4,4,8,8.42,z-.22,z+.22)
        else:
            yield 'ishi',block(-.8,.8,0,.6,z-.8,z+.8)
            for j in range(15):
                for s in (-1,1):
                    yield 'horn',brace(.28*s,4.4+.72*j,z-.42,s*(1.4-.05*j),.6)
        yield 'mast',block(-.36,.36,8.42 if z in Z else .6,y,z-.36,z+.36)
        if z<12:
            for x in (-.43,.43):
                yield slope('splice',x-.22,x+.22,z+.5,z+3.5,lambda a,t:13.2+rise(t),.8)
    for s in (-1,1):
        for j in range(48):
            z = j/3-8
            yield 'wall',block(4*s-.08,4*s+.08,3.8,6.2,z,z+.33)
        for i in range(-12,12):
            x = (i+.5)/3
            for j in range(0 if s>0 or abs(x)>1 else 5, int((skin(x,8)-4.3)*2)):
                role = ('coal','ochre','lacquer','ivory','coal','lacquer')[int(abs(i+.5)+j*2)%6]
                yield role,block(x-.166,x+.166,3.8+j*.5,4.3+j*.5,8.2*s-.09,8.2*s+.09)
    for j in range(-28,28):
        z = j/2
        yield slope('cap',-.8,.8,z,z+.5,skin,.22)
        for s in (-1,1):
            a,b = sorted((.8*s,6*s))
            yield slope("purlin",4*s-.2,4*s+.2,z,z+.5,lambda x,t:skin(x,t)-.66,.24)
            yield slope('rafter',a,b,z,z+.14,lambda x,t:skin(x,t)-.42,.42)
            for i in range(26):
                x = s*(.9+i*.2)
                role = 'lacquer' if i==25 or abs(j+.5)>27 else ('reed','straw')[(i+j//6)%2]
                yield slope(role,x-.1,x+.1,z,z+.5,skin,.18)


def members():
    stock = list(hall())
    for i in range(-2,3):
        yield from place(((r,m.copy()) for r,m in stock),20*i,30-3*abs(i),0,1.5-.24*abs(i))
    for s in (-1,1):
        for j in range(2):
            yield from place(((r,m.copy()) for r,m in stock),35*s,-5-17*j,2+s,1.1-.2*j)
    # Processional stair to the raised bier pavilion in the central clearing.
    yield from place(crib(),0,-10,1)
    for j in range(60):
        yield 'board',block(-9,9,3.6,3.8,-15+j/6,-15+(j+1)/6)
    for i in range(19):
        yield 'tread',block(-3,3,3.6-i*.2,3.8-i*.2,-15.3-i*.3,-15-i*.3)
    for x in (-8,8):
        for z in (-14,-6):
            yield 'post',block(x-.24,x+.24,3.8,9,z-.24,z+.24)
        yield 'tie',block(x-.3,x+.3,9,9.4,-16,-4)
    for i in range(80):
        z = -16+.15*i
        for a,b in [(-10,-8),(-8,0),(0,8),(8,10)]:
            yield slope('lacquer' if i%8 else 'ochre',a,b,z,z+.15,lambda x,t:13.4-abs(x)*.5,.21)
