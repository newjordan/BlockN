"""Imagined Māori-inspired waka gathering. Invented tōtara joints, abstract relief; Y up."""
import numpy as np
from .kigumi import block
from .woolhall import cut_stock
from .garan import slope
from .hakama_shoro import rod


def crown(w=.11):
    """Drop opposing flared heke heads into open seats, drive two longitudinal pins."""
    if not .06 <= w <= .18:
        raise ValueError('peg radius')
    x = [.25,.625-w,.625+w,1.]
    y = [19,19.5-w,19.5+w,20]
    z = [-.8,-.3,.3,.8]

    def flare(m):
        a,b,c = m.vertices.T
        mask = (abs(c)==.3) & (abs(a)<1)
        c[mask] *= 1+.6*(1-abs(a[mask]))
        b[:] -= .65*np.maximum(abs(a)-1,0)
        return m

    yield 'saddle',flare(cut_stock([-v for v in reversed(x)]+x,[18,*y],z,
        lambda i,j,k: j==0 or i==3 or (k!=1 and not (i in (1,5) and j==2))))
    for s in (-1,1):
        m = cut_stock([*x,17],y,z[1:3],lambda i,j,k:(i,j)!=(1,1))
        yield 'heke',flare(m).apply_scale([s,1,s])
        yield 'peg',block(s*.625-w,s*.625+w,19.5-w,19.5+w,-1,1)


def hall():
    for j in range(19):
        z = 3*j-6
        for role,m in crown():
            yield role,m.apply_translation([0,0,z])
        if j%3==0:
            yield 'heart',block(-.64,.64,0,18,z-.55,z+.55)
            for k in range(24):
                y = k*.72+.4
                for s in (-1,1):
                    yield 'inlay',rod((0,y,z-.56),(.57*s,y+.39,z-.56),.09)
        if j<18:
            yield 'spine',block(-1,1,18,20,z+.8,z+2.2)
        for s in (-1,1):
            yield 'post',block(15*s-.35,15*s+.35,0,9.45,z-.36,z+.36)
            yield 'knee',rod((15*s,5,z),(11*s,12.5,z),.25)
            for k in range(23):
                a = 1+.68*k
                yield slope('inlay' if k%2 else 'red',*sorted((s*a,s*(a+.45))),z-.31,z+.31,
                            lambda x,z:18.94-.65*(abs(x)-1),.06)
            if j<18:
                yield 'plate',block(15*s-.4,15*s+.4,9.45,9.9,z,z+3)
                if j>=3:
                    for k in range(18):
                        u = z+k/6
                        yield 'reed' if k%3 else 'dark',block(s*15-.1,s*15+.1,0,9.45,u,u+1/6)
                    for k in range(11):
                        y = .8*k+.3
                        for t in (-1,1):
                            yield 'red' if k%2 else 'inlay',rod((14.84*s,y,z+1.5),(14.84*s,y+.52,z+1.5+t*1.2),.08)
    for j in range(144):
        z = j*.4-7.8
        yield 'cap',block(-1,1,20,20.43,z,z+.4)
        for s in (-1,1):
            for k in range(40):
                a = 1+.4*k
                yield slope('red' if k in (0,39) or j in (0,143) else 'thatch',
                            *sorted((a*s,(a+.4)*s)),z,z+.4,lambda x,z:20-.65*(abs(x)-1),.32)
            for k in range(15):
                yield 'board',block(*sorted((k*s,(k+1)*s)),-.32,0,z,z+.4)
    for z in (3,48):
        for i in range(-37,37):
            x = (i+.5)*.4
            yield 'red' if i%4==0 else 'reed',block(x-.2,x+.2,6 if z==3 and -6<x<-2 else 0,
                                                    18-.65*max(0,abs(x)-1),z-.16,z+.16)
    for s in (-1,1):
        yield 'barge',rod((0,20.6,-7.9),(17*s,10,-7.9),.62)
        for i in range(32):
            a = i*.51+.45
            for k in range(12):
                def curl(t):
                    r = .43-.029*t
                    return (s*(a+r*np.cos(t*.69)),20.6-.624*a+r*np.sin(t*.69),-8.51)
                yield 'inlay',rod(curl(k),curl(k+1),.056)
    for i in range(10):
        yield 'tread',block(-13,13,-2,-.2*i,-8.25-.45*i,-7.8-.45*i)


def waka():
    """Continuous swept strakes, with rise and narrowing towards both stems."""
    def bend(m):
        x,y,z = m.vertices.T
        x[:] *= 1-.91*(z/15)**4
        y[:] += 2*(z/15)**6
        return m
    for j in range(60):
        z = j*.5-15
        yield 'keel',bend(block(-.46,.46,-.15,0,z,z+.5))
        for s in (-1,1):
            for k in range(8):
                m = block(.36,.46,k*.16,(k+1)*.16,z,z+.5)
                m.vertices[:,0] += .73*m.vertices[:,1]
                yield ('red' if k==7 else 'dark' if k==6 else 'hull'),bend(m).apply_scale([s,1,1])
    for j in range(-11,12):
        a = 1-.91*(j/15)**4
        y = 2*(j/15)**6
        yield 'seat',block(-a,a,y+.8,y+.93,j-.14,j+.14)
        for s in (-1,1):
            yield 'paddle',rod((.75*s,y+1,j),(2.3*s,y+.25,j+.35),.056)
    for s in (-1,1):
        for j in range(15):
            def tip(i):
                return (0,3+i*.36, s*(14.85+.012*i*i))
            yield 'red',rod(tip(j),tip(j+1),.22)
            yield 'inlay',rod(tip(j),(0,3.5+j*.36,s*(14.15+.012*j*j)),.082)


def members():
    yield from hall()
    yield 'water',block(-28,28,-2.4,-1.7,-49,-12.3)
    for i in range(-3,4):
        for role,m in waka():
            yield role,m.apply_translation([7*i,-2,-31+abs(i)])
