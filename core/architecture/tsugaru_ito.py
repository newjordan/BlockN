"""Tsugaru three-string concert court. Imagined architectural instruments; Y up, m."""
from math import pi, sin, cos
from .woolhall import cut_stock
from .kigumi import block, sori, wedged_bent, tokyo
from .garan import place


def bridge(stop=0):
    """Paired sliding tails in one soundboard, cross-bored at three stations."""
    if stop not in (-1,0,1):
        raise ValueError('no locking bore')
    xs = [-1.4,-.94,-.66,.66,.94,1.4]
    ys = [0,.16,.24,.32,.48,.84]
    for moving in (False,True):
        if moving:
            zs = [-.22,-.04,.04,.22]
            def keep(i,j,k):
                return j==4 or (i in (1,3) and j>0 and not (j==2 and k==1))
        else:
            zs = [-1.5,-.84,-.76,-.04,.04,.76,.84,1.5]
            def keep(i,j,k):
                return j==0 or (i not in (1,3) and not (j==2 and k%2))
        m = cut_stock(xs,ys if moving else ys[:-1],zs,keep)
        x,y,z = m.vertices.T
        for c in (-.8,.8):
            edge = (abs(x-c)<.15)&(y>=.16)&(y<=.48)
            x[edge] += (x[edge]-c)*(.48-y[edge])*1.5
        if moving:
            z += stop*.8
        yield 'koma' if moving else 'table',m
    yield 'pin',block(-1.64,1.64,.24,.32,.8*stop-.04,.8*stop+.04)


def instrument(stop):
    for role,m in bridge(stop):
        yield role,m.apply_translation([0,3,0])
    for s in (-1,1):
        yield 'rim',block(*sorted([1.22*s,1.4*s]),2,3,-1.5,1.5)
        yield 'end',block(-1.22,1.22,2,3,*sorted([1.32*s,1.5*s]))
    yield "prop",block(-.38,.38,2,3,9.3,9.8)
    yield 'neck',block(-.56,.56,3,3.48,1.5,10)
    for a,b,h in [(-1.5,-1.3,3.58),(9.8,10,4.12)]:
        yield 'nut',block(-.56,.56,3.48,h,a,b)
    for x in (-.36,0,.36):
        for a,b,h,k in [(-1.3,.8*stop-.22,3.58,3.84),(.8*stop-.22,.8*stop+.22,3.84,3.84),(.8*stop+.22,9.8,3.84,4.12)]:
            m = block(x-.026,x+.026,h,h+.052,a,b)
            m.vertices[:,1] += (m.vertices[:,2]-a)*(k-h)/(b-a)
            yield 'ito',m


def arc(r,R,i,z,Z):
    m = block(r,R,0,1,z,Z)
    for j in (0,1):
        a = pi*(i+j)/96
        mask = m.vertices[:,1]==j
        radius = m.vertices[mask,0]
        m.vertices[mask,0] = radius*cos(a)
        m.vertices[mask,1] = 6+radius*sin(a)
    return m


def shell(n):
    r,z = 39-3*n,6*n-18
    for i in range(96):
        for j in range(16):
            yield 'kawara',arc(r,r+.18,i,z+.375*j,z+.375*(j+1))
            yield 'cedar' if i%4 else 'gold',arc(r-.72,r-.6,i,z+.375*j,z+.375*(j+1))
        for d in (0,2.8,5.6):
            yield 'rib',arc(r-.6,r,i,z+d,z+d+.4)
        yield 'vermilion',arc(r-1.15,r-.72,i,z,z+.4)
        if n:
            yield 'screen' if i%2 else 'gold',arc(r+.18,r+2.28,i,z,z+.2)
    for s in (-1,1):
        x = s*(r-.35)
        yield 'plate',block(x-.85,x+.85,5.5,6,z,z+6)
        for d in (.4,3,5.6):
            yield 'ishi',block(x-.62,x+.62,0,.5,z+d-.62,z+d+.62)
            yield 'post',block(x-.38,x+.38,.5,5.5,z+d-.38,z+d+.38)


def wing():
    yield 'ishi',block(-7,7,0,1,-45,45)
    for j in range(-44,45,4):
        yield from wedged_bent(6,j,1,13)
        for s in (-1,1):
            yield from tokyo(s*6,13,j,1 if j>=0 else -1)
    for s in (-1,1):
        x = s*6
        yield 'plate',block(x-.24,x+.24,13.64,14,-45,45)
    yield from sori(9,47,8.95,7,14,15)
    yield 'ridge',block(-.2,.2,21,21.6,-38.05,38.05)


def members():
    yield 'ishi',block(-66,66,-1,0,-64,42)
    for s in (-1,1):
        yield from place(wing(),s*54,-11)
    for n in range(9):
        yield from shell(n)
    yield 'ishi',block(-27,27,0,1.8,-12,6)
    for j in range(180):
        yield 'board',block(-27+.3*j,-26.7+.3*j,1.8,2,-12,6)
    for j in range(-5,6):
        yield from place(instrument(j%3-1),4.5*j,-7)
    for j in range(10):
        yield 'tread',block(-5,5,0,2-.2*j,-12.4-.4*j,-12-.4*j)
    for j in range(42):
        h,z = .28*(j+1),-19-j
        for k in range(-4,4):
            x = k*10+1
            yield 'tier',block(x,x+8,0,h,z,z+1)
            for i in range(10):
                a = x+.8*i
                yield 'bench',block(a,a+.77,h+.37,h+.46,z+.26,z+.72)
                for d in (.12,.65):
                    yield 'foot',block(a+d-.04,a+d+.04,h,h+.37,z+.3,z+.68)
                yield 'back',block(a,a+.77,h+.46,h+.93,z+.26,z+.34)
        for k in range(-3,4):
            for d in (0,1):
                yield 'tread',block(k*10-1,k*10+1,0,h-.14*d,z+.5*d,z+.5*d+.5)
