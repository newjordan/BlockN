"""Gion brocade towers. Imagined festival drawlooms, metres, Y up."""
import numpy as np
from .akita import rod
from .garan import place
from .kigumi import block
from .nagahama import roof, SIGNS
from .woolhall import cut_stock, brace


def taper(m):
    x,y,z = m.vertices.T
    edge = np.isclose(abs(x),5.7)
    x[edge] += np.sign(x[edge])*.12*(y[edge]-7)
    return m


def bridge():
    """Shouldered crosshead; vertical tusks bear on the outer post faces."""
    ys = [6.4,6.7,7.3,7.6]
    zs = [-.4,-.24,-.12,.12,.24,.4]
    yield 'head',taper(cut_stock([-6,-5.7,-5.4,-4.6,4.6,5.4,5.7,6],ys,zs,
        lambda i,j,k: i==3 or j==1 and 1<=k<=3 and not (i in (1,5) and k==2)))
    for s in SIGNS:
        yield 'jamb',cut_stock([5*s-.4,5*s+.4],[0,6.7,7.3,8],zs,
                               lambda i,j,k: j!=1 or k in (0,4))
        yield 'kusabi',taper(cut_stock(sorted((5.4*s,5.7*s)),[6.1,6.7,7.3,7.9],zs[2:4],lambda *p: True))


def loom(pick):
    yield from bridge()
    for s in SIGNS:

        yield 'drum',rod((-5,2,4*s),(5,2,4*s),.51)
        for t in SIGNS:
            yield 'sill',block(5*t-.4,5*t+.4,0,.55,*sorted((.4*s,4.8*s)))
            yield 'stand',block(5*t-.32,5*t+.32,.55,2.6,4*s-.33,4*s+.33)
            yield 'stay',rod((5*t,.55,3*s),(5*t,5,.3*s),.14)
    for i in range(41):
        x = (i-20)*.2
        h = 2.51+(.65 if (i+pick)%4<2 else -.65)
        yield 'draw',block(x-.018,x+.018,h+.28,6.4,-.018,.018)
        yield 'eye',cut_stock([x-.08,x-.045,x+.045,x+.08],[h-.28,h-.065,h+.065,h+.28],[-.05,.05],
                              lambda a,b,c: (a,b)!=(1,1))
        for s in SIGNS:
            m = block(x-.03,x+.03,h-.02,h+.02,*sorted((0,4*s)))
            m.vertices[:,1] += abs(m.vertices[:,2])*(2.51-h)/4
            yield ('silk','gold','red')[i%3],m
    yield 'shuttle',rod((-3,2.51,-1),(3,2.51,-1),.13)


def banner(seed):
    for j in range(26):
        for i in range(10):
            x = (i-5)*.42
            d = abs(i-4.5)+abs((j+seed)%12-6)
            color = ('gold','silk','jade','jade','ink','gold','red','red','ink','silk','gold')[int(d)]
            yield color,block(x,x+.42,2+j*.24,2.24+j*.24,-10.1,-10)
    yield 'gold',block(-2.3,2.3,8.24,8.4,-10.2,-9)
    for i in range(21):
        x = (i-10)*.2
        yield 'gold',block(x-.045,x+.045,1.5,2,-10.1,-10)


def facade(level,w):
    yield 'nuki',block(-9,9,8.4,9,-9.3,-8.7)
    yield 'red',block(-10,10,1,1.2,-10,-9.8)
    for i in range(50):
        x = (i-24.5)*.4
        yield 'red',block(x-.055,x+.055,0,1,-10,-9.84)
        if abs(x)>2.5:
            yield 'renji',block(x-.046,x+.046,1,8.4,-9.1,-8.95)
    yield from banner(level)
    for x in range(-9,9,3):
        yield 'pillar',block(x-.31,x+.31,0,9.5,-9.31,-8.69)
        for j in range(3):
            b = .48+j*.26
            yield 'red' if j!=1 else 'gold',block(x-b,x+b,8.75+.25*j,9+.25*j,-9-b,-9+b)
        yield 'knee',brace(x,6.5,-9,1.65,1.9)
    for j in range(7):
        for i in range(32):
            m = block(j/7,(j+1)/7,0,.18,i/16-1,(i+1)/16-1)
            r,y,u = m.vertices.T
            y += 9.6-1.7*r+.48*r*r+.88*u**8
            r[:] = 9.4+(w-9.4)*r
            u *= r
            yield from place([('kawara',m)],0,0,3)


def floor(level):
    for x in range(-9,10,3):
        yield 'beam',block(x-.22,x+.22,-.5,-.2,-10,10)
    for i in range(-25,25):
        yield 'board',block(-10,10,-.2,0,i*.4,i*.4+.4)
    for q in range(4):
        yield from place(facade(level,14-level*.55),0,0,q)
    yield from loom(level)


def tower(n):
    for q in range(4):
        for x in range(-9,9,3):
            yield from place([('ishi',block(x-.62,x+.62,0,.85,-9.62,-8.38))],0,0,q)
    for j in range(n):
        for role,m in floor(j):
            yield role,m.apply_translation([0,1.35+10*j,0])
    h = 1.35+10*n
    for z in range(-9,10,3):
        yield 'beam',block(-10,10,h-.5,h+.1,z-.26,z+.26)
        for x in range(-9,10,3):
            y = h+.7+6*(1-abs(x)/12)**1.55
            yield 'strut',block(x-.15,x+.15,h+.1,y-.2,z-.15,z+.15)
        yield 'purlin',block(z-.15,z+.15,h+.5+6*(1-abs(z)/12)**1.55,h+.7+6*(1-abs(z)/12)**1.55,-12,12)
    yield from roof(12,13,h+1,6,18,44)


def members():
    for x,z,n in [(0,0,6),(-34,-26,3),(34,-26,3),(-34,26,4),(34,26,4)]:
        yield from place(tower(n),x,z)
