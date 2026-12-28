"""Ume offering over water. Imaginary Dazaifu festival court, metres Y up."""
from math import sin, cos, tau
import numpy as np
from .bonsho import rod
from .kigumi import block, mitesaki
from .negoro import radial
from .tahoto import tower
from .woolhall import cut_stock
from .yumedono import drum


TURN = tau/5


def blade():
    """Under the preceding arm, over the following one. Cut to its flank planes."""
    m = cut_stock([-7.6,-5,-4,4,5,5.9],[11,11.5,12],[5.6,6.4],
                  lambda i,j,k: (i,j) not in ((1,1),(3,0)))
    x,_,z = m.vertices.T
    mask = abs(x)<=5
    x[mask] = np.sign(x[mask])*(6+.8*(abs(x[mask])-4.5)-cos(TURN)*z[mask])/sin(TURN)
    yield 'blade',m


def bent():
    yield from blade()
    yield 'ishi',block(-7.2,-6,-1.6,-.5,5.4,6.6)
    yield 'pile',block(-7,-6.2,-.5,0,5.6,6.4)
    yield 'scarlet',block(-7,-6.2,0,9.2,5.6,6.4)
    yield from mitesaki(-6.6,9.2,6,1)
    yield 'brace',rod((-6.6,7,6),(-3,11,6),.21)
    yield 'queen',rod((0,12,6),(0,13.5,6),.27)
    yield 'strut',rod((0,12,6),(0,17.6,.4),.19)
    for x in (-3,-1,1,3):
        yield 'cord',block(x-.03,x+.03,9.5,11,5.97,6.03)
        for j in range(9):
            r = .39-.011*(j-4)**2
            yield 'gold' if j in (0,8) else 'paper',drum(r,8.15+.15*j,8.3+.15*j).apply_translation([x,0,6])


def edge(t):
    return 11.2+1.7*np.cos(t)-2.2*np.exp(-24*(1-np.cos(t)))


def height(t,r):
    return 12+6*(1-r/12)**2+.85*(r/12)**4*(1+np.cos(5*t))


def sector(i,a,b,h,depth,roof=False):
    m = block(i,i+1,0,depth,a,b)
    x,y,z = m.vertices.T
    t = x*tau/150
    r = .55+(edge(t)+roof-.55)*z
    x[:] = r*np.sin(t)
    z[:] = r*np.cos(t)
    y[:] += h+(height(t,r) if roof else 0)
    return m


def pavilion():
    yield from radial(bent,5)
    yield 'gold',drum(.55,-.35,0)
    yield 'gilt',drum(.56,17.35,19)
    yield 'spire',drum(.13,19,22)
    for j in range(7):
        yield 'gold',drum(.72-.08*j,19+j*.36,19.14+j*.36)
    for i in range(150):
        for j in range(10):
            yield 'board' if j!=8 else 'gold',sector(i,j/10,(j+1)/10,-.35,.35)
        if abs(i-74.5)>8:
            yield 'scarlet',sector(i,.968,.99,1.18,.16)
            if i%3==0:
                t = tau*i/150
                yield 'scarlet',drum(.085,0,1.4).apply_translation([.98*edge(t)*sin(t),0,.98*edge(t)*cos(t)])
        for j in range(56):
            role = 'ridge' if i%30==0 else 'kawara'
            yield role,sector(i,j/56,(j+1)/56,.29,.32 if role=='ridge' else .13,True)
        if i%2==0:
            for j in range(8):
                yield 'taruki',sector(i,j/8,(j+1)/8,0,.29,True)
        yield 'fascia',sector(i,.985,1,-.23,.23,True)


def avenue():
    for r,m in pavilion():
        yield r,m.apply_translation([0,0,29])
    for j in range(52):
        z = 7+j*.25
        yield 'board',block(-2,2,-.3,0,z,z+.25)
        for s in (-1,1):
            x = s*1.85
            if j%4==0:
                yield 'scarlet',block(x-.09,x+.09,0,1.24,z,z+.16)
            if j%12==0:
                yield 'pile',block(x-.16,x+.16,-1.6,-.3,z,z+.32)
    for s in (-1,1):
        yield 'scarlet',block(s*1.85-.1,s*1.85+.1,1.24,1.4,7,20)


def members():
    yield 'pond',block(-54,54,-2,-1,-54,54)
    yield 'ishi',drum(10,-1.6,0)
    yield from tower()
    yield from radial(avenue,5)
