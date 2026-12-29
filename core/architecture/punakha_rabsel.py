"""Rabsel terraces: imagined nine-storey Bhutanese river dzong. Y up, metres."""
import numpy as np
from .woolhall import block, cut_stock
from .garan import place
from .dzong import tower


RADII = (18,14,10)
LIFTS = ('root','slide','snout')


def bracket(flare=.05):
    """End-fed pine dovetails; cross-drill each buried tongue for a square drift."""
    if not .02 <= flare <= .09:
        raise ValueError('tail flare')
    for i,role in enumerate(LIFTS):
        h = .4*i
        ys = [h+t for t in (0,.04,.12,.16,.4,.44,.52,.56)]
        # Upper groove opens through the nose; tongue stops at the shorter nose.
        def keep(x,y,z):
            if y<3:
                return not i or (x!=1 and not (y==1 and z==1))
            return y==3 or (i<2 and x==1 and not (y==5 and z==1))
        m = cut_stock([-.32,-.11,.11,.32],ys,[-1.1-.6*i,.32,.52,1.6],keep)
        x,y,_ = m.vertices.T
        edge = np.isclose(abs(x),.11)
        d = y[edge]-h
        x[edge] *= 1+flare*np.where(d<.3,d,d-.4)/(.16*.11)
        yield role,m
    for h in (.4,.8):
        yield 'drift',block(-.41,.41,h+.04,h+.12,.32,.52)


def trefoil():
    """Three scallops cut into a continuous head, gold reveal on the outside."""
    xs = np.linspace(-.72,.72,37)
    for role,z,t in [('lacquer',-2.17,.17),('gold',-2.21,.04)]:
        m = cut_stock(xs,[0,1],[z,z+t],lambda *_: True)
        x,y,_ = m.vertices.T
        center = abs(x)<=.32
        u = np.where(center,x/.32,(abs(x)-.52)/.2)
        curve = 3.25+np.where(center,.78,.36)*np.sqrt(np.maximum(0,1-u*u))
        y[:] = curve+y*(4.18-curve if role=='lacquer' else .075)
        yield role,m


def gallery():
    for x in (-1,1):
        yield from place(bracket(),x,0)
    for j in range(19):
        yield 'deck',block(-2,2,1.2,1.4,-2.2+j*.2,-2+j*.2)
    yield 'lacquer',block(-2,2,1.4,2.06,-2.17,-2)
    for x in (-.84,.84):
        yield from place(trefoil(),x,0)
        for j in range(-3,4):
            u = x+.19*j
            yield 'jade',block(u-.03,u+.03,2.06,3.75,-2,-1.94)
            yield 'gold',block(u-.06,u+.06,1.56,1.88,-2.21,-2.17)
    for a,b in [(-2,-1.56),(-.12,.12),(1.56,2)]:
        yield 'jamb',block(a,b,2.06,4.18,-2.17,-2)
    for h in (2.06,3.14):
        yield 'gold',block(-2,2,h,h+.08,-2.23,-2.17)
    yield 'lacquer',block(-2,2,4.18,4.5,-2.35,0)
    yield 'plaster',block(-2,2,4.5,5,0,.5)


def bays(a,n):
    for x in range(2-a,a,4):
        if n%3==2 or (n%3==1 and abs(x)<=4):
            yield from place(gallery(),x,-a)
        else:
            for l,r,b,t in [(-2,-.36,0,5),(.36,2,0,5),(-.36,.36,0,2.4),(-.36,.36,3.8,5)]:
                yield 'plaster',block(x+l,x+r,b,t,-a,-a+.5)
            yield 'lacquer',block(x-.56,x+.56,2.24,2.4,-a-.22,-a)
            yield 'deck',block(x-2,x+2,1.2,1.4,-a+.5,-a+1.6)


def face(a,n):
    for role,m in bays(a,n):
        if role in ('deck','plaster'):
            x,_,z = m.vertices.T
            edge = np.isclose(abs(x),a) & (z>-a)
            x[edge] = -np.sign(x[edge])*z[edge]
        yield role,m


def utse():
    yield 'ishi',block(-19,19,-2,0,-19,19)
    for n in range(9):
        a = RADII[n//3]
        r = a-1.6
        y = n*5
        for turn in range(4):
            for role,m in place(face(a,n),0,0,turn):
                yield role,m.apply_translation((0,y,0))
        for i in range(5*a-8):
            yield 'board',block(-r+.4*i,-r+.4*(i+1),y+1.2,y+1.4,-r,r)
        for x in range(2-a,a,4):
            yield 'tie',block(x-.32,x+.32,y+.6,y+1.2,-r,r)
            yield 'beam',block(-r,r,y,y+.6,x-.32,x+.32)
            for z in range(2-a,a,4):
                yield 'mast',block(x-.3,x+.3,y+1.4,y+4.46,z-.3,z+.3)
                for j,w in enumerate((.4,.68,.96)):
                    yield ('gold' if j==1 else 'lacquer'),block(x-w,x+w,y+4.46+.18*j,y+4.64+.18*j,z-.32,z+.32)
    yield 'board',block(-10,10,45,45.2,-10,10)
    for role,m in tower(10,10,0):
        if role!='ishi':
            yield role,m.apply_translation((0,45.2,0))


def members():
    yield 'river',block(-80,80,-5,-4,-60,60)
    yield 'approach',block(-57,57,-4,-2,-34,34)
    yield from utse()
    for s in (-1,1):
        yield from place(tower(8,28,3),46*s,0)
        yield from place(tower(12,6,2),24*s,-26)
    yield from place(tower(32,4,2),0,28)
