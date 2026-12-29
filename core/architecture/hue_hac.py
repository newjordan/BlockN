"""Huế Hạc — speculative royal water theatre, a flock of dancing cranes. Y up."""
import numpy as np
from .akita import rod
from .chichibu import roundwood
from .garan import place
from .kigumi import block, sori
from .woolhall import cut_stock


def swivel():
    """Square teak boss bored for a fixed pintle. Twin laminated bamboo spars
    lap its sides, locked across the whole sandwich by two tapered drifts."""
    boss = roundwood(.5,.6,0,0,0,.155)
    v = boss.vertices
    outer = np.hypot(v[:,0],v[:,2])>.3
    denom = np.maximum(abs(v[outer,0]),abs(v[outer,2]))
    v[outer,0] *= .36/denom
    v[outer,2] *= .72/denom
    yield 'boss',boss
    def taper(m):
        x,y,z = m.vertices.T
        mask = np.isclose(abs(y-.3),.09)
        y[mask] += (y[mask]-.3)*x[mask]*.4
        return m
    def eye(x0,x1,z0,z1,holes):
        zs = [z0,*[z+d for z in holes for d in (-.08,.08)],z1]
        return taper(cut_stock([x0,x1],[0,.21,.39,.6],zs,lambda i,j,k:j!=1 or k%2==0))
    for s in (-1,1):
        yield 'lug',eye(-.36,.36,*sorted([.72*s,1.18*s]),[.95*s])
        yield 'spar',eye(*sorted([.36*s,.52*s]),-7,4,[-.95,.95])
        yield 'drift',taper(block(-.67,.67,.21,.39,.95*s-.08,.95*s+.08))


def crane():
    yield from swivel()
    yield 'grip',block(-.36,.36,.12,.48,3.6,4)
    yield 'heel',block(-.36,.36,0,.6,-7,-6.3)
    yield 'stem',roundwood(.13,1,0,.6,-6.65)
    yield 'body',rod((0,1.6,-6),(0,2,-7.2),.36)
    yield 'neck',rod((0,2,-7.2),(0,3.35,-7.46),.13)
    yield 'head',roundwood(.24,.34,0,3.3,-7.46)
    yield 'red',roundwood(.18,.08,0,3.64,-7.46)
    yield 'beak',rod((0,3.46,-7.68),(0,3.38,-8.28),.064)
    for s in (-1,1):
        yield 'ink',rod((.2*s,3.51,-7.54),(.25*s,3.51,-7.54),.043)
        for i in range(10):
            z = -7.08+.104*i
            tip = (s*(1.24-.054*i),2.85-.04*i,z+.48)
            yield 'wing',rod((0,1.98-.03*i,z),tip,.08)
            yield 'ink',rod(tip,(tip[0]+s*.18,tip[1]+.22,tip[2]+.3),.078)
    yield 'pintle',roundwood(.15,.94,0,-.3,0)
    yield 'cap',roundwood(.28,.1,0,.64,0)
    yield 'bed',roundwood(.55,.3,0,-.3,0,.155)
    yield 'stump',roundwood(.39,1.7,0,-2,0)


def pavilion():
    for n in range(3):
        a,b,y = 35-5*n,17-5*n,11+6*n
        run = 5 if n<2 else 6.8
        bents = range(-30,31,4) if not n else np.linspace(2-a,a-2,12-n).round()
        for side in (-1,1):
            z = (b-2)*side
            for x in bents:
                yield 'pillar',roundwood(.32,y-(-2 if not n else y-3),x,-2 if not n else y-3,z)
                yield 'gold',roundwood(.41,.22,x,y-1.1,z,.32)
                yield 'blade',rod((x,y-1,z),(x,y+1.65,side*(b-run*.74)),.24)
                yield 'blade',rod((x,y+1.65,side*(b-run*.74)),(x,y+3.55,(b-run)*side),.24)
                yield 'lamp',roundwood(.37,1.32,x,y-2.32,z+side)
                yield 'hanger',roundwood(.045,.82,x,y-1,z+side)
            yield 'lintel',block(-a+1,a-1,y-.66,y-.18,z-.26,z+.26)
            yield 'plate',block(-a+1,a-1,y-.45,y-.18,z+side-.18,z+side+.18)
            for x in bents:
                yield 'arm',block(x-.19,x+.19,y-.91,y-.66,*sorted([z-side,z+1.5*side]))
            if n<2:
                c = side*(b-run-2)
                yield 'carrier',block(5-a,a-5,y+2.55,y+3,c-.36,c+.36)
        for x in bents:
            reach = b-run+(2.2 if n<2 else 1)
            yield 'tie',block(x-.18,x+.18,y+2.55,y+3,-reach,reach)
        yield from sori(a,b,run,4,y,rows=17)
        for s in (-1,1):
            yield 'ridge',block(run-a,a-run,y+3.65,y+4.45,s*(b-run)-.23,s*(b-run)+.23)
            for t in (-1,1):
                for j in range(16):
                    def curl(k):
                        u = k/16
                        return s*(a-run+3*u),y+4.2+2*u**3,t*(b-run+.8*u)
                    yield 'gold',rod(curl(j),curl(j+1),.19)


def members():
    yield 'pond',block(-38,38,1.18,1.21,-28,19)
    for x in range(-28,29,4):
        yield from place(crane(),x,-17)
    for z in range(-12,15,4):
        for x in range(-30,31,5):
            yield 'pile',roundwood(.23,3.3,x,-2,z)
        yield 'runner',block(-31,31,1.3,1.64,z-.17,z+.17)
    for j in range(248):
        x = -31+j/4
        yield 'deck',block(x,x+.249,1.64,1.8,-12.5,14.5)
    for x in range(-30,31,4):
        yield 'screenpost',roundwood(.17,6,x,1.8,-12.5)
        if x<30:
            for j in range(25):
                yield 'reed',roundwood(.074,6,x+.08+j*.16,1.8,-12.5)
    yield 'gold',block(-30.3,30.3,7.8,8.1,-12.7,-12.3)
    for j in range(9):
        for z in (1,5,9):
            yield 'bench',block(6*j-26,6*j-22,1.8,2.34,z,z+.58)
    yield from pavilion()
