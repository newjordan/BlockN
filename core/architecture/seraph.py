"""Seraph: a double organ over the transverse procession to the choir."""
from math import pi
import numpy as np
from .cathedral import pointed_arc
from .galilee import WEST, barrel
from .stone_routes import blocked

X = 32


def organ(c):
    z = c.cross

    def stone(part,x,v,y,w,d,h,role='transept'):
        c.ashlar(role,(X+x,c.b+y+h/2,z+v),(w,h,d),seraph=part)

    def bay(x,v,y,w,h,turn=False,glass=False):
        c.window('clerestory_frame' if glass else 'nave_arcade',X+x,c.b+y,z+v,
                 w,h,.5,pi/2 if turn else 0,glazed=glass)

    stone('court',0,-2,-c.b,28,26,c.b,'foundation')
    edge = c.w*.51-X
    stone('link',(edge-14)/2,0,-c.b,-14-edge,5,c.b,'foundation')
    stone('loft',0,4,5.6,12,12,.4,'floor')
    stone('rail',0,-1.85,6,12,.3,1,'sill')
    # Three parallel arcades beneath the soundboard, with a clear cross aisle.
    for v in (-2,2,6,10,-14):
        for x in (-4,0,4):
            bay(x,v,0,4,5.6,glass=v==10)
        if v in (-14,10):
            stone('lintel',0,v,5.6,12,.5,.4,'sill')
            c.rose_wall(X,c.b+6,z+v,12,10)
            c.plate('facade_gable',[(-6,0),(6,0),(0,9.3)],.5,X,c.b+16,z+v)
    barrel(c,X,z-14-WEST,24,c.b+16,6,7.6)
    for v in (-10,-2,6):
        for s in (-1,1):
            pts = [(X+x,c.b+16+y,z+v+s*x*4/5.45) for x,y in pointed_arc(5.45,7.04,11)]
            c.rib('ridge',pts,.21,seraph=('diagonal',v,s))
        stone('boss',0,v,22.62,.7,.7,.58,'vault_boss')

    for s in (-1,1):
        for v in range(-12,10,4):
            bay(s*6,v,0,4,5.6,True)
            stone('string',s*6,v,5.6,.5,4,.4,'sill')
            bay(s*6,v,6,4,5,True,v<0)
            bay(s*6,v,11,4,5,True,True)
        for v in range(-14,11,4):
            stone('respond',s*5.65,v,6 if v>=-2 else 0,.58,.65,10 if v>=-2 else 16,'pier_shaft')
            c.profiled_prism('pinnacle',X+s*6,c.b+16,z+v,.85,.85,4)
        # Landing spans the entrance rather than plugging it with solid fill.
        stone(('landing',s),9*s,.5,5.6,6,3,.4,'floor')
        bay(12*s,0,0,4,5.6,True)
        stone('guard',12*s,.5,6,.32,3,1,'sill')
        for j in range(30):
            v = -9.85+.3*j
            stone(('rise',s,j),9*s,v,0,3,.3,(j+1)/5,'approach_step')
            for x in (7.62,10.38):
                stone('cheek',x*s,v,(j+1)/5,.24,.3,.92,'sill')
        for x in (6.75,11.25):
            stone('return',x*s,-.85,6,1.5,.3,1,'sill')
        stone(('pump',s),9*s,6,5.6,6,8,.4,'floor')
        for v in (2,10):
            bay(9*s,v,0,6,5.6)
            bay(9*s,v,6,6,5,glass=v==10)
        for v in (4,8):
            bay(12*s,v,0,4,5.6,True)
            bay(12*s,v,6,4,5,True,True)
        barrel(c,X+9*s,z+2-WEST,8,c.b+11,3,3.6)
        # Each folded wedge breathes into a common elevated wind trunk.
        stone(('wind',s),6.94*s,5,8.6,.4,5,.42,'pier_capital')
        stone("valve",4.65*s,3.75,7.35,.4,.3,1.67,"pier_capital")
        stone('feed',5.7*s,4,8.6,2.5,.42,.42,'pier_capital')
        for v in (4,7.4):
            stone('plinth',9.3*s,v,6,3.8,2.2,.55,'transept')
            for j in range(5):
                h = .35*j
                c.plate('sill', [(-1.9,h*.18),(1.9,h),(1.9,h+.15),(-1.9,h*.18+.15)],
                        2.1, X+9.3*s,c.b+6.55,z+v,0 if s==1 else pi,seraph=('fold',s,v,j))
            stone('duct',7.48*s,v,6.55,.34,.38,2.2,'pier_capital')
            stone('joint',7.2*s,v,8.6,.56,.38,.4,'pier_capital')
        stone(('chest',s),3.25*s,2.5,6,4.3,2.8,1.35,'transept')
        for k in range(3):
            for i in range(13):
                x = s*(1.45+.30*i)
                v = 1.45+.82*k
                h = (3+abs(i-6)*.65+1.65*k)
                for part,y,r,length,role in [('foot',7.35,.085,.6,'ridge'),('mouth',7.95,.145,.2,'vault_boss'),
                                             ('pipe',8.15,.125,h,'pier_capital'),('lip',8.15+h,.145,.14,'vault_boss')]:
                    c.stack_member(role,X+x,c.b+y,z+v,2*r,2*r,length,'CYLINDER',sections=10,seraph=(part,s,k,i))


def route():
    for x in np.arange(-16,13.1,.25):
        yield x,0,0
    for v in np.arange(-14,9.1,.25):
        yield 0,v,0
    for v in np.arange(-1,9.1,.25):
        yield 0,v,6
    for s in (-1,1):
        for v in np.arange(-11,0,.25):
            yield 13*s,v,0
        for x in np.arange(0,13,.25):
            yield x*s,-11,0
        for v in np.arange(-11,-10,.25):
            yield 9*s,v,0
        for j in range(30):
            yield 9*s,-9.85+.3*j,(j+1)/5
        for x in np.arange(0,9.1,.25):
            yield x*s,0,6
        for v in np.arange(-1,2.6,.25):
            yield 9*s,v,6
        for x in np.arange(0,9.1,.25):
            if x <= 7:
                yield x*s,4.6,6
            if x >= 7:
                yield x*s,5.7,6
        for v in np.arange(4.6,5.7,.2):
            yield 7*s,v,6


def faults(tri,cross):
    yield from blocked(tri[tri[:,:,0].max(1)>15.9]-[X,.45,cross],route())
