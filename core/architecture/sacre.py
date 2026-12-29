"""Le Sacre: the king rises through the market to the west tower."""
from math import pi
import numpy as np
from .cathedral import pointed_arc
from .loge import approach, Z
from .stone_routes import blocked

F = 13.45


def extend(c):
    def bed(tag,x,t,y,w,d,h,role='transept'):
        c.ashlar(role,(x,y+h/2,Z+t),(w,h,d),sacre=tag)

    approach(c,bed,1,pinnacles=False)
    bed('dais',26,0,0,12,24,F,'floor')
    # Two antiphonal choirs; the upper galleries have independent return stairs.
    for s in (-1,1):
        for x in (20,26,32):
            for t in (6,12):
                c.stack_member('transept',x,F,Z+s*t,1,1,11,'CYLINDER')
                for y in (18,23.95):
                    bed('abacus',x,s*t,y,1.36,1.36,.5,'pier_capital')
                c.spire(x,24.45,Z+s*t,1.65,9 if t==6 else 5,'pinnacle')
        for x in (23,29):
            for j in range(2):
                y = F+5*j
                c.window('nave_arcade',x,y,Z+s*6,6,4.55,.62,glazed=False)
                c.window('clerestory_frame',x,y,Z+s*12,6,4.55,.62,lights=3)
                bed(('loft',s,j,x),x,s*9,y+4.55,6,6,.45,'floor')
                for k in range(5):
                    q = x-2+.99*k
                    bed('stall',q,s*10.6,y,.91,.68,.48,'pier_capital')
                    bed('back',q,s*11,y,.91,.16,1.55,'ridge')
                    c.arch('rose_tracery',q,y+1.55,Z+s*11,.94,.95,.21,.14,cusped=True)
                    if j:
                        c.arch('rose_tracery',q,y,Z+s*6,1,1.1,.3,.15,cusped=True)
                if j:
                    bed('rail',x,s*6,y+1.1,6,.39,.18,'pier_capital')
        for j in range(25):
            bed(('choir',s,j),32.2+.4*j,s*9,0,.4,3,F+5-.2*j,'floor')
        bed(('turn',s),43,s*7,0,2,7,F,'floor')
        bed(('walk',s),37,s*5,0,10,3,F,'floor')
    # Nine diminishing square hoops stitched by alternating diagonal struts.
    def corner(i,k):
        r = 6-.65*i
        a,b = ((-1,-1),(1,-1),(1,1),(-1,1))[k%4]
        return np.array([26+a*r,24.45+1.55*i,Z+b*r])
    for i in range(9):
        for k in range(4):
            a,b = corner(i,k),corner(i,k+1)
            c.rib('pier_capital',[a,b],.21,hoop=(i,k))
            if i==8:
                continue
            u,v = corner(i+1,k),corner(i+1,k+1)
            c.rib('vault_rib',[a,u],.33,hip=(i,k))
            n = 9-i
            for j in range(n):
                mid = u+(v-u)*(j+.5)/n
                for m in (j,j+1):
                    c.rib('rose_tracery',[a+(b-a)*m/n,mid],.109,lace=(i,k,j,m))
    bed('crown',26,0,36.85,2,2,.55,'vault_boss')
    c.spire(26,37.4,Z,2,8,'pinnacle')
    for x in (20,32):
        c.arch('nave_arcade',x,F,Z,12,11,.94,.68,pi/2)
    # Paired street fronts at the foot of the stair viaduct.
    bed('square',50,0,0,36,30,.45,'floor')
    for s in (-1,1):
        for x in (47,53,59,65):
            c.window('nave_arcade',x,.45,Z+s*10,6,6,.7,glazed=False)
            bed('counter',x,s*12,.45,4,1,1,'pier_capital')
            bed('shop',x,s*14,.45,6,.75,6)
            for d in (-1,1):
                c.tiles('transept_roof',[(0,3),(3*d,0),(3*d,.36),(0,3.36)],6,x,6.45,Z+s*12,pi/2)
    for n in range(4):
        x,y = 32+6*n,F-2*n
        rise = min(4,y-3.3)
        spring = y-2.45-rise
        outer,inner = (pointed_arc(3-r,rise-r,16) for r in (0,.44))
        for t in (-2.25,-.75,.75,2.25):
            for i in range(31):
                a,b = i+int(i>=16),i+2+int(i>=15)
                c.plate('vault_rib',np.vstack((outer[a:b],inner[a:b][::-1])),1.5,
                        x+3,spring,Z+t,royal=(n,t,i))
        for s in (-1,1):
            c.plate('wall_spandrel',np.vstack((outer[:17]*[s,1],[-3*s,rise])),6,x+3,spring,Z)
        bed('abutment',x+6,0,.45,1,6,spring-.45)
        bed(('rest',n),x+1,0,y-2.45,2,6,2.45,'floor')
        for i in range(10):
            bed(('rise',10*n+i),x+2.2+.4*i,0,y-2.45,.4,6,2.25-.2*i,'floor')
    for i in range(24):
        bed(('rise',40+i),56.2+.4*i,0,.45,.4,6,4.8-.2*i,'floor')


def route():
    for x in np.arange(8.5,32,.25):
        yield x,0,F
    for s in (-1,1):
        for t in np.arange(0,9.1,.25):
            yield 29,s*t,F
        for x in np.arange(29,43,.25):
            yield x,s*5,F
        for t in np.arange(5,9,.25):
            yield 43,s*t,F
        for x in np.arange(42.25,43.1,.25):
            yield x,s*9,F
        for j in range(25):
            yield 32.2+.4*j,s*9,F+5-.2*j
        for x in np.arange(21,32,.25):
            yield x,s*9,F+5
    for n in range(4):
        for x in np.arange(.125,2,.25):
            yield 32+6*n+x,0,F-2*n
    for j in range(65):
        yield 34.2+.4*j+2*min(j//10,3),0,F-.2*(j+1)
    for t in np.arange(-9,9.1,.25):
        yield 67,t,.45
    for s in (-1,1):
        for x in np.arange(45,67,.25):
            yield x,s*8,.45


def faults(tri):
    yield from blocked(tri[tri[:,:,0].max(1)>8]-[0,0,Z],route())
