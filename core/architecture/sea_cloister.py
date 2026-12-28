"""Saint Orme's sea stair forks at the bread gate below the cloister."""
import numpy as np


def sea_steps():
    for start, end, base, rise, count in [(-40,-18,0,12,66),(-16,0,12,8.16,46)]:
        for i in range(count):
            yield (start+(end-start)*i/count, start+(end-start)*(i+1)/count,
                   base+rise*i/count, base+rise*(i+1)/count)


def approach(c):
    for i,(a,b,low,top) in enumerate(sea_steps()):
        if i:
            c.member('crag',-32,-29,0,low,a,b)
        c.member('sea_step',-31.7,-29.3,low,top,a,b,rise=i)
        for x in (-32,-29.3):
            c.member('curb',x,x+.3,low,top+.9,a,b)
    # T landing; a level causeway runs to the second barrel mouth.
    for l,r,a,b in [(-32,-24,-18,-16),(-27,-24,-16,0)]:
        c.member('crag',l,r,0,11.7,a,b)
        for x in range(l,r):
            for z in range(a,b):
                c.member('landing',x,x+1,11.7,12,z,z+1)
    for x,a,b in [(-32,-18,-16),(-27,-16,0),(-24.3,-18,0)]:
        c.member('curb',x,x+.3,12,12.9,a,b)
    for z in (-18,-16.3):
        c.member('curb',-29,-27,12,12.9,z,z+.3)
    c.member('curb',-27,-24.3,12,12.9,-18,-17.7)


def range_house(c, deck):
    approach(c)
    for x in range(-33,-13,5):
        for z in range(0,20,4):
            c.member('crag',x,x+5,0,12,z,z+4)
    for i in range(5):
        x = -33+5*i
        for low,high,r in [(12,17.7,.9),(17.7,deck,.5)]:
            a,b = max(-33,x-r), min(-13,x+r)
            c.ashlar('vault_pier',((a+b)/2,(low+high)/2,10),(b-a,high-low,20))
        if i<4:
            c.arch('x',x+2.5,10,20,17.7,deck,2,.4,15,16)
    # Bread counters against the two walls of the accessible almonry.
    for x in (-27.1,-24.5):
        for z in range(3,17,2):
            for end in (z,z+1.65):
                c.member('breast',x,x+.6,12,12.8,end,end+.3)
            c.member('landing',x,x+.6,12.8,13,z,z+1.95)
    cloister(c,deck)


def cloister(c,deck):
    spring = deck+2.8
    cornice = spring+2.2
    # Two concentric squares on a common 4.75 m grid. Each corner capital
    # receives the springers of two perpendicular archivolts.
    for n in (4,2):
        half = n*2.375
        for side in (-half,half):
            for axis in ('x','z'):
                for i in range(n):
                    u = -half+i*4.75
                    x,z = (u if side<0 else u+4.75,side) if axis=='x' else (side,-u-4.75 if side>0 else -u)
                    for a,b,r in [(deck,deck+.4,.5),(deck+.4,spring-.4,.35),
                                  (spring-.4,spring,.5),(spring,cornice,.4)]:
                        c.member('arcade',x-23-r,x-23+r,a,b,z+10-r,z+10+r)
                    at,cross = ((u+2.375-23,10+side) if axis=='x' else
                                (10-u-2.375,side-23))
                    c.arch(axis,at,cross,.8,spring,cornice,1.975,.31,11,1)
    # Shorter east/west barrels butt against the long north/south walks.
    for s in (-1,1):
        for axis,at,cross,length in [('z',10+s*7.125,-23,19.8),
                                     ('x',-23+s*7.125,10,8.7)]:
            c.arch(axis,at,cross,length,cornice,cornice+2.35,1.975,.34,13,round(length))
            for edge in (-1,1):
                pos = at+edge*2.375
                center = (cross,cornice+1.175,pos) if axis=='z' else (pos,cornice+1.175,cross)
                dims = (length,2.35,.8) if axis=='z' else (.8,2.35,length)
                c.ashlar('arcade',center,dims)


def accessible(boxes, deck):
    lo,hi = np.asarray(boxes).transpose(1,0,2)
    def free(l,r,a,b,y):
        return not np.any((lo[:,0]<r)&(hi[:,0]>l)&(lo[:,1]<y+2.2)&
                          (hi[:,1]>y+.001)&(lo[:,2]<b-.001)&(hi[:,2]>a+.001))
    return (all(free(-31.3,-29.7,a,b,y) for a,b,_,y in sea_steps()) and
            free(-31.3,-24.7,-17.65,-16.35,12) and free(-26.3,-24.7,-17,20,12) and
            free(-31.3,-29.7,-18,-16,12) and free(-31.3,-29.7,0,18,deck) and
            free(-31,-10,6.8,8.2,deck) and free(-16.6,-15.1,2,18,deck) and
            all(free(-31,-15.1,z-.75,z+.75,deck) for z in (2.875,17.125)))
