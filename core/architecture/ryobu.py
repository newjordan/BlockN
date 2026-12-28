"""Tidal festival: five growing ryōbu torii between raft lantern cloisters (Y up)."""
from .garan import place
from .kigumi import block
from .woolhall import cut_stock


def crossing():
    """Lift nuki half a metre, run in both fore-aft rails, drop and wedge."""
    yield 'nuki',cut_stock([-10,-7.3,-6.7,6.7,7.3,10],[10,10.5,11],[-.3,.3],
                           lambda i,j,k: j or not i%2)
    for x in (-7,7):
        width = [x-.9,x-.3,x+.3,x+.9]
        yield 'oya',cut_stock(width,[-2,10,11,11.5,16],[-.9,-.3,.3,.9],
                             lambda i,j,k: not (j==1 and i==1 or j in (1,2) and k==1))
        yield 'sashi',cut_stock(width[1:3],[10,10.5,11],[-5.4,-.3,.3,5.4],
                               lambda i,j,k: not (j and k==1))
        for a in (11,11.25):
            m = block(x-1.4,x+1.4,a,a+.25,-.3,.3)
            v = m.vertices
            mid = v[:,1]==11.25
            v[mid,1] += .13*(v[mid,0]-x)
            yield 'kusabi',m
        for z in (-4,4):
            yield 'hikae',cut_stock([x-.54,x-.3,x+.3,x+.54],[-2,10,11,11.8],
                                    [z-.54,z+.54],lambda i,j,k: i!=1 or j!=1)
            yield 'cap',block(x-.69,x+.69,11.8,12,z-.69,z+.69)


def gate():
    yield from crossing()
    for x in (-7,7):
        for z,r in [(-4,.8),(0,1.25),(4,.8)]:
            yield 'ishi',block(x-r,x+r,-4,-2,z-r,z+r)
        yield 'masu',block(x-1.15,x+1.15,16,16.45,-1.15,1.15)
    yield 'tablet',block(-1,1,11,16.45,-.27,.27)
    for z in (-.3,.3):
        for x in (-.91,.91):
            yield 'gold',block(x-.09,x+.09,11,16.45,z-.03,z+.03)
        for y in (12,13.6,15.2):
            m = block(-.42,.42,-.42,.42,-.03,.03)
            m.apply_transform([[.8,-.6,0,0],[.6,.8,0,y],[0,0,1,z],[0,0,0,1]])
            yield 'gold',m
    # Laminated kasagi with a level bearing zone above both capitals.
    for role,y,h,r in [('shimaki',16.45,.68,1),('kasagi',17.13,.8,1.24),('cap',17.93,.21,1.4)]:
        for i in range(-13,13):
            m = block(i,i+1,y,y+h,-r,r)
            v = m.vertices
            v[:,1] += .066*(abs(v[:,0])-8.2).clip(min=0)**2
            yield role,m


def lantern():
    yield 'chain',block(-.03,.03,3,3.8,-.03,.03)
    yield 'silk',block(-.26,.26,2.22,2.98,-.26,.26)
    for y in (2.2,2.4,2.6,2.8,3):
        yield 'rim',block(-.29,.29,y-.02,y+.02,-.29,.29)
    for x in (-.27,.27):
        for z in (-.27,.27):
            yield 'rim',block(x-.01,x+.01,2.22,2.98,z-.01,z+.01)


def raft():
    for x in (-1.6,0,1.6):
        yield 'float',block(x-.55,x+.55,-1.6,-.5,-2,2)
    for z in (-1.6,1.6):
        yield 'bearer',block(-2.25,2.25,-.5,-.16,z-.15,z+.15)
    for i in range(18):
        a = i*.25-2.25
        yield 'deck',block(a,a+.25,-.16,0,-2,2)
    for s in (-1,1):
        x = s*1.8
        yield 'post',block(x-.16,x+.16,0,3.8,-.16,.16)
        for y in (.25,.75,1):
            yield 'rail',block(x-.08,x+.08,y,y+.1,-2,2)
        for i in range(16):
            z = -1.875+i*.25
            yield 'spindle',block(x-.04,x+.04,.35,.75,z-.04,z+.04)
        plate = block(x-.18,x+.18,4.1,4.35,-2,2)
        v = plate.vertices
        v[v[:,1]>4.2,1] = 5.25-.5*abs(v[v[:,1]>4.2,0])
        yield 'plate',plate
        for i in range(12):
            z = -2+i/3
            for j in range(6):
                a,b = sorted((s*j*.5,s*(j+1)*.5))
                tile = block(a,b,5.4,5.52,z,z+1/3)
                tile.vertices[:,1] -= .5*abs(tile.vertices[:,0])
                yield 'kawara',tile
            r = block(min(0,s*3),max(0,s*3),5.25,5.4,z+.1,z+.23)
            r.vertices[:,1] -= .5*abs(r.vertices[:,0])
            yield 'taruki',r
        yield from place(lantern(),s*1.16,0)
    yield 'beam',block(-2.35,2.35,3.8,4.1,-.18,.18)
    yield 'ridge',block(-.16,.16,5.52,5.76,-2,2)


def members():
    yield 'tide',block(-27,27,-1.12,-1,-54,54)
    for i in range(5):
        yield from place(gate(),0,20*i-40,scale=.6+.15*i)
    for x in (-19,19):
        for z in range(-48,49,4):
            yield from place(raft(),x,z)
