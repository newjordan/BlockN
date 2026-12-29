"""Kiryū silk court — seven northlight halls and a ceremonial loom front. Y up, m."""
from .kigumi import block, wedged_bent, sori, tokyo
from .woolhall import cut_stock
from .bonsho import rod


def picker(x=0, throat=.09):
    """End-load the T shoe, stop both ends, then pin a shuttle tongue in the fork."""
    if abs(x)>2.2:
        raise ValueError('shoe beyond stop')
    yield 'race',cut_stock([-2.6,2.6],[0,.1,.24,.34],[-.32,-.2,-.1,.1,.2,.32],
                           lambda i,j,k: j==0 or k in (0,4) or j==2 and k!=2)
    for s in (-1,1):
        yield 'stop',block(2.7*s-.1,2.7*s+.1,0,.34,-.32,.32)
    xs = [-.4,-.06,.06,.4]
    ys = [.1,.24,.34,.48,.55,.67,.74]
    shoe = cut_stock(xs,ys,[-.2,-.1,-throat,throat,.1,.2],
                     lambda i,j,k: j==0 or j==1 and 0<k<4 or j==2 or
                     j>2 and k!=2 and not (j==4 and i==1))
    yield 'fork',shoe.apply_translation([x,0,0])
    tongue = cut_stock([-.85,*xs,.85],[.48,.55,.67,.74,.83],[-.09,.09],
                       lambda i,j,k: j==3 or 0<i<4 and not (i==2 and j==1))
    yield 'shuttle',tongue.apply_translation([x,0,0])
    yield 'peg',block(x-.06,x+.06,.55,.67,-.28,.28)


def loom(x):
    for s in (-1,1):
        for z in (0,2):
            yield 'leg',block(2.45*s-.12,2.45*s+.12,0,1,z-.24,z+.24)
        yield 'bed',block(2.45*s-.14,2.45*s+.14,.7,1,.24,1.76)
        yield 'upright',block(2.45*s-.1,2.45*s+.1,1,4,1,1.22)
    yield 'lintel',block(-2.7,2.7,4,4.22,1,1.22)
    yield 'roller',rod((-2.65,1.22,2),(2.65,1.22,2),.22)
    for i in range(-36,37):
        u = i*.06
        yield ('silk' if i%9 else 'gold'),rod((u,1.42,2),(u,2.06+.36*(i%2),.32),.014)
        yield 'heddle',block(u-.01,u+.01,1.5,4,1.1,1.13)
    for role,m in picker(x):
        yield role,m.apply_translation([0,1,0])


def hall(h):
    for i in range(161):
        z = i*.25-1
        yield 'board',block(-9,9,-.25,0,z,z+.249)
    for z in range(0,37,3):
        yield from wedged_bent(8.5,z,-.25,h)
        for s in (-1,1):
            yield 'ishi',block(s*8.5-.52,s*8.5+.52,-1,-.25,z-.52,z+.52)
            if z<36:
                yield 'brace',rod((s*8.5,0,z),(s*8.5,h-.8,z+3),.14)
    for s in (-1,1):
        yield 'plate',block(s*8.5-.21,s*8.5+.21,h,h+.32,-1,37)
    for j in range(4):
        z = 9*j
        for i in (-1,0,1):
            for k in (2,6):
                for role,m in loom(((i+j+k)%5-2)*.9):
                    yield role,m.apply_translation([5.7*i,0,z+k])
        yield 'crossbeam',block(-8.75,8.75,h,h+.32,z+.22,z+.58)
        if j==3:
            yield 'crossbeam',block(-8.75,8.75,h,h+.32,35.42,35.78)
        # Each asymmetric truss bears a steep glazed return facing north.
        for i in range(-6,7):
            x = 1.4*i
            yield 'chord',block(x-.12,x+.12,h+.32,h+.6,z,z+9)
            yield 'strut',rod((x,h+.6,z+4),(x,h+6.6,z+8),.12)
            for a,b,c,d in ((0,8,0,6),(8,9,6,0)):
                yield 'rafter',rod((x,h+.6+c,z+a),(x,h+.6+d,z+b),.16)
        for i in range(-40,40):
            for k in range(9):
                m = block(i*.25,i*.25+.25,.76,.9,z+k,z+k+1)
                for p in m.vertices:
                    t = p[2]-z
                    p[1] += h+min(.75*t,6*(9-t))+.75*(p[0]/10)**10
                yield ('kawara' if k<8 else 'glass'),m
        yield 'ridge',block(-10,10,h+6.89,h+7.25,z+7.8,z+8.2)
    # Tall brocade portico projecting south of the weaving floor.
    for z in (-9,-5,-1):
        yield from wedged_bent(8,z,-1,h+5)
        for x in (-4,4):
            yield 'pillar',block(x-.24,x+.24,-1,h+5,z-.24,z+.24)
        yield 'beam',block(-9,9,h+5,h+5.32,z-.22,z+.22)
        rise = 6 if z==-5 else 6*(.48*.4+.52*.4**2)
        for x in (-4,0,4):
            yield 'kingpost',block(x-.15,x+.15,h+5.96,h+5.96+rise,z-.15,z+.15)
        yield 'purlin',block(-6,6,h+5.66+rise,h+5.96+rise,z-.2,z+.2)
        for x in range(-8,9):
            yield from tokyo(x,h+5.32,z,-1 if z<-5 else 1)
    for x in (-7,-5,5,7):
        for i in range(17):
            y = h+4.52-i*.48
            yield ('gold' if i%5==1 else 'brocade'),block(x-.82,x+.82,y,y+.48,-9.1,-8.9)
    for role,m in sori(11,6,5,6,h+5.96,12):
        yield role,m.apply_translation([0,0,-5])
    for i in range(-4,4):
        yield 'cap',block(-6,6,h+11.96,h+12.12,-5+i*.25,-4.75+i*.25)
    yield 'ridge',block(-6,6,h+11.96,h+12.55,-5.25,-4.75)
    for s in (-1,1):
        yield 'gold',rod((s*5.7,h+12.4,-5),(s*6.7,h+14,-5),.28)


def members():
    for i in range(-3,4):
        for role,m in hall(20-4*abs(i)):
            yield role,m.apply_translation([23*i,0,7*abs(i)])
