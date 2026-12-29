"""Røros procession church, an imagined snow rose of seven stave choirs. Y up, m."""
from math import pi, sin, cos
from .kigumi import block
from .taketa_akari import sector, turn
from .woolhall import cut_stock


def draw(mesh):
    # Installed square pins bend towards the head inside the offset tongue.
    v = mesh.vertices
    v[:,1] += .025*((abs(v[:,2])<.01) & (v[:,1]>.3) & (v[:,1]<.6))
    return mesh


def joint():
    xs = [3.5,3.75,3.89,4.21,4.35,4.6]
    zs = [-.48,-.21,0,.21,.48]
    ys = [0,.4,.54,1]
    beam = cut_stock([3,*xs,7,8,8.6],[0,.25,*ys[1:]],zs,
                     lambda i,j,k: not ((1<=i<=5 and k in (1,2)) or
                                        (i in (2,4) and j==2) or (i==7 and j==0)))
    yield 'hook',beam
    knee = cut_stock(xs,[-3,-2.55,*ys],zs[1:-1],lambda i,j,k: not (i in (1,3) and j==3))
    v = knee.vertices
    v[v[:,1]<0,0] += 2.4
    yield 'knee',draw(knee)
    for a in (3.75,4.21):
        yield 'pin',draw(cut_stock([a,a+.14],ys[1:3],[-.68,*zs,.68],lambda *_: True))


def canopy(a,b,y,drop,rows):
    for k in range(8):
        yield 'rib',sector(a,b,y-.24,.24,k/4-.92,k/4-.83,-drop)
    step = (b-a)/rows
    for i in range(rows):
        r = a+i*step
        for j in range(12):
            role = 'snow' if i==rows-1 else ('scale' if (i+j)%3 else 'tar')
            yield role,sector(r,r+step,y-drop*i/rows,.14,j/6-1,(j+1)/6-1,-drop/rows)
    yield 'gold',sector(b,b+.14,y-drop-.23,.38)
    yield 'crest',sector(a,b,y+.14,.19,-1,-.94,-drop)


def facet(h):
    yield 'stave',block(7,8,-h,.25,-.49,.49)
    yield from joint()
    yield 'crown',sector(3.5,4.6,1,.6)
    yield 'mast',block(3.6,4,1.6,8,-.23,.23)
    yield 'belt',sector(3.5,4,8,.42)
    yield 'clerestory',sector(3.88,4,8.42,1.74)
    yield 'sill',sector(1.74,4,10.16,.4)
    yield 'spire',sector(1.74,2,10.56,7.6)
    for j in range(7):
        yield 'lancet',sector(4,4.13,8.42,1.74,(j+.18)/3.5-1,(j+.82)/3.5-1)
        yield 'light',sector(2,2.07,16.4,1.54,(j+.18)/3.5-1,(j+.82)/3.5-1)
    yield "seat",sector(1.74,3.5,18.16,.24)
    yield "seat",sector(3.5,6,10.56,.24)
    yield from canopy(4,10,8.42,7.18,20)
    yield from canopy(2,6,16.4,5.6,16)
    yield from canopy(.25,3.5,26,7.6,16)
    # Upswept stepped dragon prow at each lower eave.
    for i in range(6):
        yield 'prow',block(9.96+i*.17,10.38+i*.17,1.39+i*.24,1.63+i*.24,-.13,.13)
    yield 'gold',block(10.8,11.64,2.83,3.16,-.16,.16)
    yield 'eye',block(10.98,11.1,2.92,3.05,-.2,.2)


def choir(h,doors):
    stock = list(facet(h))
    for i in range(12):
        for role,m in stock:
            yield role,turn(m.copy(),i).apply_translation((0,h,0))
        yield 'plate',turn(sector(8,8.5,h-.5,.5),i)
        for j in range(16):
            lo = 4 if i in doors and (1<=j<6 or 10<=j<15) else 0
            yield 'pale',turn(sector(8,8.21,lo,h-.5-lo,j/8-1,(j+1)/8-1),i)
            if j%2:
                yield 'amber',turn(sector(8.21,8.26,5,h-6,j/8-1,(j+1)/8-1),i)
        for j in range(20):
            yield 'board',turn(sector(.01,8.25,-.2,.2,j/10-1,(j+1)/10-1),i)
    yield 'needle',block(-.25,.25,h+25,h+31,-.25,.25)
    yield 'gold',block(-1.6,1.6,h+29,h+29.4,-.2,.2)


def aisle():
    for j in range(32):
        yield 'board',block(8.25+j*.25,8.5+j*.25,-.2,0,-1.6,1.6)
    for s in (-1,1):
        for j in range(5):
            x = 8.5+1.875*j
            yield 'post',block(x-.14,x+.14,0,3.2,s*1.43-.14,s*1.43+.14)
        yield 'rail',block(8.21,16.29,3.2,3.48,s*1.43-.14,s*1.43+.14)
        for j in range(48):
            m = block(8.21+j*8.08/48,8.21+(j+1)*8.08/48,4.91,5.07,min(0,s*2),max(0,s*2))
            m.vertices[:,1] -= abs(m.vertices[:,2])
            yield 'tar',m


def members():
    yield 'snow',block(-37,37,-1,-.2,-34,34)
    yield from choir(24,range(0,12,2))
    for i,h in enumerate((10,14,18,14,10,8)):
        for role,m in aisle():
            yield role,turn(m,2*i)
        for role,m in choir(h,(0,6)):
            yield role,m.apply_translation((24.5*cos(i*pi/3),0,24.5*sin(i*pi/3)))
