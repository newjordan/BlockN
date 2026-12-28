"""Gondar-inspired council palace. Invented stepped timber rotundas, metres Y up."""
from math import cos, sin, tau
from trimesh.transformations import rotation_matrix
from .hida_school import sector
from .kigumi import block
from .woolhall import cut_stock


def fork():
    """Paired blind prongs in a radial girder; one tapered drift pierces both."""
    x = [-1.3,-.42,-.19,-.12,.12,.19,.42,1.3]
    y = [-.94,-.42,-.12,.12,.28,.42]
    z = [-.5,-.37,-.15,.15,.37,.5]
    def tine(i,j,k):
        return 2<=i<=4 and j<4 and k in (1,3)
    def bore(i,j,k):
        return i==3 and j==2
    beam = cut_stock(x,y,z,lambda i,j,k: j>0 and not (tine(i,j,k) or bore(i,j,k)))
    stem = cut_stock(x,y,z,lambda i,j,k: (j==0 and 1<=i<=5 and 1<=k<=3 or tine(i,j,k)) and not bore(i,j,k))
    for role,m in [('beam',beam),('fork',stem),('drift',block(-.12,.12,-.12,.12,-.76,.76))]:
        v = m.vertices
        edge = abs(v[:,0])==.12
        v[edge,0] *= 1+.36*v[edge,2]
        yield role,m


def pendant():
    yield from fork()
    yield 'gold',block(-.48,.48,-1.08,-.94,-.43,.43)
    for i in range(12):
        u,v = i*tau/12,(i+1)*tau/12
        for h,s in [(-1.04,-1),(-2.8,1)]:
            yield 'jade' if i%2 else 'amber',sector(.15,1,h-.06,.12,u,v,s*.82/.85)
    yield 'stem',block(-.15,.15,-3.16,-1.08,-.15,.15)
    yield 'gold',block(-.27,.27,-3.2,-2.86,-.27,.27)


def drum(r,inner,base,height,n):
    step = tau/n
    h = base+height
    seat = .68*r
    for i in range(n):
        pose = rotation_matrix(-i*step,[0,1,0])
        for role,m in pendant():
            yield role,m.apply_translation([seat,h,0]).apply_transform(pose)
        for a,b in [(.5,seat-1.3),(seat+1.3,r+1)]:
            yield 'spoke',block(a,b,h-.42,h+.42,-.5,.5).apply_transform(pose)
        def arc(a,b,y,t,u=0,v=1,slope=0):
            return sector(a,b,y,t,(i+u)*step,(i+v)*step,slope)
        yield 'post',arc(r-.42,r+.42,base,height-.42,-.09,.09)
        yield 'gold',arc(r-.55,r+.55,h-1,.58,-.14,.14)
        yield 'belt',arc(r-.45,r+.45,h-1.55,.55)
        yield 'board',arc(.5,r+1,base-.32,.32)
        if i%(n//4) not in (0,n//4-1):
            yield 'plaster',arc(r-.2,r+.2,base,2.1,.09,.91)
            yield 'plaster',arc(r-.2,r+.2,base+5,height-6.55,.09,.91)
            for j in range(9):
                u = .1+j*.09
                yield 'screen',arc(r-.12,r+.12,base+2.1,2.9,u,u+.032)
        for j in range(8):
            u = j/8
            yield ['jade','amber','red','amber'][j%4],arc(r+.45,r+.52,h-1.55,.55,u,u+.125)
        # Outer skirt ends against next storey's drum. Crown slopes to mast.
        top = h+.42+.68*(r-inner)
        width = (r+2-inner)/16
        yield 'rib',arc(inner,r+2,top,.28,-.035,.035,-.68)
        for j in range(16):
            a = inner+j*width
            for k in range(6):
                yield 'thatch' if (k+j)%3 else 'reed',arc(a,a+width,top+.28-.68*j*width,.16,k/6,(k+1)/6,-.68)
        if inner>1:
            yield 'pier',arc(inner-.4,inner+.4,h+.42,.68*(r-inner)+.58,-.09,.09)
            yield 'jade',arc(inner-.42,inner+.42,top,.99)
        if base==0:
            yield 'ishi',arc(.5,r+1,-1,.68)
            for j in range(3):
                yield 'tread',arc(r+1+j*.43,r+1.43+j*.43,-1,.75-.25*j)


def hall(levels):
    base = 0
    for r,inner,height,n in levels:
        yield from drum(r,inner,base,height,n)
        base += height+1.32+.68*(r-inner)
    yield 'mast',block(-.54,.54,-1,base+3,-.54,.54)
    for j in range(7):
        w = 1.6-.18*j
        yield 'gold',block(-w,w,base+.4*j,base+.4*j+.21,-w,w)


def members():
    yield from hall([(23,15,13,32),(15,8,10,32),(8,.5,9,16)])
    for i in range(6):
        q = i*tau/6
        for role,m in hall([(10,.5,10,24)]):
            yield role,m.apply_translation([39*cos(q),0,39*sin(q)])
    for i in range(96):
        yield 'court',sector(.5,53,-1.45,.45,i*tau/96,(i+1)*tau/96)
