"""Þingvellir-inspired imaginary Law Rock: three listening crescents. Y up, m."""
from math import pi, tan
from trimesh.transformations import rotation_matrix
from .woolhall import block, cut_stock
from .garan import slope


STEP = pi/30


def bent(draft=.16):
    """Shouldered through tie, mirror tapered vertical tusks bearing on both posts."""
    if not .05 <= draft <= .25:
        raise ValueError('tusk draft')
    ys = [10,10.2,10.8,11]
    zs = [-.4,-.18,.18,.4]
    tie = cut_stock([-7,-6.7,-6.4,-5.6,5.6,6.4,6.7,7],ys,[-.4,-.18,-.09,.09,.18,.4],
                    lambda i,j,k: i==3 or (j==1 and 1<=k<=3 and not (i in (1,5) and k==2)))
    keys = []
    for s in (-1,1):
        yield 'oak',cut_stock([6*s-.4,6*s+.4],[2,*ys,12],zs,
                              lambda i,j,k: (j,k)!=(2,1))
        key = cut_stock(sorted([6.4*s,6.7*s]),[9.6,10.2,10.8,11.4],[-.09,.09],lambda *p: True)
        for m in (tie,key):
            x,y,_ = m.vertices.T
            q = x==s*6.7
            x[q] += s*draft*(y[q]-10.5)
        keys.append(key)
    yield 'tie',tie
    for key in keys:
        yield 'tusk',key


def speaker():
    yield 'ishi',block(-8,8,0,1.8,-10,10)
    for i in range(80):
        yield 'board',block(-8,8,1.8,2,i/4-10,i/4-9.75)
    for s in (-1,1):
        for j in range(10):
            z = s*(10.2+.4*j)
            yield 'tread',block(-4,4,0,2-.2*j,z-.2,z+.2)
    for z in range(-8,9,2):
        for role,m in bent():
            yield role,m.apply_translation([0,0,z])
        yield 'king',block(-.32,.32,11,24,z-.32,z+.32)
        for s in (-1,1):
            a,b = sorted([0,8*s])
            yield slope('rafter',a,b,z-.27,z+.27,lambda x,z: 24-2*abs(x),.6)
            for j in range(1,6):
                x = s*j
                brace = block(x-.12,x+.12,11,24,z-.14,z+.14)
                u,v,_ = brace.vertices.T
                v[v==24] -= 2*abs(u[v==24])
                yield "strut",brace
    for s in (-1,1):
        for j in range(16):
            a,b = sorted([s*j/2,s*(j+1)/2])
            yield slope('purlin',a,b,-10,10,lambda x,z:24.6-2*abs(x),.3)
            for i in range(60):
                yield slope(('tar','rust','tar','tar')[i%4],a,b,i/3-10,(i+1)/3-10,
                            lambda x,z:24.9-2*abs(x),.24)
    yield 'ridge',block(-.25,.25,25.14,25.64,-10,10)
    for z in range(-9,10,3):
        yield 'spire',block(-.14,.14,25.64,29-abs(z)/3,-.14+z,.14+z)


def fan(a,b,y,h,r,t,pitch=0):
    """Map chord fractions to mitred sides; adjoining bays share radial seams."""
    m = block(a,b,y,y+h,r,t)
    x,v,z = m.vertices.T
    x *= z*tan(STEP/2)
    v += pitch*(z-r)
    return m


def bay(aisle):
    for j in range(12):
        r = 21+1.25*j
        y = .45*(j+1)
        if aisle:
            for k in range(3):
                yield 'tread',fan(-1,1,0,y-.3+.15*k,r+1.25*k/3,r+1.25*(k+1)/3)
        else:
            yield 'bank',fan(-1,1,0,y,r,r+1.25)
            for k in range(5):
                yield 'board',fan(-1,1,y,.09,r+k/4,r+(k+1)/4)
            for u in (-.65,.65):
                yield 'foot',fan(u-.08,u+.08,y+.09,.4,r+.57,r+.91)
            yield 'bench',fan(-.97,.97,y+.49,.12,r+.5,r+1)
    yield 'peat',fan(-1,1,0,9,36,38)
    for j in range(18):
        yield ('peat','sod')[j%2],fan(-1,1,.5*j,.5,38,43-.25*j)
    yield "pier",block(-.25,.25,0,7,19.75,20.25)
    yield "lintel",fan(-1,1,7,.375,19.75,20.25)
    yield "lintel",fan(-1,1,9,1,36,37)
    # Asymmetric turf roof rises from 7 at 19 to 13 at 31 then falls to 9 at 39.
    for a,p in ((19,.5),(31,-.5)):
        n = 12 if a==19 else 8
        y = 7 if a==19 else 13
        yield 'rib',fan(-.16,.16,y,.5,a,a+n,p)
        for j in range(n):
            r = a+j
            yield 'deck',fan(-1,1,y+.5+j*p,.18,r,r+1,p)
            for k in range(8):
                role = ('moss','grass','lichen','grass','moss')[(j*3+k*k+k)%5]
                yield role,fan(k/4-1,k/4-.75,y+.68+j*p,.32,r,r+1,p)


def members():
    yield 'plain',block(-49,49,-1,0,-49,49)
    yield from speaker()
    for i in range(3):
        for j in range(-8,9):
            turn = rotation_matrix((20*i+j)*STEP,[0,1,0])
            for role,m in bay(j%4==0):
                yield role,m.apply_transform(turn)
