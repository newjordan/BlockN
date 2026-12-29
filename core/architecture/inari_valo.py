"""Inari Valo — contemporary Sámi-inspired winter assembly, not a replica.
Metres, Y up. Open smoke court and a continuous strip of sky under crossed tips.
"""
from math import pi, sin, cos
from .woolhall import block, cut_stock

N = 48
STEP = 2*pi/N


def saddle(w=.19):
    """Birch poles cut on two perpendicular climbing axes. The lake pole
    forks around a through blade with a slim projecting tip; a tapered square drift crosses all leaves.
    Trim the two heels level on the ring beams.
    """
    if not .12 <= w <= .26:
        raise ValueError('drift half width')
    axis = [-.5,-w,w,.5]
    layers = [-.62,-.23,.23,.62]
    def shape(m):
        a,b,z = m.vertices.T.copy()
        for u,v in ((a,b),(b,a)):
            end = u < -10
            u[end] -= v[end]
            hole = (abs(u)<.3) & (abs(v)<=.5)
            u[hole] *= 1+.22*z[hole]
        m.vertices[:,0],m.vertices[:,1] = 28+a-b,26+a+b
        return m
    long = [-16,*axis,3]
    yield 'fork',shape(cut_stock(long,axis,layers,lambda i,j,k:
        i not in (1,2,3) or k!=1 and (i,j)!=(2,1)))
    yield 'blade',shape(cut_stock(axis,long,layers,lambda i,j,k:
        j==0 or k==1 and (i,j)!=(1,2)))
    yield 'drift',shape(block(-w,w,-w,w,-1,1))


def turn(m,i):
    c,s = cos(i*STEP),sin(i*STEP)
    x,_,z = m.vertices.T.copy()
    m.vertices[:,0],m.vertices[:,2] = c*x-s*z,s*x+c*z
    return m


def chord(a,b,y,h,roof=False):
    m = block(a,b,y,y+h,-1,1)
    r,_,side = m.vertices.T.copy()
    m.vertices[:,0] = r*cos(STEP/2)
    m.vertices[:,2] = side*r*sin(STEP/2)
    if roof:
        m.vertices[:,1] += 27-abs(28-r)
    return m


def bent():
    yield from saddle()
    for r in (12,44):
        yield 'post',block(r-.58,r+.58,-1,9,-.52,.52)
        for j in range(3):
            yield 'bracket',block(r-.8,r+.8,8.1+j*.3,8.4+j*.3,-.76-j*.24,.76+j*.24)
    for j in range(28):
        y = j*.22
        yield 'bearer',block(14+j,15+j,y-.45,y,-.24,.24)
        if j%3==0:
            yield 'pile',block(14+j,14.6+j,-1,y-.45,-.24,.24)
    yield 'sill',block(4,14,-.45,0,-.22,.22)
    for r in (5,9,13):
        yield 'pile',block(r-.22,r+.22,-1,-.45,-.22,.22)


def bay(i):
    for r in (12,44):
        yield 'ring',chord(r-1.15,r+1.15,9,1)
    for j in range(144):
        a = 8+j/4+(4 if j>=72 else 0)
        band = min(j,143-j)
        role = {2:'red',3:'gold',4:'blue',5:'red',68:'blue',69:'gold',70:'red'}.get(band,
                'snow' if i%4 else 'ice')
        yield role,chord(a,a+.25,0,.22,True)
        if not j%4:
            yield 'lining',chord(a,a+1,-.12,.12,True)
    for j in range(40):
        yield 'tread',chord(4+j/4,4.25+j/4,0,.16)
    for j in range(28):
        r,y = 14+j,.22*j
        for k in range(4):
            yield 'board',chord(r+k/4,r+.25+k/4,y,.16)
        if j<27:
            yield 'riser',chord(r+.94,r+1,y+.16,.22)
        if i%6 and j%5!=4:
            for d in (.12,.54):
                yield 'leg',chord(r+d,r+d+.09,y+.16,.37)
            yield 'seat',chord(r+.09,r+.68,y+.53,.09)
            yield 'red' if j%5==0 else 'blue',chord(r+.68,r+.76,y+.53,.46)
    yield 'ishi',chord(.01,4,-1,.98)
    yield 'ember',chord(.01,2.65,-.02,.32+.2*cos(i*STEP*7))
    yield 'ishi',chord(2.65,3.3,-.02,.81)
    # Suspended windbreak staves at the perimeter, with eight open portals.
    if i%6:
        yield 'sill',chord(43.72,44.28,-1,1)
        for k in range(15):
            m = block(43.88,44.12,0,9,-.13,.13)
            yield ('red','blue','gold','blue','red')[k%5],m.apply_translation((0,0,(k-7)*.31))


def members():
    yield 'ice',block(-52,52,-2,-1,-52,52)
    for i in range(N):
        for role,m in bent():
            yield role,turn(m,i)
        for role,m in bay(i):
            yield role,turn(m,i+.5)
