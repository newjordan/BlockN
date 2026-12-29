"""Svan Sabcho: imagined Georgian winter council beneath an elongated darbazi.
Metres, Y up. Open-ended chestnut forks receive full-width horizontal blades.
"""
from itertools import product
from math import pi
from trimesh.transformations import rotation_matrix
from .woolhall import block, cut_stock


def crib(a,b,w=.09):
    """Twin vertical drifts lock each three-leaf crossing, flush for stacking."""
    if min(a,b)<2 or not .06<=w<=.13:
        raise ValueError('crib stock')
    local = [-.7,-.32-w,-.32+w,.32-w,.32+w,.7]
    def rail(length,offset,fork):
        run = [s*length+d for s in (-1,1) for d in (local if fork else [-.7,-w,w,.7])]
        span = [-.7,-w,w,.7] if fork else local
        def retain(i,j,k):
            if i==len(run)//2-1:
                return True
            bore = (i in (1,3,7,9) and k==1 if fork else i in (1,5) and k in (1,3))
            return not bore and (j!=1 if fork else j==1)
        m = cut_stock(run,[0,.32,.88,1.2],span,retain)
        if not fork:
            m.apply_transform(rotation_matrix(pi/2,[0,1,0]))
        return m.apply_translation([0,0,offset] if fork else [offset,0,0])
    for s in (-1,1):
        yield 'fork',rail(a,s*b,True)
        yield 'blade',rail(b,s*a,False)
    for x,z,d in product((-a,a),(-b,b),(-.32,.32)):
        yield 'drift',block(x+d-w,x+d+w,0,1.2,z-w,z+w)


def gallery(r,t):
    # Hip mitres follow x = +/- (z + t-r) on all four sides.
    def roof(u,v,d,e,h,H):
        m = block(u,v,h,H,d,e)
        x,y,z = m.vertices.T
        x *= t+z-r
        y += 13-.48*(z-r)
        return m
    for j in range(20):
        for k in range(72):
            d = r+.7+j*.6
            yield ('snow' if j%5 else 'ice'),roof(k/36-1,(k+1)/36-1,d,d+.6,.32,.55)
    for k in range(36):
        yield 'rafter',roof(k/18-.99,k/18-.98,r+.7,r+12.7,0,.32)
    for d in (0,10):
        h = 12 if not d else 7.2
        for i in range(-5,5):
            x = (t+d)*i/5
            z = r+d
            yield 'ishi',block(x-.7,x+.7,0,.7,z-.7,z+.7)
            yield 'post',block(x-.42,x+.42,.7,h-1.2,z-.42,z+.42)
            for j in range(4):
                l = .6+.28*j
                yield ('gold' if j%2 else 'red'),block(x-l,x+l,h-1.2+.3*j,h-.9+.3*j,z-.5,z+.5)
            for j in range(18):
                y = 1+j*.28
                yield ('blue' if j%4 else 'gold'),block(x-.46,x+.46,y,y+.11,z-.46,z+.46)
        cap = block(-t-d,t+d,h,h+1,r+d-.7,r+d+.7)
        x,y,z = cap.vertices.T
        x *= (t+z-r)/(t+d)
        if d:
            y[y>h] -= .48*(z[y>h]-r-d)
        yield 'beam',cap
    # Inner eave ledger, bevelled to meet the descending rafters.
    for i in range(-4,5):
        x = t*i/5
        yield 'ledger',block(x-.37,x+.37,11.5,12,r+.5,r+1.4)
    ledger = roof(-1,1,r+.7,r+1.4,-.88,0)
    y = ledger.vertices[:,1]
    y[y<12] = 12
    yield 'ledger',ledger
    for i in range(-6,6):
        if i in (-1,0):
            continue
        x = i*(t-7)/6
        for j in range(5):
            z = r-7+j*1.2
            yield 'base',block(x,x+(t-7)/6,0,.45*(j+1),z,z+1.2)
            for k in range(7):
                u = x+k*(t-7)/42
                yield 'seat',block(u,u+(t-7)/42-.03,.45*(j+1),.45*(j+1)+.14,z,z+1)
    for i in range(-24,24):
        if abs(i+.5)<3:
            continue
        step = (t+9)/24
        x = i*step
        for j in range(12):
            yield ('red' if j%4 else 'gold'),block(x,x+step,.42*j,.42*j+.42,r+10.5,r+10.8)
        yield 'blue',block(x+.1,x+step-.1,1,4,r+10.8,r+10.87)
        for j in range(9):
            w = .09+(.36-.09*abs(j-4))
            yield 'gold',block(x+step/2-w,x+step/2+w,1.2+j*.29,1.4+j*.29,r+10.87,r+10.94)


def members():
    for i in range(5):
        yield 'ishi',block(-36+i*.6,36-i*.6,-2+i*.4,-1.6+i*.4,-31+i*.6,31-i*.6)
    for i in range(24):
        for role,m in crib(21-.75*i,16-.55*i):
            yield role,m.apply_translation([0,13+i*1.2,0])
    for i in range(4):
        turn = rotation_matrix(i*pi/2,[0,1,0])
        for role,m in gallery(*((21,16) if i%2 else (16,21))):
            yield role,m.apply_transform(turn)
        for j in range(12):
            yield 'hearth',block(-3+j*.5,-2.5+j*.5,0,.65,3,3.5).apply_transform(turn)
