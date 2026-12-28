"""Trongsa-inspired ridge citadel. Interpretive transverse slide locks; Y up."""
from math import pi
from trimesh.transformations import rotation_matrix
from .dzong import tower
from .garan import slope
from .kigumi import block
from .woolhall import cut_stock


ROWS = range(-6,7,2)


def seat(n):
    return -24 if n%2 else -19


def course(n):
    # Each socket opens only on the bedding face. Wide roots capture both
    # neighbours vertically while leaving the lock insertable across the bent.
    y = n-6
    sockets = [(seat(k),k-6) for k in (n,n+1) if 0<k<6]
    zs = sorted([-30+n,-14+2*n]+[z+d for z,_ in sockets for d in (-.18,.18)])
    def keep(i,j,k):
        return not any(abs(zs[k]+.18-z)<1e-6 and j==2*(h>y) for z,h in sockets)
    m = cut_stock([-.55,.55],[y,y+.28,y+.72,y+1],zs,keep)
    _,v,w = m.vertices.T
    for z,h in sockets:
        mask = (abs(w-z)<.19)&(abs(v-h)<.29)
        w[mask] = z+(w[mask]-z)*(1+abs(v[mask]-h)*2)
    return m


def lock(n):
    z,h = seat(n),n-6
    m = cut_stock([-7,7],[h-.28,h,h+.28],[z-.18,z+.18],lambda *_:True)
    _,v,w = m.vertices.T
    w[:] = z+(w-z)*(1+2*abs(v-h))
    return m


def gate(levels, recess=None):
    yield 'rock',block(-15,15,-30,-6,-32,-16)
    for x in ROWS:
        for n in range(6):
            yield f'arm{n}',course(n).apply_translation([x,0,0])
    for n in range(1,6):
        yield f'lock{n}',lock(n)
    for a,b in ((-15,-7),(7,15)):
        yield 'wing',block(a+5 if recess==-1 and a<0 else a,b-5 if recess==1 and b>0 else b,-6,.8,-32,-16)
    for j in range(6):
        yield 'backfill',block(-7,7,j-6,j-5,-32,-30+j)
    if recess:
        a,b = sorted((10*recess,15*recess))
        for c,d in ((-32,-27),(-21,-16)):
            yield 'wing',block(a,b,-6,.8,c,d)
    yield 'landing',block(-7,7,0,.8,-32,-16)
    for z in range(-31,-16,2):
        for x in (-6,-4,4,6):
            yield 'pillar',block(x-.38,x+.38,.8,5.4,z-.38,z+.38)
            for j in range(3):
                r = .46+.22*j
                yield 'gold' if j==1 else 'vermilion',block(x-r,x+r,5.4+j*.2,5.6+j*.2,z-.42,z+.42)
        yield 'summer',block(-9,9,6,6.8,z-.45,z+.45)
    for role,m in tower(8,8,levels):
        yield role,m.apply_translation([0,8.8,-24])


def crossing():
    for x in ROWS:
        yield 'span',block(x-.45,x+.45,0,.6,-16,16)
    for i in range(-64,64):
        yield 'board',block(-6.8,6.8,.6,.8,i/4,(i+1)/4)
    for z in range(-15,16,2):
        for x in (-6,6):
            yield 'pillar',block(x-.2,x+.2,.8,4.1,z-.2,z+.2)
            for j in range(3):
                r = .26+.11*j
                yield 'jade' if j==1 else 'vermilion',block(x-r,x+r,4.1+j*.18,4.28+j*.18,z-.21,z+.21)
            if z<15:
                yield 'vermilion',block(x-.11,x+.11,1.9,2.08,z+.2,z+1.8)
                for i in range(8):
                    u = z+.3+i*.2
                    yield 'gold',block(x-.04,x+.04,.8,1.9,u-.04,u+.04)
        yield 'summer',block(-7,7,4.64,4.96,z-.18,z+.18)
        for x in range(-6,7,2):
            yield 'king',block(x-.14,x+.14,4.96,7.2-.3*abs(x),z-.14,z+.14)
    for x in range(-6,7,2):
        h = 7.2-.3*abs(x)
        yield 'purlin',block(x-.12,x+.12,h,h+.24-.3*.12,-16,16)
    for i in range(-30,30):
        for j in range(-32,32):
            yield slope('shake',i/4,(i+1)/4,j/2,(j+1)/2,lambda x,z:7.44-.3*abs(x),.12)
    yield 'ridge',block(-.16,.16,7.56,7.8,-16,16)


def members():
    for i in range(3):
        x,y = (i-1)*32,i*6
        for role,m in crossing():
            yield role,m.apply_translation([x,y,0])
        for side in (0,1):
            turn = rotation_matrix(side*pi,[0,1,0])
            for role,m in gate(2+i+side, (1 if side else -1) if i else None):
                yield role,m.apply_transform(turn).apply_translation([x,y,0])
            if i<2:
                z = 24 if side else -24
                for j in range(36):
                    a = x+10+j/3
                    yield 'tread',block(a,a+1/3,y+.8 if j<15 else y-6 if j<21 else y,y+.8+(j+1)/6,z-3,z+3)
