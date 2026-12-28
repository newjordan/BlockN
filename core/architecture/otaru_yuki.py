"""Otaru snow-light festival fantasy. Three rising cedar vault circuits, metres Y up."""
from math import cos, sin, pi, tau
from trimesh.transformations import rotation_matrix
from .kigumi import block
from .woolhall import cut_stock
from .hida_school import sector

BAY = tau/48


def cassette():
    """Radial tongue passes through the outer post; opposed wedges share one skew seam."""
    x = [-.86,-.4,-.11,.11,.4,1.46]
    y = [-.8,-.24,-.12,.12,.24,.8]
    z = [-.4,-.19,.19,.4]
    yield 'socket',cut_stock(x,y,z,lambda i,j,k: 1<=i<=3 and
                             not (k==1 and 1<=j<=3 or i==j==2))
    yield 'slide',cut_stock(x,y,z,lambda i,j,k: k==1 and 1<=j<=3 and not i==j==2)
    for s,role in [(-1,'ochre'),(1,'jade')]:
        m = block(-.11,.11,min(0,s*.12),max(0,s*.12),-.62,.62)
        for p in m.vertices:
            if p[1]==0:
                p[1] = .12*p[2]
        yield role,m


def lamp():
    yield from cassette()
    yield 'paper',block(.59,1.41,.32,1.91,-.41,.41)
    for y in (.24,1.91):
        yield 'gold',block(.46,1.54,y,y+.08,-.54,.54)
    for x in (.55,1.45):
        for z in (-.45,.45):
            yield 'lattice',block(x-.04,x+.04,.32,1.91,z-.04,z+.04)
    for j in range(1,8):
        h = .32+.2*j
        for s in (-1,1):
            yield 'lattice',block(.55,1.45,h,h+.028,.43*s-.02,.43*s+.02)
            yield 'lattice',block(1+.43*s-.02,1+.43*s+.02,h,h+.028,-.45,.45)


def vault(a,b,u,v,base,thickness):
    m = block(a,b,base,base+thickness,u,v)
    for p in m.vertices:
        t,h,q = p
        r = 24+6*sin(t)
        p[:] = r*cos(q),h+3.7*cos(t)+.25*q/BAY,r*sin(q)
    return m


def bay(n):
    for r in (19,29):
        if n<48:
            yield 'ishi',block(r-.85,r+.85,-1.4-.25*n,-.48-.25*n,-.85,.85)
            if n:
                yield 'mast',block(r-.4,r+.4,-.48-.25*n,-.48,-.4,.4)
        for a,b in [(-.48,2.8),(4.4,7 if n>=96 else 11.52)] if r==29 else [(-.48,7 if n>=96 else 11.52)]:
            yield 'mast',block(r-.4,r+.4,a,b,-.4,.4)
    for role,m in lamp():
        yield role,m.apply_translation([29,3.6,0])
    yield 'nuki',block(18,30,-.48,-.19,-.27,.27)
    yield 'tie',block(18,30,6.52,7,-.22,.22)
    for j in range(12):
        yield 'tread',sector(18.5,29.5,j/48-.19,.19,BAY*j/12,BAY*(j+1)/12)
    for r in (19,29):
        for j in range(1,12):
            q = BAY*j/12
            yield 'rail',sector(r-.05,r+.05,j/48,1.25,q-.0017,q+.0017)
        for h in (.38,1.25):
            m = sector(r-.1,r+.1,h,.14,0,BAY)
            m.vertices[m.vertices[:,2]>0,1] += .25
            yield 'gold',m
    for i in range(24):
        a,b = (i-12)*pi/24,(i-11)*pi/24
        yield 'rib',vault(a,b,-.005,.005,7,.32)
        for j in range(6):
            yield 'snow' if j else 'seam',vault(a,b,BAY*j/6,BAY*(j+1)/6,7.32,.1)


def beacon():
    yield 'shinbashira',block(-1,1,-1.4,63,-1,1)
    for i in range(7):
        r,h = 10-i,8*i
        for j in range(48):
            u,v = BAY*j,BAY*(j+1)
            if j%4==0:
                yield 'arm',sector(.95,r+.3,h-.36,.36,u,u+.055)
                yield 'strut',sector(r-.36,r,h-2.4 if i else -1.4,2.04 if i else 1.04,u,u+.055)
            yield 'paper',sector(r-.18,r,h,6,u,v)
            yield 'mast',sector(r,r+.28,h,6,u,u+.025)
            yield 'gold',sector(r,r+.3,h+5.6,.4,u,v)
            for k in range(10):
                w = (r+3)/10
                yield 'kawara',sector(.15+k*w,.15+(k+1)*w,h+8-2.8*k/10,.22,u,v,-.28/w)
    for i in range(12):
        for j in range(24):
            yield 'gold',sector(.8,3-i*.14,56+.54*i,.28,j*tau/24,(j+1)*tau/24)


def members():
    yield 'snow',block(-36,36,-2,-1.4,-36,36)
    for j in range(6):
        yield 'tread',block(20,28,-1.4,-.2*(j+1),-.42*(j+1),-.42*j)
    yield from beacon()
    for n in range(144):
        pose = rotation_matrix(-n*BAY,[0,1,0])
        pose[1,3] = n*.25
        for role,m in bay(n):
            yield role,m.apply_transform(pose)
    # Close the final half-open sector with a bearing bent and end guard.
    for r in (19,29):
        yield 'mast',block(r-.4,r+.4,35.52,43,-.4,.4)
    for j in range(21):
        x = 20+.4*j
        yield 'rail',block(x-.06,x+.06,36,37.25,-.06,.06)
    yield 'gold',block(19,29,37.25,37.39,-.1,.1)
    for role,m in bay(144):
        if role in ('nuki','tie','rib'):
            yield role,m.apply_translation([0,36,0])
