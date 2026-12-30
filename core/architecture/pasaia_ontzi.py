"""Pasaia tidal fitting dock. Open launch lane between two steep mould lofts."""
from itertools import product
from .albaola_ontzi import whaler
from .woolhall import block, brace, cut_stock


def scarf(w=.18):
    """Hooked table splice. Drive the flared cross key from the +Z cheek."""
    if not .12 <= w <= .25:
        raise ValueError('key outside table')
    x = [-6,-1.5,-.9,-w,w,.9,1.5,6]
    y = [0,.4,.8,1.2]
    for role,lower in [('heel',True),('bill',False)]:
        levels = [3,1,2,1 if lower else 2,1,2,0]
        m = cut_stock(x,y,[-.5,.5],lambda i,j,k: (j<levels[i])==lower)
        u,v,z = m.vertices.T
        # Raised nibs oppose separation at both ends of the overlap.
        v[(abs(u)>1)&(v==.4)] -= .16
        v[(abs(u)>1)&(v==.8)] += .16
        u[abs(u)<.3] *= 1+.3*z[abs(u)<.3]
        yield role,m
    m = block(-w,w,.4,.8,-.82,.82)
    m.vertices[:,0] *= 1+.3*m.vertices[:,2]
    yield 'draw',m


def sling(x):
    for d in (-1,1):
        yield "guide",block(x-.4,x+.4,1.3,1.95,*sorted((d*.44,d*.72)))
    yield 'bearer',block(x-.4,x+.4,.5,1.3,-9,9)
    for s in (-1,1):
        z = 8*s
        for d in (-1,1):
            a = x+d*.21
            # Closed rectangular strops: crown over girder, bight under bearer.
            yield 'strop',cut_stock([a-.065,a+.065],[.37,.5,17.2,17.33],
                                    [z-.63,z-.5,z+.5,z+.63],lambda i,j,k: j!=1 or k!=1)


def loft(s):
    def stock(a,b,c,d,e,f):
        return block(a,b,c,d,*sorted((s*e,s*f)))

    for x in range(-36,37,12):
        yield 'mast',stock(x-.48,x+.48,-3,16,7.52,8.48)
        for d in (-1,1):
            if abs(x+d)<36:
                yield 'knee',brace(x,12,8*s,d*2.1,4)
    for x in range(-30,31,12):
        for role,m in scarf():
            yield role,m.apply_translation([x,16,s*8])
    for x in range(-36,37,4):
        for z in (10,22):
            yield 'pile',stock(x-.33,x+.33,-3,13,z-.33,z+.33)
        yield 'tie',stock(x-.31,x+.31,13,13.6,9,23)
        yield 'king',stock(x-.22,x+.22,13.6,22.6,15.76,16.24)
        for d in (-1,1):
            m = stock(x-.22,x+.22,22.6,23.1,*sorted((16,16+7*d)))
            m.vertices[:,1] -= 1.5*abs(m.vertices[:,2]-16*s)
            yield 'blade',m
            yield 'queen',stock(x-.18,x+.18,13.6,18.1,15.82+d*3,16.18+d*3)
        for h in (0,6):
            yield 'joist',stock(x-.22,x+.22,h-.64,h-.22,10.33,21.67)
    for h,z in product((0,6),range(11,22,2)):
        yield "runner",stock(-36,36,h-.22,h,z-.12,z+.12)
    for i,h in product(range(144),(0,6)):
        x = i*.5-36
        yield 'board',stock(x,x+.49,h,h+.16,10.33,21.67)
        for z in (10,22):
            if i%8 not in (0,7):
                yield 'screen',stock(x,x+.24,h+.16,h+(5.58 if z==22 else 1.5),z-.1,z+.1)
    for d in (-1,1):
        for i,j in product(range(148),range(21)):
            x = i*.5-37
            a = 16+d*j/3
            m = stock(x,x+.5,23.1,23.25,*sorted((a,a+d/3)))
            m.vertices[:,1] -= 1.5*abs(m.vertices[:,2]-16*s)
            yield ('clay' if (i+j)%3 else 'oxide'),m
    yield 'ridge',stock(-37,37,23.25,23.62,15.78,16.22)


def members():
    yield 'tide',block(-44,44,-4,-2,-26,26)
    for s in (-1,1):
        yield from loft(s)
    for x in range(-36,37,12):
        yield 'bridge',block(x-.41,x+.41,17.2,18,-8.5,8.5)
        yield 'peak',block(x-.25,x+.25,18,25,-.25,.25)
        for s in (-1,1):
            m = block(x-.25,x+.25,25,25.55,*sorted((0,s*9)))
            m.vertices[:,1] -= .85*abs(m.vertices[:,2])
            yield 'rake',m
    yield 'spine',block(-37,37,25.55,26,-.26,.26)
    for x in range(-21,22,6):
        yield from sling(x)
    for role,m in whaler(True):
        if role not in ('sleep','sole','fold') and not (role=='strake' and m.centroid[2]<0):
            yield role,m
