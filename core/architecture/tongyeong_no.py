"""Tongyeong No — conjectural Korean fleet slip, oar terraces and watch pavilion."""
import numpy as np
import trimesh
from .garan import place, slope
from .woolhall import block, cut_stock
from .hakama_shoro import rod


def wings(w=.1):
    """Under- and over-cut wings. A square drift locks both laps into the abacus."""
    if not .06 <= w <= .16:
        raise ValueError('drift radius')
    a = [-1.8,-1,-.32,-w,w,.32,1,1.8]
    for turn,role in enumerate(('jade','azure')):
        m = cut_stock(a,[0,.36,.72],a[2:6],lambda i,j,k:
                      i not in (2,3,4) or (j==turn and (i!=3 or k!=1)))
        x,y,_ = m.vertices.T
        y[:] += (.72-y)*np.maximum(abs(x)-1,0)*.8
        yield from place([(role,m)],0,0,turn)
    b = [-.54,-w,w,.54]
    yield 'abacus',cut_stock(b,[-.38,0],b,lambda i,j,k: (i,k)!=(1,1))
    yield 'drift',block(-w,w,-.38,.72,-w,w)


def roof(n,y,closed):
    def skin(x,z):
        d = np.maximum(abs(x),abs(z))
        return y+.38*np.maximum(n-d,0)+.042*np.maximum(n-d,0)**2 + .21*np.maximum(np.minimum(abs(x),abs(z))-n+2,0)**2
    for i in range(-2*n-5,2*n+5):
        for j in range(-2*n-5,2*n+5):
            r = max(abs(i+.5),abs(j+.5))/2
            if not closed and r<n-3:
                continue
            role = 'gold' if r>n+2 and min(abs(i+.5),abs(j+.5))>2*n else (
                'ridge' if abs(i+.5)==abs(j+.5) else 'kawara')
            yield slope(role,i/2,i/2+.5,j/2,j/2+.5,skin,.22)
    if closed:
        top = skin(0,0)+.22
        for j in range(9):
            a = .96-.1*j
            yield 'gold',block(-a,a,top+.45*j,top+.45*j+.45,-a,a)


def tower():
    yield 'ishi',block(-24,24,0,6,-24,24)
    for k,n in enumerate((20,16,12,8)):
        y = 6+10*k
        for i in range(-3*n,3*n):
            yield 'board',block(-n-.6,n+.6,y,y+.3,i/3-.6 if i==-3*n else i/3,
                                (i+1)/3+(.6 if i==3*n-1 else 0))
        for side in range(4):
            for x in range(-n,n,4):
                for role,m in place(bay(y),x,-n):
                    yield from place([(role,m)],0,0,side)
            for i in range(-n+4,n,4) if n>8 else ():
                # Floor joists spanning from the lower perimeter to the next ring.
                yield from place([('joist',block(i-.19,i+.19,y+9.34,y+10,-n+.32,-n+3.68))],0,0,side)
            # Raised hip ends bear on corner stilts above the lintel.
            yield from place([('gold',block(-n-.16,-n+.16,y+10,y+10.84,-n-.16,-n+.16))],0,0,side)
        if n>8:
            # Continuous inner bents carry the receding storeys down to the quay.
            for i in range(4-n,n,4):
                yield 'girder',block(3.68-n,n-3.68,y+9.34,y+10,i-.32,i+.32)
                for j in range(4-n,n,4):
                    yield 'core',block(j-.32,j+.32,y+.3,y+9.34,i-.32,i+.32)
                    if j<n-4:
                        yield 'brace',rod((j+.32,y+7.4,i),(j+2,y+9.34,i),.15)
        if n==8:
            for i in range(-4,5,4):
                yield 'truss',block(i-.25,i+.25,y+9.34,y+10,-7.68,7.68)
                for j in range(-6,7,2):
                    d = n-max(abs(i),abs(j))
                    yield 'jack',block(i-.2,i+.2,y+10,y+10+.38*d+.042*d*d,j-.2,j+.2)
        yield from roof(n,y+10,n==8)


def bay(y):
    yield 'pillar',block(-.38,.38,y+.3,y+8.24,-.38,.38)
    for role,m in wings():
        yield role,m.apply_translation([0,y+8.62,0])
    yield 'lintel',block(-2,2,y+9.34,y+10,-.32,.32)
    for h in (1.6,6.5,7.9):
        yield 'jade',block(.38,3.62,y+h,y+h+.2,-.12,.12)
    for j in range(15):
        a = .45+.21*j
        yield 'pillar',block(a,a+.09,y+.3,y+1.6,-.06,.06)
        for row in range(4):
            h = y+6.7+.3*row
            yield ('ivory','red','jade','gold','azure')[(abs(j-7)+row)%5],block(a-.06,a+.15,h,h+.3,-.09,.09)


def hull():
    """Transverse frames and longitudinal skin share a flared, rising mould line."""
    def loft(a,b,c,d,e,f):
        m = block(a,b,c,d,e,f)
        x,y,z = m.vertices.T
        x[:] *= (1-.75*(z/29)**4)*(1+.13*y)
        y[:] += 1+3*(z/29)**4
        return m
    for j in range(-29,29):
        for i in range(-6,6):
            yield 'board',loft(i*.6,(i+1)*.6,0,.3,j,j+1)
        for s in (-1,1):
            for i in range(18):
                yield ('red' if i==17 else 'oak'),loft(*sorted((3.6*s,3.84*s)),i*.4,(i+1)*.4,j,j+1)
            if j%2==0:
                yield 'rib',loft(*sorted((3.28*s,3.6*s)),.3,7.2,j,j+.34)
        if j%2==0:
            yield 'rib',loft(-3.28,3.28,.3,.7,j,j+.34)
            yield 'cradle',block(-4,4,0,1+3*(j/29)**4,j,j+.34)


def members():
    yield 'sea',block(-53,53,-2,0,-45,88)
    yield from place(tower(),0,60)
    yield 'ishi',block(-12,12,0,.3,-32,36)
    for role,m in hull():
        yield role,m.apply_translation([0,.3,0])
    for j in range(30):
        yield 'tread',block(-6,6,.3,.3+.19*(j+1),30+j*.2,30.2+j*.2)
    for s in (-1,1):
        for k in range(6):
            x,h = s*(15+5*k),2+2*k
            yield 'ishi',block(x-2.5,x+2.5,0,h,-32,36)
            for j in range(-15,18):
                z = 2*j
                yield 'pillar',block(x-.18,x+.18,h,h+3,z-.18,z+.18)
                yield 'jade',block(x-.16,x+.16,h+2.5,h+2.75,z+.18,z+1.82)
                yield 'rib',rod((x,h,z+.7),(x-2*s,h+7,z+.7),.105)
                blade = block(-.12,.12,-1.2,1.2,-.36,.36)
                blade.apply_transform(trimesh.transformations.rotation_matrix(s*np.arctan(2/7),[0,0,1]))
                yield ('gold','red','azure')[k%3],blade.apply_translation([x-2*s,h+7,z+.7])
