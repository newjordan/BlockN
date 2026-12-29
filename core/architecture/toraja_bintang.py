"""Bintang: speculative Toraja-inspired star village. Jackfruit forks, bamboo sails."""
from math import pi
import numpy as np
from trimesh.transformations import rotation_matrix
from .woolhall import cut_stock, block, brace
from .garan import slope, place


def height(z):
    # Two-metre straight chords; no change of pitch inside a fork.
    nodes = np.arange(-19,20,2)
    return np.interp(z,nodes,16+14*(abs(nodes)/19)**3)


def saddle(p=.1):
    """Pin the rising ridge through both cheeks. Oblique bores oppose withdrawal."""
    if not .06 <= p <= .14:
        raise ValueError('peg half width')
    levels = [-1.6,-1-p,-1+p,-.5]
    def seat(a):
        return [a-.75,a-.36-p,a-.36+p,a+.36-p,a+.36+p,a+.75]

    def shape(m):
        x,y,z = m.vertices.T
        # Back each peg out in the opposite direction of rake to its mate.
        bore = abs(y+1)<.2
        y[bore] += .18*x[bore]*np.sign(abs(z[bore])-12)*np.sign(z[bore])
        top = y<0
        y[top] += height(z[top])
        return m

    stations = sorted([*range(-19,20,2),*seat(-12),*seat(12)])
    holes = {stations.index(a+d-p) for a in (-12,12) for d in (-.36,.36)}
    yield 'spine',shape(cut_stock([-.32,.32],levels,stations,
                        lambda i,j,k:not (j==1 and k in holes)))
    for a in (-12,12):
        # Stock bottom is held at +.45; use a negative local datum then reset it.
        fork = cut_stock([-.76,-.32,.32,.76],[-20,*levels],seat(a),
                         lambda i,j,k:j==0 or (i!=1 and not (j==2 and k in (1,3))))
        fork.vertices[fork.vertices[:,1]==-20,1] = .45
        yield 'fork',shape(fork)
        for d in (-.36,.36):
            yield 'peg',shape(block(-1,1,-1-p,-1+p,a+d-p,a+d+p))
        yield 'pad',block(-1,1,0,.45,a-1,a+1)


def house():
    yield from saddle()
    for a in range(-10,11,5):
        yield 'joist',block(-6,6,3.3,3.8,a-.24,a+.24)
        for x in (-5,0,5):
            yield 'pad',block(x-.6,x+.6,0,.4,a-.6,a+.6)
            yield 'stilt',block(x-.33,x+.33,.4,3.3,a-.33,a+.33)
            for s in (-1,1):
                if abs(x+s*2)<6:
                    yield 'knee',brace(x+s*.44,1.5,a,s*1.56,1.8)
        for x in (-5,5):
            yield 'post',block(x-.24,x+.24,4,height(a)-5.24,a-.24,a+.24)
    for i in range(48):
        yield 'board',block(i/4-6,i/4-5.752,3.8,4,-10.5,10.5)
    for x in (1.35,3.35):
        yield slope('stringer',x-.12,x+.12,-16.26,-10.5,lambda x,z:3.6+(z+10.5)*.625,.2)
    for j in range(20):
        z = -10.5-.32*j
        yield 'tread',block(1.1,3.6,3.8-.2*j,4-.2*j,z-.32,z)
    for s in (-1,1):
        for j in range(10):
            for i in range(-10,10):
                dye = ('coal','ochre','scarlet','ivory','scarlet','coal')[(j+abs(i))%6]
                yield dye,block(s*5-.12,s*5+.12,4+.6*j,4.59+.6*j,i,i+.99)
        # Gable field of nested stepped triangles, central entrance left open.
        for i in range(-12,12):
            for j in range(24-int(abs(i+.5))):
                if j<7 and abs(i+.5)<8:
                    continue
                dye = ('coal','scarlet','ivory','ochre','coal')[(int(abs(i+.5))+j//2)%5]
                yield dye,block(i*.5,i*.5+.49,4+.5*j,4.5+.5*j,s*10-.14,s*10+.14)
        for a in range(-19,19,2):
            def roof(x,z):
                return height(z)-np.maximum(0,abs(x)-.76)
            for b in (a,a+1):
                yield slope('crown',*sorted((0,.76*s)),b,b+.24,lambda x,z:height(z)-.5,.5)
                yield slope('rib',*sorted((.76*s,8*s)),b,b+.24,lambda x,z:roof(x,z)-.5,.5)
                for i in range(32):
                    dye = 'ochre' if i==31 or abs(b+.5)>18 else ('reed','bamboo','straw')[(i+b//4)%3]
                    yield slope(dye,*sorted((s*i/4,s*(i+1)/4)),b,b+1,roof,.34)
            yield slope('runner',5*s-.18,5*s+.18,a,a+2,lambda x,z:roof(x,z)-1,.5)


def members():
    yield 'earth',block(-62,62,-.5,0,-62,62)
    for i in range(8):
        turn = rotation_matrix(i*pi/4,[0,1,0])
        for role,m in place(house(),0,41):
            yield role,m.apply_transform(turn)
        # Fan-cut boards meet at the eight mitres of the stepped dance ring.
        for j in range(20):
            r = 5+.5*j
            m = block(-1,1,0,2-.1*j,r,r+.5)
            m.vertices[:,0] *= np.tan(pi/8)*m.vertices[:,2]
            yield ('ochre' if j%2 else 'scarlet'),m.apply_transform(turn)
        m = block(-1,1,0,2,.01,5)
        m.vertices[:,0] *= np.tan(pi/8)*m.vertices[:,2]
        yield 'hearth',m.apply_transform(turn)
