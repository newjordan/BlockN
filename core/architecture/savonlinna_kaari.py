"""Kaari — imagined Finnish church-boat regatta slips. Inverted hull roofs, Y up."""
from math import pi
import numpy as np
from .woolhall import block, cut_stock, brace


N = 24


def cradle(t=.09):
    """Four metre ridge repeat. Two staggered square drifts lock keel into fork."""
    xs = [-.55,-.29,.29,.55]
    ys = [-1,0,.32-t,.32+t,.86-t,.86+t,1.18]
    zs = [-.51,-.21-t,-.21+t,.21-t,.21+t,.51]
    def wood(j,k):
        return (j,k) not in ((2,1),(4,3))
    yield 'fork',cut_stock(xs,ys,zs,lambda i,j,k: j==0 or (i!=1 and wood(j,k)))
    yield 'keel',cut_stock(xs[1:3],ys[1:]+[1.64],[-2,*zs[1:-1],2],
                          lambda i,j,k: wood(j+1,k))
    for y,z in ((.32,-.21),(.86,.21)):
        yield 'drift',block(-.8,.8,y-t,y+t,z-t,z+t)


def width(z,r):
    return r*(1-.72*(z/42)**4)


def skin(stock,k,z,r):
    """Map radial stock to common station lines, indexing laps in fractional strakes."""
    m = stock.copy()
    a,d,w = m.vertices.T.copy()
    theta = (k+a)*pi/(2*N)
    m.vertices[:] = np.column_stack((.55+(width(w+z,r)+d)*np.sin(theta),
                                     10+(r+d)*np.cos(theta),w+z))
    return m


def roof(r):
    # Outer lip overlaps the following board's recessed inner land.
    plank = cut_stock([0,.22,1,1.22],[0,.09,.18],[0,4],
                      lambda i,j,k: i==1 or i==2*j)
    rib = block(0,1,-.44,0,-.17,.17)
    for z in range(-42,42,4):
        for k in range(N):
            p = skin(plank,k,z,r)
            b = skin(rib,k,z+2,r)
            for s in (1,-1):
                yield ('copper' if k%6==0 else 'tar' if k%2 else 'pine'),p.copy().apply_scale([s,1,1])
                yield 'rib',b.copy().apply_scale([s,1,1])


def slip(r):
    yield from roof(r)
    joint = list(cradle())
    for z in range(-40,41,4):
        for role,m in joint:
            yield role,m.copy().apply_translation([0,10+r-1.3,z])
        w = width(z,r)+.33
        for s in (-1,1):
            yield "cap",block(*sorted((s*.29,s*.55)),10+r-.12,10+r+.34,z-2,z+2)
        yield 'king',block(-.44,.44,10,10+r-2.3,z-.38,z+.38)
        yield 'tie',block(-w-.48,w+.48,9.25,10,z-.36,z+.36)
        for s in (-1,1):
            x = s*w
            yield 'mast',block(x-.35,x+.35,0,9.25,z-.35,z+.35)
            yield 'knee',brace(x,6.25,z,-s*min(w*.65,3),3)
            yield 'strut',brace(x*.83,10,z,-x*.83+s*.44,r*.58)
            if z<40:
                m = block(-.12,.12,1,9,z-.13,z+.13)
                a,b,c = m.vertices.T
                a[:] += x+s*(width(z+4,r)-width(z,r))*(b-1)/8
                c[:] += (b-1)/2
                yield 'wind',m
    for s in (-1,1):
        for i in range(280):
            z = -42+.3*i
            yield 'deck',block(*sorted((s*2,s*(r+1.5))),-.31,0,z,z+.296)
        for x in (2.45,r*.6,r+1):
            yield 'beam',block(s*x-.25,s*x+.25,-.8,-.31,-42,42)
            for z in range(-40,41,4):
                yield 'pile',block(s*x-.34,s*x+.34,-5,-.8,z-.34,z+.34)
        for i in range(2):
            x = s*(r+1.26-i*.42)
            yield 'stand',block(x-.21,x+.21,0,1.05-i*.48,-42,42)
    # Three long rowing boats, paired oars shipped inboard.
    for z in (-26,0,26):
        for j in range(-10,11):
            w = 1.32-.009*j*j
            yield 'sole',block(-w,w,-2.4,-2.22,z+j-.5,z+j+.5)
            yield 'seat',block(-w,w,-1.65,-1.54,z+j-.14,z+j+.14)
            for s in (-1,1):
                for k in range(5):
                    y = -2.22+k*.23
                    yield 'red' if k<4 else 'white',block(s*w-.08,s*w+.08,y,y+.23,z+j-.5,z+j+.5)
                if j in (-8,-5,-2,1,4,7):
                    yield 'oar',block(s*.65-.04,s*.65+.04,-1.54,-1.45,z+j-1.5,z+j+1.5-.015)


def members():
    yield 'lake',block(-48,48,-6,-2,-53,53)
    for x,r in ((-26,9),(0,13),(26,9)):
        for role,m in slip(r):
            yield role,m.apply_translation([x,0,0])
    yield 'quay',block(-37,37,-1,0,42,48)
    for x in range(-36,37,3):
        for z in (43,47):
            yield 'pile',block(x-.34,x+.34,-5,-1,z-.34,z+.34)
