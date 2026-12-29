"""Ise Koro: imaginary renewal muster. Loose rollers, ideal circular rolling in X."""
import numpy as np
from .ise import members as courts
from .bonsho import rod
from .woolhall import block, cut_stock

SITES = [(x,z) for z in (-31,-41) for x in (-42,-16,10,36)]
SEATS = (-4,0,4)


def frame(draft=.04):
    """Thread three stretchers across both skids, drop six expanding-head keys."""
    X = [-6]+[a+b for a in SEATS for b in (-.4,-.12,.12,.4)]+[6]
    Y = [.8,.96,1.24,1.4]
    Z = [-2.2,-1.9,-1.62,-1.38,-1.1,1.1,1.38,1.62,1.9,2.2]
    def taper(m):
        x,y,_ = m.vertices.T
        for a in SEATS:
            sel = np.isclose(abs(x-a),.12)
            x[sel] += np.sign(x[sel]-a)*draft*(y[sel]-1.1)
        return m
    for k in (1,5):
        yield 'skid',taper(cut_stock(X,Y,Z[k:k+4],lambda i,j,l:
                                     not (j==1 and i%4 or i%4==2 and l==1)))
    for n,a in enumerate(SEATS):
        yield 'stretcher',taper(cut_stock(X[4*n+1:4*n+5],Y[1:3],Z,
                                          lambda i,j,k:i!=1 or k not in (2,6)))
        for b in (-1.5,1.5):
            yield 'drive',taper(block(a-.12,a+.12,.8,1.7,b-.12,b+.12))
        yield 'bed',block(a-.4,a+.4,1.4,1.7,-1.32,1.32)
        for s in (-1,1):
            yield 'stop',block(a-.4,a+.4,1.7,2.84,s*1.16-.16,s*1.16+.16)


def sledge():
    yield 'trunk',rod([-7,2.7,0],[7,2.7,0],1)
    yield from frame()
    for s in (-1,1):
        yield 'seal',rod([7*s,2.7,0],[7.04*s,2.7,0],.64)
        for j in range(9):
            x = s*(5+.08*j)
            yield 'binding',rod([x,2.7,0],[x+.075,2.7,0],1.04)
        yield 'tow',rod([6,1.2,s*1.5],[10,1.2,0],.07)


def groups():
    for i,(x,z) in enumerate(SITES):
        yield i,np.array([x,0,z]),sledge()
        for a in range(-3,7):
            wheel = [('roller',rod([0,0,-2.4],[0,0,2.4],.4))]
            for s in (-1,1):
                wheel.append(('stripe',block(-.05,.05,-.08,.36,2.4*s-.02,2.4*s+.02)))
            yield i,np.array([x+a,.4,z]),wheel


def stroke(t,i):
    return sum(1-np.cos(np.pi*np.clip((t-.18*(i%4)-j*2.5)/2,0,1)) for j in range(3))


def moving():
    for _,p,stream in groups():
        for r,m in stream:
            yield r,m.apply_translation(p)


def members():
    yield from courts()
    yield 'gravel',block(-55,55,-.6,-.18,-49,-27)
    yield "gravel",block(-55,55,-.6,0,-27,26)
    for z in (-31,-41):
        for j in range(440):
            a = j/4-55
            yield 'way',block(a,a+.25,-.18,0,z-3,z+3)
    for z in (-36,-46):
        for x in range(-52,53,4):
            h = 9+2*np.cos(x*np.pi/26)
            yield 'pole',block(x-.1,x+.1,-.18,h,z-.1,z+.1)
            yield 'gold',block(x-.14,x+.14,h,h+.3,z-.14,z+.14)
            yield 'yard',block(x,x+2,h-.3,h-.2,z-.06,z+.06)
            for j in range(50):
                y = h-.3-j*.1
                m = block(x+.1,x+1.9,y-.1,y,z-.02,z+.02)
                m.vertices[:,2] += .24*np.sin(3*(m.vertices[:,1]-h+.3))
                yield 'gold' if j in (4,5,40,41) else ('white' if x%8 else 'beni'),m
    yield from moving()
