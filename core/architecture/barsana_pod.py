"""Bârsana processional crossing, imagined in Maramureș oak. Y up, metres."""
import numpy as np
from .kigumi import block, solid, _U, _V, _W
from .woolhall import cut_stock, brace
from .iza_skit import needle


RIBS = (-4.5,-1.5,1.5,4.5)


def level(x):
    return -5-x*x/120


def panel(x,z):
    """Shear an entire double-pinned lap into the secant frame of one bay."""
    a,b = level(x-2),level(x+2)
    edges = [-.19,-.13,-.05,.05,.13,.19]
    long = [-2,*edges,2]
    depth = [-.3,0,.3]
    def shape(m):
        u,v,w = m.vertices.T.copy()
        dx = np.where(abs(u)==2,u,np.where(abs(v)==2,-v,u-v))
        # Plumb end cuts: keep constant width perpendicular to each diagonal.
        h = np.where(abs(u)==2,dx+2*v,np.where(abs(v)==2,2*u-dx,u+v))
        m.vertices[:] = np.column_stack((x+dx,(a+b)/2+dx*(b-a)/4+h,z+w))
        return m
    yield 'rise',shape(cut_stock(long,edges,depth,lambda i,j,k:
        i in (0,6) or k==0 and not (i==j+1 and j in (1,3))))
    yield 'fall',shape(cut_stock(edges,long,depth,lambda i,j,k:
        j in (0,6) or k==1 and not (j==i+1 and i in (1,3))))
    for i in (1,3):
        p,q = edges[i:i+2]
        yield 'pin',shape(block(p,q,p,q,-.42,.42))
    for sign in (-1,1):
        y = a+(b-a)*_U+sign*2.38
        yield 'chord',solid(np.column_stack((x-2+4*_U,y+.56*(_V-.5),z+.84*(_W-.5))))


def portal(x):
    for s in (-1,1):
        for t in (-1,1):
            u,v = x+5*s,5*t
            yield 'mast',block(u-.42,u+.42,0,18,v-.42,v+.42)
            yield 'knee',brace(u,8,v,-s*3,3)
            yield from needle(u,v,18,.96,6,14)
        for j in range(11):
            u = x+j-5
            for p,q in [(u,5*s),(x+5*s,j-5)]:
                yield 'arcade',block(p-.14,p+.14,14,18,q-.14,q+.14)
        for j in range(8):
            y = 11+.375*j
            yield 'shaft',block(x-5,x+5,y,y+.375,5*s-.22,5*s+.22)
            yield 'shaft',block(x+5*s-.22,x+5*s+.22,y,y+.375,-5,5)
    for y in (10.65,17.65):
        for j in range(24):
            yield 'board',block(x-6+j*.5,x-5.5+j*.5,y,y+.35,-6,6)
    yield from needle(x,0,18,5,23,60)


def members():
    for s in (-1,1):
        for j in range(12):
            w = 44+.36*j
            yield 'hill',block(*sorted((s*w,s*65)),-36+3*j,-33+3*j,-11,11)
        yield from portal(s*54)
    yield 'water',block(-44,44,-36,-35,-14,14)
    for x in range(-46,48,4):
        for z in RIBS:
            yield from panel(x,z)
    for x in range(-48,49,4):
        y = level(x)
        for z in RIBS:
            yield 'spandrel',block(x-.25,x+.25,y+2.66,-.8,z-.26,z+.26)
        for h in (y-2.1,y+2.1):
            yield 'binder',block(x-.22,x+.22,h-.23,h+.23,-5.1,5.1)
        yield 'tie',block(x-.27,x+.27,-.8,-.36,-5.6,5.6)
        for s in (-1,1):
            z = s*4.5
            yield 'post',block(x-.18,x+.18,0,5,z-.18,z+.18)
            for t in (-1,1):
                yield 'knee',brace(x,3.4,z,1.52*t,1.6)
            m = brace(4.5*s,5,x,-4.5*s,4)
            m.vertices[:] = m.vertices[:,[2,1,0]]*[-1,1,1]
            yield 'rafter',m
        yield 'tie',block(x-.16,x+.16,5,5.32,-5,5)
        yield 'king',block(x-.14,x+.14,5.32,9,-.14,.14)
    for i in range(-10,11):
        yield 'stringer',block(-48,48,-.36,-.16,.5*i-.1,.5*i+.1)
    for i in range(-120,120):
        yield 'board',block(i*.4,i*.4+.399,-.16,0,-5.4,5.4)
    for s in (-1,1):
        z = s*4.5
        for y in (1.2,4.98):
            yield 'plate',block(-59,59,y,y+.2,z-.18,z+.18)
        for i in range(-236,236):
            yield 'pale',block(i*.25,i*.25+.12,0,1.2,z-.07,z+.07)
        for j in range(27):
            d = j+(_W if s<0 else 1-_W)
            for i in range(-192,192):
                role = 'copper' if j in (0,5,25) else ('ash' if (i+j*3)%7<2 else 'slate')
                yield role,solid(np.column_stack(((i+_U)/4,4.2+d*.18+.14*_V,s*(5.4-.2*d))))
    yield 'ridge',block(-48,48,9,9.4,-.16,.16)
