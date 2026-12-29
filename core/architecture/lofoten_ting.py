"""Lofoten winter ting: imagined radial assembly of inverted ship frames, metres Y up."""
from math import tau, tan
import numpy as np
from .woolhall import block, cut_stock
from .hida_school import rotation

BAY = tau/36
EDGE = tan(BAY/2)


def sheer(x):
    return np.interp(x,[3,7,11,15,19,21],[17,16,14,10.5,5,2.65])


def rib():
    """Housed half-depth tongues across the turn of the bilge, two transverse pins."""
    xs = [3,7,9,9.86,10.04,11,11.96,12.14,13,15,19,21]
    ys = [0,.3,.5,.8]
    zs = [-.32,0,.32]
    for side,name in enumerate(('keel','wale')):
        def keep(i,j,k):
            if i<2 or i>=8:
                return side==int(i>=8)
            return side==k and not (j==1 and i in (3,6))
        m = cut_stock(xs,ys,zs,keep)
        m.vertices[:,1] += sheer(m.vertices[:,0])
        yield name,m
    for i in (3,6):
        m = cut_stock(xs[i:i+2],ys[1:3],[-.51,*zs,.51],lambda *p:True)
        m.vertices[:,1] += sheer(m.vertices[:,0])
        yield 'trenail',m


def panel(a,b,y,t,u=-1,v=1,roof=False):
    """Faceted ring: local X is apothem, u and v fractions of half-chord."""
    m = block(a,b,y,y+t,u,v)
    m.vertices[:,2] *= EDGE*m.vertices[:,0]
    if roof:
        m.vertices[:,1] += sheer(m.vertices[:,0])
    return m


def bay(portal):
    yield from rib()
    for z in ((-1.32,1.32) if portal else (0,)):
        yield 'pad',block(18.47,19.53,0,.65,z-.32,z+.32)
        if portal:
            yield 'post',block(18.65,19.35,.65,4,z-.24,z+.24)
    # Bevel the post or spanning lintel against the changing pitch at the eave.
    w = 1.56 if portal else .32
    post = cut_stock([18.65,19,19.35],[4 if portal else .65,5],[-w,w],lambda *p:True)
    x,y,_ = post.vertices.T
    y[y==5] = sheer(x[y==5])
    yield 'lintel' if portal else 'post',post
    for i in range(72):
        a = 3+.25*i
        yield 'lath',panel(a,a+.25,.8,.12,roof=True)
        for j in range(6):
            yield ('tar','pine','tar','sea')[(i+j//3)%4],panel(
                a,a+.245,.92,.08,-1+j/3,-.67+j/3,True)
    # Compression ring, slatted smoke lantern and pitched hood.
    yield 'band',panel(2.58,3,16.55,1.4)
    yield 'post',panel(2.65,2.93,17.95,2.05,-.38,.38)
    for j in range(4):
        yield 'gold',panel(2.94,3.08,18.16+.45*j,.14)
        yield 'arm',panel(2.79,2.94,18.16+.45*j,.14,-.25,.25)
    yield 'band',panel(2.5,3.2,20,.32)
    for j in range(16):
        a = .1+.25*j
        m = panel(a,a+.25,20.32,.21)
        m.vertices[:,1] += 1.2*np.maximum(0,3.35-m.vertices[:,0])
        yield 'sea' if j%3 else 'gold',m
    for j in range(76):
        yield 'board',panel(.1+.2375*j,.3375+.2375*j,.32,.18)
    for j in range(14):
        y = .5+.29*j
        for s in (-1,1):
            yield 'red',panel(18.15,18.38,y,.29,*sorted([s*(.77 if portal and j<11 else 0),s]))
    if portal:
        for j in range(5):
            yield 'pad',panel(18.15+j*.65,18.8+j*.65,0,.5-.1*j,-.55,.55)
        return
    for j in range(10):
        a = 6+j
        yield 'bench',panel(a,a+.95,.5,.16*j+.28)
        yield 'seat',panel(a,a+.55,.78+.16*j,.15)
        yield 'gold',panel(a+.55,a+.6,.78+.16*j,.15)
    for j in range(9):
        yield 'post',panel(18.03,18.15,.5,4.06,-1+2*j/9,-.94+2*j/9)


def members():
    kits = {p:list(bay(p)) for p in (False,True)}
    for i in range(36):
        turn = rotation(i*BAY)
        for role,m in kits[i%6==0]:
            yield role,m.copy().apply_transform(turn)
        yield 'hearth',panel(2,2.7,.5,.54).apply_transform(turn)
    yield 'spire',block(-.15,.15,24.43,26,-.15,.15)
