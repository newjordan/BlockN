"""Røros winter peal. Imagined stave court with three bells per loft, Y up."""
import numpy as np
import trimesh
from .chichibu import spin, roundwood
from .woolhall import block, brace, cut_stock
from .kigumi import solid, _U, _V, _W


def cheeks():
    """Dropped cap with two haunches buried and pinned below the journal split."""
    arc = .32*np.sin(np.linspace(-np.pi/2,np.pi/2,25))
    z = [-1,-.84,-.74,-.60,-.50,*arc,.50,.60,.74,.84,1]
    x = [-.36,-.17,.17,.36]
    y = [-.85,-.72,-.62,-.46,0,.64]
    for sign,role in [(-1,'seat'),(1,'cap')]:
        def keep(i,j,k):
            tongue = i==1 and j>=1 and (1<=k<=3 or 30<=k<=32)
            return ((j==4 or tongue)==(sign==1)) and not (j==2 and k in (2,31))
        m = cut_stock(x,y,z,keep)
        _,v,w = m.vertices.T
        seam = (v==0)&(abs(w)<=.32)
        v[seam] = sign*np.sqrt(np.maximum(0,.32**2-w[seam]**2))
        yield role,m
    for s in (-1,1):
        yield 'trenail',block(-.46,.46,-.62,-.46,s*.67-.07,s*.67+.07)


def bell():
    yield 'headstock',block(-2,2,-.46,.46,-.43,.43)
    for s in (-1,1):
        pin = roundwood(.316,1,0,2,0)
        yield 'journal',pin.apply_transform(trimesh.transformations.rotation_matrix(-s*np.pi/2,[0,0,1]))
    # Hollow flared sound bow with two raised fillets, closed at the crown.
    profile = [(0,-1.12),(.72,-1.12),(.92,-1.46),(1.14,-2.85),(1.54,-3.52),
               (1.76,-3.52),(1.76,-3.4),(1.49,-3.12),(1.52,-3.04),(1.42,-2.98),
               (1.13,-1.42),(1.18,-1.37),(1.17,-1.30),(1.06,-1.29),(.81,-.96),(0,-.96)]
    shell = trimesh.creation.revolve(profile,sections=48)
    yield 'bronze',shell.apply_transform(trimesh.transformations.rotation_matrix(-np.pi/2,[1,0,0]))
    yield 'crown',roundwood(.41,.5,0,-.96,0)
    yield 'stem',roundwood(.08,2.2,0,-3.32,0)
    yield 'hammer',roundwood(.29,.55,0,-3.87,0)
    for s in (-1,1):
        for role,m in cheeks():
            yield role,m.apply_translation([2.5*s,0,0])
        yield 'prop',block(2.5*s-.36,2.5*s+.36,-6,-.85,-1,1)


def facade(top):
    for x in range(-10,11,5):
        yield 'mast',block(x-.33,x+.33,0,10,9.67,10.33)
        for s in (-1,1):
            if abs(x+s*5)<=10:
                yield 'knee',brace(x+s*.33,4,10,s*1.95,3.5)
    yield 'plate',block(-10,10,7.5,8,9.66,10.34)
    for j in range(80):
        x = -10+.25*j
        yield 'stave',block(x,x+.245,0,2.4,10.34,10.5)
        yield 'batten',block(x-.03,x+.03,0,2.4,10.5,10.56)
    yield 'rail',block(-10,10,2.4,2.61,10.31,10.62)
    for j in range(40):
        yield 'tail',block(j*.5-10,j*.5-9.84,7.72,8,10.34,12.7)
    for row in range(23 if top else 4):
        t = row+_V
        z = 13-t*.75 if row<4 else 10-(t-4)*.52
        y = 8+.5*t if row<4 else 10+(t-4)*1.12
        for j in range(32):
            yield 'snow' if row%5==3 else 'shake',solid(np.column_stack((((j+_U)/16-1)*z,y+.17*_W,z)))


def tower(n):
    for level in range(n):
        y = level*10
        for j in range(4):
            for role,m in facade(level==n-1):
                yield role,m.apply_transform(spin(j*np.pi/2)).apply_translation([0,y,0])
        for i in range(80):
            yield 'board',block(-10,10,y-.27,y,i*.25-10,i*.25-9.751)
        for x in (-6,0,6):
            for role,m in bell():
                yield role,m.apply_translation([x,y+6,0])
            for s in (-1,1):
                a = x+2.5*s
                yield 'summer',block(a-.35,a+.35,y-.96,y-.27,-10,10)
    y = n*10+21
    yield 'spire',roundwood(.23,5,0,y,0)
    yield 'vane',block(-1.35,1.35,y+3,y+3.33,-.12,.12)


def members():
    yield 'ice',block(-84,84,-1.45,-1,-35,35)
    for j in range(-2,3):
        x,z = 33*j,10*abs(j)-10
        yield 'ishi',block(x-11,x+11,-1.6,-.27,z-11,z+11)
        for role,m in tower(7-2*abs(j)):
            yield role,m.apply_translation([x,0,z])
