"""Hida Ito — imagined Takayama festival playhouse. Metres, Y up."""
import numpy as np
from .chichibu import roundwood
from .garan import place
from .gion_ogi import box_gallery
from .kigumi import block, mitesaki, sori
from .woolhall import cut_stock


PICKS = (-8,-3,3,8)
SIDES = (-1,1)


def journal():
    """Split eight-flat bore. Lower horns pass through lid, keyed across grain."""
    x = [-.55,-.32,.32,.55]
    z = [-1.3,-1.1,-1.04,-.8,-.74,-.43,-.18,.18,.43,.74,.8,1.04,1.1,1.3]
    def shape(m):
        u,v,w = m.vertices.T
        corner = np.isclose(abs(v),.43)&np.isclose(abs(w),.43)
        v[corner] *= .18/.43
        mask = np.isclose(v,.98)
        v[mask] += .09*u[mask]*np.sign(w[mask])
        return m
    yield 'saddle',shape(cut_stock(x,[-.8,-.43,0,.8,.98,1.2],z,
        lambda i,j,k: j==0 or j==1 and not 5<=k<=7 or j>=2 and i==1 and k in (1,2,3,9,10,11) and not (j==3 and k in (2,10))))
    yield 'lid',shape(cut_stock(x,[0,.43,.8],z,
        lambda i,j,k: not (i==1 and k in (1,2,3,9,10,11) or j==0 and 5<=k<=7)))
    for s in SIDES:
        yield 'wedge',shape(block(-.92,.92,.8,.98,s*.92-.12,s*.92+.12))


def spindle(s):
    def shaft(r,x,h,bore=0):
        m = roundwood(r,h,0,x,0,bore)
        m.vertices[:,[0,1]] = m.vertices[:,[1,0]]*[1,-1]
        return m.apply_translation([0,14,s*3])
    yield 'axle',shaft(.42,-15,30)
    for x in PICKS:
        yield 'drum',shaft(.67,x-.45,.9,.42)
        for d in SIDES:
            yield 'flange',shaft(.89,x+d*.52-.07,.14,.42)
    for d in SIDES:
        yield 'wheel',shaft(1.36,d*14.82-.11,.22,1.12)
        for i in range(12):
            m = block(-.09,.09,.42,1.12,-.07,.07)
            a = i*np.pi/6
            c,t = np.cos(a),np.sin(a)
            m.vertices[:,1:] = m.vertices[:,1:] @ [[c,t],[-t,c]]
            yield 'spoke',m.apply_translation([d*14.82,14,s*3])


def loft():
    for s in SIDES:
        z = 2.3*s
        yield 'beam',block(-9,9,10.6,11,z-.18,z+.18)
    for x in np.arange(-9,9,.2):
        yield 'slat',block(x,x+.15,10.43,10.6,-2.6,2.6)
    for i in range(-4,5):
        x = 2*i
        yield 'string',roundwood(.022,.93,x,9.5,0)
        yield 'hair',roundwood(.37,.18,x,9.32,0)
        yield 'face',roundwood(.31,.49,x,8.83,0)
        for s in SIDES:
            yield 'eye',block(x+.12*s-.04,x+.12*s+.04,9.1,9.17,-.32,-.27)
            yield 'foot',block(x+.22*s-.12,x+.22*s+.12,7,7.5,-.36,.12)
            h = 8.3+s*.22*np.sin(i)
            yield 'string',roundwood(.018,10.43-h,x+s*.8,h,0)
            yield 'sleeve',block(min(x,x+s*.88),max(x,x+s*.88),h-.39,h,-.22,.22)
        for j in range(10):
            w = .53-.024*j
            yield ('gold' if j in (3,9) else 'indigo' if i%2 else 'red'),block(
                x-w,x+w,7.5+.133*j,7.5+.133*(j+1),-w*.67,w*.67)


def machinery():
    for s in SIDES:
        for x in (-14,-10,10,14):
            yield 'mast',block(x-.55,x+.55,0,13.2,3*s-1.3,3*s+1.3)
            for role,m in journal():
                yield role,m.apply_translation([x,14,s*3])
        yield from spindle(s)
        for x in PICKS:
            yield 'line',roundwood(.03,3,x,11,2.3*s)
    yield from loft()


def members():
    yield from machinery()
    yield from place(box_gallery(28,9,3),0,19)
    for s in SIDES:
        yield from place(box_gallery(16,6,2),s*26,-7,1)
        for x in range(-16,17,4):
            z = 7*s
            yield 'pillar',roundwood(.44,16.2,x,0,z)
            yield from mitesaki(x,16.2,z,s)
            for j in range(5):
                h = 12+j*.81
                yield 'lamp',roundwood(.32,.76,x,h,z+s)
            yield 'cord',roundwood(.03,.15,x,16,z+s)
        yield 'purlin',block(-18,18,17.7,18,z-.3,z+.3)
    for x in range(-16,17,4):
        yield 'tie',block(x-.21,x+.21,17.3,17.7,-7,7)
        if abs(x)<=8:
            yield 'king',block(x-.19,x+.19,17.7,23.9,-.2,.2)
    yield from sori(20,10,9.8,6,18,rows=18)
    yield 'ridge',block(-10.2,10.2,23.9,24.6,-.36,.36)
    for j in range(72):
        z = -9+.2*j
        yield 'stage',block(-9.8,9.8,0,1.6,z,z+.199)
    for s in SIDES:
        for j in range(14):
            y,z = .24*j,-11-j
            yield 'riser',block(9*s-8,9*s+8,0,y+.24,z,z+1)
            for k in range(-7,8):
                x = 9*s+k
                yield 'seat',block(x-.46,x+.46,y+.24,y+.48,z+.16,z+.72)
