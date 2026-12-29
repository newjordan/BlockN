"""Takamatsu tide court. Imagined sea castle and moon-viewing galleries, Y up."""
import numpy as np
from . import tenshukaku
from .chichibu import roundwood, spin
from .kigumi import block, mitesaki, sori
from .woolhall import cut_stock
from .garan import place


def sill():
    """Split hinoki seat: mirrored through tunnels, each packed with opposed wedges."""
    for s in (-1,1):
        m = cut_stock([-1.3,-.91,-.67,-.36,.36,.67,.91,1.3], [0,.18,.42,.6], [0,.36,.62],
                      lambda i,j,k:not (i==3 and k==0 or i in (1,5) and j==1))
        yield 'jaw',m.apply_transform(spin(np.pi if s<0 else 0))
    for x in (-.79,.79):
        for d in (-1,1):
            m = block(x-.12,x+.12,.3+min(0,.12*d),.3+max(0,.12*d),-.84,.84)
            v = m.vertices
            mask = v[:,1]==.3
            v[mask,1] += .09*v[mask,2]
            yield 'wedge',m
    yield 'bush',roundwood(.36,.6,0,0,0,.205)


def screen():
    yield 'pivot',roundwood(.2,.6,0,0,0)
    yield 'collar',roundwood(.33,.18,0,.6,0)
    yield 'stem',roundwood(.16,.32,0,.78,0)
    for name,r,bore,depth in [('hoop',2.4,2.23,.26),('gold',2.23,2.15,.18),('paper',2.15,0,.05)]:
        m = roundwood(r,depth,0,-depth/2,0,bore)
        m.vertices[:] = m.vertices[:,[0,2,1]]*[1,-1,1]+[0,3.5,0]
        yield name,m
    for s in (-1,1):
        for j in range(-9,10):
            u = j*.22
            w = np.sqrt(2.15**2-u*u)
            yield 'lattice',block(u-.021,u+.021,3.5-w,3.5+w,.05*s-.025,.05*s+.025)
        for y in (-1.34,-1.18,0,1.18,1.34):
            w = np.sqrt(2.15**2-y*y)
            yield 'bar',block(-w,w,3.46+y,3.54+y,.1*s-.025,.1*s+.025)
    yield 'tip',roundwood(.16,.7,0,5.9,0)


def gallery():
    for z in (-7,-4,0,4,7):
        for x in (-7,-3.6,3.6,7):
            yield 'pile',roundwood(.35,3.38,x,-4,z)
        yield 'sleep',block(-9,9,-.62,-.16,z-.27,z+.27)
        for s in (-1,1):
            x = 7*s
            yield 'mast',block(x-.3,x+.3,0,6.6,z-.3,z+.3)
            if abs(z)==7:
                yield from mitesaki(x,7,z,int(z/7))
        yield 'tie',block(-7.3,7.3,6.6,7,-.24+z,.24+z)
        if abs(z)==4:
            for x in (-3.6,3.6):
                yield from place(sill(),x,z)
                yield from place(screen(),x,z)
                yield 'socket',roundwood(.38,.48,x,6.12,z,.166)
    for j in range(72):
        yield 'board',block(j/4-9,j/4-8.75,-.16,0,-9,9)
    for s in (-1,1):
        for x in (-3.6,3.6):
            yield 'mast',block(x-.3,x+.3,0,6.6,7*s-.3,7*s+.3)
            yield from mitesaki(x,7,7*s,s)
        yield 'plate',block(-8,8,8.8,9,8*s-.3,8*s+.3)
    # Crown posts and paired plates carry the central ridge above the transfer tie.
    for x in (-.86,.86):
        yield 'king',block(x-.16,x+.16,7,13.15,-.16,.16)
    for s in (-1,1):
        for x in (-6,0,6):
            yield 'strut',block(x-.15,x+.15,7,10.25,4*s-.15,4*s+.15)
        yield 'purlin',block(-6.4,6.4,10.25,10.68,4*s-.14,4*s+.14)
    yield from sori(10.8,10,9.6,4.6,8.55,rows=10)
    yield 'ridge',block(-1.35,1.35,13.15,13.6,-.45,.45)
    yield from tenshukaku.hafu(-10,8.91,True)


def walk(length):
    for s in (-1,1):
        x = s*1.68
        yield 'beam',block(x-.15,x+.15,-.55,-.16,0,length)
        yield 'rail',block(x-.1,x+.1,1,1.16,0,length)
        for z in np.linspace(.18,length-.18,2*length):
            yield 'post',block(x-.07,x+.07,0,1,z-.07,z+.07)
        for z in np.arange(1,length,4):
            yield 'pile',roundwood(.24,3.45,x,-4,z)
    for j in range(length*4):
        yield 'board',block(-1.9,1.9,-.16,0,j/4,(j+1)/4)


def members():
    yield 'sea',block(-46,46,-4.5,-2,-68,18)
    yield 'island',block(-17,17,-4,0,-17,15)
    yield from tenshukaku.members()
    yield from place(walk(26),0,-43)
    yield from place(gallery(),0,-52)
    for s in (-1,1):
        for z in (0,-26,-52):
            yield from place(gallery(),30*s,z)
            if z:
                yield from place(walk(8),30*s,z+9)
        yield from place(walk(12),21 if s>0 else -9,-52,1)
