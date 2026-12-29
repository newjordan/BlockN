"""Aki Mai: speculative floating bugaku halls off Itsukushima, metres Y up.
Two pinned ends; free surge of each pontoon accommodates a prescribed tide.
"""
import numpy as np
from .itsukushima import platform, sanctuary, offshore, fence, gallery
from .garan import place
from .kigumi import block, sori, mitesaki
from .woolhall import cut_stock
from .dalarna_resning import spindle


def cradle():
    """Integral horns pass up through the lid. Cross-drive tapered cotters."""
    x = [-.32,-.16,.16,.32]
    y = [-.54,-.3,0,.3,.46,.62,.78]
    z = [-.82,-.74,-.68,-.52,-.46,-.3,.3,.46,.52,.68,.74,.82]
    def taper(m):
        u,v,_ = m.vertices.T
        top = np.isclose(v,.62)
        v[top] += .11*u[top]
        return m
    for lid in (False,True):
        def keep(i,j,k):
            if k==5 and j in (1,2):
                return False
            if i==1 and k in (1,2,3,7,8,9):
                return not lid and not (j==4 and k in (2,8))
            return 2<=j<4 if lid else j<2
        yield 'lid' if lid else 'fork',taper(cut_stock(x,y,z,keep))
    for k in (2,8):
        yield 'cotter',taper(block(-.44,.44,.46,.62,*z[k:k+2]))
    m = spindle(.3,-.32,.32,.21)
    v = m.vertices[:,1:]
    outer = np.linalg.norm(v,axis=1)>.27
    v[outer] *= .3/abs(v[outer]).max(1)[:,None]
    yield 'liner',m


def bearings(z):
    for x in (-2.6,2.6):
        yield from place(cradle(),x,z)
        yield 'shoe',block(x-.34,x+.34,-.94,-.54,z-.84,z+.84)


def bridge():
    for z in (0,-12):
        yield 'pivot',spindle(.2,-3.04,3.04).apply_translation([0,0,z])
        sleeve = spindle(.29,-2,2,.2)
        sleeve.vertices[:,2] = np.clip(sleeve.vertices[:,2],-.26,.26)
        yield "sleeve",sleeve.apply_translation([0,0,z])
    for x in (-1.8,-.6,.6,1.8):
        yield 'girder',block(x-.12,x+.12,-.26,.12,-11.74,-.26)
    for i in range(58):
        yield 'plank',block(-2,2,.12,.28,max(-11.74,-.4-i/5),min(-.26,-.2-i/5))
    for s in (-1,1):
        yield from elevated(fence(10),1.88*s,.28,-11,1)


def elevated(parts,x,h,z,turn=0):
    for r,m in place(parts,x,z,turn):
        yield r,m.apply_translation([0,h,0])


def pontoon():
    yield from bearings(-12)
    for x in (-2.6,2.6):
        yield "spur",block(x-.34,x+.34,-1.36,-.94,-12.88,-11.16)
    for i in range(-9,10):
        yield 'float',block(i-.47,i+.47,-2.54,-1.36,-31,-11.16)
    for i in range(10):
        z = -13.1-1.95*i
        yield 'keelson',block(-10,10,-1.36,-.94,z-.22,z+.22)
    for i in range(-9,10):
        yield 'joist',block(i-.14,i+.14,-.94,-.42,-31.2,-12.84)
    for i in range(19):
        z = -13-1*i
        yield 'sleeper',block(-10,10,-.42,-.14,z-.14,z+.14)
    for i in range(80):
        yield 'boards',block(i/4-10,i/4-9.75,-.14,0,-31.2,-12.84)
    yield 'step',block(-2,2,-.42,.12,-12.84,-12.32)
    yield 'dais',block(-5,5,0,.28,-27,-17)
    for i in range(20):
        for j in range(20):
            yield 'brocade' if (i+j)%2 else 'silk',block(i/2-5,i/2-4.5,.28,.31,-27+j/2,-26.5+j/2)
    for s in (-1,1):
        for x in (-8,-4,4,8):
            z = -22+s*7
            yield 'pillar',block(x-.24,x+.24,0,5,z-.24,z+.24)
            yield from mitesaki(x,5,z,s)
        yield 'plate',block(-9,9,6.8,7.18,z+.9*s-.19,z+.9*s+.19)
        yield from place(fence(18),s*9.6,-31,1)
    for x in range(-8,9,2):
        yield 'tie',block(x-.13,x+.13,7.18,7.5,-30.6,-13.4)
        for j in range(8):
            yield 'coffer',block(x-.96,x+.96,7.5,7.6,-30+j*2,-28.04+j*2)
    for i in range(-6,7,2):
        for j in range(-6,7,2):
            t = min(1,(11-max(abs(i)-1,abs(j)))/10.99)
            h = 7.6+6*(.48*t+.52*t*t)-.18
            yield 'strut',block(i-.12,i+.12,7.6,h,j-22.12,j-21.88)
    yield from place(sori(12,11,10.99,6,7.6,25),0,-22)
    yield 'ridge',block(-1.2,1.2,13.76,14.15,-22.24,-21.76)


def unit():
    yield from bearings(0)
    for x in (-2.6,2.6):
        yield 'pile',block(x-.31,x+.31,-4,-.94,-.74,.74)
    yield from bridge()
    yield from pontoon()


def members():
    yield 'water',block(-60,60,-2.1,-2,-68,20)
    yield from place(offshore(),0,-10)
    yield from sanctuary()
    for z in range(-8,9,4):
        yield from platform(-16,16,z)
    for x in (-32,32):
        yield from platform(x-16,x+16,0)
        yield from place(gallery(-16,16),x,0)
        for z in (-4,-8):
            yield from platform(x-8,x+8,z)
    for x in (-32,0,32):
        yield from elevated(unit(),x,0,-10.84)
        yield 'threshold',block(x-2,x+2,-.24,.12,-10.52,-10)
