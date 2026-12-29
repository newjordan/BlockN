"""Sendai Uma — speculative castle horse pageant. Metres, Y up.
Twin eccentric wheels carry each horse; the four legs swing independently.
"""
import numpy as np
from . import renritsu
from .garan import place, gallery
from .kigumi import block
from .kiso_kujaku import turned
from .woolhall import cut_stock

SITES = [(x,3,-21) for x in range(-12,53,8)]
THROW = .38
HIPS = [(s*1.72,0,z) for s in (-1,1) for z in (-1.9,-1.06)]


def saddle(w=.075):
    """Forked hinoki upright, two pierced cap mortises, common lateral drift."""
    xs = [-.52,-.39,-.19,.19,.39,.52]
    ys = [-.45,-w,w,.45]
    zs = [-.4,-.22,-w,w,.22,.4]
    def tongue(i,k):
        return i in (1,3) and 1<=k<=3
    yield 'fork',cut_stock(xs,[-3]+ys,zs,lambda i,j,k: j==0 or
                           (tongue(i,k) and not (j==k==2)))
    yield 'capstock',cut_stock(xs,ys,zs,lambda i,j,k:not (tongue(i,k) or j==1 and k==2))
    yield 'drift',block(-.68,.68,-w,w,-w,w)
    yield 'shaft',turned(-.76,-.4,.13)


def wheel():
    yield 'wheel',turned(-.76,-.41,.62,.135)
    yield 'rim',turned(-.76,-.41,.69,.62)
    yield 'wrist',turned(-1.06,-.76,.1).apply_translation([THROW,0,0])


def horse(coat):
    for s in (-1,1):
        yield 'bush',turned(-1.06,-.77,.21,.105).apply_translation([s*1.15,0,0])
        yield 'axle',turned(-1.96,-.76,.11).apply_translation([s*1.72,0,0])
        for z in (-1.96,-.82):
            yield 'boss',turned(z,z+.06,.18,.11).apply_translation([s*1.72,0,0])
    yield coat,block(-1.43,1.43,-.5,.64,-1.66,-1.06)
    for x in (-1.72,1.72):
        yield coat,cheek(x)
    yield 'cloth',block(-.78,.78,.64,.83,-1.72,-1)
    for j in range(15):
        x = -.75+j*.1
        yield 'gold' if j%3==1 else 'cloth',block(x,x+.1,-.45+.048*abs(j-7),.64,-1.72,-1.66)
    for j in range(10):
        y = .64+.13*j
        x = 1.53+.066*j
        yield coat,block(x-.44,x+.44,y,y+.13,-1.59,-1.13)
        yield 'mane',block(x-.81,x-.44,y,y+.13,-1.54,-1.18)
        yield 'mane',block(-2.41-.1*j,-2.01-.1*j,-.16*j,.16-.16*j,-1.51,-1.21)
    yield coat,block(1.74,2.63,1.94,2.56,-1.61,-1.11)
    yield coat,block(2.63,3.15,1.94,2.36,-1.56,-1.16)
    yield 'gold',block(2.56,2.63,1.94,2.56,-1.66,-1.61)
    for z in (-1.58,-1.25):
        yield coat,block(1.8,1.98,2.56,2.91,z,z+.11)
    yield 'mane',turned(-1.65,-1.61,.098).apply_translation([2.28,2.34,0])


def cheek(x):
    m = turned(-1.66,-1.06,.29,.11)
    v = m.vertices
    outer = (v[:,0]**2+v[:,1]**2)>.06
    xy = v[outer,:2]
    xy /= np.abs(xy).max(axis=1)[:,None]
    v[outer,0] = xy[:,0]*.29
    v[outer,1] = np.where(xy[:,1]>0,.64,.5)*xy[:,1]
    return m.apply_translation([x,0,0])


def leg(coat):
    m = turned(0,.24,.24,.115)
    m.vertices[m.vertices[:,1]<-.17,1] = -1.72
    yield coat,m
    yield 'gold',block(-.13,.13,-1.85,-1.72,0,.24)
    yield 'mane',block(-.16,.24,-2.1,-1.85,0,.24)


def groups():
    for j,(x,y,z) in enumerate(SITES):
        coat = ('chestnut','ivory','bay')[j%3]
        for dx in (-1.15,1.15):
            yield [x+dx,y,z],wheel()
        yield [x+THROW,y,z],horse(coat)
        for u,v,d in HIPS:
            yield [x+THROW+u,y+v,z+d],leg(coat)


def members():
    yield from renritsu.members()
    yield 'sand',block(-18,58,-.5,0,-34,-14)
    yield from place(gallery(-36,36),20,-31)
    for x,y,z in SITES:
        for dx in (-1.15,1.15):
            for role,m in saddle():
                yield role,m.apply_translation([x+dx,y,z])
        for i in range(18):
            for j in range(8):
                a = x-4+8*j/8
                yield 'bench',block(a,a+.98,0,.34+i*.26,-20+i*.32,-19.69+i*.32)
    for p,parts in groups():
        for role,m in parts:
            yield role,m.apply_translation(p)
