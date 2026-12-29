"""Osaka Ude — imagined open-air giant bunraku stage, metres Y up.
Three revolute pairs per arm. A compensating wrist keeps each palm level.
"""
import numpy as np
from .garan import place
from .gion_ogi import box_gallery
from .kigumi import block, mitesaki, sori
from .kiso_kujaku import turned

CAST = range(-24,25,12)
LENGTH = (1.85,1.6)


def joint(r=.108):
    """Parent carries the two ears and capped spindle; child owns the tongue."""
    for role,a,b,s in [('ear',-.32,-.15,1),('ear',.15,.32,1),('tongue',-.14,.14,-1)]:
        m = turned(a,b,.32,r+(.004 if s<0 else 0))
        x,y,z = m.vertices.T
        y[s*y>.22] = s*.55
        yield role,m
    yield 'spindle',turned(-.4,.4,r)
    for a in (-.4,.32):
        yield 'button',turned(a,a+.08,.21,r)


def fork():
    for role,m in joint():
        if role!='tongue':
            yield role,m


def link(i):
    yield next(p for p in joint() if p[0]=='tongue')
    if i==2:
        for k in range(5):
            x = .08*(k-2)
            yield 'ivory',block(x-.038,x+.038,-1+.045*abs(k-2),-.55,-.12,.12)
        return
    d = LENGTH[i]
    for k in range(7):
        a = -.55-k*(d-1.1)/7
        yield ('gold' if k%3==0 else 'silk'),block(-.23,.23,a-(d-1.1)/7,a,-.32,.32)
    for role,m in fork():
        yield role,m.apply_translation([0,-d,0])


def groups():
    for x in CAST:
        for s in (-1,1):
            for i in range(3):
                yield [x+s,8-sum(LENGTH[:i]),0],link(i)


def players():
    for j,x in enumerate(CAST):
        for s in (-1,1):
            for role,m in fork():
                yield role,m.apply_translation([x+s,8,0])
            yield 'shoulder',block(x+s-.24,x+s+.24,8.55,8.86,-.32,.55)
        for k in range(24):
            w = 1.55-.024*k
            y = 2+.28*k
            color = 'gold' if k in (1,12,13,22) else ('jade','scarlet','purple')[j%3]
            yield color,block(x-w,x+w,y,y+.28,.55,2.2)
            for s in (-1,1):
                u = x+s*(.2+.03*abs(13-k))
                yield 'gold',block(u-.06,u+.06,y,y+.28,.49,.55)
        for role,a,b,r in [('ivory',.5,1.8,1.02),('ink',.42,.5,1.15),('ivory',.32,.42,.93),
                           ('ink',.45,1.6,.48),('gold',.37,.45,.32)]:
            yield role,turned(a,b,r).apply_translation([x,11.5 if r<.5 else 9.74,0])
        yield 'ink',block(x-.54,x+.54,10.58,11.18,.51,1.5)
        for s in (-1,1):
            u = x+.39*s
            yield 'ink',block(u-.18,u+.18,9.78,9.88,.26,.32)
        yield 'scarlet',block(x-.2,x+.2,9.25,9.34,.26,.32)


def theatre():
    for s in (-1,1):
        yield from place(box_gallery(18,8,3),s*41,-7,1)
    for x in range(-32,33,4):
        for z in (-5,5):
            yield 'pier',block(x-.45,x+.45,0,1.3,z-.45,z+.45)
            if z>0 or abs(x)==32:
                yield 'pillar',block(x-.35,x+.35,2,14,z-.35,z+.35)
                yield from mitesaki(x,14,z,z/5)
        yield 'joist',block(x-.31,x+.31,1.3,1.7,-7,7)
    for j in range(56):
        z = -7+.25*j
        yield 'board',block(-33,33,1.7,2,z,z+.25)
    for s in (-1,1):
        yield 'nuki',block(-33,33,15.8,16.4,5*s-.4,5*s+.4)
    for j in range(160):
        x = -32+.4*j
        yield 'curtain',block(x,x+.4,2,15.8,3.8,4.2)
        for k in range(32):
            y = 2+.4*k
            moon = x*x+(y-9)**2<24
            color = 'gold' if moon else 'foam' if k<=3+2*np.cos(x) else 'night'
            yield color,block(x,x+.396,y,y+.395,3.72,3.8)
    for x in range(-32,33,2):
        yield 'tie',block(x-.16,x+.16,16.4,16.8,-6,6)
        if abs(x)<=24:
            yield 'king',block(x-.14,x+.14,16.8,22.8,-.14,.14)
    yield from sori(35,9,8.8,6,16.8,rows=12)
    yield 'ridge',block(-26.2,26.2,22.8,23.7,-.35,.35)
    for j in range(12):
        z = -9-j*1.3
        for x in range(-30,31,4):
            yield 'riser',block(x-1.9,x+1.9,0,.4+j*.29,z-1.3,z)
            for k in range(5):
                u = x+.72*(k-2)
                yield 'mat',block(u-.34,u+.34,.4+j*.29,.49+j*.29,z-1.1,z-.2)


def members():
    yield from theatre()
    yield from players()
    for pivot,parts in groups():
        for role,m in parts:
            yield role,m.apply_translation(pivot)
