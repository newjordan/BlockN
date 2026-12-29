"""Takayama Rei — imagined giant bowing karakuri promenade. Y up, metres."""
import numpy as np
from .bonsho import rod
from .garan import place
from .kigumi import block, mitesaki, sori, wedged_bent
from .mino import sleeve
from .woolhall import cut_stock

SITES = [(12*i,10,-abs(i)*2) for i in range(-3,4)]
NECK = 3.6


def clevis(w=.21):
    """Twin through tenons and a square spindle with round running surface."""
    yield 'sole',cut_stock([-.67,-.52,-.32,.32,.52,.67],[-1.4,-.94],[-.45,-w,w,.45],
                           lambda i,j,k:not (i in (1,3) and k==1))
    for x in (-.42,.42):
        yield 'lug',cut_stock([x-.1,x+.1],[-1.5,-.94,-.1,.1,.34],[-.39,-w,-.1,.1,w,.39],
                              lambda i,j,k:(j or 1<=k<=3) and (j,k)!=(2,2))
    yield 'pin',block(-.62,.62,-.1,.1,-.1,.1)
    yield 'bush',sleeve(.62,.1,.18,True)


def torso(i):
    for x in (-.78,.78):
        yield 'rocker',sleeve(.56,.184,.32,False,True).apply_translation([x,0,0])
        yield 'stalk',block(x-.18,x+.18,.32,.9,-.14,.14)
    for j in range(12):
        a = .9+.2*j
        r = 1.12+.04*j
        yield 'gold' if j in (1,2,10) else ('jade','red','blue')[i%3],block(-r,r,a,a+.2,-.72,.72)
    for s in (-1,1):
        yield 'collar',rod([s*1.25,3.24,-.8],[0,2,-.8],.12)
        yield 'silk',rod([s*1.9,2.9,0],[s*1.9,1.7,-1.4],.51)
        yield 'hand',rod([s*1.9,1.7,-1.4],[s*1.9,1.48,-1.68],.26)
    yield 'neck',rod([0,3.3,0],[0,NECK,0],.28)


def face():
    yield 'mask',rod([0,0,0],[0,1.64,0],.89)
    yield 'hair',rod([0,1.57,0],[0,2,0],1)
    yield 'gold',rod([0,2,0],[0,2.15,0],.68)
    yield 'hair',rod([0,2.15,0],[0,3.12,.23],.43)
    for s in (-1,1):
        yield 'hair',rod([s*.26,1,-.86],[s*.59,1.11,-.7],.075)
        yield 'hair',rod([s*.84,.45,0],[s*.84,1.6,0],.16)
    yield 'red',rod([-.23,.45,-.88],[.23,.45,-.88],.07)


def moving():
    for i,p in enumerate(SITES):
        for role,m in torso(i):
            yield role,m.apply_translation(p)
        for role,m in face():
            yield role,m.apply_translation(np.add(p,[0,NECK,0]))


def cart():
    for z in (-2,2):
        yield 'shaft',rod([-4,1.6,z],[4,1.6,z],.21)
        for s in (-1,1):
            x = s*3.6
            yield 'rim',sleeve(.44,1.32,1.6).apply_translation([x,1.6,z])
            for a in np.arange(12)*np.pi/6:
                yield 'gold',rod([x,1.6,z],[x,1.6+1.33*np.cos(a),z+1.33*np.sin(a)],.086)
            yield 'runner',block(s*2.6-.2,s*2.6+.2,1.81,2.4,z-1,z+1)
        yield from wedged_bent(2.6,z,2.8,7.8)
    yield 'red',block(-3,3,2.4,2.8,-3,3)
    for a in (2.8,7.8):
        yield 'gold',block(-3.1,3.1,a,a+.2,-3.1,3.1)
    for j in range(-14,15):
        x = j*.2
        yield 'red' if j%5 else 'gold',block(x-.098,x+.098,3,5,-2.7,-2.58)
        yield 'lath',block(x-.04,x+.04,5,7.8,-2.7,-2.58)
        for z in (-2.85,2.85):
            yield 'red',block(x-.04,x+.04,8,8.96,z-.04,z+.04)
    for z in (-2.85,2.85):
        yield 'gold',block(-3,3,8.96,9.1,z-.09,z+.09)
    yield 'plinth',block(-1.6,1.6,8,8.5,-.8,.8)
    for x in (-.78,.78):
        yield 'seat',block(x-.28,x+.28,8.5,8.6,-.4,.4)
        for role,m in clevis():
            yield role,m.apply_translation([x,10,0])


def gallery():
    for y in (0,5,10):
        for x in range(-8,9,4):
            yield from place(wedged_bent(4,0,y+.36,y+5),x,0,1)
            yield 'girder',block(x-.18,x+.18,y,y+.18,-5,5)
            if y==10:
                for s in (-1,1):
                    yield from mitesaki(x,15,s*4,s)
        for j in range(40):
            z = .25*j-5
            if y and -1<=z<3.5:
                yield 'board',block(-9,5,y+.18,y+.36,z,z+.249)
                yield 'board',block(7.2,9,y+.18,y+.36,z,z+.249)
            else:
                yield 'board',block(-9,9,y+.18,y+.36,z,z+.249)
        # Central aisle between stepped viewing boxes, stair in the east bay.
        for j in range(5):
            z = -2.9+1.32*j
            for k in (-4,-3,-2,-1,1,2):
                x = k*1.8
                yield 'tier',block(x-.89,x+.89,y+.36,y+.53+.29*j,z-.62,z+.62)
                yield 'mat',block(x-.86,x+.86,y+.53+.29*j,y+.61+.29*j,z-.59,z+.59)
        if y<10:
            for j in range(20):
                z = -3.5+.35*j
                yield 'tread',block(5.1,7.1,y+.36+.25*j,y+.61+.25*j,z,z+.35)
            for x in (5.2,7):
                yield 'string',rod([x,y+.36,-3.5],[x,y+5.36,3.5],.12)
        for j in range(89):
            x = j*.2-8.8
            yield 'red',block(x-.045,x+.045,y+.36,y+1.4,-4.8,-4.71)
            yield 'lath',block(x-.04,x+.04,y+.36,y+5,4.4,4.49)
        yield 'gold',block(-9,9,y+1.4,y+1.54,-4.84,-4.67)
        for j in range(-8,9):
            x = j*1.04
            yield 'indigo' if j%3 else 'cream',block(x-.5,x+.5,y+3.44,y+5,-4.42,-4.36)
    for s in (-1,1):
        yield 'keta',block(-9,9,16.8,17.2,5.2*s-.19,5.2*s+.19)
    yield from sori(10,6.5,6.4,4,17.2,8)
    yield 'ridge',block(-4,4,21,21.65,-.2,.2)


def members():
    yield 'court',block(-52,52,-.52,0,-16,32)
    for i in range(-2,3):
        yield from place(gallery(),20*i,14+4*abs(i))
    for x,_,z in SITES:
        yield from place(cart(),x,z)
    yield from moving()
