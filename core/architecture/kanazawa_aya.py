"""Kanazawa Aya — conjectural double-deck brocade festival gallery, Y up.
Slotted heddle followers and extensible silk; no tension or cloth deposition.
"""
from functools import partial
import numpy as np
from . import renritsu
from .garan import place
from .kigumi import block, mitesaki, sori
from .woolhall import cut_stock
from .nagoya_enso import rod
from .hikone_kaidan import journal

SITES = [(20+12*i,7+10*k,-32) for k in range(2) for i in range(-3,4)]


def rocker(w=.07):
    # Opposing feather keys, one in each cheek of the split walking beam.
    yield 'shaft',cut_stock([-.23,-w,w,.23],[-.23,-.14,.14,.23],[-3.3,3.3],lambda i,j,k:i!=1 or j==1)
    for s in (-1,1):
        for z in (-2.6,2.6):
            yield 'key',block(-w,w,*sorted([s*.14,s*.36]),z-.24,z+.24)
            y = sorted([0,s*.23,s*.36,s*.42])
            yield 'cheek' if s>0 else 'jaw',cut_stock([-2.32,-.23,-w,w,.23,2.32],y,[z-.14,z+.14],
                lambda i,j,k:i in (0,4) or j==1+s or (j==1 and i!=2))
            yield 'pin',rod(s*2,*sorted([z-np.sign(z)*.48,z-np.sign(z)*.14]),.085)
        yield 'axle',rod(0,*sorted([s*3.3,s*3.94]),.18)


def harness(s):
    x = 2*s
    for d in (-1,1):
        z = d*2.28
        yield 'slot',cut_stock([x-.43,x-.34,x+.34,x+.43],[-.18,-.087,.087,.18],[z-.09,z+.09],lambda i,j,k:i!=1 or j!=1)
        yield 'drop',block(x-.07,x+.07,-5.6,-.18,z-.07,z+.07)
    for y in (-5.6,-2.5):
        yield 'lath',block(x-.08,x+.08,y,y+.12,-2.21,2.21)
    for i in range(int(s>0),36,2):
        z = (i-17.5)*.115
        yield 'eye',cut_stock([x-.035,x+.035],[-5.48,-4.055,-3.945,-2.5],[z-.043,z-.026,z+.026,z+.043],lambda i,j,k:j!=1 or k!=1)


def silk(s,d):
    for i in range(int(s>0),36,2):
        z = (i-17.5)*.115
        yield 'rose' if s>0 else 'azure',block(*sorted([5*d,2*s]),-4.016,-3.984,z-.018,z+.018)


def shuttle():
    yield 'boat',block(-.21,.21,-4.13,-3.87,-.65,.65)
    yield 'spool',block(-.15,.15,-3.87,-3.76,-.42,.42)


def groups(t):
    for j,site in enumerate(SITES):
        phase = .8*np.pi*t+j*np.pi/7
        lift = np.clip(2*np.cos(phase),-1,1)*.9
        travel = 3*np.clip(2*np.sin(phase),-1,1)
        yield site,(0,0,0),np.arcsin(lift/2),None,None,rocker
        for s in (-1,1):
            yield site,(0,0,0),None,np.outer(s*lift,[0,1,0]),None,partial(harness,s)
            for d in (-1,1):
                a = np.arctan(s*lift/(2*s-5*d))
                yield site,(5*d,-4,0),a,None,1/np.cos(a),partial(silk,s,d)
        yield site,(0,0,0),None,np.outer(travel,[0,0,1]),None,shuttle


def moving():
    for p,*_,parts in groups(np.zeros(1)):
        for role,m in parts():
            yield role,m.apply_translation(p)


def loom():
    for s in (-1,1):
        z = s*3.6
        bearing = journal(z-.24,z+.24,.184,.41)
        bearing.vertices[:] = bearing.vertices[:,[1,2,0]]
        yield 'bearing',bearing
        for d in (-1,1):
            x = d*5
            yield 'post',block(x-.19,x+.19,-7,.45,z-.2,z+.2)
            yield 'nuki',block(*sorted([d*.41,d*4.81]),-.21,.21,z-.18,z+.18)
            yield 'rail',block(x-.13,x+.13,-4.15,-3.85,-3.4,3.4) if s==1 else block(x-.13,x+.13,-6.5,-6.2,-3.4,3.4)
        for i in range(36):
            u = (i-17.5)*.115
            yield 'reel',rod(5*s,u-.05,u+.05,.24).apply_translation([0,-4,0])
        for i in range(22):
            x = s*(2.55+.105*i)
            for k in range(21):
                y = -6.9+.29*k
                hue = ('gold','indigo','rose','indigo','azure','indigo')[(abs(i-11)+abs(k-10)*2)%6]
                yield hue,block(x-.051,x+.051,y,y+.29,-3.84,-3.81)


def members():
    yield from renritsu.members()
    yield 'court',block(-27,67,-1,-.52,-43,-12)
    for p in SITES:
        for role,m in loom():
            yield role,m.apply_translation(p)
    for y in (0,10):
        for i in range(48):
            z = -38+.25*i
            yield 'board',block(-23,63,y-.22,y,z,z+.25)
        for x in range(-22,63,6):
            yield 'joist',block(x-.2,x+.2,y-.52,y-.22,-38, -26)
            for s in (-1,1):
                z = -32+s*5.4
                yield 'post',block(x-.3,x+.3,y,y+8,z-.3,z+.3)
                yield from mitesaki(x,y+8,z,s)
                if x<62:
                    for k in range(10):
                        u = x+.57+.54*k
                        yield 'lantern',block(u-.19,u+.19,y+7.1,y+7.94,z-.21,z+.21)
        for s in (-1,1):
            z = -32+s*6.6
            yield 'keta',block(-23,63,y+9.8,y+10.2,z-.22,z+.22)
    yield from place(sori(45,8,7.95,6,20.2,16),20,-32)
    yield 'ridge',block(-17.5,57.5,26.2,26.75,-32.24,-31.76)
    yield from moving()
