"""Hida festival nave study. Fifteen wheeled puppet stages; Y up, parade toward -Z."""
import numpy as np
from .bonsho import rod
from .garan import place
from .kigumi import block, mitesaki, sori
from .woolhall import brace, cut_stock


def slide(travel=2., pull=0.):
    """Withdraw horizontal drift to +X before traversing between half-metre stops."""
    if not 0 <= travel <= 2 or not 0 <= pull <= 1.2:
        raise ValueError('outside stage stroke')
    if pull < 1.1 and travel*2 != round(travel*2):
        raise ValueError('drift still engaged')
    for male in (False,True):
        zs = [-3]+[-2.5+i*.5+d for i in range(5 if male else 1) for d in (-.08,.08)]+[2]
        m = cut_stock([-.5,-.2,.2,.5],[0,.2,.32,.48,.7,.92],zs,
                      lambda i,j,k: not (j==2 and k%2) and
                      (i==1 and j>=1 if male else j<4 and (i!=1 or j==0)))
        x,y,z = m.vertices.T
        mask = np.isclose(abs(x),.2)
        x[mask] *= 1.4-np.clip(y[mask]-.2,0,.5)
        if male:
            z -= travel
        yield 'runner' if male else 'bed',m
    yield 'kusabi',block(pull-.6,pull+.6,.32,.48,-2.58,-2.42)


def float_stage(stop,silk):
    for z in (-2,2):
        yield 'axle',rod([-3.5,1,z],[3.5,1,z],.19)
        for s in (-1,1):
            yield 'wheel',rod([s*3,1,z],[s*3.4,1,z],1)
            for i in range(12):
                a = i*np.pi/6
                yield 'gold',rod([s*3.4,1+.22*np.cos(a),z+.22*np.sin(a)],
                                 [s*3.4,1+.89*np.cos(a),z+.89*np.sin(a)],.045)
            yield 'sill',block(s*2.45-.25,s*2.45+.25,1.19,2.1,z-.3,z+.3)
    for j in range(24):
        yield 'board',block(j*.25-3,j*.25-2.75,2.1,2.4,-3,3)
    for h,k,r in [(2.4,7.6,2.8),(8,12.6,2.6)]:
        for s in (-1,1):
            for t in (-1,1):
                yield 'red',block(r*s-.18,r*s+.18,h,k,r*t-.18,r*t+.18)
        for turn in range(4):
            if turn==0 and h==8:
                continue
            for i in range(18):
                pitch = (2*r-.36)/18
                x = .18-r+i*pitch
                def stripe(a,b,y,u,d):
                    return block(a,b,y,u,-r-d,-r+d)
                yield from place([('renji',stripe(x,x+.06,h,k,.09)),
                                  (silk if i%3 else 'paper',stripe(x+.06,x+pitch,h,k,.04)),
                                  ('gold',stripe(x+.08,x+pitch-.02,h+1,h+1.68,.1))],0,0,turn)
    yield 'tie',block(-3,3,7.6,8,-3,3)
    for x in (-1.4,1.4):
        for role,m in slide(stop):
            yield role,m.apply_translation([x,8,0])
    z = -3-stop
    for j in range(14):
        yield 'board',block(-2,2,8.92,9.1,z+j*.2,z+(j+1)*.2)
        for s in (-1,1):
            yield 'red',block(s*1.9-.06,s*1.9+.06,9.1,9.96,z+j*.2,z+j*.2+.08)
    for s in (-1,1):
        yield 'gold',block(s*1.9-.1,s*1.9+.1,9.96,10.1,z,z+2.8)
        yield 'arm',rod([s*.3,10.52,z+1],[s*1.11,11+s*.43,z+.6],.14)
    yield silk,rod([0,9.1,z+1],[0,10.68,z+1],.44)
    yield 'paper',rod([0,10.68,z+1],[0,11.32,z+1],.33)
    yield 'renji',rod([0,11.32,z+1],[0,11.62,z+1],.43)
    yield 'gold',block(-3,3,12.6,13,-3,3)
    yield from sori(3.7,3.7,3.5,2.5,12.78,7)
    yield 'gold',block(-.29,.29,15.28,16.7,-.29,.29)


def nave(h):
    for z in range(-30,31,5):
        for s in (-1,1):
            x = s*8
            yield 'ishi',block(x-.78,x+.78,0,.78,z-.78,z+.78)
            yield 'post',block(x-.46,x+.46,.78,h-1.8,z-.46,z+.46)
            yield 'knee',brace(x,h-6,z,-s*3,6)
            yield from place(mitesaki(0,h-1.8,0,1),x,z,3 if s>0 else 1)
            if z<30:
                for y in (1,6,13,h-3):
                    yield 'nuki',block(x-.14,x+.14,y,y+.34,z,z+5)
                for j in range(16):
                    a = z+.46+j*.255
                    yield 'renji',block(x-.1,x+.1,6.34,13,a,a+.085)
                    yield 'plaster',block(x-.1,x+.1,1.34,6,a,a+.255)
        yield 'tie',block(-10,10,h,h+.6,z-.36,z+.36)
        for s in (-1,1):
            yield 'red',block(6*s-.32,6*s+.32,h+.6,h+5,z-.32,z+.32)
        yield 'beam',block(-7,7,h+5,h+5.44,z-.3,z+.3)
        if abs(z)>20:
            continue
        yield 'king',block(-.26,.26,h+5.44,h+13,z-.27,z+.27)
        for s in (-1,1):
            yield 'rafter',brace(s*6,h+5.44,z,-s*6,7.56)
    for s in (-1,1):
        yield 'plate',block(s*9.8-.22,s*9.8+.22,h-.22,h,-31,31)
        yield 'lintel',block(s*6-.3,s*6+.3,h+4.6,h+5,-30,30)
        for i in range(80):
            z = -28+.7*i
            yield 'gold',block(s*6-.1,s*6+.1,h+3.48,h+4.6,z,z+.13)
    yield 'purlin',block(-.32,.32,h+13,h+13.25,-24,24)
    yield from sori(11.6,33,4.9,3,h+.32,9)
    yield from sori(8.6,32,8.2,8,h+5.25,14)
    yield 'ridge',block(-.44,.44,h+13.41,h+14,-24,24)
    for j in range(5):
        yield from place(float_stage(2-.5*j,['red','azure','jade'][j%3]),0,12*j-29)


def members():
    yield 'ishi',block(-38,38,-1,0,-40,35)
    for x in (-24,0,24):
        yield from place(nave(29 if not x else 21),x,0)
