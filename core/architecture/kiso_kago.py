"""Kiso Kago — speculative shrine ascent. Equal cars share a half-wrap, metres Y up."""
from math import pi, cos, sin
import numpy as np
from .garan import place
from .woolhall import block, cut_stock, brace
from .takamatsu_mio import hip

SITES = (-20,0,20)
LEVELS = (0,7,13,19,25,33.6,36)


def frame(t=.09):
    """Continuous stiles, seven through ties; vertical taper bears against outer face."""
    ys = [-1]+[v for h in LEVELS for v in (h,h+.8)]+[37.5]
    for s in (-1,1):
        x = s*5
        yield 'stile',cut_stock([x-.45,x+.45],ys,[-.45,-.23,.23,.45],
                                lambda i,j,k: j%2==0 or k!=1)
    for h in LEVELS:
        tie = cut_stock([-6,-5.65,-5.45,5.45,5.65,6],[h,h+.8],[-.23,-.1,.1,.23],
                        lambda i,j,k: k!=1 or i not in (1,3))
        for s in (-1,1):
            key = block(5.55*s-.1,5.55*s+.1,h-.28,h+1.08,-.1,.1)
            for m in (key,tie):
                x,y,z = m.vertices.T
                x[abs(x-s*5.65)<1e-7] += s*t*(y[abs(x-s*5.65)<1e-7]-h-.4)
            yield 'kusabi',key
        yield 'nuki',tie


def car():
    yield 'car',block(-1.9,1.9,-.28,0,-1.75,1.75)
    for s in (-1,1):
        x = s*1.76
        for z in (-1.6,1.6):
            yield 'red',block(x-.1,x+.1,0,3,z-.1,z+.1)
        yield 'seat',block(x-.15,x+.15,0,.5,-1.5,1.5)
        for j in range(-10,11):
            yield 'renji',block(x-.04,x+.04,.5,3,j*.14-.03,j*.14+.03)
        for j in range(7):
            yield 'gold',block(x-.06,x+.06,.6+j*.35,.65+j*.35,-1.5,1.5)
        for j in range(12):
            m = block(-2,2,0,.14,j*.15,(j+1)*.15)
            a,y,z = m.vertices.T
            y += 3.86-.86*z/1.8+.16*(a/2)**6
            yield from place([('ink',m)],0,0,1+s)
    yield 'gold',block(-.2,.2,3.94,4,-.05,.05)


def wheel():
    yield 'hub',block(-.36,.36,-.36,.36,-2.37,2.37)
    for j in range(96):
        a = j*pi/48
        if j%8==0:
            m = block(.3,2.22,-.09,.09,-.14,.14)
            x,y,z = m.vertices.T
            x[:],y[:] = x*cos(a)-y*sin(a),x*sin(a)+y*cos(a)
            yield 'gold',m
        for role,r,R,w in [('rim',2.2,2.45,.21),('wrap',2.45,2.55,.05)]:
            if role=='wrap' and j>=48:
                continue
            m = block(r,R,a,a+pi/48,-w,w)
            x,y,z = m.vertices.T
            x[:],y[:] = x*np.cos(y),x*np.sin(y)
            yield role,m


def action():
    for i,x in enumerate(SITES):
        d = 12*cos(i*2*pi/3)
        for s in (-1,1):
            h = 14+s*d
            for role,m in car():
                yield role,m.apply_translation((x+s*2.5,h,0))
            for dz in (-.24,.24):
                yield 'shoe',block(x+s*.33-.27,x+s*.33+.27,h-.22,h,dz-.06,dz+.06)
            yield 'rope',block(x+s*2.5-.05,x+s*2.5+.05,h+4,34,-.05,.05)
        for role,m in wheel():
            if role!='wrap':
                yield role,m.apply_translation((x,34,0))


def tower():
    for z in (-2.6,2.6):
        yield from place(frame(),0,z)
        for s in (-1,1):
            x = 5*s
            yield 'ishi',block(x-.8,x+.8,-2,-1,z-.8,z+.8)
            for j in range(6):
                w = .5+j*.36
                yield 'red' if j%2 else 'gold',block(x-w,x+w,37.5+j*.25,37.75+j*.25,z-.5,z+.5)
    yield 'guide',block(-.16,.16,-2,31,-.16,.16)
    for s in (-1,1):
        yield 'red',block(-.16,.16,30.6,31,min(.16*s,2.6*s),max(.16*s,2.6*s))
        yield 'red',block(-.16,.16,31,33.6,s*2.6-.16,s*2.6+.16)
    for s in (-1,1):
        for h in range(0,36,6):
            for k in (-1,1):
                yield from place([('brace',brace(-2.6,h,0,5.2,6))],s*5+k*.14,0,1 if k==1 else 3)
        yield 'keta',block(s*5-.4,s*5+.4,39,40,-5.5,5.5)
    for role,m in wheel():
        if role=='wrap':
            yield role,m.apply_translation((0,34,0))
    for z in (-5,5):
        yield 'keta',block(-6,6,40,40.6,z-.4,z+.4)
        for x in (-5,5):
            yield 'red',block(x-.4,x+.4,40.6,42,z-.4,z+.4)
    for turn in range(4):
        for role,m in place(((r,m.copy()) for r,m in hip()),0,0,turn,1.4):
            yield role,m.apply_translation((0,15.2,0))
    for j in range(15):
        w = .14+(1-j/15)*(.94 if j%2 else .61)
        yield 'gold',block(-w,w,46+j*.26,46.26+j*.26,-w,w)


def approach():
    for i in range(-120,120):
        x = i/4
        edge = 3.1 if abs((x+.125)%5-2.5)>2 else 1.81
        yield 'board',block(x,x+.25,25.8,26,edge,13)
        yield 'board',block(x,x+.25,1.8,2,-10,-edge)
        for s in (-1,1):
            for j in range(18):
                m = block(x,x+.25,0,.14,j/4,(j+1)/4)
                a,y,z = m.vertices.T
                z[:] += 9 if s==1 else 4.5
                y += 33+3*(1-abs(z-9)/4.5)**2+1.3*(a/30)**10
                yield 'kawara',m
    for x in SITES:
        for z in (-9,-6):
            for s in (-1,1):
                a = x+4*s
                yield 'red',block(a-.31,a+.31,2,10,z-.31,z+.31)
            yield 'red',block(x-5,x+5,8,8.4,z-.2,z+.2)
            yield 'gold',block(x-.45,x+.45,8.4,10,z-.15,z+.15)
            for j in range(-30,30):
                for role,h in [('red',9.85),('ink',10.2)]:
                    m = block(j/5,(j+1)/5,h,h+.35,z-.52,z+.52)
                    m.vertices[:,1] += .85*(m.vertices[:,0]/6)**8
                    yield role,m.apply_translation((x,0,0))
    for x in range(-30,31,5):
        for z in (6,12):
            yield 'red',block(x-.35,x+.35,25,34,z-.35,z+.35)
            yield 'gold',block(x-.58,x+.58,34,34.4,z-.42,z+.42)
        for z in (-8,-4):
            yield 'pile',block(x-.3,x+.3,-2,1.8,z-.3,z+.3)
        if x==30:
            continue
        yield 'ridge',block(x,x+5,36,36.6,8.7,9.3)
        for z in (6,12):
            yield 'keta',block(x,x+5,34.4,35,z-.32,z+.32)
            for j in range(5):
                a = x+j+.5
                yield 'amber',block(a-.27,a+.27,31,32,z-.27,z+.27)
                yield 'ink',block(a-.04,a+.04,32,34.4,z-.04,z+.04)
        for j in range(13):
            yield 'ishi',block(x,x+5,-2+2.14*j,.14+2.14*j,4+(x*j%11)/10,14)
    for z,h in [(-8,1.8),(-4,1.8),(4,25.8)]:
        yield 'keta',block(-30,30,h-.5,h,z-.27,z+.27)


def members():
    yield from approach()
    for x in SITES:
        yield from place(tower(),x,0)
    yield from action()
