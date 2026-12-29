"""Imagined Osaka danjiri arsenal: seven rising wave gables. Metres, Y up."""
from math import pi, sin, cos
import numpy as np
from .akita import rod
from .chichibu import roundwood
from .garan import place
from .kigumi import block
from .nagahama import roof, SIGNS
from .woolhall import cut_stock


def cradle():
    """One-piece U strap through a double-mortised bolster, keys driven oppositely."""
    z = [-.52,-.46,-.30,-.24,.24,.30,.46,.52]
    strap = cut_stock([-.32,.32],[-.52,-.24,.82,1.02,1.24],z,
                      lambda i,j,k: not j or k!=3 and not (j==2 and k in (1,5)))
    v = strap.vertices
    high = np.isclose(v[:,1],1.02)
    v[high,1] += .1*v[high,0]*np.sign(v[high,2])
    yield 'strap',strap
    yield 'bolster',cut_stock([-.48,-.32,.32,.48],[.24,.82],[-.84,-.52,-.24,.24,.52,.84],
                              lambda i,j,k: i!=1 or k not in (1,3))
    for s in SIGNS:
        key = block(-.72,.72,.82,1.02,s*.38-.08,s*.38+.08)
        v = key.vertices
        high = v[:,1]>.9
        v[high,1] += s*.1*v[high,0]
        yield 'drawkey',key


def bogie():
    yield 'axle',block(-3.9,3.9,1.06,1.54,-.24,.24)
    for s in SIGNS:
        for r,m in cradle():
            yield r,m.apply_translation([s*1.8,1.3,0])
        for r,a,b in [('tyre',1.11,1.3),('hub',.35,.54)]:
            m = roundwood(b,.54,0,-.27,0,a)
            m.vertices[:] = m.vertices[:,[1,2,0]]
            yield r,m.apply_translation([s*3.3,1.3,0])
        for j in range(16):
            t = j*pi/8
            def point(d):
                return s*3.3,1.3+d*cos(t),d*sin(t)
            yield 'spoke',rod(point(.51),point(1.15),.085)


def float_house(cloth):
    for z in (-2.8,2.8):
        yield from place(bogie(),0,z)
    for s in SIGNS:
        x = s*1.8
        yield 'runner',block(x-.49,x+.49,2.54,2.94,-6,6)
    for j in range(40):
        yield 'board',block(-3.9,3.9,2.94,3.16,j*.25-5,j*.25-4.75)
    for s in SIGNS:
        x = 2.6*s
        for z in range(-4,5,2):
            yield 'post',block(x-.18,x+.18,3.16,7.8,z-.18,z+.18)
            for j in range(3):
                w = .32+j*.22
                yield 'gold',block(x-w,x+w,7.2+j*.2,7.4+j*.2,z-.26,z+.26)
        yield 'nuki',block(x-.25,x+.25,7.8,8.3,-5,5)
        for j in range(40):
            z = .24*j-4.8
            h = 4.8+.45*sin(j*pi/10)
            yield cloth,block(x-.08,x+.08,h,7.2,z,z+.238)
            yield 'gold',block(x-.09,x+.09,h-.13,h,z,z+.238)
        for j in range(13):
            a = (j-6)*.55
            yield 'paper',roundwood(.24,.88,a,6.72,s*4.84)
            yield 'red',roundwood(.18,.7,a,7.6,s*4.84)
        yield 'nuki',block(-4,4,7.8,8.3,s*4-.24,s*4+.24)
        for j in range(23):
            t = pi*j/22
            yield 'gold',rod((0,8.3,s*4),(3*cos(t),8.3+1.86*sin(t)**3,s*4),.085)
    yield from roof(4.5,5.5,8.3,2.8,12,12)


def hall(level,cloth):
    height = 17+5*level
    yield 'quay',block(-10,10,-1,0,-27,27)
    for z in (-16,0,16):
        yield from place(float_house(cloth),0,z)
    for z in range(-24,25,4):
        for s in SIGNS:
            x = s*8
            yield 'ishi',block(x-.8,x+.8,0,.76,z-.8,z+.8)
            yield 'red',block(x-.42,x+.42,.76,height,z-.42,z+.42)
            for h in range(6,height,5):
                yield 'nuki',block(x-.26,x+.26,h,h+.42,z-2,z+2)
                for d in SIGNS:
                    yield 'knee',rod((x,h-2.7,z),(x,h,z+2*d),.18)
            for j in range(5):
                w = .65+.43*j
                yield 'gold' if j%2 else 'red',block(x-w,x+w,height-2+.4*j,height-1.6+.4*j,z-.42,z+.42)
            yield 'knee',rod((x,height-5,z),(x*.46,height,z),.36)
        yield 'nuki',block(-11,11,height,height+.7,z-.35,z+.35)
        yield 'king',block(-.34,.34,height+.7,height+9,z-.34,z+.34)
        for s in SIGNS:
            yield 'brace',rod((s*7,height+.7,z),(0,height+7,z),.27)
    for h in range(11,height,5):
        for s in SIGNS:
            for j in range(96):
                z = j*.5-24
                yield 'kawara',rod((s*7.5,h+1,z),(s*10.6,h-.4,z),.27)
    for s in SIGNS:
        for x in (-8,8):
            yield 'keta',block(x-.36,x+.36,height+.7,height+1.7,-26,26) if s==1 else block(x-.36,x+.36,height-2.5,height-2,-26,26)
        for j in range(80):
            x = j*.25-10
            h = height-1.2+sin(j*pi/10)+.32*sin(j*pi/4)
            yield cloth,block(x,x+.25,h,height+1,s*24-.5,s*24+.5)
            yield 'gold',block(x,x+.25,h-.22,h,s*24-.54,s*24+.54)
            def crest(u):
                return u,height+1.6+8*(1-abs(u)/11.5)**1.55,26*s
            yield 'gold',rod(crest(x),crest(x+.25),.24)
            yield 'renji',block(x,x+.12,height+1,crest(x)[1],s*24-.15,s*24+.15)
    yield from roof(11.5,26,height+1,8,28,48)


def members():
    yield 'water',block(-94,94,-1.3,-.85,-59,37)
    for i in range(-3,4):
        yield from place(hall(3-abs(i),('red','jade','indigo','plum')[abs(i)]),24*i,4*abs(i)-8)
