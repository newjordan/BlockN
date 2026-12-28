"""Hibiki — a hanging bell nave spanning a mountain cleft. Y up, metres."""
from math import asin, sqrt
import numpy as np
import trimesh
from . import bonsho, imoji
from .garan import place
from .kigumi import block, sori, tokyo


def journal(a,b,low,high):
    # Extend the outer polygon of a bored billet to four square shoulders.
    m = trimesh.creation.annulus(.15,.36,b-a,sections=32)
    x,y,z = m.vertices.T
    outer = np.hypot(x,y)>.3
    scale = .36/np.maximum(abs(x[outer]),abs(y[outer]))
    x[outer] *= scale
    y[outer] *= scale
    y[np.isclose(y,.36)] = high
    y[np.isclose(y,-.36)] = low
    z[:] += (a+b)/2
    return m


def fork(travel):
    """Fixed cheeks, headed peg and rotating twelve-metre drop arm."""
    if not -2 <= travel <= 2:
        raise ValueError('outside strike arc')
    for a in (-.35,.15):
        yield 'cheek',journal(a,a+.2,-.36,1)
    yield 'peg',bonsho.rod([0,0,-.45],[0,0,.45],.15)
    for z in (-.45,.35):
        yield 'button',trimesh.creation.annulus(.15,.24,.1,sections=32).apply_translation([0,0,z+.05])
    rot = trimesh.transformations.rotation_matrix(-asin(travel/12),[0,0,1])
    yield 'rocker',journal(-.15,.15,-.36,.36).apply_transform(rot)
    yield 'arm',block(-.12,.12,-11.74,-.36,-.1,.1).apply_transform(rot)
    yield 'shoe',block(-.22,.22,-12.26,-11.74,-.15,.15).apply_transform(rot)


def cradle(travel):
    y = 20-sqrt(144-travel**2)
    yield 'shumoku',bonsho.rod([6-travel,y,0],[18-travel,y,0],.5)
    for x in (8,16):
        band = trimesh.creation.annulus(.5,.65,.5,sections=32)
        band.vertices[:] = band.vertices[:,[2,0,1]]+[x-travel,y,0]
        yield 'hoop',band
        for s in (-1,1):
            for role,m in fork(travel):
                yield role,m.apply_translation([x,20,s*.8])
            yield 'studpin',bonsho.rod([x-travel,y,s*.57],[x-travel,y,s*1.05],.12)


def nave():
    for s in (-1,1):
        z = 8*s
        for h in (-3,22):
            yield 'chord',block(-33,33,h,h+1,z-.6,z+.6)
        for i in range(-8,9):
            x = i*4
            yield 'hanger',block(x-.44,x+.44,-2,22,z-.45,z+.45)
            if i<8:
                for h in (4,10,16):
                    yield "girt",block(x+.44,x+3.56,h-.18,h+.18,z+.24,z+.44)
                for j in range(4):
                    web = block(x+.44,x+.8,6*j-2,6*j+4,z-.24,z+.24)
                    v = web.vertices
                    t = (v[:,1]+2-6*j)/6
                    v[:,0] += 2.76*(t if (i+j)%2 else 1-t)
                    yield 'web',web
            yield from tokyo(x,23,z,s)
        yield 'keta',block(-33,33,23.64,24.3,z-.7,z+.7)
    for i in range(-8,9):
        x = i*4
        yield 'bearer',block(x-.4,x+.4,-2,-1,-7.55,7.55)
        yield 'carrier',block(x-.5,x+.5,21,22,-7.55,7.55)
        yield 'tie',block(x-.35,x+.35,24.3,25,-10,10)
        for z in (-6,6):
            yield 'clerestory',block(x-.29,x+.29,25,30,z-.3,z+.3)
    for j in range(25):
        z = -.3*24+.6*j
        yield 'joist',block(-33,33,-1,-.26,z-.18,z+.18)
    for i in range(264):
        x = i/4-33
        yield 'board',block(x,x+.25,-.26,0,-7.55,7.55)
    yield from sori(37,13,6.5,3.5,24.8,12)
    for z in (-6,6):
        yield 'plate',block(-33,33,30,30.65,z-.4,z+.4)
    for x in range(-32,33,4):
        yield 'tie',block(x-.3,x+.3,30.65,31.25,-8,8)
        if abs(x)<=24:
            yield 'king',block(x-.24,x+.24,31.25,38,-.3,.3)
    yield from sori(34,10,9.8,7,31,18)
    yield 'ridge',block(-25,25,38,38.7,-.42,.42)


def members(travel=1.65):
    yield from nave()
    for role,m in bonsho.casting():
        if role=='saddle':
            continue
        if role=='neck':
            m.vertices[m.vertices[:,1]>10,1] = 10.5
        yield role,m.apply_scale(2)
    for s in (-1,1):
        yield from place(cradle(travel),0,0,1-s)
        yield from place(imoji.tower(),49*s,0)
        for i in range(12):
            a,b = sorted((s*(30-i*.48),s*(59+i*.45)))
            yield 'ishi',block(a,b,-5-2*i,-3-2*i,-13-i*.66,14+i*.47)
        yield 'bank',block(*sorted((s*33,s*59)),-3,0,-13,14)
    yield 'river',block(-25,25,-28,-27,-24,23)
