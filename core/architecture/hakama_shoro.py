"""Hakama belfry study. A hollow bonshō hangs between paired bridge timbers."""
import numpy as np
import trimesh
from .kigumi import block, solid, sori, _U, _V, _W
from .sanmon import AXES, balcony, frame, irimoya
from .uto import bored


def rod(a, b, radius):
    return trimesh.creation.cylinder(radius, sections=24, segment=[a,b])


def yoke():
    # One square key passes through both cheeks and the cast crown eye.
    for z in (-.85,.25):
        yield 'bridge', bored(-2.65,2.65,-.1,.1,z,z+.6,0).apply_scale([4,4,1]).apply_translation([0,16,0])
    yield 'eye', bored(-.14,.14,-.25,.14,-.25,.25,0).apply_scale([4,4,1]).apply_translation([0,16,0])
    yield 'key', block(-.16,.16,15.84,16.16,-1.1,1.1)
    for x in (-10,10):
        for z in (-1.65,1.65):
            yield 'pier', block(x-.4,x+.4,9.62,14.95,z-.4,z+.4)
        yield 'saddle', block(x-.46,x+.46,14.95,15.6,-2.2,2.2)


def striker():
    yield 'log', rod([2.45,11.6,0],[9,11.6,0],.32)
    for x in (3.5,8):
        for s in (-1,1):
            yield 'sling', rod([x,11.6,.37*s],[x,15.6,.55*s],.05)
        for j in range(12):
            a = np.pi*(j+_W)/12
            r = .32+.1*_V
            yield 'loop', solid(np.column_stack((x+.1*(_U-.5),11.6-r*np.sin(a),r*np.cos(a))))


def bonsho():
    # Section includes sound bow, relief bands and shoulder. Open at the mouth.
    profile = [(10.5,2.22),(10.66,2.22),(10.83,2.08),(11,2),(11.06,2.06),
               (11.12,2),(12.6,1.92),(12.66,1.98),(12.72,1.92),(13.7,1.92),
               (13.76,1.98),(13.82,1.92),(14.3,1.84),(14.6,1.62),(14.8,1.25)]
    for j in range(96):
        a = (j+_W)*np.pi/48
        for (y,r),(h,t) in zip(profile,profile[1:]):
            radius = r+(t-r)*_V-.18*(1-_U)
            yield 'bronze',solid(np.column_stack((radius*np.cos(a),y+(h-y)*_V,radius*np.sin(a))))
        if j%3==0:
            d = np.array([np.cos(a.min()),0,np.sin(a.min())])
            for y in (12.88,13.1,13.32,13.54):
                yield 'boss', rod(1.9*d+[0,y,0],2.04*d+[0,y,0],.084)
    yield 'bronze',rod([0,14.8,0],[0,15,0],1.25)
    for s in (-1,1):
        yield 'target', rod([1.93*s,11.6,0],[2.12*s,11.6,0],.36)


def hakama():
    for turn in range(4):
        w,d = (13,5.5) if turn%2==0 else (5.5,13)
        n = int(8*w)
        for j in range(n):
            for k in range(8):
                if turn==2 and abs(j+.5-n/2)<6 and k<4:
                    continue
                v = (k+_V)/8
                flare = 3.2*(1-v)**2
                x = (2*(j+_U)/n-1)*(w+flare)
                z = d+flare+.16*_W
                for _ in range(turn):
                    x,z = -z,x
                if j%4==0:
                    u = 2*(j+.38*_U)/n-1
                    a,b = u*(w+flare),d+flare+.16+.1*_W
                    for _ in range(turn):
                        a,b = -b,a
                    yield 'rib',solid(np.column_stack((a,.4+9.22*v,b)))
                yield 'skirt' if k<6 else 'plaster',solid(np.column_stack((x,.4+9.22*v,z)))


def members():
    for x in range(-18,18):
        for z in range(-10,10):
            yield 'ishi',block(x,x+1,0,.4,z,z+1)
    yield from hakama()
    for x in (*AXES,-10,10):
        for z in (-5,5):
            yield 'soseki',block(x-.55,x+.55,.4,.8,z-.55,z+.55)
            yield 'hashira',block(x-.4,x+.4,.8,8.5,z-.4,z+.4)
        yield 'bearer',block(x-.4,x+.4,8.5,8.9,-5.5,5.5)
    for z in (-5,-1.65,1.65,5):
        yield 'keta',block(-13,13,8.9,9.2,z-.24,z+.24)
    yield from sori(17,9.5,4,2.12,7.5,rows=15)
    yield from balcony()
    yield from frame(9.62,16.4,True)
    yield from yoke()
    yield from bonsho()
    yield from striker()
    yield from irimoya()
