"""Noroshi — seven tipping braziers on a terraced fire-watch ridge. Y up."""
from math import pi
import numpy as np
import trimesh
from . import gojunoto
from .kigumi import block, wedged_bent, tokyo, sori
from .uto import bored


def rotate(a, axis=(1,0,0)):
    return trimesh.transformations.rotation_matrix(a,axis)


def fork():
    # A square pillow slides down between horns onto a broad shoulder.
    pillow = trimesh.creation.annulus(.215,.5,.6,sections=48)
    v = pillow.vertices
    outer = np.linalg.norm(v[:,:2],axis=1)>.4
    v[outer,:2] *= .5/np.max(abs(v[outer,:2]),axis=1)[:,None]
    yield 'pillow',pillow.apply_transform(rotate(pi/2,(0,1,0)))
    yield 'stem',block(-.3,.3,-3,-.5,-.75,.75)
    yield 'keeper',block(-.3,.3,.5,.7,-.5,.5)
    for s in (-1,1):
        z = s*.625
        horn = bored(-.24,.24,-.84,.24,-.125,.125,0)
        horn.apply_scale([1.25,1.5,1])
        yield 'horn',horn.apply_translation([0,.76,z])
    # Opposite tapers fill the common draw slot and bear on the keeper.
    for upper in (False,True):
        wedge = block(-.05,.05,.7,.82,-1,1)
        v = wedge.vertices
        face = (v[:,1]<.76)==upper
        v[face,1] = .76+.04*v[face,2]
        yield 'clamp',wedge


def brazier():
    yield 'pan',trimesh.creation.cylinder(1.4,.16,sections=48).apply_transform(
        rotate(pi/2)).apply_translation([0,-1.38,0])
    for j in range(24):
        rib = block(1.28,1.4,-1.3,1.45,-.07,.07)
        yield 'ironrib',rib.apply_transform(rotate(j*pi/12,(0,1,0)))
    for h in (-1.14,0,1.3):
        hoop = trimesh.creation.annulus(1.4,1.52,.22,sections=48)
        yield 'band',hoop.apply_transform(rotate(pi/2)).apply_translation([0,h,0])
    for s in (-1,1):
        pin = trimesh.creation.cylinder(.21,1.28,sections=48)
        yield 'trunnion',pin.apply_transform(rotate(pi/2,(0,1,0))).apply_translation([s*2.16,0,0])


def beacon(angle):
    for role,m in brazier():
        yield role,m.apply_transform(rotate(angle))
    for s in (-1,1):
        for role,m in fork():
            yield role,m.apply_translation([2.4*s,0,0])


def watch(levels,angle):
    for x in (-3,3):
        for z in (-3,3):
            yield 'soseki',block(x-.6,x+.6,0,.5,z-.6,z+.6)
    for i in range(levels):
        y = .5+5*i
        for s in (-1,1):
            z = 3*s
            yield from wedged_bent(3,z,y,y+4)
            yield 'girt',block(z-.14,z+.14,y+3.35,y+3.61,-2.8,2.8)
            for x in (-3,3):
                yield from tokyo(x,y+4,z,s)
            yield 'keta',block(-3.9,3.9,y+4.64,y+4.82,z+s*.32-.2,z+s*.32+.2)
            for d in (-1,1):
                b = block(-2.8,2.8,0,.22,z-.1+d*.1,z+.1+d*.1)
                b.vertices[:,1] += y+1.6+d*.49*b.vertices[:,0]
                yield 'strut',b.copy()
                yield 'strut',b.apply_transform(rotate(pi/2,(0,1,0)))
        for j in range(32):
            x = -4+j*.25
            yield 'deck',block(x,x+.25,y+4.82,y+5,-4,4)
        if i==levels-1:
            for role,m in sori(5.6,5.6,1.55,.94,y+4,4):
                if max(abs(m.vertices.mean(0)[[0,2]]))>4:
                    yield role,m
    for role,m in beacon(angle):
        yield role,m.apply_translation([0,.5+5*levels+3,0])


def members():
    for j in range(4):
        w = 54-15*j
        yield 'ishi',block(-w,w,4*j-4,4*j,-10,10)
        yield 'ishi',block(-40,40,4*j-4,4*j,-40,-10)
    for i in range(-3,4):
        n = 3-abs(i)
        for role,m in watch(3+n,i*pi/10):
            yield role,m.apply_translation([15*i,4*n,0])
    for s in (-1,1):
        for role,m in gojunoto.members():
            yield role,m.apply_translation([24*s,12,-24])
