"""Wieliczka-inspired shaft cathedral, shown stripped of surrounding rock. Y up."""
from math import pi, tan
import numpy as np
import trimesh
from .garan import place
from .hakama_shoro import rod
from .kigumi import block, solid, _U, _V, _W
from .woolhall import cut_stock, brace


def spiders():
    """Square arbor with continuous sunk keyway; drifts enter from opposite ends."""
    yield 'arbor',cut_stock([-.36,-.13,.13,.36],[-.36,.24,.36],[-3,3],
                            lambda i,j,k: (i,j)!=(1,1))
    for side in (-1,1):
        boss = cut_stock([-.8,-.36,-.13,.13,.36,.8],[-.8,-.36,.36,.55,.8],[-.34,.34],
                         lambda i,j,k: not (j==1 and 1<=i<=3 or i==2 and j==2))
        for role,m in [('boss',boss),('drift',block(-.13,.13,.24,.55,-.54,.54))]:
            _,y,z = m.vertices.T
            top = y==.55
            y[top] += side*.18*z[top]
            yield role,m.apply_translation([0,0,side*1.5])


def windlass():
    yield from spiders()
    for side in (-1,1):
        z = 1.5*side
        for i in range(4):
            arm = block(.8,2.7,-.18,.18,z-.23,z+.23)
            yield 'spoke',arm.apply_transform(trimesh.transformations.rotation_matrix(i*pi/2,[0,0,1]))
        for i in range(32):
            r = 2.9+.32*_U
            rim = solid(np.column_stack((r,r*tan(pi/32)*(2*_V-1),z-.18+.36*_W)))
            yield 'rim',rim.apply_transform(trimesh.transformations.rotation_matrix(i*pi/16,[0,0,1]))
        yield 'journal',rod([0,0,3*side],[0,0,4.6*side],.3)
        yield 'bearing',block(-.85,.85,-.76,-.3,4*side-.48,4*side+.48)
    for i in range(32):
        r = 2.7+.2*_U
        stave = solid(np.column_stack((r,r*tan(pi/32)*(2*_V-1),-2+4*_W)))
        yield 'stave',stave.apply_transform(trimesh.transformations.rotation_matrix(i*pi/16,[0,0,1]))
    for j in range(17):
        yield 'rope',trimesh.creation.annulus(2.92,3.03,.106,sections=32).apply_translation([0,0,(j-8)*.11])


def face(h):
    yield 'mast',block(3.68,4.32,h,h+10,3.68,4.32)
    for x in (-4,4):
        yield 'knee',brace(x,h+6,4,-.68*x,3.4)
    for y in (h+3.84,h+9.4):
        yield 'tie',block(-5,5,y,y+.6,3.67,4.33)
    for i in range(48):
        q = (i+_U)/24-1
        for j in range(28):
            t = (j+_W)/28
            r = .25+7.25*t
            y = h+10+9*(1-t)**1.5+.11*_V
            yield 'shingle',solid(np.column_stack((r*q,y,r)))
        yield 'fascia',block((i-24)*.3125,(i-23)*.3125,h+9.62,h+10,7.4,7.57)


def tower(levels):
    h = 6*levels
    for x in (-5,5):
        for z in (-5,5):
            yield 'foot',block(x-1.8,x+1.8,-.6,0,z-1.8,z+1.8)
            for i in range(10*levels):
                y = i*.5+i//10
                for d in (-1.1,0,1.1):
                    yield 'crib',block(x-1.6,x+1.6,y,y+.25,z+d-.17,z+d+.17)
                    yield 'cross',block(x+d-.17,x+d+.17,y+.25,y+.5,z-1.6,z+1.6)
    for level in range(levels):
        y = level*6+5
        # Each crib lift bears the next through a one-metre grillage.
        for turn in range(4):
            def gallery():
                for z in (3.8,5,6.2):
                    yield 'girder',block(-6.6,3.3,y,y+.46,z-.18,z+.18)
                for i in range(12):
                    x = i*.84-6.8
                    yield 'joist',block(x,x+.2,y+.46,y+.84,3,7)
                for i in range(50):
                    x = i*.2-7
                    yield 'board',block(x,x+.2,y+.84,y+1,3,7)
                    if -3<x<3 and (turn%2==0 or level>=3):
                        yield 'baluster',block(x,x+.075,y+1,y+2.15,6.75,6.86)
                if turn%2==0 or level>=3:
                    yield "rail",block(-3.5,3.5,y+2.15,y+2.29,6.7,6.91)
                if level<levels-1:
                    for s in (-1,1):
                        yield 'arch',brace(s*3.4,y+2,5,-s*3.4,4)
            yield from place(gallery(),0,0,turn)
    for turn in range(4):
        yield from place(face(h),0,0,turn)
    for role,m in windlass():
        yield role,m.apply_translation([0,h+5.2,0])
    yield 'rope',rod([2.96,4,.88],[2.96,h+5.2,.88],.055)
    yield 'sling',rod([2.96,4,.88],[1.8,3.1,.88],.055)
    yield 'cage',block(.76,2.84,.2,.46,-.16,1.92)
    for x in (.86,2.74):
        for z in (-.06,1.82):
            yield 'hanger',rod([x,.46,z],[x,2.94,z],.08)
    yield 'cage',block(.76,2.84,2.94,3.1,-.16,1.92)
    yield 'spire',block(-.25,.25,h+18,h+22,-.25,.25)
    yield 'gilt',rod([0,h+20,0],[0,h+20.7,0],.58)


def members():
    yield 'ishi',block(-31,31,-1,-.6,-10,10)
    for x in (-22,0,22):
        yield from place(tower(3 if x else 5),x,0)
    for x in (-11,11):
        for y in (6,12,18):
            for z in (-1.2,1.2):
                yield 'girder',block(x-4,x+4,y-.64,y-.2,z-.2,z+.2)
                yield 'rail',block(x-4,x+4,y+1,y+1.16,z-.1,z+.1)
                for i in range(32):
                    a = x-4+i*.25
                    yield 'baluster',block(a,a+.08,y,y+1,z-.06,z+.06)
            for i in range(40):
                a = x-4+i*.2
                yield 'board',block(a,a+.2,y-.2,y,-1.5,1.5)
