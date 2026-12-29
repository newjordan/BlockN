"""Kurama fire ascent — speculative festival sanctuary, metres Y-up.
A square drive through the cedar turns two round journals. Outboard
linch keys turn with the shaft; the square-faced pillow blocks stay put.
"""
from math import pi, cos, sin
import numpy as np
import trimesh
from .kigumi import block, mitesaki, sori, wedged_bent
from .woolhall import cut_stock


def pivot(angle=0):
    if not 0 <= angle <= pi/3:
        raise ValueError('standard travel')
    rot = trimesh.transformations.rotation_matrix(angle,[1,0,0])
    mast = cut_stock([-.38,.38],[-1.8,-.16,.16,9],[-.38,-.16,.16,.38],
                     lambda i,j,k: (j,k)!=(1,1))
    yield 'cedar',mast.apply_transform(rot)
    yield 'drive',block(-.38,.38,-.16,.16,-.16,.16).apply_transform(rot)
    for s in (-1,1):
        axis = [[s*.38,0,0],[s*.92,0,0]]
        yield 'journal',trimesh.creation.cylinder(.24,segment=axis,sections=48).apply_transform(rot)
        ring = trimesh.creation.annulus(.242,.5,height=.48,sections=48)
        v = ring.vertices[:,:2]
        outside = np.linalg.norm(v,axis=1)>.4
        v[outside] *= .5/np.max(abs(v[outside]),axis=1)[:,None]
        ring.apply_transform(trimesh.transformations.rotation_matrix(pi/2,[0,1,0]))
        yield 'yoke',ring.apply_translation([s*.65,0,0])
        end = cut_stock([.92,.96,1.08,1.2],[-.16,.16],[-.16,-.06,.06,.16],
                        lambda i,j,k: (i,k)!=(1,1))
        key = block(.96,1.08,-.44,.44,-.06,.06)
        for role,m in [('tip',end),('linch',key)]:
            x,y,_ = m.vertices.T
            mask = np.isclose(x,1.08)
            x[mask] += .08*y[mask]
            yield role,m.apply_scale([s,1,1]).apply_transform(rot)


def standard(angle):
    yield from pivot(angle)
    for x in (-.65,.65):
        yield 'prop',block(x-.24,x+.24,-2.6,-.5,-.5,.5)
    rot = trimesh.transformations.rotation_matrix(angle,[1,0,0])
    for j in range(32):
        a = j*pi/16
        def point(h,r):
            return [r*cos(a),h,r*sin(a)]
        for role,start,end,r in [('reed',point(7,.48),point(10,1),.103),
                                 ('flame',point(9.85,.86),point(11+sin(7*a),.3),.15)]:
            yield role,trimesh.creation.cylinder(r,segment=[start,end],sections=8).apply_transform(rot)
    for h in (7,8,9,9.8):
        r = .6+(h-7)*.52/3
        hoop = trimesh.creation.annulus(r-.04,r,height=.14,sections=32)
        yield 'hoop',hoop.apply_transform(trimesh.transformations.rotation_matrix(pi/2,[1,0,0])).apply_translation([0,h,0]).apply_transform(rot)


def hall(a,h):
    for z in (-4,0,4):
        yield from wedged_bent(a,z,0,h)
    for s in (-1,1):
        yield 'cap',block(-a-.3,a+.3,h,h+.4,s*4-.25,s*4+.25)
        for x in range(-a,a+1,2):
            yield from mitesaki(x,h+.4,s*4,s)
        yield 'plate',block(-a-1,a+1,h+2.2,h+2.5,s*5.8-.22,s*5.8+.22)
        for z in range(-3,4):
            yield 'lantern',block(s*a-.31,s*a+.31,h-2,h-.6,z-.32,z+.32)
        yield 'rail',block(s*a-.16,s*a+.16,h-.6,h-.34,-4,4)
    for x in range(-a+1,a,2):
        yield 'noren',block(x-.98,x+.98,h-1.8,h-.65,-4.16,-4.11)
        for j in range(8):
            yield 'renji',block(x-1+j/4,x-.92+j/4,0,h-.65,4.11,4.22)
    yield from sori(a+3,7,6.9,h*.62,h+2.5,rows=21)
    yield 'ridge',block(3.9-a,a-3.9,h*1.62+2.5,h*1.62+3,-.21,.21)


def members():
    for i in range(7):
        y,z = 3.6*i,20*i
        yield 'ishi',block(-26,26,-1,y-.24,z,z+14)
        for j in range(56):
            yield 'board',block(-26,26,y-.24,y,z+j/4,z+(j+1)/4)
        for s in (-1,1):
            for role,m in hall(6,5+i*.62):
                yield role,m.apply_translation([s*17,y,z+7])
            for role,m in standard((6-i)*pi/18):
                yield role,m.apply_translation([s*5,y+2.6,z+2])
            yield 'ishi',block(s*15-11,s*15+11,-1,y+3.6,z+14,z+20)
        for k in range(20):
            yield 'tread',block(-4,4,-1,y+.18*(k+1),z+14+.3*k,z+14.3+.3*k)
    yield 'apron',block(-23,23,-1,25.2,140,160)
    for role,m in hall(18,16):
        yield role,m.apply_translation([0,25.2,150])
