"""Misogi ravine: three rocking cedar flumes between double-eaved halls."""
import numpy as np
import trimesh
from .kakehi import viaduct
from .hakama_shoro import rod
from .kigumi import block, solid, sori, wedged_bent, tokyo, _U, _V, _W


def rocker():
    # The bottom sits tangent to the spindle; two saddles cradle its lower arc.
    yield 'axle', rod([-1.9,0,0],[1.9,0,0],.24)
    yield 'sole', block(-1.18,1.18,.24,.4,-2.8,2.8)
    yield 'pour', block(-.85,.85,.24,.4,2.8,4.05)
    yield 'heel', block(-1,1,.4,1.28,-2.8,-2.62)
    for s in (-1,1):
        def ends(a,b):
            return sorted((s*a,s*b))
        yield 'side', block(*ends(1,1.18),.4,1.28,-2.8,2.8)
        for j in range(12):
            a = (j+12+_V)*np.pi/12
            y,z = np.sin(a),np.cos(a)
            # Increasing angle runs from +Z towards +Y.
            r = .4/np.maximum(abs(y),abs(z))
            r = .24+(r-.24)*_W
            yield 'shoe', solid(np.column_stack((s*.88+.3*_U-.15,r*y,r*z)))
        for z in (-.32,.32):
            yield 'strap', block(*ends(.73,1.03),0,.24,z-.08,z+.08)
        for z in (-.14,.06):
            yield 'fork', block(*ends(1.9,2.08),-.14,.14,z,z+.08)
        yield 'end', block(*ends(2.08,2.23),-.14,.14,-.14,.14)
        key = block(*ends(1.9,2.08),-.5,.14,-.06,.06)
        yield "head", block(*ends(1.9,2.08),.14,.5,-.09,.09)
        yield 'tusk', key


def bearings():
    for x in (-1.62,1.62):
        for j in range(24):
            a = (j+12+_V)*np.pi/12
            y,z = np.sin(a),np.cos(a)
            r = .52/np.maximum(abs(y),abs(z))
            r = .24+(r-.24)*_W
            yield 'bearing', solid(np.column_stack((x-.28+.56*_U,r*y,r*z)))


def cascade(angle):
    if not 0 <= angle <= 18:
        raise ValueError('outside tipping range')
    turn = trimesh.transformations.rotation_matrix(np.radians(angle),[1,0,0])
    yield 'water', block(-3,3,-.4,0,82,101)
    for i in range(3):
        y,z = 12-4*i,83.1+6*i
        for x in (-1.62,1.62):
            yield 'pier', block(x-.28,x+.28,0,y-.52,z-.52,z+.52)
        for role,m in bearings():
            yield role,m.apply_translation([0,y,z])
        for role,m in rocker():
            yield role,m.apply_transform(turn).apply_translation([0,y,z])


def hall():
    yield 'ishi', block(-10,10,-1,2,-14,14)
    for i in range(2):
        w,d,h = 8-2*i,12-2*i,2+8*i
        for j in range(2*d):
            yield 'deck', block(-w-1,w+1,h,h+.36,j-d,j-d+1)
        for z in range(-d,d+1,2):
            yield from wedged_bent(w,z,h+.36,h+7)
            for s in (-1,1):
                for role,m in tokyo(0,h+7,0,s):
                    m.vertices[:,[0,2]] = m.vertices[:,[2,0]]*[1,-1]
                    yield role,m.apply_translation([s*w,0,z])
                if z<d:
                    for k in range(10):
                        t = z+.2*k
                        yield 'renji', block(s*w-.06,s*w+.06,h+3,h+6,t+.06,t+.14)
                    for u in (h+2.8,h+6):
                        yield 'sill', block(s*w-.11,s*w+.11,u,u+.2,z,z+2)
        for s in (-1,1):
            yield 'keta', block(s*w-.25,s*w+.25,h+7.64,h+8,-d-.4,d+.4)
        yield from sori(w+2,d+2,w+1.6 if i else 3,5 if i else 2,h+7,rows=12)
    yield 'ridge', block(-.4,.4,22,22.6,-4.5,4.5)
    for z in (-4,4):
        yield 'mast', block(-.24,.24,17,22,z-.24,z+.24)
    for z in (-7,0,7):
        yield 'basin', block(-4,4,2.36,3,z-1.5,z+1.5)
        yield 'water', block(-3.7,3.7,3,3.42,z-1.2,z+1.2)
        for s in (-1,1):
            yield 'rim', block(-4,4,3,3.55,z+s*1.35-.15,z+s*1.35+.15)
            yield 'rim', block(s*3.85-.15,s*3.85+.15,3,3.55,z-1.2,z+1.2)
    yield "landing", block(-4,4,2,2.36,12,14)
    for j in range(12):
        yield 'tread', block(-4,4,0,2.36*(12-j)/12,14+.4*j,14.4+.4*j)


def members(angle=12):
    for role,m in viaduct():
        if role == "bank" and m.bounds[1,2] > 80:
            m.vertices[:,2] = np.minimum(m.vertices[:,2],80)
        yield role,m
    yield from cascade(angle)
    for x in (-13,13):
        for role,m in hall():
            yield role,m.apply_translation([x,0,91])
