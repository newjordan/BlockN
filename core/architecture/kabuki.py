"""Shibai-goya, a 28 x 36 m timber playhouse. Y up; stage north (+Z)."""
from math import cos, sin, pi

import numpy as np
import trimesh

from .kigumi import block, wedged_bent
from .nohgaku import canopy


def revolve(angle=0):
    """Mawari-butai. Radians; the 48-sided apron clears the full swept circle."""
    def point(i, radius, square=False, turn=0):
        a = i*pi/24
        if square:
            radius /= max(abs(cos(a)), abs(sin(a)))
        return radius*cos(a+turn), 10+radius*sin(a+turn)

    def sector(i, inner, outer, bottom, top, square_in=False, square_out=False, turn=0):
        m = block(0,1,bottom,top,0,1)
        for v in m.vertices:
            v[0], v[2] = point(i+v[2], outer if v[0] else inner,
                               square_out if v[0] else square_in, turn)
        return m

    yield 'pivot', block(-.36,.36,0,2.65,9.64,10.36)
    def rotate(m):
        return m.apply_transform(trimesh.transformations.rotation_matrix(
            -angle,[0,1,0],[0,0,10]))
    yield 'hub', rotate(block(-1,1,2.65,3,9,11))
    for i in range(48):
        yield 'apron', sector(i,5.04,6,2.65,3,square_out=True)
        yield 'race', sector(i,4,4.6,0,1.5)
        yield 'rim', sector(i,4,4.6,2,2.32,turn=angle)
        yield 'spoke', sector(i,1,5,2.32,2.65,True,False,angle)
        for j in range(6):
            yield 'turntable', sector(i,1+j*2/3,1+(j+1)*2/3,2.65,3,j==0,False,angle)
        if i%2 == 0:
            x,z = point(i+.5,4.3)
            a = (i+.5)*pi/24
            wheel = trimesh.creation.cylinder(.25,.42,sections=24)
            wheel.apply_transform(trimesh.transformations.rotation_matrix(pi/2-a,[0,1,0]))
            yield 'roller', wheel.apply_translation([x,1.75,z])
        if i%4 == 0:
            x,z = point(i,5.54,True)
            yield 'stilt', block(x-.16,x+.16,0,2.65,z-.16,z+.16)
    for s in (-1,1):
        x = s*.78
        yield 'boss', rotate(block(x-.18,x+.18,2.32,2.65,9.04,10.96))


def lifts(rise=0):
    """Paired seri: sliding cages between stationary cheeks, flush at zero."""
    if not -2 <= rise <= 1:
        raise ValueError('seri travel')
    for side in (-1,1):
        c = side*8
        for a,b in ((c-2,c-1),(c+1,c+2)):
            yield 'wing', block(a,b,2.65,3,4,16)
            for z in (4.3,8,12,15.7):
                yield 'stilt', block(a+.3,a+.7,0,2.65,z-.2,z+.2)
        for a,b in ((4,8),(10,16)):
            yield 'wing', block(c-1,c+1,2.65,3,a,b)
            for z in (a+.24,b-.24):
                yield 'stilt', block(c-.2,c+.2,0,2.65,z-.2,z+.2)
        for x in (c-.89,c+.89):
            yield 'slider', block(x-.1,x+.1,-1.15+rise,2.75+rise,8.88,9.12)
            for z in (8.78,9.22):
                yield 'guide', block(x-.11,x+.11,-3.5,.75,z-.1,z+.1)
        yield 'seri', block(c-.99,c+.99,2.75+rise,3+rise,8.01,9.99)
        yield 'yoke', block(c-.99,c+.99,-1.35+rise,-1.15+rise,8.88,9.12)


def auditorium():
    for z in range(-17,4,2):
        for x in (-6.8,-5.2):
            yield 'stilt', block(x-.1,x+.1,0,2.58,z-.1,z+.1)
        yield 'sleeper', block(-7,-5,2.58,2.84,z-.1,z+.1)
    for i in range(8):
        yield 'hanamichi', block(-7+i*.25,-6.75+i*.25,2.84,3,-18,4)
    for x in (-9,-4,-2,0,2,4,6,8):
        for z in range(-16,4,2):
            for j in range(8):
                yield 'mat', block(x-1+j*.25,x-.75+j*.25,0,.25,z,z+2)
            yield 'divider', block(x-.99,x+.99,.25,.55,z,z+.06)
            yield 'divider', block(x-.99,x-.93,.25,.55,z+.06,z+2)
            for dx in (-.48,.48):
                for dz in (.5,1.46):
                    yield 'cushion', block(x+dx-.36,x+dx+.36,.25,.34,z+dz-.36,z+dz+.36)
    for s in (-1,1):
        for z in range(-18,19,4):
            yield 'upright', block(s*10-.16,s*10+.16,0,9,z-.16,z+.16)
        for y in (1,4.5,8):
            for x in (10.32*s,13.6*s):
                yield 'ledger', block(x-.16,x+.16,y-.48,y-.16,-18,18)
                for z in range(-18,19,4):
                    yield 'cleat', block(x-.16,x+.16,y-.77,y-.48,z-.15,z+.15)
            for z in range(-18,18,2):
                for j in range(10):
                    yield 'floor', block(*sorted((10.16*s,13.8*s)),y-.16,y,z+.2*j,z+.2*j+.2)
                yield 'partition', block(*sorted((10.16*s,13*s)),y,y+.68,z,z+.06)
                for j in range(1,10):
                    c = z+.2*j
                    yield 'baluster', block(s*10.25-.045,s*10.25+.045,y,y+.68,c-.04,c+.04)
                yield 'rail', block(s*10.25-.09,s*10.25+.09,y+.68,y+.8,z,z+2)


def members(angle=0, rise=0):
    yield from revolve(angle)
    yield from lifts(rise)
    yield from auditorium()
    for z in range(-18,19,4):
        for x in (-14,14):
            yield 'ishi', block(x-.42,x+.42,-.4,0,z-.42,z+.42)
        yield from wedged_bent(14,z,0,11)
        yield 'beam', block(-14.3,14.3,11,11.5,z-.18,z+.18)
        for x in range(-12,13,3):
            h = 12+(12-abs(x))*.36
            yield 'strut', block(x-.14,x+.14,11.5,h,z-.14,z+.14)
    for x in range(-12,13,3):
        h = 12+(12-abs(x))*.36
        yield 'keta', block(x-.16,x+.16,h,h+.32,-19.2,19.2)
    yield from canopy(15,19.2,-19.2,11.24,.36)
    for s in (-1,1):
        for i in range(120):
            z = -18+.3*i
            yield 'siding', block(14.26*s-.06,14.26*s+.06,0,11.24,z,z+.3)
        for i in range(-35,35):
            a,b = .4*i,.4*(i+1)
            g = block(*sorted((s*a,s*b)),4 if s<0 and -6<=i<6 else 0,16.64,18.2*s-.06,18.2*s+.06)
            g.vertices[g.vertices[:,1]>16,1] -= abs(g.vertices[g.vertices[:,1]>16,0])*.36
            yield 'plaster', g
    for i in range(70):
        x = -14+i*.4
        yield 'lattice', block(x,x+.065,4,8,-18.34,-18.26)
        if abs(x+.2)>6:
            yield 'curtain', block(x,x+.4,3.1,9.9,3.78,3.92)
    for x in (-8,8):
        yield 'batten', block(x-.08,x+.08,10.84,11,2,6)
        yield 'hanger', block(x-.06,x+.06,10.12,10.84,3.8,3.9)
    yield 'rod', block(-10,10,9.9,10.12,3.74,3.96)
    for i in range(28):
        x = -14+i
        yield ('indigo','persimmon','green')[i%3], block(x,x+.98,2.45,4,-18.46,-18.34)
        yield 'crest', block(x+.28,x+.7,3,3.42,-18.5,-18.46)
        m = block(x,x+1,4,4.2,-21,-18.26)
        m.vertices[:,1] += (21+m.vertices[:,2])*.28
        yield 'kawara', m
    for x in range(-12,13,4):
        yield 'porch', block(x-.12,x+.12,0,4,-21,-20.76)
