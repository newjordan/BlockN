"""Ceremonial ship hall. Launch travel measured down the graded ways in plan."""
from math import pi
import trimesh
from . import kitamaebune as yard
from .kigumi import block, sori, tokyo, wedged_bent


def keel(z):
    """Opposed oak folding wedges confined between two cheeks."""
    for upper in (False, True):
        m = block(-.65,.65,1.4,1.72,z-.15,z+.15)
        v = m.vertices
        face = v[:,1] < 1.5 if upper else v[:,1] > 1.5
        v[face,1] = 1.56+.16*v[face,0]
        yield ('drive' if upper else 'bed'),m
    for c in (z-.175,z+.175):
        yield 'guide',block(-.65,.65,1.4,1.69,c-.025,c+.025)


def winch(s, travel):
    x = s*2.6
    yield 'plinth',block(x-1,x+1,0,.55,20,22)
    for role,r,a,b in [('flange',.83,.55,.76),('barrel',.55,.76,1.56),
                       ('flange',.83,1.56,1.76),('hub',.39,1.76,2.36)]:
        yield role,trimesh.creation.cylinder(radius=r,sections=32,
            segment=[[x,a,21],[x,b,21]])
    for j in range(8):
        coil = trimesh.creation.torus(.6,.05,major_sections=32,minor_sections=8)
        coil.apply_transform(trimesh.transformations.rotation_matrix(pi/2,[1,0,0]))
        yield 'coil',coil.apply_translation([x,.81+j*.1,21])
    for j in range(8):
        bar = block(.39,2.25,1.94,2.1,-.07,.07)
        bar.apply_transform(trimesh.transformations.rotation_matrix(j*pi/4,[0,1,0]))
        yield 'lever',bar.apply_translation([x,0,21])
    yield 'line',trimesh.creation.cylinder(radius=.05,sections=12,
        segment=[[2*s,.81,15-travel],[2*s,.81,21]])


def launch(travel):
    if not 0 <= travel <= 13:
        raise ValueError('runner outside ways')
    for role,m in yard.slip():
        if role=='keelbed':
            yield from keel(m.centroid[2]-travel)
        elif role in ('runner','bearer','shore'):
            yield role,m.apply_translation([0,0,-travel])
        else:
            yield role,m
    for role,m in yard.vessel():
        yield role,m.apply_translation([0,0,-travel])
    for s in (-1,1):
        yield from winch(s,travel)


def hall():
    # Two levels of side walks under a skirt roof, open centre for the yardarm.
    for z in range(-24,25,3):
        yield from wedged_bent(11,z,0,21)
        for s in (-1,1):
            x = 16*s
            yield 'pillar',block(x-.28,x+.28,0,12,z-.28,z+.28)
            for u,h in ((x,12),(11*s,21)):
                yield 'ishi',block(u-.68,u+.68,-1,0,z-.68,z+.68)
                yield from tokyo(u,h,z,s)
            for y in (5,10):
                yield 'joist',block(*sorted((s*10.7,s*16.3)),y-.35,y,z-.16,z+.16)
        yield 'tie',block(-12,12,21.64,22,z-.19,z+.19)
        if abs(z)<=12:
            yield 'king',block(-.24,.24,22,30.82,z-.24,z+.24)
    for s in (-1,1):
        for x,y in ((16*s,12.64),(11*s,22)):
            yield 'plate',block(x-.24,x+.24,y,y+.36,-25,25)
        for y in (5,10):
            for j in range(20):
                yield 'board',block(*sorted((s*(11+j/4),s*(11.25+j/4))),y,y+.14,-24,24)
            for i in range(241):
                z = i*.2-24
                yield 'renji',block(s*11.4-.05,s*11.4+.05,y+.14,y+1.2,z-.04,z+.04)
            yield 'rail',block(s*11.4-.1,s*11.4+.1,y+1.2,y+1.33,-24.1,24.1)
    yield from sori(19,28,6,3,12.4,10)
    yield from sori(14,27,13.9,9,22,22)
    yield 'ridge',block(-.28,.28,31,31.65,-13.5,13.5)
    for z in (-13.2,13.2):
        for i in range(8):
            yield 'gold',block(-.37,.37,31.65+i*.22,31.87+i*.22,z-.48+i*.05,z+.48-i*.05)


def members(travel=0):
    yield "court",block(-20,20,-5,-3.4,-31,29)
    for s in (-1,1):
        yield "ishi",block(*sorted((s*4,s*19)),-3.4,-1,-26,27)
    apron = block(-4,4,-3.4,0,18.5,27)
    v = apron.vertices
    v[v[:,1]==0,1] = .08*v[v[:,1]==0,2]
    yield "ishi",apron
    for role,m in launch(travel):
        if role=="ishi":
            m.vertices[m.vertices[:,1]<0,1] = -3.4-.08*m.vertices[m.vertices[:,1]<0,2]
        m.vertices[:,1] += .08*m.vertices[:,2]
        yield role,m
    yield from hall()
