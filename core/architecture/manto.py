"""Mantō: a mountain festival pagoda and two folding lantern screens. Y up."""
from math import asin, sqrt
import numpy as np
import trimesh
from . import gojunoto
from .kigumi import block, mitesaki, sori, wedged_bent
from .uto import bored


def link():
    """Three octagonal eyes on 1.5 m centres, internal seams removed."""
    cells = []
    for x,l,r in [(-1.5,-1.69,-.75),(0,-.75,.75),(1.5,.75,1.69)]:
        rim = [(l,-.16),(x,-.16),(r,-.16),(r,0),(r,.16),(x,.16),(l,.16),(l,0)]
        ring = [(x+.092*np.cos(t),.092*np.sin(t)) for t in np.arange(-3,5)*np.pi/4]
        vertices = [(a,b,z) for z in (-.07,.07) for a,b in rim+ring]
        faces = []
        for i in range(8):
            j = (i+1)%8
            for a,b,c,d in [(i,j,j+16,i+16),(j+8,i+8,i+24,j+24),
                            (i,i+8,j+8,j),(i+16,j+16,j+24,i+24)]:
                faces.extend([(a,b,c),(a,c,d)])
        m = trimesh.Trimesh(vertices,faces,process=False)
        m.update_faces(~np.isclose(abs(m.triangles[:,:,0]),.75).all(1))
        cells.append(m)
    body = trimesh.util.concatenate(cells)
    body.merge_vertices()
    return body


def pivot():
    # Round journal ends at a square tenon through the lantern rail.
    yield 'journal',trimesh.creation.cylinder(.084,.32,sections=16)
    yield 'button',trimesh.creation.cylinder(.14,.06,sections=16).apply_translation([0,0,.19])
    tail = bored(-.62,-.16,-.08,.08,-.08,.08,-.48)
    tail.vertices[:] = tail.vertices[:,[2,1,0]]*[-1,1,1]
    yield 'tail',tail
    yield 'cotter',block(-.23,.23,-.04,.04,-.52,-.44)


def scissors(pitch):
    if not 1.6 <= pitch <= 2.6:
        raise ValueError('lantern pitch outside travel')
    angle = asin(pitch/3)
    reach = sqrt(9-pitch**2)/2
    stock = link()
    for i in range(8):
        for s in (-1,1):
            arm = stock.copy().apply_transform(trimesh.transformations.rotation_matrix(s*angle,[0,0,1]))
            yield 'arm',arm.apply_translation([0,-i*pitch,s*.08])
        for role,m in pivot():
            yield role,m.apply_translation([0,-i*pitch,0])
    for i in range(9):
        for s in (-1,1):
            pin = trimesh.creation.cylinder(.084,.38,sections=16)
            yield 'knuckle',pin.apply_translation([s*reach,(.5-i)*pitch,0])


def curtain(pitch):
    for x in (-8,8):
        for role,m in scissors(pitch):
            yield role,m.apply_translation([x,21,0])
        yield 'hanger',block(x-.15,x+.15,21.14,23,-.44,-.16)
    for i in range(8):
        y = 21-i*pitch
        for s in (-1,1):
            rail = bored(*sorted((0,s*5.4)),-.07,.07,-.44,-.16,s*4).apply_scale([2,2,1])
            yield 'batten',rail.apply_translation([0,y,0])
        for j in range(-10,11):
            yield "hook",block(j-.04,j+.04,y-.19,y-.14,-1.05,-.22)
            yield 'string',block(j-.025,j+.025,y-.32,y-.19,-1.02,-.96)
            for k,r in enumerate((.22,.32,.38,.41,.41,.38,.32,.22)):
                h = y-.32-.124*k
                role = 'lacquer' if k in (0,7) else ('amber' if (j+i)%3 else 'scarlet')
                yield role,gojunoto.drum(r,h-.108,h).apply_translation([j,0,-.99])
                if k<7:
                    yield 'rib',gojunoto.drum(r,h-.124,h-.108).apply_translation([j,0,-.99])


def hall(pitch):
    yield from curtain(pitch)
    for z in (-4,-2,2,4):
        yield from wedged_bent(12,z,0,23)
    for x in (-12,12):
        yield 'plate',block(x-.32,x+.32,23,23.6,-4.4,4.4)
        for z in (-4,4):
            yield from mitesaki(x,23.6,z,z//4)
        for i in range(6):
            yield 'girt',block(x-.16,x+.16,i*4+.5,i*4+.8,-4,4)
        for j in range(39):
            z = (j-19)*.2
            yield 'renji',block(x-.08,x+.08,.8,22,z-.04,z+.04)
    yield 'lintel',block(-12.32,12.32,23,23.6,-.55,.55)
    for x in range(-10,11,2):
        yield 'queen',block(x-.2,x+.2,23.6,25.4,-.2,.2)
        for z in (-4,4):
            yield "stool",block(x-.2,x+.2,22.61,23.6,z-.2,z+.2)
            yield from mitesaki(x,23.6,z,z//4)
    for x in range(-12,13,2):
        yield 'beam',block(x-.18,x+.18,25.4,25.8,-6,6)
    for z in range(-6,7,2):
        t = (7-abs(z))/6.9
        top = 25.72+4*(.48*t+.52*t*t)
        if top>26.2:
            for x in range(-8,9,2):
                yield "strut",block(x-.14,x+.14,25.8,top-.24,z-.14,z+.14)
        yield "purlin",block(-8-abs(z),8+abs(z),max(25.8,top-.24),top,z-.15,z+.15)
    yield from sori(15,7,6.9,4,25.9,16)
    yield 'ridge',block(-8.3,8.3,29.85,30.34,-.21,.21)


def members(pitch=2.55):
    for i in range(4):
        z = -31+5*i
        yield 'ishi',block(-46+i,46-i,i*2-2,i*2,z,22)
        for j in range(10):
            yield 'approach',block(-6,6,i*2-2,i*2-1.8+.2*j,z-4+.4*j,z-3.6+.4*j)
    for role,m in gojunoto.members():
        yield role,m.apply_translation([0,6,7])
    for s in (-1,1):
        for role,m in hall(pitch):
            yield role,m.apply_translation([s*27,6,-6])
