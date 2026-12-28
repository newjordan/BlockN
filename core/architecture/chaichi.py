"""Chaichi: tea exchange on three rising streets. Metres, Y up."""
import numpy as np
import trimesh
from . import imoji
from .garan import place
from .kigumi import block, sori, tokyo, wedged_bent, solid, _U, _V, _W
from .uto import bored


def fulcrum():
    # Square arbor, continuous across the lever and both circular bearings.
    yield 'lever',bored(-.75,2.125,-.12,.12,-.32,.32,0).apply_scale([4,4,1])
    halves = []
    for s in (-1,1):
        m = bored(*sorted([0,.78*s]),-.08,.08,-.16,.16,.65*s).apply_scale([2,2,1])
        m.update_faces(~(m.triangles[:,:,0]==0).all(axis=1))
        m.vertices[:] = m.vertices[:,[2,1,0]]*[-1,1,1]
        halves.append(m)
    shaft = trimesh.util.concatenate(halves)
    shaft.merge_vertices()
    yield 'arbor',shaft
    for s in (-1,1):
        yield 'lock',block(-.47,.47,-.08,.08,s*1.3-.08,s*1.3+.08)
        for i in range(24):
            a = (i+_U)*np.pi/12
            r = .16/np.maximum(abs(np.sin(a)),abs(np.cos(a)))
            r += (.46-r)*_V
            yield 'journal',solid(np.column_stack((r*np.sin(a),r*np.cos(a),s*.77-.45+.9*_W)))
        yield 'standard',block(-.38,.38,-5,-.46,s*.77-.38,s*.77+.38)


def collar(x):
    m = bored(-.07,.07,-.06,.06,-.22,.22,0).apply_scale([8,12,1])
    m.vertices[:] = m.vertices[:,[2,1,0]]*[-1,1,1]+[x,0,0]
    return m


def scale(station):
    """Level poses. Two metre load arm; poise moves in quarter-metre steps."""
    if station not in range(21):
        raise ValueError('station 0–20')
    yield from fulcrum()
    for i in range(21):
        x = 3+i*.25
        yield 'graduation',block(x-.022,x+.022,.48,.49,-.3,.3 if i%4==0 else 0)
    x = 3+station*.25
    # Paint marks are raised: recess the travelling shoe's soffit by 10 mm.
    shoe = collar(x)
    shoe.vertices[np.isclose(shoe.vertices[:,1],.48),1] += .01
    yield 'shoe',shoe
    yield 'poise',block(x-.55,x+.55,-2,-.72,-.55,.55)
    yield 'sling',collar(-2)
    yield 'spreader',block(-2.12,-1.88,-.9,-.72,-1.16,1.16)
    for z in (-1.08,1.08):
        yield 'line',block(-2.05,-1.95,-3.6,-.9,z-.05,z+.05)
    yield 'tray',block(-3.22,-.78,-3.8,-3.6,-1.2,1.2)
    for dx in (-.55,.55):
        for z in (-.65,0,.65):
            yield 'lot',block(-2.5+dx,-1.5+dx,-3.6,-2.8,z-.29,z+.29)


def gallery():
    for x in range(-27,28,3):
        yield from place(wedged_bent(4,0,0,5),x,0,1)
        for s in (-1,1):
            yield from tokyo(x,5,s*4,s)
        yield 'crossbeam',block(x-.21,x+.21,6,6.4,-4.5,4.5)
        yield 'king',block(x*.84-.16,x*.84+.16,6.7,10,-.2,.2)
    for s in (-1,1):
        yield 'purlin',block(-27.4,27.4,5.64,6,s*4-.24,s*4+.24)
    yield 'bed',block(-27.3,27.3,6.4,6.7,-.27,.27)
    yield from sori(29,6,5.8,3.6,6.4,12)
    yield 'ridge',block(-23.5,23.5,10,10.5,-.25,.25)
    for i in range(18):
        x = -25.5+3*i
        for d in (-1,1):
            yield 'leg',block(x+d-.1,x+d+.1,0,.87,-2,-1)
        yield 'counter',block(x-1.35,x+1.35,.87,1,-2.2,-.8)
        for j in range(4):
            a = x-1.2+.6*j
            yield 'sample',block(a,a+.54,1,1.34,-1.96,-1.12)
            yield 'tea',block(a+.03,a+.51,1.34,1.39,-1.91,-1.17)
        for j in range(3):
            for k in range(3-j):
                a = x-1.35+j*.45+k*.9
                yield 'chest',block(a,a+.9,.75*j,.75*j+.75,2,3.5)
        for j in range(6):
            a = x-1.28+.43*j
            yield ('indigo' if i%2 else 'madder'),block(a,a+.41,3,4.35,-4.08,-4.02)


def members(west=4,east=18):
    yield 'court',block(-34,34,-2,0,-26,40)
    for s,n in [(-1,west),(1,east)]:
        for role,m in place(imoji.tower(),15*s,-14):
            if role not in ('board','renji') or m.bounds[0,1]>=10:
                yield role,m
        for role,m in place(scale(n),15*s-2,-14):
            yield role,m.apply_translation([0,5,0])
    for i in range(3):
        if i:
            yield 'terrace',block(-34,34,0,4*i,13*i,13*i+13)
            for s in (-1,1):
                for j in range(20):
                    z = 13*i-8+j*.4
                    yield 'tread',block(31*s-2,31*s+2,4*i-4,4*i-3.8+.2*j,z,z+.4)
        for role,m in place(gallery(),0,6.5+i*13):
            yield role,m.apply_translation([0,4*i,0])
