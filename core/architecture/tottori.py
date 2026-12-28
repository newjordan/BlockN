"""Tottori-inspired nashi palace. Invented sliding dogs; metres, Y up."""
from math import pi, sin, cos
import numpy as np
import trimesh
from trimesh.transformations import rotation_matrix
from .aveiro import eye
from .garan import place
from .hida import timber
from .kigumi import block, solid, _U, _V, _W
from .kiso_chutes import exchange
from .woolhall import cut_stock


STEP = pi/8


def hub(r,z,h):
    m = trimesh.creation.annulus(.12,r,h,sections=16)
    xy = m.vertices[:,:2]
    inner = np.linalg.norm(xy,axis=1)<.15
    xy[inner] *= .12/abs(xy[inner]).max(1)[:,None]
    return m.apply_translation([0,0,z+h/2])


def ratchet(angle=0,lift=.0):
    """Raise dog before winding, seat only at one of sixteen detents."""
    if not 0<=lift<=.28 or (lift<.2 and abs(angle/STEP-round(angle/STEP))>1e-9):
        raise ValueError('lift dog clear of crown')
    turn = rotation_matrix(angle,[0,0,1])
    for s in (-1,1):
        yield 'bearing',eye(s*.68,.32,.23)
        yield 'bush',hub(.22,s*.68-.16,.32).apply_transform(turn)
    yield 'shaft',block(-.12,.12,-.12,.12,-1.32,.98).apply_transform(turn)
    yield 'drum',hub(.42,-.52,1.04).apply_transform(turn)
    yield 'wheel',hub(.8,-1.18,.34).apply_transform(turn)
    for i in range(16):
        # Radial stop face, planar ramp, full bearing on one polygon facet.
        pts = [(0,.8),(0,1.1),(.8*sin(STEP),.8*cos(STEP))]
        tooth = trimesh.convex.convex_hull([(x,y,z) for x,y in pts for z in (-1.18,-.84)])
        yield 'tooth',tooth.apply_transform(rotation_matrix(angle+i*STEP,[0,0,1]))
    yield 'dog',block(-.14,0,.91+lift,1.98+lift,-1.15,-.87)
    yield 'guide',cut_stock([-.5,-.14,0,.5],[1.22,1.56],[-1.26,-1.15,-.87,-.5],
                            lambda i,j,k: i!=1 or k!=1)
    yield 'back',block(-.5,.5,.5,1.22,-.84,-.52)


def vault(h):
    for j in range(-8,9):
        z = j*4
        for s in (-1,1):
            x = s*7.16
            yield 'post',block(x-.2,x+.2,0,h,z-.22,z+.22)
            yield 'brace',timber((x,h-3,z),(x,h,z+3 if j<8 else z-3),.13)
        for i in range(-16,16):
            a = (i+_U)*pi/32
            r = 7+.32*_V
            yield 'bow',solid(np.column_stack((r*np.sin(a),h+r*np.cos(a),z+.44*_W-.22)))
    for i in range(-16,17):
        a = i*pi/32
        x,y = 7.32*sin(a),h+7.32*cos(a)
        yield 'lath',timber((x,y,-33),(x,y,33),.09)
        if i%2:
            for j in range(-16,16):
                z = 2*j+1
                yield 'shoot',timber((x,y,z),(x-.38,y-.62,z+.33),.045)
                yield 'leaf',timber((x,y,z),(x+.55,y-.22,z+.6),.135)
                pear = trimesh.creation.icosphere(subdivisions=0,radius=.24)
                yield 'nashi',pear.apply_translation([x-.38,y-.78,z+.33])
    for s in (-1,1):
        x = 5*s
        for role,m in ratchet():
            yield role,m.apply_transform(rotation_matrix(pi/2,[0,1,0])).apply_translation([x,h,-34])
        for side in (-1,1):
            u = x+side*.68
            yield 'stile',block(u-.16,u+.16,0,h-.5,-34.5,-33.5)
        yield 'cord',timber((x,h+.42,-34),(x,h+.42,32),.045)
        yield 'anchor',block(x-.22,x+.22,0,h+.68,32,32.44)
        for j in range(-8,8):
            z = 4*j
            yield 'hanger',timber((x,h+.42,z),(x,h+4.92,z),.052)


def members():
    for j in range(-2,3):
        h = 8-3*abs(j)
        x = 18*j
        yield 'dune',block(x-9,x+9,-1,h,-38,35)
        for role,m in vault(6+h):
            yield role,m.apply_translation([x,h,0])
    yield 'court',block(-63,63,-1,2,35,55)
    for x in (-44,0,44):
        scale = .65 if x else 1
        height = 18 if x else 32
        for level in range(0,height-2,8):
            y = 2+scale*level
            for i in range(-3,4):
                u = x+8*i*scale
                for s in (-1,1):
                    z = 45+s*5*scale
                    if i<3:
                        yield 'girt',block(u+.52*scale,u+7.48*scale,y+7*scale,y+7.5*scale,z-.2,z+.2)
                        for a in (0,1):
                            yield 'strut',timber((u+(.5+7*a)*scale,y+3*scale,z),
                                                 (u+4*scale,y+7*scale,z),.21*scale)
        for role,m in place(exchange(height),x,45,scale=scale):
            yield role,m.apply_translation([0,2,0])
