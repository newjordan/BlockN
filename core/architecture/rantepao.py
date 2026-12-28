"""Rantepao-inspired stepped festival bowl. Invented double-drift tulak somba, metres Y up."""
from math import pi, tan
from trimesh.transformations import rotation_matrix
from .kigumi import block
from .toraja import house, canopy, height
from .woolhall import cut_stock

STEP = pi/5
CROWN = height(.25,11)-.8
SLOPE = height(.25,12)-height(.25,11)
SEAT = CROWN-1.8


def drift(m):
    # Each bore narrows toward its own exit. Preserve flat stock shoulders.
    x,y,_ = m.vertices.T
    for level,sign in ((.32,1),(.88,-1)):
        mask = abs(y-level)<.11
        y[mask] += sign*x[mask]*(y[mask]-level)*.4
    return m


def fork():
    ys = [0,.22,.42,.78,.98,1.2]
    zs = [-.5,-.1,.1,.5]
    jaw = cut_stock([-.46,-.18,.18,.46],[-1,*ys],zs,
                    lambda i,j,k: j==0 or (i!=1 and not (j in (2,4) and k==1)))
    yield 'jaw',drift(jaw)
    tongue = cut_stock([-.18,.18],ys+[1.8],zs,lambda i,j,k: not (j in (1,3) and k==1))
    top = tongue.vertices[:,1]>1.7
    tongue.vertices[top,1] += SLOPE*(tongue.vertices[top,2]+.5)
    yield 'blade',drift(tongue)
    for y in (.32,.88):
        yield 'drift',drift(block(-.7,.7,y-.1,y+.1,-.1,.1))


def roof():
    for role,m in canopy():
        if role not in ('mast','horn','ishi'):
            yield role,m
    for s in (-1,1):
        z = s*11.5
        yield 'ishi',block(-.85,.85,0,.4,z-.85,z+.85)
        yield 'mast',block(-.46,.46,.4,SEAT-1,z-.5,z+.5)
        for role,m in fork():
            if s<0:
                m.apply_transform(rotation_matrix(pi,[0,1,0]))
            yield role,m.apply_translation([0,SEAT,z])
        for i in range(16):
            y = 2+.72*i
            for d in (-1,1):
                for j in range(4):
                    x = d*j*.33
                    horn = block(-.165,.165,-.12,.12,-.13,.13)
                    u,v,w = horn.vertices.T
                    t = (u*d+.165)/.33+j
                    v[:] = y+v*(1-.19*t)+.039*t*t
                    yield 'buffalo',horn.apply_translation([x+.165*d,0,z+s*.63])


def terrace(h):
    for i in range(39):
        m = block(-1,1,-.6,h,20+i,21+i)
        m.vertices[:,0] *= m.vertices[:,2]*tan(STEP/2)
        yield 'bank',m
    for j in range(round(h*5)):
        z = 20-.32*(round(h*5)-j)
        yield 'step',block(-3,3,0,.2*(j+1),z,z+.32)


def members():
    for j in range(10):
        floor = block(-1,1,-.6,0,.01,20)
        floor.vertices[:,0] *= floor.vertices[:,2]*tan(STEP/2)
        yield "plaza",floor.apply_transform(rotation_matrix(j*STEP,[0,1,0]))
    stock = list(house(roof))
    for i in range(-3,4):
        turn = rotation_matrix(i*STEP,[0,1,0])
        h = 2*(4-abs(i))
        for role,m in terrace(h):
            yield role,m.apply_transform(turn)
        scale = 1.3 if not i else 1
        for role,m in stock:
            p = m.copy().apply_scale(scale).apply_translation([0,h,39])
            yield role,p.apply_transform(turn)
