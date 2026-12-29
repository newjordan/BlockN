"""Nara Fude — imagined lantern-script court. Y up, metres.
A four-link copier: trace at C, write at P = 2C relative to the foot.
"""
import numpy as np
from trimesh.transformations import rotation_matrix
from .akita import rack, rod
from .garan import place
from .kigumi import block
from .mino import sleeve
from .sanmon import members as gate

SITES = [(x,z) for z in (-15,-22,-29,-36) for x in (-22,-15,-8,4,11,18)]
L = 1.25


def eye(y,r=.055):
    m = sleeve(.12,r+.001,.14,False,True)
    m.vertices[:] = m.vertices[:,[2,0,1]]+[0,y,0]
    return m


def pin(r=.055):
    yield 'dowel',rod((0,1.24,0),(0,1.52,0),r)
    for y in (1.21,1.52):
        yield 'button',rod((0,y,0),(0,y+.03,0),.095)


def joint(r=.055):
    yield 'lower',eye(1.30,r)
    yield 'upper',eye(1.46,r)
    yield from pin(r)


def link(k):
    # OAB, AC, CD, BDP; pins travel with the lower rails.
    y = 1.30 if k in (0,2) else 1.46
    n = 2 if k in (0,3) else 1
    for i in range(n+1):
        x = i*L
        yield ('pivot' if not i else 'boss'),eye(y).apply_translation([x,0,0])
        if i:
            yield ('hinoki' if y<1.4 else 'lacquer'),block(x-L+.14,x-.14,y-.06,y+.06,-.09,.09)
        if k in (0,2) and i:
            for role,m in pin():
                yield role,m.apply_translation([x,0,0])
    if k in (2,3):
        x = 0 if k==2 else 2*L
        yield 'shaft',rod((x,1,0),(x,1.88,0),.055)
        yield 'grip',rod((x,1.58,0),(x,1.88,0),.092)
        yield 'ink' if k==3 else 'guide',rod((x,.92,0),(x,1,0),.037)


def angles(i,t):
    phase = t*np.pi/4+i*np.pi/6
    return .72+.24*np.sin(phase),-.72+.28*np.sin(2*phase)


def moving():
    for i,(x,z) in enumerate(SITES):
        a,b = angles(i,0)
        u,v = (L*np.array([np.cos(w),0,-np.sin(w)]) for w in (a,b))
        for k,(offset,w) in enumerate([(np.zeros(3),a),(u,b),(u+v,a),(2*u,b)]):
            for role,m in link(k):
                yield role,m.apply_transform(rotation_matrix(w,[0,1,0])).apply_translation([x,0,z]+offset)


def desk():
    for x in (0,4.8):
        for z in (-2.4,2.4):
            yield 'leg',block(x-.13,x+.13,0,.62,z-.13,z+.13)
        yield 'bearer',block(x-.16,x+.16,.62,.78,-2.65,2.65)
    for j in range(27):
        x = -.3+j*.2
        yield 'board',block(x,x+.2,.78,.90,-2.65,2.65)
    for x,end in [(1.1,2.35),(2.48,4.8)]:
        yield 'washi',block(x,end,.9,.92,-1.3,1.3)
        for z in (-1.36,1.36):
            yield 'roller',rod((x,.96,z),(end,.96,z),.06)
    yield 'foot',block(-.18,.18,.9,1.24,-.18,.18)
    yield 'stud',rod((0,1.24,0),(0,1.38,0),.055)
    yield 'button',rod((0,1.38,0),(0,1.41,0),.095)


def members():
    yield 'court',block(-37,37,-.55,0,-41,12)
    yield from gate()
    for s in (-1,1):
        yield from place(gate(),s*26,0,scale=.55)
        for j in range(3):
            yield from place(rack(4+2*j,'flame'),s*29,-35+j*10,1 if s>0 else 3)
    for x,z in SITES:
        yield from place(desk(),x,z)
    yield from moving()
