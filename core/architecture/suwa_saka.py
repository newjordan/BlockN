"""Suwa festival ascent. Imagined rack incline, not a historical reconstruction."""
import numpy as np
from . import kondo, suwa
from .chichibu import roundwood
from .garan import place
from .kigumi import block, sori, mitesaki
from .woolhall import cut_stock

# Local +Z follows the bed; +Y withdraws the dogs normal to it.
BASIS = np.array([[13,0,0],[0,12,-5],[0,5,12]])/13


def brake():
    """Sliding dog: transverse opposed wedges retain the stem above its guide."""
    xs = [-.45,-.21,.21,.45]
    yield 'guide',cut_stock(xs,[.4,.9],[-.52,-.24,.24,.52],lambda i,j,k:(i,k)!=(1,1))
    yield 'dog',cut_stock(xs[1:3],[-.32,.9,1.14,1.46],[-.24,-.12,.12,.24],
                          lambda i,j,k:(j,k)!=(1,1))
    for role,h in [('key',.9),('backkey',1.02)]:
        m = block(-.69,.69,h,round(h+.12,2),-.12,.12)
        x,y,z = m.vertices.T
        y[y==1.02] += .11*x[y==1.02]
        yield role,m


def sledge():
    for s in (-1,1):
        x = s*1.25
        yield 'runner',block(x-.25,x+.25,0,.4,-7,7)
        for z in (-4,4):
            yield from place(brake(),2.15*s,z)
    for z in range(-6,7,2):
        yield 'bearer',block(-1.7,1.7,.4,.9,z-.34,z+.34)
        yield "foot",block(-1.46,1.46,.9,1.04,z-.3,z+.3)
        for s in (-1,1):
            # 45 degree tangent beds for the 2 m diameter pillar.
            m = block(.4,1.46,1.04,1.92,z-.3,z+.3)
            v = m.vertices
            v[v[:,0]<1,0] = v[v[:,0]<1,1] - (2.4-2**.5)
            if s<0:
                v[:,[0,2]] *= -1
                v[:,2] += 2*z
            yield 'cheek',m
    for j in (-7,-5,-3,3,5,7):
        for i in range(5):
            m = roundwood(1.07,.066,0,j+i*.066,0,1)
            m.vertices[:] = m.vertices[:,[0,2,1]]*[1,-1,1]+[0,2.4,0]
            yield 'binding',m
    m = roundwood(1,17,0,-8.5,0)
    m.vertices[:] = m.vertices[:,[0,2,1]]*[1,-1,1]+[0,2.4,0]
    yield 'trunk',m


def incline():
    yield 'earth',block(-20,20,-3,-.6,0,84)
    for x in (-15,-5,5,15):
        for s in (-1,1):
            a = x+s*1.25
            yield 'rail',block(a-.3,a+.3,-.6,0,0,84)
            b = x+s*2.15
            for j in range(1,85):
                yield 'rack',block(b-.36,b+.36,-.6,0,j-.72,j-.24)
        for z in (14,38,62):
            yield from place(sledge(),x,z)


def tribune():
    for z in (-6,-2,2,6):
        for s in (-1,1):
            yield 'mast',block(3*s-.21,3*s+.21,0,7,z-.21,z+.21)
            yield from place(mitesaki(0,7,0,s),3*s,z,turn=3)
        yield 'tie',block(-4.7,4.7,8.8,9.1,z-.2,z+.2)
    for i in range(6):
        x = -2.7+i*.9
        yield 'bench',block(x,x+.9,0,.4+i*.43,-7,7)
        for j in range(14):
            yield 'mat',block(x+.04,x+.86,.4+i*.43,.45+i*.43,j-6.97,j-6.03)
    for s in (-1,1):
        yield 'plate',block(4*s-.16,4*s+.16,9.1,9.4,-7,7)
        for z in range(-5,6,4):
            yield 'lamp',roundwood(.28,.96,s*4,8.14,z+1)
    yield from place(sori(9,5,4,3,9.19,rows=10),0,0,turn=1)


def members():
    for role,m in incline():
        bottom = m.vertices[:,1]==-3
        m.vertices[:] = m.vertices@BASIS
        if role=="earth":
            m.vertices[bottom,1] = -4
            m.vertices[:,2] = np.minimum(m.vertices[:,2],84*12/13)
        yield role,m
    for s in (-1,1):
        for i in range(4):
            z = 9+19*i
            h = z*5/12
            yield 'bank',block(26*s-6,26*s+6,-4,h,z-9.5,z+9.5)
            for role,m in place(tribune(),26*s,z,turn=1-s):
                yield role,m.apply_translation([0,h,0])
    h = 84*5/13
    yield 'summit',block(-32,32,-4,h,84*12/13,128)
    for role,m in kondo.members():
        yield role,m.apply_translation([0,h,103])
    for s in (-1,1):
        for z in (84,122):
            for role,m in suwa.pillar():
                yield role,m.apply_translation([25*s,h,z])
