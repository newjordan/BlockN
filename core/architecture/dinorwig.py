"""Dinorwig-inspired slate exchange. Imaginary Welsh quay, metres, Y up."""
from math import sqrt
import trimesh
from .akita import rod
from .kigumi import block, wedged_bent
from .woolhall import cut_stock


def shoe():
    """Circular sole, integral tusk and removable cross-key above the bearer."""
    zs = [i/20 for i in range(-32,33)]
    sector = cut_stock([-.42,.42],[-2,0,.6,.84,1.1],zs,
                       lambda i,j,k: j==0 or (24<=k<40 and not (j==2 and 29<=k<35)))
    for v in sector.vertices:
        if v[1]<0:
            v[1] = -sqrt(4-v[2]**2)
    yield 'sector',sector
    yield 'bearer',cut_stock([-.55,-.42,.42,.55],[0,.6],[-4,-.4,.4,4],
                             lambda i,j,k: (i,k)!=(1,1))
    yield 'key',block(-.89,.89,.6,.84,-.15,.15)


def cradle(angle):
    """Ideal no-slip roll on two parallel oak beds."""
    if abs(angle)>.36:
        raise ValueError('end stop')
    rot = trimesh.transformations.rotation_matrix(angle,[1,0,0])
    def roll(m):
        return m.apply_transform(rot).apply_translation([0,0,-2*angle])
    for x in (-1.6,1.6):
        yield 'bed',block(x-.6,x+.6,-2.6,-2,-5,5)
        for role,m in shoe():
            yield role,roll(m.apply_translation([x,0,0]))
    for s in (-1,1):
        for j in range(14):
            z = (.5+j*.25)*s
            yield 'board',roll(block(-2.4,2.4,.6,.82,z-.125,z+.125))
        for j in range(9):
            yield 'slate',roll(block(-2,2,.82+j*.12,.94+j*.12,2*s-1.43,2*s+1.43))


def incline(hand):
    for role,m in cradle(hand*.22):
        yield role,m.apply_translation([0,29,54])
    for z in (50,54,58):
        yield from wedged_bent(1.6,z,0,26.4)
        if z<58:
            for s in (-1,1):
                for h in range(0,25,6):
                    yield "brace",rod((s*1.6,h,z),(s*1.6,h+6,z+4),.16)
    for z in range(-48,49,4):
        h = 14+z/4
        yield from wedged_bent(2,z,0,h)
        for s in (-1,1):
            if z<48:
                yield 'brace',rod((2*s,.2,z),(2*s,h,z+4),.15)
    def slope(m):
        m.vertices[:,1] += 14+m.vertices[:,2]/4
        return m
    for s in (-1,1):
        yield 'sill',slope(block(2*s-.3,2*s+.3,0,.54,-48,48))
        yield 'rail',slope(block(1.45*s-.12,1.45*s+.12,.78,1.06,-48,48))
    for j in range(192):
        z = -48+j*.5
        yield 'board',slope(block(-2.55,2.55,.54,.78,z,z+.34))


def hall(h):
    for z in range(-10,11,4):
        yield from wedged_bent(5,z,0,h)
        for s in (-1,1):
            yield 'ishi',block(5*s-.6,5*s+.6,-1,0,z-.6,z+.6)
            yield 'brace',rod((5*s,h-4,z),(2*s,h-.6,z),.2)
            yield 'principal',rod((5*s,h+.35,z),(0,h+7,z),.28)
        yield 'king',block(-.19,.19,h-.47,h+7,z-.19,z+.19)
    yield 'ridge',block(-.25,.25,h+6.8,h+7.32,-12,12)
    for j in range(96):
        yield 'board',block(-6,6,-.25,0,-12+j*.25,-11.75+j*.25)
    for s in (-1,1):
        yield 'plate',block(5*s-.31,5*s+.31,h,h+.54,-12,12)
        for level in range(5,int(h)-2,5):
            yield 'red',block(5*s-.24,5*s+.24,level,level+.36,-12,12)
            for z in range(-10,10,4):
                for a in (-1,1):
                    yield 'brace',rod((5*s,level+.38,z+2+2*a),(5*s,level+5,z+2-2*a),.12)
        def pitch(x):
            return h+7.35-1.33*x
        for j in range(48):
            z = -12+j*.5
            yield 'rafter',rod((0,pitch(0),z+.25),(6.5*s,pitch(6.5),z+.25),.13)
            for i in range(36):
                x = i*.18
                tile = block(x,x+.18,.2,.29,z,z+.495)
                tile.vertices[:,1] += pitch(tile.vertices[:,0])
                yield 'kawara',tile.apply_scale([s,1,1])
        for z in (-11.85,11.85):
            for i in range(25):
                x = i*.2
                yield 'gable',block(x,x+.2,h,h+7-1.33*x,z-.09,z+.09).apply_scale([s,1,1])
            yield 'red',rod((0,h+7.4,z),(6.5*s,h-1.245,z),.24)


def members():
    for s in (-1,1):
        for role,m in incline(s):
            yield role,m.apply_translation([9*s,0,0])
    for x in (-18,0,18):
        for j in range(4):
            for role,m in hall(9+6*j+(6 if not x else 0)):
                yield role,m.apply_translation([x,0,24*j-36])
