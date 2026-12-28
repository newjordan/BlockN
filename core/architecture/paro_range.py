"""Imagined Bhutanese festival range. Monumental bow emblems, not working bows.
Metres, Y up; the two grandstands face one another across the processional lawn.
"""
from math import pi
from trimesh.transformations import rotation_matrix
from .dzong import tower
from .kigumi import block
from .stave import _round_stock as rod
from .woolhall import cut_stock


def sockets():
    """Opposed flared roots slide through the face; transverse drifts stop travel."""
    xs = [-.45,-.18,.18,.45]
    ys = [-1.2,-.94,-.76,-.5,.5,.76,.94,1.2]
    zs = [-.32,-.09,.09,.32]
    def taper(m):
        for p in m.vertices:
            if abs(p[0]) == .18:
                p[0] += (.85-abs(p[1]))*(.16 if p[0]>0 else -.16)
        return m
    yield 'grip',taper(cut_stock(xs,ys,zs,lambda i,j,k:
        (i!=1 or j==3) and not (j in (1,5) and k==1)))
    for s in (-1,1):
        steps = ys[:4] if s<0 else ys[4:]
        yield 'root',taper(cut_stock(xs[1:3],steps,zs,lambda i,j,k:(j,k)!=(1,1)))
        yield 'drift',block(-.59,.59,.85*s-.09,.85*s+.09,-.09,.09)


def emblem():
    yield from sockets()
    for s in (-1,1):
        for i in range(16):
            for j,role in enumerate(('jade','gold','vermilion')):
                m = block(j,j+1,i,i+1,-.32,.32)
                x,y,z = m.vertices.T
                t = y/16
                x[:] = 2.45*t*t+(x/1.5-1)*(.124-.065*t)
                z *= 1-.55*t
                y[:] = s*(1.2+7.6*t)
                if s<0:
                    m.invert()
                yield role,m
    yield 'cord',rod([2.45,-8.8,0],[2.45,8.8,0],.039)


def stand():
    for z in range(-42,43,6):
        for x in (15,21,27):
            yield 'ishi',block(x-.65,x+.65,-1,0,z-.65,z+.65)
            yield 'mast',block(x-.31,x+.31,0,24 if x!=21 else 28,z-.31,z+.31)
        for r,m in emblem():
            yield r,m.apply_translation([11,12,z])
        for y in (11.7,12.3):
            yield 'arm',block(11.45,15,y-.12,y+.12,z-.15,z+.15)
        for x in (12,30):
            yield 'rafter',rod([x,22,z],[21,28,z],.26)
        for y in (0,6,12,18):
            yield 'tie',block(14,29,y,y+.48,z-.28,z+.28)
            for x in (15,27):
                yield 'brace',rod([x,y+3,z],[21,y+6,z],.18)
    for y in (0,6,12,18):
        for j in range(56):
            x = 14+j*.25
            yield 'board',block(x,x+.25,y+.48,y+.68,-43,43)
        for j in range(344):
            z = -43+j*.25
            yield 'jade' if j%3 else 'gold',block(14,14.11,y+.68,y+1.71,z,z+.1)
        yield 'vermilion',block(13.9,14.22,y+1.71,y+1.88,-43,43)
        for i in range(7):
            x = 16+i*1.5
            for z in range(-42,42,6):
                for d in (.8,4.6):
                    yield 'foot',block(x,x+.36,y+.68,y+1.06+i*.23,z+d,z+d+.32)
                yield 'seat',block(x-.14,x+.5,y+1.06+i*.23,y+1.22+i*.23,z+.5,z+5.5)
    for i in range(36):
        x = 12+i*.5
        for z in range(-44,44):
            m = block(x,x+.5,.26,.44,z,z+1)
            m.vertices[:,1] += 28-abs(m.vertices[:,0]-21)*2/3
            yield 'shake',m
    yield 'ridge',block(20.7,21.3,28.43,28.96,-44,44)


def members():
    yield 'lawn',block(-32,32,-2,-1,-67,67)
    yield 'approach',block(-5,5,-1,0,-66,66)
    for s in (-1,1):
        turn = rotation_matrix(pi if s<0 else 0,[0,1,0])
        for r,m in stand():
            yield r,m.apply_transform(turn)
        for z in (-55,55):
            for r,m in tower(8,8,7 if z>0 else 5):
                yield r,m.apply_translation([21*s,0,z])
        z = 48*s
        for x in (-2,2):
            yield 'post',block(x-.18,x+.18,0,6,z-.23,z+.23)
        for j,role in enumerate(('vermilion','plaster','jade','gold','vermilion')):
            yield role,rod([0,4,z-s*(.23+j*.1)],[0,4,z-s*(.33+j*.1)],3-.57*j)
