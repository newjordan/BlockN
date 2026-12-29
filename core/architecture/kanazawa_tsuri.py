"""Kanazawa Tsuri — imagined snow-string installation avenue. Y up, metres.
Stay lengths vary as if paid out from the collar; no tension simulation.
"""
from math import sin, cos, pi
import trimesh
from .awa_fusuma import pavilion
from .garan import place
from .woolhall import block, cut_stock
from .yakushi import tower

GROVE = [(s*12,-16-14*i) for i in range(6) for s in (-1,1)]


def collar():
    """Opposing U jaws lap around a 400 mm mast. Two headed square drifts."""
    xs = [-.78,-.57,-.41,-.22,.22,.41,.57,.78]
    zs = [-.78,-.22,-.09,.09,.22,.78]
    for side in range(2):
        def jaw(i,j,k):
            if k in (0,4):
                return k==4*side
            return i!=3 and j==side and not(k==2 and i in (1,5))
        yield ('heel','capjaw')[side],cut_stock(xs,[-.36,0,.36],zs,jaw)
    for x in (-.49,.49):
        yield 'drift',cut_stock([x-.15,x-.08,x+.08,x+.15],[-.43,.36,.49],zs[2:4],
                                lambda i,j,k:j or i==1)


def point(i,r,y):
    a = i*pi/18
    return r*sin(a),y,r*cos(a)


def pole(a,b,r):
    return trimesh.creation.cylinder(radius=r,segment=[a,b],sections=8)


def pine():
    yield 'mast',block(-.2,.2,0,20,-.2,.2)
    yield 'gold',pole((0,20,0),(0,20.8,0),.38)
    yield 'bark',pole((0,0,-1),(0,4,-1),.46)
    for i in range(36):
        if i%3==0:
            yield 'bark',pole((0,2,-1),point(i,3,4),.19)
        yield 'branch',pole(point(i-i%3,3,4),point(i,6,5),.09)
        for j in range(4):
            x,y,z = point(i,3.4+j*.72,4.15+j*.24+.22*sin(i))
            for role,h in [('pine',0),('snow',.35)]:
                m = trimesh.creation.icosphere(subdivisions=0)
                m.vertices *= [.98,.52 if not h else .29,.93]
                yield role,m.apply_translation([x,y+h,z])


def fans():
    for x,z in GROVE:
        for role,m in collar():
            yield role,m.apply_translation([x,19,z])
        for i in range(36):
            yield 'stay',pole(point(i,.74,19),point(i,6,5),.046).apply_translation([x,0,z])


def members():
    yield 'ice',block(-39,39,-1,0,-96,14)
    yield from tower()
    # Moon mirror and paired banks of votive lights around the central pillar.
    yield 'dais',block(-2,2,1,1.65,-3.6,-1.2)
    yield 'red',block(-1.7,1.7,1.65,2,-3.3,-1.5)
    yield 'moon',pole((0,3.35,-2.5),(0,3.35,-2.3),1.4)
    for x in (-4,4):
        for j in range(7):
            z = -4+j*1.35
            yield 'red',pole((x,1,z),(x,2.3,z),.12)
            yield 'gold',pole((x,2.3,z),(x,2.5,z),.48)
            yield 'lamp',pole((x,2.5,z),(x,3.3,z),.31)
    for x,z in GROVE:
        yield 'snow',pole((x,0,z),(x,.57,z),6.55)
        yield from place(pine(),x,z)
    for s in (-1,1):
        x = s*29
        yield from place(pavilion(39,8,9,5,26),x,-48,1)
        for i in range(190):
            z = -86+i*.4
            yield 'board',block(x-4.6,x+4.6,0,.57,z,z+.4)
        for i in range(36):
            z = -83+i*2
            a = x-s*5
            yield 'cord',pole((a,9,z),(a,6,z),.04)
            yield 'lamp',pole((a,6,z),(a,4.5,z),.57)
    for i in range(170):
        z = -95+.5*i
        yield 'tread',block(-4,4,0,.25,z,z+.5)
        if i%4==0:
            for x in (-3.8,3.8):
                yield 'red',pole((x,.25,z),(x,1.4,z),.13)
                yield 'lamp',pole((x,1.4,z),(x,2,z),.29)
    yield from fans()
