"""Seven snow blossoms, Kanazawa. Yukitsuri transposed to pavilion eaves.
Static square braided stays; not a reconstruction. Metres, Y up.
"""
from math import pi, cos
import trimesh
from .kigumi import block
from .kenroku import sector
from .woolhall import cut_stock

STEP = pi/12


def saddle():
    """Two jaws bored across the seam, through-pegged either side of the braid."""
    xs = [-.24,-.18,-.11,-.05,.05,.11,.18,.24]
    for i,role in enumerate(('bed','lid')):
        ys = [-.23,-.05,0] if not i else [0,.05,.23]
        yield role,cut_stock(xs,ys,[2,2.2,2.3,2.5],
            lambda x,y,z: not ((x==3 and y==1-i) or (x in (1,5) and z==1)))
    for s in (-1,1):
        yield 'peg',block(.145*s-.035,.145*s+.035,-.32,.32,2.2,2.3)
    yield 'braid',block(-.05,.05,-.05,.05,2,14)


def rig(pitch):
    for role,m in saddle():
        v = m.vertices
        v[:,1] += 10+pitch*(14-v[:,2])
        yield role,m


def turn(a):
    return trimesh.transformations.rotation_matrix(a,[0,1,0])


def roof(r):
    return 9.65+.04*(14-r)**2


def bay(pitch):
    a,b = -STEP/2,STEP/2
    yield from rig(pitch)
    yield 'knot',block(-.19,.19,9.65,10.05,13.77,14.18)
    yield 'pile',block(-.34,.34,-1,1.6,10.66,11.34)
    yield 'sill',sector(a,b,1.6,2,12,.22)
    for i in range(25):
        r = 2+.4*i
        yield 'board',sector(a,b,1.82,r,r+.4,.18)
    for r in (6,11):
        h = roof(r)-1.35
        yield 'hashira',block(-.26,.26,2,h,r-.26,r+.26)
        for j in range(3):
            w = .34+.16*j
            yield 'masu',block(-w,w,h+.22*j,h+.22*(j+1),r-.33,r+.33)
        yield 'keta',sector(a,b,h+.66,r-.3,r+.3,.35)
    yield 'lintel',block(-.17,.17,6.8,7.23,2,11)
    for j in range(8):
        t = a+j*STEP/8
        if j%2==0:
            yield 'renji',sector(t,t+STEP/32,7.23,10.8,11,1.43)
        for i in range(24):
            r = 2+.5*i
            dy = roof(r+.5)-roof(r)
            yield 'snow' if (i+j)%5 else 'kawara',sector(t,t+STEP/8,roof(r)-.14,r,r+.5,.14,dy)
            if j%2==0:
                yield 'taruki',sector(t,t+STEP/24,roof(r)-.34,r,r+.5,.2,dy)
    yield 'fascia',sector(a,b,9.02,13.85,14,.29)
    yield 'gold',sector(a,b,8.93,13.85,14,.09)


def blossom(pitch):
    h = 11+12*pitch
    shaft = trimesh.creation.cylinder(radius=2/cos(STEP/2),height=h+1,sections=24)
    shaft.apply_transform(trimesh.transformations.rotation_matrix(pi/2,[1,0,0]))
    yield 'shinbashira',shaft.apply_transform(turn(STEP/2)).apply_translation([0,(h-1)/2,0])
    stock = list(bay(pitch))
    for i in range(24):
        rot = turn(i*STEP)
        for role,m in stock:
            yield role,m.copy().apply_transform(rot)
        for j in range(5):
            yield 'gold',sector(i*STEP,(i+1)*STEP,h+j*.4,.06,2-.38*j,.4)
    yield 'spire',block(-.05,.05,h,h+4,-.05,.05)


def walk():
    for i in range(56):
        z = 12+i*.25
        yield 'board',block(-2,2,1.8,2,z,z+.25)
        for x in (-1.9,1.9):
            yield 'pale',block(x-.05,x+.05,2,3,z,z+.1)
    for x in (-1.9,1.9):
        yield 'rail',block(x-.1,x+.1,3,3.15,12,26)
        yield 'girder',block(x-.18,x+.18,1.3,1.8,12,26)
        for z in (13,19,25):
            yield 'pile',block(x-.18,x+.18,-1,1.3,z-.18,z+.18)


def members():
    yield 'pond',block(-56,56,-1.4,-1,-56,56)
    yield from blossom(2.75)
    for i in range(6):
        rot = turn(i*pi/3)
        for role,m in walk():
            yield role,m.copy().apply_transform(rot)
        for role,m in blossom(1.5+.4*(i%2)):
            yield role,m.apply_translation([0,0,38]).apply_transform(rot)
