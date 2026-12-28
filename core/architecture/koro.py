"""Kōro: suspended incense vessels over a mountain procession. Metres, Y up."""
from math import pi
import trimesh
from .kigumi import block, sori, wedged_bent, tokyo
from .uto import bored
from .renritsu import placed


def censer(n=17):
    if n < 3 or n%2 == 0:
        raise ValueError('both terminal rings must face the crossbars')
    for z in (-.29,.09):
        yield 'yoke', bored(-2.5,2.5,-.21,.21,z,z+.2,0)
    yield 'key', trimesh.creation.cylinder(radius=.04,height=.88)
    # Major radius .14, wire .025. At full extension neighbours bear
    # at half pitch; alternate rings run through the preceding eye.
    for i in range(n):
        link = trimesh.creation.torus(.14,.025,major_sections=20,minor_sections=8)
        if i%2:
            link.apply_transform(trimesh.transformations.rotation_matrix(pi/2,[0,1,0]))
        y = -.075-.23*i
        yield 'link', link.apply_translation([0,y,0])
    h = y-.075
    yield 'bail',trimesh.creation.cylinder(radius=.04,height=1.2).apply_translation([0,h,0])
    for z in (-.56,.56):
        yield 'strap',block(-.04,.04,h-.8,h-.04,z-.04,z+.04)
    profile = [(0,-1.42),(.35,-1.42),(.62,-1.08),(.62,-.88),(.7,-.88),
               (.7,-.8),(.53,-.8),(.53,-1.06),(.32,-1.32),(0,-1.32)]
    vessel = trimesh.creation.revolve(profile,sections=32)
    vessel.apply_transform(trimesh.transformations.rotation_matrix(-pi/2,[1,0,0]))
    yield 'bronze',vessel.apply_translation([0,h,0])
    yield 'ash',trimesh.creation.cylinder(radius=.52,segment=[[0,h-1.06,0],[0,h-.94,0]])
    for i in range(-3,4):
        x = i*.1
        yield 'stick',block(x-.014,x+.014,h-.94,h-.37,-.014,.014)
        yield 'ember',block(x-.014,x+.014,h-.37,h-.33,-.014,.014)


def bridge():
    # Five laminated parabolic ribs, ruled at common one-metre stations.
    def crown(z):
        return -1.2-7*((z+28)/16)**2
    for x in range(-4,5,2):
        for z in range(-44,-12):
            for j in range(4):
                rib = block(x-.24,x+.24,-.18*(j+1),-.18*j,z,z+1)
                rib.vertices[:,1] += crown(rib.vertices[:,2])
                yield 'arch',rib
        yield 'stringer',block(x-.19,x+.19,-.59,-.15,-44,-12)
        for z in range(-42,-13,2):
            yield 'strut',block(x-.16,x+.16,crown(z),-.89,z-.16,z+.16)
    for z in range(-42,-13,2):
        yield 'transom',block(-4.5,4.5,-.89,-.59,z-.16,z+.16)
    for i in range(128):
        z = -44+i*.25
        yield 'board',block(-4.5,4.5,-.15,0,z,z+.25)
    for x in (-4,4):
        for z in range(-44,-11):
            yield 'railpost',block(x-.08,x+.08,0,1.2,z-.08,z+.08)
        for y in (.36,.84,1.2):
            yield 'rail',block(x-.11,x+.11,y,y+.1,-44,-12)


def members():
    yield from bridge()
    for i in range(13):
        yield 'ishi',block(-26-i*.5,26+i*.5,-i-1,-i,-12,14+i*.7)
        yield 'ishi',block(-10-i,10+i,-i-1,-i,-51,-44)
    for x in range(-20,21,5):
        for z in (-7,7):
            for role,m in censer(17-2*(abs(x)//5%2)):
                yield role,m.apply_translation([x,7,z])
    for i in range(10):
        x = -22.5+i*5
        yield from placed(wedged_bent(7,0,0,6.49),x,0,True)
        yield 'saddle',block(x-.28,x+.28,6.49,6.79,-7.4,7.4)
        for s in (-1,1):
            yield from tokyo(x,7.21,7*s,s)
            yield 'clerestory',block(x-.22,x+.22,6.79,11.5,s*4-.22,s*4+.22)
            yield from tokyo(x,11.5,s*4,s)
        yield 'tie',block(x-.18,x+.18,11.5,11.85,-3.84,3.84)
    for s in (-1,1):
        for z,y in ((7.32,7.85),(4.32,12.14)):
            yield 'keta',block(-23,23,y,y+.36,s*z-.24,s*z+.24)
        for i in range(225):
            x = -22.5+i*.2
            yield 'lath',block(x,x+.08,10,11.5,4*s-.06,4*s+.06)
    yield from sori(26,10.8,10.7,4,8.21,12)
    yield from sori(24,6.4,6.3,4.5,12.5,10)
    yield 'ridge',block(-18,18,17,17.4,-.25,.25)
    for j in range(6):
        yield 'dais',block(-8+j*.25,8-j*.25,j*.2,j*.2+.2,j*.35,5)
    for x in (-5,0,5):
        yield 'altar',block(x-1.6,x+1.6,1.2,2.2,2,4)
        yield 'gold',block(x-1.8,x+1.8,2.2,2.36,1.8,4.2)
