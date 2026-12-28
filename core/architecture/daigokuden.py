"""Heian audience court study. Twin processional flights flank the dragon relief."""
from math import pi, sin, tan, cos
import trimesh
from .daibutsuden import tier
from .garan import place
from .kigumi import block, sori, wedged_bent
from .phoenix import passage


def socket():
    """A built-up radial arm traps the pillar tongue. Cross-key bears on both cheeks."""
    yield 'lacquer', block(-.31,.31,1,6,3.69,4.31)
    yield 'tongue', block(-.14,.14,6,6.6,3.84,4.16)
    for a,b in ((3.84,3.94),(4.06,4.16)):
        yield 'ear', block(-.14,.14,6.6,6.78,a,b)
    yield 'crown', block(-.14,.14,6.78,6.92,3.84,4.16)
    yield 'lock', block(-.54,.54,6.6,6.78,3.94,4.06)
    for a,b in ((-.29,-.14),(.14,.29)):
        yield 'fork', block(a,b,6,6.6,.8,5.2)
    yield 'root', block(-.14,.14,6,6.6,.8,3.84)
    yield 'nose', block(-.14,.14,6,6.6,4.16,5.2)


def octagon(r,lo,hi):
    mesh = trimesh.creation.cylinder(r/cos(pi/8),hi-lo,sections=8)
    mesh.apply_transform(trimesh.transformations.rotation_matrix(pi/2,[1,0,0]))
    mesh.apply_transform(trimesh.transformations.rotation_matrix(pi/8,[0,1,0]))
    return mesh.apply_translation([0,(lo+hi)/2,0])


def sector():
    yield from socket()
    yield 'gold', block(-.32,.32,6.6,7,4.46,5.1)
    for i in range(12):
        for j in range(8):
            m = block(i/6-1,(i+1)/6-1,0,.14,.6+j*.6,1.2+j*.6)
            x,y,z = m.vertices.T
            x *= z*tan(pi/8)
            y += 7+2.4*((5.4-z)/4.8)**1.7
            yield 'brocade' if j<7 else 'gold',m
    for i in range(11):
        x = (i-5)*.3
        yield 'fringe', block(x-.08,x+.08,6.82-.12*(i%2),7.01,5.26,5.36)


def throne():
    for r,a,b in ((5.4,0,.25),(5,.25,.8),(5.2,.8,1)):
        yield 'gold' if a==.8 else 'dais',octagon(r,a,b)
    for i in range(8):
        rot = trimesh.transformations.rotation_matrix(i*pi/4+pi/8,[0,1,0])
        for role,m in sector():
            yield role,m.apply_transform(rot)
    yield 'boss',octagon(.8,6,6.6)
    yield 'gold',octagon(.6,6.6,9.65)
    yield 'gold',octagon(.26,9.65,10.6)
    for s in (-1,1):
        x = s*1.3
        yield 'lacquer',block(x-.15,x+.15,1,1.65,-1,1)
    yield 'seat',block(-1.6,1.6,1.65,1.95,-1,1)
    yield 'gold',block(-1.6,1.6,1.95,4,.8,1)
    for j in range(5):
        yield 'tread',block(-1.5,1.5,0,1-.2*j,-5.8-.4*j,-5.4-.4*j)


def court():
    for x in range(-34,34,2):
        yield 'terrace',block(x,x+2,-3.6,0,-20,20)
    for i in range(20):
        z,y = -30+.5*i,-3.42+.18*i
        for a,b in ((-6,-1),(1,6)):
            yield 'flight',block(a,b,-3.6,y,z,z+.5)
        yield 'ishi',block(-1,1,-3.6,y,z,z+.5)
        x = .58*sin(i*.79)
        yield 'dragon',block(x-.26,x+.26,y,y+.42,z,z+.5)
        for s in (-1,1):
            u = s*6.2
            yield 'rail',block(u-.2,u+.2,-3.6,y+.85,z,z+.5)
    for s in (-1,1):
        yield 'gold',block(x+s*.24-.06,x+s*.24+.06,.42,1,-20.38,-20.22)
        for z in (-3,3):
            for role,m in place(passage(32,upper=False),34*s,z,0 if s>0 else 2):
                yield role,m.apply_translation([0,-.9,0])
        yield 'terrace', block(34*s if s>0 else -66,66 if s>0 else -34,-3.6,-.9,-5,5)
        yield from place(tower(),74*s,0)


def tower():
    yield 'terrace',block(-8,8,-3.6,0,-8,8)
    for y,r in ((0,6),(8,4)):
        for z in (-r,0,r):
            yield from wedged_bent(r,z,y,y+6)
        for x in (-r,r):
            yield 'keta',block(x-.22,x+.22,y+6,y+6.7,-r-.3,r+.3)
        yield from sori(r+2,r+2,3 if not y else 5,2 if not y else 4,y+6.4)
    yield 'floor',block(-5,5,7.7,8,-5,5)
    yield 'gold',block(-1,1,18.4,19,-1,1)


def members():
    yield from court()
    for role,m in tier(30,16,12,9,5):
        # Both walks enter through the bays either side of the west/east mast line.
        if role=='panel' and abs(m.centroid[0])>29 and abs(m.centroid[2])<5:
            continue
        yield role,m
    yield from tier(24,10,23,13,10)
    yield 'cap',block(-15,15,33,33.18,-1,1)
    yield 'ridge',block(-16,16,33.18,34,-.5,.5)
    for s in (-1,1):
        for i in range(10):
            x = s*(15+.14*i)
            yield 'gold',block(x-.65,x+.65,34+.3*i,34.3+.3*i,-.5,.5)
    yield from place(throne(),0,1)
