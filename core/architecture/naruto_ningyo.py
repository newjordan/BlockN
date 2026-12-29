"""Naruto Ningyo: imagined tidal puppet bowl, not a historical Bunraku rig. Y up, m."""
from math import pi
from .echigo_toro import seats
import trimesh
from .chichibu import spin
from .garan import place
from .nagahama import SIGNS, roof
from .woolhall import block, cut_stock

BAYS = range(-28,29,14)


def rocker(p=.32):
    """Pierced drum and continuous balance beam, double pinned in vertical shear."""
    xs = [-.8,-p-.09,-p+.09,p-.09,p+.09,.8]
    ys = [9.2,9.65,10.35,10.8]
    zs = [-.78,-.31,-.09,.09,.31,.78]
    def solid(i,k):
        return not (i in (1,3) and k==2)
    yield 'hub',cut_stock(xs,ys,zs,lambda i,j,k: solid(i,k) and not (j==1 and 1<=k<=3))
    yield 'rocker',cut_stock([-6]+xs+[6],ys[1:3],zs[1:5],lambda i,j,k: solid(i-1,k+1))
    for s in SIGNS:
        yield 'peg',block(s*p-.09,s*p+.09,9,11,-.09,.09)
    for s in SIGNS:
        yield 'shaft',trimesh.creation.cylinder(.36,1.72,48).apply_translation([0,10,s*1.64])
        for t in SIGNS:
            yield 'boss',trimesh.creation.cylinder(.2,.44,32).apply_translation([5*s,10,t*.53])
    for i in range(-11,12):
        if abs(i)>1 and abs(i)!=10:
            yield 'gold',block(i*.5-.035,i*.5+.035,9.65,10.35,-.34,-.31)


def doll(robe):
    for s in SIGNS:
        yield 'eye',trimesh.creation.annulus(.21,.32,.24,sections=32).apply_translation([0,10,s*.55])
        yield 'cord',block(-.035,.035,8,9.7,s*.55-.035,s*.55+.035)
        yield 'cord',block(s*.78-.03,s*.78+.03,6.15,7.84,-.03,.03)
        yield robe,block(s*.95-.32,s*.95+.32,4.3,6.15,-.42,.42)
        yield 'ink',block(s*.25-.21,s*.25+.21,2.9,3.2,-.6,.36)
    yield 'gold',block(-1.1,1.1,7.84,8,-.64,.64)
    yield robe,block(-.63,.63,3.2,6.15,-.48,.48)
    for y in (3.35,3.6,5):
        yield 'gold',block(-.66,.66,y,y+.14,-.51,.51)
    yield 'cord',block(-.04,.04,7.54,7.84,-.04,.04)
    yield 'mask',trimesh.creation.icosphere(2,.66).apply_translation([0,6.8,0])
    yield 'ink',block(-.57,.57,7.25,7.54,-.5,.5)
    for s in SIGNS:
        yield 'ink',block(s*.23-.11,s*.23+.11,6.82,6.89,-.66,-.56)
    yield 'red',block(-.14,.14,6.51,6.58,-.64,-.55)


def gallery():
    for j in range(10):
        z = -38-j*1.36
        h = .52*j
        yield 'ishi',block(-2.55,2.55,-3,h-.16,z-1.36,z)
        for k in range(4):
            yield 'board',block(-2.55,2.55,h-.16,h,z-.34*(k+1),z-.34*k)
        for i in (-2,-1,1,2):
            x = i*.94
            yield 'mat',block(x-.46,x+.46,h,h+.05,z-1.29,z-.07)
            yield 'seat',block(x-.32,x+.32,h+.05,h+.16,z-1,z-.36)
        for k in range(2):
            if j<9:
                yield 'tread',block(-.45,.45,h,h+.26*(k+1),z-1.02-.34*k,z-.68-.34*k)
    for s in SIGNS:
        x = s*2.32
        for j in (0,4,9):
            z = -38.68-j*1.36
            yield 'red',block(x-.14,x+.14,.52*j,10,z-.14,z+.14)
        yield 'nuki',block(x-.16,x+.16,10,10.4,-51.6,-38)
        for r,m in seats(x,x,2.63,10.68,2.1,12,10.4):
            v = m.vertices
            v[:,1] += (v[:,1]>10.4)*.6*((v[:,2]*1.2/7)**8-(v[:,2]/6)**8)
            v[:,2] = 1.2*v[:,2]-44.8
            yield r,m
        for i in range(48):
            z = -51.5+.28*i
            yield 'renji',block(x-.04,x+.04,8.3,10,z,z+.05)
        yield 'gold',block(x-.09,x+.09,8.2,8.3,-51.6,-38)
    for r,m in place(roof(2.63,7,10.68,2.1,12,30),0,-44.8):
        yield r,m


def members():
    for i in range(-9,10):
        for r,m in gallery():
            # Fan outwards, preserving aisles between the stair wedges.
            m.vertices[:,0] *= -m.vertices[:,2]/38
            yield r,m.apply_transform(spin(.15*i))
    yield 'sea',block(-56,56,-4,-3,-55,14)
    yield 'ishi',block(-36,36,-3,-.2,-9,9)
    for j in range(60):
        yield 'board',block(-36,36,-.2,0,-9+.3*j,-8.7+.3*j)
    for x in BAYS:
        for s in SIGNS:
            z = 2*s
            yield 'red',block(x-.43,x+.43,0,9.4,z-.35,z+.35)
            yield 'bearing',trimesh.creation.annulus(.365,.6,.7,sections=48).apply_translation([x,10,z])
            yield 'red',block(x-.43,x+.43,10.6,16,z-.35,z+.35)
        for i in range(-16,17):
            u = x+i*.41
            yield 'renji',block(u-.04,u+.04,0,16,7,7.17)
            for j in range(12):
                y = j*1.3
                yield 'amber' if j==abs(i)//3+2 else 'indigo',block(u+.04,u+.37,y,y+1.27,7,7.1)
    for x in range(-35,36,14):
        for z in (-7,7):
            yield 'red',block(x-.38,x+.38,0,16,z-.38,z+.38)
            for j in range(5):
                w = .65+.36*j
                yield 'gold' if j%2 else 'nuki',block(x-w,x+w,14+.4*j,14.4+.4*j,z-.48,z+.48)
    for z in (-7,-2,2,7):
        yield 'nuki',block(-36,36,16,16.48,z-.35,z+.35)
    for z in (-7,-2,2,7):
        for r,m in seats(z,z,10,17,6,30,16.72):
            v = m.vertices
            v[:,1] += (v[:,1]>16.72)*.6*((v[:,2]*7.2/37)**8-(v[:,2]/6)**8)
            v[:,2] *= 7.2
            yield r,m.apply_transform(spin(-pi/2))
    for x in range(-36,37,9):
        yield 'tie',block(x-.2,x+.2,16.48,16.72,-10,10)
    for r,m in place(roof(10,37,17,6,30,126),0,0,1):
        yield r,m
    for x in BAYS:
        yield from place(rocker(),x,0)
        for s in SIGNS:
            yield from place(doll('jade' if s<0 else 'red'),x+s*5,0)
