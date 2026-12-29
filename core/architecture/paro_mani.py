"""Paro Mani: imagined Bhutanese pilgrimage stair and wheel cloisters. Metres, Y up."""
from math import pi
import trimesh
from .dzong import tower
from .garan import slope
from .kigumi import block
from .woolhall import cut_stock


def needle(drop=6):
    """Reciprocal hooked laps with a side-driven, tapered locking shuttle.

    Shear the entire cutting grid together, leaving flat bearing at the nose.
    """
    for n,role in enumerate(('toe','heel','shuttle')):
        def belongs(i,j,k):
            if k==2 and j in (1,2):
                return n==2
            # Toe occupies lower tongue with a raised return under the heel.
            return n==int(j >= (4,1,2,3,0)[k])
        m = cut_stock([-.25,.25],[0,.22,.36,.5,.72],[-8,-7.5,-5,-4.1,-3.9,-3,0],
                      lambda i,j,k: belongs(i,j,max(0,k-1)))
        x,y,z = m.vertices.T
        middle = abs(z+4)<.11
        z[middle] += (z[middle]+4)*x[middle]*.8
        y -= 1.12+drop*(z+7.5).clip(min=0)/7.5
        yield role,m


def drum(x):
    for y,h,r,role in ((.4,.8,.09,'axle'),(.8,1.8,.31,'bronze'),(1.8,2.2,.09,'axle')):
        m = trimesh.creation.cylinder(r,h-y,sections=16)
        m.apply_transform(trimesh.transformations.rotation_matrix(pi/2,[1,0,0]))
        yield role,m.apply_translation([x,(h+y)/2,-6.9])
    for y in (.85,1.23,1.69):
        for i in range(16):
            m = block(-.057,.057,y,y+.065,.304,.33)
            m.apply_transform(trimesh.transformations.rotation_matrix(i*pi/8,[0,1,0]))
            yield 'gold',m.apply_translation([x,0,-6.9])


def cloister(level):
    for x in range(-11,12,2):
        for role,m in needle(5+level):
            yield role,m.apply_translation([x,0,0])
        yield 'joist',block(x-.25,x+.25,-.4,-.16,-8,0)
        yield 'vermilion',block(x-.14,x+.14,0,2.2,-7.08,-6.72)
        yield 'jade',block(x-.24,x+.24,2.2,2.46,-7.4,-6.4)
        yield 'post',block(x-.16,x+.16,2.46,3.7,-7.06,-6.74)
        yield 'gold',block(x-.36,x+.36,3.7,3.98,-7.48,-6.32)
        if x<11:
            yield 'sill',block(x+.14,x+1.86,.18,.4,-7.1,-6.7)
            for dx in (.58,1.42):
                yield from drum(x+dx)
    yield 'vermilion',block(-12,12,3.98,4.44,-7.1,-6.7)
    for x in range(-11,11,2):
        yield 'sill',block(x+.24,x+1.76,2.2,2.46,-7.06,-6.74)
    for j in range(40):
        yield 'board',block(-12,12,-.16,0,-8+.2*j,-7.8+.2*j)
    for x in range(-12,13):
        for a,b in ((-8.5,-6.9),(-6.9,-5.3)):
            yield slope('rafter',x-.09,x+.09,a,b,lambda x,z: 3.984+.38*(1.4-abs(z+6.9)),.216)
    for i in range(-50,50):
        for j in range(10):
            yield slope('shake',i*.25,i*.25+.25,-8.5+.32*j,-8.18+.32*j,
                        lambda x,z: 4.2+.38*(1.4-abs(z+6.9)),.12)
    yield 'ridge',block(-12.6,12.6,4.85,5.05,-7,-6.8)


def stair():
    for j in range(36):
        x = 12+j/3
        y = j/6+1/6
        yield 'tread',block(x,x+1/3,y-.32,y,-5,-1)
    for z in (-4.85,-1.45):
        for h,role in ((-.68,'stringer'),(1,'vermilion')):
            yield slope(role,12,24,z,z+.3,lambda x,z: (x-12)/2+h,.36 if h<0 else .15)
        for j in range(12):
            x = 12.15+j
            yield 'post',block(x-.08,x+.08,j/2+1/6,j/2+1.08,z,z+.3)


def members():
    for i,levels in enumerate((2,3,5,3,4)):
        x,y = (i-2)*36,(i-2)*6
        for role,m in tower(12,8,levels):
            # Open central threshold through the front ground-floor plaster.
            if role=='plaster' and m.bounds[1,2]<-7 and m.bounds[1,1]<=5:
                a,b = m.bounds[:,0]
                if a<1 and b>-1:
                    for lo,hi in ((a,-1),(1,b)):
                        if lo<hi:
                            yield role,block(x+lo,x+hi,y+m.bounds[0,1],y+m.bounds[1,1],.7,1.2)
                    continue
            yield role,m.apply_translation([x,y,8.7])
        yield 'tread',block(x-1,x+1,y,y+.15,0,1.2)
        yield 'vermilion',block(x-1,x+1,y+3,y+5,.7,1.2)
        for role,m in cloister(i):
            yield role,m.apply_translation([x,y,0])
        if i<4:
            for role,m in stair():
                yield role,m.apply_translation([x,y,0])
        for j in range(13):
            u = x-13+2*j
            m = block(u,u+2,-32,y-2,0,21)
            m.vertices[:,2] += (m.vertices[:,1]-y+12).clip(max=0)*(.06+.025*((j*7+i)%6))
            yield 'ishi',m
