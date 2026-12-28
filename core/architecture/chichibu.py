"""Chichibu night procession. Interpretive lift-and-slew jacks; metres, Y up."""
from itertools import product
import numpy as np
import trimesh
from .kigumi import block
from .nagahama import SIGNS, roof
from .woolhall import cut_stock
from .garan import place


def spin(angle):
    return trimesh.transformations.rotation_matrix(angle,[0,1,0])


def roundwood(r,h,x,y,z,bore=0):
    m = (trimesh.creation.annulus(bore,r,h,sections=48) if bore else
         trimesh.creation.cylinder(r,h,sections=48))
    m.apply_transform(trimesh.transformations.rotation_matrix(np.pi/2,[1,0,0]))
    return m.apply_translation([x,y+h/2,z])


def jack(angle,lift=.24,locked=True):
    """The lower stem eye takes the load at full extension; external lift assumed."""
    if not 0<=lift<=.24 or locked and lift not in (0,.24) or angle and lift!=.24:
        raise ValueError('raise before turning; pin only at stops')
    x = [-.54,-.3,.3,.54]
    z = [-.54,-.3,-.1,.1,.3,.54]
    yield 'foot',cut_stock(x,[0,.12,.45,.57,.92],z,lambda i,j,k:
                           not (j and i==1 and 1<=k<=3 or j==2 and k==2))
    m = cut_stock(x[1:-1],[.12,.21,.33,.45,.57,.96],z[1:-1],
                  lambda i,j,k: k!=1 or j%2==0)
    yield 'ram',m.apply_translation([0,lift,0])
    if locked:
        yield 'cotter',block(-.82,.82,.45,.57,-.1,.1)
    yield 'thrust',roundwood(.85,.14,0,.96+lift,0)
    yield 'journal',roundwood(.26,.26,0,1.1+lift,0)
    # Clearance exceeds polygon sagitta even at half-facet rotation.
    yield 'race',roundwood(.85,.26,0,1.1+lift,0,.264).apply_transform(spin(angle))
    yield 'bolster',block(-2,2,1.36+lift,1.76+lift,-.75,.75).apply_transform(spin(angle))


def pavilion(tall,cloth):
    for s in SIGNS:
        yield 'axle',block(-3,3,.75,1.05,2*s-.15,2*s+.15)
        yield 'runner',block(1.75*s-.2,1.75*s+.2,1.05,1.36,-4.8,3.4)
        yield 'sill',block(1.75*s-.2,1.75*s+.2,1.36,1.76,-3.4,-.75)
        yield 'sill',block(1.75*s-.2,1.75*s+.2,1.36,1.76,.75,3.4)
        for t in SIGNS:
            wheel = trimesh.creation.cylinder(.9,.38,sections=32).apply_transform(spin(np.pi/2))
            yield 'wheel',wheel.apply_translation([2.8*t,.9,2*s])
    for h,w in [(1.76,3.1),(5.4,2.6)]:
        for j in range(30):
            yield 'board',block(-w,w,h,h+.2,w*(j/15-1),w*((j+1)/15-1))
        for side in range(4):
            rot = spin(side*np.pi/2)
            for j in range(-10,11):
                a = j*w/10
                yield 'gold',block(a-.04,a+.04,h+.2,h+1,w-.05,w+.05).apply_transform(rot)
            yield 'red',block(-w,w,h+1,h+1.14,w-.08,w+.08).apply_transform(rot)
    top = 9.6 if tall else 8.6
    for s,t in product(SIGNS,repeat=2):
        x,z = 2*s,2*t
        for a,b in [(1.96,5.4),(5.6,top)]:
            yield 'red',block(x-.16,x+.16,a,b,z-.16,z+.16)
            for j in range(3):
                w = .29+.16*j
                yield 'gold',block(x-w,x+w,b-.54+.18*j,b-.36+.18*j,z-.24,z+.24)
    for i in range(4):
        rot = spin(i*np.pi/2)
        for h,w in [(5.4,3.15),(top,2.75)]:
            yield 'nuki',block(-w,w,h-.26,h,1.86,2.14).apply_transform(rot)
            yield 'red',block(-w,w,h-.2,h,w-.1,w+.1).apply_transform(rot)
            for s in SIGNS:
                yield 'arm',block(s*2-.09,s*2+.09,h-.2,h,2,w).apply_transform(rot)
            for j in range(-5,6):
                a = j*(w-.3)/5
                rows = 3 if h==5.4 else 2
                for k in range(rows):
                    y = h-.2-.68*(k+1)
                    lamp = trimesh.creation.icosphere(1).apply_scale([.218,.34,.218])
                    lamp.apply_translation([a,y+.34,w])
                    yield 'amber' if (j+k)%3 else 'flame',lamp.apply_transform(rot)
                    yield 'ink',block(a-.1,a+.1,y,y+.065,w-.1,w+.1).apply_transform(rot)
        if i!=0:
            for j in range(-9,10):
                a = .19*j
                yield cloth,block(a-.092,a+.092,5.65,top-.26,1.91,2).apply_transform(rot)
                for k in range(5):
                    y = 6+.45*k+.32*np.cos(j*.67)
                    yield 'gold',block(a-.06,a+.06,y,y+.12,2,2.05).apply_transform(rot)
    for s in SIGNS:
        yield 'tie',block(-3,3,top,top+.24,s*2-.16,s*2+.16)
    yield from roof(3.45,3.55,top+.24,1.8,18,36)
    if tall:
        yield 'spire',roundwood(.14,2.6,0,top+2.79,0)
        for j in range(9):
            yield 'gold',roundwood(.68-.055*j,.1,0,top+3+j*.24,0)


def members():
    yield 'street',block(-23,23,-.25,0,-22,22)
    for s in SIGNS:
        for i,z in enumerate((-13,0,13)):
            angle = i*s*np.pi/4
            lift = .24 if i else 0
            x = s*6
            yield from place(jack(angle,lift),x,z)
            for role,m in pavilion(i==1,('jade','plum','blue')[i]):
                yield role,m.apply_transform(spin(angle)).apply_translation([x,lift,z])
        for z in range(-15,16,6):
            for t in SIGNS:
                for u in SIGNS:
                    a,b = 17*s+3*t,z+2.85*u
                    yield 'post',block(a-.15,a+.15,0,6,b-.15,b+.15)
                yield 'tie',block(17*s-3.6,17*s+3.6,5.76,6,z+2.85*t-.13,z+2.85*t+.13)
            for j in range(40):
                a,b = s*14,z-3+.15*j
                yield 'renji',block(a-.08,a+.08,0,3,b,b+.075)
                yield 'paper',block(a-.09,a+.09,3,6,b,b+.15)
            yield from place(roof(4,3,6,2,12,24),17*s,z)
