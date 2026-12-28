"""Three rivers dzong, an imaginary Bhutanese island monastery (metres, Y up).
Radial covered bazams; transverse double-headed keys slide in from the side
before adjacent cantilever files are set. Not a survey or load rating.
"""
from math import pi, cos
import trimesh
from .dzong import tower, rabsel
from .garan import place, slope
from .kigumi import block, wedged_bent
from .woolhall import cut_stock


def file():
    """Bank lip z=0. Two captive cross keys per bed and a half-depth nose."""
    xs = [-.36,.36]
    zs = [-7]+[c+d for c in (-5,-1) for d in (-.42,-.18,.18,.42)]
    for n in range(6):
        y = (n-6)*.8
        ys = [y+d for d in (0,.12,.26,.54,.68,.8)]
        end = (n+1)*2.5
        def wood(i,j,k):
            if k in (1,2,3,5,6,7):
                if n and (j==1 or (j==0 and k%4==2)):
                    return False
                if n<5 and (j==3 or (j==4 and k%4==2)):
                    return False
            return not (n==5 and k==9 and j>=3)
        yield 'beak',cut_stock(xs,ys,zs+([13,end] if n==5 else [end]),wood)
        if n<5:
            for c in (-5,-1):
                yield 'lock',cut_stock(xs,[y+d for d in (.54,.68,.92,1.06)],
                    [c-.42,c-.18,c+.18,c+.42],lambda i,j,k:j!=1 or k==1)


def span():
    for x in range(-4,5):
        for z,t in ((22,0),(62,2)):
            yield from place(file(),x,z,t)
        yield 'drop',cut_stock([x-.36,x+.36],[-.8,-.26,0],[35,37,47,49],
                              lambda i,j,k:j or k==1)
    for i in range(108):
        z = 15+i*.5
        yield 'board',block(-5,5,0,.32,z,z+.5)
    for j in range(11):
        z = 22+4*j
        yield from wedged_bent(4,z,.32,5)
        for x in (-4,4):
            for n,w in enumerate((.37,.6,.88)):
                yield 'gold' if n==1 else 'vermilion',block(x-w,x+w,5+.2*n,5.2+.2*n,z-.2,z+.2)
            if j<10:
                for k in range(15):
                    a = z+.35+.23*k
                    yield 'jade',block(x-.05,x+.05,.32,1.58,a,a+.1)
                yield 'rail',block(x-.16,x+.16,1.58,1.8,z+.2,z+3.8)
        yield 'beam',block(-5,5,5.6,5.9,z-.2,z+.2)
    for x in (-4,4):
        plate = block(x-.2,x+.2,5.9,6.4,21,63)
        top = plate.vertices[:,1]>6
        plate.vertices[top,1] = 8.5-.5*abs(plate.vertices[top,0])
        yield 'plate',plate
    for j in range(168):
        z = 21+.25*j
        for sign in (-1,1):
            def pitch(x,z):
                return 8.5-.5*abs(x)
            a,b = sorted((0,sign*6))
            yield slope('rafter',a,b,z,z+.14,pitch,.25)
            for k in range(18):
                lo = a+k/3
                yield slope('kawara',lo,lo+1/3,z,z+.25,lambda x,z:pitch(x,z)+.25,.12)
    yield 'ridge',block(-.2,.2,8.87,9.12,21,63)


def arm():
    yield from span()
    for j in range(10):
        yield 'tread',block(-3,3,.32,.52+.2*j,11.7-.3*j,12-.3*j)
    yield 'ishi',block(-25,25,-17,-4.8,62,84)
    for s in (-1,1):
        a,b = sorted((5*s,25*s))
        yield 'plaster',block(a,b,-4.8,-1.68,62,84)
        for role,m in place(tower(8,8,4),15*s,73):
            yield role,m.apply_translation([0,.32,0])
        x = s*4
        yield 'post',block(x-.35,x+.35,.32,7,66,67)
    yield 'threshold',block(-5,5,-4.8,.32,69,84)
    yield 'lintel',block(-6,6,7,7.5,65,68)
    for x in (-4,0,4):
        for role,m in place(rabsel(),x,67):
            yield role,m.apply_translation([0,7.5,0])
    yield 'gold',block(-6,6,11.5,11.84,64.8,68)


def drum(r,lo,hi):
    m = trimesh.creation.cylinder(r/cos(pi/12),hi-lo,sections=12)
    m.apply_transform(trimesh.transformations.rotation_matrix(pi/12,[0,0,1]))
    m.apply_transform(trimesh.transformations.rotation_matrix(pi/2,[1,0,0]))
    return m.apply_translation([0,(lo+hi)/2,0])


def members():
    yield 'river',drum(90,-18,-16)
    yield 'ishi',drum(22,-17,-4.8)
    yield 'plaster',drum(15,-4.8,.32)
    for role,m in tower(8,8,7):
        yield role,m.apply_translation([0,2.32,0])
    turns = [trimesh.transformations.rotation_matrix(i*2*pi/3,[0,1,0]) for i in range(3)]
    for role,m in arm():
        for turn in turns:
            yield role,m.copy().apply_transform(turn)
