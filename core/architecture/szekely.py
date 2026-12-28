"""Imaginary Székely sun-gate citadel. Nine festival towers, metres Y up."""
from math import pi, sin, cos
from core.architectural_geometry import extrude_profile
from .akita import rod
from .garan import place
from .kigumi import block


def portal():
    """Through dovetails slid in along Z; square pegs straddle each end seam."""
    # Local coordinates: penetration, offset along mouth.
    socket = [(0,-.27),(.6,-.41),(.6,-.09),(.69,-.09),(.69,.09),(.6,.09),(.6,.41),(0,.27)]
    tongue = [(u if u!=.69 else .51,v) for u,v in socket]
    head = [(-5,8)]
    for s in (-1,1):
        def side(path):
            return [(s*(4+u),5+v) for u,v in path]

        def top(path):
            return [(s*(1.5+v),8+u) for u,v in path]

        head.extend(top(socket[::s]))
        yield 'jamb',extrude_profile([(4*s,0),*side(socket),(4*s,8),(5*s,8),(5*s,0)],.82)
        yield 'knee',extrude_profile(side(tongue)+top(tongue[::-1]),.82)
        for x,y in ((4.6*s,5),(1.5*s,8.6)):
            yield 'peg',block(x-.09,x+.09,y-.09,y+.09,-.57,.57)
    yield 'beam',extrude_profile(head+[(5,8),(5,9),(-5,9)],.82)


def carving():
    for s in (-1,1):
        for y in (1,2.4,3.8,6.2,7.5):
            x = s*4.5
            for i in range(12):
                a = i*pi/6
                def petal(r,b):
                    return x+r*cos(b),y+r*sin(b)
                yield 'sun',extrude_profile([petal(.06,a),petal(.21,a-.23),petal(.45,a),
                                             petal(.21,a+.23)],.08).apply_translation([0,0,-.45])
    for i in range(28):
        x = -4.2+.3*i
        yield 'braid',rod((x,8.5+.27*(-1)**i,-.47),(x+.3,8.5-.27*(-1)**i,-.47),.054)


def roof(r,R,h,H,n):
    # Truncated square hips; narrow the shingle count with each course.
    for turn in range(4):
        def slope():
            for j in range(n):
                count = max(2,round(5*(r+(R-r)*j/n)))
                for i in range(count):
                    m = block(-1+2*i/count,-1+2*(i+.996)/count,j/n,(j+1)/n,-.14,0)
                    v = m.vertices
                    d = r+(R-r)*v[:,1]
                    v[:,0] *= d
                    v[:,1] = h+(H-h)*v[:,1]+v[:,2]
                    v[:,2] = -d
                    # Thickness axis maps to Y, course runs uphill toward +Z.
                    m.invert()
                    yield 'shake' if j%6 else 'band',m
            for i in range(-6,7):
                yield 'rafter',rod((r*i/6,h-.24,-r),(R*i/6,H-.24,-R),.12)
        yield from place(slope(),0,0,turn)


def tower(h):
    yield 'ishi',block(-6,6,-.6,0,-6,6)
    for z in (-4.5,0,4.5):
        yield from place(portal(),0,z)
        yield from place(carving(),0,z)
    for i in range(40):
        yield 'deck',block(-5,5,9,9.32,-5+i/4,-4.751+i/4)
    for turn in range(4):
        def wall():
            for i in range(24):
                x = -5+i*.41
                yield 'rail',block(x,x+.12,9.32,10.62,-5,-4.83)
            yield 'rail',block(-5,5,10.62,10.8,-5,-4.8)
            for x in (-3,0):
                yield 'mast',block(x-.23,x+.23,9.32,h,-3.23,-2.77)
            for y in range(12,h,4):
                yield 'girt',block(-3.5,3.5,y-.4,y,-3.48,-3.23)
                for i in range(24):
                    if y+4<=h-2 or i%8 not in (2,3,4,5):
                        yield 'oak',block(-3+i/4,-2.756+i/4,y,min(y+4,h),-3.37,-3.23)
            yield 'girt',block(-4,4,h,h+.4,-3.5,-2.9)
        yield from place(wall(),0,0,turn)
    yield from roof(7,3.36,11,14,12)
    yield from roof(5,.18,h+.6,h+14,35)
    yield 'finial',rod((0,h+13,0),(0,h+16,0),.19)


def walk():
    for i in range(80):
        yield 'board',block(-10+i/4,-9.752+i/4,0,.22,-2,2)
    for s in (-1,1):
        for x in range(-10,11,4):
            yield 'pier',block(x-.18,x+.18,.22,5,1.6*s-.18,1.6*s+.18)
        yield 'tie',block(-10,10,5,5.3,1.6*s-.22,1.6*s+.22)
        for j in range(10):
            for i in range(40):
                m = block(-10+i*.5,-9.501+i*.5,7,7.14,*sorted((s*j*.25,s*(j+1)*.25)))
                m.vertices[:,1] -= abs(m.vertices[:,2])
                yield 'shake',m


def members():
    for x in (-30,0,30):
        for z in (-30,0,30):
            yield from place(tower(32 if x==z==0 else 20 if x*z else 24),x,z)
            if z<30:
                yield from place(walk(),x,z+15,1)
            if x<30:
                yield from place(walk(),x+15,z)
