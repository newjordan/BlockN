"""Sighet-inspired Maramureș procession avenue. Invented oak bell suspension, Y up."""
import numpy as np
import trimesh
from .garan import place, slope
from .kigumi import block, solid, _U, _V, _W
from .woolhall import cut_stock, brace
from .stave import _round_stock as rod


def yoke():
    """Raise both straps through the beam, drive opposing keys along Z."""
    yield 'yoke',cut_stock([-5,-.88,-.52,.52,.88,5],[30,30.8],[-.45,-.2,.2,.45],
                           lambda i,j,k: k!=1 or i not in (1,3))
    for s in (-1,1):
        x = .7*s
        eye = cut_stock([x-.18,x-.11,x+.11,x+.18],[29.4,30.8,31,31.22],[-.2,.2],
                        lambda i,j,k: i!=1 or j!=1)
        lip = eye.vertices[:,1]==31
        eye.vertices[lip,1] += s*.16*eye.vertices[lip,2]
        yield 'strap',eye
        key = block(x-.11,x+.11,30.8,31,-.72,.72)
        key.vertices[:,1] += s*.16*key.vertices[:,2]*_V
        yield 'draw',key
    yield 'bridge',block(-1,1,29.1,29.4,-.36,.36)


def chime():
    yield from yoke()
    profile = [(0,29.1),(.83,29.1),(1.12,28.86),(1.23,28.4),(1.36,27.25),
               (1.62,26.7),(1.97,26.43),(1.97,26.3),(1.65,26.3),(1.21,27.18),
               (1.04,28.5),(.78,28.88),(0,28.88)]
    bell = trimesh.creation.revolve(profile[::-1],sections=48)
    bell.vertices[:] = bell.vertices[:,[0,2,1]]*[1,1,-1]
    yield 'bronze',bell
    yield 'tongue',rod((0,26,0),(0,28.88,0),.105)
    yield 'knob',rod((0,26.15,0),(0,26.57,0),.31)


def gate():
    for x in (-8,-4,4,8):
        yield 'pad',block(x-.56,x+.56,0,.45,-.65,.65)
        yield 'jamb',block(x-.4,x+.4,.45,6,-.4,.4)
        for i in range(12):
            y = .67+i*.44
            for s in (-1,1):
                for d in (-1,1):
                    m = brace(x,y,s*.52,d*.26,.22)
                    yield 'braid',m
                    yield 'braid',brace(x+d*.26,y+.22,s*.52,-d*.26,.22)
        for d in (-1,1):
            if abs(x+d*2)<8:
                yield 'knee',brace(x+d*.4,4.6,0,d*1.32,1.4)
    yield 'lintel',block(-9,9,6,6.65,-.5,.5)
    for x in range(-9,10):
        yield 'tie',block(x-.1,x+.1,6.65,6.91,-1.9,1.9)
    for s in (-1,1):
        for i in range(10):
            a,b = sorted((s*i*.2,s*(i+1)*.2))
            for j in range(50):
                x = -9.5+j*.38
                yield slope('shake' if (i+j)%3 else 'ash',x,x+.377,a,b,
                            lambda x,z:9.91-1.5*s*z,.12)
        for j in range(45):
            x = -8.8+j*.4
            yield 'stud',rod((x,6.33,s*.5),(x,6.33,s*.61),.13)
    yield 'ridge',block(-9.6,9.6,10.03,10.27,-.12,.12)


def tent(y,h,r,tip,n):
    """Four mitred slopes, diminishing shake widths toward the finial."""
    for i in range(n):
        t = (i+_V)/n
        radius = r+(tip-r)*t
        count = max(2,round(radius.max()*5))
        for j in range(count):
            u = 2*(j+.99*_U)/count-1
            # Offset inner skin vertically, leaving a common mitre plane.
            yield ('ash' if (j+3*i)%5==0 else 'shake'),solid(np.column_stack((
                radius*u,y+h*t+.105*_W,radius)))


def face():
    for i in range(6):
        y = 4*i
        yield 'belt',block(-5.5,5.5,y+3.58,y+4,-5.39,-4.61)
        for s in (-1,1):
            yield 'wind',brace(s*4.6,y,-5,-s*4.6,3.58)
        if i<5:
            for j in range(12):
                yield 'log',block(-5.4,5.4,y+j*.298,y+j*.298+.29,-5.62,-5.4)
    for i in range(41):
        x = -6+i*.3
        yield 'pale',block(x-.055,x+.055,24.4,25.66,-6.1,-5.9)
    yield 'rail',block(-6.1,6.1,25.66,25.84,-6.1,-5.9)
    yield 'plate',block(-5.5,5.5,32.4,33,-5.4,-4.6)
    for args in [(20,3.9,8,5,16),(33,5,8,4,22),(38,26,4.6,.12,92)]:
        yield from tent(*args)


def members():
    for s in (-1,1):
        for i in range(6):
            yield from place(gate(),s*14,-70+20*i,1)
    for k in range(4):
        yield from place(face(),0,50,k)
    for x in (-5,5):
        for z in (45,55):
            yield 'mast',block(x-.4,x+.4,0,32.4,z-.4,z+.4)
        yield 'bed',block(x-.38,x+.38,29.4,30,45.4,54.6)
        for z in (47.4,52.6):
            yield 'prop',block(x-.35,x+.35,24.4,29.4,z-.35,z+.35)
    for z in (47.4,52.6):
        yield from place(chime(),0,z)
    for i in range(50):
        yield 'board',block(-6.4,6.4,24,24.4,43.5+i*.26,43.758+i*.26)
    for x in (-5,5):
        for z in (45,55):
            yield "principal",rod((x,33,z),(0,63.8,50),.19)
    for y in range(33,63,5):
        r = 5*(63.8-y)/30.8
        for s in (-1,1):
            yield "collar",block(-r,r,y,y+.21,50+s*r-.09,50+s*r+.09)
            yield "collar",block(s*r-.09,s*r+.09,y,y+.21,50-r,50+r)
    yield "king",block(-.13,.13,33,64,49.87,50.13)
    yield "tie",block(-5.4,5.4,32.46,33,49.83,50.17)
    yield 'finial',rod((0,64,50),(0,66,50),.15)
    yield 'finial',rod((-.77,65.26,50),(.77,65.26,50),.12)
    yield 'green',block(-19,19,-.32,0,-83,63)
    yield 'walk',block(-6,6,0,.05,-83,44)
