"""Chichibu-inspired lantern palace. Conjectural rotating yatai, metres Y up."""
from math import pi
import numpy as np
from .chichibu import roundwood, spin
from .nagahama import roof
from .woolhall import cut_stock, block

PITCH = pi/12


def sector(key=False):
    # Three equal chords. The end slots widen away from each radial seam.
    steps = [-1,0,1] if key else [0,1,2,3]
    heights = [-.09,.09] if key else [-.36,-.09,.09,.36]
    m = cut_stock([3.4,4.6],heights,steps,lambda i,j,k: key or j!=1 or k==1)
    r,y,t = m.vertices.T.copy()
    y[(abs(y)<.1)&(t%3!=0)] *= 2.4
    a = t*PITCH/3
    m.vertices[:] = np.column_stack((r*np.cos(a),y,r*np.sin(a)))
    return m


def bearing(angle):
    # Stationary pintle and two independently keyed rings with flat sliding faces.
    yield 'pintle',roundwood(.8,1.44,0,3,0)
    for layer,phase in enumerate((0,angle)):
        h = 3.36+.72*layer
        yield 'hub',roundwood(1.36,.72,0,h-.36,0,.81).apply_transform(spin(phase))
        for key in (False,True):
            stock = sector(key)
            for j in range(24):
                m = stock.copy().apply_transform(spin(-phase-j*PITCH))
                yield ('butterfly' if key else ('runner' if layer else 'race')),m.apply_translation([0,h,0])


def lantern(x,y,z,role):
    for j,w in enumerate((.22,.31,.36,.31,.22)):
        yield role if j in (1,2,3) else 'ink',block(x-w,x+w,y+j*.2,y+j*.2+.2,z-w,z+w)


def tower(levels):
    for i in range(42):
        yield 'board',block(-6.3,6.3,4.44,5,-6.3+i*.3,-6+i*.3)
    for n in range(levels):
        h,w = 5+8*n,5.6-.85*n
        for j in range(4):
            rot = spin(j*pi/2)
            def face(role,m):
                return role,m.apply_transform(rot)
            for x in (-3,-1,1):
                yield face('lacquer',block(x-.23,x+.23,h,h+7.6,2.77,3.23))
                for k in range(4):
                    d = .32+.17*k
                    yield face('gold' if k%2 else 'nuki',block(x-d,x+d,h+6+.4*k,h+6.4+.4*k,2.72,3.3))
            for x in (-2,2):
                yield face("outrigger",block(x-.12,x+.12,h+5.8,h+6.12,2.78,w-.24))
            for x in (-w+.22,w-.22):
                yield face("lacquerpost",block(x-.12,x+.12,h+.32,h+7.6,w-.17,w+.17))
            for y in (0,1.6,5.8,7.6):
                yield face('nuki',block(-w,w,h+y,h+y+.32,w-.24,w+.24))
            for k in range(37):
                x = w*(2*k/37-1)
                yield face('gold',block(x-.055,x+.055,h+.32,h+1.6,w-.07,w+.07))
            count = int(w)
            for k in range(-count,count+1):
                x = k*(w-.55)/count
                yield face('cord',block(x-.03,x+.03,h+1.92,h+5.8,w-.03,w+.03))
                for row in range(3):
                    color = 'cream' if abs(k)+row==count or k==0 else 'flame'
                    for role,m in lantern(x,h+2.1+row*1.22,w,color):
                        yield face(role,m)
        yield 'deck',block(-w-.3,w+.3,h+7.92,h+8,-w-.3,w+.3)
        if n+1<levels:
            # Peripheral pent roofs leave the upper pavilion open at centre.
            for j in range(4):
                for k in range(48):
                    for q in range(7):
                        m = block(k/24-1,(k+1)/24-1,0,.16,w-.4+q*.4,w+q*.4)
                        x,y,z = m.vertices.T
                        x *= z
                        y += h+7.61-.44*(z-w+.4)+.14*(x/z)**6
                        yield 'kawara',m.apply_transform(spin(j*pi/2))
    yield from roof(w+1.7,w+1.7,h+8.28,4,20,42)
    for j in range(-6,7):
        yield 'gable',block(j*.5-.24,j*.5+.24,h+8,h+8.28+4*(1-abs(j*.5)/(w+1.7))**1.55,-w,w)


def members():
    for i in range(-3,4):
        offset = (24*i,0,-4*i*i)
        angle = i*pi/14
        for s in (-1,1):
            yield 'axle',block(-7,7,1,1.6,4*s-.36,4*s+.36).apply_translation(offset)
            for t in (-1,1):
                wheel = roundwood(1.3,.86,0,-.43,0)
                wheel.apply_transform([[0,1,0,6.5*t],[-1,0,0,1.3],[0,0,1,4*s],[0,0,0,1]])
                yield 'wheel',wheel.apply_translation(offset)
        for j in range(24):
            yield 'sill',block(-6+j*.5,-5.5+j*.5,1.6,3,-7,7).apply_translation(offset)
        for role,m in bearing(angle):
            yield role,m.apply_translation(offset)
        for role,m in tower(4-abs(i)//2):
            yield role,m.apply_transform(spin(-angle)).apply_translation(offset)
