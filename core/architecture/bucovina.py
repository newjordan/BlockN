"""Bucovina, imaginary winter lavra. Eight rope-spires around a great painted naos.
Metres, Y up. Drop each course vertically; reverse the tail on the next lift.
"""
from math import pi, cos, sin
import numpy as np
from core.architectural_geometry import extrude_profile
from .kigumi import block, solid, _U, _V, _W

STEP = pi/4
C = cos(STEP/2)


def turn(a,x,z):
    return x*cos(a)+z*sin(a), z*cos(a)-x*sin(a)


def rotate(m,a):
    x,_,z = m.vertices.copy().T
    m.vertices[:,0],m.vertices[:,2] = turn(a,x,z)
    return m


def seam(i,hand):
    # Local tangent and radial coordinates at the mitre, from inside to outside.
    return [turn(i*STEP,hand*x,5/C+z) for x,z in
            [(0,-.48/C),(0,-.12),(.38,-.24),(.38,.24),(0,.12),(0,.48/C)]]


def course(hand):
    for i in range(8):
        m = extrude_profile(seam(i,hand)+seam(i+1,hand)[::-1],.4)
        m.vertices[:] = m.vertices[:,[0,2,1]]*[1,-1,1]
        yield 'fir' if i%2 else 'oak',m.apply_translation([0,.2,0])


def roof(u,v,d,high,twist):
    # Helical arrises: each shingle column follows the same winding as its rafter.
    angle = u+twist*v
    r = .22+(1-v)*(4.6+2.6*np.exp(-7*v)+.44*np.cos(8*u))+d
    return solid(np.column_stack((r*np.sin(angle),high+16*v,r*np.cos(angle))))


def church(central=False,hand=1):
    high = 13 if central else 10
    for j in range(10):
        y = 0 if j<5 else high-2
        for role,m in course((-1)**j):
            yield role,m.apply_translation([0,y+.4*(j%5),0])
    for i in range(8):
        a = STEP*i
        def bay(x,w,b,t,z,d):
            return rotate(block(x-w/2,x+w/2,b,t,z-d/2,z+d/2),a+STEP/2)
        yield 'ishi',rotate(block(-.84,.84,-.6,0,4.58,6.24),a)
        yield "joist",rotate(block(-.15,.15,1.5,1.8,.36,4.88),a)
        yield "pier",rotate(block(-.18,.18,-.6,1.5,.42,.88),a)
        yield 'mast',rotate(block(-.35,.35,2,high-2,5/C-.35,5/C+.35),a)
        yield 'beam',bay(0,3.55,high-2.48,high-2,5,.5)
        for s in (-1,1):
            m = block(-.11,.11,high-4,high-2.48,4.88,5.12)
            m.vertices[:,0] += s*(1.65-.8*(m.vertices[:,1]-high+4))
            yield 'knee',rotate(m,a+STEP/2)
        yield "sill",bay(0,3.55,high-4.5,high-2.48,5.13,.14)
        yield "sill",bay(0,3.55,high-2.48,high-2,5.36,.22)
        for j in range(13):
            x = (j-6)*.27
            door = central or i==3
            bottom = 4.4 if door and abs(x)<.9 else 2
            yield 'paint' if j%2 else 'azure',bay(x,.268,bottom,high-4.5,5.24,.12)
            for k in range(7):
                yield 'gold' if (j+k)%4==0 else 'red',bay(x,.24,high-3.95+k*.2,high-3.8+k*.2,5.27,.13)
        yield 'outrigger',rotate(block(-.17,.17,high-.23,high,5.89,7.95),a)
        yield 'outrigger',bay(0,.34,high-.23,high,6.235,1.53)
        for j in range(12):
            u = (12*i+j)*pi/48
            for k in range(48):
                v = (k+_V)/48
                twist = 0 if central else hand*1.24
                if j%3==0:
                    yield 'rafter',roof(u+.032*_U,v,-.19+.19*_W,high,twist)
                role = 'gold' if k in (1,16,32,46) else 'copper' if j==0 else ('slate','ash','pine')[(j+k//3)%3]
                yield role,roof(u+pi/48*_U,v,.08*_W,high,twist)
        for k in range(12):
            u = a+(k+_U)*STEP/12
            r = .01+(4.52/np.cos(u-a-STEP/2)-.01)*_W
            yield 'board',solid(np.column_stack((r*np.sin(u),1.8+.2*_V,r*np.cos(u))))
    yield 'gold',block(-.13,.13,high+16,high+19,-.13,.13)
    yield 'gold',block(-.86,.86,high+17.9,high+18.1,-.1,.1)
    # Suspended bronze bell with flaring lip and oak headstock.
    yield 'beam',block(-5.41,5.41,high-.42,high,-.19,.19)
    for j in range(48):
        a = (j+_U)*pi/24
        for k in range(12):
            v = (k+_V)/12
            r = .14+1.36*(1-v)**2+.64*np.sin(pi*v)+.1*_W
            yield 'bronze',solid(np.column_stack((r*np.sin(a),high-4.42+4*v,r*np.cos(a))))


def members():
    yield 'snow',block(-42,42,-1,-.6,-42,42)
    for role,m in church(True):
        yield role,m.apply_scale([2,1.55,2])
    for i in range(8):
        a = (i+.5)*STEP
        for role,m in church(hand=(-1)**i):
            yield role,rotate(m,a+STEP/2).apply_translation([28*sin(a),0,28*cos(a)])
        # Processional bridges to the eight bell houses.
        def bridge(m):
            m.vertices[:,1] += 3.1-1.1*(m.vertices[:,2]-10.96)/11.56
            return rotate(m,a)
        for s in (-1,1):
            yield 'sill',bridge(block(s*1.4-.16,s*1.4+.16,-.56,-.14,10.96,22.52))
            for k in range(12):
                z = 11.2+k
                yield 'red',bridge(block(s*1.4-.08,s*1.4+.08,0,1.1,z,z+.16))
            yield 'gold',bridge(block(s*1.4-.12,s*1.4+.12,1.1,1.23,10.96,22.52))
        for k in range(40):
            yield 'board',bridge(block(-1.6,1.6,-.14,0,10.96+.289*k,11.246+.289*k))
