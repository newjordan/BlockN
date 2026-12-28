"""Narai-inspired post road. Invented three-stop fire bell lifts; Y up, metres."""
import numpy as np
from math import pi
from .kigumi import block, solid, _U, _V, _W


def lift(stop, locked=True):
    """Extract the drift toward +X before sliding; holes at two metre pitch."""
    if not 0 <= stop <= 2 or (locked and stop not in (0,1,2)):
        raise ValueError('unregistered lift')
    for a in (-.75,.45):
        yield 'guide',block(-.75,.75,0,17,a,a+.3)
        for z in (-.45,.2):
            yield 'stile',block(a,a+.3,0,17,z,z+.25)
        yield 'sole',block(a,a+.3,0,14,-.2,.2)
        yield 'lintel',block(a,a+.3,14.5,17,-.2,.2)
    h = 2*stop
    for z in (-.45,.2):
        yield 'slider',block(-.45,.45,8+h,22+h,z,z+.25)
    yield 'heel',block(-.45,.45,8+h,10+h,-.2,.2)
    for y in (10+h,12+h,14+h):
        m = block(-.45,.45,y+.32,22+h if y==14+h else y+2,-.2,.2)
        m.vertices[:,1] += (1-_V)*.14*m.vertices[:,0]
        yield 'tooth',m
    if locked:
        key = block(-1.1,1.1,14,14.32,-.2,.2)
        key.vertices[:,1] += _V*.14*key.vertices[:,0]
        yield 'drift',key


def belfry(y):
    for i in range(40):
        x = i/4-5
        yield 'board',block(x,x+.25,y,y+.32,-5,5)
    for x in (-3,3):
        for z in (-3,3):
            yield 'pillar',block(x-.35,x+.35,y+.32,y+6,z-.35,z+.35)
    for x in (-3,3):
        yield 'carrier',block(x-.35,x+.35,y+6,y+6.6,-2.65,2.65)
    yield 'hanger',block(-2.65,2.65,y+6,y+6.6,-.35,.35)
    # Hollow flared bronze bell, built in radial gores.
    for i in range(48):
        a = (i+_W)*pi/24
        for j,(lo,hi) in enumerate(zip([1.65,1.42,1.35,1.3,1.2],[1.42,1.35,1.3,1.2,.32])):
            r = lo+(hi-lo)*_V+.15*_U
            yield 'bronze',solid(np.column_stack((r*np.cos(a),y+2+.75*(j+_V),r*np.sin(a))))
    yield 'loop',block(-.48,.48,y+5.75,y+6,-.32,.32)
    for turn in range(4):
        def rotate(m):
            for _ in range(turn):
                m.vertices[:,[0,2]] = m.vertices[:,[2,0]]*[-1,1]
            return m
        for k in range(20):
            x = -4.75+k*.475
            yield 'baluster',rotate(block(x,x+.11,y+.32,y+1.55,4.65,4.76))
        yield 'nuki',rotate(block(-4.8,4.8,y+1.55,y+1.74,4.6,4.8))
        yield 'head',rotate(block(-3.35,3.35,y+6,y+6.6,2.65,3.35))
        for i in range(36):
            for j in range(18):
                t = (j+_W)/18
                z = .2+6.3*t
                x = z*((i+_U)/18-1)
                v = y+6.6+5*(1-t)**2+.022*x*x
                yield 'kawara',rotate(solid(np.column_stack((x,v+.22*_V,z))))
        for i in range(9):
            x = (i-4)*.75
            yield 'prop',rotate(block(x-.13,x+.13,y+6.6,y+6.6+5*(1-2.8/6.3)**2+.022*x*x,2.9,3.1))
    yield 'gilt',block(-.21,.21,y+11.6,y+14,-.21,.21)


def tower(stop):
    for x in (-3,3):
        for z in (-3,3):
            for role,m in lift(stop):
                yield role,m.apply_translation([x,0,z])
    for side in (-1,1):
        a,b = sorted((side*3.75,side*4.1))
        for y in (5,9,13,16):
            yield 'tie',block(-3.75,3.75,y,y+.4,a,b)
            yield 'tie',block(a,b,y,y+.4,-3.75,3.75)
        for j in range(3):
            u = -3+6*_U
            v = 5.4+4*j+(3.6 if j<2 else 2.6)*(_U if j%2 else 1-_U)+.3*_V
            yield 'brace',solid(np.column_stack((u,v,a+.35*_W)))
            yield 'brace',solid(np.column_stack((a+.35*_U,5.4+4*j+(3.6 if j<2 else 2.6)*_W+.3*_V,-3+6*_W)))
    yield from belfry(22+2*stop)


def merchant(floors):
    for level in range(floors):
        h = 3.6*level
        for j in range(52):
            z = j/4-6.5
            yield 'board',block(8,24,h,h+.22,z,z+.25)
            if level and j%4:
                yield 'renji',block(8,8.12,h+.22,h+3.4,z,z+.09)
        for x in (9,16,23):
            for z in range(-6,7,3):
                yield 'hashira',block(x-.18,x+.18,h+.22,h+3.4,z-.18,z+.18)
            yield 'nuki',block(x-.22,x+.22,h+3.4,h+3.6,-6.5,6.5)
        for z in (-6.45,6.25):
            yield 'plaster',block(9,23,h+.22,h+3.6,z,z+.2)
        for j in range(12):
            z = j-6
            if level or j not in (5,6):
                yield 'paper',block(8.5,8.6,h+.22,h+3.4,z,z+.95)
                yield 'sill',block(8.48,8.62,h+.22,h+3.4,z+.95,z+1)
            elif not level:
                yield 'indigo',block(8.3,8.4,2.3,3.4,z,z+.96)
            yield 'plaster',block(23.3,23.5,h+.22,h+3.6,z,z+1)
    h = floors*3.6
    yield 'purlin',block(15.82,16.18,h+2.22,h+2.66,-6.5,6.5)
    for z in range(-6,7,3):
        yield 'king',block(15.84,16.16,h,h+2.22,z-.16,z+.16)
    for j in range(19):
        z0 = j*.7-6.4
        for a in (7,16):
            x = a+9*_U
            y = floors*3.6+.38*(9-abs(x-16))
            yield 'rafter',solid(np.column_stack((x,y-.76*(1-_V),z0+.16*_W)))
    for i in range(48):
        z = (i+_W)*.2875-6.9
        for j in range(36):
            x = 7+.5*(j+_U)
            y = floors*3.6+.38*(9-abs(x-16))
            yield 'kawara',solid(np.column_stack((x,y+.16*_V,z)))
        x = 6+2.5*_U
        yield 'hood',solid(np.column_stack((x,3+.24*(x-6)+.14*_V,z)))
    yield 'ridge',block(15.8,16.2,floors*3.6+3.5,floors*3.6+3.9,-7,7)


def members():
    for z,stop in [(-28,0),(0,2),(28,1)]:
        for role,m in tower(stop):
            yield role,m.apply_translation([0,0,z])
    for side in (-1,1):
        for i,n in enumerate((2,3,4,4,3,2)):
            for role,m in merchant(n):
                m.vertices[:,[0,2]] *= side
                yield role,m.apply_translation([0,0,14*i-35])
    for j in range(90):
        for i in range(16):
            yield 'approach',block(i-8,i-7,-.2,0,j-45,j-44)
