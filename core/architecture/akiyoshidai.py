"""Akiyoshidai kagura arena. Imagined twin-follower scenery pivots, Y up metres."""
from math import pi, sin, cos, tan, floor
import numpy as np
import trimesh
from .kigumi import block

STEP = pi/24


def turn(a):
    return trimesh.transformations.rotation_matrix(-a,[0,1,0])


def lift(a):
    # Intersect a .6 m tracer circle with each planar cam facet. The plane
    # extrapolates to y=.55 at the shaft; sine weights need not sum to one.
    i = floor(a/STEP)
    u = a-i*STEP
    return .55+.32*(sin(STEP-u)*sin(i*STEP)**2+sin(u)*sin((i+1)*STEP)**2)/sin(STEP)


def pivot(a):
    upright = trimesh.transformations.rotation_matrix(-pi/2,[1,0,0])
    yield 'axle',trimesh.creation.cylinder(.18,8,sections=48).apply_transform(upright).apply_translation([0,4,0])
    for i in range(48):
        m = block(.29,.84,0,1,0,1)
        v = m.vertices
        t = (i+v[:,2])*STEP
        v[:,1] *= .55+.32*(v[:,0]/.6)*np.sin(t)**2
        v[:,2] = v[:,0]*np.sin(t)
        v[:,0] *= np.cos(t)
        yield 'cam',m
    h = lift(a)
    for b in (a,a+pi):
        shoe = trimesh.creation.cone(.16,.36,sections=16)
        shoe.apply_transform(upright).apply_transform(trimesh.transformations.rotation_matrix(pi,[1,0,0]))
        yield 'shoe',shoe.apply_translation([.6,h+.36,0]).apply_transform(turn(b))
    for role,r,y,d in [('yoke',.8,h+.36,.24),('sleeve',.36,h+.60,6)]:
        m = trimesh.creation.annulus(.185,r,d,sections=48)
        yield role,m.apply_transform(upright).apply_translation([0,y+d/2,0]).apply_transform(turn(a))


def wing(a):
    yield from pivot(a)
    h = lift(a)+.6
    for s in (-1,1):
        for i in range(12):
            for j in range(28):
                x,y = .4+i*.19,.2+j*.2
                # A setting sun above successive ridgelines in the silk grid.
                role = ('pine' if y<1.6+.63*cos(3*x+s) else 'mist' if y<2.5+.4*sin(4*x)
                        else 'sun' if (x-1.53)**2+(y-4)**2<.89 else 'silk')
                yield role,block(x,x+.19,h+y,h+y+.2,-.048,.048).apply_transform(turn(a+(s<0)*pi))
            yield 'lath',block(x-.016,x+.016,h+.2,h+5.8,-.07,.07).apply_transform(turn(a+(s<0)*pi))
        for y in (0,5.8):
            yield 'nuki',block(.35,2.86,h+y,h+y+.2,-.12,.12).apply_transform(turn(a+(s<0)*pi))
        yield 'nuki',block(2.68,2.86,h+.2,h+5.8,-.12,.12).apply_transform(turn(a+(s<0)*pi))


def sector(r,R,y,Y,z=-1,Z=1):
    m = block(r,R,y,Y,z,Z)
    m.vertices[:,2] *= m.vertices[:,0]*tan(STEP)
    return m


def roof(inner,outer,base,rise,n):
    def bend(m):
        x,y,z = m.vertices.T
        u = (x-inner)/(outer-inner)
        y += base+rise*(1-u)**2+.65*u**4*(z/x/tan(STEP))**4
        return m
    for i in range(n):
        r,R = [inner+j*(outer-inner)/n for j in (i,i+1)]
        for j in range(12):
            yield 'kawara',bend(sector(r,R,0,.14,j/6-1,(j+1)/6-1))
        for z in (-.96,-.48,0,.48,.96):
            yield 'rafter',bend(sector(r,R,-.26,0,z-.035,z+.035))
    yield 'gold',bend(sector(outer-.16,outer,-.4,-.26))
    yield 'cap',bend(sector(inner,inner+.24,.14,.45))


def bay(i):
    yield 'board',sector(.1,31,-.32,0)
    for j in range(15):
        x = 15+j*.84
        yield 'tread' if i%6==0 else 'bench',sector(x,x+.84,0,.32*(j+1))
    for x,y in [(5,25.65),(16,16.8),(27.9,12.2),(30,11.9)]:
        if x==5 and i%4:
            yield "nuki",sector(4.68,5.32,y-.4,y)
            continue
        yield 'mast',block(x-.29,x+.29,0,y,-.29,.29)
        for k in range(4):
            w = .5+k*.33
            yield 'bracket',block(x-w,x+w,y-1.6+k*.3,y-1.3+k*.3,-.36,.36)
        yield 'nuki',sector(x-.32,x+.32,y-.4,y)
    yield 'tie',block(4.8,30.3,11,11.48,-.25,.25)
    yield 'tie',block(4.8,16.2,15,15.48,-.25,.25)
    yield 'king',block(15.77,16.23,16.8,17.2,-.23,.23)
    for y in (11,15):
        yield "nuki",sector(4.68,5.32,y,y+.48)
    for y in (18,20,22,24):
        yield 'nuki',sector(4.7,5.3,y,y+.33)
        yield 'silk',sector(4.89,5.11,y+.33,min(y+2,25.35))
    yield from roof(1,10,24,6,15)
    yield from roof(5,20,17,6,18)
    yield from roof(16,33,12,5,20)


def members():
    for i in range(24):
        for role,m in bay(i):
            yield role,m.apply_transform(turn(i*2*STEP))
        if not i%2:
            for role,m in wing(pi/2-(i//2%4)*pi/6):
                yield role,m.apply_translation([12,0,0]).apply_transform(turn(i*2*STEP))
    for i in range(9):
        yield 'gold',trimesh.creation.cylinder(1.26-i*.13,.55,sections=24).apply_transform(
            trimesh.transformations.rotation_matrix(pi/2,[1,0,0])).apply_translation([0,30.25+i*.55,0])
