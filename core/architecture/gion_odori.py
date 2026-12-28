"""Gion spring dances — imagined three-circle playhouse. Metres, Y up."""
from math import cos, sin, pi
import trimesh
from trimesh.transformations import rotation_matrix
from .akita import rod
from .kigumi import block, wedged_bent, tokyo, solid, _U, _V, _W
import numpy as np


def cage(angle=0):
    # Split journal, with a square outer yoke and circular inner bearing.
    yield 'sole',block(-.86,.86,-.95,-.61,-.51,.51)
    for s in (-1,1):
        for j in range(16):
            a = (j+_W)*pi/8
            radius = np.where(_V,.51/np.maximum(abs(np.cos(a)),abs(np.sin(a))),.14)
            # increasing angle from Y towards Z
            yield 'cap' if j<4 or j>=12 else 'shoe',solid(np.column_stack((
                s*.56+(_U-.5)*.32,radius*np.cos(a),radius*np.sin(a))))
        yield 'foot',block(s*.56-.16,s*.56+.16,-.61,-.51,-.51,.51)
    yield 'axle',rod((-.85,0,0),(.85,0,0),.14)
    wheel = trimesh.creation.annulus(.15,.58,height=.76,sections=64)
    wheel.apply_transform(rotation_matrix(pi/2,[0,1,0]))
    yield 'roller',wheel.apply_transform(rotation_matrix(angle,[1,0,0]))


def pt(i,r,h):
    return r*cos(i*pi/24),h,r*sin(i*pi/24)


def sector(i,r,R,h,H,width=1,rise=0):
    a = (i+width*_W)*pi/24
    d = r+(R-r)*_U
    return solid(np.column_stack((d*np.cos(a),h+(H-h)*_V+rise*_U,d*np.sin(a))))


def revolve(stream,i,r):
    turn = rotation_matrix(-i*pi/24,[0,1,0])
    for role,m in stream:
        yield role,m.apply_translation([r,0,0]).apply_transform(turn)


def butai(inner,outer):
    yield 'heart',rod((0,.78,0),(0,1,0),.36)
    for radius,n,phase in [(3,12,inner),(6.5,24,outer),(9,32,outer)]:
        for j in range(n):
            yield from revolve(cage(-phase*radius/.58),48*j/n,radius)
        for j in range(96):
            yield 'race',sector(j/2+phase*24/pi,radius-.51,radius+.51,.58,.78,.5)
    for i in range(96):
        yield "spoke",sector(i/2+inner*24/pi,.1,2.49,.58,.78,.5)
        yield "spoke",sector(i/2+outer*24/pi,7.01,8.49,.58,.78,.5)
        for phase,r,step in [(inner,.36,.46),(outer,5.04,.496)]:
            for k in range(10):
                yield 'gilt' if k==9 else ('sakura' if i%12==0 else 'board'),sector(
                    i/2+phase*24/pi,r+k*step,r+(k+1)*step,.78,1,.5)


def members(inner=0,outer=0):
    yield from butai(inner,outer)
    yield 'ishi',rod((0,-1.4,0),(0,-.95,0),24)
    for i in range(48):
        yield 'apron',sector(i,10.05,23,-.95,0)
        yield from revolve(wedged_bent(4,0,0,18),i,18)
        for r in (14,22):
            yield from revolve(tokyo(0,18,0,1),i,r)
            yield 'tie',rod(pt(i,r,18.85),pt(i+1,r,18.85),.22)
        yield 'queen',rod(pt(i,14,19),pt(i,14,26),.22)
        yield "brace",rod(pt(i,14,16),pt(i,22,18.78),.16)
        yield 'rafter',rod(pt(i,14,26),pt(i,2,38),.23)
        yield 'brace',rod(pt(i,14,23),pt(i,8,32),.17)
        for h in (22,26):
            yield 'tie',rod(pt(i,14,h),pt(i+1,14,h),.2)
        for h in (0,6,12):
            yield 'wall',sector(i,22.23,22.36,h,h+6)
            yield 'nuki',sector(i,22.36,22.58,h+4,h+4.24)
            for j in range(10):
                yield 'renji',rod(pt(i+j/10,22.45,h),pt(i+j/10,22.45,h+4),.052)
            yield 'lamp',rod(pt(i,23,h+3),pt(i,23,h+4),.33)
            yield 'gilt',rod(pt(i,22.4,h+4),pt(i,23,h+4),.07)
            if 6<=i<18:
                yield 'curtain' if i%3 else 'gilt',sector(i,13.6,13.75,h,h+6)
                continue
            yield 'joist',rod(pt(i,12,h+.22),pt(i,22,h+.22),.22)
            if h<12:
                yield 'brace',rod(pt(i,14,h+3),pt(i,19,h+6),.14)
            yield 'gallery',sector(i,12,22,h+.44,h+.62)
            for j in range(6):
                yield 'rail',rod(pt(i+j/6,12,h+.62),pt(i+j/6,12,h+1.6),.05)
            yield 'gilt',rod(pt(i,12,h+1.6),pt(i+1,12,h+1.6),.09)
            for j in range(6):
                yield 'seat',sector(i,14.5+j,15.42+j,h+.62,h+.9+j*.22,.94)
        for radius,height,run,rise,rows in [(25,5,3,1,7),(25,11,3,1,7),(26,18,12,6,24),(17,25,15,13,32)]:
            if height<18:
                yield "brace",rod(pt(i,22.5,height-1.8),pt(i,25,height-.15),.15)
            else:
                yield "strut",rod(pt(i,14,24 if height==18 else 25),pt(i,14,24.65 if height==18 else 25.65),.18)
            def level(t):
                return height+rise*t*t+.8*t
            for j in range(rows):
                r = radius-run*j/rows
                y = level(j/rows)
                dy = level((j+1)/rows)-y
                yield 'taruki',rod(pt(i,r,y-.15),pt(i,r-run/rows,y+dy-.15),.16)
                for k in range(10):
                    yield 'ridge' if not k else 'kawara',sector(
                        i+k/10,r-run/rows,r,y+dy,y+dy+.15,.1,-dy)
    yield 'ridge',rod((0,38,0),(0,39,0),2.1)
    yield 'gilt',rod((0,39,0),(0,47,0),.18)
    for j in range(9):
        yield 'gilt',rod((0,39.5+j*.7,0),(0,39.76+j*.7,0),1.7-j*.16)
