"""Imagined Hakone yosegi exhibition hive. Metres, Y up."""
from math import pi, sqrt, sin, cos
import numpy as np
import trimesh
from .kigumi import _U, _V, _W, block, solid, tokyo
from .akita import rod


def slide(x):
    """Opposed flares through a split track. End blocks limit travel."""
    if abs(x)>2:
        raise ValueError('runner beyond stops')
    yield 'bed',block(-4,4,0,.12,-.32,.32)
    for end in (-3.95,3.95):
        yield 'stop',block(end-.05,end+.05,.12,.52,-.32,.32)
    for j in range(2):
        y = .12+.2*(j+_V)
        w = .08+.1*abs(j+_V-1)
        for side in (-1,1):
            z = w+(.32-w)*(_W if side==1 else 1-_W)
            yield 'cheek',solid(np.column_stack((7.8*_U-3.9,y,side*z)))
        yield 'runner',solid(np.column_stack((x+3.8*_U-1.9,y,(2*_W-1)*w)))


def screen(x):
    yield from slide(x)
    for s in (-1,1):
        yield 'stile',block(x+1.85*s-.05,x+1.85*s+.05,.52,5.52,-.14,.14)
    for y in (.52,5.42):
        yield 'rail',block(x-1.8,x+1.8,y,y+.1,-.14,.14)
    yield 'back',block(x-1.8,x+1.8,.62,5.42,-.1,.04)
    # Four triangular veneers meet at each square centre, reversing every row.
    faces = [(0,2,1),(3,4,5),(0,1,4),(4,3,0),(1,2,5),(5,4,1),(2,0,3),(3,5,2)]
    corners = [(0,0),(1,0),(1,1),(0,1)]
    for i in range(9):
        for j in range(12):
            for k in range(4):
                points = [corners[k],corners[(k+1)%4],(.5,.5)]
                v = [(x-1.8+.4*(i+u),.62+.4*(j+t),z) for z in (.04,.1) for u,t in points]
                yield ('maple','walnut','cherry','ash')[(k+2*(i%2)+j)%4],trimesh.Trimesh(v,faces,process=False)


def sector(main,index):
    def wedge(a,outer,i,n,y,h,rise=0):
        r = a+(outer-a)*_W
        u = 2*(i+_U)/n-1
        top = y+h*_V
        if rise:
            top += rise*(1-r/b)**2+.9*u**6*(r/b)**3
        return solid(np.column_stack((r*u/sqrt(3),top,r)))
    for j in range(50):
        yield 'board',wedge(.3+j*.294,.594+j*.294,0,1,.68,.32)
    for r in (6,12):
        for s in (-1,1):
            x = s*r*.46
            yield 'ishi',block(x-.63,x+.63,0,.68,r-.63,r+.63)
            h = (22 if main else 13) if r==6 else (13 if main else 9)
            yield 'hashira',rod((x,1,r),(x,h-.64,r),.35)
            yield from tokyo(x,h-.64,r,1)
        yield 'nuki',wedge(r-.24,r+.24,0,1,h,.26)
    for role,m in screen(1.85*sin(index*pi/3)):
        yield role,m.apply_translation((0,1,10))
    for upper in (False,True):
        b = 8 if upper else 14.95
        a = .35 if upper else 6
        y = (22 if main else 13) if upper else (13 if main else 9)
        rise = (17 if main else 10) if upper else (12 if main else 7)
        r = 6 if upper else 12
        for i in range(0,48,8):
            shoe = wedge(r-.2,r+.2,i,48,y+.26,.1)
            skin = wedge(r-.2,r+.2,i,48,y+.12,.1,rise)
            shoe.vertices[_V==1,1] = skin.vertices[_V==0,1]
            yield "shoe",shoe
        if upper:
            for i in range(24):
                low = (13 if main else 9)+.6+(12 if main else 7)*(1-6/14.95)**2
                yield 'paper',wedge(5.94,6.06,i,24,low,y-low)
                yield 'renji',wedge(6.06,6.18,i*4,96,low,y-low)
        for j in range(20):
            lo,hi = a+(b-a)*j/20,a+(b-a)*(j+1)/20
            for i in range(24):
                role = 'gold' if j==19 else 'kawara' if (i//4+j//4)%2 else 'jade'
                yield role,wedge(lo,hi,i,24,y+.46,.17,rise)
                if i%4==0:
                    yield 'taruki',wedge(lo,hi,i*2,48,y+.12,.34,rise)


def members():
    yield 'court',block(-53,53,-.4,0,-53,53)
    for hall in range(7):
        angle = hall*pi/3
        x,z = (30*sin(angle),30*cos(angle)) if hall else (0,0)
        yield 'shinbashira',rod((x,0,z),(x,39 if not hall else 23,z),.44)
        for j in range(4):
            y = (39 if not hall else 23)+j*.58
            yield 'gold',rod((x,y,z),(x,y+.58,z),.9-.2*j)
        for i in range(6):
            turn = trimesh.transformations.rotation_matrix(i*pi/3,[0,1,0])
            turn[:3,3] = (x,0,z)
            for role,m in sector(not hall,i+hall):
                yield role,m.apply_transform(turn)
