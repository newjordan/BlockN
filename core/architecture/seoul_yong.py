"""Joseon audience court fantasy. Paired dragons under a suspended stepped well, Y up."""
from math import pi, tan, cos, sin
import numpy as np
import trimesh
from .akita import rod
from .geunjeongjeon import members as hall, dapo, face
from .huanghe import turn
from .kigumi import block
from .woolhall import cut_stock


def corbel(r):
    """One eighth of a course. Slide flared foot radially in, then drop the lock."""
    x = [-.18,-.055,.055,.18]
    z = [-r-.64,-r-.2,-r-.055,-r+.055,-r+.2,-r+.64]
    def shape(m):
        v = m.vertices
        for s in (-1,1):
            edge = v[:,0]==s
            v[edge,0] = -s*v[edge,2]*tan(pi/8)
            foot = v[:,0]==s*.18
            v[foot,0] *= 1-np.minimum(v[foot,1],.38)*1.25
        return m
    ring = cut_stock([-1,*x,1],[0,.22,.38],z[1:-1],
                     lambda i,j,k: i in (0,4) or (j==0 and (i,k)!=(2,1)))
    tail = cut_stock(x,[.22,.38,.6],z,lambda i,j,k:(i,k)!=(1,2))
    # Above the dovetail shoulder the projecting timber keeps a straight neck.
    yield 'ring',shape(ring)
    yield 'tail',shape(tail)
    yield 'lock',block(-.055,.055,0,.6,-r-.055,-r+.055)


def dragons():
    yield "gold",rod((0,15,0),(0,15.65,0),.06)
    yield 'pearl',trimesh.creation.icosphere(subdivisions=2,radius=.29).apply_translation([0,14.98,0])
    for hand in (-1,1):
        def point(i):
            a = i*pi/29
            r = .64+i*.031
            return np.array([hand*r*cos(a),14.94-.023*i+.13*sin(3*a),hand*r*sin(a)])
        for i in (1,15,30):
            x,y,z = point(i)
            yield "gold",rod((x,y,z),(x,15.65,z),.04)
        for i in range(36):
            p,q = point(i),point(i+1)
            yield 'scale' if i%3 else 'gold',rod(p,q,.22-.004*i)
            yield 'flame',rod(p,q+[0,-.37,.17*hand],.065)
        yield 'gold',rod(point(0),point(2),.3)
        for s in (-1,1):
            eye = point(0)+[.25*s,-.15,0]
            yield 'pearl',rod(eye,eye+[0,-.1,0],.065)
            yield 'gold',rod(eye,eye+[s*.24,-.27,.46*hand],.055)


def well():
    for s in (-1,1):
        z = 3.25*s
        yield 'carrier',block(-4.4,4.4,12.18,12.65,z-.2,z+.2)
        for x in (-4,4):
            yield 'sling',block(x-.19,x+.19,12.65,16,z-.19,z+.19)
    for n in range(5):
        for i in range(8):
            yield from turn(corbel(3.25-.35*n),pi*i/4,12.65+n*.6)
    yield 'sky',trimesh.creation.cylinder(radius=2.14,sections=8,
                    segment=[(0,15.65,0),(0,15.79,0)])
    yield from dragons()


def wing():
    """Open reviewing stand; repeat the upper palace hip on a single gallery."""
    yield 'ishi',block(-14,14,0,1,-6,6)
    for i in range(5):
        yield 'approach',block(-2,2,0,.2*(5-i),-6-.4*(i+1),-6-.4*i)
    for i in range(4):
        w,r = (12,4) if i%2==0 else (4,12)
        def side():
            yield 'beam',block(-w,w,7.4,8,-r-.3,-r+.3)
            yield 'purlin',block(-w-1.8,w+1.8,10,10.71,-r-2,-r-1.6)
            for x in range(-w,w,4):
                yield 'column',block(x-.32,x+.32,1,7.4,-r-.32,-r+.32)
                for role,m in dapo():
                    yield role,m.apply_translation([x,8,-r])
                if x not in (-4,0) or i!=0:
                    yield 'beam',block(x,x+4,2,2.16,-r-.1,-r+.1)
                    for j in range(1,12):
                        u = x+j/3
                        yield 'ear',block(u-.06,u+.06,1,2,-r-.06,-r+.06)
            for role,m in face(4,i%2==0):
                if role in ('kawara','rafter','roll'):
                    yield role,m.apply_translation([0,-9,0])
        yield from turn(side(),i*pi/2)
    yield 'ridge',block(-8.4,8.4,16.2,17,-.4,.4)
    for x in range(-8,9,4):
        yield 'tie',block(x-.2,x+.2,7.4,8,-3.7,3.7)
        yield 'king',block(x-.19,x+.19,8,16.2,-.19,.19)


def members():
    yield from hall()
    yield from well()
    yield 'court',block(-50,50,-.45,0,-44,26)
    for s in (-1,1):
        for role,m in turn(wing(),-s*pi/2):
            yield role,m.apply_translation([40*s,0,-17])
        for i in range(12):
            z = -29-i*1.24
            yield 'ishi',block(s*8-.24,s*8+.24,0,1.4-.06*i,z-.14,z+.14)
