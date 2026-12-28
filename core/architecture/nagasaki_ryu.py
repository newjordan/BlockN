"""Five dragons ascending. Imagined Nagasaki lantern court; metres, Y up."""
from math import sin, cos, pi, sqrt
import numpy as np
import trimesh
from .akita import rod
from .garan import place
from .kigumi import block, wedged_bent, tokyo, sori, solid, _U, _V, _W


def socket():
    """Turn the cup and removable retaining lip separately about local Z."""
    arc = [(sqrt(.57**2-(i*.03)**2),i*.03) for i in range(-19,15)]
    for role,profile in [('cup',[(0,-.75),(.76,-.75),(.76,0)]+arc[19::-1]),
                         ('lip',[(.76,0),(.76,.42)]+arc[:18:-1]+[(.76,0)])]:
        yield role,trimesh.creation.revolve(profile,sections=32)
    yield "band",trimesh.creation.annulus(.76,.82,height=.52,sections=32)


def swivel():
    yield 'ball',trimesh.creation.icosphere(subdivisions=2,radius=.54)
    yield 'neck',rod((0,0,.51),(0,0,1),.13)


def axis(a,b):
    return trimesh.geometry.align_vectors([0,0,1],b-a)


def nodes(h,phase):
    return np.array([(2.1*sin(.7*i+phase),h+1.45*cos(.77*i+phase),4*i) for i in range(-9,10)])


def dragon(h,phase):
    points = nodes(h,phase)
    for i,p in enumerate(points):
        if i:
            for role,m in socket():
                yield role,m.apply_transform(axis(points[i-1],p)).apply_translation(p)
        if i==18:
            break
        q = points[i+1]
        turn = axis(p,q)
        for role,m in swivel():
            yield role,m.apply_transform(turn).apply_translation(p)
        yield 'spine',rod(p+turn[:3,2],q-.75*turn[:3,2],.21)
        mid = (p+q)/2
        yield 'standard',rod((mid[0],.6,mid[2]),mid,.115)
        for end in (-1,1):
            hoop = trimesh.creation.annulus(1.17,1.29,height=.1,sections=24)
            yield 'gilt',hoop.apply_translation((0,0,end*1.18)).apply_transform(turn).apply_translation(mid)
        for k in range(16):
            a = (k+.98*_U)*pi/8
            for s in (-1,1):
                r = 1.56-.34*_W+.06*_V
                m = solid(np.column_stack((r*np.cos(a),r*np.sin(a),s*1.18*_W)))
                if s==1:
                    m.invert()
                yield ('jade','red','amber')[(i+k+s)%3],m.apply_transform(turn).apply_translation(mid)
            if k%4==0:
                yield 'rib',rod(mid,mid+turn[:3,:3]@[1.56*cos(k*pi/8),1.56*sin(k*pi/8),0],.07)
    x,y,z = points[0]
    for role,r,p in [('jade',1.85,(x,y,z)),('red',1.23,(x,y-.45,z-1.8))]:
        yield role,trimesh.creation.icosphere(2,r).apply_translation(p)
    for s in (-1,1):
        for role,r,d in [('amber',.59,1.28),('pupil',.31,1.65)]:
            yield role,trimesh.creation.icosphere(2,r).apply_translation((x+s*1.15,y+.46,z-d))
        yield 'gilt',rod((x+s,y+1,z),(x+s*2,y+3.2,z+1),.18)
        yield 'gilt',rod((x+s*1.5,y+2.1,z+.5),(x+2.5*s,y+2.6,z),.12)
        yield 'gilt',rod((x,y-.5,z-2.7),(x+3*s,y-1,z-3),.08)


def hall(h,phase):
    yield 'ishi',block(-9,9,0,.4,-42,42)
    for j in range(336):
        z = j/4-42
        yield 'board',block(-9,9,.4,.6,z,z+.248)
    yield from dragon(h/2,phase)
    for z in range(-40,41,4):
        yield from wedged_bent(7,z,.6,h)
        for s in (-1,1):
            yield from tokyo(7*s,h,z,s)
            yield 'red',rod((7*s,h-4,z),(4*s,h-.65,z),.21)
            yield 'king',block(4*s-.22,4*s+.22,h-.39,h+4,z-.2,z+.2)
            yield 'spar',rod((7*s,h+.64,z),(4*s,h+3.25,z),.21)
            yield 'spar',rod((4*s,h+4,z),(0,h+9,z),.21)
            if z<40:
                for k in range(4):
                    t = z+.5+k
                    yield 'cord',rod((7*s,h,t),(7*s,h-1.5,t),.04)
                    lamp = trimesh.creation.icosphere(1,.44).apply_scale([1,1.55,1])
                    yield 'amber' if k%2 else 'red',lamp.apply_translation((7*s,h-1.7,t))
                for y in (1.8,h*.48):
                    yield 'red',block(6.88*s-.12,6.88*s+.12,y,y+.2,z,z+4)
                    for j in range(16):
                        t = z+j/4
                        yield 'renji',block(6.88*s-.05,6.88*s+.05,y-1.2,y,t,t+.08)
        yield 'tie',block(-4.4,4.4,h+3.7,h+4,z-.16,z+.16)
        if abs(z)<=36:
            yield "king",block(-.15,.15,h+4,h+9.3,z-.15,z+.15)
    for s in (-1,1):
        for x,y in [(7,h+.64),(4,h+4)]:
            yield 'keta',block(s*x-.2,s*x+.2,y,y+.35,-41,41)
    yield from sori(10,44,6,3,h+.3,10)
    yield from sori(6,42,5.8,5.5,h+3.8,12)
    yield 'ridge',block(-.29,.29,h+9.3,h+9.9,-37,37)
    for s in (-1,1):
        yield 'gilt',rod((0,h+9.5,36*s),(0,h+11,38*s),.32)


def members():
    yield 'approach',block(-56,56,-.5,0,-48,48)
    for i in range(-2,3):
        yield from place(hall(24-5*abs(i),i),22*i,0)
