"""Québec timber drive: three articulated trains between crib booms. Y up, m."""
from math import sin, cos, pi
import numpy as np
import trimesh
from .kigumi import block
from .hida import timber
from .chichibu import spin, roundwood
from .garan import place


def eye():
    """Project the outer ring to a long rectangular cheek; include exact corner rays."""
    m = roundwood(1,.16,0,0,0,.133)
    x,y,z = m.vertices.T
    outer = np.hypot(x,z)>.5
    # Nearest sector to atan(1/5) is 15 degrees, not 7.5.
    corner = outer & np.isclose(x,cos(pi/12))
    z[corner] = np.sign(z[corner])*x[corner]/5
    scale = np.maximum(abs(z)/.38,np.where(x>0,x/1.9,-x/.38))
    x[outer] /= scale[outer]
    z[outer] /= scale[outer]
    return m


def hinge(angle):
    """Two interlaced clevises share the middle leaf and one drop pin."""
    if abs(angle)>.4:
        raise ValueError('outside boom articulation')
    for j in range(5):
        m = eye().apply_transform(spin(angle if j%2 else pi))
        yield 'tongue' if j%2 else 'fork',m.apply_translation([0,.22+.16*j,0])
    yield 'pin',roundwood(.13,1,0,.02,0)
    yield 'head',roundwood(.25,.1,0,1.02,0)


def chain(angles):
    """Solve centre positions from coincident end pivots, not parallel offsets."""
    point = np.zeros(2)
    centers = []
    for a in angles:
        step = 8*np.array([cos(a),-sin(a)])
        centers.append(point+step)
        point = point+2*step
    return np.array(centers)-centers[len(angles)//2]


def roof(h):
    for s in (-1,1):
        for i in range(14):
            a,b = sorted([s*i*.25,s*(i+1)*.25])
            for j in range(30):
                z = j*.2-3
                m = block(a,b,h,h+.08,z,z+.2)
                m.vertices[:,1] += (3.5-abs(m.vertices[:,0]))*.8
                yield 'shake' if (i+3*j)%5 else 'heart',m
        for z in range(-3,4):
            yield 'rafter',timber([0,h+2.69,z],[s*3.5,h-.11,z],.09)


def bunkhouse():
    for s in (-1,1):
        for i in range(13):
            y = 1.18+.24*i
            yield 'cedar',block(s*2.65-.13,s*2.65+.13,y,y+.238,-2.75,2.75)
            runs = [(-2.86,-.65),(.65,2.86)] if s>0 and i<10 else [(-2.86,2.86)]
            for a,b in runs:
                yield 'pine',block(a,b,y,y+.238,s*2.4-.13,s*2.4+.13)
        for h in (1.6,2.8):
            for j in range(5):
                a = s*1.84+j*.24-.6
                yield 'bunk',block(a,a+.238,h,h+.1,-2.25,2.25)
        for z in (-2,2):
            yield 'post',block(s*1.84-.11,s*1.84+.11,1.18,2.8,z-.12,z+.12)
            if s>0:
                yield 'tie',block(-2.92,2.92,4.3,4.55,z-.1,z+.1)
    yield from roof(4.02)


def raft(house):
    for j in range(-12,13):
        yield 'pine',trimesh.creation.cylinder(.19,segment=[[-6.1,.18,.38*j],[6.1,.18,.38*j]],sections=12)
    for x in (-5.9,-4,-2,0,2,4,5.9):
        yield 'binder',block(x-.2,x+.2,.37,.67,-4.8,4.8)
    for j in range(-15,16):
        yield 'stringer',block(-6.1,6.1,.67,1.02,j*.3-.115,j*.3+.115)
    for j in range(60):
        yield 'board',block(-6.1,6.1,1.02,1.18,j*.16-4.8,(j+1)*.16-4.8)
    if house:
        yield from bunkhouse()
    else:
        for j in range(6):
            for k in range(24-j):
                z = (k-(23-j)/2)*.32
                y = 1.34+j*.16*3**.5
                yield 'cargo',trimesh.creation.cylinder(.16,segment=[[-5,y,z],[5,y,z]],sections=12)
    for s in (-1,1):
        for x in (-4,4):
            yield 'stake',block(x-.12,x+.12,1.18,3,s*4-.12,s*4+.12)


def boom():
    for x in range(-50,51,10):
        for j in range(9):
            y = -.7+.44*j
            for s in (-1,1):
                yield 'crib',block(x-2,x+2,y,y+.22,1.5*s-.15,1.5*s+.15)
                yield 'crib',block(x+1.5*s-.15,x+1.5*s+.15,y+.22,y+.44,-2,2)
        for s in (-1,1):
            yield 'walk',block(x-5,x+5,3.26,3.56,s*1.5-.16,s*1.5+.16)
        for i in range(40):
            a = x-5+.25*i
            yield 'board',block(a,a+.245,3.56,3.71,-2,2)
        if x%20==0:
            for s in (-1,1):
                for t in (-1,1):
                    yield 'post',block(x+1.6*s-.15,x+1.6*s+.15,3.71,9,1.6*t-.15,1.6*t+.15)
                yield 'tie',block(x-2.5,x+2.5,8.75,9,1.6*s-.15,1.6*s+.15)
                yield 'brace',timber([x-1.6,3.71,1.6*s],[x+1.6,8.8,1.6*s],.11)
            yield from place(roof(8.33),x,0)


def members():
    yield 'river',block(-59,59,-1,0,-32,32)
    for z in (-27,27):
        yield from place(boom(),0,z)
    for lane in (-1,0,1):
        angles = np.array([-.19,-.12,.18,0,-.17,.12,.19])*(-1 if lane else 1)
        for i,((x,z),a) in enumerate(zip(chain(angles),angles)):
            for role,m in raft(i%2==1):
                yield role,m.apply_transform(spin(a)).apply_translation([x,0,z+16*lane])
            if i<6:
                for role,m in hinge(angles[i+1]-a):
                    yield role,m.apply_transform(spin(a)).apply_translation([x+8*cos(a),0,z+16*lane-8*sin(a)])
