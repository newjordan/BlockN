"""Elmina-inspired canoe works: five inclined slipways. Speculative, Y up, metres."""
import numpy as np
import trimesh
from .garan import place, slope
from .kigumi import block, solid, _U, _V, _W
from .mekong import strip


PITCH = .185
TILT = trimesh.transformations.rotation_matrix(PITCH,[1,0,0])


def socket(left, right, top):
    # Annular section swept across X between two (possibly battered) planes.
    yz = np.array([[0,-.5],[top,-.5],[top,.5],[0,.5],
                   [.11,-.1],[.28,-.1],[.28,.1],[.11,.1]])
    vertices = [[f(y),y,z] for f in (left,right) for y,z in yz]
    faces = []
    for i in range(4):
        j = (i+1)%4
        for a,b,c,d in [(i,j,j+4,i+4),(i+8,i+12,j+12,j+8),
                        (i,i+8,j+8,j),(i+4,j+4,j+12,i+12)]:
            faces.extend([(a,b,c),(a,c,d)])
    return trimesh.Trimesh(vertices,np.array(faces)[:,::-1],process=False)


def chock():
    """Drop the transverse drift only after sliding the flared foot along Z."""
    a = lambda y: .42-.35*y
    b = lambda y: -a(y)
    yield 'jaw',socket(lambda y:-.72,b,.4)
    yield 'foot',socket(b,a,.4)
    yield 'jaw',socket(a,lambda y:.72,.4)
    yield 'drift',block(-.99,.99,.11,.28,-.1,.1)
    yield 'pad',block(-.72,.72,.4,.48,-.5,.5)
    m = block(-.72,.72,.48,1,-.5,.5)
    hi = m.vertices[:,1]>.5
    m.vertices[hi,1] = .6+.85*(.75+m.vertices[hi,0])
    yield 'wedge',m


def cradle():
    yield 'beam',block(-2.85,2.85,-.42,0,-.55,.55)
    for s in (-1,1):
        yield from place(chock(),1.35*s,0,0 if s>0 else 2)


def canoe():
    for i in range(64):
        z = -12+.375*(i+_W)
        end = np.maximum(0,(abs(z)-8)/4)
        scale = 1-.96*end**2
        keel = .6+1.65*end**2
        yield 'keel',strip(np.c_[.6*(2*_U-1)*scale,keel+.13*_V,z])
        for s in (-1,1):
            for j in range(16):
                t = (j+_U)/16
                x = (.6+1.9*t)*scale
                y = keel+1.615*t+.8*np.maximum(0,t-.75)
                role = {15:'gold',14:'red',13:'green',8:'ivory',7:'blue'}.get(j,'board')
                yield role,strip(np.c_[x,y+.13*_V,z]).apply_scale([s,1,1])
    for i in range(-10,11):
        e = max(0,(abs(i)-8)/4)
        w,h = 1-.96*e**2,.73+1.65*e**2
        yield 'floor',block(-.6*w,.6*w,h,h+.14,i-.08,i+.08)
        for s in (-1,1):
            for a,b,rise in [(0,.75,0),(.75,1,.8)]:
                t = a+(b-a)*_U
                yield 'rib',solid(np.c_[w*(.6+1.9*t),h+1.615*t+rise*(t-.75)+.14*_V,i-.08+.16*_W]).apply_scale([s,1,1])
        if not i%3:
            yield 'thwart',block(-2.5*w,2.5*w,h+1.955,h+2.08,i-.21,i+.21)
    for s in (-1,1):
        yield 'red',block(-.1,.1,2.25,5,12*s-.09,12*s+.09)


def slip(offset):
    for s in (-1,1):
        yield 'way',block(1.9*s-.22,1.9*s+.22,-.86,-.42,-24,24)
        for i in range(240):
            yield 'board',block(4*s-1,4*s+1,-.86,-.73,i*.2-24,i*.2-23.81)
    for i in range(-23,24):
        yield 'sleeper',block(-5,5,-1.13,-.86,i-.14,i+.14)
    for i in range(-6,7,3):
        yield from place(cradle(),0,offset+i)
    yield from place(canoe(),0,offset)


def loft():
    for z in range(-24,-7,4):
        yield 'tie',block(-5.45,5.45,7,7.4,z-.16,z+.16)
        yield 'king',block(-.15,.15,7.4,11.25,z-.16,z+.16)
        for s in (-1,1):
            yield 'post',block(5.23*s-.2,5.23*s+.2,-7,7,z-.2,z+.2)
    for s in (-1,1):
        def roof(x,z):
            return 11.5-.78*abs(x)
        for j in range(20):
            a,b = sorted((s*j*.273,s*(j+1)*.273))
            for i in range(60):
                yield slope('palm',a,b,i*.3-25,i*.3-24.7,roof,.13)
        for i in range(37):
            yield slope('rafter',min(0,s*5.46),max(0,s*5.46),i*.5-25,i*.5-24.88,lambda x,z:roof(x,z)-.25,.25)
    yield 'ridge',block(-.17,.17,11.63,11.93,-25,-7)


def members():
    yield 'sea',block(-32,32,-7,-5.8,-27,29)
    for j in range(-2,3):
        x = 11*j
        for role,m in slip(10-5*abs(j)):
            yield role,m.apply_transform(TILT).apply_translation([x,0,0])
        for i in range(-23,24,2):
            _,y,z,_ = TILT@[0,-1.13,i,1]
            for s in (-1,1):
                yield 'pile',block(x+s*3-.19,x+s*3+.19,-6,y,z-.15,z+.15)
        for role,m in loft():
            yield role,m.apply_translation([x,1,0])
