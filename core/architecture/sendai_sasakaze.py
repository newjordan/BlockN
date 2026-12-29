"""Sendai Sasakaze — imaginary Tanabata wind theatre. Y up, metres."""
import numpy as np
import trimesh
from . import renritsu
from .hikone_kaidan import journal
from .kigumi import block

SITES = [(20+10*i,15-.85*abs(i),-41+.55*i*i) for i in range(-5,6)]
DROP = np.array([0.,-2.5,0.])
DYES = ('coral','aqua','violet','jade','saffron')


def square(v,r):
    v *= r/np.max(abs(v),axis=1)[:,None]
    return v


def rocker(r=.21):
    # Square central drive, turned journals, reduced square pegs for the keepers.
    profile = [(0,-4.69),(.11,-4.69),(.11,-4.38),(r,-4.38),(r,-3.78),(.26,-3.78)]
    shaft = trimesh.creation.revolve(profile+[(a,-b) for a,b in reversed(profile)],sections=48)
    shaft.vertices[:] = shaft.vertices[:,[2,0,1]]
    v = shaft.vertices[:,1:]
    for radius in (.11,.26):
        mask = np.isclose(np.linalg.norm(v,axis=1),radius)
        v[mask] = square(v[mask],radius)
    yield 'drive',shaft
    for s in (-1,1):
        for x,w,h,bore,role in [(4.52,.11,.34,.11,'keeper'),(3.4,.16,.45,.26,'hanger')]:
            m = journal(s*x-w,s*x+w,bore,h)
            v = m.vertices[:,1:]
            mask = np.isclose(np.linalg.norm(v,axis=1),bore)
            v[mask] = square(v[mask],bore)
            yield role,m


def seats(r=.21):
    for s in (-1,1):
        yield 'pillow',journal(s*4.08-.27,s*4.08+.27,r+.006,.49)


def star():
    # Fan-triangulated folded paper, separate front and back peaks.
    a = np.arange(10)*np.pi/5
    radius = np.tile([.435,.19],5)
    v = np.column_stack((radius*np.sin(a),radius*np.cos(a),np.zeros(10)))
    faces = [[10,i,(i+1)%10] for i in range(10)]+[[11,(i+1)%10,i] for i in range(10)]
    return trimesh.Trimesh(np.vstack((v,[0,0,-.145],[0,0,.145])),faces)


STAR = star()


def tier(i,k):
    if not k:
        yield from rocker()
        yield 'bamboo',block(-3.65,3.65,-.64,-.45,-.13,.13)
    for j in range(-3,4):
        x = j*1.03
        dye = DYES[(i+j+k)%5]
        yield 'reed',block(x-.055,x+.055,-2.5,-.64 if not k else 0,-.04,.04)
        for y in (-1.03,-2.18):
            yield 'node',block(x-.075,x+.075,y-.037,y+.037,-.065,-.04)
        yield 'gold',STAR.copy().apply_translation([x,-1.59,-.185])
        for b in (-1,1):
            u = x+.237*b
            yield dye,block(u-.137,u+.137,-2.5,-.64 if not k else 0,-.021,.021)
            yield 'paper',block(u-.137,u+.137,-2.33,-2.21,-.035,-.021)
            if k==2:
                for n in range(3):
                    t = u-.125+.09*n
                    yield dye,block(t,t+.07,-3.1-.22*(3-abs(j))-.09*n,-2.5,-.016,.016)


def moving():
    for i,p in enumerate(SITES):
        for k in range(3):
            for role,m in tier(i,k):
                yield role,m.apply_translation(p+k*DROP)


def members():
    yield from renritsu.members()
    yield 'street',block(-38,78,-.4,0,-49,-8)
    for p in SITES:
        x,h,z = p
        for role,m in seats():
            yield role,m.apply_translation(p)
        for s in (-1,1):
            u = x+s*4.08
            yield 'ishi',block(u-.68,u+.68,0,.64,z-1.6,z+1.6)
            yield 'vermilion',block(u-.27,u+.27,.64,h-.49,z-.49,z+.49)
            for y in (1,h-1.3,h-1.7):
                yield 'bronze',block(u-.3,u+.3,y,y+.16,z-.51,z+.51)
    yield from moving()
