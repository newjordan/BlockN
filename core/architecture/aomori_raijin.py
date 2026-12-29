"""Raijin — imaginary Nebuta cavalcade. Metres Y up; gravity-return rockers."""
import numpy as np
import trimesh
from . import renritsu
from .aomori_nebuta import warrior
from .garan import place
from .gion_hashigo import eye
from .kigumi import block
from .nagoya_enso import rod
from .yamahoko import chassis

SITES = [(20+16*i,7.66,-31-2*abs(i)) for i in range(-4,5)]
ECC = .52


def drive(w=.18):
    yield 'arbor',block(-w,w,-w,w,-2,2)
    for s in (-1,1):
        z = s*1.3
        m = trimesh.creation.annulus(r_min=w,r_max=1,height=.42,sections=128)
        v = m.vertices[:,:2]
        rim = np.linalg.norm(v,axis=1)>.5
        v[~rim] *= w/abs(v[~rim]).max(axis=1)[:,None]
        v[rim,0] += ECC
        yield 'eccentric',m.apply_translation([0,0,z])
        yield 'trunnion',rod(0,2.36*s-.36,2.36*s+.36,.145)
        yield 'amber',rod(0,2.8*s-.08,2.8*s+.08,.25)


def bearing(z,r):
    m = eye(-z,.29,r,.36)
    m.vertices[:] = m.vertices[:,[2,1,0]]*[1,1,-1]
    return m


def cradle(i):
    for z in (-1.3,1.3):
        m = eye(-z,.25,.204,.36,3.64)
        m.vertices[:] = m.vertices[:,[2,1,0]]*[1,1,-1]
        yield 'shoe',m
    for j in range(14):
        x = -.32+.24*j
        yield 'board',block(x,x+.24,.36,.58,-1.66,1.66)
    yield 'socket',block(-.32,.32,.58,1.24,-.38,.38)
    for role,m in warrior(i%5-2):
        if role=='deck':
            break
        if role not in ('wheel','axle'):
            yield role,m.apply_scale(.62)


def groups(t):
    for i,p in enumerate(SITES):
        phase = (t/5+(i-4)/9)*2*np.pi
        x,y = 2.4+ECC*np.cos(phase),-1.36+ECC*np.sin(phase)
        # Common upper tangent to the cam and a .36 m circle at the pivot
        # (signed centre distance to the rotated sole equals one metre).
        tilt = np.arctan2(y,x)+np.arcsin(1.36/np.hypot(x,y))
        yield np.add(p,[2.4,-1.36,0]),phase,drive
        yield np.array(p),tilt,lambda i=i: cradle(i)


def moving():
    for p,a,parts in groups(np.array([0.])):
        turn = trimesh.transformations.rotation_matrix(a[0],[0,0,1])
        for role,m in parts():
            yield role,m.apply_transform(turn).apply_translation(p)


def members():
    yield from renritsu.members()
    yield 'street',block(-55,95,-.4,0,-48,-12)
    for x,h,z in SITES:
        yield from place(chassis(),x,z,scale=2)
        for j in range(32):
            u = x-4+.25*j
            yield 'deck',block(u,u+.25,4.16,4.44,z-4,z+4)
            for s in (-1,1):
                yield 'red' if j%4<2 else 'cream',block(u,u+.25,2,4.44,z+s*4-.07,z+s*4+.07)
        yield 'pin',rod(0,-2.8,2.8,.2).apply_translation([x,h,z])
        for s in (-1,1):
            for u,y,r in [(x,h,.2),(x+2.4,h-1.36,.149)]:
                v = z+s*2.36
                yield 'pillow',bearing(s*2.36,r).apply_translation([u,y,z])
                yield 'pier',block(u-.36,u+.36,4.44,y-.36,v-.29,v+.29)
    yield from moving()
