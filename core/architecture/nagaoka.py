"""Nagaoka-inspired hanabi theatre. Five fans facing a river basin; metres Y up.
Sliding X stools shown deployed, without actuators or locking chocks.
"""
from math import sin, cos, pi
import numpy as np
import trimesh
from .akita import rod
from .kigumi import block, wedged_bent, tokyo


def stool(angle):
    """Opposed bored blades on a common kashi pin with two retaining collars."""
    if not .18 <= angle <= 1.2:
        raise ValueError('outside slide travel')
    h = 1.75*sin(angle)+.17*cos(angle)
    for side in (-1,1):
        m = trimesh.creation.annulus(.081,1,.22,sections=24)
        xy = m.vertices[:,:2]
        outer = np.linalg.norm(xy,axis=1)>.5
        uv = xy[outer]
        xy[outer] = uv/abs(uv).max(axis=1)[:,None]*[1.75,.17]
        m.apply_transform(trimesh.transformations.rotation_matrix(side*angle,[0,0,1]))
        yield 'blade',m.apply_translation([0,h,side*.112])
    pin = trimesh.creation.cylinder(.08,.7,sections=24)
    yield 'pin',pin.apply_translation([0,h,0])
    for side in (-1,1):
        ring = trimesh.creation.annulus(.08,.143,.08,sections=24)
        yield 'collar',ring.apply_translation([0,h,.264*side])
    yield 'slide',block(-1.9,1.9,2*h,2*h+.22,-.32,.32)


def row(j, opening):
    z = 38+3*j
    base = 2+j*.86
    pitch = .11*z
    angle = .18+opening*(.15+.085*j)
    floor = base+.22+3.5*sin(angle)+.34*cos(angle)
    for dz in (-.85,.85):
        for i in (-1,1):
            x = i*pitch
            for r,m in wedged_bent(pitch*.5,z+dz,0,base-.42):
                yield r,m.apply_translation([x,0,0])
            for side in (-1,1):
                a = x+side*pitch*.5
                yield 'ishi',block(a-.45,a+.45,-.55,0,z+dz-.45,z+dz+.45)
                for role,m in stool(angle):
                    yield role,m.apply_translation([a,base,z+dz])
        yield 'sill',block(-2*pitch,2*pitch,base-.42,base,z+dz-.36,z+dz+.36)
    for i in range(18):
        b = block(-.235,.235,floor,floor+.16,z-1.5+i/6,z-1.5+(i+1)/6)
        b.vertices[:,0] *= b.vertices[:,2]
        yield 'board',b
    for dz in (-.55,.72):
        for x in range(-int(.21*z),int(.21*z)+1,2):
            yield 'foot',block(x-.12,x+.12,floor+.16,floor+.52,z+dz-.15,z+dz+.15)
        yield 'bench',block(-.22*z,.22*z,floor+.52,floor+.65,z+dz-.22,z+dz+.22)


def canopy(height):
    """Pleated fan roof: radial seams over five bracketed transverse trusses."""
    def crown(u,z):
        return height+3+5*(1-abs(u))**2+2*abs(u)**8+3*((z-57)/10)**2+abs(4*u-round(4*u))*2

    def sheet(u,v,z,w,y,t):
        b = block(u,v,y,y+t,z,w)
        for p in b.vertices:
            p[1] += crown(p[0],p[2])
            p[0] *= .25*p[2]
        return b

    for z in range(49,66,4):
        a = .243*z
        yield from wedged_bent(a,z,0,height)
        for s in (-1,1):
            yield 'ishi',block(s*a-.48,s*a+.48,-.55,0,z-.48,z+.48)
            yield from tokyo(s*a,height,z,s)
            yield 'brace',rod((s*a,height-5,z),(s*(a-4),height+1.28,z),.22)
        yield 'beam',block(-.25*z,.25*z,height+1.28,height+1.8,z-.24,z+.24)
        for i in range(-8,9):
            x = i*z/32
            yield 'king',block(x-.12,x+.12,height+1.8,crown(i/8,z)-.48,z-.13,z+.13)
        for i in range(-8,8):
            yield 'rib',sheet(i/8,(i+1)/8,z-.18,z+.18,-.48,.3)
    for i in range(-48,48):
        u = i/48
        for j in range(60):
            z = 47+j/3
            yield 'kawara' if i//6%2 else 'indigo',sheet(u,u+1/48,z,z+1/3,0,.12)
            if not i%3:
                yield 'rafter',sheet(u,u+.008,z,z+1/3,-.18,.18)
            if j in (0,59):
                yield 'fascia',sheet(u,u+1/48,z,z+1/3,-.42,.42)
        if not i%4:
            y = crown(u,47)-.42
            yield 'cord',rod((u*11.75,y,47),(u*11.75,y-1,47),.035)
            yield 'lamp',rod((u*11.75,y-1,47),(u*11.75,y-2.1,47),.34)


def members(opening=1.):
    if not 0<=opening<=1:
        raise ValueError('opening')
    for wing in range(-2,3):
        rot = trimesh.transformations.rotation_matrix(wing*pi/6,[0,1,0])
        for j in range(10):
            for role,m in row(j,opening):
                yield role,m.apply_transform(rot)
        for role,m in canopy(24-3*abs(wing)):
            yield role,m.apply_transform(rot)
