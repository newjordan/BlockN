"""Echizen-inspired kōzo mill: twin stamp halls flanking a stepped soaking court."""
from math import pi, tan
import numpy as np
import trimesh
from . import suisya, washi
from .garan import slope
from .kigumi import block


def stamp(angle):
    # Four cheeks leave an open through housing. The pestle shoulder seats below;
    # drive a sloping oak key along Z through the projecting tongue above.
    rot = trimesh.transformations.rotation_matrix(angle,[0,0,1],[1.8,4,0])
    def stock(role,a,b,c,d,e,f,grade=0):
        m = block(a,b,c,d,e,f)
        top = m.vertices[:,1]==d
        m.vertices[top,1] += grade*m.vertices[top,2]
        return role,m.apply_transform(rot)
    yield stock('helve',-1,4.46,3.88,4.12,-.14,.14)
    yield stock('nose',4.70,4.88,3.88,4.12,-.14,.14)
    for s in (-1,1):
        yield stock('jaw',4.46,4.70,3.88,4.12,*sorted((s*.08,s*.14)))
    yield stock('pestle',4.36,4.8,2,3.88,-.16,.16)
    yield stock('tongue',4.46,4.70,3.88,4.12,-.08,.08)
    for x in (4.46,4.63):
        yield stock('horn',x,x+.07,4.12,4.32,-.08,.08)
    cap = block(4.53,4.63,4.21,4.32,-.08,.08)
    low = cap.vertices[:,1]<4.3
    cap.vertices[low,1] += .1*cap.vertices[low,2]
    yield 'bridge',cap.apply_transform(rot)
    yield stock('kusabi',4.53,4.63,4.12,4.21,-.29,.29,.1)


def works(t):
    for role,m in washi.battery(t):
        if role not in ('helve','pestle'):
            yield role,m
    for i in range(10):
        for role,m in stamp(washi.lift(t+i*pi/5)):
            yield role,m.apply_translation([0,0,-7.75+1.25*i])
    yield 'water',block(-6,6,0,.72,-12.35,-9.5)
    for z in (-9,-5,-1,3,7,11,15):
        for x in (-4,2,8):
            if x!=2:
                yield 'mast',block(x-.24,x+.24,0,7.6,z-.24,z+.24)
            yield 'strut',block(x-.16,x+.16,8,12-.55*abs(x-2),z-.16,z+.16)
        yield 'tie',block(-5,9,7.6,8,z-.2,z+.2)
    for x in range(-4,9,2):
        y = 12-.55*abs(x-2)
        yield 'purlin',block(x-.14,x+.14,y,y+.24,-9.6,16.6)
    def roof(x,z):
        return 12.44-.55*abs(x-2)+.13*np.maximum(abs(z-3)-11,0)**2
    for j in range(108):
        z = -10.5+.25*j
        for s in (-1,1):
            yield slope('rafter',*sorted((2,2+s*8)),z+.06,z+.19,lambda x,z: roof(x,z)-.2,.2)
            for k in range(24):
                a = 2+s*k/3
                yield slope('kawara',*sorted((a,a+s/3)),z,z+.25,roof,.12)
        yield slope('ridge',1.8,2.2,z,z+.25,lambda x,z: roof(x,z)+.12,.46)
    # Slatted drying frames at the back of each stamp hall.
    for z in range(6,15,2):
        for x in (-2,2,6):
            for s in (-1,1):
                yield 'rack',block(x+1.5*s-.06,x+1.5*s+.06,0,5,z-.22,z+.22)
            for j in range(14):
                y = .32*(j+1)
                yield 'shelf',block(x-1.44,x+1.44,y,y+.08,z-.45,z+.45)
                for k in range(4):
                    a = x-1.4+.71*k
                    yield 'sheet',block(a,a+.67,y+.08,y+.1,z-.41,z+.41)


def vat():
    for j in range(48):
        t = j*pi/24
        stave = block(1.62,1.74,-1,1,0,2.2)
        stave.vertices[:,1] *= stave.vertices[:,0]*tan(pi/48)
        stave.apply_transform(trimesh.transformations.rotation_matrix(t,[0,0,1]))
        yield 'stave',stave.apply_transform(trimesh.transformations.rotation_matrix(-pi/2,[1,0,0]))
    for y in (.24,1.1,1.96):
        hoop = trimesh.creation.annulus(r_min=1.74,r_max=1.8,height=.12,sections=48)
        hoop.apply_transform(trimesh.transformations.rotation_matrix(pi/48,[0,0,1]))
        hoop.apply_transform(trimesh.transformations.rotation_matrix(-pi/2,[1,0,0]))
        yield 'hoop',hoop.apply_translation([0,y,0])
    for role,y,h in [('bottom',.08,.16),('water',.93,1.54)]:
        disk = trimesh.creation.cylinder(1.62,h,sections=48)
        disk.apply_transform(trimesh.transformations.rotation_matrix(pi/48,[0,0,1]))
        disk.vertices[:,:2] *= 1/np.cos(pi/48)
        disk.apply_transform(trimesh.transformations.rotation_matrix(-pi/2,[1,0,0]))
        yield role,disk.apply_translation([0,y,0])
    for j in range(-10,11):
        a = 1.45-.006*j*j
        yield 'kozo',suisya.shaft(.11*j,1.71,-a,a,.05)


def members(phase=0.):
    for s in (-1,1):
        yield 'ishi',block(19*s-8,19*s+8,-3,0,-14,18)
        for role,m in works(phase+s*pi/8):
            yield role,m.apply_translation([19*s-2,0,0])
    for j in range(6):
        z = -12+5*j
        for k in range(11):
            x = 2*k-11
            yield 'ishi',block(x,x+2,-3,j,z-2,z+2)
        for x in (-8,-4,0,4,8):
            for role,m in vat():
                yield role,m.apply_translation([x,j,z])
        for k in range(5):
            a = z+2+.2*k
            yield 'tread',block(-11,11,-3,j+.2*(k+1),a,a+.2)
