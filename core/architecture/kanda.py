"""Kanda-inspired fan dancers. Overscale parade study, metres Y up."""
from math import pi, sin, cos
import numpy as np
import trimesh
from .dashi import wheel
from .garan import place
from .hakama_shoro import rod
from .kigumi import block, solid, _U, _V, _W


def bored(left, right, half, z, depth):
    # Unwrap the four outer octants onto rectangular stock, retaining a true
    # regular 32-sided inner race; diagonal samples become the four corners.
    m = trimesh.creation.annulus(.164,1,height=depth,sections=32)
    v = m.vertices
    outer = np.linalg.norm(v[:,:2],axis=1)>.9
    xy = v[outer,:2]
    xy /= np.max(abs(xy),axis=1)[:,None]
    xy[:,0] = np.interp(xy[:,0],[-1,0,1],[left,0,right])
    xy[:,1] *= half
    v[outer,:2] = xy
    return m.apply_translation([0,0,z])


def shoulder(angle):
    for z in (-.44,.44):
        yield 'cheek',bored(-.95,.48,.51,z,.28)
    rotation = trimesh.transformations.rotation_matrix(angle,[0,0,1])
    yield 'rocker',bored(-.39,3,.34,0,.56).apply_transform(rotation)
    yield 'pivot',trimesh.creation.cylinder(.16,height=1.44,sections=32)
    yield 'button',trimesh.creation.cylinder(.29,height=.14,sections=32).apply_translation([0,0,.79])


def dancer(color,beat):
    yield "spine",block(-.55,.55,12.4,17,-.5,.5)
    yield "seat",block(-1.36,1.36,12.4,12.72,-1.36,1.36)
    yield "yoke",block(-1,1,16,17,-.58,.58)
    for s in (-1,1):
        yield 'boot',block(.77*s-.44,.77*s+.44,11,12.4,-.71,.71)
        angle = .29+s*beat
        for role,m in shoulder(angle):
            if s<0:
                m.apply_scale([-1,1,1])
            yield role,m.apply_translation([s*1.95,16.5,0])
        x,y = s*(1.95+2.85*cos(angle)),16.5+2.85*sin(angle)
        yield 'hand',rod([x,y,-.39],[x,y,.39],.36)
        for j in range(40):
            a = (j+_U-20)*.052+.35*s
            for name,r,t in [('gilt',0.12,1.24),(color,1.24,2.68),('gilt',2.68,2.83)]:
                d = r+(t-r)*_V
                yield name,solid(np.column_stack((x+d*np.sin(a),y+d*np.cos(a),.39+.09*_W)))
            a0 = (j-20)*.052+.35*s
            yield 'rib',rod([x,y,.39],[x+2.8*sin(a0),y+2.8*cos(a0),.39],.023)
    for j in range(64):
        a = (j+_U)*pi/32
        d = 1.94-.94*_V+.1*_W
        yield 'gilt' if j%8==0 else color,solid(np.column_stack((d*np.sin(a),12+5*_V,d*np.cos(a))))
    yield 'gilt',rod([0,14,0],[0,14.6,0],1.68)
    yield 'mask',trimesh.creation.icosphere(subdivisions=2,radius=1.17).apply_translation([0,17.95,0])
    for x in (-.4,.4):
        yield 'iron',block(x-.18,x+.18,18,18.15,.96,1.14)
    yield 'iron',rod([0,18.7,0],[0,19.12,0],1.43)
    yield 'gilt',rod([0,19.12,0],[0,19.34,0],.93)
    yield 'iron',trimesh.creation.cone(.91,2.1,sections=24).apply_transform(
        trimesh.transformations.rotation_matrix(-pi/2,[1,0,0])).apply_translation([0,19.34,0])


def balcony(radius,y,color):
    for i in range(40):
        z = radius*(i/20-1)
        yield 'board',block(-radius,radius,y-.2,y,z,z+radius/20)
    for turn in range(4):
        def front():
            for h in (.1,1.36):
                yield 'rail',block(-radius,radius,y+h,y+h+.16,radius-.34,radius-.14)
            for i in range(16):
                x = radius*((i+.5)/8-1)
                yield 'stile',block(x-.05,x+.05,y,y+1.6,radius-.33,radius-.15)
                z = radius+.18
                yield 'hanger',block(x-.05,x+.05,y+1.4,y+1.5,radius-.14,z+.06)
                for j in range(9):
                    r = .12+.115*sin(pi*j/8)
                    a = [x,y+.32+.12*j,z]
                    yield 'iron' if j in (0,8) else color,trimesh.creation.cylinder(r,sections=8,segment=[a,[x,a[1]+.12,z]])
        yield from place(front(),0,0,turn)


def float_frame(color,beat):
    for z in (-3,3):
        yield 'axle',block(-4.36,4.36,1.78,2.22,z-.22,z+.22)
        for turn in (0,2):
            yield from place(wheel(),0,z,turn)
    for x in (-2.5,0,2.5):
        yield 'runner',block(x-.26,x+.26,2.22,2.8,-6,8)
    for level in range(3):
        y = 3+level*4
        radius = (3.4,5,4.1)[level]
        if level:
            for x in (-2.5,2.5):
                yield 'keta',block(x-.28,x+.28,y-1,y-.6,-radius,radius)
            for z in range(-4,5):
                yield 'tie',block(-radius,radius,y-.6,y-.2,z-.1,z+.1)
        yield from balcony(radius,y,color)
        if level<2:
            for x in (-2.5,2.5):
                for z in (-2.5,2.5):
                    yield 'pillar',block(x-.21,x+.21,y,y+3,z-.21,z+.21)
                    for h in (0,2.66):
                        yield 'gilt',block(x-.25,x+.25,y+h,y+h+.34,z-.25,z+.25)
            for turn in range(4):
                def screen():
                    for i in range(40):
                        x = (i-20)*.114
                        yield 'silk' if i%5 else color,block(x,x+.114,y,y+1.9,2.44,2.56)
                        yield 'lattice',block(x,x+.05,y+1.9,y+3,2.44,2.56)
                    yield 'rail',block(-2.29,2.29,y+3,y+3.34,2.37,2.63)
                yield from place(screen(),0,0,turn)
    yield from dancer(color,beat)


def members():
    for i,color in enumerate(('indigo','scarlet','jade')):
        yield from place(float_frame(color,(i-1)*.52),18*(i-1),-6*abs(i-1))
    for i in range(60):
        for j in range(26):
            yield 'ishi',block(i-30,i-29.01,-.25,0,j-14,j-13.01)
