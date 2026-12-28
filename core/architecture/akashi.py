"""Akashi moon court proposal. Five open observatories at latitude 35° N."""
from math import pi, cos, sin, tan
import numpy as np
import trimesh
from .garan import place
from .kigumi import block, solid, _U, _V, _W, sori, wedged_bent
from .kochi_yosakoi import sleeve

LAT = 35*pi/180
POLE = trimesh.transformations.rotation_matrix(LAT,[0,0,1])


def rotor(hour):
    """Three nested polygonal meridians. End grain lands on flats, not circular arcs."""
    moon = trimesh.creation.icosphere(subdivisions=3,radius=1.18)
    moon.vertices[:,0] = np.clip(moon.vertices[:,0],-1,1)
    yield 'moon',moon.convex_hull
    for j,name in enumerate(('lunar','solar','stellar')):
        phase = hour+j*pi/3
        for i in range(32):
            a = i*pi/16
            r = 3+j+.28*_U
            t = (2*_V-1)*r*tan(pi/32)
            y = r*sin(a)+t*cos(a)
            z = .46*(_W-.5)
            yield name,solid(np.column_stack((r*cos(a)-t*sin(a),y*cos(phase)-z*sin(phase),
                                              y*sin(phase)+z*cos(phase))))
    for s in (-1,1):
        for a,b in ((1,3),(3.28,4),(4.28,5),(5.28,8)):
            shaft = trimesh.creation.cylinder(radius=.2,sections=32,height=b-a)
            shaft.vertices[:] = shaft.vertices[:,[2,0,1]]+[s*(a+b)/2,0,0]
            yield 'journal' if b==8 else 'spindle',shaft.apply_transform(
                trimesh.transformations.rotation_matrix(hour,[1,0,0]))
        for x in (6.96,7.84):
            collar = sleeve(s*x-.09,s*x+.09,0,32)
            collar.vertices[:,1:] *= .2/.205
            yield 'collar',collar.apply_transform(
                trimesh.transformations.rotation_matrix(hour,[1,0,0]))


def mount(s):
    x = s*7.4
    yield 'cap',sleeve(x-.3,x+.3,0,16)
    yield 'bed',sleeve(x-.3,x+.3,16,16)
    # Plumb standards with heads bevelled to the polar bed, expressed in polar coordinates.
    for a,b in ((-.3,0),(0,.3)):
        p = block(x+a,x+b,-1,-.36,-.36,.36)
        for v in p.vertices:
            if v[1]==-1:
                length = 7+v[0]*sin(LAT)-.36*cos(LAT)
                v[:] = v[0]-length*sin(LAT),-.36-length*cos(LAT),v[2]
        yield 'standard',p


def observatory(h,hour):
    for stream in (rotor(hour), mount(-1), mount(1)):
        for role,m in stream:
            yield role,m.apply_transform(POLE).apply_translation([0,h+7,0])
    for k in range(4):
        def fence():
            for x in range(-7,8):
                yield 'baluster',block(x-.08,x+.08,h,h+1,-7.6,-7.4)
            yield 'rail',block(-7.4,7.4,h+1,h+1.2,-7.6,-7.4)
        yield from place(fence(),0,0,k)


def storey(h):
    for z in range(-7,8,2):
        yield from wedged_bent(7,z,h,h+7.4)
        yield 'keta',block(-8,8,h+7.4,h+7.8,z-.22,z+.22)
    for s in (-1,1):
        for x in (-5,-3,-1,1,3,5):
            yield 'hashira',block(x-.2,x+.2,h,h+7.4,s*7-.2,s*7+.2)
    for turn in range(4):
        def facade():
            for x in range(-6,7,2):
                if not x:
                    continue
                yield 'plaster',block(x-.8,x+.8,h,h+2,-7.1,-6.9)
                for i in range(7):
                    u = x-.65+i*.2
                    yield 'renji',block(u,u+.1,h+2,h+5,-7.08,-6.92)
                yield 'lintel',block(x-.8,x+.8,h+5,h+5.3,-7.15,-6.85)
        yield from place(facade(),0,0,turn)
    # Stair well between the central pair of ties. Alternate flights across the return landing.
    for i in range(40):
        x = i*.25-5
        yield 'tread',block(x,x+.25,h+.2*i,h+.2*(i+1),-.76,.76)
        if i:
            for z in (-.6,.6):
                yield 'string',block(x,x+.25,h+.2*max(0,i-2),h+.2*i,z-.1,z+.1)
    for j in range(64):
        x = j*.25-8
        for a,b in ([(-8,-.78),(.78,8)] if -5<=x<5 else [(-8,8)]):
            yield 'board',block(x,x+.25,h+7.8,h+8,a,b)
    yield from sori(11,11,3,2,h+5.84,rows=7)


def members():
    yield 'court',block(-43,43,-1,-.6,-43,43)
    for i,(x,z,n) in enumerate([(0,0,6),(-28,-28,3),(28,-28,4),(-28,28,4),(28,28,3)]):
        yield 'ishi',block(x-9,x+9,-.6,0,z-9,z+9)
        for j in range(n):
            yield from place(storey(8*j),x,z,2*(j%2))
        yield from place(observatory(8*n,i*pi/9),x,z)
