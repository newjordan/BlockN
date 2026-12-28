"""Kōyasan-inspired lantern court and memorial crossing. Metres, Y up."""
import numpy as np
import trimesh
from . import hakama_shoro, kondo
from .garan import place
from .kasuga import lantern
from .kigumi import block


def crown():
    """Drop a tapered closure between the two springing halves, then pin across X."""
    for s in (-1,1):
        m = block(-.26,.26,2,2.8,*sorted((s*.25,s*1)))
        inner = abs(m.vertices[:,2])<.5
        m.vertices[inner,2] += s*.25*(m.vertices[inner,1]-2)
        yield 'jaw',m
    # Split around the transverse mortise, keeping the batter continuous.
    for a,b in [(2,2.29),(2.29,2.51),(2.51,2.8)]:
        for c,d in ([(-1,-.11),(.11,1)] if a==2.29 else [(-1,1)]):
            m = block(-.26,.26,a,b,c,d)
            outside = abs(m.vertices[:,2])>.5
            m.vertices[outside,2] *= .25+.25*(m.vertices[outside,1]-2)
            yield 'wedge',m
    yield 'pin',block(-.49,.49,2.29,2.51,-.11,.11)


def bridge():
    # Piecewise linear camber shared by the ribs, cross sleepers and surfacing.
    levels = [2.8-3.2*max(0,i*i-1)/143 for i in range(13)]

    def curved(role,x,w,y,h,a,b):
        m = block(x-w/2,x+w/2,y,y+h,a,b)
        m.vertices[:,1] += np.interp(abs(m.vertices[:,2]),range(13),levels)
        return role,m

    for x in range(-2,3):
        yield from place(crown(),x*1.2,0)
        for z in range(-12,12):
            if z not in (-1,0):
                yield curved('arch',x*1.2,.52,-.8,.8,z,z+1)
    for z in range(-12,12):
        for j in range(4):
            a = z+j*.25
            yield curved('sleeper',0,6,0,.26,a+.04,a+.21)
            yield curved('deck',0,6,.26,.14,a,a+.25)
        for x in (-2.8,2.8):
            yield curved('rail',x,.18,1.48,.16,z,z+1)
            yield curved('rail',x,.1,.81,.09,z,z+1)
            for j in range(4):
                a = z+j*.25+.125
                for y,h in [(.4,.41),(.9,.58)]:
                    yield curved('baluster',x,.11 if j else .18,y,h,a-.05,a+.05)
    for s in (-1,1):
        yield 'abutment',block(-4,4,-4,0,*sorted((s*12,s*13)))
    yield 'water',block(-38,38,-4,-2.6,-12,12)


def lamps():
    for x in (-8,-4,4,8):
        for z in (-6,6):
            yield 'hanger',block(x-.12,x+.12,3.7,14.6,z-.12,z+.12)
        for i in range(4):
            h = 5+i*2.55
            yield 'rack',block(x-.16,x+.16,h-.23,h,-5.88,5.88)
            for j in range(10):
                for role,m in lantern():
                    yield role,m.apply_translation([x,h-3.21,(j-4.5)*1.1])


def memorial():
    yield 'ishi',block(-.49,.49,0,.25,-.49,.49)
    yield 'granite',block(-.36,.36,.25,.91,-.36,.36)
    sphere = trimesh.creation.icosphere(subdivisions=1,radius=.4)
    # Put two opposite triangular faces level for flat seating.
    sphere.apply_transform(trimesh.geometry.align_vectors(sphere.face_normals[0],[0,1,0]))
    r = sphere.bounds[1,1]
    yield 'ishi',sphere.apply_translation([0,.91+r,0])
    y = .91+2*r
    for w,t,h in [(.49,.16,.36),(.19,.27,.19),(.27,.07,.32)]:
        m = block(-w,w,y,y+h,-w,w)
        m.vertices[m.vertices[:,1]>y,::2] *= t/w
        yield 'granite',m
        y += h


def members():
    yield from bridge()
    yield from place(kondo.members(),0,37)
    yield from place(lamps(),0,37)
    for s in (-1,1):
        yield from place(hakama_shoro.members(),s*22,20,scale=.55)
        for i in range(6):
            for j in range(12):
                yield from place(memorial(),s*(5+2*i),-15-2*j,scale=.55+.15*((i+3*j)%4))
        for j in range(9):
            x,z = s*(18+j%2),-15-3*j
            yield 'trunk',block(x-.36,x+.36,0,10,z-.36,z+.36)
            for k in range(4):
                cone = trimesh.creation.cone(radius=2.4-.36*k,height=5,sections=10)
                cone.apply_transform(trimesh.transformations.rotation_matrix(-np.pi/2,[1,0,0]))
                yield 'pine',cone.apply_translation([x,5+2*k+j%3,z])
    for a,b in [(-41,-13),(13,55)]:
        yield 'earth',block(-35,35,-4,-.12,a,b)
        yield 'moss',block(-35,35,-.12,0,a,b)
        for z in range(a,min(b,21)):
            for x in range(-3,3):
                yield 'ishi',block(x,x+1,0,.035,z,z+1)
