"""Nagoya-inspired palace bailey: a five-turn stair threaded on a faceted pin."""
from math import pi
import numpy as np
import trimesh
from . import tenshukaku as dai, honmaru
from .garan import place
from .kigumi import block
from core.architectural_geometry import extrude_profile


def winder():
    """One solid plank: twenty-sided hub and integral fan, no seam at root."""
    a = np.arange(20)*pi/10
    rays = np.column_stack((np.sin(a), -np.cos(a)))
    plan = np.vstack((.16*rays, .43*rays, 1.47*rays[:2]))
    vertices = [(x,y,z) for y in (0,.2) for x,z in plan]
    faces = []
    def quad(i,j,k,l):
        faces.extend([(i,j,k),(i,k,l)])
    def cap(i,j,k,l):
        quad(i,j,k,l)
        quad(l+42,k+42,j+42,i+42)
    def edge(i,j):
        quad(j,i,i+42,j+42)
    for i in range(20):
        j = (i+1)%20
        cap(i,i+20,j+20,j)
        edge(j,i)
        if i:
            edge(i+20,j+20)
    cap(20,40,41,21)
    edge(20,40)
    edge(40,41)
    edge(41,21)
    return trimesh.Trimesh(vertices,faces,process=False)


def stair():
    pin = trimesh.creation.cylinder(.16,21,sections=20)
    pin.apply_transform(trimesh.transformations.rotation_matrix(pi/2,[1,0,0]))
    yield 'spindle',pin.apply_translation([0,13.5,0])
    for i in range(100):
        turn = trimesh.transformations.rotation_matrix(-i*pi/10,[0,1,0])
        yield 'fan',winder().apply_transform(turn).apply_translation([0,3+.2*i,0])
    for y in range(7,24,4):
        for s in (-1,1):
            yield 'landing',block(-1.5,1.5,y-.12,y,min(s*1.47,s*2.4),max(s*1.47,s*2.4))
            yield 'rim',block(-1.5,1.5,y-.4,y-.12,s*1.6-.1,s*1.6+.1)
            # Meet three outer chords on each side of the stair entrance.
            for i in range(3):
                angles = np.array([i,i+1])*pi/10
                ends = zip(s*1.47*np.sin(angles),-1.47*np.cos(angles))
                yield "fillet",dai.hull([(x,h,z) for x,d in ends for h in (y-.12,y) for z in (-1.47,d)])


def gallery():
    for z in np.arange(-5,6):
        yield 'spearbeam',block(10.2,13.45,6.64,6.88,z-.11,z+.11)
        yield 'stanchion',block(13.2,13.4,7,9.52,z-.09,z+.09)
    for i in range(16):
        yield 'walk',block(10.2+.2*i,10.4+.2*i,6.88,7,-5.2,5.2)
    for s in (-1,1):
        yield 'return',block(10.08,13.2,7,8.1,s*5-.08,s*5+.08)
    yield 'parapet',block(13.4,13.55,7,8.1,-5.2,5.2)
    yield 'plate',block(13.15,13.45,9.52,9.74,-5.2,5.2)
    for i in range(48):
        roof = block(10.08,13.92,9.74,9.91,-5.52+.23*i,-5.29+.23*i)
        roof.vertices[:,1] += .19*(13.45-roof.vertices[:,0])
        yield 'visor',roof
    for z in np.arange(-4.5,5):
        yield 'shaft',block(13.06,15.76,8.1,8.18,z-.04,z+.04)
        yield 'blade',dai.hull([(15.76,y,z+d) for y in (8.05,8.23) for d in (-.04,.04)]+[(16.42,8.14,z)])


def fish():
    body = [(-.65,0),(.53,0),(.83,.52),(.65,.88),(.21,.94),(-.25,1.65),
            (-.12,2.56),(-.56,2.2),(-1.17,2.43),(-.72,1.68),(-.87,.85)]
    yield 'gold',extrude_profile(body,.59).apply_translation([0,31.3,0])
    for s in (-1,1):
        yield 'eye',block(.29,.46,31.87,32.04,s*.32-.025,s*.32+.025)
        for i in range(6):
            fin = extrude_profile([(-.62,0),(-.1,.13),(-.66,.26),(-.9,.15)],.07)
            yield 'scale',fin.apply_translation([0,31.56+.2*i,s*.33])


def members():
    yield 'court',block(-46,46,-.45,0,-20,48)
    yield from place(honmaru.members(),0,30)
    for role,m in dai.members():
        if role in ('tread','string','landing','shachi'):
            continue
        if role in ('renji','sill','plaster') and m.bounds[0,1]<11:
            continue
        if role=='ishi' and abs(m.centroid[0])>10 and abs(m.centroid[2])<7:
            m.vertices[:,1] = np.minimum(m.vertices[:,1],6.64)
        yield role,m
    yield from dai.walls(10,8,7,0,(1,3))
    yield from stair()
    for turn in (0,2):
        yield from place(gallery(),0,0,turn)
        yield from place(fish(),4 if not turn else -4,0,turn)
