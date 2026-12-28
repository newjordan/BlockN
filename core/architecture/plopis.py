"""Plopiș-inspired hill monastery. Interpretive drop-in squinches, metres Y up."""
from math import pi, sqrt
import trimesh
from .barsana import spire
from .garan import place, slope
from .kigumi import block
from .woolhall import brace, cut_stock


D = 6*sqrt(2)


def crown():
    """Mitred square with four diagonal bridges; tails widen toward both outer faces."""
    for turn in range(4):
        rail = cut_stock([-6,-3,-2,2,3,6],[28,28.4,29],[5.6,6.4],
                         lambda i,j,k: not j or i not in (1,3))
        for v in rail.vertices:
            x,_,z = v
            width = .32 if z<6 else .53
            a = z if abs(x)==6 else D-z+(-width if abs(x)==2 else width)
            v[0] = a if x>0 else -a
        beam = cut_stock([-1,1],[28.4,29],range(4),lambda *_: True)
        for v in beam.vertices:
            u,_,k = v
            a = 6.4 if k in (0,3) else 5.6
            b = D-a+u*(.53 if a>6 else .32)
            v[0],v[2] = (a,b) if k<2 else (b,a)
        yield from place([('socket',rail),('squinch',beam)],0,0,turn)


def face():
    for x in range(-6,6,2):
        yield 'oak',block(x-.26,x+.26,0,28,5.74,6.26)
        for y in (7,14,21,28):
            yield 'lintel',block(x,x+2,y-.42,y,5.74,6.26)
            for s in (-1,1):
                yield 'knee',brace(x+1-s,y-2,6,s,1.58)
            if y==7 and abs(x+1)<=1:
                continue
            for i in range(8):
                a = x+.26+i*.185
                h = 1.25 if y==28 else (4.5 if i in (3,4) else 6.58)
                yield 'stave',block(a,a+.18,y-7,y-7+h,5.9,6.1)
    for y in (7,14,21):
        for j in range(10):
            for i in range(44):
                m = block(i/22-1,(i+1)/22-1,0,.1+.015*(j%2),6+j*.22,6.22+j*.22)
                x,h,z = m.vertices.T
                x *= z
                h += y+.95-.75*(z-6)
                yield 'ash' if (i+j)%3 else 'slate',m


def belfry():
    for turn in range(4):
        yield from place(face(),0,0,turn)
    for y in (0,7,14,21):
        for i in range(40):
            yield 'board',block(-5.74,5.74,y,y+.18,-5.74+i*.287,-5.74+(i+1)*.287)
        for x in range(-5,6,2):
            yield 'joist',block(x-.16,x+.16,y-.42,y,-5.74,5.74)
    for z in (-2.5,2.5):
        yield 'yoke',block(-6,6,26.3,26.9,z-.3,z+.3)
        for x in (-2.5,2.5):
            profile = [(1.65,0),(1.65,.18),(1.28,.6),(.92,2.4),(.5,2.7),
                       (0,2.7),(0,2.5),(.42,2.5),(.74,2.3),(1.1,.5),(1.5,0),(1.65,0)]
            bell = trimesh.creation.revolve(profile,sections=40)
            bell.apply_transform(trimesh.transformations.rotation_matrix(-pi/2,[1,0,0]))
            yield 'bronze',bell.apply_translation((x,23,z))
            yield 'clapper',block(x-.13,x+.13,22.5,26.3,z-.13,z+.13)
    yield from crown()
    for x in (-5.8,5.8):
        for z in (-5.8,5.8):
            yield from place(spire(29,13,1.26,28,4,0),x,z)
    for j in range(8):
        rot = trimesh.transformations.rotation_matrix(j*pi/4,[0,1,0])
        for i in range(32):
            m = block(-.105,.105,i/32,(i+1)/32,-.22,0)
            _,v,w = m.vertices.T
            w += 6.15*(.035+.965*(1-v)**1.42)
            v[:] = 29+33*v
            yield "rib",m.apply_transform(rot)
    yield "summer",block(-.24,.24,27.5,28,-5.74,5.74)
    yield "hub",block(-.2,.2,28,29,-.2,.2)
    yield from spire(29,33,6.15,78,12,0)


def walk():
    for z in range(-18,19,3):
        for x in (-2,2):
            yield 'oak',block(x-.16,x+.16,0,4,z-.16,z+.16)
            yield 'knee',brace(x,2.5,z,-x*.55,1.5)
        yield 'tie',block(-2.6,2.6,4,4.4,z-.18,z+.18)
        yield 'king',block(-.13,.13,4.4,8.1,z-.13,z+.13)
        for a in (-3,0):
            yield slope('spar',a,a+3,z-.12,z+.12,lambda x,z: 8.1-1.4*abs(x),.24)
    for j in range(108):
        z = j/3-18
        yield 'board',block(-2,2,0,.18,z,z+1/3)
        for i in range(-12,12):
            yield slope('ash' if (j+i)%3 else 'bark',i/4,(i+1)/4,z,z+1/3,
                        lambda x,z: 8.34-1.4*abs(x),.1+.02*(i%2))


def members():
    for i in range(12):
        w = 24+i*.53
        yield 'hill',block(-w,w,-i*.6-.6,-i*.6,-w,w)
        for j in range(3):
            n = 3*i+j
            yield 'tread',block(-3,3,-7.4,-n*.2,-24-.36*(n+1),-24-.36*n)
    for x in (-21,21):
        yield from place(walk(),x,0)
    yield from place(walk(),0,21,1)
    yield from belfry()
