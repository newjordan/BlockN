"""Ieud-inspired Maramureș bell walk. Invented flanged split journals, Y up."""
from math import pi
import numpy as np
import trimesh
from .barsana import spire
from .garan import place, slope
from .kigumi import block
from .mino import sleeve


def cheek(top):
    m = trimesh.creation.annulus(.245,.52,height=.6,angle=pi,sections=24)
    p = m.vertices[:,:2]
    outer = np.linalg.norm(p,axis=1)>.4
    p[outer] *= .52/np.abs(p[outer]).max(axis=1)[:,None]
    x,y,z = m.vertices.copy().T
    s = 1 if top else -1
    m.vertices[:] = np.column_stack((z,s*y,-s*x))
    trimesh.repair.fill_holes(m)
    return m


def peal(angle):
    if not abs(angle)<=pi/4:
        raise ValueError('swing outside gallery')
    turn = trimesh.transformations.rotation_matrix(angle,[1,0,0])

    def swing(m,x=0):
        return m.apply_transform(turn).apply_translation((x,0,0))

    yield 'stock',swing(block(-2.8,2.8,-.14,.14,-.14,.14))
    for x in (-2.2,2.2):
        yield 'bush',swing(sleeve(.62,.14,.24,True),x)
        for dx in (-.36,.36):
            yield 'flange',swing(sleeve(.1,.14,.34,True),x+dx)
        for top in (False,True):
            yield 'cap' if top else 'bed',cheek(top).apply_translation((x,0,0))
        yield 'stool',block(x-.3,x+.3,-4,-.52,-.52,.52)
    yield 'crown',swing(sleeve(.56,.14,.36,True,True))
    profile = [(0,-.52),(.46,-.52),(.68,-.74),(.91,-2.05),(1.25,-2.45),
               (1.25,-2.6),(1.06,-2.6),(.76,-2.12),(.54,-.82),(.39,-.67),
               (0,-.67),(0,-.52)]
    bell = trimesh.creation.revolve(profile[::-1],sections=48)
    bell.vertices[:] = bell.vertices[:,[0,2,1]]*[1,1,-1]
    yield 'bronze',swing(bell)
    yield 'neck',swing(block(-.2,.2,-.52,-.36,-.2,.2))
    yield 'tongue',swing(block(-.06,.06,-2.86,-.67,-.06,.06))
    yield 'gold',swing(trimesh.creation.icosphere(subdivisions=2,radius=.22).apply_translation([0,-2.86,0]))


def tower(h,angle):
    yield 'ishi',block(-4.6,4.6,-.8,0,-4.6,4.6)
    for side in range(4):
        def face():
            # Splay both coordinates of each corner; brace in the same ruled plane.
            def rake(m):
                x,y,z = m.vertices.T
                x *= 4-y/h
                z += y/h
                return m
            yield 'leg',rake(block(-1.08,-.92,0,h,-4.3,-3.7))
            for j in range(4,h,2):
                yield 'belt',rake(block(-1,1,j,j+.3,-4.5,-4.3))
                for i in range(-12,12):
                    yield 'screen',rake(block(i/12,i/12+.064,j,j+2,-4.29,-4.16))
            for s in (-1,1):
                m = block(-.04,.04,4,h,-4.15,-3.85)
                m.vertices[:,0] += s*.93*(2*(m.vertices[:,1]-4)/(h-4)-1)
                yield 'brace',rake(m)
            yield 'post',block(-3.24,-2.76,h+.24,h+6,-3.24,-2.76)
            yield 'tie',block(-3.4,3.4,h+6,h+6.4,-3.24,-2.76)
            for i in range(-14,15):
                yield 'rail',block(i*.18-.04,i*.18+.04,h+.24,h+1.44,-3.08,-2.92)
            yield 'belt',block(-2.76,2.76,h+1.44,h+1.6,-3.12,-2.88)
            for y in (h-1.5,h+5):
                for j in range(8):
                    for i in range(-14,14):
                        m = block(i/14,(i+1)/14,0,.13,-5+j/4,-5+(j+1)/4)
                        x,v,z = m.vertices.T
                        x *= -z
                        v += y+.7*(z+5)
                        yield 'ash' if j%2 else 'bark',m
        yield from place(face(),0,0,side)
    for i in range(-14,14):
        yield 'deck',block(-3.5,3.5,h,h+.24,i/4,(i+1)/4)
    for role,m in peal(angle):
        yield role,m.apply_translation((0,h+4.24,0))
    yield 'plate',block(-3.5,3.5,h+6.4,h+6.7,-3.5,3.5)
    yield from spire(h+6.7,h+8,3.1,48,7,0)


def members():
    for i in range(-3,4):
        yield from place(tower(20-4*abs(i),i*pi/13),11*i,0)
    for j in range(-152,152):
        yield 'board',block(j/4,(j+1)/4,0,.18,-2.5,2.5)
        for k in range(-6,6):
            yield from place([slope('walk',k/2,(k+1)/2,j/4,(j+1)/4,
                                    lambda x,z: 5.3-.7*abs(x),.12)],0,0,1)
    for x in range(-38,39,2):
        for z in (-2,2):
            yield 'pier',block(x-.14,x+.14,.18,3.45,z-.14,z+.14)
        yield 'tie',block(x-.14,x+.14,3.45,3.69,-2.2,2.2)
        for k in (-3,0):
            yield from place([slope('spar',k,k+3,x-.1,x+.1,lambda u,z: 5.16-.7*abs(u),.14)],0,0,1)
