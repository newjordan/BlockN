"""Bârsana festival quadrangle: four paired ringing lofts, metres, Y up."""
from math import pi, sqrt
import numpy as np
import trimesh
from .barsana import spire, arcade
from .garan import place
from .kigumi import block
from .woolhall import cut_stock, brace


SIDES = (-1,1)


def bearing():
    """Octagonal split socket. Slide opposed feathers through both horns over lid."""
    x = [-.6,-.24,0,.24,.6]
    z = [-.4,-.16,.16,.4]
    seat = cut_stock([-.92,*x,.92],[-.6,-.24,0,.52,.7,.94],z,
                     lambda i,j,k: j==0 or (j==1 and i not in (2,3)) or
                     (i in (0,5) and not (j==3 and k==1)))
    lid = cut_stock(x,[0,.24,.52],z,lambda i,j,k: j or i in (0,3))
    for role,m in [('horn',seat),('lid',lid)]:
        u,v,w = m.vertices.T
        corner = (abs(u)==.24)&(abs(v)==.24)
        u[corner] /= sqrt(2)
        v[corner] /= sqrt(2)
        yield role,m
    for s in SIDES:
        m = block(-1.14,1.14,.52,.7,-.16,.16)
        u,v,w = m.vertices.T
        seam = v==(.52 if s>0 else .7)
        v[seam] = .61+.052*u[seam]
        yield 'feather',m


def cradle(angle):
    if not abs(angle)<=pi/4:
        raise ValueError('excess swing')
    turn = trimesh.transformations.rotation_matrix(angle,[0,0,1])
    for side in SIDES:
        yield from place(bearing(),0,2.6*side)
        pin = trimesh.creation.cylinder(.22,1.2,sections=32)
        yield 'axle',pin.apply_translation([0,0,side*2.6]).apply_transform(turn)
    yield 'yoke',block(-.39,.39,-.43,.43,-2,2).apply_transform(turn)
    yield 'strap',block(-.23,.23,-1,-.43,-.23,.23).apply_transform(turn)
    # Hollow flared casting with a doubled sound bow and closed crown.
    profile = [[0,-1],[.72,-1],[.97,-1.24],[1.12,-2.74],[1.47,-3.32],
               [1.52,-3.51],[1.28,-3.51],[.97,-2.78],[.8,-1.36],[.61,-1.2],[0,-1.2]]
    upright = trimesh.transformations.rotation_matrix(-pi/2,[1,0,0])
    bell = trimesh.creation.revolve(profile[::-1],sections=48,transform=upright)
    yield 'bronze',bell.apply_transform(turn)
    yield 'rod',block(-.065,.065,-3.65,-1.2,-.065,.065).apply_transform(turn)
    ball = trimesh.creation.icosphere(subdivisions=2,radius=.24)
    yield 'clapper',ball.apply_translation([0,-3.65,0]).apply_transform(turn)


def tower(h,phase):
    yield 'ishi',block(-7,7,-.6,0,-7,7)
    for level in range(0,h-5,6):
        for i in range(52):
            yield 'board',block(-6.5,6.5,level,level+.24,i/4-6.5,i/4-6.25)
        for z in (-6,0,6):
            for x in (-6,0,6):
                yield 'post',block(x-.32,x+.32,level+.24,level+5.5,z-.32,z+.32)
                for s in SIDES:
                    if abs(x+2*s)<=6:
                        yield 'brace',brace(x,level+3.5,z,s*2,2)
            yield 'tie',block(-6.5,6.5,level+5.5,level+6,z-.32,z+.32)
    for i in range(52):
        yield 'board',block(-6.5,6.5,h-5,h-4.76,i/4-6.5,i/4-6.25)
    for s in SIDES:
        yield from ((role,m.apply_translation([3*s,h,0])) for role,m in cradle(s*phase))
        for z in (-2.6,2.6):
            yield 'pier',block(3*s-.66,3*s+.66,h-4.76,h-.6,z-.4,z+.4)
    for turn in range(4):
        def face():
            for x in (-6,-3,0,3):
                yield 'post',block(x-.21,x+.21,h-4.76,h+2,-6.21,-5.79)
                for side in SIDES:
                    yield 'brace',brace(x,h+.75,-6,side*1.2,1.25)
            yield 'tie',block(-6.25,6.25,h+2,h+2.5,-6.25,-5.75)
            for i in range(48):
                x = i/4-6
                yield 'pale',block(x,x+.14,h-4.76,h-3.4,-6.4,-6.22)
                yield 'oak',block(x,x+.25,3.5 if -1.25<=x<1.25 else .24,h-5,-6.38,-6.32)
                for y in [*range(5,h-5,6),h+2.5]:
                    for j in range(10):
                        m = block(x,x+.25,0,.14,-6.63-j*.25,-6.38-j*.25)
                        u,v,w = m.vertices.T
                        u *= -w/6
                        v += y-.69*(-w-6.38)
                        yield 'ash' if (i+j)%3 else 'bark',m
            yield 'rail',block(-6.4,6.4,h-3.4,h-3.22,-6.42,-6.21)
        yield from place(face(),0,0,turn)
    yield 'deck',block(-6.6,6.6,h+2.5,h+2.8,-6.6,6.6)
    yield from spire(h+2.8,h+10,7.15,80,11,phase*.45)


def members():
    for s in SIDES:
        for t in SIDES:
            yield from place(tower(23+6*t,s*(.4+.22*t)),18*s,18*t)
        yield from place(arcade(),18*s,0,0,.64)
        yield from place(arcade(),0,18*s,1,.64)
