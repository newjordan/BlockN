"""Imagined mountain treasury. Counter-running ore skips on 3:4 timber inclines.
Metres, Y up. Ideal single-radius take-up; only the free rope is drawn.
"""
from math import pi
import trimesh
from . import kondo, uto
from .garan import place
from .kigumi import block


def wheelset():
    # Fixed axle with round journals, square pierced ends and removable dogs.
    yield 'axle', trimesh.creation.cylinder(radius=.16, height=2.32, sections=48)
    for s in (-1, 1):
        yield 'wheel', trimesh.creation.annulus(.162,.5,.32,sections=48).apply_translation([0,0,s])
        yield 'washer', trimesh.creation.annulus(.162,.28,.06,sections=48).apply_translation([0,0,.81*s])
        yield 'bearing', trimesh.creation.annulus(.16,.3,.24,sections=48).apply_translation([0,0,.66*s])
        yield 'saddle', block(-.15,.15,.26,.5,s*.66-.12,s*.66+.12)
        yield 'collar', trimesh.creation.annulus(.15,.25,.04).apply_translation([0,0,s*1.18])
        tip = uto.bored(-.1,.1,*sorted((-.08*s,.18*s)),-.1,.1,0)
        tip.vertices[:] = tip.vertices[:,[2,0,1]]+[0,0,s*1.24]
        yield 'tip', tip
        yield 'dog', block(-.32,.32,-.04,.04,s*1.24-.04,s*1.24+.04)


def skip():
    for x in (-1.5,1.5):
        for role,m in wheelset():
            yield role,m.apply_translation([x,.5,0])
    for z in (-.66,.66):
        yield 'runner',block(-2,2,1,1.2,z-.12,z+.12)
    for i in range(16):
        yield 'floor',block(-2+i/4,-1.75+i/4,1.2,1.32,-1.23,1.23)
    for i in range(6):
        y = 1.32+i*.24
        for s in (-1,1):
            yield 'bin',block(-2,2,y,y+.24,s*1.16-.07,s*1.16+.07)
            yield 'end',block(s*1.93-.07,s*1.93+.07,y,y+.24,-1.09,1.09)
    for x in (-1.8,0,1.8):
        for z in (-1.3,1.3):
            yield 'strap',block(x-.08,x+.08,1.2,2.76,z-.07,z+.07)


def haul(distance):
    if not 4 <= distance <= 32:
        raise ValueError('skip beyond stops')
    yield from place(skip(),distance,0)
    for z in (-1,1):
        yield 'rail',block(0,40,-.3,0,z-.12,z+.12)
    for i in range(80):
        yield 'sleeper',block(i/2+.1,i/2+.4,-.52,-.3,-1.78,1.78)
    # Bottom tangent: a decreasing free length turns the drum clockwise.
    yield 'rope',trimesh.creation.cylinder(radius=.05,segment=[[distance+2,1.6,0],[38,1.6,0]])
    yield 'drum',trimesh.creation.cylinder(radius=.95,height=2.4,sections=64).apply_translation([38,2.6,0])
    for s in (-1,1):
        yield 'rim',trimesh.creation.cylinder(radius=1.21,height=.14,sections=64).apply_translation([38,2.6,s*1.27])
        yield 'journal',trimesh.creation.cylinder(radius=.2,height=.7).apply_translation([38,2.6,s*1.69])
        yield 'bush',trimesh.creation.annulus(.2,.4,.4).apply_translation([38,2.6,s*1.6])
        yield 'standard',block(37.8,38.2,-.3,2.24,s*1.6-.2,s*1.6+.2)
        for i in range(8):
            bar = block(.2,1.55,-.07,.07,-.07,.07)
            bar.apply_transform(trimesh.transformations.rotation_matrix(i*pi/4-distance,[0,0,1]))
            yield 'handle',bar.apply_translation([38,2.6,s*1.92])


def incline(stream,z):
    for role,m in stream:
        m.vertices[:] = m.vertices @ [[.8,.6,0],[-.6,.8,0],[0,0,1]]+[0,2,z]
        yield role,m


def members(travel=11):
    for s in (-1,1):
        z = s*5
        yield from incline(haul(travel if s<0 else 36-travel),z)
        for side in (-1,1):
            c = z+side*1.25
            # Vertical cuts under inclined sole plates.
            sole = block(.312,32.312,-.4,0,c-.19,c+.19)
            sole.vertices[:,1] += 1.35+.75*sole.vertices[:,0]
            yield 'sole',sole
            for i in range(16):
                x = 1+i*2
                post = block(x-.18,x+.18,0,1,c-.18,c+.18)
                mask = post.vertices[:,1]>0
                post.vertices[mask,1] = .95+.75*post.vertices[mask,0]
                yield 'pier',post
                for j in range(i//2+1):
                    y = .45+3*j
                    yield 'tie',block(x-.13,x+.13,y,y+.22,*sorted((c+side*.18,c+side*.58)))
            for j in range(8):
                y = .45+3*j
                yield 'ledger',block(.6+4*j,32.5,y,y+.22,c+side*.69-.11,c+side*.69+.11)
        for role,m in place(uto.turret(),50,28*s,1):
            yield role,m.apply_translation([0,18.13,0])
    for i in range(20):
        yield 'landing',block(32+i*.25,32.25+i*.25,25.7,26,-8,8)
    for i in range(13):
        yield 'rock',block(32.5+i*.1,68,2*i,2*i+2,-37,37) if i<12 else block(32.5+i*.1,68,24,25.7,-37,37)
    yield 'rock',block(37,68,25.7,26,-37,37)
    for s in (-1,1):
        yield 'rock',block(33.7,37,25.7,26,*sorted((8*s,37*s)))
        yield 'base',block(43,57,26,26.01,28*s-8,28*s+8)
    for role,m in place(kondo.members(),50,0,3):
        yield role,m.apply_translation([0,26,0])
