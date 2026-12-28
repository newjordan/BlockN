"""Imagined mountain pilgrimage tramway. Static taut lines, metres, Y up."""
from math import pi, sin, cos
import trimesh
from .garan import place
from .kigumi import block, sori
from .tenmon import arc
from .uto import bored
from .yakushi import tower


def sheave():
    # Fixed round journal with square ends locked outside both standards.
    yield 'journal', trimesh.creation.cylinder(radius=.3,height=1,sections=48)
    yield 'hub', trimesh.creation.annulus(.3,.52,.84,sections=48)
    for s in (-1,1):
        post = bored(-.08,.08,-1,.14,*sorted((s*.5,s*1.1)),0)
        post.vertices[:,:2] *= 5
        yield 'standard',post
        end = bored(-.1,.1,*sorted((-s*.34,s*.16)),-.2,.2,0)
        end.vertices[:] = end.vertices[:,[2,0,1]]*[1,2,2]+[0,0,s*1.18]
        yield 'tenon',end
        yield 'key',block(-.64,.64,-.08,.08,s*1.18-.08,s*1.18+.08)
        yield 'flange',trimesh.creation.annulus(1.22,1.64,.1,sections=48).apply_translation([0,0,s*.15])
    for i in range(48):
        a = i*pi/24
        yield 'felloe',arc(1.36,.28,.2,a,a+pi/24)
        if i%4==0:
            yield 'spoke',arc(.87,.7,.2,a,a+pi/24)


def cabin():
    for i in range(16):
        yield 'board',block(-2+i/4,-1.75+i/4,-.2,0,-1.25,1.25)
    for x in (-1.8,1.8):
        yield 'floorbeam',block(x-.1,x+.1,-.4,-.2,-1.25,1.25)
        for z in (-1.12,1.12):
            yield 'pillar',block(x-.1,x+.1,0,2.6,z-.1,z+.1)
        yield 'lintel',block(x-.1,x+.1,2.6,2.8,-1.25,1.25)
        yield 'panel',block(x-.06,x+.06,0,1,-1.02,1.02)
    for z in (-1.12,1.12):
        for s in (-1,1):
            yield 'panel',block(s*1.1-.6,s*1.1+.6,0,1,z-.06,z+.06)
            for i in range(8):
                x = s*(.52+.16*i)
                yield 'renji',block(x-.022,x+.022,1,2.35,z-.022,z+.022)
            yield 'rail',block(s*1.1-.6,s*1.1+.6,2.35,2.5,z-.08,z+.08)
    yield 'ceiling',block(-2,2,2.8,2.94,-1.25,1.25)
    yield from sori(2.34,1.59,1.36,.72,2.94,6)
    yield 'ridge',block(-.98,.98,3.66,3.84,-.23,.23)
    yield 'kingpost',block(-.19,.19,2.94,3.66,-.19,.19)
    for x in (-.65,.65):
        yield 'hanger',block(x-.1,x+.1,3.84,6.36,-.1,.1)
        grip = trimesh.creation.annulus(.06,.2,.46,sections=32)
        grip.vertices[:] = grip.vertices[:,[2,0,1]]+[x,6.56,0]
        yield 'grip',grip


def terminal():
    yield from place(tower(),37,0)
    for i in range(8):
        yield 'rock',block(26-max(i-2,0)*.45,48,-3*(i+1),-3*i,-11,11)
    for z in range(-7,8,2):
        yield 'cantilever',block(20,26,-.8,-.24,z-.24,z+.24)
        brace = block(21,26,-1.24,-.8,z-.18,z+.18)
        brace.vertices[:,1] -= .85*(brace.vertices[:,0]-21)
        yield 'strut',brace
    for i in range(24):
        yield 'deck',block(20+i/4,20.25+i/4,-.24,0,-7.5,7.5)
    for z in (-4,4):
        for role,m in sheave():
            yield role,m.apply_translation([23,5,z])
        for i in range(12):
            a = i*pi/24
            p = [(23+1.56*cos(t),5+1.56*sin(t),z) for t in (a,a+pi/24)]
            yield 'line',trimesh.creation.cylinder(radius=.06,segment=p,sections=16)
        yield 'line',trimesh.creation.cylinder(radius=.06,segment=[[24.56,.7,z],[24.56,5,z]],sections=16)
        yield 'anchor',block(24,25.12,0,.7,z-.6,z+.6)


def members():
    for turn in (0,2):
        yield from place(terminal(),0,0,turn)
    for z in (-4,4):
        yield 'line',trimesh.creation.cylinder(radius=.06,segment=[[-23,6.56,z],[23,6.56,z]],sections=32)
        yield from place(cabin(),2*z,z)
