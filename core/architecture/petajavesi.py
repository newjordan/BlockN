"""Petäjävesi-inspired cross church, invented tusk-locked vault hips. Metres, Y up."""
from math import sqrt
from .kigumi import block, solid, _U, _V, _W
import numpy as np

ROOT = sqrt(2)
FOOT = 9*ROOT


def seat():
    """Developed coordinates: the raking hip passes through a forked mast.

    Two inclined keys fill the gap under its lintel. The opposing tapers
    are cut across the full depth of the mast, not painted on its face.
    """
    a,b = FOOT-.6, FOOT+.6
    yield 'hip',block(-.45,.45,-1,0,1.6,14.1)
    for x in (-.75,.45):
        yield 'fork',block(x,x+.3,-1,.36,a,b)
    yield 'bed',block(-.75,.75,-1.5,-1,a,b)
    yield 'hood',block(-.75,.75,.36,.54,a,b)
    for i,role in enumerate(('tusk','counter')):
        key = block(-1,1,.18*i,.18*(i+1),a,b)
        mask = _V==1-i
        key.vertices[mask,1] += .12*key.vertices[mask,0]
        yield role,key


def diagonal(m):
    x,y,z = m.vertices.T.copy()
    m.vertices = np.column_stack(((z+x)/ROOT,y+24-(z+1.6)/ROOT,(z-x)/ROOT))
    return m


def vault():
    for role,m in seat():
        yield role,diagonal(m)
    mast = block(-.75,.75,0,1,FOOT-.6,FOOT+.6)
    mast.vertices[:,1] = np.where(_V,-1.5,(mast.vertices[:,2]+1.6)/ROOT-24)
    yield 'mast',diagonal(mast)
    # Eight fields: adjacent planes fold along the corner hips; each pair
    # meets over an axial rib. Radius 1 leaves a square lantern throat.
    for i in range(48):
        for j in range(30):
            z = 1+.3*(j+_W)
            x = z*((i+_U)/24-1)
            yield ('pine' if i%24 else 'gilt'),solid(np.column_stack((x,24-z+.2*_V,z)))
    for x in (-.45,0):
        strip = block(x,x+.45,0,1,1.6,FOOT-.6)
        strip.vertices[:,1] = _V*(1.6-abs(strip.vertices[:,0]))/ROOT
        yield "packer",diagonal(strip)
    yield "ring",block(-1,1,23.2,24,1,1.4)


def arm():
    # Seal the crossing between the low vault perimeter and high roof.
    for i in range(80):
        x = (i+_U)/4-10
        y = 14+_V*(12.12-1.2*abs(x))
        yield "tympanum",solid(np.column_stack((x,y,10+.2*_W)))
    for i in range(80):
        x = i/4-10
        yield 'board',block(x,x+.25,-.35,0,10,30)
        for j in range(30):
            u = x+.25*_U
            z = 10+.7*(j+_W)
            yield 'kawara',solid(np.column_stack((u,26-1.2*abs(u)+.24*_V,z)))
        for z in range(11,31,2):
            yield 'rafter',solid(np.column_stack((u,25.62-1.2*abs(u)+.38*_V,z+.24*_W)))
    for k in range(40):
        y = .35*k
        role = 'log' if k%2 else 'heart'
        for s in (-1,1):
            x = s*9.8
            for z in range(10,30,4):
                opening = 9<=k<29
                for a,b in ([(0,1),(3,4)] if opening else [(0,4)]):
                    yield role,block(x-.2,x+.2,y,y+.35,z+a,z+b)
                if k==9:
                    yield 'glass',block(x-.05,x+.05,y,y+7,z+1,z+3)
                    for h in range(7):
                        yield 'trim',block(x-.24,x+.24,y+h,y+h+.1,z+1,z+3)
                    yield 'trim',block(x-.24,x+.24,y,y+7,z+1.92,z+2.08)
            yield role,block(*sorted((s*9.6,s*(1.6 if k<15 else .06))),y,y+.35,29.6,30)
        if k>=15:
            yield role,block(-.06,.06,y,y+.35,29.6,30)
    for k in range(34):
        w = (12-.35*(k+1))/1.2
        yield 'gablelog',block(-w,w,14+.35*k,14.35+.35*k,29.6,30)
    for z in range(11,30,2):
        yield 'tie',block(-9.6,9.6,13,13.42,z,z+.24)
        yield 'king',block(-.18,.18,13.42,25.62,z,z+.24)
        for s in (-1,1):
            u = _U if s>0 else 1-_U
            x = s*(2+6*u)
            yield 'brace',solid(np.column_stack((x,13.42+6*(1-u)+.35*_V,z+.24*_W)))
            for j in range(18):
                u = s*(2+j*.39)
                yield 'pew',block(u-.19,u+.19,0,.56,z,z+.6)
                yield 'back',block(u-.19,u+.19,.56,1.15,z+.49,z+.6)


def tower():
    for i in range(48):
        for j in range(24):
            z = 4+7*(j+_W)/24
            x = z*((i+_U)/24-1)
            yield 'slate',solid(np.column_stack((x,36-z+.23*_V,z)))
        for j in range(20):
            t = (j+1-_W)/20
            z = .15+4.6*(1-t)**2
            yield 'kawara',solid(np.column_stack((z*((i+_U)/24-1),40+15*t+.24*_V,z)))
    for i in range(20):
        x = -4+.4*i
        yield 'heart',block(x,x+.4,32,40,3.65,4)
        if i%5!=4:
            yield 'glass',block(x,x+.4,33,39,4,4.05)
        else:
            yield 'trim',block(x,x+.4,32,40,4,4.2)
    yield "towerbeam",block(-4,4,23.2,24,3.6,4)
    yield "strut",block(-.2,.2,20.2,23.2,3.8,4)
    for s in (-1,1):
        x = s*3.8
        yield 'towerpost',block(x-.2,x+.2,24,32,3.6,4)


def members():
    for turn in range(4):
        for assembly in (arm,vault,tower):
            for role,m in assembly():
                for _ in range(turn):
                    m.vertices[:,[0,2]] = m.vertices[:,[2,0]]*[-1,1]
                yield role,m
    for i in range(80):
        x = -10+i/4
        yield 'board',block(x,x+.25,-.35,0,-10,10)
    yield 'gilt',block(-.16,.16,55,59,-.16,.16)
    yield 'gilt',block(-1.45,1.45,57.3,57.62,-.16,.16)
