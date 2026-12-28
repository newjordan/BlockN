"""Manaus-inspired timber opera rotunda, not a survey. Metres, Y up."""
from math import pi, sin, cos
import numpy as np
from .kigumi import block, solid

PITCH = pi/48


def panel(i, r, h, R, H, depth, start=0, end=1):
    """One ruled stave, with vertical end cuts and straight polygon chords."""
    a = i*PITCH
    left = np.array([cos(a),sin(a)])
    right = np.array([cos(a+PITCH),sin(a+PITCH)])
    points = []
    for radius,y in ((r,h),(R,H)):
        for level in (y,y+depth):
            for u in (start,end):
                x,z = radius*((1-u)*left+u*right)
                points.append((x,level,z))
    return solid(points)


def crown(i):
    # A tapered drift splits the chord, preserving the full polygon at both beds.
    for role,lo,hi in [('cheek',(0,.41),(0,.32)),('drift',(.41,.59),(.32,.68)),
                       ('heel',(.59,1),(.68,1))]:
        m = panel(i,3,35,4,35,1,*lo)
        upper = panel(i,3,35,4,35,1,*hi)
        mask = m.vertices[:,1]>35
        m.vertices[mask] = upper.vertices[mask]
        yield role,m


def shell(i):
    yield from crown(i)
    for j in range(72):
        a,b = j*pi/144,(j+1)*pi/144
        r,R = 4+14*sin(a),4+14*sin(b)
        y,Y = 20+15*cos(a),20+15*cos(b)
        yield 'rib',panel(i,r,y,R,Y,.64)
        d = abs(i%12-5.5)+abs(j%18-8.5)*2/3
        color = 'lemon' if d<3 else 'jade' if d<5 else 'ivory' if d<6 else 'azure'
        yield color,panel(i,r,y+.64,R,Y+.64,.15)
        if not i%4:
            yield 'gilt',panel(i,r,y+.79,R,Y+.79,.17,0,.24)
    yield 'lantern',panel(i,3.2,36,3.7,36,3)
    yield 'cap',panel(i,.14,42,4.3,39,.25)


def galleries(i):
    yield 'deck',panel(i,.1,-.6,21,-.6,.6)
    if not i%2:
        for r in (2,7,12,16.4,19.9):
            yield "pile",panel(i,r,-2.4,r+.6,-2.4,1.8)
    for k in range(4):
        y = 5*k
        if k==3:
            # Cut a matching bed beneath the outer arc, down to the capital line.
            yield 'frieze',panel(i,16,19.4,17.7,19.4,.6)
            yield 'frieze',panel(i,18,19.4,21,19.4,.6)
            for j in range(63,72):
                a,b = j*pi/144,(j+1)*pi/144
                shoe = panel(i,4+14*sin(a),19.4,4+14*sin(b),19.4,.6)
                shoe.vertices[2:4,1] = 20+15*cos(a)
                shoe.vertices[6:,1] = 20+15*cos(b)
                yield 'springer',shoe
            yield 'frieze',panel(i,17.7,19.4,4+14*sin(63*pi/144),19.4,.6)
        else:
            yield 'frieze',panel(i,16,y+4.4,21,y+4.4,.6)
        if i%2==0:
            for r in (16.4,19.9):
                yield 'column',panel(i,r,y,r+.6,y,4,0,.5)
                yield 'capital',panel(i,r-.2,y+4,r+.8,y+4,.4,0,.72)
        if k or not 68<=i<76:
            yield 'rose',panel(i,18.6,y,18.9,y,4.4)
            yield 'glass',panel(i,18.9,y+.8,19,y+.8,3,0,.86)
            for j in range(3):
                yield 'mullion',panel(i,19,y+.8,19.1,y+.8,3,j*.29,j*.29+.045)
        if k<3 and not 12<=i<36:
            yield 'loge',panel(i,12-k,y+4.4,16,y+4.4,.6)
            yield 'velvet',panel(i,12-k,y+5,12.3-k,y+5,.95)
            yield 'gilt',panel(i,11.94-k,y+5.95,12.36-k,y+5.95,.12)
            for j in range(4):
                yield 'spindle',panel(i,11.94-k,y+5,12-k,y+5,.95,j/4,j/4+.09)
    if 40<=i<64 or 80<=i<96 or i<8:
        for j in range(9):
            r = 3+j
            yield 'seat',panel(i,r,.1*j,r+.56,.1*j,.52)
            yield 'velvet',panel(i,r+.46,.52+.1*j,r+.56,.52+.1*j,.54)
            if j:
                yield 'riser',panel(i,r,0,r+1,0,.1*j)


def members():
    for i in range(96):
        yield from shell(i)
        yield from galleries(i)
    yield 'hub',block(-.1,.1,-.6,0,-.1,.1)
    yield 'spire',block(-.14,.14,41.8,44,-.14,.14)
    for i in range(56):
        x = i/4-7
        yield 'stage',block(x,x+.25,0,1,3,14)
        yield 'drape',block(x,x+.25,1,14+cos(x),13+.2*sin(5*x),13.3+.2*sin(5*x))
    for i in range(12):
        yield 'tread',block(-5,5,-2.4,-.2*i,-21-.45*i,-20.55-.45*i)
