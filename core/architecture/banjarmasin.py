"""Banjarmasin-inspired river mosque; conjectural floating foundation. Metres, Y up."""
import numpy as np
import trimesh
from .garan import place
from .kigumi import block


def prism(plan, faces):
    m = trimesh.creation.extrude_triangulation(np.array(plan),np.array(faces),.6)
    return m.apply_transform([[1,0,0,0],[0,0,1,0],[0,1,0,0],[0,0,0,1]])


def splice():
    """Two through butterflies in one socket: drive from opposite faces before decking."""
    beam = prism([(0,-.4),(2,-.4),(2,.4),(0,.4),(0,.1),(.6,.24),(.6,-.24),(0,-.1)],
                 [(0,1,6),(0,6,7),(6,1,2),(6,2,5),(5,2,3),(5,3,4)])
    yield 'lash',beam
    yield 'lash',beam.copy().apply_scale([-1,1,1])
    for s in (-1,1):
        key = prism([(-.6,0),(.6,0),(.6,.24),(0,.1),(-.6,.24)],[(0,1,3),(1,2,3),(0,3,4)])
        if s<0:
            key.apply_scale([1,1,-1])
        x,y,z = key.vertices.T
        mask = np.isclose(z,0)
        z[mask] = .2*(y[mask]-.3)
        yield ('tongue' if s<0 else 'kusabi'),key


def raft(width):
    for j in range(width):
        log = trimesh.creation.cylinder(.5,40,sections=20)
        yield 'float',log.apply_translation([j-width/2+.5,-.5,0])
    for z in range(-19,20,2):
        for x in range(2-width//2,width//2,4):
            yield from place(splice(),x,z)
    for j in range(width*5):
        x = j*.2-width/2
        for z in range(-20,20,4):
            yield 'board',block(x,x+.198,.6,.8,z,z+4)


def roof(outer,inner,seat,rise,rows):
    # Mitre all four slopes on x=±z, narrowing the shingle count by course.
    def strip(role,a,b,u,v,h,t):
        m = block(u,v,h,h+t,a,b)
        x,y,z = m.vertices.T
        x *= z
        y += seat+rise*(outer-z)/(outer-inner)
        return role,m
    for j in range(rows):
        a = inner+j*(outer-inner)/rows
        b = inner+(j+1)*(outer-inner)/rows
        n = int(7*b)
        for i in range(n):
            yield strip('kawara',a,b,2*i/n-1,2*(i+1)/n-1,.27,.1)
    for i in range(-20,21):
        yield strip('rafter',inner,outer,max(-1,i*.05-.009),min(1,i*.05+.009),0,.27)
    yield strip('fascia',outer-.1,outer,-1,1,-.32,0.32)


def face():
    for r,outer,inner,y,rise,rows in [(14,17,8,7,4,32),(8,10,4,12,5,23),(4,6,.25,18,10,22)]:
        head = y+rise*(outer-r)/(outer-inner)
        for i in range(-r,r,2):
            yield 'pillar',block(i-.23,i+.23,.8,head-.72,r-.23,r+.23)
            yield 'capital',block(i-.42,i+.42,head-.72,head-.44,r-.42,r+.42)
        yield 'tie',block(-r,r,head-.44,head,r-.2,r+.2)
        yield from roof(outer,inner,y,rise,rows)
        if r<14:
            for j in range(-r*8,r*8):
                x = j/8
                yield 'louvre',block(x,x+.06,y-1,y+.75,r-.06,r+.06)
    for i in range(-14,14,2):
        if -2<=i<2:
            continue
        for j in range(12):
            x = i+.23+j*1.54/12
            yield 'panel',block(x,x+.128,.8,2.6,13.93,14.07)
            yield 'renji',block(x,x+.065,2.6,5.6,13.94,14.06)
            yield 'panel',block(x,x+.128,5.6,7.6,13.93,14.07)
    for j in range(-96,96):
        x = j*.2
        if abs(x)>2:
            yield 'rail',block(x,x+.08,.8,1.9,19,19.12)
    for x in (-19.2,2):
        yield 'caprail',block(x,x+17.2,1.9,2.05,18.94,19.18)


def crown(y):
    for i,r in enumerate((.52,.34,.24,.14)):
        yield 'gold',trimesh.creation.cylinder(r,.62,sections=16).apply_transform(
            [[1,0,0,0],[0,0,1,y+.31+i*.62],[0,-1,0,0],[0,0,0,1]])


def minaret():
    yield from raft(8)
    for turn in range(4):
        for x in (-2,0):
            yield from place([('pillar',block(x-.21,x+.21,.8,22,1.79,2.21))],0,0,turn)
        for y in (6,12,18):
            yield from place(roof(3.6,2,y,1.4,6),0,0,turn)
        yield from place(roof(3,.2,22,6,14),0,0,turn)
        for j in range(30):
            x = j*.12-1.8
            for y in (.8,7.4,13.4):
                yield from place([('louvre',block(x,x+.07,y,y+4.6,1.95,2.05))],0,0,turn)
    yield from crown(28)


def members():
    yield from raft(40)
    for turn in range(4):
        yield from place(face(),0,0,turn)
    for j in range(24):
        for k in range(30):
            x,z = j-12,k*.8-12
            yield 'mat',block(x,x+.97,.8,.84,z,z+.77)
            yield 'border',block(x,x+.97,.84,.85,z,z+.04)
    yield from crown(28)
    for x in (-24,24):
        yield from place(minaret(),x,0)
