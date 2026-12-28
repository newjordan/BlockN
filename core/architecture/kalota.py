"""Kalotaszeg-inspired Hungarian oak harangláb and fenced green. Metres Y up."""
import numpy as np
import trimesh
from trimesh.transformations import rotation_matrix
from .garan import place
from .kigumi import block, solid, _U, _V, _W
from .nishijin import line
from .surdesti import needle, shake


def trunnion():
    """Two fixed cheeks straddle the swinging eye; 3 mm radial running allowance."""
    turn = rotation_matrix(np.pi/2,[0,1,0])
    for role,x,w,r in [('west',-.35,.26,.16),('east',.35,.26,.16),('eye',0,.42,.163)]:
        m = trimesh.creation.annulus(r, .36, height=w, sections=32).apply_transform(turn)
        yz = m.vertices[:,1:]
        rim = np.linalg.norm(yz,axis=1)>.3
        yz[rim] /= np.abs(yz[rim]).max(1)[:,None]
        yz[rim] *= [.36 if role=='eye' else .6,.36]
        yield role,m.apply_translation([x,0,0])
    yield 'peg',trimesh.creation.cylinder(.16,1.34,sections=32).apply_transform(turn)


def chime():
    yield from trunnion()
    yield 'strap',block(-.12,.12,-.89,-.36,-.1,.1)
    shell = [(1.04,-2.7),(.81,-2.32),(.62,-1.18),(.4,-.89),(0,-.89),
             (0,-1.05),(.39,-1.05),(.51,-1.23),(.71,-2.35),(.89,-2.7),(1.04,-2.7)]
    yield 'bronze',trimesh.creation.revolve(shell,sections=32).apply_transform(rotation_matrix(-np.pi/2,[1,0,0]))
    yield 'tongue',line([0,-1.05,0],[0,-2.84,0],.08)
    yield 'bronze',trimesh.creation.icosphere(subdivisions=1,radius=.19).apply_translation([0,-2.84,0])


def skirt(y,r,end,h,rows):
    for j in range(rows):
        t = (j+_V)/rows
        d = r+(end-r)*t
        for i in range(64):
            u = (i+_U)/32-1
            yield shake(i,j),solid(np.column_stack((u*d,y+h*t,-d-(.07+.02*(j%2))*(1-_W))))
    for i in range(-15,16):
        d = r+(end-r)*_V
        yield 'rib',solid(np.column_stack(((i+.32*_U)*d/16,y+h*_V,-d+.18*_W)))


def elevation():
    yield 'ishi',block(-5.6,-4.4,0,.6,-5.6,-4.4)
    yield 'oak',block(-5.35,-4.65,.6,30,-5.35,-4.65)
    for j in range(5):
        y = .6+4.8*j
        yield 'tie',block(-4.65,4.65,y,y+.4,-5.24,-4.76)
        for s in (-1,1):
            z = -5+.15*s
            yield 'brace',line([-4.65*s,y+.4,z],[4.65*s,y+4.8,z],.145)
    for i in range(60):
        x = i/6-5
        yield 'clad',block(x,x+.16,7,22,-5.46,-5.35)
    for floor,head,r in [(0,4,9),(25,30,7.5)]:
        for i in range(-3,3):
            x = r*i/3
            yield 'post',block(x-.15,x+.15,floor,head,-r-.15,-r+.15)
            for s in (-1,1):
                yield 'knee',line([x,head-1.45,-r],[x+s*.98,head,-r],.105)
        yield 'plate',block(-r,r,head,head+.35,-r-.17,-r+.17)
        yield 'rail',block(-r,r,floor+1.2,floor+1.4,-r-.13,-r+.13)
        for i in range(72):
            x = r*((i+.5)/36-1)
            yield 'spindle',block(x-.067,x+.067,floor,floor+1.2,-r-.06,-r+.06)
            yield 'valance',block(x-.09,x+.09,head-.74+.64*abs(np.sin(i*np.pi/12)),head,-r-.09,-r+.09)
    yield from skirt(3.7,10,5.35,3.3,14)
    yield from skirt(21,8.8,5.35,3.6,12)
    yield from skirt(29.65,9,7,1.35,7)


def members():
    yield 'green',block(-23,23,-.6,0,-23,23)
    for side in range(4):
        yield from place(elevation(),0,0,side)
        for j in range(-100,100):
            if side==0 and abs(j)<10:
                continue
            x = j*.2
            yield from place([('pale',block(x,x+.17,0,1.7+.13*(j%2),-21,-20.83))],0,0,side)
    for y,r in [(25,7.7),(31,7)]:
        for i in range(80):
            yield 'board',block(-r,r,y-.4,y,(i/40-1)*r,((i+1)/40-1)*r)
    for z in (-3.4,0,3.4):
        yield 'carrier',block(-5,5,29.6,30,z-.37,z+.37)
        for x in (-3.4,0,3.4):
            for role,m in chime():
                yield role,m.apply_translation([x,29,z])
    for s in (-1,1):
        z = 4.45*s
        yield 'girder',block(-5,5,30,30.6,z-.25,z+.25)
        yield 'lintel',block(z-.25,z+.25,29.2,29.6,-4.65,4.65)
        for t in (-1,1):
            x = 4.45*t
            yield "pier",block(x-.2,x+.2,25,29.2,z-.2,z+.2)
            yield "cap",block(x-.2,x+.2,29.6,30,z-.2,z+.2)
            yield from needle(5.55*t,5.55*s,31,1.45,10,24,14)
    yield from needle(0,0,31,4,26,60,40)
