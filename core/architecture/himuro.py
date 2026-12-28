"""Himuro: twin ribbed ice chambers under three ventilated hip roofs. Y up."""
import numpy as np
import trimesh
from .garan import place
from .kigumi import block, mitesaki, sori
from .uto import bored


PITCH = .6
STEP = np.pi/6


def wheel():
    # Twelve flats around a square drive socket. Corners occur at 45+90n.
    vertices, faces = [], []
    for x in (-.3,.3):
        for outer in (False,True):
            for i in range(12):
                a = (i+.5)*STEP
                y,z = np.sin(a),np.cos(a)
                r = .99/np.cos(STEP/2) if outer else .2/max(abs(y),abs(z))
                vertices.append((x,y*r,z*r))
    for i in range(12):
        j = (i+1)%12
        for a,b,c,d in [(i,j,j+12,i+12),(j+24,i+24,i+36,j+36),
                        (j,i,i+24,j+24),(i+12,j+12,j+36,i+36)]:
            faces.extend([(a,b,c),(c,d,a)])
    hub = trimesh.Trimesh(vertices,faces,process=False)
    if hub.volume<0:
        hub.invert()
    yield 'hub',hub
    for i in range(12):
        tooth = block(-.25,.25,-.125,.125,.99,1.26)
        yield 'cog',tooth.apply_transform(trimesh.transformations.rotation_matrix(i*STEP,[1,0,0]))
    yield 'shaft',bored(-.35,.35,-.1,.1,-.2,.2,.19).apply_scale([2,2,1])
    yield 'key',block(.30,.46,-.08,.08,-.57,.57)
    yield 'stop',block(-.46,-.3,.2,.43,-.19,.19)


def hoist(index):
    lift = index*PITCH
    for role,m in wheel():
        m.apply_transform(trimesh.transformations.rotation_matrix(-index*STEP,[1,0,0]))
        yield role,m.apply_translation([0,7,-1.7])
    yield 'rack',block(-.32,.32,lift,10+lift,-.38,-.18)
    for i in range(16):
        h = .4+(i+.5)*PITCH+lift
        yield 'dog',block(-.28,.28,h-.12,h+.12,-.64,-.38)
    for i in range(16):
        yield 'leaf',block(-4,4,lift+i*.5,lift+i*.5+.49,-.18,.18)
    for s in (-1,1):
        x = 4.3*s
        yield 'jamb',block(x-.3,x+.3,0,15,-.5,.5)
        for z in (-.31,.31):
            yield 'guide',block(x-.65,x+.65,0,14,z-.13,z+.13)
        yield 'pier',block(s-.23,s+.23,0,6.7,-2.1,-1.3)
        journal = trimesh.creation.annulus(.21,.3,.5,sections=32)
        journal.apply_transform(trimesh.transformations.rotation_matrix(np.pi/2,[0,1,0]))
        yield 'bearing',journal.apply_translation([s,7,-1.7])
        spindle = trimesh.creation.cylinder(.21,.6,sections=32)
        spindle.apply_transform(trimesh.transformations.rotation_matrix(np.pi/2,[0,1,0]))
        yield 'spindle',spindle.apply_translation([s,7,-1.7])


def chamber():
    # Barrel segments taper radially so adjacent voussoirs share end planes.
    for s in (-1,1):
        yield 'lining',block(8.3*s-.3,8.3*s+.3,0,5,-16,16)
    for i in range(33):
        z = i-16
        for j in range(24):
            m = block(0,1,8,8.6,z-.15,z+.15)
            u,r,_ = m.vertices.copy().T
            a = (j+u)*np.pi/24
            m.vertices[:,0] = -r*np.cos(a)
            m.vertices[:,1] = 5+r*np.sin(a)
            if i<32:
                panel = m.copy()
                panel.vertices[:,2] = np.where(panel.vertices[:,2]>z,z+.85,z+.15)
                yield 'lining',panel
            yield 'rib',m
    for h in range(6):
        for i in range(10):
            x = (i-4.5)*1.44
            for j in range(14-h):
                z = 14-2*j
                yield 'ice',block(x-.71,x+.71,h,h+.98,z-.99,z+.99)


def lantern(a,b,foot,head,run,rise):
    for turn in range(4):
        w,d = (a,b) if turn%2==0 else (b,a)
        inset = 4*(turn%2)
        for x in range(-w+inset,w+1-inset,4):
            if not foot and turn==2 and abs(abs(x)-12)<6:
                continue
            yield from place([('pillar',block(x-.45,x+.45,foot,head,d-.45,d+.45))],0,0,turn)
            yield from place(mitesaki(x,head,d,1),0,0,turn)
        for x in np.arange(-w+.2,w,.4):
            if not foot and turn==2 and abs(abs(x)-12)<5:
                continue
            yield from place([('vent',block(x-.09,x+.09,foot,head,d-.15,d+.15))],0,0,turn)
        for h in (head-.7,head+1.8):
            yield from place([('nuki',block(-w,w,h,h+.7,d-.42,d+.42))],0,0,turn)
    for x in range(-a,a+1,4):
        yield 'tie',block(x-.32,x+.32,head+1.8,head+2.5,-b,b)
    yield from sori(a+4,b+4,run,rise,head+2.5,16)


def members(index=6):
    if index not in range(9):
        raise ValueError('gate travel exceeded')
    for i in range(8):
        yield 'ishi',block(-39+i,39-i,i-8,i-7,-34+i,34-i)
    for s in (-1,1):
        yield from place(chamber(),12*s,0)
        yield from place(hoist(index if s>0 else 8-index),12*s,-20)
    yield from lantern(28,20,0,15,12,6)
    yield from lantern(20,12,17.5,26,8,5)
    yield from lantern(16,8,28.5,36,11.95,10)
    for x in range(-8,9,4):
        yield 'king',block(x-.3,x+.3,38.5,48.5,-.3,.3)
    yield 'ridge',block(-9,9,48.5,49.3,-.4,.4)
