"""Chiloé fantasy: four shipwrights' chapels meet under a tidal beacon. Y up, m."""
from math import pi, sin, cos
import numpy as np
from .garan import slope, place
from .kigumi import block
from .woolhall import cut_stock


STEP = pi/32


def bend(m):
    # Develop the stock onto chords; plane the draw face 1:10 along the drive.
    a,r,z = m.vertices.copy().T
    m.vertices[:,0] = r*np.sin(a)+np.where(np.isclose(a,.026),.1*z,0)
    m.vertices[:,1] = 12+r*np.cos(np.where(np.isclose(a,.05),.026,a))
    return m


def scarf():
    angles = [-3*STEP,-2*STEP,-STEP,-.026,.026,.05,STEP,2*STEP,3*STEP]
    radii = [5,5.18,5.4,5.62,5.8]
    for side,role in enumerate(('futtock','crown')):
        yield role,bend(cut_stock(angles,radii,[-.35,.35],lambda i,j,k:
            i==7*side or (0<i<7 and j//2==side and not (i==3 and j in (1,2)))))
    yield 'draw',bend(cut_stock(angles[3:5],radii[1:4],[-.56,.56],lambda *p:True))


def frame():
    yield from scarf()
    for i in range(-16,16):
        if not -3<=i<3:
            yield 'rib',bend(block(i*STEP,(i+1)*STEP,5,5.8,-.35,.35))
    for s in (-1,1):
        x = s*5.4
        yield 'mast',block(x-.33,x+.33,4,11.5,-.33,.33)
        yield 'capital',block(x-.52,x+.52,11.5,12,-.48,.48)
        yield 'queen',block(s*6-.16,s*6+.16,12,14.8,-.18,.18)
        yield slope('principal',min(0,s*7),max(0,s*7),-.18,.18,lambda x,z:19-.7*s*x,.38)


def pier(start,end,width):
    for z in range(start,end+1,4):
        yield 'bearer',block(-width,width,3.15,3.7,z-.23,z+.23)
        for x in (-width+1,0,width-1):
            yield 'pile',block(x-.36,x+.36,-1,3.15,z-.36,z+.36)
        if z<end:
            for i in range(8*width):
                x = i*.25-width
                yield 'board',block(x,x+.25,3.7,4,z,z+4)


def arm(end,paint):
    yield from pier(8,end+4,8)
    for z in range(8,end+1,4):
        yield from place(frame(),0,z)
        if z==end:
            break
        for i in range(-16,16):
            yield 'lining',bend(block(i*STEP,(i+1)*STEP,5.8,5.91,z,z+4))
        for s in (-1,1):
            x = s*6.25
            for j in range(42):
                y = 4+.25*j
                for a,b in ([(0,1),(3,4)] if 9<=j<30 else [(0,4)]):
                    yield paint,block(x-.09,x+.09,y,y+.25,z+a,z+b)
            yield 'glass',block(x-.05,x+.05,6.25,11.5,z+1,z+3)
            for i in range(5):
                yield 'trim',block(x-.13,x+.13,6.25,11.5,z+1+.48*i,z+1.08+.48*i)
            for k in range(3):
                u = s*(1.5+1.5*k)
                yield slope('purlin',u-.1,u+.1,z,z+4,lambda x,z:19.38-.7*s*x,.22)
            for j in range(4):
                t = z+j+.3
                a,b = sorted([s*1.1,s*4.6])
                yield 'seat',block(a,b,4.52,4.65,t,t+.47)
                yield 'back',block(a,b,4.52,5.2,t+.47,t+.56)
                for u in (a+.2,b-.2):
                    yield 'leg',block(u-.09,u+.09,4,4.52,t,t+.46)
    for i in range(-24,24):
        x = i*.26
        yield paint,block(x,x+.26,9 if abs(x+.13)<1.6 else 4,19-.7*abs(x+.13),end+.35,end+.53)
    for i in range(-20,20):
        for j in range(3*(end-6)):
            z = 8+j/3
            yield slope('slate' if (i+j)%4 else 'blue',i*.35,(i+1)*.35,z,z+1/3,
                        lambda x,z:19.6-.7*abs(x),.13)
    yield 'ridge',block(-.18,.18,19.73,20,8,end+2)


def beacon():
    yield from pier(-8,8,8)
    for s in (-1,1):
        for t in (-1,1):
            x,z = s*7,t*7
            yield 'pillar',block(x-.55,x+.55,4,22,z-.55,z+.55)
        yield 'tie',block(-8,8,21,22,s*7-.5,s*7+.5)
        yield 'tie',block(s*7-.5,s*7+.5,21,22,-6.5,6.5)
    for turn in range(4):
        for i in range(-28,28):
            x = i*.25
            y = 20-.7*abs(x+.125)
            yield from place([('brickred',block(x,x+.25,y,22,7.7,8))],0,0,turn)
    yield 'gallery',block(-8,8,22,22.5,-8,8)
    for j in range(3):
        yield "diaphragm",block(-6+j,6-j,29.15+7*j,29.5+7*j,-6+j,6-j)
    for i in range(8):
        a,b = (i-.5)*pi/4,(i+.5)*pi/4
        def panel(r,q,y,h):
            m = block(0,1,0,1,0,.16)
            u,v,d = m.vertices.copy().T
            radius = r+(q-r)*v-d
            m.vertices[:] = np.column_stack((radius*((1-u)*cos(a)+u*cos(b)),y+h*v,
                                            radius*((1-u)*sin(a)+u*sin(b))))
            return m
        for j in range(3):
            r,y = 7-1.5*j,22.5+7*j
            x,z = r*cos(a),r*sin(a)
            yield 'pillar',block(x-.29,x+.29,y,y+6,z-.29,z+.29)
            for k in range(15):
                yield 'louvre',panel(r,r+.24,y+.4*k,.28)
            yield 'trim',panel(r+.25,r+.25,y+5.9,.3)
            yield 'blue',panel(r+.8,r-1.5,y+6.2,.8)
        for k in range(24):
            yield 'slate',panel(2.5-.095*k,2.405-.095*k,43.5+.5*k,.5)
    yield 'cross',block(-.18,.18,55,59,-.18,.18)
    yield 'cross',block(-1.4,1.4,57,57.35,-.18,.18)


def members():
    yield 'sea',block(-90,90,-2,0,-90,90)
    yield from beacon()
    for i,paint in enumerate(('ochre','teal','red','ochre')):
        yield from place(arm(36 if not i else 24,paint),0,0,i)
