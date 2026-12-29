"""Eltz Thalermühle: six fly presses and a descending battery of ore kilns."""
from collections import Counter
from math import pi
import numpy as np
from .historic import sector_mesh
from .muenzhaus import masonry, AXIS, SIDES
from .schatz import Z


def mint(c,X,Y,N,roof):
    wall,floor,block = masonry(c,X,Y,N,'thaler')
    for i in range(6):
        wall(254,Z+i-2.5,24,1,0,12,[(8*j,3.22,0,8,.55,f'pass:{i}:{j}') for j in range(-1,2)],role='curtain')
    floor(254,Z,24,6,12,12.4)
    for s in SIDES:
        for x in (248,260):
            wall(x,Z+2.7*s,12,.6,12.4,13.5,role='dress')
            for j in range(6):
                wall(x-5+j*2,Z+2.7*s,1,.6,13.5,14.3,role='tower')
        # Gatehouse with paired weighing alcoves.
        wall(254,Z+2.65*s,6,.7,12.4,22,[(j*1.7,.37,15,17,.32,f'slit:{s}:{j}') for j in range(-1,2)])
        wall(254+s*2.6,Z,.8,4.6,12.4,22,[(0,1.42,12.4,16,.45,f'bar:{s}')],'z')
        block('basalt',254,Z+1.92*s,2.8,.76,12.4,13.35)
    floor(254,Z,6,6,22,22.4)
    roof(251,257,-AXIS-Z-3,-AXIS-Z+3,13.6,23,hip=.48,overhang=0)
    for i in range(24):
        wall(278,Z+i-11.5,24,1,0,12,[(8*j,3,0,7.8,.66,f'rock:{i}:{j}') for j in range(-1,2)],role='crag')
    floor(278,Z,24,24,12,12.4)
    for s in SIDES:
        wall(278+11.5*s,Z,1,24,12.4,27,[(0,1.72,12.4,16,.55,f'door:{s}')]+
             [(4*j,1.1,20,24,.5,f'end:{s}:{j}') for j in range(-2,3)],'z')
        wall(278,Z+11.5*s,22,1,12.4,27,[(3.5*j,.95,14,23,.5,f'sash:{s}:{j}') for j in range(-2,3)])
        wall(278,Z+8*s,22,1,12.4,27,[(7*j,2.65,12.4,21,.62,f'arc:{s}:{j}') for j in range(-1,2)])
        for j in range(-1,2):
            press(c,X,Y,N,block,278+7*j,Z+4*s,s,j)
    roof(266,290,-AXIS-Z-12,-AXIS-Z+12,18.2,32,hip=.22,overhang=0)
    for k in range(3):
        a,y=290+k*12,8.8-3.6*k
        for i in range(20):
            x=a+.15+i*.3
            t=y+.18*(19-i)
            wall(x,Z,.3,3,0,t-.18,axis='z',role='curtain')
            block('stair',x,Z,.3,3,t-.18,t,mill=('step',k,i))
        floor(a+9,Z,6,3,y-.4,y)
        for i in range(3):
            wall(a+9,Z+i-1,6,1,0,y-.4,role='crag')
        for s in SIDES:
            for i in range(9):
                wall(a+6,Z+s*(2+i),12,1,0,y-.4,role='crag')
            floor(a+6,Z+s*6,12,9,y-.4,y)
            wall(a+6,Z+s*10.2,12,.6,y,y+1.2,role='dress')
            for i in range(5):
                wall(a+.6+i*1.2,Z+s*1.72,1.2,.44,y,y+4.4-.72*i,role='dress')
            # Fire mouth, grate and a hollow corbelled chimney. Alternate half-bond.
            x,z=a+8,Z+s*7
            wall(x,z-1.75*s,4,.5,y,y+3,[(0,.98,y,y+1.5,.44,f'fire:{s}:{k}')],role='firebrick')
            wall(x,z+1.75*s,4,.5,y,y+3,role='firebrick')
            for d in SIDES:
                wall(x+d*1.75,z,.5,3,y,y+3,axis='z',role='firebrick')
            for i in range(9):
                block('press_iron',x+.22*(i-4),z,.14,3.2,y,y+.32,mill=('grate',s,k,i))
            for i in range(32):
                r=2.15-min(i,9)*.12+(.24 if i>=30 else 0)
                for j in range(12):
                    angle=(j+.5*(i%2))*pi/6
                    mesh=sector_mesh(X(x),N(-AXIS-z),X(r-.42),X(r),angle,angle+pi/6,
                                     Y(y-5.8+.42*i),Y(y-5.38+.42*i))
                    c.mesh('dress' if i%5==0 else 'firebrick',mesh,mill=('flue',s,k,i,j))


def press(c,X,Y,N,block,x,z,s,j):
    def part(name,role,dx,w,d,y,t):
        block(role,x+dx,z,w,d,y,t,mill=(name,s,j))
    part('bed','basalt',0,3,2,12.4,13)
    part('die','dress',0,1,1,13,13.9)
    h=14.1+.27*(1+j*s)
    part('ram','firebrick',0,1,1,h,h+.64)
    for d in SIDES:
        part(f'post{d}','dress',d*1.22,.56,.98,13,15)
        part(f'cap{d}','dress',d*1.22,.56,.98,15,17)
        part(f'arm{d}','framing',d*1.3,2.6,.36,19.3,19.7)
        part(f'weight{d}','basalt',d*2.77,.76,.8,19,20)
    part('nut','basalt',0,3,1.1,17,17.8)
    for k,(a,b) in enumerate(((h+.64,17),(17.8,19.3))):
        part(f'pin{k}','press_iron',0,.32,.32,a,b)
        for i in range(24):
            mesh=sector_mesh(X(x),N(-AXIS-z),X(.15),X(.32),i*pi/2,(i+1)*pi/2,Y(a-8.8),Y(a-8.8+(b-a)/13),segments=6)
            mesh.vertices[:,1]+=((Y(b)-Y(a))*12/13)*(i+np.tile(np.repeat(np.linspace(0,1,7),2),2))/24
            c.mesh('firebrick',mesh,mill=('thread',s,j,k,i))


def mark(p):
    a=p.parameters
    return ('key',a['opening_id']) if a.get('thaler') and a.get('keystone') else a.get('mill')


def intact(parts):
    expected=Counter(('step',k,i) for k in range(3) for i in range(20))
    keys=[f'{name}:{i}:{j}' for name,n in [('pass',6),('rock',24)] for i in range(n) for j in range(-1,2)]
    for s in SIDES:
        keys.extend([f'bar:{s}',f'door:{s}'])
        for name,n in [('slit',1),('end',2),('sash',2),('arc',1)]:
            keys.extend(f'{name}:{s}:{j}' for j in range(-n,n+1))
        for k in range(3):
            keys.append(f'fire:{s}:{k}')
            expected.update(('grate',s,k,i) for i in range(9))
            expected.update(('flue',s,k,i,j) for i in range(32) for j in range(12))
            expected.update((name,s,k-1) for name in 'bed die ram post1 post-1 cap1 cap-1 arm1 arm-1 weight1 weight-1 nut pin0 pin1'.split())
            expected.update(('thread',s,k-1,j,i) for j in range(2) for i in range(24))
    expected.update(('key',key) for key in keys)
    return Counter(t for p in parts if (t:=mark(p)))==expected


def route():
    z=AXIS+Z
    for i in range(103):
        yield 238.75+i*.5,z,12.4
    for s in SIDES:
        for i in range(40):
            yield 268+i*.5,z+2*s,12.4
        for i in range(10):
            yield 268,z+s*.5*i,12.4
    for k in range(3):
        a,y=290+k*12,8.8-3.6*k
        for i in range(20):
            yield a+.15+i*.3,z,y+.18*(19-i)
        for i in range(12):
            yield a+6.25+i*.5,z,y
        for s in SIDES:
            for i in range(10):
                yield a+8,z+s*.5*i,y
