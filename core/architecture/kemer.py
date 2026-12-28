"""Kemer: ten flood barrels, twenty water arches and a customs dome astride both roads."""
from copy import copy
from math import cos, sin, pi

import numpy as np
from .coursed import Lights, hull

Z = -23.4
SIDES = (-1, 1)


def customs(m):
    for s in SIDES:
        x = 92+9*s
        # The central slot runs to the ground: build the jambs separately
        # below the water gallery and spring its own head over the gap.
        for i in SIDES:
            gate = Lights(.12)
            gate.arch(i*.25, 2.4, .12, 4.5, .48, f'road.{s}.{i}', 'door_arch')
            m.wall('wall','z',Z+i*5.75,x,7.5,.12,7.72,gate)
        slot = Lights(7.72)
        slot.arch(0,2.2,7.72,10.4,.48,f'slot.{s}','door_arch')
        m.wall('wall','z',Z,x,19,7.72,14,slot)
        windows = Lights(.12)
        for i in range(-2,3):
            windows.arch(i*3.4,.7,1.6,4,.32,f'watch.{s}.{i}','window_arch')
            windows.arch(i*3.4,1.14,8,10.6,.32,f'high.{s}.{i}','window_arch')
        m.wall('wall','x',92,Z+s*9,17,.12,14,windows)
        for i in SIDES:
            m.row('column_base','x',92+i*4,Z+s*3.2,4,1.2,.12,1.32,desk=(s,i))
    # Morph the double skin of the square into the circular drum in eight beds.
    def edge(k,j):
        u,v = cos(k*pi/40),sin(k*pi/40)
        f = (1-j/8)/max(abs(u),abs(v))+j/8
        return [(92+r*u*f,14+.5*j,Z+r*v*f) for r in (8.5,9.5)]
    for k in range(80):
        for j in range(8):
            m.mesh('wall',hull([p for a in (k,k+1) for b in (j,j+1) for p in edge(a,b)]),
                   mantle=(k,j))
    lights = [(k*pi/10,18.6,.72,20.6,.3,f'lantern.{k}') for k in range(20)]
    m.curved('wall',(92,Z),9.5,18,22,lights=lights,thick=1)
    m.radial('faience',(92,Z),8.5,9.7,22,22.4)
    top,r = m.dome('bath_cap',(92,Z),22.4,9.34,.54,customs=True)
    m.add('faience',(92,top+.18,Z),(2*r,.36,2*r),seal=True)
    m.row('finial','x',92,Z,.24,.24,top+.36,top+2)


def bridge(mosque):
    m = copy(mosque)
    m.T, m.pitch = 1,.45
    for j in range(-10,10):
        z = Z+j+.5
        m.row('paving','x',92,z,122,1,-.28,.12)
        if abs(j+.5)<8:
            m.row('paving','x',26,z,10,1,-.28,.12)
        for i in range(10):
            m.arch('door_arch' if j in (-10,9) else 'wall','x',38+12*i,z,5.4,-6.28,.6,
                   f'flood.{i}.{j}',thick=1)
    for i in range(11):
        x = 32+12*i
        for d in SIDES:
            m.row('wall','z',Z,x+d*(.5 if i in (0,10) and d*(i-5)>0 else .3),20,1 if i in (0,10) and d*(i-5)>0 else .6,-14,-6.28)
            if i in (0,10) and d*(i-5)>0:
                m.row('wall','z',Z,x+d*.5,20,1,-6.28,-.28)
            for k in range(4):
                m.row('core_fill','x',x,Z+d*(10.3+.6*k),2.4-.52*k,.6,-14,-6.28-.4*k)
    for s in SIDES:
        for x in (56.5,127.5):
            m.row('wall','x',x,Z+9.5*s,51,1,.12,1.1)
            for n in range(-12,13):
                m.add('wall',(x+2*n,1.48,Z+9.5*s),(1.1,.76,1),merlon=(s,x,n))
        for i in range(21):
            x = 32+6*i
            m.row('wall','z',Z+s,x,2,1.2,.12,4.32)
            if i<20:
                for j in range(2):
                    m.arch('door_arch','x',x+3,Z+s*(j+.5),2.4,4.32,.6,f'water.{s}.{i}.{j}',thick=1)
        for i in range(120):
            x = 32.5+i
            m.add('faience',(x,7.52,Z+s*.5),(1,.4,1),bed=(s,i))
            m.add('wall',(x,8.07,Z+s*.82),(1,.7,.36),curb=(s,i))
            m.add('paving',(x,7.52,Z+s*1.5),(1,.4,1))
        for n in range(40):
            x,y = 62.175+n*.35,.12+.19*(n+1)
            m.row('wall','z',Z+s*3,x,2,.35,.12,y-.16)
            for j in SIDES:
                m.add('column_base',(x,y-.08,Z+s*3+j*.5),(.35,.16,1),rise=(s,n,j))
        for j in SIDES:
            m.row('wall','z',Z+s*3,77+j*.5,2,1,.12,7.72)
    customs(m)
    # The imperial precinct stands on the high bank above the flood datum.
    m.ring_boxes('core_fill',0,0,21,36,1,-14,0)
    for i in range(-18,19,6):
        m.row('core_fill','z',0,i,70,1,-14,0)
    for s in SIDES:
        m.row('core_fill','x',26,Z+s*7.5,10,1,-14,-.28)
    for p in m.placements:
        x,y,z = p.position
        p.position = (x,y+14,z)


def intact(ps):
    keys = {p.parameters['opening_id'] for p in ps if p.parameters.get('keystone')}
    wanted = {'kemer.gate',*(f'flood.{i}.{j}' for i in range(10) for j in range(-10,10)),
              *(f'lantern.{i}' for i in range(20))}
    for s in SIDES:
        wanted.add(f'slot.{s}')
        wanted.update(f'road.{s}.{i}' for i in SIDES)
        wanted.update(f'water.{s}.{i}.{j}' for i in range(20) for j in range(2))
    if not wanted <= keys:
        return False
    for tag,count in [('rise',160),('bed',240),('curb',240),('mantle',640),('seal',1),('merlon',100)]:
        if len({p.parameters[tag] for p in ps if tag in p.parameters}) != count:
            return False
    return True


def faults(boxes):
    b = np.asarray(boxes)-(0,14,0)
    def hit(x,y,z,w,d,h=2):
        return np.any(np.all((b[:,0] < (x+w,y+h,Z+z+d)) & (b[:,1] > (x-w,y,Z+z-d)),axis=1))
    if hit(23,.13,0,4,.7) or hit(27,.13,0,1,7):
        yield 'court approach'
    if hit(92,7.73,0,59.99,.62,.66):
        yield 'water'
    for s in SIDES:
        if hit(89.5,.13,6*s,63,1.65,4):
            yield 'road',s
        if hit(92,7.73,1.5*s,59.99,.44) or hit(77,7.73,2.5*s,.75,1.25):
            yield 'walk',s
        if hit(61,.13,4.5*s,.85,2):
            yield 'foot',s
        for n in range(40):
            if hit(62.175+n*.35,.13+.19*(n+1),s*3,.17,.85):
                yield 'stair',s,n
    for i in range(10):
        if hit(38+12*i,-13,0,3.5,10,9):
            yield 'river',i
