"""Sırat — a caravan inn astride a 26.8 metre river opening."""
from collections import Counter
from copy import copy
from math import pi

import numpy as np
from .grammar import Bounds, paved_below
from .kemer import Z, SIDES


def mescit(m):
    center = (78,Z)
    lights = [(i*pi/2,4.12,1.32,7,.38,f'toll.gate.{i}') for i in range(4)]
    lights += [(i*pi/8,9.2,.62,10.7,.27,f'toll.light.{i}') for i in range(16)]
    m.curved('wall',center,6,4.12,12,lights=lights)
    for y in (8.72,12):
        m.radial('faience',center,5,6.18,y,y+.36)
    top,r = m.dome('bath_cap',center,12.36,5.92,.56,toll_shell=True)
    m.add('faience',(78,top+.2,Z),(2*r,.4,2*r),toll_seal=True)
    m.row('finial','x',78,Z,.24,.24,top+.4,top+2)
    for s in SIDES:
        m.row('column_base','x',78+3*s,Z-2,1.65,.8,4.12,5.12,counter=s)
        for j in range(3):
            m.row('faience','x',78+2.3*s,Z+1.3+j*.85,1.6,.75,4.12,4.2)


def rooms(m,s,d):
    # Each room has its own transverse barrel and an open arched frontage.
    x = 78+s*21
    for j in range(4):
        m.row('wall','z',Z+7.5*d,x-6+j*4,5,.8,4.12,7.12)
    for i in range(3):
        u = x-4+i*4
        for k in range(5):
            m.arch('door_arch','x',u,Z+d*(5.5+k),1.6,7.12,.4,f'inn.{s}.{d}.{i}.{k}')
        m.row('wall','x',u,Z+9.6*d,3.2,.8,4.12,7.12)
        m.row('column_base','z',Z+7.6*d,u+1,2.8,1,4.12,4.66,divan=(s,d,i))
    for j in range(5):
        m.row('faience','x',x,Z+d*(5.5+j),12.8,1,9.12,9.42)


def bank(m,s):
    def at(t):
        return 78+s*(52-t)

    for j in range(-10,10):
        z = Z+j+.5
        m.row('paving','x',at(-2.5),z,5,1,-.28,.12,approach=(s,j))
        m.row('wall','x',at(-2.5),z,5,1,-14,-.28)
        m.row('paving','x',at(12),z,24,1,-9.28,-8.88,tank_floor=(s,j))
        m.row('core_fill','x',at(12),z,24,1,-14,-9.28)
        for i in range(5):
            # Half piers at the ends abut the bank and flood barrel.
            t = max(.32,min(23.68,6*i))
            m.row('wall','x',at(t),z,.64 if i in (0,4) else 1.28,1,-8.88,-4.28)
            if i<4:
                m.arch('door_arch','x',at(3+i*6),z,2.36,-4.28,.64,f'tank.{s}.{i}.{j}')
        for i in range(24):
            y = .12+i/6
            m.row('wall','x',at(i+.5),z,1,1,-1.28,y-.4)
            profile = [(0,y-.4),(-s,y-.4),(-s,y+1/6),(0,y)]
            m.mesh('paving',m.plate(profile,1,'x',at(i),z),incline=(s,i,j))
            if j in (-10,9):
                for k in range(2):
                    h = y+.5*k
                    curb = [(0,h),(-s,h+1/6),(-s,h+.5+1/6),(0,h+.5)]
                    m.mesh('wall',m.plate(curb,.5,'x',at(i),z),guard=(s,i,j,k))
    for i in range(4):
        x = at(3+6*i)
        for d in SIDES:
            m.row('wall','z',Z-1,x+d*1.92,14,.36,-8.88,-7.6)
            m.row('wall','x',x,Z-1+d*6.8,3.48,.4,-8.88,-7.6)
        for j in range(12):
            m.row('faience','x',x,Z-7.6+(j+.5)*1.1,3.48,1.1,-8.88,-8,water=(s,i,j))
    # Descend outside the retaining wall, returning through the fourth mouth.
    for t,w,y in [(-2.5,5,.12),(20.75,6.5,-8.88)]:
        for j in (10.5,11.5):
            m.row('wall','x',at(t),Z+j,w,1,-14,y-.4)
            m.row('paving','x',at(t),Z+j,w,1,y-.4,y,landing=(s,t,j))
    for i in range(50):
        x,y = at((i+.5)*.35),.12-.18*(i+1)
        m.row('wall','z',Z+11,x,2,.35,-14,y-.18)
        m.row('paving','z',Z+11,x,2,.35,y-.18,y,descent=(s,i))


def crossing(mosque):
    m = copy(mosque)
    m.T,m.pitch = 1,.44
    m.ring_boxes('core_fill',0,0,21,36,1,-14,0)
    for x in range(-18,19,6):
        m.row('core_fill','z',0,x,70,1,-14,0)
    for j in range(-10,10):
        z = Z+j+.5
        m.row('paving','x',78,z,56,1,3.72,4.12,causeway=j)
        for x,r in [(57,7),(78,14),(99,7)]:
            m.arch('door_arch','x',x,z,r-.6,3.72-r,.6,f'gorge.{x}.{j}')
            for s in SIDES:
                m.row('wall','x',x+s*(r-.3),z,.6,1,-14,3.72-r)
    for s in SIDES:
        bank(m,s)
        m.row('wall','x',78,Z+s*9.6,29.2,.8,4.12,5.12)
        for d in SIDES:
            rooms(m,s,d)
            m.row('wall','x',78+27.7*s,Z+9.6*d,.6,.8,4.12,5.12)
            for k in range(4):
                m.row('core_fill','x',78+14*s,Z+d*(10.4+.8*k),2.6-.6*k,.8,-14,-10.28-.4*k)
    mescit(m)
    for p in m.placements:
        x,y,z = p.position
        p.position = (x,y+14,z)


def intact(ps):
    keys,parts,shell = Counter(),Counter(),Counter()
    expected = dict(incline=960,guard=192,divan=24,water=576,descent=200,toll_seal=1,counter=8)
    for p in ps:
        t = p.parameters
        if t.get('keystone'):
            keys[t['opening_id']] += 1
        if t.get('toll_shell'):
            shell[t['course']] += 1
        parts.update(t.keys() & expected.keys())
    wanted = [f'gorge.{x}.{j}' for x in (57,78,99) for j in range(-10,10)]
    wanted += [f'toll.{tag}.{i}' for tag,n in [('gate',4),('light',16)] for i in range(n)]
    for s in SIDES:
        wanted += [f'tank.{s}.{i}.{j}' for i in range(4) for j in range(-10,10)]
        wanted += [f'inn.{s}.{d}.{i}.{k}' for d in SIDES for i in range(3) for k in range(5)]
    return (all(keys[k]==1 for k in wanted) and parts==expected and len(shell)>10
            and len(set(shell.values()))==1)


def faults(boxes):
    b = np.asarray(boxes)-[0,14,Z]
    lo,hi = b[b[:,1,0]>20].transpose(1,0,2)
    def blocked(x,w,y,z,d,h=2.2):
        lane = Bounds((x-w,y,z-d),(x+w,y+h,z+d))
        ids = np.where(((lo<lane.high)&(hi>np.array(lane.low)-1e-5)).all(1))[0]
        near = [Bounds(lo[i],hi[i]) for i in ids]
        return not paved_below(lane,near) or any(lane.intersects(p) for p in near)
    if blocked(78,28,4.12,0,.8,2.7):
        yield 'mescit'
    if ((lo< [87,-3,10]) & (hi>[69,-13,-10])).all(1).any():
        yield 'navigation'
    for s in SIDES:
        def at(t):
            return 78+s*(52-t)
        if blocked(at(-2.5),2.5,.12,0,.8) or blocked(at(-2),.7,.12,5.5,6):
            yield 'bank',s
        if blocked(at(-1),1,.12,11,.7) or blocked(at(19.5),2,-8.88,11,.7):
            yield 'landing',s
        for i in range(50):
            if blocked(at(.35*(i+.5)),.175,.12-.18*(i+1),11,.65):
                yield 'stair',s,i
        for i in range(4):
            if blocked(at(3+6*i),.7,-8.88,9 if i==3 else 9.1,2.5 if i==3 else .8):
                yield 'cistern',s,i
        if blocked(at(39),.8,4.12,0,8):
            yield 'fork',s
        for d in SIDES:
            if blocked(78,13,4.12,7.6*d,.85,3):
                yield 'bypass',d
            if blocked(at(32),8,4.12,3*d,.8):
                yield 'market',s,d
            for i in (-4,0,4):
                if blocked(at(31+i),.45,4.12,5.7*d,3):
                    yield 'room',s,d,i
            for i in range(24):
                if blocked(at(i+.5),.5,.12+(i+1)/6,3*d,.85,3):
                    yield 'ramp',s,d,i
