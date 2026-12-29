"""Tuzla — imperial salt stair, weighing scales and portcullis basin."""
from collections import Counter
from math import pi
import numpy as np
from .grammar import Bounds, paved_below
from .kemer import Z, SIDES


def exchange(m):
    def small(*args, **kw):
        m.radial(*args, faces=12, **kw)
    for i in range(22):
        m.row('paving','x',33,Z+i-10.5,22,1,0,.12,tuzla='floor')
    m.row('paving','z',Z,21.5,4,1,0,.12,tuzla='entry')
    lights = [(i*pi/2,.12,1.65,3.6,.5,f'tuzla.entry.{i}') for i in range(4)]
    lights += [(i*pi/12,7,.78,9.5,.32,f'tuzla.light.{i}') for i in range(24)]
    m.curved('wall',(33,Z),11,.12,11,lights=lights,thick=1)
    for h in (6.45,11):
        m.radial('faience',(33,Z),10,11.35,h,h+.4)
    top,r = m.dome('bath_cap',(33,Z),11.4,10.85,.72,tuzla='shell')
    m.radial('faience',(33,Z),r-.5,r+.16,top,top+.6,tuzla='eye')
    for s in SIDES:
        for t in SIDES:
            x,z = 33+s*4.6,Z+t*4.6
            small('column_base',(x,z),.14,.95,.12,.82)
            m.row('column_shaft','x',x,z,.38,.38,.82,5)
            m.row('finial','x',x,z,6,.24,5,5.28,tuzla='beam')
            for u in SIDES:
                a = x+2*u
                small('finial',(a,z),.12,.94,1.32,1.5,tuzla='dish')
                small('finial',(a,z),.85,.94,1.5,1.8)
                for v in SIDES:
                    m.row('finial','x',a+.88*v,z,.08,.08,1.8,5,tuzla='chain')
                for k in range(3 if u==s else 1):
                    small('paving' if u==s else 'finial',(a,z),.12,.68-.18*k,
                             1.5+.32*k,1.82+.32*k,tuzla='load')


def saltern(m,n):
    x,h = 56+n*20,2.52+n*2.4
    for i in range(16):
        a,y = x-12+(i+.5)/4,h-(15-i)*.15
        m.row('wall','z',Z,a,4,.25,0,y,tuzla='rise')
        for s in SIDES:
            m.row('wall','z',Z+2.25*s,a,.5,.25,0,y+.9)
    m.ring_boxes('wall',x,Z,8,11,1,0,h-.4,tuzla='bank')
    for j in range(-9,10,3):
        m.row('wall','x',x,Z+j,14,1,0,h-.4)
    for j in range(22):
        m.row('paving','x',x,Z+j-10.5,16,1,h-.4,h,tuzla='bed')
    for s in SIDES:
        for v in (2.25,10.75):
            m.row('wall','x',x,Z+s*v,16,.5,h,h+.9)
        for v in (-7.75,0,7.75):
            m.row('wall','z',Z+s*6.5,x+v,8,.5,h,h+.9,tuzla='weir')
        for j in range(8):
            for i in range(14):
                a,z = x+i-6.5,Z+s*(3+j)
                m.add('faience',(a,h+.48,z),(1,.12,1),tuzla='brine')
                m.placements[-1].material = [(227,153,133,255),(144,198,184,255),(48,146,169,255)][n]
                if (i+3*j)%7==0:
                    for k in range(3-n):
                        w = .92-.27*k
                        m.add('paving',(a,h+.65+.22*k,z),(w,.22,w),tuzla='salt')


def feeder(m):
    for i in range(8):
        z = Z+6-8*i
        for x in (104.5,105.5,106.5):
            for s in SIDES:
                m.row('wall','z',z+s*3.7,x,.6,1,0,3.72)
            m.arch('door_arch','z',z,x,3.4,3.72,.6,f'tuzla.leat.{i}.{x}',1)
            m.row('paving','z',z,x,8,1,7.72,8.12,tuzla='invert')
            m.row('faience' if x==105.5 else 'wall','z',z,x,8,1,8.12,8.52 if x==105.5 else 9)


def basin(m):
    for j in range(5):
        m.row('paving','x',33,Z+11.5+j,16,1,0,.12,tuzla='pier')
    for j in range(8):
        m.row('faience','z',Z+40,29.5+j,48,1,0,.08,tuzla='water')
    for s in SIDES:
        for j in range(4):
            m.row('paving','z',Z+40,33+s*(4.5+j),48,1,0,.12,tuzla='quay')
        m.row('wall','z',Z+40,33+s*7.6,48,.8,.12,1.32)
        for j in range(24):
            m.row('wall','z',Z+17+2*j,33+s*7.6,1,.8,1.32,2.2,tuzla='merlon')
    for j in (21,59):
        z = Z+j
        for i in range(4):
            a = z+i-1.5
            for s in SIDES:
                m.row('wall','z',a,33+s*3.98,1,.64,.12,6)
            m.arch('door_arch','x',33,a,3.66,6,.64,f'tuzla.lock.{j}.{i}',1)
            m.row('paving','x',33,a,8.6,1,10.3,10.7)
            if i in (0,3):
                m.row('wall','x',33,a,8.6,1,10.7,12)
        for i in range(8):
            m.row('finial','x',29.85+.9*i,z,.9,.35,3.4,5.8,tuzla='gate')
        for s in SIDES:
            m.row('finial','x',33+3*s,z,.14,.14,5.8,10.3,tuzla='hoist')
    for j in range(18):
        w = min(3,1.5+min(j,17-j)*.5)
        z = Z+31.5+j
        m.row('finial','x',33,z,2*w,1,.08,.36,tuzla='hull')
        for s in SIDES:
            m.row('finial','x',33+s*(w-.2),z,.4,1,.36,1.34)
        if w==3:
            for i in range(3):
                m.row('paving','x',33,z,5-i,1,.36+i*.45,.81+i*.45,tuzla='cargo')


def works(m):
    exchange(m)
    for n in range(3):
        saltern(m,n)
    feeder(m)
    basin(m)
    schedule = Counter()
    for p in m.placements:
        if tag := p.parameters.get('tuzla'):
            p.parameters['serial'] = schedule[tag]
            schedule[tag] += 1
    for p in m.placements:
        if tag := p.parameters.get('tuzla'):
            p.parameters['quantity'] = schedule[tag]


def intact(ps):
    keys, parts, totals = set(), {}, {}
    for p in ps:
        t = p.parameters
        if t.get('keystone') and t['opening_id'].startswith('tuzla.'):
            if t['opening_id'] in keys:
                return False
            keys.add(t['opening_id'])
        if tag := t.get('tuzla'):
            ids = parts.setdefault(tag,set())
            if totals.setdefault(tag,t['quantity']) != t['quantity']:
                return False
            if t['serial'] in ids or not 0<=t['serial']<t['quantity']:
                return False
            ids.add(t['serial'])
    tags = 'floor entry shell eye beam dish chain load rise bank bed weir brine salt invert pier water quay merlon gate hoist hull cargo'
    return len(keys)==60 and set(parts)==set(tags.split()) and all(
        len(ids)==totals[tag] for tag,ids in parts.items())


def route():
    for i in range(46):
        yield 21.25+i/2,0,.12
    for n in range(3):
        for i in range(16):
            yield 44+20*n+(i+.5)/4,0,.12+n*2.4+(i+1)*.15
        for i in range(32):
            yield 48.25+20*n+i/2,0,2.52+n*2.4
    for j in range(30):
        yield 33,.25+j/2,.12
    for s in SIDES:
        for i in range(12):
            yield 33+s*(.25+i/2),15,.12
        for j in range(98):
            yield 33+s*6,15.25+j/2,.12


def faults(boxes):
    b = np.asarray(boxes)-[0,0,Z]
    lo,hi = b[(b[:,1,0]>21)&(b[:,0,1]<18)].transpose(1,0,2)
    x0,y0,z0 = lo.T
    x1,y1,z1 = hi.T
    for x,z,y in route():
        lane = Bounds((x-.10,y,z-.10),(x+.10,y+2.1,z+.10))
        ids = np.flatnonzero((x0<x+.10)&(x1>x-.10)&(z0<z+.10)&(z1>z-.10)&(y0<y+2.1)&(y1>y-1e-5))
        near = [Bounds(lo[i],hi[i]) for i in ids]
        if not paved_below(lane,near) or any(lane.intersects(p) for p in near):
            yield x,z,y
