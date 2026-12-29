"""Koza Han — the silk road over the imperial covered cistern."""
from collections import Counter
from math import pi
import numpy as np
from .coursed import hull
from .grammar import Bounds, paved_below
from .ipek import DYES
from .kemer import Z, SIDES


def ramp(m, foot, sign):
    # Each wedge spans one metre. Its horizontal bed sits on a coursed core.
    for i in range(48):
        x = foot+sign*i
        for j in range(-3,3):
            if i:
                m.row('wall','x',x+sign*.5,Z+j+.5,1,1,0,i/8)
            m.mesh('paving',hull([(x+sign*u,y,Z+j+v) for u in (0,1)
                   for v in (0,1) for y in (i/8,.12+(i+u)/8)]),koza='incline')
        for s in SIDES:
            m.row('wall','x',x+sign*.5,Z+3.3*s,1,.6,0,1.32+(i+1)/8)


def cistern(m):
    for i in range(8):
        z = Z-3.5+i
        for k in range(4):
            x = 73+6*k
            for s in SIDES:
                m.row('wall','x',x+2.75*s,z,.5,1,0,2.72)
            m.arch('door_arch','x',x,z,2.5,2.72,.5,f'koza.water.{i}.{k}',1)
            m.row('faience','x',x,z,5,1,0,1.36,koza='tank')
        m.row('paving','x',82,z,24,1,5.72,6.12,koza='bridge')
    for s in SIDES:
        m.row('wall','x',82,Z+4.4*s,24,.8,0,7.32)
        m.row('faience','x',82,Z+3.5*s,24,1,6.12,6.32,koza='leat')
        m.row('wall','x',82,Z+2.85*s,24,.3,6.12,6.72)
        for i in range(12):
            m.row('wall','x',71+i*2,Z+4.4*s,1,.8,7.32,8.24,koza='merlon')
        for x in (74,90):
            c = x,Z+7.8*s
            lights = [(k*pi/4,8,.43,10,.24,f'koza.guard.{s}.{x}.{k}') for k in range(8)]
            m.curved('wall',c,3,0,11.2,lights=lights,thick=.65)
            m.radial('faience',c,2.28,3.2,11.2,11.6)
            m.dome('bath_cap',c,11.6,3,.45,koza='watch')


def silk(m,x,y,z,color):
    m.add('faience',(x,y+.24,z),(1.24,.48,.86),koza='bolt')
    m.placements[-1].material = color
    for s in SIDES:
        m.add('finial',(x+.4*s,y+.49,z),(.09,.02,.86),koza='cord')


def court(m):
    for i in range(28):
        m.row('paving','x',160,Z+i-13.5,36,1,0,.12,koza='yard')
    for s in SIDES:
        m.row('wall','x',160,Z+s*13.5,36,1,.12,7.52)
        for end in (141.5,178.5):
            m.row('wall','z',Z+s*8,end,10,1,0,7.52)
        for k in range(6):
            x = 145+6*k
            for j in range(7):
                z = Z+s*(6.5+j)
                for t in SIDES:
                    m.row('column_shaft','x',x+t*2.75,z,.5,1,.12,4.12)
                m.arch('door_arch','x',x,z,2.5,4.12,.5,f'koza.bay.{s}.{k}.{j}',1)
                m.row('bath_cap','x',x,z,6,1,7.12,7.52,koza='roof')
            m.row('faience','x',x,Z+s*6.1,6,.24,7.52,7.92)
            for offset in (-1,0,1):
                m.row('column_base','x',x,Z+s*(11+offset),4,1,.12,.72,koza='dais')
            for a in range(3):
                for b in range(3):
                    for level in range(3-abs(a-1)):
                        silk(m,x+(a-1)*1.3,.72+.5*level,Z+s*(10+b),DYES[(k+b+level)%4])


def scales(m):
    c = 188,Z
    lights = [(k*pi,.12,2.4,4.32,.5,f'koza.gate.{k}') for k in range(2)]
    lights += [(k*pi/12,7.6,.75,9.5,.3,f'koza.drum.{k}') for k in range(24)]
    m.curved('wall',c,10,.12,11,lights=lights,thick=1)
    for i in range(20):
        m.row('paving','x',188,Z+i-9.5,20,1,0,.12,koza='floor')
    m.radial('faience',c,9,10.25,11,11.48)
    top,r = m.dome('bath_cap',c,11.48,9.9,.6,koza='dome')
    m.radial('finial',c,r-.4,r+.2,top,top+.52,koza='eye')
    for s in SIDES:
        z = Z+4.5*s
        m.row('column_shaft','x',188,z,.6,.6,.12,5.62,koza='fulcrum')
        m.add('finial',(188,5.82,z),(6.4,.4,.32),koza='balance')
        for t in SIDES:
            x = 188+2.4*t
            for a in SIDES:
                m.row('finial','x',x+.7*a,z,.08,.08,1.12,5.62,koza='chain')
            m.row('finial','x',x,z,2,1.4,.92,1.12,koza='pan')
            if t==s:
                silk(m,x,1.12,z,DYES[s])
            else:
                m.row('column_base','x',x,z,.72,.72,1.12,1.84,koza='weight')


def works(m):
    m.row('paving','z',Z,21.5,6,1,0,.12,koza='entry')
    ramp(m,22,1)
    cistern(m)
    ramp(m,142,-1)
    court(m)
    scales(m)
    counts = Counter()
    for p in m.placements:
        if tag := p.parameters.get('koza'):
            p.parameters['slot'] = counts[tag]
            counts[tag] += 1
    for p in m.placements:
        if tag := p.parameters.get('koza'):
            p.parameters['total'] = counts[tag]


def intact(ps):
    keys, parts, totals = set(), {}, {}
    for p in ps:
        t = p.parameters
        if t.get('keystone') and t['opening_id'].startswith('koza.'):
            if t['opening_id'] in keys:
                return False
            keys.add(t['opening_id'])
        if tag := t.get('koza'):
            ids = parts.setdefault(tag,set())
            if totals.setdefault(tag,t['total']) != t['total'] or t['slot'] in ids or not 0<=t['slot']<t['total']:
                return False
            ids.add(t['slot'])
    tags = 'entry incline tank bridge leat merlon watch yard roof dais bolt cord floor dome eye fulcrum balance chain pan weight'
    return len(keys)==174 and set(parts)==set(tags.split()) and all(len(v)==totals[k] for k,v in parts.items())


def route():
    # Upper bound of each metre-long flag for conservative headroom on grades.
    for i in range(21,198):
        yield i+.5,0,.12+max(0,min(i-21,48,142-i))/8
    for x in range(145,178,6):
        for s in SIDES:
            for i in range(9):
                yield x,s*(i+.5),.12


def faults(boxes):
    b = np.asarray(boxes)-[0,0,Z]
    lo,hi = b[(b[:,1,0]>21)&(b[:,0,1]<11)].transpose(1,0,2)
    x0,y0,z0 = lo.T
    x1,y1,z1 = hi.T
    for x,z,y in route():
        lane = Bounds((x-.49,y,z-.95),(x+.49,y+3.6,z+.95))
        ids = np.flatnonzero((x0<x+.49)&(x1>x-.49)&(z0<z+.95)&(z1>z-.95)&(y0<y+3.6)&(y1>y-1e-5))
        near = [Bounds(lo[i],hi[i]) for i in ids]
        if not paved_below(lane,near) or any(lane.intersects(p) for p in near):
            yield x,z,y
