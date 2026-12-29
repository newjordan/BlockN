"""Havuz — graving docks under the Admiralty water bridge."""
from collections import Counter
from math import cos, sin, pi
import numpy as np
from .kemer import Z, SIDES
from .grammar import Bounds, paved_below


def admiralty(m):
    # Four relief half-models on stone tables in the compass quadrants.
    m.row('paving','z',Z,21.5,4,1,0,.12,havuz='entry')
    for i in range(22):
        m.row('paving','x',33,Z+i-10.5,22,1,0,.12,havuz='floor')
    c = 33,Z
    lights = [(i*pi/2,.12,2,4,.5,f'havuz.portal.{i}') for i in range(4)]
    lights += [(i*pi/14,7,.72,10,.3,f'havuz.light.{i}') for i in range(28)]
    m.curved('wall',c,11,.12,12,lights=lights,thick=1)
    m.radial('faience',c,10,11.3,12,12.5)
    top,r = m.dome('bath_cap',c,12.5,10.9,.86,havuz='shell')
    m.radial('finial',c,r-.45,r+.1,top,top+.4,havuz='eye')
    for s in SIDES:
        for t in SIDES:
            x,z = 33+4.6*s,Z+4.6*t
            for k in SIDES:
                m.row('column_base','x',x+k*1.6,z,.65,1.4,.12,1.15)
            for k in SIDES:
                m.row('paving','x',x,z+k*.55,5,1.1,1.15,1.45)
            for j in range(-7,8):
                for k in range(4):
                    w = (.5+k*.45)*(1-(j/8)**2)
                    m.row('finial','z',z,x+j*.32,w,.32,1.45+.19*k,1.64+.19*k,havuz='model')
            for j in (-1,0,1):
                m.row('finial','x',x+j*1.25,z,.1,.1,2.21,4.7-abs(j)*.65)


def caisson(m,z):
    # Closed leaf. Each chain turns over two wheels to clear the stone jamb.
    x = 99
    m.row('wall','z',z,x,10,1,-4.58,-4.08,havuz='seat')
    for j in range(10):
        m.row('finial','z',z+j-4.5,x,1,1,-4.08,1.92,havuz='gate')
    for s in SIDES:
        a = z+s*5.7
        m.row('wall','x',x+.1,a,1.2,1.4,-4.58,.12)
        m.row('wall','x',x,a,1.4,1.4,.12,10)
        m.row('finial','z',a,x,4,.45,9.55,9.85,havuz='arm')
        for t in SIDES:
            center = a+t*1.4
            disk = [(.55*cos(i*pi/12),9.7+.55*sin(i*pi/12)) for i in range(24)]
            m.mesh('finial',m.plate(disk,.34,'z',center,x),havuz='wheel')
        m.row('finial','z',a,x,2.8,.12,10.19,10.31,havuz='chain')
        for t,h in ((-1,1.92),(1,7)):
            m.row('finial','x',x,a+s*t*1.95,.12,.12,h,9.7,havuz='chain')
        m.row('column_base','x',x,a+s*1.95,1.2,1.2,4,7,havuz='weight')
        for j in range(3):
            m.row('wall','z',z+s*6.5,x+j+1.5,3,1,-4.08,1)
    for i in range(14):
        m.row('faience','z',z,x+1+i,10,1,-.65,-.4,havuz='sea')


def dock(m,z,n):
    for i in range(24):
        m.row('wall','z',z,52+(i+.5)/3,6,1/3,-4.58,.12-.175*(i+1),havuz='step')
    for j in range(6):
        m.row('paving','x',79.25,z+j-2.5,38.5,1,-4.58,-4.08,havuz='bed')
    for s in SIDES:
        for j in range(5):
            a = z+s*(3.25+.5*j)
            m.row('wall','x',75.25,a,46.5,.5,-4.58,-3.24+.84*min(j,4),havuz='bench')
        m.row('wall','x',75.25,z+s*6,46.5,1,-4.58,.12)
        for j in range(7):
            x = 55+6*j
            if j==4:  # clear transverse bridge
                continue
            a = z+s*5.95
            for t in SIDES:
                m.row('column_shaft','x',x+2.7*t,a,.6,1,.12,3.5)
            m.arch('door_arch','x',x,a,2.4,3.5,.6,f'havuz.gal.{n}.{s}.{j}',1)
            m.row('faience','x',x,a,6,1,6.5,6.9,havuz='coping')
            for t in (-2,0,2):
                m.row('wall','x',x+t,a,1,1,6.9,7.8,havuz='merlon')
    for j in range(17):
        x = 63+2*j
        m.row('column_base','x',x,z,1,1.4,-4.08,-1.88,havuz='block')
        m.row('finial','x',x,z,2,.6,-1.88,-1.28,havuz='keel')
        if n==1:
            for s in SIDES:
                width = 3.9*(1-((j-8)/9)**2)
                def edge(k):
                    return s*(.3+width*sin(k*pi/16)), -1.6+4.4*(1-cos(k*pi/16))
                for k in range(8):
                    a,b = edge(k),edge(k+1)
                    m.mesh('finial',m.plate([a,b,(b[0]-.19*s,b[1]+.2),(a[0]-.19*s,a[1]+.2)],.28,'z',z,x),havuz='frame')
    caisson(m,z)


def bridge(m):
    for j in range(-2,3):
        z = Z+12*j
        for i in range(4):
            x = 77.5+i
            for s in SIDES:
                a = z+s*5.7
                if abs(j+s)==1:
                    m.row('wall','z',a-.25*s,x,.1,1,-4.58,.12)
                    base = .12
                elif abs(j)==1:
                    base = .12
                else:
                    base = -4.58
                m.row('wall','z',a,x,.6,1,base,8)
            m.arch('door_arch','z',z,x,5.4,8,.6,f'havuz.aqua.{j}.{i}',1)
            m.row('paving','z',z,x,12,1,14,14.5,havuz='invert')
            wet = i in (1,2)
            m.row('faience' if wet else 'wall','z',z,x,12,1,14.5,14.9 if wet else 15.7,havuz='flow' if wet else 'rim')
    for s in SIDES:
        c = 79,Z+34*s
        lights = [(i*pi/4,10,.74,13,.34,f'havuz.tower.{s}.{i}') for i in range(8)]
        m.curved('wall',c,4,-4.58,17,lights=lights,thick=.85)
        m.radial('faience',c,3,4.2,17,17.5)
        m.dome('bath_cap',c,17.5,4,.8,havuz='cap')


def works(m):
    start = len(m.placements)
    admiralty(m)
    for j in range(40):
        m.row('paving','x',48,Z+j-19.5,8,1,-.38,.12,havuz='apron')
    for s in SIDES:
        dock(m,Z+12*s,s)
    bridge(m)
    # Bed the precinct and apron above the lowest dock course.
    for x,w,z,d,top in ((0,42,0,74,0),(32.5,23,Z,22,0),(48,8,Z,40,-.38)):
        for j in range(d):
            m.row('wall','x',x,z+j+.5-d/2,w,1,-4.58,top)
    for p in m.placements:
        x,y,z = p.position
        p.position = (x,y+4.58,z)
    counts = Counter()
    for p in m.placements[start:]:
        if tag := p.parameters.get('havuz'):
            counts[tag] += 1
            p.parameters['yard_id'] = counts[tag]
    for p in m.placements[start:]:
        if tag := p.parameters.get('havuz'):
            p.parameters['yard_size'] = counts[tag]


def route():
    for x in range(21,48):
        yield x+.5,0,.12,.49
    for s in SIDES:
        for i in range(12):
            yield 48,s*(i+.5),.12,.49
        for i in range(4):
            yield 48.5+i,12*s,.12,.49
        for i in range(24):
            yield 52+(i+.5)/3,12*s,.12-.175*(i+1),.16
        for i in range(38):
            yield 60.5+i,12*s+min(i,2),-4.08,.49


def faults(boxes):
    b = np.asarray(boxes)-[0,4.58,Z]
    lo,hi = b[(b[:,1,0]>21)&(b[:,0,1]<11)].transpose(1,0,2)
    x0,y0,z0 = lo.T
    x1,y1,z1 = hi.T
    for x,z,y,w in route():
        lane = Bounds((x-w,y,z-.75),(x+w,y+2.1,z+.75))
        ids = np.flatnonzero((x0<x+w)&(x1>x-w)&(z0<z+.75)&(z1>z-.75)&(y0<y+2.1)&(y1>y-1e-5))
        near = [Bounds(lo[i],hi[i]) for i in ids]
        if not paved_below(lane,near) or any(lane.intersects(p) for p in near):
            yield x,z,y


def intact(ps):
    keys, parts, totals = set(), {}, {}
    for p in ps:
        t = p.parameters
        if t.get('keystone') and t['opening_id'].startswith('havuz.'):
            keys.add(t['opening_id'])
        if tag := t.get('havuz'):
            slots = parts.setdefault(tag,set())
            i = t['yard_id']
            if i in slots or not 1 <= i <= totals.setdefault(tag,t['yard_size']):
                return False
            slots.add(i)
    tags = "entry floor shell eye model gate arm wheel chain weight sea step bed bench coping merlon block keel frame invert flow rim cap apron seat"
    return len(keys)==92 and set(parts)==set(tags.split()) and all(len(v)==totals[k] for k,v in parts.items())
