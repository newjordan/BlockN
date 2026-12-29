"""Boyahane: three steam rotundas on the ascent to the imperial rinse bridge."""
from collections import Counter
from math import cos, sin, pi
import numpy as np
from .grammar import Bounds, paved_below
from .ipek import DYES
from .kemer import Z, SIDES


def rack(m,x,y,z,color):
    # Paired endless chains carry the crossbars round two common axles.
    def strip(a,b,r,depth,w,tag,ink=None):
        u,v = a
        dx,dy = b[0]-u,b[1]-v
        scale = r/(dx*dx+dy*dy)**.5
        poly = [(p-s*dy*scale,q+s*dx*scale) for (p,q),s in ((a,-1),(b,-1),(b,1),(a,1))]
        m.mesh('faience' if ink else 'finial',m.plate(poly,depth,'x',x,z+w),boyahane=tag)
        if ink:
            m.placements[-1].material = ink

    for j in range(12):
        a = x+j-5.5
        for k in range(-1,2):
            m.row('column_base','x',a,z+k,1,1,y,y+.5)
            m.add('faience',(a,y+1.22,z+k),(1,.18,1),boyahane='liquor')
            m.placements[-1].material = color
        for s in SIDES:
            m.row('wall','x',a,z+1.68*s,1,.36,y,y+1.6,boyahane='vat')
    for s in SIDES:
        m.row('wall','z',z,x+s*6.2,3.72,.4,y,y+1.6,boyahane='vat')
        m.row('finial','z',z,x+s*5,4.6,.25,y+4.88,y+5.12,boyahane='axle')
        for t in SIDES:
            m.row('column_shaft','x',x+s*5,z+t*2.13,.42,.4,y,y+4.88)
            def point(i,r):
                a = i*pi/8
                return (s*5+r*cos(a),y+5+r*sin(a))
            for i in range(16):
                strip(point(i,.91),point(i+1,.91),.06,.16,t,'rim')
                if not i%2:
                    strip((s*5,y+5),point(i,.91),.06,.16,t,'spoke')
                if s*cos((i+.5)*pi/8)>0:
                    strip(point(i,1),point(i+1,1),.055,.18,t,'chain')
            for i in range(25):
                u = -5+.4*i
                strip((u,y+5+s),(u+.4,y+5+s),.055,.18,t,'chain')
    for i in range(12):
        a = (i-5.5)*.8
        m.add('finial',(x+a,y+4,z),(.14,.14,2),boyahane='bar')
        for t in (-.6,0,.6):
            def loop(j):
                return (a+.24*cos(j*pi/8),y+2.55+1.5*sin(j*pi/8))
            for j in range(16):
                strip(loop(j),loop(j+1),.07,.24,t,'silk',color)


def rotunda(m,n):
    x,y = 36+28*n,.12+4*n
    for j in range(-11,11):
        z = Z+j+.5
        if n and j%5==0:
            m.row('wall','x',x,z,20,1,0,y-.4)
        m.row('paving','x',x,z,22,1,max(0,y-.4),y,boyahane='floor')
    if n:
        m.ring_boxes('core_fill',x,Z,11,11,1,0,y-.4)
        for j in range(24):
            a,h = x-17+(j+.5)/4,y-4+(j+1)/6
            m.row('wall','z',Z,a,4,.25,0,h,boyahane='rise')
            for s in SIDES:
                m.row('wall','z',Z+s*2.25,a,.5,.25,0,h+.92,boyahane='guard')
    lights = [(i*pi,y,1.75,y+3.4,.45,f'boyahane.door.{n}.{i}') for i in range(2)]
    lights += [(i*pi/10,y+6.2,.82,y+8.45,.32,f'boyahane.eye.{n}.{i}') for i in range(20)]
    m.curved('wall',(x,Z),11,y,y+10,lights=lights,thick=1)
    for h in (5.8,10):
        m.radial('faience',(x,Z),10,11.3,y+h,y+h+.4)
    # Skip every third sector in three staggered vent bands; keep continuous hoop beds.
    start = len(m.placements)
    top,r = m.dome('bath_cap',(x,Z),y+10.4,10.9,.65,boyahane='shell')
    stones = m.placements[start:]
    courses = 1+max(p.parameters['course'] for p in stones)
    count = len(stones)//courses
    vents = {(courses*k//5,i) for k in (1,2,3) for i in range(k%2,count-1,3)}
    m.placements[start:] = [p for j,p in enumerate(stones) if divmod(j,count) not in vents]
    m.radial('faience',(x,Z),r-.5,r+.15,top,top+.6,boyahane='collar')
    for s in SIDES:
        rack(m,x,y,Z+4*s,DYES[n])


def bridge(m):
    for k in range(8):
        z = Z+k-3.5
        for j in range(6):
            x = 107+8*j
            for s in SIDES:
                m.row('wall','x',x+s*3.7,z,.6,1,0,3.72)
            m.arch('door_arch','x',x,z,3.4,3.72,.6,f'boyahane.span.{k}.{j}',1)
        m.row('paving','x',127,z,48,1,7.72,8.12,boyahane='bed')
    for s in SIDES:
        m.row('faience','x',127,Z+s*2.5,48,1.4,8.12,8.47,boyahane='rinse')
        m.row('wall','x',127,Z+s*1.65,48,.3,8.12,8.74)
        m.row('wall','x',127,Z+s*3.6,48,.8,8.12,9.2)
        for i in range(24):
            m.row('wall','x',104+i*2,Z+s*3.6,1,.8,9.2,10.04,boyahane='merlon')
        for j in range(7):
            z = Z+s*(j+.5)
            m.row('wall','x',157,z,12,1,0,8.12,boyahane='fort')
            if j==6:
                m.row('wall','x',157,z,10,1,8.12,15)
            for t in SIDES:
                if j>=2:
                    m.row('wall','x',157+t*5.5,z,1,1,8.12,15)
                if j%2==0:
                    m.row('wall','x',157+t*5.5,z,1,1,15,16)
        m.arch('door_arch','z',Z,157+s*5.5,1.5,13,.5,f'boyahane.port.{s}',1)
        for j in range(5):
            m.row('wall','x',153+2*j,Z+s*6.5,1,1,15,16)


def works(m):
    for i in range(4):
        m.row('paving','x',23,Z+i-1.5,4,1,0,.12,boyahane='apron')
    for n in range(3):
        rotunda(m,n)
    bridge(m)
    schedule = Counter()
    for p in m.placements:
        if tag := p.parameters.get('boyahane'):
            p.parameters['serial'] = schedule[tag]
            schedule[tag] += 1
    for p in m.placements:
        if tag := p.parameters.get('boyahane'):
            p.parameters['quantity'] = schedule[tag]


def intact(ps):
    keys, parts, totals = set(), {}, {}
    for p in ps:
        t = p.parameters
        if t.get('keystone') and t['opening_id'].startswith('boyahane.'):
            if t['opening_id'] in keys:
                return False
            keys.add(t['opening_id'])
        if tag := t.get('boyahane'):
            ids = parts.setdefault(tag,set())
            if totals.setdefault(tag,t['quantity']) != t['quantity']:
                return False
            if t['serial'] in ids or not 0<=t['serial']<t['quantity']:
                return False
            ids.add(t['serial'])
    tags = 'apron floor rise guard shell collar liquor vat axle rim spoke chain bar silk bed rinse merlon fort'
    return len(keys)==116 and set(parts)==set(tags.split()) and all(
        len(ids)==totals[tag] for tag,ids in parts.items())


def route():
    for i in range(8):
        yield 21.25+i/2,0,.12
    for n in range(3):
        x,y = 36+28*n,.12+4*n
        for i in range(44):
            yield x-10.75+i/2,0,y
        for s in SIDES:
            for i in range(24):
                yield x-5.75+i/2,s*1.22,y
        if n<2:
            for i in range(24):
                yield x+11+(i+.5)/4,0,y+(i+1)/6
    for i in range(120):
        yield 103.25+i/2,0,8.12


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
