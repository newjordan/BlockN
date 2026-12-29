"""Darphane — pressure gate, divided leat and opposed cam banks of the imperial mint."""
from math import pi, cos, sin
import numpy as np
from .coursed import hull
from .kemer import Z, SIDES
from .grammar import Bounds, paved_below


def engine(m,s):
    # Overshot rim: paired cheeks trap the scoops between them.
    for k in range(32):
        a = k*pi/16
        def point(r,t=0,b=a):
            return 44+r*cos(b)-t*sin(b),2.5+r*sin(b)+t*cos(b)
        def plate(poly,z,d,part):
            m.mesh('finial',m.plate(poly,d,'x',0,Z+s*z),drive=(s,k,part,z))
        plate([point(1.76,-.14),point(2.32,.09),point(2.32,.19),point(1.76,-.04)],8,1.2,'scoop')
        for t in SIDES:
            z = 8+.66*t
            plate([point(1.8),point(2.1),point(2.1,0,a+pi/16),point(1.8,0,a+pi/16)],z,.12,'rim')
            if k%4==0:
                plate([point(.16,-.1),point(1.8,-.1),point(1.8,.1),point(.16,.1)],z,.15,'spoke')
    m.add('finial',(44,2.5,Z+s*6.2),(.4,.4,7.6),drive=(s,'shaft'))
    for j in (2.8,6.9,9.6):
        m.row('column_base','x',44,Z+s*j,.9,.4,.12,2.3)
    for i in range(3):
        z = Z+s*(3.6+1.2*i)
        # Phased lifters on the long axle; short tail, long striking arm.
        a = pi/2+i*2*pi/3
        poly = [(44+r*cos(a)-t*sin(a),2.5+r*sin(a)+t*cos(a))
                for r,t in ((0,-.14),(.78,-.14),(.78,.14),(0,.14))]
        m.mesh('finial',m.plate(poly,.38,'x',0,z),drive=(s,i,'cam'))
        m.row('column_base','x',42.5,z,.55,.7,.12,3.28)
        m.add('finial',(41.5,3.44,z),(5.6,.32,.4),drive=(s,i,'lever'))
        m.add('finial',(39,2.85,z),(.64,.86,.66),drive=(s,i,'hammer'))
        m.row('wall','x',39,z,1.2,1,.12,2)
        m.add('finial',(39,2.19,z),(.74,.38,.7),drive=(s,i,'die'))
        m.add('finial',(39,2.4,z),(.46,.04,.46),drive=(s,i,'blank'))
        m.placements[-1].material = (255,181,46,255)


def race(m,s):
    z = Z+8*s
    for i in range(5):
        x = 57+8*i
        for j in (-.5,.5):
            m.arch('door_arch','x',x,z+j,3.42,.8,.58,f'mint.race.{s}.{i}.{j}',1)
            for t in SIDES:
                m.row('wall','x',x+t*3.71,z+j,.58,1,-4.58,.8)
    for u in SIDES:
        m.row('wall','x',49.5,z+.5*u,7,1,.12,4.8)
    for u in SIDES:
        m.row('paving','x',69,z+.5*u,48,1,4.8,5.13)
    for t in SIDES:
        m.row('wall','x',69,z+t*.8,48,.4,5.13,6)
    for i in range(48):
        m.add('faience',(45.5+i,5.44,z),(1,.62,1.2),drive=(s,'race',i))
    m.add('faience',(45.15,4.91,z),(.3,.44,1.2),drive=(s,'spill'))


def gate(m):
    for u in SIDES:
        m.row('wall','z',Z,94+.5*u,18,1,-4.58,5.13)
    for u in SIDES:
        m.row('faience','z',Z,94+.5*u,17.2,1,5.13,5.75,header=True)
    for s in SIDES:
        for u in SIDES:
            m.row('wall','z',Z+s*8.8,94+.5*u,.4,1,5.13,6)
        m.row('wall','z',Z,94+s*1.5,14.8,1,-4.58,5.13)
        for t in SIDES:
            m.row('wall','z',Z+t*4,94+s*1.5,6.8,1,5.13,6)
    # Pressure run dips across a single wide gate before rising into the divider.
    for j in (-1,0,1):
        m.arch('door_arch','x',106,Z+j,5,-3.7,.7,f'mint.gate.{j}',1)
        for s in SIDES:
            m.row('wall','x',106+s*5.35,Z+j,.7,1,-4.58,-3.7)
    def level(x):
        return max(2.9,5.44-.71*(x-95),7.6-(117-x))
    for x in range(95,117):
        ends = level(x),level(x+1)
        if x<100 or x>=112:
            for u in SIDES:
                m.row('wall','x',x+.5,Z+.5*u,1,1,-4.58,min(ends)-.6)
        else:
            for u in SIDES:
                m.row('paving','x',x+.5,Z+.5*u,1,1,2,min(ends)-.6)
        if ends[0] != ends[1]:
            m.mesh('wall',hull([(x+j,h,Z+t) for j,y in enumerate(ends)
                                for h in (min(ends)-.6,y-.6) for t in SIDES]),cradle=x)
        for k in range(8):
            m.mesh('finial',hull([(x+j,y+r*cos(a),Z+r*sin(a)) for j,y in enumerate(ends)
                                  for a in (k*pi/4,(k+1)*pi/4) for r in (.42,.6)]),drive=('pipe',x,k))
    for u in SIDES:
        m.row('wall','x',119,Z+.5*u,4,1,-4.58,7)
    for u in SIDES:
        m.row('faience','x',119,Z+.5*u,4,1,7,8.2)
    for s in SIDES:
        c = 116,Z+s*6
        lights = [(i*pi/7,10,.5,13,.28,f'mint.guard.{s}.{i}') for i in range(14)]
        m.curved('wall',c,5,-4.58,15,lights=lights,thick=1)
        m.radial('faience',c,4,5.25,15,15.5)
        m.dome('bath_cap',c,15.5,5,.7)


def works(m):
    for x,w,z,d,h in ((0,42,0,74,0),(37,32,Z,32,.12),(85,16,Z,12,10.12)):
        for j in range(d):
            m.row('wall','x',x,z+j+.5-d/2,w,1,-4.58,h,mint='bed')
    for x,r,f,h,n in ((37,16,.12,15,40),(85,6,10.12,21,16)):
        lights = [(pi,f,1.9,f+3,.46,f'mint.west.{x}')]
        if x==37:
            lights.append((0,f,2.3,4,.5,'mint.east'))
            lights.extend((s*pi/6,f,1.6,6,.4,f'mint.slot.{s}') for s in SIDES)
        lights.extend((i*2*pi/n,h-4.6,.72,h-2,.32,f'mint.sun.{x}.{i}') for i in range(n))
        for angle,sill,half,spring,ring,_ in lights:
            first = len(m.placements)
            for t in SIDES:
                m.row('column_base','x',x+t*(half+ring/2),Z-r+.5,ring,1,sill,spring)
            m.turn_by(first,angle+pi/2,x,Z)
        # Separate opening schedules: the portal cuts must not recur in the drum.
        m.curved('wall',(x,Z),r,f,h-4.6,lights=lights[:-n],thick=1)
        m.curved('wall',(x,Z),r,h-4.6,h,lights=lights[-n:],thick=1)
        m.radial('faience',(x,Z),r-1,r+.25,h,h+.55)
        top,a = m.dome('bath_cap',(x,Z),h+.55,r,.86)
        for t in SIDES:
            m.row('finial','x',x,Z+t*a/2,2*a,a,top,top+.5)
        m.row('finial','x',x,Z,.22,.22,top+.5,top+3)
    for s in SIDES:
        engine(m,s)
        race(m,s)
    for i in range(60):
        x,y = 53.2+.4*i,.12+(i+1)/6
        m.row('wall','z',Z,x,4,.4,-4.58,y,mint=i)
        for s in SIDES:
            m.row('wall','z',Z+s*2.25,x,.5,.4,-4.58,y+1+(i%4<2)*.65)
    gate(m)
    for p in m.placements:
        x,y,z = p.position
        p.position = x,y+4.58,z


def route():
    for i in range(32):
        yield 21.5+i,0,.12,.49
    for i in range(60):
        yield 53.2+.4*i,0,.12+(i+1)/6,.19
    for i in range(9):
        yield 77.5+i,0,10.12,.49


def faults(boxes):
    b = np.asarray(boxes)-[0,4.58,Z]
    lo,hi = b[(b[:,1,0]>21)&(b[:,0,1]<13)].transpose(1,0,2)
    x0,y0,z0 = lo.T
    x1,y1,z1 = hi.T
    for x,z,y,w in route():
        lane = Bounds((x-w,y,z-.75),(x+w,y+2.1,z+.75))
        ids = np.flatnonzero((x0<x+w)&(x1>x-w)&(z0<z+.75)&(z1>z-.75)&(y0<y+2.1)&(y1>y-1e-5))
        near = [Bounds(lo[i],hi[i]) for i in ids]
        if not paved_below(lane,near) or any(lane.intersects(p) for p in near):
            yield x,z,y


def critical(p):
    t = p.parameters
    return 'drive' in t or (t.get('keystone') and t['opening_id'].startswith('mint.'))


def intact(ps):
    drives, keys = set(), set()
    for p in ps:
        if not critical(p):
            continue
        t = p.parameters
        if 'drive' in t:
            tag = t['drive']
            drives.add(tag)
            if tag[1]=='race':
                target = (45.5+tag[2],10.02,Z+8*tag[0])
                if any(abs(x-y)>1e-5 for x,y in zip(p.position,target)):
                    return False
        else:
            keys.add(t['opening_id'])
    return len(drives)==530 and len(keys)==112
