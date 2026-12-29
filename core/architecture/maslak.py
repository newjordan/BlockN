"""Maslak — the pressure bridge and salt marches of the imperial weighhouse."""
from math import pi, cos, sin
import numpy as np
from .coursed import hull
from .kemer import Z, SIDES
from .kantar import khan
from .memlaha import COLORS
from .grammar import Bounds, paved_below


def invert(i):
    # Eight descending joints, a submerged reach and an uphill leg under head.
    return max(4.62-i, -2.58, 3.82-(48-i)*.8)


def pressure_line(m,s):
    z = Z+3*s
    for i in range(48):
        x = 56+i
        a,b = invert(i),invert(i+1)
        base = min(a,b)-.78
        m.row('wall','x',x+.5,z,1,1.3,-4.58,base)
        m.mesh('wall',hull([(x+j,h,z+t*.65) for j,y in enumerate((a,b))
                            for h in (base,y-.46) for t in SIDES]),maslak='cradle')
        for k in range(8):
            # Vertical mitres share entire polygonal end faces even at the knees.
            angles = (k*pi/4,(k+1)*pi/4)
            points = [(x+j,y+r*cos(u),z+r*sin(u)) for j,y in enumerate((a,b))
                      for r in (.32,.46) for u in angles]
            m.mesh('finial',hull(points),maslak='pipe',joint=(s,i,k))
        m.mesh('faience',hull([(x+j,y+.32*cos(k*pi/4),z+.32*sin(k*pi/4))
                               for j,y in enumerate((a,b)) for k in range(8)]),maslak='brine')


def crossing(m):
    for i in range(24):
        m.row('wall','z',Z,44.25+.5*i,4,.5,-4.58,.12+(i+1)/8,maslak='rise')
    for s in SIDES:
        pressure_line(m,s)
        z = Z+s*3
        for t in SIDES:
            m.row('wall','x',50,z+.5*t,12,1,-4.58,4.16)
        m.row('faience','x',50,z,12,1,4.16,5.16,maslak='header')
        for t in SIDES:
            m.row('wall','x',50,z+t*.75,12,.5,4.16,5.6)
        for x in (51,109):
            c = x,Z+9*s
            lights = [(j*pi/8,9,.46,12,.28,f'maslak.watch.{s}.{x}.{j}') for j in range(16)]
            m.curved('wall',c,5,-4.58,14,lights=lights,thick=1)
            m.radial('faience',c,4,5.25,14,14.5)
            m.dome('bath_cap',c,14.5,5,.94,maslak='crown')
    for j in range(4):
        z = Z+j-1.5
        for i in range(6):
            x = 60+8*i
            for s in SIDES:
                m.row('wall','x',x+3.7*s,z,.6,1,-4.58,-1.38)
            m.arch('door_arch','x',x,z,3.4,-1.38,.6,f'maslak.span.{i}.{j}',1)
            m.row('paving','x',x,z,8,1,2.62,3.12,maslak='deck')
            if j in (0,3):
                m.row('wall','x',x,z,8,.6,3.12,4.12)
                for k in range(4):
                    m.row('wall','x',x+2*k-3,z,1,.6,4.12,5,maslak='merlon')
    for s in SIDES:
        for j in range(28):
            m.row('faience','x',80,Z+s*(4.15+j),48,1,-4.58,-2.1,maslak='tide')


def saltern(m,n):
    x,y = 104+n*12,3.12-.75*n
    for j in range(4):
        m.row('wall','x',x+4.5,Z+j-1.5,9,1,-4.58,y,maslak='walk')
    for j in range(6):
        m.row('paving','z',Z,x+9.25+.5*j,4,.5,-4.58,y-(j+1)/8,maslak='fall')
    for s in SIDES:
        z = Z+3*s
        for t in SIDES:
            m.row('wall','x',x+6,z+t*.5,12,1,-4.58,y+.24)
        m.row('wall','x',x+6,z-.75*s,12,.5,y+.24,y+1.4)
        m.row('faience','x',x+6,z,12,1,y+.24,y+1.04,maslak='feed')
        if n==0:  # watch towers occupy the receiving terrace
            m.row('wall','x',x+6,z+.75*s,12,.5,y+.24,y+1.4)
            continue
        for a,w in ((4,8),(10.5,3)):
            m.row('wall','x',x+a,z+.75*s,w,.5,y+.24,y+1.4)
        m.row('faience','x',x+8.5,z+.75*s,1,.5,y+.24,y+1.04,maslak='tap')
        for j in range(16):
            b = Z+s*(4.5+j)
            m.row('wall','x',x+6,b,12,1,-4.58,y+.24)
            if j==15:
                m.row('wall','x',x+6,b,12,1,y+.24,y+1.45)
                continue
            for t in SIDES:
                m.row('wall','x',x+6+t*5.5,b,1,1,y+.24,y+1.45)
            for k in range(10):
                a = x+1.5+k
                m.add('faience',(a,y+.64,b),(1,.8,1),maslak='pan')
                m.placements[-1].material = COLORS[8-2*n]
                if j%4==2 and k%3==1:
                    for level in range(n):
                        w = 1.8-.48*level
                        m.add('paving',(a,y+1.21+.34*level,b),(w,.34,w),maslak='salt')


def works(m):
    khan(m)
    crossing(m)
    for n in range(4):
        saltern(m,n)
    for x,w,z,d in ((0,42,0,74),(32.5,23,Z,22)):
        for j in range(d):
            m.row('wall','x',x,z+j+.5-d/2,w,1,-4.58,0)
    for p in m.placements:
        x,y,z = p.position
        p.position = (x,y+4.58,z)


def route():
    for i in range(23):
        yield 21.5+i,0,.12,.49
    for i in range(24):
        yield 44.25+.5*i,0,.12+(i+1)/8,.24
    for i in range(48):
        yield 56.5+i,0,3.12,.49
    for n in range(4):
        for j in range(9):
            yield 104.5+12*n+j,0,3.12-.75*n,.49
        for j in range(6):
            yield 113.25+12*n+.5*j,0,3.12-.75*n-(j+1)/8,.24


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
    keys, joints = set(), set()
    for p in ps:
        t = p.parameters
        if t.get('keystone') and t['opening_id'].startswith(('kantar.','maslak.')):
            keys.add(t['opening_id'])
        if t.get('maslak')=='pipe':
            s,i,k = t['joint']
            if s not in SIDES or not 0<=i<48 or not 0<=k<8:
                return False
            h = [r*cos(u) for r in (.32,.46) for u in (k*pi/4,(k+1)*pi/4)]
            y = 4.58+(invert(i)+invert(i+1)+min(h)+max(h))/2
            d = [r*sin(u) for r in (.32,.46) for u in (k*pi/4,(k+1)*pi/4)]
            if abs(p.position[2]-Z-3*s-(min(d)+max(d))/2)>1e-5:
                return False
            if abs(p.position[0]-56.5-i)>1e-5 or abs(p.position[1]-y)>1e-5:
                return False
            joints.add((s,i,k))
    return len(keys)==124 and len(joints)==768
