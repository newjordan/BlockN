"""Deve Han: a caravan barrel beneath the descending tanks of the frontier kemer."""
from math import pi, sin, cos
import numpy as np
from .grammar import Bounds, paved_below
from .kemer import SIDES, Z


COURTS = (1, 2, 3, 5, 6, 7)


def tanks(m):
    for i in range(30):
        x = 25.5+i
        for s in SIDES:
            m.row('wall','z',Z+s*4.7,x,.6,1,.12,4)
        m.arch('door_arch','z',Z,x,4.4,4,.6,f'deve.road.{i}',1)
        bed = 9+1.5*(i//10)
        for j in range(10):
            m.row('wall','z',Z-4.5+j,x,1,1,9,bed+.5)
        for s in SIDES:
            if i not in (24,25):
                m.row('wall','z',Z+s*4.7,x,.6,1,bed+.5,bed+1.7)
        if i in (0,29):
            m.row('wall','z',Z,x,8.8,1,bed+.5,bed+1.7)
        else:
            for j in range(8):
                m.add('faience',(x,bed+.9,Z+(j-3.5)*1.1),(1,.8,1.1),water=i,panel=j)
        if i in (10,20):
            for j in range(8):
                m.add('faience',(x-.6,bed-.25,Z+(j-3.5)*1.1),(.2,1.5,1.1),spill=i,panel=j)
    for s in SIDES:
        # Four open spans per arm, five piers; crown level matches the tank bed.
        for j in range(5):
            z = Z+s*(5.5+8*j)
            for dx in (-1,0,1):
                m.row('wall','z',z,50+dx,1,1,-4.58,8.5)
                if j<4:
                    m.arch('door_arch','z',z+s*4,50+dx,3.5,8.5,.5,
                           f'deve.leat.{s}.{j}.{dx}',1)
        for dx in SIDES:
            m.row('wall','z',Z+s*21.5,50+dx*1.25,33,.5,12.5,13.7)
        for j in range(33):
            m.add('faience',(50,12.9,Z+s*(5.5+j)),(2,.8,1),water=100*s+j)
        c = 50,Z+s*43
        m.curved('wall',c,5,-4.58,20,thick=1,lights=[
            (i*pi/6,15,.48,18,.26,f'deve.slit.{s}.{i}') for i in range(12)])
        m.radial('faience',c,4,5.35,20,20.6)
        for i in range(12):
            m.radial('wall',c,4,5,20.6,22,arc=(i*pi/6,i*pi/6+.28))


def market(m):
    c = 81,Z
    gates = [(i*pi/4,.12,2.5,5,.6,f'deve.gate.{i}') for i in range(8)]
    lights = [(i*pi/20,11,.7,14,.32,f'deve.drum.{i}') for i in range(40)]
    m.curved('wall',c,17,.12,11,gates,thick=1)
    m.curved('wall',c,17,11,16,lights,thick=1)
    m.radial('faience',c,15.9,17.4,16,16.6)
    y,r = m.dome('bath_cap',c,16.6,17,.8)
    for s in SIDES:
        m.row('finial','x',81,Z+s*r/2,2*r,r,y,y+.5)
    m.row('finial','x',81,Z,.25,.25,y+.5,y+4)
    # A pair of loaded pack stands between adjacent spoke passages.
    for i in range(8):
        start = len(m.placements)
        for s in SIDES:
            x = 81+s*1.8
            m.row('column_base','z',Z-12,x,6,1,.12,.76)
            for j in range(4):
                z = Z-14.1+j*1.4
                m.add('finial',(x,1.32,z),(.26,1.12,.26),post=(i,s,j))
                for t in SIDES:
                    m.add('faience',(x+.44*t,1.27,z),(.62,.92,1.08),pack=(i,s,j,t))
                    m.placements[-1].material = ((176,59,34,255) if (j+i)%2 else (220,152,51,255))
                    m.add('finial',(x+.44*t,1.75,z),(.68,.06,.14))
        m.turn_by(start,pi/8+i*pi/4,*c)
    for i in COURTS:
        a = i*pi/4
        cx,cz = 81+22.5*cos(a),Z+22.5*sin(a)
        openings = [(a+pi,.12,2,3.6,.5,f'deve.yard.{i}')]
        openings.extend((a+j*pi/6,1.8,.65,4,.3,f'deve.screen.{i}.{j}') for j in range(-4,5))
        m.curved('wall',(cx,cz),5.5,.12,6.5,openings,thick=1)
        m.radial('faience',(cx,cz),4.4,5.7,6.5,7)
        # Annular trough around a central stone fountain.
        for j in range(12):
            arc = a+j*pi/6,a+(j+1)*pi/6
            m.radial('column_base',(cx,cz),.9,2.4,.12,.42,arc=arc)
            m.radial('wall',(cx,cz),2.1,2.4,.42,.98,arc=arc)
            m.radial('faience',(cx,cz),.9,2.1,.42,.88,arc=arc,trough=(i,j))
        m.radial('wall',(cx,cz),.3,.9,.12,2.4)
        m.dome('finial',(cx,cz),2.4,.9,.25)


def works(m):
    for x,w,z,d,h in ((0,42,0,74,0),(38,34,Z,10,.12),(81,52,Z,56,.12)):
        for j in range(d):
            m.row('wall','x',x,z+j+.5-d/2,w,1,-4.58,h,bed=(x,j))
    tanks(m)
    market(m)
    for p in m.placements:
        x,y,z = p.position
        p.position = x,y+4.58,z


def route():
    for i in range(86):
        yield 21.5+i,0,.49
    for i in COURTS:
        for j in range(1,41):
            yield 81+j*.49*cos(i*pi/4),j*.49*sin(i*pi/4),.31


def faults(boxes, samples=None):
    b = np.asarray(boxes)-[0,4.7,Z]
    lo,hi = b[(b[:,1,0]>21)&(b[:,0,1]<3.2)&(b[:,1,1]>-1e-5)].transpose(1,0,2)
    for x,z,w in (route() if samples is None else samples):
        lane = Bounds((x-w,0,z-w),(x+w,3.2,z+w))
        ids = np.flatnonzero((lo[:,0]<x+w)&(hi[:,0]>x-w)&(lo[:,2]<z+w)&(hi[:,2]>z-w))
        near = [Bounds(lo[i],hi[i]) for i in ids]
        if not paved_below(lane,near) or any(lane.intersects(p) for p in near):
            yield x,z


def critical(p):
    t = p.parameters
    return ('water' in t or 'spill' in t or 'pack' in t or 'trough' in t or
            (t.get('keystone') and t['opening_id'].startswith('deve.')))


def intact(ps):
    tags = set()
    for p in ps:
        if not critical(p):
            continue
        t = p.parameters
        k = next(k for k in ('water','spill','pack','trough','opening_id') if k in t)
        i = t[k]
        tags.add((k,i,t['course'] if k=='trough' else t.get('panel')))
        if k=='water':
            if 1<=i<=28:
                target = 25.5+i,14.48+1.5*(i//10),Z+(t['panel']-3.5)*1.1
            else:
                s = 1 if i>0 else -1
                target = 50,17.48,Z+s*(5.5+i-100*s)
            if any(abs(a-b)>1e-5 for a,b in zip(p.position,target)):
                return False
    return len(tags)==224+66+16+128+144+30+24+24+8+40+60
