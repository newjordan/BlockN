"""Karhane — three chains of mountain ice from high conduit to buried store."""
from collections import Counter
from math import pi
import numpy as np
from .historic import sector_mesh
from .grammar import Bounds, paved_below
from .kemer import Z, SIDES

BANKS = (-20,0,20)
ICE = (161,225,242,255)


def well(m,v):
    z = Z+v
    c = (40,z)
    # Two leaves separated by a sealed air course, tied at foot and lip.
    for r in (7.2,8.25):
        m.radial('wall',c,r,r+.75,-12,-.38,karhane='liner')
    for y in (-12.5,-.38):
        for r in (7.2,8.1):
            m.radial('column_base',c,r,r+.9,y,y+.5)
    for i in range(6):
        for j in range(36):
            m.mesh('paving',sector_mesh(*c,.12+i*1.18,1.3+i*1.18,j*pi/18,(j+1)*pi/18,-12.5,-12))
    for s in SIDES:
        for j in range(4):
            x = 40+s*(2*j+1)
            for k in range(2,8-j):
                for t in SIDES:
                    if (2*j+2)**2+(k+1)**2>51: continue
                    for n in range(14-j-k):
                        m.add('faience',(x,-11.75+.5*n,z+t*(k+.5)),(1.97,.5,.98),karhane='block')
                        m.placements[-1].material = ICE
    for i in range(3):
        m.arch('door_arch','x',40,z+i-1,7.2,-8,.6,f'karhane.bridge.{v}.{i}',1)
        m.row('paving','x',40,z+i,18,1,-.2,.12,karhane='bridge')
    lights = [(i*pi,.12,1.75,3.6,.42,f'karhane.gate.{v}.{i}') for i in range(2)]
    lights += [(i*pi/8,6.3,.65,7.7,.3,f'karhane.eye.{v}.{i}') for i in range(16)]
    m.curved('wall',c,9,.12,9,lights=lights,thick=1)
    m.radial('faience',c,8,9.3,9,9.5)
    y,r = m.dome('bath_cap',c,9.5,8.94,.7,karhane='cap')
    m.radial('faience',c,r-.45,r+.1,y,y+.6)


def slide(m,v):
    z = Z+v
    for j in range(36):
        x,y = 50+j,.12+j/6
        for k in range(3):
            m.row('wall','x',x+.5,z+k-1,1,1,-.6,y,karhane='stair')
        for s in SIDES:
            m.row('wall','x',x+.5,z+s*2,1,1,-.6,y-.25)
            for offset,width,h in ((2,1,0),(2.41,.18,.24),(1.59,.18,.24)):
                poly = [(0,y+h),(1,y+h+1/6),(1,y-.25 if not h else y+1/6),(0,y-.25 if not h else y)]
                m.mesh('faience',m.plate(poly,width,'x',x,z+s*offset),karhane='runner' if h else 'chute')
        if j%4==0:
            for s in SIDES:
                m.row('wall','x',x+.5,z+s*2.9,1,.8,-.6,y+3)
            m.arch('door_arch','z',z,x+.5,2.5,y+3,.5,f'karhane.sled.{v}.{j}',1)
            for s in SIDES:
                m.row('faience','x',x+.5,z+s*2.9,1.25,1,y+2.7,y+3)


def pans(m,v):
    z = Z+v
    for j in range(4):
        x,y = 86+6*j,6.12+j
        for k in range(6):
            m.row('paving','z',z,x+k+.5,3,1,-.6,y+k/6,karhane='rise')
        for s in SIDES:
            for k in range(6):
                a = z+s*(2+k)
                m.row('wall','x',x+3,a,6,1,-.6,y)
                m.row('faience','x',x+3,a,6,1,y,y+.25,karhane='pool')
                if k%2==0:
                    for i in range(5):
                        m.add('faience',(x+1+i,y+.34,a+s*.5),(.98,.18,1.88),karhane='floe')
                        m.placements[-1].material = ICE
            for k in (1.5,7.5):
                m.row('wall','x',x+3,z+s*k,6,.24,y,y+.65)
            m.row('wall','z',z+s*4.5,x+.15,6,.3,y,y+.54)
            if j:
                m.row('faience','x',x-.15,z+s*5,.3,1,y-.75,y+.56,karhane='spill')
            if j==3:
                m.row('faience','x',109.85,z+s*5+.5,.3,1,y+.25,10.9,karhane='feed')


def conduit(m):
    for k in range(4):
        x = 110.5+k
        for j in range(6):
            z = Z-25+10*j
            for s in SIDES:
                m.row('wall','z',z+s*4.75,x,.5,1,-.6,5.5)
            m.arch('window_arch','z',z,x,4.5,5.5,.5,f'karhane.leat.{k}.{j}',1)
        m.row('faience','z',Z,x,60,1,10.5,10.75,karhane='bed')
        if k in (1,2):
            m.row('faience','z',Z,x,60,1,10.75,10.9,karhane='water')
        else:
            for i in range(-30,30):
                if k==0 and i%10==5:
                    m.row('faience','z',Z+i+.5,x,1,1,10.75,10.9,karhane='outlet')
                else:
                    m.row('wall','z',Z+i+.5,x,1,1,10.75,11.4)
    for s in SIDES:
        for j in range(8):
            z = Z+s*(30.5+j)
            m.row('wall','x',112,z,8,1,-.6,10.75)
            for k in range(8):
                if k in (0,7) or j==7 or (not j and k not in (3,4)):
                    m.row('wall','x',108.5+k,z,1,1,10.75,14+(k+j)%2,karhane='tower')


def icehouse(m):
    for j in range(-25,25):
        m.row('paving','x',26,Z+j+.5,10,1,-.6,.12,karhane='court')
    for v in BANKS:
        well(m,v)
        for j in range(3):
            m.row('paving','x',49.5,Z+v+j-1,1,1,-.6,.12,karhane='apron')
        slide(m,v)
        pans(m,v)
    conduit(m)
    # The frost line is the court datum; set the ground at the well soles.
    m.ring_boxes('core_fill',0,0,21,36,1,-12.5,0)
    for x in range(-18,19,6):
        m.row('core_fill','z',0,x,70,1,-12.5,0)
    m.ring_boxes('core_fill',26,Z,5,25,1,-12.5,-.6)
    m.ring_boxes('core_fill',112,Z,2,38,1,-12.5,-.6)
    for v in BANKS:
        m.ring_boxes('core_fill',98,Z+v,12,7.5,1,-12.5,-.6)
        for s in SIDES:
            for i in range(4):
                x,z = 54.5+9*i,Z+v+s*2.5
                for t in SIDES:
                    m.row('wall','x',x+t*4.2,z,.6,1,-12.5,-5.1)
                m.arch('window_arch','x',x,z,3.9,-5.1,.6,f'karhane.base.{v}.{s}.{i}',1)
    for p in m.placements:
        x,y,z = p.position
        p.position = (x,y+12.5,z)
    counts = Counter(p.parameters.get('karhane') for p in m.placements)
    for p in m.placements:
        if (tag:=p.parameters.get('karhane')) in ('cap','liner','tower'):
            p.parameters['schedule'] = counts[tag]


def intact(ps):
    expected = dict(block=984,chute=216,runner=432,pool=720,floe=360,spill=36,feed=18,bed=168,water=84,outlet=6,
                    cap=-1,liner=-1,tower=-1)
    keys,parts = Counter(),Counter()
    for p in ps:
        t = p.parameters
        if t.get('keystone') and t['opening_id'].startswith('karhane.'):
            keys[t['opening_id']] += 1
        tag = t.get('karhane')
        parts[tag] += 1
        if 'schedule' in t and tag:
            expected[tag] = t['schedule']
    return len(keys)==138 and max(keys.values())==1 and all(parts[k]==n for k,n in expected.items())


def route():
    for i in range(-40,41):
        yield 27,i/2,.12
    for v in BANKS:
        for i in range(58):
            yield 21.25+i/2,v,.12
        for i in range(60):
            yield 50.5+i,v,.12+i/6


def faults(boxes):
    b = np.asarray(boxes)-[0,12.5,Z]
    lo,hi = b[(b[:,1,0]>21)&(b[:,0,1]<18)].transpose(1,0,2)
    x0,y0,z0 = lo.T
    x1,y1,z1 = hi.T
    for x,z,y in route():
        lane = Bounds((x-.12,y,z-.12),(x+.12,y+2.1,z+.12))
        ids = np.flatnonzero((x0<x+.12)&(x1>x-.12)&(z0<z+.12)&(z1>z-.12)&(y0<y+2.1)&(y1>y-1e-5))
        near = [Bounds(lo[i],hi[i]) for i in ids]
        if not paved_below(lane,near) or any(lane.intersects(p) for p in near):
            yield x,z,y
