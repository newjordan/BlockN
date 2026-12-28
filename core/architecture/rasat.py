"""Rasat — a sixty-degree mural sextant under a meridian slit."""
from collections import Counter
from math import asin, cos, pi, sin
import numpy as np
from .historic import sector_mesh
from .kemer import Z, SIDES
from .grammar import Bounds, paved_below


def sky(m):
    lights = [(i*pi/2,6.12,1.42,9.6,.42,f'ras.gate.{i}') for i in range(4)]
    lights += [(i*pi/12,13,.87,16,.28,f'ras.sky.{i}') for i in range(24)]
    m.curved('wall',(50,Z),14,6.12,19,lights=lights,thick=1)
    for y in (12,18.5):
        m.radial('faience',(50,Z),14,14.45,y,y+.5)
    # Narrow each half-course by the angle subtended by the slit at that radius.
    for j in range(28):
        a,b = j*pi/60,(j+1)*pi/60
        r,R = 13*cos(a),13*cos(b)
        n = max(6,round(3*r))
        gap = asin(.75/R)
        for s in SIDES:
            for i in range(n):
                u = (s-1)*pi/2-pi/2+gap
                step = (pi-2*gap)/n
                stone = sector_mesh(50,Z,r,r+.94,u+i*step,u+(i+1)*step,
                                    19+13*sin(a),19+13*sin(b),R,R+.94)
                m.mesh('faience' if i in (0,n-1) or j==27 else 'bath_cap',stone,
                       rasat='shell',lune=(s,j,i))


def instrument(m):
    for i in range(35):
        m.row('paving','x',50,Z-10+(i+.5)/3,2,1/3,.12,.12+(35-i)/6,rasat='descent')
    for s in SIDES:
        for i in range(48):
            h = (i+1)/6
            m.row('paving','x',50+s*3.25,Z-8+(i+.5)/3,2.5,1/3,6.12,6.12+h,rasat='sight')
            m.row('wall','x',50+s*4.35,Z-8+(i+.5)/3,.3,1/3,6.12+h,7.12+h)
        # One degree per stone. Cut the graduated edge and backing from
        # the same radial joints, with a contrasting index every fifth degree.
        for i in range(60):
            a,b = i*pi/180,(i+1)*pi/180
            def point(t,r):
                return -9+r*sin(t),18.62-r*cos(t)
            l,r = point(a,18.4),point(b,18.4)
            bed = max(.12,l[1]-.22)
            if bed>.12:
                m.row('wall','z',Z+(l[0]+r[0])/2,50+s*1.5,r[0]-l[0],.86,.12,bed)
            for part,poly in [('index',[l,r,point(b,18),point(a,18)]),
                              ('back',[(l[0],bed),(r[0],bed),r,l])]:
                m.mesh('faience' if part=='index' and i%5==0 else 'column_base' if part=='index' else 'wall',
                       m.plate(poly,.86,'z',Z,50+s*1.5),rasat=part,degree=(s,i))


def clock(m):
    # Twelve stepped tanks. A notch through each downstream lip passes
    # overflow to the next basin; the two gauge walks climb independently.
    for i in range(12):
        x,h = 67+2*i,6.12+.75*i
        for k in range(-2,2):
            m.row('wall','x',x,Z+k+.5,2,1,0,h-.3)
            m.row('faience','x',x,Z+k+.5,2,1,h-.3,h,rasat='invert')
        for s in SIDES:
            m.row('wall','x',x,Z+s*1.8,2,.4,h,h+.75)
            m.add('column_base',(x-.85,h+.375,Z+s*.98),(.3,.75,1.24),rasat='weir')
        m.add('faience',(x-.85,h+.24,Z),(.3,.48,.72),rasat='notch')
    for s in SIDES:
        for i in range(54):
            h = 6.12+(i+1)/6
            x = 66+(i+.5)*4/9
            m.row('wall','z',Z+3*s,x,2,4/9,0,h-.3)
            m.row('paving','z',Z+3*s,x,2,4/9,h-.3,h,rasat='gauge')
            m.row('wall','x',x,Z+3.85*s,4/9,.3,h,h+1)
    for tier,n,r,a,b in [(0,6,2.4,0,5),(1,12,1.1,8.42,13.2)]:
        pitch = 36/n
        for i in range(n):
            x = 90+pitch*(i+.5)
            t = pitch/2-r
            for s in SIDES:
                m.row('wall','z',Z,x+s*(r+t/2),4,t,a,b)
            for k in range(4):
                m.arch('window_arch','x',x,Z+k-1.5,r,b,t,f'ras.feed.{tier}.{i}.{k}',1)
    for k in range(4):
        for h in (8,14.7):
            m.row('faience','x',108,Z+k-1.5,36,1,h,h+.42,rasat='string')
    for s in SIDES:
        m.row('wall','x',108,Z+s*1.8,36,.4,15.12,16)
    for k in range(8):
        m.row('wall','x',130,Z+k-3.5,8,1,0,15.12)
        for j in range(8):
            if (j in (0,7) or k in (0,7)) and not (j==0 and 2<=k<=5):
                m.row('wall','x',126.5+j,Z+k-3.5,1,1,15.12,17+(j+k)%2)


def observatory(m):
    for i in range(36):
        h = .12+(i+1)/6
        m.row('paving','z',Z,21+(i+.5)*13/36,4,13/36,0,h,rasat='approach')
    for j in range(-16,16):
        z = Z+j+.5
        for s in SIDES:
            m.row('wall','x',50+s*9,z,14,1,0,5.72)
            m.row('paving','x',50+s*9,z,14,1,5.72,6.12,rasat='terrace')
            if abs(j+.5)>4:
                m.row('wall','x',50+s*15.5,z,1,1,6.12,7.32+j%2)
        if abs(j+.5)>10:
            m.row('wall','x',50,z,4,1,0,5.72)
            m.row('paving','x',50,z,4,1,5.72,6.12,rasat='terrace')
        else:
            m.row('paving','x',50,z,4,1,0,.12,rasat='pit')
    for s in SIDES:
        for i in range(30):
            m.row('wall','x',35.5+i,Z+s*15.5,1,1,6.12,7.32+i%2)
    sky(m)
    instrument(m)
    clock(m)


def intact(ps):
    keys,parts,lunes = Counter(),Counter(),set()
    for p in ps:
        t = p.parameters
        if t.get('keystone') and t['opening_id'].startswith('ras.'):
            keys[t['opening_id']] += 1
        if 'rasat' in t:
            parts[t['rasat']] += 1
        if 'lune' in t:
            lunes.add(t['lune'])
    expected = {(s,j,i) for s in SIDES for j in range(28)
                for i in range(max(6,round(39*cos(j*pi/60))))}
    return len(keys)==100 and lunes==expected and all(parts[k]==n for k,n in dict(
        index=120,back=120,descent=2*sum((2*k+8)//9 for k in range(1,36)),invert=96,weir=24,notch=12,gauge=216,string=200).items())


def route():
    for i in range(36):
        yield 21+(i+.5)*13/36,0,.12+(i+1)/6
        yield 50,-10+(i+.5)/3,6.12-(i+1)/6
    yield 50,-11,6.12
    yield 50,5,.12
    for s in SIDES:
        for i in range(48):
            yield 50+3.25*s,-8+(i+.5)/3,6.12+(i+1)/6
        for i in range(54):
            yield 66+(i+.5)*4/9,3*s,6.12+(i+1)/6
        for x in range(6,17):
            yield 50+s*(x-.5),0,6.12
        for i in range(5):
            yield 50+s*(3.25+.5*i),-8.5,6.12
        for i in range(23):
            yield 50+s*5.5,-i/2,6.12
        for x in range(1,12):
            yield 50+s*x/2,-11,6.12
        for i in range(6):
            yield 65,s*(i+.5)/2,6.12


def faults(boxes):
    b = np.asarray(boxes)-[0,0,Z]
    lo,hi = b[(b[:,1,0]>21)&(b[:,0,1]<18)].transpose(1,0,2)
    for x,z,y in route():
        lane = Bounds((x-.12,y,z-.12),(x+.12,y+2.1,z+.12))
        ids = np.where(((lo<lane.high)&(hi>np.array(lane.low)-1e-5)).all(1))[0]
        near = [Bounds(lo[i],hi[i]) for i in ids]
        if not paved_below(lane,near) or any(lane.intersects(p) for p in near):
            yield x,z,y
