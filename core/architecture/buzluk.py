"""Buzluk — paired cold sinks below the imperial ice bridge."""
from collections import Counter
from math import pi
import numpy as np
from .grammar import Bounds, paved_below
from .kemer import Z, SIDES


def sink(m,s):
    z = Z+6.5*s
    # Two independent masonry skins separated by a dry packing layer.
    for a,b,role,tag in ((3.8,4.25,'paving','liner'),(4.25,4.65,'core_fill','felt'),(4.65,5.25,'wall','jacket')):
        m.radial(role,(80,z),a,b,0,8.12,faces=24,buzluk=tag)
    for a in (3.74,4.52):
        m.radial('faience',(80,z),a,a+.78,8.12,8.78,buzluk='lip')
    for k in range(6):
        r = 3.75-.13*k
        m.radial('column_base',(80,z),r-.45,3.8,k+.2,k+.48,buzluk='shelf')
        for i in range(-4,5):
            for j in range(-4,5):
                if np.hypot(abs(i)+.5,abs(j)+.5)*.64 < r-.46:
                    m.add('faience',(80+i*.64,k+.5,z+j*.64),(.63,1,.63),buzluk='ice')
                    m.placements[-1].material = (127+14*k,210+6*k,244,255)
    # Gantry traverses both throats. A loaded cradle hangs over each stack.
    for t in SIDES:
        m.row('column_shaft','x',80+t*4.52,z,.52,.58,8.78,14.3,buzluk='post')
        m.row('finial','x',80+t*.72,z,.09,.09,7,14.3,buzluk='rope')
    m.row('finial','x',80,z,10,.58,14.3,14.86,buzluk='beam')
    m.row('finial','x',80,z,1.6,1.4,6.8,7,buzluk='tray')
    m.add('paving',(80,7.55,z),(1.26,1.1,1.26),buzluk='load')


def cooler(m):
    lights = [(i*pi,8.12,1.65,11.4,.5,f'buzluk.door.{i}') for i in range(2)]
    lights += [(i*pi/16,14.4,.76,16.6,.32,f'buzluk.light.{i}') for i in range(32)]
    m.radial('wall',(80,Z),13,14,0,7.72)
    m.curved('wall',(80,Z),14,8.12,18,lights=lights,thick=1)
    for h in (7.72,13.7,18):
        m.radial('faience',(80,Z),13,14.22,h,h+.4)
    start = len(m.placements)
    top,r = m.dome('bath_cap',(80,Z),18.4,13.92,.7,buzluk='shell')
    stones = m.placements[start:]
    rows = 1+max(p.parameters['course'] for p in stones)
    width = len(stones)//rows
    vents = {(rows*k//7,i) for k in range(1,6) for i in range(k%3,width-1,4)}
    m.placements[start:] = [p for j,p in enumerate(stones) if divmod(j,width) not in vents]
    m.radial('finial',(80,Z),r-.48,r+.21,top,top+.84,buzluk='eye')
    for i in range(2):
        m.row('paving','x',80,Z+i-.5,28,1,7.72,8.12,buzluk='walk')
    for s in SIDES:
        sink(m,s)
        m.row('wall','x',80,Z+s*.89,26,.22,8.12,9.04)
        for v in (3.4,10.2):
            m.row('wall','z',Z,80+s*v,2,1,0,4.32)
    for i in range(2):
        for j in range(3):
            m.arch('door_arch','x',80+(j-1)*6.8,Z+i-.5,2.9,4.32,.5,f'buzluk.walk.{i}.{j}',1)
        for s in SIDES:
            m.row('wall','x',80+s*11.85,Z+i-.5,2.3,1,0,7.72)


def bridge(m):
    for k in range(8):
        z = Z+k-3.5
        for j in range(4):
            x = 38+8*j
            for s in SIDES:
                m.row('wall','x',x+s*3.7,z,.6,1,0,3.72)
            m.arch('door_arch','x',x,z,3.4,3.72,.6,f'buzluk.span.{k}.{j}',1)
        m.row('paving','x',50,z,32,1,7.72,8.12,buzluk='deck')
    for s in SIDES:
        m.row('faience','x',50,Z+s*2.5,32,1.4,8.12,8.47,buzluk='leat')
        for v,w in ((1.65,.3),(3.6,.8)):
            m.row('wall','x',50,Z+s*v,32,w,8.12,9.2)
        for i in range(16):
            m.row('wall','x',35+i*2,Z+s*3.6,1,.8,9.2,10.04,buzluk='merlon')
        for j in (42,58):
            c = (j,Z+7*s)
            lights = [(i*pi/6,11,.46,13.5,.22,f'buzluk.wind.{s}.{j}.{i}') for i in range(12)]
            m.curved('wall',c,3,0,15,lights=lights,thick=.6)
            m.radial('faience',c,2.32,3.27,15,15.48)
            m.dome('bath_cap',c,15.48,3.05,.42,buzluk='cap')


def stair(m,x,y,n,d):
    for i in range(n):
        a,h = x+(i+.5)/4,y+(i+(d>0))*d/6
        m.row('paving','z',Z,a,3,.25,max(0,h-.24),h,buzluk='step')
        if h>.24:
            m.row('wall','z',Z,a,3,.25,0,h-.24)
        for s in SIDES:
            m.row('wall','z',Z+s*1.75,a,.5,.25,0,h+.92)


def terrace(m,n):
    x,h = 104+16*n,8.12-(n+1)*16/6
    stair(m,x-10,h+16/6,16,-1)
    for i in range(20):
        z = Z+i-9.5
        m.row('paving','x',x,z,12,1,max(0,h-.4),h,buzluk='court')
        if n<2 and i in (0,4,8,11,15,19):
            m.row('wall','x',x,z,12,1,0,h-.4)
    for s in SIDES:
        for v in (1.75,9.75):
            m.row('wall','x',x,Z+s*v,12,.5,h,h+1)
        for t in SIDES:
            m.row('wall','z',Z+s*5.75,x+t*5.75,7.5,.5,h,h+1)
        for i in range(11):
            for j in range(7):
                for k in range(1+min(i,10-i,j,6-j,2+n)):
                    m.add('paving',(x+i-5,h+.16+.32*k,Z+s*(2.5+j)),(1,.32,1),buzluk='snow')
                    m.placements[-1].material = (215,238,250,255)


def works(m):
    m.row('paving','z',Z,21.5,3,1,0,.12,buzluk='entry')
    stair(m,22,.12,48,1)
    bridge(m)
    cooler(m)
    for n in range(3):
        terrace(m,n)
    schedule = Counter()
    for p in m.placements:
        if tag := p.parameters.get('buzluk'):
            p.parameters['serial'] = schedule[tag]
            schedule[tag] += 1
    for p in m.placements:
        if tag := p.parameters.get('buzluk'):
            p.parameters['quantity'] = schedule[tag]


def intact(ps):
    keys, parts, totals = set(), {}, {}
    for p in ps:
        t = p.parameters
        if t.get('keystone') and t['opening_id'].startswith('buzluk.'):
            if t['opening_id'] in keys:
                return False
            keys.add(t['opening_id'])
        if tag := t.get('buzluk'):
            ids = parts.setdefault(tag,set())
            if totals.setdefault(tag,t['quantity']) != t['quantity']:
                return False
            if t['serial'] in ids or not 0<=t['serial']<t['quantity']:
                return False
            ids.add(t['serial'])
    tags = 'entry step deck leat merlon cap shell eye walk liner felt jacket lip shelf ice post rope beam tray load court snow'
    return len(keys)==120 and set(parts)==set(tags.split()) and all(
        len(ids)==totals[tag] for tag,ids in parts.items())


def route():
    yield 21.5,0,.12
    for i in range(48):
        yield 22+(i+.5)/4,0,.12+(i+1)/6
    for i in range(120):
        yield 34.25+i/2,0,8.12
    for n in range(3):
        for i in range(16):
            yield 94+16*n+(i+.5)/4,0,8.12-(16*n+i)/6
        for i in range(24):
            yield 98.25+16*n+i/2,0,8.12-16*(n+1)/6


def faults(boxes):
    b = np.asarray(boxes)-[0,0,Z]
    lo,hi = b[(b[:,1,0]>21)&(b[:,0,1]<18)].transpose(1,0,2)
    x0,y0,z0 = lo.T
    x1,y1,z1 = hi.T
    for x,z,y in route():
        lane = Bounds((x-.10,y,z-.45),(x+.10,y+2.1,z+.45))
        ids = np.flatnonzero((x0<x+.10)&(x1>x-.10)&(z0<z+.45)&(z1>z-.45)&(y0<y+2.1)&(y1>y-1e-5))
        near = [Bounds(lo[i],hi[i]) for i in ids]
        if not paved_below(lane,near) or any(lane.intersects(p) for p in near):
            yield x,z,y
