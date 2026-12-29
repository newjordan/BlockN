"""Memlaha — stepped salt gardens under a transverse supply aqueduct."""
from math import pi
import numpy as np
from .coursed import hull
from .kemer import Z, SIDES
from .tuzla import exchange
from .grammar import Bounds, paved_below


COLORS = ((210,100,92,255),(238,160,115,255),(206,194,127,255),(128,188,155,255),
          (70,175,168,255),(55,160,174,255),(40,141,165,255),(40,113,151,255))


def slope(m,x,z,w,y,dy,d,tag):
    m.mesh('faience' if tag=='flow' else 'paving', hull([
        (x+u,y+u*dy-v,z+s*w/2) for u in (0,1) for v in (0,d+u*dy if tag!="flow" else d) for s in SIDES]),memlaha=tag)


def gallery(m,k):
    start,h = 44+12*k,.12+k/2
    for i in range(12):
        x = start+i
        y = h+min(i,8)/16
        dy = (i<8)/16
        for j in range(-2,2):
            if y>.12:
                m.row('wall','x',x+.5,Z+j+.5,1,1,0,y-.12)
            slope(m,x,Z+j+.5,1,y,dy,.12,'grade')
        for s in SIDES:
            z = Z+2.75*s
            m.row('wall','x',x+.5,z,1,1.5,0,y+.18)
            slope(m,x,z,1.5,y+.36,dy,.18,'invert')
            slope(m,x,z,1,y+.56,dy,.2,'flow')
            for t in SIDES:
                if t==1 and i==10:  # lateral offtake into the crystallizer
                    m.row('faience','x',x+.5,z+.625*s,1,.25,y+.36,y+.56,memlaha='sluice')
                else:
                    m.row('wall','x',x+.5,z+t*.625*s,1,.25,y+.36,y+.86)
            if i in (0,1,6,7):
                m.row('column_shaft','x',x+.5,Z+4*s,1,1,0,h+4.5)
        if i in (0,1,6,7):
            m.arch('door_arch','z',Z,x+.5,3.5,h+4.5,.5,f'memlaha.cross.{k}.{i}',1)
            for s in SIDES:
                m.row('wall','x',x+.5,Z+4.25*s,1,.5,h+4.5,h+8.5)
        if i in (1,6):
            m.row('faience','z',Z,x+.5,9,1,h+8.5,h+8.85)
    for s in SIDES:
        for a in (4,9):
            m.row('wall','x',start+a,Z+4*s,4,1,0,h+.8)
        # Leave a spill mouth in the penultimate metre of the curb.
        for a in (4,8.5):
            m.row('wall','x',start+a,Z+4*s,4 if a==4 else 3,1,h+.8,h+1.42)
        m.row('wall','x',start+11.5,Z+4*s,1,1,0,h+1.42)
        m.row('faience','x',start+10.5,Z+4*s,1,1,h+.8,h+1.06,memlaha='outfall')
        for j in range(10):
            z = Z+s*(5+j)
            m.row('wall','x',start+6,z,12,1,0,h+.8)
            for t in SIDES:
                m.row('wall','x',start+6+t*5.75,z,.5,1,h+.8,h+1.42)
            for a in range(11):
                x = start+1+a
                m.add('faience',(x,h+.93,z),(1,.26,1),memlaha='pan')
                m.placements[-1].material = COLORS[k]
                if a%2 and j%3==1 and a<11-k:
                    for level in range(1+(7-k)//2):
                        w = .96-level*.21
                        m.add('paving',(x,h+1.16+.2*level,z),(w,.2,w),memlaha='crystal')
        m.row('wall','x',start+6,Z+s*15,12,1,0,h+1.6)
        for a in range(6):
            m.row('wall','x',start+1+a*2,Z+s*15,1,1,h+1.6,h+2.45,memlaha='merlon')


def header(m):
    for j in range(10):
        z = Z+27-6*j
        for i in range(4):
            x = 140.5+i
            for s in SIDES:
                m.row('wall','z',z+s*2.75,x,.5,1,0,1.68)
            m.arch('door_arch','z',z,x,2.5,1.68,.5,f'memlaha.feed.{j}.{i}',1)
            if i==0 and j in (4,5):
                sign = 1 if j==4 else -1
                for offset,width in ((1,2),(4.75,2.5)):
                    m.row('wall','z',Z+sign*offset,x,width,1,4.68,5.55)
                m.row('faience','z',Z+sign*2.75,x,1.5,1,4.68,4.88,memlaha='mouth')
                continue
            m.row('faience' if i in (1,2) else 'wall','z',z,x,6,1,4.68,
                  4.88 if i in (1,2) else 5.55,memlaha='header')
    for s in SIDES:
        c = 148,Z+23*s
        lights = [(i*pi/4,7,.6,10,.3,f'memlaha.guard.{i}.{s}') for i in range(8)]
        m.curved('wall',c,4,0,12,lights=lights,thick=.8)
        m.radial('faience',c,3.1,4.2,12,12.42)
        m.dome('bath_cap',c,12.42,4,.58,memlaha='watch')


def works(m):
    first = len(m.placements)
    exchange(m)
    for j in range(8):
        gallery(m,j)
    header(m)
    for i in range(24):
        z = Z+11.5+i
        for s in SIDES:
            m.row('paving','x',33+4*s,z,4,1,0,.12,memlaha='jetty')
            m.row('wall','x',33+6*s,z,.6,1,.12,1.28)
        if i<4:
            m.row('paving','x',33,z,4,1,0,.12,memlaha='lip')
        else:
            m.row('faience','x',33,z,4,1,0,.06,memlaha='water')
    from collections import Counter
    totals = Counter()
    for p in m.placements[first:]:
        if 'tuzla' in p.parameters:
            p.parameters['memlaha'] = p.parameters.pop('tuzla')
        if tag := p.parameters.get('memlaha'):
            totals[tag] += 1
            p.parameters['salt_index'] = totals[tag]
    for p in m.placements[first:]:
        if tag := p.parameters.get('memlaha'):
            p.parameters['salt_count'] = totals[tag]


def route():
    for i in range(21,140):
        k,j = divmod(i-44,12)
        yield i+.5,0,.12+(k/2+min(j+1,8)/16 if k>=0 else 0)
    for s in SIDES:
        for i in range(34):
            yield 33+s*min(4,max(0,i-10)),i+.5,.12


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


def intact(ps):
    keys, parts, totals = set(), {}, {}
    for p in ps:
        t = p.parameters
        if t.get('keystone') and t['opening_id'].startswith(('memlaha.', 'tuzla.')):
            keys.add(t['opening_id'])
        if tag := t.get('memlaha'):
            slots = parts.setdefault(tag,set())
            i = t['salt_index']
            if i in slots or not 1 <= i <= totals.setdefault(tag,t['salt_count']):
                return False
            slots.add(i)
    tags = 'pan shell crystal grade floor watch header load invert flow merlon jetty dish chain water beam sluice outfall lip eye mouth entry'
    return len(keys)==116 and set(parts)==set(tags.split()) and all(len(v)==totals[k] for k,v in parts.items())
