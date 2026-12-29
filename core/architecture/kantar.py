"""Kantar Han — caravan scales and the hydraulic porter of the east pass."""
from collections import Counter
from math import cos, sin, pi
import numpy as np
from .kemer import Z, SIDES
from .grammar import Bounds, paved_below


def khan(m):
    m.row('paving','z',Z,21.5,4,1,0,.12,kantar='entry')
    c = 33,Z
    for j in range(22):
        m.row('paving','x',33,Z+j-10.5,22,1,0,.12,kantar='floor')
    lights = [(i*pi/2,.12,2,4,.5,f'kantar.portal.{i}') for i in range(4)]
    lights += [(i*pi/16,8,.69,11,.3,f'kantar.light.{i}') for i in range(32)]
    m.curved('wall',c,11,.12,13,lights=lights,thick=1)
    m.radial('faience',c,10,11.3,13,13.5)
    top,r = m.dome('bath_cap',c,13.5,10.9,1,kantar='shell')
    m.radial('finial',c,r-.45,r+.1,top,top+.4,kantar='eye')
    # Four balances, each hung above two graduated stone pans.
    for s in SIDES:
        for t in SIDES:
            x,z = 33+4*s,Z+5*t
            m.row('column_base','x',x,z,1.3,1.3,.12,.62)
            m.row('column_shaft','x',x,z,.46,.46,.62,5)
            m.row('finial','x',x,z,5,.24,5,5.25,kantar='beam')
            for k in SIDES:
                a = x+k*2
                for h in SIDES:
                    m.row('finial','x',a,z+h*.7,.07,.07,1,5,kantar='chain')
                m.row('finial','z',z,a,1.6,.15,4.85,5)
                m.row('faience','x',a,z,1.6,1.6,.8,1,kantar='pan')
                for j in range(1 if k==s else 3):
                    m.row('column_base','x',a,z,1.2-.3*j,1,1+.35*j,1.35+.35*j)


def court(m,n):
    x,y = 44+n*18,.12+n
    for j in range(24):
        m.row('wall','x',x+7,Z+j-11.5,14,1,-4.58,y-.25)
        m.row('paving','x',x+7,Z+j-11.5,14,1,y-.25,y,kantar='court')
    for j in range(8):
        m.row('wall','z',Z,x+14.25+j*.5,4,.5,-4.58,y+(j+1)/8,kantar='rise')
    for s in SIDES:
        for u in range(4):
            if s==1 and n==2:
                m.row('wall','z',Z+7,x+14.5+u,10,1,-4.58,3.12)
                m.row('faience','z',Z+4,x+14.5+u,2,1,3.12,3.72,kantar='source')
                for a,w in ((2.5,1),(8.5,7)):
                    m.row('wall','z',Z+a,x+14.5+u,w,1,3.12,4.32)
            else:
                m.row('wall','z',Z+s*7,x+14.5+u,10,1,-4.58,y+2)
        m.row('wall','x',x+7,Z+s*11.5,14,1,y,y+7)
        for j in range(3):
            a = x+(j+.5)*14/3
            z = Z+s*7
            for t in SIDES:
                m.row('column_shaft','x',a+t*(2+1/6),z,1/3,1,y,y+4)
            m.arch('door_arch','x',a,z,2,y+4,1/3,f'kantar.stall.{n}.{s}.{j}',1)
            for k in range(5):
                m.row('paving','x',a,z+s*k,14/3,1,y+19/3,y+7,kantar='roof')
            for k in (-1,0,1):
                m.row('wall','x',a+k*1.55,z,1,1,y+7,y+8,kantar='tooth')
            for t in SIDES:
                m.row('wall','z',z+s*2,a+t*2,4,.35,y,y+1.6)
            m.ring_boxes('column_base',a,Z+s*10,1.55,.7,.2,y,y+.9)
            m.row('faience','x',a,Z+s*10,2.7,1,y,y+.78,kantar='trough')


def porter(m):
    # Undershot wheel and winding drum keyed to the same transverse shaft.
    x,y = 116,5.62
    for j in range(24):
        def point(r,t=0,a=j*pi/12):
            return r*cos(a)-t*sin(a),y+r*sin(a)+t*cos(a)
        def segment(r,R,z,w,tag):
            b = (j+1)*pi/12
            poly = [point(r),point(R),point(R,0,b),point(r,0,b)]
            m.mesh('finial',m.plate(poly,w,'x',x,Z+z),kantar=tag)
        for side in SIDES:
            segment(.16,.75,9+.5*side,1,'drum')
        for s in SIDES:
            segment(1.86,2.14,4+.68*s,.14,'rim')
        blade = [point(1.89,-.2),point(2.36,.09),point(2.36,.23),point(1.89,-.06)]
        m.mesh('cauldron',m.plate(blade,1.24,'x',x,Z+4),kantar='blade')
        if not j%3:
            for z,R in ((3.45,1.95),(4.55,1.95),(9,.21)):
                poly = [point(0,-.07),point(R,-.07),point(R,.07),point(0,.07)]
                m.mesh('finial',m.plate(poly,.14,'x',x,Z+z),kantar='spoke')
    m.row('finial','z',Z+6.5,x,9,.32,y-.16,y+.16,kantar='shaft')
    for z in (2.5,5.5,10.5):
        m.row('column_base','x',x,Z+z,.9,.75,4.32 if z<6 else -4.58,y-.16,kantar='bearing')
    for s in SIDES:
        z = Z+9+s*.65
        m.row('finial','x',x+.75,z,.08,.08,.8,y,kantar='rope')
        m.row('finial','x',x+.75,z,2,.14,.65,.8)
        for t in SIDES:
            m.row('finial','x',x+.75+t*.94,z,.12,.12,-1.5,.65)
    m.row('column_base','x',x+.75,Z+9,2,1.4,-1.8,-1.5,kantar='cage')
    for j in range(3):
        m.row('paving','x',x+.75,Z+9,1.5,1,-1.5+.5*j,-1+.5*j,kantar='load')


def passway(m):
    for j in range(8):
        z = Z+j-1.5
        for i in range(4):
            a = 102.5+9*i
            for s in SIDES:
                m.row('wall','x',a+4.2*s,z,.6,1,-4.58,-1.88)
            m.arch('door_arch','x',a,z,3.9,-1.88,.6,f'kantar.pass.{j}.{i}',1)
            m.row('paving','x',a,z,9,1,2.62,3.12,kantar='road')
        if j in (5,6):
            m.row('faience','x',116,z,36,1,3.12,3.72,kantar='flow')
        if j in (0,4,7):
            m.row('wall','x',116,z,36,1,3.12,4.32,kantar='rail')
    porter(m)
    for s in SIDES:
        c = 140,Z+s*8
        lights = [(i*pi/6,8,.6,11,.3,f'kantar.watch.{s}.{i}') for i in range(12)]
        m.curved('wall',c,6,-4.58,14,lights=lights,thick=1)
        m.radial('faience',c,5,6.2,14,14.5)
        m.dome('bath_cap',c,14.5,6,.86,kantar='cap')
    for j in range(4):
        m.row('wall','x',140,Z+j-1.5,12,1,-4.58,3.12,kantar='gate')


def works(m):
    start = len(m.placements)
    khan(m)
    for i in range(3):
        court(m,i)
    passway(m)
    for x,w,z,d,top in ((0,42,0,74,0),(32.5,23,Z,22,0)):
        for j in range(d):
            m.row('wall','x',x,z+j+.5-d/2,w,1,-4.58,top)
    for p in m.placements:
        x,y,z = p.position
        p.position = (x,y+4.58,z)
    counts = Counter()
    for p in m.placements[start:]:
        if tag := p.parameters.get('kantar'):
            counts[tag] += 1
            p.parameters['han_id'] = counts[tag]
    for p in m.placements[start:]:
        if tag := p.parameters.get('kantar'):
            p.parameters['han_size'] = counts[tag]


def route():
    for i in range(23):
        yield 21.5+i,0,.12,.49
    for n in range(3):
        for j in range(14):
            yield 44.5+n*18+j,0,.12+n,.49
        for j in range(8):
            yield 58.25+n*18+j*.5,0,.12+n+(j+1)/8,.24
    for j in range(48):
        yield 98.5+j,0,3.12,.49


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
        if t.get('keystone') and t['opening_id'].startswith('kantar.'):
            keys.add(t['opening_id'])
        if tag := t.get('kantar'):
            slots = parts.setdefault(tag,set())
            i = t['han_id']
            if i in slots or not 1 <= i <= totals.setdefault(tag,t['han_size']):
                return False
            slots.add(i)
    tags = "entry floor shell eye beam chain pan court rise roof tooth trough drum rim blade spoke shaft bearing rope cage load road source flow rail cap gate"
    return len(keys)==110 and set(parts)==set(tags.split()) and all(len(v)==totals[k] for k,v in parts.items())
