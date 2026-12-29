"""Zincir — imperial chain arsenal guarding a navigable water arch."""
from math import pi
import numpy as np
from .kemer import Z, SIDES
from .grammar import Bounds, paved_below


def forge(m):
    c = 33,Z
    lights = [(i*pi/2,.12,2,4,.55,f'zincir.door.{i}') for i in range(4)]
    lights += [(i*pi/16,8,.74,11,.32,f'zincir.light.{i}') for i in range(32)]
    m.curved('wall',c,12,.12,13,lights=lights,thick=1)
    m.radial('faience',c,11,12.3,13,13.5)
    top,r = m.dome('bath_cap',c,13.5,11.94,.92,zincir='hood')
    m.radial('finial',c,r-.45,r+.1,top,top+.6)
    for s in SIDES:
        for x in (28,33,38):
            z = Z+s*7
            for j in (-1,0,1):
                m.row('wall','x',x,z+j,3,1,.12,1)
                m.row('finial','x',x,z+j,3,1,1,1.24,zincir='fire')
                for t in SIDES:
                    m.row('wall','x',x+t*1.25,z+j,.5,1,1.24,2.7)
                m.arch('door_arch','x',x,z+j,1,2.7,.5,f'zincir.fire.{s}.{x}.{j}',1)
                for i in range(5):
                    w = 3-.42*i
                    m.row('wall','x',x,z+j*w/3,w,w/3,4.2+i*.55,4.75+i*.55)
            m.row('column_base','x',x,Z+s*4,1,1,.12,1)
            m.add('finial',(x,1.15,Z+s*4),(1.7,.3,.7),zincir='anvil')


def aqueduct(m):
    for j in range(4):
        z = Z+j-1.5
        m.arch('door_arch','x',81,z,11.45,3,.55,f'zincir.sea.{j}',1)
        for s in SIDES:
            m.row('wall','x',81+11.725*s,z,.55,1,-4.58,3)
            for i in range(3):
                x = 81+s*(16+8*i)
                for t in SIDES:
                    if x == 49 and t == -1:
                        if j == 0:
                            m.row("wall","z",Z,45.275,4,.55,-4.58,.12,zincir="passage")
                            m.arch("door_arch","z",Z,45.275,1.62,2,.38,"zincir.cross",.55)
                            for u in SIDES:
                                m.row("wall","z",Z+u*1.81,45.275,.38,.55,.12,2)
                    else:
                        m.row("wall","x",x+t*3.725,z,.55,1,-4.58,4)
                    m.row('wall','x',x+t*3.725,z,.55,1,8,11)
                for h in (4,11):
                    m.arch('door_arch','x',x,z,3.45,h,.55,f'zincir.bay.{s}.{i}.{j}.{h}',1)
        m.row('paving','x',81,z,72,1,15,15.48)
    for s in SIDES:
        m.row('wall','x',81,Z+s*1.45,72,1.1,15.48,16.7)
        for i in range(36):
            m.row('wall','x',46+2*i,Z+s*1.45,1,.95,16.7,17.55)
    for i in range(72):
        m.add('faience',(45.5+i,15.9,Z),(1,.84,1.8),flume=i)


def docks(m,s):
    for n in range(3):
        x,y = 81+s*(32-8*n),.12-.5*n
        for j in range(14):
            m.row('wall','x',x,Z+2.5+j,8,1,-4.58,y,zincir='quay')
        for i in range(4):
            if n:
                m.row('paving','z',Z+5,x+s*(3.75-.5*i),4,.5,y,y+(4-i)/8,zincir='step')
        for t in SIDES:
            a = x+2*t
            m.row('column_base','x',a,Z+14,1.6,1.6,y,y+.6)
            m.row('finial','x',a,Z+14,.32,.32,y+.6,y+4)
            for h,w in ((1.25,2.6),(3.6,1.8)):
                m.row('finial','x',a,Z+14,w,.35,y+h,y+h+.26,zincir='stock')
            for u in SIDES:
                m.row('finial','x',a+u*1.16,Z+14,.28,.4,y+1.51,y+2.2)
    # Bearing, heel and stone counterweight behind the pivot.
    x = 81+13*s
    m.row('wall','x',x,Z+10,1.8,1.6,-.88,.22)
    m.add('finial',(x,.42,Z+10),(1,.4,1.6),zincir='pivot')
    m.add('column_base',(x+3*s,-.08,Z+10),(1.6,1.4,1.6),zincir='weight')
    for i in range(17):
        a = 81+s*(i+.5)
        m.add('finial',(a,.88,Z+10),(1,.52,.58),arm=(s,i))
        if i%3==1 and i<13:
            m.add('finial',(a,.2075,Z+10),(.18,.825,.18),zincir='hanger')


def links():
    # Orthogonal oblong links; pitch shorter than the inside length.
    for i in range(41):
        x = 81+(i-20)*.6
        def bar(dx,d,w,b):
            if i%2:
                return (x+dx,-.6,Z+10+d),(w,.09,b)
            return (x+dx,-.47+d,Z+10),(w,b,.09)
        for t in SIDES:
            yield bar(0,t*.22,.87,.09)
            yield bar(t*.48,0,.09,.53)


def works(m):
    for x,w,z,d,h in ((0,42,0,74,0),(33,24,Z,24,.12)):
        for j in range(d):
            m.row('wall','x',x,z+j+.5-d/2,w,1,-4.58,h,zincir='bed')
    forge(m)
    for j in range(4):
        m.row("wall","x",49,Z+j-1.5,6.9,1,-4.58,.12,zincir="passage")
    aqueduct(m)
    for s in SIDES:
        docks(m,s)
        x = 81+s*23
        c = x,Z-8
        lights = [(i*pi/8,13,.52,16,.3,f'zincir.watch.{i}.{s}') for i in range(16)]
        m.curved('wall',c,6,-4.58,18,lights=lights,thick=1)
        m.radial('faience',c,5,6.25,18,18.5)
        m.dome('bath_cap',c,18.5,6,.8,zincir='watch')
    for i,(pos,size) in enumerate(links()):
        m.add('finial',pos,size,link=i)
    for i in range(50):
        m.row('faience','x',81,Z-24.5+i,24,1,-4.58,-1.42)
    for p in m.placements:
        x,y,z = p.position
        p.position = x,y+4.58,z


def route():
    for i in range(28):
        yield 21.5+i,0,.12,.49
    for i in range(5):
        yield 49,i+.5,.12,.49
    for s in SIDES:
        for n in range(3):
            for j in range(16):
                yield 81+s*(35.75-8*n-.5*j),5,.12-.5*n+(max(4-j,0)/8 if n else 0),.24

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
    wanted = {('link',i):p for i,(p,_) in enumerate(links())}
    wanted.update({('arm',(s,i)):(81+s*(i+.5),.88,Z+10) for s in SIDES for i in range(17)})
    wanted.update({('flume',i):(45.5+i,15.9,Z) for i in range(72)})
    keys = set()
    counts = dict(weight=2,pivot=2,hanger=8,stock=48,fire=54,anvil=6)
    for p in ps:
        t = p.parameters
        if t.get('keystone') and t['opening_id'].startswith('zincir.'):
            keys.add(t['opening_id'])
        if t.get('zincir') in counts:
            counts[t['zincir']] -= 1
        for tag in ('arm','link','flume'):
            if tag in t:
                pos = wanted.pop((tag,t[tag]),None)
                if pos is None or any(abs(a-b-d)>1e-5 for a,b,d in zip(p.position,pos,(0,4.58,0))):
                    return False
    return not wanted and not any(counts.values()) and len(keys)==139
