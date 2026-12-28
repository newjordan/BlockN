"""Kâğıt: a high forked leat pours into two rag vats under one great lantern."""
from copy import copy
from math import cos, pi, sin

import numpy as np
from .coursed import Lights, hull

Z = -23.4
SIDES = (-1, 1)
BAYS = range(38, 63, 6)


def hall(m):
    for s in SIDES:
        for axis, center, cross in [('x',50,Z+s*10), ('z',Z,50+s*10)]:
            lights = Lights(.12)
            if axis == 'z' and s == 1:
                lights.arch(0,1.4,6.12,8,.38,'paper.inlet','door_arch')
            else:
                lights.arch(0,1.8,.12,4,.48,f'paper.{axis}.{s}','door_arch')
            for i in (-7,-4,4,7):
                for sill in (1.6,7):
                    lights.arch(i,.8,sill,sill+2.4,.28,f'paper.{axis}.{s}.{i}.{sill}','window_arch')
            m.wall('wall',axis,center,cross,19 if axis=='x' else 21,.12,12,lights)

    def edge(i,j):
        u,v = cos(pi*i/40),sin(pi*i/40)
        scale = (1-j/8)/max(abs(u),abs(v))+j/8
        return [(50+u*r*scale,12+.45*j,Z+v*r*scale) for r in (9.5,10.5)]

    for i in range(80):
        for j in range(8):
            m.mesh('wall',hull([p for a in (i,i+1) for b in (j,j+1) for p in edge(a,b)]),
                   paper_sail=(i,j))
    lights = [(i*pi/12,16,.75,18,.3,f'paper.light.{i}') for i in range(24)]
    m.curved('wall',(50,Z),10.5,15.6,19.5,lights=lights)
    m.radial('faience',(50,Z),9.5,10.7,19.5,20)
    top,r = m.dome('bath_cap',(50,Z),20,10.35,.68,paper_dome=True)
    m.add('faience',(50,top+.18,Z),(2*r,.36,2*r),paper_key=True)
    m.row('finial','x',50,Z,.26,.26,top+.36,top+2)


def feed(m):
    for i in range(9):
        x = 61+6*i
        m.row('wall','z',Z,x,2,1,.12,3.12)
        if i<8:
            for s in SIDES:
                m.arch('door_arch','x',x+3,Z+s*.5,2.5,3.12,.5,f'leat.{i}.{s}',thick=1)
    for s in SIDES:
        # Interior transfer arch and transverse header; the two ends are open falls.
        m.arch('door_arch','x',57,Z+s*.5,2.1,3.62,.4,f'transfer.{s}',thick=1)
        m.row('wall','x',54,Z+s*3,2,1,.12,3.12)
        m.row('wall','x',55,Z+s*.5,1,1,.12,3.62)
        m.arch('door_arch','z',Z,54+s*.5,2.5,3.12,.5,f'fork.{s}',thick=1)
        for i in range(55):
            m.add('faience',(55.5+i,6.32,Z+s*.5),(1,.4,1),leat=(s,i))
            m.add('wall',(55.5+i,6.87,Z+s*.85),(1,.7,.3),lip=(s,i))
        for i in range(5):
            m.add('faience',(54,6.32,Z+s*(i+.5)),(2,.4,1),branch=(s,i))
            for d in SIDES:
                if i or d<0:
                    m.add('wall',(54+d*.85,6.87,Z+s*(i+.5)),(.3,.7,1))
        m.radial('wall',(54,Z+s*5),1.85,2.3,.12,1.37,vat=s)
        m.radial('faience',(54,Z+s*5),1.8,2.38,1.37,1.6,rim=s)


def stocks(m,s):
    z = Z+5*s
    for x in (42,49):
        m.row('column_base','z',z,x,1.8,.6,.12,5.6)
    for d in SIDES:
        for h in (2.7,5.4):
            m.row('cauldron','x',45.5,z+d*.34,6.4,.32,h-.2,h+.2)
        m.row('wall','x',45.5,z+d*.76,6.4,.28,.12,1.14)
    for i in range(6):
        x = 43+i
        y = .32+.28*((i+3*s)%4)
        m.add('cauldron',(x,y+.36,z),(.79,.72,1.14),beater=(s,i))
        m.row('finial','x',x,z,.3,.36,y+.72,6+y)
        m.add('faience',(x,6.13+y,z),(.58,.26,.64),collar=(s,i))


def court(m,s):
    for x in range(35,66,6):
        m.row('wall','z',Z+s*19,x,10,1,.12,2.5)
        if x in (35,65):
            m.row('wall','z',Z+s*19,x,10,.4,5.9,6.92)
    for x in BAYS:
        for i in range(10):
            z = Z+s*(14.5+i)
            m.arch('door_arch' if i in (0,9) else 'flue','x',x,z,2.5,2.5,.5,
                   f'dryer.{s}.{x}.{i}',thick=1)
            m.row('paving','x',x,z,6,1,5.5,5.9)
        m.row('wall','x',x,Z+s*23.75,6,.5,5.9,6.92)
        if x!=44:
            m.row('wall','x',x,Z+s*14.25,6,.5,5.9,6.92)
        # Open frames with individual sheets hung clear of the deck.
        for d in SIDES:
            m.row('column_base','x',x+d*2.35,Z+s*21,.32,.44,5.9,9)
        m.row('cauldron','x',x,Z+s*21,5.2,.25,9,9.25)
        for i in range(-2,3):
            m.add('paving',(x+.85*i,8.12,Z+s*21),(.76,1.76,.07),sheet=(s,x,i))
    for n in range(32):
        x,y = 32.92+.32*n,.12+5.78*(n+1)/32
        m.row('wall','z',Z+s*12.25,x,2.5,.32,.12,y-.15)
        for d in SIDES:
            m.add('column_base',(x,y-.075,Z+s*12.25+d*.625),(.32,.15,1.25),dry_step=(s,n,d))
    for d in SIDES:
        m.row('wall','z',Z+s*12.5,44+d*.5,3,1,.12,5.9)


def mill(mosque):
    m = copy(mosque)
    m.T,m.pitch = 1,.45
    for i in range(-24,24):
        m.row('paving','x',48,Z+i+.5,36,1,0,.12)
        if abs(i+.5)<3:
            m.row('paving','x',25.5,Z+i+.5,9,1,0,.12)
            m.row('paving','x',88,Z+i+.5,44,1,0,.12)
    hall(m)
    feed(m)
    for s in SIDES:
        stocks(m,s)
        court(m,s)


def intact(ps):
    keys = {p.parameters['opening_id'] for p in ps if p.parameters.get('keystone')}
    wanted = {'paper.gate','paper.inlet','paper.z.-1',*(f'paper.light.{i}' for i in range(24))}
    for s in SIDES:
        wanted.update([f'paper.x.{s}',f'transfer.{s}',f'fork.{s}'])
        wanted.update(f'leat.{i}.{s}' for i in range(8))
        wanted.update(f'dryer.{s}.{x}.{i}' for x in BAYS for i in range(10))
    if not wanted <= keys:
        return False
    for tag,count in [('paper_key',1),('paper_sail',640),('leat',110),('lip',110),('branch',10),
                      ('dry_step',128),('sheet',50),('beater',12),('collar',12)]:
        if len({p.parameters[tag] for p in ps if tag in p.parameters}) != count:
            return False
    for part in ('vat','rim','paper_dome'):
        courses = {}
        for p in ps:
            if part in p.parameters:
                key = p.parameters[part],p.parameters['course']
                courses[key] = courses.get(key,0)+1
        if not courses or len(set(courses.values())) != 1:
            return False
    return True


def faults(boxes):
    b = np.asarray(boxes)
    def hit(x,y,z,w,d,h=2):
        return np.any(np.all((b[:,0] < (x+w,y+h,Z+z+d)) & (b[:,1] > (x-w,y,Z+z-d)),axis=1))
    if hit(36,.13,0,18,.65) or hit(50.4,.13,0,1,10.95,3):
        yield 'procession'
    if hit(82,6.53,0,27.99,.64,.65) or hit(54,6.53,0,.64,4.99,.65):
        yield 'leat'
    for i in range(8):
        if hit(64+6*i,.13,0,1.8,2.9,4):
            yield 'span',i
    for s in SIDES:
        if hit(54,.13,s*5.7,.6,.58,7):
            yield 'fall',s
        if hit(47,.13,s*8.4,6,.68) or hit(32,.13,s*6,.7,7):
            yield 'approach',s
        for n in range(32):
            if hit(32.92+.32*n,.13+5.78*(n+1)/32,s*12.25,.15,1):
                yield 'rise',s,n
        if hit(44,5.91,s*14.5,.85,3.4) or hit(50,5.91,s*18,14,1):
            yield 'drying',s
        for x in BAYS:
            if hit(x,.13,s*19,1.65,4.99,3.7):
                yield 'store',s,x
