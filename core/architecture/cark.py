"""Çark: recover three successive heads of the Kâğıt supply before the rag vats."""
from copy import copy
from math import cos, sin, pi

import numpy as np
from .kagit import Z, SIDES
from .coursed import Lights


def wheel(m, i, x, y):
    # Two segmental iron tyres, radial spokes and skew buckets on a common axle.
    def piece(profile, offset, width, part, index):
        shape = m.plate([(x+u,y+v) for u,v in profile],width,'x',0,Z+offset)
        m.mesh('cauldron',shape,rotor=(i,part,index,offset))
        m.placements[-1].material = {'bucket':(190,100,37,255),'spoke':(147,77,40,255),
                                     'tyre':(54,66,73,255)}[part]

    for j in range(24):
        a = (j+i/3)*pi/12
        def turn(r,t=0,b=a):
            return r*cos(b)-t*sin(b), r*sin(b)+t*cos(b)
        piece([turn(1.6,-.16),turn(2,.1),turn(2,.2),turn(1.6,-.06)],0,1.04,'bucket',j)
        for s in SIDES:
            piece([turn(1.59),turn(1.84),turn(1.84,0,a+pi/12),turn(1.59,0,a+pi/12)],s*.57,.1,'tyre',j)
            if not j%3:
                piece([turn(.16,-.07),turn(1.6,-.07),turn(1.6,.07),turn(.16,.07)],s*.57,.1,'spoke',j)
    m.row('finial','z',Z,x,3.2,.36,y-.18,y+.18,shaft=i)
    for s in SIDES:
        m.row('column_base','x',x,Z+s*1.3,.64,.6,y-2.2,y-.18)
        m.add('faience',(x,y+.3,Z+s*1.3),(.72,.24,.6),bearing=(i,s))


def tier(m,start,length,span,base,top,radius,name):
    # Each transverse slice has its own keyed ring, bonded spandrels and jambs.
    for j in range(6):
        lights = Lights(base)
        for n in range(length//span):
            lights.arch((n+.5)*span-length/2,radius,base,m.line(top-radius-.4),.38,
                        f'cark.{name}.{j}.{n}','door_arch' if j in (0,5) else 'flue')
        m.wall('wall','x',start+length/2,Z+j-2.5,length,base,top,lights)


def flight(m,s,i,start,end,base,count):
    z = Z+4*s
    run = (end-start)/count
    for n in range(count):
        x = start+run*(n+.5)
        y = base+(6.4 if not i else 4.4)*(n+1)/count
        m.row('wall','z',z,x,2,run,.12,y-.14)
        for side in SIDES:
            m.add('column_base',(x,y-.07,z+side*.5),(run,.14,1),climb=(s,i,n,side))
        m.row('wall','x',x,z+s*1.2,run,.4,.12,y+.84)
    for k in range(4):
        x = end+k+.5
        y = 6.52+4.4*i
        m.row('wall','z',z,x,2,1,.12,y-.4)
        m.row('paving','z',z,x,2,1,y-.4,y,rest=(s,i,k))
        m.row('wall','x',x,z+s*1.2,1,.4,.12,y+1)


def cascade(mosque):
    m = copy(mosque)
    m.T,m.pitch = 1,.44
    for s in SIDES:
        for j in range(3):
            m.row('paving','x',119,Z+s*(3.5+j),58,1,0,.12)
            m.row('paving','x',146,Z+s*(j+.5),72,1,0,.12)
        flight(m,s,0,94,106,.12,36)
        for i in range(3):
            flight(m,s,i+1,110+12*i,118+12*i,6.52+4.4*i,24)
        # Approach balcony over the last bay of the existing leat.
        for j in range(2):
            m.row('paving','x',108,Z+s*(1.5+j),4,1,6.12,6.52)
            z = Z+s*(1.5+j)
            for x in (103,109):
                m.row('wall','x',x,z,1,1,.12,3.12)
            m.arch('door_arch','x',106,z,2.5,3.12,.5,f'balcony.{s}.{j}',thick=1)
    for i in range(3):
        x,y = 110+12*i,6.52+4.4*i
        for j in range(i+1):
            tier(m,x,12,6,.12 if not j else 6.12+4.4*(j-1),6.12+4.4*j,2.35,f'{i}.{j}')
        wheel(m,i,x+9.5,y+2.2)
    for j,(span,base,top,r) in enumerate([(12,.12,9.32,5.22),(6,9.32,15.32,2.42),(3,15.32,19.32,1.07)]):
        tier(m,146,36,span,base,top,r,f'high.{j}')
    for n in range(72):
        y = 6.52+4.4*min(3,n//12)
        for s in SIDES:
            for j in range(3):
                m.add('faience' if not j else 'paving',(110.5+n,y-.2,Z+s*(j+.5)),(1,.4,1),race=(n,j,s))
            m.add('wall',(110.5+n,y+.4,Z+s*.85),(1,.8,.3),bank=(n,s))
            if n>=36:
                for k in range(2):
                    m.add('wall',(110.5+n,y+.25+.5*k,Z+s*2.8),(1,.5,.4),guard=(n,s,k))
                if n%2:
                    m.add('wall',(110.5+n,y+1.35,Z+s*2.8),(1,.7,.4),tooth=(n,s))
            if n in (12,24,36):
                m.add('faience',(109.35+n,y-.2,Z+s*.5),(1.3,.4,1),pour=(n,s))
                m.add('wall',(109.35+n,y+.4,Z+s*.85),(1.3,.8,.3))


def intact(ps):
    keys = {p.parameters['opening_id'] for p in ps if p.parameters.get('keystone')}
    tiers = [(f'{i}.{j}',2) for i in range(3) for j in range(i+1)]
    tiers += [(f'high.{j}',3*2**j) for j in range(3)]
    if not all(f'cark.{name}.{j}.{n}' in keys for name,count in tiers for j in range(6) for n in range(count)):
        return False
    for tag,count in [('rotor',264),('bearing',6),('race',432),('bank',144),('guard',144),
                      ('tooth',36),('pour',6),('climb',432)]:
        if len({p.parameters[tag] for p in ps if tag in p.parameters}) != count:
            return False
    return all(sum(tag in p.parameters for p in ps)==count for tag,count in [('shaft',9),('rest',64)])


def faults(boxes):
    b = np.asarray(boxes)-(0,0,Z)
    b = b[b[:,1,0]>89]
    def hit(x,y,z,w,d,h=2):
        return np.any(np.all((b[:,0] < (x+w,y+h,z+d)) & (b[:,1] > (x-w,y,z-d)),axis=1))
    for i in range(3):
        if hit(152+12*i,.13,0,3.6,2.99,3.1):
            yield 'viaduct',i
        if hit(113+12*i,.13,0,1.6,2.99,2.86):
            yield 'cascade',i
        if hit(113.5+12*i,6.53+4.4*i,0,3.49,.66,.74):
            yield 'tail',i
    if hit(163,19.73,0,18.25,.66,.74):
        yield 'head'
    for s in SIDES:
        if hit(92,.13,4*s,1.99,.8):
            yield 'approach',s
        for i in range(4):
            x = 106+12*i
            y = 6.53+4.4*i
            count,run,rise = (24,8,4.4) if i else (36,12,6.4)
            for n in range(count):
                if hit(x-(n+.5)*run/count,y-rise*n/count,s*4,.16,.85):
                    yield 'rise',s,i,n
            if hit(x+2,y,3.1*s,1.9,1.72) or hit(x+(20 if i==3 else 2),y,s*2,19.9 if i==3 else 1.9,.47):
                yield 'inspection',s,i
