"""The Great Drain: a transverse necessary house straddling the abbey tailrace."""
from math import pi, sin, cos
import numpy as np
from core.architectural_geometry import extrude_profile
from .abbey import entrance
from .cathedral import pointed_arc
from .historic import sector_mesh


def site(c):
    x,z = entrance(c)
    return x+9.6,z-24


def drains(c):
    x,z = site(c)

    def block(part,u,v,y,w,d,h,role='cloister_pier'):
        c.ashlar(role,(x+u,c.b+y+h/2,z+v),(w,h,d),register=part)

    def barrel(part,start,n,v,y,r,h,t):
        a,b = (pointed_arc(r+k,h+k,10) for k in (0,t))
        for i in range(20):
            if i==10:
                continue
            j = i+3 if i==9 else i+2
            for ring in range(n):
                m = extrude_profile(np.vstack((a[i:j],b[i:j][::-1])),.6)
                m.apply_transform([[0,0,1,x+start+.6*ring+.3],[0,1,0,c.b+y],
                                   [-1,0,0,z+v],[0,0,0,1]])
                c.mesh('cloister_rib',m,construction='ashlar stack',register=part,
                       ring=ring,course=i,unit='key' if i==9 else 'wedge')
        return a

    # Twelve weirs fall eastwards. Open central reach receives the drops;
    # the two covered lengths share their abutments with the end gables.
    for i in range(12):
        u = -13.2+2.4*i
        block('invert',u,-1,-c.b,2.4,1.6,c.b+1.2-.1*i,'chapter_slate')
        for s in (-1,1):
            block('bank',u,-1+s*1.1,-c.b,2.4,.6,c.b+2)
            if 3<=i<9:
                block('wall',u,-1+s*1.1,2,2.4,.6,1.96)
    for start in (-14.4,7.2):
        barrel('race',start,12,-1,2,.8,1.1,.4)

    # A short bridge over the service aisle. Floor strips break around each shaft.
    for s in (-1,1):
        block('bridge_leg',s*1.1,3.6,-c.b,.4,2.4,3.96+c.b)
        block('parapet',s*1.1,3.6,4.32,.4,2.4,.96)
    block('bridge',0,3.6,3.96,2.6,2.4,.36,'cloister_floor')
    for i in range(8):
        u = -5.775+i*1.65
        block('aisle',u,1,3.96,1.65,2.8,.36,'cloister_floor')
        block('back',u,-1.95,3.96,1.65,.9,.36)
        for s in (-1,1):
            block('cheek',u+s*.5525,-.95,3.96,.545,1.1,.36)
            block('seat',u+s*.52,-1,4.32,.48,.96,.46)
            block('rim',u,-1+s*.38,4.32,.56,.2,.46)
    for i in range(1,8):
        block('screen',-6.6+i*1.65,-.9,4.32,.18,1.8,1.85)
    for i in range(6):
        u = -6+i*2.4
        block('arcade_base',u,2.1,-c.b,2.4,.6,c.b)
        c.arch('cloister_portal',x+u,c.b,z+2.1,2.4,3.56,.6,.26)
        c.portal_infill(x+u,z+2.1,2.4,3.56,1.2,c.b+3.96,depth=.6)
        for s in (-1,1):
            if s==1 and i in (2,3):
                continue
            block('sill',u,s*2.1,4.32,2.4,.6,1)
            c.window('clerestory_frame',x+u,c.b+5.32,z+s*2.1,2.4,2.4,.6)
    c.arch('cloister_portal',x,c.b+4.32,z+2.1,2.6,3.4,.6,.23)
    for s in (-1,1):
        block('jamb',s*1.85,2.1,4.32,1.1,.6,3.4)
    arc = barrel('necessary',-7.2,24,0,7.72,1.8,2.4,.6)
    for s in (-1,1):
        u = s*6.9
        block("end_flag",u,0,3.96,.6,4.8,.36)
        block('gable',u,0,4.32,.6,3.6,1)
        c.window('clerestory_frame',x+u,c.b+5.32,z,3.6,2.4,.6,pi/2,lights=3)
        for half in (arc[:11],arc[10:]):
            c.plate('wall_spandrel',np.vstack((half,[0,0])),.6,x+u,c.b+7.72,z,pi/2)

    # Freestanding two-tier lavabo, accessible from all four garth walks.
    X,Z = entrance(c)
    block('garth',-9.6,32.5,-c.b,8.3,8.3,c.b,'cloister_floor')
    for i in range(12):
        a = i*pi/6
        for j,(r,R,y,h,t,T) in enumerate([(.04,1.6,0,.27,.04,1.6),(1.32,1.6,.27,.55,1.66,1.9),
                                          (.04,.42,.27,.525,.04,.36),(.04,.36,.795,.525,.04,.3),(.04,.3,1.32,.22,.04,.92),
                                          (.7,.92,1.54,.32,.86,1.06)]):
            m = sector_mesh(X,Z+8.5,r,R,a,a+pi/6,c.b+y,c.b+y+h,t,T,segments=1)
            c.mesh('pier_capital',m,register='lavabo',course=j,construction='ashlar stack',unit='facet')
        if not i%2:
            block('spout',-9.6+1.04*cos(a),32.5+1.04*sin(a),1.62,.26,.26,.14,'chapter_slate')


def faults(c,boxes):
    x,z = site(c)
    lo,hi = np.asarray(boxes).transpose(1,0,2)-[x,c.b,z]

    def probe(u,v,y,w,d,h):
        if ((lo<[u+w,y+h,v+d]) & (hi>[u-w,y+.001,v-d])).all(1).any():
            yield 'blocked',u,v
        if not ((abs(hi[:,1]-y)<1e-5) & (lo[:,0]<=u+1e-5) & (hi[:,0]>=u-1e-5)
                & (lo[:,2]<=v+1e-5) & (hi[:,2]>=v-1e-5)).any():
            yield 'missing bed',u,v

    for i in range(12):
        yield from probe(-13.2+2.4*i,-1,1.2-.1*i,1.199,.46,.7)
    for i in range(8):
        u = -5.775+1.65*i
        # A shaft can straddle a weir: check both bed elevations independently.
        for k in range(3,9):
            a,b = max(u-.24,-14.4+2.4*k),min(u+.24,-12+2.4*k)
            if b>a:
                y = 1.2-.1*k
                yield from probe((a+b)/2,-1,y,(b-a)/2-1e-4,.24,4.8-y)
        yield from probe(u*.94,.83,4.32,.78,.46,2.06)
    for v in np.arange(1.25,5.6,.5):
        yield from probe(0,v,4.32,.45,.25,2.06)
    for s in (-1,1):
        for i in range(-3,4):
            yield from probe(-9.6+s*3,32.5+i,0,.44,.44,2.05)
            yield from probe(-9.6+i,32.5+s*3,0,.44,.44,2.05)
