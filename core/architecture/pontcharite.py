"""Pont de Charité: two hospital bridges flanking the pilgrims' water stair."""
from math import pi
import numpy as np
from .cathedral import pointed_arc
from .loge import Z, approach
from .ribvault import web_courses
from .stone_routes import blocked

SIDES = (-1, 1)


def extend(c):
    def bed(tag,x,t,y,w,d,h,role='transept'):
        c.ashlar(role,(x,y+h/2,Z+t),(w,h,d),charite=tag)

    def vault(x,t,spring,r,rise):
        arc = pointed_arc(r,rise,16)
        profile = [(1+p/r,spring+h) for p,h in arc[:17]]
        for course,m in web_courses(profile,r,Z+t-r,Z+t+r,.32):
            c.mesh('vault_web',m.apply_translation((x,0,0)),construction='ashlar stack',
                   unit='web',course=course,cell=(x,t,spring))
        for s in SIDES:
            c.rib('vault_rib',[(x+p,spring+h,Z+t+s*p) for p,h in arc],.23,
                  hospital=(x,t,spring,s))
        bed('boss',x,t,spring+rise-.49,1,1,.66,'vault_boss')

    approach(c,bed,3)
    # Open transverse narthex distributing arrivals to either ward.
    bed('porch',39,0,12.85,6,30,.6,'floor')
    for t in range(-15,16,6):
        bed('support',39,t,0,6,1.3,12.85)
        if t<15:
            c.window('nave_arcade',39,0,Z+t+3,6,12.85,6,pi/2,glazed=False)
    for s in SIDES:
        bed('rail',36.25,8.7*s,13.45,.5,12.6,1.2)
        bed('rail',39,14.75*s,13.45,6,.5,1.2)

    outer,inner = (pointed_arc(6-r,8.85-r,32) for r in (0,.44))
    for s in SIDES:
        t = 9*s
        # Ten parallel keyed orders under each ward bay. Outboard spurs
        # continue the springing piers through the eaves to the finials.
        for x in range(42,91,12):
            bed('pier',x,t,0,2.2,12,4)
            for edge in (3*s,15*s):
                bed('respond',x,edge,13.45,1.3,1.3,9)
                bed('impost',x,edge,21.85,1.7,1.7,.6,'pier_capital')
            for i in range(5):
                bed('spur',x,s*15.65,4*i,2.1-.2*i,2.4-.3*i,4)
            c.spire(x,20,Z+15.65*s,1.55,7,'pinnacle')
            bed('nose',x,s*16,0,2.4,2.5,4)
            if x==90:
                continue
            q = x+6
            for row in range(10):
                for i in range(63):
                    a,b = i+int(i>=32),i+2+int(i>=31)
                    c.plate('vault_rib',np.vstack((outer[a:b],inner[a:b][::-1])),
                            1.2,q,4,Z+t-5.4+1.2*row,stream=(s,x,row,i))
            for side in SIDES:
                c.plate('wall_spandrel',np.vstack((outer[:33]*[side,1],[-6*side,8.85])),12,q,4,Z+t)
                for u in (-3,3):
                    c.window('aisle_window',q+u,13.45,Z+t+6*side,6,9,.64,lights=3,
                             glazed=not (side==-s and q+u==81))
                for u in (-4,-2,0,2,4):
                    if side==-s and q==84 and u<0:
                        continue
                    z = t+side*3.9
                    bed('cot',q+u,z,13.45,1.45,2.85,.48,'ridge')
                    bed('linen',q+u,z,13.93,1.4,2.8,.26,'pier_capital')
                    bed('pillow',q+u,z+side*.94,14.19,1.15,.6,.22,'vault_boss')
            bed(('ward',s,x),q,t,12.85,12,12,.6,'floor')
            vault(q,t,22.45,6,7)
        for side in SIDES:
            bed('attic',66,t+6*side,22.45,48,.72,7.6)
        for x in (42,90):
            bed('tympanum',x,t,22.45,.7,12,7.6)
            c.window('clerestory_frame',x,13.45,Z+t,12,9,.7,pi/2,lights=4,glazed=x==90)
            c.plate('facade_gable',[(-6,0),(6,0),(0,7)],.6,x,30.05,Z+t,pi/2)
        for side in SIDES:
            c.tiles('transept_roof',[(0,7),(side*6,0),(side*6,.48),(0,7.48)],48,66,30.05,Z+t,pi/2)

    # The central stair ends at a low four-cell chapel. A roof terrace
    # reunites the wards directly over the ferry embarkation aisle.
    for i in range(60):
        x,y = 42.2+.4*i,13.25-.2*i
        bed(('rise',i),x,0,0,.4,6,y,'floor')
        for s in SIDES:
            bed('guard',x,2.72*s,y,.4,.5,1.15)
    bed('landing',78,0,0,24,6,1.45,'floor')
    bed('terrace',78,0,12.85,24,6,.6,'floor')
    for x in range(66,91,6):
        for s in SIDES:
            c.stack_member('transept',x,1.45,Z+2.78*s,1,1,7.4,'CYLINDER')
            bed('capital',x,2.78*s,8.85,1.58,1.58,.5,'pier_capital')
        if x<90:
            vault(x+3,0,9.35,3,3.18)
    for x in (66,90):
        bed('rail',x,0,13.45,.5,6,1.2)
    # Flat-bottomed river ferry moored broadside, raked stem and stern.
    bed('deck',92,0,1.1,4,10,.35,'ridge')
    for s in SIDES:
        for i in range(3):
            a,b = s*(5+i*.5),s*(5.5+i*.5)
            bed('prow',92,(a+b)/2,1.1+i*.18,4-i,.5,.48,'ridge')
        bed('wale',93.85,s*2.5,1.45,.3,5,.64,'ridge')
        bed('wale',90.15,s*3.25,1.45,.3,3.5,.64,'ridge')
        for t in (2,4):
            bed('thwart',92,s*t,1.45,3.4,.55,.54,'pier_capital')
        for x in (90.15,93.85):
            bed('post',x,s*4.6,1.45,.4,.4,1.28,'ridge')


def route():
    for x in np.arange(8.5,42,.25):
        yield x,0,13.45
    for t in np.arange(-9,9.1,.25):
        yield 39,t,13.45
        yield 81,t,13.45
    for x in np.arange(39,89,.25):
        for s in SIDES:
            yield x,9*s,13.45
    for i in range(60):
        yield 42.2+.4*i,0,13.25-.2*i
    for x in np.arange(66,93,.25):
        yield x,0,1.45


def faults(tri):
    yield from blocked(tri[tri[:,:,0].max(1)>8]-[0,0,Z],route())
