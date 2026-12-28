"""Great Peter: three groined mould bays and a high delivery arcade."""
from math import pi
import numpy as np
import trimesh

from .abbey_tower import site
from .cathedral import pointed_arc
from .ribvault import web_courses


def high_door(c,x,z,depth):
    y = c.b+4.32
    c.arch('cloister_portal',x,y,z,2.6,3.4,depth,.21)
    arc = pointed_arc(1.3,1.7,c.segments)+[0,1.7]
    for s in (-1,1):
        curve = [(s*abs(a),b) for a,b in arc[:c.segments+1]]
        c.plate('wall_spandrel',[(4*s,0),(1.3*s,0),*curve,(0,3.68),(4*s,3.68)],depth,x,y,z)


def mould_house(c):
    x,z = site(c)
    def stone(part,u,v,y,w,d,h,role='cloister_pier'):
        c.ashlar(role,(x+u,c.b+y+h/2,z+v),(w,h,d),register=part)

    # Retaining walls continue below the flags. The west flight descends
    # inside the lining, leaving a clear landing across the north end.
    floor = 'cloister_floor'
    stone('footing',0,0,-2.52,8.5,8.5,2.52-c.b)
    for i in range(14):
        stone('approach',0,-66.85+.3*i,-2.52,3.6,.3,.18*(i+1),floor)
    from .vesper import casting_yard
    casting_yard(c,stone)
    stone('causeway',0,-8.925,-2.52,2.84,9.35,2.52,floor)
    for s in (-1,1):
        stone('foundation',0,-26.2+s*8,-2.52,7.2,9.2,2.52-c.b)
        stone('foundation',s*4.1,-26.2,-2.52,1,25.2,2.52-c.b)
        stone('foundation',s*3.3,-26.2,-2.52,.6,6.8,2.52-c.b)
    for s in (-1,1):
        stone('apron',0,-26.2+s*7.7,-c.b,9.2,9.8,c.b,floor)
        stone('walk',s*3.5,-26.2,-c.b,2.2,5.6,c.b,floor)
        stone('lining',s*2.7,-26.2,-2.16,.6,5.6,2.16-c.b)
        stone('lining',0,-26.2+s*3.1,-2.16,6,.6,2.16-c.b)
    stone('pit',0,-26.2,-2.52,6,6.8,.36,floor)
    for i in range(12):
        stone('pit_step',-1.75,-28.85+.3*i,-2.16,1.3,.3,.18*(12-i),floor)
    for i in range(24):
        stone('lift_step',3.2,-24.85+.3*i,0,1.6,.3,.18*(i+1),floor)
    stone('landing',0,-16,3.96,8,3.6,.36,floor)
    for s in (-1,1):
        stone('landing_pier',s*1.85,-16,0,.5,3.6,3.96)
        stone('rail',s*1.2,-8.8,4.32,.24,9.6,.96)
        for j in range(3):
            v = -5.6-3.2*j
            c.arch('cloister_portal',x+s,c.b,z+v,2.4,3.5,.62,.2,pi/2)
            c.portal_infill(x+s,z+v,2.4,3.5,1.6,c.b+3.96,pi/2,.62)
    stone('bridge',0,-8.8,3.96,2.8,9.6,.36,floor)
    high_door(c,x,z-13.9,.6)
    for v,h in [(-13.9,4.32),(-38.5,8)]:
        c.arch('cloister_portal',x,c.b,z+v,3,3.6,.6,.25)
        c.portal_infill(x,z+v,3,3.6,4,c.b+h,depth=.6)

    spring = c.b+8
    arc = pointed_arc(4,5,12)
    profile = [(1+a/4,spring+b) for a,b in arc[:13]]
    for j in range(3):
        v = -34.2+8*j
        for course,m in web_courses(profile,4,z+v-4,z+v+4,.26):
            m.apply_translation((x,0,0))
            c.mesh('cloister_web',m,construction='ashlar stack',unit='web',
                   register='mould_web',cell=j,course=course)
        for s in (-1,1):
            for half in (arc[:13],arc[12:]):
                c.rib('cloister_rib',[(x+a,spring+b,z+v+s*a) for a,b in half],.21)
            stone('dado',4.3*s,v,0,.6,8,2)
            for k in (-1,1):
                stone('jamb',4.3*s,v+3.25*k,2,.6,1.5,6)
            c.window('clerestory_frame',x+4.3*s,c.b+2,z+v,5,6,.6,pi/2,lights=4)
            for half in (arc[:13],arc[12:]):
                c.plate('wall_spandrel',np.vstack((half,[0,0])),.6,x+4.3*s,spring,z+v,pi/2)
        stone('boss',0,v,12.58,.72,.72,.55,'pier_capital')
    for j in range(4):
        v = -38.2+j*8
        c.rib('cloister_rib',[(x+a,spring+b,z+v) for a,b in arc],.23)
        for s in (-1,1):
            for i in range(4):
                d = 2-.42*i
                stone('spur',s*(4.6+d/2),v,2*i,d,1,2,'cloister_spur')
            c.profiled_prism('pinnacle',x+4.9*s,spring,z+v,.6,.6,3)
    for v in (-38.5,-13.9):
        for half in (arc[:13],arc[12:]):
            c.plate('wall_spandrel',np.vstack((half,[0,0])),.6,x,spring,z+v)

    # Hollow casting with stepped sound bow and three raised inscription bands.
    section = [(0,2.1),(.38,2.1),(.56,1.92),(.82,.74),(1.19,.18),(1.22,0),
               (1.44,0),(1.44,.16),(1.13,.54),(1.17,.58),(1.12,.64),(.99,.78),
               (.8,1.64),(.85,1.68),(.78,1.74),(.75,1.87),(.8,1.93),(.73,1.98),
               (.69,2.12),(.42,2.29),(0,2.29),(0,2.1)]
    bell = trimesh.creation.revolve(section,sections=64)
    bell.apply_scale(.54)
    stone("casting_stool",.52,-26.2,-2.16,1.72,1.72,1.09)
    bell.apply_transform(trimesh.transformations.rotation_matrix(-pi/2,[1,0,0]))
    bell.apply_translation((x+.52,c.b-1.07,z-26.2))
    c.mesh('bell',bell,register='peter')
    for v in (-27.4,-25,-17):
        c.add('bell_beam',(x,c.b+7.65,z+v),(8.6,.4,.38))
    c.add('bell_beam',(x+.52,c.b+7.25,z-21.9),(.32,.4,12))
    for s in (-1,1):
        c.add('bell_beam',(x+.52,c.b+3.8,z-26.2+s*.26),(.075,6.5,.075))
    c.add('bell_beam',(x+.52,c.b+.39,z-26.2),(.32,.34,.8))


def faults(c,boxes):
    x,z = site(c)
    lo,hi = np.asarray(boxes).transpose(1,0,2)-[x,c.b,z]
    def check(u,v,y,w=.45,d=.14):
        if ((lo<[u+w,y+2.02,v+d]) & (hi>[u-w,y+.001,v-d])).all(1).any():
            yield 'blocked',u,v
        if not ((abs(hi[:,1]-y)<1e-5) & (lo[:,0]<=u+1e-5) & (hi[:,0]>=u-1e-5)
                & (lo[:,2]<=v+1e-5) & (hi[:,2]>=v-1e-5)).any():
            yield 'unsupported',u,v
    for i in range(12):
        yield from check(-1.75,-28.85+.3*i,-.18*i)
    for i in range(24):
        yield from check(3.2,-24.85+.3*i,.18*(i+1))
    for v in np.arange(-38.6,-30,.25):
        yield from check(0,v,0)
    for u in np.arange(-1.75,3.3,.25):
        yield from check(u,-30,0)
    for v in np.arange(-30,-25,.25):
        yield from check(3.2,v,0)
    for u in np.arange(-1.75,1,.25):
        yield from check(u,-24.15,-2.16)
    for u in np.arange(0,3.3,.25):
        yield from check(u,-17,4.32)
    for v in np.arange(-17,-2.4,.25):
        yield from check(0,v,4.32,.7)
