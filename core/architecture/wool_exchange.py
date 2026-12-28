"""Golden Fleece: three market barrels below a two-aisle guild court."""
from math import pi
import numpy as np
from core.architectural_geometry import extrude_profile
from .abbey_tower import site as tower
from .cathedral import pointed_arc
from .ribvault import web_courses


def site(c):
    x,z = tower(c)
    return x,z-26


def exchange(c):
    x,z = site(c)
    floor = 'cloister_floor'
    def stone(part,u,v,y,w,d,h,role='cloister_pier'):
        c.ashlar(role,(x+u,c.b+y+h/2,z+v),(w,h,d),register=part)

    stone('market',0,0,-c.b,13.6,25.2,c.b,floor)
    stone('approach',0,17.175,-c.b,4,9.15,c.b,floor)
    stone('forecourt',0,-20.7,-c.b,10,16.2,c.b,floor)
    for u in (-6,-2,2,6):
        for j in range(6):
            v = -10+4*j
            c.arch('cloister_portal',x+u,c.b,z+v,3.4,3.86,.64,.22,pi/2)
            c.portal_infill(x+u,z+v,3.4,3.86,2,c.b+4.32,pi/2,.64)
    # Rings bear on the arcade heads; close each haunch up to the bedding
    # plane so that the upper pier line need not match the market grid.
    inner,outer = (pointed_arc(r,h,10) for r,h in [(1.68,2.05),(2,2.37)])
    for u in (-4,0,4):
        for j in range(30):
            v = -11.6+.8*j
            for i in range(20):
                if i==10:
                    continue
                end = 12 if i==9 else i+2
                m = extrude_profile(np.vstack((inner[i:end],outer[i:end][::-1])),.8)
                m.apply_translation((x+u,c.b+4.32,z+v))
                c.mesh('cloister_rib',m,register='fleece',ring=(u+4)//4*30+j,
                       construction='ashlar stack',course=i,unit='key' if i==9 else 'wedge')
            for s in (-1,1):
                half = outer[:11]*[-s,1]
                c.plate('wall_spandrel',np.vstack((half,[0,2.52],[2*s,2.52])),.8,
                        x+u,c.b+4.32,z+v,register='packing')
        for s in (-1,1):
            c.arch('cloister_portal',x+u,c.b,z+12.3*s,3.6,4.42,.6,.24)
            c.portal_infill(x+u,z+12.3*s,3.6,4.42,2,c.b+6.84,depth=.6)
    stone('guild_flags',0,0,6.84,13.2,25.2,.36,floor)
    for s in (-1,1):
        u = 3*s
        stone("eaves",6.3*s,0,4.32,.6,25.2,2.52)
        for i in range(40):
            h = .18*(i+1)
            v = -28.05+.30*i
            stone('merchant',u,v,0,2.4,.3,h,floor)
            for k in (-1,1):
                stone('cheek',u+k*1.12,v,h,.16,.3,.86)
        c.arch('cloister_portal',x+u,c.b,z-14.4,3.4,4.3,2.4,.22,pi/2)
        c.portal_infill(x+u,z-14.4,3.4,4.3,1.8,c.b+6.84,pi/2,2.4)
        stone('landing',u,-14.4,6.84,2.4,3.6,.36,floor)
        for k in (-1,1):
            stone('rail',u+k*1.12,-14.4,7.2,.16,3.6,.86)
        c.arch('cloister_portal',x+u,c.b+7.2,z-12.3,2.6,3.98,.6,.22)
        head = pointed_arc(1.3,1.99,c.segments)+[0,1.99]
        for k in (-1,1):
            curve = head[:c.segments+1]*[-k,1]
            c.plate('wall_spandrel',[(3*k,0),(1.3*k,0),*curve,(0,5),(3*k,5)],
                    .6,x+u,c.b+7.2,z-12.3)
        stone('sill',u,12.3,7.2,6,.6,1)
        c.window('clerestory_frame',x+u,c.b+8.2,z+12.3,4.6,4,.6,lights=4)
        for k in (-1,1):
            stone('jamb',u+k*2.65,12.3,8.2,.7,.6,4)
        for j in range(4):
            v = -9+j*6
            stone('dado',6.3*s,v,7.2,.6,6,1)
            c.window('clerestory_frame',x+6.3*s,c.b+8.2,z+v,4.6,4,.6,pi/2,lights=4)
            for k in (-1,1):
                stone('jamb',6.3*s,v+2.65*k,8.2,.6,.7,4)
                stone('trestle',4.7*s,v+k*1.28,7.2,.8,.25,.73)
                stone('stall_leg',5*s,v+k*.66,0,.76,.23,.76)
            stone('board',4.7*s,v,7.93,1,3.5,.14,'cloister_spur')
            stone('stall',5*s,v,.76,1,2,.15,'cloister_spur')
    spring = c.b+12.2
    arc = pointed_arc(3,4,12)
    profile = [(1+a/3,spring+b) for a,b in arc[:13]]
    for j in range(5):
        v = -12+j*6
        stone('plinth',0,v,7.2,1,1,.38)
        stone('shaft',0,v,7.58,.62,.62,4.24)
        stone('abacus',0,v,11.82,1,1,.38,'pier_capital')
        for s in (-1,1):
            for i in range(5):
                d = 1.95-.34*i
                stone('spur',s*(6.6+d/2),v,2.44*i,d,1,2.44,'cloister_spur')
            c.profiled_prism('pinnacle',6.88*s+x,spring,z+v,.56,.56,3.6)
            u = s*3
            c.rib('cloister_rib',[(x+u+a,spring+b,z+v) for a,b in arc],.19)
            if j in (0,4):
                for half in (arc[:13],arc[12:]):
                    c.plate('wall_spandrel',np.vstack((half,[0,0])),.6,x+u,spring,z+v*1.025)
                if j==4:
                    continue
            mid = v+3
            for course,m in web_courses(profile,3,z+v,z+v+6,.24):
                m.apply_translation((x+u,0,0))
                c.mesh('cloister_web',m,construction='ashlar stack',unit='web',
                       register='guild',cell=2*j+int(s>0),course=course)
            for k in (-1,1):
                for half in (arc[:13],arc[12:]):
                    c.rib('cloister_rib',[(x+u+a,spring+b,z+mid+k*a) for a,b in half],.17)
                    if k==1:
                        c.plate('wall_spandrel',np.vstack((half,[0,0])),.6,x+s*6.3,spring,z+mid,pi/2)
            stone('boss',u,mid,15.84,.64,.64,.5,'pier_capital')
        if j<4:
            c.rib('cloister_rib',[(x,spring+b,z+v+3+a) for a,b in arc],.21)


def faults(c,boxes):
    x,z = site(c)
    lo,hi = np.asarray(boxes).transpose(1,0,2)-[x,c.b,z]
    def check(u,v,y):
        if ((lo<[u+.48,y+2.05,v+.14]) & (hi>[u-.48,y+.001,v-.14])).all(1).any():
            yield 'blocked',u,v
        if not ((abs(hi[:,1]-y)<1e-5) & (lo[:,0]<=u+1e-5) & (hi[:,0]>=u-1e-5)
                & (lo[:,2]<=v+1e-5) & (hi[:,2]>=v-1e-5)).any():
            yield 'unsupported',u,v
    for v in np.arange(-28.5,21.75,.3):
        yield from check(0,v,0)
    for s in (-1,1):
        for v in np.arange(-14.4,12.6,.3):
            yield from check((4.8 if v < -11 else 4)*s,v,0)
        for i in range(40):
            yield from check(3*s,-28.05+i*.3,(i+1)*.18)
        for v in np.arange(-16.05,11.8,.3):
            yield from check(3*s,v,7.2)
    for u in np.arange(-4,4.1,.25):
        yield from check(u,-10,0)
        yield from check(u*1.2,-14.4,0)
        yield from check(u,-28.5,0)
        if abs(u)<=3:
            yield from check(u,9,7.2)
