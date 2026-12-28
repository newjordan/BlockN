"""Saint Raphael: two open wards share one elevated altar lantern."""
from math import pi
import numpy as np
from .cathedral import pointed_arc
from .infirmary import site as ward_site
from .ribvault import web_courses
from .grammar import Bounds, paved_below


def site(c):
    x,z = ward_site(c)
    return x,z+50


def hospital(c):
    x,z = site(c)
    floor = 'cloister_floor'

    def stone(part,u,v,y,w,d,h,role='cloister_pier'):
        c.ashlar(role,(x+u,c.b+y+h/2,z+v),(w,h,d),raphael=part)

    def lights(u,v,y,h,turn=False,glass=True):
        c.window('clerestory_frame',x+u,c.b+y,z+v,4,h,.56,pi/2 if turn else 0,
                 lights=2,glazed=glass)

    stone('link',0,-22.7,-c.b,4,5.4,c.b,floor)
    stone('court',0,-12,-c.b,16,16,c.b,floor)
    stone('wards',0,0,-c.b,58,8,c.b,floor)
    stone('back',0,4.5,-c.b,58,1,c.b,floor)
    for s in (-1,1):
        stone('wing',18.5*s,-6,-c.b,21,4,c.b,floor)
        for i in range(24):
            v = -17.6+.4*(i+.5)
            h = .2*(i+1)
            stone('stair',6*s,v,0,2.8,.4,h,floor)
            for k in (-1,1):
                stone('cheek',6*s+k*1.3,v,h,.2,.4,.9)
        stone('gallery',16*s,-6,4.4,24,4,.4,floor)
        for u in (4.25,27.75):
            lights(u*s,-6,0,4.4,True,False)
            lights(u*s,-6,4.8,4.2,True)
            stone('band',u*s,-6,9,.56,4,.35)
        for u in range(6,28,4):
            if u>6:
                lights(u*s,-7.72,0,4.4,glass=False)
                stone('sill',u*s,-7.72,4.8,4,.56,.95)
                lights(u*s,-7.72,5.75,3.25,glass=False)
            stone('cornice',u*s,-7.72,9,4,.56,.35)
            stone('shelter',u*s,-6,9.35,4,4,.26,'chapter_slate')
            stone('balustrade',u*s,-4.28,4.8,4,.56,.95)
            lights(u*s,-4.28,5.75,3.25,glass=False)
            lights(u*s,-4.28,0,4.4,glass=False)
            lights(u*s,4.28,0,4.4)
            lights(u*s,4.28,4.4,4.6)
            if u > 6:
                stone('dispensary',u*s,-6.89,4.8,2.8,.6,.94,'pier_capital')
                for i in range(5):
                    for y,w,h in [(5.74,.38,.42),(6.16,.23,.15),(6.31,.31,.08)]:
                        c.stack_member('pier_capital',x+s*(u+.53*(i-2)),c.b+y,z-6.89,w,w,h,
                                       'CYLINDER',raphael='jar')
            for k in (-1,1):
                a = s*u+k*.93
                stone('cot',a,2.65,0,1.36,2.42,.46)
                stone('pillow',a,3.46,.46,1.18,.54,.18,'pier_capital')
                stone('quilt',a,2.28,.46,1.36,1.62,.12,'chapter_slate')
                stone('head',a,3.93,0,1.36,.14,1.16,'cloister_spur')
        for v in (-2,2):
            lights(28.28*s,v,0,4.4,True)
            lights(28.28*s,v,4.4,4.6,True)
        for u in (4,12,20,28):
            for v in (-4,4):
                stone('respond',u*s,v,0,.78,.78,8.55)
                stone('impost',u*s,v,8.55,1,1,.45,'pier_capital')
            for j in range(5):
                d = 2-.34*j
                stone('buttress',u*s,4.56+d/2,1.8*j,.9,d,1.8,'cloister_spur')
            c.profiled_prism('pinnacle',x+u*s,c.b+9,z+4.77,.72,.72,3.5)
    c.arch('cloister_portal',x,c.b,z-4.28,4,5,.56,.28)
    c.portal_infill(x,z-4.28,4,5,4,c.b+5.4,depth=.56)
    for u in (-2,2):
        lights(u,-4.28,5.4,3.6)
        lights(u,4.28,0,9)
        stone('altar_leg',u*.54,1.9,0,.46,.88,1)
    stone('mensa',0,1.9,1,3,.98,.24,'pier_capital')
    stone('rood',0,2.22,1.24,.18,.18,3.4,'pier_capital')
    stone('arms',0,2.22,3.55,2,.18,.18,'pier_capital')

    arc = pointed_arc(4,5,12)
    for u in range(-24,25,8):
        spring = c.b+(15 if not u else 9)
        profile = [(1+a/4,spring+b) for a,b in arc[:13]]
        for course,m in web_courses(profile,4,z-4,z+4,.26):
            m.apply_translation((x+u,0,0))
            c.mesh('cloister_web',m,construction='ashlar stack',unit='web',
                   raphael='groin',cell=u,course=course)
        for s in (-1,1):
            c.rib('cloister_rib',[(x+u+a,spring+b,z+s*a) for a,b in arc],.21,
                  raphael='diagonal',cell=u,side=s)
            for half in (arc[:13],arc[12:]):
                c.plate('wall_spandrel',np.vstack((half,[0,0])),.56,x+u,spring,z+4.28*s)
                if not u or abs(u)==24 and u*s>0:
                    c.plate('wall_spandrel',np.vstack((half,[0,0])),.56,x+u+4.28*s,spring,z,pi/2)
            if not u:
                for a in (-2,2):
                    lights(a,s*4.28,9,6)
                # Over the lateral openings the lantern bears on pointed arches.
                pts = [(a,9+b) for a,b in arc]
                for p,q in zip(pts,pts[1:]):
                    c.plate('wall_spandrel',[p,q,(q[0],15),(p[0],15)],.56,x+4*s,c.b,z,pi/2)
                for k in (-1,1):
                    stone('lantern',4*s,4*k,9,.8,.8,6)
                    c.profiled_prism('pinnacle',x+4*s,spring,z+4*k,.96,.96,6)
        stone('boss',u,0,spring-c.b+4.58,.72,.72,.58,'pier_capital')
    for u in range(-28,29,8):
        c.rib('cloister_rib',[(x+u,c.b+9+b,z+a) for a,b in arc],.24)


def routes():
    def lane(u,v,w,d,y=0):
        return Bounds((u-w,y,v-d),(u+w,y+2.05,v+d))
    yield lane(0,-12.6,.85,12.6)
    yield lane(0,-19,6.6,.7)
    yield lane(0,0,27,.8)
    for s in (-1,1):
        for j in range(24):
            yield lane(6*s,-17.4+.4*j,.8,.2,.2*(j+1))
        yield lane(6*s,-6.5,.72,1.5,4.8)
        yield lane(16*s,-5.54,10.9,.52,4.8)
        for i in range(6):
            yield lane((6+4*i)*s,-2.95,.6,3)


def faults(c,boxes):
    x,z = site(c)
    lo,hi = np.asarray(boxes).transpose(1,0,2)-[x,c.b,z]
    keep = (hi[:,2]>-25.3)&(lo[:,1]<7)&(hi[:,1]>-1e-5)
    lo,hi = lo[keep],hi[keep]
    for lane in routes():
        ids = np.where(((lo<lane.high)&(hi>np.array(lane.low)-1e-5)).all(1))[0]
        near = [Bounds(lo[i],hi[i]) for i in ids]
        if any(lane.intersects(p) for p in near) or not paved_below(lane,near):
            yield lane
