"""Saint James: a six-bay pilgrims' hall continuing the Shell hospice road."""
from math import pi
import numpy as np
from .cathedral import pointed_arc
from .grammar import Bounds, paved_below
from .hospice import site, faults as gate_faults
from .ribvault import web_courses


def longhouse(c):
    x,z = site(c)
    def stone(part,u,v,y,w,d,h,role='cloister_pier'):
        c.ashlar(role,(x+u,c.b+y+h/2,z+v),(w,h,d),register=part)

    stone('link',0,20,-c.b,4,2.8,c.b,'cloister_floor')
    stone('pilgrim_flags',0,46,-c.b,9.6,49.2,c.b,'cloister_floor')
    arc = pointed_arc(4,5,14)
    spring = c.b+6
    profile = [(1+a/4,spring+b) for a,b in arc[:15]]
    for v in (21.7,70.3):
        c.arch('cloister_portal',x,c.b,z+v,3.6,4.6,.6,.25)
        c.portal_infill(x,z+v,3.6,4.6,4.8,spring,depth=.6)
        c.window('clerestory_frame',x,spring,z+v,4,3.4,.6,lights=3)
        for s in (-1,1):
            # Fit the straight window head under the two curved gable shoulders.
            half = arc[:15]*[-s,1]
            c.plate('wall_spandrel',np.vstack((half,[0,3.4],[2*s,3.4],[2*s,0])),
                    .6,x,spring,z+v)
    for j in range(7):
        v = 22+j*8
        c.rib('cloister_rib',[(x+a,spring+b,z+v) for a,b in arc],.22)
        for s in (-1,1):
            stone('respond',4*s,v,0,.54,.58,5.6)
            stone('impost',4*s,v,5.6,.84,.86,.4,'pier_capital')
            for k in range(4):
                reach = 2-.4*k
                stone('spur',s*(4.8+reach/2),v,k*1.5,reach,1,1.5,'cloister_spur')
            c.profiled_prism('pinnacle',5.18*s+x,spring,z+v,.7,.7,4.5)
        if j==6:
            break
        mid = v+4
        for course,m in web_courses(profile,4,z+v,z+v+8,.26):
            m.apply_translation((x,0,0))
            c.mesh('cloister_web',m,construction='ashlar stack',register='pilgrim_web',
                   unit='web',cell=j,course=course)
        stone('key_boss',0,mid,10.52,.8,.8,.66,'pier_capital')
        for s in (-1,1):
            c.rib('cloister_rib',[(x+a,spring+b,z+mid+s*a) for a,b in arc],.2)
            c.rib('cloister_rib',[(x+4*s,spring+b,z+mid+a) for a,b in arc],.16)
            for half in (arc[:15],arc[14:]):
                c.plate('wall_spandrel',np.vstack((half,[0,0])),.8,x+4.4*s,spring,z+mid,pi/2)
            if j not in (1,4):
                stone('sill',4.4*s,mid,0,.8,8,1.5)
                c.window('clerestory_frame',x+4.4*s,c.b+1.5,z+mid,5,4.5,.8,pi/2,lights=4)
                for k in (-1,1):
                    stone('jamb',4.4*s,mid+3.25*k,1.5,.8,1.5,4.5)
                for offset in (-3,-1,1,3):
                    stone('pallet',2.8*s,mid+offset,0,2.1,1.05,.46)
                    stone('pillow',3.56*s,mid+offset,.46,.5,1,.18,'cloister_spur')
                continue
            # The shaft starts outside the formeret. A pointed throat opens
            # directly into the lower chamber, without a slab across the flue.
            c.arch('cloister_portal',x+4.4*s,c.b,z+mid,3.4,3.6,.8,.24,pi/2)
            c.portal_infill(x+4.4*s,z+mid,3.4,3.6,4,spring,pi/2,.8)
            stone('hearth',4.6*s,mid,0,2.8,2.8,.16,'cloister_spur')
            stone('fireback',6.3*s,mid,0,.6,4,4)
            for k in (-1,1):
                stone('cheek',5.4*s,mid+k*1.7,0,1.2,.6,4)
                stone('bench',3.4*s,mid+k*2.8,0,.86,1.6,.56)
            for i in range(5):
                d = 1.4-.17*(i+1)
                for k in (-1,1):
                    stone('hood',5.7*s,mid+k*(d+.4),4+i*.32,1.8,.8,.32,'cloister_spur')
                stone('back',6.3*s,mid,4+i*.32,.6,2*d,.32)
            for y,h,t in ((5.6,6.4,.44),(12,.38,.66),(12.38,.8,.44),(13.18,.3,.62)):
                for k in (-1,1):
                    stone('pot',5.44*s,mid+k*(.55+t/2),y,1.04+2*t,t,h)
                    stone('pot',5.44*s+k*(.52+t/2),mid,y,t,1.1,h)


def faults(c,boxes):
    yield from gate_faults(c,boxes)
    x,z = site(c)
    lo,hi = np.asarray(boxes).transpose(1,0,2)-[x,c.b,z]
    def check(a,b,d,e,y=0,h=2.05,paved=True):
        lane = Bounds((a,y,d),(b,y+h,e))
        ids = np.where(((lo<lane.high)&(hi>np.array(lane.low)-1e-5)).all(1))[0]
        near = [Bounds(lo[i],hi[i]) for i in ids]
        if any(lane.intersects(p) for p in near) or (paved and not paved_below(lane,near)):
            yield lane
    yield from check(-.72,.72,18.6,70.6)
    for mid in range(26,70,8):
        if mid in (34,58):
            yield from check(-3.19,3.19,mid-.6,mid+.6)
            yield from check(-5.95,5.95,mid-.45,mid+.45,.16,1.8,False)
            for s in (-1,1):
                yield from check(s*5.44-.38,s*5.44+.38,mid-.4,mid+.4,.16,14)
        else:
            for offset in (-3,-1,1,3):
                yield from check(-1.74,1.74,mid+offset-.46,mid+offset+.46)
