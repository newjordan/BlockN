"""The matins walk: a raised double arcade folding back to the transept."""
from math import ceil, pi
import numpy as np
from core.architectural_geometry import extrude_profile
from .abbey import entrance
from .cathedral import pointed_arc
from .grammar import Bounds, paved_below


def plan(c):
    x,z = entrance(c)
    return x+9.6,z-14.1,x+20,c.cross,c.w*.51+3


def passage(c):
    x,z,e,n,start = plan(c)
    top = 4.32
    def block(part,u,v,y,w,d,h,role='cloister_pier'):
        c.ashlar(role,(u,c.b+y+h/2,v),(w,h,d),register=part)

    # Common transverse section; a single saddle key bridges the two heads.
    arcs = [pointed_arc(1+t,1.36+t,7) for t in (0,.4,.49)]
    def vault(u,v,y,run,along,ring):
        for i in range(14):
            if i==7:
                continue
            j = i+3 if i==6 else i+2
            for role,a,b in zip(('cloister_rib','chapter_slate'),arcs,arcs[1:]):
                m = extrude_profile(np.vstack((a[i:j],b[i:j][::-1])),run)
                if along:
                    m.apply_transform([[0,0,1,0],[0,1,0,0],[-1,0,0,0],[0,0,0,1]])
                m.apply_translation((u,c.b+y+2.64,v))
                c.mesh(role,m,register='matins',bay=ring,course=i,construction='ashlar stack',
                       unit='key' if i==6 else 'wedge')

    for leg,(a,b,axis,along) in enumerate(((x+3.6,e-1.4,z,True),
            (z+1.4,n-1.4,e,False),(start+7.92,e-1.4,n,True))):
        count = ceil((b-a)/3.5)
        pitch = (b-a)/count
        def point(t,s=0):
            return (t,axis+s) if along else (axis+s,t)
        def stone(part,t,s,y,length,width,h,role='cloister_pier'):
            w,d = (length,width) if along else (width,length)
            block(part,*point(t,s),y,w,d,h,role)
        for k in range(count):
            mid = a+(k+.5)*pitch
            for s in (-1,1):
                u,v = point(mid,s*1.2)
                angle = 0 if along else pi/2
                width = pitch-.44
                c.arch('cloister_portal',u,c.b,v,width,3.54,.4,.22,angle)
                c.portal_infill(u,v,width,3.54,pitch/2,c.b+3.96,angle,.4)
                stone('parapet',mid,s*1.2,top,pitch,.4,.85)
                c.arch('cloister_portal',u,c.b+top+.85,v,width,1.79,.4,.15,angle,cusped=True)
                for sign in (-1,1):
                    stone('respond',mid+sign*(pitch/2-.11),s*1.2,top+.85,.22,.4,1.79)
            for i in range(5):
                t = mid+(i-2)*pitch/5
                stone('bridge',t,0,3.96,pitch/5,2.8,.36,'cloister_floor')
                vault(*point(t),top,pitch/5,along,(leg,k,i))

    # Square turning chambers with corbelled weather caps.
    for v,sign in ((z,-1),(n,1)):
        block('landing',e,v,-c.b,2.8,2.8,c.b+top)
        block('return',e+1.2,v,top,.4,2.8,3.1)
        block('return',e-.2,v+sign*1.2,top,2.4,.4,3.1)
        block('angle',e-1.2,v-sign*1.2,top,.4,.4,3.1)
        for i in range(8):
            w = 3.36-.4*i
            block('hood',e,v,top+3.1+.25*i,w,w,.25,'chapter_slate')

    block('threshold',start-1.5,n,-c.b,3,2.8,c.b,'cloister_floor')
    for i in range(24):
        u,y = start+.33*(i+.5),.18*(i+1)
        block('vesper_step',u,n,-c.b,.33,2,c.b+y,'cloister_floor')
        for s in (-1,1):
            block('cheek',u,n+s*1.2,-c.b,.33,.4,c.b+y+2.64)
        vault(u,n,y,.33,True,(3,i))


def faults(c,boxes):
    x,z,e,n,start = plan(c)
    def lane(a,b,d,f,y):
        return Bounds((a,c.b+y,d),(b,c.b+y+2.05,f))
    lanes = [lane(x-.4,x+.4,z-.4,z+3,4.32),lane(x-.4,e+.4,z-.4,z+.4,4.32),
             lane(e-.4,e+.4,z-.4,n+.4,4.32),lane(start+7.92,e+.4,n-.4,n+.4,4.32),
             lane(c.w*.49-1,start,n-.4,n+.4,0)]
    lanes.extend(lane(start+.33*i,start+.33*(i+1),n-.4,n+.4,.18*(i+1)) for i in range(24))
    lo,hi = np.asarray(boxes).transpose(1,0,2)
    for path in lanes:
        ids = np.where(((lo<path.high)&(hi>np.array(path.low)-1e-5)).all(1))[0]
        near = [Bounds(lo[i],hi[i]) for i in ids]
        if not paved_below(path,near) or any(path.intersects(b) for b in near):
            yield path
