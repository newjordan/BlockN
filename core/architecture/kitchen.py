"""Four Fires: octagonal detached cookhouse and the frater serving walk."""
from math import pi, cos, sin, tan
import numpy as np
import trimesh
from core.architectural_geometry import extrude_profile
from .abbey import entrance
from .cathedral import pointed_arc
from .historic import sector_mesh
from .grammar import Bounds, paved_below


def site(c):
    x,z = entrance(c)
    return x,z-33


def cookhouse(c):
    x,z = site(c)
    def stone(part,u,y,v,w,h,d,role='cloister_pier'):
        c.ashlar(role,(x+u,c.b+y+h/2,z+v),(w,h,d),register=part)

    # Two covered gullies run through the foundation and daylight below the south wall.
    for a,b in [(-6.6,-2.2),(-1.8,1.8),(2.2,6.6)]:
        stone('court',(a+b)/2,-c.b,0,b-a,c.b,13.2,'cloister_floor')
    for s in (-1,1):
        stone('invert',2*s,-c.b,0,.4,.09,13.2,'chapter_slate')
        stone('cover',2*s,-.12,0,.4,.12,13.2,'cloister_floor')
        for j in range(3):
            v = 7.8+j*2.4
            stone('sill',1.8*s,0,v,.6,.8,2.4)
            c.arch('cloister_portal',x+1.8*s,c.b+.8,z+v,1.84,2.3,.6,.18,pi/2)
            for k in (-1,1):
                stone('respond',1.8*s,.8,v+k*1.06,.6,2.3,.28)
            stone('springer',1.8*s,3.1,v,.6,.3,2.4)
    stone('service',0,-c.b,10.2,4.2,c.b,7.2,'cloister_floor')
    arc = pointed_arc(1.5,1.6,9)
    for i in range(18):
        if i==9:
            continue
        face = arc[i:i+(3 if i==8 else 2)]
        for j in range(12):
            m = extrude_profile(np.vstack((face,face[::-1]*[1.4,1.2])),.6)
            m.apply_translation((x,c.b+3.4,z+6.9+j*.6))
            c.mesh('cloister_rib',m,register='service_vault',ring=j,course=i,
                   construction='ashlar stack',unit='key' if i==8 else 'wedge')

    # Split each flat facet along straight beds (not arcs) so every arris mates.
    def facet(side,row,part,y,h,r,R,t,T,count,role):
        angle = side*pi/4
        scale = 1/cos(pi/8)
        base = sector_mesh(x,z,r*scale,R*scale,angle-pi/8,angle+pi/8,
                           c.b+y,c.b+y+h,t*scale,T*scale,segments=1)
        for j in range(count):
            m = base.copy()
            for k in (0,1,4,5):
                p,q = base.vertices[[k,k+2]]
                m.vertices[[k,k+2]] = [p+(q-p)*f/count for f in (j,j+1)]
            c.mesh(role,m,register=part,side=side,course=row,unit='wedge',construction='ashlar stack')

    for side in range(8):
        if side%2:
            for j in range(12):
                facet(side,j,'back',j*.5,.5,6,6.6,6,6.6,4+j%2,'cloister_pier')
            angle = side*pi/4
            def fire(part,r,u,y,d,w,h):
                m = trimesh.creation.box((d,h,w))
                m.apply_transform(trimesh.transformations.rotation_matrix(-angle,[0,1,0]))
                m.apply_translation((x+r*cos(angle)-u*sin(angle),c.b+y+h/2,z+r*sin(angle)+u*cos(angle)))
                c.mesh('cloister_spur',m,register=part,side=side)
            for k in range(4):
                for r in (4.65,5.55):
                    fire('hearth',r,(k-1.5)*.8,0,.9,.8,.3)
            for j in range(5):
                for s in (-1,1):
                    fire('cheek',5.25,s*1.4,.3+j*.36,1.5,.4,.36)
            for j in range(6):
                r = 4.4+.18*j
                w = 3.2-.32*j
                for s in (-1,1):
                    fire('hood',r+.15,s*w/4,2.1+.32*j,.3,w/2,.32)
                    fire('hood_return',(6+r+.3)/2,s*(w/2-.15),2.1+.32*j,6-r-.3,.3,.32)
        else:
            a = side*pi/4
            u,v = 6.3*cos(a),6.3*sin(a)
            half = 6*tan(pi/8)
            # Triangular closers between the square jamb ends and mitred diagonals.
            for sign in (-1,1):
                for j in range(12):
                    m = extrude_profile([(6,half),(6.6,half),(6.6,6.6*tan(pi/8))],.5)
                    m.apply_transform(trimesh.transformations.rotation_matrix(sign*pi/2,[1,0,0]))
                    m.apply_transform(trimesh.transformations.rotation_matrix(-a,[0,1,0]))
                    m.apply_translation((x,c.b+.25+j*.5,z))
                    c.mesh('cloister_pier',m,register='closer',course=j)
            if side==2:
                c.arch('cloister_portal',x,c.b,z+v,2.6,4,.6,.24)
                c.portal_infill(x,z+v,2.6,4,half,c.b+6,depth=.6)
            else:
                c.window('clerestory_frame',x+u,c.b+1,z+v,3,4,.6,pi/2-a,lights=3)
                for y in (0,5):
                    stone('band',u,y,v,*((3,1,.6) if side==6 else (.6,1,3)))
                for s in (-1,1):
                    offset = s*(half+1.5)/2
                    stone('jamb',u-offset*sin(a),0,v+offset*cos(a),
                          *((half-1.5,6,.6) if side==6 else (.6,6,half-1.5)))
        for j in range(16):
            def radius(i):
                return 6-4.95*(i/16)**1.56
            r,t = radius(j),radius(j+1)
            facet(side,j,'smoke',6+.4*j,.4,r,r+.6,t,t+.6,7-j//4,'cloister_rib')
            facet(side,j,'mantle',6+.4*j,.4,r+.6,r+.7,t+.6,t+.7,7-j//4,'chapter_slate')
        for j in range(5):
            facet(side,j,'louvre',12.4+.4*j,.4,1.05,1.65,1.05,1.65,2,'cloister_spur')
        facet(side,5,'lip',14.4,.35,1.05,1.85,1.05,1.85,2,'cloister_pier')


def faults(c,boxes):
    x,z = site(c)
    lo,hi = np.asarray(boxes).transpose(1,0,2)
    lanes = [(-.52,.52,-4,18,0,2.05),(-3,3,-.55,.55,0,2.05),(-.6,.6,-.6,.6,2,16)]
    for s in (-1,1):
        lanes.append((2*s-.16,2*s+.16,-6.6,6.6,.09-c.b,-.13))
        for t in (-1,1):
            lanes.append((min(0,s*2.6),max(0,s*2.6),t*2.1-.45,t*2.1+.45,0,2.05))
    for a,b,d,e,y,h in lanes:
        lane = Bounds((x+a,c.b+y,z+d),(x+b,c.b+h,z+e))
        ids = np.where(((lo<lane.high)&(hi>np.array(lane.low)-1e-5)).all(1))[0]
        near = [Bounds(lo[i],hi[i]) for i in ids]
        if (y<=0 and not paved_below(lane,near)) or any(lane.intersects(box) for box in near):
            yield lane
