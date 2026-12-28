"""Hospital of the Shell: a public road through the ward beneath a chapel."""
from math import pi
import numpy as np
from core.architectural_geometry import extrude_profile
from .abbey import _barrel
from .cathedral import pointed_arc
from .grammar import Bounds, paved_below
from .infirmary import site


DECK = 5.4


def guest_gate(c):
    x,z = site(c)
    def stone(part,u,y,v,w,h,d,role='cloister_pier'):
        c.ashlar(role,(x+u,c.b+y+h/2,z+v),(w,h,d),register=part)

    stone('causeway',0,-c.b,-2.3,2.8,c.b,3.4,'cloister_floor')
    stone('hospital',0,-c.b,9,13.2,c.b,19.2,'cloister_floor')
    for s in (-1,1):
        stone('curb',1.28*s,0,-2.3,.24,.64,3.4)
        for j in range(3):
            stone('post',1.28*s,.64,-3.8+1.5*j,.24,2.16,.3)
        stone('plate',1.28*s,2.8,-2.3,.3,.24,3.4)
    stone('porch',0,3.04,-2.3,2.8,.24,3.4,'chapter_slate')

    # Flatten the extrados onto a continuous bed for the upper flags.
    arc = pointed_arc(2.4,1.56,12)
    for j in range(15):
        for half in (arc[:13],arc[12:]):
            haunch = np.vstack((half+[0,.34],[half[0 if half[0,0]<0 else -1,0],1.9]))
            c.plate('wall_spandrel',haunch,1.2,x,c.b+3.2,z+.6+j*1.2,register='haunch')
    for i in range(24):
        if i==12:
            continue
        face = arc[i:i+(3 if i==11 else 2)]
        profile = np.vstack((face,face[::-1]+[0,.34]))
        for j in range(30):
            m = extrude_profile(profile,.6)
            m.apply_translation((x,c.b+3.2,z+.3+j*.6))
            c.mesh('cloister_rib',m,register='gate_vault',ring=j,course=i,
                   construction='ashlar stack',unit='key' if i==11 else 'wedge')
    stone('chapel_flags',0,5.1,9,7.2,.3,19.2,'cloister_floor')
    for v in (-.3,18.3):
        c.arch('cloister_portal',x,c.b,z+v,3.6,4.4,.6,.26)
        c.portal_infill(x,z+v,3.6,4.4,3.6,c.b+5.1,depth=.6)
        c.window('clerestory_frame',x,c.b+6.4,z+v,4.8,4,.6,lights=4)
        stone('sill',0,DECK,v,4.8,1,.6)
        for s in (-1,1):
            stone('jamb',3*s,DECK,v,1.2,5,.6)
            stone('wing',5.1*s,0,v,3,DECK,.6)

    for s in (-1,1):
        for j in range(6):
            v = 1.5+3*j
            # Deep wall arcades bear the chapel walls directly above.
            if s>0 and 1<=j<=3:
                stone('stair_wall',3,0,v,1.2,5.1,3)
            else:
                c.arch('cloister_portal',x+s*3,c.b,z+v,2.4,3.15,1.2,.22,pi/2)
                c.portal_infill(x+s*3,z+v,2.4,3.15,1.5,c.b+5.1,pi/2,1.2)
            c.window('clerestory_frame',x+s*6.3,c.b+1.2,z+v,1.8,3.9,.6,pi/2)
            stone('dado',6.3*s,0,v,.6,1.2,3)
            for k in (-1,1):
                stone('jamb',6.3*s,1.2,v+k*1.2,.6,3.9,.6)
            if s<0 or j==5:
                stone('bed',4.95*s,0,v,2.1,.45,1)
                stone('bolster',5.76*s,.45,v,.44,.17,.92,'cloister_spur')
                stone('screen',4.95*s,0,v+1.26,2.1,1.65,.18)
            if j==4:
                c.arch('cloister_portal',x+s*3.3,c.b+DECK,z+v,2.4,3.8,.6,.2,pi/2)
                stone('header',3.3*s,9.2,v,2.4,1.2,.6)
                for k in (-1,1):
                    stone('jamb',3.3*s,DECK,v+k*1.35,.6,5,.3)
            else:
                c.window('clerestory_frame',x+s*3.3,c.b+6.6,z+v,2.4,3.8,.6,pi/2)
                stone('sill',3.3*s,DECK,v,.6,1.2,3)
                for k in (-1,1):
                    stone('jamb',3.3*s,6.6,v+k*1.35,.6,3.8,.3)
            if 1<=j<=3:
                stone('stall',1.95*s,DECK,v,2.1,.48,.52)
                stone('back',1.95*s,5.88,v+.19,2.1,.62,.14)
        for j in range(7):
            for k in range(3):
                reach = 1.08-.28*k
                stone('spur',s*(6.6+reach/2),1.8*k,3*j,reach,1.8,.6,'cloister_spur')
        start = 0 if s<0 else 12
        stone('terrace',5.1*s,5.1,(18+start)/2,3,.3,18-start,'cloister_floor')
        stone('rail',6.3*s,DECK,9,.6,1,18)
        if s>0:
            stone('cornice',6.3,5.1,6,.6,.3,12)
            for j in range(7):
                stone('loggia_post',6.3,6.4,j*3,.42,1.8,.42)
            stone('bearer',6.3,8.2,9,.6,.3,18.6)
            stone('canopy',5.1,8.5,9,3,.24,18.6,'chapter_slate')
        stone('return',5.1*s,DECK,18.3,3,1,.6)
        stone('return',5.1*s,DECK,-.3,3,1,.6)
    for i in range(30):
        stone('mercy_step',4.8,0,3.15+.3*i,2.4,.18*(i+1),.3)
    stone('altar_step',0,DECK,1.8,6,.18,3.6)
    for s in (-1,1):
        stone('altar_leg',s,5.58,1.65,.38,.9,.84)
    stone('mensa',0,6.48,1.65,3,.18,1)
    _barrel(c,x,z+18.6,c.b+10.4,'hospice_chapel')


def faults(c,boxes):
    x,z = site(c)
    lo,hi = np.asarray(boxes).transpose(1,0,2)
    lanes = [(-.8,.8,-4,18.6,0), (0,5.4,1,2,0), (4.2,5.4,1,3,0),
             (4.2,5.4,12,14,DECK), (-5.4,5.4,13,14,DECK), (-.55,.55,4,14,DECK)]
    lanes.append((0,3.85,16,17,0))
    lanes.extend((-3.85,0,1+3*j,2+3*j,0) for j in range(6))
    lanes.extend((4.2,5.4,3+.3*i,3.3+.3*i,.18*(i+1)) for i in range(30))
    for a,b,d,e,y in lanes:
        lane = Bounds((x+a,c.b+y,z+d),(x+b,c.b+y+2.05,z+e))
        ids = np.where(((lo<lane.high)&(hi>np.array(lane.low)-1e-5)).all(1))[0]
        near = [Bounds(lo[i],hi[i]) for i in ids]
        if not paved_below(lane,near) or any(lane.intersects(box) for box in near):
            yield lane
