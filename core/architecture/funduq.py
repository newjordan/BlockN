"""The Saffron Funduq: a fortified inn on the mosque's approach road."""
import numpy as np
from .grammar import Bounds, paved_below


BAYS = range(-12, 13, 4)
DECK = 4.8


def build_inn(m):
    z = -m.d/2 - 18
    f = m.y_f

    def stone(part, x, y, v, w, h, d, role='wall'):
        m.ashlar(role, (x, f+y+h/2, z+v), (w,h,d), part=part)

    stone('yard', 0,-f,0,34,f,30,'paving')
    stone('road', 0,-f,16.5+m.T/2,2,f,3+m.T,'paving')
    for s in (-1,1):
        # Through gates and crenellated end curtains.
        for side in (-1,1):
            stone('curtain', side*9.5,0,s*14.5,15,9,1)
        m.arch('door_arch','x',0,z+s*14.5,1.72,f+3,.28,f'road.{s}',1)
        stone('gatehead',0,5,s*14.5,4,4,1)
        for i in range(-10,11):
            stone('merlon',1.6*i,9,s*14.5,.85,.86,1)
        stone('back',s*16.5,0,0,1,9,28)
        for i in range(-8,9):
            stone('merlon',s*16.5,9,i*1.6,1,.86,.85)
        # Projecting gate bastions on the desert front.
        stone('bastion',s*4,0,-16.5,3.6,11,3)
        for i in (-1,0,1):
            stone('crown',s*4+i*1.32,11,-17.6,.84,1,.8)
            if i:
                stone('crown',s*4+i*1.32,11,-15.6,.84,1,.8)
        stone('walk',s*11.35,4.5,0,9.3,.3,28,'paving')
        stone('roof',s*11.35,8.7,0,9.3,.3,28,'paving')
        for i in range(-14,15,4):
            width = .3 if abs(i)==14 else .6
            v = i if width==.6 else i - (.15 if i>0 else -.15)
            stone('party',s*13,0,v,6,4.5,width)
            stone('partition',s*13,DECK,v,6,3.9,width)
            stone('pier',s*7,0,v,.6,4.5,width)
            stone('post',s*7,DECK,v,.6,3.9,width)
        for v in BAYS:
            # Six deep rings with filled haunches carry each sleeping cell.
            for i in range(6):
                m.arch('gallery_arch','z',z+v,s*(10.5+i),1.46,f+2.8,.24,
                       f'pack.{s}.{v}.{i}',1)
            stone('manger',s*15.6,0,v,.8,.55,3.4)
            stone('lip',s*15.3,.55,v,.2,.24,3.4)
            m.arch('gallery_arch','z',z+v,s*7,1.47,f+2.4,.23,
                   f'horse.{s}.{v}',.6,.4)
            m.ring('gallery_arch','z',z+v,s*7,1.47,f+7,.23,
                   f'round.{s}.{v}',0,.6,'lodging')
            if v != -4:
                stone('rail',s*7,DECK,v,.32,.88,3.4)
            for k in (-1,1):
                stone('jamb',s*10.3,DECK,v+k*1.1,.6,3.9,1.2)
            stone('lintel',s*10.3,7.2,v,.6,1.5,1)
            stone('divan',s*14.9,DECK,v,2.2,.48,3)
        for i in range(24):
            stone('rise',s*5,0,-11.2+.3*(i+.5),2,.2*(i+1),.3)
            stone('cheek',s*3.85,0,-11.2+.3*(i+.5),.3,1+.2*(i+1),.3)
        stone('landing',s*5.35,0,-3,2.7,DECK,2)
        stone('guard',s*5.35,DECK,-2.15,2.7,1,.3)


def faults(m, boxes):
    z = -m.d/2 - 18
    lo,hi = np.asarray(boxes).transpose(1,0,2)
    lanes = [(-.75,.75,-15,18+m.T,0)]
    for s in (-1,1):
        def cross(a,b,start,end,y):
            lanes.append((*sorted((s*a,s*b)),start,end,y))
        cross(0,9,-.65,.65,0)
        cross(0,5.6,-13,-11.2,0)
        for i in range(24):
            cross(4.4,5.6,-11.2+.3*i,-10.9+.3*i,.2*(i+1))
        cross(4.4,9,-4,-3,DECK)
        cross(8,9,-13,13,DECK)
        cross(8,9,-13,13,0)
        for v in BAYS:
            cross(8,15,v-.7,v+.7,0)
            cross(8,13,v-.42,v+.42,DECK)
    for a,b,c,d,y in lanes:
        lane = Bounds((a,m.y_f+y,z+c),(b,m.y_f+y+2.05,z+d))
        ids = np.where(((lo<lane.high)&(hi>np.array(lane.low)-1e-5)).all(1))[0]
        near = [Bounds(lo[i],hi[i]) for i in ids]
        if not paved_below(lane,near) or any(lane.intersects(box) for box in near):
            yield lane


def intact(placements):
    keys = {p.parameters.get('opening_id') for p in placements if p.parameters.get('keystone')}
    return all({f'road.{s}',f'horse.{s}.{v}',f'round.{s}.{v}',
                *(f'pack.{s}.{v}.{i}' for i in range(6))} <= keys
               for s in (-1,1) for v in BAYS)
